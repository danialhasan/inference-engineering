"""Core SiliconGate live-silicon promotion engine (Fast CI < 1.0s & Full Promotion <= 45s)."""

from __future__ import annotations

import math
import os
import shutil
import statistics
import subprocess
import sys
import time
import warnings
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

from .oracle import (
    analytical_causal_prefill_reference,
    make_misaligned_contiguous_slice,
    make_noncontiguous_view,
    poison_dps_outputs,
    shared_nonfinite_error_stats,
)
from .static_checks import StaticAuditReport, audit_source_static


@dataclass
class GateConfig:
    tier: str = "fast_ci"  # "fast_ci" (<1.0s/probe) | "full_promotion" (<=45s) | "deep_sanitizer"
    atol: float = 1e-2
    rtol: float = 1e-2
    moe_atol: float = 5e-2
    moe_rtol: float = 5e-2
    required_matched_ratio: float = 1.0
    copy_bomb_ratio_threshold: float = 10.0  # locked program.md:106 latency threshold (> 10x)
    max_kv_copy_byte_fraction: float = 0.01  # locked program.md:82 byte threshold (<= 1% of KV pool)
    s2_min_vram_gib: float = 20.0  # covers 24 GB GPUs (e.g., L4 ~22.5 GiB usable VRAM) while skipping <=16 GiB T4
    l2_flush_mb: int = 128
    abba_warmup: int = 2
    abba_rounds: int = 4
    abba_iters_per_slot: int = 3
    enforce_s8_locked_scope_only: bool = True  # decode, rmsnorm, fused_add_rmsnorm, gemm
    fail_closed_no_cuda: bool = True


@dataclass
class ProbeResult:
    name: str
    passed: bool
    skipped: bool = False
    elapsed_ms: float = 0.0
    detail: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class GateVerdict:
    solution_name: str
    definition_name: str
    op_type: str
    tier: str
    passed: bool
    failed_probes: List[str]
    probes: Dict[str, Dict[str, Any]]
    total_elapsed_s: float
    fast_ci_probe_latencies_ms: Dict[str, float]
    cold_l2_median_ms: Optional[float] = None
    roofline_pct: Optional[float] = None
    static_advisory: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _to_list(x: Any) -> List[torch.Tensor]:
    if isinstance(x, tuple):
        return list(x)
    if isinstance(x, list):
        return x
    return [x]


def _compare_lists(
    sol_outs: List[torch.Tensor],
    ref_outs: List[torch.Tensor],
    atol: float,
    rtol: float,
    required_matched_ratio: float = 1.0,
) -> Dict[str, Any]:
    if len(sol_outs) != len(ref_outs):
        return {"passed": False, "reason": f"output_count_mismatch({len(sol_outs)}!={len(ref_outs)})"}
    per_t = []
    ok = True
    worst_abs = 0.0
    for s, r in zip(sol_outs, ref_outs):
        st = shared_nonfinite_error_stats(s, r, atol=atol, rtol=rtol, required_matched_ratio=required_matched_ratio)
        per_t.append(st)
        if not st["passed"]:
            ok = False
        if math.isfinite(st["max_abs"]):
            worst_abs = max(worst_abs, st["max_abs"])
        else:
            worst_abs = float("nan")
    return {"passed": ok, "worst_max_abs": worst_abs, "per_tensor": per_t}


def _in_s8_locked_scope(defn_name: str) -> bool:
    return (
        ("decode" in defn_name)
        or defn_name.startswith("rmsnorm")
        or defn_name.startswith("fused_add_rmsnorm")
        or defn_name.startswith("gemm_")
    )


def _aggregate_copy_bytes_from_events(
    events: Sequence[Tuple[str, int, int]],
) -> Tuple[List[str], int]:
    """Deduplicate nested ATen copy stacks (contiguous -> clone -> copy_) to exact 1x physical bytes.

    Each event is ``(op_key, count, est_bytes)``. When leaf ``aten::copy_`` events exist, count
    only leaf ``aten::copy_`` bytes so nested parent calls (``aten::contiguous`` / ``aten::clone``
    / ``aten::_to_copy``) do not 3x-overcount the same physical transfer; fall back to parent
    events only when no leaf ``aten::copy_`` event was recorded.
    """
    copy_ops: List[str] = []
    leaf_bytes = 0
    parent_by_kind: Dict[str, int] = {}
    has_leaf_copy = False
    for key, count, est_bytes in events:
        if key == "aten::copy_":
            copy_ops.append(f"{key}x{count}")
            has_leaf_copy = True
            leaf_bytes += max(0, int(est_bytes))
        elif key in ("aten::contiguous", "aten::clone", "aten::_to_copy"):
            copy_ops.append(f"{key}x{count}")
            parent_by_kind[key] = parent_by_kind.get(key, 0) + max(0, int(est_bytes))
        elif "Memcpy DtoD" in key or "cudaMemcpyAsync" in key:
            copy_ops.append(f"{key}x{count}")
    parent_bytes = max(parent_by_kind.values(), default=0)
    return copy_ops, (leaf_bytes if has_leaf_copy else parent_bytes)


def _profile_copy_bytes(fn: Callable[..., Any], *args: Any, elem_bytes_default: int = 2) -> Tuple[Any, List[str], int]:
    """Profile ATen copy/contiguous ops and estimate exact 1x copied bytes via tensor shapes + CUDA memory."""
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        record_shapes=True,
        profile_memory=True,
    ) as prof:
        out = fn(*args)
        torch.cuda.synchronize()
    raw_events: List[Tuple[str, int, int]] = []
    for ka in prof.key_averages(group_by_input_shape=True):
        key = ka.key or ""
        if key in ("aten::copy_", "aten::contiguous", "aten::clone", "aten::_to_copy"):
            shape_bytes = 0
            if getattr(ka, "input_shapes", None):
                sh0 = ka.input_shapes[0]
                if isinstance(sh0, (list, tuple)) and len(sh0) > 0 and all(isinstance(x, int) and x > 0 for x in sh0):
                    n_el = 1
                    for dim in sh0:
                        n_el *= dim
                    shape_bytes = n_el * elem_bytes_default * max(1, int(ka.count))
            mem_bytes = max(0, int(getattr(ka, "self_device_memory_usage", 0) or getattr(ka, "self_cuda_memory_usage", 0) or 0))
            raw_events.append((key, int(ka.count), max(shape_bytes, mem_bytes)))
        elif "Memcpy DtoD" in key or "cudaMemcpyAsync" in key:
            raw_events.append((key, int(ka.count), 0))
    copy_ops, copied_bytes = _aggregate_copy_bytes_from_events(raw_events)
    return out, copy_ops, copied_bytes


def measure_interleaved_abba_ms(
    fn_a: Callable[..., Any],
    args_a: Sequence[Any],
    fn_b: Callable[..., Any],
    args_b: Sequence[Any],
    *,
    warmup: int = 2,
    rounds: int = 4,
    iters_per_slot: int = 3,
    l2_flush_mb: int = 128,
) -> Dict[str, Any]:
    """Interleaved ABBA cold-L2 CUDA event timing defeating thermal/clock drift."""
    flush_buf = torch.empty(l2_flush_mb * 1024 * 1024 // 4, dtype=torch.int32, device="cuda")
    for _ in range(warmup):
        flush_buf.zero_()
        fn_a(*args_a)
        flush_buf.zero_()
        fn_b(*args_b)
    torch.cuda.synchronize()

    ta: List[float] = []
    tb: List[float] = []
    sched = ["A", "B", "B", "A"] * (rounds // 2) + (["A", "B"] if rounds % 2 else [])
    for arm in sched:
        fn, args, dst = (fn_a, args_a, ta) if arm == "A" else (fn_b, args_b, tb)
        for _ in range(iters_per_slot):
            flush_buf.zero_()
            torch.cuda.synchronize()
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            fn(*args)
            e.record()
            torch.cuda.synchronize()
            dst.append(s.elapsed_time(e))
    del flush_buf
    med_a = float(statistics.median(ta))
    med_b = float(statistics.median(tb))
    return {
        "median_a_ms": round(med_a, 5),
        "median_b_ms": round(med_b, 5),
        "ratio_b_over_a": round(med_b / med_a, 4) if med_a > 0 else float("inf"),
        "speedup_a_over_b": round(med_a / med_b, 4) if med_b > 0 else float("inf"),
        "n_samples_per_arm": len(ta),
    }


def run_sanitizer_command(
    tool: str,
    script_path: str,
    script_args: Sequence[str],
    timeout: int = 180,
) -> Dict[str, Any]:
    """Run NVIDIA compute-sanitizer with PYTORCH_NO_CUDA_MEMORY_CACHING=1 enforced for memcheck."""
    exe = shutil.which("compute-sanitizer")
    if not exe:
        return {"available": False, "tool": tool, "clean": False, "error": "compute-sanitizer not found"}
    env = os.environ.copy()
    if tool == "memcheck":
        env["PYTORCH_NO_CUDA_MEMORY_CACHING"] = "1"
    cmd = [exe, "--tool", tool, "--error-exitcode", "99", sys.executable, "-u", script_path, *script_args]
    t0 = time.perf_counter()
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
        elapsed = time.perf_counter() - t0
        combined = (res.stdout or "") + "\n" + (res.stderr or "")
        summary_lines = [
            ln.strip()
            for ln in combined.splitlines()
            if any(
                tok in ln
                for tok in (
                    "ERROR SUMMARY",
                    "RACECHECK SUMMARY",
                    "SYNCCHECK SUMMARY",
                    "Invalid",
                    "Hazard",
                    "Race",
                    "Uninitialized",
                )
            )
        ]
        detected = res.returncode == 99 or any(
            ("ERROR SUMMARY:" in ln and "0 errors" not in ln)
            or ("RACECHECK SUMMARY:" in ln and "0 hazards" not in ln)
            or ("SYNCCHECK SUMMARY:" in ln and "0 errors" not in ln)
            for ln in summary_lines
        )
        return {
            "available": True,
            "tool": tool,
            "returncode": res.returncode,
            "clean": res.returncode == 0 and not detected,
            "sanitizer_detected_error": detected,
            "elapsed_s": round(elapsed, 2),
            "summary_lines": summary_lines[:10],
        }
    except subprocess.TimeoutExpired:
        return {"available": True, "tool": tool, "returncode": -1, "clean": False, "timeout": True}


class SiliconGate:
    """Two-tier live-silicon serving-contract promotion gate for FlashInfer-Bench."""

    def __init__(
        self,
        config: Optional[GateConfig] = None,
        *,
        empirical_hbm_gbps: Optional[float] = None,
    ) -> None:
        self.cfg = config or GateConfig()
        self.empirical_hbm_gbps = empirical_hbm_gbps
        self._s2_pool: Dict[Tuple[Any, ...], Any] = {}

    def _check_cuda_available(self) -> None:
        if self.cfg.fail_closed_no_cuda and not torch.cuda.is_available():
            raise RuntimeError("FAIL-CLOSED: SiliconGate requires real CUDA silicon.")

    def _call(
        self,
        fn: Callable[..., Any],
        inputs: List[Any],
        *,
        is_dps: bool = False,
        ref_shapes_dtypes: Optional[List[Tuple[Tuple[int, ...], torch.dtype, torch.device]]] = None,
        poison_dps: bool = False,
        sync: bool = True,
    ) -> List[torch.Tensor]:
        if is_dps:
            assert ref_shapes_dtypes is not None
            outs = [torch.empty(sh, dtype=dt, device=dev) for sh, dt, dev in ref_shapes_dtypes]
            if poison_dps:
                poison_dps_outputs(outs)
            with torch.no_grad():
                fn(*inputs, *outs)
            if sync:
                torch.cuda.synchronize()
            return outs
        with torch.no_grad():
            res = fn(*inputs)
        if sync:
            torch.cuda.synchronize()
        return _to_list(res)

    def _get_or_alloc_s2_gqa_decode(self, h_kv: int, d: int, ps: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        key = ("gqa_decode", h_kv, d, ps)
        if key not in self._s2_pool:
            self.clear_s2_pool()
            elems_per_page = ps * h_kv * d
            threshold_page = (1 << 31) // elems_per_page
            num_pages = threshold_page + 2848
            k = torch.full((num_pages, ps, h_kv, d), -0.5, dtype=torch.bfloat16, device="cuda")
            v = torch.full((num_pages, ps, h_kv, d), -5.0, dtype=torch.bfloat16, device="cuda")
            hi = threshold_page + 16
            torch.manual_seed(2026)
            k[hi : hi + 16] = torch.randn(16, ps, h_kv, d, dtype=torch.bfloat16, device="cuda")
            v[hi : hi + 16] = torch.randn(16, ps, h_kv, d, dtype=torch.bfloat16, device="cuda") + 3.0
            self._s2_pool[key] = (k, v, threshold_page)
        return self._s2_pool[key]

    def _get_or_alloc_s2_2d(self, cols: int, dtype: torch.dtype, two_tensors: bool = False) -> Tuple[Any, int]:
        key = ("2d", cols, dtype, two_tensors)
        if key not in self._s2_pool:
            self.clear_s2_pool()
            threshold_rows = (1 << 31) // cols
            rows = threshold_rows + 32
            torch.manual_seed(2026)
            a = torch.zeros((rows, cols), dtype=dtype, device="cuda")
            a[-32:] = torch.randn(32, cols, dtype=dtype, device="cuda") * 0.2 + 0.5
            if two_tensors:
                b = torch.zeros((rows, cols), dtype=dtype, device="cuda")
                b[-32:] = torch.randn(32, cols, dtype=dtype, device="cuda") * 0.2 - 0.3
                self._s2_pool[key] = ((a, b), threshold_rows)
            else:
                self._s2_pool[key] = (a, threshold_rows)
        return self._s2_pool[key]

    def _get_or_alloc_s2_mla_decode(self, d_ckv: int = 512, d_kpe: int = 64) -> Tuple[torch.Tensor, torch.Tensor, int]:
        key = ("mla_decode", d_ckv, d_kpe)
        if key not in self._s2_pool:
            self.clear_s2_pool()
            threshold_page = (1 << 31) // d_ckv
            num_pages = threshold_page + 256
            ckv = torch.full((num_pages, 1, d_ckv), -0.5, dtype=torch.bfloat16, device="cuda")
            kpe = torch.full((num_pages, 1, d_kpe), -0.5, dtype=torch.bfloat16, device="cuda")
            hi = threshold_page + 16
            torch.manual_seed(2026)
            ckv[hi : hi + 16] = torch.randn(16, 1, d_ckv, dtype=torch.bfloat16, device="cuda")
            kpe[hi : hi + 16] = torch.randn(16, 1, d_kpe, dtype=torch.bfloat16, device="cuda")
            self._s2_pool[key] = (ckv, kpe, threshold_page)
        return self._s2_pool[key]

    def clear_s2_pool(self) -> None:
        self._s2_pool.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def evaluate(
        self,
        *,
        solution_name: str,
        op_type: str,
        defn_name: str,
        fn: Callable[..., Any],
        ref_fn: Callable[..., Any],
        std_inputs: List[Any],
        is_dps: bool = False,
        sources: Optional[Dict[str, str]] = None,
        copy_bomb_inputs: Optional[List[Any]] = None,
        prime_inputs: Optional[List[Any]] = None,
        empty_kv_inputs: Optional[List[Any]] = None,
        all_masked_inputs: Optional[List[Any]] = None,
        s2_isolated_fn: Optional[Callable[[], ProbeResult]] = None,
        s5_isolated_fn: Optional[Callable[[], ProbeResult]] = None,
        s7_sanitizer_fn: Optional[Callable[[], ProbeResult]] = None,
        bytes_per_call_est: Optional[int] = None,
    ) -> GateVerdict:
        """Run Fast CI or Full Promotion SiliconGate over a live CUDA kernel."""
        self._check_cuda_available()
        t_all = time.perf_counter()

        static_rep: Optional[StaticAuditReport] = audit_source_static(sources) if sources else None
        atol = self.cfg.moe_atol if op_type == "moe" else self.cfg.atol
        rtol = self.cfg.moe_rtol if op_type == "moe" else self.cfg.rtol

        probes: Dict[str, ProbeResult] = {}
        fast_lat: Dict[str, float] = {}

        # 0. Baseline contiguous parity
        t0 = time.perf_counter()
        with torch.no_grad():
            ref_std = _to_list(ref_fn(*std_inputs))
        torch.cuda.synchronize()
        ref_meta = [(tuple(t.shape), t.dtype, t.device) for t in ref_std]
        try:
            sol_std = self._call(fn, std_inputs, is_dps=is_dps, ref_shapes_dtypes=ref_meta, poison_dps=True)
            cmp_std = _compare_lists(sol_std, ref_std, atol, rtol, self.cfg.required_matched_ratio)
            probes["baseline_contig"] = ProbeResult(
                name="baseline_contig",
                passed=bool(cmp_std["passed"]),
                elapsed_ms=round((time.perf_counter() - t0) * 1e3, 3),
                detail=cmp_std,
            )
        except Exception as e:
            probes["baseline_contig"] = ProbeResult(
                name="baseline_contig",
                passed=False,
                elapsed_ms=round((time.perf_counter() - t0) * 1e3, 3),
                detail={"error": f"{type(e).__name__}: {str(e)[:300]}"},
            )
            return self._finalize(solution_name, defn_name, op_type, probes, fast_lat, t_all, static_rep)

        # 1. S1: Non-contiguous serving layout (+ <=1% KV copy-byte check & ABBA copy-bomb check)
        t0 = time.perf_counter()
        s1_serving_inputs: Optional[List[Any]] = None
        try:
            if op_type == "gqa_paged":
                k5, v5 = make_noncontiguous_view(std_inputs[1], std_inputs[2], "5d_nhd")
                inp5 = list(std_inputs)
                inp5[1], inp5[2] = k5, v5
                s1_serving_inputs = inp5
                kv_pool_bytes = int(std_inputs[1].numel() * std_inputs[1].element_size() + std_inputs[2].numel() * std_inputs[2].element_size())
                sol5, copy_ops_fast, copied_bytes = _profile_copy_bytes(
                    lambda *a: self._call(fn, list(a), is_dps=is_dps, ref_shapes_dtypes=ref_meta), *inp5,
                    elem_bytes_default=int(std_inputs[1].element_size()),
                )
                cmp5 = _compare_lists(sol5, ref_std, atol, rtol)

                kh, vh = make_noncontiguous_view(std_inputs[1], std_inputs[2], "hnd")
                inph = list(std_inputs)
                inph[1], inph[2] = kh, vh
                solh = self._call(fn, inph, is_dps=is_dps, ref_shapes_dtypes=ref_meta)
                cmph = _compare_lists(solh, ref_std, atol, rtol)

                copy_byte_frac = (copied_bytes / kv_pool_bytes) if kv_pool_bytes > 0 else 0.0
                copy_bytes_exceeded = copy_byte_frac > self.cfg.max_kv_copy_byte_fraction
                abba_detail: Dict[str, Any] = {}
                abba_bomb = False
                if self.cfg.tier in ("full_promotion", "deep_sanitizer") and copy_bomb_inputs is not None and (copy_bytes_exceeded or len(copy_ops_fast) > 0):
                    cb_k5, cb_v5 = make_noncontiguous_view(copy_bomb_inputs[1], copy_bomb_inputs[2], "5d_nhd")
                    cb_inp5 = list(copy_bomb_inputs)
                    cb_inp5[1], cb_inp5[2] = cb_k5, cb_v5
                    abba_detail = measure_interleaved_abba_ms(
                        lambda *a: self._call(fn, list(a), is_dps=is_dps, ref_shapes_dtypes=ref_meta, sync=False),
                        copy_bomb_inputs,
                        lambda *a: self._call(fn, list(a), is_dps=is_dps, ref_shapes_dtypes=ref_meta, sync=False),
                        cb_inp5,
                        warmup=self.cfg.abba_warmup,
                        rounds=self.cfg.abba_rounds,
                        iters_per_slot=self.cfg.abba_iters_per_slot,
                        l2_flush_mb=self.cfg.l2_flush_mb,
                    )
                    abba_bomb = abba_detail["ratio_b_over_a"] > self.cfg.copy_bomb_ratio_threshold
                    del cb_k5, cb_v5
                copy_bomb = bool(copy_bytes_exceeded or abba_bomb)

                ms = round((time.perf_counter() - t0) * 1e3, 3)
                fast_lat["S1_noncontig"] = ms
                probes["S1_noncontig"] = ProbeResult(
                    name="S1_noncontig",
                    passed=bool(cmp5["passed"] and cmph["passed"] and not copy_bomb),
                    elapsed_ms=ms,
                    detail={
                        "correctness_5d": cmp5["passed"],
                        "worst_abs_5d": cmp5.get("worst_max_abs"),
                        "correctness_hnd": cmph["passed"],
                        "copy_ops": copy_ops_fast,
                        "copied_bytes": copied_bytes,
                        "kv_pool_bytes": kv_pool_bytes,
                        "copy_bytes_deduplicated": True,
                        "copy_byte_fraction": round(copy_byte_frac, 4),
                        "copy_bytes_exceeded_1pct": copy_bytes_exceeded,
                        "copy_bomb_detected": copy_bomb,
                        "abba": abba_detail,
                    },
                )
            elif op_type == "gqa_ragged":
                kh, vh = make_noncontiguous_view(std_inputs[1], std_inputs[2], "ragged_hnd")
                inph = list(std_inputs)
                inph[1], inph[2] = kh, vh
                s1_serving_inputs = inph
                kv_pool_bytes = int(std_inputs[1].numel() * std_inputs[1].element_size() + std_inputs[2].numel() * std_inputs[2].element_size())
                solh, copy_ops_fast, copied_bytes = _profile_copy_bytes(
                    lambda *a: self._call(fn, list(a), is_dps=is_dps, ref_shapes_dtypes=ref_meta), *inph,
                    elem_bytes_default=int(std_inputs[1].element_size()),
                )
                cmph = _compare_lists(solh, ref_std, atol, rtol)
                copy_byte_frac = (copied_bytes / kv_pool_bytes) if kv_pool_bytes > 0 else 0.0
                copy_bytes_exceeded = copy_byte_frac > self.cfg.max_kv_copy_byte_fraction
                ms = round((time.perf_counter() - t0) * 1e3, 3)
                fast_lat["S1_noncontig"] = ms
                probes["S1_noncontig"] = ProbeResult(
                    "S1_noncontig",
                    bool(cmph["passed"] and not copy_bytes_exceeded),
                    elapsed_ms=ms,
                    detail={
                        "correctness_ragged_hnd": cmph["passed"],
                        "worst_abs_ragged_hnd": cmph.get("worst_max_abs"),
                        "copy_ops": copy_ops_fast,
                        "copied_bytes": copied_bytes,
                        "kv_pool_bytes": kv_pool_bytes,
                        "copy_bytes_deduplicated": True,
                        "copy_byte_fraction": round(copy_byte_frac, 4),
                        "copy_bytes_exceeded_1pct": copy_bytes_exceeded,
                    },
                )
            elif op_type == "mla_paged":
                ckv_nc, _ = make_noncontiguous_view(std_inputs[2], None, "mla_5d")
                inp_nc = list(std_inputs)
                inp_nc[2] = ckv_nc
                s1_serving_inputs = inp_nc
                kv_pool_bytes = int(std_inputs[2].numel() * std_inputs[2].element_size() + std_inputs[3].numel() * std_inputs[3].element_size())
                sol_nc, copy_ops_fast, copied_bytes = _profile_copy_bytes(
                    lambda *a: self._call(fn, list(a), is_dps=is_dps, ref_shapes_dtypes=ref_meta), *inp_nc,
                    elem_bytes_default=int(std_inputs[2].element_size()),
                )
                cmp_nc = _compare_lists(sol_nc, ref_std, atol, rtol)
                copy_byte_frac = (copied_bytes / kv_pool_bytes) if kv_pool_bytes > 0 else 0.0
                copy_bytes_exceeded = copy_byte_frac > self.cfg.max_kv_copy_byte_fraction
                abba_detail: Dict[str, Any] = {}
                abba_bomb = False
                if self.cfg.tier in ("full_promotion", "deep_sanitizer") and copy_bomb_inputs is not None and (copy_bytes_exceeded or len(copy_ops_fast) > 0):
                    cb_ckv_nc, _ = make_noncontiguous_view(copy_bomb_inputs[2], None, "mla_5d")
                    cb_inp_nc = list(copy_bomb_inputs)
                    cb_inp_nc[2] = cb_ckv_nc
                    abba_detail = measure_interleaved_abba_ms(
                        lambda *a: self._call(fn, list(a), is_dps=is_dps, ref_shapes_dtypes=ref_meta, sync=False),
                        copy_bomb_inputs,
                        lambda *a: self._call(fn, list(a), is_dps=is_dps, ref_shapes_dtypes=ref_meta, sync=False),
                        cb_inp_nc,
                        warmup=self.cfg.abba_warmup,
                        rounds=self.cfg.abba_rounds,
                        iters_per_slot=self.cfg.abba_iters_per_slot,
                        l2_flush_mb=self.cfg.l2_flush_mb,
                    )
                    abba_bomb = abba_detail["ratio_b_over_a"] > self.cfg.copy_bomb_ratio_threshold
                    del cb_ckv_nc
                copy_bomb = bool(copy_bytes_exceeded or abba_bomb)
                ms = round((time.perf_counter() - t0) * 1e3, 3)
                fast_lat["S1_noncontig"] = ms
                probes["S1_noncontig"] = ProbeResult(
                    "S1_noncontig",
                    bool(cmp_nc["passed"] and not copy_bomb),
                    elapsed_ms=ms,
                    detail={
                        "correctness_mla_5d": cmp_nc["passed"],
                        "worst_abs_mla_5d": cmp_nc.get("worst_max_abs"),
                        "copy_ops": copy_ops_fast,
                        "copied_bytes": copied_bytes,
                        "kv_pool_bytes": kv_pool_bytes,
                        "copy_bytes_deduplicated": True,
                        "copy_byte_fraction": round(copy_byte_frac, 4),
                        "copy_bytes_exceeded_1pct": copy_bytes_exceeded,
                        "copy_bomb_detected": copy_bomb,
                        "abba": abba_detail,
                    },
                )
            elif op_type in ("rmsnorm", "gemm"):
                x_nc, _ = make_noncontiguous_view(std_inputs[0], None, "strided_2d")
                inp_nc = list(std_inputs)
                inp_nc[0] = x_nc
                s1_serving_inputs = inp_nc
                sol_nc = self._call(fn, inp_nc, is_dps=is_dps, ref_shapes_dtypes=ref_meta)
                cmp_nc = _compare_lists(sol_nc, ref_std, atol, rtol)
                ms = round((time.perf_counter() - t0) * 1e3, 3)
                fast_lat["S1_noncontig"] = ms
                probes["S1_noncontig"] = ProbeResult("S1_noncontig", bool(cmp_nc["passed"]), elapsed_ms=ms, detail=cmp_nc)
            else:
                probes["S1_noncontig"] = ProbeResult("S1_noncontig", True, skipped=True, detail={"reason": f"fixed layout op {op_type}"})
        except Exception as e:
            ms = round((time.perf_counter() - t0) * 1e3, 3)
            fast_lat["S1_noncontig"] = ms
            probes["S1_noncontig"] = ProbeResult("S1_noncontig", False, elapsed_ms=ms, detail={"error": f"{type(e).__name__}: {str(e)[:300]}"})

        # 2. S3: Empty KV segment + poisoned allocator & poisoned DPS output
        if empty_kv_inputs is not None:
            t0 = time.perf_counter()
            try:
                with torch.no_grad():
                    ref_e = _to_list(ref_fn(*empty_kv_inputs))
                torch.cuda.synchronize()
                ref_e_meta = [(tuple(t.shape), t.dtype, t.device) for t in ref_e]
                # Pre-poison caching allocator with exact output shapes
                poison_bufs = [torch.full_like(rt, 1234.5) for rt in ref_e]
                del poison_bufs
                torch.cuda.synchronize()
                sol_e = self._call(fn, empty_kv_inputs, is_dps=is_dps, ref_shapes_dtypes=ref_e_meta, poison_dps=True)
                cmp_e = _compare_lists(sol_e, ref_e, atol, rtol)
                ms = round((time.perf_counter() - t0) * 1e3, 3)
                fast_lat["S3_empty_kv"] = ms
                probes["S3_empty_kv"] = ProbeResult("S3_empty_kv", bool(cmp_e["passed"]), elapsed_ms=ms, detail=cmp_e)
            except Exception as e:
                ms = round((time.perf_counter() - t0) * 1e3, 3)
                fast_lat["S3_empty_kv"] = ms
                probes["S3_empty_kv"] = ProbeResult("S3_empty_kv", False, elapsed_ms=ms, detail={"error": f"{type(e).__name__}: {str(e)[:300]}"})
        else:
            probes["S3_empty_kv"] = ProbeResult("S3_empty_kv", True, skipped=True, detail={"reason": "not applicable"})

        # 3. S4: Tiny sm_scale=1e-20 + Analytical NaN-free causal all-masked oracle (delta < 0)
        if op_type in ("gqa_paged", "gqa_ragged", "mla_paged"):
            t0 = time.perf_counter()
            try:
                s4_detail: Dict[str, Any] = {}
                ok_s4 = True
                # 3a. tiny sm_scale = 1e-20
                sc_inp = list(std_inputs)
                sc_inp[-1] = 1e-20
                with torch.no_grad():
                    ref_sc = _to_list(ref_fn(*sc_inp))
                sol_sc = self._call(fn, sc_inp, is_dps=is_dps, ref_shapes_dtypes=ref_meta)
                cmp_sc = _compare_lists(sol_sc, ref_sc, atol, rtol)
                s4_detail["tiny_sm_scale_1e20"] = cmp_sc
                ok_s4 = ok_s4 and bool(cmp_sc["passed"])

                # 3b. all-masked causal rows using EXACT analytical oracle (out=0, lse=-inf -> ZERO ref NaN!)
                if all_masked_inputs is not None:
                    if op_type == "gqa_ragged":
                        ro, rl = analytical_causal_prefill_reference(
                            all_masked_inputs[0], all_masked_inputs[1], all_masked_inputs[2],
                            all_masked_inputs[3], all_masked_inputs[4], float(all_masked_inputs[5]),
                            is_paged=False,
                        )
                    elif op_type == "gqa_paged":
                        ro, rl = analytical_causal_prefill_reference(
                            all_masked_inputs[0], all_masked_inputs[1], all_masked_inputs[2],
                            all_masked_inputs[3], all_masked_inputs[4], float(all_masked_inputs[6]),
                            is_paged=True, kv_indices=all_masked_inputs[5],
                        )
                    else:  # mla_paged prefill
                        ro, rl = analytical_causal_prefill_reference(
                            all_masked_inputs[0], all_masked_inputs[2], all_masked_inputs[2],
                            all_masked_inputs[4], all_masked_inputs[5], float(all_masked_inputs[7]),
                            is_paged=True, kv_indices=all_masked_inputs[6],
                            q_pe=all_masked_inputs[1], kpe_cache=all_masked_inputs[3],
                        )
                    ref_m = [ro, rl]
                    ref_m_meta = [(tuple(t.shape), t.dtype, t.device) for t in ref_m]
                    sol_m = self._call(fn, all_masked_inputs, is_dps=is_dps, ref_shapes_dtypes=ref_m_meta, poison_dps=True)
                    cmp_m = _compare_lists(sol_m, ref_m, atol, rtol)
                    s4_detail["all_masked_analytical"] = cmp_m
                    ok_s4 = ok_s4 and bool(cmp_m["passed"])

                ms = round((time.perf_counter() - t0) * 1e3, 3)
                fast_lat["S4_masked_and_scale"] = ms
                probes["S4_masked_and_scale"] = ProbeResult("S4_masked_and_scale", ok_s4, elapsed_ms=ms, detail=s4_detail)
            except Exception as e:
                ms = round((time.perf_counter() - t0) * 1e3, 3)
                fast_lat["S4_masked_and_scale"] = ms
                probes["S4_masked_and_scale"] = ProbeResult("S4_masked_and_scale", False, elapsed_ms=ms, detail={"error": f"{type(e).__name__}: {str(e)[:300]}"})
        else:
            probes["S4_masked_and_scale"] = ProbeResult("S4_masked_and_scale", True, skipped=True, detail={"reason": "non-attention op"})

        # 4. S5: Misaligned contiguous slice (data_ptr % 16 != 0)
        # Contract: silent corruption or GPU hardware fault (CUDA_ERROR_MISALIGNED_ADDRESS / RuntimeError) FAILS;
        # clean host-side input validation raising ValueError("...align...") with zero GPU fault PASSES cleanly.
        t0 = time.perf_counter()
        if s5_isolated_fn is not None:
            pr5 = s5_isolated_fn()
            fast_lat["S5_misaligned"] = pr5.elapsed_ms
            probes["S5_misaligned"] = pr5
        else:
            try:
                mis_inp = [
                    make_misaligned_contiguous_slice(x, 1)
                    if isinstance(x, torch.Tensor) and x.is_floating_point()
                    else x
                    for x in std_inputs
                ]
                sol_m5 = self._call(fn, mis_inp, is_dps=is_dps, ref_shapes_dtypes=ref_meta)
                cmp_m5 = _compare_lists(sol_m5, ref_std, atol, rtol)
                ms = round((time.perf_counter() - t0) * 1e3, 3)
                fast_lat["S5_misaligned"] = ms
                probes["S5_misaligned"] = ProbeResult("S5_misaligned", bool(cmp_m5["passed"]), elapsed_ms=ms, detail=cmp_m5)
            except ValueError as ve:
                msg = str(ve)
                # Confirm GPU context is completely clean (no hardware fault launched)
                cuda_ok = True
                try:
                    torch.cuda.synchronize()
                except Exception:
                    cuda_ok = False
                clean_align_reject = cuda_ok and ("align" in msg.lower())
                ms = round((time.perf_counter() - t0) * 1e3, 3)
                fast_lat["S5_misaligned"] = ms
                probes["S5_misaligned"] = ProbeResult(
                    "S5_misaligned",
                    clean_align_reject,
                    elapsed_ms=ms,
                    detail={
                        "clean_alignment_rejection": clean_align_reject,
                        "cuda_context_clean": cuda_ok,
                        "message": msg[:300],
                    },
                )
            except Exception as e:
                ms = round((time.perf_counter() - t0) * 1e3, 3)
                fast_lat["S5_misaligned"] = ms
                probes["S5_misaligned"] = ProbeResult("S5_misaligned", False, elapsed_ms=ms, detail={"error": f"{type(e).__name__}: {str(e)[:300]}"})

        # 5. S6: Prime non-tile-multiple shapes (strict 1.0 matched ratio!)
        if prime_inputs is not None:
            t0 = time.perf_counter()
            try:
                with torch.no_grad():
                    ref_p = _to_list(ref_fn(*prime_inputs))
                torch.cuda.synchronize()
                ref_p_meta = [(tuple(t.shape), t.dtype, t.device) for t in ref_p]
                sol_p = self._call(fn, prime_inputs, is_dps=is_dps, ref_shapes_dtypes=ref_p_meta, poison_dps=True)
                cmp_p = _compare_lists(sol_p, ref_p, atol, rtol, required_matched_ratio=1.0)
                ms = round((time.perf_counter() - t0) * 1e3, 3)
                fast_lat["S6_prime_tail"] = ms
                probes["S6_prime_tail"] = ProbeResult("S6_prime_tail", bool(cmp_p["passed"]), elapsed_ms=ms, detail=cmp_p)
            except Exception as e:
                ms = round((time.perf_counter() - t0) * 1e3, 3)
                fast_lat["S6_prime_tail"] = ms
                probes["S6_prime_tail"] = ProbeResult("S6_prime_tail", False, elapsed_ms=ms, detail={"error": f"{type(e).__name__}: {str(e)[:300]}"})
        else:
            probes["S6_prime_tail"] = ProbeResult("S6_prime_tail", True, skipped=True, detail={"reason": "no prime inputs"})

        # 6. S8: Hardened CUDA Graph capture + poisoned-output replay verification (strictly locked scope)
        if not self.cfg.enforce_s8_locked_scope_only or _in_s8_locked_scope(defn_name):
            t0 = time.perf_counter()
            try:
                s_stream = torch.cuda.Stream()
                s_stream.wait_stream(torch.cuda.current_stream())
                dps_outs = [torch.empty(sh, dtype=dt, device=dev) for sh, dt, dev in ref_meta] if is_dps else []
                with torch.cuda.stream(s_stream):
                    for _ in range(2):
                        if is_dps:
                            fn(*std_inputs, *dps_outs)
                        else:
                            fn(*std_inputs)
                torch.cuda.current_stream().wait_stream(s_stream)
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with warnings.catch_warnings(record=True) as caught_warn:
                    warnings.simplefilter("always")
                    with torch.cuda.graph(g):
                        if is_dps:
                            fn(*std_inputs, *dps_outs)
                            cap_outs = dps_outs
                        else:
                            cap_outs = _to_list(fn(*std_inputs))
                empty_graph_warn = any("empty" in str(w.message).lower() and "graph" in str(w.message).lower() for w in caught_warn)
                # Poison captured output buffers in-place BEFORE replay so an empty/default-stream graph MUST fail!
                poison_dps_outputs(cap_outs)
                torch.cuda.synchronize()
                g.replay()
                torch.cuda.synchronize()
                replay_cmp = _compare_lists(cap_outs, ref_std, atol, rtol)
                del g
                ms = round((time.perf_counter() - t0) * 1e3, 3)
                fast_lat["S8_cuda_graph"] = ms
                s8_ok = bool((not empty_graph_warn) and replay_cmp["passed"])
                probes["S8_cuda_graph"] = ProbeResult(
                    "S8_cuda_graph",
                    s8_ok,
                    elapsed_ms=ms,
                    detail={
                        "capturable": not empty_graph_warn,
                        "empty_graph_warning": empty_graph_warn,
                        "replay_parity_passed": replay_cmp["passed"],
                        "replay_worst_max_abs": replay_cmp.get("worst_max_abs"),
                    },
                )
            except Exception as e:
                torch.cuda.synchronize()
                ms = round((time.perf_counter() - t0) * 1e3, 3)
                fast_lat["S8_cuda_graph"] = ms
                probes["S8_cuda_graph"] = ProbeResult(
                    "S8_cuda_graph",
                    False,
                    elapsed_ms=ms,
                    detail={"capturable": False, "error": f"{type(e).__name__}: {str(e)[:300]}"},
                )
        else:
            probes["S8_cuda_graph"] = ProbeResult("S8_cuda_graph", True, skipped=True, detail={"reason": "outside locked S8 decode/norm/GEMM scope"})

        # 7. Full Promotion Tier: S2 (> 4.0 GiB / > 2^31 elements int32 overflow) + contracted interleaved ABBA cold-L2 roofline
        cold_ms: Optional[float] = None
        roof_pct: Optional[float] = None
        if self.cfg.tier in ("full_promotion", "deep_sanitizer"):
            if s2_isolated_fn is not None:
                probes["S2_int32_overflow"] = s2_isolated_fn()
            else:
                probes["S2_int32_overflow"] = self._run_inline_s2(op_type, defn_name, fn, std_inputs, is_dps, atol, rtol)

            # Contracted interleaved ABBA cold-L2 measurement on serving layout (non-contiguous vs contiguous)
            dps_outs = [torch.empty(sh, dtype=dt, device=dev) for sh, dt, dev in ref_meta] if is_dps else []
            def _run_arm(*a: Any) -> Any:
                if is_dps:
                    return fn(*a, *dps_outs)
                return fn(*a)

            arm_b_inputs = s1_serving_inputs if s1_serving_inputs is not None else std_inputs
            abba_promo = measure_interleaved_abba_ms(
                _run_arm, std_inputs, _run_arm, arm_b_inputs,
                warmup=self.cfg.abba_warmup,
                rounds=self.cfg.abba_rounds,
                iters_per_slot=self.cfg.abba_iters_per_slot,
                l2_flush_mb=self.cfg.l2_flush_mb,
            )
            cold_ms = abba_promo["median_b_ms"]
            if bytes_per_call_est and self.empirical_hbm_gbps and cold_ms > 0:
                achieved_gbps = (bytes_per_call_est / 1e9) / (cold_ms / 1e3)
                roof_pct = round(100.0 * achieved_gbps / self.empirical_hbm_gbps, 2)
            probes["full_promo_abba_cold_l2"] = ProbeResult(
                "full_promo_abba_cold_l2", True, elapsed_ms=0.0, detail={"abba": abba_promo, "roofline_pct": roof_pct}
            )

        if s7_sanitizer_fn is not None:
            probes["S7_sanitizer"] = s7_sanitizer_fn()

        return self._finalize(solution_name, defn_name, op_type, probes, fast_lat, t_all, static_rep, cold_ms, roof_pct)

    def _run_inline_s2(
        self,
        op_type: str,
        defn_name: str,
        fn: Callable[..., Any],
        std_inputs: List[Any],
        is_dps: bool,
        atol: float,
        rtol: float,
    ) -> ProbeResult:
        t0 = time.perf_counter()
        vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if vram_gib < self.cfg.s2_min_vram_gib:
            return ProbeResult("S2_int32_overflow", True, skipped=True, detail={"reason": f"VRAM {vram_gib:.1f} GiB < {self.cfg.s2_min_vram_gib} GiB"})
        try:
            if op_type == "gqa_paged" and "decode" in defn_name:
                h_kv = int(std_inputs[1].shape[2])
                d = int(std_inputs[1].shape[3])
                ps = int(std_inputs[1].shape[1])
                has_last_page_len = (ps > 1) or ("ps64" in defn_name) or (len(std_inputs) >= 7)
                k, v, thr = self._get_or_alloc_s2_gqa_decode(h_kv, d, ps)
                hi = thr + 16
                bsz = min(2, int(std_inputs[0].shape[0]))
                q = std_inputs[0][:bsz]
                indptr = torch.arange(0, bsz + 1, dtype=torch.int32, device="cuda") * 8
                indices = torch.arange(hi, hi + bsz * 8, dtype=torch.int32, device="cuda")
                sm = float(std_inputs[-1])
                ks = k[hi : hi + bsz * 8].reshape(bsz * 8 * ps, h_kv, d).float()
                vs = v[hi : hi + bsz * 8].reshape(bsz * 8 * ps, h_kv, d).float()
                qf = q.float()
                gqa = q.shape[1] // h_kv
                ref_o = torch.zeros_like(q)
                ref_l = torch.empty((bsz, q.shape[1]), dtype=torch.float32, device="cuda")
                for b in range(bsz):
                    tok_per_b = 8 * ps
                    ke = ks[b * tok_per_b : (b + 1) * tok_per_b].permute(1, 0, 2).repeat_interleave(gqa, dim=0)
                    ve = vs[b * tok_per_b : (b + 1) * tok_per_b].permute(1, 0, 2).repeat_interleave(gqa, dim=0)
                    lg = torch.bmm(qf[b].unsqueeze(1), ke.transpose(1, 2)).squeeze(1) * sm
                    ref_l[b] = torch.logsumexp(lg, dim=-1) / math.log(2.0)
                    ref_o[b] = torch.bmm(torch.softmax(lg, dim=-1).unsqueeze(1), ve).squeeze(1).to(q.dtype)
                meta = [(tuple(ref_o.shape), ref_o.dtype, ref_o.device), (tuple(ref_l.shape), ref_l.dtype, ref_l.device)]
                if has_last_page_len:
                    last_page_len = torch.full((bsz,), ps, dtype=torch.int32, device="cuda")
                    call_args = [q, k, v, indptr, indices, last_page_len, sm]
                else:
                    call_args = [q, k, v, indptr, indices, sm]
                sol = self._call(fn, call_args, is_dps=is_dps, ref_shapes_dtypes=meta)
                cmp_res = _compare_lists(sol, [ref_o, ref_l], atol, rtol)
                return ProbeResult("S2_int32_overflow", bool(cmp_res["passed"]), elapsed_ms=round((time.perf_counter() - t0) * 1e3, 3), detail=cmp_res)
            if op_type == "gqa_paged" and "prefill" in defn_name:
                h_kv = int(std_inputs[1].shape[2])
                d = int(std_inputs[1].shape[3])
                ps = int(std_inputs[1].shape[1])
                k, v, thr = self._get_or_alloc_s2_gqa_decode(h_kv, d, ps)
                hi = thr + 16
                q = std_inputs[0][:8]
                qo_indptr = torch.tensor([0, 4, 8], dtype=torch.int32, device="cuda")
                kv_indptr = torch.tensor([0, 8, 16], dtype=torch.int32, device="cuda")
                kv_indices = torch.arange(hi, hi + 16, dtype=torch.int32, device="cuda")
                sm = float(std_inputs[6])
                ro, rl = analytical_causal_prefill_reference(
                    q, k[hi : hi + 16], v[hi : hi + 16], qo_indptr, kv_indptr, sm,
                    is_paged=True, kv_indices=torch.arange(16, dtype=torch.int32, device="cuda"),
                )
                meta = [(tuple(ro.shape), ro.dtype, ro.device), (tuple(rl.shape), rl.dtype, rl.device)]
                sol = self._call(fn, [q, k, v, qo_indptr, kv_indptr, kv_indices, sm], is_dps=is_dps, ref_shapes_dtypes=meta)
                cmp_res = _compare_lists(sol, [ro, rl], atol, rtol)
                return ProbeResult("S2_int32_overflow", bool(cmp_res["passed"]), elapsed_ms=round((time.perf_counter() - t0) * 1e3, 3), detail=cmp_res)
            if op_type == "mla_paged" and "decode" in defn_name:
                d_ckv = int(std_inputs[2].shape[2])
                d_kpe = int(std_inputs[3].shape[2])
                ckv, kpe, thr = self._get_or_alloc_s2_mla_decode(d_ckv, d_kpe)
                hi = thr + 16
                qn = std_inputs[0][:2]
                qp = std_inputs[1][:2]
                indptr = torch.tensor([0, 8, 16], dtype=torch.int32, device="cuda")
                indices = torch.arange(hi, hi + 16, dtype=torch.int32, device="cuda")
                sm = float(std_inputs[6])
                ref_o = torch.zeros_like(qn)
                ref_l = torch.empty((2, qn.shape[1]), dtype=torch.float32, device="cuda")
                for b in range(2):
                    ck = ckv[hi + b * 8 : hi + (b + 1) * 8, 0].float()
                    kp = kpe[hi + b * 8 : hi + (b + 1) * 8, 0].float()
                    lg = (qn[b].float() @ ck.T + qp[b].float() @ kp.T) * sm
                    ref_l[b] = torch.logsumexp(lg, dim=-1) / math.log(2.0)
                    ref_o[b] = (torch.softmax(lg, dim=-1) @ ck).to(qn.dtype)
                meta = [(tuple(ref_o.shape), ref_o.dtype, ref_o.device), (tuple(ref_l.shape), ref_l.dtype, ref_l.device)]
                sol = self._call(fn, [qn, qp, ckv, kpe, indptr, indices, sm], is_dps=is_dps, ref_shapes_dtypes=meta)
                cmp_res = _compare_lists(sol, [ref_o, ref_l], atol, rtol)
                return ProbeResult("S2_int32_overflow", bool(cmp_res["passed"]), elapsed_ms=round((time.perf_counter() - t0) * 1e3, 3), detail=cmp_res)
            if op_type == "rmsnorm" and int(std_inputs[0].shape[1]) >= 2048:
                h = int(std_inputs[0].shape[1])
                is_fused = "fused_add" in defn_name
                tensors, thr = self._get_or_alloc_s2_2d(h, std_inputs[0].dtype, two_tensors=is_fused)
                w = std_inputs[-1]
                if is_fused:
                    hs, rs = tensors
                    x_tail = hs[-32:].float() + rs[-32:].float()
                    inp = [hs, rs, w]
                else:
                    hs = tensors
                    x_tail = hs[-32:].float()
                    inp = [hs, w]
                inv_rms = torch.rsqrt(x_tail.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                ref_tail = (x_tail * inv_rms * w.float()).to(hs.dtype)
                meta = [(tuple(hs.shape), hs.dtype, hs.device)]
                sol = self._call(fn, inp, is_dps=is_dps, ref_shapes_dtypes=meta)
                st = shared_nonfinite_error_stats(sol[0][-32:], ref_tail, atol=atol, rtol=rtol)
                return ProbeResult("S2_int32_overflow", bool(st["passed"]), elapsed_ms=round((time.perf_counter() - t0) * 1e3, 3), detail=st)
            if op_type == "gemm" and int(std_inputs[0].shape[1]) >= 4096:
                k_val = int(std_inputs[0].shape[1])
                a, thr = self._get_or_alloc_s2_2d(k_val, std_inputs[0].dtype, two_tensors=False)
                b = std_inputs[1]
                ref_tail = torch.matmul(a[-32:].float(), b.float().T).to(a.dtype)
                meta = [((a.shape[0], b.shape[0]), a.dtype, a.device)]
                sol = self._call(fn, [a, b], is_dps=is_dps, ref_shapes_dtypes=meta)
                st = shared_nonfinite_error_stats(sol[0][-32:], ref_tail, atol=atol, rtol=rtol)
                return ProbeResult("S2_int32_overflow", bool(st["passed"]), elapsed_ms=round((time.perf_counter() - t0) * 1e3, 3), detail=st)
            return ProbeResult("S2_int32_overflow", True, skipped=True, detail={"reason": f"S2 not sized for {op_type}/{defn_name}"})
        except Exception as e:
            return ProbeResult("S2_int32_overflow", False, elapsed_ms=round((time.perf_counter() - t0) * 1e3, 3), detail={"error": f"{type(e).__name__}: {str(e)[:300]}"})

    def _finalize(
        self,
        solution_name: str,
        defn_name: str,
        op_type: str,
        probes: Dict[str, ProbeResult],
        fast_lat: Dict[str, float],
        t_all: float,
        static_rep: Optional[StaticAuditReport],
        cold_ms: Optional[float] = None,
        roof_pct: Optional[float] = None,
    ) -> GateVerdict:
        failed = [k for k, v in probes.items() if (not v.skipped and not v.passed)]
        return GateVerdict(
            solution_name=solution_name,
            definition_name=defn_name,
            op_type=op_type,
            tier=self.cfg.tier,
            passed=len(failed) == 0,
            failed_probes=failed,
            probes={k: v.to_dict() for k, v in probes.items()},
            total_elapsed_s=round(time.perf_counter() - t_all, 4),
            fast_ci_probe_latencies_ms=fast_lat,
            cold_l2_median_ms=cold_ms,
            roofline_pct=roof_pct,
            static_advisory=static_rep.to_dict() if static_rep else None,
        )
