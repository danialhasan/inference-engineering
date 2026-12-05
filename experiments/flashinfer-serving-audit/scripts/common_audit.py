"""Common live-silicon audit utilities for RT-07 (FlashInfer-Bench Serving-Handoff Audit).

All GPU probes enforce fail-closed real CUDA execution via _require_real_cuda().
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
import traceback
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _require_real_cuda() -> Dict[str, Any]:
    """Fail closed unless running on real NVIDIA CUDA silicon."""
    if not torch.cuda.is_available():
        raise RuntimeError("FAIL-CLOSED: Real CUDA GPU is required; torch.cuda.is_available() is False.")
    dev_idx = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(dev_idx)
    # Run a trivial real CUDA op to confirm context health
    x = torch.ones(16, device="cuda", dtype=torch.float32)
    y = (x + 1.0).sum().item()
    torch.cuda.synchronize()
    if abs(y - 32.0) > 1e-6:
        raise RuntimeError(f"FAIL-CLOSED: CUDA sanity check failed (got {y}, expected 32.0)")

    driver_version = "unknown"
    nvidia_smi_line = ""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,compute_cap",
                "--format=csv,noheader",
            ],
            text=True,
            timeout=10,
        ).strip()
        nvidia_smi_line = out.splitlines()[0] if out else ""
        parts = [p.strip() for p in nvidia_smi_line.split(",")]
        if len(parts) >= 2:
            driver_version = parts[1]
    except Exception:
        pass

    triton_ver = None
    try:
        import triton
        triton_ver = getattr(triton, "__version__", "installed")
    except Exception:
        pass

    flashinfer_ver = None
    try:
        import flashinfer
        flashinfer_ver = getattr(flashinfer, "__version__", "installed")
    except Exception:
        pass

    fib_ver = None
    try:
        import flashinfer_bench
        fib_ver = getattr(flashinfer_bench, "__version__", "installed")
    except Exception:
        pass

    cupti_ver = None
    try:
        from importlib.metadata import version as pkg_ver
        cupti_ver = pkg_ver("cupti-python")
    except Exception:
        pass

    sanitizer_path = shutil.which("compute-sanitizer")
    nvcc_path = shutil.which("nvcc")

    return {
        "timestamp_utc": utc_now(),
        "hostname": platform.node(),
        "gpu_name": props.name,
        "sm_major": int(props.major),
        "sm_minor": int(props.minor),
        "sm_tag": f"sm_{props.major}{props.minor}",
        "total_vram_bytes": int(props.total_memory),
        "total_vram_gib": round(props.total_memory / (1024**3), 2),
        "l2_cache_bytes": int(getattr(props, "L2_cache_size", 0)),
        "driver_version": driver_version,
        "nvidia_smi": nvidia_smi_line,
        "torch_version": torch.__version__,
        "cuda_runtime_version": torch.version.cuda,
        "triton_version": triton_ver,
        "flashinfer_version": flashinfer_ver,
        "flashinfer_bench_version": fib_ver,
        "cupti_python_version": cupti_ver,
        "compute_sanitizer_path": sanitizer_path,
        "nvcc_path": nvcc_path,
    }


def measure_empirical_hbm_gbps(nbytes: int = 256 * 1024 * 1024, warmup: int = 5, iters: int = 20) -> float:
    """Measure empirical device-to-device HBM copy bandwidth (GB/s) on live GPU."""
    n_elems = nbytes // 4
    src = torch.empty(n_elems, dtype=torch.float32, device="cuda")
    dst = torch.empty(n_elems, dtype=torch.float32, device="cuda")
    src.fill_(1.0)
    for _ in range(warmup):
        dst.copy_(src)
    torch.cuda.synchronize()
    times_ms = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        dst.copy_(src)
        e.record()
        torch.cuda.synchronize()
        times_ms.append(s.elapsed_time(e))
    med_ms = sorted(times_ms)[len(times_ms) // 2]
    # Read + write = 2 * nbytes
    gbps = (2.0 * nbytes / 1e9) / (med_ms / 1e3)
    del src, dst
    torch.cuda.empty_cache()
    return float(gbps)


def make_noncontiguous_kv(
    k_cache: torch.Tensor, v_cache: torch.Tensor, mode: str
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build exact FlashInfer integration non-contiguous KV views matching common.py:53-77.

    k_cache, v_cache input shape:
      - paged: [num_pages, page_size, num_kv_heads, head_dim]
      - ragged: [total_kv, num_kv_heads, head_dim]
    """
    if mode == "5d_nhd":
        assert k_cache.dim() == 4 and v_cache.dim() == 4
        p, s, h, d = k_cache.shape
        buf = torch.empty((p, 2, s, h, d), dtype=k_cache.dtype, device=k_cache.device)
        buf[:, 0].copy_(k_cache)
        buf[:, 1].copy_(v_cache)
        k_view = buf[:, 0]
        v_view = buf[:, 1]
        assert not k_view.is_contiguous() or p <= 1
        return k_view, v_view
    elif mode == "hnd":
        assert k_cache.dim() == 4 and v_cache.dim() == 4
        # HND storage: [P, H, S, D], then permute(0, 2, 1, 3) -> [P, S, H, D]
        # Note: if S == 1, permute(0, 2, 1, 3) of [P, H, 1, D] has stride (H*D, D, D, 1)
        # which PyTorch still considers contiguous! To faithfully test HND non-contiguous
        # views at ps=1 OR ps>1, also support 5D HND [P, 2, H, S, D] -> x[:, 0].permute(0,2,1,3).
        p, s, h, d = k_cache.shape
        buf = torch.empty((p, 2, h, s, d), dtype=k_cache.dtype, device=k_cache.device)
        buf[:, 0].copy_(k_cache.permute(0, 2, 1, 3))
        buf[:, 1].copy_(v_cache.permute(0, 2, 1, 3))
        k_view = buf[:, 0].permute(0, 2, 1, 3)
        v_view = buf[:, 1].permute(0, 2, 1, 3)
        return k_view, v_view
    elif mode == "ragged_hnd":
        assert k_cache.dim() == 3 and v_cache.dim() == 3
        # HND ragged: [H, N, D] contiguous -> permute(1, 0, 2) -> [N, H, D] non-contiguous
        k_hnd = k_cache.permute(1, 0, 2).contiguous()
        v_hnd = v_cache.permute(1, 0, 2).contiguous()
        return k_hnd.permute(1, 0, 2), v_hnd.permute(1, 0, 2)
    elif mode == "strided_2d":
        # Non-contiguous 2D row view (stride(0) = 2 * cols)
        assert k_cache.dim() == 2
        r, c = k_cache.shape
        buf = torch.empty((r, 2, c), dtype=k_cache.dtype, device=k_cache.device)
        buf[:, 0].copy_(k_cache)
        buf[:, 1].normal_()
        return buf[:, 0], v_cache
    else:
        raise ValueError(f"Unknown non-contiguous mode: {mode}")


def make_misaligned_contiguous_slice(tensor: torch.Tensor, elem_shift: int = 1) -> torch.Tensor:
    """Create a strictly contiguous view with identical shape/dtype whose data_ptr() % 16 != 0."""
    numel = tensor.numel()
    flat = torch.empty(numel + elem_shift + 16, dtype=tensor.dtype, device=tensor.device)
    flat.fill_(0)
    # Find smallest shift >= elem_shift whose byte address is NOT 16-byte aligned
    chosen_shift = elem_shift
    bpe = tensor.element_size()
    base_ptr = flat.data_ptr()
    for s in range(elem_shift, elem_shift + 16):
        if (base_ptr + s * bpe) % 16 != 0:
            chosen_shift = s
            break
    sliced = flat[chosen_shift : chosen_shift + numel].view(tensor.shape)
    sliced.copy_(tensor)
    assert sliced.is_contiguous(), "Misaligned slice must remain contiguous"
    assert sliced.data_ptr() % 16 != 0, f"Expected misaligned ptr, got {sliced.data_ptr() % 16}"
    return sliced


def shared_nonfinite_error_stats(
    output: torch.Tensor,
    reference: torch.Tensor,
    atol: float = 1e-2,
    rtol: float = 1e-2,
    required_matched_ratio: float = 1.0,
) -> Dict[str, Any]:
    """Compare output vs reference while properly matching shared -inf/+inf sentinels.

    Unlike stock DefaultEvaluator (which rejects any -inf in output even when reference is -inf
    and fails to flag reference NaN), this oracle:
      1. Flags reference NaN as reference_invalid.
      2. Treats shared same-sign infinities (-inf == -inf, +inf == +inf) as exact matches.
      3. Rejects any NaN in output or mismatched infinity.
      4. Checks finite elements with (abs_error > atol) & (rel_error > rtol).
    """
    if tuple(output.shape) != tuple(reference.shape):
        return {
            "passed": False,
            "reason": f"shape_mismatch: {tuple(output.shape)} != {tuple(reference.shape)}",
            "max_abs": float("inf"),
            "max_rel": float("inf"),
            "matched_ratio": 0.0,
        }
    if output.dtype != reference.dtype:
        return {
            "passed": False,
            "reason": f"dtype_mismatch: {output.dtype} != {reference.dtype}",
            "max_abs": float("inf"),
            "max_rel": float("inf"),
            "matched_ratio": 0.0,
        }

    x = output.to(torch.float32)
    y = reference.to(torch.float32)

    if torch.isnan(y).any().item():
        return {
            "passed": False,
            "reason": "reference_contains_nan",
            "max_abs": float("nan"),
            "max_rel": float("nan"),
            "matched_ratio": 0.0,
        }
    if torch.isnan(x).any().item():
        return {
            "passed": False,
            "reason": "output_contains_nan",
            "max_abs": float("nan"),
            "max_rel": float("nan"),
            "matched_ratio": 0.0,
        }

    shared_inf = torch.isinf(x) & torch.isinf(y) & (torch.signbit(x) == torch.signbit(y))
    finite_both = torch.isfinite(x) & torch.isfinite(y)
    bad_nonfinite = (~shared_inf) & (~finite_both)

    total = x.numel()
    if total == 0:
        return {"passed": True, "reason": "ok_empty", "max_abs": 0.0, "max_rel": 0.0, "matched_ratio": 1.0}

    eps = 1e-8
    abs_err = torch.zeros_like(x)
    rel_err = torch.zeros_like(x)
    if finite_both.any().item():
        abs_err[finite_both] = torch.abs(x[finite_both] - y[finite_both])
        rel_err[finite_both] = abs_err[finite_both] / (torch.abs(y[finite_both]) + eps)

    exceeds = bad_nonfinite | (finite_both & (abs_err > atol) & (rel_err > rtol))
    exceeds_cnt = int(exceeds.sum().item())
    matched_ratio = max(0.0, min(1.0, 1.0 - exceeds_cnt / float(total)))
    max_abs = float(abs_err[finite_both].max().item()) if finite_both.any().item() else 0.0
    max_rel = float(rel_err[finite_both].max().item()) if finite_both.any().item() else 0.0
    if bad_nonfinite.any().item():
        max_abs = float("inf")
        max_rel = float("inf")

    passed = matched_ratio >= required_matched_ratio and not bad_nonfinite.any().item()
    reason = "ok" if passed else (
        "nonfinite_mismatch" if bad_nonfinite.any().item() else f"numerical_mismatch(matched={matched_ratio:.6f})"
    )
    return {
        "passed": passed,
        "reason": reason,
        "max_abs": max_abs,
        "max_rel": max_rel,
        "matched_ratio": matched_ratio,
        "exceeds_count": exceeds_cnt,
        "total_elements": total,
        "shared_inf_count": int(shared_inf.sum().item()),
    }


def profile_cuda_window(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Tuple[Any, Dict[str, Any]]:
    """Capture Layer B device-level CUDA kernel names and memcpy telemetry via torch.profiler."""
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ],
        record_shapes=False,
    ) as prof:
        out = fn(*args, **kwargs)
        torch.cuda.synchronize()
    wall_ms = (time.perf_counter() - t0) * 1e3

    kernel_names: List[str] = []
    dtod_bytes = 0
    dtoh_bytes = 0
    htod_bytes = 0
    total_cuda_us = 0.0

    for evt in prof.events():
        if getattr(evt, "device_type", None) == torch.autograd.DeviceType.CUDA:
            name = evt.name or ""
            low = name.lower()
            if "memcpy" in low or "memset" in low:
                # Try reading bytes if present or record name
                nbytes = int(getattr(evt, "bytes", 0) or 0)
                if "dtod" in low:
                    dtod_bytes += nbytes
                elif "dtoh" in low:
                    dtoh_bytes += nbytes
                elif "htod" in low:
                    htod_bytes += nbytes
            else:
                if name and name not in kernel_names:
                    kernel_names.append(name)
            total_cuda_us += float(getattr(evt, "device_time_total", 0.0) or getattr(evt, "cuda_time_total", 0.0) or 0.0)

    # Also detect PyTorch copy_ / contiguous allocations via CPU op names (since profiler CUDA memcpy
    # sometimes reports bytes=0 for Triton/PyTorch vectorized_elementwise copy kernels!)
    copy_ops: List[str] = []
    for ka in prof.key_averages():
        kname = ka.key
        if kname in ("aten::copy_", "aten::contiguous", "aten::clone", "aten::_to_copy"):
            copy_ops.append(f"{kname}x{ka.count}")

    return out, {
        "wall_ms": round(wall_ms, 4),
        "total_cuda_ms": round(total_cuda_us / 1e3, 4),
        "cuda_kernel_names": kernel_names[:30],
        "num_unique_cuda_kernels": len(kernel_names),
        "dtod_memcpy_bytes": dtod_bytes,
        "dtoh_memcpy_bytes": dtoh_bytes,
        "htod_memcpy_bytes": htod_bytes,
        "cpu_copy_ops": copy_ops,
    }


def bench_cold_l2_ms(
    fn: Callable[..., Any],
    args: Sequence[Any],
    warmup: int = 5,
    iters: int = 20,
    l2_flush_mb: int = 128,
) -> float:
    """Measure median cold-L2 CUDA event latency (ms) with 2x L2 flush buffer."""
    flush_buf = torch.empty(l2_flush_mb * 1024 * 1024 // 4, dtype=torch.int32, device="cuda")
    for _ in range(warmup):
        flush_buf.zero_()
        fn(*args)
    torch.cuda.synchronize()

    times = []
    for _ in range(iters):
        flush_buf.zero_()
        torch.cuda.synchronize()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn(*args)
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    del flush_buf
    times.sort()
    return float(times[len(times) // 2])


def measure_interleaved_abba_ms(
    fn_a: Callable[..., Any],
    args_a: Sequence[Any],
    fn_b: Callable[..., Any],
    args_b: Sequence[Any],
    warmup: int = 3,
    rounds: int = 4,
    iters_per_slot: int = 5,
    l2_flush_mb: int = 128,
) -> Dict[str, Any]:
    """Interleaved ABBA/BAAB cold-L2 latency comparison defeating thermal/clock drift."""
    flush_buf = torch.empty(l2_flush_mb * 1024 * 1024 // 4, dtype=torch.int32, device="cuda")
    for _ in range(warmup):
        flush_buf.zero_()
        fn_a(*args_a)
        flush_buf.zero_()
        fn_b(*args_b)
    torch.cuda.synchronize()

    times_a: List[float] = []
    times_b: List[float] = []
    schedule = ["A", "B", "B", "A"] * (rounds // 2) + (["A", "B"] if rounds % 2 else [])

    for arm in schedule:
        fn, args, dst = (fn_a, args_a, times_a) if arm == "A" else (fn_b, args_b, times_b)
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
    times_a.sort()
    times_b.sort()
    med_a = times_a[len(times_a) // 2]
    med_b = times_b[len(times_b) // 2]
    return {
        "median_a_ms": round(med_a, 5),
        "median_b_ms": round(med_b, 5),
        "speedup_a_over_b": round(med_a / med_b, 4) if med_b > 0 else float("inf"),
        "ratio_b_over_a": round(med_b / med_a, 4) if med_a > 0 else float("inf"),
        "n_samples_per_arm": len(times_a),
    }


def test_cuda_graph_capture(fn: Callable[..., Any], args: Sequence[Any]) -> Dict[str, Any]:
    """Test whether fn(*args) can be captured cleanly inside a CUDA Graph."""
    try:
        # Warmup on side stream per PyTorch CUDAGraph rules
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                fn(*args)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = fn(*args)
        g.replay()
        torch.cuda.synchronize()
        del g, out
        return {"capturable": True, "error": None}
    except Exception as e:
        torch.cuda.synchronize()
        return {"capturable": False, "error": f"{type(e).__name__}: {str(e)[:300]}"}


def run_compute_sanitizer(
    tool: str,
    script_path: str,
    script_args: Sequence[str],
    timeout: int = 180,
) -> Dict[str, Any]:
    """Run NVIDIA compute-sanitizer on a child python script and return structured verdict."""
    exe = shutil.which("compute-sanitizer")
    if not exe:
        return {"available": False, "tool": tool, "error": "compute-sanitizer not found"}
    cmd = [
        exe,
        "--tool",
        tool,
        "--error-exitcode",
        "99",
        sys.executable,
        "-u",
        script_path,
        *script_args,
    ]
    t0 = time.perf_counter()
    env = os.environ.copy()
    if tool == "memcheck":
        # Disable PyTorch's 2 MiB slab pooling so cudaMalloc() matches exact tensor byte bounds
        # and memcheck catches even 1-element OOB stores past any PyTorch tensor!
        env["PYTORCH_NO_CUDA_MEMORY_CACHING"] = "1"
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
        elapsed = time.perf_counter() - t0
        combined = (res.stdout or "") + "\n" + (res.stderr or "")
        # Extract ERROR SUMMARY line if present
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
            "stderr_tail": (res.stderr or "").splitlines()[-10:],
        }
    except subprocess.TimeoutExpired:
        return {
            "available": True,
            "tool": tool,
            "returncode": -1,
            "clean": False,
            "sanitizer_detected_error": False,
            "timeout": True,
            "elapsed_s": timeout,
        }


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    """Exact Clopper-Pearson binomial confidence interval using pure math / scipy fallback."""
    if n == 0:
        return (0.0, 1.0)
    try:
        from scipy.stats import beta as beta_dist
        lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
        hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
        return (round(lo, 4), round(hi, 4))
    except Exception:
        # Wilson fallback if scipy unavailable
        p = k / n
        z = 1.959963984540054
        denom = 1.0 + z * z / n
        center = (p + z * z / (2.0 * n)) / denom
        half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
        return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def write_json_receipt(path: str | Path, data: Dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, indent=2, default=str)
    p.write_text(text)
    print(f"[receipt] wrote {p} ({len(text):,} bytes, sha256={sha256_str(text)[:16]})", flush=True)
