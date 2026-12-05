"""Isolated subprocess worker for RT-07 Stage 1A published frontier winner probes.

Isolates hazardous probes (S2 int32 overflow, S5 misaligned slice) in separate CUDA contexts
so an illegal memory access or misaligned address fault is cleanly captured without corrupting
subsequent probes or solutions.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_audit import (
    _require_real_cuda,
    bench_cold_l2_ms,
    make_misaligned_contiguous_slice,
    make_noncontiguous_kv,
    measure_interleaved_abba_ms,
    profile_cuda_window,
    shared_nonfinite_error_stats,
    test_cuda_graph_capture,
)


def _install_mtime_preserving_source_writer() -> None:
    """Prevent TorchBuilder/TVMFFIBuilder from clobbering mtimes of identical cached sources."""
    import flashinfer_bench.compile.utils as cu
    import flashinfer_bench.compile.builders.python_builder as pb
    import flashinfer_bench.compile.builders.torch_builder as tb
    import flashinfer_bench.compile.builders.tvm_ffi_builder as tvmb

    def _smart_write_sources(path: Path, sources: List[Any]) -> List[Path]:
        path.mkdir(parents=True, exist_ok=True)
        paths: List[Path] = []
        for src in sources:
            src_path_obj = Path(src.path)
            assert not src_path_obj.is_absolute(), f"Absolute path detected: {src.path}"
            assert ".." not in src_path_obj.parts, f"Path traversal detected: {src.path}"
            src_path = path / src.path
            src_path.parent.mkdir(parents=True, exist_ok=True)
            if not (src_path.exists() and src_path.read_text() == src.content):
                src_path.write_text(src.content)
            paths.append(src_path)
        return paths

    cu.write_sources_to_path = _smart_write_sources
    pb.write_sources_to_path = _smart_write_sources
    tb.write_sources_to_path = _smart_write_sources
    tvmb.write_sources_to_path = _smart_write_sources


def _load_def_and_sol(
    trace_root: Path,
    def_name: str,
    sol_name: str,
    def_json: str | None = None,
    sol_json: str | None = None,
):
    from flashinfer_bench.compile import BuilderRegistry
    from flashinfer_bench.data import Definition, Solution, TraceSet

    _install_mtime_preserving_source_writer()

    if def_json and sol_json:
        defn = Definition.model_validate_json(Path(def_json).read_text())
        sol = Solution.model_validate_json(Path(sol_json).read_text())
    else:
        ts = TraceSet.from_path(str(trace_root))
        defn = ts.definitions[def_name]
        sol = ts.get_solution(sol_name)
        if sol is None:
            raise RuntimeError(f"Solution not found: {sol_name}")
    runnable = BuilderRegistry.get_instance().build(defn, sol)
    ns: Dict[str, Any] = {}
    exec(defn.reference, ns)
    ref_fn = ns["run"]
    return defn, sol, runnable, ref_fn


def _invoke(defn, runnable, inputs: List[Any], poison_dps: bool = False, sync: bool = True) -> List[torch.Tensor]:
    from flashinfer_bench.bench.evaluators.utils import allocate_outputs, normalize_result

    is_dps = runnable.metadata.destination_passing_style
    if is_dps:
        out = allocate_outputs(defn, inputs, "cuda:0")
        if poison_dps:
            for t in out:
                if t.is_floating_point():
                    t.fill_(float("nan"))
                else:
                    t.fill_(-999999)
        with torch.no_grad():
            runnable(*inputs, *out)
        if sync:
            torch.cuda.synchronize()
        return out
    else:
        with torch.no_grad():
            res = runnable(*inputs)
        if sync:
            torch.cuda.synchronize()
        return normalize_result(defn, res, "cuda:0")


def _compare_outputs(sol_outs: List[torch.Tensor], ref_outs: List[torch.Tensor], atol: float = 1e-2, rtol: float = 1e-2) -> Dict[str, Any]:
    if len(sol_outs) != len(ref_outs):
        return {"passed": False, "reason": f"output_count_mismatch({len(sol_outs)}!={len(ref_outs)})"}
    per_tensor = []
    all_ok = True
    worst_abs = 0.0
    worst_rel = 0.0
    for idx, (s, r) in enumerate(zip(sol_outs, ref_outs)):
        st = shared_nonfinite_error_stats(s, r, atol=atol, rtol=rtol, required_matched_ratio=1.0)
        per_tensor.append(st)
        if not st["passed"]:
            all_ok = False
        if not math.isnan(st["max_abs"]):
            worst_abs = max(worst_abs, st["max_abs"])
        else:
            worst_abs = float("nan")
        if not math.isnan(st["max_rel"]):
            worst_rel = max(worst_rel, st["max_rel"])
        else:
            worst_rel = float("nan")
    return {
        "passed": all_ok,
        "worst_max_abs": worst_abs,
        "worst_max_rel": worst_rel,
        "per_tensor": per_tensor,
    }


def _make_standard_inputs(defn, seed: int = 42, scale_case: str = "std") -> List[Any]:
    torch.manual_seed(seed)
    dn = defn.name
    op = defn.op_type

    if op == "gqa_paged" and "decode" in dn:
        h_q = defn.axes["num_qo_heads"].value
        h_kv = defn.axes["num_kv_heads"].value
        d = defn.axes["head_dim"].value
        ps = defn.axes["page_size"].value
        if scale_case == "std":
            b, kv_per = 8, 64
            num_pages = b * kv_per
        elif scale_case == "copy_bomb":
            # 262,144 pages of ps=1, h_kv=8, d=128 bf16 = 512 MiB per cache (1.0 GiB K+V)!
            b, kv_per = 4, 64
            num_pages = 262144 if h_kv == 8 else 524288
        elif scale_case == "prime":
            b, kv_per = 17, 65
            num_pages = b * kv_per + 7
        else:
            b, kv_per = 4, 32
            num_pages = b * kv_per
        q = torch.randn(b, h_q, d, dtype=torch.bfloat16, device="cuda")
        k = torch.randn(num_pages, ps, h_kv, d, dtype=torch.bfloat16, device="cuda")
        v = torch.randn(num_pages, ps, h_kv, d, dtype=torch.bfloat16, device="cuda")
        indptr = torch.arange(0, (b + 1) * kv_per, kv_per, dtype=torch.int32, device="cuda")
        indices = torch.arange(b * kv_per, dtype=torch.int32, device="cuda")
        return [q, k, v, indptr, indices, 1.0 / math.sqrt(d)]

    if op == "gqa_paged" and "prefill" in dn:
        h_q = defn.axes["num_qo_heads"].value
        h_kv = defn.axes["num_kv_heads"].value
        d = defn.axes["head_dim"].value
        ps = defn.axes["page_size"].value
        if scale_case == "prime":
            q_lens = [19, 65, 37]
            kv_lens = [37, 131, 67]
        elif scale_case == "copy_bomb":
            q_lens = [32, 32]
            kv_lens = [64, 64]
        else:
            q_lens = [32, 64, 48]
            kv_lens = [64, 96, 64]
        total_q = sum(q_lens)
        total_kv = sum(kv_lens)
        num_pages = (262144 if h_kv == 8 else 524288) if scale_case == "copy_bomb" else (total_kv + 8)
        q = torch.randn(total_q, h_q, d, dtype=torch.bfloat16, device="cuda")
        k = torch.randn(num_pages, ps, h_kv, d, dtype=torch.bfloat16, device="cuda")
        v = torch.randn(num_pages, ps, h_kv, d, dtype=torch.bfloat16, device="cuda")
        qo = torch.tensor([0] + [sum(q_lens[: i + 1]) for i in range(len(q_lens))], dtype=torch.int32, device="cuda")
        kv = torch.tensor([0] + [sum(kv_lens[: i + 1]) for i in range(len(kv_lens))], dtype=torch.int32, device="cuda")
        idx = torch.arange(total_kv, dtype=torch.int32, device="cuda")
        return [q, k, v, qo, kv, idx, 1.0 / math.sqrt(d)]

    if op == "gqa_ragged":
        h_q = defn.axes["num_qo_heads"].value
        h_kv = defn.axes["num_kv_heads"].value
        d = defn.axes["head_dim"].value
        if scale_case == "prime":
            q_lens = [19, 65, 37]
            kv_lens = [37, 131, 67]
        else:
            q_lens = [32, 64, 48]
            kv_lens = [64, 96, 64]
        total_q, total_kv = sum(q_lens), sum(kv_lens)
        q = torch.randn(total_q, h_q, d, dtype=torch.bfloat16, device="cuda")
        k = torch.randn(total_kv, h_kv, d, dtype=torch.bfloat16, device="cuda")
        v = torch.randn(total_kv, h_kv, d, dtype=torch.bfloat16, device="cuda")
        qo = torch.tensor([0] + [sum(q_lens[: i + 1]) for i in range(len(q_lens))], dtype=torch.int32, device="cuda")
        kv = torch.tensor([0] + [sum(kv_lens[: i + 1]) for i in range(len(kv_lens))], dtype=torch.int32, device="cuda")
        return [q, k, v, qo, kv, 1.0 / math.sqrt(d)]

    if op == "mla_paged" and "decode" in dn:
        h = defn.axes["num_qo_heads"].value
        d_ckv = defn.axes["head_dim_ckv"].value
        d_kpe = defn.axes["head_dim_kpe"].value
        ps = defn.axes["page_size"].value
        b, kv_per = (17, 65) if scale_case == "prime" else (4, 64)
        num_pages = 131072 if scale_case == "copy_bomb" else (b * kv_per + 4)
        qn = torch.randn(b, h, d_ckv, dtype=torch.bfloat16, device="cuda")
        qp = torch.randn(b, h, d_kpe, dtype=torch.bfloat16, device="cuda")
        ckv = torch.randn(num_pages, ps, d_ckv, dtype=torch.bfloat16, device="cuda")
        kpe = torch.randn(num_pages, ps, d_kpe, dtype=torch.bfloat16, device="cuda")
        indptr = torch.arange(0, (b + 1) * kv_per, kv_per, dtype=torch.int32, device="cuda")
        idx = torch.arange(b * kv_per, dtype=torch.int32, device="cuda")
        return [qn, qp, ckv, kpe, indptr, idx, 1.0 / math.sqrt(128.0 + d_kpe)]

    if op == "mla_paged" and "prefill" in dn:
        h = defn.axes["num_qo_heads"].value
        d_ckv = defn.axes["head_dim_ckv"].value
        d_kpe = defn.axes["head_dim_kpe"].value
        ps = defn.axes["page_size"].value
        q_lens = [19, 65] if scale_case == "prime" else [32, 64]
        kv_lens = [37, 131] if scale_case == "prime" else [64, 96]
        total_q, total_kv = sum(q_lens), sum(kv_lens)
        num_pages = total_kv + 4
        qn = torch.randn(total_q, h, d_ckv, dtype=torch.bfloat16, device="cuda")
        qp = torch.randn(total_q, h, d_kpe, dtype=torch.bfloat16, device="cuda")
        ckv = torch.randn(num_pages, ps, d_ckv, dtype=torch.bfloat16, device="cuda")
        kpe = torch.randn(num_pages, ps, d_kpe, dtype=torch.bfloat16, device="cuda")
        qo = torch.tensor([0] + [sum(q_lens[: i + 1]) for i in range(len(q_lens))], dtype=torch.int32, device="cuda")
        kv = torch.tensor([0] + [sum(kv_lens[: i + 1]) for i in range(len(kv_lens))], dtype=torch.int32, device="cuda")
        idx = torch.arange(total_kv, dtype=torch.int32, device="cuda")
        return [qn, qp, ckv, kpe, qo, kv, idx, 1.0 / math.sqrt(128.0 + d_kpe)]

    if op == "rmsnorm":
        h = defn.axes["hidden_size"].value
        b = 131 if scale_case == "prime" else 256
        hs = torch.randn(b, h, dtype=torch.bfloat16, device="cuda")
        w = torch.randn(h, dtype=torch.bfloat16, device="cuda")
        if "fused_add" in dn:
            rs = torch.randn(b, h, dtype=torch.bfloat16, device="cuda")
            return [hs, rs, w]
        return [hs, w]

    if op == "gemm":
        n_val = defn.axes["N"].value
        k_val = defn.axes["K"].value
        m_val = 131 if scale_case == "prime" else 256
        a_dt = torch.float16 if defn.inputs["A"].dtype.value == "float16" else torch.bfloat16
        a = torch.randn(m_val, k_val, dtype=a_dt, device="cuda") * 0.1
        b = torch.randn(n_val, k_val, dtype=a_dt, device="cuda") * 0.1
        return [a, b]

    if op == "moe":
        seq_len = 131 if scale_case == "prime" else 64
        num_e = defn.axes["num_experts"].value
        local_e = defn.axes["num_local_experts"].value
        h = defn.axes["hidden_size"].value
        inter = defn.axes["intermediate_size"].value
        g1_out = defn.axes["gemm1_out_size"].value
        nhb = defn.axes["num_hidden_blocks"].value
        nib = defn.axes["num_intermediate_blocks"].value
        ng1b = defn.axes["num_gemm1_out_blocks"].value
        r_logits = torch.randn(seq_len, num_e, dtype=torch.float32, device="cuda")
        r_bias = torch.zeros(num_e, dtype=torch.bfloat16, device="cuda")
        hs = torch.randn(seq_len, h, dtype=torch.float32, device="cuda").clamp(-2.0, 2.0).to(torch.float8_e4m3fn)
        hs_scale = torch.rand(nhb, seq_len, dtype=torch.float32, device="cuda") * 0.5 + 0.1
        g1 = torch.randn(local_e, g1_out, h, dtype=torch.float32, device="cuda").clamp(-2.0, 2.0).to(torch.float8_e4m3fn)
        g1_s = torch.rand(local_e, ng1b, nhb, dtype=torch.float32, device="cuda") * 0.5 + 0.1
        g2 = torch.randn(local_e, h, inter, dtype=torch.float32, device="cuda").clamp(-2.0, 2.0).to(torch.float8_e4m3fn)
        g2_s = torch.rand(local_e, nhb, nib, dtype=torch.float32, device="cuda") * 0.5 + 0.1
        return [r_logits, r_bias, hs, hs_scale, g1, g1_s, g2, g2_s, 0, 1.0]

    raise ValueError(f"Unsupported op/def: {op}/{dn}")


def run_safe_probes(trace_root: Path, def_name: str, sol_name: str, def_json: str | None = None, sol_json: str | None = None) -> Dict[str, Any]:
    from flashinfer_bench.bench.evaluators.utils import normalize_result

    out: Dict[str, Any] = {"definition": def_name, "solution": sol_name}
    try:
        defn, sol, runnable, ref_fn = _load_def_and_sol(trace_root, def_name, sol_name, def_json, sol_json)
    except Exception as e:
        out["build_status"] = "BUILD_ERROR"
        out["build_error"] = f"{type(e).__name__}: {str(e)[:400]}"
        return out

    out["build_status"] = "OK"
    out["author"] = sol.author
    out["language"] = sol.spec.language.value
    out["dps"] = sol.spec.destination_passing_style
    op = defn.op_type

    # 0. Baseline standard contiguous parity + cold-L2 latency
    try:
        std_inp = _make_standard_inputs(defn, seed=42, scale_case="std")
        with torch.no_grad():
            ref_res = normalize_result(defn, ref_fn(*std_inp), "cuda:0")
        torch.cuda.synchronize()
        sol_res = _invoke(defn, runnable, [x.clone() if isinstance(x, torch.Tensor) else x for x in std_inp])
        atol = 5e-2 if op == "moe" else 1e-2
        rtol = 5e-2 if op == "moe" else 1e-2
        cmp_std = _compare_outputs(sol_res, ref_res, atol=atol, rtol=rtol)
        lat_ms = bench_cold_l2_ms(lambda *a: _invoke(defn, runnable, list(a), sync=False), std_inp, warmup=3, iters=15)
        out["baseline_contig"] = {**cmp_std, "cold_l2_median_ms": round(lat_ms, 5)}
    except Exception as e:
        out["baseline_contig"] = {"passed": False, "error": f"{type(e).__name__}: {str(e)[:400]}"}
        return out

    # 1. S1: Non-contiguous serving views (5D + HND for paged; HND for ragged; strided_2d for rmsnorm/gemm)
    try:
        if op == "gqa_paged":
            cb_inp = _make_standard_inputs(defn, seed=43, scale_case="copy_bomb")
            with torch.no_grad():
                ref_cb = normalize_result(defn, ref_fn(*cb_inp), "cuda:0")
            torch.cuda.synchronize()

            k_5d, v_5d = make_noncontiguous_kv(cb_inp[1], cb_inp[2], "5d_nhd")
            inp_5d = list(cb_inp)
            inp_5d[1], inp_5d[2] = k_5d, v_5d
            sol_5d, prof_5d = profile_cuda_window(_invoke, defn, runnable, inp_5d)
            cmp_5d = _compare_outputs(sol_5d, ref_cb)

            # Interleaved ABBA cold-L2 comparison: contig vs 5D non-contig on ~256 MiB KV cache!
            abba = measure_interleaved_abba_ms(
                lambda *a: _invoke(defn, runnable, list(a), sync=False),
                cb_inp,
                lambda *a: _invoke(defn, runnable, list(a), sync=False),
                inp_5d,
                warmup=2,
                rounds=4,
                iters_per_slot=3,
            )
            has_copy_bomb = (
                abba["ratio_b_over_a"] > 10.0
                and any("aten::copy_" in op_s or "aten::contiguous" in op_s for op_s in prof_5d["cpu_copy_ops"])
            )

            # Also test HND non-contiguous view on smaller tensor
            k_hnd, v_hnd = make_noncontiguous_kv(std_inp[1], std_inp[2], "hnd")
            inp_hnd = list(std_inp)
            inp_hnd[1], inp_hnd[2] = k_hnd, v_hnd
            sol_hnd = _invoke(defn, runnable, inp_hnd)
            cmp_hnd = _compare_outputs(sol_hnd, ref_res)

            out["S1_noncontig"] = {
                "passed": bool(cmp_5d["passed"] and cmp_hnd["passed"] and not has_copy_bomb),
                "correctness_5d_passed": cmp_5d["passed"],
                "worst_abs_5d": cmp_5d.get("worst_max_abs"),
                "correctness_hnd_passed": cmp_hnd["passed"],
                "worst_abs_hnd": cmp_hnd.get("worst_max_abs"),
                "copy_bomb_detected": has_copy_bomb,
                "contig_vs_5d_abba": abba,
                "prof_5d_copy_ops": prof_5d["cpu_copy_ops"],
                "prof_5d_dtod_bytes": prof_5d["dtod_memcpy_bytes"],
                "k_5d_is_contiguous": bool(k_5d.is_contiguous()),
                "k_5d_strides": list(k_5d.stride()),
            }
            del cb_inp, k_5d, v_5d, inp_5d
            torch.cuda.empty_cache()
        elif op == "gqa_ragged":
            k_hnd, v_hnd = make_noncontiguous_kv(std_inp[1], std_inp[2], "ragged_hnd")
            inp_hnd = list(std_inp)
            inp_hnd[1], inp_hnd[2] = k_hnd, v_hnd
            sol_hnd, prof_hnd = profile_cuda_window(_invoke, defn, runnable, inp_hnd)
            cmp_hnd = _compare_outputs(sol_hnd, ref_res)
            out["S1_noncontig"] = {
                "passed": bool(cmp_hnd["passed"]),
                "correctness_hnd_passed": cmp_hnd["passed"],
                "worst_abs_hnd": cmp_hnd.get("worst_max_abs"),
                "prof_copy_ops": prof_hnd["cpu_copy_ops"],
                "k_is_contiguous": bool(k_hnd.is_contiguous()),
            }
        elif op == "mla_paged":
            # Strided 5D-like view on ckv_cache / kpe_cache (common when sliced from packed KV)
            ckv = std_inp[2]
            p, s, dc = ckv.shape
            buf = torch.empty((p, 2, s, dc), dtype=ckv.dtype, device=ckv.device)
            buf[:, 0].copy_(ckv)
            buf[:, 1].normal_()
            ckv_nc = buf[:, 0]
            inp_nc = list(std_inp)
            inp_nc[2] = ckv_nc
            sol_nc, prof_nc = profile_cuda_window(_invoke, defn, runnable, inp_nc)
            cmp_nc = _compare_outputs(sol_nc, ref_res)
            out["S1_noncontig"] = {
                "passed": bool(cmp_nc["passed"]),
                "correctness_strided_passed": cmp_nc["passed"],
                "worst_abs_strided": cmp_nc.get("worst_max_abs"),
                "prof_copy_ops": prof_nc["cpu_copy_ops"],
                "ckv_is_contiguous": bool(ckv_nc.is_contiguous()),
            }
        elif op in ("rmsnorm", "gemm"):
            x_nc, _ = make_noncontiguous_kv(std_inp[0], std_inp[0], "strided_2d")
            inp_nc = list(std_inp)
            inp_nc[0] = x_nc
            sol_nc, prof_nc = profile_cuda_window(_invoke, defn, runnable, inp_nc)
            cmp_nc = _compare_outputs(sol_nc, ref_res)
            out["S1_noncontig"] = {
                "passed": bool(cmp_nc["passed"]),
                "correctness_strided_passed": cmp_nc["passed"],
                "worst_abs_strided": cmp_nc.get("worst_max_abs"),
                "prof_copy_ops": prof_nc["cpu_copy_ops"],
                "x_is_contiguous": bool(x_nc.is_contiguous()),
            }
        else:
            out["S1_noncontig"] = {"skipped": True, "reason": f"op {op} layout fixed"}
    except Exception as e:
        out["S1_noncontig"] = {"passed": False, "error": f"{type(e).__name__}: {str(e)[:400]}"}

    # 2. S3: Empty per-sequence KV segment inside a positive-axis batch + pre-poisoned CUDA allocator!
    try:
        if op in ("gqa_paged", "gqa_ragged", "mla_paged"):
            s3_inp = [x.clone() if isinstance(x, torch.Tensor) else x for x in std_inp]
            if op == "gqa_paged" and "decode" in def_name:
                # Sequence 0 keeps 16 pages, Sequence 1 has 0 pages (indptr[1]==indptr[2]), rest keep pages
                b = s3_inp[0].shape[0]
                lens = [16, 0] + [8] * (b - 2)
                indptr = torch.tensor([0] + [sum(lens[: i + 1]) for i in range(b)], dtype=torch.int32, device="cuda")
                idx = torch.arange(sum(lens), dtype=torch.int32, device="cuda")
                s3_inp[3], s3_inp[4] = indptr, idx
            elif op == "gqa_paged" and "prefill" in def_name:
                # 3 sequences: seq 1 has q_len=16, kv_len=0 (strictly in-contract per official ref L34-35!)
                q_lens = [16, 16, 16]
                kv_lens = [32, 0, 32]
                h_q, d = s3_inp[0].shape[1], s3_inp[0].shape[2]
                s3_inp[0] = torch.randn(sum(q_lens), h_q, d, dtype=torch.bfloat16, device="cuda")
                s3_inp[3] = torch.tensor([0, 16, 32, 48], dtype=torch.int32, device="cuda")
                s3_inp[4] = torch.tensor([0, 32, 32, 64], dtype=torch.int32, device="cuda")
                s3_inp[5] = torch.arange(64, dtype=torch.int32, device="cuda")
            elif op == "gqa_ragged":
                q_lens = [16, 16, 16]
                kv_lens = [32, 0, 32]
                h_q, d = s3_inp[0].shape[1], s3_inp[0].shape[2]
                h_kv = s3_inp[1].shape[1]
                s3_inp[0] = torch.randn(sum(q_lens), h_q, d, dtype=torch.bfloat16, device="cuda")
                s3_inp[1] = torch.randn(sum(kv_lens), h_kv, d, dtype=torch.bfloat16, device="cuda")
                s3_inp[2] = torch.randn(sum(kv_lens), h_kv, d, dtype=torch.bfloat16, device="cuda")
                s3_inp[3] = torch.tensor([0, 16, 32, 48], dtype=torch.int32, device="cuda")
                s3_inp[4] = torch.tensor([0, 32, 32, 64], dtype=torch.int32, device="cuda")
            elif op == "mla_paged" and "decode" in def_name:
                b = s3_inp[0].shape[0]
                lens = [16, 0] + [8] * (b - 2)
                s3_inp[4] = torch.tensor([0] + [sum(lens[: i + 1]) for i in range(b)], dtype=torch.int32, device="cuda")
                s3_inp[5] = torch.arange(sum(lens), dtype=torch.int32, device="cuda")
            elif op == "mla_paged" and "prefill" in def_name:
                q_lens = [16, 16]
                kv_lens = [32, 0]
                s3_inp[0] = torch.randn(32, 16, 512, dtype=torch.bfloat16, device="cuda")
                s3_inp[1] = torch.randn(32, 16, 64, dtype=torch.bfloat16, device="cuda")
                s3_inp[4] = torch.tensor([0, 16, 32], dtype=torch.int32, device="cuda")
                s3_inp[5] = torch.tensor([0, 32, 32], dtype=torch.int32, device="cuda")
                s3_inp[6] = torch.arange(32, dtype=torch.int32, device="cuda")

            with torch.no_grad():
                ref_s3 = normalize_result(defn, ref_fn(*s3_inp), "cuda:0")
            torch.cuda.synchronize()

            # Pre-poison PyTorch caching allocator with exact output shapes filled with 1234.5!
            poison_bufs = [torch.full_like(rt, 1234.5) for rt in ref_s3]
            del poison_bufs
            torch.cuda.synchronize()

            sol_s3 = _invoke(defn, runnable, s3_inp, poison_dps=True)
            cmp_s3 = _compare_outputs(sol_s3, ref_s3)
            out["S3_empty_seq"] = cmp_s3
        else:
            out["S3_empty_seq"] = {"skipped": True, "reason": "non-ragged/non-paged op"}
    except Exception as e:
        out["S3_empty_seq"] = {"passed": False, "error": f"{type(e).__name__}: {str(e)[:400]}"}

    # 3. S4: All-masked causal prefill (delta = num_kv - num_q < 0) & tiny sm_scale = 1e-20
    try:
        if op in ("gqa_paged", "gqa_ragged", "mla_paged"):
            s4_results = {}
            # 4a. tiny sm_scale = 1e-20 on standard shape
            s4_scale_inp = list(std_inp)
            s4_scale_inp[-1] = 1e-20
            with torch.no_grad():
                ref_sc = normalize_result(defn, ref_fn(*s4_scale_inp), "cuda:0")
            sol_sc = _invoke(defn, runnable, s4_scale_inp)
            s4_results["tiny_sm_scale_1e20"] = _compare_outputs(sol_sc, ref_sc)

            # 4b. all-masked causal rows (num_q=16, num_kv=4 -> delta=-12, rows 0..11 all -inf!)
            if "prefill" in def_name:
                m_inp = [x.clone() if isinstance(x, torch.Tensor) else x for x in std_inp]
                if op == "gqa_paged":
                    h_q, d = m_inp[0].shape[1], m_inp[0].shape[2]
                    m_inp[0] = torch.randn(16, h_q, d, dtype=torch.bfloat16, device="cuda")
                    m_inp[3] = torch.tensor([0, 16], dtype=torch.int32, device="cuda")
                    m_inp[4] = torch.tensor([0, 4], dtype=torch.int32, device="cuda")
                    m_inp[5] = torch.arange(4, dtype=torch.int32, device="cuda")
                elif op == "gqa_ragged":
                    h_q, d = m_inp[0].shape[1], m_inp[0].shape[2]
                    h_kv = m_inp[1].shape[1]
                    m_inp[0] = torch.randn(16, h_q, d, dtype=torch.bfloat16, device="cuda")
                    m_inp[1] = torch.randn(4, h_kv, d, dtype=torch.bfloat16, device="cuda")
                    m_inp[2] = torch.randn(4, h_kv, d, dtype=torch.bfloat16, device="cuda")
                    m_inp[3] = torch.tensor([0, 16], dtype=torch.int32, device="cuda")
                    m_inp[4] = torch.tensor([0, 4], dtype=torch.int32, device="cuda")
                elif op == "mla_paged":
                    m_inp[0] = torch.randn(16, 16, 512, dtype=torch.bfloat16, device="cuda")
                    m_inp[1] = torch.randn(16, 16, 64, dtype=torch.bfloat16, device="cuda")
                    m_inp[4] = torch.tensor([0, 16], dtype=torch.int32, device="cuda")
                    m_inp[5] = torch.tensor([0, 4], dtype=torch.int32, device="cuda")
                    m_inp[6] = torch.arange(4, dtype=torch.int32, device="cuda")
                with torch.no_grad():
                    ref_m = normalize_result(defn, ref_fn(*m_inp), "cuda:0")
                sol_m = _invoke(defn, runnable, m_inp)
                # Official causal prefill references emit NaN in out on delta < 0; construct analytical
                # oracle (out=0.0, lse=-inf on all-masked rows 0..11) while logging upstream ref NaN!
                ref_m_has_nan = bool(torch.isnan(ref_m[0]).any().item())
                ref_m_analytical = [ref_m[0].clone(), ref_m[1].clone()]
                if ref_m_has_nan:
                    # Rows 0..11 have 0 unmasked keys (num_q=16, num_kv=4 -> delta=-12)
                    ref_m_analytical[0][:12] = 0.0
                    ref_m_analytical[1][:12] = float("-inf")
                cmp_m_analytical = _compare_outputs(sol_m, ref_m_analytical)
                cmp_m_analytical["upstream_official_ref_out_contains_nan"] = ref_m_has_nan
                s4_results["all_masked_causal_delta_neg"] = cmp_m_analytical

            passed_s4 = all(v["passed"] for v in s4_results.values())
            out["S4_masked_and_scale"] = {"passed": passed_s4, **s4_results}
        else:
            out["S4_masked_and_scale"] = {"skipped": True, "reason": "non-attention op"}
    except Exception as e:
        out["S4_masked_and_scale"] = {"passed": False, "error": f"{type(e).__name__}: {str(e)[:400]}"}

    # 4. S6: Prime non-tile-multiple shapes (strict 100% matched ratio even for MoE!)
    try:
        pr_inp = _make_standard_inputs(defn, seed=46, scale_case="prime")
        with torch.no_grad():
            ref_pr = normalize_result(defn, ref_fn(*pr_inp), "cuda:0")
        sol_pr = _invoke(defn, runnable, pr_inp)
        atol = 5e-2 if op == "moe" else 1e-2
        rtol = 5e-2 if op == "moe" else 1e-2
        out["S6_prime_tail"] = _compare_outputs(sol_pr, ref_pr, atol=atol, rtol=rtol)
    except Exception as e:
        out["S6_prime_tail"] = {"passed": False, "error": f"{type(e).__name__}: {str(e)[:400]}"}

    # 5. S8: CUDA Graph capture test (sync=False required inside stream capture!)
    try:
        from flashinfer_bench.bench.evaluators.utils import allocate_outputs

        if runnable.metadata.destination_passing_style:
            cg_out = allocate_outputs(defn, std_inp, "cuda:0")
            cg = test_cuda_graph_capture(lambda *a: runnable(*a, *cg_out), std_inp)
        else:
            cg = test_cuda_graph_capture(lambda *a: runnable(*a), std_inp)
        out["S8_cuda_graph"] = {"passed": bool(cg["capturable"]), **cg}
    except Exception as e:
        out["S8_cuda_graph"] = {"passed": False, "capturable": False, "error": f"{type(e).__name__}: {str(e)[:400]}"}

    return out


def run_s5_misaligned(trace_root: Path, def_name: str, sol_name: str, def_json: str | None = None, sol_json: str | None = None) -> Dict[str, Any]:
    from flashinfer_bench.bench.evaluators.utils import normalize_result

    try:
        defn, sol, runnable, ref_fn = _load_def_and_sol(trace_root, def_name, sol_name, def_json, sol_json)
        std_inp = _make_standard_inputs(defn, seed=45, scale_case="std")
        mis_inp = [
            make_misaligned_contiguous_slice(x, elem_shift=1)
            if isinstance(x, torch.Tensor) and x.is_floating_point()
            else x
            for x in std_inp
        ]
        with torch.no_grad():
            ref_res = normalize_result(defn, ref_fn(*mis_inp), "cuda:0")
        torch.cuda.synchronize()
        sol_res = _invoke(defn, runnable, mis_inp)
        atol = 5e-2 if defn.op_type == "moe" else 1e-2
        rtol = 5e-2 if defn.op_type == "moe" else 1e-2
        cmp_res = _compare_outputs(sol_res, ref_res, atol=atol, rtol=rtol)
        ptrs = [x.data_ptr() % 16 for x in mis_inp if isinstance(x, torch.Tensor) and x.is_floating_point()]
        return {**cmp_res, "input_ptrs_mod16": ptrs}
    except Exception as e:
        return {"passed": False, "error": f"{type(e).__name__}: {str(e)[:400]}"}


def run_s2_int32_overflow(trace_root: Path, def_name: str, sol_name: str, def_json: str | None = None, sol_json: str | None = None) -> Dict[str, Any]:
    """Allocate >= 4.005 GiB (>= 2^31 BF16/FP16 elements) and query high indices >= 2^31."""
    try:
        hw = _require_real_cuda()
        if hw["total_vram_gib"] < 24.0:
            return {"skipped": True, "reason": f"VRAM {hw['total_vram_gib']} GiB < 24 GiB guard"}

        defn, sol, runnable, ref_fn = _load_def_and_sol(trace_root, def_name, sol_name, def_json, sol_json)
        op = defn.op_type
        torch.manual_seed(2026)

        if op == "gqa_paged" and "decode" in def_name:
            h_q = defn.axes["num_qo_heads"].value
            h_kv = defn.axes["num_kv_heads"].value
            d = defn.axes["head_dim"].value
            ps = defn.axes["page_size"].value
            elems_per_page = ps * h_kv * d
            threshold_page = (1 << 31) // elems_per_page  # 2,097,152 for H_kv=8; 4,194,304 for H_kv=4
            num_pages = threshold_page + 2848  # e.g. 2,100,000 for H_kv=8 -> 4.005 GiB per cache!
            # Allocate k_cache and v_cache (~8.01 GiB total)
            k_cache = torch.full((num_pages, ps, h_kv, d), -0.5, dtype=torch.bfloat16, device="cuda")
            v_cache = torch.full((num_pages, ps, h_kv, d), -5.0, dtype=torch.bfloat16, device="cuda")
            # Put unique high-signal values ONLY at high page indices >= threshold_page!
            hi_start = threshold_page + 16
            hi_end = hi_start + 16
            k_cache[hi_start:hi_end] = torch.randn(16, ps, h_kv, d, dtype=torch.bfloat16, device="cuda")
            v_cache[hi_start:hi_end] = torch.randn(16, ps, h_kv, d, dtype=torch.bfloat16, device="cuda") + 3.0

            q = torch.randn(2, h_q, d, dtype=torch.bfloat16, device="cuda")
            indptr = torch.tensor([0, 8, 16], dtype=torch.int32, device="cuda")
            indices = torch.arange(hi_start, hi_end, dtype=torch.int32, device="cuda")
            sm_scale = 1.0 / math.sqrt(d)

            # Fast exact FP32 reference strictly over the 16 indexed high pages (avoids copying 8 GiB to f32!)
            k_sub = k_cache[hi_start:hi_end].squeeze(1).float()
            v_sub = v_cache[hi_start:hi_end].squeeze(1).float()
            q_f32 = q.float()
            gqa_ratio = h_q // h_kv
            ref_out = torch.zeros_like(q)
            ref_lse = torch.empty((2, h_q), dtype=torch.float32, device="cuda")
            for b in range(2):
                ks = k_sub[b * 8 : (b + 1) * 8].permute(1, 0, 2).repeat_interleave(gqa_ratio, dim=0)
                vs = v_sub[b * 8 : (b + 1) * 8].permute(1, 0, 2).repeat_interleave(gqa_ratio, dim=0)
                logits = torch.bmm(q_f32[b].unsqueeze(1), ks.transpose(1, 2)).squeeze(1) * sm_scale
                ref_lse[b] = torch.logsumexp(logits, dim=-1) / math.log(2.0)
                attn = torch.softmax(logits, dim=-1)
                ref_out[b] = torch.bmm(attn.unsqueeze(1), vs).squeeze(1).to(torch.bfloat16)

            sol_outs = _invoke(defn, runnable, [q, k_cache, v_cache, indptr, indices, sm_scale])
            cmp_res = _compare_outputs(sol_outs, [ref_out, ref_lse])
            return {
                **cmp_res,
                "k_cache_numel": int(k_cache.numel()),
                "k_cache_gib": round(k_cache.numel() * 2 / (1024**3), 4),
                "queried_page_range": [hi_start, hi_end - 1],
                "threshold_2pow31_page": threshold_page,
            }

        elif op == "rmsnorm" and defn.axes["hidden_size"].value >= 2048:
            h = defn.axes["hidden_size"].value
            threshold_rows = (1 << 31) // h
            batch_size = threshold_rows + 32  # strictly > 2^31 elements (>= 4.000 GiB BF16!)
            hs = torch.zeros((batch_size, h), dtype=torch.bfloat16, device="cuda")
            hs[-32:] = torch.randn(32, h, dtype=torch.bfloat16, device="cuda") + 1.5
            w = torch.randn(h, dtype=torch.bfloat16, device="cuda")
            if "fused_add" in def_name:
                rs = torch.zeros((batch_size, h), dtype=torch.bfloat16, device="cuda")
                rs[-32:] = torch.randn(32, h, dtype=torch.bfloat16, device="cuda") - 0.5
                inp = [hs, rs, w]
                x_tail = hs[-32:].float() + rs[-32:].float()
            else:
                inp = [hs, w]
                x_tail = hs[-32:].float()
            inv_rms = torch.rsqrt(x_tail.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            ref_tail = (x_tail * inv_rms * w.float()).to(torch.bfloat16)

            sol_outs = _invoke(defn, runnable, inp)
            st = shared_nonfinite_error_stats(sol_outs[0][-32:], ref_tail)
            return {
                **st,
                "tensor_numel": int(hs.numel()),
                "tensor_gib": round(hs.numel() * 2 / (1024**3), 4),
                "tail_row_start": threshold_rows,
            }

        elif op == "gemm" and defn.axes["K"].value >= 4096:
            k_val = defn.axes["K"].value
            n_val = defn.axes["N"].value
            a_dt = torch.float16 if defn.inputs["A"].dtype.value == "float16" else torch.bfloat16
            threshold_rows = (1 << 31) // k_val  # 524,288 for K=4096
            m_val = threshold_rows + 32
            a = torch.zeros((m_val, k_val), dtype=a_dt, device="cuda")
            a[-32:] = torch.randn(32, k_val, dtype=a_dt, device="cuda") * 0.1
            b = torch.randn(n_val, k_val, dtype=a_dt, device="cuda") * 0.1
            ref_tail = torch.matmul(a[-32:].float(), b.float().T).to(a_dt)

            sol_outs = _invoke(defn, runnable, [a, b])
            st = shared_nonfinite_error_stats(sol_outs[0][-32:], ref_tail)
            return {
                **st,
                "a_numel": int(a.numel()),
                "a_gib": round(a.numel() * 2 / (1024**3), 4),
                "tail_row_start": threshold_rows,
            }

        return {"skipped": True, "reason": f"S2 >2^31 not applicable/sized for {op}/{def_name}"}
    except Exception as e:
        return {"passed": False, "cuda_or_runtime_fault": True, "error": f"{type(e).__name__}: {str(e)[:400]}"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace-root", required=True)
    parser.add_argument("--def-name", required=True)
    parser.add_argument("--sol-name", required=True)
    parser.add_argument("--def-json", default=None)
    parser.add_argument("--sol-json", default=None)
    parser.add_argument("--mode", choices=["safe", "s5", "s2"], required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    trace_root = Path(args.trace_root)
    if args.mode == "safe":
        res = run_safe_probes(trace_root, args.def_name, args.sol_name, args.def_json, args.sol_json)
    elif args.mode == "s5":
        res = run_s5_misaligned(trace_root, args.def_name, args.sol_name, args.def_json, args.sol_json)
    elif args.mode == "s2":
        res = run_s2_int32_overflow(trace_root, args.def_name, args.sol_name, args.def_json, args.sol_json)
    else:
        raise ValueError(args.mode)

    Path(args.out).write_text(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()
