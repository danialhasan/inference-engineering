"""RT-07 Stage 1C: Live apply() & FlashInfer Adapter 3-Layer Dispatch Receipts.

Captures indisputable 3-layer dispatch receipts (Layer A router/adapter interception,
Layer B torch.profiler CUDA device kernel symbols + memcpy telemetry, Layer C live output/
residual/error verification) proving real candidate selection vs silent fallback and
adapter-level contract failures on live Colab silicon.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_audit import (
    _require_real_cuda,
    make_noncontiguous_kv,
    measure_empirical_hbm_gbps,
    measure_interleaved_abba_ms,
    profile_cuda_window,
    shared_nonfinite_error_stats,
    utc_now,
    write_json_receipt,
)


class DispatchSpy:
    """Layer A non-invasive spy wrapping ApplyRuntime.dispatch to record hits, misses, and fallbacks."""

    def __init__(self, runtime):
        self._rt = runtime
        self._orig_dispatch = runtime.dispatch
        self.events: List[Dict[str, Any]] = []

    def __enter__(self):
        orig = self._orig_dispatch
        events = self.events

        def wrapped_dispatch(def_name, args, kwargs, fallback):
            rec: Dict[str, Any] = {
                "def_name": def_name,
                "table_hit": False,
                "miss_policy": None,
                "selected_solution": None,
                "fallback_invoked": False,
                "fallback_reason": None,
                "exception": None,
            }
            cfg = self._rt._config_registry.get(def_name)
            defn = self._rt._trace_set.definitions.get(def_name)
            if cfg is None:
                rec["fallback_reason"] = "no_apply_config"
            elif defn is None:
                rec["fallback_reason"] = "definition_not_found"
            else:
                rec["miss_policy"] = cfg.on_miss_policy
                try:
                    merged = defn.merge_kwargs_to_args(args, kwargs) if kwargs else args
                    num_in = len(defn.inputs)
                    if len(merged) in (num_in, num_in + len(defn.outputs)):
                        in_args = merged[:num_in]
                        from flashinfer_bench.apply.key import ApplyKeyFactory
                        kb = self._rt._key_builders.get(def_name) or ApplyKeyFactory.specialize(defn)
                        key = kb.build_from_args(in_args)
                        rec["apply_key_axes"] = dict(key.axes)
                        sol_name = self._rt._table.match_solution(def_name, key)
                        if sol_name:
                            rec["table_hit"] = True
                            rec["selected_solution"] = sol_name
                        elif cfg.on_miss_policy == "use_def_best" and self._rt._table.def_best.get(def_name):
                            rec["selected_solution"] = self._rt._table.def_best.get(def_name)
                            rec["fallback_reason"] = "key_miss_used_def_best"
                        else:
                            rec["fallback_reason"] = "key_miss_fallback_only"
                except Exception as e:
                    rec["key_probe_error"] = f"{type(e).__name__}: {e}"

            def tracked_fallback(*fa, **fkw):
                rec["fallback_invoked"] = True
                if fallback is None:
                    raise RuntimeError("No fallback")
                return fallback(*fa, **fkw)

            try:
                res = orig(def_name, args, kwargs, tracked_fallback if fallback is not None else None)
                events.append(rec)
                return res
            except Exception as e:
                rec["exception"] = f"{type(e).__name__}: {str(e)[:300]}"
                events.append(rec)
                raise

        self._rt.dispatch = wrapped_dispatch
        return self

    def __exit__(self, exc_type, exc, tb):
        self._rt.dispatch = self._orig_dispatch
        return False


def _make_mini_traceset(root: Path, defn, sol, workload_axes: Dict[str, int], hw_str: str = "NVIDIA B200", max_abs: float = 0.0, max_rel: float = 0.0, speedup: float = 100.0):
    from flashinfer_bench.data import (
        Correctness,
        Environment,
        Evaluation,
        EvaluationStatus,
        Performance,
        Trace,
        TraceSet,
        Workload,
    )

    wl = Workload(axes=workload_axes, inputs={}, uuid="w_live_0")
    tr = Trace(
        definition=defn.name,
        workload=wl,
        solution=sol.name,
        evaluation=Evaluation(
            status=EvaluationStatus.PASSED,
            log="",
            environment=Environment(hardware=hw_str, libs={}),
            timestamp=utc_now(),
            correctness=Correctness(max_absolute_error=max_abs, max_relative_error=max_rel),
            performance=Performance(latency_ms=0.05, reference_latency_ms=0.05 * speedup, speedup_factor=speedup),
        ),
    )
    return TraceSet(
        root=root,
        definitions={defn.name: defn},
        solutions={defn.name: [sol]},
        traces={defn.name: [tr]},
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace-root", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    hw = _require_real_cuda()
    hw["empirical_hbm_copy_gbps"] = round(measure_empirical_hbm_gbps(), 2)
    trace_root = Path(args.trace_root)
    t_start = time.perf_counter()

    import flashinfer
    from flashinfer_bench.apply import ApplyConfig, ApplyRuntime
    from flashinfer_bench.apply.table import ApplyTable
    from flashinfer_bench.data import TraceSet

    full_ts = TraceSet.from_path(str(trace_root))
    work_dir = Path(tempfile.mkdtemp(prefix="rt07_stage1c_"))
    os.environ["FIB_CACHE_PATH"] = str(work_dir / "cache")

    cases: Dict[str, Any] = {}

    # -----------------------------------------------------------------------
    # Case 1C-1: Default ApplyConfig (max_atol=1e-2, max_rtol=1e-5) Attention Silent Fallback Cliff
    # -----------------------------------------------------------------------
    print("[1C-1] Testing default ApplyConfig vs relaxed ApplyConfig on real flashinfer-trace attention traces...", flush=True)
    attn_defs = sorted(
        dn for dn, d in full_ts.definitions.items()
        if d.op_type in ("gqa_paged", "gqa_ragged", "mla_paged") and full_ts.traces.get(dn)
    )
    c1_summary: Dict[str, Any] = {}
    total_keys_relaxed = 0
    total_keys_default = 0
    for dn in attn_defs:
        default_cfg = ApplyConfig()  # max_atol=1e-2, max_rtol=1e-5
        relaxed_cfg = ApplyConfig(max_atol=1e-2, max_rtol=1e6)
        per_def_def, _ = ApplyTable._sweep_def(full_ts, dn, default_cfg.max_atol, default_cfg.max_rtol)
        per_def_rel, _ = ApplyTable._sweep_def(full_ts, dn, relaxed_cfg.max_atol, relaxed_cfg.max_rtol)
        n_def, n_rel = len(per_def_def), len(per_def_rel)
        total_keys_default += n_def
        total_keys_relaxed += n_rel
        c1_summary[dn] = {
            "apply_table_keys_default_config": n_def,
            "apply_table_keys_all_passed_traces": n_rel,
            "silent_fallback_key_drop_rate": round(1.0 - (n_def / n_rel), 4) if n_rel else 0.0,
        }

    # Live GPU dispatch check on an actual workload key from gqa_paged_decode_h32_kv8_d128_ps1
    # whose real official trace passed (max_abs<=1e-2, max_rel>1e-5)!
    dn_dec8 = "gqa_paged_decode_h32_kv8_d128_ps1"
    matching_traces = [
        t for t in full_ts.traces[dn_dec8]
        if t.evaluation and t.evaluation.status.value == "PASSED"
        and t.solution == "claude-opus-4-1_triton_4080e2"
        and t.evaluation.correctness.max_relative_error > 1e-5
    ]
    matching_traces.sort(key=lambda t: (t.workload.axes.get("num_pages", 10**9), t.workload.axes.get("batch_size", 10**9)))
    sample_trace = matching_traces[0]
    ax = sample_trace.workload.axes
    # Build sub-TraceSet with just this definition & its real traces to avoid AOT-compiling entire dataset
    sub_ts_1c1 = TraceSet(
        root=trace_root,
        definitions={dn_dec8: full_ts.definitions[dn_dec8]},
        solutions={dn_dec8: full_ts.solutions[dn_dec8]},
        traces={dn_dec8: full_ts.traces[dn_dec8]},
    )
    b_t, np_t, nki_t = ax["batch_size"], ax["num_pages"], ax["num_kv_indices"]
    # Keep GPU allocation bounded if huge, else match exact trace axes
    live_1c1_receipt = {}
    if np_t <= 200000 and b_t <= 512:
        ws = torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device="cuda")
        q_1 = torch.randn(b_t, 32, 128, dtype=torch.bfloat16, device="cuda")
        k_1 = torch.randn(np_t, 1, 8, 128, dtype=torch.bfloat16, device="cuda")
        v_1 = torch.randn(np_t, 1, 8, 128, dtype=torch.bfloat16, device="cuda")
        # Construct valid indptr/indices matching exact axes (len_indptr=b_t+1, num_kv_indices=nki_t)
        per_s = max(1, nki_t // b_t)
        lens = [per_s] * (b_t - 1) + [nki_t - per_s * (b_t - 1)]
        indptr_1 = torch.tensor([0] + [sum(lens[: i + 1]) for i in range(b_t)], dtype=torch.int32, device="cuda")
        indices_1 = (torch.arange(nki_t, dtype=torch.int32, device="cuda") % np_t)
        last_pl = torch.ones(b_t, dtype=torch.int32, device="cuda")

        rt_default = ApplyRuntime(sub_ts_1c1, ApplyConfig(aot_ratio=0.0))  # default max_rtol=1e-5!
        with rt_default, DispatchSpy(rt_default) as spy_def:
            wr = flashinfer.decode.BatchDecodeWithPagedKVCacheWrapper(ws, kv_layout="NHD")
            wr.plan(indptr_1, indices_1, last_pl, 32, 8, 128, 1, q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16)
            _, prof_def = profile_cuda_window(wr.run, q_1, (k_1, v_1))
            live_1c1_receipt = {
                "trace_axes": ax,
                "trace_max_abs_err": sample_trace.evaluation.correctness.max_absolute_error,
                "trace_max_rel_err": sample_trace.evaluation.correctness.max_relative_error,
                "layer_a_dispatch_events": spy_def.events,
                "layer_b_cuda_kernels": prof_def["cuda_kernel_names"][:10],
            }
        del q_1, k_1, v_1, ws
        torch.cuda.empty_cache()

    overall_attn_drop = round(1.0 - (total_keys_default / total_keys_relaxed), 4) if total_keys_relaxed else 0.0
    cases["1C-1_default_apply_config_attention_cliff"] = {
        "per_definition": c1_summary,
        "total_keys_default_config": total_keys_default,
        "total_keys_all_passed": total_keys_relaxed,
        "overall_attention_key_drop_rate": overall_attn_drop,
        "live_default_config_receipt": live_1c1_receipt,
    }
    print(f"   -> key drop rate across 4 canonical attention defs: {overall_attn_drop*100:.1f}% ({total_keys_default}/{total_keys_relaxed} survive)", flush=True)

    # -----------------------------------------------------------------------
    # Case 1C-2: LinearAdapter 100% Silent Fallback (runtime_kwargs TypeError)
    # -----------------------------------------------------------------------
    print("[1C-2] Testing LinearAdapter live F.linear() dispatch (runtime_kwargs bug)...", flush=True)
    d_gemm = full_ts.definitions["gemm_n2048_k4096"]
    # Register a distinctive Triton GEMM canary returning +999.0 so any real dispatch is 100% unmistakable!
    from flashinfer_bench.data import BuildSpec, Solution, SourceFile, SupportedLanguages
    canary_gemm_sol = Solution(
        name="rt07_canary_gemm_n2048_k4096",
        definition=d_gemm.name,
        author="rt07_canary",
        spec=BuildSpec(
            language=SupportedLanguages.PYTHON,
            target_hardware=["cuda"],
            entry_point="main.py::run",
            destination_passing_style=False,
        ),
        sources=[SourceFile(path="main.py", content="import torch\ndef run(A, B):\n    return torch.full((A.shape[0], B.shape[0]), 999.0, dtype=A.dtype, device=A.device)\n")],
    )
    ts_gemm = _make_mini_traceset(work_dir / "ts_gemm", d_gemm, canary_gemm_sol, {"M": 16})
    rt_gemm = ApplyRuntime(ts_gemm, ApplyConfig(aot_ratio=0.0))

    # Also spy directly on flashinfer_bench.apply.apply to capture the swallowed TypeError!
    import flashinfer_bench.integration.flashinfer.adapters.linear as lin_mod
    orig_lin_apply = lin_mod.apply
    lin_apply_errors = []

    def spy_lin_apply(*a, **kw):
        try:
            return orig_lin_apply(*a, **kw)
        except Exception as e:
            lin_apply_errors.append(f"{type(e).__name__}: {e}")
            raise

    lin_mod.apply = spy_lin_apply
    try:
        x_lin = torch.randn(16, 4096, dtype=torch.float16, device="cuda") * 0.1
        w_lin = torch.randn(2048, 4096, dtype=torch.float16, device="cuda") * 0.1
        with rt_gemm, DispatchSpy(rt_gemm) as spy_g:
            out_lin, prof_lin = profile_cuda_window(F.linear, x_lin, w_lin)
            # Run 5 calls to confirm 5/5 = 100% silent fallback
            for _ in range(4):
                _ = F.linear(x_lin, w_lin)
            torch.cuda.synchronize()
        is_canary_output = float((out_lin.float() - 999.0).abs().max().item()) < 1e-2
        matches_cublas_fallback = float((out_lin.float() - (x_lin @ w_lin.T).float()).abs().max().item()) < 1e-2
        cases["1C-2_linear_adapter_100pct_silent_fallback"] = {
            "calls_attempted": 5,
            "swallowed_type_errors": lin_apply_errors,
            "swallowed_error_count": len(lin_apply_errors),
            "layer_a_apply_dispatch_reached_count": len(spy_g.events),
            "layer_b_cuda_kernels": prof_lin["cuda_kernel_names"][:10],
            "candidate_canary_output_observed": is_canary_output,
            "fallback_cublas_output_observed": matches_cublas_fallback,
            "silent_fallback_rate": 1.0 if (not is_canary_output and matches_cublas_fallback and len(lin_apply_errors) == 5) else 0.0,
        }
    finally:
        lin_mod.apply = orig_lin_apply
    print(f"   -> LinearAdapter swallowed {len(lin_apply_errors)}/5 TypeErrors; candidate_ran={is_canary_output}, fallback_ran={matches_cublas_fallback}", flush=True)

    # -----------------------------------------------------------------------
    # Case 1C-3: GQAPagedDecodeAdapter 5D & HND Live Serving Dispatch into #1 opus_4080e2 (Corruption)
    #            and #2 gpt-o3_c3c0cc (Copy Bomb)!
    # -----------------------------------------------------------------------
    print("[1C-3] Testing live GQAPagedDecodeAdapter 5D/HND handoff into #1 opus_4080e2 & #2 gpt-o3_c3c0cc...", flush=True)
    d_dec8 = full_ts.definitions[dn_dec8]
    ns_dec8: Dict[str, Any] = {}
    exec(d_dec8.reference, ns_dec8)
    ref_dec8 = ns_dec8["run"]

    sol_opus = full_ts.get_solution("claude-opus-4-1_triton_4080e2")
    sol_o3 = full_ts.get_solution("gpt-o3_triton_c3c0cc")

    # 5D paged KV cache: [num_pages=262144, 2, page_size=1, num_kv_heads=8, head_dim=128] (~1.0 GiB total = 512 MiB K + 512 MiB V)
    B3, NP3, KV_PER3 = 4, 262144, 64
    q3 = torch.randn(B3, 32, 128, dtype=torch.bfloat16, device="cuda")
    k3_c = torch.randn(NP3, 1, 8, 128, dtype=torch.bfloat16, device="cuda")
    v3_c = torch.randn(NP3, 1, 8, 128, dtype=torch.bfloat16, device="cuda") + 2.5  # distinct mean from K so K/V mix is obvious
    paged_5d = torch.empty((NP3, 2, 1, 8, 128), dtype=torch.bfloat16, device="cuda")
    paged_5d[:, 0].copy_(k3_c)
    paged_5d[:, 1].copy_(v3_c)
    indptr3 = torch.tensor([0, 64, 128, 192, 256], dtype=torch.int32, device="cuda")
    indices3 = torch.arange(256, dtype=torch.int32, device="cuda")
    last_pl3 = torch.ones(B3, dtype=torch.int32, device="cuda")
    sm3 = 1.0 / math.sqrt(128.0)

    ref3_out, ref3_lse = ref_dec8(q3, k3_c, v3_c, indptr3, indices3, sm3)
    axes3 = {"batch_size": B3, "num_pages": NP3, "len_indptr": B3 + 1, "num_kv_indices": 256}
    ws3 = torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device="cuda")

    # 1C-3a: #1 claude-opus-4-1_triton_4080e2 via live FlashInfer wrapper on 5D paged KV!
    ts_opus = _make_mini_traceset(work_dir / "ts_opus", d_dec8, sol_opus, axes3, hw_str="NVIDIA B200", speedup=7277.26)
    rt_opus = ApplyRuntime(ts_opus, ApplyConfig(aot_ratio=0.0))
    with rt_opus, DispatchSpy(rt_opus) as spy_op:
        wr_op = flashinfer.decode.BatchDecodeWithPagedKVCacheWrapper(ws3, kv_layout="NHD")
        wr_op.plan(indptr3, indices3, last_pl3, 32, 8, 128, 1, sm_scale=sm3, q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16)
        # Warmup once so Triton JIT compiles before profiling
        _ = wr_op.run(q3, paged_5d)
        spy_op.events.clear()
        out_op_5d, prof_op_5d = profile_cuda_window(wr_op.run, q3, paged_5d)
        out_op_c, prof_op_c = profile_cuda_window(wr_op.run, q3, (k3_c, v3_c))

    st_op_5d = shared_nonfinite_error_stats(out_op_5d, ref3_out)
    st_op_c = shared_nonfinite_error_stats(out_op_c, ref3_out)

    # 1C-3b: #2 gpt-o3_triton_c3c0cc via live FlashInfer wrapper on 5D paged KV (copy bomb!)
    ts_o3 = _make_mini_traceset(work_dir / "ts_o3", d_dec8, sol_o3, axes3, hw_str="NVIDIA B200", speedup=7017.51)
    rt_o3 = ApplyRuntime(ts_o3, ApplyConfig(aot_ratio=0.0))
    with rt_o3, DispatchSpy(rt_o3) as spy_o3:
        wr_o3 = flashinfer.decode.BatchDecodeWithPagedKVCacheWrapper(ws3, kv_layout="NHD")
        wr_o3.plan(indptr3, indices3, last_pl3, 32, 8, 128, 1, sm_scale=sm3, q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16)
        _ = wr_o3.run(q3, paged_5d)
        spy_o3.events.clear()
        out_o3_5d, prof_o3_5d = profile_cuda_window(wr_o3.run, q3, paged_5d)
        abba_o3 = measure_interleaved_abba_ms(wr_o3.run, (q3, (k3_c, v3_c)), wr_o3.run, (q3, paged_5d), warmup=2, rounds=4, iters_per_slot=3)

    st_o3_5d = shared_nonfinite_error_stats(out_o3_5d, ref3_out)
    cases["1C-3_gqa_paged_adapter_5d_live_handoff"] = {
        "opus_4080e2_5d": {
            "layer_a_events": spy_op.events,
            "layer_b_kernels_5d": prof_op_5d["cuda_kernel_names"][:10],
            "contiguous_tuple_error": st_op_c,
            "noncontig_5d_error": st_op_5d,
            "silent_corruption_confirmed": bool(st_op_c["passed"] and not st_op_5d["passed"]),
            "b200_trace_dispatched_on_current_gpu": hw["gpu_name"],
        },
        "gpt_o3_c3c0cc_5d": {
            "layer_a_events": spy_o3.events[:2],
            "layer_b_kernels_5d": prof_o3_5d["cuda_kernel_names"][:10],
            "layer_b_copy_ops_5d": prof_o3_5d["cpu_copy_ops"],
            "noncontig_5d_error": st_o3_5d,
            "contig_vs_5d_abba": abba_o3,
            "copy_bomb_confirmed": bool(abba_o3["ratio_b_over_a"] >= 3.0),
        },
    }
    print(f"   -> opus_4080e2 live 5D max_abs={st_op_5d['max_abs']:.4f} (contig={st_op_c['max_abs']:.4f}); o3_c3c0cc 5D slowdown={abba_o3['ratio_b_over_a']:.2f}x", flush=True)
    del k3_c, v3_c, paged_5d, ws3
    torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # Case 1C-4: GQAPagedDecodeAdapter page_size=64 ValueError crash on real official ps64 schema
    # -----------------------------------------------------------------------
    print("[1C-4] Testing GQAPagedDecodeAdapter page_size=64 against official ps64 definition (kv_last_page_len)...", flush=True)
    d_ps64 = full_ts.definitions["gqa_paged_decode_h32_kv8_d128_ps64"]
    dummy_ps64_sol = Solution(
        name="rt07_ps64_dummy",
        definition=d_ps64.name,
        author="rt07",
        spec=BuildSpec(language=SupportedLanguages.PYTHON, target_hardware=["cuda"], entry_point="main.py::run", destination_passing_style=False),
        sources=[SourceFile(path="main.py", content="def run(q, k_cache, v_cache, kv_indptr, kv_indices, kv_last_page_len, sm_scale):\n    return q\n")],
    )
    ts_ps64 = _make_mini_traceset(work_dir / "ts_ps64", d_ps64, dummy_ps64_sol, {"batch_size": 2, "num_pages": 3, "len_indptr": 3, "num_kv_indices": 3})
    rt_ps64 = ApplyRuntime(ts_ps64, ApplyConfig(aot_ratio=0.0))
    ps64_err = None
    with rt_ps64, DispatchSpy(rt_ps64) as spy_64:
        ws64 = torch.empty(32 * 1024 * 1024, dtype=torch.uint8, device="cuda")
        wr64 = flashinfer.decode.BatchDecodeWithPagedKVCacheWrapper(ws64, kv_layout="NHD")
        q64 = torch.randn(2, 32, 128, dtype=torch.bfloat16, device="cuda")
        k64 = torch.randn(3, 64, 8, 128, dtype=torch.bfloat16, device="cuda")
        v64 = torch.randn(3, 64, 8, 128, dtype=torch.bfloat16, device="cuda")
        ip64 = torch.tensor([0, 1, 3], dtype=torch.int32, device="cuda")
        ix64 = torch.arange(3, dtype=torch.int32, device="cuda")
        lpl64 = torch.tensor([32, 64], dtype=torch.int32, device="cuda")
        wr64.plan(ip64, ix64, lpl64, 32, 8, 128, 64, q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16)
        try:
            _ = wr64.run(q64, (k64, v64))
        except Exception as e:
            ps64_err = f"{type(e).__name__}: {e}"
    cases["1C-4_gqa_ps64_missing_kv_last_page_len_crash"] = {
        "crashed_with_value_error": bool(ps64_err and "ValueError" in ps64_err),
        "exception": ps64_err,
        "layer_a_events": spy_64.events,
    }
    print(f"   -> ps64 live serving exception: {ps64_err}", flush=True)

    # -----------------------------------------------------------------------
    # Case 1C-5: MLAPagedAdapter Fallback Crash via kwargs Shadowing
    # -----------------------------------------------------------------------
    print("[1C-5] Testing MLAPagedAdapter fallback crash via kwargs shadowing (mla_paged.py:157,179)...", flush=True)
    d_mla = full_ts.definitions["mla_paged_decode_h16_ckv512_kpe64_ps1"]
    sol_mla_dummy = Solution(
        name="rt07_mla_dummy",
        definition=d_mla.name,
        author="rt07",
        spec=BuildSpec(language=SupportedLanguages.PYTHON, target_hardware=["cuda"], entry_point="main.py::run", destination_passing_style=False),
        sources=[SourceFile(path="main.py", content="def run(q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices, sm_scale):\n    return q_nope\n")],
    )
    # Register trace for batch_size=99 so batch_size=2 misses and invokes _fallback!
    ts_mla = _make_mini_traceset(work_dir / "ts_mla", d_mla, sol_mla_dummy, {"batch_size": 99, "num_pages": 99, "len_indptr": 100, "num_kv_indices": 99})
    rt_mla = ApplyRuntime(ts_mla, ApplyConfig(aot_ratio=0.0, on_miss_policy="fallback_only"))
    mla_err = None
    with rt_mla, DispatchSpy(rt_mla) as spy_mla:
        ws_m = torch.empty(32 * 1024 * 1024, dtype=torch.uint8, device="cuda")
        mla_w = flashinfer.mla.BatchMLAPagedAttentionWrapper(ws_m)
        qn = torch.randn(2, 16, 512, dtype=torch.bfloat16, device="cuda")
        qp = torch.randn(2, 16, 64, dtype=torch.bfloat16, device="cuda")
        ckv = torch.randn(5, 1, 512, dtype=torch.bfloat16, device="cuda")
        kpe = torch.randn(5, 1, 64, dtype=torch.bfloat16, device="cuda")
        qo_m = torch.tensor([0, 1, 2], dtype=torch.int32, device="cuda")
        kv_m = torch.tensor([0, 3, 5], dtype=torch.int32, device="cuda")
        ix_m = torch.arange(5, dtype=torch.int32, device="cuda")
        kl_m = torch.tensor([3, 2], dtype=torch.int32, device="cuda")
        mla_w.plan(qo_m, kv_m, ix_m, kl_m, 16, 512, 64, 1, causal=True, sm_scale=1.0 / math.sqrt(192.0), q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16)
        try:
            _ = mla_w.run(qn, qp, ckv, kpe)
        except Exception as e:
            mla_err = f"{type(e).__name__}: {e}"
    cases["1C-5_mla_adapter_fallback_kwargs_shadowing_crash"] = {
        "fallback_crashed": mla_err is not None,
        "exception": mla_err,
        "layer_a_events": spy_mla.events,
    }
    print(f"   -> MLAPagedAdapter fallback exception: {mla_err}", flush=True)

    # -----------------------------------------------------------------------
    # Case 1C-6: RMSNormAdapter Silent Residual Non-Mutation & Dropped eps=1e-5
    # -----------------------------------------------------------------------
    print("[1C-6] Testing RMSNormAdapter live flashinfer.norm.fused_add_rmsnorm(eps=1e-5)...", flush=True)
    d_far = full_ts.definitions["fused_add_rmsnorm_h2048"]
    sol_o3_rms = full_ts.get_solution("gpt-o3_triton_2e18c2")
    ts_rms = _make_mini_traceset(work_dir / "ts_rms", d_far, sol_o3_rms, {"batch_size": 16}, hw_str="NVIDIA B200", speedup=131.26)
    rt_rms = ApplyRuntime(ts_rms, ApplyConfig(aot_ratio=0.0))

    # First measure ground-truth FlashInfer in-place behavior WITHOUT ApplyRuntime!
    inp_ref = torch.randn(16, 2048, dtype=torch.bfloat16, device="cuda") * 1e-2
    res_ref = torch.randn(16, 2048, dtype=torch.bfloat16, device="cuda") * 1e-2
    w_rms = torch.ones(2048, dtype=torch.bfloat16, device="cuda")
    inp_orig = inp_ref.clone()
    res_orig = res_ref.clone()

    # Baseline native FlashInfer call (eps=1e-5, Llama-3 default!)
    flashinfer.norm.fused_add_rmsnorm(inp_ref, res_ref, w_rms, eps=1e-5)
    torch.cuda.synchronize()
    native_mutated_inp = float((inp_ref - inp_orig).abs().max().item()) > 1e-3
    native_mutated_res = float((res_ref - res_orig).abs().max().item()) > 1e-4

    # Now call identical flashinfer.norm.fused_add_rmsnorm WITH ApplyRuntime dispatching gpt-o3_triton_2e18c2!
    inp_app = inp_orig.clone()
    res_app = res_orig.clone()
    with rt_rms, DispatchSpy(rt_rms) as spy_rms:
        # Warmup once
        _ = flashinfer.norm.fused_add_rmsnorm(inp_orig.clone(), res_orig.clone(), w_rms, eps=1e-5)
        spy_rms.events.clear()
        ret_app, prof_rms = profile_cuda_window(
            lambda: flashinfer.norm.fused_add_rmsnorm(inp_app, res_app, w_rms, eps=1e-5)
        )

    app_inp_diff_from_orig = float((inp_app - inp_orig).abs().max().item())
    app_res_diff_from_orig = float((res_app - res_orig).abs().max().item())
    app_res_error_vs_native = float((res_app.float() - res_ref.float()).abs().max().item())
    ret_eps_drift_vs_native = float((ret_app.float() - inp_ref.float()).abs().max().item()) if isinstance(ret_app, torch.Tensor) else float("inf")
    cases["1C-6_rmsnorm_adapter_residual_and_eps_corruption"] = {
        "native_flashinfer_mutated_input_inplace": native_mutated_inp,
        "native_flashinfer_mutated_residual_inplace": native_mutated_res,
        "apply_dispatched_solution": spy_rms.events[0]["selected_solution"] if spy_rms.events else None,
        "layer_a_events": spy_rms.events,
        "layer_b_cuda_kernels": prof_rms["cuda_kernel_names"][:10],
        "apply_input_inplace_delta": app_inp_diff_from_orig,
        "apply_residual_inplace_delta": app_res_diff_from_orig,
        "apply_residual_error_vs_native_flashinfer": app_res_error_vs_native,
        "apply_returned_tensor_eps1e5_drift_vs_native": ret_eps_drift_vs_native,
        "silent_inplace_corruption_confirmed": bool(native_mutated_res and app_res_diff_from_orig == 0.0 and app_inp_diff_from_orig == 0.0),
    }
    print(f"   -> RMSNormAdapter: native mutated res={native_mutated_res}, apply res delta={app_res_diff_from_orig}, eps=1e-5 drift={ret_eps_drift_vs_native:.4f}", flush=True)

    # -----------------------------------------------------------------------
    # Case 1C-7: ApplyTable Hardware-Blind & Partial-Pass def_best Selection
    # -----------------------------------------------------------------------
    print("[1C-7] Testing ApplyTable hardware-blind (B200->current GPU) and partial-pass def_best selection...", flush=True)
    dn_pre8 = "gqa_paged_prefill_causal_h32_kv8_d128_ps1"
    # Build ApplyTable from real flashinfer-trace traces for dn_pre8 with relaxed rtol
    sub_ts_pre8 = TraceSet(
        root=trace_root,
        definitions={dn_pre8: full_ts.definitions[dn_pre8]},
        solutions={dn_pre8: full_ts.solutions[dn_pre8]},
        traces={dn_pre8: full_ts.traces[dn_pre8]},
    )
    from flashinfer_bench.apply.config import ApplyConfigRegistry
    tbl_pre8 = ApplyTable._build(sub_ts_pre8, ApplyConfigRegistry(default=ApplyConfig(max_atol=1e-2, max_rtol=1e6, aot_ratio=0.0, on_miss_policy="use_def_best")))
    def_best_sol = tbl_pre8.def_best.get(dn_pre8)
    # Count how many PASSED vs FAILED traces def_best_sol actually had!
    db_traces = [t for t in full_ts.traces[dn_pre8] if t.solution == def_best_sol and t.evaluation]
    db_pass = sum(1 for t in db_traces if t.evaluation.status.value == "PASSED")
    db_fail = len(db_traces) - db_pass
    db_hw = sorted({t.evaluation.environment.hardware for t in db_traces})

    cases["1C-7_apply_table_hardware_blind_and_partial_pass_def_best"] = {
        "definition": dn_pre8,
        "current_silicon_gpu": hw["gpu_name"],
        "selected_def_best_solution": def_best_sol,
        "def_best_recorded_hardware": db_hw,
        "def_best_passed_traces": db_pass,
        "def_best_failed_traces": db_fail,
        "hardware_mismatch_unfiltered": hw["gpu_name"] not in db_hw,
        "partial_pass_solution_promoted_as_def_best": db_fail > 0,
    }
    print(f"   -> ApplyTable def_best={def_best_sol} (hw={db_hw} vs live {hw['gpu_name']}, pass={db_pass}, fail={db_fail})", flush=True)

    # Evaluate Stage 1C Kill Switch from program.md
    c1_pass = overall_attn_drop >= 0.90
    c2_pass = cases["1C-2_linear_adapter_100pct_silent_fallback"]["silent_fallback_rate"] == 1.0
    c4_pass = cases["1C-4_gqa_ps64_missing_kv_last_page_len_crash"]["crashed_with_value_error"]
    c6_pass = cases["1C-6_rmsnorm_adapter_residual_and_eps_corruption"]["silent_inplace_corruption_confirmed"]
    if c1_pass and c2_pass and c4_pass and c6_pass:
        verdict_1c = "PASS_H2_CONFIRMED"
    elif c2_pass or c4_pass or c6_pass or overall_attn_drop >= 0.10:
        verdict_1c = "PARTIAL_SCOPED_H2"
    else:
        verdict_1c = "KILL_SWITCH_H2_FALSIFIED"

    receipt = {
        "stage": "stage1c_apply_dispatch_receipts",
        "timestamp_utc": utc_now(),
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "hardware": hw,
        "summary": {
            "default_apply_attention_key_drop_rate": overall_attn_drop,
            "linear_adapter_silent_fallback_rate": cases["1C-2_linear_adapter_100pct_silent_fallback"]["silent_fallback_rate"],
            "opus_4080e2_live_5d_corruption_confirmed": cases["1C-3_gqa_paged_adapter_5d_live_handoff"]["opus_4080e2_5d"]["silent_corruption_confirmed"],
            "o3_c3c0cc_live_5d_copy_bomb_confirmed": cases["1C-3_gqa_paged_adapter_5d_live_handoff"]["gpt_o3_c3c0cc_5d"]["copy_bomb_confirmed"],
            "ps64_kv_last_page_len_crash_confirmed": c4_pass,
            "mla_fallback_kwargs_shadowing_crash_confirmed": cases["1C-5_mla_adapter_fallback_kwargs_shadowing_crash"]["fallback_crashed"],
            "rmsnorm_inplace_residual_corruption_confirmed": c6_pass,
            "apply_table_hardware_mismatch_unfiltered": cases["1C-7_apply_table_hardware_blind_and_partial_pass_def_best"]["hardware_mismatch_unfiltered"],
            "apply_table_partial_pass_def_best_promoted": cases["1C-7_apply_table_hardware_blind_and_partial_pass_def_best"]["partial_pass_solution_promoted_as_def_best"],
            "stage1c_verdict": verdict_1c,
        },
        "cases": cases,
    }
    write_json_receipt(args.out, receipt)
    print(f"[stage1c] DONE -> {verdict_1c}", flush=True)


if __name__ == "__main__":
    main()
