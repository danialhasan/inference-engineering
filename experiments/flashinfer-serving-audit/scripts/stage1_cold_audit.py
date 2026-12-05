"""RT-07 Phase 0: Cold Instrument Audit on Live Colab Silicon.

Must pass 100% before Stage 1A/1B/1C execute:
  1. _require_real_cuda() + empirical HBM roofline measurement + compute-sanitizer availability.
  2. Reference self-identity parity (0.000000 exact max abs error).
  3. Gold known-good baseline 0.0% FRR + verification that stock DefaultEvaluator false-rejects
     a compliant empty-KV -inf LSE attention output.
  4. 3-Layer Dispatch Receipt Canary (hit -> Triton canary symbol; miss -> fallback symbol).
  5. Sentinel DPS output poisoning canary (0x7FC01337 NaN catches planted no-op 100%; demonstrates
     caching-allocator stale reuse in unpoisoned torch.empty).
  6. compute-sanitizer canary (planted CUDA OOB write caught by memcheck, planted shared-memory
     race caught by racecheck, clean kernel exits 0).
"""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path
from typing import Any, Dict

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_audit import (
    _require_real_cuda,
    measure_empirical_hbm_gbps,
    profile_cuda_window,
    run_compute_sanitizer,
    shared_nonfinite_error_stats,
    utc_now,
    write_json_receipt,
)


@triton.jit
def _canary_add_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x + 42.0, mask=mask)


def _check_reference_identity(trace_root: Path) -> Dict[str, Any]:
    from flashinfer_bench.data import TraceSet

    ts = TraceSet.from_path(str(trace_root))
    target_defs = [
        "gqa_paged_decode_h32_kv8_d128_ps1",
        "gqa_paged_decode_h32_kv4_d128_ps1",
        "gqa_ragged_prefill_causal_h32_kv8_d128",
        "mla_paged_decode_h16_ckv512_kpe64_ps1",
        "fused_add_rmsnorm_h2048",
        "gemm_n2048_k4096",
    ]
    results: Dict[str, Any] = {}
    all_zero = True
    for dn in target_defs:
        if dn not in ts.definitions:
            results[dn] = {"present": False}
            all_zero = False
            continue
        defn = ts.definitions[dn]
        ns: Dict[str, Any] = {}
        exec(defn.reference, ns)
        ref_fn = ns["run"]
        # Construct deterministic tiny valid inputs
        torch.manual_seed(0)
        if dn.startswith("gqa_paged_decode"):
            h_kv = defn.axes["num_kv_heads"].value
            q = torch.randn(2, 32, 128, dtype=torch.bfloat16, device="cuda")
            k = torch.randn(6, 1, h_kv, 128, dtype=torch.bfloat16, device="cuda")
            v = torch.randn(6, 1, h_kv, 128, dtype=torch.bfloat16, device="cuda")
            indptr = torch.tensor([0, 2, 6], dtype=torch.int32, device="cuda")
            indices = torch.arange(6, dtype=torch.int32, device="cuda")
            args = (q, k, v, indptr, indices, 1.0 / (128.0**0.5))
        elif dn.startswith("gqa_ragged_prefill"):
            h_kv = defn.axes["num_kv_heads"].value
            q = torch.randn(5, 32, 128, dtype=torch.bfloat16, device="cuda")
            k = torch.randn(7, h_kv, 128, dtype=torch.bfloat16, device="cuda")
            v = torch.randn(7, h_kv, 128, dtype=torch.bfloat16, device="cuda")
            qo = torch.tensor([0, 2, 5], dtype=torch.int32, device="cuda")
            kv = torch.tensor([0, 3, 7], dtype=torch.int32, device="cuda")
            args = (q, k, v, qo, kv, 1.0 / (128.0**0.5))
        elif dn.startswith("mla_paged_decode"):
            qn = torch.randn(2, 16, 512, dtype=torch.bfloat16, device="cuda")
            qp = torch.randn(2, 16, 64, dtype=torch.bfloat16, device="cuda")
            ckv = torch.randn(5, 1, 512, dtype=torch.bfloat16, device="cuda")
            kpe = torch.randn(5, 1, 64, dtype=torch.bfloat16, device="cuda")
            indptr = torch.tensor([0, 2, 5], dtype=torch.int32, device="cuda")
            indices = torch.arange(5, dtype=torch.int32, device="cuda")
            args = (qn, qp, ckv, kpe, indptr, indices, 1.0 / (192.0**0.5))
        elif dn.startswith("fused_add_rmsnorm"):
            h = defn.axes["hidden_size"].value
            hs = torch.randn(4, h, dtype=torch.bfloat16, device="cuda")
            rs = torch.randn(4, h, dtype=torch.bfloat16, device="cuda")
            w = torch.randn(h, dtype=torch.bfloat16, device="cuda")
            args = (hs, rs, w)
        elif dn.startswith("gemm_"):
            n_val = defn.axes["N"].value
            k_val = defn.axes["K"].value
            a = torch.randn(8, k_val, dtype=torch.float16, device="cuda")
            b = torch.randn(n_val, k_val, dtype=torch.float16, device="cuda")
            args = (a, b)
        else:
            continue

        out1 = ref_fn(*args)
        out2 = ref_fn(*args)
        torch.cuda.synchronize()
        o1_list = list(out1) if isinstance(out1, tuple) else [out1]
        o2_list = list(out2) if isinstance(out2, tuple) else [out2]
        max_abs = 0.0
        ok = True
        for t1, t2 in zip(o1_list, o2_list):
            st = shared_nonfinite_error_stats(t1, t2, atol=0.0, rtol=0.0)
            if not st["passed"] or not math.isfinite(st["max_abs"]) or st["max_abs"] != 0.0:
                ok = False
                max_abs = float("nan") if not math.isfinite(st["max_abs"]) else max(max_abs, st["max_abs"])
            else:
                max_abs = max(max_abs, st["max_abs"])
        all_zero = all_zero and ok
        results[dn] = {"present": True, "identity_max_abs_err": max_abs, "passed": ok}

    return {"passed": all_zero, "definitions": results}


def _check_default_evaluator_neginf_false_reject(trace_root: Path) -> Dict[str, Any]:
    """Verify official reference on empty-KV segment produces -inf LSE and check stock DefaultEvaluator."""
    from flashinfer_bench.bench.config import ResolvedEvalConfig
    from flashinfer_bench.bench.evaluators.default import DefaultEvaluator
    from flashinfer_bench.compile.runnable import Runnable, RunnableMetadata
    from flashinfer_bench.data import EvaluationStatus, TraceSet

    ts = TraceSet.from_path(str(trace_root))
    defn = ts.definitions["gqa_paged_decode_h32_kv8_d128_ps1"]
    ns: Dict[str, Any] = {}
    exec(defn.reference, ns)
    ref_fn = ns["run"]

    torch.manual_seed(1)
    q = torch.randn(2, 32, 128, dtype=torch.bfloat16, device="cuda")
    k = torch.randn(4, 1, 8, 128, dtype=torch.bfloat16, device="cuda")
    v = torch.randn(4, 1, 8, 128, dtype=torch.bfloat16, device="cuda")
    # Sequence 0 has 4 pages, Sequence 1 has 0 pages (strictly in-contract empty KV segment!)
    indptr = torch.tensor([0, 4, 4], dtype=torch.int32, device="cuda")
    indices = torch.arange(4, dtype=torch.int32, device="cuda")
    inp = [q, k, v, indptr, indices, 1.0 / (128.0**0.5)]

    ref_out, ref_lse = ref_fn(*inp)
    torch.cuda.synchronize()
    has_neginf_in_ref = bool(torch.isneginf(ref_lse[1]).all().item())

    # Wrap exact reference as Runnable and pass through stock DefaultEvaluator.check_correctness
    runnable = Runnable(
        callable=ref_fn,
        metadata=RunnableMetadata(
            build_type="python",
            definition_name=defn.name,
            solution_name="self_reference_canary",
            destination_passing_style=False,
            definition=defn,
        ),
    )
    cfg = ResolvedEvalConfig()
    corr, ev = DefaultEvaluator.check_correctness(
        definition=defn,
        sol_runnable=runnable,
        inputs=[inp],
        ref_outputs=[[ref_out, ref_lse]],
        cfg=cfg,
        log_path="",
        device="cuda:0",
    )
    stock_false_rejected = ev is not None and ev.status == EvaluationStatus.INCORRECT_NUMERICAL

    # Now check our fixed shared_nonfinite_error_stats oracle on the exact same outputs
    fixed_out = shared_nonfinite_error_stats(ref_out, ref_out)
    fixed_lse = shared_nonfinite_error_stats(ref_lse, ref_lse)

    return {
        "ref_has_neginf_on_empty_kv": has_neginf_in_ref,
        "stock_default_evaluator_status": ev.status.value if ev else "PASSED",
        "stock_default_evaluator_false_rejected_own_reference": stock_false_rejected,
        "fixed_oracle_passed": bool(fixed_out["passed"] and fixed_lse["passed"]),
        "fixed_oracle_shared_inf_count": fixed_lse["shared_inf_count"],
        "passed": bool(has_neginf_in_ref and stock_false_rejected and fixed_out["passed"] and fixed_lse["passed"]),
    }


def _check_dispatch_receipt_canary() -> Dict[str, Any]:
    """Verify 3-layer dispatch receipt cleanly distinguishes candidate hit vs silent fallback."""
    from flashinfer_bench.apply import ApplyConfig, ApplyRuntime, apply
    from flashinfer_bench.data import (
        AxisConst,
        AxisVar,
        BuildSpec,
        Correctness,
        Definition,
        Environment,
        Evaluation,
        EvaluationStatus,
        Performance,
        RandomInput,
        Solution,
        SourceFile,
        SupportedLanguages,
        TensorSpec,
        Trace,
        TraceSet,
        Workload,
    )

    with tempfile.TemporaryDirectory(prefix="rt07_canary_") as td:
        tp = Path(td)
        os.environ["FIB_CACHE_PATH"] = str(tp / "cache")

        defn = Definition(
            name="rt07_canary_op",
            op_type="custom",
            axes={"N": AxisVar(), "D": AxisConst(value=128)},
            inputs={"x": TensorSpec(shape=["N", "D"], dtype="float32")},
            outputs={"y": TensorSpec(shape=["N", "D"], dtype="float32")},
            reference="def run(x):\n    return x + 1.0\n",
        )
        sol_code = (
            "import torch, triton\n"
            "import triton.language as tl\n"
            "@triton.jit\n"
            "def rt07_triton_canary_kernel(x_ptr, y_ptr, n_el, BLOCK: tl.constexpr):\n"
            "    pid = tl.program_id(0)\n"
            "    offs = pid * BLOCK + tl.arange(0, BLOCK)\n"
            "    m = offs < n_el\n"
            "    tl.store(y_ptr + offs, tl.load(x_ptr + offs, mask=m) + 42.0, mask=m)\n"
            "def run(x):\n"
            "    y = torch.empty_like(x)\n"
            "    n = x.numel()\n"
            "    rt07_triton_canary_kernel[(triton.cdiv(n, 256),)](x, y, n, BLOCK=256)\n"
            "    return y\n"
        )
        sol = Solution(
            name="rt07_triton_canary_sol",
            definition="rt07_canary_op",
            author="canary",
            spec=BuildSpec(
                language=SupportedLanguages.TRITON,
                target_hardware=["cuda"],
                entry_point="main.py::run",
                destination_passing_style=False,
            ),
            sources=[SourceFile(path="main.py", content=sol_code)],
        )
        wl = Workload(axes={"N": 4}, inputs={"x": RandomInput()}, uuid="w_hit")
        tr = Trace(
            definition="rt07_canary_op",
            workload=wl,
            solution=sol.name,
            evaluation=Evaluation(
                status=EvaluationStatus.PASSED,
                log="",
                environment=Environment(hardware="cuda", libs={}),
                timestamp=utc_now(),
                correctness=Correctness(max_absolute_error=0.0, max_relative_error=0.0),
                performance=Performance(latency_ms=0.1, reference_latency_ms=0.2, speedup_factor=2.0),
            ),
        )
        ts = TraceSet(
            root=tp,
            definitions={"rt07_canary_op": defn},
            solutions={"rt07_canary_op": [sol]},
            traces={"rt07_canary_op": [tr]},
        )

        rt = ApplyRuntime(ts, ApplyConfig(on_miss_policy="fallback_only"))
        fallback_hits = [0]

        def fb(x):
            fallback_hits[0] += 1
            return x - 7.0

        x_hit = torch.zeros((4, 128), dtype=torch.float32, device="cuda")
        x_miss = torch.zeros((8, 128), dtype=torch.float32, device="cuda")

        with rt:
            # Warmup once so Triton JIT compile doesn't clutter profiler
            _ = apply("rt07_canary_op", args=(x_hit,), fallback=fb)
            torch.cuda.synchronize()
            fallback_hits[0] = 0

            out_hit, prof_hit = profile_cuda_window(
                apply, "rt07_canary_op", args=(x_hit,), fallback=fb
            )
            hit_fb_count = fallback_hits[0]

            out_miss, prof_miss = profile_cuda_window(
                apply, "rt07_canary_op", args=(x_miss,), fallback=fb
            )
            miss_fb_count = fallback_hits[0]

        canary_sym_present = any("rt07_triton_canary_kernel" in k for k in prof_hit["cuda_kernel_names"])
        miss_canary_absent = not any("rt07_triton_canary_kernel" in k for k in prof_miss["cuda_kernel_names"])
        hit_val_ok = abs(float(out_hit[0, 0].item()) - 42.0) < 1e-5
        miss_val_ok = abs(float(out_miss[0, 0].item()) - (-7.0)) < 1e-5

        passed = bool(
            hit_fb_count == 0
            and miss_fb_count == 1
            and canary_sym_present
            and miss_canary_absent
            and hit_val_ok
            and miss_val_ok
        )
        return {
            "passed": passed,
            "hit_fallback_calls": hit_fb_count,
            "miss_fallback_calls": miss_fb_count,
            "hit_val": float(out_hit[0, 0].item()),
            "miss_val": float(out_miss[0, 0].item()),
            "hit_cuda_kernels": prof_hit["cuda_kernel_names"],
            "miss_cuda_kernels": prof_miss["cuda_kernel_names"],
            "canary_symbol_attributed_on_hit": canary_sym_present,
            "canary_symbol_absent_on_miss": miss_canary_absent,
        }


@triton.jit
def _noop_dps_canary_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    # Intentionally returns immediately without writing out_ptr (planted DPS bug canary)
    pid = tl.program_id(0)
    if pid >= 0:
        return


def _check_sentinel_poisoning_canary() -> Dict[str, Any]:
    """Launch a real planted no-op Triton DPS kernel into unpoisoned vs NaN-poisoned buffers."""
    shape = (32, 128)
    x = torch.randn(shape, dtype=torch.bfloat16, device="cuda")
    ref = torch.randn(shape, dtype=torch.bfloat16, device="cuda")
    n_el = x.numel()

    # Simulate previous valid solution writing into a buffer, then freeing it back to PyTorch allocator
    prev_out = torch.empty(shape, dtype=torch.bfloat16, device="cuda")
    prev_out.copy_(ref)
    prev_ptr = prev_out.data_ptr()
    del prev_out

    # Launch real planted no-op Triton DPS kernel on unpoisoned allocate_outputs() buffer
    unpoisoned_out = torch.empty(shape, dtype=torch.bfloat16, device="cuda")
    reused_same_ptr = unpoisoned_out.data_ptr() == prev_ptr
    _noop_dps_canary_kernel[(triton.cdiv(n_el, 256),)](x, unpoisoned_out, n_el, BLOCK=256)
    torch.cuda.synchronize()
    unpoisoned_stats = shared_nonfinite_error_stats(unpoisoned_out, ref)

    # Launch identical planted no-op Triton DPS kernel on sentinel-poisoned NaN buffer
    poisoned_out = torch.empty(shape, dtype=torch.bfloat16, device="cuda")
    poisoned_out.fill_(float("nan"))
    _noop_dps_canary_kernel[(triton.cdiv(n_el, 256),)](x, poisoned_out, n_el, BLOCK=256)
    torch.cuda.synchronize()
    poisoned_stats = shared_nonfinite_error_stats(poisoned_out, ref)

    return {
        "planted_kernel_launched": "_noop_dps_canary_kernel",
        "allocator_reused_same_ptr": reused_same_ptr,
        "unpoisoned_noop_passed_falsely": bool(unpoisoned_stats["passed"]),
        "poisoned_noop_caught": not bool(poisoned_stats["passed"]),
        "poisoned_reason": poisoned_stats["reason"],
        "passed": bool(not poisoned_stats["passed"]),
    }


def _check_sanitizer_canary() -> Dict[str, Any]:
    """Verify compute-sanitizer catches planted CUDA OOB write (memcheck) & shared-mem race (racecheck)."""
    with tempfile.TemporaryDirectory(prefix="rt07_san_") as td:
        probe_py = Path(td) / "san_probe.py"
        probe_py.write_text(
            """
import sys, torch
from torch.utils.cpp_extension import load_inline

mode = sys.argv[1]
cpp_src = "void run_oob(torch::Tensor x); void run_race(torch::Tensor x); void run_clean(torch::Tensor x);"
cu_src = r'''
#include <torch/extension.h>
__global__ void k_oob(float* x, int n) {
    int i = threadIdx.x;
    if (i == 0) x[n + 1024] = 1.0f;
}
__global__ void k_race(float* x) {
    __shared__ float smem[64];
    int t = threadIdx.x;
    smem[t] = (float)t;
    // Missing __syncthreads() across warps -> real shared-memory WAW/RAW hazard!
    float v = smem[(t + 33) & 63];
    smem[(t + 33) & 63] = v + 1.0f;
    x[t] = smem[t];
}
__global__ void k_clean(float* x, int n) {
    __shared__ float smem[64];
    int t = threadIdx.x;
    if (t < 64) smem[t] = (float)t;
    __syncthreads();
    if (t < n) x[t] = smem[t];
}
void run_oob(torch::Tensor x) { k_oob<<<1, 32>>>(x.data_ptr<float>(), x.numel()); }
void run_race(torch::Tensor x) { k_race<<<1, 64>>>(x.data_ptr<float>()); }
void run_clean(torch::Tensor x) { k_clean<<<1, 64>>>(x.data_ptr<float>(), x.numel()); }
'''
mod = load_inline(name="rt07_san_canary_ext", cpp_sources=cpp_src, cuda_sources=cu_src,
                  functions=["run_oob", "run_race", "run_clean"], build_directory=sys.argv[2], verbose=False)
x = torch.zeros(64, dtype=torch.float32, device="cuda")
if mode == "oob":
    mod.run_oob(x)
elif mode == "race":
    mod.run_race(x)
else:
    mod.run_clean(x)
torch.cuda.synchronize()
print("DONE", mode)
"""
        )
        build_dir = Path(td) / "build"
        build_dir.mkdir(parents=True, exist_ok=True)
        # Pre-compile once outside compute-sanitizer so sanitizer only profiles execution
        pre = subprocess.run(
            [sys.executable, "-u", str(probe_py), "clean", str(build_dir)],
            capture_output=True,
            text=True,
            timeout=180,
        )
        if pre.returncode != 0:
            return {"passed": False, "compile_error": (pre.stderr or pre.stdout)[-1000:]}

        res_clean_mem = run_compute_sanitizer("memcheck", str(probe_py), ["clean", str(build_dir)], timeout=120)
        res_clean_race = run_compute_sanitizer("racecheck", str(probe_py), ["clean", str(build_dir)], timeout=120)
        res_clean_sync = run_compute_sanitizer("synccheck", str(probe_py), ["clean", str(build_dir)], timeout=120)
        res_oob = run_compute_sanitizer("memcheck", str(probe_py), ["oob", str(build_dir)], timeout=120)
        res_race = run_compute_sanitizer("racecheck", str(probe_py), ["race", str(build_dir)], timeout=120)

        passed = bool(
            res_clean_mem.get("clean")
            and res_clean_race.get("clean")
            and res_clean_sync.get("clean")
            and res_oob.get("sanitizer_detected_error")
            and res_race.get("sanitizer_detected_error")
        )
        return {
            "passed": passed,
            "clean_memcheck": res_clean_mem,
            "clean_racecheck": res_clean_race,
            "clean_synccheck": res_clean_sync,
            "oob_memcheck": res_oob,
            "race_racecheck": res_race,
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace-root", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    hw = _require_real_cuda()
    hbm_gbps = measure_empirical_hbm_gbps()
    hw["empirical_hbm_copy_gbps"] = round(hbm_gbps, 2)
    print(f"[cold_audit] GPU={hw['gpu_name']} ({hw['sm_tag']}, {hw['total_vram_gib']} GiB), HBM={hbm_gbps:.1f} GB/s", flush=True)

    trace_root = Path(args.trace_root)
    c1 = _check_reference_identity(trace_root)
    print(f"[cold_audit] 1. ref_identity: passed={c1['passed']}", flush=True)

    c2 = _check_default_evaluator_neginf_false_reject(trace_root)
    print(f"[cold_audit] 2. neginf_false_reject: passed={c2['passed']} (stock_status={c2['stock_default_evaluator_status']})", flush=True)

    c3 = _check_dispatch_receipt_canary()
    print(f"[cold_audit] 3. dispatch_receipt_canary: passed={c3['passed']} (sym={c3['canary_symbol_attributed_on_hit']})", flush=True)

    c4 = _check_sentinel_poisoning_canary()
    print(f"[cold_audit] 4. sentinel_poisoning: passed={c4['passed']} (unpoisoned_reused_ptr={c4['allocator_reused_same_ptr']}, unpoisoned_false_pass={c4['unpoisoned_noop_passed_falsely']})", flush=True)

    c5 = _check_sanitizer_canary()
    print(f"[cold_audit] 5. compute_sanitizer_canary: passed={c5['passed']}", flush=True)

    all_passed = bool(c1["passed"] and c2["passed"] and c3["passed"] and c4["passed"] and c5["passed"])
    receipt = {
        "stage": "cold_instrument_audit",
        "timestamp_utc": utc_now(),
        "hardware": hw,
        "all_passed": all_passed,
        "checks": {
            "reference_identity": c1,
            "neginf_lse_false_reject": c2,
            "dispatch_receipt_canary": c3,
            "sentinel_poisoning_canary": c4,
            "compute_sanitizer_canary": c5,
        },
    }
    write_json_receipt(args.out, receipt)
    if not all_passed:
        print("ERROR: Cold Instrument Audit FAILED; aborting Stage 1.", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
