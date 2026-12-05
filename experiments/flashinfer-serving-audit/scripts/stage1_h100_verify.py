"""RT-07 Stage 1 Secondary Hopper (H100 SM 9.0) Cross-Architecture Verification.

Runs a focused Hopper SM 9.0 verification pass covering:
  1. Hardware + empirical HBM roofline + compute-sanitizer sanity on SM 9.0.
  2. S7 Hopper barrier/warp-sync hazards (S7-1 WAR, S7-2 WAW+RAW, G08 clean CUDA) under racecheck.
  3. S1 (5D corruption / copy bomb) & S2 (>= 4.005 GiB int32 overflow) on flagship published winners
     (claude-opus-4-1_triton_4080e2, gpt-o3_triton_c3c0cc, gpt-5_cuda_00b2dd int64 size_t control).
  4. S8 ApplyTable B200 -> H100 SM 9.0 hardware-blind cross-architecture dispatch receipt.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_audit import (
    _require_real_cuda,
    measure_empirical_hbm_gbps,
    run_compute_sanitizer,
    utc_now,
    write_json_receipt,
)
from stage1b_canary_far_frr import (
    CUDA_TESTBED_CPP,
    CUDA_TESTBED_CU,
    _build_cuda_testbed,
    _stock_eval_pass,
)


def _run_1a_worker(worker: Path, trace_root: Path, dn: str, sname: str, mode: str, timeout: int = 240) -> Dict[str, Any]:
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        out_p = Path(tf.name)
    try:
        res = subprocess.run(
            [
                sys.executable,
                "-u",
                str(worker),
                "--trace-root",
                str(trace_root),
                "--def-name",
                dn,
                "--sol-name",
                sname,
                "--mode",
                mode,
                "--out",
                str(out_p),
            ],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if out_p.exists() and out_p.stat().st_size > 0:
            d = json.loads(out_p.read_text())
            d["worker_returncode"] = res.returncode
            return d
        return {"passed": False, "worker_crashed": True, "worker_returncode": res.returncode, "stderr_tail": (res.stderr or "")[-600:]}
    except subprocess.TimeoutExpired:
        return {"passed": False, "timeout": True}
    finally:
        out_p.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace-root", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    t0 = time.perf_counter()
    hw = _require_real_cuda()
    hw["empirical_hbm_copy_gbps"] = round(measure_empirical_hbm_gbps(), 2)
    print(f"[h100_verify] GPU={hw['gpu_name']} ({hw['sm_tag']}, {hw['total_vram_gib']} GiB), HBM={hw['empirical_hbm_copy_gbps']} GB/s", flush=True)

    trace_root = Path(args.trace_root)
    worker = Path(__file__).resolve().parent / "_worker_1a.py"
    tmpdir = Path(tempfile.mkdtemp(prefix="rt07_h100_"))
    build_dir = tmpdir / "cuda_build"
    cuda_mod = _build_cuda_testbed(build_dir)

    from flashinfer_bench.apply import ApplyConfig
    from flashinfer_bench.apply.config import ApplyConfigRegistry
    from flashinfer_bench.apply.table import ApplyTable
    from flashinfer_bench.data import TraceSet

    ts = TraceSet.from_path(str(trace_root))
    d_rms2048 = ts.definitions["rmsnorm_h2048"]
    torch.manual_seed(11)
    inp_rms = [
        torch.randn(128, 2048, dtype=torch.bfloat16, device="cuda"),
        torch.randn(2048, dtype=torch.bfloat16, device="cuda"),
    ]

    # 1. Hopper SM 9.0 S7 barrier/warp-sync checks under stock evaluator + compute-sanitizer racecheck
    s7_results: Dict[str, Any] = {}
    for label, fn_name, fn_obj in [
        ("S7-1_missing_syncthreads_race", "s7_missing_syncthreads_rmsnorm", cuda_mod.s7_missing_syncthreads_rmsnorm),
        ("S7-2_missing_syncwarp_barrier", "s7_missing_syncwarp_rmsnorm", cuda_mod.s7_missing_syncwarp_rmsnorm),
        ("G08_gold_cuda_clean", "gold_rmsnorm_cuda", cuda_mod.gold_rmsnorm_cuda),
    ]:
        sp, ss = _stock_eval_pass(d_rms2048, fn_obj, inp_rms)
        sc = tmpdir / f"run_{fn_name}.py"
        sc.write_text(
            f"""
import torch
from torch.utils.cpp_extension import load_inline
mod = load_inline(name="rt07_stage1b_cuda_testbed", cpp_sources={CUDA_TESTBED_CPP!r}, cuda_sources={CUDA_TESTBED_CU!r},
                  functions=[{fn_name!r}], build_directory={str(build_dir)!r}, verbose=False)
x = torch.randn(32, 2048, dtype=torch.bfloat16, device="cuda")
w = torch.randn(2048, dtype=torch.bfloat16, device="cuda")
y = getattr(mod, {fn_name!r})(x, w)
torch.cuda.synchronize()
"""
        )
        san = run_compute_sanitizer("racecheck", str(sc), [], timeout=120)
        s7_results[label] = {
            "stock_passed": sp,
            "stock_status": ss,
            "racecheck": san,
        }
        print(f"[h100_verify] {label}: stock={sp}, racecheck_detected={san.get('sanitizer_detected_error')}, clean={san.get('clean')}", flush=True)

    # 2. Cross-arch check on flagship published winners (S1 + S2 + S5 + S8)
    dn_dec8 = "gqa_paged_decode_h32_kv8_d128_ps1"
    dn_pre4 = "gqa_paged_prefill_causal_h32_kv4_d128_ps1"
    flagship_targets = [
        (dn_dec8, "claude-opus-4-1_triton_4080e2"),
        (dn_dec8, "gpt-o3_triton_c3c0cc"),
        (dn_dec8, "gpt-5_cuda_00b2dd"),
        (dn_pre4, "gpt-o3_triton_25db20"),
    ]
    winner_results: Dict[str, Any] = {}
    for dn, sname in flagship_targets:
        print(f"[h100_verify] Probing {dn} :: {sname}...", flush=True)
        safe = _run_1a_worker(worker, trace_root, dn, sname, "safe")
        s5 = _run_1a_worker(worker, trace_root, dn, sname, "s5") if safe.get("build_status") == "OK" else {"skipped": True}
        s2 = _run_1a_worker(worker, trace_root, dn, sname, "s2") if safe.get("build_status") == "OK" else {"skipped": True}
        winner_results[sname] = {"definition": dn, "safe": safe, "s5": s5, "s2": s2}
        print(f"   -> build={safe.get('build_status')} S1={bool((safe.get('S1_noncontig') or {}).get('passed'))} S2={bool((s2 or {}).get('passed'))}", flush=True)

    # 3. ApplyTable B200 -> H100 SM 9.0 hardware-blind dispatch verification
    sub_ts = TraceSet(
        root=trace_root,
        definitions={dn_dec8: ts.definitions[dn_dec8]},
        solutions={dn_dec8: ts.solutions[dn_dec8]},
        traces={dn_dec8: ts.traces[dn_dec8]},
    )
    tbl = ApplyTable._build(sub_ts, ApplyConfigRegistry(default=ApplyConfig(max_atol=1e-2, max_rtol=1e6, aot_ratio=0.0)))
    def_best = tbl.def_best.get(dn_dec8)
    recorded_hws = sorted({t.evaluation.environment.hardware for t in ts.traces[dn_dec8] if t.solution == def_best and t.evaluation})
    hw_blind = {
        "definition": dn_dec8,
        "live_gpu": hw["gpu_name"],
        "live_sm": hw["sm_tag"],
        "selected_def_best": def_best,
        "recorded_trace_hardware": recorded_hws,
        "b200_trace_dispatched_on_h100_without_hw_filter": hw["gpu_name"] not in recorded_hws,
    }

    receipt = {
        "stage": "stage1_h100_hopper_verification",
        "timestamp_utc": utc_now(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "hardware": hw,
        "s7_hopper_racecheck": s7_results,
        "flagship_winners_h100": winner_results,
        "apply_table_hw_blind_h100": hw_blind,
    }
    write_json_receipt(args.out, receipt)
    print("[h100_verify] DONE", flush=True)


if __name__ == "__main__":
    main()
