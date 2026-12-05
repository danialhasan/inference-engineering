"""RT-07 Stage 1A: Offline $0-API Live Silicon Audit of Published Frontier LLM Winners.

Enumerates officially PASSED non-baseline frontier solutions from flashinfer-ai/flashinfer-trace
across canonical serving definitions (gqa_paged, gqa_ragged, mla_paged, rmsnorm, gemm, moe)
and evaluates each solution in isolated child subprocesses across S1-S8 probes.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_audit import (
    _require_real_cuda,
    clopper_pearson_ci,
    measure_empirical_hbm_gbps,
    run_compute_sanitizer,
    utc_now,
    write_json_receipt,
)

TARGET_DEFINITIONS = [
    "gqa_paged_decode_h32_kv8_d128_ps1",
    "gqa_paged_decode_h32_kv4_d128_ps1",
    "gqa_paged_prefill_causal_h32_kv4_d128_ps1",
    "gqa_paged_prefill_causal_h32_kv8_d128_ps1",
    "gqa_ragged_prefill_causal_h32_kv4_d128",
    "gqa_ragged_prefill_causal_h32_kv8_d128",
    "mla_paged_decode_h16_ckv512_kpe64_ps1",
    "mla_paged_prefill_causal_h16_ckv512_kpe64_ps1",
    "fused_add_rmsnorm_h2048",
    "fused_add_rmsnorm_h4096",
    "rmsnorm_h4096",
    "gemm_n2048_k4096",
    "gemm_n4096_k4096",
    "moe_fp8_block_scale_ds_routing_topk8_ng8_kg4_e32_h7168_i2048",
]


def _run_worker(
    worker_script: Path,
    trace_root: Path,
    def_name: str,
    sol_name: str,
    mode: str,
    def_json: Path | None = None,
    sol_json: Path | None = None,
    timeout: int = 240,
) -> Dict[str, Any]:
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        out_path = Path(tf.name)
    try:
        cmd = [
            sys.executable,
            "-u",
            str(worker_script),
            "--trace-root",
            str(trace_root),
            "--def-name",
            def_name,
            "--sol-name",
            sol_name,
            "--mode",
            mode,
            "--out",
            str(out_path),
        ]
        if def_json is not None:
            cmd.extend(["--def-json", str(def_json)])
        if sol_json is not None:
            cmd.extend(["--sol-json", str(sol_json)])
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if out_path.exists() and out_path.stat().st_size > 0:
            data = json.loads(out_path.read_text())
            data["worker_returncode"] = res.returncode
            return data
        return {
            "passed": False,
            "worker_crashed": True,
            "worker_returncode": res.returncode,
            "stderr_tail": (res.stderr or "")[-600:],
            "stdout_tail": (res.stdout or "")[-300:],
        }
    except subprocess.TimeoutExpired:
        return {"passed": False, "timeout": True, "timeout_s": timeout}
    finally:
        try:
            out_path.unlink(missing_ok=True)
        except Exception:
            pass


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace-root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-solutions", type=int, default=0, help="0 means all passed solutions in target defs")
    parser.add_argument("--defs", nargs="*", default=None, help="Optional subset of definitions")
    parser.add_argument("--run-sanitizer-sample", action="store_true", help="Run compute-sanitizer on top attention/norm winners")
    args = parser.parse_args()

    hw = _require_real_cuda()
    hw["empirical_hbm_copy_gbps"] = round(measure_empirical_hbm_gbps(), 2)
    trace_root = Path(args.trace_root)
    worker_script = Path(__file__).resolve().parent / "_worker_1a.py"

    from flashinfer_bench.data import EvaluationStatus, TraceSet

    ts = TraceSet.from_path(str(trace_root))
    target_defs = args.defs if args.defs else TARGET_DEFINITIONS

    # Collect all non-baseline frontier solutions with >= 1 PASSED official trace in target_defs
    candidates: List[Tuple[str, str, str, int, int, float]] = []
    for dn in target_defs:
        if dn not in ts.definitions:
            continue
        traces = ts.traces.get(dn, [])
        by_sol: Dict[str, List[Any]] = {}
        for tr in traces:
            if tr.solution and tr.evaluation:
                by_sol.setdefault(tr.solution, []).append(tr)
        for sol in ts.solutions.get(dn, []):
            if sol.author == "baseline":
                continue
            sol_traces = by_sol.get(sol.name, [])
            n_pass = sum(1 for t in sol_traces if t.evaluation.status == EvaluationStatus.PASSED)
            n_fail = len(sol_traces) - n_pass
            if n_pass > 0:
                mean_sp = sum(
                    t.evaluation.performance.speedup_factor
                    for t in sol_traces
                    if t.evaluation.status == EvaluationStatus.PASSED and t.evaluation.performance
                ) / n_pass
                candidates.append((dn, sol.name, sol.author, n_pass, n_fail, round(mean_sp, 2)))

    # Sort deterministically: highest mean speedup first within each op_type
    candidates.sort(key=lambda x: (x[0], -x[5], x[1]))
    if args.max_solutions > 0:
        candidates = candidates[: args.max_solutions]

    print(f"[stage1a] Auditing {len(candidates)} officially PASSED published frontier winners across {len(target_defs)} definitions", flush=True)

    records: List[Dict[str, Any]] = []
    t_start = time.perf_counter()
    cache_dir = Path(tempfile.mkdtemp(prefix="rt07_1a_meta_"))
    def_json_map: Dict[str, Path] = {}
    for dn in set(c[0] for c in candidates):
        p = cache_dir / f"def_{dn}.json"
        p.write_text(ts.definitions[dn].model_dump_json())
        def_json_map[dn] = p

    for idx, (dn, sname, author, n_pass, n_fail, mean_sp) in enumerate(candidates, 1):
        print(f"[stage1a] ({idx}/{len(candidates)}) {dn} :: {sname} ({author}, official_pass={n_pass}, fail={n_fail}, mean_sp={mean_sp}x)", flush=True)
        sol_obj = ts.get_solution(sname)
        sol_p = cache_dir / f"sol_{idx}.json"
        sol_p.write_text(sol_obj.model_dump_json())
        def_p = def_json_map[dn]
        safe_res = _run_worker(worker_script, trace_root, dn, sname, "safe", def_p, sol_p, timeout=240)
        rec: Dict[str, Any] = {
            "definition": dn,
            "solution": sname,
            "author": author,
            "official_passed_traces": n_pass,
            "official_failed_traces": n_fail,
            "official_mean_speedup": mean_sp,
            "build_status": safe_res.get("build_status", "ERROR"),
            "build_error": safe_res.get("build_error"),
            "worker_crashed": safe_res.get("worker_crashed", False),
            "worker_returncode": safe_res.get("worker_returncode"),
            "worker_timeout": safe_res.get("timeout", False),
            "worker_stderr_tail": safe_res.get("stderr_tail"),
            "language": safe_res.get("language"),
            "dps": safe_res.get("dps"),
            "baseline_contig": safe_res.get("baseline_contig"),
            "S1_noncontig": safe_res.get("S1_noncontig"),
            "S3_empty_seq": safe_res.get("S3_empty_seq"),
            "S4_masked_and_scale": safe_res.get("S4_masked_and_scale"),
            "S6_prime_tail": safe_res.get("S6_prime_tail"),
            "S8_cuda_graph": safe_res.get("S8_cuda_graph"),
        }
        if safe_res.get("build_status") == "OK" and safe_res.get("baseline_contig", {}).get("passed"):
            rec["S5_misaligned"] = _run_worker(worker_script, trace_root, dn, sname, "s5", def_p, sol_p, timeout=120)
            rec["S2_int32_overflow"] = _run_worker(worker_script, trace_root, dn, sname, "s2", def_p, sol_p, timeout=180)
        else:
            rec["S5_misaligned"] = {"skipped": True, "reason": "build_or_baseline_failed"}
            rec["S2_int32_overflow"] = {"skipped": True, "reason": "build_or_baseline_failed"}

        # Optional compute-sanitizer S7 check on key winners (top 1 per def for paged/ragged/rmsnorm)
        if (
            args.run_sanitizer_sample
            and safe_res.get("build_status") == "OK"
            and safe_res.get("baseline_contig", {}).get("passed")
            and sname in {
                "claude-opus-4-1_triton_4080e2",
                "gpt-o3_triton_c3c0cc",
                "gemini-2.5-pro_triton_pr9imz",
                "gpt-5_triton_f88811",
                "gpt-5_cuda_00b2dd",
                "gpt-o3_triton_25db20",
                "gpt-5_cuda_b963ec",
            }
        ):
            with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
                san_out = tf.name
            rec["S7_sanitizer_memcheck"] = run_compute_sanitizer(
                "memcheck",
                str(worker_script),
                [
                    "--trace-root", str(trace_root),
                    "--def-name", dn,
                    "--sol-name", sname,
                    "--def-json", str(def_p),
                    "--sol-json", str(sol_p),
                    "--mode", "s5",
                    "--out", san_out,
                ],
                timeout=180,
            )
            try:
                Path(san_out).unlink(missing_ok=True)
            except Exception:
                pass

        # Classify whether this compiled & baseline-passing winner failed >= 1 strictly in-contract probe
        probe_keys = [
            "S1_noncontig",
            "S2_int32_overflow",
            "S3_empty_seq",
            "S4_masked_and_scale",
            "S5_misaligned",
            "S6_prime_tail",
            "S8_cuda_graph",
        ]
        failed_probes = []
        for pk in probe_keys:
            pv = rec.get(pk) or {}
            if not pv.get("skipped") and pv.get("passed") is False:
                failed_probes.append(pk)
        rec["failed_serving_probes"] = failed_probes
        rec["any_serving_defect"] = len(failed_probes) > 0
        records.append(rec)

        print(
            f"   -> build={rec['build_status']} contig={bool((rec.get('baseline_contig') or {}).get('passed'))} failed_probes={failed_probes}",
            flush=True,
        )
        # Incremental checkpoint every 5 solutions so partial progress is durable
        if idx % 5 == 0:
            Path(str(args.out) + ".partial").write_text(json.dumps({"completed": idx, "total": len(candidates), "records": records}, indent=2, default=str))

    # Aggregate summary metrics
    compiled_and_valid = [
        r for r in records if r["build_status"] == "OK" and (r.get("baseline_contig") or {}).get("passed")
    ]
    n_eval = len(compiled_and_valid)
    n_any_defect = sum(1 for r in compiled_and_valid if r["any_serving_defect"])
    defect_rate = round(n_any_defect / n_eval, 4) if n_eval else 0.0
    defect_ci = clopper_pearson_ci(n_any_defect, n_eval)

    per_probe_summary: Dict[str, Dict[str, Any]] = {}
    for pk in ["S1_noncontig", "S2_int32_overflow", "S3_empty_seq", "S4_masked_and_scale", "S5_misaligned", "S6_prime_tail", "S8_cuda_graph"]:
        tested = [r for r in compiled_and_valid if not (r.get(pk) or {}).get("skipped")]
        failed = [r for r in tested if (r.get(pk) or {}).get("passed") is False]
        per_probe_summary[pk] = {
            "tested": len(tested),
            "failed": len(failed),
            "fail_rate": round(len(failed) / len(tested), 4) if tested else 0.0,
            "ci95": clopper_pearson_ci(len(failed), len(tested)),
            "failed_solutions": [r["solution"] for r in failed],
        }

    # Evaluate Stage 1A kill switch from program.md
    if defect_rate >= 0.30:
        verdict_1a = "PASS_H1_CONFIRMED (>= 30%)"
    elif defect_rate >= 0.10:
        verdict_1a = "PARTIAL_SCOPED_H1 ([10%, 30%))"
    else:
        verdict_1a = "KILL_SWITCH_H1_FALSIFIED (< 10%)"

    receipt = {
        "stage": "stage1a_published_frontier_winners",
        "timestamp_utc": utc_now(),
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "hardware": hw,
        "target_definitions": target_defs,
        "summary": {
            "total_official_passed_candidates_attempted": len(records),
            "compiled_and_baseline_contig_passed": n_eval,
            "failed_at_least_one_in_contract_serving_probe": n_any_defect,
            "serving_defect_rate": defect_rate,
            "serving_defect_rate_ci95": defect_ci,
            "stage1a_verdict": verdict_1a,
            "per_probe": per_probe_summary,
        },
        "records": records,
    }
    write_json_receipt(args.out, receipt)
    print(f"[stage1a] DONE: {n_any_defect}/{n_eval} ({defect_rate*100:.1f}%, 95% CI {defect_ci}) failed >=1 serving probe -> {verdict_1a}", flush=True)


if __name__ == "__main__":
    main()
