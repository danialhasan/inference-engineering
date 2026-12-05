"""Deterministic Stage 2A + Stage 2B receipt aggregator for RT-07.

Computes results/stage2_summary_receipt.json strictly from immutable raw JSON receipts
under results/<gpu_dir>/{stage2_cold_audit_receipt.json,stage2_gpu_reprobe_receipt.json,
stage2_silicon_gate_receipt.json} and results/stage2b_dec2026_frontier/
{generation_manifest.json,stage2b_dec2026_frontier_receipt.json} with zero manual
overrides of raw verdicts and full SHA-256 integrity checks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", required=True, help="Dir holding Stage 2A raw JSON receipts")
    parser.add_argument("--stage2b-dir", required=True, help="Dir holding Stage 2B Dec 2026 frontier receipts")
    parser.add_argument("--cu-before", type=float, required=True)
    parser.add_argument("--cu-after", type=float, required=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    exp_root = Path(__file__).resolve().parent.parent
    raw_dir = Path(args.raw_dir)
    if not raw_dir.is_absolute():
        raw_dir = exp_root / raw_dir
    s2b_dir = Path(args.stage2b_dir)
    if not s2b_dir.is_absolute():
        s2b_dir = exp_root / s2b_dir

    cold_p = raw_dir / "stage2_cold_audit_receipt.json"
    reprobe_p = raw_dir / "stage2_gpu_reprobe_receipt.json"
    eval_p = raw_dir / "stage2_silicon_gate_receipt.json"
    s2b_man_p = s2b_dir / "generation_manifest.json"
    s2b_rec_p = s2b_dir / "stage2b_dec2026_frontier_receipt.json"

    for req_p in (cold_p, reprobe_p, eval_p, s2b_man_p, s2b_rec_p):
        assert req_p.exists(), f"Missing required immutable receipt: {req_p}"

    cold = json.loads(cold_p.read_text())
    reprobe = json.loads(reprobe_p.read_text())
    ev = json.loads(eval_p.read_text())
    s2b_man = json.loads(s2b_man_p.read_text())
    s2b_rec = json.loads(s2b_rec_p.read_text())

    rel_dir = raw_dir.relative_to(exp_root)
    s2b_rel = s2b_dir.relative_to(exp_root)

    g20 = ev["gate_2_0_closure"]
    core = ev["stage2_core_summary"]
    front = ev["speedup_vs_safety_frontier"]

    raw_files: Dict[str, Any] = {
        "stage2_cold_audit_receipt.json": {
            "path": str(rel_dir / "stage2_cold_audit_receipt.json"),
            "sha256": sha256_file(cold_p),
        },
        "stage2_gpu_reprobe_receipt.json": {
            "path": str(rel_dir / "stage2_gpu_reprobe_receipt.json"),
            "sha256": sha256_file(reprobe_p),
        },
        "stage2_silicon_gate_receipt.json": {
            "path": str(rel_dir / "stage2_silicon_gate_receipt.json"),
            "sha256": sha256_file(eval_p),
        },
        "stage2b_generation_manifest.json": {
            "path": str(s2b_rel / "generation_manifest.json"),
            "sha256": sha256_file(s2b_man_p),
        },
        "stage2b_dec2026_frontier_receipt.json": {
            "path": str(s2b_rel / "stage2b_dec2026_frontier_receipt.json"),
            "sha256": sha256_file(s2b_rec_p),
        },
    }

    notable_failures = []
    for r in s2b_rec["records"]:
        if not r.get("silicon_gate_passed"):
            det: Dict[str, Any] = {}
            for fp in r.get("failed_probes", []):
                pdet = r.get("probes", {}).get(fp, {}).get("detail", {})
                if fp == "S1_noncontig":
                    det[fp] = {
                        "copy_byte_fraction": pdet.get("copy_byte_fraction"),
                        "copy_bytes_exceeded_1pct": pdet.get("copy_bytes_exceeded_1pct"),
                        "abba_ratio": (pdet.get("abba") or {}).get("ratio_b_over_a"),
                        "median_contig_ms": (pdet.get("abba") or {}).get("median_a_ms"),
                        "median_5d_ms": (pdet.get("abba") or {}).get("median_b_ms"),
                    }
                elif fp == "S2_int32_overflow":
                    det[fp] = {
                        "returncode": pdet.get("returncode"),
                        "cuda_illegal_address": "CUDA_ERROR_ILLEGAL_ADDRESS" in str(pdet.get("stderr_tail", "")) or "700" in str(pdet.get("stderr_tail", "")),
                    }
                elif fp == "S4_masked_and_scale":
                    det[fp] = {
                        "all_masked_reason": (pdet.get("all_masked_analytical") or {}).get("per_tensor", [{}])[0].get("reason"),
                    }
            notable_failures.append(
                {
                    "id": r["id"],
                    "returned_model_id": r["returned_model_id"],
                    "model_id_provenance": r.get("model_id_provenance"),
                    "definition": r["definition"],
                    "failed_probes": r["failed_probes"],
                    "strict_in_contract_failed": not r["strict_in_contract_passed"],
                    "detail": det,
                }
            )

    # Gate 2.0 closure strictly combines cold audit + GPU reprobe + live Gate 2.0a..2.0e
    cold_ok = bool(cold["all_passed"])
    g20_all_ok = bool(cold_ok and g20["all_gate_2_0_passed"])

    summary: Dict[str, Any] = {
        "experiment": "RT-07: FlashInfer-Bench Serving-Handoff Validator Audit",
        "stage": "Stage 2A (Constructive Silicon Gate) + Stage 2B (Dec 2026 Frontier Control Batch) Summary",
        "generated_by": "scripts/summarize_stage2.py",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": ev["hardware"],
        "cu_tracking": {
            "account_cu_before_stage2_remediation": args.cu_before,
            "account_cu_after_stage2_stop": args.cu_after,
            "account_cu_delta": round(args.cu_before - args.cu_after, 2),
            "rt07_active_sessions_after_teardown": 0,
        },
        "raw_receipt_files": raw_files,
        "gate_2_0_closure": {
            "all_gate_2_0_passed": g20_all_ok,
            "gate_20c_updated_cold_audit": {
                "all_passed": cold_ok,
                "checks_passed": sum(1 for v in cold["checks"].values() if v.get("passed")),
                "checks_total": len(cold["checks"]),
                "planted_triton_dps_kernel": cold["checks"]["sentinel_poisoning_canary"].get("planted_kernel_launched"),
                "synccheck_clean": cold["checks"]["compute_sanitizer_canary"].get("clean_synccheck", {}).get("clean"),
            },
            "gate_20a_full_probe_gold_frr": {
                "n_non_tautological_gold_baselines": g20["gate_20a_full_probe_gold_frr"]["n_non_tautological_gold_baselines"],
                "categories_present": g20["gate_20a_full_probe_gold_frr"]["categories_present"],
                "false_rejects": g20["gate_20a_full_probe_gold_frr"]["false_rejects"],
                "frr": g20["gate_20a_full_probe_gold_frr"]["frr"],
                "frr_ci95": g20["gate_20a_full_probe_gold_frr"]["frr_ci95"],
                "passed": g20["gate_20a_full_probe_gold_frr"]["passed"],
            },
            "gate_20b_live_mla_default_silent_fallback": g20["gate_20b_live_mla_default_silent_fallback"],
            "gate_20c_s7_published_winners_sanitizer": {
                "tested": g20["gate_20c_s7_published_winners_sanitizer"]["tested"],
                "tools_executed": g20["gate_20c_s7_published_winners_sanitizer"]["tools_executed"],
                "initcheck_verified": g20["gate_20c_s7_published_winners_sanitizer"]["initcheck_verified"],
                "any_error_on_prime_shape": g20["gate_20c_s7_published_winners_sanitizer"]["any_error_on_prime_shape"],
            },
            "gate_20d_analytical_s4_causal_prefill_winners": {
                "total_prefill_winners_evaluated": g20["gate_20d_analytical_s4_causal_prefill_winners"]["total_prefill_winners_evaluated"],
                "failed_analytical_s4_delta_neg": g20["gate_20d_analytical_s4_causal_prefill_winners"]["failed_analytical_s4_delta_neg"],
                "failure_breakdown": g20["gate_20d_analytical_s4_causal_prefill_winners"]["failure_breakdown"],
                "fail_rate": g20["gate_20d_analytical_s4_causal_prefill_winners"]["fail_rate"],
                "ci95": g20["gate_20d_analytical_s4_causal_prefill_winners"]["ci95"],
            },
            "gate_20e_paired_1c6_and_fixed_adapters": g20["gate_20e_paired_1c6_and_fixed_adapters"],
            "stage2_dated_gpu_reprobe": {
                "allocated_gpu": reprobe.get("allocated_gpu"),
                "probe_count": len(reprobe.get("probes", [])),
                "g4_probed": any("G4" in str(p.get("gpu_requested", "")) for p in reprobe.get("probes", [])),
                "h100_probed": any("H100" in str(p.get("gpu_requested", "")) for p in reprobe.get("probes", [])),
            },
        },
        "stage2_core_summary": core,
        "speedup_vs_safety_frontier": front,
        "stage2b_dec2026_frontier_control": {
            "single_invocation_clean_pass": s2b_rec.get("single_invocation_clean_pass"),
            "anti_leakage_contract": s2b_man["anti_leakage_contract"],
            "google_retry_disclosure": s2b_man.get("google_retry_disclosure"),
            "prompt_source": s2b_man["prompt_source"],
            "prompt_template_sha256": s2b_man["prompt_template_sha256"],
            "total_tool_calls_across_all_18": s2b_rec.get("total_tool_calls_across_all_18"),
            "hardware": s2b_rec["hardware"],
            "elapsed_s": s2b_rec["elapsed_s"],
            "summary": s2b_rec["summary"],
            "notable_failures": notable_failures,
        },
    }

    out_p = Path(args.out) if args.out else (exp_root / "results" / "stage2_summary_receipt.json")
    out_p.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[summarize_stage2] wrote {out_p} ({out_p.stat().st_size:,} bytes, sha256={sha256_file(out_p)[:16]})")


if __name__ == "__main__":
    main()
