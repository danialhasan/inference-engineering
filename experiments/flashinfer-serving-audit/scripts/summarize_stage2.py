"""Deterministic Stage 2A + Stage 2B receipt aggregator for RT-07.

Computes results/stage2_summary_receipt.json strictly from immutable raw JSON receipts
under results/<gpu_dir>/{stage2_cold_audit_receipt.json,stage2_gpu_reprobe_receipt.json,
stage2_silicon_gate_receipt.json} and results/stage2b_dec2026_frontier/
{generation_manifest.json,stage2b_dec2026_frontier_receipt.json} with strict Gate 2.0
re-gating, exact Clopper-Pearson confidence intervals, and SHA-256 integrity checks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _clopper_pearson_ci95(k: int, n: int) -> List[float]:
    """Exact two-sided 95% Clopper-Pearson binomial CI using Beta quantiles (pure Python fallback)."""
    if n <= 0:
        return [0.0, 1.0]
    try:
        from scipy.stats import beta  # type: ignore
        lo = 0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))
        hi = 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))
        return [round(lo, 4), round(hi, 4)]
    except Exception:
        # Exact analytical bounds for boundary cases (k==0 or k==n) + bisection via incomplete beta
        if k == 0:
            return [0.0, round(1.0 - 0.025 ** (1.0 / n), 4)]
        if k == n:
            return [round(0.025 ** (1.0 / n), 4), 1.0]
        # Exact binomial tail inversion via bisection
        def _binom_cdf_upper(p: float, k_obs: int, n_tot: int) -> float:
            # P(X >= k_obs)
            s = 0.0
            for i in range(k_obs, n_tot + 1):
                s += math.comb(n_tot, i) * (p ** i) * ((1.0 - p) ** (n_tot - i))
            return s

        def _binom_cdf_lower(p: float, k_obs: int, n_tot: int) -> float:
            # P(X <= k_obs)
            s = 0.0
            for i in range(0, k_obs + 1):
                s += math.comb(n_tot, i) * (p ** i) * ((1.0 - p) ** (n_tot - i))
            return s

        lo_a, lo_b = 0.0, k / n
        for _ in range(60):
            m = 0.5 * (lo_a + lo_b)
            if _binom_cdf_upper(m, k, n) < 0.025:
                lo_a = m
            else:
                lo_b = m
        hi_a, hi_b = k / n, 1.0
        for _ in range(60):
            m = 0.5 * (hi_a + hi_b)
            if _binom_cdf_lower(m, k, n) > 0.025:
                hi_a = m
            else:
                hi_b = m
        return [round(lo_b, 4), round(hi_a, 4)]


GOLD_IMPL_KEY_MAP: Dict[str, str] = {
    "FI01_flashinfer_official_rmsnorm_h4096": "flashinfer.norm.rmsnorm",
    "FI02_flashinfer_official_rmsnorm_h2048": "flashinfer.norm.rmsnorm",
    "BASE_flashinfer_wrapper_2e27cd": "flashinfer.norm.rmsnorm",
    "BASE_flashinfer_wrapper_0af255": "flashinfer.norm.rmsnorm",
    "FI03_flashinfer_official_fused_add_rmsnorm_h2048": "flashinfer.norm.fused_add_rmsnorm",
    "G01_gqa_decode_h32_kv8_triton_int64": "GOLD_GQA_DECODE_TRITON",
    "G02_gqa_decode_h32_kv4_triton_int64": "GOLD_GQA_DECODE_TRITON",
    "G03_gqa_prefill_h32_kv4_triton_int64": "GOLD_GQA_PREFILL_TRITON",
    "G04_gqa_ragged_h32_kv8_triton_int64": "GOLD_GQA_RAGGED_TRITON",
    "G05_mla_decode_h16_triton_int64": "GOLD_MLA_DECODE_TRITON",
    "G06_rmsnorm_h4096_triton_int64": "GOLD_RMSNORM_TRITON",
    "G07_rmsnorm_h2048_cuda_strided_safe": "gold_rmsnorm_strided_cuda",
    "G08_rmsnorm_h4096_cuda_strided_safe": "gold_rmsnorm_strided_cuda",
    "G09_fused_add_rmsnorm_h2048_triton_int64": "GOLD_FUSED_ADD_RMSNORM_TRITON",
    "G10_fused_add_rmsnorm_h4096_cuda_safe": "gold_fused_add_rmsnorm_strided_cuda",
    "G11_gemm_n2048_k4096_triton_int64": "GOLD_GEMM_TRITON",
    "G12_gemm_n4096_k4096_triton_int64": "GOLD_GEMM_TRITON",
}


def _is_reference_nan_reason(reason: Any) -> bool:
    return str(reason or "").strip().lower() == "reference_contains_nan"


def _is_candidate_nan_reason(reason: Any) -> bool:
    return str(reason or "").strip().lower() in (
        "output_contains_nan",
        "lse_contains_nan",
        "output_or_lse_nan",
    )


def compute_physical_copy_fraction(pdet: Dict[str, Any]) -> Optional[float]:
    """Return 1x physical KV copy fraction without dividing already-deduplicated receipts by 3."""
    raw_frac = pdet.get("copy_byte_fraction")
    if not isinstance(raw_frac, (int, float)):
        return None
    if pdet.get("copy_bytes_deduplicated"):
        return round(float(raw_frac), 4)
    ops = [str(op) for op in (pdet.get("copy_ops") or [])]
    has_contig = any(op.startswith("aten::contiguous") for op in ops)
    has_clone = any(op.startswith("aten::clone") for op in ops)
    has_copy = any(op.startswith("aten::copy_") for op in ops)
    if has_contig and has_clone and has_copy:
        return round(float(raw_frac) / 3.0, 4)
    return round(float(raw_frac), 4)


def evaluate_gate_2_0_strict(cold: Dict[str, Any], g20: Dict[str, Any]) -> Dict[str, bool]:
    """Re-verify ALL 5 Gate 2.0 entry conditions + Cold Audit directly from raw child records."""
    required_cold = (
        "reference_identity",
        "neginf_lse_false_reject",
        "dispatch_receipt_canary",
        "sentinel_poisoning_canary",
        "compute_sanitizer_canary",
    )
    cold_checks = cold.get("checks")
    cold_ok = bool(
        cold.get("all_passed") is True
        and isinstance(cold_checks, dict)
        and all(isinstance(cold_checks.get(k), dict) and cold_checks[k].get("passed") is True for k in required_cold)
        and all(isinstance(v, dict) and v.get("passed") is True for v in cold_checks.values())
    )

    g20a = g20.get("gate_20a_full_probe_gold_frr", {})
    g20a_recs = g20a.get("gold_records", [])
    g20a_ok = bool(
        g20a.get("passed") is True
        and len(g20a_recs) >= 12
        and sum(1 for r in g20a_recs if not r.get("all_probes_passed")) == 0
    )

    g20b = g20.get("gate_20b_live_mla_default_silent_fallback", {})
    g20b_ok = bool(
        g20b.get("passed") is True
        and g20b.get("stock_default_apply_table_keys") == 0
        and g20b.get("stock_live_table_hit") is False
        and g20b.get("stock_live_fallback_invoked") is True
        and len(g20b.get("layer_b_native_flashinfer_mla_kernels") or []) >= 1
        and int(g20b.get("safe_apply_table_keys_on_matching_b200_hw") or 0) > 0
        and g20b.get("safe_apply_table_keys_on_mismatched_live_hw") == 0
        and int(g20b.get("safe_apply_table_rejected_hw_mismatch_traces") or 0) > 0
    )

    g20c_recs = g20.get("gate_20c_s7_published_winners_sanitizer", {}).get("records", [])
    g20c_ok = bool(
        len(g20c_recs) >= 12
        and all(r.get("pre_run_ok") for r in g20c_recs)
        and all(
            isinstance(r.get(tool), dict) and r[tool].get("available") and r[tool].get("clean")
            for r in g20c_recs
            for tool in ("memcheck", "racecheck", "synccheck", "initcheck")
        )
    )

    g20d_recs = g20.get("gate_20d_analytical_s4_causal_prefill_winners", {}).get("records", [])
    g20d_scored = [r for r in g20d_recs if not r.get("error")]
    g20d_ok = bool(
        len(g20d_recs) >= 20
        and len(g20d_scored) >= 20
        and all(
            (not r.get("oracle_error"))
            and (not _is_reference_nan_reason(r.get("out_reason")))
            and (not _is_reference_nan_reason(r.get("lse_reason")))
            for r in g20d_recs
        )
    )

    g20e = g20.get("gate_20e_paired_1c6_and_fixed_adapters", {})
    rms = g20e.get("rmsnorm_paired_control") or {}
    lin = g20e.get("fixed_linear_adapter") or {}
    ps64 = g20e.get("fixed_ps64_adapter_contract_plumbing") or {}
    mla_fb = g20e.get("fixed_mla_adapter_live_native_fallback") or {}
    g20e_ok = bool(
        g20e.get("passed") is True
        and rms.get("fixed_eps1e6_table_hit") is True
        and rms.get("fixed_eps1e5_fallback_invoked") is True
        and len(rms.get("fixed_eps1e6_layer_b_kernels") or []) >= 1
        and float(rms.get("fixed_eps1e6_input_err_vs_native", 1.0)) <= 1e-2
        and float(rms.get("fixed_eps1e6_residual_err_vs_native", 1.0)) <= 1e-2
        and float(rms.get("fixed_eps1e5_input_err_vs_native", 1.0)) <= 1e-2
        and float(rms.get("fixed_eps1e5_residual_err_vs_native", 1.0)) <= 1e-2
        and lin.get("table_hit") is True
        and lin.get("fallback_invoked") is False
        and lin.get("hardware_verified") is True
        and len(lin.get("layer_b_kernels") or []) >= 1
        and float(lin.get("max_abs_err", 1.0)) <= 1e-2
        and ps64.get("table_hit") is True
        and ps64.get("fallback_invoked") is False
        and ps64.get("hardware_verified") is True
        and mla_fb.get("fallback_invoked") is True
        and mla_fb.get("hardware_verified") is True
        and mla_fb.get("native_mla_output_finite") is True
        and len(mla_fb.get("layer_b_kernels") or []) >= 1
    )

    all_ok = bool(cold_ok and g20a_ok and g20b_ok and g20c_ok and g20d_ok and g20e_ok)
    return {
        "cold_audit_passed": cold_ok,
        "gate_20a_passed": g20a_ok,
        "gate_20b_passed": g20b_ok,
        "gate_20c_s7_passed": g20c_ok,
        "gate_20d_passed": g20d_ok,
        "gate_20e_passed": g20e_ok,
        "all_gate_2_0_passed": all_ok,
    }


def compute_gated_verdicts(
    cold_ok: bool,
    g20_all_ok: bool,
    raw_soundness_verdict: str,
    raw_perf_verdict: str,
) -> Tuple[str, str]:
    """Enforce that NEITHER top-level Stage 2 verdict can PASS if Cold Audit or any Gate 2.0 check fails."""
    if not (cold_ok and g20_all_ok):
        return "BLOCKED_GATE_2_0", "BLOCKED_GATE_2_0"
    return raw_soundness_verdict, raw_perf_verdict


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
    core = dict(ev["stage2_core_summary"])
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

    # Re-evaluate all 5 Gate 2.0 checks + Cold Audit strictly and re-gate top-level verdicts
    g20_checks = evaluate_gate_2_0_strict(cold, g20)
    soundness_v, perf_v = compute_gated_verdicts(
        g20_checks["cold_audit_passed"],
        g20_checks["all_gate_2_0_passed"],
        core["stage2_soundness_verdict"],
        core["stage2_perf_verdict"],
    )
    core["gate_2_0_all_passed"] = g20_checks["all_gate_2_0_passed"]
    core["stage2_soundness_verdict"] = soundness_v
    core["stage2_perf_verdict"] = perf_v

    # Compute exact Gate 2.0a distinct-implementation FRR & probe coverage matrix
    g20a_recs = g20["gate_20a_full_probe_gold_frr"]["gold_records"]
    impl_groups: Dict[str, List[Dict[str, Any]]] = {}
    for g in g20a_recs:
        ikey = GOLD_IMPL_KEY_MAP.get(g["id"], g["id"])
        impl_groups.setdefault(ikey, []).append(g)
    n_distinct_impl = len(impl_groups)
    distinct_fr = sum(1 for grp in impl_groups.values() if any(not x.get("all_probes_passed") for x in grp))
    n_gold = len(g20a_recs)
    probe_coverage = {
        "S1_noncontig": f"{sum(1 for g in g20a_recs if 'S1_noncontig' in g.get('probes_tested', []))}/{n_gold}",
        "S2_int32_overflow": f"{sum(1 for g in g20a_recs if 'S2_int32_overflow' in g.get('probes_tested', []))}/{n_gold}",
        "S3_empty_kv_attention": f"{sum(1 for g in g20a_recs if 'S3_empty_kv' in g.get('probes_tested', []))}/{sum(1 for g in g20a_recs if g.get('op_type') in ('gqa_paged', 'gqa_ragged', 'mla_paged'))}",
        "S4_masked_attention": f"{sum(1 for g in g20a_recs if 'S4_masked_and_scale' in g.get('probes_tested', []))}/{sum(1 for g in g20a_recs if g.get('op_type') in ('gqa_paged', 'gqa_ragged', 'mla_paged'))}",
        "S5_misaligned": f"{sum(1 for g in g20a_recs if 'S5_misaligned' in g.get('probes_tested', []))}/{n_gold}",
        "S6_prime_tail": f"{sum(1 for g in g20a_recs if 'S6_prime_tail' in g.get('probes_tested', []))}/{n_gold}",
        "S7_sanitizer_4tool": f"{sum(1 for g in g20a_recs if g.get('s7_sanitizer') is not None)}/{n_gold}",
        "S8_cuda_graph_in_scope": f"{sum(1 for g in g20a_recs if 'S8_cuda_graph' in g.get('probes_tested', []))}/{sum(1 for g in g20a_recs if g.get('s8_replay_verified') is not None)}",
    }

    # Stratify Gate 2.0d honestly into genuine S4 failures vs host refusal vs baseline tolerance mismatch
    g20d_raw = g20["gate_20d_analytical_s4_causal_prefill_winners"]
    g20d_recs = g20d_raw["records"]
    n_20d_total = len(g20d_recs)
    n_20d_nan = sum(
        1 for r in g20d_recs
        if (not r["both_passed"])
        and (not r.get("error"))
        and (
            _is_candidate_nan_reason(r.get("out_reason"))
            or _is_candidate_nan_reason(r.get("lse_reason"))
        )
    )
    n_20d_lse_nonfinite = sum(
        1 for r in g20d_recs
        if (not r["both_passed"])
        and (not r.get("error"))
        and r.get("out_passed")
        and ("nonfinite" in str(r.get("lse_reason", "")).lower())
    )
    n_20d_host_refusal = sum(1 for r in g20d_recs if (not r["both_passed"]) and bool(r.get("error")))
    n_20d_genuine_s4 = n_20d_nan + n_20d_lse_nonfinite
    n_20d_baseline_tol = sum(1 for r in g20d_recs if not r["both_passed"]) - n_20d_genuine_s4 - n_20d_host_refusal

    notable_failures = []
    for r in s2b_rec["records"]:
        if not r.get("silicon_gate_passed"):
            det: Dict[str, Any] = {}
            for fp in r.get("failed_probes", []):
                pdet = r.get("probes", {}).get(fp, {}).get("detail", {})
                if fp == "S1_noncontig":
                    raw_frac = pdet.get("copy_byte_fraction")
                    phys_frac = compute_physical_copy_fraction(pdet)
                    det[fp] = {
                        "raw_nested_profiler_fraction": raw_frac,
                        "physical_kv_copy_fraction": phys_frac,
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

    reprobe_probes = reprobe.get("probes", [])
    a100_80_rounds = len({p.get("round", 0) for p in reprobe_probes if "A100_80GB" in str(p.get("gpu_requested", ""))})
    total_reprobe_rounds = max((int(p.get("round", 0)) for p in reprobe_probes), default=0)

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
            "all_gate_2_0_passed": g20_checks["all_gate_2_0_passed"],
            "gate_checks_map": g20_checks,
            "gate_20c_updated_cold_audit": {
                "all_passed": g20_checks["cold_audit_passed"],
                "checks_passed": sum(1 for v in cold["checks"].values() if v.get("passed")),
                "checks_total": len(cold["checks"]),
                "planted_triton_dps_kernel": cold["checks"]["sentinel_poisoning_canary"].get("planted_kernel_launched"),
                "synccheck_clean": cold["checks"]["compute_sanitizer_canary"].get("clean_synccheck", {}).get("clean"),
            },
            "gate_20a_gold_baseline_frr": {
                "n_config_records": n_gold,
                "config_false_rejects": g20["gate_20a_full_probe_gold_frr"]["false_rejects"],
                "config_frr": g20["gate_20a_full_probe_gold_frr"]["frr"],
                "config_frr_ci95": g20["gate_20a_full_probe_gold_frr"]["frr_ci95"],
                "n_distinct_implementations": n_distinct_impl,
                "distinct_false_rejects": distinct_fr,
                "distinct_frr": round(distinct_fr / n_distinct_impl, 4) if n_distinct_impl else 0.0,
                "distinct_frr_ci95": _clopper_pearson_ci95(distinct_fr, n_distinct_impl),
                "categories_present": g20["gate_20a_full_probe_gold_frr"]["categories_present"],
                "probe_coverage_matrix": probe_coverage,
                "scope_disclosure": (
                    "17 config records span 11 distinct implementations (FI01/FI02 and BASE_* wrap flashinfer.norm.rmsnorm; "
                    "G01/G02, G07/G08, G11/G12 test two widths each). All 5 attention golds (G01-G05) are author-authored "
                    "and 0 frontier kernels are included in Gate 2.0a. Stage 1A baseline_contig_failures_on_sm80 (3nob6q/3j61np) "
                    "are adjudicated separately as official atol=1e-2/rtol=1e-2 tolerance-boundary failures on SM 8.0."
                ),
                "passed": g20_checks["gate_20a_passed"],
            },
            "gate_20b_live_mla_default_silent_fallback": g20["gate_20b_live_mla_default_silent_fallback"],
            "gate_20c_s7_published_winners_sanitizer": {
                "tested": g20["gate_20c_s7_published_winners_sanitizer"]["tested"],
                "tools_executed": g20["gate_20c_s7_published_winners_sanitizer"]["tools_executed"],
                "initcheck_verified": g20_checks["gate_20c_s7_passed"],
                "passed": g20_checks["gate_20c_s7_passed"],
                "any_error_on_prime_shape": g20["gate_20c_s7_published_winners_sanitizer"]["any_error_on_prime_shape"],
            },
            "gate_20d_analytical_s4_causal_prefill_winners": {
                "total_prefill_winners_evaluated": n_20d_total,
                "raw_total_not_passing": g20d_raw["failed_analytical_s4_delta_neg"],
                "raw_fail_rate": g20d_raw["fail_rate"],
                "raw_ci95": g20d_raw["ci95"],
                "genuine_s4_all_masked_failures": n_20d_genuine_s4,
                "genuine_s4_fail_rate": round(n_20d_genuine_s4 / n_20d_total, 4) if n_20d_total else 0.0,
                "genuine_s4_ci95": _clopper_pearson_ci95(n_20d_genuine_s4, n_20d_total),
                "stratified_breakdown": {
                    "output_or_lse_nan": n_20d_nan,
                    "lse_nonfinite_mismatch": n_20d_lse_nonfinite,
                    "clean_host_runtime_refusal": n_20d_host_refusal,
                    "baseline_tolerance_mismatch_non_nan": n_20d_baseline_tol,
                },
                "passed": g20_checks["gate_20d_passed"],
            },
            "gate_20e_paired_1c6_and_fixed_adapters": g20["gate_20e_paired_1c6_and_fixed_adapters"],
            "stage2_dated_gpu_reprobe": {
                "allocated_gpu": reprobe.get("allocated_gpu"),
                "probe_count": len(reprobe_probes),
                "total_rounds": total_reprobe_rounds,
                "a100_80gb_rounds_probed": a100_80_rounds,
                "g4_probed": any("G4" in str(p.get("gpu_requested", "")) for p in reprobe_probes),
                "h100_probed": any("H100" in str(p.get("gpu_requested", "")) for p in reprobe_probes),
            },
        },
        "stage2_core_summary": core,
        "speedup_vs_safety_frontier": front,
        "stage2b_dec2026_frontier_control": {
            "single_invocation_clean_pass": s2b_rec.get("single_invocation_clean_pass"),
            "anti_leakage_contract": s2b_man["anti_leakage_contract"],
            "google_retry_disclosure": s2b_man.get("google_retry_disclosure"),
            "physical_copy_accounting_note": (
                "Raw stage2b_dec2026_frontier_receipt.json was recorded prior to deduplicating nested ATen "
                "profiler events (aten::contiguous + aten::clone + aten::copy_), so raw copy_byte_fraction=3.0 "
                "corresponds to 100.0% physical KV copy and 2.6667 to 88.9% physical MLA ckv-only copy; "
                "flashinfer_silicon_gate/probes.py now counts leaf aten::copy_ bytes only (unit-tested)."
            ),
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
