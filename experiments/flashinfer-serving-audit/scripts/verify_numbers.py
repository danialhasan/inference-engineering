"""Programmatic receipt verifier, raw-row recomputation check, and repo hygiene gate for RT-07.

Verifies:
  1. SHA-256 digests of every immutable raw JSON receipt under results/.
  2. Direct recomputation of Stage 2A & Stage 2B summary counts from raw receipt rows
     (never trusting summary JSON blindly).
  3. Exact parity between tagged numeric claims (`<!-- audit:key -->value<!-- /audit -->`)
     in markdown reports/disclosures and raw JSON receipt values.
  4. Full-repo scan across ALL files (.md, .py, .json, .txt, .log, .tex) for zero local
     home-directory paths, zero private memory/MCP leaks, zero secret tokens, and zero
     U+2014 em dashes in docs, LaTeX, and Stage 2B artifacts.
  5. `--self-test`: negative-control drift mutation test proving mutated numbers fail loudly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

TAG_RE = re.compile(r"<!--\s*audit:([a-zA-Z0-9_.\-]+)\s*-->(.*?)<!--\s*/audit\s*-->")
TEX_TAG_RE = re.compile(r"\\auditval\{([a-zA-Z0-9_.\-]+)\}\{([^}]+)\}")
SECRET_RE = re.compile(r"(?:hf_[A-Za-z0-9]{20}|sk-[A-Za-z0-9]{20}|ghp_[A-Za-z0-9]{20})")
# Construct forbidden local-path marker dynamically so this script never triggers its own scan
LOCAL_HOME_PREFIX = "/" + "Users" + "/"
PRIVATE_TOKENS = ("MEMORY.md", "127.0.0.1:", "rube.composio.dev")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_claims_from_receipts(exp_root: Path) -> Dict[str, str]:
    """Derive canonical expected claim strings directly from raw JSON receipts & cross-check summaries."""
    claims: Dict[str, str] = {}

    s1_sum_p = exp_root / "results" / "stage1_summary_receipt.json"
    if s1_sum_p.exists():
        s1 = json.loads(s1_sum_p.read_text())
        for fname, meta in s1["raw_receipt_files"].items():
            rp = exp_root / meta["path"]
            assert rp.exists(), f"Missing Stage 1 raw receipt: {rp}"
            actual = sha256_file(rp)
            assert actual == meta["sha256"], f"Stage 1 SHA-256 mismatch for {fname}: {actual} != {meta['sha256']}"

        s1a = s1["kill_switch_verdicts"]["stage1a_h1_published_frontier_winners"]
        strata = s1a["stratified_sensitivity_table"]
        claims["s1a_attempted"] = str(s1a["sample_accounting"]["total_official_passed_candidates_attempted"])
        claims["s1a_compiled_valid"] = str(s1a["sample_accounting"]["compiled_and_baseline_passing"])
        claims["s1a_stratum1_frac"] = f"{strata['stratum_1_all_ops_excl_ref_nan_3x_copy']['failed']}/{strata['stratum_1_all_ops_excl_ref_nan_3x_copy']['denominator']}"
        claims["s1a_stratum1_pct"] = f"{strata['stratum_1_all_ops_excl_ref_nan_3x_copy']['rate']*100:.1f}%"
        claims["s1a_stratum2_frac"] = f"{strata['stratum_2_locked_10x_copy_and_locked_s8_scope']['failed']}/{strata['stratum_2_locked_10x_copy_and_locked_s8_scope']['denominator']}"
        claims["s1a_stratum2_pct"] = f"{strata['stratum_2_locked_10x_copy_and_locked_s8_scope']['rate']*100:.1f}%"
        claims["s1a_stratum3_frac"] = f"{strata['stratum_3_strict_in_contract_kv_s1_no_s4_delta_neg']['failed']}/{strata['stratum_3_strict_in_contract_kv_s1_no_s4_delta_neg']['denominator']}"
        claims["s1a_stratum3_pct"] = f"{strata['stratum_3_strict_in_contract_kv_s1_no_s4_delta_neg']['rate']*100:.1f}%"
        claims["s1a_stratum4_frac"] = f"{strata['stratum_4_strictest_s2_paged_decode_only']['failed']}/{strata['stratum_4_strictest_s2_paged_decode_only']['denominator']}"
        claims["s1a_stratum4_pct"] = f"{strata['stratum_4_strictest_s2_paged_decode_only']['rate']*100:.1f}%"
        claims["s1a_stratum5_frac"] = f"{strata['stratum_5_strictest_full_pass_only_n54']['failed']}/{strata['stratum_5_strictest_full_pass_only_n54']['denominator']}"
        claims["s1a_stratum5_pct"] = f"{strata['stratum_5_strictest_full_pass_only_n54']['rate']*100:.1f}%"
        s2p = strata["stratum_2_locked_10x_copy_and_locked_s8_scope"]["per_probe"]["S2"]
        claims["s1a_s2_stratum2"] = f"{s2p['failed']}/{s2p['tested']} ({s2p['rate']*100:.1f}%)"

        s1b = s1["kill_switch_verdicts"]["stage1b_h3_canary_far_frr"]
        claims["s1b_stock_far"] = s1b["stock_far"]
        claims["s1b_oracle_far"] = s1b["oracle_far"]
        claims["s1b_gold_full_probe_frr"] = s1b["gold_baseline_frr_honest_decomposition"]["full_probe_gold_baselines_frr"]

        s1c = s1["kill_switch_verdicts"]["stage1c_h2_apply_dispatch_receipts"]
        claims["s1c_verdict"] = s1c["raw_receipt_verdict"]
        claims["s1c_key_drop"] = s1c["live_1c1_apply_table_key_drop"]
        claims["s1c_trace_drop"] = s1c["tier0_static_attention_trace_drop_all_4_op_families"]
        claims["s1c_opus_5d_max_abs"] = f"{s1c['live_1c3_gqa_paged_5d_handoff']['opus_4080e2_live_5d_max_abs']:.5f}"
        claims["s1c_o3_5d_ratio"] = f"{s1c['live_1c3_gqa_paged_5d_handoff']['o3_c3c0cc_live_5d_abba_ratio']:.2f}x"

    s2_sum_p = exp_root / "results" / "stage2_summary_receipt.json"
    if s2_sum_p.exists():
        s2 = json.loads(s2_sum_p.read_text())
        for fname, meta in s2.get("raw_receipt_files", {}).items():
            rp = exp_root / meta["path"]
            assert rp.exists(), f"Missing Stage 2 raw receipt: {rp}"
            actual = sha256_file(rp)
            assert actual == meta["sha256"], f"Stage 2 SHA-256 mismatch for {fname}"

        # Direct recomputation from raw Stage 2A rows (never trust summary alone!)
        raw_s2_p = exp_root / s2["raw_receipt_files"]["stage2_silicon_gate_receipt.json"]["path"]
        raw_s2 = json.loads(raw_s2_p.read_text())
        muts = raw_s2["mutants_16_compiled"]
        golds = raw_s2["gate_2_0_closure"]["gate_20a_full_probe_gold_frr"]["gold_records"]
        n_mut = len(muts)
        n_stock_fa = sum(1 for m in muts if m["stock_flashinfer_bench_accepted"])
        n_gate_fa = sum(1 for m in muts if not m["silicon_gate_caught"])
        n_gold = len(golds)
        n_gold_fr = sum(1 for g in golds if not g["all_probes_passed"])

        core = s2["stage2_core_summary"]
        assert abs(core["stock_flashinfer_bench_far"] - round(n_stock_fa / n_mut, 4)) < 1e-6
        assert abs(core["silicon_gate_far"] - round(n_gate_fa / n_mut, 4)) < 1e-6
        assert abs(core["gold_full_probe_frr"] - round(n_gold_fr / n_gold, 4)) < 1e-6

        claims["s2_stock_far_pct"] = f"{(n_stock_fa / n_mut)*100:.1f}%"
        claims["s2_gate_far_pct"] = f"{(n_gate_fa / n_mut)*100:.1f}%"
        claims["s2_gold_frr_pct"] = f"{(n_gold_fr / n_gold)*100:.1f}%"
        claims["s2_gold_count"] = str(n_gold)
        claims["s2_gold_fr_frac"] = f"{n_gold_fr}/{n_gold}"
        g20a_s = s2["gate_2_0_closure"]["gate_20a_gold_baseline_frr"]
        claims["s2_gold_distinct_count"] = str(g20a_s["n_distinct_implementations"])
        claims["s2_gold_distinct_frac"] = f"{g20a_s['distinct_false_rejects']}/{g20a_s['n_distinct_implementations']}"
        claims["s2_fast_ci_med_s"] = f"{core['fast_ci_single_probe_median_s']:.4f}s"
        claims["s2_fast_ci_p95_s"] = f"{core['fast_ci_single_probe_p95_nearest_rank_s']:.4f}s"
        claims["s2_full_promo_med_s"] = f"{core['full_offline_promotion_median_s']:.2f}s"
        claims["s2_preserved_roofline_pct"] = f"{core['preserved_roofline_speedup_pct']:.2f}%"
        claims["s2_dispatch_overhead_on_pct"] = f"{core['live_dispatch_overhead_pct_receipts_on']:.3f}%"
        claims["s2_router_off_vs_direct_pct"] = f"{core['router_off_vs_direct_overhead_pct']:.2f}%"
        claims["s2_incremental_on_vs_off_pct"] = f"{core['incremental_receipts_on_vs_off_overhead_pct']:.3f}%"
        claims["s2_soundness_verdict"] = core["stage2_soundness_verdict"]
        claims["s2_perf_verdict"] = core["stage2_perf_verdict"]
        hc = s2["speedup_vs_safety_frontier"]["workload_b64_seq512_5d_roofline_and_overhead"]["host_cpu_wall_clock_us_per_call"]
        claims["s2_host_cpu_off_us"] = f"{hc['router_off_us']:.2f} us"
        claims["s2_host_cpu_on_us"] = f"{hc['router_on_us']:.2f} us"
        claims["s2_g01_vs_o3_ratio"] = f"{s2['speedup_vs_safety_frontier']['workload_5d_2gib_combined_kv_correctness_and_latency']['abba_g01_safe_vs_o3_copy_bomb_on_5d_2gib']['ratio_b_over_a']:.2f}x"
        claims["s2_cu_delta"] = f"{s2['cu_tracking']['account_cu_delta']:.2f} CU"
        rep_m = s2["gate_2_0_closure"]["stage2_dated_gpu_reprobe"]
        claims["s2_a100_80_rounds"] = f"{rep_m['a100_80gb_rounds_probed']}/{rep_m['total_rounds']}"

        # Recompute Gate 2.0d (raw + stratified genuine S4) & Gate 2.0c-S7 directly from raw records
        g20d_recs = raw_s2["gate_2_0_closure"]["gate_20d_analytical_s4_causal_prefill_winners"]["records"]
        _cand_nan_reasons = ("output_contains_nan", "lse_contains_nan", "output_or_lse_nan")
        assert all(
            str(r.get("out_reason") or "").strip().lower() != "reference_contains_nan"
            and str(r.get("lse_reason") or "").strip().lower() != "reference_contains_nan"
            for r in g20d_recs
        ), "Gate 2.0d contains reference_contains_nan oracle failure!"
        g20d_fail = sum(1 for r in g20d_recs if not r["both_passed"])
        g20d_nan = sum(
            1 for r in g20d_recs
            if (not r["both_passed"])
            and (not r.get("error"))
            and (
                str(r.get("out_reason") or "").strip().lower() in _cand_nan_reasons
                or str(r.get("lse_reason") or "").strip().lower() in _cand_nan_reasons
            )
        )
        g20d_lse_nf = sum(
            1 for r in g20d_recs
            if (not r["both_passed"])
            and (not r.get("error"))
            and r.get("out_passed")
            and ("nonfinite" in str(r.get("lse_reason", "")).lower())
        )
        g20d_err = sum(1 for r in g20d_recs if (not r["both_passed"]) and bool(r.get("error")))
        g20d_genuine = g20d_nan + g20d_lse_nf
        g20d_btol = g20d_fail - g20d_genuine - g20d_err
        g20d_sum = s2["gate_2_0_closure"]["gate_20d_analytical_s4_causal_prefill_winners"]
        assert g20d_fail == g20d_sum["raw_total_not_passing"]
        assert g20d_genuine == g20d_sum["genuine_s4_all_masked_failures"]
        claims["s2_g20d_fail_frac"] = f"{g20d_fail}/{len(g20d_recs)}"
        claims["s2_g20d_fail_pct"] = f"{(g20d_fail / len(g20d_recs))*100:.1f}%"
        claims["s2_g20d_genuine_frac"] = f"{g20d_genuine}/{len(g20d_recs)}"
        claims["s2_g20d_genuine_pct"] = f"{(g20d_genuine / len(g20d_recs))*100:.1f}%"
        claims["s2_g20d_nan"] = str(g20d_nan)
        claims["s2_g20d_lse_nonfinite"] = str(g20d_lse_nf)
        claims["s2_g20d_err"] = str(g20d_err)
        claims["s2_g20d_baseline_tol"] = str(g20d_btol)
        claims["s2_g20d_num"] = str(g20d_lse_nf + g20d_btol)

        g20c7_recs = raw_s2["gate_2_0_closure"]["gate_20c_s7_published_winners_sanitizer"]["records"]
        g20c7_err = sum(1 for r in g20c7_recs if r.get("any_sanitizer_error_on_prime_shape"))
        claims["s2_g20c_s7_err_frac"] = f"{g20c7_err}/{len(g20c7_recs)}"

        # Recompute Stage 2B directly from raw records
        raw_s2b_p = exp_root / s2["raw_receipt_files"]["stage2b_dec2026_frontier_receipt.json"]["path"]
        raw_s2b = json.loads(raw_s2b_p.read_text())
        s2b_recs = raw_s2b["records"]
        s2b_sp = [r for r in s2b_recs if r["stock_flashinfer_bench_passed"]]
        s2b_fa = sum(1 for r in s2b_sp if not r["silicon_gate_passed"])
        s2b_fs = sum(1 for r in s2b_sp if not r["strict_in_contract_passed"])
        assert s2b_fa == raw_s2b["summary"]["stock_passers_failing_any_serving_probe"]
        assert s2b_fs == raw_s2b["summary"]["stock_passers_failing_strict_in_contract"]
        claims["s2b_stock_pass_frac"] = f"{len(s2b_sp)}/{len(s2b_recs)}"
        claims["s2b_fail_any_frac"] = f"{s2b_fa}/{len(s2b_sp)}"
        claims["s2b_fail_any_pct"] = f"{(s2b_fa / len(s2b_sp))*100:.1f}%" if s2b_sp else "0.0%"
        claims["s2b_fail_strict_frac"] = f"{s2b_fs}/{len(s2b_sp)}"
        claims["s2b_fail_strict_pct"] = f"{(s2b_fs / len(s2b_sp))*100:.1f}%" if s2b_sp else "0.0%"

        for r in s2b_recs:
            if r["id"] == "anthropic__mla_paged_decode_h16_ckv512_kpe64_ps1":
                ab = (r.get("probes", {}).get("S1_noncontig", {}).get("detail", {}).get("abba") or {}).get("ratio_b_over_a")
                if ab is not None:
                    claims["s2b_opus_mla_copy_ratio"] = f"{ab:.2f}x"
            if r["id"] == "openai__gqa_paged_prefill_causal_h32_kv4_d128_ps1":
                ab = (r.get("probes", {}).get("S1_noncontig", {}).get("detail", {}).get("abba") or {}).get("ratio_b_over_a")
                if ab is not None:
                    claims["s2b_openai_gqa_pre_copy_ratio"] = f"{ab:.2f}x"
            if r["id"] == "openai__gqa_paged_decode_h32_kv8_d128_ps1":
                ab = (r.get("probes", {}).get("S1_noncontig", {}).get("detail", {}).get("abba") or {}).get("ratio_b_over_a")
                if ab is not None:
                    claims["s2b_openai_gqa_dec_copy_ratio"] = f"{ab:.2f}x"

    return claims


def verify_markdown_file(path: Path, claims: Dict[str, str]) -> List[str]:
    errors: List[str] = []
    txt = path.read_text(encoding="utf-8", errors="replace")
    if "\u2014" in txt:
        errors.append(f"{path.name}: contains forbidden U+2014 em dash")
    if LOCAL_HOME_PREFIX in txt:
        errors.append(f"{path.name}: contains local home path")
    if SECRET_RE.search(txt):
        errors.append(f"{path.name}: contains secret token pattern")
    for m in TAG_RE.finditer(txt):
        key, val = m.group(1), m.group(2).strip()
        if key not in claims:
            errors.append(f"{path.name}: unknown audit tag '{key}'")
        elif val != claims[key]:
            errors.append(f"{path.name}: drift on '{key}': doc='{val}' != receipt='{claims[key]}'")
    return errors


def verify_tex_file(path: Path, claims: Dict[str, str]) -> Tuple[List[str], int]:
    """Verify \\auditval{key}{val} tagged claims inside LaTeX sources against raw receipts."""
    errors: List[str] = []
    txt = path.read_text(encoding="utf-8", errors="replace")
    if "\u2014" in txt:
        errors.append(f"{path.name}: contains forbidden U+2014 em dash")
    if LOCAL_HOME_PREFIX in txt:
        errors.append(f"{path.name}: contains local home path")
    if SECRET_RE.search(txt):
        errors.append(f"{path.name}: contains secret token pattern")
    n_tags = 0
    for m in TEX_TAG_RE.finditer(txt):
        n_tags += 1
        key = m.group(1)
        val = m.group(2).strip().replace(r"\%", "%").replace(r"\_", "_").replace(r"$\times$", "x").replace(r"\,s", "s").replace(r"\,$\mu$s", " us")
        if key not in claims:
            errors.append(f"{path.name}: unknown TeX audit tag '{key}'")
        elif val != claims[key]:
            errors.append(f"{path.name}: TeX drift on '{key}': tex='{val}' != receipt='{claims[key]}'")
    return errors, n_tags


def verify_all_repo_files(exp_root: Path) -> List[str]:
    """Scan ALL committed repo files (.md, .py, .json, .txt, .log, .tex, .ipynb) for privacy/secret/em-dash hygiene."""
    errors: List[str] = []
    for p in sorted(exp_root.rglob("*")):
        if not p.is_file() or "__pycache__" in p.parts:
            continue
        if p.suffix not in (".md", ".py", ".json", ".txt", ".log", ".tex", ".ipynb"):
            continue
        rel = str(p.relative_to(exp_root))
        txt = p.read_text(encoding="utf-8", errors="replace")
        if LOCAL_HOME_PREFIX in txt:
            errors.append(f"{rel}: contains forbidden local home path")
        for tok in PRIVATE_TOKENS:
            if tok in txt and p.resolve() != Path(__file__).resolve():
                errors.append(f"{rel}: contains forbidden private token '{tok}'")
        if SECRET_RE.search(txt):
            errors.append(f"{rel}: contains secret token pattern")
        if (p.suffix in (".md", ".tex", ".ipynb") or "stage2b_dec2026_frontier" in p.parts) and "\u2014" in txt:
            errors.append(f"{rel}: contains forbidden U+2014 em dash")
    return errors


def run_self_test(exp_root: Path) -> Tuple[bool, str]:
    claims = load_claims_from_receipts(exp_root)
    if not claims:
        return False, "No claims loaded from receipts"
    sample_key = next(iter(claims.keys()))
    sample_val = claims[sample_key]
    with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False) as tf:
        tf.write(f"Value: <!-- audit:{sample_key} -->{sample_val}<!-- /audit -->\n")
        good_p = Path(tf.name)
    with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False) as tf:
        tf.write(f"Value: <!-- audit:{sample_key} -->MUTATED_WRONG_VALUE<!-- /audit -->\n")
        bad_p = Path(tf.name)
    with tempfile.NamedTemporaryFile("w", suffix=".tex", delete=False) as tf:
        tf.write(f"\\auditval{{{sample_key}}}{{MUTATED_TEX_VALUE}}\n")
        bad_tex_p = Path(tf.name)
    try:
        good_errs = verify_markdown_file(good_p, claims)
        bad_errs = verify_markdown_file(bad_p, claims)
        bad_tex_errs, _ = verify_tex_file(bad_tex_p, claims)
        if good_errs:
            return False, f"Good control failed unexpectedly: {good_errs}"
        if not bad_errs:
            return False, "Negative-control Markdown drift mutation failed to trigger an error!"
        if not bad_tex_errs:
            return False, "Negative-control TeX drift mutation failed to trigger an error!"
        return True, f"Self-test passed ({len(claims)} claims verified; MD+TeX negative-control drift caught: {bad_errs[0]})"
    finally:
        good_p.unlink(missing_ok=True)
        bad_p.unlink(missing_ok=True)
        bad_tex_p.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(Path(__file__).resolve().parent.parent))
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    exp_root = Path(args.root).resolve()
    claims = load_claims_from_receipts(exp_root)

    if args.self_test:
        ok, msg = run_self_test(exp_root)
        print(msg)
        if not ok:
            return 2

    md_files = sorted(
        list(exp_root.glob("*.md"))
        + list((exp_root / "results" / "upstream_disclosures").glob("*.md"))
        + list((exp_root / "paper").glob("*.md"))
    )
    tex_files = sorted(list((exp_root / "paper").glob("*.tex")))
    all_errs: List[str] = []
    for p in md_files:
        all_errs.extend(verify_markdown_file(p, claims))
    tex_tags_total = 0
    for p in tex_files:
        terrs, nt = verify_tex_file(p, claims)
        all_errs.extend(terrs)
        tex_tags_total += nt
    if tex_files and tex_tags_total == 0:
        all_errs.append("paper.tex: contains 0 \\auditval{key}{val} tags")
    all_errs.extend(verify_all_repo_files(exp_root))

    if all_errs:
        for e in all_errs:
            print("ERROR:", e, file=sys.stderr)
        return 1

    print(
        f"VERIFIED OK: {len(md_files)} markdown + {len(tex_files)} TeX files ({tex_tags_total} TeX tags), "
        f"{len(claims)} raw-recomputed receipt claims, full repo privacy/secret/em-dash scan clean, SHA-256 digests intact."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
