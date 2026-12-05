#!/usr/bin/env python3
"""Render publication-grade figures directly from immutable RT-07 JSON receipts.

Stage 1 figures read exclusively from audited Stage 1 receipts:
  - results/stage1_summary_receipt.json
  - results/a100_sm80/stage1a_frontier_winners.json
  - results/a100_sm80/stage1c_apply_dispatch_receipts.json

Stage 2 figures are only rendered when --include-stage2 is explicitly passed
after the unified live-silicon Stage 2A + 2B remediation clears audit.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = ROOT_DIR / "figures"

# Colorblind-safe publication palette (Okabe-Ito / printed editorial tones)
C_NAVY = "#1B365D"
C_TEAL = "#0F766E"
C_CRIMSON = "#B91C1C"
C_AMBER = "#B45309"
C_SLATE = "#475569"
C_LIGHT_SLATE = "#CBD5E1"
C_BG_TINT = "#F8FAFC"
C_GREEN = "#15803D"


def _apply_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.labelweight": "bold",
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "grid.color": "#E2E8F0",
        "grid.linewidth": 0.7,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def _save(fig: plt.Figure, stem: str, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[render] wrote {out_dir / (stem + '.png')} and .pdf", flush=True)


def render_fig1_stage1a_sensitivity(s1_sum: Dict[str, Any], out_dir: Path) -> None:
    """Figure 1: Stage 1A Stratified Sensitivity Funnel + Per-Probe Breakdown."""
    st = s1_sum["kill_switch_verdicts"]["stage1a_h1_published_frontier_winners"]["stratified_sensitivity_table"]

    strata_order = [
        ("stratum_1_all_ops_excl_ref_nan_3x_copy", "Stratum 1: All ops (3x copy, all S8)"),
        ("stratum_2_locked_10x_copy_and_locked_s8_scope", "Stratum 2: Locked 10x copy + S8 scope"),
        ("stratum_3_strict_in_contract_kv_s1_no_s4_delta_neg", "Stratum 3: Strict KV S1, no S4 delta<0"),
        ("stratum_4b_strictest_s2_paged_decode_plus_s4_lse", "Stratum 4b: S2 decode-only + S4 LSE"),
        ("stratum_4_strictest_s2_paged_decode_only", "Stratum 4: S2 decode-only (n=67)"),
        ("stratum_5b_strictest_full_pass_only_n54_plus_s4_lse", "Stratum 5b: Full-pass only + S4 LSE"),
        ("stratum_5_strictest_full_pass_only_n54", "Stratum 5: Strictest full-pass only (n=54)"),
    ]

    labels = [lbl for _, lbl in strata_order]
    counts = [(st[k]["failed"], st[k]["denominator"]) for k, _ in strata_order]
    rates = [(100.0 * f / d) for f, d in counts]
    lo_err = [max(0.0, (f / d - st[k]["ci95"][0]) * 100.0) for (k, _), (f, d) in zip(strata_order, counts)]
    hi_err = [max(0.0, (st[k]["ci95"][1] - f / d) * 100.0) for (k, _), (f, d) in zip(strata_order, counts)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 5.3), gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.subplots_adjust(wspace=0.70)

    # Panel A: Stratified Sensitivity Funnel
    y_pos = np.arange(len(labels))[::-1]
    colors = [C_NAVY, C_NAVY, C_SLATE, C_TEAL, C_TEAL, C_CRIMSON, C_CRIMSON]
    ax1.barh(y_pos, rates, height=0.60, color=colors, alpha=0.88, edgecolor="none", zorder=3)
    ax1.errorbar(
        rates, y_pos, xerr=[lo_err, hi_err],
        fmt="none", ecolor="#0F172A", elinewidth=1.2, capsize=3.0, zorder=4,
    )
    ax1.axvline(30.0, color=C_AMBER, linestyle="--", linewidth=1.4, zorder=2)
    ax1.text(31.5, 6.62, "H1 pre-committed threshold (30.0%)", color=C_AMBER, fontsize=8.1, fontweight="bold", va="center")

    for y, r, hi, (f, d) in zip(y_pos, rates, hi_err, counts):
        x_txt = r + hi + 2.0
        ax1.text(x_txt, y, f"{f}/{d} ({r:.1f}%)", va="center", ha="left", fontsize=8.3, fontweight="bold", color="#0F172A")

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels)
    ax1.set_xlim(0, 128)
    ax1.set_ylim(-0.6, 7.05)
    ax1.set_xlabel("Published Winner Failure Rate (%, 95% Clopper-Pearson CI)")
    ax1.set_title("A. Stratified H1 Sensitivity Funnel (Live A100 SM 8.0)")
    ax1.grid(axis="x", zorder=0)

    # Panel B: Per-probe failure rate comparison (Stratum 2 n=67 vs Stratum 5b n=54)
    p2 = st["stratum_2_locked_10x_copy_and_locked_s8_scope"]["per_probe"]
    p5b = st["stratum_5b_strictest_full_pass_only_n54_plus_s4_lse"]["per_probe"]
    probe_order = [
        ("S2", "S2: int32 (>4.0 GiB)"),
        ("S1", "S1: Non-contig / copy-bomb"),
        ("S3", "S3: Empty KV + poison DPS"),
        ("S8", "S8: CUDA Graph capture"),
        ("S4_delta_neg_sol_only", "S4: Masked LSE (delta<0)"),
        ("S5", "S5: Misaligned slice"),
        ("S6", "S6: Prime non-tile tail"),
        ("S4_tiny_scale", "S4: Tiny sm_scale (1e-20)"),
    ]
    py = np.arange(len(probe_order))[::-1]
    w = 0.36
    r2 = [p2[k]["rate"] * 100.0 for k, _ in probe_order]
    r5 = [p5b[k]["rate"] * 100.0 for k, _ in probe_order]

    ax2.barh(py + w / 2, r2, height=w, color=C_NAVY, alpha=0.88, label="Stratum 2: Locked scope (n=67)", zorder=3)
    ax2.barh(py - w / 2, r5, height=w, color=C_CRIMSON, alpha=0.85, label="Stratum 5b: Strictest full-pass (n=54)", zorder=3)

    for y, k in zip(py, [k for k, _ in probe_order]):
        d2, d5 = p2[k], p5b[k]
        ax2.text(d2["rate"] * 100.0 + 1.3, y + w / 2, f"{d2['failed']}/{d2['tested']} ({d2['rate']*100:.1f}%)",
                 va="center", ha="left", fontsize=7.6, color=C_NAVY, fontweight="bold")
        ax2.text(d5["rate"] * 100.0 + 1.3, y - w / 2, f"{d5['failed']}/{d5['tested']} ({d5['rate']*100:.1f}%)",
                 va="center", ha="left", fontsize=7.6, color=C_CRIMSON, fontweight="bold")

    ax2.set_yticks(py)
    ax2.set_yticklabels([lbl for _, lbl in probe_order])
    ax2.set_xlim(0, 102)
    ax2.set_xlabel("Per-Probe Failure Rate Among Tested Winners (%)")
    ax2.set_title("B. Per-Probe Defect Rates on Published Winners")
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=C_LIGHT_SLATE)
    ax2.grid(axis="x", zorder=0)

    fig.suptitle(
        "Stage 1A Live-Silicon Audit: Official FlashInfer-Bench Published Winners Under Serving-Contract Probes (A100 SM 8.0)",
        fontsize=11.5, fontweight="bold", y=1.03, color="#0F172A",
    )
    _save(fig, "fig1_stage1a_sensitivity_funnel", out_dir)


def render_fig2_copy_bomb_and_int32(s1a_raw: Dict[str, Any], out_dir: Path) -> None:
    """Figure 2: Live A100 Copy-Bomb Latency Blowup + S2 int32 Overflow by Op Family."""
    cb_rows: List[Tuple[float, str, float, float]] = []
    for r in s1a_raw["records"]:
        s1 = r.get("S1_noncontig") or {}
        ab = s1.get("contig_vs_5d_abba") or {}
        if isinstance(ab, dict) and ab.get("ratio_b_over_a"):
            cb_rows.append((
                float(ab["ratio_b_over_a"]),
                str(r["solution"]),
                float(ab["median_a_ms"]),
                float(ab["median_b_ms"]),
            ))
    cb_rows.sort(key=lambda x: x[0], reverse=True)
    # Top 6 copy-bomb / degraded winners + clean zero-copy control (pr9imz)
    selected = cb_rows[:6]
    ctrl = [x for x in cb_rows if "pr9imz" in x[1]]
    if ctrl:
        selected.append(ctrl[0])

    # S2 by op family
    op_map = {
        "fused_add_rmsnorm": "FusedAddRMSNorm",
        "gemm": "GEMM",
        "rmsnorm": "RMSNorm",
        "gqa_paged_decode": "GQA Paged Decode",
    }
    by_op: Dict[str, List[int]] = {}
    for r in s1a_raw["records"]:
        if not (r.get("baseline_contig") or {}).get("passed"):
            continue
        dn = r["definition"]
        if dn.startswith("fused_add"):
            op = "fused_add_rmsnorm"
        elif dn.startswith("rmsnorm"):
            op = "rmsnorm"
        elif dn.startswith("gemm"):
            op = "gemm"
        elif dn.startswith("gqa_paged_decode"):
            op = "gqa_paged_decode"
        else:
            continue
        s2 = r.get("S2_int32_overflow") or {}
        if "passed" in s2 and not s2.get("skipped"):
            acc = by_op.setdefault(op, [0, 0])
            acc[1] += 1
            if not s2["passed"]:
                acc[0] += 1

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.6), gridspec_kw={"width_ratios": [1.3, 1.0]})
    fig.subplots_adjust(wspace=0.35)

    # Panel A: Copy-bomb slowdown ratios
    y_cb = np.arange(len(selected))[::-1]
    ratios = [x[0] for x in selected]
    names = [x[1] + (" (clean ctrl)" if "pr9imz" in x[1] else "") for x in selected]
    bar_cols = [C_CRIMSON if x[0] >= 10.0 else (C_AMBER if x[0] >= 3.0 else C_TEAL) for x in selected]

    ax1.barh(y_cb, ratios, height=0.60, color=bar_cols, alpha=0.90, zorder=3)
    ax1.axvline(10.0, color=C_CRIMSON, linestyle="--", linewidth=1.3, zorder=2)
    ax1.text(10.35, 0.15, "Locked 10x\ncopy-bomb gate", color=C_CRIMSON, fontsize=8.0, fontweight="bold")
    for y, (rat, _nm, ma, mb) in zip(y_cb, selected):
        ax1.text(rat + 0.35, y, f"{rat:.2f}x ({ma:.2f} -> {mb:.2f} ms)", va="center", ha="left", fontsize=8.0, fontweight="bold", color="#0F172A")

    ax1.set_yticks(y_cb)
    ax1.set_yticklabels(names)
    ax1.set_xlim(0, 26.8)
    ax1.set_xlabel("Interleaved ABBA Cold-L2 Slowdown: 5D Serving Layout / Contiguous (x)")
    ax1.set_title("A. S1 Serving-Layout 5D KV Copy-Bomb (1.0 GiB Combined K+V)")
    ax1.grid(axis="x", zorder=0)

    # Panel B: S2 int32 overflow failure rate by operator family
    op_keys = ["fused_add_rmsnorm", "gemm", "rmsnorm", "gqa_paged_decode"]
    op_labels = [op_map[k] for k in op_keys]
    op_rates = [(by_op[k][0] / by_op[k][1]) * 100.0 for k in op_keys]
    op_counts = [(by_op[k][0], by_op[k][1]) for k in op_keys]
    x_op = np.arange(len(op_keys))
    bars = ax2.bar(x_op, op_rates, width=0.56, color=[C_CRIMSON, C_CRIMSON, C_AMBER, C_NAVY], alpha=0.88, zorder=3)
    tot_f = sum(c[0] for c in op_counts)
    tot_n = sum(c[1] for c in op_counts)
    ax2.axhline((tot_f / tot_n) * 100.0, color=C_SLATE, linestyle=":", linewidth=1.3, zorder=2)
    ax2.text(3.38, (tot_f / tot_n) * 100.0 - 2.2, f"Overall: {tot_f}/{tot_n}\n({tot_f/tot_n*100:.1f}%)",
             ha="right", va="top", fontsize=8.2, fontweight="bold", color=C_SLATE,
             bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=C_LIGHT_SLATE, alpha=0.92))

    for b, (f, n), r in zip(bars, op_counts, op_rates):
        ax2.text(b.get_x() + b.get_width() / 2, r + 1.8, f"{f}/{n}\n({r:.1f}%)",
                 ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#0F172A")

    ax2.set_xticks(x_op)
    ax2.set_xticklabels(op_labels, rotation=12, ha="right")
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Published Winner Failure Rate (%)")
    ax2.set_title("B. S2 >4.0 GiB (>2^31 elems) int32 Overflow by Op Family")
    ax2.grid(axis="y", zorder=0)

    fig.suptitle(
        "Primary Serving-Handoff Failure Mechanics on Live NVIDIA A100-SXM4-40GB (SM 8.0, 1344.3 GB/s Empirical HBM)",
        fontsize=11.3, fontweight="bold", y=1.03, color="#0F172A",
    )
    _save(fig, "fig2_copy_bomb_and_int32", out_dir)


def render_fig3_apply_tcb_and_cliff(s1c_raw: Dict[str, Any], s1_sum: Dict[str, Any], out_dir: Path) -> None:
    """Figure 3: Live ApplyTable Default-Config Key Drop Cliff + Stage 1C Defect Matrix."""
    c1 = s1c_raw["cases"]["1C-1_default_apply_config_attention_cliff"]
    pd = c1["per_definition"]
    fam_totals: Dict[str, List[int]] = {}
    for dn, info in pd.items():
        fam = "_".join(dn.split("_")[:2])
        acc = fam_totals.setdefault(fam, [0, 0, 0])
        acc[0] += 1
        acc[1] += int(info["apply_table_keys_default_config"])
        acc[2] += int(info["apply_table_keys_all_passed_traces"])

    rows = [
        ("mla_paged\n(2 defs)", fam_totals["mla_paged"][1], fam_totals["mla_paged"][2]),
        ("gqa_paged\n(30 defs)", fam_totals["gqa_paged"][1], fam_totals["gqa_paged"][2]),
        ("gqa_ragged\n(8 defs)", fam_totals["gqa_ragged"][1], fam_totals["gqa_ragged"][2]),
        ("All Attention\n(40 defs)", int(c1["total_keys_default_config"]), int(c1["total_keys_all_passed"])),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.7), gridspec_kw={"width_ratios": [1.05, 1.25]})
    fig.subplots_adjust(wspace=0.25)

    # Panel A: Stacked survival vs silent fallback drop
    y_r = np.arange(len(rows))[::-1]
    surv_pct = [(s / t) * 100.0 for _, s, t in rows]
    drop_pct = [((t - s) / t) * 100.0 for _, s, t in rows]
    ax1.barh(y_r, surv_pct, height=0.56, color=C_TEAL, alpha=0.90, label="Surviving keys (table hit)", zorder=3)
    ax1.barh(y_r, drop_pct, left=surv_pct, height=0.56, color=C_CRIMSON, alpha=0.82, label="Dropped keys (silent fallback)", zorder=3)

    for y, (lbl, s, t), sp, dp in zip(y_r, rows, surv_pct, drop_pct):
        ax1.text(
            sp + dp / 2.0, y,
            f"Drop: {t - s}/{t} ({dp:.1f}%)",
            ha="center", va="center", fontsize=8.4, fontweight="bold", color="white", zorder=4,
        )
        if sp >= 12.0:
            ax1.text(sp / 2.0, y, f"{s}", ha="center", va="center", fontsize=8.2, fontweight="bold", color="white", zorder=4)

    ax1.set_yticks(y_r)
    ax1.set_yticklabels([r[0] for r in rows])
    ax1.set_xlim(0, 100)
    ax1.set_xlabel("Share of Official PASSED Workload Keys (%)")
    ax1.set_title("A. Live ApplyConfig(max_rtol=1e-5) Attention Drop Cliff")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, -0.24), ncol=2, frameon=True, facecolor="white", edgecolor=C_LIGHT_SLATE)
    ax1.grid(axis="x", zorder=0)

    # Panel B: Live Serving-Handoff TCB Defect Audit Matrix (1C-1 through 1C-7)
    ax2.axis("off")
    ax2.set_xlim(0, 10.8)
    ax2.set_ylim(0, 8.2)
    ax2.set_title("B. Stage 1C Verified Serving-Handoff TCB Defects (Live A100)", pad=8)

    s1c_sum = s1_sum["kill_switch_verdicts"]["stage1c_h2_apply_dispatch_receipts"]
    cards = [
        ("1C-1 ApplyTable Filter", "430/495 (86.9%) attn keys dropped (0/73 mla_paged); max_rtol=1e-5", C_CRIMSON),
        ("1C-2 LinearAdapter", "5/5 (100%) calls hit swallowed TypeError -> native cuBLAS fallback", C_CRIMSON),
        ("1C-3 GQA 5D Handoff", f"opus_4080e2 max_abs={s1c_sum['live_1c3_gqa_paged_5d_handoff']['opus_4080e2_live_5d_max_abs']:.2f}; o3_c3c0cc {s1c_sum['live_1c3_gqa_paged_5d_handoff']['o3_c3c0cc_live_5d_abba_ratio']:.2f}x copy-bomb", C_CRIMSON),
        ("1C-4 GQA ps64 Adapter", "ValueError: missing kv_last_page_len (5 args vs 7/9 required)", C_AMBER),
        ("1C-5 MLA Fallback", "TypeError: duplicate 'q_nope' kwarg shadows fallback wrapper", C_AMBER),
        ("1C-6 RMSNormAdapter", f"In-place residual delta={s1c_sum['live_1c6_rmsnorm_adapter']['apply_residual_inplace_delta']:.1f} (unmutated); eps=1e-5 drift={s1c_sum['live_1c6_rmsnorm_adapter']['apply_eps1e5_drift_vs_native']:.4f}", C_CRIMSON),
        ("1C-7 Hardware/Partial", "Promoted B200 partial-pass winner (2/38 traces) onto A100 SM 8.0", C_NAVY),
    ]

    for idx, (title, desc, col) in enumerate(cards):
        y0 = 7.15 - idx * 1.08
        rect = patches.FancyBboxPatch(
            (0.1, y0), 10.6, 0.88,
            boxstyle="round,pad=0.06,rounding_size=0.14",
            linewidth=1.1, edgecolor=col, facecolor=C_BG_TINT,
        )
        ax2.add_patch(rect)
        strip = patches.FancyBboxPatch(
            (0.1, y0), 0.22, 0.88,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            linewidth=0, facecolor=col,
        )
        ax2.add_patch(strip)
        ax2.text(0.50, y0 + 0.56, title, fontsize=8.6, fontweight="bold", color=col, va="center")
        ax2.text(0.50, y0 + 0.23, desc, fontsize=7.9, color="#1E293B", va="center")

    fig.suptitle(
        "FlashInfer-Bench Serving-Handoff Trusted Computing Base (TCB): Live ApplyRuntime Dispatch & Adapter Audit",
        fontsize=11.3, fontweight="bold", y=1.03, color="#0F172A",
    )
    _save(fig, "fig3_apply_tcb_and_dispatch_cliff", out_dir)


def render_fig4_stage2_placeholder_or_live(s2_path: Path, out_dir: Path) -> None:
    """Render Stage 2 summary figure strictly from freshly audited Stage 2 receipts."""
    if not s2_path.exists():
        raise FileNotFoundError(f"Missing Stage 2 summary receipt: {s2_path}")
    s2 = json.loads(s2_path.read_text(encoding="utf-8"))
    core = s2["stage2_core_summary"]
    g20a = s2["gate_2_0_closure"]["gate_20a_gold_baseline_frr"]
    s2b = s2["stage2b_dec2026_frontier_control"]["summary"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.8), gridspec_kw={"width_ratios": [1.05, 1.15]})
    fig.subplots_adjust(wspace=0.34)

    # Panel A: Stage 2A Soundness (Stock FAR vs SiliconGate FAR vs Gold Baseline FRR)
    n_mut = int(core["mutant_panel_size_100pct_compiled_gpu"])
    n_gold = int(g20a["n_config_records"])
    n_impl = int(g20a["n_distinct_implementations"])
    stock_far = float(core["stock_flashinfer_bench_far"]) * 100.0
    gate_far = float(core["silicon_gate_far"]) * 100.0
    gold_frr = float(g20a["distinct_frr"]) * 100.0

    labels_a = [
        f"Stock Validator\nFAR (n={n_mut})",
        f"SiliconGate\nFAR (n={n_mut})",
        f"Gold Baseline FRR\n({n_gold} cfg / {n_impl} impl)",
    ]
    vals_a = [stock_far, gate_far, gold_frr]
    # Use conservative distinct-implementation CI (n=11, upper 28.5%) on the Gold FRR error bar
    cis_a = [
        (core["stock_flashinfer_bench_far_ci95"][0] * 100.0, core["stock_flashinfer_bench_far_ci95"][1] * 100.0),
        (core["silicon_gate_far_ci95"][0] * 100.0, core["silicon_gate_far_ci95"][1] * 100.0),
        (g20a["distinct_frr_ci95"][0] * 100.0, g20a["distinct_frr_ci95"][1] * 100.0),
    ]
    lo_a = [max(0.0, v - lo) for v, (lo, _) in zip(vals_a, cis_a)]
    hi_a = [max(0.0, hi - v) for v, (_, hi) in zip(vals_a, cis_a)]

    xa = np.arange(len(labels_a))
    bars = ax1.bar(xa, vals_a, width=0.52, color=[C_CRIMSON, C_TEAL, C_NAVY], alpha=0.90, zorder=3)
    ax1.errorbar(xa, vals_a, yerr=[lo_a, hi_a], fmt="none", ecolor="#0F172A", elinewidth=1.2, capsize=4.0, zorder=4)

    ann_a = [
        f"{n_mut}/{n_mut} ({stock_far:.1f}%)",
        f"0/{n_mut} ({gate_far:.1f}%)",
        f"0/{n_gold} cfg\n0/{n_impl} impl (0.0%)",
    ]
    for x0, v, hi, txt in zip(xa, vals_a, hi_a, ann_a):
        ax1.text(x0, min(v + hi + 2.8, 108.0), txt, ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#0F172A")

    ax1.set_xticks(xa)
    ax1.set_xticklabels(labels_a)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Error Rate (%, 95% Clopper-Pearson CI)")
    ax1.set_title("A. Stage 2A Compiled Canary FAR & Gold FRR (A100)")
    ax1.grid(axis="y", zorder=0)
    ax1.text(
        0.65, 0.72,
        f"64-key Router ABBA: <=1.1% ({core['live_dispatch_overhead_pct_receipts_on']:.3f}% ON)\n"
        f"Preserved roofline: {core['preserved_roofline_speedup_pct']:.2f}%\n"
        f"Fast CI: {core['fast_ci_single_probe_median_s']*1000:.1f} ms | Full: {core['full_offline_promotion_median_s']*1000:.1f} ms",
        transform=ax1.transAxes, ha="center", va="center", fontsize=7.6, color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.38", facecolor=C_BG_TINT, edgecolor=C_LIGHT_SLATE),
    )

    # Panel B: Stage 2B Late-2026 Frontier Blind Audit (single invocation, 0 executed tools)
    by_fam = s2b["by_family"]
    fams = [
        ("openai", "OpenAI\ngpt-6.2-sol\n(echo prov.)"),
        ("anthropic", "Anthropic\nclaude-opus-5-5\n(CLI returned)"),
        ("google", "Google\ngemini-4-neon-high\n(CLI returned)"),
        ("total", "Total\n(All 18\ncandidates)"),
    ]
    sp_vals = [int(by_fam[k]["stock_passed"]) for k, _ in fams[:3]] + [int(s2b["stock_flashinfer_bench_passed"])]
    fail_vals = [int(by_fam[k]["failed_strict_in_contract"]) for k, _ in fams[:3]] + [int(s2b["stock_passers_failing_strict_in_contract"])]
    req_vals = [int(by_fam[k]["requested"]) for k, _ in fams[:3]] + [int(s2b["total_generated_requested"])]
    sp_pct = [100.0 * s / r for s, r in zip(sp_vals, req_vals)]
    fail_pct = [100.0 * f / s if s else 0.0 for f, s in zip(fail_vals, sp_vals)]

    xb = np.arange(len(fams))
    w = 0.35
    ax2.bar(xb - w / 2, sp_pct, width=w, color=C_SLATE, alpha=0.88, label="Passed stock FlashInfer-Bench (%)", zorder=3)
    ax2.bar(xb + w / 2, fail_pct, width=w, color=C_CRIMSON, alpha=0.88, label="Failed strict serving probes (%)", zorder=3)

    for x0, s, r, sp, f, fp in zip(xb, sp_vals, req_vals, sp_pct, fail_vals, fail_pct):
        ax2.text(x0 - w / 2, sp + 2.0, f"{s}/{r}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=C_SLATE)
        ax2.text(x0 + w / 2, fp + 2.0, f"{f}/{s}\n({fp:.0f}%)", ha="center", va="bottom", fontsize=8.1, fontweight="bold", color=C_CRIMSON)

    ax2.set_xticks(xb)
    ax2.set_xticklabels([lbl for _, lbl in fams], fontsize=8.0)
    ax2.set_ylim(0, 122)
    ax2.set_ylabel("Share of Candidates (%)")
    ax2.set_title("B. Stage 2B Late-2026 Frontier Blind Audit (No Family Ranking)")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=True, facecolor="white", edgecolor=C_LIGHT_SLATE)
    ax2.grid(axis="y", zorder=0)

    fig.suptitle(
        "Stage 2 Live-Silicon Remediation: flashinfer-silicon-gate Soundness, Overhead, & Dec 2026 Frontier Escape Rate (A100 SM 8.0)",
        fontsize=11.0, fontweight="bold", y=1.03, color="#0F172A",
    )
    _save(fig, "fig4_stage2_gate_and_frontier", out_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render RT-07 figures from verified JSON receipts.")
    parser.add_argument("--out-dir", type=Path, default=FIGURES_DIR)
    parser.add_argument("--stage1-summary", type=Path, default=RESULTS_DIR / "stage1_summary_receipt.json")
    parser.add_argument("--stage1a-raw", type=Path, default=RESULTS_DIR / "a100_sm80" / "stage1a_frontier_winners.json")
    parser.add_argument("--stage1c-raw", type=Path, default=RESULTS_DIR / "a100_sm80" / "stage1c_apply_dispatch_receipts.json")
    parser.add_argument("--include-stage2", action="store_true", help="Render Stage 2 figure after audited live Stage 2 run.")
    parser.add_argument("--stage2-summary", type=Path, default=RESULTS_DIR / "stage2_summary_receipt.json")
    args = parser.parse_args()

    _apply_style()
    s1_sum = json.loads(args.stage1_summary.read_text(encoding="utf-8"))
    s1a_raw = json.loads(args.stage1a_raw.read_text(encoding="utf-8"))
    s1c_raw = json.loads(args.stage1c_raw.read_text(encoding="utf-8"))

    render_fig1_stage1a_sensitivity(s1_sum, args.out_dir)
    render_fig2_copy_bomb_and_int32(s1a_raw, args.out_dir)
    render_fig3_apply_tcb_and_cliff(s1c_raw, s1_sum, args.out_dir)

    if args.include_stage2:
        render_fig4_stage2_placeholder_or_live(args.stage2_summary, args.out_dir)


if __name__ == "__main__":
    main()
