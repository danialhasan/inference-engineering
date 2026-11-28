#!/usr/bin/env python3
"""Generate publication-grade vector SVG (and optional PNG) figures for Model Carving.

Outputs:
  1. `layer_survival.svg` (.png):
     Full 32-layer x 2-sublayer (`Attn` vs `MLP`) architecture survival map across
     Prose (10%, 20%, 30%) vs Coding (10%, 20%, 30%) calibration, highlighting the
     3:1 Gated DeltaNet / Full-Attention (`L3, 7, 11, 15, 19, 23, 27, 31`) topology
     alongside grouped survival-rate bars by sublayer family.
  2. `carving_pareto.svg` (.png):
     Two-panel empirical Pareto frontier:
       - Left: In-domain Held-Out Perplexity vs Physical CUDA Decode Speedup (`B=1` & `B=8`),
         contrasting Physically Carved vs Unexcised Gated (`g in {0,1}`) and Random Carving.
       - Right: Cross-Domain Perplexity Transfer (Code-carved vs Prose-carved evaluated on
         both Coding and Prose test sets across sparsity budgets).
"""

from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

PALETTE = {
    "bg": "#ffffff",
    "panel": "#f8fafc",
    "grid": "#e2e8f0",
    "axis": "#334155",
    "text": "#0f172a",
    "muted": "#64748b",
    "deltanet": "#0072b2",       # Okabe-Ito deep blue (DeltaNet_attn)
    "deltanet_mlp": "#56b4e9",   # Okabe-Ito sky blue (DeltaNet_MLP)
    "full_attn": "#d55e00",      # Okabe-Ito vermilion (Full_attn)
    "full_mlp": "#e69f00",       # Okabe-Ito amber (Full_MLP)
    "carved_fill": "#f1f5f9",
    "carved_stroke": "#cbd5e1",
    "carved_x": "#94a3b8",
    "prose": "#0072b2",
    "coding": "#009e73",         # Okabe-Ito bluish green
    "gated": "#94a3b8",
    "null": "#dc2626",
}


def _esc(s: Any) -> str:
    return html.escape(str(s), quote=True)


def render_layer_survival_svg(receipt: Dict[str, Any]) -> str:
    arch = receipt["architecture"]
    num_layers = int(arch["num_layers"])
    full_layers = set(int(x) for x in arch["full_attention_layers"])
    runs = receipt["carving_runs"]
    hw = receipt["hardware"]

    width, height = 1160, 620
    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, sans-serif">',
        f'<rect width="{width}" height="{height}" fill="{PALETTE["bg"]}" rx="8"/>',
        f'<text x="36" y="38" font-size="19" font-weight="700" fill="{PALETTE["text"]}">Model Carving Sublayer Survival Map — {_esc(receipt["model_id"])} (3:1 Hybrid Architecture)</text>',
        f'<text x="36" y="60" font-size="12.5" fill="{PALETTE["muted"]}">Hardware: {_esc(hw["device_name"])} ({_esc(receipt["dtype"])}) · Colored tile = Surviving sublayer · Crossed grey tile (#rank) = Carved into g=0 absorbing state</text>',
    ]

    # --- Top Panel: Layer x Run Survival Matrix ---
    grid_x0 = 152
    grid_y0 = 96
    cell_w = min(29.0, (width - grid_x0 - 44) / max(1, num_layers))
    sub_h = 14.0
    row_gap = 12.0
    block_h = 2 * sub_h + 3.0

    # Layer column headers
    for l_idx in range(num_layers):
        cx = grid_x0 + l_idx * cell_w + cell_w * 0.5
        is_full = l_idx in full_layers
        lbl_color = PALETTE["full_attn"] if is_full else PALETTE["muted"]
        weight = "700" if is_full else "500"
        parts.append(
            f'<text x="{cx:.1f}" y="{grid_y0 - 10}" text-anchor="middle" font-size="10" font-weight="{weight}" fill="{lbl_color}">L{l_idx}</text>'
        )
        if is_full:
            parts.append(
                f'<circle cx="{cx:.1f}" cy="{grid_y0 - 24}" r="3.2" fill="{PALETTE["full_attn"]}"/>'
            )

    parts.append(
        f'<text x="{grid_x0 - 8}" y="{grid_y0 - 20}" text-anchor="end" font-size="9.5" font-weight="600" fill="{PALETTE["full_attn"]}">Full-Attn ●</text>'
    )

    for r_idx, run in enumerate(runs):
        ry = grid_y0 + r_idx * (block_h + row_gap)
        dom = run["calibration_domain"].capitalize()
        pct = int(round(run["target_prune"] * 100))
        keep_mask = run["survival"]["keep_mask"]
        rank_by_sub: Dict[int, int] = {
            int(item["sublayer_id"]): int(item["rank"]) for item in run["train"]["carving_order"]
        }

        dom_color = PALETTE["coding"] if run["calibration_domain"] == "coding" else PALETTE["prose"]
        parts.append(
            f'<text x="36" y="{ry + 12:.1f}" font-size="12" font-weight="700" fill="{dom_color}">{_esc(dom)} -{pct}%</text>'
        )
        parts.append(
            f'<text x="142" y="{ry + 10:.1f}" text-anchor="end" font-size="9.5" fill="{PALETTE["muted"]}">Attn</text>'
        )
        parts.append(
            f'<text x="142" y="{ry + sub_h + 13:.1f}" text-anchor="end" font-size="9.5" fill="{PALETTE["muted"]}">MLP</text>'
        )

        for l_idx in range(num_layers):
            is_full = l_idx in full_layers
            x = grid_x0 + l_idx * cell_w + 1.5
            w = max(6.0, cell_w - 3.0)

            for sub_offset in (0, 1):
                u_id = 2 * l_idx + sub_offset
                kept = bool(keep_mask[u_id])
                y = ry + sub_offset * (sub_h + 2.0)
                if sub_offset == 0:
                    alive_fill = PALETTE["full_attn"] if is_full else PALETTE["deltanet"]
                else:
                    alive_fill = PALETTE["full_mlp"] if is_full else PALETTE["deltanet_mlp"]

                if kept:
                    parts.append(
                        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{sub_h:.1f}" rx="2.5" fill="{alive_fill}" opacity="0.92"/>'
                    )
                else:
                    parts.append(
                        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{sub_h:.1f}" rx="2.5" fill="{PALETTE["carved_fill"]}" stroke="{PALETTE["carved_stroke"]}" stroke-width="1"/>'
                    )
                    rk = rank_by_sub.get(u_id)
                    if rk is not None and w >= 16:
                        parts.append(
                            f'<text x="{x + w * 0.5:.1f}" y="{y + 10.2:.1f}" text-anchor="middle" font-size="8.2" font-weight="600" fill="{PALETTE["muted"]}">#{rk}</text>'
                        )
                    else:
                        parts.append(
                            f'<line x1="{x + 2:.1f}" y1="{y + 2:.1f}" x2="{x + w - 2:.1f}" y2="{y + sub_h - 2:.1f}" stroke="{PALETTE["carved_x"]}" stroke-width="1.2"/>'
                        )

    # Legend under matrix
    leg_y = grid_y0 + len(runs) * (block_h + row_gap) + 8
    legend_items = [
        (PALETTE["deltanet"], "DeltaNet_attn (24)" if num_layers == 32 else "DeltaNet_attn"),
        (PALETTE["full_attn"], "Full_attn (8 @ L3..L31)" if num_layers == 32 else "Full_attn"),
        (PALETTE["deltanet_mlp"], "DeltaNet_MLP"),
        (PALETTE["full_mlp"], "Full_MLP"),
        (PALETTE["carved_fill"], "Carved (#absorption rank)"),
    ]
    lx = grid_x0
    for col, lbl in legend_items:
        stroke = f' stroke="{PALETTE["carved_stroke"]}"' if col == PALETTE["carved_fill"] else ""
        parts.append(f'<rect x="{lx}" y="{leg_y - 9}" width="12" height="12" rx="2" fill="{col}"{stroke}/>')
        parts.append(f'<text x="{lx + 17}" y="{leg_y + 1}" font-size="11" fill="{PALETTE["text"]}">{_esc(lbl)}</text>')
        lx += 188

    # --- Bottom Panel: Survival Rate (%) by Sublayer Category (Prose vs Coding across Sparsities) ---
    bar_top = leg_y + 38
    bar_h = height - bar_top - 46
    panels = [("prose", "Prose Calibration Survival (%)", 76), ("coding", "Coding Calibration Survival (%)", 624)]
    cats = [
        ("DeltaNet_attn", PALETTE["deltanet"]),
        ("Full_attn", PALETTE["full_attn"]),
        ("DeltaNet_MLP", PALETTE["deltanet_mlp"]),
        ("Full_MLP", PALETTE["full_mlp"]),
    ]

    for dom_key, title, px in panels:
        pw = 476
        parts.append(f'<rect x="{px}" y="{bar_top}" width="{pw}" height="{bar_h}" fill="{PALETTE["panel"]}" rx="6" stroke="{PALETTE["grid"]}"/>')
        parts.append(f'<text x="{px + 14}" y="{bar_top + 21}" font-size="13" font-weight="700" fill="{PALETTE["text"]}">{_esc(title)}</text>')

        plot_x = px + 44
        plot_y = bar_top + 34
        plot_w = pw - 60
        plot_h = bar_h - 62

        for frac in (0.0, 0.5, 1.0):
            gy = plot_y + plot_h * (1.0 - frac)
            parts.append(f'<line x1="{plot_x}" y1="{gy:.1f}" x2="{plot_x + plot_w}" y2="{gy:.1f}" stroke="{PALETTE["grid"]}" stroke-dasharray="3,3"/>')
            parts.append(f'<text x="{plot_x - 6}" y="{gy + 3.5:.1f}" text-anchor="end" font-size="9.5" fill="{PALETTE["muted"]}">{int(frac * 100)}%</text>')

        dom_runs = [r for r in runs if r["calibration_domain"] == dom_key]
        group_w = plot_w / max(1, len(dom_runs))
        for g_idx, dr in enumerate(dom_runs):
            gx = plot_x + g_idx * group_w
            bw = min(22.0, (group_w - 24) / len(cats))
            start_x = gx + (group_w - bw * len(cats) - 6) * 0.5
            for c_idx, (c_name, c_col) in enumerate(cats):
                rate = float(dr["survival"]["by_category"][c_name]["survival_rate"])
                bh = max(1.5, rate * plot_h)
                bx = start_x + c_idx * (bw + 2)
                by = plot_y + plot_h - bh
                parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="2" fill="{c_col}"/>')
                parts.append(
                    f'<text x="{bx + bw * 0.5:.1f}" y="{by - 3:.1f}" text-anchor="middle" font-size="8.5" font-weight="600" fill="{PALETTE["text"]}">{int(round(rate * 100))}%</text>'
                )
            pct = int(round(dr["target_prune"] * 100))
            parts.append(
                f'<text x="{gx + group_w * 0.5:.1f}" y="{plot_y + plot_h + 16:.1f}" text-anchor="middle" font-size="10.5" font-weight="600" fill="{PALETTE["text"]}">{pct}% Carved</text>'
            )

    parts.append("</svg>")
    return "\n".join(parts)


def render_carving_pareto_svg(receipt: Dict[str, Any]) -> str:
    dense = receipt["dense_baseline"]
    runs = receipt["carving_runs"]
    hw = receipt["hardware"]
    decode_keys = list(dense["decode"].keys())
    b1 = decode_keys[0]
    b_hi = decode_keys[-1]

    width, height = 1160, 520
    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, sans-serif">',
        f'<rect width="{width}" height="{height}" fill="{PALETTE["bg"]}" rx="8"/>',
        f'<text x="36" y="38" font-size="19" font-weight="700" fill="{PALETTE["text"]}">Perplexity vs. Physical Decode Speedup Pareto Curve — {_esc(receipt["model_id"])}</text>',
        f'<text x="36" y="60" font-size="12.5" fill="{PALETTE["muted"]}">Hardware: {_esc(hw["device_name"])} ({_esc(receipt["dtype"])}) · Left: In-domain PPL ratio vs {b1} decode speedup · Right: Cross-domain PPL &amp; {b_hi} throughput</text>',
    ]

    # --- Left Panel: Decode Speedup (x-axis) vs Relative Held-Out PPL (y-axis, lower is better) ---
    lx, ly, lw, lh = 76, 92, 470, 356
    parts.append(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" fill="{PALETTE["panel"]}" rx="6" stroke="{PALETTE["grid"]}"/>')
    parts.append(f'<text x="{lx + 16}" y="{ly + 24}" font-size="13.5" font-weight="700" fill="{PALETTE["text"]}">1. In-Domain PPL Ratio vs. {b1} Decode Speedup (×)</text>')

    px0, py0 = lx + 56, ly + 44
    pw, ph = lw - 78, lh - 92

    speedups = [1.0] + [r["throughput"]["physically_carved"][b1]["speedup_vs_dense_x"] for r in runs]
    speedups += [r["throughput"]["gated_unexcised_b1"]["speedup_vs_dense_x"] for r in runs]
    min_x = min(0.92, min(speedups) - 0.04)
    max_x = max(1.35, max(speedups) + 0.08)

    ppl_ratios = [1.0] + [
        r["eval"][r["calibration_domain"]]["ppl_ratio_vs_dense"] for r in runs
    ]
    log_min_y = 0.0  # log10(1.0)
    log_max_y = max(0.75, math.log10(max(ppl_ratios) * 1.25))

    def map_x(v: float) -> float:
        return px0 + ((v - min_x) / max(1e-6, max_x - min_x)) * pw

    def map_y(v: float) -> float:
        lv = math.log10(max(1.0, v))
        lv_c = min(log_max_y, max(log_min_y, lv))
        return py0 + ph - ((lv_c - log_min_y) / max(1e-6, log_max_y - log_min_y)) * ph

    y_ticks = [t for t in (1.0, 1.5, 2.5, 5.0, 10.0, 20.0, 35.0) if math.log10(t) <= log_max_y * 1.02]
    if len(y_ticks) < 4:
        y_ticks = [10 ** (log_min_y + (log_max_y - log_min_y) * (i / 4.0)) for i in range(5)]
    for yv in y_ticks:
        gy = map_y(yv)
        parts.append(f'<line x1="{px0}" y1="{gy:.1f}" x2="{px0 + pw}" y2="{gy:.1f}" stroke="{PALETTE["grid"]}" stroke-dasharray="3,3"/>')
        lbl = f"{yv:.1f}×" if yv < 10 else f"{yv:.0f}×"
        parts.append(f'<text x="{px0 - 8}" y="{gy + 3.5:.1f}" text-anchor="end" font-size="10" fill="{PALETTE["muted"]}">{lbl}</text>')

    for tick_i in range(5):
        xv = min_x + (max_x - min_x) * (tick_i / 4.0)
        gx = map_x(xv)
        parts.append(f'<line x1="{gx:.1f}" y1="{py0}" x2="{gx:.1f}" y2="{py0 + ph}" stroke="{PALETTE["grid"]}" stroke-dasharray="3,3"/>')
        parts.append(f'<text x="{gx:.1f}" y="{py0 + ph + 16:.1f}" text-anchor="middle" font-size="10" fill="{PALETTE["muted"]}">{xv:.2f}×</text>')

    parts.append(f'<text x="{px0 + pw * 0.5:.1f}" y="{ly + lh - 12}" text-anchor="middle" font-size="11.5" font-weight="600" fill="{PALETTE["axis"]}">Autoregressive Decode Speedup vs. Dense ({b1}, use_cache=True) →</text>')
    parts.append(f'<text x="{lx + 16}" y="{py0 + ph * 0.5:.1f}" text-anchor="middle" font-size="11.5" font-weight="600" fill="{PALETTE["axis"]}" transform="rotate(-90 {lx + 16} {py0 + ph * 0.5:.1f})">Held-Out PPL / Dense PPL (Lower = Better)</text>')

    # Plot Gated (unexcised) baseline points first
    for r in runs:
        gx = map_x(r["throughput"]["gated_unexcised_b1"]["speedup_vs_dense_x"])
        gy = map_y(r["eval"][r["calibration_domain"]]["ppl_ratio_vs_dense"])
        parts.append(f'<circle cx="{gx:.1f}" cy="{gy:.1f}" r="4.5" fill="none" stroke="{PALETTE["gated"]}" stroke-width="1.8"/>')

    # Plot Physically Carved curves for Prose and Coding
    for dom, col in (("prose", PALETTE["prose"]), ("coding", PALETTE["coding"])):
        d_runs = sorted([r for r in runs if r["calibration_domain"] == dom], key=lambda z: z["target_prune"])
        pts: List[Tuple[float, float, str]] = [(map_x(1.0), map_y(1.0), "0%")]
        for dr in d_runs:
            sx = dr["throughput"]["physically_carved"][b1]["speedup_vs_dense_x"]
            pr = dr["eval"][dom]["ppl_ratio_vs_dense"]
            pts.append((map_x(sx), map_y(pr), f"-{int(round(dr['target_prune'] * 100))}%"))

        poly = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in pts)
        parts.append(f'<polyline points="{poly}" fill="none" stroke="{col}" stroke-width="2.6"/>')
        for idx_p, (x, y, tag) in enumerate(pts):
            rad = 6.0 if idx_p > 0 else 5.0
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{rad}" fill="{col}" stroke="#ffffff" stroke-width="1.4"/>')
            if idx_p > 0:
                dy_off = -9 if dom == "coding" else 14
                parts.append(f'<text x="{x + 6:.1f}" y="{y + dy_off:.1f}" font-size="9.5" font-weight="700" fill="{col}">{tag}</text>')

    # --- Right Panel: Cross-Domain Held-Out PPL & Batched Throughput Bars ---
    rx, ry, rw, rh = 588, 92, 536, 356
    parts.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" fill="{PALETTE["panel"]}" rx="6" stroke="{PALETTE["grid"]}"/>')
    parts.append(f'<text x="{rx + 16}" y="{ry + 24}" font-size="13.5" font-weight="700" fill="{PALETTE["text"]}">2. Held-Out Perplexity &amp; {b_hi} Decode Throughput (`tok/s`)</text>')

    qx0, qy0 = rx + 54, ry + 44
    qw, qh = rw - 76, rh - 92

    all_ppls = [dense["prose"]["ppl"], dense["coding"]["ppl"]] + [
        r["eval"]["prose"]["ppl"] for r in runs
    ] + [r["eval"]["coding"]["ppl"] for r in runs]
    log_q_max = max(1.5, math.log10(max(all_ppls) * 1.35))

    def map_qy(pv: float) -> float:
        lv = math.log10(max(1.0, pv))
        return qy0 + qh - (min(log_q_max, lv) / max(1e-6, log_q_max)) * qh

    for pv in (1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 800.0):
        if math.log10(pv) > log_q_max * 1.02:
            continue
        gy = map_qy(pv)
        parts.append(f'<line x1="{qx0}" y1="{gy:.1f}" x2="{qx0 + qw}" y2="{gy:.1f}" stroke="{PALETTE["grid"]}" stroke-dasharray="3,3"/>')
        parts.append(f'<text x="{qx0 - 6}" y="{gy + 3.5:.1f}" text-anchor="end" font-size="10" fill="{PALETTE["muted"]}">{pv:.0f}</text>')

    entries = [
        {
            "label": "Dense 0%",
            "prose_ppl": dense["prose"]["ppl"],
            "code_ppl": dense["coding"]["ppl"],
            "tps": dense["decode"][b_hi]["decode_tok_per_s"],
        }
    ]
    for r in runs:
        entries.append(
            {
                "label": f"{r['calibration_domain'][:4].capitalize()}-{int(round(r['target_prune'] * 100))}%",
                "prose_ppl": r["eval"]["prose"]["ppl"],
                "code_ppl": r["eval"]["coding"]["ppl"],
                "tps": r["throughput"]["physically_carved"][b_hi]["decode_tok_per_s"],
            }
        )

    slot_w = qw / len(entries)
    for e_idx, ent in enumerate(entries):
        sx = qx0 + e_idx * slot_w
        bw = min(20.0, (slot_w - 14) * 0.45)
        bx1 = sx + (slot_w - 2 * bw - 3) * 0.5
        bx2 = bx1 + bw + 3

        y1 = map_qy(ent["prose_ppl"])
        y2 = map_qy(ent["code_ppl"])
        h1 = max(2.0, qy0 + qh - y1)
        h2 = max(2.0, qy0 + qh - y2)

        parts.append(f'<rect x="{bx1:.1f}" y="{y1:.1f}" width="{bw:.1f}" height="{h1:.1f}" rx="2" fill="{PALETTE["prose"]}"/>')
        parts.append(f'<rect x="{bx2:.1f}" y="{y2:.1f}" width="{bw:.1f}" height="{h2:.1f}" rx="2" fill="{PALETTE["coding"]}"/>')

        parts.append(
            f'<text x="{sx + slot_w * 0.5:.1f}" y="{min(y1, y2) - 5:.1f}" text-anchor="middle" font-size="8.5" font-weight="700" fill="{PALETTE["axis"]}">{ent["tps"]:.0f} t/s</text>'
        )
        parts.append(
            f'<text x="{sx + slot_w * 0.5:.1f}" y="{qy0 + qh + 16:.1f}" text-anchor="middle" font-size="9.5" font-weight="600" fill="{PALETTE["text"]}">{_esc(ent["label"])}</text>'
        )

    parts.append(f'<text x="{qx0 + qw * 0.5:.1f}" y="{ry + rh - 12}" text-anchor="middle" font-size="11" font-weight="600" fill="{PALETTE["axis"]}">Configuration (Top labels = {b_hi} Physically Carved Decode tok/s)</text>')

    # Shared Legend at Bottom
    leg_y = 482
    leg_entries = [
        (PALETTE["prose"], "fill", "Prose Calibrated / Prose Held-Out PPL"),
        (PALETTE["coding"], "fill", "Coding Calibrated / Coding Held-Out PPL"),
        (PALETTE["gated"], "ring", "Gated Unexcised (g ∈ {0,1}, zero-multiplied without surgery)"),
    ]
    lx_cur = 76
    for col, style, text in leg_entries:
        if style == "fill":
            parts.append(f'<rect x="{lx_cur}" y="{leg_y - 10}" width="13" height="13" rx="2.5" fill="{col}"/>')
        else:
            parts.append(f'<circle cx="{lx_cur + 6.5}" cy="{leg_y - 3.5}" r="5" fill="none" stroke="{col}" stroke-width="2"/>')
        parts.append(f'<text x="{lx_cur + 20}" y="{leg_y + 1}" font-size="11.5" fill="{PALETTE["text"]}">{_esc(text)}</text>')
        lx_cur += 345

    parts.append("</svg>")
    return "\n".join(parts)


def maybe_render_matplotlib_pngs(receipt: Dict[str, Any], out_dir: Path) -> List[Path]:
    """Optionally render high-DPI PNG counterparts when matplotlib is available."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.patches as mpatches
        import matplotlib.pyplot as plt
        import numpy as np
    except Exception:
        return []

    written: List[Path] = []
    runs = receipt["carving_runs"]
    num_layers = int(receipt["architecture"]["num_layers"])
    full_layers = set(int(x) for x in receipt["architecture"]["full_attention_layers"])

    # 1. Layer survival RGB PNG (4-color Okabe-Ito sublayer taxonomy + carved grey)
    rgb_map = {
        "DeltaNet_attn": (0.00, 0.45, 0.70),
        "Full_attn": (0.84, 0.37, 0.00),
        "DeltaNet_MLP": (0.34, 0.71, 0.91),
        "Full_MLP": (0.90, 0.62, 0.00),
        "Carved": (0.94, 0.96, 0.97),
    }
    img = np.ones((len(runs) * 2, num_layers, 3), dtype=float)
    ylabels: List[str] = []
    for idx, r in enumerate(runs):
        km = r["survival"]["keep_mask"]
        pct = int(round(r["target_prune"] * 100))
        dom = r["calibration_domain"].capitalize()
        ylabels.append(f"{dom}-{pct}% Attn")
        ylabels.append(f"{dom}-{pct}% MLP")
        for l_idx in range(num_layers):
            is_full = l_idx in full_layers
            c_attn = "Full_attn" if is_full else "DeltaNet_attn"
            c_mlp = "Full_MLP" if is_full else "DeltaNet_MLP"
            img[2 * idx, l_idx] = rgb_map[c_attn] if km[2 * l_idx] else rgb_map["Carved"]
            img[2 * idx + 1, l_idx] = rgb_map[c_mlp] if km[2 * l_idx + 1] else rgb_map["Carved"]

    fig, ax = plt.subplots(figsize=(12.5, 5.2), dpi=180)
    ax.imshow(img, aspect="auto")
    ax.set_yticks(range(len(ylabels)))
    ax.set_yticklabels(ylabels, fontsize=8.5)
    ax.set_xticks(range(num_layers))
    ax.set_xticklabels(
        [f"L{i}*" if i in full_layers else f"L{i}" for i in range(num_layers)],
        fontsize=7.5,
        rotation=45,
    )
    ax.set_title(
        f"Model Carving Sublayer Survival Map — {receipt['model_id']} (* = Full-Attention Layer)",
        fontsize=11.5,
        fontweight="bold",
    )
    patches = [mpatches.Patch(color=v, label=k) for k, v in rgb_map.items()]
    ax.legend(handles=patches, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=5, fontsize=8.5)
    fig.tight_layout()
    p1 = out_dir / "layer_survival.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    written.append(p1)

    # 2. Pareto PNG (Log-scale PPL ratio vs B=1 & Gated comparison)
    dense = receipt["dense_baseline"]
    b1 = list(dense["decode"].keys())[0]
    fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=180)
    for dom, col in (("prose", "#0072b2"), ("coding", "#009e73")):
        drs = sorted([r for r in runs if r["calibration_domain"] == dom], key=lambda z: z["target_prune"])
        xs = [1.0] + [r["throughput"]["physically_carved"][b1]["speedup_vs_dense_x"] for r in drs]
        ys = [1.0] + [r["eval"][dom]["ppl_ratio_vs_dense"] for r in drs]
        ax.plot(xs, ys, marker="o", linewidth=2.2, color=col, label=f"{dom.capitalize()} Carved (Physical)")
        for dr in drs:
            sx = dr["throughput"]["physically_carved"][b1]["speedup_vs_dense_x"]
            sy = dr["eval"][dom]["ppl_ratio_vs_dense"]
            pct = int(round(dr["target_prune"] * 100))
            ax.annotate(f"-{pct}%", (sx, sy), textcoords="offset points", xytext=(5, 4), fontsize=8, color=col, fontweight="bold")

    g_xs = [r["throughput"]["gated_unexcised_b1"]["speedup_vs_dense_x"] for r in runs]
    g_ys = [r["eval"][r["calibration_domain"]]["ppl_ratio_vs_dense"] for r in runs]
    ax.scatter(g_xs, g_ys, facecolors="none", edgecolors="#64748b", s=48, linewidths=1.5, label="Gated Unexcised (g ∈ {0,1})")

    ax.set_yscale("log")
    ax.axvline(1.0, color="#cbd5e1", linestyle=":", linewidth=1.2)
    ax.set_xlabel(f"Autoregressive Decode Speedup vs Dense ({b1}, use_cache=True)")
    ax.set_ylabel("Held-Out PPL / Dense PPL (Log Scale, Lower = Better)")
    ax.set_title(f"Model Carving Perplexity vs Speedup Pareto — {receipt['model_id']}", fontweight="bold")
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    p2 = out_dir / "carving_pareto.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    written.append(p2)

    return written


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Plot Model Carving survival map and Pareto frontier")
    p.add_argument("--input", default="results/cuda_carving_results.json", help="Input JSON receipt")
    p.add_argument("--out-dir", default="results", help="Output directory for SVG/PNG charts")
    args = p.parse_args(argv)

    receipt = json.loads(Path(args.input).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    svg_surv = out_dir / "layer_survival.svg"
    svg_pareto = out_dir / "carving_pareto.svg"

    svg_surv.write_text(render_layer_survival_svg(receipt) + "\n", encoding="utf-8")
    svg_pareto.write_text(render_carving_pareto_svg(receipt) + "\n", encoding="utf-8")
    pngs = maybe_render_matplotlib_pngs(receipt, out_dir)

    print(f"Wrote `{svg_surv}` and `{svg_pareto}`" + (f" (+ {len(pngs)} PNGs)" if pngs else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
