#!/usr/bin/env python3
"""Generate publication-grade summary plot from `results/cuda_spec_compact.json`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser(description="Plot SpecCompact+ CUDA benchmark results")
    p.add_argument("--input", default="results/cuda_spec_compact.json")
    p.add_argument("--output", default="results/spec_compact_summary.png")
    p.add_argument("--svg-output", default="results/spec_compact_summary.svg")
    args = p.parse_args()

    import matplotlib.pyplot as plt

    data = json.loads(Path(args.input).read_text(encoding="utf-8"))
    m = data["metrics"]
    hw_name = data.get("hardware", {}).get("device_name", "CUDA GPU")

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=160)
    fig.suptitle(
        f"SpecCompact+ Live Benchmark on {hw_name} "
        f"({data['models']['target_model']} + {data['models']['draft_model']})",
        fontsize=12,
        fontweight="bold",
    )

    methods = ["Monolithic\n(7B Seq)", "Slot-Parallel\nSpecCompact", "SpecCompact+\n(+Raw Slices)"]
    lats = [
        m["monolithic_mean_latency_ms"],
        m["slot_spec_mean_latency_ms"],
        m["spec_compact_plus_mean_latency_ms"],
    ]
    bars0 = axes[0].bar(methods, lats, color=["#64748b", "#2563eb", "#1d4ed8"], width=0.58)
    axes[0].set_ylim(0, max(lats) * 1.16)
    axes[0].set_ylabel("Mean Compaction Latency (ms)")
    axes[0].set_title(f"Compaction Latency ({m['spec_compact_plus_speedup_x']:.2f}x Faster)")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    for bar, val in zip(bars0, lats):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            val * 1.02,
            f"{val:.0f} ms",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    rets = [
        m["monolithic_retention_pct"],
        m["slot_spec_retention_pct"],
        m["spec_compact_plus_retention_pct"],
    ]
    bars1 = axes[1].bar(methods, rets, color=["#64748b", "#2563eb", "#059669"], width=0.58)
    axes[1].set_ylim(0, 112)
    axes[1].set_ylabel("Factual Retention Probe Accuracy (%)")
    axes[1].set_title("Hidden Needle & Constraint Retention")
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    for bar, val in zip(bars1, rets):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            val + 2.0,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    ttft_labels = [
        "Full Context\nCold",
        "Monolithic\nCold",
        "SpecCompact+\nCold",
        "SpecCompact+\nPre-Warmed",
    ]
    ttfts = [
        m["full_context_cold_ttft_ms"],
        m["monolithic_cold_ttft_ms"],
        m["spec_plus_cold_ttft_ms"],
        m["spec_plus_prewarmed_ttft_ms"],
    ]
    bars2 = axes[2].bar(
        ttft_labels,
        ttfts,
        color=["#94a3b8", "#64748b", "#3b82f6", "#10b981"],
        width=0.58,
    )
    axes[2].set_ylim(0, max(ttfts) * 1.16)
    axes[2].set_ylabel("Next-Turn TTFT (ms)")
    axes[2].set_title(f"Next-Turn TTFT ({m['ttft_prefetch_speedup_x']:.2f}x Warm Speedup)")
    axes[2].grid(axis="y", linestyle="--", alpha=0.35)
    for bar, val in zip(bars2, ttfts):
        axes[2].text(
            bar.get_x() + bar.get_width() / 2,
            val * 1.02,
            f"{val:.1f} ms",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    plt.tight_layout()
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight")
    if args.svg_output:
        svg_path = Path(args.svg_output)
        svg_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(svg_path, bbox_inches="tight")
    print(f"Saved plot to {out_path} and {args.svg_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
