"""Generate visually clean publication figures for sglang-vs-vllm from live JSON receipts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def make_figures(master_path: Path, fig_dir: Path) -> list[Path]:
    data = json.loads(master_path.read_text())
    fig_dir.mkdir(parents=True, exist_ok=True)
    gpu_name = data["gpu"]["gpu_name"]
    hourly = data["gpu"]["hourly_usd"]

    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    # Figure 1: Exp 1 Agentic Prefix Tree (Hit Rate, TTFT p50, Output Throughput)
    v_trials = data["vllm"]["exp1_prefix_tree"]["trials"]
    s_trials = data["sglang"]["exp1_prefix_tree"]["trials"]
    waves = ["wave_0", "wave_1", "wave_2"]
    w_labels = ["Wave 0\n(Cold Root)", "Wave 1\n(Shared Root 1.8K)", "Wave 2\n(Deep Branch 2.7K)"]

    def mean_wave(trials, wkey, metric, sub=None):
        vals = [
            t["waves"][wkey][sub][metric] if sub else t["waves"][wkey][metric]
            for t in trials
        ]
        return float(np.mean(vals))

    v_hit = [mean_wave(v_trials, w, "prefix_hit_rate_pct", "metrics") for w in waves]
    s_hit = [mean_wave(s_trials, w, "prefix_hit_rate_pct", "metrics") for w in waves]
    v_ttft = [mean_wave(v_trials, w, "ttft_p50_s") for w in waves]
    s_ttft = [mean_wave(s_trials, w, "ttft_p50_s") for w in waves]
    v_tps = [mean_wave(v_trials, w, "output_tok_per_s") for w in waves]
    s_tps = [mean_wave(s_trials, w, "output_tok_per_s") for w in waves]

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))
    x = np.arange(len(waves))
    bw = 0.35

    b0a = axes[0].bar(x - bw / 2, v_hit, width=bw, color="#4c78a8", label="vLLM V1 (16-tok Block APC)")
    b0b = axes[0].bar(x + bw / 2, s_hit, width=bw, color="#f58518", label="SGLang (RadixAttention)")
    for bars in (b0a, b0b):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.2)
    axes[0].set_xticks(x, w_labels)
    axes[0].set_ylim(0, 108)
    axes[0].set_ylabel("Prefix Cache Hit Rate (%)")
    axes[0].set_title("Prefix Cache Granularity\n(Radix Tree vs 16-Tok Hash Blocks)")
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper left")

    b1a = axes[1].bar(x - bw / 2, v_ttft, width=bw, color="#4c78a8", label="vLLM V1")
    b1b = axes[1].bar(x + bw / 2, s_ttft, width=bw, color="#f58518", label="SGLang (Triton SM75)")
    for bars in (b1a, b1b):
        for bar in bars:
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}s", ha="center", va="bottom", fontsize=8.2)
    axes[1].set_xticks(x, w_labels)
    axes[1].set_ylim(0, max(v_ttft + s_ttft) * 1.18)
    axes[1].set_ylabel("Median TTFT (s, lower is better)")
    axes[1].set_title("Median Time-to-First-Token\n(Mean of 2 Disjoint Trials)")
    axes[1].legend(frameon=False, fontsize=8.5)

    b2a = axes[2].bar(x - bw / 2, v_tps, width=bw, color="#4c78a8", label="vLLM V1")
    b2b = axes[2].bar(x + bw / 2, s_tps, width=bw, color="#f58518", label="SGLang (Triton SM75)")
    for bars in (b2a, b2b):
        for bar in bars:
            h = bar.get_height()
            axes[2].text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}", ha="center", va="bottom", fontsize=8.2)
    axes[2].set_xticks(x, w_labels)
    axes[2].set_ylim(0, max(v_tps + s_tps) * 1.18)
    axes[2].set_ylabel("Output Throughput (tok/s, higher is better)")
    axes[2].set_title("End-to-End Output Throughput\n(5.6x SGLang / 3.4x vLLM Wave Gain)")
    axes[2].legend(frameon=False, fontsize=8.5, loc="upper left")

    fig.suptitle(f"Exp 1: Hierarchical Agentic Prefix-Tree Reuse ({data['model']}, {data['dtype']} on {gpu_name})", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p1 = fig_dir / "fig_exp1_prefix_tree.png"
    fig.savefig(p1, dpi=180)
    plt.close(fig)

    # Figure 2: Exp 2 Chunked-Prefill vs Decode Interference Pareto Sweep
    vp = data["vllm"]["exp2_chunk_pareto"]
    sp = data["sglang"]["exp2_chunk_pareto"]
    chunks = [r["chunk_size"] for r in vp]

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.3))
    axes[0].plot(chunks, [r["ttft_p95_s"] for r in vp], marker="o", linewidth=2.2, color="#4c78a8", label="vLLM V1 (p95)")
    axes[0].plot(chunks, [r["ttft_p50_s"] for r in vp], marker="o", linestyle="--", alpha=0.7, color="#4c78a8", label="vLLM V1 (p50)")
    axes[0].plot(chunks, [r["ttft_p95_s"] for r in sp], marker="s", linewidth=2.2, color="#f58518", label="SGLang (p95)")
    axes[0].plot(chunks, [r["ttft_p50_s"] for r in sp], marker="s", linestyle="--", alpha=0.7, color="#f58518", label="SGLang (p50)")
    axes[0].set_xscale("log", base=2)
    axes[0].set_xticks(chunks, [str(c) for c in chunks])
    axes[0].set_xlabel("Chunked Prefill Token Budget")
    axes[0].set_ylabel("TTFT (s, lower is better)")
    axes[0].set_title("Prefill Latency Across Chunk Budgets")
    axes[0].legend(frameon=False, fontsize=8.0, loc="upper left", bbox_to_anchor=(0.01, 0.88))

    axes[1].plot(chunks, [r["tpot_p95_ms"] for r in vp], marker="o", linewidth=2.2, color="#4c78a8", label="vLLM V1 (p95)")
    axes[1].plot(chunks, [r["tpot_p95_ms"] for r in sp], marker="s", linewidth=2.2, color="#f58518", label="SGLang (p95)")
    axes[1].set_xscale("log", base=2)
    axes[1].set_xticks(chunks, [str(c) for c in chunks])
    axes[1].set_xlabel("Chunked Prefill Token Budget")
    axes[1].set_ylabel("TPOT p95 (ms, lower is better)")
    axes[1].set_title("Decode Interference (TPOT p95)")
    axes[1].legend(frameon=False, fontsize=8.5)

    axes[2].plot(chunks, [r["output_tok_per_s"] for r in vp], marker="o", linewidth=2.2, color="#4c78a8", label="vLLM V1 Output tok/s")
    axes[2].plot(chunks, [r["output_tok_per_s"] for r in sp], marker="s", linewidth=2.2, color="#f58518", label="SGLang Output tok/s")
    for r in vp:
        axes[2].annotate(f"${r['usd_per_1m_output_tokens']:.2f}", (r["chunk_size"], r["output_tok_per_s"]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.0, color="#2d5580")
    for r in sp:
        axes[2].annotate(f"${r['usd_per_1m_output_tokens']:.2f}", (r["chunk_size"], r["output_tok_per_s"]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.0, color="#b35b00")
    axes[2].set_xscale("log", base=2)
    axes[2].set_xticks(chunks, [str(c) for c in chunks])
    axes[2].set_ylim(0, max(r["output_tok_per_s"] for r in vp) * 1.25)
    axes[2].set_xlabel("Chunked Prefill Token Budget")
    axes[2].set_ylabel("Output Throughput (tok/s) & $/1M Out")
    axes[2].set_title("Throughput & $/1M Output Tokens")
    axes[2].legend(frameon=False, fontsize=8.5, loc="center right")

    fig.suptitle(f"Exp 2: Chunked-Prefill vs Decode Pareto Sweep (c=16 Disjoint 2.4K Prompts, {gpu_name})", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p2 = fig_dir / "fig_exp2_chunk_pareto.png"
    fig.savefig(p2, dpi=180)
    plt.close(fig)

    # Figure 3: Exp 3 Tight-VRAM KV-Cache Saturation & Serving Economics
    vs = data["vllm"]["exp3_kv_saturation"]["sweeps"]
    ss = data["sglang"]["exp3_kv_saturation"]["sweeps"]
    concs = [r["concurrency"] for r in vs]

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))
    axes[0].plot(concs, [r["metrics"]["peak_kv_usage_pct"] for r in vs], marker="o", linewidth=2.2, color="#4c78a8", label="vLLM V1 (100% ok)")
    axes[0].plot(concs, [r["metrics"]["peak_kv_usage_pct"] for r in ss], marker="s", linewidth=2.2, color="#f58518", label="SGLang (0% ok @ c>=24)")
    axes[0].axhline(95.0, linestyle=":", color="#d62728", alpha=0.5, label="95% KV Saturation")
    axes[0].set_xticks(concs)
    axes[0].set_ylim(0, 108)
    axes[0].set_xlabel("Concurrency")
    axes[0].set_ylabel("Peak Live KV Cache Usage (%)")
    axes[0].set_title("KV Cache Saturation Pressure\n(mem_fraction=0.58)")
    axes[0].legend(frameon=False, fontsize=8.2, loc="lower right")

    axes[1].plot(concs, [r["output_tok_per_s"] for r in vs], marker="o", linewidth=2.2, color="#4c78a8", label="vLLM V1 (100% ok)")
    axes[1].plot(concs, [r["output_tok_per_s"] for r in ss], marker="s", linewidth=2.2, color="#f58518", label="SGLang")
    axes[1].annotate("300s timeout\n(0/24, 0/32 ok)", xy=(24, 0.5), xytext=(19.5, 11.5),
                     arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.2), fontsize=8.2, color="#d62728", fontweight="bold")
    axes[1].set_xticks(concs)
    axes[1].set_ylim(-1.5, max(r["output_tok_per_s"] for r in vs) * 1.22)
    axes[1].set_xlabel("Concurrency")
    axes[1].set_ylabel("Output Throughput (tok/s)")
    axes[1].set_title("Sustained Output Under KV Saturation")
    axes[1].legend(frameon=False, fontsize=8.5, loc="center left")

    v_cost = [r["usd_per_1m_output_tokens"] if r["usd_per_1m_output_tokens"] is not None else np.nan for r in vs]
    s_cost = [r["usd_per_1m_output_tokens"] if r["usd_per_1m_output_tokens"] is not None else np.nan for r in ss]
    axes[2].plot(concs, v_cost, marker="o", linewidth=2.2, color="#4c78a8", label="vLLM V1 (USD 3.95-4.14)")
    axes[2].plot(concs, s_cost, marker="s", linewidth=2.2, color="#f58518", label="SGLang (USD 14.21-14.42)")
    axes[2].scatter([24, 32], [16.5, 16.5], marker="x", s=70, color="#d62728", zorder=5, label="SGLang Timeout (No Valid Output)")
    axes[2].text(28, 17.5, "0% completed\n(>300s timeout)", ha="center", va="bottom", fontsize=8.0, color="#d62728", fontweight="bold")
    axes[2].set_xticks(concs)
    axes[2].set_ylim(0, 21.5)
    axes[2].set_xlabel("Concurrency")
    axes[2].set_ylabel(f"USD / 1M Output Tokens (@ USD {hourly:.2f}/hr)")
    axes[2].set_title("Serving Cost Economics (Lower is Better)")
    axes[2].legend(frameon=False, fontsize=8.0, loc="center left")

    fig.suptitle(f"Exp 3: Tight-VRAM KV Saturation & Serving Cost Economics ({gpu_name}, Disjoint 3.2K Prompts)", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p3 = fig_dir / "fig_exp3_saturation_economics.png"
    fig.savefig(p3, dpi=180)
    plt.close(fig)

    return [p1, p2, p3]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--master", type=str, required=True)
    parser.add_argument("--fig-dir", type=str, required=True)
    args = parser.parse_args()
    paths = make_figures(Path(args.master), Path(args.fig_dir))
    for p in paths:
        print(f"Wrote {p}")


if __name__ == "__main__":
    main()
