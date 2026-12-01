"""Deterministic workloads, Prometheus parsers, SLO goodput, and $/1M token economics
for controlled apples-to-apples vLLM V1 vs SGLang serving benchmarks.
"""

from __future__ import annotations

import math
import random
import re
from dataclasses import asdict, dataclass
from typing import Any


# Reference cloud on-demand GPU hourly rates (USD/hr) for serving economics calculations.
GPU_HOURLY_USD: dict[str, float] = {
    "H100": 3.49,
    "A100-80GB": 2.49,
    "A100-40GB": 1.89,
    "L4": 0.80,
    "T4": 0.45,
}


def detect_hourly_usd(gpu_name: str, total_mem_gb: float) -> tuple[str, float]:
    u = gpu_name.upper()
    if "H100" in u:
        return "H100", GPU_HOURLY_USD["H100"]
    if "A100" in u:
        if total_mem_gb > 60.0 or "80GB" in u:
            return "A100-80GB", GPU_HOURLY_USD["A100-80GB"]
        return "A100-40GB", GPU_HOURLY_USD["A100-40GB"]
    if "L4" in u:
        return "L4", GPU_HOURLY_USD["L4"]
    return "T4", GPU_HOURLY_USD["T4"]


def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * (p / 100.0)
    lo = int(math.floor(idx))
    hi = min(lo + 1, len(s) - 1)
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


# Rich synthetic technical vocabulary for repeatable token-length prompts without external corpora.
_VOCAB = [
    "kernel", "scheduler", "radix", "kvcache", "paged", "block", "prefill", "decode",
    "attention", "softmax", "tensor", "warp", "memory", "bandwidth", "latency", "throughput",
    "goodput", "batch", "token", "stream", "queue", "preempt", "evict", "prefix",
    "router", "expert", "matrix", "vector", "stride", "offset", "buffer", "cache",
    "quantize", "scale", "norm", "residual", "gradient", "policy", "verify", "compile",
    "triton", "cuda", "hopper", "ampere", "blackwell", "roofline", "occupancy", "register",
    "shared", "global", "atomic", "barrier", "pipeline", "stage", "overlap", "dispatch",
    "shard", "reduce", "scatter", "gather", "ring", "tree", "graph", "capture",
]


def _make_filler_words(rng: random.Random, approx_tokens: int, tag: str) -> str:
    """Generate deterministic unique prose of approximately `approx_tokens` tokens."""
    # Empirically ~1.25 tokens per space-separated technical word+index pair -> target word count
    n_words = max(16, int(approx_tokens / 1.35))
    chunks = [f"[{tag}]"]
    for i in range(n_words):
        w = _VOCAB[rng.randrange(len(_VOCAB))]
        if i % 19 == 0:
            chunks.append(f"{w}_{rng.randrange(10000, 99999)}.")
        else:
            chunks.append(w)
    return " ".join(chunks)


@dataclass(frozen=True)
class PromptSpec:
    req_id: str
    wave: int
    root_id: int
    branch_id: int
    prompt: str
    max_tokens: int


def build_agentic_prefix_tree(
    *,
    seed: int,
    num_roots: int = 4,
    branches_per_root: int = 3,
    leaves_per_branch: int = 2,
    root_tokens: int = 1800,
    branch_tokens: int = 900,
    leaf_tokens: int = 180,
    max_tokens: int = 96,
) -> list[PromptSpec]:
    """Build a 3-wave hierarchical coding-agent prefix tree.

    Wave 0 (cold roots): 1 leaf per root to populate root prefix cache.
    Wave 1 (shared-root branches): new branches sharing each root's 1.8K prefix.
    Wave 2 (deep-branch leaves): second leaves sharing the full 2.7K root+branch prefix.
    """
    rng = random.Random(seed)
    roots = [
        f"System specification for repository {r} (seed {seed}): "
        + _make_filler_words(rng, root_tokens, f"ROOT_{seed}_{r}")
        for r in range(num_roots)
    ]
    branches: dict[tuple[int, int], str] = {}
    for r in range(num_roots):
        for b in range(branches_per_root):
            branches[(r, b)] = (
                roots[r]
                + f"\nModule context {r}.{b}: "
                + _make_filler_words(rng, branch_tokens, f"BR_{seed}_{r}_{b}")
            )

    specs: list[PromptSpec] = []
    # Wave 0: cold root warmup (branch 0, leaf 0 for each root)
    for r in range(num_roots):
        q = _make_filler_words(rng, leaf_tokens, f"LF_{seed}_{r}_0_0")
        prompt = (
            branches[(r, 0)]
            + f"\nTask query {r}.0.0: Summarize the memory bottlenecks described above in 4 concise bullet points.\n{q}"
        )
        specs.append(PromptSpec(f"tree_w0_r{r}_b0_l0", 0, r, 0, prompt, max_tokens))

    # Wave 1: remaining branches (b >= 1, leaf 0) hitting the root prefix (1.8K shared)
    for r in range(num_roots):
        for b in range(1, branches_per_root):
            q = _make_filler_words(rng, leaf_tokens, f"LF_{seed}_{r}_{b}_0")
            prompt = (
                branches[(r, b)]
                + f"\nTask query {r}.{b}.0: List the three highest-priority kernel optimizations from this context.\n{q}"
            )
            specs.append(PromptSpec(f"tree_w1_r{r}_b{b}_l0", 1, r, b, prompt, max_tokens))

    # Wave 2: second leaves (all roots, all branches, l >= 1) hitting the full 2.7K root+branch prefix
    for r in range(num_roots):
        for b in range(branches_per_root):
            for l in range(1, leaves_per_branch):
                q = _make_filler_words(rng, leaf_tokens, f"LF_{seed}_{r}_{b}_{l}")
                prompt = (
                    branches[(r, b)]
                    + f"\nTask query {r}.{b}.{l}: Identify two failure modes and mitigation steps for this subsystem.\n{q}"
                )
                specs.append(PromptSpec(f"tree_w2_r{r}_b{b}_l{l}", 2, r, b, prompt, max_tokens))

    return specs


def build_disjoint_prompts(
    *,
    seed: int,
    count: int,
    approx_prompt_tokens: int,
    max_tokens: int,
    tag_prefix: str,
) -> list[PromptSpec]:
    """Strictly disjoint prompts (unique nonce at token 0 so prefix hit rate == 0%)."""
    rng = random.Random(seed)
    specs: list[PromptSpec] = []
    for i in range(count):
        nonce = f"UNIQUE_REQ_{tag_prefix}_{seed}_{i}_{rng.randrange(10**8, 10**9 - 1)}"
        body = _make_filler_words(rng, approx_prompt_tokens, nonce)
        prompt = (
            f"Request ID {nonce}. Analyze the following systems trace and write a concise 5-point technical summary:\n"
            f"{body}\nAnswer:"
        )
        specs.append(PromptSpec(f"{tag_prefix}_{i:03d}", 0, i, 0, prompt, max_tokens))
    return specs


CANARY_PROMPTS: tuple[dict[str, Any], ...] = (
    {
        "id": "canary_math",
        "prompt": "Compute (17 * 23) + (41 * 19) step by step and give the final integer.",
        "max_tokens": 64,
    },
    {
        "id": "canary_code",
        "prompt": "Write a 5-line Python function `is_power_of_two(n: int) -> bool` using bitwise operators.",
        "max_tokens": 64,
    },
    {
        "id": "canary_sys",
        "prompt": "In two sentences, explain why KV cache memory grows linearly with sequence length and batch size.",
        "max_tokens": 64,
    },
    {
        "id": "canary_list",
        "prompt": "Name the first five prime numbers separated by commas, nothing else.",
        "max_tokens": 32,
    },
)


# ---------------------------------------------------------------------------
# Request telemetry, SLO Goodput, and $/1M Token Economics
# ---------------------------------------------------------------------------

@dataclass
class RequestTelemetry:
    req_id: str
    wave: int
    ok: bool
    error: str | None
    prompt_tokens: int
    output_tokens: int
    ttft_s: float
    total_s: float
    tpot_ms: float
    itl_p95_ms: float


def summarize_requests(
    records: list[RequestTelemetry],
    *,
    wall_s: float,
    hourly_usd: float,
    slo_ttft_s: float = 3.0,
    slo_tpot_ms: float = 60.0,
    strict_slo_ttft_s: float = 2.0,
    strict_slo_tpot_ms: float = 40.0,
) -> dict[str, Any]:
    ok_recs = [r for r in records if r.ok and r.output_tokens > 0]
    n_total = len(records)
    n_ok = len(ok_recs)
    ttfts = [r.ttft_s for r in ok_recs]
    tpots = [r.tpot_ms for r in ok_recs]
    itls = [r.itl_p95_ms for r in ok_recs]
    e2es = [r.total_s for r in ok_recs]

    total_prompt_tok = sum(r.prompt_tokens for r in ok_recs)
    total_output_tok = sum(r.output_tokens for r in ok_recs)
    safe_wall = max(wall_s, 1e-6)

    out_tok_s = total_output_tok / safe_wall
    total_tok_s = (total_prompt_tok + total_output_tok) / safe_wall

    slo_pass = [r for r in ok_recs if r.ttft_s <= slo_ttft_s and r.tpot_ms <= slo_tpot_ms]
    strict_pass = [r for r in ok_recs if r.ttft_s <= strict_slo_ttft_s and r.tpot_ms <= strict_slo_tpot_ms]

    goodput_out_tok_s = sum(r.output_tokens for r in slo_pass) / safe_wall
    strict_goodput_out_tok_s = sum(r.output_tokens for r in strict_pass) / safe_wall

    usd_per_s = hourly_usd / 3600.0
    usd_per_1m_out = (usd_per_s / out_tok_s) * 1e6 if out_tok_s > 0 else None
    usd_per_1m_total = (usd_per_s / total_tok_s) * 1e6 if total_tok_s > 0 else None
    usd_per_1m_goodput_out = (usd_per_s / goodput_out_tok_s) * 1e6 if goodput_out_tok_s > 0 else None

    return {
        "n_total": n_total,
        "n_ok": n_ok,
        "completion_rate": round(n_ok / max(1, n_total), 4),
        "wall_s": round(wall_s, 3),
        "total_prompt_tokens": total_prompt_tok,
        "total_output_tokens": total_output_tok,
        "output_tok_per_s": round(out_tok_s, 2),
        "total_tok_per_s": round(total_tok_s, 2),
        "ttft_p50_s": round(percentile(ttfts, 50), 4),
        "ttft_p95_s": round(percentile(ttfts, 95), 4),
        "tpot_p50_ms": round(percentile(tpots, 50), 2),
        "tpot_p95_ms": round(percentile(tpots, 95), 2),
        "itl_p95_ms": round(percentile(itls, 95), 2),
        "e2e_p50_s": round(percentile(e2es, 50), 3),
        "e2e_p95_s": round(percentile(e2es, 95), 3),
        "slo_thresholds": {"ttft_s": slo_ttft_s, "tpot_ms": slo_tpot_ms},
        "slo_pass_rate": round(len(slo_pass) / max(1, n_total), 4),
        "slo_goodput_out_tok_s": round(goodput_out_tok_s, 2),
        "strict_slo_thresholds": {"ttft_s": strict_slo_ttft_s, "tpot_ms": strict_slo_tpot_ms},
        "strict_slo_pass_rate": round(len(strict_pass) / max(1, n_total), 4),
        "strict_slo_goodput_out_tok_s": round(strict_goodput_out_tok_s, 2),
        "hourly_usd": hourly_usd,
        "usd_per_1m_output_tokens": round(usd_per_1m_out, 4) if usd_per_1m_out is not None else None,
        "usd_per_1m_total_tokens": round(usd_per_1m_total, 4) if usd_per_1m_total is not None else None,
        "usd_per_1m_slo_goodput_output": round(usd_per_1m_goodput_out, 4) if usd_per_1m_goodput_out is not None else None,
    }


# ---------------------------------------------------------------------------
# Unified Prometheus /metrics Parser for BOTH vLLM V1 and SGLang
# ---------------------------------------------------------------------------

def parse_prometheus_metrics(text: str) -> dict[str, float]:
    """Parse key KV occupancy, queue, preemption, and prefix-cache metrics from vLLM or SGLang."""
    out: dict[str, float] = {}
    if not text:
        return out
    patterns: dict[str, tuple[str, ...]] = {
        "kv_usage_frac": (
            r"^vllm:kv_cache_usage_perc(?:\{[^}]*\})?\s+([0-9eE.+_-]+)",
            r"^sglang:token_usage(?:\{[^}]*\})?\s+([0-9eE.+_-]+)",
        ),
        "num_running": (
            r"^vllm:num_requests_running(?:\{[^}]*\})?\s+([0-9eE.+_-]+)",
            r"^sglang:num_running_reqs(?:\{[^}]*\})?\s+([0-9eE.+_-]+)",
        ),
        "num_waiting": (
            r"^vllm:num_requests_waiting(?:\{[^}]*\})?\s+([0-9eE.+_-]+)",
            r"^sglang:num_queue_reqs(?:\{[^}]*\})?\s+([0-9eE.+_-]+)",
        ),
        "preemptions_total": (
            r"^vllm:num_preemptions_total(?:\{[^}]*\})?\s+([0-9eE.+_-]+)",
            r"^sglang:num_retracted_reqs_total(?:\{[^}]*\})?\s+([0-9eE.+_-]+)",
        ),
        "prefix_cache_hits": (
            r"^vllm:prefix_cache_hits_total(?:\{[^}]*\})?\s+([0-9eE.+_-]+)",
            r"^sglang:cached_tokens_total(?:\{[^}]*\})?\s+([0-9eE.+_-]+)",
        ),
        "prefix_cache_queries": (
            r"^vllm:prefix_cache_queries_total(?:\{[^}]*\})?\s+([0-9eE.+_-]+)",
            r"^sglang:prompt_tokens_total(?:\{[^}]*\})?\s+([0-9eE.+_-]+)",
        ),
        "cache_hit_rate_gauge": (
            r"^sglang:cache_hit_rate(?:\{[^}]*\})?\s+([0-9eE.+_-]+)",
        ),
    }
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        for key, pats in patterns.items():
            if key in out:
                continue
            for pat in pats:
                m = re.match(pat, line)
                if m:
                    try:
                        out[key] = float(m.group(1))
                    except ValueError:
                        pass
                    break
    return out


def records_to_dicts(records: list[RequestTelemetry]) -> list[dict[str, Any]]:
    return [asdict(r) for r in records]
