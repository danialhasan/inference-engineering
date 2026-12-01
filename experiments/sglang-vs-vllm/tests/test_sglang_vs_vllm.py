"""Unit tests for sglang-vs-vllm workloads, Prometheus parsers, SLO goodput, and $/1M economics."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import workloads as W  # noqa: E402


def test_agentic_prefix_tree_structure_and_disjoint_trials() -> None:
    t0 = W.build_agentic_prefix_tree(seed=101, num_roots=4, branches_per_root=3, leaves_per_branch=2)
    t1 = W.build_agentic_prefix_tree(seed=202, num_roots=4, branches_per_root=3, leaves_per_branch=2)
    assert len(t0) == 24
    assert len([s for s in t0 if s.wave == 0]) == 4
    assert len([s for s in t0 if s.wave == 1]) == 8
    assert len([s for s in t0 if s.wave == 2]) == 12

    # Same root shares long prefix; different trials share zero prefix
    r0_w0 = next(s for s in t0 if s.root_id == 0 and s.wave == 0)
    r0_w1 = next(s for s in t0 if s.root_id == 0 and s.wave == 1)
    r0_w2_b0 = next(s for s in t0 if s.root_id == 0 and s.branch_id == 0 and s.wave == 2)
    assert r0_w0.prompt[:500] == r0_w1.prompt[:500]
    assert r0_w0.prompt[:1200] == r0_w2_b0.prompt[:1200]
    assert t0[0].prompt[:80] != t1[0].prompt[:80]


def test_disjoint_prompts_have_zero_shared_prefix() -> None:
    specs = W.build_disjoint_prompts(seed=777, count=10, approx_prompt_tokens=200, max_tokens=32, tag_prefix="sat")
    prefixes = {s.prompt[:48] for s in specs}
    assert len(prefixes) == 10


def test_prometheus_parser_vllm_and_sglang() -> None:
    vllm_sample = """
# HELP vllm:kv_cache_usage_perc KV cache usage
vllm:kv_cache_usage_perc{engine="0"} 0.742
vllm:num_requests_running{engine="0"} 16.0
vllm:num_requests_waiting{engine="0"} 4.0
vllm:num_preemptions_total{engine="0"} 2.0
vllm:prefix_cache_hits_total{engine="0"} 48000.0
vllm:prefix_cache_queries_total{engine="0"} 64000.0
"""
    pv = W.parse_prometheus_metrics(vllm_sample)
    assert abs(pv["kv_usage_frac"] - 0.742) < 1e-6
    assert pv["num_running"] == 16.0
    assert pv["num_waiting"] == 4.0
    assert pv["preemptions_total"] == 2.0
    assert pv["prefix_cache_hits"] == 48000.0
    assert pv["prefix_cache_queries"] == 64000.0

    sglang_sample = """
sglang:token_usage{model_name="qwen"} 0.615
sglang:num_running_reqs{model_name="qwen"} 12
sglang:num_queue_reqs{model_name="qwen"} 3
sglang:num_retracted_reqs_total{model_name="qwen"} 1
sglang:cached_tokens_total{model_name="qwen"} 52000
sglang:prompt_tokens_total{model_name="qwen"} 64000
sglang:cache_hit_rate{model_name="qwen"} 0.8125
"""
    ps = W.parse_prometheus_metrics(sglang_sample)
    assert abs(ps["kv_usage_frac"] - 0.615) < 1e-6
    assert ps["num_running"] == 12.0
    assert ps["num_waiting"] == 3.0
    assert ps["preemptions_total"] == 1.0
    assert abs(ps["cache_hit_rate_gauge"] - 0.8125) < 1e-6


def test_slo_goodput_and_economics_math() -> None:
    recs = [
        W.RequestTelemetry("r0", 0, True, None, 2000, 100, 1.0, 4.0, 30.0, 35.0),
        W.RequestTelemetry("r1", 0, True, None, 2000, 100, 4.5, 9.0, 45.0, 50.0),  # fails TTFT <= 3s SLO
    ]
    s = W.summarize_requests(recs, wall_s=10.0, hourly_usd=1.80)
    assert s["n_ok"] == 2
    assert s["output_tok_per_s"] == 20.0
    assert s["slo_pass_rate"] == 0.5
    assert s["slo_goodput_out_tok_s"] == 10.0
    # $1.80/hr = $0.0005/s; at 20 out tok/s -> $25.00 per 1M output tokens
    assert abs(s["usd_per_1m_output_tokens"] - 25.0) < 1e-3
    assert abs(s["usd_per_1m_slo_goodput_output"] - 50.0) < 1e-3
