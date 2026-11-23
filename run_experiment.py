"""Fixed OpenResearch experiment harness for Inkling 2 Mini inference engineering.

Reads config.json, ensures the Colab RTX PRO 6000 server runs that exact config,
and executes four disciplined stages with live ::orx:: telemetry:
  1. setup:         SSH ControlMaster tunnel, server boot/reuse, GPU & hardware probe, Roofline ceilings
  2. gates:         Chat+reasoning check, end-to-end coding-agent tool-calling bug fix, 16K needle retrieval
  3. bench_decode:  c1 decode (median of 6 fixed prompts) + c4 concurrent aggregate decode (server usage tokens)
  4. bench_prefill: Cold prefill at 4K & 16K + multi-turn prefix-cache TTFT + VM-local vs tunnel transport delta
"""

from __future__ import annotations

import json
import os
import random
import statistics
import string
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import orx_run as orx
from inkling_api.ceiling import compute_summary
from inkling_api.coding_agent_gate import run_coding_agent_gate
from inkling_api.colab_bridge import ColabBridge

FIXED_PROMPTS = [
    "Write a Python implementation of an LRU cache with O(1) get and put, including docstrings and unit tests.",
    "Explain step by step how TCP congestion control works, including slow start, congestion avoidance, and fast recovery.",
    "Write a clean Python parser for nested S-expressions with error handling and 5 edge-case tests.",
    "Compare B-trees and LSM-trees for a write-heavy database workload. Include a concise markdown comparison table.",
    "Write a bash script that archives a directory to a timestamped tar.gz, verifies checksums, and keeps the 7 newest backups.",
    "Explain the Roofline model for LLM inference, contrasting compute-bound prefill with memory-bandwidth-bound decode.",
]

FILLER_WORDS = (
    "river stone paper cloud engine garden silver market winter orange signal harbor "
    "violet candle forest mirror thunder copper meadow lantern anchor beacon quartz timber"
).split()

# Exact safetensors byte buckets measured directly from Inkling-2-Mini (@b85c3cfa)
CHECKPOINT_BUCKETS_GB = {
    "prelude_dense": 0.3272,
    "core_dense": 0.7110,
    "coda_dense": 0.3272,
    "prelude_experts": 3.4399,
    "core_experts": 6.8797,
    "coda_experts": 5.3509,
    "embed": 0.9263,
    "lm_head": 0.9263,
    "vision": 0.6365,
    "llm_misc": 0.0010,
    "mtp_draft": 0.6358,
}


def make_document(target_tokens: int, seed: int, salt: str) -> tuple[str, list[str]]:
    """Generate a unique cold document with three exact-match needles."""
    rng = random.Random(seed)
    codes = [
        "NEEDLE-" + "".join(rng.choices(string.ascii_uppercase + string.digits, k=8))
        for _ in range(3)
    ]
    n_words = max(200, int(target_tokens * 0.72))
    chunks = [f"Run salt {salt}. Carefully read the log below and extract the three authorization codes.\n"]
    positions = {int(n_words * 0.15): codes[0], int(n_words * 0.50): codes[1], int(n_words * 0.85): codes[2]}
    for i in range(n_words):
        if i in positions:
            chunks.append(f"\n[AUDIT RECORD #{i}: AUTHORIZATION_CODE={positions[i]}]\n")
        chunks.append(rng.choice(FILLER_WORDS))
    chunks.append(
        "\nList the exact three AUTHORIZATION_CODE values from the text above, one per line, nothing else."
    )
    return " ".join(chunks), codes


def is_looping(text: str) -> bool:
    if len(text) < 240:
        return False
    tail = text[-240:]
    return tail.count(tail[:40]) >= 4


def stream_chat(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    max_tokens: int,
    temperature: float,
    reasoning_effort: str = "none",
    timeout: int = 300,
) -> dict[str, Any]:
    """Stream one OpenAI-compatible chat completion; measure TTFT and server-counted decode tok/s."""
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"reasoning_effort": reasoning_effort},
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    t_first: float | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    usage: dict[str, Any] = {}

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            ev = json.loads(data)
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                r_piece = d.get("reasoning_content") or d.get("reasoning") or ""
                c_piece = d.get("content") or ""
                if r_piece:
                    if t_first is None:
                        t_first = time.perf_counter()
                    reasoning_parts.append(r_piece)
                if c_piece:
                    if t_first is None:
                        t_first = time.perf_counter()
                    content_parts.append(c_piece)

    t_end = time.perf_counter()
    ttft_s = (t_first - t0) if t_first is not None else (t_end - t0)
    decode_s = (t_end - t_first) if t_first is not None else 0.0
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    details = usage.get("prompt_tokens_details") or {}
    cached_tokens = int(details.get("cached_tokens") or 0)
    decode_tok_s = ((completion_tokens - 1) / decode_s) if (completion_tokens > 1 and decode_s > 0) else None
    return {
        "t0": t0,
        "t_end": t_end,
        "ttft_ms": round(ttft_s * 1000.0, 1),
        "wall_s": round(t_end - t0, 3),
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": completion_tokens,
        "decode_tok_s": round(decode_tok_s, 2) if decode_tok_s is not None else None,
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
    }


def main() -> None:
    cfg = json.loads(Path("config.json").read_text(encoding="utf-8"))
    bench_cfg = cfg["benchmark"]
    reps = int(bench_cfg["reps"])
    concurrency = int(bench_cfg["concurrency"])
    prefill_lengths = list(bench_cfg["prefill_lengths"])
    run_salt = os.environ.get("ORX_RUN_ID", f"local_{int(time.time())}")

    print(f"=== Effective Config ({cfg['name']}) ===")
    print(json.dumps(cfg, indent=2), flush=True)

    orx.plan(
        [
            {"phase": "setup", "of": 3, "unit": "steps"},
            {"phase": "gates", "of": 3, "unit": "gates"},
            {"phase": "bench_decode", "of": reps + 1, "unit": "runs"},
            {"phase": "bench_prefill", "of": len(prefill_lengths) + 2, "unit": "probes"},
        ]
    )

    bridge = ColabBridge(
        session=cfg["colab_session"],
        ssh_identity=cfg["ssh_identity"],
        remote_port=int(cfg["remote_port"]),
        local_port=int(cfg["local_tunnel_port"]),
    )

    try:
        _run_with_bridge(cfg, bench_cfg, reps, concurrency, prefill_lengths, run_salt, bridge)
    finally:
        bridge.close_tunnel()


def _run_with_bridge(
    cfg: dict[str, Any],
    bench_cfg: dict[str, Any],
    reps: int,
    concurrency: int,
    prefill_lengths: list[int],
    run_salt: str,
    bridge: ColabBridge,
) -> None:

    results: dict[str, Any] = {
        "config_name": cfg["name"],
        "orx_run_id": os.environ.get("ORX_RUN_ID"),
        "orx_commit": os.environ.get("ORX_COMMIT"),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "flags": [],
    }

    # --- Stage 1: Setup & Hardware Roofline ---
    with orx.progress(total=3, unit="steps", phase="setup") as p:
        base_url = bridge.ensure_tunnel()
        p.step(1)
        srv_info = bridge.ensure_server(cfg)
        p.step(2, startup_s=srv_info["startup_s"] or 0.0)

        hw = bridge.read_hardware_probe()
        gpu_before = bridge.probe_gpu_stats()
        usage_before = bridge.probe_colab_usage()
        kv_bytes = 1 if ("fp8" in " ".join(cfg["server_args"])) else 2
        ceilings = compute_summary(
            bandwidth_gbs=hw["bandwidth_gbs"],
            bf16_tflops=hw["bf16_tflops"]["8192"],
            buckets_gb=CHECKPOINT_BUCKETS_GB,
            vram_gib=hw["vram_gib"],
        )
        results["server"] = srv_info
        results["hardware"] = hw
        results["gpu_before"] = gpu_before
        results["colab_usage_before"] = usage_before
        results["ceilings"] = ceilings

        # Warmup request (not measured)
        stream_chat(
            base_url,
            cfg["served_model_name"],
            [{"role": "user", "content": "Say ready."}],
            max_tokens=16,
            temperature=0.0,
            reasoning_effort="none",
        )
        p.step(3, vram_used_gib=round(gpu_before["mem_used_mib"] / 1024.0, 2))
        print(
            f"[setup] server={srv_info['engine']} reused={srv_info['reused']} "
            f"startup_s={srv_info['startup_s']} vram={gpu_before['mem_used_mib']:.0f}/{gpu_before['mem_total_mib']:.0f} MiB "
            f"bw={hw['bandwidth_gbs']} GB/s c1_ceiling={ceilings['decode_c1_bf16kv']['short_0k']['per_user_tok_s']} tok/s",
            flush=True,
        )

    # --- Stage 2: Functional & Coding-Agent Quality Gates ---
    with orx.progress(total=3, unit="gates", phase="gates") as p:
        # Gate 1: Reasoning separation check
        g1 = stream_chat(
            base_url,
            cfg["served_model_name"],
            [{"role": "user", "content": "What is 37 * 43? Reply concisely with the final integer."}],
            max_tokens=256,
            temperature=0.0,
            reasoning_effort="low",
        )
        g1_pass = int("1591" in g1["content"])
        p.row("gates", gate="chat_reasoning", outcome="correct" if g1_pass else "wrong", detail=f"ttft={g1['ttft_ms']}ms")
        p.step(1)

        # Gate 2: Real coding-agent tool-calling bug fix (visible + hidden tests)
        agent_res = run_coding_agent_gate(
            base_url=base_url,
            model=cfg["served_model_name"],
            reasoning_effort=bench_cfg["agent_reasoning_effort"],
            max_turns=int(bench_cfg["agent_max_turns"]),
        )
        p.row(
            "gates",
            gate="coding_agent_tools",
            outcome="correct" if agent_res["agent_pass"] else "wrong",
            detail=f"turns={agent_res['turns']} first_tool={agent_res['first_tool_call_ms']}ms total={agent_res['agent_total_s']}s",
        )
        p.step(
            2,
            agent_pass=agent_res["agent_pass"],
            first_tool_call_ms=agent_res["first_tool_call_ms"] or 0.0,
            agent_total_s=agent_res["agent_total_s"],
        )

        # Gate 3: Long-context needle retrieval (cold 16K document)
        needle_ctx = int(bench_cfg["needle_context_tokens"])
        needle_prompt, codes = make_document(needle_ctx, seed=42, salt=f"{run_salt}_needle")
        g3 = stream_chat(
            base_url,
            cfg["served_model_name"],
            [{"role": "user", "content": needle_prompt}],
            max_tokens=256,
            temperature=0.0,
            reasoning_effort="none",
        )
        hits = sum(c in g3["content"] for c in codes)
        needle_pass = int(hits == len(codes))
        p.row("gates", gate="needle_16k", outcome="correct" if needle_pass else "wrong", detail=f"{hits}/{len(codes)} over {g3['prompt_tokens']} tok")
        p.step(3, needle_pass=needle_pass)

        results["gates"] = {
            "chat_reasoning": {"pass": g1_pass, "ttft_ms": g1["ttft_ms"], "reasoning_len": len(g1["reasoning"]), "content": g1["content"][:200]},
            "coding_agent": agent_res,
            "needle_16k": {"pass": needle_pass, "hits": hits, "of": len(codes), "prompt_tokens": g3["prompt_tokens"], "ttft_ms": g3["ttft_ms"]},
        }
        print(
            f"[gates] chat={g1_pass} agent={agent_res['agent_pass']} (first_tool={agent_res['first_tool_call_ms']}ms, "
            f"total={agent_res['agent_total_s']}s, turns={agent_res['turns']}, cached_tok={agent_res['total_cached_tokens']}) "
            f"needle={hits}/{len(codes)}",
            flush=True,
        )

    # --- Stage 3: Decode Throughput (c1 median of 6 + c4 aggregate) ---
    with orx.progress(total=reps + 1, unit="runs", phase="bench_decode") as p:
        c1_rates: list[float] = []
        c1_ttfts: list[float] = []
        c1_details: list[dict[str, Any]] = []
        for i in range(reps):
            prompt = FIXED_PROMPTS[i % len(FIXED_PROMPTS)]
            r = stream_chat(
                base_url,
                cfg["served_model_name"],
                [{"role": "user", "content": prompt}],
                max_tokens=int(bench_cfg["max_tokens"]),
                temperature=float(bench_cfg["temperature"]),
                reasoning_effort=bench_cfg["decode_reasoning_effort"],
            )
            if is_looping(r["content"]):
                results["flags"].append(f"LOOP_c1_{i}")
            if r["decode_tok_s"] is not None:
                c1_rates.append(r["decode_tok_s"])
            c1_ttfts.append(r["ttft_ms"])
            c1_details.append(
                {
                    "rep": i + 1,
                    "ttft_ms": r["ttft_ms"],
                    "decode_tok_s": r["decode_tok_s"],
                    "completion_tokens": r["completion_tokens"],
                }
            )
            p.row("decode_reps", rep=f"c1_{i+1}", decode_tok_s=r["decode_tok_s"] or 0.0, ttft_ms=r["ttft_ms"])
            p.step(i + 1, c1_decode_tok_s=round(statistics.median(c1_rates), 2))

        c1_median = round(statistics.median(c1_rates), 2)
        ttft_short_tunnel_ms = round(statistics.median(c1_ttfts), 1)

        # Concurrent cN aggregate decode (wall-clock total output tokens / wall span)
        def _worker(idx: int) -> dict[str, Any]:
            return stream_chat(
                base_url,
                cfg["served_model_name"],
                [{"role": "user", "content": FIXED_PROMPTS[idx % len(FIXED_PROMPTS)]}],
                max_tokens=int(bench_cfg["max_tokens"]),
                temperature=float(bench_cfg["temperature"]),
                reasoning_effort=bench_cfg["decode_reasoning_effort"],
            )

        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            cn_runs = list(ex.map(_worker, range(concurrency)))
        total_out_toks = sum(r["completion_tokens"] for r in cn_runs)
        wall_span = max(r["t_end"] for r in cn_runs) - min(r["t0"] for r in cn_runs)
        cn_agg = round(total_out_toks / wall_span, 2) if wall_span > 0 else 0.0
        cn_per_stream = [r["decode_tok_s"] for r in cn_runs]

        p.step(
            reps + 1,
            c1_decode_tok_s=c1_median,
            c4_agg_tok_s=cn_agg,
            ttft_short_tunnel_ms=ttft_short_tunnel_ms,
        )
        results["decode"] = {
            "c1_median_tok_s": c1_median,
            "c1_all_tok_s": c1_rates,
            "c1_ceiling_tok_s": ceilings["decode_c1_bf16kv"]["short_0k"]["per_user_tok_s"],
            "c1_pct_of_ceiling": round(100.0 * c1_median / ceilings["decode_c1_bf16kv"]["short_0k"]["per_user_tok_s"], 1),
            "c1_details": c1_details,
            "c4_agg_tok_s": cn_agg,
            "c4_per_stream_tok_s": cn_per_stream,
            "ttft_short_tunnel_ms": ttft_short_tunnel_ms,
        }
        print(
            f"[bench_decode] c1_median={c1_median} tok/s ({results['decode']['c1_pct_of_ceiling']}% of ceiling) "
            f"c1_all={c1_rates} | c4_agg={cn_agg} tok/s per_stream={cn_per_stream}",
            flush=True,
        )

    # --- Stage 4: Cold Prefill, Multi-Turn Prefix Cache & Transport Overhead ---
    with orx.progress(total=len(prefill_lengths) + 2, unit="probes", phase="bench_prefill") as p:
        prefill_results: dict[str, Any] = {}
        step_n = 0
        for L in prefill_lengths:
            step_n += 1
            prompt, _ = make_document(L, seed=1000 + L, salt=f"{run_salt}_pf_{L}")
            r = stream_chat(
                base_url,
                cfg["served_model_name"],
                [{"role": "user", "content": prompt}],
                max_tokens=4,
                temperature=0.0,
                reasoning_effort="none",
            )
            pf_tok_s = round(r["prompt_tokens"] / (r["ttft_ms"] / 1000.0), 1) if r["ttft_ms"] > 0 else 0.0
            prefill_results[str(L)] = {
                "prompt_tokens": r["prompt_tokens"],
                "cached_tokens": r["cached_tokens"],
                "ttft_ms": r["ttft_ms"],
                "prefill_tok_s": pf_tok_s,
            }
            p.row("prefill", length_k=f"{L//1024}K", prefill_tok_s=pf_tok_s, ttft_ms=r["ttft_ms"])
            kw = {f"prefill_{L//1024}k_tok_s": pf_tok_s}
            p.step(step_n, **kw)

        # Prefix caching test: 12K shared coding-agent context (Turn 1 cold vs Turn 2 warm)
        step_n += 1
        shared_ctx, _ = make_document(int(bench_cfg["prefix_cache_tokens"]), seed=777, salt=f"{run_salt}_pc")
        pc_cold = stream_chat(
            base_url,
            cfg["served_model_name"],
            [
                {"role": "system", "content": shared_ctx},
                {"role": "user", "content": "Turn 1: acknowledge with one word."},
            ],
            max_tokens=8,
            temperature=0.0,
            reasoning_effort="none",
        )
        pc_warm = stream_chat(
            base_url,
            cfg["served_model_name"],
            [
                {"role": "system", "content": shared_ctx},
                {"role": "user", "content": "Turn 2: now reply with the word confirmed."},
            ],
            max_tokens=8,
            temperature=0.0,
            reasoning_effort="none",
        )
        pc_speedup = round(pc_cold["ttft_ms"] / pc_warm["ttft_ms"], 2) if pc_warm["ttft_ms"] > 0 else 0.0
        p.step(
            step_n,
            prefix_cold_ttft_ms=pc_cold["ttft_ms"],
            prefix_warm_ttft_ms=pc_warm["ttft_ms"],
            prefix_cache_speedup=pc_speedup,
        )

        # Transport overhead isolation: VM-local TTFT vs MacBook-tunneled TTFT
        step_n += 1
        vm_ttft_ms = bridge.measure_vm_local_ttft_ms(cfg["served_model_name"], reps=3)
        tunnel_samples = [
            stream_chat(
                base_url,
                cfg["served_model_name"],
                [{"role": "user", "content": "Reply with one word: ok"}],
                max_tokens=8,
                temperature=0.0,
                reasoning_effort="none",
            )["ttft_ms"]
            for _ in range(3)
        ]
        tunnel_ttft_ms = round(statistics.median(tunnel_samples), 1)
        transport_overhead_ms = round(max(0.0, tunnel_ttft_ms - vm_ttft_ms), 1)

        gpu_after = bridge.probe_gpu_stats()
        usage_after = bridge.probe_colab_usage()
        p.step(
            step_n,
            vm_local_ttft_ms=vm_ttft_ms,
            tunnel_overhead_ms=transport_overhead_ms,
            vram_used_gib=round(gpu_after["mem_used_mib"] / 1024.0, 2),
        )

        results["prefill"] = prefill_results
        results["prefix_cache"] = {
            "cold_prompt_tokens": pc_cold["prompt_tokens"],
            "cold_cached_tokens": pc_cold["cached_tokens"],
            "cold_ttft_ms": pc_cold["ttft_ms"],
            "warm_prompt_tokens": pc_warm["prompt_tokens"],
            "warm_cached_tokens": pc_warm["cached_tokens"],
            "warm_ttft_ms": pc_warm["ttft_ms"],
            "speedup_x": pc_speedup,
        }
        results["transport"] = {
            "vm_local_ttft_ms": vm_ttft_ms,
            "tunnel_ttft_ms": tunnel_ttft_ms,
            "overhead_ms": transport_overhead_ms,
        }
        results["gpu_after"] = gpu_after
        results["colab_usage_after"] = usage_after

    Path("runs").mkdir(exist_ok=True)
    out_path = Path("runs/last_run.json")
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n=== COMPACT EXPERIMENT SUMMARY ===")
    print(json.dumps(
        {
            "name": cfg["name"],
            "agent_pass": results["gates"]["coding_agent"]["agent_pass"],
            "first_tool_call_ms": results["gates"]["coding_agent"]["first_tool_call_ms"],
            "agent_total_s": results["gates"]["coding_agent"]["agent_total_s"],
            "needle_16k_pass": results["gates"]["needle_16k"]["pass"],
            "c1_decode_tok_s": results["decode"]["c1_median_tok_s"],
            "c1_pct_of_ceiling": results["decode"]["c1_pct_of_ceiling"],
            "c4_agg_tok_s": results["decode"]["c4_agg_tok_s"],
            "prefill_4k_tok_s": results["prefill"].get("4096", {}).get("prefill_tok_s"),
            "prefill_16k_tok_s": results["prefill"].get("16384", {}).get("prefill_tok_s"),
            "prefix_cold_ttft_ms": results["prefix_cache"]["cold_ttft_ms"],
            "prefix_warm_ttft_ms": results["prefix_cache"]["warm_ttft_ms"],
            "prefix_warm_cached_tokens": results["prefix_cache"]["warm_cached_tokens"],
            "prefix_speedup_x": results["prefix_cache"]["speedup_x"],
            "vm_local_ttft_ms": results["transport"]["vm_local_ttft_ms"],
            "tunnel_overhead_ms": results["transport"]["overhead_ms"],
            "vram_used_gib": round(results["gpu_after"]["mem_used_mib"] / 1024.0, 2),
            "colab_balance_units": results["colab_usage_after"].get("balance_units"),
            "colab_rate_units_hr": results["colab_usage_after"].get("rate_units_per_hr"),
            "flags": results["flags"],
        },
        indent=2,
    ), flush=True)


if __name__ == "__main__":
    main()
