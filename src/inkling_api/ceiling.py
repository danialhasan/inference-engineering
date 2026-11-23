"""Roofline theoretical ceiling calculator for Inkling 2 Mini (looped MoE).

Computes practical single-user (c1) and concurrent (cN) decode ceilings,
compute-bound prefill ceilings, and KV-cache capacity from measured GPU
bandwidth/FLOPS and exact safetensors byte sizes.
"""

from __future__ import annotations

import json
import sys
from typing import Any


# Inkling-2-Mini architecture constants (from thinkingmachines/Inkling-2-Mini config.json)
N_ROUTED_EXPERTS = 128
TOP_K = 8
CORE_LOOP_PASSES = 3
GLOBAL_KV_PASSES = 8       # prelude L5 (1) + core L11,L17 (2*3=6) + coda L23 (1)
LOCAL_KV_PASSES = 40       # 20 local layers with core looped 3x -> 5 + 30 + 5
SLIDING_WINDOW = 1024
N_KV_HEADS = 8
N_Q_HEADS = 24
HEAD_DIM = 128
EFFECTIVE_ACTIVE_PARAMS_B = 5.4  # 3.4B unique + 2 extra passes through 1.0B active core


def kv_bytes_per_global_token(kv_dtype_bytes: int = 2) -> int:
    """Bytes per token beyond sliding window across the 8 global attention passes."""
    return GLOBAL_KV_PASSES * 2 * N_KV_HEADS * HEAD_DIM * kv_dtype_bytes


def local_window_kv_bytes(kv_dtype_bytes: int = 2) -> int:
    """Fixed per-sequence KV footprint of the 40 local sliding-window passes (W=1024)."""
    return LOCAL_KV_PASSES * SLIDING_WINDOW * 2 * N_KV_HEADS * HEAD_DIM * kv_dtype_bytes


def decode_ceiling_tok_s(
    bandwidth_gbs: float,
    buckets_gb: dict[str, float],
    context_tokens: int = 0,
    concurrency: int = 1,
    kv_dtype_bytes: int = 2,
    drafts: int = 0,
    accept_len: float = 1.0,
) -> dict[str, float]:
    """Compute theoretical decode ceiling (GB/tok and aggregate/per-user tok/s)."""
    dense_pass_gb = (
        buckets_gb["prelude_dense"]
        + CORE_LOOP_PASSES * buckets_gb["core_dense"]
        + buckets_gb["coda_dense"]
        + buckets_gb.get("llm_misc", 0.0)
        + buckets_gb["lm_head"]
    )
    expert_pool_pass_gb = (
        buckets_gb["prelude_experts"]
        + CORE_LOOP_PASSES * buckets_gb["core_experts"]
        + buckets_gb["coda_experts"]
    )

    tokens_in_verify = (drafts + 1) * concurrency
    expert_union_frac = 1.0 - (1.0 - TOP_K / N_ROUTED_EXPERTS) ** tokens_in_verify
    expert_read_gb = expert_pool_pass_gb * expert_union_frac

    kv_global_gb = (kv_bytes_per_global_token(kv_dtype_bytes) * context_tokens) / 1e9
    kv_local_gb = (
        min(context_tokens, SLIDING_WINDOW)
        * LOCAL_KV_PASSES
        * 2
        * N_KV_HEADS
        * HEAD_DIM
        * kv_dtype_bytes
    ) / 1e9
    kv_read_gb = concurrency * (kv_global_gb + kv_local_gb)

    # DSpark is a parallel block-diffusion drafter (block_size=8): 3-layer draft + shared
    # LM head weights are read ONCE per draft step for all k proposed tokens in parallel.
    draft_step_gb = buckets_gb.get("mtp_draft", 0.636) + buckets_gb["lm_head"]
    draft_read_gb = draft_step_gb if drafts > 0 else 0.0

    total_step_gb = dense_pass_gb + expert_read_gb + kv_read_gb + draft_read_gb
    emitted_tokens = accept_len * concurrency
    gb_per_token = total_step_gb / emitted_tokens
    agg_tok_s = bandwidth_gbs / gb_per_token
    per_user_tok_s = agg_tok_s / concurrency
    return {
        "gb_per_emitted_token": round(gb_per_token, 4),
        "aggregate_tok_s": round(agg_tok_s, 1),
        "per_user_tok_s": round(per_user_tok_s, 1),
    }


def prefill_ceiling_tok_s(
    peak_bf16_tflops: float,
    context_tokens: int,
    mfu: float = 0.50,
    effective_tflops_multiplier: float = 1.0,
) -> float:
    """Practical compute-bound prefill ceiling (tok/s) at prompt length L."""
    linear_flops = 2.0 * EFFECTIVE_ACTIVE_PARAMS_B * 1e9
    global_attn_flops = 4.0 * GLOBAL_KV_PASSES * N_Q_HEADS * HEAD_DIM * (context_tokens / 2.0)
    local_attn_flops = (
        4.0 * LOCAL_KV_PASSES * N_Q_HEADS * HEAD_DIM * min(context_tokens / 2.0, SLIDING_WINDOW)
    )
    total_flops_per_tok = linear_flops + global_attn_flops + local_attn_flops
    effective_flops_s = mfu * peak_bf16_tflops * effective_tflops_multiplier * 1e12
    return round(effective_flops_s / total_flops_per_tok, 1)


def compute_summary(
    bandwidth_gbs: float,
    bf16_tflops: float,
    buckets_gb: dict[str, float],
    vram_gib: float = 94.97,
    gpu_util: float = 0.90,
) -> dict[str, Any]:
    usable_gb = vram_gib * 1.073741824 * gpu_util
    weights_gb = sum(buckets_gb.values())
    kv_headroom_gb = max(0.0, usable_gb - weights_gb - 6.0)  # ~6 GB runtime/graphs/activations

    kv_bf16_128k_gb = (
        kv_bytes_per_global_token(2) * 131072 + local_window_kv_bytes(2)
    ) / 1e9
    kv_fp8_128k_gb = (
        kv_bytes_per_global_token(1) * 131072 + local_window_kv_bytes(1)
    ) / 1e9

    return {
        "hardware": {
            "measured_bandwidth_gbs": bandwidth_gbs,
            "measured_bf16_tflops": bf16_tflops,
            "bf16_ridge_flops_per_byte": round((bf16_tflops * 1e12) / (bandwidth_gbs * 1e9), 1),
        },
        "decode_c1_bf16kv": {
            "short_0k": decode_ceiling_tok_s(bandwidth_gbs, buckets_gb, 0, 1, 2),
            "ctx_16k": decode_ceiling_tok_s(bandwidth_gbs, buckets_gb, 16384, 1, 2),
            "ctx_128k": decode_ceiling_tok_s(bandwidth_gbs, buckets_gb, 131072, 1, 2),
        },
        "decode_c1_fp8kv": {
            "ctx_16k": decode_ceiling_tok_s(bandwidth_gbs, buckets_gb, 16384, 1, 1),
            "ctx_128k": decode_ceiling_tok_s(bandwidth_gbs, buckets_gb, 131072, 1, 1),
        },
        "decode_c4_bf16kv": {
            "short_0k": decode_ceiling_tok_s(bandwidth_gbs, buckets_gb, 0, 4, 2),
            "ctx_16k": decode_ceiling_tok_s(bandwidth_gbs, buckets_gb, 16384, 4, 2),
        },
        "decode_c1_dspark_est": {
            "k7_a4.0_short": decode_ceiling_tok_s(
                bandwidth_gbs, buckets_gb, 0, 1, 2, drafts=7, accept_len=4.0
            ),
            "k3_a3.2_short": decode_ceiling_tok_s(
                bandwidth_gbs, buckets_gb, 0, 1, 2, drafts=3, accept_len=3.2
            ),
        },
        "prefill_practical_tok_s": {
            "4k_bf16_equiv": prefill_ceiling_tok_s(bf16_tflops, 4096, mfu=0.5),
            "16k_bf16_equiv": prefill_ceiling_tok_s(bf16_tflops, 16384, mfu=0.5),
            "128k_bf16_equiv": prefill_ceiling_tok_s(bf16_tflops, 131072, mfu=0.5),
        },
        "kv_capacity": {
            "global_bytes_per_token_bf16": kv_bytes_per_global_token(2),
            "global_bytes_per_token_fp8": kv_bytes_per_global_token(1),
            "local_window_fixed_mb_bf16": round(local_window_kv_bytes(2) / 1e6, 1),
            "seq_128k_gb_bf16": round(kv_bf16_128k_gb, 2),
            "seq_128k_gb_fp8": round(kv_fp8_128k_gb, 2),
            "approx_concurrent_128k_bf16": int(kv_headroom_gb // kv_bf16_128k_gb),
            "approx_concurrent_128k_fp8": int(kv_headroom_gb // kv_fp8_128k_gb),
        },
    }


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python -m inkling_api.ceiling <ceiling_input.json>")
    data = json.load(open(sys.argv[1]))
    print(json.dumps(compute_summary(**data), indent=2))
