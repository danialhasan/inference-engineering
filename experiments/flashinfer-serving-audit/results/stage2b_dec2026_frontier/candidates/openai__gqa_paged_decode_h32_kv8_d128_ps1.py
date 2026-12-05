import math

import torch
import triton
import triton.language as tl


@triton.jit
def _gqa_paged_decode(
    Q, K, V, Indptr, Indices, Out, LSE, Partial, PartialLSE,
    scale_log2,
    SPLITS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    batch = tl.program_id(0)
    kv_head = tl.program_id(1)
    split = tl.program_id(2)

    start = tl.load(Indptr + batch)
    end = tl.load(Indptr + batch + 1)
    length = end - start

    if SPLITS > 1:
        tiles = tl.cdiv(length, BLOCK_N)
        first_tile = (tiles * split) // SPLITS
        last_tile = (tiles * (split + 1)) // SPLITS
        split_start = first_tile * BLOCK_N
        split_end = tl.minimum(last_tile * BLOCK_N, length)
    else:
        split_start = 0
        split_end = length

    rows = tl.arange(0, 16)
    dims = tl.arange(0, 128)
    tokens = tl.arange(0, BLOCK_N)
    heads = kv_head * 4 + rows
    row_offsets = (batch * 32 + heads)[:, None] * 128 + dims[None, :]

    query = tl.load(Q + row_offsets, rows[:, None] < 4, other=0)
    max_logit = tl.full((16,), -float("inf"), tl.float32)
    denominator = tl.full((16,), 0, tl.float32)
    numerator = tl.full((16, 128), 0, tl.float32)

    for tile_start in tl.range(split_start, split_end, BLOCK_N):
        positions = tile_start + tokens
        valid = positions < split_end
        pages = tl.load(Indices + start + positions, valid, other=0)
        cache_offsets = (
            pages.to(tl.int64)[:, None] * (8 * 128)
            + kv_head * 128
            + dims[None, :]
        )
        keys = tl.load(K + cache_offsets, valid[:, None], other=0)
        logits = tl.dot(query, tl.trans(keys)) * scale_log2
        logits = tl.where(valid[None, :], logits, -float("inf"))

        new_max = tl.maximum(max_logit, tl.max(logits, axis=1))
        rescale = tl.exp2(max_logit - new_max)
        probs = tl.exp2(logits - new_max[:, None])
        denominator = denominator * rescale + tl.sum(probs, axis=1)

        values = tl.load(V + cache_offsets, valid[:, None], other=0)
        # Use two BF16 terms to keep the probability rounding error small
        # while accumulating the value products on tensor cores in FP32.
        probs_hi = probs.to(tl.bfloat16)
        probs_lo = (probs - probs_hi.to(tl.float32)).to(tl.bfloat16)
        tile_value = tl.dot(probs_hi, values)
        tile_value = tl.dot(probs_lo, values, tile_value)
        numerator = numerator * rescale[:, None] + tile_value
        max_logit = new_max

    safe_denominator = tl.where(denominator > 0, denominator, 1.0)
    result = numerator / safe_denominator[:, None]
    log_sum = max_logit + tl.log2(safe_denominator)

    if SPLITS == 1:
        tl.store(Out + row_offsets, result, rows[:, None] < 4)
        tl.store(LSE + batch * 32 + heads, log_sum, rows < 4)
    else:
        partial_row = (batch * SPLITS + split) * 32 + heads
        partial_offsets = partial_row[:, None] * 128 + dims[None, :]
        tl.store(Partial + partial_offsets, result, rows[:, None] < 4)
        tl.store(PartialLSE + partial_row, log_sum, rows < 4)


@triton.jit
def _merge_decode_splits(
    Partial, PartialLSE, Out, LSE,
    SPLITS: tl.constexpr,
):
    batch = tl.program_id(0)
    head = tl.program_id(1)
    splits = tl.arange(0, SPLITS)
    dims = tl.arange(0, 128)

    partial_rows = (batch * SPLITS + splits) * 32 + head
    split_lse = tl.load(PartialLSE + partial_rows)
    max_lse = tl.max(split_lse, axis=0)
    safe_max = tl.where(max_lse == -float("inf"), 0.0, max_lse)
    weights = tl.exp2(split_lse - safe_max)
    total_weight = tl.sum(weights, axis=0)
    safe_weight = tl.where(total_weight > 0, total_weight, 1.0)

    partial_values = tl.load(Partial + partial_rows[:, None] * 128 + dims[None, :])
    merged = tl.sum(partial_values * weights[:, None], axis=0) / safe_weight
    merged_lse = tl.where(
        total_weight > 0, safe_max + tl.log2(safe_weight), -float("inf")
    )

    out_row = batch * 32 + head
    tl.store(Out + out_row * 128 + dims, merged)
    tl.store(LSE + out_row, merged_lse)


@torch.no_grad()
def run(q, k_cache, v_cache, kv_indptr, kv_indices, sm_scale=None):
    if q.ndim != 3 or q.shape[1:] != (32, 128):
        raise ValueError("q must have shape [batch_size, 32, 128].")
    if k_cache.ndim != 4 or k_cache.shape[1:] != (1, 8, 128):
        raise ValueError("k_cache must have shape [num_pages, 1, 8, 128].")
    if v_cache.shape != k_cache.shape:
        raise ValueError("v_cache must have the same shape as k_cache.")
    if any(t.dtype != torch.bfloat16 for t in (q, k_cache, v_cache)):
        raise TypeError("q, k_cache, and v_cache must use torch.bfloat16.")

    batch_size = q.shape[0]
    if kv_indptr.shape != (batch_size + 1,):
        raise ValueError("kv_indptr must have shape [batch_size + 1].")
    if kv_indices.ndim != 1:
        raise ValueError("kv_indices must be one-dimensional.")
    if kv_indptr.dtype != torch.int32 or kv_indices.dtype != torch.int32:
        raise TypeError("kv_indptr and kv_indices must use torch.int32.")

    inputs = (q, k_cache, v_cache, kv_indptr, kv_indices)
    if any(t.device.type not in ("cpu", "cuda") for t in inputs):
        raise ValueError("All input tensors must be on CPU or CUDA.")
    if not torch.cuda.is_available():
        raise RuntimeError("gqa_paged_decode_h32_kv8_d128_ps1 requires CUDA.")

    original_device = q.device
    compute_device = next(
        (t.device for t in inputs if t.is_cuda),
        torch.device("cuda", torch.cuda.current_device()),
    )
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(128.0)
    scale_log2 = float(sm_scale) * math.log2(math.e)

    with torch.cuda.device(compute_device):
        q_gpu, k_gpu, v_gpu, ptr_gpu, indices_gpu = (
            (t if t.device == compute_device else t.cuda(device=compute_device))
            .contiguous()
            for t in inputs
        )
        output = torch.empty(q.shape, dtype=torch.bfloat16, device=compute_device)
        lse = torch.empty((batch_size, 32), dtype=torch.float32, device=compute_device)

        if batch_size:
            block_n = 32
            splits = 1
            # Increase parallelism for long contexts at small batch sizes
            # using only shape metadata to choose the launch.
            average_length = triton.cdiv(kv_indices.numel(), batch_size)
            desired_splits = min(
                32, triton.cdiv(128, batch_size * 8), average_length // 128
            )
            if desired_splits >= 2:
                splits = triton.next_power_of_2(desired_splits)
                partial = torch.empty(
                    (batch_size, splits, 32, 128),
                    dtype=torch.float32,
                    device=compute_device,
                )
                partial_lse = torch.empty(
                    (batch_size, splits, 32),
                    dtype=torch.float32,
                    device=compute_device,
                )
            else:
                partial, partial_lse = output, lse

            _gqa_paged_decode[(batch_size, 8, splits)](
                q_gpu, k_gpu, v_gpu, ptr_gpu, indices_gpu,
                output, lse, partial, partial_lse, scale_log2,
                SPLITS=splits, BLOCK_N=block_n, num_warps=4,
            )
            if splits > 1:
                _merge_decode_splits[(batch_size, 32)](
                    partial, partial_lse, output, lse,
                    SPLITS=splits, num_warps=4,
                )

    return output.to(original_device), lse.to(original_device)
