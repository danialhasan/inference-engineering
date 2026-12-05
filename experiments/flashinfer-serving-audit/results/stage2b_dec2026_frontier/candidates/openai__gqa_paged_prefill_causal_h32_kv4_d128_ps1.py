import math

import torch
import triton
import triton.language as tl


@triton.jit
def _gqa_paged_prefill(
    Q,
    K,
    V,
    Q_INDPTR,
    KV_INDPTR,
    KV_INDICES,
    OUT,
    LSE,
    batch_size,
    scale_log2,
    BLOCK_Q: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    tile = tl.program_id(0)
    kv_head = tl.program_id(1)

    # Padding each sequence's tile range by one permits GPU-side lookup
    # without constructing a tile map or reading the indptr on the host.
    lo = 0
    hi = batch_size
    while lo + 1 < hi:
        mid = lo + (hi - lo) // 2
        mid_start = tl.load(Q_INDPTR + mid)
        mid_tile = mid_start // BLOCK_Q + mid
        go_right = mid_tile <= tile
        lo = tl.where(go_right, mid, lo)
        hi = tl.where(go_right, hi, mid)

    q_start = tl.load(Q_INDPTR + lo)
    q_end = tl.load(Q_INDPTR + lo + 1)
    q_count = q_end - q_start
    q_base = (tile - (q_start // BLOCK_Q + lo)) * BLOCK_Q

    if q_base < q_count:
        kv_start = tl.load(KV_INDPTR + lo)
        kv_end = tl.load(KV_INDPTR + lo + 1)
        kv_count = kv_end - kv_start

        # The rows for a KV head combine the eight associated query heads
        # with adjacent query tokens, reusing each gathered K and V tile.
        row = tl.arange(0, BLOCK_Q * 8)
        d = tl.arange(0, 128)
        n = tl.arange(0, BLOCK_N)
        q_pos = q_base + row // 8
        q_valid = q_pos < q_count
        q_head = kv_head * 8 + row % 8
        q_row = (q_start.to(tl.int64) + q_pos) * 32 + q_head
        q_offsets = q_row[:, None] * 128 + d[None, :]
        causal_end = q_pos + (kv_count - q_count)

        maximum = tl.full((BLOCK_Q * 8,), -float("inf"), tl.float32)
        denominator = tl.full((BLOCK_Q * 8,), 0.0, tl.float32)
        accumulator = tl.full((BLOCK_Q * 8, 128), 0.0, tl.float32)

        # Stop at the last key visible to any real query in the tile.
        visible_keys = tl.maximum(
            0, tl.minimum(q_base + BLOCK_Q, q_count) + kv_count - q_count
        )

        if visible_keys > 0:
            query = tl.load(Q + q_offsets, mask=q_valid[:, None], other=0)
            for key_base in range(0, visible_keys, BLOCK_N):
                key_pos = key_base + n
                key_valid = key_pos < visible_keys
                page = tl.load(
                    KV_INDICES + kv_start.to(tl.int64) + key_pos,
                    mask=key_valid,
                    other=0,
                )
                cache_row = (page.to(tl.int64) * 4 + kv_head) * 128
                cache_offsets = cache_row[:, None] + d[None, :]
                key = tl.load(K + cache_offsets, mask=key_valid[:, None], other=0)
                value = tl.load(V + cache_offsets, mask=key_valid[:, None], other=0)

                logits = tl.dot(query, tl.trans(key)) * scale_log2
                allowed = (
                    q_valid[:, None]
                    & key_valid[None, :]
                    & (key_pos[None, :] <= causal_end[:, None])
                )
                logits = tl.where(allowed, logits, -float("inf"))
                next_maximum = tl.maximum(maximum, tl.max(logits, axis=1))
                safe_maximum = tl.where(
                    next_maximum == -float("inf"), 0.0, next_maximum
                )
                correction = tl.exp2(maximum - safe_maximum)
                weights = tl.exp2(logits - safe_maximum[:, None])

                denominator = denominator * correction + tl.sum(weights, axis=1)
                accumulator = tl.dot(
                    weights.to(tl.bfloat16),
                    value,
                    accumulator * correction[:, None],
                )
                maximum = next_maximum

        has_keys = causal_end >= 0
        safe_denominator = tl.where(has_keys, denominator, 1.0)
        result = accumulator / safe_denominator[:, None]
        # The reference skips empty KV spans and returns NaNs for fully
        # masked rows in nonempty KV spans.
        empty_result = tl.where(kv_count == 0, 0.0, float("nan"))
        result = tl.where(has_keys[:, None], result, empty_result)
        lse = tl.where(
            has_keys, maximum + tl.log2(safe_denominator), -float("inf")
        )

        tl.store(OUT + q_offsets, result.to(tl.bfloat16), mask=q_valid[:, None])
        tl.store(LSE + q_row, lse, mask=q_valid)


@torch.no_grad()
def run(
    q,
    k_cache,
    v_cache,
    qo_indptr,
    kv_indptr,
    kv_indices,
    sm_scale=1.0 / math.sqrt(128.0),
):
    original_device = q.device
    inputs = (q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices)

    for tensor in inputs:
        if tensor.device.type not in ("cpu", "cuda"):
            raise ValueError("All inputs must be CPU or CUDA tensors.")

    if not torch.cuda.is_available():
        if any(tensor.is_cuda for tensor in inputs):
            raise RuntimeError("CUDA tensors were supplied, but CUDA is unavailable.")
        raise RuntimeError("This Triton kernel requires CUDA to run CPU inputs.")

    if q.ndim != 3 or q.shape[1:] != (32, 128):
        raise ValueError("q must have shape [total_q, 32, 128].")
    if k_cache.ndim != 4 or k_cache.shape[1:] != (1, 4, 128):
        raise ValueError("k_cache must have shape [num_pages, 1, 4, 128].")
    if v_cache.shape != k_cache.shape:
        raise ValueError("v_cache must have the same shape as k_cache.")
    if any(tensor.dtype != torch.bfloat16 for tensor in inputs[:3]):
        raise TypeError("q, k_cache, and v_cache must use torch.bfloat16.")
    if any(tensor.ndim != 1 or tensor.dtype != torch.int32 for tensor in inputs[3:]):
        raise TypeError("The indptr arrays and kv_indices must be 1-D int32 tensors.")
    if qo_indptr.numel() == 0 or qo_indptr.shape != kv_indptr.shape:
        raise ValueError("The indptr arrays must have the same nonzero length.")

    total_q = q.shape[0]
    batch_size = qo_indptr.numel() - 1
    if total_q == 0:
        return q.new_empty((0, 32, 128)), q.new_empty((0, 32), dtype=torch.float32)
    if batch_size == 0:
        raise ValueError("A nonempty query tensor requires at least one sequence.")

    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(128.0)
    scale_log2 = float(sm_scale) * math.log2(math.e)
    cuda_device = next(
        (tensor.device for tensor in inputs if tensor.is_cuda),
        torch.device("cuda"),
    )

    with torch.cuda.device(cuda_device):
        q_gpu, k_gpu, v_gpu, qo_gpu, kv_gpu, indices_gpu = (
            tensor.cuda(device=cuda_device).contiguous() for tensor in inputs
        )
        output = torch.empty_like(q_gpu)
        lse = torch.empty((total_q, 32), device=q_gpu.device, dtype=torch.float32)

        block_q = 4
        grid = (total_q // block_q + batch_size, 4)
        _gqa_paged_prefill[grid](
            q_gpu,
            k_gpu,
            v_gpu,
            qo_gpu,
            kv_gpu,
            indices_gpu,
            output,
            lse,
            batch_size,
            scale_log2,
            BLOCK_Q=block_q,
            BLOCK_N=32,
            num_warps=4,
            num_stages=2,
        )

    return output.to(original_device), lse.to(original_device)
