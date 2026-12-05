import math

import torch
import triton
import triton.language as tl


@triton.jit
def _gqa_ragged_prefill_causal_h32_kv8_d128(
    Q,
    K,
    V,
    QO_INDPTR,
    KV_INDPTR,
    OUT,
    LSE,
    sm_scale,
    batch_size,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    tile_id = tl.program_id(0)
    kv_head = tl.program_id(1)
    TOKENS_PER_TILE: tl.constexpr = BLOCK_M // 4
    LOG2_E: tl.constexpr = 1.4426950408889634

    # Sequence b owns tiles starting at floor(qo_indptr[b] / T) + b.
    # This gives each sequence enough tiles without a host-side length read.
    lo = 0
    hi = batch_size
    while lo + 1 < hi:
        mid = lo + (hi - lo) // 2
        boundary = tl.load(QO_INDPTR + mid) // TOKENS_PER_TILE + mid
        if boundary <= tile_id:
            lo = mid
        else:
            hi = mid

    q_start = tl.load(QO_INDPTR + lo)
    q_end = tl.load(QO_INDPTR + lo + 1)
    q_len = q_end - q_start
    seq_tile = tile_id - (q_start // TOKENS_PER_TILE + lo)
    q_first = seq_tile * TOKENS_PER_TILE

    if q_first < q_len:
        kv_start = tl.load(KV_INDPTR + lo)
        kv_end = tl.load(KV_INDPTR + lo + 1)
        kv_len = kv_end - kv_start
        delta = kv_len - q_len

        m = tl.arange(0, BLOCK_M)
        n = tl.arange(0, BLOCK_N)
        d = tl.arange(0, 128)

        # Pack the four Q heads that share this KV head into the same MMA tile.
        q_pos = q_first + m // 4
        q_head = kv_head * 4 + m % 4
        q_valid = q_pos < q_len
        q_row = (q_start.to(tl.int64) + q_pos) * 32 + q_head

        last_q = tl.minimum(q_first + TOKENS_PER_TILE - 1, q_len - 1)
        kv_stop = tl.maximum(0, tl.minimum(kv_len, last_q + delta + 1))
        full_prefix = tl.maximum(0, tl.minimum(kv_len, q_first + delta + 1))
        scale_log2 = sm_scale * LOG2_E

        acc = tl.full((BLOCK_M, 128), 0.0, tl.float32)
        row_max = tl.full((BLOCK_M,), -float("inf"), tl.float32)
        row_sum = tl.full((BLOCK_M,), 0.0, tl.float32)

        if kv_stop > 0:
            q = tl.load(
                Q + q_row[:, None] * 128 + d[None, :],
                mask=q_valid[:, None],
                other=0,
            )

            for kv_first in tl.range(0, kv_stop, BLOCK_N, num_stages=2):
                kv_pos = kv_first + n
                kv_row = (kv_start.to(tl.int64) + kv_pos) * 8 + kv_head
                k = tl.load(
                    K + kv_row[None, :] * 128 + d[:, None],
                    mask=kv_pos[None, :] < kv_len,
                    other=0,
                )
                v = tl.load(
                    V + kv_row[:, None] * 128 + d[None, :],
                    mask=kv_pos[:, None] < kv_len,
                    other=0,
                )

                scores = tl.dot(q, k) * scale_log2
                if kv_first + BLOCK_N > full_prefix:
                    allowed = (kv_pos[None, :] < kv_len) & (
                        kv_pos[None, :] <= q_pos[:, None] + delta
                    )
                    scores = tl.where(allowed, scores, -float("inf"))

                new_max = tl.maximum(row_max, tl.max(scores, axis=1))
                safe_max = tl.where(new_max == -float("inf"), 0.0, new_max)
                correction = tl.exp2(row_max - safe_max)
                weights = tl.exp2(scores - safe_max[:, None])

                row_sum = row_sum * correction + tl.sum(weights, axis=1)
                acc = tl.dot(
                    weights.to(tl.bfloat16),
                    v,
                    acc * correction[:, None],
                )
                row_max = new_max

        has_keys = (kv_len > 0) & (q_pos + delta >= 0)
        denom = tl.where(has_keys, row_sum, 1.0)
        result = acc / denom[:, None]
        # The reference skips empty KV sequences and uses softmax for other rows.
        empty_result = tl.where(kv_len == 0, 0.0, float("nan"))
        result = tl.where(has_keys[:, None], result, empty_result)
        lse = tl.where(has_keys, row_max + tl.log2(denom), -float("inf"))

        tl.store(
            OUT + q_row[:, None] * 128 + d[None, :],
            result.to(tl.bfloat16),
            mask=q_valid[:, None],
        )
        tl.store(LSE + q_row, lse, mask=q_valid)


@torch.no_grad()
def run(q, k, v, qo_indptr, kv_indptr, sm_scale=1.0 / math.sqrt(128.0)):
    tensors = (q, k, v, qo_indptr, kv_indptr)
    if not all(isinstance(tensor, torch.Tensor) for tensor in tensors):
        raise TypeError("q, k, v, qo_indptr, and kv_indptr must be torch tensors.")
    if not all(tensor.device.type in ("cpu", "cuda") for tensor in tensors):
        raise ValueError("Inputs must be on CPU or CUDA devices.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. This Triton kernel requires a CUDA GPU.")

    if q.ndim != 3 or q.shape[1:] != (32, 128):
        raise ValueError("q must have shape [total_q, 32, 128].")
    if k.ndim != 3 or k.shape[1:] != (8, 128) or v.shape != k.shape:
        raise ValueError("k and v must have shape [total_kv, 8, 128].")
    if any(tensor.dtype != torch.bfloat16 for tensor in (q, k, v)):
        raise TypeError("q, k, and v must have dtype torch.bfloat16.")
    if qo_indptr.ndim != 1 or kv_indptr.shape != qo_indptr.shape:
        raise ValueError("qo_indptr and kv_indptr must be 1-D with the same length.")
    if qo_indptr.dtype != torch.int32 or kv_indptr.dtype != torch.int32:
        raise TypeError("qo_indptr and kv_indptr must have dtype torch.int32.")

    total_q = q.shape[0]
    batch_size = qo_indptr.numel() - 1
    if batch_size < 0 or (batch_size == 0 and (total_q or k.shape[0])):
        raise ValueError("The offset arrays must contain batch_size + 1 entries.")

    original_device = q.device
    if total_q == 0:
        return (
            torch.empty(q.shape, dtype=torch.bfloat16, device=original_device),
            torch.empty((0, 32), dtype=torch.float32, device=original_device),
        )

    cuda_device = next(
        (tensor.device for tensor in tensors if tensor.is_cuda),
        torch.device("cuda", torch.cuda.current_device()),
    )
    scale = float(sm_scale)

    with torch.cuda.device(cuda_device):
        q_gpu, k_gpu, v_gpu, qo_gpu, kv_gpu = (
            tensor.cuda(device=cuda_device).contiguous() for tensor in tensors
        )
        output = torch.empty(q.shape, dtype=torch.bfloat16, device=cuda_device)
        lse = torch.empty((total_q, 32), dtype=torch.float32, device=cuda_device)

        block_m = 32
        block_n = 64
        tokens_per_tile = block_m // 4
        grid = (total_q // tokens_per_tile + batch_size, 8)
        _gqa_ragged_prefill_causal_h32_kv8_d128[grid](
            q_gpu,
            k_gpu,
            v_gpu,
            qo_gpu,
            kv_gpu,
            output,
            lse,
            scale,
            batch_size,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            num_warps=4,
        )

    return output.to(device=original_device), lse.to(device=original_device)
