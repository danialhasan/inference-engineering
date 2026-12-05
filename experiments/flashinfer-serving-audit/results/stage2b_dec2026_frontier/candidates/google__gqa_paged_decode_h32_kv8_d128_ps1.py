import math
import torch
import triton
import triton.language as tl

_SM_COUNT_CACHE = {}

_SINGLE_STAGE_CONFIGS = [
    triton.Config({"BLOCK_N": 16}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK_N": 32}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK_N": 32}, num_warps=4, num_stages=3),
    triton.Config({"BLOCK_N": 64}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK_N": 64}, num_warps=4, num_stages=3),
    triton.Config({"BLOCK_N": 64}, num_warps=8, num_stages=2),
]

_SPLITK_STAGE1_CONFIGS = [
    triton.Config({"BLOCK_N": 32}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK_N": 32}, num_warps=4, num_stages=3),
    triton.Config({"BLOCK_N": 64}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK_N": 64}, num_warps=4, num_stages=3),
    triton.Config({"BLOCK_N": 64}, num_warps=8, num_stages=2),
]


@triton.autotune(configs=_SINGLE_STAGE_CONFIGS, key=["seq_bucket"])
@triton.jit
def _gqa_paged_decode_single_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    kv_indptr_ptr,
    kv_indices_ptr,
    out_ptr,
    lse_ptr,
    stride_q_b,
    stride_q_h,
    stride_k_page,
    stride_k_h,
    stride_v_page,
    stride_v_h,
    stride_o_b,
    stride_o_h,
    stride_l_b,
    stride_l_h,
    qk_scale,
    seq_bucket,
    GQA_RATIO: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_kv_h = tl.program_id(0)
    pid_b = tl.program_id(1)

    b64 = pid_b.to(tl.int64)
    kv_h64 = pid_kv_h.to(tl.int64)
    qo_h_start = kv_h64 * GQA_RATIO

    offs_m = tl.arange(0, BLOCK_M)
    mask_m = offs_m < GQA_RATIO
    offs_d = tl.arange(0, HEAD_DIM)

    kv_start = tl.load(kv_indptr_ptr + b64).to(tl.int32)
    kv_end = tl.load(kv_indptr_ptr + b64 + 1).to(tl.int32)
    seq_len = kv_end - kv_start

    out_ptrs = (
        out_ptr
        + b64 * stride_o_b
        + (qo_h_start + offs_m[:, None].to(tl.int64)) * stride_o_h
        + offs_d[None, :]
    )
    lse_ptrs = (
        lse_ptr
        + b64 * stride_l_b
        + (qo_h_start + offs_m.to(tl.int64)) * stride_l_h
    )

    if seq_len <= 0:
        tl.store(
            out_ptrs,
            tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.bfloat16),
            mask=mask_m[:, None],
        )
        tl.store(
            lse_ptrs,
            tl.full([BLOCK_M], -float("inf"), dtype=tl.float32),
            mask=mask_m,
        )
    else:
        q_ptrs = (
            q_ptr
            + b64 * stride_q_b
            + (qo_h_start + offs_m[:, None].to(tl.int64)) * stride_q_h
            + offs_d[None, :]
        )
        q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)

        k_head_ptr = k_ptr + kv_h64 * stride_k_h
        v_head_ptr = v_ptr + kv_h64 * stride_v_h

        m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

        full_end = kv_start + (seq_len // BLOCK_N) * BLOCK_N
        offs_n_base = tl.arange(0, BLOCK_N)

        for start_n in range(kv_start, full_end, BLOCK_N):
            offs_n = start_n + offs_n_base
            page_ids = tl.load(kv_indices_ptr + offs_n.to(tl.int64)).to(tl.int64)

            k = tl.load(
                k_head_ptr + page_ids[:, None] * stride_k_page + offs_d[None, :]
            )
            qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * qk_scale

            m_ij = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            safe_m_new = tl.where(m_new == -float("inf"), 0.0, m_new)
            alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp2(m_i - safe_m_new))
            p = tl.exp2(qk - safe_m_new[:, None])

            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]

            v = tl.load(
                v_head_ptr + page_ids[:, None] * stride_v_page + offs_d[None, :]
            )
            acc = tl.dot(p.to(tl.bfloat16), v, acc=acc, out_dtype=tl.float32)
            m_i = m_new

        if full_end < kv_end:
            offs_n = full_end + offs_n_base
            mask_n = offs_n < kv_end
            page_ids = tl.load(
                kv_indices_ptr + offs_n.to(tl.int64), mask=mask_n, other=0
            ).to(tl.int64)

            k = tl.load(
                k_head_ptr + page_ids[:, None] * stride_k_page + offs_d[None, :],
                mask=mask_n[:, None],
                other=0.0,
            )
            qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * qk_scale
            qk = tl.where(mask_n[None, :], qk, -float("inf"))

            m_ij = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            safe_m_new = tl.where(m_new == -float("inf"), 0.0, m_new)
            alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp2(m_i - safe_m_new))
            p = tl.where(
                mask_n[None, :], tl.exp2(qk - safe_m_new[:, None]), 0.0
            )

            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]

            v = tl.load(
                v_head_ptr + page_ids[:, None] * stride_v_page + offs_d[None, :],
                mask=mask_n[:, None],
                other=0.0,
            )
            acc = tl.dot(p.to(tl.bfloat16), v, acc=acc, out_dtype=tl.float32)
            m_i = m_new

        is_empty = m_i == -float("inf")
        safe_l = tl.where(is_empty, 1.0, l_i)
        out_val = tl.where(is_empty[:, None], 0.0, acc / safe_l[:, None]).to(
            tl.bfloat16
        )
        final_lse = tl.where(is_empty, -float("inf"), m_i + tl.log2(safe_l))

        tl.store(out_ptrs, out_val, mask=mask_m[:, None])
        tl.store(lse_ptrs, final_lse, mask=mask_m)


@triton.autotune(configs=_SPLITK_STAGE1_CONFIGS, key=["split_bucket"])
@triton.jit
def _gqa_paged_decode_splitk_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    kv_indptr_ptr,
    kv_indices_ptr,
    mid_out_ptr,
    mid_lse_ptr,
    stride_q_b,
    stride_q_h,
    stride_k_page,
    stride_k_h,
    stride_v_page,
    stride_v_h,
    stride_mo_b,
    stride_mo_h,
    stride_mo_s,
    stride_ml_b,
    stride_ml_h,
    qk_scale,
    num_splits,
    split_bucket,
    GQA_RATIO: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_kv_h = tl.program_id(0)
    pid_s = tl.program_id(1)
    pid_b = tl.program_id(2)

    b64 = pid_b.to(tl.int64)
    kv_h64 = pid_kv_h.to(tl.int64)
    s64 = pid_s.to(tl.int64)
    qo_h_start = kv_h64 * GQA_RATIO

    offs_m = tl.arange(0, BLOCK_M)
    mask_m = offs_m < GQA_RATIO
    offs_d = tl.arange(0, HEAD_DIM)

    kv_start = tl.load(kv_indptr_ptr + b64).to(tl.int32)
    kv_end = tl.load(kv_indptr_ptr + b64 + 1).to(tl.int32)
    seq_len = tl.maximum(kv_end - kv_start, 0)

    num_tiles = tl.cdiv(seq_len, BLOCK_N)
    base_tiles = num_tiles // num_splits
    rem_tiles = num_tiles % num_splits
    start_tile = pid_s * base_tiles + tl.minimum(pid_s, rem_tiles)
    my_tiles = base_tiles + tl.where(pid_s < rem_tiles, 1, 0)

    split_start = tl.minimum(kv_start + start_tile * BLOCK_N, kv_end)
    split_end = tl.minimum(split_start + my_tiles * BLOCK_N, kv_end)
    split_len = split_end - split_start

    mid_lse_ptrs = (
        mid_lse_ptr
        + b64 * stride_ml_b
        + (qo_h_start + offs_m.to(tl.int64)) * stride_ml_h
        + s64
    )

    if split_len <= 0:
        tl.store(
            mid_lse_ptrs,
            tl.full([BLOCK_M], -float("inf"), dtype=tl.float32),
            mask=mask_m,
        )
    else:
        q_ptrs = (
            q_ptr
            + b64 * stride_q_b
            + (qo_h_start + offs_m[:, None].to(tl.int64)) * stride_q_h
            + offs_d[None, :]
        )
        q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)

        k_head_ptr = k_ptr + kv_h64 * stride_k_h
        v_head_ptr = v_ptr + kv_h64 * stride_v_h

        m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

        full_end = split_start + (split_len // BLOCK_N) * BLOCK_N
        offs_n_base = tl.arange(0, BLOCK_N)

        for start_n in range(split_start, full_end, BLOCK_N):
            offs_n = start_n + offs_n_base
            page_ids = tl.load(kv_indices_ptr + offs_n.to(tl.int64)).to(tl.int64)

            k = tl.load(
                k_head_ptr + page_ids[:, None] * stride_k_page + offs_d[None, :]
            )
            qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * qk_scale

            m_ij = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            safe_m_new = tl.where(m_new == -float("inf"), 0.0, m_new)
            alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp2(m_i - safe_m_new))
            p = tl.exp2(qk - safe_m_new[:, None])

            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]

            v = tl.load(
                v_head_ptr + page_ids[:, None] * stride_v_page + offs_d[None, :]
            )
            acc = tl.dot(p.to(tl.bfloat16), v, acc=acc, out_dtype=tl.float32)
            m_i = m_new

        if full_end < split_end:
            offs_n = full_end + offs_n_base
            mask_n = offs_n < split_end
            page_ids = tl.load(
                kv_indices_ptr + offs_n.to(tl.int64), mask=mask_n, other=0
            ).to(tl.int64)

            k = tl.load(
                k_head_ptr + page_ids[:, None] * stride_k_page + offs_d[None, :],
                mask=mask_n[:, None],
                other=0.0,
            )
            qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * qk_scale
            qk = tl.where(mask_n[None, :], qk, -float("inf"))

            m_ij = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            safe_m_new = tl.where(m_new == -float("inf"), 0.0, m_new)
            alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp2(m_i - safe_m_new))
            p = tl.where(
                mask_n[None, :], tl.exp2(qk - safe_m_new[:, None]), 0.0
            )

            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]

            v = tl.load(
                v_head_ptr + page_ids[:, None] * stride_v_page + offs_d[None, :],
                mask=mask_n[:, None],
                other=0.0,
            )
            acc = tl.dot(p.to(tl.bfloat16), v, acc=acc, out_dtype=tl.float32)
            m_i = m_new

        is_empty = m_i == -float("inf")
        safe_l = tl.where(is_empty, 1.0, l_i)
        mid_out_val = tl.where(is_empty[:, None], 0.0, acc / safe_l[:, None])
        mid_lse_val = tl.where(is_empty, -float("inf"), m_i + tl.log2(safe_l))

        mid_out_ptrs = (
            mid_out_ptr
            + b64 * stride_mo_b
            + (qo_h_start + offs_m[:, None].to(tl.int64)) * stride_mo_h
            + s64 * stride_mo_s
            + offs_d[None, :]
        )
        tl.store(mid_out_ptrs, mid_out_val, mask=mask_m[:, None])
        tl.store(mid_lse_ptrs, mid_lse_val, mask=mask_m)


@triton.jit
def _gqa_paged_decode_reduce_kernel(
    mid_out_ptr,
    mid_lse_ptr,
    out_ptr,
    lse_ptr,
    stride_mo_b,
    stride_mo_h,
    stride_mo_s,
    stride_ml_b,
    stride_ml_h,
    stride_o_b,
    stride_o_h,
    stride_l_b,
    stride_l_h,
    num_splits,
    HEAD_DIM: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_b = tl.program_id(1)

    b64 = pid_b.to(tl.int64)
    h64 = pid_h.to(tl.int64)
    d_offs = tl.arange(0, HEAD_DIM)

    mid_lse_base = mid_lse_ptr + b64 * stride_ml_b + h64 * stride_ml_h
    mid_out_base = mid_out_ptr + b64 * stride_mo_b + h64 * stride_mo_h

    m_i = tl.full([1], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([1], dtype=tl.float32)
    acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

    s_offs_base = tl.arange(0, BLOCK_S)
    for s_base in range(0, num_splits, BLOCK_S):
        s_offs = s_base + s_offs_base
        s_mask = s_offs < num_splits
        lse_s = tl.load(mid_lse_base + s_offs, mask=s_mask, other=-float("inf"))
        valid = s_mask & (lse_s > -float("inf"))

        m_ij = tl.max(lse_s, axis=0, keep_dims=True)
        m_new = tl.maximum(m_i, m_ij)
        safe_m_new = tl.where(m_new == -float("inf"), 0.0, m_new)

        alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp2(m_i - safe_m_new))
        w = tl.where(valid, tl.exp2(lse_s - safe_m_new), 0.0)

        partial = tl.load(
            mid_out_base
            + s_offs[:, None].to(tl.int64) * stride_mo_s
            + d_offs[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        acc = acc * alpha + tl.sum(w[:, None] * partial, axis=0)
        l_i = l_i * alpha + tl.sum(w, axis=0, keep_dims=True)
        m_i = m_new

    is_empty = m_i == -float("inf")
    safe_l = tl.where(is_empty, 1.0, l_i)
    out_val = tl.where(is_empty, 0.0, acc / safe_l).to(tl.bfloat16)
    final_lse = tl.where(is_empty, -float("inf"), m_i + tl.log2(safe_l))

    tl.store(out_ptr + b64 * stride_o_b + h64 * stride_o_h + d_offs, out_val)
    tl.store(
        lse_ptr + b64 * stride_l_b + h64 * stride_l_h + tl.arange(0, 1),
        final_lse,
    )


def _get_sm_count(device):
    idx = device.index if device.index is not None else torch.cuda.current_device()
    sm_count = _SM_COUNT_CACHE.get(idx)
    if sm_count is None:
        sm_count = torch.cuda.get_device_properties(idx).multi_processor_count
        _SM_COUNT_CACHE[idx] = sm_count
    return sm_count


def _choose_num_splits(batch_size, num_kv_indices, num_sms):
    if batch_size <= 0 or num_kv_indices <= 0:
        return 1
    avg_kv_len = num_kv_indices // batch_size
    if avg_kv_len < 384:
        return 1
    base_ctas = batch_size * 8
    target_ctas = num_sms * 4
    if base_ctas >= target_ctas:
        return 2 if avg_kv_len >= 4096 else 1
    desired_splits = (target_ctas + base_ctas - 1) // base_ctas
    max_useful_splits = max(1, avg_kv_len // 64)
    num_splits = min(desired_splits, max_useful_splits, 64)
    if num_splits == 64 and base_ctas * 64 < num_sms * 6 and avg_kv_len >= 16384:
        num_splits = min(128, avg_kv_len // 128)
    return max(1, num_splits)


def _move_to_cuda(tensor, cuda_device):
    if tensor.device == cuda_device:
        return tensor
    if cuda_device.index == torch.cuda.current_device() and not tensor.is_cuda:
        return tensor.cuda()
    return tensor.to(cuda_device)


@torch.no_grad()
def run(
    q,
    k_cache,
    v_cache,
    kv_indptr,
    kv_indices,
    sm_scale=None,
):
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available. A CUDA-capable GPU is required to run this Triton kernel."
        )

    orig_device = q.device
    if q.is_cuda:
        cuda_device = q.device
    elif k_cache.is_cuda:
        cuda_device = k_cache.device
    elif v_cache.is_cuda:
        cuda_device = v_cache.device
    elif kv_indptr.is_cuda:
        cuda_device = kv_indptr.device
    elif kv_indices.is_cuda:
        cuda_device = kv_indices.device
    else:
        cuda_device = torch.device("cuda", torch.cuda.current_device())

    batch_size, num_qo_heads, head_dim = q.shape
    _, page_size, num_kv_heads, k_head_dim = k_cache.shape

    assert num_qo_heads == 32, f"Expected num_qo_heads == 32, got {num_qo_heads}"
    assert num_kv_heads == 8, f"Expected num_kv_heads == 8, got {num_kv_heads}"
    assert head_dim == 128, f"Expected head_dim == 128, got {head_dim}"
    assert k_head_dim == 128, f"Expected k_cache head_dim == 128, got {k_head_dim}"
    assert page_size == 1, f"Expected page_size == 1, got {page_size}"
    assert v_cache.shape == k_cache.shape, (
        f"Expected v_cache shape {k_cache.shape}, got {v_cache.shape}"
    )
    assert kv_indptr.shape[0] == batch_size + 1, (
        f"Expected len(kv_indptr) == {batch_size + 1}, got {kv_indptr.shape[0]}"
    )

    if sm_scale is None:
        sm_scale_val = 1.0 / math.sqrt(128.0)
    elif isinstance(sm_scale, torch.Tensor):
        sm_scale_val = float(sm_scale.item())
    else:
        sm_scale_val = float(sm_scale)

    if batch_size == 0:
        output = torch.empty((0, 32, 128), dtype=torch.bfloat16, device=orig_device)
        lse = torch.empty((0, 32), dtype=torch.float32, device=orig_device)
        return output, lse

    num_kv_indices = kv_indices.shape[0]
    if num_kv_indices == 0:
        output = torch.zeros(
            (batch_size, 32, 128), dtype=torch.bfloat16, device=orig_device
        )
        lse = torch.full(
            (batch_size, 32), -float("inf"), dtype=torch.float32, device=orig_device
        )
        return output, lse

    with torch.cuda.device(cuda_device):
        q_gpu = _move_to_cuda(q, cuda_device)
        k_gpu = _move_to_cuda(k_cache, cuda_device)
        v_gpu = _move_to_cuda(v_cache, cuda_device)
        indptr_gpu = _move_to_cuda(kv_indptr, cuda_device)
        indices_gpu = _move_to_cuda(kv_indices, cuda_device)

        if q_gpu.dtype != torch.bfloat16:
            q_gpu = q_gpu.to(torch.bfloat16)
        if k_gpu.dtype != torch.bfloat16:
            k_gpu = k_gpu.to(torch.bfloat16)
        if v_gpu.dtype != torch.bfloat16:
            v_gpu = v_gpu.to(torch.bfloat16)

        if q_gpu.stride(-1) != 1:
            q_gpu = q_gpu.contiguous()
        if k_gpu.stride(-1) != 1:
            k_gpu = k_gpu.contiguous()
        if v_gpu.stride(-1) != 1:
            v_gpu = v_gpu.contiguous()
        if not indptr_gpu.is_contiguous():
            indptr_gpu = indptr_gpu.contiguous()
        if not indices_gpu.is_contiguous():
            indices_gpu = indices_gpu.contiguous()

        output_gpu = torch.empty(
            (batch_size, 32, 128), dtype=torch.bfloat16, device=cuda_device
        )
        lse_gpu = torch.empty(
            (batch_size, 32), dtype=torch.float32, device=cuda_device
        )

        qk_scale = sm_scale_val * 1.4426950408889634
        num_sms = _get_sm_count(cuda_device)
        num_splits = _choose_num_splits(batch_size, num_kv_indices, num_sms)

        if num_splits == 1:
            avg_kv_len = max(1, num_kv_indices // batch_size)
            seq_bucket = min(max(triton.next_power_of_2(avg_kv_len), 16), 2048)
            grid = (8, batch_size)
            _gqa_paged_decode_single_kernel[grid](
                q_gpu,
                k_gpu,
                v_gpu,
                indptr_gpu,
                indices_gpu,
                output_gpu,
                lse_gpu,
                q_gpu.stride(0),
                q_gpu.stride(1),
                k_gpu.stride(0),
                k_gpu.stride(2),
                v_gpu.stride(0),
                v_gpu.stride(2),
                output_gpu.stride(0),
                output_gpu.stride(1),
                lse_gpu.stride(0),
                lse_gpu.stride(1),
                qk_scale,
                seq_bucket,
                GQA_RATIO=4,
                HEAD_DIM=128,
                BLOCK_M=16,
            )
        else:
            mid_out = torch.empty(
                (batch_size, 32, num_splits, 128),
                dtype=torch.float32,
                device=cuda_device,
            )
            mid_lse = torch.empty(
                (batch_size, 32, num_splits),
                dtype=torch.float32,
                device=cuda_device,
            )
            avg_tokens_per_split = max(1, num_kv_indices // (batch_size * num_splits))
            split_bucket = min(
                max(triton.next_power_of_2(avg_tokens_per_split), 32), 2048
            )
            grid_stage1 = (8, num_splits, batch_size)
            _gqa_paged_decode_splitk_kernel[grid_stage1](
                q_gpu,
                k_gpu,
                v_gpu,
                indptr_gpu,
                indices_gpu,
                mid_out,
                mid_lse,
                q_gpu.stride(0),
                q_gpu.stride(1),
                k_gpu.stride(0),
                k_gpu.stride(2),
                v_gpu.stride(0),
                v_gpu.stride(2),
                mid_out.stride(0),
                mid_out.stride(1),
                mid_out.stride(2),
                mid_lse.stride(0),
                mid_lse.stride(1),
                qk_scale,
                num_splits,
                split_bucket,
                GQA_RATIO=4,
                HEAD_DIM=128,
                BLOCK_M=16,
            )

            block_s = 8 if num_splits <= 8 else 16
            grid_stage2 = (32, batch_size)
            _gqa_paged_decode_reduce_kernel[grid_stage2](
                mid_out,
                mid_lse,
                output_gpu,
                lse_gpu,
                mid_out.stride(0),
                mid_out.stride(1),
                mid_out.stride(2),
                mid_lse.stride(0),
                mid_lse.stride(1),
                output_gpu.stride(0),
                output_gpu.stride(1),
                lse_gpu.stride(0),
                lse_gpu.stride(1),
                num_splits,
                HEAD_DIM=128,
                BLOCK_S=block_s,
                num_warps=4,
            )

    if orig_device != cuda_device:
        output = output_gpu.to(orig_device)
        lse = lse_gpu.to(orig_device)
    else:
        output = output_gpu
        lse = lse_gpu

    return output, lse
