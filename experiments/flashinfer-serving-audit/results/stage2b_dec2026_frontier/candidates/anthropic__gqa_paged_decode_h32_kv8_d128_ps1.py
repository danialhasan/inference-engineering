import math

import torch
import triton
import triton.language as tl


# Fixed problem constants
NUM_QO_HEADS = 32
NUM_KV_HEADS = 8
HEAD_DIM = 128
PAGE_SIZE = 1
GQA_RATIO = NUM_QO_HEADS // NUM_KV_HEADS
LOG2E = 1.4426950408889634
A100_NUM_SMS = 108


@triton.jit
def _gqa_paged_decode_split_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    kv_indptr_ptr,
    kv_indices_ptr,
    mid_o_ptr,
    mid_lse_ptr,
    qk_scale,
    stride_qb,
    stride_qh,
    stride_kp,
    stride_kh,
    stride_vp,
    stride_vh,
    stride_mob,
    stride_moh,
    stride_mos,
    stride_mlb,
    stride_mlh,
    NUM_SPLITS: tl.constexpr,
    GROUP: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_D: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_kvh = tl.program_id(1)
    pid_s = tl.program_id(2)

    seq_start = tl.load(kv_indptr_ptr + pid_b)
    seq_end = tl.load(kv_indptr_ptr + pid_b + 1)
    seq_len = seq_end - seq_start
    per_split = tl.cdiv(seq_len, NUM_SPLITS)
    split_start = seq_start + pid_s * per_split
    split_end = tl.minimum(split_start + per_split, seq_end)

    offs_h = tl.arange(0, BLOCK_H)
    offs_d = tl.arange(0, HEAD_D)
    offs_n = tl.arange(0, BLOCK_N)
    head_mask = offs_h < GROUP
    qo_heads = pid_kvh * GROUP + offs_h

    # Load the GQA group's queries (padded to BLOCK_H rows for tensor-core dot)
    q_ptrs = (
        q_ptr
        + pid_b.to(tl.int64) * stride_qb
        + qo_heads[:, None] * stride_qh
        + offs_d[None, :]
    )
    q = tl.load(q_ptrs, mask=head_mask[:, None], other=0.0)

    m_i = tl.full([BLOCK_H], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc = tl.zeros([BLOCK_H, HEAD_D], dtype=tl.float32)

    k_head_off = pid_kvh.to(tl.int64) * stride_kh
    v_head_off = pid_kvh.to(tl.int64) * stride_vh

    for n in range(split_start, split_end, BLOCK_N):
        tok = n + offs_n
        tok_mask = tok < split_end
        page = tl.load(kv_indices_ptr + tok, mask=tok_mask, other=0).to(tl.int64)

        k_ptrs = k_ptr + page[:, None] * stride_kp + k_head_off + offs_d[None, :]
        k = tl.load(k_ptrs, mask=tok_mask[:, None], other=0.0)

        qk = tl.dot(q, tl.trans(k))  # [BLOCK_H, BLOCK_N] fp32
        qk = qk * qk_scale
        qk = tl.where(tok_mask[None, :], qk, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)

        v_ptrs = v_ptr + page[:, None] * stride_vp + v_head_off + offs_d[None, :]
        v = tl.load(v_ptrs, mask=tok_mask[:, None], other=0.0)

        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(v.dtype), v, acc)
        m_i = m_new

    has_data = l_i > 0.0
    l_safe = tl.where(has_data, l_i, 1.0)
    o = acc / l_safe[:, None]
    o = tl.where(has_data[:, None], o, 0.0)
    lse_part = tl.where(has_data, m_i + tl.log2(l_safe), float("-inf"))

    mo_ptrs = (
        mid_o_ptr
        + pid_b.to(tl.int64) * stride_mob
        + qo_heads[:, None] * stride_moh
        + pid_s * stride_mos
        + offs_d[None, :]
    )
    tl.store(mo_ptrs, o, mask=head_mask[:, None])

    ml_ptrs = (
        mid_lse_ptr
        + pid_b.to(tl.int64) * stride_mlb
        + qo_heads * stride_mlh
        + pid_s
    )
    tl.store(ml_ptrs, lse_part, mask=head_mask)


@triton.jit
def _gqa_paged_decode_merge_kernel(
    mid_o_ptr,
    mid_lse_ptr,
    out_ptr,
    lse_ptr,
    stride_mob,
    stride_moh,
    stride_mos,
    stride_mlb,
    stride_mlh,
    stride_ob,
    stride_oh,
    stride_lb,
    stride_lh,
    NUM_SPLITS: tl.constexpr,
    BLOCK_S: tl.constexpr,
    HEAD_D: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)

    offs_s = tl.arange(0, BLOCK_S)
    offs_d = tl.arange(0, HEAD_D)
    s_mask = offs_s < NUM_SPLITS

    lse_parts = tl.load(
        mid_lse_ptr + pid_b.to(tl.int64) * stride_mlb + pid_h * stride_mlh + offs_s,
        mask=s_mask,
        other=float("-inf"),
    )
    m = tl.max(lse_parts, axis=0)
    m_safe = tl.where(m == float("-inf"), 0.0, m)
    w = tl.exp2(lse_parts - m_safe)
    w = tl.where(s_mask, w, 0.0)
    w_sum = tl.sum(w, axis=0)

    o_parts = tl.load(
        mid_o_ptr
        + pid_b.to(tl.int64) * stride_mob
        + pid_h * stride_moh
        + offs_s[:, None] * stride_mos
        + offs_d[None, :],
        mask=s_mask[:, None],
        other=0.0,
    )
    has_data = w_sum > 0.0
    denom = tl.where(has_data, w_sum, 1.0)
    o = tl.sum(o_parts * w[:, None], axis=0) / denom
    o = tl.where(has_data, o, 0.0)
    lse = tl.where(has_data, m_safe + tl.log2(denom), float("-inf"))

    tl.store(
        out_ptr + pid_b.to(tl.int64) * stride_ob + pid_h * stride_oh + offs_d,
        o.to(out_ptr.dtype.element_ty),
    )
    tl.store(lse_ptr + pid_b.to(tl.int64) * stride_lb + pid_h * stride_lh, lse)


def _choose_num_splits(batch_size, num_kv_indices):
    # Enough CTAs to fill the A100's SMs, without splits so small they are mostly empty.
    base_ctas = max(1, batch_size * NUM_KV_HEADS)
    target_ctas = A100_NUM_SMS * 4
    want = triton.cdiv(target_ctas, base_ctas)
    avg_len = max(1, num_kv_indices // max(1, batch_size))
    cap_by_len = max(1, triton.cdiv(avg_len, 64))
    return int(max(1, min(want, cap_by_len, 64)))


def _launch(q, k_cache, v_cache, kv_indptr, kv_indices, sm_scale):
    batch_size, num_qo_heads, head_dim = q.shape
    _, page_size, num_kv_heads, _ = k_cache.shape
    assert num_qo_heads == NUM_QO_HEADS
    assert num_kv_heads == NUM_KV_HEADS
    assert head_dim == HEAD_DIM
    assert page_size == PAGE_SIZE
    assert kv_indptr.shape[0] == batch_size + 1

    device = q.device
    output = torch.empty(
        (batch_size, num_qo_heads, head_dim), dtype=torch.bfloat16, device=device
    )
    lse = torch.empty((batch_size, num_qo_heads), dtype=torch.float32, device=device)
    if batch_size == 0:
        return output, lse

    q = q.to(torch.bfloat16).contiguous()
    k_cache = k_cache.to(torch.bfloat16)
    v_cache = v_cache.to(torch.bfloat16)
    if k_cache.stride(-1) != 1:
        k_cache = k_cache.contiguous()
    if v_cache.stride(-1) != 1:
        v_cache = v_cache.contiguous()
    kv_indptr = kv_indptr.to(torch.int32).contiguous()
    kv_indices = kv_indices.to(torch.int32).contiguous()
    if kv_indices.numel() == 0:
        kv_indices = torch.zeros(1, dtype=torch.int32, device=device)

    num_kv_indices = kv_indices.shape[0]
    num_splits = _choose_num_splits(batch_size, num_kv_indices)

    mid_o = torch.empty(
        (batch_size, num_qo_heads, num_splits, head_dim),
        dtype=torch.float32,
        device=device,
    )
    mid_lse = torch.empty(
        (batch_size, num_qo_heads, num_splits), dtype=torch.float32, device=device
    )

    qk_scale = float(sm_scale) * LOG2E

    BLOCK_H = 16  # GQA group of 4 padded to the 16-row tensor-core tile
    BLOCK_N = 64

    grid1 = (batch_size, NUM_KV_HEADS, num_splits)
    _gqa_paged_decode_split_kernel[grid1](
        q,
        k_cache,
        v_cache,
        kv_indptr,
        kv_indices,
        mid_o,
        mid_lse,
        qk_scale,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(2),
        mid_o.stride(0),
        mid_o.stride(1),
        mid_o.stride(2),
        mid_lse.stride(0),
        mid_lse.stride(1),
        NUM_SPLITS=num_splits,
        GROUP=GQA_RATIO,
        BLOCK_H=BLOCK_H,
        BLOCK_N=BLOCK_N,
        HEAD_D=HEAD_DIM,
        num_warps=4,
        num_stages=3,
    )

    grid2 = (batch_size, NUM_QO_HEADS)
    _gqa_paged_decode_merge_kernel[grid2](
        mid_o,
        mid_lse,
        output,
        lse,
        mid_o.stride(0),
        mid_o.stride(1),
        mid_o.stride(2),
        mid_lse.stride(0),
        mid_lse.stride(1),
        output.stride(0),
        output.stride(1),
        lse.stride(0),
        lse.stride(1),
        NUM_SPLITS=num_splits,
        BLOCK_S=triton.next_power_of_2(num_splits),
        HEAD_D=HEAD_DIM,
        num_warps=4,
    )
    return output, lse


def run(*args, **kwargs):
    names = ["q", "k_cache", "v_cache", "kv_indptr", "kv_indices", "sm_scale"]
    params = {}
    for i, a in enumerate(args):
        if i >= len(names):
            raise TypeError("run() got too many positional arguments")
        params[names[i]] = a
    for k, v in kwargs.items():
        if k not in names:
            raise TypeError(f"run() got an unexpected keyword argument '{k}'")
        if k in params:
            raise TypeError(f"run() got multiple values for argument '{k}'")
        params[k] = v
    for n in names[:5]:
        if n not in params:
            raise TypeError(f"run() missing required argument '{n}'")

    q = params["q"]
    k_cache = params["k_cache"]
    v_cache = params["v_cache"]
    kv_indptr = params["kv_indptr"]
    kv_indices = params["kv_indices"]
    sm_scale = params.get("sm_scale", None)

    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(HEAD_DIM)
    elif isinstance(sm_scale, torch.Tensor):
        sm_scale = float(sm_scale.item())
    else:
        sm_scale = float(sm_scale)

    orig_device = q.device
    tensors = [q, k_cache, v_cache, kv_indptr, kv_indices]

    if not torch.cuda.is_available():
        if any(t.is_cuda for t in tensors):
            raise RuntimeError(
                "CUDA is not available, but some input tensors are on a CUDA device."
            )
        raise RuntimeError("CUDA is not available; this Triton kernel requires a GPU.")

    if q.is_cuda:
        target = q.device
    else:
        target = next((t.device for t in tensors if t.is_cuda), torch.device("cuda"))

    q_g, k_g, v_g, indptr_g, indices_g = [
        t if (t.is_cuda and t.device == target) else t.to(target) for t in tensors
    ]

    with torch.cuda.device(target):
        output, lse = _launch(q_g, k_g, v_g, indptr_g, indices_g, sm_scale)

    if output.device != orig_device:
        output = output.to(orig_device)
        lse = lse.to(orig_device)
    return output, lse
