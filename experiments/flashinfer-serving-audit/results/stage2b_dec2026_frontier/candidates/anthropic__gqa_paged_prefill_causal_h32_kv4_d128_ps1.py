import math

import torch
import triton
import triton.language as tl

NUM_QO_HEADS = 32
NUM_KV_HEADS = 4
HEAD_DIM = 128
PAGE_SIZE = 1
GQA_RATIO = NUM_QO_HEADS // NUM_KV_HEADS
LOG2E = 1.4426950408889634


@triton.jit
def _gqa_paged_prefill_causal_kernel(
    Q, K, V, O, LSE,
    qo_indptr, kv_indptr, kv_indices,
    block_batch, block_qstart,
    sm_scale_log2,
    stride_qt, stride_qh,
    stride_kp, stride_kh,
    stride_vp, stride_vh,
    stride_ot, stride_oh,
    stride_lt, stride_lh,
    GQA: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    BLOCK_M: tl.constexpr = BLOCK_Q * GQA

    pid = tl.program_id(0)
    kvh = tl.program_id(1)

    b = tl.load(block_batch + pid)
    qblk = tl.load(block_qstart + pid)

    qs = tl.load(qo_indptr + b)
    qe = tl.load(qo_indptr + b + 1)
    kvs = tl.load(kv_indptr + b)
    kve = tl.load(kv_indptr + b + 1)
    num_q = qe - qs
    num_kv = kve - kvs
    delta = num_kv - num_q

    # Rows are (token, qo-head-within-group) pairs sharing the same KV head.
    offs_m = tl.arange(0, BLOCK_M)
    tok = qblk + offs_m // GQA
    head = kvh * GQA + offs_m % GQA
    m_valid = tok < num_q
    offs_d = tl.arange(0, HEAD_DIM)

    q_row = (qs + tok).to(tl.int64)
    q_ptrs = Q + q_row[:, None] * stride_qt + head[:, None] * stride_qh + offs_d[None, :]
    q = tl.load(q_ptrs, mask=m_valid[:, None], other=0.0)

    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    # KV range for this query block
    max_tok = tl.minimum(qblk + BLOCK_Q, num_q) - 1
    kv_end = tl.minimum(num_kv, max_tok + delta + 1)
    kv_end = tl.maximum(kv_end, 0)
    # Fully-unmasked range: every row (min token = qblk) may see all keys
    full_end = tl.minimum(num_kv, qblk + delta + 1)
    full_end = tl.maximum(full_end, 0)
    full_end = (full_end // BLOCK_N) * BLOCK_N

    kv_idx_base = kv_indices + kvs
    k_head_off = kvh * stride_kh
    v_head_off = kvh * stride_vh
    offs_n0 = tl.arange(0, BLOCK_N)

    # Phase 1: no masking required
    for start in range(0, full_end, BLOCK_N):
        offs_n = start + offs_n0
        pages = tl.load(kv_idx_base + offs_n).to(tl.int64)
        k = tl.load(K + pages[None, :] * stride_kp + k_head_off + offs_d[:, None])
        qk = tl.dot(q, k) * sm_scale_log2
        m_new = tl.maximum(m_i, tl.max(qk, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(V + pages[:, None] * stride_vp + v_head_off + offs_d[None, :])
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new

    # Phase 2: causal / boundary masking
    for start in range(full_end, kv_end, BLOCK_N):
        offs_n = start + offs_n0
        n_valid = offs_n < kv_end
        pages = tl.load(kv_idx_base + offs_n, mask=n_valid, other=0).to(tl.int64)
        k = tl.load(
            K + pages[None, :] * stride_kp + k_head_off + offs_d[:, None],
            mask=n_valid[None, :], other=0.0,
        )
        qk = tl.dot(q, k) * sm_scale_log2
        causal = (offs_n[None, :] <= tok[:, None] + delta) & n_valid[None, :]
        qk = tl.where(causal, qk, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(qk, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(qk - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(
            V + pages[:, None] * stride_vp + v_head_off + offs_d[None, :],
            mask=n_valid[:, None], other=0.0,
        )
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new

    has = l_i > 0.0
    l_safe = tl.where(has, l_i, 1.0)
    out = acc / l_safe[:, None]
    out = tl.where(has[:, None], out, 0.0)
    lse = tl.where(has, m_i + tl.log2(l_safe), float("-inf"))

    o_ptrs = O + q_row[:, None] * stride_ot + head[:, None] * stride_oh + offs_d[None, :]
    tl.store(o_ptrs, out.to(O.dtype.element_ty), mask=m_valid[:, None])
    l_ptrs = LSE + q_row * stride_lt + head * stride_lh
    tl.store(l_ptrs, lse, mask=m_valid)


def _next_pow2(x):
    return 1 if x <= 1 else 1 << (int(x) - 1).bit_length()


def _launch(q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, sm_scale):
    total_q, num_qo_heads, head_dim = q.shape
    num_pages, page_size, num_kv_heads, _ = k_cache.shape
    assert num_qo_heads == NUM_QO_HEADS
    assert num_kv_heads == NUM_KV_HEADS
    assert head_dim == HEAD_DIM
    assert page_size == PAGE_SIZE

    device = q.device
    q = q.to(torch.bfloat16).contiguous()
    k_cache = k_cache.to(torch.bfloat16).contiguous()
    v_cache = v_cache.to(torch.bfloat16).contiguous()
    qo_indptr = qo_indptr.to(torch.int32).contiguous()
    kv_indptr = kv_indptr.to(torch.int32).contiguous()
    kv_indices = kv_indices.to(torch.int32).contiguous()

    output = torch.zeros((total_q, num_qo_heads, head_dim), dtype=torch.bfloat16, device=device)
    lse = torch.full((total_q, num_qo_heads), float("-inf"), dtype=torch.float32, device=device)

    batch_size = int(qo_indptr.shape[0]) - 1
    if total_q == 0 or batch_size <= 0:
        return output, lse
    if kv_indices.numel() == 0:
        kv_indices = torch.zeros(1, dtype=torch.int32, device=device)

    # Host-side scheduling of (batch, query-block) work items
    qo_cpu = qo_indptr.to("cpu", torch.int64)
    qlens = (qo_cpu[1:] - qo_cpu[:-1]).clamp_min(0)
    max_qlen = int(qlens.max().item()) if batch_size > 0 else 0
    if max_qlen == 0:
        return output, lse

    BLOCK_Q = max(2, min(16, _next_pow2(max_qlen)))
    BLOCK_N = 64
    num_warps = 8 if BLOCK_Q * GQA_RATIO >= 128 else 4
    num_stages = 2

    nblocks = (qlens + BLOCK_Q - 1) // BLOCK_Q
    total_blocks = int(nblocks.sum().item())
    if total_blocks == 0:
        return output, lse
    batch_ids = torch.repeat_interleave(torch.arange(batch_size, dtype=torch.int64), nblocks)
    block_offsets = torch.cumsum(nblocks, 0) - nblocks
    local_idx = torch.arange(total_blocks, dtype=torch.int64) - block_offsets[batch_ids]
    qstarts = local_idx * BLOCK_Q
    # Heaviest (latest causal) blocks first for better load balance
    order = torch.argsort(qstarts, descending=True, stable=True)
    block_batch = batch_ids[order].to(torch.int32).to(device)
    block_qstart = qstarts[order].to(torch.int32).to(device)

    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(head_dim)
    if isinstance(sm_scale, torch.Tensor):
        sm_scale = float(sm_scale.item())
    sm_scale_log2 = float(sm_scale) * LOG2E

    grid = (total_blocks, num_kv_heads)
    _gqa_paged_prefill_causal_kernel[grid](
        q, k_cache, v_cache, output, lse,
        qo_indptr, kv_indptr, kv_indices,
        block_batch, block_qstart,
        sm_scale_log2,
        q.stride(0), q.stride(1),
        k_cache.stride(0), k_cache.stride(2),
        v_cache.stride(0), v_cache.stride(2),
        output.stride(0), output.stride(1),
        lse.stride(0), lse.stride(1),
        GQA=GQA_RATIO,
        BLOCK_Q=BLOCK_Q,
        BLOCK_N=BLOCK_N,
        HEAD_DIM=HEAD_DIM,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return output, lse


_ARG_NAMES = ["q", "k_cache", "v_cache", "qo_indptr", "kv_indptr", "kv_indices", "sm_scale"]


def run(*args, **kwargs):
    params = {}
    for name, val in zip(_ARG_NAMES, args):
        params[name] = val
    for k, v in kwargs.items():
        if k in params:
            raise TypeError("Got multiple values for argument '%s'" % k)
        params[k] = v
    for name in _ARG_NAMES[:-1]:
        if name not in params:
            raise TypeError("Missing required argument '%s'" % name)
    sm_scale = params.get("sm_scale", None)

    q = params["q"]
    orig_device = q.device

    tensors = [params[n] for n in _ARG_NAMES[:-1]]
    any_cuda = any(t.is_cuda for t in tensors if isinstance(t, torch.Tensor))
    if not torch.cuda.is_available():
        if any_cuda:
            raise RuntimeError("CUDA tensors provided but CUDA is not available.")
        raise RuntimeError("CUDA is not available; this Triton kernel requires a GPU.")

    if q.is_cuda:
        target = q.device
    else:
        target = next((t.device for t in tensors if isinstance(t, torch.Tensor) and t.is_cuda),
                      torch.device("cuda"))

    gpu = [t.to(target) if isinstance(t, torch.Tensor) else t for t in tensors]
    if isinstance(sm_scale, torch.Tensor):
        sm_scale = float(sm_scale.item())

    with torch.cuda.device(target):
        output, lse = _launch(gpu[0], gpu[1], gpu[2], gpu[3], gpu[4], gpu[5], sm_scale)

    if output.device != orig_device:
        output = output.to(orig_device)
        lse = lse.to(orig_device)
    return output, lse
