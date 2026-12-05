import math

import torch
import triton
import triton.language as tl


# Number of query tokens handled per program. Each program processes all GQA_GROUP
# query heads that share one KV head, so the tile has BLOCK_M_TOK * GQA_GROUP rows.
BLOCK_M_TOK = 32
NUM_QO_HEADS = 32
NUM_KV_HEADS = 8
HEAD_DIM = 128
GQA_GROUP = NUM_QO_HEADS // NUM_KV_HEADS
LOG2E = 1.4426950408889634


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_N": 64}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_N": 64}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_N": 64}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_N": 32}, num_warps=4, num_stages=4),
        triton.Config({"BLOCK_N": 128}, num_warps=8, num_stages=2),
    ],
    key=["SEARCH_ITERS"],
)
@triton.jit
def _gqa_ragged_prefill_causal_kernel(
    Q, K, V, O, LSE,
    QO_INDPTR, KV_INDPTR, BLOCK_CUM,
    batch_size,
    qk_scale_log2,
    stride_qt, stride_qh,
    stride_kt, stride_kh,
    stride_vt, stride_vh,
    stride_ot, stride_oh,
    stride_lt, stride_lh,
    SEARCH_ITERS: tl.constexpr,
    BLOCK_M_TOK: tl.constexpr,
    GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    kvh = tl.program_id(1)

    # ---- Find which sequence this q-block belongs to (binary search over cumsum) ----
    lo = pid * 0
    hi = lo + batch_size
    for _ in range(SEARCH_ITERS):
        active = lo < hi
        mid = (lo + hi) // 2
        c = tl.load(BLOCK_CUM + mid, mask=active, other=0)
        go_left = c > pid
        hi = tl.where(active & go_left, mid, hi)
        lo = tl.where(active & (~go_left), mid + 1, lo)
    b = lo
    if b >= batch_size:
        return

    blk_base = tl.load(BLOCK_CUM + b - 1, mask=b > 0, other=0)
    local_blk = pid - blk_base

    q_start = tl.load(QO_INDPTR + b)
    q_end = tl.load(QO_INDPTR + b + 1)
    kv_start = tl.load(KV_INDPTR + b)
    kv_end = tl.load(KV_INDPTR + b + 1)
    q_len = q_end - q_start
    kv_len = kv_end - kv_start
    delta = kv_len - q_len

    m_start = local_blk * BLOCK_M_TOK

    BLOCK_ROWS: tl.constexpr = BLOCK_M_TOK * GROUP
    rows = tl.arange(0, BLOCK_ROWS)
    tok = m_start + rows // GROUP          # local q token index
    hsub = rows % GROUP
    head = kvh * GROUP + hsub              # qo head index
    row_valid = tok < q_len

    offs_d = tl.arange(0, HEAD_DIM)
    offs_n = tl.arange(0, BLOCK_N)

    q_tok_g = (q_start + tok).to(tl.int64)
    q_ptrs = Q + q_tok_g[:, None] * stride_qt + head[:, None] * stride_qh + offs_d[None, :]
    q = tl.load(q_ptrs, mask=row_valid[:, None], other=0.0)

    m_i = tl.full([BLOCK_ROWS], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_ROWS], dtype=tl.float32)
    acc = tl.zeros([BLOCK_ROWS, HEAD_DIM], dtype=tl.float32)

    # Causal limit per row: kv_idx < tok + 1 + delta
    row_limit = tok + 1 + delta

    # Fully unmasked range: every row in the tile can see all of these keys.
    full_lim = tl.minimum(kv_len, m_start + 1 + delta)
    full_lim = tl.maximum(full_lim, 0)
    full_end = (full_lim // BLOCK_N) * BLOCK_N
    # Total range needed by the last row of the tile.
    tot_end = tl.minimum(kv_len, m_start + BLOCK_M_TOK + delta)
    tot_end = tl.maximum(tot_end, 0)

    k_base = K + kvh * stride_kh
    v_base = V + kvh * stride_vh
    kv_start64 = kv_start.to(tl.int64)

    # ---- Phase 1: unmasked blocks ----
    for start_n in range(0, full_end, BLOCK_N):
        kv_idx = (kv_start64 + start_n + offs_n)
        k = tl.load(k_base + kv_idx[:, None] * stride_kt + offs_d[None, :])
        qk = tl.dot(q, tl.trans(k)) * qk_scale_log2
        m_new = tl.maximum(m_i, tl.max(qk, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(qk - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v = tl.load(v_base + kv_idx[:, None] * stride_vt + offs_d[None, :])
        acc = tl.dot(p.to(v.dtype), v, acc)
        m_i = m_new

    # ---- Phase 2: diagonal / boundary blocks with causal + length mask ----
    for start_n in range(full_end, tot_end, BLOCK_N):
        n_idx = start_n + offs_n
        n_valid = n_idx < kv_len
        kv_idx = kv_start64 + n_idx
        k = tl.load(k_base + kv_idx[:, None] * stride_kt + offs_d[None, :],
                    mask=n_valid[:, None], other=0.0)
        qk = tl.dot(q, tl.trans(k)) * qk_scale_log2
        allowed = (n_idx[None, :] < row_limit[:, None]) & n_valid[None, :]
        qk = tl.where(allowed, qk, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(qk, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(qk - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v = tl.load(v_base + kv_idx[:, None] * stride_vt + offs_d[None, :],
                    mask=n_valid[:, None], other=0.0)
        acc = tl.dot(p.to(v.dtype), v, acc)
        m_i = m_new

    has_any = l_i > 0.0
    l_safe = tl.where(has_any, l_i, 1.0)
    out = acc / l_safe[:, None]
    lse = tl.where(has_any, m_i + tl.log2(l_safe), float("-inf"))

    o_ptrs = O + q_tok_g[:, None] * stride_ot + head[:, None] * stride_oh + offs_d[None, :]
    tl.store(o_ptrs, out.to(O.dtype.element_ty), mask=row_valid[:, None])
    l_ptrs = LSE + q_tok_g * stride_lt + head * stride_lh
    tl.store(l_ptrs, lse, mask=row_valid)


def _launch(q, k, v, qo_indptr, kv_indptr, sm_scale):
    total_q, num_qo_heads, head_dim = q.shape
    total_kv, num_kv_heads, _ = k.shape
    assert num_qo_heads == NUM_QO_HEADS
    assert num_kv_heads == NUM_KV_HEADS
    assert head_dim == HEAD_DIM

    device = q.device
    output = torch.zeros((total_q, num_qo_heads, head_dim), dtype=torch.bfloat16, device=device)
    lse = torch.full((total_q, num_qo_heads), float("-inf"), dtype=torch.float32, device=device)

    batch_size = qo_indptr.shape[0] - 1
    if total_q == 0 or total_kv == 0 or batch_size <= 0:
        return output, lse

    q = q.to(torch.bfloat16).contiguous()
    k = k.to(torch.bfloat16).contiguous()
    v = v.to(torch.bfloat16).contiguous()
    qo_indptr = qo_indptr.to(torch.int32).contiguous()
    kv_indptr = kv_indptr.to(torch.int32).contiguous()

    q_lens = (qo_indptr[1:] - qo_indptr[:-1]).to(torch.int32)
    blocks_per_seq = torch.clamp((q_lens + BLOCK_M_TOK - 1) // BLOCK_M_TOK, min=0)
    block_cum = torch.cumsum(blocks_per_seq, dim=0).to(torch.int32).contiguous()

    # Upper bound on number of q-blocks (no host sync needed).
    num_blocks_ub = triton.cdiv(total_q, BLOCK_M_TOK) + batch_size
    search_iters = max(1, int(math.ceil(math.log2(batch_size + 1))) + 1)

    qk_scale_log2 = float(sm_scale) * LOG2E

    grid = (num_blocks_ub, num_kv_heads)
    _gqa_ragged_prefill_causal_kernel[grid](
        q, k, v, output, lse,
        qo_indptr, kv_indptr, block_cum,
        batch_size,
        qk_scale_log2,
        q.stride(0), q.stride(1),
        k.stride(0), k.stride(1),
        v.stride(0), v.stride(1),
        output.stride(0), output.stride(1),
        lse.stride(0), lse.stride(1),
        SEARCH_ITERS=search_iters,
        BLOCK_M_TOK=BLOCK_M_TOK,
        GROUP=GQA_GROUP,
        HEAD_DIM=HEAD_DIM,
    )
    return output, lse


def run(*args, **kwargs):
    names = ["q", "k", "v", "qo_indptr", "kv_indptr", "sm_scale"]
    params = {}
    for i, a in enumerate(args):
        if i >= len(names):
            raise TypeError("Too many positional arguments")
        params[names[i]] = a
    for key, val in kwargs.items():
        if key in params:
            raise TypeError("Got multiple values for argument '%s'" % key)
        params[key] = val
    for n in names[:5]:
        if n not in params:
            raise TypeError("Missing required argument '%s'" % n)

    q = params["q"]
    k = params["k"]
    v = params["v"]
    qo_indptr = params["qo_indptr"]
    kv_indptr = params["kv_indptr"]
    sm_scale = params.get("sm_scale", None)

    head_dim = q.shape[-1]
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(head_dim)
    if isinstance(sm_scale, torch.Tensor):
        sm_scale = float(sm_scale.detach().reshape(-1)[0].item())
    else:
        sm_scale = float(sm_scale)

    orig_device = q.device
    tensors = [q, k, v, qo_indptr, kv_indptr]

    if not torch.cuda.is_available():
        if any(t.is_cuda for t in tensors):
            raise RuntimeError("CUDA is not available but GPU tensors were provided.")
        raise RuntimeError("CUDA is not available; this Triton kernel requires a CUDA GPU.")

    if orig_device.type == "cuda":
        target = orig_device
    else:
        target = torch.device("cuda")

    q_g, k_g, v_g, qo_g, kv_g = [t.to(target) if t.device != target else t for t in tensors]

    with torch.cuda.device(target):
        output, lse = _launch(q_g, k_g, v_g, qo_g, kv_g, sm_scale)

    if orig_device != output.device:
        output = output.to(orig_device)
        lse = lse.to(orig_device)
    return output, lse
