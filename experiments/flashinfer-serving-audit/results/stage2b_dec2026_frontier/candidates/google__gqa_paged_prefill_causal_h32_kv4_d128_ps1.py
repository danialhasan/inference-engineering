import math
import torch
import triton
import triton.language as tl

LOG2E = 1.4426950408889634


@triton.jit
def _build_tile_indptr_kernel(
    QO_INDPTR,
    TILE_INDPTR,
    batch_size,
    BLOCK_Q: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_B)
    mask = offs < batch_size
    qs = tl.load(QO_INDPTR + offs, mask=mask, other=0)
    qe = tl.load(QO_INDPTR + offs + 1, mask=mask, other=0)
    q_len = tl.maximum(qe - qs, 0)
    n_blks = (q_len + BLOCK_Q - 1) // BLOCK_Q
    cum = tl.cumsum(n_blks, axis=0)
    tl.store(TILE_INDPTR + offs + 1, cum, mask=mask)
    tl.store(TILE_INDPTR + offs, tl.zeros([BLOCK_B], dtype=tl.int32), mask=offs == 0)


@triton.jit
def _gqa_attn_loop(
    q,
    acc,
    m_i,
    l_i,
    K_head,
    V_head,
    KV_INDICES,
    kvs_i64,
    q_start,
    q_pos,
    delta,
    lo,
    hi,
    qk_scale,
    stride_kp,
    stride_vp,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    offs_d = tl.arange(0, HEAD_DIM)
    offs_n_base = tl.arange(0, BLOCK_N)

    full_hi = tl.minimum(hi, q_start + delta + 1)
    n_full_blocks = tl.maximum(full_hi - lo, 0) // BLOCK_N
    unmasked_end = lo + n_full_blocks * BLOCK_N

    # Fast path: fully unmasked KV blocks with software pipelining
    for kv_start in range(lo, unmasked_end, BLOCK_N):
        offs_n = kv_start + offs_n_base
        page_ids = tl.load(KV_INDICES + kvs_i64 + offs_n).to(tl.int64)
        k = tl.load(K_head + page_ids[:, None] * stride_kp + offs_d[None, :])
        qk = tl.dot(q, tl.trans(k))
        m_ij = tl.maximum(m_i, tl.max(qk, 1) * qk_scale)
        p = tl.exp2(qk * qk_scale - m_ij[:, None])
        alpha = tl.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v = tl.load(V_head + page_ids[:, None] * stride_vp + offs_d[None, :])
        acc = tl.dot(p.to(tl.bfloat16), v, acc)
        m_i = m_ij

    # Tail path: causal and boundary masked KV blocks (at most 1-2 iterations)
    q_causal_bound = q_pos + delta
    for kv_start in tl.range(unmasked_end, hi, BLOCK_N, num_stages=1):
        offs_n = kv_start + offs_n_base
        kv_mask = offs_n < hi
        page_ids = tl.load(
            KV_INDICES + kvs_i64 + offs_n, mask=kv_mask, other=0
        ).to(tl.int64)
        k = tl.load(
            K_head + page_ids[:, None] * stride_kp + offs_d[None, :],
            mask=kv_mask[:, None],
            other=0.0,
        )
        qk = tl.dot(q, tl.trans(k)) * qk_scale
        causal_mask = kv_mask[None, :] & (offs_n[None, :] <= q_causal_bound[:, None])
        qk = tl.where(causal_mask, qk, float("-inf"))
        row_max = tl.max(qk, 1)
        m_ij = tl.maximum(m_i, row_max)
        valid_m = m_ij > float("-inf")
        safe_m_ij = tl.where(valid_m, m_ij, 0.0)
        p = tl.exp2(qk - safe_m_ij[:, None])
        alpha = tl.where(valid_m, tl.exp2(m_i - safe_m_ij), 1.0)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v = tl.load(
            V_head + page_ids[:, None] * stride_vp + offs_d[None, :],
            mask=kv_mask[:, None],
            other=0.0,
        )
        acc = tl.dot(p.to(tl.bfloat16), v, acc)
        m_i = m_ij

    return acc, m_i, l_i


@triton.jit
def _gqa_paged_prefill_body(
    Q,
    K_CACHE,
    V_CACHE,
    QO_INDPTR,
    KV_INDPTR,
    KV_INDICES,
    TILE_INDPTR,
    OUT,
    LSE,
    qk_scale,
    batch_size,
    stride_qt,
    stride_qh,
    stride_kp,
    stride_kh,
    stride_vp,
    stride_vh,
    stride_ot,
    stride_oh,
    stride_lt,
    stride_lh,
    kv_bucket,
    IS_SINGLE_BATCH: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    GQA_RATIO: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    pid_m = tl.program_id(0)
    h_kv = tl.program_id(1)

    if IS_SINGLE_BATCH:
        b = tl.full((), 0, dtype=tl.int32)
        qs = tl.load(QO_INDPTR)
        qe = tl.load(QO_INDPTR + 1)
        num_q_blks = tl.cdiv(tl.maximum(qe - qs, 0), BLOCK_Q)
        valid_tile = pid_m < num_q_blks
        q_block = num_q_blks - 1 - pid_m
    else:
        total_tiles = tl.load(TILE_INDPTR + batch_size)
        valid_tile = pid_m < total_tiles
        tile_id = tl.where(valid_tile, pid_m, 0)
        lo_b = tl.full((), 0, dtype=tl.int32)
        hi_b = tl.full((), 0, dtype=tl.int32) + batch_size
        while lo_b < hi_b:
            mid_b = (lo_b + hi_b) >> 1
            if tl.load(TILE_INDPTR + mid_b + 1) <= tile_id:
                lo_b = mid_b + 1
            else:
                hi_b = mid_b
        b = lo_b
        tile_end = tl.load(TILE_INDPTR + b + 1)
        q_block = tile_end - 1 - tile_id
        qs = tl.load(QO_INDPTR + b)
        qe = tl.load(QO_INDPTR + b + 1)

    if valid_tile:
        kvs = tl.load(KV_INDPTR + b)
        kve = tl.load(KV_INDPTR + b + 1)
        num_q = tl.maximum(qe - qs, 0)
        num_kv = tl.maximum(kve - kvs, 0)
        delta = num_kv - num_q

        offs_m = tl.arange(0, BLOCK_M)
        offs_q_rel = offs_m // GQA_RATIO
        offs_g = offs_m % GQA_RATIO
        offs_d = tl.arange(0, HEAD_DIM)

        q_start = q_block * BLOCK_Q
        q_pos = q_start + offs_q_rel
        q_mask = q_pos < num_q

        q_global_tok = (qs + q_pos).to(tl.int64)
        q_head = (h_kv * GQA_RATIO + offs_g).to(tl.int64)

        kv_limit = tl.maximum(0, tl.minimum(num_kv, q_start + BLOCK_Q + delta))

        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)

        if kv_limit > 0:
            q_ptrs = (
                Q
                + q_global_tok[:, None] * stride_qt
                + q_head[:, None] * stride_qh
                + offs_d[None, :]
            )
            q = tl.load(q_ptrs, mask=q_mask[:, None], other=0.0)

            K_head = K_CACHE + h_kv.to(tl.int64) * stride_kh
            V_head = V_CACHE + h_kv.to(tl.int64) * stride_vh
            kvs_i64 = kvs.to(tl.int64)

            acc, m_i, l_i = _gqa_attn_loop(
                q,
                acc,
                m_i,
                l_i,
                K_head,
                V_head,
                KV_INDICES,
                kvs_i64,
                q_start,
                q_pos,
                delta,
                0,
                kv_limit,
                qk_scale,
                stride_kp,
                stride_vp,
                BLOCK_N=BLOCK_N,
                HEAD_DIM=HEAD_DIM,
            )

        valid_l = l_i > 0.0
        safe_l = tl.where(valid_l, l_i, 1.0)
        inv_l = tl.where(valid_l, 1.0 / safe_l, 0.0)
        out = (acc * inv_l[:, None]).to(tl.bfloat16)
        lse = tl.where(valid_l, m_i + tl.log2(safe_l), float("-inf"))

        o_ptrs = (
            OUT
            + q_global_tok[:, None] * stride_ot
            + q_head[:, None] * stride_oh
            + offs_d[None, :]
        )
        tl.store(o_ptrs, out, mask=q_mask[:, None])

        lse_ptrs = LSE + q_global_tok * stride_lt + q_head * stride_lh
        tl.store(lse_ptrs, lse, mask=q_mask)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_N": 64}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_N": 64}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_N": 32}, num_warps=8, num_stages=3),
    ],
    key=["kv_bucket"],
)
@triton.jit
def _gqa_paged_prefill_kernel_m128(
    Q,
    K_CACHE,
    V_CACHE,
    QO_INDPTR,
    KV_INDPTR,
    KV_INDICES,
    TILE_INDPTR,
    OUT,
    LSE,
    qk_scale,
    batch_size,
    stride_qt,
    stride_qh,
    stride_kp,
    stride_kh,
    stride_vp,
    stride_vh,
    stride_ot,
    stride_oh,
    stride_lt,
    stride_lh,
    kv_bucket,
    IS_SINGLE_BATCH: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    GQA_RATIO: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    _gqa_paged_prefill_body(
        Q,
        K_CACHE,
        V_CACHE,
        QO_INDPTR,
        KV_INDPTR,
        KV_INDICES,
        TILE_INDPTR,
        OUT,
        LSE,
        qk_scale,
        batch_size,
        stride_qt,
        stride_qh,
        stride_kp,
        stride_kh,
        stride_vp,
        stride_vh,
        stride_ot,
        stride_oh,
        stride_lt,
        stride_lh,
        kv_bucket,
        IS_SINGLE_BATCH=IS_SINGLE_BATCH,
        BLOCK_Q=BLOCK_Q,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        GQA_RATIO=GQA_RATIO,
        HEAD_DIM=HEAD_DIM,
    )


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 64}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_N": 32}, num_warps=4, num_stages=3),
    ],
    key=["BLOCK_Q", "kv_bucket"],
)
@triton.jit
def _gqa_paged_prefill_kernel_small(
    Q,
    K_CACHE,
    V_CACHE,
    QO_INDPTR,
    KV_INDPTR,
    KV_INDICES,
    TILE_INDPTR,
    OUT,
    LSE,
    qk_scale,
    batch_size,
    stride_qt,
    stride_qh,
    stride_kp,
    stride_kh,
    stride_vp,
    stride_vh,
    stride_ot,
    stride_oh,
    stride_lt,
    stride_lh,
    kv_bucket,
    IS_SINGLE_BATCH: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    GQA_RATIO: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    _gqa_paged_prefill_body(
        Q,
        K_CACHE,
        V_CACHE,
        QO_INDPTR,
        KV_INDPTR,
        KV_INDICES,
        TILE_INDPTR,
        OUT,
        LSE,
        qk_scale,
        batch_size,
        stride_qt,
        stride_qh,
        stride_kp,
        stride_kh,
        stride_vp,
        stride_vh,
        stride_ot,
        stride_oh,
        stride_lt,
        stride_lh,
        kv_bucket,
        IS_SINGLE_BATCH=IS_SINGLE_BATCH,
        BLOCK_Q=BLOCK_Q,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        GQA_RATIO=GQA_RATIO,
        HEAD_DIM=HEAD_DIM,
    )


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 64}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_N": 32}, num_warps=4, num_stages=3),
    ],
    key=["BLOCK_Q", "kv_bucket"],
)
@triton.jit
def _gqa_paged_prefill_splitkv_kernel(
    Q,
    K_CACHE,
    V_CACHE,
    QO_INDPTR,
    KV_INDPTR,
    KV_INDICES,
    TILE_INDPTR,
    MID_O,
    MID_LSE,
    qk_scale,
    batch_size,
    num_splits,
    stride_qt,
    stride_qh,
    stride_kp,
    stride_kh,
    stride_vp,
    stride_vh,
    stride_mo_q,
    stride_mo_h,
    stride_mo_s,
    stride_ml_q,
    stride_ml_h,
    kv_bucket,
    IS_SINGLE_BATCH: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    GQA_RATIO: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    pid_m = tl.program_id(0)
    h_kv = tl.program_id(1)
    split_id = tl.program_id(2)

    if IS_SINGLE_BATCH:
        b = tl.full((), 0, dtype=tl.int32)
        qs = tl.load(QO_INDPTR)
        qe = tl.load(QO_INDPTR + 1)
        num_q_blks = tl.cdiv(tl.maximum(qe - qs, 0), BLOCK_Q)
        valid_tile = pid_m < num_q_blks
        q_block = num_q_blks - 1 - pid_m
    else:
        total_tiles = tl.load(TILE_INDPTR + batch_size)
        valid_tile = pid_m < total_tiles
        tile_id = tl.where(valid_tile, pid_m, 0)
        lo_b = tl.full((), 0, dtype=tl.int32)
        hi_b = tl.full((), 0, dtype=tl.int32) + batch_size
        while lo_b < hi_b:
            mid_b = (lo_b + hi_b) >> 1
            if tl.load(TILE_INDPTR + mid_b + 1) <= tile_id:
                lo_b = mid_b + 1
            else:
                hi_b = mid_b
        b = lo_b
        tile_end = tl.load(TILE_INDPTR + b + 1)
        q_block = tile_end - 1 - tile_id
        qs = tl.load(QO_INDPTR + b)
        qe = tl.load(QO_INDPTR + b + 1)

    if valid_tile:
        kvs = tl.load(KV_INDPTR + b)
        kve = tl.load(KV_INDPTR + b + 1)
        num_q = tl.maximum(qe - qs, 0)
        num_kv = tl.maximum(kve - kvs, 0)
        delta = num_kv - num_q

        offs_m = tl.arange(0, BLOCK_M)
        offs_q_rel = offs_m // GQA_RATIO
        offs_g = offs_m % GQA_RATIO
        offs_d = tl.arange(0, HEAD_DIM)

        q_start = q_block * BLOCK_Q
        q_pos = q_start + offs_q_rel
        q_mask = q_pos < num_q

        q_global_tok = (qs + q_pos).to(tl.int64)
        q_head = (h_kv * GQA_RATIO + offs_g).to(tl.int64)

        kv_limit = tl.maximum(0, tl.minimum(num_kv, q_start + BLOCK_Q + delta))
        num_kv_blocks = tl.cdiv(kv_limit, BLOCK_N)
        blocks_per_split = tl.cdiv(num_kv_blocks, num_splits)
        split_lo = split_id * blocks_per_split * BLOCK_N
        split_hi = tl.minimum(kv_limit, (split_id + 1) * blocks_per_split * BLOCK_N)

        ml_ptrs = (
            MID_LSE
            + q_global_tok * stride_ml_q
            + q_head * stride_ml_h
            + split_id
        )

        if split_lo < split_hi:
            q_ptrs = (
                Q
                + q_global_tok[:, None] * stride_qt
                + q_head[:, None] * stride_qh
                + offs_d[None, :]
            )
            q = tl.load(q_ptrs, mask=q_mask[:, None], other=0.0)

            acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
            m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
            l_i = tl.zeros([BLOCK_M], dtype=tl.float32)

            K_head = K_CACHE + h_kv.to(tl.int64) * stride_kh
            V_head = V_CACHE + h_kv.to(tl.int64) * stride_vh
            kvs_i64 = kvs.to(tl.int64)

            acc, m_i, l_i = _gqa_attn_loop(
                q,
                acc,
                m_i,
                l_i,
                K_head,
                V_head,
                KV_INDICES,
                kvs_i64,
                q_start,
                q_pos,
                delta,
                split_lo,
                split_hi,
                qk_scale,
                stride_kp,
                stride_vp,
                BLOCK_N=BLOCK_N,
                HEAD_DIM=HEAD_DIM,
            )

            valid_l = l_i > 0.0
            safe_l = tl.where(valid_l, l_i, 1.0)
            inv_l = tl.where(valid_l, 1.0 / safe_l, 0.0)
            mid_out = acc * inv_l[:, None]
            mid_lse = tl.where(valid_l, m_i + tl.log2(safe_l), float("-inf"))

            mo_ptrs = (
                MID_O
                + q_global_tok[:, None] * stride_mo_q
                + q_head[:, None] * stride_mo_h
                + split_id.to(tl.int64) * stride_mo_s
                + offs_d[None, :]
            )
            tl.store(mo_ptrs, mid_out, mask=q_mask[:, None])
            tl.store(ml_ptrs, mid_lse, mask=q_mask)
        else:
            tl.store(
                ml_ptrs,
                tl.full([BLOCK_M], float("-inf"), dtype=tl.float32),
                mask=q_mask,
            )


@triton.jit
def _splitkv_reduce_kernel(
    MID_O,
    MID_LSE,
    OUT,
    LSE,
    num_splits,
    stride_mo_q,
    stride_mo_h,
    stride_mo_s,
    stride_ml_q,
    stride_ml_h,
    stride_ot,
    stride_oh,
    stride_lt,
    stride_lh,
    BLOCK_S: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    q_idx = tl.program_id(0).to(tl.int64)
    h_idx = tl.program_id(1).to(tl.int64)

    offs_s = tl.arange(0, BLOCK_S)
    offs_d = tl.arange(0, HEAD_DIM)
    s_mask = offs_s < num_splits

    lse_s = tl.load(
        MID_LSE + q_idx * stride_ml_q + h_idx * stride_ml_h + offs_s,
        mask=s_mask,
        other=float("-inf"),
    )
    max_lse = tl.max(lse_s, axis=0)
    has_valid = max_lse > float("-inf")
    safe_max = tl.where(has_valid, max_lse, 0.0)
    valid_s = s_mask & (lse_s > float("-inf"))
    w_s = tl.where(valid_s, tl.exp2(lse_s - safe_max), 0.0)
    sum_w = tl.sum(w_s, axis=0)

    safe_sum_w = tl.where(has_valid, sum_w, 1.0)
    final_lse = tl.where(has_valid, max_lse + tl.log2(safe_sum_w), float("-inf"))

    mo_ptrs = (
        MID_O
        + q_idx * stride_mo_q
        + h_idx * stride_mo_h
        + offs_s[:, None].to(tl.int64) * stride_mo_s
        + offs_d[None, :]
    )
    mo = tl.load(mo_ptrs, mask=valid_s[:, None], other=0.0)
    acc = tl.sum(mo * w_s[:, None], axis=0)
    inv_sum_w = tl.where(has_valid, 1.0 / safe_sum_w, 0.0)
    out = (acc * inv_sum_w).to(tl.bfloat16)

    tl.store(OUT + q_idx * stride_ot + h_idx * stride_oh + offs_d, out)
    tl.store(LSE + q_idx * stride_lt + h_idx * stride_lh, final_lse)


def _build_tile_indptr(qo_indptr, batch_size, block_q, device):
    if batch_size <= 1:
        return qo_indptr
    tile_indptr = torch.empty((batch_size + 1,), dtype=torch.int32, device=device)
    if batch_size <= 4096:
        block_b = triton.next_power_of_2(batch_size)
        _build_tile_indptr_kernel[(1,)](
            qo_indptr,
            tile_indptr,
            batch_size,
            BLOCK_Q=block_q,
            BLOCK_B=block_b,
            num_warps=1 if block_b <= 256 else 4,
        )
    else:
        q_lens = (qo_indptr[1:] - qo_indptr[:-1]).clamp_min_(0)
        n_blks = (q_lens + (block_q - 1)) // block_q
        tile_indptr[0] = 0
        torch.cumsum(n_blks, dim=0, dtype=torch.int32, out=tile_indptr[1:])
    return tile_indptr


def _move_to_gpu(tensor, gpu_device):
    if tensor.device == gpu_device:
        return tensor
    if gpu_device.index is None:
        return tensor.cuda()
    return tensor.to(gpu_device)


def run(
    q,
    k_cache,
    v_cache,
    qo_indptr,
    kv_indptr,
    kv_indices,
    sm_scale=None,
):
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required to run the Triton gqa_paged_prefill_causal kernel, "
            "but torch.cuda.is_available() is False."
        )

    orig_device = q.device
    if q.is_cuda:
        gpu_device = q.device
    elif k_cache.is_cuda:
        gpu_device = k_cache.device
    elif v_cache.is_cuda:
        gpu_device = v_cache.device
    elif qo_indptr.is_cuda:
        gpu_device = qo_indptr.device
    elif kv_indptr.is_cuda:
        gpu_device = kv_indptr.device
    elif kv_indices.is_cuda:
        gpu_device = kv_indices.device
    else:
        gpu_device = torch.device("cuda")

    total_q, num_qo_heads, head_dim = q.shape
    num_pages, page_size, num_kv_heads, k_head_dim = k_cache.shape
    batch_size = int(qo_indptr.shape[0]) - 1

    assert num_qo_heads == 32, f"Expected num_qo_heads=32, got {num_qo_heads}"
    assert num_kv_heads == 4, f"Expected num_kv_heads=4, got {num_kv_heads}"
    assert head_dim == 128, f"Expected head_dim=128, got {head_dim}"
    assert k_head_dim == 128, f"Expected k_cache head_dim=128, got {k_head_dim}"
    assert page_size == 1, f"Expected page_size=1, got {page_size}"

    if sm_scale is None:
        sm_scale_val = 1.0 / math.sqrt(128.0)
    elif isinstance(sm_scale, torch.Tensor):
        sm_scale_val = float(sm_scale.item())
    else:
        sm_scale_val = float(sm_scale)

    if total_q == 0 or batch_size <= 0:
        output = torch.zeros(
            (total_q, num_qo_heads, head_dim),
            dtype=torch.bfloat16,
            device=orig_device,
        )
        lse = torch.full(
            (total_q, num_qo_heads),
            float("-inf"),
            dtype=torch.float32,
            device=orig_device,
        )
        return output, lse

    q_gpu = _move_to_gpu(q, gpu_device)
    k_gpu = _move_to_gpu(k_cache, gpu_device)
    v_gpu = _move_to_gpu(v_cache, gpu_device)
    qo_indptr_gpu = _move_to_gpu(qo_indptr, gpu_device)
    kv_indptr_gpu = _move_to_gpu(kv_indptr, gpu_device)
    kv_indices_gpu = _move_to_gpu(kv_indices, gpu_device)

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

    if qo_indptr_gpu.dtype != torch.int32 or not qo_indptr_gpu.is_contiguous():
        qo_indptr_gpu = qo_indptr_gpu.to(torch.int32).contiguous()
    if kv_indptr_gpu.dtype != torch.int32 or not kv_indptr_gpu.is_contiguous():
        kv_indptr_gpu = kv_indptr_gpu.to(torch.int32).contiguous()
    if kv_indices_gpu.dtype != torch.int32 or not kv_indices_gpu.is_contiguous():
        kv_indices_gpu = kv_indices_gpu.to(torch.int32).contiguous()

    with torch.cuda.device(gpu_device):
        output_gpu = torch.empty(
            (total_q, num_qo_heads, head_dim),
            dtype=torch.bfloat16,
            device=gpu_device,
        )
        lse_gpu = torch.empty(
            (total_q, num_qo_heads),
            dtype=torch.float32,
            device=gpu_device,
        )

        num_kv_indices = int(kv_indices_gpu.shape[0])
        avg_q = total_q / batch_size
        avg_kv = num_kv_indices // batch_size
        kv_bucket = triton.next_power_of_2(min(max(avg_kv, 64), 16384))
        qk_scale = sm_scale_val * LOG2E

        if avg_q <= 2.0:
            block_q = 2
        elif avg_q <= 4.0:
            block_q = 4
        elif avg_q <= 8.0 or total_q < 768:
            block_q = 8
        else:
            block_q = 16

        block_m = block_q * 8

        if batch_size == 1:
            max_q_tiles = (total_q + block_q - 1) // block_q
            is_single_batch = True
            tile_indptr_gpu = qo_indptr_gpu
        else:
            max_q_tiles = (total_q + batch_size * (block_q - 1)) // block_q
            is_single_batch = False
            tile_indptr_gpu = _build_tile_indptr(
                qo_indptr_gpu, batch_size, block_q, gpu_device
            )

        base_ctas = max_q_tiles * 4
        num_splits = 1
        if base_ctas < 108 and avg_kv >= 512:
            max_splits_by_kv = avg_kv // 256
            max_splits_by_mem = max(1, 4096 // max(total_q, 1))
            desired_splits = (216 + base_ctas - 1) // base_ctas
            num_splits = min(desired_splits, max_splits_by_kv, max_splits_by_mem, 64)

        if num_splits > 1:
            mid_o = torch.empty(
                (total_q, num_qo_heads, num_splits, head_dim),
                dtype=torch.float32,
                device=gpu_device,
            )
            mid_lse = torch.empty(
                (total_q, num_qo_heads, num_splits),
                dtype=torch.float32,
                device=gpu_device,
            )

            grid_split = (max_q_tiles, 4, num_splits)
            _gqa_paged_prefill_splitkv_kernel[grid_split](
                q_gpu,
                k_gpu,
                v_gpu,
                qo_indptr_gpu,
                kv_indptr_gpu,
                kv_indices_gpu,
                tile_indptr_gpu,
                mid_o,
                mid_lse,
                qk_scale,
                batch_size,
                num_splits,
                q_gpu.stride(0),
                q_gpu.stride(1),
                k_gpu.stride(0),
                k_gpu.stride(2),
                v_gpu.stride(0),
                v_gpu.stride(2),
                mid_o.stride(0),
                mid_o.stride(1),
                mid_o.stride(2),
                mid_lse.stride(0),
                mid_lse.stride(1),
                kv_bucket,
                IS_SINGLE_BATCH=is_single_batch,
                BLOCK_Q=block_q,
                BLOCK_M=block_m,
                GQA_RATIO=8,
                HEAD_DIM=128,
            )

            block_s = triton.next_power_of_2(num_splits)
            grid_reduce = (total_q, num_qo_heads)
            _splitkv_reduce_kernel[grid_reduce](
                mid_o,
                mid_lse,
                output_gpu,
                lse_gpu,
                num_splits,
                mid_o.stride(0),
                mid_o.stride(1),
                mid_o.stride(2),
                mid_lse.stride(0),
                mid_lse.stride(1),
                output_gpu.stride(0),
                output_gpu.stride(1),
                lse_gpu.stride(0),
                lse_gpu.stride(1),
                BLOCK_S=block_s,
                HEAD_DIM=128,
                num_warps=4,
            )
        else:
            grid = (max_q_tiles, 4)
            kernel = (
                _gqa_paged_prefill_kernel_m128
                if block_q == 16
                else _gqa_paged_prefill_kernel_small
            )
            kernel[grid](
                q_gpu,
                k_gpu,
                v_gpu,
                qo_indptr_gpu,
                kv_indptr_gpu,
                kv_indices_gpu,
                tile_indptr_gpu,
                output_gpu,
                lse_gpu,
                qk_scale,
                batch_size,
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
                kv_bucket,
                IS_SINGLE_BATCH=is_single_batch,
                BLOCK_Q=block_q,
                BLOCK_M=block_m,
                GQA_RATIO=8,
                HEAD_DIM=128,
            )

    if output_gpu.device != orig_device:
        return output_gpu.to(orig_device), lse_gpu.to(orig_device)
    return output_gpu, lse_gpu
