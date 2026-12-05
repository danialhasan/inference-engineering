import math
import torch
import triton
import triton.language as tl


def _prune_fwd_configs(configs, named_args, **kwargs):
    block_m = named_args.get("BLOCK_M", 64)
    pruned = []
    for cfg in configs:
        block_n = cfg.kwargs["BLOCK_N"]
        num_warps = cfg.num_warps
        num_stages = cfg.num_stages
        if block_m == 128:
            if num_warps != 8:
                continue
            if block_n == 64 and num_stages > 3:
                continue
        elif block_m == 64:
            if num_warps == 8 and block_n == 32:
                continue
            if block_n == 64 and num_stages > 3:
                continue
        else:
            if num_warps != 4:
                continue
        pruned.append(cfg)
    return pruned if pruned else [configs[0]]


def _prune_splitkv_configs(configs, named_args, **kwargs):
    block_m = named_args.get("BLOCK_M", 32)
    pruned = []
    for cfg in configs:
        block_n = cfg.kwargs["BLOCK_N"]
        if block_m >= 64 and block_n >= 128:
            continue
        pruned.append(cfg)
    return pruned if pruned else [configs[0]]


_FWD_CONFIGS = [
    triton.Config({"BLOCK_N": 64}, num_warps=8, num_stages=3),
    triton.Config({"BLOCK_N": 64}, num_warps=8, num_stages=2),
    triton.Config({"BLOCK_N": 32}, num_warps=8, num_stages=3),
    triton.Config({"BLOCK_N": 64}, num_warps=4, num_stages=3),
    triton.Config({"BLOCK_N": 64}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK_N": 32}, num_warps=4, num_stages=3),
    triton.Config({"BLOCK_N": 32}, num_warps=4, num_stages=4),
]


_SPLITKV_CONFIGS = [
    triton.Config({"BLOCK_N": 64}, num_warps=4, num_stages=3),
    triton.Config({"BLOCK_N": 64}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK_N": 128}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK_N": 32}, num_warps=4, num_stages=3),
]


@triton.jit
def _compute_tile_indptr_kernel(
    QO_INDPTR,
    TILE_INDPTR,
    B,
    BLOCK_M_TOKENS: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_B)
    mask = offs < B
    q_start = tl.load(QO_INDPTR + offs, mask=mask, other=0)
    q_end = tl.load(QO_INDPTR + offs + 1, mask=mask, other=0)
    q_len = tl.maximum(q_end - q_start, 0)
    tiles = (q_len + BLOCK_M_TOKENS - 1) // BLOCK_M_TOKENS
    tiles = tl.where(mask, tiles, 0)
    tile_end = tl.cumsum(tiles, axis=0)
    tl.store(TILE_INDPTR + offs, tile_end, mask=mask)


@triton.autotune(
    configs=_FWD_CONFIGS,
    key=["KV_BUCKET", "BLOCK_M", "IS_SINGLE_SEQ"],
    prune_configs_by={"early_config_prune": _prune_fwd_configs},
)
@triton.jit
def _gqa_ragged_prefill_fwd_kernel(
    Q,
    K,
    V,
    O,
    LSE,
    QO_INDPTR,
    KV_INDPTR,
    TILE_INDPTR,
    qk_scale,
    stride_qt,
    stride_qh,
    stride_qd,
    stride_kt,
    stride_kh,
    stride_kd,
    stride_vt,
    stride_vh,
    stride_vd,
    stride_ot,
    stride_oh,
    stride_od,
    stride_lt,
    stride_lh,
    B,
    KV_BUCKET,
    HEAD_DIM: tl.constexpr,
    GQA_RATIO: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_SINGLE_SEQ: tl.constexpr,
):
    BLOCK_M_TOKENS: tl.constexpr = BLOCK_M // GQA_RATIO

    pid_m = tl.program_id(0)
    kv_head = tl.program_id(1)

    if IS_SINGLE_SEQ:
        q_start = tl.load(QO_INDPTR)
        q_end = tl.load(QO_INDPTR + 1)
        kv_start = tl.load(KV_INDPTR)
        kv_end = tl.load(KV_INDPTR + 1)
        num_q = q_end - q_start
        num_kv = kv_end - kv_start
        if num_q <= 0:
            return
        seq_tiles = (num_q + BLOCK_M_TOKENS - 1) // BLOCK_M_TOKENS
        if pid_m >= seq_tiles:
            return
        q_tile_idx = (seq_tiles - 1) - pid_m
    else:
        total_tiles = tl.load(TILE_INDPTR + B - 1)
        if pid_m >= total_tiles:
            return
        lo = pid_m * 0
        hi = B - 1
        while lo < hi:
            mid = (lo + hi) >> 1
            val = tl.load(TILE_INDPTR + mid)
            if val <= pid_m:
                lo = mid + 1
            else:
                hi = mid
        batch_idx = lo
        prev_tiles = tl.load(TILE_INDPTR + batch_idx - 1, mask=batch_idx > 0, other=0)
        cur_tiles = tl.load(TILE_INDPTR + batch_idx)
        seq_tiles = cur_tiles - prev_tiles
        q_tile_idx = (seq_tiles - 1) - (pid_m - prev_tiles)

        q_start = tl.load(QO_INDPTR + batch_idx)
        q_end = tl.load(QO_INDPTR + batch_idx + 1)
        kv_start = tl.load(KV_INDPTR + batch_idx)
        kv_end = tl.load(KV_INDPTR + batch_idx + 1)
        num_q = q_end - q_start
        num_kv = kv_end - kv_start
        if num_q <= 0:
            return

    q_tile_start = q_tile_idx * BLOCK_M_TOKENS
    q_tile_end = tl.minimum(q_tile_start + BLOCK_M_TOKENS, num_q)

    offs_m = tl.arange(0, BLOCK_M)
    offs_tok = offs_m >> 2
    offs_gqa = offs_m & 3
    offs_d = tl.arange(0, HEAD_DIM).to(tl.int64)

    q_local_tok = q_tile_start + offs_tok
    q_valid_mask = q_local_tok < num_q
    q_global_tok = q_start.to(tl.int64) + q_local_tok.to(tl.int64)
    q_head = (kv_head * GQA_RATIO + offs_gqa).to(tl.int64)

    o_ptrs = (
        O
        + q_global_tok[:, None] * stride_ot
        + q_head[:, None] * stride_oh
        + offs_d[None, :] * stride_od
    )
    lse_ptrs = LSE + q_global_tok * stride_lt + q_head * stride_lh

    if num_kv <= 0:
        tl.store(
            o_ptrs,
            tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.bfloat16),
            mask=q_valid_mask[:, None],
        )
        tl.store(
            lse_ptrs,
            tl.full([BLOCK_M], float("-inf"), dtype=tl.float32),
            mask=q_valid_mask,
        )
        return

    delta = num_kv - num_q
    kv_hi = tl.minimum(q_tile_end + delta, num_kv)
    if kv_hi <= 0:
        tl.store(
            o_ptrs,
            tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.bfloat16),
            mask=q_valid_mask[:, None],
        )
        tl.store(
            lse_ptrs,
            tl.full([BLOCK_M], float("-inf"), dtype=tl.float32),
            mask=q_valid_mask,
        )
        return

    q_ptrs = (
        Q
        + q_global_tok[:, None] * stride_qt
        + q_head[:, None] * stride_qh
        + offs_d[None, :] * stride_qd
    )
    q = tl.load(q_ptrs, mask=q_valid_mask[:, None], other=0.0)

    k_base = K + kv_start.to(tl.int64) * stride_kt + kv_head.to(tl.int64) * stride_kh
    v_base = V + kv_start.to(tl.int64) * stride_vt + kv_head.to(tl.int64) * stride_vh

    k_block_ptr = tl.make_block_ptr(
        base=k_base,
        shape=(HEAD_DIM, num_kv),
        strides=(stride_kd, stride_kt),
        offsets=(0, 0),
        block_shape=(HEAD_DIM, BLOCK_N),
        order=(0, 1),
    )
    v_block_ptr = tl.make_block_ptr(
        base=v_base,
        shape=(num_kv, HEAD_DIM),
        strides=(stride_vt, stride_vd),
        offsets=(0, 0),
        block_shape=(BLOCK_N, HEAD_DIM),
        order=(1, 0),
    )

    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    min_kv_limit = q_tile_start + 1 + delta
    lo_masked = (tl.maximum(min_kv_limit, 0) // BLOCK_N) * BLOCK_N
    lo_masked = tl.minimum(lo_masked, kv_hi)

    for start_n in range(0, lo_masked, BLOCK_N):
        k = tl.load(k_block_ptr)
        qk = tl.dot(q, k)
        m_ij = tl.maximum(m_i, tl.max(qk, 1) * qk_scale)
        p = tl.math.exp2(qk * qk_scale - m_ij[:, None])
        l_ij = tl.sum(p, 1)
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + l_ij
        acc = acc * alpha[:, None]
        v = tl.load(v_block_ptr)
        acc = tl.dot(p.to(tl.bfloat16), v, acc)
        m_i = m_ij
        k_block_ptr = tl.advance(k_block_ptr, (0, BLOCK_N))
        v_block_ptr = tl.advance(v_block_ptr, (BLOCK_N, 0))

    q_pos_causal = tl.minimum(q_local_tok, num_q - 1) + delta
    offs_n_base = tl.arange(0, BLOCK_N)
    for start_n in range(lo_masked, kv_hi, BLOCK_N):
        k = tl.load(k_block_ptr, boundary_check=(1,), padding_option="zero")
        qk = tl.dot(q, k) * qk_scale
        offs_n = start_n + offs_n_base
        qk = tl.where(offs_n[None, :] <= q_pos_causal[:, None], qk, float("-inf"))
        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        m_ij_safe = tl.where(m_ij == float("-inf"), 0.0, m_ij)
        p = tl.math.exp2(qk - m_ij_safe[:, None])
        l_ij = tl.sum(p, 1)
        alpha = tl.math.exp2(m_i - m_ij_safe)
        l_i = l_i * alpha + l_ij
        acc = acc * alpha[:, None]
        v = tl.load(v_block_ptr, boundary_check=(0,), padding_option="zero")
        acc = tl.dot(p.to(tl.bfloat16), v, acc)
        m_i = m_ij
        k_block_ptr = tl.advance(k_block_ptr, (0, BLOCK_N))
        v_block_ptr = tl.advance(v_block_ptr, (BLOCK_N, 0))

    has_attn = l_i > 0.0
    l_i_safe = tl.where(has_attn, l_i, 1.0)
    inv_l = tl.where(has_attn, 1.0 / l_i_safe, 0.0)
    out = (acc * inv_l[:, None]).to(tl.bfloat16)
    lse = tl.where(has_attn, m_i + tl.math.log2(l_i_safe), float("-inf"))

    tl.store(o_ptrs, out, mask=q_valid_mask[:, None])
    tl.store(lse_ptrs, lse, mask=q_valid_mask)


@triton.autotune(
    configs=_SPLITKV_CONFIGS,
    key=["KV_BUCKET", "BLOCK_M", "IS_SINGLE_SEQ"],
    prune_configs_by={"early_config_prune": _prune_splitkv_configs},
)
@triton.jit
def _gqa_ragged_prefill_splitkv_kernel(
    Q,
    K,
    V,
    PARTIAL_O,
    PARTIAL_LSE,
    QO_INDPTR,
    KV_INDPTR,
    TILE_INDPTR,
    qk_scale,
    stride_qt,
    stride_qh,
    stride_qd,
    stride_kt,
    stride_kh,
    stride_kd,
    stride_vt,
    stride_vh,
    stride_vd,
    stride_po_s,
    stride_po_t,
    stride_po_h,
    stride_po_d,
    stride_pl_s,
    stride_pl_t,
    stride_pl_h,
    B,
    NUM_SPLITS,
    KV_BUCKET,
    HEAD_DIM: tl.constexpr,
    GQA_RATIO: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_SINGLE_SEQ: tl.constexpr,
):
    BLOCK_M_TOKENS: tl.constexpr = BLOCK_M // GQA_RATIO

    pid_s = tl.program_id(0)
    pid_m = tl.program_id(1)
    kv_head = tl.program_id(2)

    if IS_SINGLE_SEQ:
        q_start = tl.load(QO_INDPTR)
        q_end = tl.load(QO_INDPTR + 1)
        kv_start = tl.load(KV_INDPTR)
        kv_end = tl.load(KV_INDPTR + 1)
        num_q = q_end - q_start
        num_kv = kv_end - kv_start
        if num_q <= 0:
            return
        seq_tiles = (num_q + BLOCK_M_TOKENS - 1) // BLOCK_M_TOKENS
        if pid_m >= seq_tiles:
            return
        q_tile_idx = (seq_tiles - 1) - pid_m
    else:
        total_tiles = tl.load(TILE_INDPTR + B - 1)
        if pid_m >= total_tiles:
            return
        lo = pid_m * 0
        hi = B - 1
        while lo < hi:
            mid = (lo + hi) >> 1
            val = tl.load(TILE_INDPTR + mid)
            if val <= pid_m:
                lo = mid + 1
            else:
                hi = mid
        batch_idx = lo
        prev_tiles = tl.load(TILE_INDPTR + batch_idx - 1, mask=batch_idx > 0, other=0)
        cur_tiles = tl.load(TILE_INDPTR + batch_idx)
        seq_tiles = cur_tiles - prev_tiles
        q_tile_idx = (seq_tiles - 1) - (pid_m - prev_tiles)

        q_start = tl.load(QO_INDPTR + batch_idx)
        q_end = tl.load(QO_INDPTR + batch_idx + 1)
        kv_start = tl.load(KV_INDPTR + batch_idx)
        kv_end = tl.load(KV_INDPTR + batch_idx + 1)
        num_q = q_end - q_start
        num_kv = kv_end - kv_start
        if num_q <= 0:
            return

    q_tile_start = q_tile_idx * BLOCK_M_TOKENS
    q_tile_end = tl.minimum(q_tile_start + BLOCK_M_TOKENS, num_q)

    offs_m = tl.arange(0, BLOCK_M)
    offs_tok = offs_m >> 2
    offs_gqa = offs_m & 3
    offs_d = tl.arange(0, HEAD_DIM).to(tl.int64)

    q_local_tok = q_tile_start + offs_tok
    q_valid_mask = q_local_tok < num_q
    q_global_tok = q_start.to(tl.int64) + q_local_tok.to(tl.int64)
    q_head = (kv_head * GQA_RATIO + offs_gqa).to(tl.int64)

    plse_ptrs = (
        PARTIAL_LSE
        + pid_s.to(tl.int64) * stride_pl_s
        + q_global_tok * stride_pl_t
        + q_head * stride_pl_h
    )

    if num_kv <= 0:
        tl.store(
            plse_ptrs,
            tl.full([BLOCK_M], float("-inf"), dtype=tl.float32),
            mask=q_valid_mask,
        )
        return

    delta = num_kv - num_q
    kv_hi = tl.minimum(q_tile_end + delta, num_kv)
    if kv_hi <= 0:
        tl.store(
            plse_ptrs,
            tl.full([BLOCK_M], float("-inf"), dtype=tl.float32),
            mask=q_valid_mask,
        )
        return

    num_kv_blocks = (kv_hi + BLOCK_N - 1) // BLOCK_N
    blocks_per_split = (num_kv_blocks + NUM_SPLITS - 1) // NUM_SPLITS
    split_block_start = pid_s * blocks_per_split
    split_block_end = tl.minimum(split_block_start + blocks_per_split, num_kv_blocks)
    kv_split_start = split_block_start * BLOCK_N
    kv_split_end = tl.minimum(split_block_end * BLOCK_N, kv_hi)

    if kv_split_start >= kv_split_end:
        tl.store(
            plse_ptrs,
            tl.full([BLOCK_M], float("-inf"), dtype=tl.float32),
            mask=q_valid_mask,
        )
        return

    q_ptrs = (
        Q
        + q_global_tok[:, None] * stride_qt
        + q_head[:, None] * stride_qh
        + offs_d[None, :] * stride_qd
    )
    q = tl.load(q_ptrs, mask=q_valid_mask[:, None], other=0.0)

    k_base = K + kv_start.to(tl.int64) * stride_kt + kv_head.to(tl.int64) * stride_kh
    v_base = V + kv_start.to(tl.int64) * stride_vt + kv_head.to(tl.int64) * stride_vh

    k_block_ptr = tl.make_block_ptr(
        base=k_base,
        shape=(HEAD_DIM, num_kv),
        strides=(stride_kd, stride_kt),
        offsets=(0, kv_split_start),
        block_shape=(HEAD_DIM, BLOCK_N),
        order=(0, 1),
    )
    v_block_ptr = tl.make_block_ptr(
        base=v_base,
        shape=(num_kv, HEAD_DIM),
        strides=(stride_vt, stride_vd),
        offsets=(kv_split_start, 0),
        block_shape=(BLOCK_N, HEAD_DIM),
        order=(1, 0),
    )

    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    min_kv_limit = q_tile_start + 1 + delta
    lo_masked = (tl.maximum(min_kv_limit, 0) // BLOCK_N) * BLOCK_N
    full_end = tl.maximum(kv_split_start, tl.minimum(lo_masked, kv_split_end))

    for start_n in range(kv_split_start, full_end, BLOCK_N):
        k = tl.load(k_block_ptr)
        qk = tl.dot(q, k)
        m_ij = tl.maximum(m_i, tl.max(qk, 1) * qk_scale)
        p = tl.math.exp2(qk * qk_scale - m_ij[:, None])
        l_ij = tl.sum(p, 1)
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + l_ij
        acc = acc * alpha[:, None]
        v = tl.load(v_block_ptr)
        acc = tl.dot(p.to(tl.bfloat16), v, acc)
        m_i = m_ij
        k_block_ptr = tl.advance(k_block_ptr, (0, BLOCK_N))
        v_block_ptr = tl.advance(v_block_ptr, (BLOCK_N, 0))

    q_pos_causal = tl.minimum(q_local_tok, num_q - 1) + delta
    offs_n_base = tl.arange(0, BLOCK_N)
    for start_n in range(full_end, kv_split_end, BLOCK_N):
        k = tl.load(k_block_ptr, boundary_check=(1,), padding_option="zero")
        qk = tl.dot(q, k) * qk_scale
        offs_n = start_n + offs_n_base
        qk = tl.where(offs_n[None, :] <= q_pos_causal[:, None], qk, float("-inf"))
        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        m_ij_safe = tl.where(m_ij == float("-inf"), 0.0, m_ij)
        p = tl.math.exp2(qk - m_ij_safe[:, None])
        l_ij = tl.sum(p, 1)
        alpha = tl.math.exp2(m_i - m_ij_safe)
        l_i = l_i * alpha + l_ij
        acc = acc * alpha[:, None]
        v = tl.load(v_block_ptr, boundary_check=(0,), padding_option="zero")
        acc = tl.dot(p.to(tl.bfloat16), v, acc)
        m_i = m_ij
        k_block_ptr = tl.advance(k_block_ptr, (0, BLOCK_N))
        v_block_ptr = tl.advance(v_block_ptr, (BLOCK_N, 0))

    has_attn = l_i > 0.0
    l_i_safe = tl.where(has_attn, l_i, 1.0)
    inv_l = tl.where(has_attn, 1.0 / l_i_safe, 0.0)
    out = acc * inv_l[:, None]
    lse = tl.where(has_attn, m_i + tl.math.log2(l_i_safe), float("-inf"))

    po_ptrs = (
        PARTIAL_O
        + pid_s.to(tl.int64) * stride_po_s
        + q_global_tok[:, None] * stride_po_t
        + q_head[:, None] * stride_po_h
        + offs_d[None, :] * stride_po_d
    )
    tl.store(po_ptrs, out, mask=q_valid_mask[:, None])
    tl.store(plse_ptrs, lse, mask=q_valid_mask)


@triton.jit
def _gqa_splitkv_reduce_kernel(
    PARTIAL_O,
    PARTIAL_LSE,
    O,
    LSE,
    stride_po_s,
    stride_po_t,
    stride_po_h,
    stride_po_d,
    stride_pl_s,
    stride_pl_t,
    stride_pl_h,
    stride_ot,
    stride_oh,
    stride_od,
    stride_lt,
    stride_lh,
    NUM_SPLITS: tl.constexpr,
    BLOCK_S: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    q_tok = tl.program_id(0).to(tl.int64)
    q_head = tl.program_id(1).to(tl.int64)
    offs_s = tl.arange(0, BLOCK_S)
    offs_d = tl.arange(0, HEAD_DIM).to(tl.int64)
    s_mask = offs_s < NUM_SPLITS

    pl_ptrs = (
        PARTIAL_LSE
        + offs_s.to(tl.int64) * stride_pl_s
        + q_tok * stride_pl_t
        + q_head * stride_pl_h
    )
    lse_s = tl.load(pl_ptrs, mask=s_mask, other=float("-inf"))

    lse_max = tl.max(lse_s, axis=0)
    has_attn = lse_max > float("-inf")
    lse_max_safe = tl.where(has_attn, lse_max, 0.0)

    valid_s = s_mask & (lse_s > float("-inf"))
    weights = tl.where(valid_s, tl.math.exp2(lse_s - lse_max_safe), 0.0)
    w_sum = tl.sum(weights, axis=0)
    w_sum_safe = tl.where(has_attn, w_sum, 1.0)
    norm_weights = weights / w_sum_safe

    po_ptrs = (
        PARTIAL_O
        + offs_s[:, None].to(tl.int64) * stride_po_s
        + q_tok * stride_po_t
        + q_head * stride_po_h
        + offs_d[None, :] * stride_po_d
    )
    out_s = tl.load(po_ptrs, mask=valid_s[:, None], other=0.0)
    out = tl.sum(out_s * norm_weights[:, None], axis=0).to(tl.bfloat16)
    lse = tl.where(has_attn, lse_max_safe + tl.math.log2(w_sum_safe), float("-inf"))

    o_ptrs = O + q_tok * stride_ot + q_head * stride_oh + offs_d * stride_od
    tl.store(o_ptrs, out)
    tl.store(LSE + q_tok * stride_lt + q_head * stride_lh, lse)


@torch.no_grad()
def run(q, k, v, qo_indptr, kv_indptr, sm_scale=None):
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available; a CUDA-capable GPU is required to run this Triton kernel."
        )

    total_q, num_qo_heads, head_dim = q.shape
    total_kv, num_kv_heads, kv_head_dim = k.shape
    len_indptr = qo_indptr.shape[0]

    assert num_qo_heads == 32, f"Expected num_qo_heads=32, got {num_qo_heads}"
    assert num_kv_heads == 8, f"Expected num_kv_heads=8, got {num_kv_heads}"
    assert head_dim == 128 and kv_head_dim == 128, (
        f"Expected head_dim=128, got {head_dim} and {kv_head_dim}"
    )

    orig_device = q.device
    batch_size = len_indptr - 1

    if total_q == 0 or batch_size <= 0 or total_kv == 0:
        output = torch.zeros(
            (total_q, num_qo_heads, head_dim), dtype=torch.bfloat16, device=orig_device
        )
        lse = torch.full(
            (total_q, num_qo_heads), float("-inf"), dtype=torch.float32, device=orig_device
        )
        return output, lse

    if sm_scale is None:
        sm_scale_val = 1.0 / math.sqrt(128.0)
    elif isinstance(sm_scale, torch.Tensor):
        sm_scale_val = float(sm_scale.item())
    else:
        sm_scale_val = float(sm_scale)

    qk_scale = sm_scale_val * 1.4426950408889634
    target_device = orig_device if orig_device.type == "cuda" else torch.device("cuda")

    if q.device != target_device:
        q = q.cuda() if target_device.index is None else q.to(target_device)
    if k.device != target_device:
        k = k.cuda() if target_device.index is None else k.to(target_device)
    if v.device != target_device:
        v = v.cuda() if target_device.index is None else v.to(target_device)
    if qo_indptr.device != target_device:
        qo_indptr = (
            qo_indptr.cuda() if target_device.index is None else qo_indptr.to(target_device)
        )
    if kv_indptr.device != target_device:
        kv_indptr = (
            kv_indptr.cuda() if target_device.index is None else kv_indptr.to(target_device)
        )

    if q.dtype != torch.bfloat16:
        q = q.to(torch.bfloat16)
    if k.dtype != torch.bfloat16:
        k = k.to(torch.bfloat16)
    if v.dtype != torch.bfloat16:
        v = v.to(torch.bfloat16)
    if qo_indptr.dtype != torch.int32:
        qo_indptr = qo_indptr.to(torch.int32)
    if kv_indptr.dtype != torch.int32:
        kv_indptr = kv_indptr.to(torch.int32)

    if q.stride(-1) != 1:
        q = q.contiguous()
    if k.stride(-1) != 1:
        k = k.contiguous()
    if v.stride(-1) != 1:
        v = v.contiguous()
    if not qo_indptr.is_contiguous():
        qo_indptr = qo_indptr.contiguous()
    if not kv_indptr.is_contiguous():
        kv_indptr = kv_indptr.contiguous()

    gqa_ratio = 4
    avg_q = total_q / batch_size
    if avg_q <= 4.0:
        block_m = 16
    elif avg_q <= 12.0:
        block_m = 32
    elif avg_q <= 24.0 or total_q < 432:
        block_m = 64
    else:
        block_m = 128

    block_m_tokens = block_m // gqa_ratio
    is_single_seq = batch_size == 1

    avg_kv = max(1, total_kv // batch_size)
    if avg_kv <= 128:
        kv_bucket = 128
    elif avg_kv <= 512:
        kv_bucket = 512
    elif avg_kv <= 2048:
        kv_bucket = 2048
    else:
        kv_bucket = 8192

    with torch.cuda.device(target_device):
        output = torch.empty(
            (total_q, num_qo_heads, head_dim), dtype=torch.bfloat16, device=target_device
        )
        lse = torch.empty(
            (total_q, num_qo_heads), dtype=torch.float32, device=target_device
        )

        if is_single_seq:
            max_possible_tiles = (total_q + block_m_tokens - 1) // block_m_tokens
            tile_indptr = qo_indptr
        else:
            max_possible_tiles = (
                total_q + batch_size * (block_m_tokens - 1)
            ) // block_m_tokens
            if batch_size <= 2048:
                tile_indptr = torch.empty(
                    (batch_size,), dtype=torch.int32, device=target_device
                )
                block_b = triton.next_power_of_2(batch_size)
                _compute_tile_indptr_kernel[(1,)](
                    qo_indptr,
                    tile_indptr,
                    batch_size,
                    BLOCK_M_TOKENS=block_m_tokens,
                    BLOCK_B=block_b,
                    num_warps=4 if block_b <= 1024 else 8,
                )
            else:
                q_lens = (qo_indptr[1:] - qo_indptr[:-1]).clamp_min_(0)
                tiles_per_seq = (q_lens + block_m_tokens - 1) // block_m_tokens
                tile_indptr = torch.cumsum(tiles_per_seq, dim=0, dtype=torch.int32)

        est_ctas = max_possible_tiles * num_kv_heads
        num_splits = 1
        if est_ctas < 64 and avg_kv >= 512 and total_q <= 512:
            target_splits = (108 + est_ctas - 1) // est_ctas
            max_splits_by_kv = avg_kv // 256
            num_splits = min(target_splits, max_splits_by_kv, 16)

        if num_splits >= 2:
            partial_o = torch.empty(
                (num_splits, total_q, num_qo_heads, head_dim),
                dtype=torch.float32,
                device=target_device,
            )
            partial_lse = torch.empty(
                (num_splits, total_q, num_qo_heads),
                dtype=torch.float32,
                device=target_device,
            )
            split_grid = (num_splits, max_possible_tiles, num_kv_heads)
            _gqa_ragged_prefill_splitkv_kernel[split_grid](
                q,
                k,
                v,
                partial_o,
                partial_lse,
                qo_indptr,
                kv_indptr,
                tile_indptr,
                qk_scale,
                q.stride(0),
                q.stride(1),
                q.stride(2),
                k.stride(0),
                k.stride(1),
                k.stride(2),
                v.stride(0),
                v.stride(1),
                v.stride(2),
                partial_o.stride(0),
                partial_o.stride(1),
                partial_o.stride(2),
                partial_o.stride(3),
                partial_lse.stride(0),
                partial_lse.stride(1),
                partial_lse.stride(2),
                batch_size,
                num_splits,
                kv_bucket,
                HEAD_DIM=128,
                GQA_RATIO=4,
                BLOCK_M=block_m,
                IS_SINGLE_SEQ=is_single_seq,
            )
            block_s = triton.next_power_of_2(num_splits)
            _gqa_splitkv_reduce_kernel[(total_q, num_qo_heads)](
                partial_o,
                partial_lse,
                output,
                lse,
                partial_o.stride(0),
                partial_o.stride(1),
                partial_o.stride(2),
                partial_o.stride(3),
                partial_lse.stride(0),
                partial_lse.stride(1),
                partial_lse.stride(2),
                output.stride(0),
                output.stride(1),
                output.stride(2),
                lse.stride(0),
                lse.stride(1),
                NUM_SPLITS=num_splits,
                BLOCK_S=block_s,
                HEAD_DIM=128,
                num_warps=4,
            )
        else:
            fwd_grid = (max_possible_tiles, num_kv_heads)
            _gqa_ragged_prefill_fwd_kernel[fwd_grid](
                q,
                k,
                v,
                output,
                lse,
                qo_indptr,
                kv_indptr,
                tile_indptr,
                qk_scale,
                q.stride(0),
                q.stride(1),
                q.stride(2),
                k.stride(0),
                k.stride(1),
                k.stride(2),
                v.stride(0),
                v.stride(1),
                v.stride(2),
                output.stride(0),
                output.stride(1),
                output.stride(2),
                lse.stride(0),
                lse.stride(1),
                batch_size,
                kv_bucket,
                HEAD_DIM=128,
                GQA_RATIO=4,
                BLOCK_M=block_m,
                IS_SINGLE_SEQ=is_single_seq,
            )

    if orig_device != target_device:
        output = output.to(orig_device)
        lse = lse.to(orig_device)

    return output, lse
