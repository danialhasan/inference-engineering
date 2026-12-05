import math

import torch
import triton
import triton.language as tl


NUM_QO_HEADS = 16
HEAD_DIM_CKV = 512
HEAD_DIM_KPE = 64
PAGE_SIZE = 1

LOG2E = 1.4426950408889634

# A100 tuning
_A100_NUM_SMS = 108
_BLOCK_N = 32
_STAGE1_WARPS = 8
_STAGE1_STAGES = 2
_MAX_SPLITS = 32
_MIN_TOKENS_PER_SPLIT = 64


@triton.jit
def _mla_decode_split_kernel(
    QN, QP, CKV, KPE,
    KV_INDPTR, KV_INDICES,
    O_PART, LSE_PART,
    OUT, LSE,
    sm_scale_log2,
    num_splits,
    stride_qn_b, stride_qn_h,
    stride_qp_b, stride_qp_h,
    stride_ckv_p, stride_kpe_p,
    stride_op_b, stride_op_h, stride_op_s,
    stride_lp_b, stride_lp_h,
    stride_o_b, stride_o_h,
    stride_l_b,
    H: tl.constexpr,
    D_CKV: tl.constexpr,
    D_KPE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    DIRECT: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_s = tl.program_id(1)

    kv_beg = tl.load(KV_INDPTR + pid_b)
    kv_end = tl.load(KV_INDPTR + pid_b + 1)
    kv_len = kv_end - kv_beg

    # Split the sequence into num_splits chunks (aligned to BLOCK_N)
    chunk = tl.cdiv(kv_len, num_splits)
    chunk = tl.cdiv(chunk, BLOCK_N) * BLOCK_N
    s_beg = kv_beg + pid_s * chunk
    s_end = tl.minimum(s_beg + chunk, kv_end)

    offs_h = tl.arange(0, H)
    offs_c = tl.arange(0, D_CKV)
    offs_p = tl.arange(0, D_KPE)
    offs_n0 = tl.arange(0, BLOCK_N)

    qn = tl.load(QN + pid_b * stride_qn_b + offs_h[:, None] * stride_qn_h + offs_c[None, :])
    qp = tl.load(QP + pid_b * stride_qp_b + offs_h[:, None] * stride_qp_h + offs_p[None, :])

    m_i = tl.full([H], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([H], dtype=tl.float32)
    acc = tl.zeros([H, D_CKV], dtype=tl.float32)

    for start in range(s_beg, s_end, BLOCK_N):
        offs_n = start + offs_n0
        mask_n = offs_n < s_end
        page = tl.load(KV_INDICES + offs_n, mask=mask_n, other=0).to(tl.int64)

        kc = tl.load(
            CKV + page[:, None] * stride_ckv_p + offs_c[None, :],
            mask=mask_n[:, None],
            other=0.0,
        )
        kp = tl.load(
            KPE + page[:, None] * stride_kpe_p + offs_p[None, :],
            mask=mask_n[:, None],
            other=0.0,
        )

        qk = tl.dot(qn, tl.trans(kc))
        qk += tl.dot(qp, tl.trans(kp))
        qk = qk * sm_scale_log2
        qk = tl.where(mask_n[None, :], qk, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(qk, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(kc.dtype), kc)
        m_i = m_new

    has = l_i > 0.0
    l_safe = tl.where(has, l_i, 1.0)
    out = acc / l_safe[:, None]
    out = tl.where(has[:, None], out, 0.0)
    lse = tl.where(has, m_i + tl.log2(l_safe), float("-inf"))

    if DIRECT:
        tl.store(
            OUT + pid_b * stride_o_b + offs_h[:, None] * stride_o_h + offs_c[None, :],
            out.to(OUT.dtype.element_ty),
        )
        tl.store(LSE + pid_b * stride_l_b + offs_h, lse)
    else:
        tl.store(
            O_PART + pid_b * stride_op_b + offs_h[:, None] * stride_op_h
            + pid_s * stride_op_s + offs_c[None, :],
            out,
        )
        tl.store(LSE_PART + pid_b * stride_lp_b + offs_h * stride_lp_h + pid_s, lse)


@triton.jit
def _mla_decode_combine_kernel(
    O_PART, LSE_PART,
    OUT, LSE,
    num_splits,
    stride_op_b, stride_op_h, stride_op_s,
    stride_lp_b, stride_lp_h,
    stride_o_b, stride_o_h,
    stride_l_b,
    D_CKV: tl.constexpr,
    S_PAD: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)

    offs_s = tl.arange(0, S_PAD)
    mask_s = offs_s < num_splits
    lse_s = tl.load(
        LSE_PART + pid_b * stride_lp_b + pid_h * stride_lp_h + offs_s,
        mask=mask_s,
        other=float("-inf"),
    )
    m = tl.max(lse_s, 0)
    m_safe = tl.where(m == float("-inf"), 0.0, m)

    offs_c = tl.arange(0, D_CKV)
    acc = tl.zeros([D_CKV], dtype=tl.float32)
    denom = 0.0
    base = O_PART + pid_b * stride_op_b + pid_h * stride_op_h
    for s in range(0, num_splits):
        ls = tl.load(LSE_PART + pid_b * stride_lp_b + pid_h * stride_lp_h + s)
        w = tl.exp2(ls - m_safe)
        o = tl.load(base + s * stride_op_s + offs_c)
        acc += w * o
        denom += w

    has = denom > 0.0
    d_safe = tl.where(has, denom, 1.0)
    out = tl.where(has, acc / d_safe, 0.0)
    lse = tl.where(has, m_safe + tl.log2(d_safe), float("-inf"))

    tl.store(OUT + pid_b * stride_o_b + pid_h * stride_o_h + offs_c, out.to(OUT.dtype.element_ty))
    tl.store(LSE + pid_b * stride_l_b + pid_h, lse)


def _choose_num_splits(batch_size, num_kv_indices):
    if batch_size <= 0:
        return 1
    target_ctas = 2 * _A100_NUM_SMS
    splits = max(1, min(_MAX_SPLITS, triton.cdiv(target_ctas, batch_size)))
    avg_len = num_kv_indices / batch_size
    max_by_len = max(1, int(math.ceil(avg_len / _MIN_TOKENS_PER_SPLIT)))
    return max(1, min(splits, max_by_len))


def _mla_paged_decode_gpu(q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices, sm_scale):
    batch_size, num_qo_heads, head_dim_ckv = q_nope.shape
    head_dim_kpe = q_pe.shape[-1]
    page_size = ckv_cache.shape[1]

    assert num_qo_heads == NUM_QO_HEADS
    assert head_dim_ckv == HEAD_DIM_CKV
    assert head_dim_kpe == HEAD_DIM_KPE
    assert page_size == PAGE_SIZE
    assert kv_indptr.shape[0] == batch_size + 1

    device = q_nope.device
    q_nope = q_nope.to(torch.bfloat16).contiguous()
    q_pe = q_pe.to(torch.bfloat16).contiguous()
    ckv = ckv_cache.to(torch.bfloat16).reshape(ckv_cache.shape[0], head_dim_ckv).contiguous()
    kpe = kpe_cache.to(torch.bfloat16).reshape(kpe_cache.shape[0], head_dim_kpe).contiguous()
    kv_indptr = kv_indptr.to(torch.int32).contiguous()
    kv_indices = kv_indices.to(torch.int32).contiguous()
    if kv_indices.numel() == 0:
        kv_indices = torch.zeros(1, dtype=torch.int32, device=device)

    output = torch.empty((batch_size, num_qo_heads, head_dim_ckv), dtype=torch.bfloat16, device=device)
    lse = torch.empty((batch_size, num_qo_heads), dtype=torch.float32, device=device)

    if batch_size == 0:
        return output, lse

    sm_scale_log2 = float(sm_scale) * LOG2E
    num_splits = _choose_num_splits(batch_size, int(kv_indices.shape[0]))
    direct = num_splits == 1

    if direct:
        o_part = output
        lse_part = lse
        sop_b, sop_h, sop_s = 0, 0, 0
        slp_b, slp_h = 0, 0
    else:
        o_part = torch.empty(
            (batch_size, num_qo_heads, num_splits, head_dim_ckv), dtype=torch.float32, device=device
        )
        lse_part = torch.empty((batch_size, num_qo_heads, num_splits), dtype=torch.float32, device=device)
        sop_b, sop_h, sop_s = o_part.stride(0), o_part.stride(1), o_part.stride(2)
        slp_b, slp_h = lse_part.stride(0), lse_part.stride(1)

    grid1 = (batch_size, num_splits)
    _mla_decode_split_kernel[grid1](
        q_nope, q_pe, ckv, kpe,
        kv_indptr, kv_indices,
        o_part, lse_part,
        output, lse,
        sm_scale_log2,
        num_splits,
        q_nope.stride(0), q_nope.stride(1),
        q_pe.stride(0), q_pe.stride(1),
        ckv.stride(0), kpe.stride(0),
        sop_b, sop_h, sop_s,
        slp_b, slp_h,
        output.stride(0), output.stride(1),
        lse.stride(0),
        H=NUM_QO_HEADS,
        D_CKV=HEAD_DIM_CKV,
        D_KPE=HEAD_DIM_KPE,
        BLOCK_N=_BLOCK_N,
        DIRECT=direct,
        num_warps=_STAGE1_WARPS,
        num_stages=_STAGE1_STAGES,
    )

    if not direct:
        s_pad = max(2, triton.next_power_of_2(num_splits))
        grid2 = (batch_size, num_qo_heads)
        _mla_decode_combine_kernel[grid2](
            o_part, lse_part,
            output, lse,
            num_splits,
            sop_b, sop_h, sop_s,
            slp_b, slp_h,
            output.stride(0), output.stride(1),
            lse.stride(0),
            D_CKV=HEAD_DIM_CKV,
            S_PAD=s_pad,
            num_warps=4,
            num_stages=2,
        )

    return output, lse


_ARG_NAMES = ["q_nope", "q_pe", "ckv_cache", "kpe_cache", "kv_indptr", "kv_indices", "sm_scale"]


def run(*args, **kwargs):
    params = {}
    for i, a in enumerate(args):
        if i >= len(_ARG_NAMES):
            raise TypeError("run() got too many positional arguments")
        params[_ARG_NAMES[i]] = a
    for k, v in kwargs.items():
        if k not in _ARG_NAMES:
            raise TypeError("run() got an unexpected keyword argument '%s'" % k)
        if k in params:
            raise TypeError("run() got multiple values for argument '%s'" % k)
        params[k] = v
    if "sm_scale" not in params:
        params["sm_scale"] = 1.0 / math.sqrt(128 + 64)
    for name in _ARG_NAMES[:-1]:
        if name not in params:
            raise TypeError("run() missing required argument '%s'" % name)

    tensor_names = _ARG_NAMES[:-1]
    orig_device = params["q_nope"].device

    any_cuda = any(isinstance(params[n], torch.Tensor) and params[n].is_cuda for n in tensor_names)
    if not torch.cuda.is_available():
        if any_cuda:
            raise RuntimeError("CUDA is not available but GPU tensors were provided.")
        raise RuntimeError("CUDA is not available; this Triton kernel requires a CUDA GPU.")

    if orig_device.type == "cuda":
        target = orig_device
    else:
        target = None
        for n in tensor_names:
            t = params[n]
            if isinstance(t, torch.Tensor) and t.is_cuda:
                target = t.device
                break
        if target is None:
            target = torch.device("cuda")

    gpu = {}
    for n in tensor_names:
        t = params[n]
        if not isinstance(t, torch.Tensor):
            t = torch.as_tensor(t)
        gpu[n] = t.to(target) if t.device != target else t

    sm_scale = params["sm_scale"]
    if isinstance(sm_scale, torch.Tensor):
        sm_scale = float(sm_scale.detach().reshape(-1)[0].item())
    else:
        sm_scale = float(sm_scale)

    with torch.cuda.device(target):
        output, lse = _mla_paged_decode_gpu(
            gpu["q_nope"], gpu["q_pe"], gpu["ckv_cache"], gpu["kpe_cache"],
            gpu["kv_indptr"], gpu["kv_indices"], sm_scale,
        )

    if output.device != orig_device:
        output = output.to(orig_device)
        lse = lse.to(orig_device)
    return output, lse
