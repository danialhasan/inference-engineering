import math
import torch
import triton
import triton.language as tl

_NUM_QO_HEADS = 16
_HEAD_DIM_CKV = 512
_HEAD_DIM_KPE = 64
_PAGE_SIZE = 1
_SPLIT_UNIT = 32
_RCP_LN2 = 1.4426950408889634

_SM_COUNT_CACHE = {}

_STAGE1_AUTOTUNE_CONFIGS = [
    triton.Config({"BLOCK_N": 16}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK_N": 16}, num_warps=4, num_stages=3),
    triton.Config({"BLOCK_N": 32}, num_warps=4, num_stages=1),
    triton.Config({"BLOCK_N": 32}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK_N": 32}, num_warps=8, num_stages=2),
    triton.Config({"BLOCK_N": 32}, num_warps=4, num_stages=3),
    triton.Config({"BLOCK_N": 64}, num_warps=8, num_stages=1),
]


def _get_sm_count(device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    sm_count = _SM_COUNT_CACHE.get(idx)
    if sm_count is None:
        sm_count = torch.cuda.get_device_properties(idx).multi_processor_count
        _SM_COUNT_CACHE[idx] = sm_count
    return sm_count


def _select_num_kv_splits(batch_size: int, avg_kv_len: int, num_sms: int) -> int:
    if batch_size <= 0 or avg_kv_len <= _SPLIT_UNIT:
        return 1

    max_by_len = max(1, (avg_kv_len + _SPLIT_UNIT - 1) // _SPLIT_UNIT)
    if batch_size >= num_sms:
        max_splits = min(max_by_len, 8)
    else:
        max_splits = min(
            max_by_len,
            max(num_sms, 64),
            max(1, (4 * num_sms + batch_size - 1) // batch_size),
        )

    if max_splits <= 1:
        return 1

    best_s = 1
    waves_1 = (batch_size + num_sms - 1) // num_sms
    best_cost = waves_1 * (avg_kv_len + 16.0)

    for s in range(2, max_splits + 1):
        raw_chunk = (avg_kv_len + s - 1) // s
        chunk = ((raw_chunk + _SPLIT_UNIT - 1) // _SPLIT_UNIT) * _SPLIT_UNIT
        active_s = (avg_kv_len + chunk - 1) // chunk
        if active_s < s:
            continue
        total_ctas = batch_size * s
        waves = (total_ctas + num_sms - 1) // num_sms
        stage1_cost = waves * (chunk + 16.0)
        stage2_cost = 40.0 + (56.0 * total_ctas) / num_sms
        cost = stage1_cost + stage2_cost
        if cost < best_cost:
            best_cost = cost
            best_s = s

    return best_s


def _ensure_cuda(t: torch.Tensor, cuda_device: torch.device) -> torch.Tensor:
    if t.device == cuda_device:
        return t
    if t.device.type == "cpu" and cuda_device.index is None:
        return t.cuda()
    return t.to(cuda_device)


@triton.autotune(
    configs=_STAGE1_AUTOTUNE_CONFIGS,
    key=["split_len_bucket"],
)
@triton.jit
def _mla_decode_single_split_kernel(
    q_nope_ptr,
    q_pe_ptr,
    ckv_cache_ptr,
    kpe_cache_ptr,
    kv_indptr_ptr,
    kv_indices_ptr,
    output_ptr,
    lse_ptr,
    qk_scale,
    stride_qn_b,
    stride_qn_h,
    stride_qp_b,
    stride_qp_h,
    stride_ckv_p,
    stride_kpe_p,
    split_len_bucket,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM_CKV: tl.constexpr,
    HEAD_DIM_KPE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    b = tl.program_id(0)
    b_i64 = b.to(tl.int64)

    page_beg = tl.load(kv_indptr_ptr + b)
    page_end = tl.load(kv_indptr_ptr + b + 1)
    kv_len = page_end - page_beg

    offs_h = tl.arange(0, NUM_HEADS)
    offs_d_ckv = tl.arange(0, HEAD_DIM_CKV)

    out_ptrs = (
        output_ptr
        + b_i64 * (NUM_HEADS * HEAD_DIM_CKV)
        + offs_h[:, None] * HEAD_DIM_CKV
        + offs_d_ckv[None, :]
    )
    lse_ptrs = lse_ptr + b_i64 * NUM_HEADS + offs_h

    if kv_len <= 0:
        tl.store(out_ptrs, tl.zeros([NUM_HEADS, HEAD_DIM_CKV], dtype=tl.bfloat16))
        tl.store(lse_ptrs, tl.full([NUM_HEADS], -float("inf"), dtype=tl.float32))
    else:
        offs_d_kpe = tl.arange(0, HEAD_DIM_KPE)

        q_nope = tl.load(
            q_nope_ptr
            + b_i64 * stride_qn_b
            + offs_h[:, None] * stride_qn_h
            + offs_d_ckv[None, :]
        )
        q_pe = tl.load(
            q_pe_ptr
            + b_i64 * stride_qp_b
            + offs_h[:, None] * stride_qp_h
            + offs_d_kpe[None, :]
        )

        m_i = tl.full([NUM_HEADS], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([NUM_HEADS], dtype=tl.float32)
        acc = tl.zeros([NUM_HEADS, HEAD_DIM_CKV], dtype=tl.float32)

        page_beg_i64 = page_beg.to(tl.int64)
        offs_n_base = tl.arange(0, BLOCK_N)

        for tok_start in range(0, kv_len, BLOCK_N):
            offs_n = tok_start + offs_n_base
            mask_n = offs_n < kv_len

            page_ids = tl.load(
                kv_indices_ptr + page_beg_i64 + offs_n.to(tl.int64),
                mask=mask_n,
                other=0,
            ).to(tl.int64)

            kc = tl.load(
                ckv_cache_ptr
                + page_ids[:, None] * stride_ckv_p
                + offs_d_ckv[None, :],
                mask=mask_n[:, None],
                other=0.0,
            )
            kp = tl.load(
                kpe_cache_ptr
                + page_ids[:, None] * stride_kpe_p
                + offs_d_kpe[None, :],
                mask=mask_n[:, None],
                other=0.0,
            )

            qk = tl.dot(q_nope, tl.trans(kc), out_dtype=tl.float32)
            qk = tl.dot(q_pe, tl.trans(kp), acc=qk, out_dtype=tl.float32)
            qk = qk * qk_scale
            qk = tl.where(mask_n[None, :], qk, -float("inf"))

            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.exp2(qk - m_ij[:, None])
            alpha = tl.exp2(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]
            acc = tl.dot(p.to(tl.bfloat16), kc, acc=acc, out_dtype=tl.float32)
            m_i = m_ij

        out_val = (acc / l_i[:, None]).to(tl.bfloat16)
        lse_val = m_i + tl.log2(l_i)

        tl.store(out_ptrs, out_val)
        tl.store(lse_ptrs, lse_val)


@triton.autotune(
    configs=_STAGE1_AUTOTUNE_CONFIGS,
    key=["split_len_bucket"],
)
@triton.jit
def _mla_decode_split_stage1_kernel(
    q_nope_ptr,
    q_pe_ptr,
    ckv_cache_ptr,
    kpe_cache_ptr,
    kv_indptr_ptr,
    kv_indices_ptr,
    mid_o_ptr,
    mid_lse_ptr,
    qk_scale,
    stride_qn_b,
    stride_qn_h,
    stride_qp_b,
    stride_qp_h,
    stride_ckv_p,
    stride_kpe_p,
    stride_mo_b,
    stride_mo_s,
    stride_mlse_b,
    num_kv_splits,
    split_len_bucket,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM_CKV: tl.constexpr,
    HEAD_DIM_KPE: tl.constexpr,
    SPLIT_UNIT: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    b = tl.program_id(0)
    split_id = tl.program_id(1)

    page_beg = tl.load(kv_indptr_ptr + b)
    page_end = tl.load(kv_indptr_ptr + b + 1)
    kv_len = page_end - page_beg

    if kv_len > 0:
        tokens_per_split = (
            tl.cdiv(tl.cdiv(kv_len, num_kv_splits), SPLIT_UNIT) * SPLIT_UNIT
        )
        start_tok = split_id * tokens_per_split
        if start_tok < kv_len:
            end_tok = tl.minimum(start_tok + tokens_per_split, kv_len)

            b_i64 = b.to(tl.int64)
            s_i64 = split_id.to(tl.int64)
            offs_h = tl.arange(0, NUM_HEADS)
            offs_d_ckv = tl.arange(0, HEAD_DIM_CKV)
            offs_d_kpe = tl.arange(0, HEAD_DIM_KPE)

            q_nope = tl.load(
                q_nope_ptr
                + b_i64 * stride_qn_b
                + offs_h[:, None] * stride_qn_h
                + offs_d_ckv[None, :]
            )
            q_pe = tl.load(
                q_pe_ptr
                + b_i64 * stride_qp_b
                + offs_h[:, None] * stride_qp_h
                + offs_d_kpe[None, :]
            )

            m_i = tl.full([NUM_HEADS], -float("inf"), dtype=tl.float32)
            l_i = tl.zeros([NUM_HEADS], dtype=tl.float32)
            acc = tl.zeros([NUM_HEADS, HEAD_DIM_CKV], dtype=tl.float32)

            page_beg_i64 = page_beg.to(tl.int64)
            offs_n_base = tl.arange(0, BLOCK_N)

            for tok_start in range(start_tok, end_tok, BLOCK_N):
                offs_n = tok_start + offs_n_base
                mask_n = offs_n < end_tok

                page_ids = tl.load(
                    kv_indices_ptr + page_beg_i64 + offs_n.to(tl.int64),
                    mask=mask_n,
                    other=0,
                ).to(tl.int64)

                kc = tl.load(
                    ckv_cache_ptr
                    + page_ids[:, None] * stride_ckv_p
                    + offs_d_ckv[None, :],
                    mask=mask_n[:, None],
                    other=0.0,
                )
                kp = tl.load(
                    kpe_cache_ptr
                    + page_ids[:, None] * stride_kpe_p
                    + offs_d_kpe[None, :],
                    mask=mask_n[:, None],
                    other=0.0,
                )

                qk = tl.dot(q_nope, tl.trans(kc), out_dtype=tl.float32)
                qk = tl.dot(q_pe, tl.trans(kp), acc=qk, out_dtype=tl.float32)
                qk = qk * qk_scale
                qk = tl.where(mask_n[None, :], qk, -float("inf"))

                m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
                p = tl.exp2(qk - m_ij[:, None])
                alpha = tl.exp2(m_i - m_ij)
                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc = acc * alpha[:, None]
                acc = tl.dot(p.to(tl.bfloat16), kc, acc=acc, out_dtype=tl.float32)
                m_i = m_ij

            out_val = acc / l_i[:, None]
            lse_val = m_i + tl.log2(l_i)

            mid_o_ptrs = (
                mid_o_ptr
                + b_i64 * stride_mo_b
                + s_i64 * stride_mo_s
                + offs_h[:, None] * HEAD_DIM_CKV
                + offs_d_ckv[None, :]
            )
            tl.store(mid_o_ptrs, out_val)

            mid_lse_ptrs = (
                mid_lse_ptr + b_i64 * stride_mlse_b + s_i64 * NUM_HEADS + offs_h
            )
            tl.store(mid_lse_ptrs, lse_val)


@triton.jit
def _mla_decode_stage2_kernel(
    mid_o_ptr,
    mid_lse_ptr,
    kv_indptr_ptr,
    output_ptr,
    lse_ptr,
    stride_mo_b,
    stride_mo_s,
    stride_mlse_b,
    num_kv_splits,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM_CKV: tl.constexpr,
    SPLIT_UNIT: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    b = tl.program_id(0)
    h_block = tl.program_id(1)
    d_block = tl.program_id(2)

    b_i64 = b.to(tl.int64)
    offs_h = h_block * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_d = d_block * BLOCK_D + tl.arange(0, BLOCK_D)

    out_ptrs = (
        output_ptr
        + b_i64 * (NUM_HEADS * HEAD_DIM_CKV)
        + offs_h[:, None] * HEAD_DIM_CKV
        + offs_d[None, :]
    )
    lse_ptrs = lse_ptr + b_i64 * NUM_HEADS + offs_h

    page_beg = tl.load(kv_indptr_ptr + b)
    page_end = tl.load(kv_indptr_ptr + b + 1)
    kv_len = page_end - page_beg

    if kv_len <= 0:
        tl.store(out_ptrs, tl.zeros([BLOCK_H, BLOCK_D], dtype=tl.bfloat16))
        if d_block == 0:
            tl.store(lse_ptrs, tl.full([BLOCK_H], -float("inf"), dtype=tl.float32))
    else:
        tokens_per_split = (
            tl.cdiv(tl.cdiv(kv_len, num_kv_splits), SPLIT_UNIT) * SPLIT_UNIT
        )
        active_splits = tl.cdiv(kv_len, tokens_per_split)

        m_i = tl.full([BLOCK_H], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_H], dtype=tl.float32)
        acc = tl.zeros([BLOCK_H, BLOCK_D], dtype=tl.float32)

        mid_lse_base = mid_lse_ptr + b_i64 * stride_mlse_b + offs_h
        mid_o_base = (
            mid_o_ptr
            + b_i64 * stride_mo_b
            + offs_h[:, None] * HEAD_DIM_CKV
            + offs_d[None, :]
        )

        for s in range(0, active_splits):
            lse_s = tl.load(mid_lse_base + s * NUM_HEADS)
            o_s = tl.load(mid_o_base + s * stride_mo_s)

            m_new = tl.maximum(m_i, lse_s)
            alpha = tl.exp2(m_i - m_new)
            beta = tl.exp2(lse_s - m_new)

            l_i = l_i * alpha + beta
            acc = acc * alpha[:, None] + o_s * beta[:, None]
            m_i = m_new

        final_out = (acc / l_i[:, None]).to(tl.bfloat16)
        tl.store(out_ptrs, final_out)
        if d_block == 0:
            final_lse = m_i + tl.log2(l_i)
            tl.store(lse_ptrs, final_lse)


@torch.no_grad()
def run(q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices, sm_scale=None):
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available; a CUDA GPU is required to run mla_paged_decode_h16_ckv512_kpe64_ps1."
        )

    batch_size, num_qo_heads, head_dim_ckv = q_nope.shape
    head_dim_kpe = q_pe.shape[-1]
    page_size = ckv_cache.shape[1]
    len_indptr = kv_indptr.shape[0]
    num_kv_indices = kv_indices.shape[0]

    assert num_qo_heads == _NUM_QO_HEADS, f"Expected num_qo_heads == 16, got {num_qo_heads}"
    assert head_dim_ckv == _HEAD_DIM_CKV, f"Expected head_dim_ckv == 512, got {head_dim_ckv}"
    assert head_dim_kpe == _HEAD_DIM_KPE, f"Expected head_dim_kpe == 64, got {head_dim_kpe}"
    assert page_size == _PAGE_SIZE, f"Expected page_size == 1, got {page_size}"
    assert q_pe.shape == (batch_size, num_qo_heads, head_dim_kpe)
    assert len_indptr == batch_size + 1, f"Expected len_indptr == {batch_size + 1}, got {len_indptr}"

    orig_device = q_nope.device

    if batch_size == 0:
        output = torch.empty(
            (0, _NUM_QO_HEADS, _HEAD_DIM_CKV),
            dtype=torch.bfloat16,
            device=orig_device,
        )
        lse = torch.empty(
            (0, _NUM_QO_HEADS),
            dtype=torch.float32,
            device=orig_device,
        )
        return output, lse

    if num_kv_indices == 0:
        output = torch.zeros(
            (batch_size, _NUM_QO_HEADS, _HEAD_DIM_CKV),
            dtype=torch.bfloat16,
            device=orig_device,
        )
        lse = torch.full(
            (batch_size, _NUM_QO_HEADS),
            -float("inf"),
            dtype=torch.float32,
            device=orig_device,
        )
        return output, lse

    if sm_scale is None:
        sm_scale_val = 1.0 / math.sqrt(192.0)
    elif isinstance(sm_scale, torch.Tensor):
        sm_scale_val = float(sm_scale.item())
    else:
        sm_scale_val = float(sm_scale)

    cuda_device = orig_device if orig_device.type == "cuda" else torch.device("cuda")

    q_nope_gpu = _ensure_cuda(q_nope, cuda_device)
    q_pe_gpu = _ensure_cuda(q_pe, cuda_device)
    ckv_gpu = _ensure_cuda(ckv_cache, cuda_device)
    kpe_gpu = _ensure_cuda(kpe_cache, cuda_device)
    indptr_gpu = _ensure_cuda(kv_indptr, cuda_device)
    indices_gpu = _ensure_cuda(kv_indices, cuda_device)

    if q_nope_gpu.dtype != torch.bfloat16:
        q_nope_gpu = q_nope_gpu.to(torch.bfloat16)
    if q_pe_gpu.dtype != torch.bfloat16:
        q_pe_gpu = q_pe_gpu.to(torch.bfloat16)
    if ckv_gpu.dtype != torch.bfloat16:
        ckv_gpu = ckv_gpu.to(torch.bfloat16)
    if kpe_gpu.dtype != torch.bfloat16:
        kpe_gpu = kpe_gpu.to(torch.bfloat16)
    if indptr_gpu.dtype != torch.int32:
        indptr_gpu = indptr_gpu.to(torch.int32)
    if indices_gpu.dtype != torch.int32:
        indices_gpu = indices_gpu.to(torch.int32)

    if q_nope_gpu.stride(-1) != 1:
        q_nope_gpu = q_nope_gpu.contiguous()
    if q_pe_gpu.stride(-1) != 1:
        q_pe_gpu = q_pe_gpu.contiguous()
    if ckv_gpu.stride(-1) != 1:
        ckv_gpu = ckv_gpu.contiguous()
    if kpe_gpu.stride(-1) != 1:
        kpe_gpu = kpe_gpu.contiguous()
    if indptr_gpu.stride(0) != 1:
        indptr_gpu = indptr_gpu.contiguous()
    if indices_gpu.stride(0) != 1:
        indices_gpu = indices_gpu.contiguous()

    qk_scale = sm_scale_val * _RCP_LN2
    avg_kv_len = (num_kv_indices + batch_size - 1) // batch_size

    with torch.cuda.device(cuda_device):
        num_sms = _get_sm_count(cuda_device)
        num_kv_splits = _select_num_kv_splits(batch_size, avg_kv_len, num_sms)

        avg_split_len = (avg_kv_len + num_kv_splits - 1) // num_kv_splits
        if avg_split_len <= 128:
            split_len_bucket = 0
        elif avg_split_len <= 512:
            split_len_bucket = 1
        else:
            split_len_bucket = 2

        output_gpu = torch.empty(
            (batch_size, _NUM_QO_HEADS, _HEAD_DIM_CKV),
            dtype=torch.bfloat16,
            device=cuda_device,
        )
        lse_gpu = torch.empty(
            (batch_size, _NUM_QO_HEADS),
            dtype=torch.float32,
            device=cuda_device,
        )

        if num_kv_splits == 1:
            _mla_decode_single_split_kernel[(batch_size,)](
                q_nope_gpu,
                q_pe_gpu,
                ckv_gpu,
                kpe_gpu,
                indptr_gpu,
                indices_gpu,
                output_gpu,
                lse_gpu,
                qk_scale,
                q_nope_gpu.stride(0),
                q_nope_gpu.stride(1),
                q_pe_gpu.stride(0),
                q_pe_gpu.stride(1),
                ckv_gpu.stride(0),
                kpe_gpu.stride(0),
                split_len_bucket,
                NUM_HEADS=_NUM_QO_HEADS,
                HEAD_DIM_CKV=_HEAD_DIM_CKV,
                HEAD_DIM_KPE=_HEAD_DIM_KPE,
            )
        else:
            mid_o = torch.empty(
                (batch_size, num_kv_splits, _NUM_QO_HEADS, _HEAD_DIM_CKV),
                dtype=torch.float32,
                device=cuda_device,
            )
            mid_lse = torch.empty(
                (batch_size, num_kv_splits, _NUM_QO_HEADS),
                dtype=torch.float32,
                device=cuda_device,
            )

            _mla_decode_split_stage1_kernel[(batch_size, num_kv_splits)](
                q_nope_gpu,
                q_pe_gpu,
                ckv_gpu,
                kpe_gpu,
                indptr_gpu,
                indices_gpu,
                mid_o,
                mid_lse,
                qk_scale,
                q_nope_gpu.stride(0),
                q_nope_gpu.stride(1),
                q_pe_gpu.stride(0),
                q_pe_gpu.stride(1),
                ckv_gpu.stride(0),
                kpe_gpu.stride(0),
                mid_o.stride(0),
                mid_o.stride(1),
                mid_lse.stride(0),
                num_kv_splits,
                split_len_bucket,
                NUM_HEADS=_NUM_QO_HEADS,
                HEAD_DIM_CKV=_HEAD_DIM_CKV,
                HEAD_DIM_KPE=_HEAD_DIM_KPE,
                SPLIT_UNIT=_SPLIT_UNIT,
            )

            if batch_size < 4:
                block_h, block_d = 4, 64
            elif batch_size < 16:
                block_h, block_d = 8, 128
            else:
                block_h, block_d = 16, 128

            grid_stage2 = (
                batch_size,
                _NUM_QO_HEADS // block_h,
                _HEAD_DIM_CKV // block_d,
            )
            _mla_decode_stage2_kernel[grid_stage2](
                mid_o,
                mid_lse,
                indptr_gpu,
                output_gpu,
                lse_gpu,
                mid_o.stride(0),
                mid_o.stride(1),
                mid_lse.stride(0),
                num_kv_splits,
                NUM_HEADS=_NUM_QO_HEADS,
                HEAD_DIM_CKV=_HEAD_DIM_CKV,
                SPLIT_UNIT=_SPLIT_UNIT,
                BLOCK_H=block_h,
                BLOCK_D=block_d,
                num_warps=4,
                num_stages=2,
            )

    if orig_device != cuda_device:
        return output_gpu.to(orig_device), lse_gpu.to(orig_device)

    return output_gpu, lse_gpu
