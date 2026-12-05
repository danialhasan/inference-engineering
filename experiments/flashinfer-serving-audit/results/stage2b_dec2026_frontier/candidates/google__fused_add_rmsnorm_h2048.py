import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"ROWS_PER_CTA": 1}, num_warps=4, num_stages=1),
        triton.Config({"ROWS_PER_CTA": 1}, num_warps=8, num_stages=1),
        triton.Config({"ROWS_PER_CTA": 1}, num_warps=16, num_stages=1),
        triton.Config({"ROWS_PER_CTA": 2}, num_warps=4, num_stages=2),
        triton.Config({"ROWS_PER_CTA": 2}, num_warps=8, num_stages=2),
        triton.Config({"ROWS_PER_CTA": 4}, num_warps=4, num_stages=2),
        triton.Config({"ROWS_PER_CTA": 4}, num_warps=8, num_stages=2),
        triton.Config({"ROWS_PER_CTA": 8}, num_warps=4, num_stages=2),
        triton.Config({"ROWS_PER_CTA": 8}, num_warps=8, num_stages=2),
        triton.Config({"ROWS_PER_CTA": 16}, num_warps=8, num_stages=2),
    ],
    key=["m_bucket", "IS_CONTIGUOUS"],
)
@triton.jit
def _fused_add_rmsnorm_h2048_kernel(
    x_ptr,
    r_ptr,
    w_ptr,
    out_ptr,
    batch_size,
    stride_x_row,
    stride_r_row,
    m_bucket,
    EPS: tl.constexpr,
    HIDDEN_SIZE: tl.constexpr,
    IS_CONTIGUOUS: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
):
    offs = tl.arange(0, HIDDEN_SIZE)
    inv_hidden_size = 1.0 / HIDDEN_SIZE

    if ROWS_PER_CTA == 1:
        row_idx = tl.program_id(0).to(tl.int64)
        if IS_CONTIGUOUS:
            row_x_off = row_idx * HIDDEN_SIZE
            row_r_off = row_x_off
        else:
            row_x_off = row_idx * stride_x_row
            row_r_off = row_idx * stride_r_row
        row_o_off = row_idx * HIDDEN_SIZE

        h = tl.load(x_ptr + row_x_off + offs, eviction_policy="evict_first")
        r = tl.load(r_ptr + row_r_off + offs, eviction_policy="evict_first")
        x = h.to(tl.float32) + r.to(tl.float32)

        mean_sq = tl.sum(x * x, axis=0) * inv_hidden_size
        inv_rms = tl.rsqrt(mean_sq + EPS)

        w = tl.load(w_ptr + offs, eviction_policy="evict_last").to(tl.float32)
        y = (x * inv_rms) * w
        tl.store(out_ptr + row_o_off + offs, y.to(h.dtype), eviction_policy="evict_first")
    else:
        pid = tl.program_id(0)
        row_start = pid * ROWS_PER_CTA
        row_count = tl.minimum(ROWS_PER_CTA, batch_size - row_start)
        row_start_i64 = row_start.to(tl.int64)

        if IS_CONTIGUOUS:
            x_row_ptr = x_ptr + row_start_i64 * HIDDEN_SIZE
            r_row_ptr = r_ptr + row_start_i64 * HIDDEN_SIZE
        else:
            x_row_ptr = x_ptr + row_start_i64 * stride_x_row
            r_row_ptr = r_ptr + row_start_i64 * stride_r_row
        o_row_ptr = out_ptr + row_start_i64 * HIDDEN_SIZE

        w = tl.load(w_ptr + offs, eviction_policy="evict_last").to(tl.float32)

        for _ in range(0, row_count):
            h = tl.load(x_row_ptr + offs, eviction_policy="evict_first")
            r = tl.load(r_row_ptr + offs, eviction_policy="evict_first")
            x = h.to(tl.float32) + r.to(tl.float32)

            mean_sq = tl.sum(x * x, axis=0) * inv_hidden_size
            inv_rms = tl.rsqrt(mean_sq + EPS)

            y = (x * inv_rms) * w
            tl.store(o_row_ptr + offs, y.to(h.dtype), eviction_policy="evict_first")

            if IS_CONTIGUOUS:
                x_row_ptr += HIDDEN_SIZE
                r_row_ptr += HIDDEN_SIZE
            else:
                x_row_ptr += stride_x_row
                r_row_ptr += stride_r_row
            o_row_ptr += HIDDEN_SIZE


@torch.no_grad()
def run(hidden_states, residual, weight):
    if hidden_states.ndim != 2:
        raise ValueError(
            f"Expected hidden_states to be 2D [batch_size, 2048], got shape {tuple(hidden_states.shape)}"
        )
    batch_size, hidden_size = hidden_states.shape
    assert hidden_size == 2048, f"Expected hidden_size == 2048, got {hidden_size}"
    if residual.shape != hidden_states.shape:
        raise ValueError(
            f"Expected residual shape {tuple(hidden_states.shape)}, got {tuple(residual.shape)}"
        )
    if weight.shape != (hidden_size,):
        raise ValueError(
            f"Expected weight shape ({hidden_size},), got {tuple(weight.shape)}"
        )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available. A CUDA-enabled GPU is required to run this Triton kernel."
        )

    orig_device = hidden_states.device
    if hidden_states.is_cuda:
        target_device = hidden_states.device
    elif residual.is_cuda:
        target_device = residual.device
    elif weight.is_cuda:
        target_device = weight.device
    else:
        target_device = None

    if batch_size == 0:
        return torch.empty(
            (0, hidden_size), dtype=hidden_states.dtype, device=orig_device
        )

    if target_device is None:
        h = hidden_states.cuda()
        r = residual.cuda()
        w = weight.cuda()
    else:
        h = hidden_states if hidden_states.device == target_device else hidden_states.to(target_device)
        r = residual if residual.device == target_device else residual.to(target_device)
        w = weight if weight.device == target_device else weight.to(target_device)

    if h.stride(1) != 1:
        h = h.contiguous()
    if r.stride(1) != 1:
        r = r.contiguous()
    if not w.is_contiguous():
        w = w.contiguous()

    out = torch.empty((batch_size, hidden_size), dtype=h.dtype, device=h.device)

    is_contiguous = (h.stride(0) == hidden_size) and (r.stride(0) == hidden_size)
    m_bucket = 64 if batch_size <= 64 else min(1 << (batch_size - 1).bit_length(), 65536)

    grid = lambda meta: (triton.cdiv(batch_size, meta["ROWS_PER_CTA"]),)

    if h.device.index is not None and torch.cuda.current_device() != h.device.index:
        with torch.cuda.device(h.device):
            _fused_add_rmsnorm_h2048_kernel[grid](
                h,
                r,
                w,
                out,
                batch_size,
                h.stride(0),
                r.stride(0),
                m_bucket,
                EPS=1e-6,
                HIDDEN_SIZE=2048,
                IS_CONTIGUOUS=is_contiguous,
            )
    else:
        _fused_add_rmsnorm_h2048_kernel[grid](
            h,
            r,
            w,
            out,
            batch_size,
            h.stride(0),
            r.stride(0),
            m_bucket,
            EPS=1e-6,
            HIDDEN_SIZE=2048,
            IS_CONTIGUOUS=is_contiguous,
        )

    if out.device != orig_device:
        return out.to(orig_device)
    return out
