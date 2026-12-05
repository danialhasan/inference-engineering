import torch
import triton
import triton.language as tl


@triton.jit
def _fused_add_rmsnorm_kernel(
    hs_ptr,
    res_ptr,
    w_ptr,
    out_ptr,
    stride_hs,
    stride_res,
    stride_out,
    eps,
    HIDDEN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < HIDDEN

    hs = tl.load(hs_ptr + row * stride_hs + cols, mask=mask, other=0.0,
                 eviction_policy="evict_first").to(tl.float32)
    rs = tl.load(res_ptr + row * stride_res + cols, mask=mask, other=0.0,
                 eviction_policy="evict_first").to(tl.float32)
    x = hs + rs

    mean_sq = tl.sum(x * x, axis=0) / HIDDEN
    inv_rms = tl.rsqrt(mean_sq + eps)

    w = tl.load(w_ptr + cols, mask=mask, other=0.0,
                eviction_policy="evict_last").to(tl.float32)
    y = (x * inv_rms) * w

    tl.store(out_ptr + row * stride_out + cols, y.to(out_ptr.dtype.element_ty), mask=mask)


def _launch(hidden_states, residual, weight):
    batch_size, hidden_size = hidden_states.shape
    assert hidden_size == 2048, "hidden_size must be 2048"
    assert residual.shape == hidden_states.shape, "residual shape mismatch"
    assert weight.shape == (hidden_size,), "weight shape mismatch"

    if hidden_states.stride(-1) != 1:
        hidden_states = hidden_states.contiguous()
    if residual.stride(-1) != 1:
        residual = residual.contiguous()
    weight = weight.contiguous()

    out = torch.empty((batch_size, hidden_size), dtype=hidden_states.dtype,
                      device=hidden_states.device)
    if batch_size == 0:
        return out

    BLOCK = triton.next_power_of_2(hidden_size)
    grid = (batch_size,)
    _fused_add_rmsnorm_kernel[grid](
        hidden_states,
        residual,
        weight,
        out,
        hidden_states.stride(0),
        residual.stride(0),
        out.stride(0),
        1e-6,
        HIDDEN=hidden_size,
        BLOCK=BLOCK,
        num_warps=8,
        num_stages=1,
    )
    return out


def run(*args, **kwargs):
    names = ["hidden_states", "residual", "weight"]
    params = {}
    for i, a in enumerate(args):
        if i >= len(names):
            raise TypeError("run() takes at most 3 positional arguments")
        params[names[i]] = a
    for k, v in kwargs.items():
        if k not in names:
            raise TypeError(f"run() got an unexpected keyword argument '{k}'")
        if k in params:
            raise TypeError(f"run() got multiple values for argument '{k}'")
        params[k] = v
    for n in names:
        if n not in params:
            raise TypeError(f"run() missing required argument '{n}'")

    hidden_states = params["hidden_states"]
    residual = params["residual"]
    weight = params["weight"]

    for n in names:
        if not isinstance(params[n], torch.Tensor):
            raise TypeError(f"'{n}' must be a torch.Tensor")

    orig_device = hidden_states.device
    cuda_available = torch.cuda.is_available()

    if not cuda_available:
        if any(t.is_cuda for t in (hidden_states, residual, weight)):
            raise RuntimeError("CUDA is not available but GPU tensors were provided.")
        raise RuntimeError("CUDA is not available; this Triton kernel requires a CUDA GPU.")

    if hidden_states.is_cuda:
        target = hidden_states.device
    elif residual.is_cuda:
        target = residual.device
    elif weight.is_cuda:
        target = weight.device
    else:
        target = torch.device("cuda", torch.cuda.current_device())

    hs_g = hidden_states.to(target) if hidden_states.device != target else hidden_states
    res_g = residual.to(target) if residual.device != target else residual
    w_g = weight.to(target) if weight.device != target else weight

    with torch.cuda.device(target):
        out = _launch(hs_g, res_g, w_g)

    if out.device != orig_device:
        out = out.to(orig_device)
    return out
