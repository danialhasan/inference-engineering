import torch
import triton
import triton.language as tl


@triton.jit
def fused_add_rmsnorm_h2048(
    hidden_states,
    residual,
    weight,
    output,
    HIDDEN_SIZE: tl.constexpr,
    EPS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, HIDDEN_SIZE)
    offsets = row * HIDDEN_SIZE + cols

    hidden = tl.load(hidden_states + offsets).to(tl.float32)
    skip = tl.load(residual + offsets).to(tl.float32)
    x = hidden + skip

    mean_square = tl.sum(x * x, axis=0) * (1.0 / HIDDEN_SIZE)
    inv_rms = tl.rsqrt(mean_square + EPS)
    scale = tl.load(weight + cols).to(tl.float32)
    y = (x * inv_rms) * scale

    tl.store(output + offsets, y.to(tl.bfloat16))


@torch.no_grad()
def run(hidden_states, residual, weight):
    hidden_size = 2048
    if hidden_states.ndim != 2 or hidden_states.shape[1] != hidden_size:
        raise ValueError("hidden_states must have shape [batch_size, 2048]")
    if residual.shape != hidden_states.shape:
        raise ValueError("residual must have the same shape as hidden_states")
    if weight.shape != (hidden_size,):
        raise ValueError("weight must have shape [2048]")

    inputs = (hidden_states, residual, weight)
    if any(tensor.dtype != torch.bfloat16 for tensor in inputs):
        raise TypeError("hidden_states, residual, and weight must be bfloat16")
    if any(tensor.device.type not in ("cpu", "cuda") for tensor in inputs):
        raise ValueError("All inputs must be on CPU or CUDA")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to run fused_add_rmsnorm_h2048")

    original_device = hidden_states.device
    cuda_device = next(
        (tensor.device for tensor in inputs if tensor.is_cuda),
        torch.device("cuda", torch.cuda.current_device()),
    )
    batch_size = hidden_states.shape[0]
    if batch_size == 0:
        return torch.empty_like(hidden_states)

    with torch.cuda.device(cuda_device):
        hidden_gpu, residual_gpu, weight_gpu = (
            tensor.cuda(device=cuda_device).contiguous() for tensor in inputs
        )
        output = torch.empty(
            (batch_size, hidden_size), dtype=torch.bfloat16, device=cuda_device
        )

        fused_add_rmsnorm_h2048[(batch_size,)](
            hidden_gpu,
            residual_gpu,
            weight_gpu,
            output,
            HIDDEN_SIZE=hidden_size,
            EPS=1e-6,
            num_warps=4,
            enable_fp_fusion=False,
        )

    return output.to(device=original_device)
