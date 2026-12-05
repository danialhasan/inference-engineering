import torch
import triton
import triton.language as tl


def _get_autotune_configs():
    configs = []
    # Large-M configs (compute-bound regime)
    configs.append(triton.Config({"BLOCK_M": 128, "BLOCK_N": 256, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=3, num_warps=8))
    configs.append(triton.Config({"BLOCK_M": 256, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=3, num_warps=8))
    configs.append(triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=4, num_warps=4))
    configs.append(triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8}, num_stages=4, num_warps=4))
    configs.append(triton.Config({"BLOCK_M": 128, "BLOCK_N": 256, "BLOCK_K": 32, "GROUP_M": 8}, num_stages=4, num_warps=8))
    # Medium-M configs
    configs.append(triton.Config({"BLOCK_M": 64, "BLOCK_N": 256, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=4, num_warps=4))
    configs.append(triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=4, num_warps=4))
    configs.append(triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 128, "GROUP_M": 8}, num_stages=3, num_warps=4))
    # Small-M configs (memory-bound regime, maximize parallelism over N)
    configs.append(triton.Config({"BLOCK_M": 32, "BLOCK_N": 128, "BLOCK_K": 128, "GROUP_M": 8}, num_stages=4, num_warps=4))
    configs.append(triton.Config({"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 128, "GROUP_M": 8}, num_stages=5, num_warps=4))
    configs.append(triton.Config({"BLOCK_M": 16, "BLOCK_N": 64, "BLOCK_K": 256, "GROUP_M": 8}, num_stages=4, num_warps=4))
    configs.append(triton.Config({"BLOCK_M": 16, "BLOCK_N": 128, "BLOCK_K": 128, "GROUP_M": 8}, num_stages=5, num_warps=4))
    configs.append(triton.Config({"BLOCK_M": 16, "BLOCK_N": 32, "BLOCK_K": 256, "GROUP_M": 8}, num_stages=4, num_warps=2))
    return configs


@triton.autotune(configs=_get_autotune_configs(), key=["M"])
@triton.jit
def _gemm_n2048_k4096_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_am,
    stride_ak,
    stride_bn,
    stride_bk,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)

    # Grouped ordering for better L2 reuse
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    # Clamp row indices so loads in the K-loop need no masks (stores are masked)
    offs_am = tl.where(offs_m < M, offs_m, 0)
    offs_bn = tl.where(offs_n < N, offs_n, 0)
    offs_am = tl.max_contiguous(tl.multiple_of(offs_am, BLOCK_M), BLOCK_M)
    offs_bn = tl.max_contiguous(tl.multiple_of(offs_bn, BLOCK_N), BLOCK_N)

    # A tile: [BLOCK_M, BLOCK_K]; B tile (transposed view of B[N, K]): [BLOCK_K, BLOCK_N]
    a_ptrs = a_ptr + offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_bn[None, :] * stride_bn + offs_k[:, None] * stride_bk

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    # K = 4096 is divisible by every BLOCK_K in the configs -> no K masking needed
    for _ in range(0, K // BLOCK_K):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    c = acc.to(tl.float16)

    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptrs, c, mask=c_mask)


def _gemm_launch(A, B):
    M, K = A.shape
    N, K2 = B.shape
    if K != K2:
        raise ValueError(f"Inner dimensions mismatch: A has K={K}, B has K={K2}")
    if N != 2048 or K != 4096:
        raise ValueError(f"Expected N=2048 and K=4096, got N={N}, K={K}")

    C = torch.empty((M, N), device=A.device, dtype=torch.float16)
    if M == 0:
        return C

    def grid(meta):
        return (triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]),)

    _gemm_n2048_k4096_kernel[grid](
        A,
        B,
        C,
        M,
        N,
        K,
        A.stride(0),
        A.stride(1),
        B.stride(0),
        B.stride(1),
        C.stride(0),
        C.stride(1),
    )
    return C


def run(*args, **kwargs):
    # Parse inputs from args / kwargs
    A = kwargs.pop("A", None)
    B = kwargs.pop("B", None)
    remaining = list(args)
    if A is None:
        if not remaining:
            raise ValueError("Missing required input 'A'")
        A = remaining.pop(0)
    if B is None:
        if not remaining:
            raise ValueError("Missing required input 'B'")
        B = remaining.pop(0)

    if not isinstance(A, torch.Tensor) or not isinstance(B, torch.Tensor):
        raise TypeError("Inputs 'A' and 'B' must be torch.Tensor")
    if A.dim() != 2 or B.dim() != 2:
        raise ValueError(f"Expected 2D inputs, got A.dim()={A.dim()}, B.dim()={B.dim()}")

    orig_device = A.device
    cuda_available = torch.cuda.is_available()

    if (A.is_cuda or B.is_cuda) and not cuda_available:
        raise RuntimeError("CUDA is not available, but GPU tensors were provided.")
    if not cuda_available:
        raise RuntimeError("CUDA is not available; this Triton kernel requires a CUDA GPU.")

    # Pick target GPU device
    if A.is_cuda:
        target_device = A.device
    elif B.is_cuda:
        target_device = B.device
    else:
        target_device = torch.device("cuda", torch.cuda.current_device())

    A_gpu = A.to(target_device) if A.device != target_device else A
    B_gpu = B.to(target_device) if B.device != target_device else B

    if A_gpu.dtype != torch.float16:
        A_gpu = A_gpu.to(torch.float16)
    if B_gpu.dtype != torch.float16:
        B_gpu = B_gpu.to(torch.float16)

    # Contiguous K-major layouts give coalesced, vectorized loads for both operands
    if A_gpu.stride(1) != 1:
        A_gpu = A_gpu.contiguous()
    if B_gpu.stride(1) != 1:
        B_gpu = B_gpu.contiguous()

    with torch.cuda.device(target_device):
        C_gpu = _gemm_launch(A_gpu, B_gpu)

    if C_gpu.device != orig_device:
        C_out = C_gpu.to(orig_device)
    else:
        C_out = C_gpu
    return C_out
