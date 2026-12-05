import torch
import triton
import triton.language as tl


def _get_m_bucket(M: int) -> int:
    if M <= 16:
        return 16
    if M <= 32:
        return 32
    if M <= 64:
        return 64
    if M <= 128:
        return 128
    if M <= 256:
        return 256
    if M <= 512:
        return 512
    if M <= 1024:
        return 1024
    if M <= 2048:
        return 2048
    if M <= 4096:
        return 4096
    return 8192


def _get_gemm_configs():
    return [
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 256, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=3, num_warps=8),
        triton.Config({"BLOCK_M": 256, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=3, num_warps=8),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 256, "BLOCK_K": 32, "GROUP_M": 8}, num_stages=4, num_warps=8),
        triton.Config({"BLOCK_M": 256, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8}, num_stages=4, num_warps=8),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=4, num_warps=8),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=3, num_warps=8),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8}, num_stages=4, num_warps=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 256, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=3, num_warps=8),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 256, "BLOCK_K": 32, "GROUP_M": 8}, num_stages=4, num_warps=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=4, num_warps=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=4, num_warps=8),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8}, num_stages=5, num_warps=4),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=4, num_warps=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=4, num_warps=4),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=5, num_warps=4),
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=5, num_warps=4),
    ]


def _prune_gemm_configs(configs, named_args, **kwargs):
    M = named_args.get("M", kwargs.get("M", 1024))
    if M >= 1024:
        pruned = [c for c in configs if c.kwargs["BLOCK_M"] >= 64]
    elif M >= 256:
        pruned = [c for c in configs if 64 <= c.kwargs["BLOCK_M"] <= 128]
    else:
        max_bm = max(16, triton.next_power_of_2(M))
        pruned = [c for c in configs if c.kwargs["BLOCK_M"] <= max_bm]
    return pruned if pruned else configs


def _get_splitk_configs():
    return [
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=5, num_warps=4),
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 64, "BLOCK_K": 128, "GROUP_M": 8}, num_stages=4, num_warps=4),
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=4, num_warps=4),
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 128, "BLOCK_K": 128, "GROUP_M": 8}, num_stages=3, num_warps=4),
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8}, num_stages=5, num_warps=4),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=5, num_warps=4),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 128, "GROUP_M": 8}, num_stages=4, num_warps=4),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=4, num_warps=4),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 128, "BLOCK_K": 128, "GROUP_M": 8}, num_stages=3, num_warps=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=4, num_warps=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=4, num_warps=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=4, num_warps=8),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8}, num_stages=5, num_warps=4),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=4, num_warps=4),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=4, num_warps=8),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8}, num_stages=4, num_warps=4),
    ]


def _prune_splitk_configs(configs, named_args, **kwargs):
    M = named_args.get("M", kwargs.get("M", 64))
    max_bm = max(16, triton.next_power_of_2(M))
    if M >= 128:
        min_bm = 64
    elif M >= 64:
        min_bm = 32
    else:
        min_bm = 16
    pruned = [c for c in configs if min_bm <= c.kwargs["BLOCK_M"] <= max_bm]
    return pruned if pruned else configs


@triton.autotune(
    configs=_get_gemm_configs(),
    key=["M_KEY", "N", "K"],
    prune_configs_by={"early_config_prune": _prune_gemm_configs},
)
@triton.jit
def _gemm_kernel(
    A_ptr,
    B_ptr,
    C_ptr,
    M,
    N,
    K,
    M_KEY,
    stride_am,
    stride_bn,
    stride_cm,
    M_MULTIPLE_256: tl.constexpr,
    N_MULTIPLE_256: tl.constexpr,
    EVEN_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    if M_MULTIPLE_256:
        offs_am = offs_m
    else:
        offs_am = offs_m % M

    if N_MULTIPLE_256:
        offs_bn = offs_n
    else:
        offs_bn = offs_n % N

    a_ptrs = A_ptr + offs_am.to(tl.int64)[:, None] * stride_am + offs_k[None, :]
    b_ptrs = B_ptr + offs_k[:, None] + offs_bn.to(tl.int64)[None, :] * stride_bn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    num_k_iters = tl.cdiv(K, BLOCK_K)

    if EVEN_K:
        for _ in range(0, num_k_iters):
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
            acc = tl.dot(a, b, acc)
            a_ptrs += BLOCK_K
            b_ptrs += BLOCK_K
    else:
        for k_iter in range(0, num_k_iters):
            k_remaining = K - k_iter * BLOCK_K
            a = tl.load(a_ptrs, mask=offs_k[None, :] < k_remaining, other=0.0)
            b = tl.load(b_ptrs, mask=offs_k[:, None] < k_remaining, other=0.0)
            acc = tl.dot(a, b, acc)
            a_ptrs += BLOCK_K
            b_ptrs += BLOCK_K

    c = acc.to(C_ptr.dtype.element_ty)
    c_ptrs = C_ptr + offs_m.to(tl.int64)[:, None] * stride_cm + offs_n.to(tl.int64)[None, :]

    if M_MULTIPLE_256 and N_MULTIPLE_256:
        tl.store(c_ptrs, c)
    elif N_MULTIPLE_256:
        tl.store(c_ptrs, c, mask=offs_m[:, None] < M)
    elif M_MULTIPLE_256:
        tl.store(c_ptrs, c, mask=offs_n[None, :] < N)
    else:
        c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        tl.store(c_ptrs, c, mask=c_mask)


@triton.autotune(
    configs=_get_splitk_configs(),
    key=["M_KEY", "N", "K", "SPLIT_K"],
    prune_configs_by={"early_config_prune": _prune_splitk_configs},
)
@triton.jit
def _gemm_splitk_kernel(
    A_ptr,
    B_ptr,
    partial_ptr,
    M,
    N,
    K,
    M_KEY,
    stride_am,
    stride_bn,
    stride_pk,
    stride_pm,
    SPLIT_K: tl.constexpr,
    M_MULTIPLE_256: tl.constexpr,
    N_MULTIPLE_256: tl.constexpr,
    EVEN_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    pid_k = tl.program_id(axis=1)

    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    if M_MULTIPLE_256:
        offs_am = offs_m
    else:
        offs_am = offs_m % M

    if N_MULTIPLE_256:
        offs_bn = offs_n
    else:
        offs_bn = offs_n % N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    if EVEN_K:
        k_chunk = K // SPLIT_K
        k_start = pid_k * k_chunk
        offs_k = tl.max_contiguous(tl.multiple_of(k_start + tl.arange(0, BLOCK_K), BLOCK_K), BLOCK_K)
        a_ptrs = A_ptr + offs_am.to(tl.int64)[:, None] * stride_am + offs_k[None, :]
        b_ptrs = B_ptr + offs_k[:, None] + offs_bn.to(tl.int64)[None, :] * stride_bn
        num_k_iters = k_chunk // BLOCK_K
        for _ in range(0, num_k_iters):
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
            acc = tl.dot(a, b, acc)
            a_ptrs += BLOCK_K
            b_ptrs += BLOCK_K
    else:
        k_chunk = tl.cdiv(tl.cdiv(K, SPLIT_K), BLOCK_K) * BLOCK_K
        k_start = pid_k * k_chunk
        k_end = tl.minimum(k_start + k_chunk, K)
        offs_k_base = tl.arange(0, BLOCK_K)
        offs_k = tl.max_contiguous(tl.multiple_of(k_start + offs_k_base, BLOCK_K), BLOCK_K)
        a_ptrs = A_ptr + offs_am.to(tl.int64)[:, None] * stride_am + offs_k[None, :]
        b_ptrs = B_ptr + offs_k[:, None] + offs_bn.to(tl.int64)[None, :] * stride_bn
        num_k_iters = tl.cdiv(tl.maximum(k_end - k_start, 0), BLOCK_K)
        for k_iter in range(0, num_k_iters):
            k_remaining = k_end - (k_start + k_iter * BLOCK_K)
            a = tl.load(a_ptrs, mask=offs_k_base[None, :] < k_remaining, other=0.0)
            b = tl.load(b_ptrs, mask=offs_k_base[:, None] < k_remaining, other=0.0)
            acc = tl.dot(a, b, acc)
            a_ptrs += BLOCK_K
            b_ptrs += BLOCK_K

    p_base = partial_ptr + pid_k.to(tl.int64) * stride_pk
    p_ptrs = p_base + offs_m.to(tl.int64)[:, None] * stride_pm + offs_n.to(tl.int64)[None, :]

    if M_MULTIPLE_256 and N_MULTIPLE_256:
        tl.store(p_ptrs, acc)
    elif N_MULTIPLE_256:
        tl.store(p_ptrs, acc, mask=offs_m[:, None] < M)
    elif M_MULTIPLE_256:
        tl.store(p_ptrs, acc, mask=offs_n[None, :] < N)
    else:
        p_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        tl.store(p_ptrs, acc, mask=p_mask)


@triton.jit
def _splitk_reduce_kernel(
    partial_ptr,
    C_ptr,
    total_elems,
    SPLIT_K: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    offs = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
    total_elems_i64 = tl.zeros((), dtype=tl.int64) + total_elems
    mask = offs < total_elems_i64
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for s in tl.static_range(0, SPLIT_K):
        acc += tl.load(partial_ptr + s * total_elems_i64 + offs, mask=mask, other=0.0)
    tl.store(C_ptr + offs, acc.to(C_ptr.dtype.element_ty), mask=mask)


def _launch_gemm(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    M, K = A.shape
    N, _ = B.shape
    C = torch.empty((M, N), device=A.device, dtype=A.dtype)

    m_key = _get_m_bucket(M)
    m_mult_256 = (M % 256) == 0
    n_mult_256 = (N % 256) == 0

    if K >= 1024 and M <= 256:
        if M <= 32:
            split_k = 8
        elif M <= 128:
            split_k = 4
        else:
            split_k = 2
    else:
        split_k = 1

    if split_k == 1:
        even_k = (K % 128) == 0
        grid = lambda meta: (
            triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]),
        )
        _gemm_kernel[grid](
            A,
            B,
            C,
            M,
            N,
            K,
            m_key,
            A.stride(0),
            B.stride(0),
            C.stride(0),
            M_MULTIPLE_256=m_mult_256,
            N_MULTIPLE_256=n_mult_256,
            EVEN_K=even_k,
        )
    else:
        even_k = (K % (split_k * 128)) == 0
        partial = torch.empty((split_k, M, N), device=A.device, dtype=torch.float32)
        grid = lambda meta: (
            triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]),
            split_k,
        )
        _gemm_splitk_kernel[grid](
            A,
            B,
            partial,
            M,
            N,
            K,
            m_key,
            A.stride(0),
            B.stride(0),
            partial.stride(0),
            partial.stride(1),
            SPLIT_K=split_k,
            M_MULTIPLE_256=m_mult_256,
            N_MULTIPLE_256=n_mult_256,
            EVEN_K=even_k,
        )
        total_elems = M * N
        reduce_block = 1024
        reduce_grid = (triton.cdiv(total_elems, reduce_block),)
        _splitk_reduce_kernel[reduce_grid](
            partial,
            C,
            total_elems,
            SPLIT_K=split_k,
            BLOCK_SIZE=reduce_block,
            num_warps=8,
        )

    return C


def run(A=None, B=None, **kwargs):
    if A is None:
        if "a" in kwargs:
            A = kwargs.pop("a")
        else:
            raise TypeError("run() missing required argument: 'A'")
    if B is None:
        if "b" in kwargs:
            B = kwargs.pop("b")
        else:
            raise TypeError("run() missing required argument: 'B'")
    if kwargs:
        unexpected = ", ".join(repr(k) for k in kwargs)
        raise TypeError(f"run() got unexpected keyword argument(s): {unexpected}")

    if not isinstance(A, torch.Tensor) or not isinstance(B, torch.Tensor):
        raise TypeError("Inputs A and B must be torch.Tensor instances.")

    if A.ndim < 2 or B.ndim != 2:
        raise ValueError(
            f"Expected A with ndim >= 2 and B with ndim == 2, got A.shape={tuple(A.shape)} and B.shape={tuple(B.shape)}."
        )

    if A.shape[-1] != B.shape[1]:
        raise ValueError(
            f"Incompatible inner dimensions for A @ B.T: A.shape={tuple(A.shape)}, B.shape={tuple(B.shape)}."
        )

    orig_device_a = A.device
    orig_device_b = B.device

    if orig_device_a.type == "cuda" or orig_device_b.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is not available; cannot execute Triton kernel on GPU tensors."
            )
        target_device = orig_device_a if orig_device_a.type == "cuda" else orig_device_b
    else:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is not available; a CUDA-capable GPU is required to execute this Triton kernel."
            )
        target_device = torch.device("cuda", torch.cuda.current_device())

    out_device = orig_device_a
    out_dtype = A.dtype

    batch_shape = A.shape[:-1]
    K = A.shape[-1]
    N = B.shape[0]
    M = 1
    for dim in batch_shape:
        M *= dim

    if M == 0 or N == 0:
        return torch.empty((*batch_shape, N), device=out_device, dtype=out_dtype)
    if K == 0:
        return torch.zeros((*batch_shape, N), device=out_device, dtype=out_dtype)

    if A.device == target_device:
        A_gpu = A
    elif A.device.type == "cpu" and target_device.index == torch.cuda.current_device():
        A_gpu = A.cuda()
    else:
        A_gpu = A.to(device=target_device)

    if B.device == target_device:
        B_gpu = B
    elif B.device.type == "cpu" and target_device.index == torch.cuda.current_device():
        B_gpu = B.cuda()
    else:
        B_gpu = B.to(device=target_device)

    if A_gpu.dtype != torch.float16:
        A_gpu = A_gpu.to(torch.float16)
    if B_gpu.dtype != torch.float16:
        B_gpu = B_gpu.to(torch.float16)

    A_2d = A_gpu.reshape(M, K)
    if not A_2d.is_contiguous():
        A_2d = A_2d.contiguous()
    if not B_gpu.is_contiguous():
        B_gpu = B_gpu.contiguous()

    with torch.cuda.device(target_device):
        C_gpu = _launch_gemm(A_2d, B_gpu)

    if C_gpu.dtype != out_dtype:
        C_gpu = C_gpu.to(out_dtype)

    C_gpu = C_gpu.reshape(*batch_shape, N)
    if C_gpu.device != out_device:
        return C_gpu.to(device=out_device)
    return C_gpu
