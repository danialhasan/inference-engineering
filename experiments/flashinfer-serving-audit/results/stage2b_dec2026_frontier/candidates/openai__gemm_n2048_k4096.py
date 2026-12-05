import torch
import triton
import triton.language as tl


@triton.jit
def gemm_n2048_k4096(
    A,
    B,
    C,
    M,
    stride_am,
    stride_ak,
    stride_bn,
    stride_bk,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    N: tl.constexpr = 2048
    K: tl.constexpr = 4096

    pid = tl.program_id(0)
    tiles_m = tl.cdiv(M, BLOCK_M)
    tiles_n: tl.constexpr = N // BLOCK_N

    tiles_per_group: tl.constexpr = GROUP_M * tiles_n
    first_m = (pid // tiles_per_group) * GROUP_M
    group_m = tl.minimum(tiles_m - first_m, GROUP_M)
    in_group = pid % tiles_per_group
    tile_m = first_m + in_group % group_m
    tile_n = in_group // group_m

    rows = tile_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tile_n * BLOCK_N + tl.arange(0, BLOCK_N)
    depth = tl.arange(0, BLOCK_K)

    a_ptrs = A + rows[:, None] * stride_am + depth[None, :] * stride_ak
    b_ptrs = B + cols[:, None] * stride_bn + depth[None, :] * stride_bk
    valid_rows = rows < M

    acc = tl.full((BLOCK_M, BLOCK_N), 0, tl.float32)
    for _ in range(K // BLOCK_K):
        a = tl.load(a_ptrs, mask=valid_rows[:, None], other=0)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, tl.trans(b), acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    c_ptrs = C + rows[:, None] * N + cols[None, :]
    tl.store(c_ptrs, acc.to(tl.float16), mask=valid_rows[:, None])


def run(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    if A.ndim != 2 or A.shape[1] != 4096:
        raise ValueError("A must have shape [M, 4096].")
    if B.shape != (2048, 4096):
        raise ValueError("B must have shape [2048, 4096].")
    if A.dtype != torch.float16 or B.dtype != torch.float16:
        raise TypeError("A and B must both have dtype torch.float16.")
    if A.device.type not in ("cpu", "cuda") or B.device.type not in ("cpu", "cuda"):
        raise ValueError("A and B must be CPU or CUDA tensors.")

    output_device = A.device
    if not torch.cuda.is_available():
        if A.is_cuda or B.is_cuda:
            raise RuntimeError("CUDA is unavailable, but an input is a CUDA tensor.")
        return torch.matmul(A, B.transpose(0, 1))

    m = A.shape[0]
    if m == 0:
        return A.new_empty((0, 2048))

    if A.is_cuda:
        compute_device = A.device
    elif B.is_cuda:
        compute_device = B.device
    else:
        compute_device = torch.device("cuda", torch.cuda.current_device())

    if m <= 16:
        block_m, block_n, block_k, group_m, num_warps, num_stages = 16, 32, 64, 4, 4, 3
    elif m <= 256:
        block_m, block_n, block_k, group_m, num_warps, num_stages = 32, 64, 64, 4, 4, 3
    else:
        block_m, block_n, block_k, group_m, num_warps, num_stages = 64, 128, 32, 8, 4, 4

    with torch.cuda.device(compute_device):
        a_gpu = A if A.device == compute_device else A.cuda(device=compute_device)
        b_gpu = B if B.device == compute_device else B.cuda(device=compute_device)
        c_gpu = torch.empty((m, 2048), dtype=torch.float16, device=compute_device)

        grid = (triton.cdiv(m, block_m) * (2048 // block_n),)
        gemm_n2048_k4096[grid](
            a_gpu,
            b_gpu,
            c_gpu,
            m,
            a_gpu.stride(0),
            a_gpu.stride(1),
            b_gpu.stride(0),
            b_gpu.stride(1),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            GROUP_M=group_m,
            num_warps=num_warps,
            num_stages=num_stages,
        )

    return c_gpu.to(device=output_device)
