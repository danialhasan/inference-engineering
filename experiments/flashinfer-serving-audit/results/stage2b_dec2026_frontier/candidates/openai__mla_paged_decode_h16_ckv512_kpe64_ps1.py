import math

import torch
import triton
import triton.language as tl


@triton.jit
def _mla_decode(
    Q_NOPE,
    Q_PE,
    CKV,
    KPE,
    INDPTR,
    INDICES,
    SCALE,
    OUT,
    LSE,
    PART_OUT,
    PART_MAX,
    PART_SUM,
    NUM_SPLITS: tl.constexpr,
    SCALE_IS_TENSOR: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    batch = tl.program_id(0)
    split = tl.program_id(1)

    heads = tl.arange(0, 16)
    channels = tl.arange(0, 512)
    pos_channels = tl.arange(0, 64)
    tokens = tl.arange(0, BLOCK_N)

    begin = tl.load(INDPTR + batch)
    end = tl.load(INDPTR + batch + 1)
    tile_count = tl.cdiv(tl.maximum(end - begin, 0), BLOCK_N)

    # Divide whole token tiles evenly across the split CTAs for this sequence.
    first_tile = (tile_count.to(tl.int64) * split // NUM_SPLITS).to(tl.int32)
    last_tile = (tile_count.to(tl.int64) * (split + 1) // NUM_SPLITS).to(tl.int32)

    maximum = tl.full((16,), -float("inf"), tl.float32)
    mass = tl.full((16,), 0.0, tl.float32)
    acc = tl.full((16, 512), 0.0, tl.float32)

    if first_tile < last_tile:
        q_row = batch.to(tl.int64) * 16 + heads
        qn = tl.load(Q_NOPE + q_row[:, None] * 512 + channels[None, :])
        qp = tl.load(Q_PE + q_row[:, None] * 64 + pos_channels[None, :])

        if SCALE_IS_TENSOR:
            scale = tl.load(SCALE).to(tl.float32)
        else:
            scale = SCALE

        for tile in range(first_tile, last_tile):
            positions = begin.to(tl.int64) + tile.to(tl.int64) * BLOCK_N + tokens
            valid = positions < end
            pages = tl.load(INDICES + positions, valid, other=0).to(tl.int64)

            kc = tl.load(
                CKV + pages[:, None] * 512 + channels[None, :],
                valid[:, None],
                other=0,
            )
            kp = tl.load(
                KPE + pages[:, None] * 64 + pos_channels[None, :],
                valid[:, None],
                other=0,
            )

            content = tl.dot(qn, tl.trans(kc))
            position = tl.dot(qp, tl.trans(kp))
            logits = (content + position) * scale * 1.4426950408889634
            logits = tl.where(valid[None, :], logits, -float("inf"))

            next_max = tl.maximum(maximum, tl.max(logits, axis=1))
            correction = tl.exp2(maximum - next_max)
            weights = tl.exp2(logits - next_max[:, None])

            mass = mass * correction + tl.sum(weights, axis=1)
            acc = acc * correction[:, None]

            # Two BF16 terms keep the value product on the tensor cores while
            # retaining the FP32 softmax weights to near output precision.
            weights_hi = weights.to(tl.bfloat16)
            weights_lo = (weights - weights_hi.to(tl.float32)).to(tl.bfloat16)
            acc = tl.dot(weights_lo, kc, acc)
            acc = tl.dot(weights_hi, kc, acc)
            maximum = next_max

    if NUM_SPLITS == 1:
        safe_mass = tl.where(mass > 0.0, mass, 1.0)
        values = acc / safe_mass[:, None]
        lse = maximum + tl.log2(safe_mass)
        row = batch.to(tl.int64) * 16 + heads
        tl.store(OUT + row[:, None] * 512 + channels[None, :], values)
        tl.store(LSE + row, lse)
    else:
        row = (batch.to(tl.int64) * NUM_SPLITS + split) * 16 + heads
        tl.store(PART_OUT + row[:, None] * 512 + channels[None, :], acc)
        tl.store(PART_MAX + row, maximum)
        tl.store(PART_SUM + row, mass)


@triton.jit
def _merge_splits(
    PART_OUT,
    PART_MAX,
    PART_SUM,
    OUT,
    LSE,
    NUM_SPLITS: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    batch = tl.program_id(0)
    head = tl.program_id(1)
    channel_block = tl.program_id(2)

    splits = tl.arange(0, BLOCK_S)
    channels = channel_block * BLOCK_D + tl.arange(0, BLOCK_D)
    row = (batch.to(tl.int64) * NUM_SPLITS + splits) * 16 + head

    in_bounds = splits < NUM_SPLITS
    maxima = tl.load(PART_MAX + row, in_bounds, other=-float("inf"))
    masses = tl.load(PART_SUM + row, in_bounds, other=0.0)

    maximum = tl.max(maxima, axis=0)
    safe_maximum = tl.where(maximum == -float("inf"), 0.0, maximum)
    factors = tl.exp2(maxima - safe_maximum)
    mass = tl.sum(masses * factors, axis=0)
    safe_mass = tl.where(mass > 0.0, mass, 1.0)

    partial = tl.load(
        PART_OUT + row[:, None] * 512 + channels[None, :],
        in_bounds[:, None],
        other=0.0,
    )
    values = tl.sum(partial * factors[:, None], axis=0) / safe_mass
    out_row = batch.to(tl.int64) * 16 + head
    tl.store(OUT + out_row * 512 + channels, values)
    if channel_block == 0:
        tl.store(LSE + out_row, maximum + tl.log2(safe_mass))


@torch.no_grad()
def run(
    q_nope,
    q_pe,
    ckv_cache,
    kpe_cache,
    kv_indptr,
    kv_indices,
    sm_scale=1.0 / math.sqrt(192.0),
):
    tensors = (q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices)
    if not all(isinstance(tensor, torch.Tensor) for tensor in tensors):
        raise TypeError("Query, cache, and index inputs must be torch tensors.")

    if q_nope.ndim != 3 or q_nope.shape[1:] != (16, 512):
        raise ValueError("q_nope must have shape [batch_size, 16, 512].")
    batch_size = q_nope.shape[0]

    if q_pe.shape != (batch_size, 16, 64):
        raise ValueError("q_pe must have shape [batch_size, 16, 64].")
    if ckv_cache.ndim != 3 or ckv_cache.shape[1:] != (1, 512):
        raise ValueError("ckv_cache must have shape [num_pages, 1, 512].")
    if kpe_cache.shape != (ckv_cache.shape[0], 1, 64):
        raise ValueError("kpe_cache must have shape [num_pages, 1, 64].")
    if kv_indptr.shape != (batch_size + 1,) or kv_indices.ndim != 1:
        raise ValueError("kv_indptr must have batch_size + 1 entries and kv_indices must be one-dimensional.")
    if any(tensor.dtype != torch.bfloat16 for tensor in tensors[:4]):
        raise TypeError("Query and cache tensors must have dtype torch.bfloat16.")
    if any(tensor.dtype != torch.int32 for tensor in tensors[4:]):
        raise TypeError("Index tensors must have dtype torch.int32.")

    scale_is_tensor = isinstance(sm_scale, torch.Tensor)
    if scale_is_tensor:
        if sm_scale.ndim != 0 or sm_scale.dtype != torch.float32:
            raise ValueError("Tensor sm_scale must be a scalar with dtype torch.float32.")
    else:
        sm_scale = float(sm_scale)

    device_inputs = tensors + ((sm_scale,) if scale_is_tensor else ())
    if any(tensor.device.type not in ("cpu", "cuda") for tensor in device_inputs):
        raise ValueError("Inputs must be on CPU or CUDA devices.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. mla_paged_decode_h16_ckv512_kpe64_ps1 requires a CUDA GPU.")

    output_device = q_nope.device
    compute_device = next(
        (tensor.device for tensor in device_inputs if tensor.is_cuda),
        torch.device("cuda", torch.cuda.current_device()),
    )

    # Check host offsets without introducing a synchronization on the CUDA
    # serving path, where the CSR offsets and page IDs are input invariants.
    num_indices = kv_indices.numel()
    if kv_indptr.device.type == "cpu" and kv_indptr[-1].item() != num_indices:
        raise ValueError("kv_indptr[-1] must equal the number of kv_indices entries.")

    with torch.cuda.device(compute_device):
        if batch_size == 0:
            output = torch.empty((0, 16, 512), device=compute_device, dtype=torch.bfloat16)
            lse = torch.empty((0, 16), device=compute_device, dtype=torch.float32)
        elif num_indices == 0:
            output = torch.zeros(
                (batch_size, 16, 512), device=compute_device, dtype=torch.bfloat16
            )
            lse = torch.full(
                (batch_size, 16), -float("inf"), device=compute_device, dtype=torch.float32
            )
        else:
            gpu_inputs = tuple(
                tensor.cuda(device=compute_device).contiguous() for tensor in device_inputs
            )
            scale = gpu_inputs[6] if scale_is_tensor else sm_scale

            output = torch.empty(
                (batch_size, 16, 512), device=compute_device, dtype=torch.bfloat16
            )
            lse = torch.empty((batch_size, 16), device=compute_device, dtype=torch.float32)

            block_n = 32
            sm_count = torch.cuda.get_device_properties(compute_device).multi_processor_count
            average_length = triton.cdiv(num_indices, batch_size)
            num_splits = min(
                64,
                triton.cdiv(2 * sm_count, batch_size),
                triton.cdiv(average_length, 128),
            )

            if num_splits == 1:
                part_out, part_max, part_sum = output, lse, lse
            else:
                stats_shape = (batch_size, num_splits, 16)
                part_out = torch.empty(
                    (*stats_shape, 512), device=compute_device, dtype=torch.float32
                )
                part_max = torch.empty(stats_shape, device=compute_device, dtype=torch.float32)
                part_sum = torch.empty_like(part_max)

            _mla_decode[(batch_size, num_splits)](
                *gpu_inputs[:6],
                scale,
                output,
                lse,
                part_out,
                part_max,
                part_sum,
                NUM_SPLITS=num_splits,
                SCALE_IS_TENSOR=scale_is_tensor,
                BLOCK_N=block_n,
                num_warps=8,
                num_stages=1,
            )

            if num_splits > 1:
                block_d = 128
                _merge_splits[(batch_size, 16, 512 // block_d)](
                    part_out,
                    part_max,
                    part_sum,
                    output,
                    lse,
                    NUM_SPLITS=num_splits,
                    BLOCK_S=triton.next_power_of_2(num_splits),
                    BLOCK_D=block_d,
                    num_warps=4,
                )

    return output.to(output_device), lse.to(output_device)
