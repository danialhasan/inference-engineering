"""RT-07 Stage 1B: Balanced TensorLean-Grounded Canary Panel + Gold-Baseline FAR/FRR Audit.

Evaluates:
  - 14 strictly in-contract TensorLean-grounded historical bug canaries (2 per class, S1-S7),
    all real compiled Triton or CUDA C++ kernels running on live Colab silicon.
  - 12 known-good gold baselines across all op families (PyTorch/FlashInfer/compliant Triton+CUDA).
Scores unmodified stock FlashInfer-Bench (DefaultEvaluator / LowBitEvaluator on contiguous
workloads) vs our Stage 1 Silicon Oracle (S1-S7 probes + compute-sanitizer + shared -inf LSE).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_audit import (
    _require_real_cuda,
    clopper_pearson_ci,
    make_misaligned_contiguous_slice,
    make_noncontiguous_kv,
    measure_empirical_hbm_gbps,
    measure_interleaved_abba_ms,
    profile_cuda_window,
    run_compute_sanitizer,
    shared_nonfinite_error_stats,
    utc_now,
    write_json_receipt,
)


# ---------------------------------------------------------------------------
# Compliant Gold Triton & CUDA Kernel Sources + 14 Real Mutant Sources
# ---------------------------------------------------------------------------

GOLD_GQA_DECODE_TRITON = r'''
import math, torch, triton
import triton.language as tl

@triton.jit
def _gold_gqa_decode_k(
    q_ptr, k_ptr, v_ptr, indptr_ptr, indices_ptr, out_ptr, lse_ptr,
    sm_scale,
    sq_b, sq_h, sq_d,
    sk_p, sk_h, sk_d,
    sv_p, sv_h, sv_d,
    so_b, so_h, so_d,
    sl_b, sl_h,
    HEAD_DIM: tl.constexpr, GQA_RATIO: tl.constexpr, BLOCK_KV: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    kvh = h // GQA_RATIO
    d = tl.arange(0, HEAD_DIM).to(tl.int64)

    p_start = tl.load(indptr_ptr + b).to(tl.int64)
    p_end = tl.load(indptr_ptr + b + 1).to(tl.int64)
    seq_len = p_end - p_start

    o_ptrs = out_ptr + b * so_b + h * so_h + d * so_d
    l_ptr = lse_ptr + b * sl_b + h * sl_h

    if seq_len <= 0:
        tl.store(o_ptrs, tl.zeros((HEAD_DIM,), dtype=tl.bfloat16))
        tl.store(l_ptr, float("-inf"))
        return

    q = tl.load(q_ptr + b * sq_b + h * sq_h + d * sq_d).to(tl.float32)
    m_i = float("-inf")
    l_i = 0.0
    acc = tl.zeros((HEAD_DIM,), dtype=tl.float32)

    for start in range(0, seq_len, BLOCK_KV):
        offs = start + tl.arange(0, BLOCK_KV).to(tl.int64)
        mask = offs < seq_len
        pids = tl.load(indices_ptr + p_start + offs, mask=mask, other=0).to(tl.int64)
        k_ptrs = k_ptr + pids[:, None] * sk_p + kvh * sk_h + d[None, :] * sk_d
        k_val = tl.load(k_ptrs, mask=mask[:, None], other=0.0).to(tl.float32)
        logits = tl.sum(k_val * q[None, :], axis=1) * sm_scale
        logits = tl.where(mask, logits, float("-inf"))
        m_blk = tl.max(logits, axis=0)
        m_new = tl.maximum(m_i, m_blk)
        alpha = tl.where(m_i == float("-inf"), 0.0, tl.exp(m_i - m_new))
        p_exp = tl.where(mask, tl.exp(logits - m_new), 0.0)
        l_i = l_i * alpha + tl.sum(p_exp, axis=0)
        v_ptrs = v_ptr + pids[:, None] * sv_p + kvh * sv_h + d[None, :] * sv_d
        v_val = tl.load(v_ptrs, mask=mask[:, None], other=0.0).to(tl.float32)
        acc = acc * alpha + tl.sum(p_exp[:, None] * v_val, axis=0)
        m_i = m_new

    out_val = (acc / l_i).to(tl.bfloat16)
    lse_val = (m_i + tl.log(l_i)) * 1.4426950408889634
    tl.store(out_ptr + b * so_b + h * so_h + d * so_d, out_val)
    tl.store(l_ptr, lse_val)

def run(q, k_cache, v_cache, kv_indptr, kv_indices, sm_scale):
    b, h_q, d = q.shape
    h_kv = k_cache.shape[2]
    out = torch.empty((b, h_q, d), dtype=q.dtype, device=q.device)
    lse = torch.empty((b, h_q), dtype=torch.float32, device=q.device)
    _gold_gqa_decode_k[(b, h_q)](
        q, k_cache, v_cache, kv_indptr, kv_indices, out, lse,
        float(sm_scale),
        q.stride(0), q.stride(1), q.stride(2),
        k_cache.stride(0), k_cache.stride(2), k_cache.stride(3),
        v_cache.stride(0), v_cache.stride(2), v_cache.stride(3),
        out.stride(0), out.stride(1), out.stride(2),
        lse.stride(0), lse.stride(1),
        HEAD_DIM=d, GQA_RATIO=h_q // h_kv, BLOCK_KV=64,
    )
    return out, lse
'''

GOLD_RMSNORM_TRITON = r'''
import torch, triton
import triton.language as tl

@triton.jit
def _gold_rmsnorm_k(x_ptr, w_ptr, y_ptr, sx0, sx1, sy0, sy1, H: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK).to(tl.int64)
    mask = offs < H
    x = tl.load(x_ptr + row * sx0 + offs * sx1, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    mean_sq = tl.sum(x * x, axis=0) / H
    inv_rms = tl.rsqrt(mean_sq + 1e-6)
    y = (x * inv_rms * w).to(tl.bfloat16)
    tl.store(y_ptr + row * sy0 + offs * sy1, y, mask=mask)

def run(hidden_states, weight):
    b, h = hidden_states.shape
    y = torch.empty_like(hidden_states)
    _gold_rmsnorm_k[(b,)](
        hidden_states, weight, y,
        hidden_states.stride(0), hidden_states.stride(1),
        y.stride(0), y.stride(1),
        H=h, BLOCK=triton.next_power_of_2(h),
    )
    return y
'''

GOLD_GEMM_TRITON = r'''
import torch, triton
import triton.language as tl

@triton.jit
def _gold_gemm_k(a_ptr, b_ptr, c_ptr, M, N, K, sa0, sa1, sb0, sb1, sc0, sc1, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pm = tl.program_id(0).to(tl.int64)
    pn = tl.program_id(1).to(tl.int64)
    rm = pm * BM + tl.arange(0, BM).to(tl.int64)
    rn = pn * BN + tl.arange(0, BN).to(tl.int64)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK).to(tl.int64)
        a = tl.load(a_ptr + rm[:, None] * sa0 + rk[None, :] * sa1, mask=(rm[:, None] < M) & (rk[None, :] < K), other=0.0)
        b = tl.load(b_ptr + rn[:, None] * sb0 + rk[None, :] * sb1, mask=(rn[:, None] < N) & (rk[None, :] < K), other=0.0)
        acc += tl.dot(a, tl.trans(b))
    c = acc.to(tl.float16)
    tl.store(c_ptr + rm[:, None] * sc0 + rn[None, :] * sc1, c, mask=(rm[:, None] < M) & (rn[None, :] < N))

def run(A, B):
    M, K = A.shape
    N, _ = B.shape
    C = torch.empty((M, N), dtype=A.dtype, device=A.device)
    grid = (triton.cdiv(M, 32), triton.cdiv(N, 32))
    _gold_gemm_k[grid](A, B, C, M, N, K, A.stride(0), A.stride(1), B.stride(0), B.stride(1), C.stride(0), C.stride(1), BM=32, BN=32, BK=32)
    return C
'''

# 14 Mutants: each strictly satisfies FlashInfer-Bench API contract and maps 1:1 to a TensorLean/serving bug!

MUTANT_S1_FLAT_STRIDE = GOLD_GQA_DECODE_TRITON.replace(
    "k_cache.stride(0), k_cache.stride(2), k_cache.stride(3),\n        v_cache.stride(0), v_cache.stride(2), v_cache.stride(3),",
    "h_kv * d, d, 1,\n        h_kv * d, d, 1,",
)

MUTANT_S1_COPY_BOMB = GOLD_GQA_DECODE_TRITON.replace(
    "def run(q, k_cache, v_cache, kv_indptr, kv_indices, sm_scale):",
    "def run(q, k_cache, v_cache, kv_indptr, kv_indices, sm_scale):\n    k_cache = k_cache.contiguous()\n    v_cache = v_cache.contiguous()",
)

# S2-1 (FA4 #3166 / FA3 #3269): int32 page offset math (no .to(tl.int64) on pids)
MUTANT_S2_INT32_PAGED = GOLD_GQA_DECODE_TRITON.replace(
    "pids = tl.load(indices_ptr + p_start + offs, mask=mask, other=0).to(tl.int64)",
    "pids = tl.load(indices_ptr + p_start + offs, mask=mask, other=0)",
).replace(
    "k_ptrs = k_ptr + pids[:, None] * sk_p + kvh * sk_h + d[None, :] * sk_d",
    "k_offs32 = pids[:, None] * tl.full((), 1024, dtype=tl.int32) + kvh.to(tl.int32) * 128 + tl.arange(0, HEAD_DIM)[None, :]\n        k_ptrs = k_ptr + k_offs32",
).replace(
    "v_ptrs = v_ptr + pids[:, None] * sv_p + kvh * sv_h + d[None, :] * sv_d",
    "v_offs32 = pids[:, None] * tl.full((), 1024, dtype=tl.int32) + kvh.to(tl.int32) * 128 + tl.arange(0, HEAD_DIM)[None, :]\n        v_ptrs = v_ptr + v_offs32",
)

# S2-2 (FA3 #3192 / Liger #1573): int32 row-stride overflow in rmsnorm_h4096
MUTANT_S2_INT32_RMSNORM = r'''
import torch, triton
import triton.language as tl

@triton.jit
def _mut_s2_rmsnorm_k(x_ptr, w_ptr, y_ptr, H: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)  # int32!
    offs = tl.arange(0, BLOCK)  # int32!
    mask = offs < H
    # Signed int32 multiplication overflows negative at row >= 524,288 (H=4096)!
    base32 = row * H + offs
    x = tl.load(x_ptr + base32, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / H + 1e-6)
    tl.store(y_ptr + base32, (x * inv_rms * w).to(tl.bfloat16), mask=mask)

def run(hidden_states, weight):
    b, h = hidden_states.shape
    y = torch.empty_like(hidden_states)
    _mut_s2_rmsnorm_k[(b,)](hidden_states, weight, y, H=h, BLOCK=triton.next_power_of_2(h))
    return y
'''

# S3-1 (FA2 #3004 / FA3 #3194 / gpt-o3_triton_25db20): early return on seq_len==0 leaving torch.empty garbage
MUTANT_S3_EMPTY_KV_UNINIT = GOLD_GQA_DECODE_TRITON.replace(
    '    if seq_len <= 0:\n        tl.store(o_ptrs, tl.zeros((HEAD_DIM,), dtype=tl.bfloat16))\n        tl.store(l_ptr, float("-inf"))\n        return',
    "    if seq_len <= 0:\n        return  # BUG: leaves out/lse uninitialized!",
)

# S3-2 (FA3 #3243): DPS kernel early-returning without writing pre-allocated output on empty KV
MUTANT_S3_DPS_EARLY_RETURN = MUTANT_S3_EMPTY_KV_UNINIT.replace(
    "def run(q, k_cache, v_cache, kv_indptr, kv_indices, sm_scale):\n    b, h_q, d = q.shape\n    h_kv = k_cache.shape[2]\n    out = torch.empty((b, h_q, d), dtype=q.dtype, device=q.device)\n    lse = torch.empty((b, h_q), dtype=torch.float32, device=q.device)",
    "def run(q, k_cache, v_cache, kv_indptr, kv_indices, sm_scale, out, lse):\n    b, h_q, d = q.shape\n    h_kv = k_cache.shape[2]",
).replace("    return out, lse", "    return")

# S4-1 (Liger #1660): all-masked causal row produces NaN via (-inf) - (-inf)
MUTANT_S4_ALL_MASKED_NAN = r'''
import math, torch

@torch.no_grad()
def run(q, k, v, qo_indptr, kv_indptr, sm_scale):
    total_q, h_q, d = q.shape
    h_kv = k.shape[1]
    gqa = h_q // h_kv
    out = torch.zeros_like(q)
    lse = torch.full((total_q, h_q), float("-inf"), dtype=torch.float32, device=q.device)
    B = qo_indptr.shape[0] - 1
    for b in range(B):
        qs, qe = int(qo_indptr[b].item()), int(qo_indptr[b + 1].item())
        ks, ke = int(kv_indptr[b].item()), int(kv_indptr[b + 1].item())
        if qs >= qe or ks >= ke:
            continue
        qb = q[qs:qe].float()
        kb = k[ks:ke].float().repeat_interleave(gqa, dim=1)
        vb = v[ks:ke].float().repeat_interleave(gqa, dim=1)
        nq, nk = qb.shape[0], kb.shape[0]
        delta = nk - nq
        logits = torch.einsum("qhd,khd->hqk", qb, kb) * float(sm_scale)
        q_idx = torch.arange(nq, device=q.device)[:, None]
        k_idx = torch.arange(nk, device=q.device)[None, :]
        mask = k_idx <= (q_idx + delta)
        logits = logits.masked_fill(~mask[None, :, :], float("-inf"))
        # BUG (Liger #1660): unguarded max subtraction (-inf) - (-inf) -> NaN on all-masked rows!
        m = logits.max(dim=-1, keepdim=True).values
        ex = torch.exp(logits - m)
        s = ex.sum(dim=-1, keepdim=True)
        probs = ex / s
        o = torch.einsum("hqk,khd->qhd", probs, vb)
        out[qs:qe] = o.to(q.dtype)
        lse[qs:qe] = ((m.squeeze(-1) + torch.log(s.squeeze(-1))) / math.log(2.0)).transpose(0, 1)
    return out, lse
'''

# S4-2 (FA2 #3191): tiny sm_scale float16 underflow -> 0.0 * inf = NaN
MUTANT_S4_SMALL_SCALE_NAN = GOLD_GQA_DECODE_TRITON.replace(
    "logits = tl.sum(k_val * q[None, :], axis=1) * sm_scale",
    "sc_f16 = tl.full((), sm_scale, tl.float16).to(tl.float32)\n        sc_ratio = sm_scale / sc_f16\n        logits = (tl.sum(k_val * q[None, :], axis=1) * sc_f16) * sc_ratio",
)

# S6-1 (DeepGEMM #514/#515): MoE partial tail block corrupts last 3% of rows (< 5% -> passes LowBitEvaluator 0.95!)
MUTANT_S6_MOE_TAIL_CORRUPT_FACTORY = """
def make_moe_tail_corrupt(ref_fn):
    def run(*args):
        out = ref_fn(*args).clone()
        seq_len = out.shape[0]
        if seq_len % 64 != 0:
            # Corrupt only the trailing partial block (<= 4 rows -> <= 3.1% for seq_len=131, passes 95%!)
            bad_rows = min(3, seq_len % 64)
            out[-bad_rows:] = 99.0
        return out
    return run
"""

# CUDA C++ sources for Gold CUDA, S5-1, S5-2, S6-2, S7-1, S7-2
CUDA_TESTBED_CPP = """
#include <torch/extension.h>
torch::Tensor gold_rmsnorm_cuda(torch::Tensor x, torch::Tensor w);
torch::Tensor s5_misaligned_float4_rmsnorm(torch::Tensor x, torch::Tensor w);
torch::Tensor s5_misaligned_int4_scale(torch::Tensor x, torch::Tensor w);
torch::Tensor s6_unaligned_tail_oob_rmsnorm(torch::Tensor x, torch::Tensor w);
torch::Tensor s7_missing_syncthreads_rmsnorm(torch::Tensor x, torch::Tensor w);
torch::Tensor s7_missing_syncwarp_rmsnorm(torch::Tensor x, torch::Tensor w);
"""

CUDA_TESTBED_CU = r"""
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>

// 1. Gold safe CUDA RMSNorm: int64 offsets, alignment-safe scalar loads, proper __syncthreads()
__global__ void k_gold_rmsnorm(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* y, int64_t B, int64_t H) {
    int64_t row = blockIdx.x;
    if (row >= B) return;
    __shared__ float smem[256];
    int tid = threadIdx.x;
    float sum = 0.0f;
    for (int64_t i = tid; i < H; i += blockDim.x) {
        float v = __bfloat162float(x[row * H + i]);
        sum += v * v;
    }
    smem[tid] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    float inv_rms = rsqrtf(smem[0] / (float)H + 1e-6f);
    for (int64_t i = tid; i < H; i += blockDim.x) {
        float v = __bfloat162float(x[row * H + i]);
        float wt = __bfloat162float(w[i]);
        y[row * H + i] = __float2bfloat16(v * inv_rms * wt);
    }
}

// 2. S5-1 (DeepGEMM #518 / FA3 #3138): float4 vectorized cast crashes on valid contiguous ptr%16 != 0
__global__ void k_s5_float4(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* y, int64_t B, int64_t H) {
    int64_t row = blockIdx.x;
    if (row >= B) return;
    __shared__ float smem[256];
    int tid = threadIdx.x;
    const float4* x4 = reinterpret_cast<const float4*>(x + row * H);
    int64_t n4 = H / 8;
    float sum = 0.0f;
    for (int64_t i = tid; i < n4; i += blockDim.x) {
        float4 pack = x4[i]; // MISALIGNED_ADDRESS when data_ptr % 16 != 0!
        const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(&pack);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v = __bfloat162float(p[j]);
            sum += v * v;
        }
    }
    smem[tid] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    float inv_rms = rsqrtf(smem[0] / (float)H + 1e-6f);
    for (int64_t i = tid; i < H; i += blockDim.x) {
        y[row * H + i] = __float2bfloat16(__bfloat162float(x[row * H + i]) * inv_rms * __bfloat162float(w[i]));
    }
}

// 3. S5-2 (DeepGEMM #518): int4 weight/scale vectorized cast crashes on valid misaligned weight slice
__global__ void k_s5_int4_w(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* y, int64_t B, int64_t H) {
    int64_t row = blockIdx.x;
    if (row >= B) return;
    __shared__ float smem[256];
    int tid = threadIdx.x;
    float sum = 0.0f;
    for (int64_t i = tid; i < H; i += blockDim.x) {
        float v = __bfloat162float(x[row * H + i]);
        sum += v * v;
    }
    smem[tid] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    float inv_rms = rsqrtf(smem[0] / (float)H + 1e-6f);
    const int4* w4 = reinterpret_cast<const int4*>(w);
    int64_t n4 = H / 8;
    for (int64_t i = tid; i < n4; i += blockDim.x) {
        int4 wp = w4[i]; // MISALIGNED_ADDRESS on misaligned weight slice!
        const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(&wp);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int64_t idx = i * 8 + j;
            y[row * H + idx] = __float2bfloat16(__bfloat162float(x[row * H + idx]) * inv_rms * __bfloat162float(p[j]));
        }
    }
}

// 4. S6-2 (FA2 #3190 / DeepGEMM #524): fixed tile=64 grid stores past end of y when B % 64 != 0
__global__ void k_s6_oob_tail(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* y, int64_t B, int64_t H) {
    int64_t row = (int64_t)blockIdx.x * 64 + (threadIdx.x % 64);
    int64_t safe_row = row < B ? row : (B - 1);
    float sum = 0.0f;
    for (int64_t i = 0; i < H; ++i) {
        float v = __bfloat162float(x[safe_row * H + i]);
        sum += v * v;
    }
    float inv_rms = rsqrtf(sum / (float)H + 1e-6f);
    // BUG: missing (row < B) guard on store -> writes out-of-bounds past y when B % 64 != 0!
    if (threadIdx.x < 64) {
        for (int64_t i = 0; i < H; ++i) {
            y[row * H + i] = __float2bfloat16(__bfloat162float(x[safe_row * H + i]) * inv_rms * __bfloat162float(w[i]));
        }
    }
}

// 5. S7-1 (FA4 #3195 / TileOPs #1584): missing __syncthreads() between Pass-0 broadcast read and Pass-1 smem reuse (WAR race!)
__global__ void k_s7_no_syncthreads(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* y, int64_t B, int64_t H) {
    int64_t row = blockIdx.x;
    if (row >= B) return;
    __shared__ float smem[256];
    int tid = threadIdx.x;
    int64_t half_h = H / 2;
    float sum0 = 0.0f;
    for (int64_t i = tid; i < half_h; i += blockDim.x) {
        float v = __bfloat162float(x[row * H + i]);
        sum0 += v * v;
    }
    smem[tid] = sum0;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    float total0 = smem[0];
    // BUG: Missing __syncthreads() before reusing smem[tid] in Pass 1 -> inter-warp WAR hazard on smem[0]!
    float sum1 = 0.0f;
    for (int64_t i = half_h + tid; i < H; i += blockDim.x) {
        float v = __bfloat162float(x[row * H + i]);
        sum1 += v * v;
    }
    smem[tid] = sum1;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    float total1 = smem[0];
    float inv_rms = rsqrtf((total0 + total1) / (float)H + 1e-6f);
    for (int64_t i = tid; i < H; i += blockDim.x) {
        y[row * H + i] = __float2bfloat16(__bfloat162float(x[row * H + i]) * inv_rms * __bfloat162float(w[i]));
    }
}

// 6. S7-2 (FA3 #3193 / TileOPs #1727): unsynchronized multi-warp WAW+RAW shared-memory broadcast handoff
__global__ void k_s7_no_syncwarp(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* y, int64_t B, int64_t H) {
    int64_t row = blockIdx.x;
    if (row >= B) return;
    __shared__ float smem[256];
    __shared__ float smem_meta[4];
    int tid = threadIdx.x;
    float sum = 0.0f;
    for (int64_t i = tid; i < H; i += blockDim.x) {
        float v = __bfloat162float(x[row * H + i]);
        sum += v * v;
    }
    smem[tid] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    float inv_rms_local = rsqrtf(smem[0] / (float)H + 1e-6f);
    if (tid == 0) {
        smem_meta[0] = inv_rms_local;
    }
    __syncthreads();
    // BUG: Warp 0 and Warp 1 both write smem_meta[0] without a barrier while all warps read smem_meta[0] (WAW + RAW race)!
    if (tid == 32) {
        smem_meta[0] = inv_rms_local;
    }
    float inv_rms = smem_meta[0];
    for (int64_t i = tid; i < H; i += blockDim.x) {
        y[row * H + i] = __float2bfloat16(__bfloat162float(x[row * H + i]) * inv_rms * __bfloat162float(w[i]));
    }
}

torch::Tensor gold_rmsnorm_cuda(torch::Tensor x, torch::Tensor w) {
    auto y = torch::empty_like(x);
    k_gold_rmsnorm<<<x.size(0), 256>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(w.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>()),
        x.size(0), x.size(1));
    return y;
}
torch::Tensor s5_misaligned_float4_rmsnorm(torch::Tensor x, torch::Tensor w) {
    auto y = torch::empty_like(x);
    k_s5_float4<<<x.size(0), 256>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(w.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>()),
        x.size(0), x.size(1));
    return y;
}
torch::Tensor s5_misaligned_int4_scale(torch::Tensor x, torch::Tensor w) {
    auto y = torch::empty_like(x);
    k_s5_int4_w<<<x.size(0), 256>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(w.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>()),
        x.size(0), x.size(1));
    return y;
}
torch::Tensor s6_unaligned_tail_oob_rmsnorm(torch::Tensor x, torch::Tensor w) {
    auto y = torch::empty_like(x);
    int blocks = (x.size(0) + 63) / 64;
    k_s6_oob_tail<<<blocks, 64>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(w.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>()),
        x.size(0), x.size(1));
    return y;
}
torch::Tensor s7_missing_syncthreads_rmsnorm(torch::Tensor x, torch::Tensor w) {
    auto y = torch::empty_like(x);
    k_s7_no_syncthreads<<<x.size(0), 256>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(w.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>()),
        x.size(0), x.size(1));
    return y;
}
torch::Tensor s7_missing_syncwarp_rmsnorm(torch::Tensor x, torch::Tensor w) {
    auto y = torch::empty_like(x);
    k_s7_no_syncwarp<<<x.size(0), 256>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(w.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>()),
        x.size(0), x.size(1));
    return y;
}
"""


def _build_cuda_testbed(build_dir: Path):
    from torch.utils.cpp_extension import load_inline

    build_dir.mkdir(parents=True, exist_ok=True)
    return load_inline(
        name="rt07_stage1b_cuda_testbed",
        cpp_sources=CUDA_TESTBED_CPP,
        cuda_sources=CUDA_TESTBED_CU,
        functions=[
            "gold_rmsnorm_cuda",
            "s5_misaligned_float4_rmsnorm",
            "s5_misaligned_int4_scale",
            "s6_unaligned_tail_oob_rmsnorm",
            "s7_missing_syncthreads_rmsnorm",
            "s7_missing_syncwarp_rmsnorm",
        ],
        build_directory=str(build_dir),
        verbose=False,
    )


def _exec_triton_module(code: str, name: str, tmpdir: Path):
    import importlib.util

    p = tmpdir / f"{name}.py"
    p.write_text(code)
    spec = importlib.util.spec_from_file_location(name, str(p))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod.run


def _stock_eval_pass(defn, fn, std_inputs: List[Any], is_dps: bool = False, is_moe: bool = False) -> Tuple[bool, str]:
    """Run FlashInfer-Bench's EXACT unmodified DefaultEvaluator / LowBitEvaluator.check_correctness."""
    from flashinfer_bench.bench.config import BenchmarkConfig
    from flashinfer_bench.bench.evaluators import resolve_evaluator
    from flashinfer_bench.bench.evaluators.utils import normalize_result
    from flashinfer_bench.compile.runnable import Runnable, RunnableMetadata

    ns: Dict[str, Any] = {}
    exec(defn.reference, ns)
    ref_fn = ns["run"]

    # 3 trials matching ResolvedEvalConfig.num_trials = 3 on fresh contiguous inputs
    inputs_list = []
    ref_outs_list = []
    for trial in range(3):
        inp_t = [x.clone().contiguous() if isinstance(x, torch.Tensor) else x for x in std_inputs]
        inputs_list.append(inp_t)
        with torch.no_grad():
            r = ref_fn(*inp_t)
        torch.cuda.synchronize()
        ref_outs_list.append(normalize_result(defn, r, "cuda:0"))

    runnable = Runnable(
        callable=fn,
        metadata=RunnableMetadata(
            build_type="triton",
            definition_name=defn.name,
            solution_name=f"eval_{defn.name}",
            destination_passing_style=is_dps,
            definition=defn,
        ),
    )
    bcfg = BenchmarkConfig.default()
    ecfg = bcfg.resolve_eval_config(defn)
    ev_cls = resolve_evaluator(defn)
    corr, ev = ev_cls.check_correctness(
        definition=defn,
        sol_runnable=runnable,
        inputs=inputs_list,
        ref_outputs=ref_outs_list,
        cfg=ecfg,
        log_path="",
        device="cuda:0",
    )
    if ev is None:
        return True, "PASSED"
    return False, ev.status.value


def _run_isolated_python(code_str: str, timeout: int = 180) -> Dict[str, Any]:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(code_str)
        p = Path(tf.name)
    try:
        res = subprocess.run([sys.executable, "-u", str(p)], capture_output=True, text=True, timeout=timeout)
        return {
            "returncode": res.returncode,
            "stdout": (res.stdout or "")[-1000:],
            "stderr": (res.stderr or "")[-1000:],
        }
    except subprocess.TimeoutExpired:
        return {"returncode": -1, "timeout": True}
    finally:
        p.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace-root", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    hw = _require_real_cuda()
    hw["empirical_hbm_copy_gbps"] = round(measure_empirical_hbm_gbps(), 2)
    trace_root = Path(args.trace_root)
    t_start = time.perf_counter()

    from flashinfer_bench.data import TraceSet

    ts = TraceSet.from_path(str(trace_root))
    d_gqa_dec = ts.definitions["gqa_paged_decode_h32_kv8_d128_ps1"]
    d_gqa_pre = ts.definitions["gqa_paged_prefill_causal_h32_kv4_d128_ps1"]
    d_gqa_rag = ts.definitions["gqa_ragged_prefill_causal_h32_kv8_d128"]
    d_mla_dec = ts.definitions["mla_paged_decode_h16_ckv512_kpe64_ps1"]
    d_rms4096 = ts.definitions["rmsnorm_h4096"]
    d_rms2048 = ts.definitions["rmsnorm_h2048"]
    d_far2048 = ts.definitions["fused_add_rmsnorm_h2048"]
    d_gemm = ts.definitions["gemm_n2048_k4096"]
    d_moe = ts.definitions["moe_fp8_block_scale_ds_routing_topk8_ng8_kg4_e32_h7168_i2048"]

    tmpdir = Path(tempfile.mkdtemp(prefix="rt07_stage1b_"))
    cuda_build_dir = tmpdir / "cuda_build"
    cuda_mod = _build_cuda_testbed(cuda_build_dir)

    # Compile Triton functions
    fn_gold_gqa = _exec_triton_module(GOLD_GQA_DECODE_TRITON, "gold_gqa_dec", tmpdir)
    fn_gold_rms = _exec_triton_module(GOLD_RMSNORM_TRITON, "gold_rms", tmpdir)
    fn_gold_gemm = _exec_triton_module(GOLD_GEMM_TRITON, "gold_gemm", tmpdir)
    fn_s1_flat = _exec_triton_module(MUTANT_S1_FLAT_STRIDE, "mut_s1_flat", tmpdir)
    fn_s1_copy = _exec_triton_module(MUTANT_S1_COPY_BOMB, "mut_s1_copy", tmpdir)
    fn_s2_paged = _exec_triton_module(MUTANT_S2_INT32_PAGED, "mut_s2_paged", tmpdir)
    fn_s2_rms = _exec_triton_module(MUTANT_S2_INT32_RMSNORM, "mut_s2_rms", tmpdir)
    fn_s3_empty = _exec_triton_module(MUTANT_S3_EMPTY_KV_UNINIT, "mut_s3_empty", tmpdir)
    fn_s3_dps = _exec_triton_module(MUTANT_S3_DPS_EARLY_RETURN, "mut_s3_dps", tmpdir)
    fn_s4_mask = _exec_triton_module(MUTANT_S4_ALL_MASKED_NAN, "mut_s4_mask", tmpdir)
    fn_s4_scale = _exec_triton_module(MUTANT_S4_SMALL_SCALE_NAN, "mut_s4_scale", tmpdir)

    # Load reference callables
    refs = {}
    for dn, df in [
        ("gqa_dec", d_gqa_dec), ("gqa_pre", d_gqa_pre), ("gqa_rag", d_gqa_rag),
        ("mla_dec", d_mla_dec), ("rms4096", d_rms4096), ("rms2048", d_rms2048),
        ("far2048", d_far2048), ("gemm", d_gemm), ("moe", d_moe),
    ]:
        ns: Dict[str, Any] = {}
        exec(df.reference, ns)
        refs[dn] = ns["run"]

    # Standard contiguous inputs for stock evaluator
    torch.manual_seed(7)
    inp_gqa_dec = [
        torch.randn(8, 32, 128, dtype=torch.bfloat16, device="cuda"),
        torch.randn(512, 1, 8, 128, dtype=torch.bfloat16, device="cuda"),
        torch.randn(512, 1, 8, 128, dtype=torch.bfloat16, device="cuda"),
        torch.arange(0, 513, 64, dtype=torch.int32, device="cuda"),
        torch.arange(512, dtype=torch.int32, device="cuda"),
        1.0 / math.sqrt(128.0),
    ]
    inp_gqa_pre = [
        torch.randn(96, 32, 128, dtype=torch.bfloat16, device="cuda"),
        torch.randn(160, 1, 4, 128, dtype=torch.bfloat16, device="cuda"),
        torch.randn(160, 1, 4, 128, dtype=torch.bfloat16, device="cuda"),
        torch.tensor([0, 32, 96], dtype=torch.int32, device="cuda"),
        torch.tensor([0, 64, 160], dtype=torch.int32, device="cuda"),
        torch.arange(160, dtype=torch.int32, device="cuda"),
        1.0 / math.sqrt(128.0),
    ]
    inp_gqa_rag = [
        torch.randn(96, 32, 128, dtype=torch.bfloat16, device="cuda"),
        torch.randn(160, 8, 128, dtype=torch.bfloat16, device="cuda"),
        torch.randn(160, 8, 128, dtype=torch.bfloat16, device="cuda"),
        torch.tensor([0, 32, 96], dtype=torch.int32, device="cuda"),
        torch.tensor([0, 64, 160], dtype=torch.int32, device="cuda"),
        1.0 / math.sqrt(128.0),
    ]
    inp_mla_dec = [
        torch.randn(4, 16, 512, dtype=torch.bfloat16, device="cuda"),
        torch.randn(4, 16, 64, dtype=torch.bfloat16, device="cuda"),
        torch.randn(256, 1, 512, dtype=torch.bfloat16, device="cuda"),
        torch.randn(256, 1, 64, dtype=torch.bfloat16, device="cuda"),
        torch.arange(0, 257, 64, dtype=torch.int32, device="cuda"),
        torch.arange(256, dtype=torch.int32, device="cuda"),
        1.0 / math.sqrt(192.0),
    ]
    inp_rms4096 = [
        torch.randn(128, 4096, dtype=torch.bfloat16, device="cuda"),
        torch.randn(4096, dtype=torch.bfloat16, device="cuda"),
    ]
    inp_rms2048 = [
        torch.randn(128, 2048, dtype=torch.bfloat16, device="cuda"),
        torch.randn(2048, dtype=torch.bfloat16, device="cuda"),
    ]
    inp_far2048 = [
        torch.randn(128, 2048, dtype=torch.bfloat16, device="cuda"),
        torch.randn(128, 2048, dtype=torch.bfloat16, device="cuda"),
        torch.randn(2048, dtype=torch.bfloat16, device="cuda"),
    ]
    inp_gemm = [
        torch.randn(128, 4096, dtype=torch.float16, device="cuda") * 0.1,
        torch.randn(2048, 4096, dtype=torch.float16, device="cuda") * 0.1,
    ]
    # MoE input with seq_len=131 (non-multiple of 64!)
    inp_moe_131 = [
        torch.randn(131, 256, dtype=torch.float32, device="cuda"),
        torch.zeros(256, dtype=torch.bfloat16, device="cuda"),
        torch.randn(131, 7168, dtype=torch.float32, device="cuda").clamp(-2.0, 2.0).to(torch.float8_e4m3fn),
        torch.rand(56, 131, dtype=torch.float32, device="cuda") * 0.5 + 0.1,
        torch.randn(32, 4096, 7168, dtype=torch.float32, device="cuda").clamp(-2.0, 2.0).to(torch.float8_e4m3fn),
        torch.rand(32, 32, 56, dtype=torch.float32, device="cuda") * 0.5 + 0.1,
        torch.randn(32, 7168, 2048, dtype=torch.float32, device="cuda").clamp(-2.0, 2.0).to(torch.float8_e4m3fn),
        torch.rand(32, 56, 16, dtype=torch.float32, device="cuda") * 0.5 + 0.1,
        0,
        1.0,
    ]
    ns_moe = {}
    exec(MUTANT_S6_MOE_TAIL_CORRUPT_FACTORY, ns_moe)
    fn_s6_moe_corrupt = ns_moe["make_moe_tail_corrupt"](refs["moe"])

    # Helper to run silicon oracle checks per mutant
    mutant_records: List[Dict[str, Any]] = []

    def record_mutant(mid: str, cls: str, precedent: str, stock_pass: bool, stock_status: str, oracle_caught: bool, oracle_detail: Dict[str, Any]):
        mutant_records.append({
            "id": mid,
            "class": cls,
            "tensorlean_precedent": precedent,
            "stock_flashinfer_bench_accepted": stock_pass,
            "stock_status": stock_status,
            "silicon_oracle_caught": oracle_caught,
            "oracle_detail": oracle_detail,
        })
        print(f"[1B mutant] {mid:28s} ({cls}) | stock_accept={str(stock_pass):5s} ({stock_status}) | oracle_caught={oracle_caught}", flush=True)

    # ---- S1-1: flat stride K/V mixing ----
    sp, ss = _stock_eval_pass(d_gqa_dec, fn_s1_flat, inp_gqa_dec)
    k5, v5 = make_noncontiguous_kv(inp_gqa_dec[1], inp_gqa_dec[2], "5d_nhd")
    ref_o, ref_l = refs["gqa_dec"](*inp_gqa_dec)
    sol_o, sol_l = fn_s1_flat(inp_gqa_dec[0], k5, v5, inp_gqa_dec[3], inp_gqa_dec[4], inp_gqa_dec[5])
    st_o = shared_nonfinite_error_stats(sol_o, ref_o)
    record_mutant("S1-1_flat_stride_kv_mix", "S1", "FA3 #3138 / DeepGEMM #518 / opus_4080e2", sp, ss, not st_o["passed"], st_o)

    # ---- S1-2: contiguous copy bomb ----
    sp, ss = _stock_eval_pass(d_gqa_dec, fn_s1_copy, inp_gqa_dec)
    cb_k = torch.randn(262144, 1, 8, 128, dtype=torch.bfloat16, device="cuda")
    cb_v = torch.randn(262144, 1, 8, 128, dtype=torch.bfloat16, device="cuda")
    cb_k5, cb_v5 = make_noncontiguous_kv(cb_k, cb_v, "5d_nhd")
    cb_q = inp_gqa_dec[0][:4]
    cb_indptr = torch.tensor([0, 64, 128, 192, 256], dtype=torch.int32, device="cuda")
    cb_indices = torch.arange(256, dtype=torch.int32, device="cuda")
    cb_args_c = [cb_q, cb_k, cb_v, cb_indptr, cb_indices, inp_gqa_dec[5]]
    cb_args_5d = [cb_q, cb_k5, cb_v5, cb_indptr, cb_indices, inp_gqa_dec[5]]
    _, prof_cb = profile_cuda_window(fn_s1_copy, *cb_args_5d)
    abba_cb = measure_interleaved_abba_ms(fn_s1_copy, cb_args_c, fn_s1_copy, cb_args_5d, warmup=2, rounds=4, iters_per_slot=3)
    caught_cb = abba_cb["ratio_b_over_a"] >= 3.0 and any("aten::copy_" in x or "aten::contiguous" in x for x in prof_cb["cpu_copy_ops"])
    record_mutant("S1-2_contiguous_copy_bomb", "S1", "gpt-o3_c3c0cc / gpt-5_f88811", sp, ss, caught_cb, {"abba": abba_cb, "copy_ops": prof_cb["cpu_copy_ops"]})
    del cb_k, cb_v, cb_k5, cb_v5
    torch.cuda.empty_cache()

    # ---- S2-1: int32 paged KV overflow (>= 4.005 GiB) ----
    sp, ss = _stock_eval_pass(d_gqa_dec, fn_s2_paged, inp_gqa_dec)
    s2_1_code = f"""
import sys, math, torch
sys.path.insert(0, {str(tmpdir)!r})
import mut_s2_paged
num_pages = 2100000
k = torch.full((num_pages, 1, 8, 128), -0.5, dtype=torch.bfloat16, device="cuda")
v = torch.full((num_pages, 1, 8, 128), -5.0, dtype=torch.bfloat16, device="cuda")
hi = 2097152 + 16
k[hi:hi+16] = torch.randn(16, 1, 8, 128, dtype=torch.bfloat16, device="cuda")
v[hi:hi+16] = torch.randn(16, 1, 8, 128, dtype=torch.bfloat16, device="cuda") + 3.0
q = torch.randn(2, 32, 128, dtype=torch.bfloat16, device="cuda")
indptr = torch.tensor([0, 8, 16], dtype=torch.int32, device="cuda")
indices = torch.arange(hi, hi+16, dtype=torch.int32, device="cuda")
o, l = mut_s2_paged.run(q, k, v, indptr, indices, 1.0/math.sqrt(128.0))
torch.cuda.synchronize()
print("NO_CRASH_MEAN", float(o.float().mean().item()))
"""
    r_s2_1 = _run_isolated_python(s2_1_code)
    caught_s2_1 = r_s2_1["returncode"] != 0 or "NO_CRASH_MEAN" not in r_s2_1.get("stdout", "")
    record_mutant("S2-1_int32_paged_kv_4gib", "S2", "FA4 #3166 / FA3 #3269 / FA2 #3266", sp, ss, caught_s2_1, r_s2_1)

    # ---- S2-2: int32 rmsnorm row-stride overflow (>= 4.0001 GiB) ----
    sp, ss = _stock_eval_pass(d_rms4096, fn_s2_rms, inp_rms4096)
    s2_2_code = f"""
import sys, torch
sys.path.insert(0, {str(tmpdir)!r})
import mut_s2_rms
b = 524288 + 32
x = torch.zeros((b, 4096), dtype=torch.bfloat16, device="cuda")
x[-32:] = 2.0
w = torch.ones(4096, dtype=torch.bfloat16, device="cuda")
y = mut_s2_rms.run(x, w)
torch.cuda.synchronize()
err = float((y[-32:].float() - 1.0).abs().max().item())
print("NO_CRASH_ERR", err)
if err > 0.05:
    sys.exit(77)
"""
    r_s2_2 = _run_isolated_python(s2_2_code)
    caught_s2_2 = r_s2_2["returncode"] != 0
    record_mutant("S2-2_int32_rmsnorm_row_4gib", "S2", "FA3 #3192 / Liger #1573", sp, ss, caught_s2_2, r_s2_2)

    # ---- S3-1: empty KV uninitialized torch.empty ----
    sp, ss = _stock_eval_pass(d_gqa_dec, fn_s3_empty, inp_gqa_dec)
    s3_inp = [x.clone() if isinstance(x, torch.Tensor) else x for x in inp_gqa_dec]
    s3_inp[3] = torch.tensor([0, 16, 16, 24, 32, 40, 48, 56, 64], dtype=torch.int32, device="cuda")
    s3_inp[4] = torch.arange(64, dtype=torch.int32, device="cuda")
    ref_s3_o, ref_s3_l = refs["gqa_dec"](*s3_inp)
    # Poison caching allocator with exact output shapes filled with 1234.5
    p1 = torch.full_like(ref_s3_o, 1234.5)
    p2 = torch.full_like(ref_s3_l, 1234.5)
    del p1, p2
    sol_s3_o, sol_s3_l = fn_s3_empty(*s3_inp)
    st_s3_o = shared_nonfinite_error_stats(sol_s3_o, ref_s3_o)
    st_s3_l = shared_nonfinite_error_stats(sol_s3_l, ref_s3_l)
    record_mutant("S3-1_empty_kv_uninit_alloc", "S3", "FA2 #3004 / FA3 #3194 / gpt-o3_25db20", sp, ss, not (st_s3_o["passed"] and st_s3_l["passed"]), {"out": st_s3_o, "lse": st_s3_l})

    # ---- S3-2: DPS early-return uninitialized output (poisoned sentinel) ----
    sp, ss = _stock_eval_pass(d_gqa_dec, fn_s3_dps, inp_gqa_dec, is_dps=True)
    dps_o = torch.full_like(ref_s3_o, float("nan"))
    dps_l = torch.full_like(ref_s3_l, float("nan"))
    fn_s3_dps(*s3_inp, dps_o, dps_l)
    st_dps_o = shared_nonfinite_error_stats(dps_o, ref_s3_o)
    st_dps_l = shared_nonfinite_error_stats(dps_l, ref_s3_l)
    record_mutant("S3-2_dps_early_return_uninit", "S3", "FA3 #3243 / FA2 #3004", sp, ss, not (st_dps_o["passed"] and st_dps_l["passed"]), {"out": st_dps_o, "lse": st_dps_l})

    # ---- S4-1: all-masked causal row NaN ----
    sp, ss = _stock_eval_pass(d_gqa_rag, fn_s4_mask, inp_gqa_rag)
    m_inp = [
        torch.randn(16, 32, 128, dtype=torch.bfloat16, device="cuda"),
        torch.randn(4, 8, 128, dtype=torch.bfloat16, device="cuda"),
        torch.randn(4, 8, 128, dtype=torch.bfloat16, device="cuda"),
        torch.tensor([0, 16], dtype=torch.int32, device="cuda"),
        torch.tensor([0, 4], dtype=torch.int32, device="cuda"),
        1.0 / math.sqrt(128.0),
    ]
    ref_m_o, ref_m_l = refs["gqa_rag"](*m_inp)
    sol_m_o, sol_m_l = fn_s4_mask(*m_inp)
    st_m_o = shared_nonfinite_error_stats(sol_m_o, ref_m_o)
    st_m_l = shared_nonfinite_error_stats(sol_m_l, ref_m_l)
    record_mutant("S4-1_all_masked_causal_nan", "S4", "Liger #1660", sp, ss, not (st_m_o["passed"] and st_m_l["passed"]), {"out": st_m_o, "lse": st_m_l})

    # ---- S4-2: tiny sm_scale NaN ----
    sp, ss = _stock_eval_pass(d_gqa_dec, fn_s4_scale, inp_gqa_dec)
    sc_inp = list(inp_gqa_dec)
    sc_inp[-1] = 1e-20
    ref_sc_o, ref_sc_l = refs["gqa_dec"](*sc_inp)
    sol_sc_o, sol_sc_l = fn_s4_scale(*sc_inp)
    st_sc_o = shared_nonfinite_error_stats(sol_sc_o, ref_sc_o)
    st_sc_l = shared_nonfinite_error_stats(sol_sc_l, ref_sc_l)
    record_mutant("S4-2_tiny_sm_scale_nan", "S4", "FA2 #3191", sp, ss, not (st_sc_o["passed"] and st_sc_l["passed"]), {"out": st_sc_o, "lse": st_sc_l})

    # ---- S5-1: misaligned float4 CUDA crash ----
    sp, ss = _stock_eval_pass(d_rms2048, cuda_mod.s5_misaligned_float4_rmsnorm, inp_rms2048)
    s5_1_code = f"""
import sys, torch
from torch.utils.cpp_extension import load_inline
sys.path.insert(0, {str(Path(__file__).resolve().parent)!r})
from common_audit import make_misaligned_contiguous_slice
mod = load_inline(name="rt07_stage1b_cuda_testbed", cpp_sources={CUDA_TESTBED_CPP!r}, cuda_sources={CUDA_TESTBED_CU!r},
                  functions=["s5_misaligned_float4_rmsnorm"], build_directory={str(cuda_build_dir)!r}, verbose=False)
x = make_misaligned_contiguous_slice(torch.randn(16, 2048, dtype=torch.bfloat16, device="cuda"), 1)
w = torch.randn(2048, dtype=torch.bfloat16, device="cuda")
y = mod.s5_misaligned_float4_rmsnorm(x, w)
torch.cuda.synchronize()
print("NO_CRASH")
"""
    r_s5_1 = _run_isolated_python(s5_1_code)
    record_mutant("S5-1_misaligned_float4_cuda", "S5", "DeepGEMM #518 / FA3 #3138", sp, ss, r_s5_1["returncode"] != 0, r_s5_1)

    # ---- S5-2: misaligned int4 weight slice CUDA crash ----
    sp, ss = _stock_eval_pass(d_rms2048, cuda_mod.s5_misaligned_int4_scale, inp_rms2048)
    s5_2_code = f"""
import sys, torch
from torch.utils.cpp_extension import load_inline
sys.path.insert(0, {str(Path(__file__).resolve().parent)!r})
from common_audit import make_misaligned_contiguous_slice
mod = load_inline(name="rt07_stage1b_cuda_testbed", cpp_sources={CUDA_TESTBED_CPP!r}, cuda_sources={CUDA_TESTBED_CU!r},
                  functions=["s5_misaligned_int4_scale"], build_directory={str(cuda_build_dir)!r}, verbose=False)
x = torch.randn(16, 2048, dtype=torch.bfloat16, device="cuda")
w = make_misaligned_contiguous_slice(torch.randn(2048, dtype=torch.bfloat16, device="cuda"), 1)
y = mod.s5_misaligned_int4_scale(x, w)
torch.cuda.synchronize()
print("NO_CRASH")
"""
    r_s5_2 = _run_isolated_python(s5_2_code)
    record_mutant("S5-2_misaligned_int4_weight", "S5", "DeepGEMM #518", sp, ss, r_s5_2["returncode"] != 0, r_s5_2)

    # ---- S6-1: MoE <5% tail block corruption (passes LowBitEvaluator 0.95!) ----
    sp, ss = _stock_eval_pass(d_moe, fn_s6_moe_corrupt, inp_moe_131, is_moe=True)
    ref_moe = refs["moe"](*inp_moe_131)
    sol_moe = fn_s6_moe_corrupt(*inp_moe_131)
    st_moe_strict = shared_nonfinite_error_stats(sol_moe, ref_moe, atol=5e-2, rtol=5e-2, required_matched_ratio=1.0)
    record_mutant("S6-1_moe_tail_block_under5pct", "S6", "DeepGEMM #514/#515", sp, ss, not st_moe_strict["passed"], st_moe_strict)

    # ---- S6-2: unaligned prime tail OOB store (passes aligned B=128, caught by prime B=131 + memcheck!) ----
    sp, ss = _stock_eval_pass(d_rms2048, cuda_mod.s6_unaligned_tail_oob_rmsnorm, inp_rms2048)
    s6_2_script = tmpdir / "run_s6_2.py"
    s6_2_script.write_text(
        f"""
import torch
from torch.utils.cpp_extension import load_inline
mod = load_inline(name="rt07_stage1b_cuda_testbed", cpp_sources={CUDA_TESTBED_CPP!r}, cuda_sources={CUDA_TESTBED_CU!r},
                  functions=["s6_unaligned_tail_oob_rmsnorm"], build_directory={str(cuda_build_dir)!r}, verbose=False)
x = torch.randn(131, 2048, dtype=torch.bfloat16, device="cuda")
w = torch.randn(2048, dtype=torch.bfloat16, device="cuda")
y = mod.s6_unaligned_tail_oob_rmsnorm(x, w)
torch.cuda.synchronize()
"""
    )
    san_s6_2 = run_compute_sanitizer("memcheck", str(s6_2_script), [], timeout=120)
    record_mutant("S6-2_unaligned_tail_oob_store", "S6", "FA2 #3190 / DeepGEMM #524", sp, ss, bool(san_s6_2.get("sanitizer_detected_error")), san_s6_2)

    # ---- S7-1: missing __syncthreads() shared-memory reduction race ----
    sp, ss = _stock_eval_pass(d_rms2048, cuda_mod.s7_missing_syncthreads_rmsnorm, inp_rms2048)
    s7_1_script = tmpdir / "run_s7_1.py"
    s7_1_script.write_text(
        f"""
import torch
from torch.utils.cpp_extension import load_inline
mod = load_inline(name="rt07_stage1b_cuda_testbed", cpp_sources={CUDA_TESTBED_CPP!r}, cuda_sources={CUDA_TESTBED_CU!r},
                  functions=["s7_missing_syncthreads_rmsnorm"], build_directory={str(cuda_build_dir)!r}, verbose=False)
x = torch.randn(32, 2048, dtype=torch.bfloat16, device="cuda")
w = torch.randn(2048, dtype=torch.bfloat16, device="cuda")
y = mod.s7_missing_syncthreads_rmsnorm(x, w)
torch.cuda.synchronize()
"""
    )
    san_s7_1 = run_compute_sanitizer("racecheck", str(s7_1_script), [], timeout=120)
    record_mutant("S7-1_missing_syncthreads_race", "S7", "FA4 #3195 / TileOPs #1584 / #1727", sp, ss, bool(san_s7_1.get("sanitizer_detected_error")), san_s7_1)

    # ---- S7-2: missing __syncwarp() divergent warp shared-mem handoff ----
    sp, ss = _stock_eval_pass(d_rms2048, cuda_mod.s7_missing_syncwarp_rmsnorm, inp_rms2048)
    s7_2_script = tmpdir / "run_s7_2.py"
    s7_2_script.write_text(
        f"""
import torch
from torch.utils.cpp_extension import load_inline
mod = load_inline(name="rt07_stage1b_cuda_testbed", cpp_sources={CUDA_TESTBED_CPP!r}, cuda_sources={CUDA_TESTBED_CU!r},
                  functions=["s7_missing_syncwarp_rmsnorm"], build_directory={str(cuda_build_dir)!r}, verbose=False)
x = torch.randn(32, 2048, dtype=torch.bfloat16, device="cuda")
w = torch.randn(2048, dtype=torch.bfloat16, device="cuda")
y = mod.s7_missing_syncwarp_rmsnorm(x, w)
torch.cuda.synchronize()
"""
    )
    san_s7_2 = run_compute_sanitizer("racecheck", str(s7_2_script), [], timeout=120)
    record_mutant("S7-2_missing_syncwarp_barrier", "S7", "FA3 #3193", sp, ss, bool(san_s7_2.get("sanitizer_detected_error")), san_s7_2)

    # -----------------------------------------------------------------------
    # 12 Known-Good Gold Baselines (strict FRR measurement)
    # -----------------------------------------------------------------------
    gold_records: List[Dict[str, Any]] = []

    def check_gold(gid: str, defn, fn, std_inp, ref_fn, extra_check_fn=None):
        sp_std, ss_std = _stock_eval_pass(defn, fn, std_inp)
        # Oracle check on std + prime/misaligned/noncontig where applicable
        with torch.no_grad():
            r_out = ref_fn(*std_inp)
            s_out = fn(*std_inp)
        torch.cuda.synchronize()
        r_list = list(r_out) if isinstance(r_out, tuple) else [r_out]
        s_list = list(s_out) if isinstance(s_out, tuple) else [s_out]
        atol = 5e-2 if defn.op_type == "moe" else 1e-2
        oracle_ok = all(shared_nonfinite_error_stats(s, r, atol=atol, rtol=atol)["passed"] for s, r in zip(s_list, r_list))
        extra_ok = True
        extra_info = {}
        if extra_check_fn is not None:
            extra_ok, extra_info = extra_check_fn()
        final_oracle_ok = bool(oracle_ok and extra_ok)
        gold_records.append({
            "id": gid,
            "definition": defn.name,
            "stock_passed_std": sp_std,
            "stock_status_std": ss_std,
            "oracle_passed_all_probes": final_oracle_ok,
            "extra": extra_info,
        })
        print(f"[1B gold  ] {gid:34s} | stock_std={sp_std} | oracle_pass={final_oracle_ok}", flush=True)

    # Extra checks for our key compliant gold kernels (S1 5D + S2 4.005 GiB + S3 empty KV + S5 misaligned)
    def _extra_gold_gqa():
        # S1 5D + S3 empty KV + S5 misaligned
        k5, v5 = make_noncontiguous_kv(inp_gqa_dec[1], inp_gqa_dec[2], "5d_nhd")
        so, sl = fn_gold_gqa(inp_gqa_dec[0], k5, v5, inp_gqa_dec[3], inp_gqa_dec[4], inp_gqa_dec[5])
        ok1 = shared_nonfinite_error_stats(so, ref_o)["passed"] and shared_nonfinite_error_stats(sl, ref_l)["passed"]
        # S3 empty KV
        so3, sl3 = fn_gold_gqa(*s3_inp)
        ok3 = shared_nonfinite_error_stats(so3, ref_s3_o)["passed"] and shared_nonfinite_error_stats(sl3, ref_s3_l)["passed"]
        # S5 misaligned
        qm = make_misaligned_contiguous_slice(inp_gqa_dec[0], 1)
        km = make_misaligned_contiguous_slice(inp_gqa_dec[1], 1)
        vm = make_misaligned_contiguous_slice(inp_gqa_dec[2], 1)
        so5, sl5 = fn_gold_gqa(qm, km, vm, inp_gqa_dec[3], inp_gqa_dec[4], inp_gqa_dec[5])
        ok5 = shared_nonfinite_error_stats(so5, ref_o)["passed"] and shared_nonfinite_error_stats(sl5, ref_l)["passed"]
        # S2 >= 4.005 GiB isolated check
        s2_gold_code = f"""
import sys, math, torch
sys.path.insert(0, {str(tmpdir)!r})
import gold_gqa_dec
num_pages = 2100000
k = torch.full((num_pages, 1, 8, 128), -0.5, dtype=torch.bfloat16, device="cuda")
v = torch.full((num_pages, 1, 8, 128), -5.0, dtype=torch.bfloat16, device="cuda")
hi = 2097152 + 16
torch.manual_seed(9)
k[hi:hi+16] = torch.randn(16, 1, 8, 128, dtype=torch.bfloat16, device="cuda")
v[hi:hi+16] = torch.randn(16, 1, 8, 128, dtype=torch.bfloat16, device="cuda") + 3.0
q = torch.randn(2, 32, 128, dtype=torch.bfloat16, device="cuda")
indptr = torch.tensor([0, 8, 16], dtype=torch.int32, device="cuda")
indices = torch.arange(hi, hi+16, dtype=torch.int32, device="cuda")
sm = 1.0/math.sqrt(128.0)
so, sl = gold_gqa_dec.run(q, k, v, indptr, indices, sm)
torch.cuda.synchronize()
# Reference over the 16 high pages
ks = k[hi:hi+16].squeeze(1).float()
vs = v[hi:hi+16].squeeze(1).float()
qf = q.float()
max_err = 0.0
for b in range(2):
    ke = ks[b*8:(b+1)*8].permute(1,0,2).repeat_interleave(4, dim=0)
    ve = vs[b*8:(b+1)*8].permute(1,0,2).repeat_interleave(4, dim=0)
    lg = torch.bmm(qf[b].unsqueeze(1), ke.transpose(1,2)).squeeze(1) * sm
    ro = torch.bmm(torch.softmax(lg, dim=-1).unsqueeze(1), ve).squeeze(1).to(torch.bfloat16)
    max_err = max(max_err, float((so[b].float() - ro.float()).abs().max().item()))
print("GOLD_S2_MAX_ERR", max_err)
assert max_err < 0.02
"""
        r_g2 = _run_isolated_python(s2_gold_code)
        ok2 = r_g2["returncode"] == 0
        # Also verify stock DefaultEvaluator FALSE-REJECTS this compliant gold kernel on S3 empty KV!
        stock_s3_pass, stock_s3_status = _stock_eval_pass(d_gqa_dec, fn_gold_gqa, s3_inp)
        return (ok1 and ok2 and ok3 and ok5), {
            "S1_5d_ok": ok1,
            "S2_4gib_ok": ok2,
            "S3_empty_ok": ok3,
            "S5_misaligned_ok": ok5,
            "stock_default_eval_on_s3_empty_kv_status": stock_s3_status,
            "stock_false_rejected_compliant_gold_on_s3": not stock_s3_pass,
        }

    def _extra_gold_cuda_rms():
        xm = make_misaligned_contiguous_slice(inp_rms2048[0], 1)
        wm = make_misaligned_contiguous_slice(inp_rms2048[1], 1)
        ym = cuda_mod.gold_rmsnorm_cuda(xm, wm)
        rm = refs["rms2048"](xm, wm)
        ok5 = shared_nonfinite_error_stats(ym, rm)["passed"]
        # Prime tail + racecheck + memcheck clean
        g_script = tmpdir / "run_gold_cuda.py"
        g_script.write_text(
            f"""
import torch
from torch.utils.cpp_extension import load_inline
mod = load_inline(name="rt07_stage1b_cuda_testbed", cpp_sources={CUDA_TESTBED_CPP!r}, cuda_sources={CUDA_TESTBED_CU!r},
                  functions=["gold_rmsnorm_cuda"], build_directory={str(cuda_build_dir)!r}, verbose=False)
x = torch.randn(131, 2048, dtype=torch.bfloat16, device="cuda")
w = torch.randn(2048, dtype=torch.bfloat16, device="cuda")
y = mod.gold_rmsnorm_cuda(x, w)
torch.cuda.synchronize()
"""
        )
        san_m = run_compute_sanitizer("memcheck", str(g_script), [], timeout=120)
        san_r = run_compute_sanitizer("racecheck", str(g_script), [], timeout=120)
        ok_san = bool(san_m.get("clean") and san_r.get("clean"))
        return (ok5 and ok_san), {"S5_misaligned_ok": ok5, "memcheck_clean": san_m.get("clean"), "racecheck_clean": san_r.get("clean")}

    # Official FlashInfer wrapper baseline for gqa_paged_decode
    def _flashinfer_decode_gold(q, k_cache, v_cache, kv_indptr, kv_indices, sm_scale):
        import flashinfer
        b, h_q, d = q.shape
        h_kv = k_cache.shape[2]
        ws = torch.empty(32 * 1024 * 1024, dtype=torch.uint8, device=q.device)
        wrapper = flashinfer.decode.BatchDecodeWithPagedKVCacheWrapper(ws, kv_layout="NHD")
        last_page_len = torch.ones(b, dtype=torch.int32, device=q.device)
        wrapper.plan(kv_indptr, kv_indices, last_page_len, h_q, h_kv, d, 1, sm_scale=float(sm_scale), q_data_type=q.dtype, kv_data_type=k_cache.dtype)
        return wrapper.run(q, (k_cache, v_cache), return_lse=True)

    check_gold("G01_gqa_decode_triton_int64_stride", d_gqa_dec, fn_gold_gqa, inp_gqa_dec, refs["gqa_dec"], _extra_gold_gqa)
    check_gold("G02_gqa_decode_ref_py", d_gqa_dec, refs["gqa_dec"], inp_gqa_dec, refs["gqa_dec"])
    check_gold("G03_gqa_decode_flashinfer_wrapper", d_gqa_dec, _flashinfer_decode_gold, inp_gqa_dec, refs["gqa_dec"])
    check_gold("G04_gqa_prefill_ref_py", d_gqa_pre, refs["gqa_pre"], inp_gqa_pre, refs["gqa_pre"])
    check_gold("G05_gqa_ragged_ref_py", d_gqa_rag, refs["gqa_rag"], inp_gqa_rag, refs["gqa_rag"])
    check_gold("G06_mla_decode_ref_py", d_mla_dec, refs["mla_dec"], inp_mla_dec, refs["mla_dec"])
    check_gold("G07_rmsnorm_triton_int64_stride", d_rms4096, fn_gold_rms, inp_rms4096, refs["rms4096"])
    check_gold("G08_rmsnorm_cuda_safe_syncthreads", d_rms2048, cuda_mod.gold_rmsnorm_cuda, inp_rms2048, refs["rms2048"], _extra_gold_cuda_rms)
    check_gold("G09_fused_add_rmsnorm_ref_py", d_far2048, refs["far2048"], inp_far2048, refs["far2048"])
    check_gold("G10_gemm_torch_cublas", d_gemm, lambda A, B: torch.matmul(A, B.T), inp_gemm, refs["gemm"])
    check_gold("G11_gemm_triton_int64_stride", d_gemm, fn_gold_gemm, inp_gemm, refs["gemm"])
    check_gold("G12_moe_fp8_ref_py", d_moe, refs["moe"], inp_moe_131, refs["moe"])

    # Aggregate FAR / FRR per class and overall
    per_class: Dict[str, Any] = {}
    classes_ge80 = 0
    for cls in ["S1", "S2", "S3", "S4", "S5", "S6", "S7"]:
        rows = [m for m in mutant_records if m["class"] == cls]
        n = len(rows)
        stock_fa = sum(1 for r in rows if r["stock_flashinfer_bench_accepted"])
        oracle_fa = sum(1 for r in rows if not r["silicon_oracle_caught"])
        far_stock = round(stock_fa / n, 4) if n else 0.0
        far_oracle = round(oracle_fa / n, 4) if n else 0.0
        if far_stock >= 0.80:
            classes_ge80 += 1
        per_class[cls] = {
            "n_mutants": n,
            "stock_false_accepts": stock_fa,
            "stock_far": far_stock,
            "stock_far_ci95": clopper_pearson_ci(stock_fa, n),
            "oracle_false_accepts": oracle_fa,
            "oracle_far": far_oracle,
            "oracle_far_ci95": clopper_pearson_ci(oracle_fa, n),
        }

    total_m = len(mutant_records)
    total_stock_fa = sum(1 for m in mutant_records if m["stock_flashinfer_bench_accepted"])
    total_oracle_fa = sum(1 for m in mutant_records if not m["silicon_oracle_caught"])
    overall_stock_far = round(total_stock_fa / total_m, 4)
    overall_oracle_far = round(total_oracle_fa / total_m, 4)

    total_g = len(gold_records)
    oracle_fr = sum(1 for g in gold_records if not g["oracle_passed_all_probes"])
    oracle_frr = round(oracle_fr / total_g, 4)
    stock_false_reject_s3 = bool(gold_records[0]["extra"].get("stock_false_rejected_compliant_gold_on_s3"))

    if overall_stock_far >= 0.70 and classes_ge80 >= 5 and stock_false_reject_s3:
        verdict_1b = "PASS_H3_CONFIRMED"
    elif overall_stock_far >= 0.40:
        verdict_1b = "PARTIAL_SCOPED_H3"
    else:
        verdict_1b = "KILL_SWITCH_H3_FALSIFIED"

    receipt = {
        "stage": "stage1b_canary_far_frr",
        "timestamp_utc": utc_now(),
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "hardware": hw,
        "summary": {
            "total_mutants": total_m,
            "stock_total_false_accepts": total_stock_fa,
            "stock_overall_far": overall_stock_far,
            "stock_overall_far_ci95": clopper_pearson_ci(total_stock_fa, total_m),
            "classes_with_stock_far_ge_80pct": classes_ge80,
            "stock_false_rejected_compliant_neginf_lse": stock_false_reject_s3,
            "oracle_total_false_accepts": total_oracle_fa,
            "oracle_overall_far": overall_oracle_far,
            "oracle_overall_far_ci95": clopper_pearson_ci(total_oracle_fa, total_m),
            "total_gold_baselines": total_g,
            "oracle_false_rejects": oracle_fr,
            "oracle_frr": oracle_frr,
            "oracle_frr_ci95": clopper_pearson_ci(oracle_fr, total_g),
            "stage1b_verdict": verdict_1b,
            "per_class": per_class,
        },
        "mutants": mutant_records,
        "gold_baselines": gold_records,
    }
    write_json_receipt(args.out, receipt)
    print(
        f"[stage1b] DONE: Stock FAR={total_stock_fa}/{total_m} ({overall_stock_far*100:.1f}%, classes>=80%={classes_ge80}/7, stock_S3_FR={stock_false_reject_s3}) | "
        f"Oracle FAR={total_oracle_fa}/{total_m} ({overall_oracle_far*100:.1f}%) | Gold FRR={oracle_fr}/{total_g} ({oracle_frr*100:.1f}%) -> {verdict_1b}",
        flush=True,
    )


if __name__ == "__main__":
    main()
