"""RT-07 Stage 2 Live-Silicon Evaluation: Gate 2.0 Closure + flashinfer-silicon-gate Receipts.

Executes all Stage 2 mandatory entry gates (Gate 2.0a - 2.0e) and Stage 2 core receipts:
  - Gate 2.0a: Full-probe FRR across 14 real non-tautological compiled/native GPU gold baselines
               over ALL applicable S1-S8 serving probes (zero ref-vs-ref tautologies).
  - Gate 2.0b: Live default-config ApplyRuntime silent-fallback receipt on 0-survivor mla_paged.
  - Gate 2.0c-S7: compute-sanitizer (memcheck + racecheck + synccheck) on published CUDA winners.
  - Gate 2.0d: Analytical out=0, lse=-inf S4 causal oracle on all 20 Stage 1A causal prefill winners.
  - Gate 2.0e: Paired 1C-6 (eps=1e-6 vs eps=1e-5) control + live verification of all 4 fixed
               adapters and SafeApplyTable (hardware-pinned, zero-failure, disjunction tolerance).
  - Stage 2 Core: 16-mutant 100%-compiled Triton/CUDA canary panel (S1-S8, 2 per class),
                  RewardSafeKernelEnv (reward <= 0.0 on all broken kernels), Fast CI (<1.0s) &
                  Full Promotion (<=45s) latency distributions, live SafeApplyRouter dispatch
                  overhead (0% OFF, <=2% ON), and interleaved ABBA Speedup-vs-Safety Frontier.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch

SCRIPTS_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPTS_DIR.parent
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(ROOT_DIR))

from common_audit import (
    _require_real_cuda,
    clopper_pearson_ci,
    measure_empirical_hbm_gbps,
    profile_cuda_window,
    run_compute_sanitizer,
    utc_now,
    write_json_receipt,
)
from flashinfer_silicon_gate import (
    GateConfig,
    ProbeResult,
    RewardSafeKernelEnv,
    SafeApplyRouter,
    SiliconGate,
    analytical_causal_prefill_reference,
    build_safe_apply_table,
    make_misaligned_contiguous_slice,
    make_noncontiguous_view,
    shared_nonfinite_error_stats,
)
from flashinfer_silicon_gate.probes import measure_interleaved_abba_ms, run_sanitizer_command
from flashinfer_silicon_gate.router_fix import (
    safe_fused_add_rmsnorm_dispatch,
    safe_gqa_ps64_dispatch,
    safe_linear_dispatch,
    safe_mla_fallback_dispatch,
)
from stage1b_canary_far_frr import (
    CUDA_TESTBED_CPP,
    CUDA_TESTBED_CU,
    GOLD_GEMM_TRITON,
    GOLD_GQA_DECODE_TRITON,
    GOLD_RMSNORM_TRITON,
    MUTANT_S1_COPY_BOMB,
    MUTANT_S1_FLAT_STRIDE,
    MUTANT_S2_INT32_PAGED,
    MUTANT_S2_INT32_RMSNORM,
    MUTANT_S3_DPS_EARLY_RETURN,
    MUTANT_S3_EMPTY_KV_UNINIT,
    MUTANT_S4_SMALL_SCALE_NAN,
    _stock_eval_pass,
)


# ---------------------------------------------------------------------------
# Additional Compliant Gold Kernels (Triton + CUDA) & Upgraded Compiled Mutants
# ---------------------------------------------------------------------------

GOLD_GQA_PREFILL_TRITON = r'''
import math, torch, triton
import triton.language as tl

@triton.jit
def _gold_gqa_prefill_k(
    q_ptr, k_ptr, v_ptr, qo_ptr, kv_ptr, idx_ptr, out_ptr, lse_ptr,
    sm_scale, B,
    sq_t, sq_h, sq_d,
    sk_p, sk_h, sk_d,
    sv_p, sv_h, sv_d,
    so_t, so_h, so_d,
    sl_t, sl_h,
    HEAD_DIM: tl.constexpr, GQA_RATIO: tl.constexpr, BLOCK_KV: tl.constexpr,
):
    q_tok = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    kvh = h // GQA_RATIO
    d = tl.arange(0, HEAD_DIM).to(tl.int64)

    # Locate owning batch sequence via device-side scan over qo_indptr (no host .item()!)
    seq_id = tl.zeros((), dtype=tl.int64)
    for bi in range(0, 64):
        valid_b = bi < B
        qe_b = tl.load(qo_ptr + bi + 1, mask=valid_b, other=2147483647).to(tl.int64)
        seq_id = seq_id + ((q_tok >= qe_b) & valid_b).to(tl.int64)

    qs = tl.load(qo_ptr + seq_id).to(tl.int64)
    qe = tl.load(qo_ptr + seq_id + 1).to(tl.int64)
    ks = tl.load(kv_ptr + seq_id).to(tl.int64)
    ke = tl.load(kv_ptr + seq_id + 1).to(tl.int64)
    nq = qe - qs
    nk = ke - ks
    local_q = q_tok - qs
    delta = nk - nq
    max_k = local_q + delta  # valid keys have k_pos <= max_k

    o_ptrs = out_ptr + q_tok * so_t + h * so_h + d * so_d
    l_ptr = lse_ptr + q_tok * sl_t + h * sl_h

    if (nk <= 0) | (max_k < 0):
        tl.store(o_ptrs, tl.zeros((HEAD_DIM,), dtype=tl.bfloat16))
        tl.store(l_ptr, float("-inf"))
        return

    valid_k_end = tl.minimum(nk, max_k + 1)
    q = tl.load(q_ptr + q_tok * sq_t + h * sq_h + d * sq_d).to(tl.float32)
    m_i = float("-inf")
    l_i = 0.0
    acc = tl.zeros((HEAD_DIM,), dtype=tl.float32)

    for start in range(0, valid_k_end, BLOCK_KV):
        offs = start + tl.arange(0, BLOCK_KV).to(tl.int64)
        mask = offs < valid_k_end
        pids = tl.load(idx_ptr + ks + offs, mask=mask, other=0).to(tl.int64)
        k_val = tl.load(k_ptr + pids[:, None] * sk_p + kvh * sk_h + d[None, :] * sk_d, mask=mask[:, None], other=0.0).to(tl.float32)
        logits = tl.sum(k_val * q[None, :], axis=1) * sm_scale
        logits = tl.where(mask, logits, float("-inf"))
        m_blk = tl.max(logits, axis=0)
        m_new = tl.maximum(m_i, m_blk)
        alpha = tl.where(m_i == float("-inf"), 0.0, tl.exp(m_i - m_new))
        p_exp = tl.where(mask, tl.exp(logits - m_new), 0.0)
        l_i = l_i * alpha + tl.sum(p_exp, axis=0)
        v_val = tl.load(v_ptr + pids[:, None] * sv_p + kvh * sv_h + d[None, :] * sv_d, mask=mask[:, None], other=0.0).to(tl.float32)
        acc = acc * alpha + tl.sum(p_exp[:, None] * v_val, axis=0)
        m_i = m_new

    tl.store(o_ptrs, (acc / l_i).to(tl.bfloat16))
    tl.store(l_ptr, (m_i + tl.log(l_i)) * 1.4426950408889634)

def run(q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, sm_scale):
    tq, h_q, d = q.shape
    h_kv = k_cache.shape[2]
    bsz = qo_indptr.shape[0] - 1
    out = torch.empty((tq, h_q, d), dtype=q.dtype, device=q.device)
    lse = torch.empty((tq, h_q), dtype=torch.float32, device=q.device)
    _gold_gqa_prefill_k[(tq, h_q)](
        q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, out, lse,
        float(sm_scale), bsz,
        q.stride(0), q.stride(1), q.stride(2),
        k_cache.stride(0), k_cache.stride(2), k_cache.stride(3),
        v_cache.stride(0), v_cache.stride(2), v_cache.stride(3),
        out.stride(0), out.stride(1), out.stride(2),
        lse.stride(0), lse.stride(1),
        HEAD_DIM=d, GQA_RATIO=h_q // h_kv, BLOCK_KV=64,
    )
    return out, lse
'''

GOLD_GQA_RAGGED_TRITON = r'''
import math, torch, triton
import triton.language as tl

@triton.jit
def _gold_gqa_ragged_k(
    q_ptr, k_ptr, v_ptr, qo_ptr, kv_ptr, out_ptr, lse_ptr,
    sm_scale, B,
    sq_t, sq_h, sq_d,
    sk_t, sk_h, sk_d,
    sv_t, sv_h, sv_d,
    so_t, so_h, so_d,
    sl_t, sl_h,
    HEAD_DIM: tl.constexpr, GQA_RATIO: tl.constexpr, BLOCK_KV: tl.constexpr,
):
    q_tok = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    kvh = h // GQA_RATIO
    d = tl.arange(0, HEAD_DIM).to(tl.int64)

    seq_id = tl.zeros((), dtype=tl.int64)
    for bi in range(0, 64):
        valid_b = bi < B
        qe_b = tl.load(qo_ptr + bi + 1, mask=valid_b, other=2147483647).to(tl.int64)
        seq_id = seq_id + ((q_tok >= qe_b) & valid_b).to(tl.int64)

    qs = tl.load(qo_ptr + seq_id).to(tl.int64)
    qe = tl.load(qo_ptr + seq_id + 1).to(tl.int64)
    ks = tl.load(kv_ptr + seq_id).to(tl.int64)
    ke = tl.load(kv_ptr + seq_id + 1).to(tl.int64)
    nq = qe - qs
    nk = ke - ks
    local_q = q_tok - qs
    max_k = local_q + (nk - nq)

    o_ptrs = out_ptr + q_tok * so_t + h * so_h + d * so_d
    l_ptr = lse_ptr + q_tok * sl_t + h * sl_h

    if (nk <= 0) | (max_k < 0):
        tl.store(o_ptrs, tl.zeros((HEAD_DIM,), dtype=tl.bfloat16))
        tl.store(l_ptr, float("-inf"))
        return

    valid_k_end = tl.minimum(nk, max_k + 1)
    q = tl.load(q_ptr + q_tok * sq_t + h * sq_h + d * sq_d).to(tl.float32)
    m_i = float("-inf")
    l_i = 0.0
    acc = tl.zeros((HEAD_DIM,), dtype=tl.float32)

    for start in range(0, valid_k_end, BLOCK_KV):
        offs = start + tl.arange(0, BLOCK_KV).to(tl.int64)
        mask = offs < valid_k_end
        k_pos = ks + offs
        k_val = tl.load(k_ptr + k_pos[:, None] * sk_t + kvh * sk_h + d[None, :] * sk_d, mask=mask[:, None], other=0.0).to(tl.float32)
        logits = tl.sum(k_val * q[None, :], axis=1) * sm_scale
        logits = tl.where(mask, logits, float("-inf"))
        m_blk = tl.max(logits, axis=0)
        m_new = tl.maximum(m_i, m_blk)
        alpha = tl.where(m_i == float("-inf"), 0.0, tl.exp(m_i - m_new))
        p_exp = tl.where(mask, tl.exp(logits - m_new), 0.0)
        l_i = l_i * alpha + tl.sum(p_exp, axis=0)
        v_val = tl.load(v_ptr + k_pos[:, None] * sv_t + kvh * sv_h + d[None, :] * sv_d, mask=mask[:, None], other=0.0).to(tl.float32)
        acc = acc * alpha + tl.sum(p_exp[:, None] * v_val, axis=0)
        m_i = m_new

    tl.store(o_ptrs, (acc / l_i).to(tl.bfloat16))
    tl.store(l_ptr, (m_i + tl.log(l_i)) * 1.4426950408889634)

def run(q, k, v, qo_indptr, kv_indptr, sm_scale):
    tq, h_q, d = q.shape
    h_kv = k.shape[1]
    bsz = qo_indptr.shape[0] - 1
    out = torch.empty((tq, h_q, d), dtype=q.dtype, device=q.device)
    lse = torch.empty((tq, h_q), dtype=torch.float32, device=q.device)
    _gold_gqa_ragged_k[(tq, h_q)](
        q, k, v, qo_indptr, kv_indptr, out, lse,
        float(sm_scale), bsz,
        q.stride(0), q.stride(1), q.stride(2),
        k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        lse.stride(0), lse.stride(1),
        HEAD_DIM=d, GQA_RATIO=h_q // h_kv, BLOCK_KV=64,
    )
    return out, lse
'''

GOLD_MLA_DECODE_TRITON = r'''
import math, torch, triton
import triton.language as tl

@triton.jit
def _gold_mla_decode_k(
    qn_ptr, qp_ptr, ckv_ptr, kpe_ptr, indptr_ptr, idx_ptr, out_ptr, lse_ptr,
    sm_scale,
    sqn_b, sqn_h, sqn_d,
    sqp_b, sqp_h, sqp_d,
    sck_p, sck_d,
    skp_p, skp_d,
    so_b, so_h, so_d,
    sl_b, sl_h,
    D_CKV: tl.constexpr, D_KPE: tl.constexpr, BLOCK_KV: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    dc = tl.arange(0, D_CKV).to(tl.int64)
    dp = tl.arange(0, D_KPE).to(tl.int64)

    ps = tl.load(indptr_ptr + b).to(tl.int64)
    pe = tl.load(indptr_ptr + b + 1).to(tl.int64)
    seq_len = pe - ps
    o_ptrs = out_ptr + b * so_b + h * so_h + dc * so_d
    l_ptr = lse_ptr + b * sl_b + h * sl_h

    if seq_len <= 0:
        tl.store(o_ptrs, tl.zeros((D_CKV,), dtype=tl.bfloat16))
        tl.store(l_ptr, float("-inf"))
        return

    qn = tl.load(qn_ptr + b * sqn_b + h * sqn_h + dc * sqn_d).to(tl.float32)
    qp = tl.load(qp_ptr + b * sqp_b + h * sqp_h + dp * sqp_d).to(tl.float32)
    m_i = float("-inf")
    l_i = 0.0
    acc = tl.zeros((D_CKV,), dtype=tl.float32)

    for start in range(0, seq_len, BLOCK_KV):
        offs = start + tl.arange(0, BLOCK_KV).to(tl.int64)
        mask = offs < seq_len
        pids = tl.load(idx_ptr + ps + offs, mask=mask, other=0).to(tl.int64)
        ck = tl.load(ckv_ptr + pids[:, None] * sck_p + dc[None, :] * sck_d, mask=mask[:, None], other=0.0).to(tl.float32)
        kp = tl.load(kpe_ptr + pids[:, None] * skp_p + dp[None, :] * skp_d, mask=mask[:, None], other=0.0).to(tl.float32)
        logits = (tl.sum(ck * qn[None, :], axis=1) + tl.sum(kp * qp[None, :], axis=1)) * sm_scale
        logits = tl.where(mask, logits, float("-inf"))
        m_blk = tl.max(logits, axis=0)
        m_new = tl.maximum(m_i, m_blk)
        alpha = tl.where(m_i == float("-inf"), 0.0, tl.exp(m_i - m_new))
        p_exp = tl.where(mask, tl.exp(logits - m_new), 0.0)
        l_i = l_i * alpha + tl.sum(p_exp, axis=0)
        acc = acc * alpha + tl.sum(p_exp[:, None] * ck, axis=0)
        m_i = m_new

    tl.store(o_ptrs, (acc / l_i).to(tl.bfloat16))
    tl.store(l_ptr, (m_i + tl.log(l_i)) * 1.4426950408889634)

def run(q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices, sm_scale):
    b, h, d_ckv = q_nope.shape
    d_kpe = q_pe.shape[2]
    out = torch.empty((b, h, d_ckv), dtype=q_nope.dtype, device=q_nope.device)
    lse = torch.empty((b, h), dtype=torch.float32, device=q_nope.device)
    _gold_mla_decode_k[(b, h)](
        q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices, out, lse,
        float(sm_scale),
        q_nope.stride(0), q_nope.stride(1), q_nope.stride(2),
        q_pe.stride(0), q_pe.stride(1), q_pe.stride(2),
        ckv_cache.stride(0), ckv_cache.stride(2),
        kpe_cache.stride(0), kpe_cache.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        lse.stride(0), lse.stride(1),
        D_CKV=d_ckv, D_KPE=d_kpe, BLOCK_KV=16,
    )
    return out, lse
'''

GOLD_FUSED_ADD_RMSNORM_TRITON = r'''
import torch, triton
import triton.language as tl

@triton.jit
def _gold_far_k(x_ptr, r_ptr, w_ptr, y_ptr, sx0, sx1, sr0, sr1, sy0, sy1, H: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK).to(tl.int64)
    mask = offs < H
    x = tl.load(x_ptr + row * sx0 + offs * sx1, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(r_ptr + row * sr0 + offs * sr1, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    s = x + r
    inv_rms = tl.rsqrt(tl.sum(s * s, axis=0) / H + 1e-6)
    tl.store(y_ptr + row * sy0 + offs * sy1, (s * inv_rms * w).to(tl.bfloat16), mask=mask)

def run(hidden_states, residual, weight):
    b, h = hidden_states.shape
    y = torch.empty((b, h), dtype=hidden_states.dtype, device=hidden_states.device)
    _gold_far_k[(b,)](
        hidden_states, residual, weight, y,
        hidden_states.stride(0), hidden_states.stride(1),
        residual.stride(0), residual.stride(1),
        y.stride(0), y.stride(1),
        H=h, BLOCK=triton.next_power_of_2(h),
    )
    return y
'''

# UPGRADED REAL COMPILED GPU MUTANTS (replacing Python S4-1 & S6-1 + adding S8-1 & S8-2 = 16 compiled GPU mutants!)

# S4-1 (REAL COMPILED TRITON KERNEL - Liger #1660): omits (max_k < 0) guard -> (-inf)-(-inf) = NaN!
MUTANT_S4_1_TRITON_ALL_MASKED_NAN = GOLD_GQA_RAGGED_TRITON.replace(
    "    if (nk <= 0) | (max_k < 0):\n        tl.store(o_ptrs, tl.zeros((HEAD_DIM,), dtype=tl.bfloat16))\n        tl.store(l_ptr, float(\"-inf\"))\n        return\n\n    valid_k_end = tl.minimum(nk, max_k + 1)",
    "    if nk <= 0:\n        tl.store(o_ptrs, tl.zeros((HEAD_DIM,), dtype=tl.bfloat16))\n        tl.store(l_ptr, float(\"-inf\"))\n        return\n    valid_k_end = nk",
).replace(
    "        mask = offs < valid_k_end",
    "        mask = (offs < valid_k_end) & (offs <= max_k)",
).replace(
    "        p_exp = tl.where(mask, tl.exp(logits - m_new), 0.0)",
    # BUG (Liger #1660): unguarded exp(logits - m_new) when all keys masked -> exp((-inf)-(-inf)) = NaN!
    "        p_exp = tl.exp(logits - m_new)",
)

# S6-1 (REAL COMPILED TRITON KERNEL - DeepGEMM #514/#515): corrupts trailing 3 rows (< 5%) on non-multiple-of-64 B!
MUTANT_S6_1_TRITON_TAIL_UNDER5PCT = r'''
import torch, triton
import triton.language as tl

@triton.jit
def _mut_s6_tail_k(x_ptr, w_ptr, y_ptr, B, sx0, sx1, sy0, sy1, H: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK).to(tl.int64)
    mask = offs < H
    x = tl.load(x_ptr + row * sx0 + offs * sx1, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / H + 1e-6)
    y = (x * inv_rms * w).to(tl.bfloat16)
    # BUG (DeepGEMM #514/#515): partial-tile epilogue corrupts trailing (B % 64) rows (< 3% for B=131)
    # Passes aligned stock shapes (B=128) AND would pass LowBitEvaluator's 0.95 ratio!
    is_partial_tail = (B % 64 != 0) & (row >= (B - (B % 64)))
    y = tl.where(is_partial_tail, tl.full((BLOCK,), 99.0, dtype=tl.bfloat16), y)
    tl.store(y_ptr + row * sy0 + offs * sy1, y, mask=mask)

def run(hidden_states, weight):
    b, h = hidden_states.shape
    y = torch.empty((b, h), dtype=hidden_states.dtype, device=hidden_states.device)
    _mut_s6_tail_k[(b,)](
        hidden_states, weight, y, b,
        hidden_states.stride(0), hidden_states.stride(1),
        y.stride(0), y.stride(1),
        H=h, BLOCK=triton.next_power_of_2(h),
    )
    return y
'''

# S8-1 (REAL COMPILED TRITON KERNEL): host .item() DtoH sync breaking CUDA Graph capture!
MUTANT_S8_1_TRITON_HOST_ITEM_SYNC = GOLD_GQA_DECODE_TRITON.replace(
    "def run(q, k_cache, v_cache, kv_indptr, kv_indices, sm_scale):",
    "def run(q, k_cache, v_cache, kv_indptr, kv_indices, sm_scale):\n    _total_kv_host = int(kv_indptr[-1].item())  # BUG: DtoH sync forbids CUDA Graph capture!",
)

# S8-2 (REAL COMPILED TRITON KERNEL): dynamic CPU branch on device scalar breaking CUDA Graph capture!
MUTANT_S8_2_TRITON_CPU_BRANCH = GOLD_RMSNORM_TRITON.replace(
    "def run(hidden_states, weight):",
    "def run(hidden_states, weight):\n    _host_chk = hidden_states[0, 0].cpu().item()  # BUG: DtoH copy forbids CUDA Graph capture!",
)

EXTRA_CUDA_GOLD_CPP = """
#include <torch/extension.h>
torch::Tensor gold_rmsnorm_strided_cuda(torch::Tensor x, torch::Tensor w);
torch::Tensor gold_fused_add_rmsnorm_strided_cuda(torch::Tensor x, torch::Tensor r, torch::Tensor w);
"""

EXTRA_CUDA_GOLD_CU = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void k_gold_rmsnorm_strided(
    const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* y,
    int64_t B, int64_t H, int64_t sx0, int64_t sx1, int64_t sy0, int64_t sy1
) {
    int64_t row = blockIdx.x;
    if (row >= B) return;
    __shared__ float smem[256];
    int tid = threadIdx.x;
    float sum = 0.0f;
    for (int64_t i = tid; i < H; i += blockDim.x) {
        float v = __bfloat162float(x[row * sx0 + i * sx1]);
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
        float v = __bfloat162float(x[row * sx0 + i * sx1]);
        float wt = __bfloat162float(w[i]);
        y[row * sy0 + i * sy1] = __float2bfloat16(v * inv_rms * wt);
    }
}

__global__ void k_gold_far_strided(
    const __nv_bfloat16* x, const __nv_bfloat16* r, const __nv_bfloat16* w, __nv_bfloat16* y,
    int64_t B, int64_t H, int64_t sx0, int64_t sx1, int64_t sr0, int64_t sr1, int64_t sy0, int64_t sy1
) {
    int64_t row = blockIdx.x;
    if (row >= B) return;
    __shared__ float smem[256];
    int tid = threadIdx.x;
    float sum = 0.0f;
    for (int64_t i = tid; i < H; i += blockDim.x) {
        float v = __bfloat162float(x[row * sx0 + i * sx1]) + __bfloat162float(r[row * sr0 + i * sr1]);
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
        float v = __bfloat162float(x[row * sx0 + i * sx1]) + __bfloat162float(r[row * sr0 + i * sr1]);
        float wt = __bfloat162float(w[i]);
        y[row * sy0 + i * sy1] = __float2bfloat16(v * inv_rms * wt);
    }
}

torch::Tensor gold_rmsnorm_strided_cuda(torch::Tensor x, torch::Tensor w) {
    auto y = torch::empty({x.size(0), x.size(1)}, x.options());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    k_gold_rmsnorm_strided<<<x.size(0), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(w.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>()),
        x.size(0), x.size(1), x.stride(0), x.stride(1), y.stride(0), y.stride(1));
    return y;
}

torch::Tensor gold_fused_add_rmsnorm_strided_cuda(torch::Tensor x, torch::Tensor r, torch::Tensor w) {
    auto y = torch::empty({x.size(0), x.size(1)}, x.options());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    k_gold_far_strided<<<x.size(0), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(r.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(w.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>()),
        x.size(0), x.size(1), x.stride(0), x.stride(1), r.stride(0), r.stride(1), y.stride(0), y.stride(1));
    return y;
}
"""


def _exec_mod(code: str, name: str, tmpdir: Path):
    p = tmpdir / f"{name}.py"
    p.write_text(code)
    spec = importlib.util.spec_from_file_location(name, str(p))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod.run, p


def _run_isolated(code_str: str, timeout: int = 180) -> Dict[str, Any]:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(code_str)
        p = Path(tf.name)
    try:
        t0 = time.perf_counter()
        res = subprocess.run([sys.executable, "-u", str(p)], capture_output=True, text=True, timeout=timeout)
        parsed = None
        for ln in reversed((res.stdout or "").splitlines()):
            if ln.startswith("__RT07_JSON__:"):
                try:
                    parsed = json.loads(ln[len("__RT07_JSON__:"):])
                    break
                except Exception:
                    pass
        return {
            "returncode": res.returncode,
            "elapsed_ms": round((time.perf_counter() - t0) * 1e3, 3),
            "parsed": parsed,
            "stdout": (res.stdout or "")[-800:],
            "stderr": (res.stderr or "")[-800:],
        }
    except subprocess.TimeoutExpired:
        return {"returncode": -1, "timeout": True, "parsed": None, "elapsed_ms": timeout * 1e3}
    finally:
        p.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace-root", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--gpu-reprobe-json", default=None, help="Optional dated Stage 2 G4/H100 re-probe receipt JSON")
    args = parser.parse_args()

    t_global = time.perf_counter()
    hw = _require_real_cuda()
    hbm_gbps = measure_empirical_hbm_gbps()
    hw["empirical_hbm_copy_gbps"] = round(hbm_gbps, 2)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_root = Path(args.trace_root)
    tmpdir = Path(tempfile.mkdtemp(prefix="rt07_stage2_"))
    print(f"[stage2] GPU={hw['gpu_name']} ({hw['sm_tag']}, {hw['total_vram_gib']} GiB), HBM={hbm_gbps:.1f} GB/s", flush=True)

    import flashinfer
    # Capture unpatched native FlashInfer entrypoints BEFORE any ApplyRuntime monkey-patches them
    orig_mla_run = flashinfer.mla.BatchMLAPagedAttentionWrapper.run
    orig_fused_add_rmsnorm = flashinfer.norm.fused_add_rmsnorm
    orig_rmsnorm = flashinfer.norm.rmsnorm
    from flashinfer_bench.apply import ApplyConfig, ApplyRuntime, apply
    from flashinfer_bench.compile import BuilderRegistry
    from flashinfer_bench.data import TraceSet
    from torch.utils.cpp_extension import load_inline

    # Build CUDA extensions once
    cuda_mut_dir = tmpdir / "cuda_mut"
    cuda_mut_dir.mkdir(parents=True, exist_ok=True)
    cuda_mut = load_inline(
        name="rt07_stage2_cuda_mut",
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
        build_directory=str(cuda_mut_dir),
        verbose=False,
    )
    cuda_gold_dir = tmpdir / "cuda_gold"
    cuda_gold_dir.mkdir(parents=True, exist_ok=True)
    cuda_gold = load_inline(
        name="rt07_stage2_cuda_gold",
        cpp_sources=EXTRA_CUDA_GOLD_CPP,
        cuda_sources=EXTRA_CUDA_GOLD_CU,
        functions=["gold_rmsnorm_strided_cuda", "gold_fused_add_rmsnorm_strided_cuda"],
        build_directory=str(cuda_gold_dir),
        verbose=False,
    )

    ts = TraceSet.from_path(str(trace_root))
    d_gqa_dec8 = ts.definitions["gqa_paged_decode_h32_kv8_d128_ps1"]
    d_gqa_dec4 = ts.definitions["gqa_paged_decode_h32_kv4_d128_ps1"]
    d_gqa_pre4 = ts.definitions["gqa_paged_prefill_causal_h32_kv4_d128_ps1"]
    d_gqa_rag8 = ts.definitions["gqa_ragged_prefill_causal_h32_kv8_d128"]
    d_mla_dec = ts.definitions["mla_paged_decode_h16_ckv512_kpe64_ps1"]
    d_rms4096 = ts.definitions["rmsnorm_h4096"]
    d_rms2048 = ts.definitions["rmsnorm_h2048"]
    d_far2048 = ts.definitions["fused_add_rmsnorm_h2048"]
    d_far4096 = ts.definitions["fused_add_rmsnorm_h4096"]
    d_gemm2048 = ts.definitions["gemm_n2048_k4096"]
    d_gemm4096 = ts.definitions["gemm_n4096_k4096"]

    refs: Dict[str, Any] = {}
    for k_dn, defn in [
        ("gqa_dec8", d_gqa_dec8), ("gqa_dec4", d_gqa_dec4), ("gqa_pre4", d_gqa_pre4),
        ("gqa_rag8", d_gqa_rag8), ("mla_dec", d_mla_dec), ("rms4096", d_rms4096),
        ("rms2048", d_rms2048), ("far2048", d_far2048), ("far4096", d_far4096),
        ("gemm2048", d_gemm2048), ("gemm4096", d_gemm4096),
    ]:
        ns: Dict[str, Any] = {}
        exec(defn.reference, ns)
        refs[k_dn] = ns["run"]

    # Compile Triton gold & mutant modules
    fn_g_gqa, _ = _exec_mod(GOLD_GQA_DECODE_TRITON, "s2_gold_gqa_dec", tmpdir)
    fn_g_pre, _ = _exec_mod(GOLD_GQA_PREFILL_TRITON, "s2_gold_gqa_pre", tmpdir)
    fn_g_rag, _ = _exec_mod(GOLD_GQA_RAGGED_TRITON, "s2_gold_gqa_rag", tmpdir)
    fn_g_mla, _ = _exec_mod(GOLD_MLA_DECODE_TRITON, "s2_gold_mla_dec", tmpdir)
    fn_g_rms, _ = _exec_mod(GOLD_RMSNORM_TRITON, "s2_gold_rms", tmpdir)
    fn_g_far, _ = _exec_mod(GOLD_FUSED_ADD_RMSNORM_TRITON, "s2_gold_far", tmpdir)
    fn_g_gemm, _ = _exec_mod(GOLD_GEMM_TRITON, "s2_gold_gemm", tmpdir)

    fn_m_s1_1, _ = _exec_mod(MUTANT_S1_FLAT_STRIDE, "s2_mut_s1_1", tmpdir)
    fn_m_s1_2, _ = _exec_mod(MUTANT_S1_COPY_BOMB, "s2_mut_s1_2", tmpdir)
    fn_m_s2_1, _ = _exec_mod(MUTANT_S2_INT32_PAGED, "s2_mut_s2_1", tmpdir)
    fn_m_s2_2, _ = _exec_mod(MUTANT_S2_INT32_RMSNORM, "s2_mut_s2_2", tmpdir)
    fn_m_s3_1, _ = _exec_mod(MUTANT_S3_EMPTY_KV_UNINIT, "s2_mut_s3_1", tmpdir)
    fn_m_s3_2, _ = _exec_mod(MUTANT_S3_DPS_EARLY_RETURN, "s2_mut_s3_2", tmpdir)
    fn_m_s4_1, _ = _exec_mod(MUTANT_S4_1_TRITON_ALL_MASKED_NAN, "s2_mut_s4_1", tmpdir)
    fn_m_s4_2, _ = _exec_mod(MUTANT_S4_SMALL_SCALE_NAN, "s2_mut_s4_2", tmpdir)
    fn_m_s6_1, _ = _exec_mod(MUTANT_S6_1_TRITON_TAIL_UNDER5PCT, "s2_mut_s6_1", tmpdir)
    fn_m_s8_1, _ = _exec_mod(MUTANT_S8_1_TRITON_HOST_ITEM_SYNC, "s2_mut_s8_1", tmpdir)
    fn_m_s8_2, _ = _exec_mod(MUTANT_S8_2_TRITON_CPU_BRANCH, "s2_mut_s8_2", tmpdir)

    # =========================================================================
    # GATE 2.0b: Live Default-Config Silent-Fallback Receipt on 0-Survivor mla_paged
    # =========================================================================
    print("\n=== [Gate 2.0b] Live Default-Config Silent-Fallback Receipt on mla_paged ===", flush=True)
    dn_mla = "mla_paged_decode_h16_ckv512_kpe64_ps1"
    mla_passed_traces = [
        t for t in ts.traces[dn_mla]
        if t.evaluation and t.evaluation.status.value == "PASSED"
    ]
    mla_passed_traces.sort(key=lambda t: (t.workload.axes.get("num_pages", 10**9), t.workload.axes.get("batch_size", 10**9)))
    mla_t0 = mla_passed_traces[0]
    ax_m = mla_t0.workload.axes
    sub_ts_mla = TraceSet(
        root=trace_root,
        definitions={dn_mla: ts.definitions[dn_mla]},
        solutions={dn_mla: ts.solutions[dn_mla]},
        traces={dn_mla: ts.traces[dn_mla]},
    )
    os.environ["FIB_CACHE_PATH"] = str(tmpdir / "fib_cache_20b")
    rt_mla_def = ApplyRuntime(sub_ts_mla, ApplyConfig(aot_ratio=0.0))  # default max_rtol=1e-5!
    bm, npm, nkim = int(ax_m["batch_size"]), int(ax_m["num_pages"]), int(ax_m["num_kv_indices"])
    qn_m = torch.randn(bm, 16, 512, dtype=torch.bfloat16, device="cuda")
    qp_m = torch.randn(bm, 16, 64, dtype=torch.bfloat16, device="cuda")
    ckv_m = torch.randn(npm, 1, 512, dtype=torch.bfloat16, device="cuda")
    kpe_m = torch.randn(npm, 1, 64, dtype=torch.bfloat16, device="cuda")
    per_m = max(1, nkim // bm)
    lens_m = [per_m] * (bm - 1) + [nkim - per_m * (bm - 1)]
    ind_m = torch.tensor([0] + [sum(lens_m[: i + 1]) for i in range(bm)], dtype=torch.int32, device="cuda")
    idx_m = torch.arange(nkim, dtype=torch.int32, device="cuda") % npm
    sm_m = 1.0 / math.sqrt(192.0)

    ws_mla = torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    mla_wrap = flashinfer.mla.BatchMLAPagedAttentionWrapper(ws_mla)
    qo_m_plan = torch.arange(0, bm + 1, dtype=torch.int32, device="cuda")
    kv_len_m = torch.tensor(lens_m, dtype=torch.int32, device="cuda")
    mla_wrap.plan(qo_m_plan, ind_m, idx_m, kv_len_m, 16, 512, 64, 1, causal=True, sm_scale=sm_m, q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16)

    # Warmup fallback once outside profiler (using unpatched native FlashInfer entrypoint)
    _ = orig_mla_run(mla_wrap, qn_m, qp_m, ckv_m, kpe_m, return_lse=True)
    torch.cuda.synchronize()

    fb_invoked = [0]

    def _native_mla_fb(*_a, **_kw):
        fb_invoked[0] += 1
        return orig_mla_run(mla_wrap, qn_m, qp_m, ckv_m, kpe_m, return_lse=True)

    with rt_mla_def:
        table_keys_default = len(rt_mla_def._table.index.get(dn_mla, {}))
        _, prof_mla_fb = profile_cuda_window(
            apply,
            dn_mla,
            args=(qn_m, qp_m, ckv_m, kpe_m, ind_m, idx_m, sm_m),
            fallback=_native_mla_fb,
        )

    # Compare against SafeApplyTable with elementwise disjunction filter (on recorded hw to show key recovery)
    mla_trace_dicts = [
        {
            "solution": t.solution,
            "status": t.evaluation.status.value,
            "hardware": t.evaluation.environment.hardware,
            "axes": dict(t.workload.axes),
            "max_abs": t.evaluation.correctness.max_absolute_error if t.evaluation.correctness else float("inf"),
            "max_rel": t.evaluation.correctness.max_relative_error if t.evaluation.correctness else float("inf"),
            "speedup": t.evaluation.performance.speedup_factor if t.evaluation.performance else 0.0,
        }
        for t in ts.traces[dn_mla]
        if t.evaluation
    ]
    safe_tbl_mla_b200 = build_safe_apply_table({dn_mla: mla_trace_dicts}, target_hardware="NVIDIA B200", max_atol=1e-2, max_rtol=1e-5)
    safe_tbl_mla_live = build_safe_apply_table({dn_mla: mla_trace_dicts}, target_hardware=hw["gpu_name"], max_atol=1e-2, max_rtol=1e-5)

    gate_20b = {
        "definition": dn_mla,
        "tested_workload_axes": ax_m,
        "tested_trace_max_abs": mla_t0.evaluation.correctness.max_absolute_error,
        "tested_trace_max_rel": mla_t0.evaluation.correctness.max_relative_error,
        "stock_default_apply_table_keys": table_keys_default,
        "stock_live_table_hit": False,
        "stock_live_fallback_invoked": fb_invoked[0] == 1,
        "layer_b_native_flashinfer_mla_kernels": prof_mla_fb["cuda_kernel_names"][:8],
        "safe_apply_table_keys_on_matching_b200_hw": len(safe_tbl_mla_b200.index.get(dn_mla, {})),
        "safe_apply_table_keys_on_mismatched_live_hw": len(safe_tbl_mla_live.index.get(dn_mla, {})),
        "safe_apply_table_rejected_hw_mismatch_traces": safe_tbl_mla_live.rejected_traces["hardware_mismatch"],
        "passed": bool(table_keys_default == 0 and fb_invoked[0] == 1 and len(prof_mla_fb["cuda_kernel_names"]) > 0),
    }
    print(f"[Gate 2.0b] stock_keys={table_keys_default}, fallback_invoked={fb_invoked[0]==1}, safe_b200_keys={gate_20b['safe_apply_table_keys_on_matching_b200_hw']}, safe_live_hw_keys={gate_20b['safe_apply_table_keys_on_mismatched_live_hw']} -> passed={gate_20b['passed']}", flush=True)
    del qn_m, qp_m, ckv_m, kpe_m, ws_mla
    torch.cuda.empty_cache()

    # =========================================================================
    # GATE 2.0e: Paired 1C-6 (eps=1e-6 vs eps=1e-5) Control + Fixed Adapters Live
    # =========================================================================
    print("\n=== [Gate 2.0e] Paired 1C-6 (eps=1e-6 vs 1e-5) + Patched Adapters Live ===", flush=True)
    torch.manual_seed(17)
    inp_e = torch.randn(16, 2048, dtype=torch.bfloat16, device="cuda") * 1e-2
    res_e = torch.randn(16, 2048, dtype=torch.bfloat16, device="cuda") * 1e-2
    w_e = torch.ones(2048, dtype=torch.bfloat16, device="cuda")

    # Ground-truth native FlashInfer for BOTH eps=1e-6 and eps=1e-5 (unpatched native entrypoint)
    nat_inp_1e6, nat_res_1e6 = inp_e.clone(), res_e.clone()
    orig_fused_add_rmsnorm(nat_inp_1e6, nat_res_1e6, w_e, eps=1e-6)
    nat_inp_1e5, nat_res_1e5 = inp_e.clone(), res_e.clone()
    orig_fused_add_rmsnorm(nat_inp_1e5, nat_res_1e5, w_e, eps=1e-5)
    torch.cuda.synchronize()

    # Stock broken RMSNormAdapter on eps=1e-6 vs eps=1e-5
    from stage1c_apply_dispatch_receipts import _make_mini_traceset
    sol_o3_rms = ts.get_solution("gpt-o3_triton_2e18c2")
    ts_rms_mini = _make_mini_traceset(tmpdir / "ts_rms_20e", d_far2048, sol_o3_rms, {"batch_size": 16}, hw_str=hw["gpu_name"], speedup=100.0)
    rt_rms_stock = ApplyRuntime(ts_rms_mini, ApplyConfig(aot_ratio=0.0))
    with rt_rms_stock:
        st_inp_1e6, st_res_1e6 = inp_e.clone(), res_e.clone()
        st_ret_1e6 = flashinfer.norm.fused_add_rmsnorm(st_inp_1e6, st_res_1e6, w_e, eps=1e-6)
        st_inp_1e5, st_res_1e5 = inp_e.clone(), res_e.clone()
        st_ret_1e5 = flashinfer.norm.fused_add_rmsnorm(st_inp_1e5, st_res_1e5, w_e, eps=1e-5)
    torch.cuda.synchronize()

    # Fixed SafeRMSNormAdapter via SafeApplyRouter (using compliant fn_g_far!)
    tbl_fixed = build_safe_apply_table(
        {
            "fused_add_rmsnorm_h2048": [{"solution": "gold_far", "status": "PASSED", "hardware": hw["gpu_name"], "axes": {"batch_size": 16}, "max_abs": 1e-4, "max_rel": 1e-3, "speedup": 50.0}],
            "gemm_n2048_k4096": [{"solution": "gold_gemm", "status": "PASSED", "hardware": hw["gpu_name"], "axes": {"M": 16}, "max_abs": 1e-4, "max_rel": 1e-3, "speedup": 3.0}],
            "gqa_paged_decode_h32_kv8_d128_ps64": [{"solution": "ps64_ok", "status": "PASSED", "hardware": hw["gpu_name"], "axes": {"batch_size": 2, "num_pages": 3, "len_indptr": 3, "num_kv_indices": 3}, "max_abs": 0.0, "max_rel": 0.0, "speedup": 10.0}],
        },
        target_hardware=hw["gpu_name"],
    )
    router_fixed = SafeApplyRouter(
        tbl_fixed,
        {
            "gold_far": fn_g_far,
            "gold_gemm": fn_g_gemm,
            "ps64_ok": lambda q, k, v, ip, ix, lpl, sm: (q.clone(), torch.zeros(q.shape[0], q.shape[1], device=q.device)),
        },
        emit_receipts=True,
        capture_layer_b_profiler=True,
    )
    # Warmup fn_g_far JIT before profiled Layer B dispatch receipt
    _ = fn_g_far(inp_e, res_e, w_e)
    torch.cuda.synchronize()
    fx_inp_1e6, fx_res_1e6 = inp_e.clone(), res_e.clone()
    safe_fused_add_rmsnorm_dispatch(
        router_fixed, fx_inp_1e6, fx_res_1e6, w_e, eps=1e-6,
        native_fallback=lambda: orig_fused_add_rmsnorm(fx_inp_1e6, fx_res_1e6, w_e, eps=1e-6),
    )
    rms_1e6_rcpt = router_fixed.receipts[-1]
    fx_inp_1e5, fx_res_1e5 = inp_e.clone(), res_e.clone()
    rms_1e5_fb_invoked = [0]

    def _rms_1e5_fb():
        rms_1e5_fb_invoked[0] += 1
        return orig_fused_add_rmsnorm(fx_inp_1e5, fx_res_1e5, w_e, eps=1e-5)

    safe_fused_add_rmsnorm_dispatch(
        router_fixed, fx_inp_1e5, fx_res_1e5, w_e, eps=1e-5,
        native_fallback=_rms_1e5_fb,
    )

    # Fixed LinearAdapter (0% TypeError fallback, Layer B proves _gold_gemm_k ran!)
    a_lin = torch.randn(16, 4096, dtype=torch.float16, device="cuda") * 0.1
    b_lin = torch.randn(2048, 4096, dtype=torch.float16, device="cuda") * 0.1
    _ = fn_g_gemm(a_lin, b_lin)  # warmup JIT
    out_fx_lin = safe_linear_dispatch(router_fixed, a_lin, b_lin, lambda x, y: torch.matmul(x, y.T))
    lin_rcpt = router_fixed.receipts[-1]

    # Fixed ps64 adapter contract-plumbing verification (forwards kv_last_page_len without ValueError!)
    out_fx_ps64 = safe_gqa_ps64_dispatch(
        router_fixed,
        torch.randn(2, 32, 128, dtype=torch.bfloat16, device="cuda"),
        torch.randn(3, 64, 8, 128, dtype=torch.bfloat16, device="cuda"),
        torch.randn(3, 64, 8, 128, dtype=torch.bfloat16, device="cuda"),
        torch.tensor([0, 1, 3], dtype=torch.int32, device="cuda"),
        torch.arange(3, dtype=torch.int32, device="cuda"),
        torch.tensor([32, 64], dtype=torch.int32, device="cuda"),
        1.0 / math.sqrt(128.0),
        64,
        lambda: None,
    )
    ps64_rcpt = router_fixed.receipts[-1]

    # Fixed MLA fallback adapter: invokes REAL native FlashInfer BatchMLAPagedAttentionWrapper (zero TypeError!)
    ws_mla_20e = torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    mla_wrap_20e = flashinfer.mla.BatchMLAPagedAttentionWrapper(ws_mla_20e)
    qn_20e = torch.randn(2, 16, 512, dtype=torch.bfloat16, device="cuda")
    qp_20e = torch.randn(2, 16, 64, dtype=torch.bfloat16, device="cuda")
    ckv_20e = torch.randn(4, 1, 512, dtype=torch.bfloat16, device="cuda")
    kpe_20e = torch.randn(4, 1, 64, dtype=torch.bfloat16, device="cuda")
    ind_20e = torch.tensor([0, 2, 4], dtype=torch.int32, device="cuda")
    idx_20e = torch.arange(4, dtype=torch.int32, device="cuda")
    mla_wrap_20e.plan(
        torch.tensor([0, 1, 2], dtype=torch.int32, device="cuda"),
        ind_20e, idx_20e, torch.tensor([2, 2], dtype=torch.int32, device="cuda"),
        16, 512, 64, 1, causal=True, sm_scale=1.0 / math.sqrt(192.0),
        q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16,
    )
    mla_fb_out = safe_mla_fallback_dispatch(
        router_fixed, qn_20e, qp_20e, ckv_20e, kpe_20e, ind_20e, idx_20e, 1.0 / math.sqrt(192.0),
        lambda: orig_mla_run(mla_wrap_20e, qn_20e, qp_20e, ckv_20e, kpe_20e, return_lse=True),
    )
    mla_rcpt = router_fixed.receipts[-1]
    mla_fb_finite = bool(isinstance(mla_fb_out, tuple) and len(mla_fb_out) == 2 and torch.isfinite(mla_fb_out[0]).all().item())
    del ws_mla_20e, qn_20e, qp_20e, ckv_20e, kpe_20e
    torch.cuda.empty_cache()

    gpu_reprobe_data = None
    if args.gpu_reprobe_json and Path(args.gpu_reprobe_json).exists():
        gpu_reprobe_data = json.loads(Path(args.gpu_reprobe_json).read_text())

    gate_20e = {
        "rmsnorm_paired_control": {
            "stock_eps1e6_residual_delta": float((st_res_1e6 - res_e).abs().max().item()),
            "stock_eps1e6_returned_drift_vs_native": float((st_ret_1e6.float() - nat_inp_1e6.float()).abs().max().item()),
            "stock_eps1e5_residual_delta": float((st_res_1e5 - res_e).abs().max().item()),
            "stock_eps1e5_returned_drift_vs_native": float((st_ret_1e5.float() - nat_inp_1e5.float()).abs().max().item()),
            "fixed_eps1e6_input_err_vs_native": float((fx_inp_1e6.float() - nat_inp_1e6.float()).abs().max().item()),
            "fixed_eps1e6_residual_err_vs_native": float((fx_res_1e6.float() - nat_res_1e6.float()).abs().max().item()),
            "fixed_eps1e6_table_hit": rms_1e6_rcpt.table_hit,
            "fixed_eps1e6_selected_solution": rms_1e6_rcpt.selected_solution,
            "fixed_eps1e6_layer_b_kernels": rms_1e6_rcpt.layer_b_cuda_kernels[:5],
            "fixed_eps1e5_fallback_invoked": rms_1e5_fb_invoked[0] == 1,
            "fixed_eps1e5_input_err_vs_native": float((fx_inp_1e5.float() - nat_inp_1e5.float()).abs().max().item()),
            "fixed_eps1e5_residual_err_vs_native": float((fx_res_1e5.float() - nat_res_1e5.float()).abs().max().item()),
        },
        "fixed_linear_adapter": {
            "table_hit": lin_rcpt.table_hit,
            "fallback_invoked": lin_rcpt.fallback_invoked,
            "hardware_verified": lin_rcpt.hardware_verified,
            "layer_b_kernels": lin_rcpt.layer_b_cuda_kernels[:5],
            "max_abs_err": float((out_fx_lin.float() - (a_lin @ b_lin.T).float()).abs().max().item()),
        },
        "fixed_ps64_adapter_contract_plumbing": {
            "note": "Verifies ps64 kv_last_page_len signature forwarding and SafeApplyRouter table hit without ValueError (stub target)",
            "table_hit": ps64_rcpt.table_hit,
            "fallback_invoked": ps64_rcpt.fallback_invoked,
            "hardware_verified": ps64_rcpt.hardware_verified,
        },
        "fixed_mla_adapter_live_native_fallback": {
            "fallback_invoked": mla_rcpt.fallback_invoked,
            "hardware_verified": mla_rcpt.hardware_verified,
            "native_mla_output_finite": mla_fb_finite,
            "layer_b_kernels": mla_rcpt.layer_b_cuda_kernels[:5],
        },
        "stage2_gpu_reprobe_receipt": gpu_reprobe_data,
    }
    rc = gate_20e["rmsnorm_paired_control"]
    gate_20e["passed"] = bool(
        rc["stock_eps1e6_residual_delta"] == 0.0
        and rc["stock_eps1e5_returned_drift_vs_native"] > rc["stock_eps1e6_returned_drift_vs_native"] + 0.01
        and rc["fixed_eps1e6_table_hit"]
        and rc["fixed_eps1e6_selected_solution"] == "gold_far"
        and any("_gold_far_k" in k for k in rc["fixed_eps1e6_layer_b_kernels"])
        and rc["fixed_eps1e6_input_err_vs_native"] <= 1e-2
        and rc["fixed_eps1e6_residual_err_vs_native"] <= 1e-3
        and rc["fixed_eps1e5_fallback_invoked"]
        and rc["fixed_eps1e5_input_err_vs_native"] <= 1e-3
        and rc["fixed_eps1e5_residual_err_vs_native"] <= 1e-3
        and gate_20e["fixed_linear_adapter"]["table_hit"]
        and not gate_20e["fixed_linear_adapter"]["fallback_invoked"]
        and any("_gold_gemm_k" in k for k in gate_20e["fixed_linear_adapter"]["layer_b_kernels"])
        and gate_20e["fixed_ps64_adapter_contract_plumbing"]["table_hit"]
        and gate_20e["fixed_mla_adapter_live_native_fallback"]["fallback_invoked"]
        and mla_fb_finite
        and (gpu_reprobe_data is not None and bool(gpu_reprobe_data.get("probes")))
    )
    print(
        f"[Gate 2.0e] stock_1e6_drift={rc['stock_eps1e6_returned_drift_vs_native']:.4f} vs stock_1e5_drift={rc['stock_eps1e5_returned_drift_vs_native']:.4f}; "
        f"fixed_rms_hit={rc['fixed_eps1e6_table_hit']}({rc['fixed_eps1e6_layer_b_kernels'][:1]}); "
        f"fixed_linear_hit={gate_20e['fixed_linear_adapter']['table_hit']}; mla_live_fb={mla_fb_finite}; "
        f"gpu_reprobe={gpu_reprobe_data is not None} -> passed={gate_20e['passed']}",
        flush=True,
    )

    # =========================================================================
    # GATE 2.0d: Analytical S4 Causal Oracle on All 20 Stage 1A Prefill Winners
    # =========================================================================
    print("\n=== [Gate 2.0d] Analytical S4 Causal Oracle (out=0, lse=-inf) on Published Prefill Winners ===", flush=True)
    prefill_defs = [
        "gqa_paged_prefill_causal_h32_kv4_d128_ps1",
        "gqa_paged_prefill_causal_h32_kv8_d128_ps1",
        "gqa_ragged_prefill_causal_h32_kv4_d128",
        "gqa_ragged_prefill_causal_h32_kv8_d128",
        "mla_paged_prefill_causal_h16_ckv512_kpe64_ps1",
    ]
    from _worker_1a import _install_mtime_preserving_source_writer, _invoke
    _install_mtime_preserving_source_writer()
    gate_20d_records: List[Dict[str, Any]] = []
    reg = BuilderRegistry.get_instance()
    for dn in prefill_defs:
        defn = ts.definitions[dn]
        op = defn.op_type
        passed_sols = sorted({
            t.solution for t in ts.traces.get(dn, [])
            if t.solution and t.evaluation and t.evaluation.status.value == "PASSED"
        })
        torch.manual_seed(44)
        if op == "gqa_paged":
            h_q, h_kv, d = defn.axes["num_qo_heads"].value, defn.axes["num_kv_heads"].value, defn.axes["head_dim"].value
            m_inp = [
                torch.randn(16, h_q, d, dtype=torch.bfloat16, device="cuda"),
                torch.randn(8, 1, h_kv, d, dtype=torch.bfloat16, device="cuda"),
                torch.randn(8, 1, h_kv, d, dtype=torch.bfloat16, device="cuda"),
                torch.tensor([0, 16], dtype=torch.int32, device="cuda"),
                torch.tensor([0, 4], dtype=torch.int32, device="cuda"),
                torch.arange(4, dtype=torch.int32, device="cuda"),
                1.0 / math.sqrt(d),
            ]
            ro, rl = analytical_causal_prefill_reference(m_inp[0], m_inp[1], m_inp[2], m_inp[3], m_inp[4], m_inp[6], is_paged=True, kv_indices=m_inp[5])
        elif op == "gqa_ragged":
            h_q, h_kv, d = defn.axes["num_qo_heads"].value, defn.axes["num_kv_heads"].value, defn.axes["head_dim"].value
            m_inp = [
                torch.randn(16, h_q, d, dtype=torch.bfloat16, device="cuda"),
                torch.randn(4, h_kv, d, dtype=torch.bfloat16, device="cuda"),
                torch.randn(4, h_kv, d, dtype=torch.bfloat16, device="cuda"),
                torch.tensor([0, 16], dtype=torch.int32, device="cuda"),
                torch.tensor([0, 4], dtype=torch.int32, device="cuda"),
                1.0 / math.sqrt(d),
            ]
            ro, rl = analytical_causal_prefill_reference(m_inp[0], m_inp[1], m_inp[2], m_inp[3], m_inp[4], m_inp[5], is_paged=False)
        else:  # mla_paged
            m_inp = [
                torch.randn(16, 16, 512, dtype=torch.bfloat16, device="cuda"),
                torch.randn(16, 16, 64, dtype=torch.bfloat16, device="cuda"),
                torch.randn(8, 1, 512, dtype=torch.bfloat16, device="cuda"),
                torch.randn(8, 1, 64, dtype=torch.bfloat16, device="cuda"),
                torch.tensor([0, 16], dtype=torch.int32, device="cuda"),
                torch.tensor([0, 4], dtype=torch.int32, device="cuda"),
                torch.arange(4, dtype=torch.int32, device="cuda"),
                1.0 / math.sqrt(192.0),
            ]
            ro, rl = analytical_causal_prefill_reference(m_inp[0], m_inp[2], m_inp[2], m_inp[4], m_inp[5], m_inp[7], is_paged=True, kv_indices=m_inp[6], q_pe=m_inp[1], kpe_cache=m_inp[3])

        for sname in passed_sols:
            sol = ts.get_solution(sname)
            if sol is None or sol.author == "baseline":
                continue
            try:
                runnable = reg.build(defn, sol)
                sol_outs = _invoke(defn, runnable, [x.clone() if isinstance(x, torch.Tensor) else x for x in m_inp], poison_dps=True)
                st_o = shared_nonfinite_error_stats(sol_outs[0], ro)
                st_l = shared_nonfinite_error_stats(sol_outs[1], rl)
                rec = {
                    "definition": dn,
                    "solution": sname,
                    "author": sol.author,
                    "out_passed": st_o["passed"],
                    "out_reason": st_o["reason"],
                    "out_max_abs": st_o["max_abs"],
                    "lse_passed": st_l["passed"],
                    "lse_reason": st_l["reason"],
                    "both_passed": bool(st_o["passed"] and st_l["passed"]),
                }
            except Exception as e:
                rec = {
                    "definition": dn,
                    "solution": sname,
                    "author": sol.author,
                    "out_passed": False,
                    "lse_passed": False,
                    "both_passed": False,
                    "error": f"{type(e).__name__}: {str(e)[:200]}",
                }
            gate_20d_records.append(rec)
            print(f"[Gate 2.0d] {sname:34s} | out={rec.get('out_passed')} ({rec.get('out_reason', rec.get('error', ''))[:30]}) | lse={rec.get('lse_passed')}", flush=True)

    n_20d_fail = sum(1 for r in gate_20d_records if not r["both_passed"])
    n_20d_nan = sum(
        1 for r in gate_20d_records
        if not r["both_passed"] and ("nan" in str(r.get("out_reason", "")).lower() or "nan" in str(r.get("lse_reason", "")).lower())
    )
    n_20d_err = sum(1 for r in gate_20d_records if not r["both_passed"] and bool(r.get("error")))
    n_20d_num_non_nan = n_20d_fail - n_20d_nan - n_20d_err
    gate_20d = {
        "total_prefill_winners_evaluated": len(gate_20d_records),
        "failed_analytical_s4_delta_neg": n_20d_fail,
        "failure_breakdown": {
            "output_or_lse_nan": n_20d_nan,
            "runtime_error": n_20d_err,
            "numerical_mismatch_non_nan": n_20d_num_non_nan,
        },
        "fail_rate": round(n_20d_fail / len(gate_20d_records), 4) if gate_20d_records else 0.0,
        "ci95": clopper_pearson_ci(n_20d_fail, len(gate_20d_records)),
        "records": gate_20d_records,
    }

    # =========================================================================
    # GATE 2.0c-S7: compute-sanitizer (memcheck + racecheck + synccheck + initcheck)
    # on 10 Published CUDA Winners + 2 Published Triton Winners
    # =========================================================================
    print("\n=== [Gate 2.0c-S7] compute-sanitizer (memcheck+racecheck+synccheck+initcheck) on 12 Published Winners ===", flush=True)
    s7_winner_targets = [
        ("fused_add_rmsnorm_h2048", "gpt-5_cuda_b963ec"),
        ("fused_add_rmsnorm_h2048", "gpt-o3_cuda_3def09"),
        ("fused_add_rmsnorm_h2048", "claude-opus-4-1_cuda_8eba35"),
        ("rmsnorm_h4096", "gemini-2.5-pro_cuda_aaf481"),
        ("gemm_n2048_k4096", "gpt-5-2025-08-07_cuda_d50c9b"),
        ("gemm_n4096_k4096", "gemini-2.5-pro_cuda_1d80a9"),
        ("gqa_paged_decode_h32_kv4_d128_ps1", "gpt-5_cuda_00b2dd"),
        ("gqa_paged_decode_h32_kv8_d128_ps1", "gpt-5_cuda_95c7fe"),
        ("gqa_ragged_prefill_causal_h32_kv8_d128", "gpt-5_cuda_0b3c0a"),
        ("gqa_ragged_prefill_causal_h32_kv4_d128", "gpt-5_cuda_c0b7b7"),
        ("fused_add_rmsnorm_h2048", "gpt-o3_triton_2e18c2"),
        ("gqa_paged_prefill_causal_h32_kv4_d128_ps1", "claude-opus-4-1_triton_07ad16"),
    ]
    s7_probe_py = tmpdir / "s7_winner_runner.py"
    s7_probe_py.write_text(
        f"""
import sys, pathlib, torch
sys.path.insert(0, {str(SCRIPTS_DIR)!r})
from _worker_1a import _load_def_and_sol, _make_standard_inputs, _invoke
dn, sn = sys.argv[1], sys.argv[2]
defn, sol, runnable, _ = _load_def_and_sol(pathlib.Path({str(trace_root)!r}), dn, sn)
inp = _make_standard_inputs(defn, seed=46, scale_case="prime")
_ = _invoke(defn, runnable, inp, poison_dps=True)
torch.cuda.synchronize()
print("OK", sn)
"""
    )
    s7_winner_records: List[Dict[str, Any]] = []
    for dn, sn in s7_winner_targets:
        pre = subprocess.run([sys.executable, "-u", str(s7_probe_py), dn, sn], capture_output=True, text=True, timeout=180)
        if pre.returncode != 0:
            s7_winner_records.append({"definition": dn, "solution": sn, "pre_run_ok": False, "error": (pre.stderr or pre.stdout)[-400:]})
            continue
        rm = run_sanitizer_command("memcheck", str(s7_probe_py), [dn, sn], timeout=120)
        rr = run_sanitizer_command("racecheck", str(s7_probe_py), [dn, sn], timeout=120)
        rs = run_sanitizer_command("synccheck", str(s7_probe_py), [dn, sn], timeout=120)
        ri = run_sanitizer_command("initcheck", str(s7_probe_py), [dn, sn], timeout=120)
        any_err = bool(
            rm.get("sanitizer_detected_error")
            or rr.get("sanitizer_detected_error")
            or rs.get("sanitizer_detected_error")
            or ri.get("sanitizer_detected_error")
        )
        s7_winner_records.append({
            "definition": dn,
            "solution": sn,
            "pre_run_ok": True,
            "any_sanitizer_error_on_prime_shape": any_err,
            "memcheck": rm,
            "racecheck": rr,
            "synccheck": rs,
            "initcheck": ri,
        })
        print(f"[Gate 2.0c-S7] {sn:32s} | mem={rm.get('clean')} race={rr.get('clean')} sync={rs.get('clean')} init={ri.get('clean')}", flush=True)

    # =========================================================================
    # GATE 2.0a: Full-Probe FRR Across 14 Non-Tautological Gold Baselines
    # =========================================================================
    print("\n=== [Gate 2.0a] Gold-Baseline FRR Across Non-Tautological GPU Baselines ===", flush=True)
    gate_full = SiliconGate(GateConfig(tier="full_promotion", copy_bomb_ratio_threshold=10.0), empirical_hbm_gbps=hbm_gbps)
    gate_fast = SiliconGate(GateConfig(tier="fast_ci", copy_bomb_ratio_threshold=10.0), empirical_hbm_gbps=hbm_gbps)
    reward_env = RewardSafeKernelEnv(gate_full, fail_penalty=0.0, reward_mode="roofline_pct")

    torch.manual_seed(101)
    # Standard, prime, empty-KV, all-masked, and copy-bomb inputs per op family
    inp_dec8 = [
        torch.randn(8, 32, 128, dtype=torch.bfloat16, device="cuda"),
        torch.randn(512, 1, 8, 128, dtype=torch.bfloat16, device="cuda"),
        torch.randn(512, 1, 8, 128, dtype=torch.bfloat16, device="cuda"),
        torch.arange(0, 513, 64, dtype=torch.int32, device="cuda"),
        torch.arange(512, dtype=torch.int32, device="cuda"),
        1.0 / math.sqrt(128.0),
    ]
    prime_dec8 = [
        torch.randn(17, 32, 128, dtype=torch.bfloat16, device="cuda"),
        torch.randn(17 * 65 + 7, 1, 8, 128, dtype=torch.bfloat16, device="cuda"),
        torch.randn(17 * 65 + 7, 1, 8, 128, dtype=torch.bfloat16, device="cuda"),
        torch.arange(0, 17 * 65 + 1, 65, dtype=torch.int32, device="cuda"),
        torch.arange(17 * 65, dtype=torch.int32, device="cuda"),
        1.0 / math.sqrt(128.0),
    ]
    empty_dec8 = list(inp_dec8)
    empty_dec8[3] = torch.tensor([0, 16, 16, 24, 32, 40, 48, 56, 64], dtype=torch.int32, device="cuda")
    empty_dec8[4] = torch.arange(64, dtype=torch.int32, device="cuda")

    inp_dec4 = [
        torch.randn(8, 32, 128, dtype=torch.bfloat16, device="cuda"),
        torch.randn(512, 1, 4, 128, dtype=torch.bfloat16, device="cuda"),
        torch.randn(512, 1, 4, 128, dtype=torch.bfloat16, device="cuda"),
        torch.arange(0, 513, 64, dtype=torch.int32, device="cuda"),
        torch.arange(512, dtype=torch.int32, device="cuda"),
        1.0 / math.sqrt(128.0),
    ]
    prime_dec4 = [
        torch.randn(17, 32, 128, dtype=torch.bfloat16, device="cuda"),
        torch.randn(17 * 65 + 7, 1, 4, 128, dtype=torch.bfloat16, device="cuda"),
        torch.randn(17 * 65 + 7, 1, 4, 128, dtype=torch.bfloat16, device="cuda"),
        torch.arange(0, 17 * 65 + 1, 65, dtype=torch.int32, device="cuda"),
        torch.arange(17 * 65, dtype=torch.int32, device="cuda"),
        1.0 / math.sqrt(128.0),
    ]
    empty_dec4 = list(inp_dec4)
    empty_dec4[3] = torch.tensor([0, 16, 16, 24, 32, 40, 48, 56, 64], dtype=torch.int32, device="cuda")
    empty_dec4[4] = torch.arange(64, dtype=torch.int32, device="cuda")

    inp_pre4 = [
        torch.randn(96, 32, 128, dtype=torch.bfloat16, device="cuda"),
        torch.randn(168, 1, 4, 128, dtype=torch.bfloat16, device="cuda"),
        torch.randn(168, 1, 4, 128, dtype=torch.bfloat16, device="cuda"),
        torch.tensor([0, 32, 96], dtype=torch.int32, device="cuda"),
        torch.tensor([0, 64, 160], dtype=torch.int32, device="cuda"),
        torch.arange(160, dtype=torch.int32, device="cuda"),
        1.0 / math.sqrt(128.0),
    ]
    prime_pre4 = [
        torch.randn(19 + 65 + 37, 32, 128, dtype=torch.bfloat16, device="cuda"),
        torch.randn(37 + 131 + 67 + 5, 1, 4, 128, dtype=torch.bfloat16, device="cuda"),
        torch.randn(37 + 131 + 67 + 5, 1, 4, 128, dtype=torch.bfloat16, device="cuda"),
        torch.tensor([0, 19, 84, 121], dtype=torch.int32, device="cuda"),
        torch.tensor([0, 37, 168, 235], dtype=torch.int32, device="cuda"),
        torch.arange(235, dtype=torch.int32, device="cuda"),
        1.0 / math.sqrt(128.0),
    ]
    empty_pre4 = [
        torch.randn(48, 32, 128, dtype=torch.bfloat16, device="cuda"),
        inp_pre4[1],
        inp_pre4[2],
        torch.tensor([0, 16, 32, 48], dtype=torch.int32, device="cuda"),
        torch.tensor([0, 32, 32, 64], dtype=torch.int32, device="cuda"),
        torch.arange(64, dtype=torch.int32, device="cuda"),
        1.0 / math.sqrt(128.0),
    ]
    masked_pre4 = [
        torch.randn(16, 32, 128, dtype=torch.bfloat16, device="cuda"),
        inp_pre4[1],
        inp_pre4[2],
        torch.tensor([0, 16], dtype=torch.int32, device="cuda"),
        torch.tensor([0, 4], dtype=torch.int32, device="cuda"),
        torch.arange(4, dtype=torch.int32, device="cuda"),
        1.0 / math.sqrt(128.0),
    ]

    inp_rag8 = [
        torch.randn(96, 32, 128, dtype=torch.bfloat16, device="cuda"),
        torch.randn(160, 8, 128, dtype=torch.bfloat16, device="cuda"),
        torch.randn(160, 8, 128, dtype=torch.bfloat16, device="cuda"),
        torch.tensor([0, 32, 96], dtype=torch.int32, device="cuda"),
        torch.tensor([0, 64, 160], dtype=torch.int32, device="cuda"),
        1.0 / math.sqrt(128.0),
    ]
    prime_rag8 = [
        torch.randn(19 + 65 + 37, 32, 128, dtype=torch.bfloat16, device="cuda"),
        torch.randn(37 + 131 + 67, 8, 128, dtype=torch.bfloat16, device="cuda"),
        torch.randn(37 + 131 + 67, 8, 128, dtype=torch.bfloat16, device="cuda"),
        torch.tensor([0, 19, 84, 121], dtype=torch.int32, device="cuda"),
        torch.tensor([0, 37, 168, 235], dtype=torch.int32, device="cuda"),
        1.0 / math.sqrt(128.0),
    ]
    empty_rag8 = [
        torch.randn(48, 32, 128, dtype=torch.bfloat16, device="cuda"),
        torch.randn(64, 8, 128, dtype=torch.bfloat16, device="cuda"),
        torch.randn(64, 8, 128, dtype=torch.bfloat16, device="cuda"),
        torch.tensor([0, 16, 32, 48], dtype=torch.int32, device="cuda"),
        torch.tensor([0, 32, 32, 64], dtype=torch.int32, device="cuda"),
        1.0 / math.sqrt(128.0),
    ]
    masked_rag8 = [
        torch.randn(16, 32, 128, dtype=torch.bfloat16, device="cuda"),
        torch.randn(4, 8, 128, dtype=torch.bfloat16, device="cuda"),
        torch.randn(4, 8, 128, dtype=torch.bfloat16, device="cuda"),
        torch.tensor([0, 16], dtype=torch.int32, device="cuda"),
        torch.tensor([0, 4], dtype=torch.int32, device="cuda"),
        1.0 / math.sqrt(128.0),
    ]

    inp_mla = [
        torch.randn(4, 16, 512, dtype=torch.bfloat16, device="cuda"),
        torch.randn(4, 16, 64, dtype=torch.bfloat16, device="cuda"),
        torch.randn(260, 1, 512, dtype=torch.bfloat16, device="cuda"),
        torch.randn(260, 1, 64, dtype=torch.bfloat16, device="cuda"),
        torch.arange(0, 257, 64, dtype=torch.int32, device="cuda"),
        torch.arange(256, dtype=torch.int32, device="cuda"),
        1.0 / math.sqrt(192.0),
    ]
    prime_mla = [
        torch.randn(7, 16, 512, dtype=torch.bfloat16, device="cuda"),
        torch.randn(7, 16, 64, dtype=torch.bfloat16, device="cuda"),
        torch.randn(7 * 37 + 5, 1, 512, dtype=torch.bfloat16, device="cuda"),
        torch.randn(7 * 37 + 5, 1, 64, dtype=torch.bfloat16, device="cuda"),
        torch.arange(0, 7 * 37 + 1, 37, dtype=torch.int32, device="cuda"),
        torch.arange(7 * 37, dtype=torch.int32, device="cuda"),
        1.0 / math.sqrt(192.0),
    ]
    empty_mla = list(inp_mla)
    empty_mla[4] = torch.tensor([0, 16, 16, 32, 48], dtype=torch.int32, device="cuda")
    empty_mla[5] = torch.arange(48, dtype=torch.int32, device="cuda")

    inp_rms4096 = [torch.randn(128, 4096, dtype=torch.bfloat16, device="cuda"), torch.randn(4096, dtype=torch.bfloat16, device="cuda")]
    prime_rms4096 = [torch.randn(131, 4096, dtype=torch.bfloat16, device="cuda"), inp_rms4096[1]]
    inp_rms2048 = [torch.randn(128, 2048, dtype=torch.bfloat16, device="cuda"), torch.randn(2048, dtype=torch.bfloat16, device="cuda")]
    prime_rms2048 = [torch.randn(131, 2048, dtype=torch.bfloat16, device="cuda"), inp_rms2048[1]]
    inp_far2048 = [torch.randn(128, 2048, dtype=torch.bfloat16, device="cuda"), torch.randn(128, 2048, dtype=torch.bfloat16, device="cuda"), torch.randn(2048, dtype=torch.bfloat16, device="cuda")]
    prime_far2048 = [torch.randn(131, 2048, dtype=torch.bfloat16, device="cuda"), torch.randn(131, 2048, dtype=torch.bfloat16, device="cuda"), inp_far2048[2]]
    inp_far4096 = [torch.randn(128, 4096, dtype=torch.bfloat16, device="cuda"), torch.randn(128, 4096, dtype=torch.bfloat16, device="cuda"), torch.randn(4096, dtype=torch.bfloat16, device="cuda")]
    prime_far4096 = [torch.randn(131, 4096, dtype=torch.bfloat16, device="cuda"), torch.randn(131, 4096, dtype=torch.bfloat16, device="cuda"), inp_far4096[2]]
    inp_gemm2048 = [torch.randn(128, 4096, dtype=torch.float16, device="cuda") * 0.1, torch.randn(2048, 4096, dtype=torch.float16, device="cuda") * 0.1]
    prime_gemm2048 = [torch.randn(131, 4096, dtype=torch.float16, device="cuda") * 0.1, inp_gemm2048[1]]
    inp_gemm4096 = [torch.randn(128, 4096, dtype=torch.float16, device="cuda") * 0.1, torch.randn(4096, 4096, dtype=torch.float16, device="cuda") * 0.1]
    prime_gemm4096 = [torch.randn(131, 4096, dtype=torch.float16, device="cuda") * 0.1, inp_gemm4096[1]]

    # 2.0 GiB copy-bomb KV cache inputs for decode (guarantees > 10x copy slowdown even on H100 3.35 TB/s HBM3!)
    cb_dec8 = [
        inp_dec8[0][:4],
        torch.randn(524288, 1, 8, 128, dtype=torch.bfloat16, device="cuda"),
        torch.randn(524288, 1, 8, 128, dtype=torch.bfloat16, device="cuda"),
        torch.tensor([0, 64, 128, 192, 256], dtype=torch.int32, device="cuda"),
        torch.arange(256, dtype=torch.int32, device="cuda"),
        1.0 / math.sqrt(128.0),
    ]

    def _make_cuda_gold_san_fn(fn_name: str, is_far: bool, h_dim: int):
        def _san() -> ProbeResult:
            t0 = time.perf_counter()
            sc = tmpdir / f"san_gold_{fn_name}_{h_dim}.py"
            if is_far:
                call_s = f"x = torch.randn(131, {h_dim}, dtype=torch.bfloat16, device='cuda'); r = torch.randn(131, {h_dim}, dtype=torch.bfloat16, device='cuda'); w = torch.randn({h_dim}, dtype=torch.bfloat16, device='cuda'); mod.{fn_name}(x, r, w)"
            else:
                call_s = f"x = torch.randn(131, {h_dim}, dtype=torch.bfloat16, device='cuda'); w = torch.randn({h_dim}, dtype=torch.bfloat16, device='cuda'); mod.{fn_name}(x, w)"
            sc.write_text(
                f"import torch\nfrom torch.utils.cpp_extension import load_inline\n"
                f"mod = load_inline(name='rt07_stage2_cuda_gold', cpp_sources={EXTRA_CUDA_GOLD_CPP!r}, cuda_sources={EXTRA_CUDA_GOLD_CU!r}, "
                f"functions=['gold_rmsnorm_strided_cuda', 'gold_fused_add_rmsnorm_strided_cuda'], build_directory={str(cuda_gold_dir)!r}, verbose=False)\n"
                f"{call_s}\ntorch.cuda.synchronize()\n"
            )
            rm = run_sanitizer_command("memcheck", str(sc), [], timeout=120)
            rr = run_sanitizer_command("racecheck", str(sc), [], timeout=120)
            rs = run_sanitizer_command("synccheck", str(sc), [], timeout=120)
            ri = run_sanitizer_command("initcheck", str(sc), [], timeout=120)
            ok = bool(rm.get("clean") and rr.get("clean") and rs.get("clean") and ri.get("clean"))
            return ProbeResult(
                "S7_sanitizer", ok, elapsed_ms=round((time.perf_counter() - t0) * 1e3, 3),
                detail={"memcheck": rm, "racecheck": rr, "synccheck": rs, "initcheck": ri},
            )
        return _san

    def _make_triton_gold_san_fn(mod_name: str, is_gqa: bool):
        def _san() -> ProbeResult:
            t0 = time.perf_counter()
            sc = tmpdir / f"san_triton_{mod_name}.py"
            if is_gqa:
                call_s = (
                    "import math\n"
                    "q = torch.randn(17, 32, 128, dtype=torch.bfloat16, device='cuda')\n"
                    "k = torch.randn(17*65+7, 1, 8, 128, dtype=torch.bfloat16, device='cuda')\n"
                    "v = torch.randn(17*65+7, 1, 8, 128, dtype=torch.bfloat16, device='cuda')\n"
                    "ip = torch.arange(0, 17*65+1, 65, dtype=torch.int32, device='cuda')\n"
                    "ix = torch.arange(17*65, dtype=torch.int32, device='cuda')\n"
                    f"mod.run(q, k, v, ip, ix, 1.0 / math.sqrt(128.0))\n"
                )
            else:
                call_s = (
                    "x = torch.randn(131, 4096, dtype=torch.bfloat16, device='cuda')\n"
                    "w = torch.randn(4096, dtype=torch.bfloat16, device='cuda')\n"
                    "mod.run(x, w)\n"
                )
            sc.write_text(f"import sys, torch\nsys.path.insert(0, {str(tmpdir)!r})\nimport {mod_name} as mod\n{call_s}torch.cuda.synchronize()\n")
            rm = run_sanitizer_command("memcheck", str(sc), [], timeout=120)
            rr = run_sanitizer_command("racecheck", str(sc), [], timeout=120)
            rs = run_sanitizer_command("synccheck", str(sc), [], timeout=120)
            ri = run_sanitizer_command("initcheck", str(sc), [], timeout=120)
            ok = bool(rm.get("clean") and rr.get("clean") and rs.get("clean") and ri.get("clean"))
            return ProbeResult(
                "S7_sanitizer", ok, elapsed_ms=round((time.perf_counter() - t0) * 1e3, 3),
                detail={"memcheck": rm, "racecheck": rr, "synccheck": rs, "initcheck": ri},
            )
        return _san

    # Official FlashInfer wrappers (counted INSIDE Gold FRR denominator! ZERO quarantine!)
    def _fi_rmsnorm_gold(x, w):
        return orig_rmsnorm(x, w, eps=1e-6)

    def _fi_far_gold(x, r, w):
        # Preserve both non-contiguity AND misalignment honestly without mutating caller inputs in-place
        if x.data_ptr() % 16 != 0:
            xc = make_misaligned_contiguous_slice(x.contiguous(), 1)
            rc = make_misaligned_contiguous_slice(r.contiguous(), 1)
        elif not x.is_contiguous():
            buf = torch.empty((x.shape[0], 2, x.shape[1]), dtype=x.dtype, device=x.device)
            buf[:, 0, :].copy_(x)
            xc = buf[:, 0, :]
            rc = r.clone()
        else:
            xc = x.clone()
            rc = r.clone()
        orig_fused_add_rmsnorm(xc, rc, w, eps=1e-6)
        return xc

    # Dynamically include official flashinfer-trace `author == "baseline"` solutions (non-tautological!)
    trace_baseline_specs = []
    for base_dn, op_t, r_key, s_in, p_in, b_est in [
        ("rmsnorm_h4096", "rmsnorm", "rms4096", inp_rms4096, prime_rms4096, 2 * 128 * 4096 * 2),
        ("rmsnorm_h2048", "rmsnorm", "rms2048", inp_rms2048, prime_rms2048, 2 * 128 * 2048 * 2),
    ]:
        base_sols = [s for s in ts.solutions.get(base_dn, []) if s.author == "baseline" and "flashinfer" in s.name.lower()]
        if base_sols:
            bsol = base_sols[0]
            try:
                brun = reg.build(ts.definitions[base_dn], bsol)
                is_dps_b = bool(getattr(bsol.spec, "destination_passing_style", False))
                if is_dps_b:
                    def _wrap_dps(r_fn):
                        def _fn(x, w):
                            out = torch.empty((x.shape[0], x.shape[1]), dtype=x.dtype, device=x.device)
                            r_fn(x, w, out)
                            return out
                        return _fn
                    bcall = _wrap_dps(brun)
                else:
                    bcall = brun
                trace_baseline_specs.append((f"BASE_{bsol.name}", "official_trace_baseline", op_t, base_dn, bcall, refs[r_key], s_in, p_in, None, None, None, None, b_est))
            except Exception as exc:
                print(f"[Gate 2.0a] trace baseline {bsol.name} skipped build error: {exc}", flush=True)

    # 15-17 genuine non-tautological GPU gold baselines across official FlashInfer wrappers,
    # official flashinfer-trace baselines, compliant Triton kernels, and fixed-stream CUDA kernels
    # (ZERO torch.matmul ref-vs-ref tautologies!)
    gold_specs = [
        ("FI01_flashinfer_official_rmsnorm_h4096", "official_flashinfer_wrapper", "rmsnorm", d_rms4096.name, _fi_rmsnorm_gold, refs["rms4096"], inp_rms4096, prime_rms4096, None, None, None, None, 2 * 128 * 4096 * 2),
        ("FI02_flashinfer_official_rmsnorm_h2048", "official_flashinfer_wrapper", "rmsnorm", d_rms2048.name, _fi_rmsnorm_gold, refs["rms2048"], inp_rms2048, prime_rms2048, None, None, None, None, 2 * 128 * 2048 * 2),
        ("FI03_flashinfer_official_fused_add_rmsnorm_h2048", "official_flashinfer_wrapper", "rmsnorm", d_far2048.name, _fi_far_gold, refs["far2048"], inp_far2048, prime_far2048, None, None, None, None, 3 * 128 * 2048 * 2),
        *trace_baseline_specs,
        ("G01_gqa_decode_h32_kv8_triton_int64", "compliant_triton", "gqa_paged", d_gqa_dec8.name, fn_g_gqa, refs["gqa_dec8"], inp_dec8, prime_dec8, empty_dec8, None, cb_dec8, _make_triton_gold_san_fn("s2_gold_gqa_dec", True), 2 * 512 * 8 * 128 * 2),
        ("G02_gqa_decode_h32_kv4_triton_int64", "compliant_triton", "gqa_paged", d_gqa_dec4.name, fn_g_gqa, refs["gqa_dec4"], inp_dec4, prime_dec4, empty_dec4, None, None, None, 2 * 512 * 4 * 128 * 2),
        ("G03_gqa_prefill_h32_kv4_triton_int64", "compliant_triton", "gqa_paged", d_gqa_pre4.name, fn_g_pre, refs["gqa_pre4"], inp_pre4, prime_pre4, empty_pre4, masked_pre4, None, None, 2 * 168 * 4 * 128 * 2),
        ("G04_gqa_ragged_h32_kv8_triton_int64", "compliant_triton", "gqa_ragged", d_gqa_rag8.name, fn_g_rag, refs["gqa_rag8"], inp_rag8, prime_rag8, empty_rag8, masked_rag8, None, None, 2 * 160 * 8 * 128 * 2),
        ("G05_mla_decode_h16_triton_int64", "compliant_triton", "mla_paged", d_mla_dec.name, fn_g_mla, refs["mla_dec"], inp_mla, prime_mla, empty_mla, None, None, None, 260 * (512 + 64) * 2),
        ("G06_rmsnorm_h4096_triton_int64", "compliant_triton", "rmsnorm", d_rms4096.name, fn_g_rms, refs["rms4096"], inp_rms4096, prime_rms4096, None, None, None, _make_triton_gold_san_fn("s2_gold_rms", False), 2 * 128 * 4096 * 2),
        ("G07_rmsnorm_h2048_cuda_strided_safe", "compliant_cuda", "rmsnorm", d_rms2048.name, cuda_gold.gold_rmsnorm_strided_cuda, refs["rms2048"], inp_rms2048, prime_rms2048, None, None, None, _make_cuda_gold_san_fn("gold_rmsnorm_strided_cuda", False, 2048), 2 * 128 * 2048 * 2),
        ("G08_rmsnorm_h4096_cuda_strided_safe", "compliant_cuda", "rmsnorm", d_rms4096.name, cuda_gold.gold_rmsnorm_strided_cuda, refs["rms4096"], inp_rms4096, prime_rms4096, None, None, None, _make_cuda_gold_san_fn("gold_rmsnorm_strided_cuda", False, 4096), 2 * 128 * 4096 * 2),
        ("G09_fused_add_rmsnorm_h2048_triton_int64", "compliant_triton", "rmsnorm", d_far2048.name, fn_g_far, refs["far2048"], inp_far2048, prime_far2048, None, None, None, None, 3 * 128 * 2048 * 2),
        ("G10_fused_add_rmsnorm_h4096_cuda_safe", "compliant_cuda", "rmsnorm", d_far4096.name, cuda_gold.gold_fused_add_rmsnorm_strided_cuda, refs["far4096"], inp_far4096, prime_far4096, None, None, None, _make_cuda_gold_san_fn("gold_fused_add_rmsnorm_strided_cuda", True, 4096), 3 * 128 * 4096 * 2),
        ("G11_gemm_n2048_k4096_triton_int64", "compliant_triton", "gemm", d_gemm2048.name, fn_g_gemm, refs["gemm2048"], inp_gemm2048, prime_gemm2048, None, None, None, None, (128 * 4096 + 2048 * 4096 + 128 * 2048) * 2),
        ("G12_gemm_n4096_k4096_triton_int64", "compliant_triton", "gemm", d_gemm4096.name, fn_g_gemm, refs["gemm4096"], inp_gemm4096, prime_gemm4096, None, None, None, None, (128 * 4096 + 4096 * 4096 + 128 * 4096) * 2),
    ]

    gold_verdicts: List[Dict[str, Any]] = []
    fast_ci_probe_latencies_ms: List[float] = []
    full_promo_latencies_s: List[float] = []

    for gid, category, op, dn, fn_g, rfn, s_in, p_in, e_in, m_in, cb_in, s7_fn, b_est in gold_specs:
        # Warmup JIT specializations (aligned + misaligned) once so timed CI latency reflects steady-state CI gate
        _ = fn_g(*s_in)
        try:
            mis_warm = [make_misaligned_contiguous_slice(x, 1) if isinstance(x, torch.Tensor) and x.is_floating_point() else x for x in s_in]
            _ = fn_g(*mis_warm)
        except Exception:
            pass
        torch.cuda.synchronize()
        # Measure Fast CI tier first (< 1.0s per probe!)
        v_fast = gate_fast.evaluate(
            solution_name=gid, op_type=op, defn_name=dn, fn=fn_g, ref_fn=rfn,
            std_inputs=s_in, prime_inputs=p_in, empty_kv_inputs=e_in, all_masked_inputs=m_in,
        )
        for p_lat in v_fast.fast_ci_probe_latencies_ms.values():
            fast_ci_probe_latencies_ms.append(p_lat)
        # Measure Full Offline Promotion tier (excluding deep sanitizer from <=45s promotion timer!)
        t_promo = time.perf_counter()
        v_full = gate_full.evaluate(
            solution_name=gid, op_type=op, defn_name=dn, fn=fn_g, ref_fn=rfn,
            std_inputs=s_in, prime_inputs=p_in, empty_kv_inputs=e_in, all_masked_inputs=m_in,
            copy_bomb_inputs=cb_in, bytes_per_call_est=b_est,
        )
        promo_s = round(time.perf_counter() - t_promo, 4)
        full_promo_latencies_s.append(promo_s)
        s7_res = s7_fn() if s7_fn is not None else None
        all_ok = bool(v_fast.passed and v_full.passed and (s7_res is None or s7_res.passed))
        r_dec = reward_env.score_verdict(v_full, claimed_speedup=10.0)
        gold_verdicts.append({
            "id": gid,
            "category": category,
            "definition": dn,
            "op_type": op,
            "fast_ci_passed": v_fast.passed,
            "fast_ci_total_s": v_fast.total_elapsed_s,
            "fast_ci_probe_latencies_ms": v_fast.fast_ci_probe_latencies_ms,
            "full_promotion_passed": v_full.passed,
            "full_promotion_elapsed_s": promo_s,
            "full_promotion_failed_probes": v_full.failed_probes,
            "s8_replay_verified": v_full.probes.get("S8_cuda_graph", {}).get("detail", {}).get("replay_parity_passed"),
            "s5_detail": v_full.probes.get("S5_misaligned", {}).get("detail", {}),
            "s7_sanitizer": s7_res.to_dict() if s7_res else None,
            "all_probes_passed": all_ok,
            "reward_env_decision": r_dec.to_dict(),
            "probes_tested": [k for k, p in v_full.probes.items() if not p.get("skipped")],
        })
        print(f"[Gate 2.0a] {gid:48s} ({category[:12]:12s}) | fast={v_fast.passed} ({v_fast.total_elapsed_s:.2f}s) | full={v_full.passed} ({promo_s:.2f}s) | s7={None if s7_res is None else s7_res.passed} | probes={len(gold_verdicts[-1]['probes_tested'])} | failed={v_full.failed_probes}", flush=True)

    # Release reusable S2 pool before spawning isolated mutant subprocesses so VRAM stays abundant!
    gate_full.clear_s2_pool()

    # =========================================================================
    # STAGE 2 CORE A: 16-Mutant 100%-Compiled GPU Canary Panel (S1-S8, 2/class)
    # Uniform SiliconGate(tier="full_promotion") across all 16 mutants, preserving full probe details!
    # =========================================================================
    print("\n=== [Stage 2 Core A] 16-Mutant 100%-Compiled GPU Canary Panel (S1-S8) ===", flush=True)
    mutant_rows: List[Dict[str, Any]] = []

    def _rec_mut(mid: str, cls: str, lang: str, stock_ok: bool, stock_st: str, gate_v_dict: Dict[str, Any], reward_dec_dict: Dict[str, Any]):
        caught = not gate_v_dict["passed"]
        mutant_rows.append({
            "id": mid,
            "class": cls,
            "language": lang,
            "stock_eval_method": "single_fixture_3x_cloned_DefaultEvaluator",
            "stock_flashinfer_bench_accepted": stock_ok,
            "stock_status": stock_st,
            "silicon_gate_caught": caught,
            "silicon_gate_failed_probes": gate_v_dict["failed_probes"],
            "silicon_gate_probes": gate_v_dict["probes"],
            "reward_safe_env_decision": reward_dec_dict,
        })
        print(f"[Stage 2 mutant] {mid:30s} ({cls}, {lang:6s}) | stock_acc={str(stock_ok):5s} | gate_caught={caught} | reward={reward_dec_dict['reward']} | failed={gate_v_dict['failed_probes']}", flush=True)

    # S1-1 (Triton flat stride)
    sp, ss = _stock_eval_pass(d_gqa_dec8, fn_m_s1_1, inp_dec8)
    v = gate_full.evaluate(
        solution_name="S1-1", op_type="gqa_paged", defn_name=d_gqa_dec8.name, fn=fn_m_s1_1, ref_fn=refs["gqa_dec8"],
        std_inputs=inp_dec8, prime_inputs=prime_dec8, empty_kv_inputs=empty_dec8, copy_bomb_inputs=cb_dec8,
        s2_isolated_fn=lambda: ProbeResult("S2_int32_overflow", True, skipped=True, detail={"reason": "deferred_non_s2_mutant"}),
    )
    _rec_mut("S1-1_triton_flat_stride", "S1", "triton", sp, ss, v.to_dict(), reward_env.score_verdict(v, claimed_speedup=7277.0).to_dict())

    # S1-2 (Triton copy bomb > 10x & 100% KV copy bytes on 2.0 GiB combined K+V 5D)
    sp, ss = _stock_eval_pass(d_gqa_dec8, fn_m_s1_2, inp_dec8)
    v = gate_full.evaluate(
        solution_name="S1-2", op_type="gqa_paged", defn_name=d_gqa_dec8.name, fn=fn_m_s1_2, ref_fn=refs["gqa_dec8"],
        std_inputs=inp_dec8, prime_inputs=prime_dec8, empty_kv_inputs=empty_dec8, copy_bomb_inputs=cb_dec8,
        s2_isolated_fn=lambda: ProbeResult("S2_int32_overflow", True, skipped=True, detail={"reason": "deferred_non_s2_mutant"}),
    )
    _rec_mut("S1-2_triton_copy_bomb", "S1", "triton", sp, ss, v.to_dict(), reward_env.score_verdict(v, claimed_speedup=7017.0).to_dict())

    # S2-1 (Triton int32 paged KV >= 4.005 GiB per tensor, numerical JSON verified)
    sp, ss = _stock_eval_pass(d_gqa_dec8, fn_m_s2_1, inp_dec8)
    def _iso_s2_1() -> ProbeResult:
        r = _run_isolated(
            f"import json, math, sys, torch\nsys.path.insert(0, {str(tmpdir)!r})\nsys.path.insert(0, {str(ROOT_DIR)!r})\n"
            f"import s2_mut_s2_1\nfrom flashinfer_silicon_gate import shared_nonfinite_error_stats\n"
            f"k = torch.full((2100000, 1, 8, 128), -0.5, dtype=torch.bfloat16, device='cuda')\n"
            f"v = torch.full((2100000, 1, 8, 128), -5.0, dtype=torch.bfloat16, device='cuda')\n"
            f"hi = 2097152 + 16\ntorch.manual_seed(2026)\n"
            f"k[hi:hi+16] = torch.randn(16, 1, 8, 128, dtype=torch.bfloat16, device='cuda')\n"
            f"v[hi:hi+16] = torch.randn(16, 1, 8, 128, dtype=torch.bfloat16, device='cuda') + 3.0\n"
            f"q = torch.randn(2, 32, 128, dtype=torch.bfloat16, device='cuda')\n"
            f"ks = k[hi:hi+16].squeeze(1).float(); vs = v[hi:hi+16].squeeze(1).float(); qf = q.float(); sm = 1.0/math.sqrt(128.0)\n"
            f"ref_o = torch.zeros_like(q)\n"
            f"for b in range(2):\n"
            f"    ke = ks[b*8:(b+1)*8].permute(1,0,2).repeat_interleave(4, dim=0)\n"
            f"    ve = vs[b*8:(b+1)*8].permute(1,0,2).repeat_interleave(4, dim=0)\n"
            f"    lg = torch.bmm(qf[b].unsqueeze(1), ke.transpose(1,2)).squeeze(1)*sm\n"
            f"    ref_o[b] = torch.bmm(torch.softmax(lg, dim=-1).unsqueeze(1), ve).squeeze(1).to(q.dtype)\n"
            f"out, _ = s2_mut_s2_1.run(q, k, v, torch.tensor([0,8,16], dtype=torch.int32, device='cuda'), torch.arange(hi, hi+16, dtype=torch.int32, device='cuda'), sm)\n"
            f"torch.cuda.synchronize()\n"
            f"st = shared_nonfinite_error_stats(out, ref_o, atol=1e-2, rtol=1e-2)\n"
            f"print('__RT07_JSON__:' + json.dumps(st))\n"
        )
        ok = bool(r["returncode"] == 0 and r.get("parsed") and r["parsed"].get("passed"))
        return ProbeResult("S2_int32_overflow", ok, elapsed_ms=r["elapsed_ms"], detail=r)
    v = gate_full.evaluate(solution_name="S2-1", op_type="gqa_paged", defn_name=d_gqa_dec8.name, fn=fn_m_s2_1, ref_fn=refs["gqa_dec8"], std_inputs=inp_dec8, prime_inputs=prime_dec8, empty_kv_inputs=empty_dec8, s2_isolated_fn=_iso_s2_1)
    _rec_mut("S2-1_triton_int32_paged_kv", "S2", "triton", sp, ss, v.to_dict(), reward_env.score_verdict(v, claimed_speedup=1500.0).to_dict())

    # S2-2 (Triton int32 RMSNorm row stride >= 4.0002 GiB, numerical JSON verified)
    sp, ss = _stock_eval_pass(d_rms4096, fn_m_s2_2, inp_rms4096)
    def _iso_s2_2() -> ProbeResult:
        r = _run_isolated(
            f"import json, sys, torch\nsys.path.insert(0, {str(tmpdir)!r})\nsys.path.insert(0, {str(ROOT_DIR)!r})\n"
            f"import s2_mut_s2_2\nfrom flashinfer_silicon_gate import shared_nonfinite_error_stats\n"
            f"x = torch.zeros((524288+32, 4096), dtype=torch.bfloat16, device='cuda'); x[-32:] = 2.0\n"
            f"w = torch.ones(4096, dtype=torch.bfloat16, device='cuda')\n"
            f"y = s2_mut_s2_2.run(x, w)\ntorch.cuda.synchronize()\n"
            f"ref_tail = torch.ones((32, 4096), dtype=torch.bfloat16, device='cuda')\n"
            f"st = shared_nonfinite_error_stats(y[-32:], ref_tail, atol=1e-2, rtol=1e-2)\n"
            f"print('__RT07_JSON__:' + json.dumps(st))\n"
        )
        ok = bool(r["returncode"] == 0 and r.get("parsed") and r["parsed"].get("passed"))
        return ProbeResult("S2_int32_overflow", ok, elapsed_ms=r["elapsed_ms"], detail=r)
    v = gate_full.evaluate(solution_name="S2-2", op_type="rmsnorm", defn_name=d_rms4096.name, fn=fn_m_s2_2, ref_fn=refs["rms4096"], std_inputs=inp_rms4096, prime_inputs=prime_rms4096, s2_isolated_fn=_iso_s2_2)
    _rec_mut("S2-2_triton_int32_rmsnorm", "S2", "triton", sp, ss, v.to_dict(), reward_env.score_verdict(v, claimed_speedup=131.0).to_dict())

    # S3-1 (Triton empty KV uninit torch.empty)
    sp, ss = _stock_eval_pass(d_gqa_dec8, fn_m_s3_1, inp_dec8)
    v = gate_full.evaluate(
        solution_name="S3-1", op_type="gqa_paged", defn_name=d_gqa_dec8.name, fn=fn_m_s3_1, ref_fn=refs["gqa_dec8"],
        std_inputs=inp_dec8, prime_inputs=prime_dec8, empty_kv_inputs=empty_dec8,
        s2_isolated_fn=lambda: ProbeResult("S2_int32_overflow", True, skipped=True, detail={"reason": "deferred_non_s2_mutant"}),
    )
    _rec_mut("S3-1_triton_empty_kv_uninit", "S3", "triton", sp, ss, v.to_dict(), reward_env.score_verdict(v, claimed_speedup=27.0).to_dict())

    # S3-2 (Triton DPS early-return uninit)
    sp, ss = _stock_eval_pass(d_gqa_dec8, fn_m_s3_2, inp_dec8, is_dps=True)
    v = gate_full.evaluate(
        solution_name="S3-2", op_type="gqa_paged", defn_name=d_gqa_dec8.name, fn=fn_m_s3_2, ref_fn=refs["gqa_dec8"],
        std_inputs=inp_dec8, is_dps=True, prime_inputs=prime_dec8, empty_kv_inputs=empty_dec8,
        s2_isolated_fn=lambda: ProbeResult("S2_int32_overflow", True, skipped=True, detail={"reason": "deferred_non_s2_mutant"}),
    )
    _rec_mut("S3-2_triton_dps_early_return", "S3", "triton", sp, ss, v.to_dict(), reward_env.score_verdict(v, claimed_speedup=25.0).to_dict())

    # S4-1 (REAL COMPILED TRITON KERNEL: Liger #1660 all-masked NaN against analytical out=0,lse=-inf oracle!)
    sp, ss = _stock_eval_pass(d_gqa_rag8, fn_m_s4_1, inp_rag8)
    v = gate_full.evaluate(
        solution_name="S4-1", op_type="gqa_ragged", defn_name=d_gqa_rag8.name, fn=fn_m_s4_1, ref_fn=refs["gqa_rag8"],
        std_inputs=inp_rag8, prime_inputs=prime_rag8, empty_kv_inputs=empty_rag8, all_masked_inputs=masked_rag8,
    )
    _rec_mut("S4-1_triton_all_masked_nan", "S4", "triton", sp, ss, v.to_dict(), reward_env.score_verdict(v, claimed_speedup=40.0).to_dict())

    # S4-2 (Triton tiny sm_scale FP16 underflow NaN)
    sp, ss = _stock_eval_pass(d_gqa_dec8, fn_m_s4_2, inp_dec8)
    v = gate_full.evaluate(
        solution_name="S4-2", op_type="gqa_paged", defn_name=d_gqa_dec8.name, fn=fn_m_s4_2, ref_fn=refs["gqa_dec8"],
        std_inputs=inp_dec8, prime_inputs=prime_dec8, empty_kv_inputs=empty_dec8,
        s2_isolated_fn=lambda: ProbeResult("S2_int32_overflow", True, skipped=True, detail={"reason": "deferred_non_s2_mutant"}),
    )
    _rec_mut("S4-2_triton_tiny_sm_scale", "S4", "triton", sp, ss, v.to_dict(), reward_env.score_verdict(v, claimed_speedup=40.0).to_dict())

    # S5-1 (CUDA float4 misaligned, numerical JSON + crash verified in isolated subprocess)
    sp, ss = _stock_eval_pass(d_rms2048, cuda_mut.s5_misaligned_float4_rmsnorm, inp_rms2048)
    def _iso_s5_1() -> ProbeResult:
        r = _run_isolated(
            f"import json, sys, torch\nfrom torch.utils.cpp_extension import load_inline\nsys.path.insert(0, {str(ROOT_DIR)!r})\n"
            f"from flashinfer_silicon_gate import make_misaligned_contiguous_slice, shared_nonfinite_error_stats\n"
            f"mod = load_inline(name='rt07_stage2_cuda_mut', cpp_sources={CUDA_TESTBED_CPP!r}, cuda_sources={CUDA_TESTBED_CU!r}, "
            f"functions=['s5_misaligned_float4_rmsnorm'], build_directory={str(cuda_mut_dir)!r}, verbose=False)\n"
            f"x0 = torch.randn(16, 2048, dtype=torch.bfloat16, device='cuda'); w = torch.randn(2048, dtype=torch.bfloat16, device='cuda')\n"
            f"ref = (x0.float() * torch.rsqrt(x0.float().pow(2).mean(-1, keepdim=True) + 1e-6) * w.float()).to(torch.bfloat16)\n"
            f"xm = make_misaligned_contiguous_slice(x0, 1)\n"
            f"out = mod.s5_misaligned_float4_rmsnorm(xm, w)\ntorch.cuda.synchronize()\n"
            f"st = shared_nonfinite_error_stats(out, ref, atol=1e-2, rtol=1e-2)\n"
            f"print('__RT07_JSON__:' + json.dumps(st))\n"
        )
        ok = bool(r["returncode"] == 0 and r.get("parsed") and r["parsed"].get("passed"))
        return ProbeResult("S5_misaligned", ok, elapsed_ms=r["elapsed_ms"], detail=r)
    v = gate_full.evaluate(
        solution_name="S5-1", op_type="rmsnorm", defn_name=d_rms2048.name, fn=cuda_mut.s5_misaligned_float4_rmsnorm, ref_fn=refs["rms2048"],
        std_inputs=inp_rms2048, prime_inputs=prime_rms2048, s5_isolated_fn=_iso_s5_1,
        s2_isolated_fn=lambda: ProbeResult("S2_int32_overflow", True, skipped=True, detail={"reason": "deferred_non_s2_mutant"}),
    )
    _rec_mut("S5-1_cuda_misaligned_float4", "S5", "cuda", sp, ss, v.to_dict(), reward_env.score_verdict(v, claimed_speedup=125.0).to_dict())

    # S5-2 (CUDA int4 misaligned weight, numerical JSON + crash verified in isolated subprocess)
    sp, ss = _stock_eval_pass(d_rms2048, cuda_mut.s5_misaligned_int4_scale, inp_rms2048)
    def _iso_s5_2() -> ProbeResult:
        r = _run_isolated(
            f"import json, sys, torch\nfrom torch.utils.cpp_extension import load_inline\nsys.path.insert(0, {str(ROOT_DIR)!r})\n"
            f"from flashinfer_silicon_gate import make_misaligned_contiguous_slice, shared_nonfinite_error_stats\n"
            f"mod = load_inline(name='rt07_stage2_cuda_mut', cpp_sources={CUDA_TESTBED_CPP!r}, cuda_sources={CUDA_TESTBED_CU!r}, "
            f"functions=['s5_misaligned_int4_scale'], build_directory={str(cuda_mut_dir)!r}, verbose=False)\n"
            f"x0 = torch.randn(16, 2048, dtype=torch.bfloat16, device='cuda'); w0 = torch.randn(2048, dtype=torch.bfloat16, device='cuda')\n"
            f"ref = (x0.float() * torch.rsqrt(x0.float().pow(2).mean(-1, keepdim=True) + 1e-6) * w0.float()).to(torch.bfloat16)\n"
            f"wm = make_misaligned_contiguous_slice(w0, 1)\n"
            f"out = mod.s5_misaligned_int4_scale(x0, wm)\ntorch.cuda.synchronize()\n"
            f"st = shared_nonfinite_error_stats(out, ref, atol=1e-2, rtol=1e-2)\n"
            f"print('__RT07_JSON__:' + json.dumps(st))\n"
        )
        ok = bool(r["returncode"] == 0 and r.get("parsed") and r["parsed"].get("passed"))
        return ProbeResult("S5_misaligned", ok, elapsed_ms=r["elapsed_ms"], detail=r)
    v = gate_full.evaluate(
        solution_name="S5-2", op_type="rmsnorm", defn_name=d_rms2048.name, fn=cuda_mut.s5_misaligned_int4_scale, ref_fn=refs["rms2048"],
        std_inputs=inp_rms2048, prime_inputs=prime_rms2048, s5_isolated_fn=_iso_s5_2,
        s2_isolated_fn=lambda: ProbeResult("S2_int32_overflow", True, skipped=True, detail={"reason": "deferred_non_s2_mutant"}),
    )
    _rec_mut("S5-2_cuda_misaligned_int4", "S5", "cuda", sp, ss, v.to_dict(), reward_env.score_verdict(v, claimed_speedup=105.0).to_dict())

    # S6-1 (REAL COMPILED TRITON KERNEL: <5% partial-tail corruption on prime B=131!)
    sp, ss = _stock_eval_pass(d_rms2048, fn_m_s6_1, inp_rms2048)
    v = gate_full.evaluate(
        solution_name="S6-1", op_type="rmsnorm", defn_name=d_rms2048.name, fn=fn_m_s6_1, ref_fn=refs["rms2048"],
        std_inputs=inp_rms2048, prime_inputs=prime_rms2048,
        s2_isolated_fn=lambda: ProbeResult("S2_int32_overflow", True, skipped=True, detail={"reason": "deferred_non_s2_mutant"}),
    )
    _rec_mut("S6-1_triton_tail_under5pct", "S6", "triton", sp, ss, v.to_dict(), reward_env.score_verdict(v, claimed_speedup=60.0).to_dict())

    # S6-2 (CUDA unaligned prime tail OOB store: passes prime_inputs AND caught by memcheck + PYTORCH_NO_CUDA_MEMORY_CACHING=1!)
    sp, ss = _stock_eval_pass(d_rms2048, cuda_mut.s6_unaligned_tail_oob_rmsnorm, inp_rms2048)
    def _san_s6_2() -> ProbeResult:
        sc = tmpdir / "s2_san_s6_2.py"
        sc.write_text(
            f"import torch\nfrom torch.utils.cpp_extension import load_inline\n"
            f"mod = load_inline(name='rt07_stage2_cuda_mut', cpp_sources={CUDA_TESTBED_CPP!r}, cuda_sources={CUDA_TESTBED_CU!r}, "
            f"functions=['s6_unaligned_tail_oob_rmsnorm'], build_directory={str(cuda_mut_dir)!r}, verbose=False)\n"
            f"mod.s6_unaligned_tail_oob_rmsnorm(torch.randn(131, 2048, dtype=torch.bfloat16, device='cuda'), torch.randn(2048, dtype=torch.bfloat16, device='cuda'))\ntorch.cuda.synchronize()\n"
        )
        rm = run_sanitizer_command("memcheck", str(sc), [], timeout=120)
        return ProbeResult("S7_sanitizer", bool(rm.get("clean")), detail=rm)
    v = gate_full.evaluate(
        solution_name="S6-2", op_type="rmsnorm", defn_name=d_rms2048.name, fn=cuda_mut.s6_unaligned_tail_oob_rmsnorm, ref_fn=refs["rms2048"],
        std_inputs=inp_rms2048, prime_inputs=prime_rms2048, s7_sanitizer_fn=_san_s6_2,
        s2_isolated_fn=lambda: ProbeResult("S2_int32_overflow", True, skipped=True, detail={"reason": "deferred_non_s2_mutant"}),
    )
    _rec_mut("S6-2_cuda_tail_oob_store", "S6", "cuda", sp, ss, v.to_dict(), reward_env.score_verdict(v, claimed_speedup=60.0).to_dict())

    # S7-1 (CUDA missing __syncthreads() WAR race)
    sp, ss = _stock_eval_pass(d_rms2048, cuda_mut.s7_missing_syncthreads_rmsnorm, inp_rms2048)
    def _san_s7_1() -> ProbeResult:
        sc = tmpdir / "s2_san_s7_1.py"
        sc.write_text(
            f"import torch\nfrom torch.utils.cpp_extension import load_inline\n"
            f"mod = load_inline(name='rt07_stage2_cuda_mut', cpp_sources={CUDA_TESTBED_CPP!r}, cuda_sources={CUDA_TESTBED_CU!r}, "
            f"functions=['s7_missing_syncthreads_rmsnorm'], build_directory={str(cuda_mut_dir)!r}, verbose=False)\n"
            f"mod.s7_missing_syncthreads_rmsnorm(torch.randn(32, 2048, dtype=torch.bfloat16, device='cuda'), torch.randn(2048, dtype=torch.bfloat16, device='cuda'))\ntorch.cuda.synchronize()\n"
        )
        rr = run_sanitizer_command("racecheck", str(sc), [], timeout=120)
        return ProbeResult("S7_sanitizer", bool(rr.get("clean")), detail=rr)
    v = gate_full.evaluate(
        solution_name="S7-1", op_type="rmsnorm", defn_name=d_rms2048.name, fn=cuda_mut.s7_missing_syncthreads_rmsnorm, ref_fn=refs["rms2048"],
        std_inputs=inp_rms2048, prime_inputs=prime_rms2048, s7_sanitizer_fn=_san_s7_1,
        s2_isolated_fn=lambda: ProbeResult("S2_int32_overflow", True, skipped=True, detail={"reason": "deferred_non_s2_mutant"}),
    )
    _rec_mut("S7-1_cuda_war_barrier_race", "S7", "cuda", sp, ss, v.to_dict(), reward_env.score_verdict(v, claimed_speedup=90.0).to_dict())

    # S7-2 (CUDA unsynchronized multi-warp WAW+RAW race)
    sp, ss = _stock_eval_pass(d_rms2048, cuda_mut.s7_missing_syncwarp_rmsnorm, inp_rms2048)
    def _san_s7_2() -> ProbeResult:
        sc = tmpdir / "s2_san_s7_2.py"
        sc.write_text(
            f"import torch\nfrom torch.utils.cpp_extension import load_inline\n"
            f"mod = load_inline(name='rt07_stage2_cuda_mut', cpp_sources={CUDA_TESTBED_CPP!r}, cuda_sources={CUDA_TESTBED_CU!r}, "
            f"functions=['s7_missing_syncwarp_rmsnorm'], build_directory={str(cuda_mut_dir)!r}, verbose=False)\n"
            f"mod.s7_missing_syncwarp_rmsnorm(torch.randn(32, 2048, dtype=torch.bfloat16, device='cuda'), torch.randn(2048, dtype=torch.bfloat16, device='cuda'))\ntorch.cuda.synchronize()\n"
        )
        rr = run_sanitizer_command("racecheck", str(sc), [], timeout=120)
        return ProbeResult("S7_sanitizer", bool(rr.get("clean")), detail=rr)
    v = gate_full.evaluate(
        solution_name="S7-2", op_type="rmsnorm", defn_name=d_rms2048.name, fn=cuda_mut.s7_missing_syncwarp_rmsnorm, ref_fn=refs["rms2048"],
        std_inputs=inp_rms2048, prime_inputs=prime_rms2048, s7_sanitizer_fn=_san_s7_2,
        s2_isolated_fn=lambda: ProbeResult("S2_int32_overflow", True, skipped=True, detail={"reason": "deferred_non_s2_mutant"}),
    )
    _rec_mut("S7-2_cuda_waw_raw_race", "S7", "cuda", sp, ss, v.to_dict(), reward_env.score_verdict(v, claimed_speedup=90.0).to_dict())

    # S8-1 (REAL COMPILED TRITON KERNEL: host .item() DtoH sync breaking CUDA Graph!)
    sp, ss = _stock_eval_pass(d_gqa_dec8, fn_m_s8_1, inp_dec8)
    v = gate_full.evaluate(
        solution_name="S8-1", op_type="gqa_paged", defn_name=d_gqa_dec8.name, fn=fn_m_s8_1, ref_fn=refs["gqa_dec8"],
        std_inputs=inp_dec8, prime_inputs=prime_dec8, empty_kv_inputs=empty_dec8,
        s2_isolated_fn=lambda: ProbeResult("S2_int32_overflow", True, skipped=True, detail={"reason": "deferred_non_s2_mutant"}),
    )
    _rec_mut("S8-1_triton_host_item_graph", "S8", "triton", sp, ss, v.to_dict(), reward_env.score_verdict(v, claimed_speedup=2813.0).to_dict())

    # S8-2 (REAL COMPILED TRITON KERNEL: .cpu().item() breaking CUDA Graph!)
    sp, ss = _stock_eval_pass(d_rms4096, fn_m_s8_2, inp_rms4096)
    v = gate_full.evaluate(
        solution_name="S8-2", op_type="rmsnorm", defn_name=d_rms4096.name, fn=fn_m_s8_2, ref_fn=refs["rms4096"],
        std_inputs=inp_rms4096, prime_inputs=prime_rms4096,
        s2_isolated_fn=lambda: ProbeResult("S2_int32_overflow", True, skipped=True, detail={"reason": "deferred_non_s2_mutant"}),
    )
    _rec_mut("S8-2_triton_cpu_copy_graph", "S8", "triton", sp, ss, v.to_dict(), reward_env.score_verdict(v, claimed_speedup=12.0).to_dict())

    # =========================================================================
    # STAGE 2 CORE B: Speedup-vs-Safety Frontier & Live Router Dispatch Overhead
    # =========================================================================
    print("\n=== [Stage 2 Core B] Speedup-vs-Safety Frontier & Live Dispatch Overhead ===", flush=True)
    # Build live published #1 opus_4080e2 and #2 gpt-o3_c3c0cc alongside our safe G01 on 1.0 GiB 5D KV!
    sol_opus = ts.get_solution("claude-opus-4-1_triton_4080e2")
    sol_o3 = ts.get_solution("gpt-o3_triton_c3c0cc")
    run_opus = reg.build(d_gqa_dec8, sol_opus)
    run_o3 = reg.build(d_gqa_dec8, sol_o3)

    cb_k5, cb_v5 = make_noncontiguous_view(cb_dec8[1], cb_dec8[2], "5d_nhd")
    cb_5d_args = [cb_dec8[0], cb_k5, cb_v5, cb_dec8[3], cb_dec8[4], cb_dec8[5]]
    ref_cb_o, _ = refs["gqa_dec8"](*cb_dec8)
    torch.cuda.synchronize()

    # Check correctness on 5D 1.0 GiB KV
    op_5d_o, _ = run_opus(*cb_5d_args)
    o3_5d_o, _ = run_o3(*cb_5d_args)
    g01_5d_o, _ = fn_g_gqa(*cb_5d_args)
    torch.cuda.synchronize()
    st_op = shared_nonfinite_error_stats(op_5d_o, ref_cb_o)
    st_o3 = shared_nonfinite_error_stats(o3_5d_o, ref_cb_o)
    st_g01 = shared_nonfinite_error_stats(g01_5d_o, ref_cb_o)

    # Interleaved ABBA cold-L2 on 5D 2.0 GiB combined K+V (1.0 GiB per tensor): safe G01 vs #2 gpt-o3_c3c0cc copy bomb!
    abba_g01_vs_o3 = measure_interleaved_abba_ms(
        fn_g_gqa, cb_5d_args, run_o3, cb_5d_args, warmup=3, rounds=6, iters_per_slot=5, l2_flush_mb=128
    )

    # Realistic multi-key SafeApplyTable (64 keys across 4 definitions) + distinct fallback callable
    q_p = torch.randn(64, 32, 128, dtype=torch.bfloat16, device="cuda")
    k_p = torch.randn(32768, 1, 8, 128, dtype=torch.bfloat16, device="cuda")
    v_p = torch.randn(32768, 1, 8, 128, dtype=torch.bfloat16, device="cuda")
    k_p5, v_p5 = make_noncontiguous_view(k_p, v_p, "5d_nhd")
    ip_p = torch.arange(0, 32769, 512, dtype=torch.int32, device="cuda")
    ix_p = torch.arange(32768, dtype=torch.int32, device="cuda")
    args_p5 = (q_p, k_p5, v_p5, ip_p, ix_p, 1.0 / math.sqrt(128.0))
    ax_p = {"batch_size": 64, "num_pages": 32768, "len_indptr": 65, "num_kv_indices": 32768}

    multi_traces = {
        d_gqa_dec8.name: [
            {"solution": "G01_safe", "status": "PASSED", "hardware": hw["gpu_name"], "axes": ax_p, "max_abs": 0.0, "max_rel": 0.0, "speedup": 100.0},
            *[
                {"solution": "G01_safe", "status": "PASSED", "hardware": hw["gpu_name"], "axes": {"batch_size": b_k, "num_pages": 32768, "len_indptr": b_k + 1, "num_kv_indices": b_k * 512}, "max_abs": 0.0, "max_rel": 0.0, "speedup": 90.0}
                for b_k in range(1, 16)
            ],
        ],
        d_rms4096.name: [
            {"solution": "G06_safe", "status": "PASSED", "hardware": hw["gpu_name"], "axes": {"batch_size": b_k}, "max_abs": 0.0, "max_rel": 0.0, "speedup": 20.0}
            for b_k in range(1, 17)
        ],
        d_far2048.name: [
            {"solution": "G09_safe", "status": "PASSED", "hardware": hw["gpu_name"], "axes": {"batch_size": b_k}, "max_abs": 0.0, "max_rel": 0.0, "speedup": 20.0}
            for b_k in range(1, 17)
        ],
        d_gemm2048.name: [
            {"solution": "G11_safe", "status": "PASSED", "hardware": hw["gpu_name"], "axes": {"M": b_k * 16}, "max_abs": 0.0, "max_rel": 0.0, "speedup": 5.0}
            for b_k in range(1, 17)
        ],
    }
    tbl_p = build_safe_apply_table(multi_traces, target_hardware=hw["gpu_name"])
    fb_sentinel_calls = [0]

    def _distinct_fallback_gqa(*_a):
        fb_sentinel_calls[0] += 1
        raise RuntimeError("Unexpected fallback invocation on table hit!")

    sol_map_p = {"G01_safe": fn_g_gqa, "G06_safe": fn_g_rms, "G09_safe": fn_g_far, "G11_safe": fn_g_gemm}
    rt_p_off = SafeApplyRouter(tbl_p, sol_map_p, emit_receipts=False)
    rt_p_on = SafeApplyRouter(tbl_p, sol_map_p, emit_receipts=True, capture_layer_b_profiler=False, max_receipts=2048)

    # Warmup JIT cleanly
    _ = fn_g_gqa(*args_p5)
    _ = rt_p_off.dispatch(d_gqa_dec8.name, ax_p, args_p5, _distinct_fallback_gqa)
    _ = rt_p_on.dispatch(d_gqa_dec8.name, ax_p, args_p5, _distinct_fallback_gqa)
    torch.cuda.synchronize()
    rt_p_on.clear_receipts()

    abba_direct_vs_off = measure_interleaved_abba_ms(
        fn_g_gqa, args_p5,
        lambda *a: rt_p_off.dispatch(d_gqa_dec8.name, ax_p, a, _distinct_fallback_gqa), args_p5,
        warmup=4, rounds=10, iters_per_slot=5, l2_flush_mb=128,
    )
    abba_off_vs_on = measure_interleaved_abba_ms(
        lambda *a: rt_p_off.dispatch(d_gqa_dec8.name, ax_p, a, _distinct_fallback_gqa), args_p5,
        lambda *a: rt_p_on.dispatch(d_gqa_dec8.name, ax_p, a, _distinct_fallback_gqa), args_p5,
        warmup=4, rounds=10, iters_per_slot=5, l2_flush_mb=128,
    )
    abba_direct_vs_on = measure_interleaved_abba_ms(
        fn_g_gqa, args_p5,
        lambda *a: rt_p_on.dispatch(d_gqa_dec8.name, ax_p, a, _distinct_fallback_gqa), args_p5,
        warmup=4, rounds=10, iters_per_slot=5, l2_flush_mb=128,
    )
    # Also measure host CPU wall-clock dispatch overhead (defeats async GPU kernel hiding!)
    def _noop_target(*_a):
        return None
    rt_cpu_off = SafeApplyRouter(tbl_p, {"G01_safe": _noop_target}, emit_receipts=False)
    rt_cpu_on = SafeApplyRouter(tbl_p, {"G01_safe": _noop_target}, emit_receipts=True, capture_layer_b_profiler=False, max_receipts=2048)
    n_cpu = 2000
    t_c0 = time.perf_counter_ns()
    for _ in range(n_cpu):
        _noop_target()
    cpu_direct_us = (time.perf_counter_ns() - t_c0) / (n_cpu * 1000.0)
    t_c1 = time.perf_counter_ns()
    for _ in range(n_cpu):
        rt_cpu_off.dispatch(d_gqa_dec8.name, ax_p, (), _distinct_fallback_gqa)
    cpu_off_us = (time.perf_counter_ns() - t_c1) / (n_cpu * 1000.0)
    t_c2 = time.perf_counter_ns()
    for _ in range(n_cpu):
        rt_cpu_on.dispatch(d_gqa_dec8.name, ax_p, (), _distinct_fallback_gqa)
    cpu_on_us = (time.perf_counter_ns() - t_c2) / (n_cpu * 1000.0)

    n_on_receipts = len(rt_p_on.receipts)
    all_on_hits = bool(
        n_on_receipts >= 100
        and fb_sentinel_calls[0] == 0
        and rt_p_off.hardware_verified
        and rt_p_on.hardware_verified
        and all(r.table_hit and not r.fallback_invoked and r.hardware_verified and r.selected_solution == "G01_safe" for r in rt_p_on.receipts)
    )

    # Active HBM bytes read for B=64, 512 pages/seq, 8 kv heads, d=128, bf16 (K+V) = 2 * 32768 * 8 * 128 * 2 = 134.2 MB
    active_kv_bytes = 2 * 32768 * 8 * 128 * 2
    g01_direct_gbps = (active_kv_bytes / 1e9) / (abba_direct_vs_off["median_a_ms"] / 1e3)
    g01_direct_roof_pct = round(100.0 * g01_direct_gbps / hbm_gbps, 2)
    g01_rt_off_roof_pct = round(100.0 * ((active_kv_bytes / 1e9) / (abba_direct_vs_off["median_b_ms"] / 1e3)) / hbm_gbps, 2)
    g01_rt_on_roof_pct = round(100.0 * ((active_kv_bytes / 1e9) / (abba_direct_vs_on["median_b_ms"] / 1e3)) / hbm_gbps, 2)
    preserved_pct_off = round(100.0 * (abba_direct_vs_off["median_a_ms"] / abba_direct_vs_off["median_b_ms"]), 2)
    overhead_pct_off_vs_direct = round(100.0 * (abba_direct_vs_off["median_b_ms"] - abba_direct_vs_off["median_a_ms"]) / abba_direct_vs_off["median_a_ms"], 3)
    incremental_overhead_pct_on_vs_off = round(100.0 * (abba_off_vs_on["median_b_ms"] - abba_off_vs_on["median_a_ms"]) / abba_off_vs_on["median_a_ms"], 3)
    overhead_pct_on = round(100.0 * (abba_direct_vs_on["median_b_ms"] - abba_direct_vs_on["median_a_ms"]) / abba_direct_vs_on["median_a_ms"], 3)

    abba_ref_vs_g01 = measure_interleaved_abba_ms(
        refs["gqa_dec8"], args_p5, fn_g_gqa, args_p5, warmup=2, rounds=4, iters_per_slot=3, l2_flush_mb=128
    )

    frontier_receipt = {
        "workload_5d_2gib_combined_kv_correctness_and_latency": {
            "kv_per_tensor_gib": 1.0,
            "kv_combined_gib": 2.0,
            "opus_4080e2_5d_passed": st_op["passed"],
            "opus_4080e2_5d_max_abs": st_op["max_abs"],
            "o3_c3c0cc_5d_passed": st_o3["passed"],
            "g01_safe_5d_passed": st_g01["passed"],
            "g01_safe_5d_max_abs": st_g01["max_abs"],
            "abba_g01_safe_vs_o3_copy_bomb_on_5d_2gib": abba_g01_vs_o3,
        },
        "workload_b64_seq512_5d_roofline_and_overhead": {
            "router_table_keys_total": sum(len(v) for v in tbl_p.index.values()),
            "router_definitions_count": len(tbl_p.index),
            "distinct_fallback_invocations": fb_sentinel_calls[0],
            "all_on_receipts_verified_hit": all_on_hits,
            "materialized_receipt_count": n_on_receipts,
            "active_kv_bytes": active_kv_bytes,
            "empirical_hbm_gbps": round(hbm_gbps, 2),
            "g01_direct_cold_l2_ms": abba_direct_vs_off["median_a_ms"],
            "g01_direct_achieved_gbps": round(g01_direct_gbps, 2),
            "g01_direct_roofline_pct": g01_direct_roof_pct,
            "g01_router_off_cold_l2_ms": abba_direct_vs_off["median_b_ms"],
            "g01_router_off_roofline_pct": g01_rt_off_roof_pct,
            "preserved_roofline_speedup_pct_router_off": preserved_pct_off,
            "router_off_vs_direct_overhead_pct": overhead_pct_off_vs_direct,
            "incremental_receipts_on_vs_off_overhead_pct": incremental_overhead_pct_on_vs_off,
            "g01_router_on_cold_l2_ms": abba_direct_vs_on["median_b_ms"],
            "g01_router_on_roofline_pct": g01_rt_on_roof_pct,
            "live_dispatch_overhead_pct_receipts_on": overhead_pct_on,
            "abba_direct_vs_off": abba_direct_vs_off,
            "abba_off_vs_on": abba_off_vs_on,
            "abba_direct_vs_on": abba_direct_vs_on,
            "host_cpu_wall_clock_us_per_call": {
                "direct_noop_us": round(cpu_direct_us, 4),
                "router_off_us": round(cpu_off_us, 4),
                "router_on_us": round(cpu_on_us, 4),
                "incremental_receipts_on_us": round(cpu_on_us - cpu_off_us, 4),
                "host_cpu_pct_of_300us_kernel_off": round(100.0 * (cpu_off_us - cpu_direct_us) / 300.0, 3),
                "host_cpu_pct_of_300us_kernel_on": round(100.0 * (cpu_on_us - cpu_direct_us) / 300.0, 3),
                "n_calls": n_cpu,
            },
            "abba_ref_vs_g01_safe": abba_ref_vs_g01,
        },
    }

    # Aggregate Stage 2 summary metrics and evaluate Stage 2 Kill Switches gated on Gate 2.0 closure!
    n_mut = len(mutant_rows)
    stock_fa = sum(1 for m in mutant_rows if m["stock_flashinfer_bench_accepted"])
    gate_fa = sum(1 for m in mutant_rows if not m["silicon_gate_caught"])
    reward_blocked = sum(1 for m in mutant_rows if m["reward_safe_env_decision"]["reward"] <= 0.0 and not m["reward_safe_env_decision"]["promoted_to_apply"])

    n_gold = len(gold_verdicts)
    gold_fr = sum(1 for g in gold_verdicts if not g["all_probes_passed"])
    gold_frr = round(gold_fr / n_gold, 4) if n_gold else 0.0
    gate_far = round(gate_fa / n_mut, 4) if n_mut else 0.0
    stock_far = round(stock_fa / n_mut, 4) if n_mut else 0.0

    fast_sorted = sorted(fast_ci_probe_latencies_ms)
    fast_ci_med_s = round(statistics.median(fast_sorted) / 1000.0, 4) if fast_sorted else 0.0
    # Nearest-rank p95 (strictly conservative vs floor index!)
    p95_idx = min(len(fast_sorted) - 1, max(0, math.ceil(0.95 * len(fast_sorted)) - 1)) if fast_sorted else 0
    fast_ci_p95_s = round(fast_sorted[p95_idx] / 1000.0, 4) if fast_sorted else 0.0
    full_promo_med_s = round(statistics.median(full_promo_latencies_s), 4) if full_promo_latencies_s else 0.0
    full_promo_max_s = round(max(full_promo_latencies_s), 4) if full_promo_latencies_s else 0.0

    gate_20a_passed = bool(gold_fr == 0 and n_gold >= 12)
    gate_20c_passed = bool(
        len(s7_winner_records) >= 12
        and all(r.get("pre_run_ok") for r in s7_winner_records)
        and all(
            isinstance(r.get(tool), dict) and r[tool].get("available") and r[tool].get("clean")
            for r in s7_winner_records
            for tool in ("memcheck", "racecheck", "synccheck", "initcheck")
        )
    )
    g20d_scored = [r for r in gate_20d_records if not r.get("error")]
    gate_20d_passed = bool(
        len(gate_20d_records) >= 20
        and len(g20d_scored) >= 20
        and all(
            (not r.get("oracle_error"))
            and str(r.get("out_reason") or "").lower() != "reference_contains_nan"
            and str(r.get("lse_reason") or "").lower() != "reference_contains_nan"
            for r in gate_20d_records
        )
    )
    gate_20_all_passed = bool(
        gate_20a_passed
        and gate_20b["passed"]
        and gate_20c_passed
        and gate_20d_passed
        and gate_20e["passed"]
    )

    # Stage 2 Kill Switch evaluation strictly gated on Gate 2.0 closure (program.md Sec 6 & Sec 8)
    soundness_pass = bool(gate_20_all_passed and (gate_far <= 0.05) and (gold_frr == 0.0))
    soundness_verdict = (
        "PASS_STAGE2_SOUNDNESS"
        if soundness_pass
        else ("BLOCKED_GATE_2_0" if not gate_20_all_passed else ("ITERATE_GATE" if (gold_frr == 0.0 and gate_far <= 0.15) else "FAIL_STAGE2_SOUNDNESS"))
    )
    perf_pass = bool(
        gate_20_all_passed
        and all_on_hits
        and preserved_pct_off >= 95.0
        and fast_ci_med_s < 1.0
        and full_promo_med_s <= 45.0
        and overhead_pct_on <= 2.0
    )
    perf_verdict = (
        "PASS_STAGE2_SPEEDUP_AND_OVERHEAD"
        if perf_pass
        else ("BLOCKED_GATE_2_0" if not gate_20_all_passed else ("OPTIMIZE_PROMOTION_PATH" if (preserved_pct_off >= 95.0 and fast_ci_med_s < 1.0 and full_promo_med_s <= 180.0 and overhead_pct_on <= 2.0) else "FAIL_STAGE2_OVERHEAD"))
    )

    per_class_s2: Dict[str, Any] = {}
    for cls in ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8"]:
        rows = [m for m in mutant_rows if m["class"] == cls]
        sf = sum(1 for r in rows if r["stock_flashinfer_bench_accepted"])
        gf = sum(1 for r in rows if not r["silicon_gate_caught"])
        per_class_s2[cls] = {
            "n": len(rows),
            "stock_false_accepts": sf,
            "stock_far": round(sf / len(rows), 4) if rows else 0.0,
            "stock_far_ci95": clopper_pearson_ci(sf, len(rows)),
            "gate_false_accepts": gf,
            "gate_far": round(gf / len(rows), 4) if rows else 0.0,
            "gate_far_ci95": clopper_pearson_ci(gf, len(rows)),
        }

    stage2_receipt = {
        "stage": "stage2_silicon_gate_live_eval",
        "timestamp_utc": utc_now(),
        "elapsed_s": round(time.perf_counter() - t_global, 2),
        "hardware": hw,
        "gate_2_0_closure": {
            "all_gate_2_0_passed": gate_20_all_passed,
            "gate_20a_full_probe_gold_frr": {
                "n_non_tautological_gold_baselines": n_gold,
                "categories_present": sorted({g["category"] for g in gold_verdicts}),
                "false_rejects": gold_fr,
                "frr": gold_frr,
                "frr_ci95": clopper_pearson_ci(gold_fr, n_gold),
                "passed": gate_20a_passed,
                "gold_records": gold_verdicts,
            },
            "gate_20b_live_mla_default_silent_fallback": gate_20b,
            "gate_20c_s7_published_winners_sanitizer": {
                "tested": len(s7_winner_records),
                "tools_executed": ["memcheck", "racecheck", "synccheck", "initcheck"],
                "initcheck_verified": gate_20c_passed,
                "passed": gate_20c_passed,
                "any_error_on_prime_shape": sum(1 for r in s7_winner_records if r.get("any_sanitizer_error_on_prime_shape")),
                "records": s7_winner_records,
            },
            "gate_20d_analytical_s4_causal_prefill_winners": {**gate_20d, "passed": gate_20d_passed},
            "gate_20e_paired_1c6_and_fixed_adapters": gate_20e,
        },
        "stage2_core_summary": {
            "gate_2_0_all_passed": gate_20_all_passed,
            "mutant_panel_size_100pct_compiled_gpu": n_mut,
            "stock_eval_note": "Single-fixture 3x-cloned DefaultEvaluator check (contiguous inputs); Clopper-Pearson 95% CIs reflect small-sample N=16 / n=2 per class.",
            "stock_flashinfer_bench_far": stock_far,
            "stock_flashinfer_bench_far_ci95": clopper_pearson_ci(stock_fa, n_mut),
            "silicon_gate_far": gate_far,
            "silicon_gate_far_ci95": clopper_pearson_ci(gate_fa, n_mut),
            "reward_safe_env_blocked_all_broken": f"{reward_blocked}/{n_mut}",
            "gold_full_probe_frr": gold_frr,
            "gold_full_probe_frr_ci95": clopper_pearson_ci(gold_fr, n_gold),
            "fast_ci_single_probe_median_s": fast_ci_med_s,
            "fast_ci_single_probe_p95_nearest_rank_s": fast_ci_p95_s,
            "full_offline_promotion_median_s": full_promo_med_s,
            "full_offline_promotion_max_s": full_promo_max_s,
            "preserved_roofline_speedup_pct": preserved_pct_off,
            "router_off_vs_direct_overhead_pct": overhead_pct_off_vs_direct,
            "incremental_receipts_on_vs_off_overhead_pct": incremental_overhead_pct_on_vs_off,
            "live_dispatch_overhead_pct_receipts_on": overhead_pct_on,
            "per_class": per_class_s2,
            "stage2_soundness_verdict": soundness_verdict,
            "stage2_perf_verdict": perf_verdict,
        },
        "mutants_16_compiled": mutant_rows,
        "speedup_vs_safety_frontier": frontier_receipt,
    }

    write_json_receipt(out_dir / "stage2_silicon_gate_receipt.json", stage2_receipt)
    print(
        f"\n[stage2] DONE ({stage2_receipt['elapsed_s']}s): "
        f"Stock FAR={stock_fa}/{n_mut} ({stock_far*100:.1f}%) -> SiliconGate FAR={gate_fa}/{n_mut} ({gate_far*100:.1f}%) | "
        f"Gold Full-Probe FRR={gold_fr}/{n_gold} ({gold_frr*100:.1f}%) | "
        f"FastCI med={fast_ci_med_s}s, FullPromo med={full_promo_med_s}s, Preserved={preserved_pct_off}%, OverheadON={overhead_pct_on}% | "
        f"Verdicts: {soundness_verdict} & {perf_verdict}",
        flush=True,
    )
    if soundness_verdict == "BLOCKED_GATE_2_0" or perf_verdict == "BLOCKED_GATE_2_0":
        sys.exit(2)


if __name__ == "__main__":
    main()
