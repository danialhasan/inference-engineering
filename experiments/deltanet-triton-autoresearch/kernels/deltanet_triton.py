"""Fused Triton 3.x CUDA kernels for Gated DeltaNet decode and speculative tree rollback.

Key kernels (guarded so this module imports and executes cleanly on non-CUDA hosts
with exact PyTorch CPU/MPS fallbacks):

  1. `deltanet_recurrent_step_triton`:
     Fuses L2-normalization of q & k, log-decay exp(g_t), state read S_{t-1}^T k_t,
     rank-1 delta-rule update, and output projection o_t = scale * S_t^T q_t into
     ONE HBM read + ONE HBM write of the recurrent state S [B, H, d_k, d_v].
     Autotuned over (BLOCK_V, num_warps, num_stages) for T4 (SM75), L4 (SM89), and
     A100 (SM80).

  2. `deltanet_fused_spec_verify_triton`:
     - Linear draft chain fast path (`parents == [-1, 0, ..., K-2]`): keeps the
       [BLOCK_K, BLOCK_V] state tile resident in SRAM registers across ALL K drafted
       tokens, emits every step's output o_0..o_{K-1}, and commits ONLY the accepted
       prefix state S_accept back to HBM — reducing K HBM state reads + K writes to
       1 single HBM read + 1 HBM write (theoretical Kx HBM bandwidth speedup).
     - General branching draft tree path: executes the zero-state-copy Verify Phase
       (compact O(K * d_v) rank-1 delta log) followed by a single-pass Triton
       `_deltanet_commit_tree_deltas_kernel` that reads S_0 once and writes S_accept
       once (zero-op on rejection, zero Kx snapshot allocation).

  3. `quantized_state_step`:
     Fused INT8 (1 byte/elem + per-K-row fp32 scale) Triton kernel on CUDA and
     unified FP8-E4M3FN / INT8 / BF16 / FP16 state quantization hook for exploring
     the HBM-bandwidth vs numerical-drift Pareto frontier.
"""

from __future__ import annotations

from typing import Sequence

import torch

try:
    from ..reference import (
        deltanet_recurrent_step_ref,
        extract_ancestor_paths,
        is_linear_chain,
        l2_normalize,
        quantize_dequantize_state,
        tree_verify_checkpoint_delta_commit_phase,
        tree_verify_checkpoint_delta_verify_phase,
    )
except ImportError:
    from reference import (
        deltanet_recurrent_step_ref,
        extract_ancestor_paths,
        is_linear_chain,
        l2_normalize,
        quantize_dequantize_state,
        tree_verify_checkpoint_delta_commit_phase,
        tree_verify_checkpoint_delta_verify_phase,
    )

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


def triton_available() -> bool:
    """Return True iff Triton is installed and a CUDA device is active."""
    return bool(HAS_TRITON and torch.cuda.is_available())


# ---------------------------------------------------------------------------
# Triton 3.x CUDA Kernels (syntactically verified on all platforms, JIT on CUDA)
# ---------------------------------------------------------------------------

if HAS_TRITON:
    # Autotune grid covering T4 (SM75), L4 (SM89), and A100 (SM80).
    # Kept <= 3 stages and <= 64 BLOCK_V so every config fits cleanly in SM75 shared/reg files.
    _STEP_AUTOTUNE_CONFIGS = [
        triton.Config({"BLOCK_V": 16}, num_warps=2, num_stages=1),
        triton.Config({"BLOCK_V": 16}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 32}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_V": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 64}, num_warps=8, num_stages=3),
    ]

    _SPEC_AUTOTUNE_CONFIGS = [
        triton.Config({"BLOCK_V": 16}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_V": 16}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 32}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_V": 64}, num_warps=8, num_stages=2),
    ]

    @triton.autotune(configs=_STEP_AUTOTUNE_CONFIGS, key=["D_K", "D_V"])
    @triton.jit
    def _deltanet_recurrent_step_kernel(
        s_in_ptr,
        s_out_ptr,
        q_ptr,
        k_ptr,
        v_ptr,
        g_ptr,
        beta_ptr,
        o_ptr,
        stride_s_bh,
        stride_s_k,
        stride_s_v,
        stride_q_bh,
        stride_q_k,
        stride_k_bh,
        stride_k_k,
        stride_v_bh,
        stride_v_v,
        stride_o_bh,
        stride_o_v,
        scale,
        eps,
        D_K: tl.constexpr,
        D_V: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_V: tl.constexpr,
        USE_L2NORM: tl.constexpr,
    ):
        """Single-pass fused Gated DeltaNet decode step (1 HBM read + 1 HBM write of S)."""
        pid_bh = tl.program_id(0)
        pid_v = tl.program_id(1)

        offs_k = tl.arange(0, BLOCK_K)
        offs_v = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        k_mask = offs_k < D_K
        v_mask = offs_v < D_V
        sv_mask = k_mask[:, None] & v_mask[None, :]

        # Load q, k vectors [BLOCK_K] and optional L2-norm in FP32
        q = tl.load(q_ptr + pid_bh * stride_q_bh + offs_k * stride_q_k, mask=k_mask, other=0.0).to(
            tl.float32
        )
        k = tl.load(k_ptr + pid_bh * stride_k_bh + offs_k * stride_k_k, mask=k_mask, other=0.0).to(
            tl.float32
        )
        if USE_L2NORM:
            q = q * tl.rsqrt(tl.sum(q * q, axis=0) + eps)
            k = k * tl.rsqrt(tl.sum(k * k, axis=0) + eps)

        # Load v tile [BLOCK_V] and head scalars g, beta
        v = tl.load(v_ptr + pid_bh * stride_v_bh + offs_v * stride_v_v, mask=v_mask, other=0.0).to(
            tl.float32
        )
        g = tl.load(g_ptr + pid_bh).to(tl.float32)
        beta = tl.load(beta_ptr + pid_bh).to(tl.float32)
        alpha = tl.exp(g)

        # ONE HBM read of state tile [BLOCK_K, BLOCK_V]
        s_in_ptrs = (
            s_in_ptr
            + pid_bh * stride_s_bh
            + offs_k[:, None] * stride_s_k
            + offs_v[None, :] * stride_s_v
        )
        s = tl.load(s_in_ptrs, mask=sv_mask, other=0.0).to(tl.float32)

        # Fused decay + retrieve + rank-1 delta update + output projection in registers
        s = s * alpha
        kv_mem = tl.sum(s * k[:, None], axis=0)  # [BLOCK_V]
        delta = beta * (v - kv_mem)  # [BLOCK_V]
        s = s + k[:, None] * delta[None, :]  # [BLOCK_K, BLOCK_V]
        o = tl.sum(s * q[:, None], axis=0) * scale  # [BLOCK_V]

        # ONE HBM write of updated state tile + output tile
        s_out_ptrs = (
            s_out_ptr
            + pid_bh * stride_s_bh
            + offs_k[:, None] * stride_s_k
            + offs_v[None, :] * stride_s_v
        )
        tl.store(s_out_ptrs, s.to(s_out_ptr.dtype.element_ty), mask=sv_mask)
        tl.store(
            o_ptr + pid_bh * stride_o_bh + offs_v * stride_o_v,
            o.to(o_ptr.dtype.element_ty),
            mask=v_mask,
        )

    @triton.autotune(configs=_SPEC_AUTOTUNE_CONFIGS, key=["D_K", "D_V", "K_STEPS"])
    @triton.jit
    def _deltanet_fused_spec_verify_linear_kernel(
        s_in_ptr,
        s_out_ptr,
        q_ptr,
        k_ptr,
        v_ptr,
        g_ptr,
        beta_ptr,
        accept_len_ptr,
        o_ptr,
        stride_s_bh,
        stride_s_k,
        stride_s_v,
        stride_q_b,
        stride_q_t,
        stride_q_h,
        stride_q_k,
        stride_k_b,
        stride_k_t,
        stride_k_h,
        stride_k_k,
        stride_v_b,
        stride_v_t,
        stride_v_h,
        stride_v_v,
        stride_g_b,
        stride_g_t,
        stride_g_h,
        stride_beta_b,
        stride_beta_t,
        stride_beta_h,
        stride_o_b,
        stride_o_t,
        stride_o_h,
        stride_o_v,
        H,
        K_STEPS,
        scale,
        eps,
        D_K: tl.constexpr,
        D_V: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_V: tl.constexpr,
        USE_L2NORM: tl.constexpr,
    ):
        """SRAM-resident K-step speculative verify + branchless accepted-prefix commit.

        Keeps the [BLOCK_K, BLOCK_V] state tile in registers across all K_STEPS drafted
        tokens and writes ONLY the accepted prefix state back to HBM:
          1 HBM read + 1 HBM write total (vs K reads + 2K writes for snapshot copy).
        """
        pid_bh = tl.program_id(0)
        pid_v = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H

        offs_k = tl.arange(0, BLOCK_K)
        offs_v = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        k_mask = offs_k < D_K
        v_mask = offs_v < D_V
        sv_mask = k_mask[:, None] & v_mask[None, :]

        # ONE HBM read of committed checkpoint S_0
        s_in_ptrs = (
            s_in_ptr
            + pid_bh * stride_s_bh
            + offs_k[:, None] * stride_s_k
            + offs_v[None, :] * stride_s_v
        )
        s_curr = tl.load(s_in_ptrs, mask=sv_mask, other=0.0).to(tl.float32)
        s_commit = s_curr

        accept_len = tl.load(accept_len_ptr + b)
        tile_ones = (offs_k[:, None] >= 0) & (offs_v[None, :] >= 0)

        for step in range(0, K_STEPS):
            q = tl.load(
                q_ptr + b * stride_q_b + step * stride_q_t + h * stride_q_h + offs_k * stride_q_k,
                mask=k_mask,
                other=0.0,
            ).to(tl.float32)
            k = tl.load(
                k_ptr + b * stride_k_b + step * stride_k_t + h * stride_k_h + offs_k * stride_k_k,
                mask=k_mask,
                other=0.0,
            ).to(tl.float32)
            if USE_L2NORM:
                q = q * tl.rsqrt(tl.sum(q * q, axis=0) + eps)
                k = k * tl.rsqrt(tl.sum(k * k, axis=0) + eps)

            v = tl.load(
                v_ptr + b * stride_v_b + step * stride_v_t + h * stride_v_h + offs_v * stride_v_v,
                mask=v_mask,
                other=0.0,
            ).to(tl.float32)
            g = tl.load(g_ptr + b * stride_g_b + step * stride_g_t + h * stride_g_h).to(tl.float32)
            beta = tl.load(
                beta_ptr + b * stride_beta_b + step * stride_beta_t + h * stride_beta_h
            ).to(tl.float32)
            alpha = tl.exp(g)

            # In-register state transition
            s_curr = s_curr * alpha
            kv_mem = tl.sum(s_curr * k[:, None], axis=0)
            delta = beta * (v - kv_mem)
            s_curr = s_curr + k[:, None] * delta[None, :]
            o_step = tl.sum(s_curr * q[:, None], axis=0) * scale

            tl.store(
                o_ptr + b * stride_o_b + step * stride_o_t + h * stride_o_h + offs_v * stride_o_v,
                o_step.to(o_ptr.dtype.element_ty),
                mask=v_mask,
            )

            # Branchless register commit for accepted prefix (0 -> preserves S_0)
            commit_mask = tile_ones & (step < accept_len)
            s_commit = tl.where(commit_mask, s_curr, s_commit)

        # ONE HBM write of accepted post-rollback state S_accept
        s_out_ptrs = (
            s_out_ptr
            + pid_bh * stride_s_bh
            + offs_k[:, None] * stride_s_k
            + offs_v[None, :] * stride_s_v
        )
        tl.store(s_out_ptrs, s_commit.to(s_out_ptr.dtype.element_ty), mask=sv_mask)

    @triton.autotune(configs=_SPEC_AUTOTUNE_CONFIGS, key=["D_K", "D_V", "MAX_DEPTH"])
    @triton.jit
    def _deltanet_commit_tree_deltas_kernel(
        s_in_ptr,
        s_out_ptr,
        k_norm_ptr,
        u_deltas_ptr,
        gamma_ptr,
        path_nodes_ptr,
        path_weights_ptr,
        path_len_ptr,
        stride_s_bh,
        stride_s_k,
        stride_s_v,
        stride_kn_b,
        stride_kn_t,
        stride_kn_h,
        stride_kn_k,
        stride_u_b,
        stride_u_t,
        stride_u_h,
        stride_u_v,
        stride_pn_b,
        stride_pn_d,
        stride_pw_b,
        stride_pw_d,
        stride_pw_h,
        H,
        MAX_DEPTH,
        D_K: tl.constexpr,
        D_V: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        """Phase 2 Copy-on-Accept commit for ANY branching draft tree in 1 HBM pass.

        Computes:
          S_accept[b, h] = gamma_a * S_0[b, h] + sum_{d=0}^{path_len-1} w_d * k_{node_d} (x) u_{node_d}^T
        """
        pid_bh = tl.program_id(0)
        pid_v = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H

        offs_k = tl.arange(0, BLOCK_K)
        offs_v = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        k_mask = offs_k < D_K
        v_mask = offs_v < D_V
        sv_mask = k_mask[:, None] & v_mask[None, :]

        s_in_ptrs = (
            s_in_ptr
            + pid_bh * stride_s_bh
            + offs_k[:, None] * stride_s_k
            + offs_v[None, :] * stride_s_v
        )
        s = tl.load(s_in_ptrs, mask=sv_mask, other=0.0).to(tl.float32)

        gamma_a = tl.load(gamma_ptr + pid_bh).to(tl.float32)
        p_len = tl.load(path_len_ptr + b)
        s = s * gamma_a

        for d in range(0, MAX_DEPTH):
            active = d < p_len
            raw_node = tl.load(path_nodes_ptr + b * stride_pn_b + d * stride_pn_d)
            safe_node = tl.where(active, raw_node, 0)
            w_raw = tl.load(
                path_weights_ptr + b * stride_pw_b + d * stride_pw_d + h * stride_pw_h
            ).to(tl.float32)
            w = tl.where(active, w_raw, 0.0)

            k_d = tl.load(
                k_norm_ptr
                + b * stride_kn_b
                + safe_node * stride_kn_t
                + h * stride_kn_h
                + offs_k * stride_kn_k,
                mask=k_mask,
                other=0.0,
            ).to(tl.float32)
            u_d = tl.load(
                u_deltas_ptr
                + b * stride_u_b
                + safe_node * stride_u_t
                + h * stride_u_h
                + offs_v * stride_u_v,
                mask=v_mask,
                other=0.0,
            ).to(tl.float32)
            s = s + (w * k_d)[:, None] * u_d[None, :]

        s_out_ptrs = (
            s_out_ptr
            + pid_bh * stride_s_bh
            + offs_k[:, None] * stride_s_k
            + offs_v[None, :] * stride_s_v
        )
        tl.store(s_out_ptrs, s.to(s_out_ptr.dtype.element_ty), mask=sv_mask)

    @triton.jit
    def _deltanet_int8_state_step_kernel(
        s_q_in_ptr,
        s_scale_in_ptr,
        s_q_out_ptr,
        s_scale_out_ptr,
        q_ptr,
        k_ptr,
        v_ptr,
        g_ptr,
        beta_ptr,
        o_ptr,
        stride_s_bh,
        stride_s_k,
        stride_s_v,
        stride_sc_bh,
        stride_sc_k,
        stride_sc_vt,
        stride_q_bh,
        stride_q_k,
        stride_k_bh,
        stride_k_k,
        stride_v_bh,
        stride_v_v,
        stride_o_bh,
        stride_o_v,
        scale,
        eps,
        D_K: tl.constexpr,
        D_V: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_V: tl.constexpr,
        USE_L2NORM: tl.constexpr,
    ):
        """Fused INT8 state-compressed DeltaNet step (1 byte/elem HBM traffic for S).

        Uses symmetric per-(k, v-group) INT8 quantization with group size = BLOCK_V
        (e.g., 32 -> 1.125 bytes/elem total, 3.56x compression vs FP32), working for
        arbitrary D_V (64, 128, 256, ...).
        """
        pid_bh = tl.program_id(0)
        pid_v = tl.program_id(1)

        offs_k = tl.arange(0, BLOCK_K)
        offs_v = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        k_mask = offs_k < D_K
        v_mask = offs_v < D_V
        sv_mask = k_mask[:, None] & v_mask[None, :]

        q = tl.load(q_ptr + pid_bh * stride_q_bh + offs_k * stride_q_k, mask=k_mask, other=0.0).to(
            tl.float32
        )
        k = tl.load(k_ptr + pid_bh * stride_k_bh + offs_k * stride_k_k, mask=k_mask, other=0.0).to(
            tl.float32
        )
        if USE_L2NORM:
            q = q * tl.rsqrt(tl.sum(q * q, axis=0) + eps)
            k = k * tl.rsqrt(tl.sum(k * k, axis=0) + eps)

        v = tl.load(v_ptr + pid_bh * stride_v_bh + offs_v * stride_v_v, mask=v_mask, other=0.0).to(
            tl.float32
        )
        g = tl.load(g_ptr + pid_bh).to(tl.float32)
        beta = tl.load(beta_ptr + pid_bh).to(tl.float32)
        alpha = tl.exp(g)

        # Load quantized INT8 tile (1 byte/elem) + per-(k, pid_v) fp32 scale
        s_q = tl.load(
            s_q_in_ptr
            + pid_bh * stride_s_bh
            + offs_k[:, None] * stride_s_k
            + offs_v[None, :] * stride_s_v,
            mask=sv_mask,
            other=0,
        ).to(tl.float32)
        row_scale = tl.load(
            s_scale_in_ptr
            + pid_bh * stride_sc_bh
            + offs_k * stride_sc_k
            + pid_v * stride_sc_vt,
            mask=k_mask,
            other=1.0,
        ).to(tl.float32)
        s = s_q * row_scale[:, None]

        # Exact FP32 recurrence inside registers
        s = s * alpha
        kv_mem = tl.sum(s * k[:, None], axis=0)
        delta = beta * (v - kv_mem)
        s = s + k[:, None] * delta[None, :]
        o = tl.sum(s * q[:, None], axis=0) * scale

        # Re-quantize to INT8 per-(k, pid_v) group inside registers before HBM store
        s_masked = tl.where(sv_mask, s, 0.0)
        row_amax = tl.max(tl.abs(s_masked), axis=1)
        new_scale = tl.maximum(row_amax, 1e-8) / 127.0
        scaled_s = s / new_scale[:, None]
        s_rounded = tl.where(
            scaled_s >= 0.0, tl.floor(scaled_s + 0.5), -tl.floor(-scaled_s + 0.5)
        )
        s_q_new = tl.minimum(tl.maximum(s_rounded, -127.0), 127.0).to(tl.int8)

        tl.store(
            s_q_out_ptr
            + pid_bh * stride_s_bh
            + offs_k[:, None] * stride_s_k
            + offs_v[None, :] * stride_s_v,
            s_q_new,
            mask=sv_mask,
        )
        tl.store(
            s_scale_out_ptr
            + pid_bh * stride_sc_bh
            + offs_k * stride_sc_k
            + pid_v * stride_sc_vt,
            new_scale,
            mask=k_mask,
        )
        tl.store(
            o_ptr + pid_bh * stride_o_bh + offs_v * stride_o_v,
            o.to(o_ptr.dtype.element_ty),
            mask=v_mask,
        )


# ---------------------------------------------------------------------------
# Public Dispatch Wrappers (Triton on CUDA, PyTorch Fallback on CPU / MPS)
# ---------------------------------------------------------------------------


def deltanet_recurrent_step_triton(
    state: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    use_l2norm: bool = True,
    scale: float = 1.0,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Gated DeltaNet recurrent decode step (Triton on CUDA, PyTorch fallback otherwise)."""
    bsz, heads, d_k, d_v = state.shape
    out_dtype = q.dtype

    if not (triton_available() and state.is_cuda):
        o_fp32, s_fp32 = deltanet_recurrent_step_ref(
            state, q, k, v, g, beta, use_l2norm=use_l2norm, scale=scale, eps=eps
        )
        return o_fp32.to(out_dtype), s_fp32.to(state.dtype)

    s_in = state.contiguous()
    q_c = q.contiguous()
    k_c = k.contiguous()
    v_c = v.contiguous()
    g_c = g.contiguous()
    beta_c = beta.contiguous()

    s_out = torch.empty_like(s_in)
    o = torch.empty((bsz, heads, d_v), dtype=out_dtype, device=state.device)

    bh = bsz * heads
    s_in_3d = s_in.view(bh, d_k, d_v)
    s_out_3d = s_out.view(bh, d_k, d_v)
    q_2d = q_c.view(bh, d_k)
    k_2d = k_c.view(bh, d_k)
    v_2d = v_c.view(bh, d_v)
    g_1d = g_c.view(bh)
    beta_1d = beta_c.view(bh)
    o_2d = o.view(bh, d_v)

    block_k = triton.next_power_of_2(d_k)

    def grid(meta):
        return (bh, triton.cdiv(d_v, meta["BLOCK_V"]))

    _deltanet_recurrent_step_kernel[grid](
        s_in_3d,
        s_out_3d,
        q_2d,
        k_2d,
        v_2d,
        g_1d,
        beta_1d,
        o_2d,
        s_in_3d.stride(0),
        s_in_3d.stride(1),
        s_in_3d.stride(2),
        q_2d.stride(0),
        q_2d.stride(1),
        k_2d.stride(0),
        k_2d.stride(1),
        v_2d.stride(0),
        v_2d.stride(1),
        o_2d.stride(0),
        o_2d.stride(1),
        float(scale),
        float(eps),
        D_K=d_k,
        D_V=d_v,
        BLOCK_K=block_k,
        USE_L2NORM=use_l2norm,
    )
    return o, s_out


def deltanet_fused_spec_verify_triton(
    state0: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    parents: Sequence[int] | None = None,
    accepted_node: torch.Tensor | Sequence[int] | None = None,
    accept_lens: torch.Tensor | Sequence[int] | None = None,
    use_l2norm: bool = True,
    scale: float = 1.0,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused SRAM-resident speculative tree-verify + copy-on-accept state rollback.

    Supports both:
      - Linear draft chains (`parents is None` or `parents == [-1, 0, ..., K-2]`):
        executes all K steps inside registers in a single Triton kernel launch
        (1 HBM read + 1 HBM write of S).
      - Arbitrary branching draft trees (`parents[i] < i`): executes zero-state-copy
        delta verification followed by single-pass Triton path commit (1 HBM read +
        1 HBM write of S, zero Kx snapshot allocation).

    Provide either `accepted_node` (values in [-1, K-1]) OR `accept_lens` (values in
    [0, K] for linear chains, where accept_len == accepted_node + 1).
    """
    bsz, k_steps, heads, d_k = q.shape
    d_v = v.shape[-1]
    out_dtype = q.dtype

    if parents is None:
        parents = [-1] + list(range(k_steps - 1))
    else:
        parents = list(parents)

    if accepted_node is not None and accept_lens is not None:
        raise ValueError("Pass only one of `accepted_node` or `accept_lens`, not both.")
    if accepted_node is None and accept_lens is None:
        accept_lens_t = torch.full((bsz,), k_steps, dtype=torch.int32, device=state0.device)
        accepted_node_t = accept_lens_t.to(torch.int64) - 1
    elif accept_lens is not None:
        if not is_linear_chain(parents):
            raise ValueError("`accept_lens` is only valid for linear chains; pass `accepted_node`.")
        accept_lens_t = (
            accept_lens.to(dtype=torch.int32, device=state0.device)
            if isinstance(accept_lens, torch.Tensor)
            else torch.tensor(list(accept_lens), dtype=torch.int32, device=state0.device)
        )
        accepted_node_t = accept_lens_t.to(torch.int64) - 1
    else:
        assert accepted_node is not None
        accepted_node_t = (
            accepted_node.to(dtype=torch.int64, device=state0.device)
            if isinstance(accepted_node, torch.Tensor)
            else torch.tensor(list(accepted_node), dtype=torch.int64, device=state0.device)
        )
        accept_lens_t = (accepted_node_t + 1).to(torch.int32)

    linear = is_linear_chain(parents)

    # Fast path: single-launch SRAM-resident Triton kernel for linear speculative chains
    if linear and triton_available() and state0.is_cuda:
        s_in = state0.contiguous()
        s_out = torch.empty_like(s_in)
        q_c = q.contiguous()
        k_c = k.contiguous()
        v_c = v.contiguous()
        g_c = g.contiguous()
        beta_c = beta.contiguous()
        acc_c = accept_lens_t.contiguous()
        o = torch.empty((bsz, k_steps, heads, d_v), dtype=out_dtype, device=state0.device)

        bh = bsz * heads
        s_in_3d = s_in.view(bh, d_k, d_v)
        s_out_3d = s_out.view(bh, d_k, d_v)
        block_k = triton.next_power_of_2(d_k)

        def grid(meta):
            return (bh, triton.cdiv(d_v, meta["BLOCK_V"]))

        _deltanet_fused_spec_verify_linear_kernel[grid](
            s_in_3d,
            s_out_3d,
            q_c,
            k_c,
            v_c,
            g_c,
            beta_c,
            acc_c,
            o,
            s_in_3d.stride(0),
            s_in_3d.stride(1),
            s_in_3d.stride(2),
            q_c.stride(0),
            q_c.stride(1),
            q_c.stride(2),
            q_c.stride(3),
            k_c.stride(0),
            k_c.stride(1),
            k_c.stride(2),
            k_c.stride(3),
            v_c.stride(0),
            v_c.stride(1),
            v_c.stride(2),
            v_c.stride(3),
            g_c.stride(0),
            g_c.stride(1),
            g_c.stride(2),
            beta_c.stride(0),
            beta_c.stride(1),
            beta_c.stride(2),
            o.stride(0),
            o.stride(1),
            o.stride(2),
            o.stride(3),
            heads,
            k_steps,
            float(scale),
            float(eps),
            D_K=d_k,
            D_V=d_v,
            BLOCK_K=block_k,
            USE_L2NORM=use_l2norm,
        )
        return o, s_out

    # General branching tree (or non-CUDA fallback): zero-copy Verify Phase + Commit Phase
    outputs_fp32, delta_log = tree_verify_checkpoint_delta_verify_phase(
        state0,
        q,
        k,
        v,
        g,
        beta,
        parents,
        use_l2norm=use_l2norm,
        scale=scale,
        eps=eps,
    )

    if triton_available() and state0.is_cuda:
        paths = extract_ancestor_paths(parents)
        max_depth = max(len(p) for p in paths)
        path_nodes = torch.zeros((bsz, max_depth), dtype=torch.int32, device=state0.device)
        path_weights = torch.zeros((bsz, max_depth, heads), dtype=torch.float32, device=state0.device)
        path_lens = torch.zeros((bsz,), dtype=torch.int32, device=state0.device)
        gamma_a = torch.ones((bsz, heads), dtype=torch.float32, device=state0.device)

        acc_cpu = accepted_node_t.tolist()
        for b, a in enumerate(acc_cpu):
            if a < 0:
                continue
            p_list = paths[a]
            path_lens[b] = len(p_list)
            gamma_a[b] = torch.exp(delta_log.cum_log_g[b, a])
            for d, node_j in enumerate(p_list):
                path_nodes[b, d] = node_j
                path_weights[b, d] = torch.exp(
                    delta_log.cum_log_g[b, a] - delta_log.cum_log_g[b, node_j]
                )

        s_in = state0.contiguous()
        s_out = torch.empty_like(s_in)
        bh = bsz * heads
        s_in_3d = s_in.view(bh, d_k, d_v)
        s_out_3d = s_out.view(bh, d_k, d_v)
        k_norm_c = delta_log.k_norm.contiguous()
        u_deltas_c = delta_log.u_deltas.contiguous()
        gamma_1d = gamma_a.contiguous().view(bh)
        block_k = triton.next_power_of_2(d_k)

        def commit_grid(meta):
            return (bh, triton.cdiv(d_v, meta["BLOCK_V"]))

        _deltanet_commit_tree_deltas_kernel[commit_grid](
            s_in_3d,
            s_out_3d,
            k_norm_c,
            u_deltas_c,
            gamma_1d,
            path_nodes,
            path_weights,
            path_lens,
            s_in_3d.stride(0),
            s_in_3d.stride(1),
            s_in_3d.stride(2),
            k_norm_c.stride(0),
            k_norm_c.stride(1),
            k_norm_c.stride(2),
            k_norm_c.stride(3),
            u_deltas_c.stride(0),
            u_deltas_c.stride(1),
            u_deltas_c.stride(2),
            u_deltas_c.stride(3),
            path_nodes.stride(0),
            path_nodes.stride(1),
            path_weights.stride(0),
            path_weights.stride(1),
            path_weights.stride(2),
            heads,
            max_depth,
            D_K=d_k,
            D_V=d_v,
            BLOCK_K=block_k,
        )
        return outputs_fp32.to(out_dtype), s_out

    s_acc_fp32 = tree_verify_checkpoint_delta_commit_phase(state0, delta_log, accepted_node_t)
    return outputs_fp32.to(out_dtype), s_acc_fp32.to(state0.dtype)


def quantized_state_step(
    state: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    quant_mode: str = "fp8_e4m3fn",
    use_l2norm: bool = True,
    scale: float = 1.0,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """State-quantized Gated DeltaNet step for bandwidth-vs-drift Pareto analysis.

    On CUDA+Triton with `quant_mode == "int8"`, runs the fused INT8-in/INT8-out Triton
    kernel reading and writing 1 byte/elem for S. On other precisions or non-CUDA devices,
    quantizes S into `quant_mode`, executes the exact FP32 recurrence, and re-quantizes S_new.

    Returns:
        o:               [B, H, d_v] output tensor.
        state_dequant:   [B, H, d_k, d_v] FP32 dequantized post-step state (for error comparison).
        stats:           dict with `bytes_per_elem` and `compression_vs_fp32`.
    """
    bsz, heads, d_k, d_v = state.shape

    if quant_mode == "int8" and triton_available() and state.is_cuda:
        group_v = 32 if d_v >= 32 else triton.next_power_of_2(d_v)
        num_v_tiles = triton.cdiv(d_v, group_v)
        bh = bsz * heads
        s_fp32 = state.to(torch.float32).contiguous().view(bh, d_k, d_v)

        # Quantize per-(k, v-group) to match the fused INT8 Triton tile layout
        pad_v = num_v_tiles * group_v - d_v
        s_padded = (
            torch.nn.functional.pad(s_fp32, (0, pad_v)) if pad_v > 0 else s_fp32
        ).view(bh, d_k, num_v_tiles, group_v)
        amax = s_padded.abs().amax(dim=-1).clamp(min=1e-8)  # [BH, d_k, num_v_tiles]
        sc_in_3d = (amax / 127.0).contiguous()
        s_q_padded = torch.round(s_padded / sc_in_3d.unsqueeze(-1)).clamp(-127.0, 127.0).to(
            torch.int8
        )
        s_q_in_3d = s_q_padded.view(bh, d_k, num_v_tiles * group_v)[:, :, :d_v].contiguous()

        s_q_out_3d = torch.empty_like(s_q_in_3d)
        sc_out_3d = torch.empty_like(sc_in_3d)
        q_2d = q.contiguous().view(bh, d_k)
        k_2d = k.contiguous().view(bh, d_k)
        v_2d = v.contiguous().view(bh, d_v)
        g_1d = g.contiguous().view(bh)
        beta_1d = beta.contiguous().view(bh)
        o_2d = torch.empty((bh, d_v), dtype=q.dtype, device=state.device)
        block_k = triton.next_power_of_2(d_k)

        _deltanet_int8_state_step_kernel[(bh, num_v_tiles)](
            s_q_in_3d,
            sc_in_3d,
            s_q_out_3d,
            sc_out_3d,
            q_2d,
            k_2d,
            v_2d,
            g_1d,
            beta_1d,
            o_2d,
            s_q_in_3d.stride(0),
            s_q_in_3d.stride(1),
            s_q_in_3d.stride(2),
            sc_in_3d.stride(0),
            sc_in_3d.stride(1),
            sc_in_3d.stride(2),
            q_2d.stride(0),
            q_2d.stride(1),
            k_2d.stride(0),
            k_2d.stride(1),
            v_2d.stride(0),
            v_2d.stride(1),
            o_2d.stride(0),
            o_2d.stride(1),
            float(scale),
            float(eps),
            D_K=d_k,
            D_V=d_v,
            BLOCK_K=block_k,
            BLOCK_V=group_v,
            USE_L2NORM=use_l2norm,
            num_warps=4,
            num_stages=2,
        )
        s_q_out_pad = (
            torch.nn.functional.pad(s_q_out_3d, (0, pad_v)) if pad_v > 0 else s_q_out_3d
        ).view(bh, d_k, num_v_tiles, group_v)
        s_dequant = (
            (s_q_out_pad.to(torch.float32) * sc_out_3d.unsqueeze(-1))
            .view(bh, d_k, num_v_tiles * group_v)[:, :, :d_v]
            .view(bsz, heads, d_k, d_v)
        )
        bpe = 1.0 + 4.0 / group_v
        return o_2d.view(bsz, heads, d_v), s_dequant, {
            "bytes_per_elem": bpe,
            "compression_vs_fp32": 4.0 / bpe,
        }

    # General exact quantization path (FP8-E4M3FN, INT8 any d_v, BF16, FP16, FP32)
    s_in_dq, bpe = quantize_dequantize_state(state, quant_mode=quant_mode)
    o_fp32, s_new_fp32 = deltanet_recurrent_step_ref(
        s_in_dq, q, k, v, g, beta, use_l2norm=use_l2norm, scale=scale, eps=eps
    )
    s_out_dq, _ = quantize_dequantize_state(s_new_fp32, quant_mode=quant_mode)
    return o_fp32.to(q.dtype), s_out_dq, {
        "bytes_per_elem": bpe,
        "compression_vs_fp32": 4.0 / bpe,
    }


def eager_pytorch_step(
    state: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    use_l2norm: bool = True,
    scale: float = 1.0,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unfused PyTorch eager baseline (reads/writes intermediate S tensors to HBM)."""
    qf = l2_normalize(q, eps=eps) if use_l2norm else q.to(torch.float32)
    kf = l2_normalize(k, eps=eps) if use_l2norm else k.to(torch.float32)
    vf = v.to(torch.float32)
    alpha = torch.exp(g.to(torch.float32))
    bf = beta.to(torch.float32)

    s_decayed = state.to(torch.float32) * alpha[:, :, None, None]
    kv_mem = torch.einsum("bhkv,bhk->bhv", s_decayed, kf)
    delta = bf.unsqueeze(-1) * (vf - kv_mem)
    s_new = s_decayed + torch.einsum("bhk,bhv->bhkv", kf, delta)
    o = torch.einsum("bhkv,bhk->bhv", s_new, qf) * scale
    return o.to(q.dtype), s_new.to(state.dtype)
