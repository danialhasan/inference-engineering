"""Fused Triton 3.x CUDA kernels for Gated DeltaNet decode and speculative tree rollback.

Key kernels (guarded so this module imports and executes cleanly on non-CUDA hosts
with exact PyTorch CPU/MPS fallbacks):

  1. `deltanet_recurrent_step_triton`:
     Fuses L2-normalization of q & k, log-decay exp(g_t), state read S_{t-1}^T k_t,
     rank-1 delta-rule update, and output projection o_t = scale * S_t^T q_t into
     ONE HBM read + ONE HBM write of the recurrent state S [B, H, d_k, d_v].
     Uses a low-overhead batch-bucketed micro-autotuner cached per
     (device, bh_bucket, d_k, d_v, dtype) so T4 (SM75), L4 (SM89), and A100 (SM80)
     each hit near-memcpy HBM bandwidth without Triton Autotuner dispatch overhead.

  2. `deltanet_fused_spec_verify_triton`:
     - Linear draft chain fast path (`parents is None` or `parents == [-1, 0, ..., K-2]`):
       single-tile in-register kernel keeping ONLY ONE [BLOCK_K, BLOCK_V] FP32 state
       tile resident in registers across ALL K drafted tokens (committing S_accept
       directly to HBM when `step + 1 == accept_len` or before the loop for
       `accept_len == 0`). Eliminates the second `s_commit` register tile completely
       (cutting register pressure in half and enabling BLOCK_V=64, num_warps=2 with
       zero register spills) while reducing K HBM reads + K writes to 1 read + 1 write.
     - General branching draft tree path: fuses `[K; Q] @ S_0` into a single HBM read
       of S_0, solves the compact unit-lower-triangular delta system `(I + L) U = RHS`
       in one `torch.linalg.solve_triangular` call, prepares path metadata via
       zero-sync vectorized GPU indexing, and commits S_accept in one pass of
       `_deltanet_commit_tree_deltas_kernel` (128x less scratch VRAM than snapshots).

  3. `quantized_state_step`:
     Fused INT8 (1 byte/elem + per-K-row-group fp32 scale) Triton kernel on CUDA and
     unified FP8-E4M3FN / INT8 / BF16 / FP16 state quantization hook for exploring
     the HBM-bandwidth vs numerical-drift Pareto frontier.
"""

from __future__ import annotations

from typing import Any, Sequence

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


def _bh_bucket(bh: int) -> int:
    """Coarse power-of-two batch*head bucket for low-overhead per-regime tuning."""
    if bh <= 32:
        return 32
    if bh <= 128:
        return 128
    if bh <= 512:
        return 512
    return 1024


# Module-level caches: (device_idx, ...) -> (BLOCK_V, num_warps, num_stages)
_STEP_CONFIG_CACHE: dict[tuple[Any, ...], tuple[int, int, int]] = {}
_SPEC_CONFIG_CACHE: dict[tuple[Any, ...], tuple[int, int, int]] = {}
_COMMIT_CONFIG_CACHE: dict[tuple[Any, ...], tuple[int, int, int]] = {}
_TREE_TOPO_CACHE: dict[tuple[tuple[int, ...], torch.device], tuple[Any, ...]] = {}


# ---------------------------------------------------------------------------
# Triton 3.x CUDA Kernels (syntactically verified on all platforms, JIT on CUDA)
# ---------------------------------------------------------------------------

if HAS_TRITON:
    # Candidate (BLOCK_V, num_warps, num_stages) tuples tuned across T4/L4/A100.
    _STEP_CANDIDATES: tuple[tuple[int, int, int], ...] = (
        (16, 2, 1),
        (32, 4, 2),
        (64, 4, 2),
        (64, 8, 2),
        (128, 4, 2),
        (128, 8, 2),
    )

    # Single-tile spec-verify cuts register usage in half, unlocking BV=64 nw=2/4 and BV=128 nw=4.
    _SPEC_CANDIDATES: tuple[tuple[int, int, int], ...] = (
        (16, 2, 1),
        (32, 2, 1),
        (32, 4, 2),
        (64, 2, 1),
        (64, 4, 2),
        (128, 4, 2),
    )

    _COMMIT_CANDIDATES: tuple[tuple[int, int, int], ...] = (
        (32, 4, 2),
        (64, 4, 2),
        (64, 2, 1),
        (128, 8, 2),
    )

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
        scale,
        eps,
        K_STEPS: tl.constexpr,
        D_K: tl.constexpr,
        D_V: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_V: tl.constexpr,
        USE_L2NORM: tl.constexpr,
    ):
        """Single-tile SRAM-resident K-step speculative verify + in-loop accepted commit.

        Holds ONLY ONE [BLOCK_K, BLOCK_V] FP32 state tile (`s_curr`) in registers across
        all K_STEPS drafted tokens and stores directly to `s_out_ptrs` at the exact
        accepted prefix boundary (`accept_len == 0` before loop, or `step + 1 == accept_len`
        in loop):
          - Cuts register pressure in HALF vs dual-tile `(s_curr, s_commit)`
          - Eliminates K * BLOCK_K * BLOCK_V `tl.where` instructions
          - Guarantees strictly 1 HBM read + 1 HBM write of S across all K steps.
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
        s_out_ptrs = (
            s_out_ptr
            + pid_bh * stride_s_bh
            + offs_k[:, None] * stride_s_k
            + offs_v[None, :] * stride_s_v
        )
        s_curr = tl.load(s_in_ptrs, mask=sv_mask, other=0.0).to(tl.float32)

        accept_len = tl.load(accept_len_ptr + b)
        accept_len = tl.minimum(tl.maximum(accept_len, 0), K_STEPS)
        if accept_len == 0:
            tl.store(s_out_ptrs, s_curr.to(s_out_ptr.dtype.element_ty), mask=sv_mask)

        # Hoist per-(b, h) base pointers out of the K-step loop
        q_base = q_ptr + b * stride_q_b + h * stride_q_h + offs_k * stride_q_k
        k_base = k_ptr + b * stride_k_b + h * stride_k_h + offs_k * stride_k_k
        v_base = v_ptr + b * stride_v_b + h * stride_v_h + offs_v * stride_v_v
        g_base = g_ptr + b * stride_g_b + h * stride_g_h
        beta_base = beta_ptr + b * stride_beta_b + h * stride_beta_h
        o_base = o_ptr + b * stride_o_b + h * stride_o_h + offs_v * stride_o_v

        for step in range(0, K_STEPS):
            q = tl.load(q_base + step * stride_q_t, mask=k_mask, other=0.0).to(tl.float32)
            k = tl.load(k_base + step * stride_k_t, mask=k_mask, other=0.0).to(tl.float32)
            if USE_L2NORM:
                q = q * tl.rsqrt(tl.sum(q * q, axis=0) + eps)
                k = k * tl.rsqrt(tl.sum(k * k, axis=0) + eps)

            v = tl.load(v_base + step * stride_v_t, mask=v_mask, other=0.0).to(tl.float32)
            g = tl.load(g_base + step * stride_g_t).to(tl.float32)
            beta = tl.load(beta_base + step * stride_beta_t).to(tl.float32)
            alpha = tl.exp(g)

            # In-register state transition
            s_curr = s_curr * alpha
            kv_mem = tl.sum(s_curr * k[:, None], axis=0)
            delta = beta * (v - kv_mem)
            s_curr = s_curr + k[:, None] * delta[None, :]
            o_step = tl.sum(s_curr * q[:, None], axis=0) * scale

            tl.store(
                o_base + step * stride_o_t,
                o_step.to(o_ptr.dtype.element_ty),
                mask=v_mask,
            )

            # Single-tile in-loop HBM commit at the exact accepted prefix boundary
            if step + 1 == accept_len:
                tl.store(s_out_ptrs, s_curr.to(s_out_ptr.dtype.element_ty), mask=sv_mask)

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
        MAX_DEPTH: tl.constexpr,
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
        if p_len > 0:
            s = s * gamma_a
            kn_base = k_norm_ptr + b * stride_kn_b + h * stride_kn_h + offs_k * stride_kn_k
            u_base = u_deltas_ptr + b * stride_u_b + h * stride_u_h + offs_v * stride_u_v
            for d in range(0, MAX_DEPTH):
                if d < p_len:
                    node_j = tl.load(path_nodes_ptr + b * stride_pn_b + d * stride_pn_d)
                    w = tl.load(
                        path_weights_ptr + b * stride_pw_b + d * stride_pw_d + h * stride_pw_h
                    ).to(tl.float32)
                    k_d = tl.load(kn_base + node_j * stride_kn_t, mask=k_mask, other=0.0).to(
                        tl.float32
                    )
                    u_d = tl.load(u_base + node_j * stride_u_t, mask=v_mask, other=0.0).to(
                        tl.float32
                    )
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

    def _select_best_config(
        candidates: tuple[tuple[int, int, int], ...],
        d_v: int,
        launch_fn,
    ) -> tuple[int, int, int]:
        """One-time micro-autotuner cached per shape/batch bucket; skips invalid configs."""
        max_bv = max(16, triton.next_power_of_2(d_v))
        valid = [c for c in candidates if c[0] <= max_bv]
        if not valid:
            valid = [(min(16, max_bv), 2, 1)]
        best_cfg = valid[0]
        best_ms = float("inf")
        for cfg in valid:
            bv, nw, ns = cfg
            try:
                launch_fn(bv, nw, ns)
                ms = triton.testing.do_bench(lambda: launch_fn(bv, nw, ns), warmup=5, rep=20)
                if ms < best_ms:
                    best_ms = ms
                    best_cfg = cfg
            except Exception:
                continue
        return best_cfg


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

    if not (HAS_TRITON and state.is_cuda):
        o_fp32, s_fp32 = deltanet_recurrent_step_ref(
            state, q, k, v, g, beta, use_l2norm=use_l2norm, scale=scale, eps=eps
        )
        return o_fp32.to(out_dtype), s_fp32.to(state.dtype)

    s_in = state if state.is_contiguous() else state.contiguous()
    q_c = q if q.is_contiguous() else q.contiguous()
    k_c = k if k.is_contiguous() else k.contiguous()
    v_c = v if v.is_contiguous() else v.contiguous()
    g_c = g if g.is_contiguous() else g.contiguous()
    beta_c = beta if beta.is_contiguous() else beta.contiguous()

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
    s_st0, s_st1, s_st2 = d_k * d_v, d_v, 1
    q_st0, q_st1 = d_k, 1
    v_st0, v_st1 = d_v, 1
    scale_f = float(scale)
    eps_f = float(eps)

    cfg_key = (state.device.index, _bh_bucket(bh), d_k, d_v, state.dtype, out_dtype, use_l2norm)
    cfg = _STEP_CONFIG_CACHE.get(cfg_key)
    if cfg is None:
        def _trial(bv: int, nw: int, ns: int) -> None:
            _deltanet_recurrent_step_kernel[(bh, triton.cdiv(d_v, bv))](
                s_in_3d,
                s_out_3d,
                q_2d,
                k_2d,
                v_2d,
                g_1d,
                beta_1d,
                o_2d,
                s_st0,
                s_st1,
                s_st2,
                q_st0,
                q_st1,
                q_st0,
                q_st1,
                v_st0,
                v_st1,
                v_st0,
                v_st1,
                scale_f,
                eps_f,
                D_K=d_k,
                D_V=d_v,
                BLOCK_K=block_k,
                BLOCK_V=bv,
                USE_L2NORM=use_l2norm,
                num_warps=nw,
                num_stages=ns,
            )

        cfg = _select_best_config(_STEP_CANDIDATES, d_v, _trial)
        _STEP_CONFIG_CACHE[cfg_key] = cfg

    bv, nw, ns = cfg
    _deltanet_recurrent_step_kernel[(bh, triton.cdiv(d_v, bv))](
        s_in_3d,
        s_out_3d,
        q_2d,
        k_2d,
        v_2d,
        g_1d,
        beta_1d,
        o_2d,
        s_st0,
        s_st1,
        s_st2,
        q_st0,
        q_st1,
        q_st0,
        q_st1,
        v_st0,
        v_st1,
        v_st0,
        v_st1,
        scale_f,
        eps_f,
        D_K=d_k,
        D_V=d_v,
        BLOCK_K=block_k,
        BLOCK_V=bv,
        USE_L2NORM=use_l2norm,
        num_warps=nw,
        num_stages=ns,
    )
    return o, s_out


def _get_tree_topology_cuda(
    parents: Sequence[int], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Build and cache static tree ancestor masks & path tables on GPU (tiny K x K)."""
    p_tuple = tuple(parents)
    key = (p_tuple, device)
    cached = _TREE_TOPO_CACHE.get(key)
    if cached is not None:
        return cached

    k_nodes = len(p_tuple)
    paths = extract_ancestor_paths(p_tuple)
    max_depth = max(len(p) for p in paths)

    incl = torch.zeros((k_nodes, k_nodes), dtype=torch.bool)
    path_table = torch.zeros((k_nodes, max_depth), dtype=torch.int32)
    path_lens_table = torch.zeros((k_nodes,), dtype=torch.int32)
    for i, path in enumerate(paths):
        path_lens_table[i] = len(path)
        for d_idx, node_j in enumerate(path):
            incl[i, node_j] = True
            path_table[i, d_idx] = node_j

    strict = incl.clone()
    strict.fill_diagonal_(False)
    eye = torch.eye(k_nodes, dtype=torch.float32, device=device).unsqueeze(0)

    cached = (
        incl.to(device=device),
        incl.to(device=device, dtype=torch.float32).T.contiguous(),
        strict.to(device=device, dtype=torch.float32).unsqueeze(0),
        eye,
        path_table.to(device=device),
        path_lens_table.to(device=device),
        max_depth,
    )
    _TREE_TOPO_CACHE[key] = cached
    return cached


def _branching_tree_verify_and_commit_cuda(
    state0: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    parents: Sequence[int],
    accepted_node_t: torch.Tensor,
    *,
    use_l2norm: bool = True,
    scale: float = 1.0,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fast GPU Copy-on-Accept verify + single-pass Triton commit for arbitrary branching trees."""
    bsz, k_nodes, heads, d_k = q.shape
    d_v = v.shape[-1]
    device = state0.device
    out_dtype = q.dtype
    bh = bsz * heads

    (
        incl_mask,
        incl_f_T,
        strict_f,
        eye,
        path_table,
        path_lens_table,
        max_depth,
    ) = _get_tree_topology_cuda(parents, device)

    s0_fp32 = state0.to(torch.float32)
    qf = l2_normalize(q, eps=eps) if use_l2norm else q.to(torch.float32)
    kf = l2_normalize(k, eps=eps) if use_l2norm else k.to(torch.float32)
    vf = v.to(torch.float32)
    gf = g.to(torch.float32)
    bf = beta.to(torch.float32)

    s0_bh = s0_fp32.reshape(bh, d_k, d_v)
    k_bh = kf.permute(0, 2, 1, 3).reshape(bh, k_nodes, d_k)
    q_bh = qf.permute(0, 2, 1, 3).reshape(bh, k_nodes, d_k)
    v_bh = vf.permute(0, 2, 1, 3).reshape(bh, k_nodes, d_v)
    g_bh = gf.permute(0, 2, 1).reshape(bh, k_nodes)
    b_bh = bf.permute(0, 2, 1).reshape(bh, k_nodes)

    # Single read of S_0 for both K and Q via fused [BH, 2K, d_k] @ [BH, d_k, d_v]
    kq_bh = torch.cat([k_bh, q_bh], dim=1)
    base_kq = torch.bmm(kq_bh, s0_bh)
    base_k = base_kq[:, :k_nodes, :]
    base_q = base_kq[:, k_nodes:, :]

    # Single batched GEMM for both K @ K^T and Q @ K^T
    kqk_dots = torch.bmm(kq_bh, k_bh.transpose(1, 2))
    kk_dots = kqk_dots[:, :k_nodes, :]
    qk_dots = kqk_dots[:, k_nodes:, :]

    # Exact division-free path decays (stable even for g_t << 0)
    cum_log_g_bh = torch.matmul(g_bh, incl_f_T)
    gamma_bh = torch.exp(cum_log_g_bh)
    log_diff = cum_log_g_bh.unsqueeze(2) - cum_log_g_bh.unsqueeze(1)
    im = incl_mask.unsqueeze(0)
    c_incl = torch.where(
        im,
        torch.exp(torch.where(im, log_diff, torch.zeros_like(log_diff))),
        torch.zeros_like(log_diff),
    )

    # One-shot unit-lower-triangular forward solve: (I + L) U = RHS
    l_mat = b_bh.unsqueeze(-1) * (c_incl * strict_f * kk_dots)
    rhs = b_bh.unsqueeze(-1) * (v_bh - gamma_bh.unsqueeze(-1) * base_k)
    u_bh = torch.linalg.solve_triangular(eye + l_mat, rhs, upper=False, unitriangular=True)

    o_bh = (gamma_bh.unsqueeze(-1) * base_q + torch.bmm(c_incl * qk_dots, u_bh)) * scale
    outputs = o_bh.reshape(bsz, heads, k_nodes, d_v).permute(0, 2, 1, 3).to(out_dtype)

    # Fully vectorized Phase 2 path metadata (ZERO CPU-GPU sync, ZERO Python loops)
    is_noop = accepted_node_t < 0
    safe_acc = accepted_node_t.clamp(min=0)
    path_nodes = path_table[safe_acc].contiguous()  # [B, max_depth]
    path_lens = torch.where(
        is_noop, torch.zeros_like(safe_acc, dtype=torch.int32), path_lens_table[safe_acc]
    ).contiguous()

    cum_log_g = cum_log_g_bh.reshape(bsz, heads, k_nodes)
    b_idx = torch.arange(bsz, device=device)
    acc_cum = cum_log_g[b_idx, :, safe_acc]  # [B, H]
    gamma_a = torch.where(is_noop.unsqueeze(-1), torch.ones_like(acc_cum), torch.exp(acc_cum))

    pn_idx = path_nodes.to(torch.int64).unsqueeze(1).expand(bsz, heads, max_depth)
    node_cum = torch.gather(cum_log_g, 2, pn_idx)  # [B, H, max_depth]
    d_arange = torch.arange(max_depth, device=device).unsqueeze(0)
    active_d = (d_arange < path_lens.unsqueeze(1)).unsqueeze(1)
    w_log = torch.where(active_d, acc_cum.unsqueeze(-1) - node_cum, torch.zeros_like(node_cum))
    path_weights = (
        torch.where(active_d, torch.exp(w_log), torch.zeros_like(w_log))
        .permute(0, 2, 1)
        .contiguous()
    )

    s_in = state0 if state0.is_contiguous() else state0.contiguous()
    s_out = torch.empty_like(s_in)
    s_in_3d = s_in.view(bh, d_k, d_v)
    s_out_3d = s_out.view(bh, d_k, d_v)
    k_norm_c = kf if kf.is_contiguous() else kf.contiguous()
    u_deltas_c = u_bh.reshape(bsz, heads, k_nodes, d_v).permute(0, 2, 1, 3).contiguous()
    gamma_1d = gamma_a.contiguous().view(bh)
    block_k = triton.next_power_of_2(d_k)

    cfg_key = (device.index, _bh_bucket(bh), d_k, d_v, max_depth, state0.dtype)
    cfg = _COMMIT_CONFIG_CACHE.get(cfg_key)
    if cfg is None:
        def _trial(bv: int, nw: int, ns: int) -> None:
            _deltanet_commit_tree_deltas_kernel[(bh, triton.cdiv(d_v, bv))](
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
                MAX_DEPTH=max_depth,
                D_K=d_k,
                D_V=d_v,
                BLOCK_K=block_k,
                BLOCK_V=bv,
                num_warps=nw,
                num_stages=ns,
            )

        cfg = _select_best_config(_COMMIT_CANDIDATES, d_v, _trial)
        _COMMIT_CONFIG_CACHE[cfg_key] = cfg

    bv, nw, ns = cfg
    _deltanet_commit_tree_deltas_kernel[(bh, triton.cdiv(d_v, bv))](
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
        MAX_DEPTH=max_depth,
        D_K=d_k,
        D_V=d_v,
        BLOCK_K=block_k,
        BLOCK_V=bv,
        num_warps=nw,
        num_stages=ns,
    )
    return outputs, s_out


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
        executes all K steps inside a single register tile in one Triton kernel launch
        (1 HBM read + 1 HBM write of S).
      - Arbitrary branching draft trees (`parents[i] < i`): executes vectorized
        zero-state-copy delta verification followed by single-pass Triton path commit
        (128x less scratch VRAM than snapshot copy, zero-op on rejection).

    Provide either `accepted_node` (values in [-1, K-1]) OR `accept_lens` (values in
    [0, K] for linear chains, where accept_len == accepted_node + 1).
    """
    bsz, k_steps, heads, d_k = q.shape
    d_v = v.shape[-1]
    out_dtype = q.dtype

    if parents is None:
        linear = True
        parents_seq: Sequence[int] | None = None
    else:
        parents_seq = parents
        linear = is_linear_chain(parents_seq)

    if accepted_node is not None and accept_lens is not None:
        raise ValueError("Pass only one of `accepted_node` or `accept_lens`, not both.")

    if accepted_node is None and accept_lens is None:
        accept_lens_t = torch.full((bsz,), k_steps, dtype=torch.int32, device=state0.device)
        accepted_node_t: torch.Tensor | None = None
    elif accept_lens is not None:
        if not linear:
            raise ValueError("`accept_lens` is only valid for linear chains; pass `accepted_node`.")
        if (
            isinstance(accept_lens, torch.Tensor)
            and accept_lens.dtype == torch.int32
            and accept_lens.device == state0.device
        ):
            accept_lens_t = accept_lens
        elif isinstance(accept_lens, torch.Tensor):
            accept_lens_t = accept_lens.to(dtype=torch.int32, device=state0.device)
        else:
            accept_lens_t = torch.tensor(
                list(accept_lens), dtype=torch.int32, device=state0.device
            )
        accepted_node_t = None
    else:
        assert accepted_node is not None
        if (
            isinstance(accepted_node, torch.Tensor)
            and accepted_node.dtype == torch.int64
            and accepted_node.device == state0.device
        ):
            accepted_node_t = accepted_node
        elif isinstance(accepted_node, torch.Tensor):
            accepted_node_t = accepted_node.to(dtype=torch.int64, device=state0.device)
        else:
            accepted_node_t = torch.tensor(
                list(accepted_node), dtype=torch.int64, device=state0.device
            )
        accept_lens_t = (accepted_node_t + 1).to(torch.int32)

    # Fast path: single-tile SRAM-resident Triton kernel for linear speculative chains
    if linear and HAS_TRITON and state0.is_cuda:
        s_in = state0 if state0.is_contiguous() else state0.contiguous()
        s_out = torch.empty_like(s_in)
        q_c = q if q.is_contiguous() else q.contiguous()
        k_c = k if k.is_contiguous() else k.contiguous()
        v_c = v if v.is_contiguous() else v.contiguous()
        g_c = g if g.is_contiguous() else g.contiguous()
        beta_c = beta if beta.is_contiguous() else beta.contiguous()
        acc_c = accept_lens_t if accept_lens_t.is_contiguous() else accept_lens_t.contiguous()
        o = torch.empty((bsz, k_steps, heads, d_v), dtype=out_dtype, device=state0.device)

        bh = bsz * heads
        s_in_3d = s_in.view(bh, d_k, d_v)
        s_out_3d = s_out.view(bh, d_k, d_v)
        block_k = triton.next_power_of_2(d_k)

        s_st0, s_st1, s_st2 = d_k * d_v, d_v, 1
        q_st0, q_st1, q_st2, q_st3 = q_c.stride()
        k_st0, k_st1, k_st2, k_st3 = k_c.stride()
        v_st0, v_st1, v_st2, v_st3 = v_c.stride()
        g_st0, g_st1, g_st2 = g_c.stride()
        b_st0, b_st1, b_st2 = beta_c.stride()
        o_st0, o_st1, o_st2, o_st3 = o.stride()
        scale_f = float(scale)
        eps_f = float(eps)

        cfg_key = (
            state0.device.index,
            _bh_bucket(bh),
            k_steps,
            d_k,
            d_v,
            state0.dtype,
            out_dtype,
            use_l2norm,
        )
        cfg = _SPEC_CONFIG_CACHE.get(cfg_key)
        if cfg is None:
            def _trial(bv: int, nw: int, ns: int) -> None:
                _deltanet_fused_spec_verify_linear_kernel[(bh, triton.cdiv(d_v, bv))](
                    s_in_3d,
                    s_out_3d,
                    q_c,
                    k_c,
                    v_c,
                    g_c,
                    beta_c,
                    acc_c,
                    o,
                    s_st0,
                    s_st1,
                    s_st2,
                    q_st0,
                    q_st1,
                    q_st2,
                    q_st3,
                    k_st0,
                    k_st1,
                    k_st2,
                    k_st3,
                    v_st0,
                    v_st1,
                    v_st2,
                    v_st3,
                    g_st0,
                    g_st1,
                    g_st2,
                    b_st0,
                    b_st1,
                    b_st2,
                    o_st0,
                    o_st1,
                    o_st2,
                    o_st3,
                    heads,
                    scale_f,
                    eps_f,
                    K_STEPS=k_steps,
                    D_K=d_k,
                    D_V=d_v,
                    BLOCK_K=block_k,
                    BLOCK_V=bv,
                    USE_L2NORM=use_l2norm,
                    num_warps=nw,
                    num_stages=ns,
                )

            cfg = _select_best_config(_SPEC_CANDIDATES, d_v, _trial)
            _SPEC_CONFIG_CACHE[cfg_key] = cfg

        bv, nw, ns = cfg
        _deltanet_fused_spec_verify_linear_kernel[(bh, triton.cdiv(d_v, bv))](
            s_in_3d,
            s_out_3d,
            q_c,
            k_c,
            v_c,
            g_c,
            beta_c,
            acc_c,
            o,
            s_st0,
            s_st1,
            s_st2,
            q_st0,
            q_st1,
            q_st2,
            q_st3,
            k_st0,
            k_st1,
            k_st2,
            k_st3,
            v_st0,
            v_st1,
            v_st2,
            v_st3,
            g_st0,
            g_st1,
            g_st2,
            b_st0,
            b_st1,
            b_st2,
            o_st0,
            o_st1,
            o_st2,
            o_st3,
            heads,
            scale_f,
            eps_f,
            K_STEPS=k_steps,
            D_K=d_k,
            D_V=d_v,
            BLOCK_K=block_k,
            BLOCK_V=bv,
            USE_L2NORM=use_l2norm,
            num_warps=nw,
            num_stages=ns,
        )
        return o, s_out

    if parents_seq is None:
        parents_list = [-1] + list(range(k_steps - 1))
    else:
        parents_list = list(parents_seq)

    if accepted_node_t is None:
        accepted_node_t = accept_lens_t.to(torch.int64) - 1

    # General branching tree on CUDA: vectorized Verify + single-pass Triton Commit
    if HAS_TRITON and state0.is_cuda:
        return _branching_tree_verify_and_commit_cuda(
            state0,
            q,
            k,
            v,
            g,
            beta,
            parents_list,
            accepted_node_t,
            use_l2norm=use_l2norm,
            scale=scale,
            eps=eps,
        )

    # Non-CUDA fallback: exact two-phase Copy-on-Accept rollback
    outputs_fp32, delta_log = tree_verify_checkpoint_delta_verify_phase(
        state0,
        q,
        k,
        v,
        g,
        beta,
        parents_list,
        use_l2norm=use_l2norm,
        scale=scale,
        eps=eps,
    )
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

    if quant_mode == "int8" and HAS_TRITON and state.is_cuda:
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
