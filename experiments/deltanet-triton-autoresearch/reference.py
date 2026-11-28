"""Exact FP32 numerical oracle for Gated DeltaNet decode and speculative tree rollback.

Implements the exact Qwen3.5 / Flash Linear Attention (FLA) Gated DeltaNet recurrent
update and three mathematically equivalent speculative multi-token tree-verification
strategies with recurrent-state rollback:

  1. Standard single-step Gated DeltaNet recurrence:
       k_t <- L2Norm(k_t),  q_t <- L2Norm(q_t)
       S_t  = exp(g_t) * S_{t-1} + k_t (x) [beta_t * (v_t - exp(g_t) * S_{t-1}^T k_t)]^T
       o_t  = scale * S_t^T q_t

     where S_t has layout [B, H, d_k, d_v] (contiguous along d_v for coalesced HBM access).

  2. Speculative tree-verification + state rollback across an arbitrary draft tree of K
     nodes (parent pointers `parents[i] in {-1, 0, ..., i-1}`, `-1` = committed checkpoint S_0)
     and per-batch acceptance selection `accepted_node[b] in {-1, 0, ..., K-1}`:
       (a) `tree_verify_naive_recompute`          — full prefix replay from S_0 per node
       (b) `tree_verify_snapshot_copy`            — full [B, K, H, d_k, d_v] snapshot table
       (c) `tree_verify_checkpoint_delta_rollback` — copy-on-accept affine rank-1 delta log
           (never copies S_0 during verify; O(K * d_v) scratch instead of O(K * d_k * d_v);
            zero-op rollback when accepted_node == -1; 100% division-free & stable even
            for extreme decay g_t << 0).

  3. State quantization oracle (`fp8_e4m3fn`, `int8`, `bf16`, `fp16`) for measuring
     HBM bandwidth savings vs numerical drift Pareto frontiers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch


def l2_normalize(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """FP32 L2 normalization matching FLA/Triton `x * rsqrt(sum(x^2) + eps)`."""
    xf = x.to(torch.float32)
    inv_norm = torch.rsqrt((xf * xf).sum(dim=-1, keepdim=True) + eps)
    return xf * inv_norm


def deltanet_recurrent_step_ref(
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
    """Exact FP32 single-step Gated DeltaNet recurrent decode oracle.

    Args:
        state: [B, H, d_k, d_v] recurrent state S_{t-1}.
        q:     [B, H, d_k] query vector q_t.
        k:     [B, H, d_k] key vector k_t.
        v:     [B, H, d_v] value vector v_t.
        g:     [B, H] log-decay gate g_t (typically <= 0, alpha_t = exp(g_t)).
        beta:  [B, H] delta-rule write gate beta_t in (0, 1).
        use_l2norm: Apply L2 normalization to q and k before recurrence.
        scale: Output scaling factor (1.0 by default; set d_k**-0.5 for scaled attention).
        eps:   Epsilon inside rsqrt for L2 normalization.

    Returns:
        o:     [B, H, d_v] FP32 output o_t = scale * S_t^T q_t.
        s_new: [B, H, d_k, d_v] FP32 updated state S_t.
    """
    s = state.to(torch.float32)
    qf = l2_normalize(q, eps=eps) if use_l2norm else q.to(torch.float32)
    kf = l2_normalize(k, eps=eps) if use_l2norm else k.to(torch.float32)
    vf = v.to(torch.float32)
    alpha = torch.exp(g.to(torch.float32))
    bf = beta.to(torch.float32)

    s_decayed = s * alpha[:, :, None, None]
    kv_mem = (s_decayed * kf.unsqueeze(-1)).sum(dim=-2)  # [B, H, d_v]
    delta = bf.unsqueeze(-1) * (vf - kv_mem)  # [B, H, d_v]
    s_new = s_decayed + kf.unsqueeze(-1) * delta.unsqueeze(-2)  # [B, H, d_k, d_v]
    o = (s_new * qf.unsqueeze(-1)).sum(dim=-2) * scale  # [B, H, d_v]
    return o, s_new


def deltanet_recurrent_sequence_ref(
    state0: torch.Tensor,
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
    """Exact FP32 sequential rollout over a linear sequence of K tokens.

    Args:
        state0: [B, H, d_k, d_v]
        q, k:   [B, K, H, d_k]
        v:      [B, K, H, d_v]
        g, beta:[B, K, H]

    Returns:
        outputs:     [B, K, H, d_v] FP32 outputs.
        final_state: [B, H, d_k, d_v] FP32 state after K steps.
    """
    k_steps = q.shape[1]
    s = state0.to(torch.float32)
    outs = []
    for t in range(k_steps):
        o_t, s = deltanet_recurrent_step_ref(
            s,
            q[:, t],
            k[:, t],
            v[:, t],
            g[:, t],
            beta[:, t],
            use_l2norm=use_l2norm,
            scale=scale,
            eps=eps,
        )
        outs.append(o_t)
    return torch.stack(outs, dim=1), s


# ---------------------------------------------------------------------------
# Speculative Draft Tree Utilities
# ---------------------------------------------------------------------------


def build_linear_tree_parents(k: int) -> list[int]:
    """Parent array for a linear K-token speculative draft chain: [-1, 0, 1, ..., K-2]."""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    return [-1] + list(range(k - 1))


def build_branching_tree_parents(k: int, branching_factor: int = 2) -> list[int]:
    """Deterministic topologically ordered branching speculative draft tree.

    Node 0 is the root draft token (parent -1 -> committed S_0). Subsequent nodes
    attach breadth-first so every `parents[i] < i`.
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if branching_factor < 1:
        raise ValueError(f"branching_factor must be >= 1, got {branching_factor}")
    parents = [-1]
    for i in range(1, k):
        parents.append((i - 1) // branching_factor)
    return parents


def is_linear_chain(parents: Sequence[int]) -> bool:
    """Return True iff `parents == [-1, 0, 1, ..., K-2]`."""
    return all(parents[i] == i - 1 for i in range(len(parents)))


def extract_ancestor_paths(parents: Sequence[int]) -> list[list[int]]:
    """Validate topological parent pointers and return root-to-node index paths.

    Each `parents[i]` must satisfy `-1 <= parents[i] < i`, where `-1` denotes
    the committed root checkpoint S_0.
    """
    k_nodes = len(parents)
    paths: list[list[int]] = []
    for i, p in enumerate(parents):
        if p < -1 or p >= i:
            raise ValueError(
                f"Invalid parent pointer parents[{i}]={p}; must satisfy -1 <= p < {i}."
            )
        if p == -1:
            paths.append([i])
        else:
            paths.append(paths[p] + [i])
    return paths


def _normalize_accepted_node(
    accepted_node: torch.Tensor | Sequence[int],
    batch_size: int,
    k_nodes: int,
    device: torch.device,
) -> torch.Tensor:
    if not isinstance(accepted_node, torch.Tensor):
        acc = torch.tensor(list(accepted_node), dtype=torch.int64, device=device)
    else:
        acc = accepted_node.to(dtype=torch.int64, device=device)
    if acc.shape != (batch_size,):
        raise ValueError(
            f"accepted_node must have shape ({batch_size},), got {tuple(acc.shape)}"
        )
    if int(acc.min().item()) < -1 or int(acc.max().item()) >= k_nodes:
        raise ValueError(
            f"accepted_node entries must lie in [-1, {k_nodes - 1}], got "
            f"[{int(acc.min().item())}, {int(acc.max().item())}]"
        )
    return acc


# ---------------------------------------------------------------------------
# Strategy (a): Naive Full Recompute from Prefix
# ---------------------------------------------------------------------------


def tree_verify_naive_recompute(
    state0: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    parents: Sequence[int],
    accepted_node: torch.Tensor | Sequence[int],
    *,
    use_l2norm: bool = True,
    scale: float = 1.0,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Oracle (a): Verify every tree node by replaying its full root-to-node path from S_0.

    Zero extra state memory, O(sum_i depth(i)) state updates (O(K^2) on a linear chain).
    Serves as the cleanest independent mathematical ground truth.
    """
    bsz, k_nodes, heads, d_k = q.shape
    d_v = v.shape[-1]
    paths = extract_ancestor_paths(parents)
    acc = _normalize_accepted_node(accepted_node, bsz, k_nodes, state0.device)

    s0 = state0.to(torch.float32)
    outputs = torch.empty((bsz, k_nodes, heads, d_v), dtype=torch.float32, device=s0.device)

    for node_idx, path in enumerate(paths):
        s_cur = s0
        o_cur = None
        for step in path:
            o_cur, s_cur = deltanet_recurrent_step_ref(
                s_cur,
                q[:, step],
                k[:, step],
                v[:, step],
                g[:, step],
                beta[:, step],
                use_l2norm=use_l2norm,
                scale=scale,
                eps=eps,
            )
        assert o_cur is not None
        outputs[:, node_idx] = o_cur

    state_accept = s0.clone()
    for b in range(bsz):
        a = int(acc[b].item())
        if a == -1:
            continue
        s_b = s0[b : b + 1]
        for step in paths[a]:
            _, s_b = deltanet_recurrent_step_ref(
                s_b,
                q[b : b + 1, step],
                k[b : b + 1, step],
                v[b : b + 1, step],
                g[b : b + 1, step],
                beta[b : b + 1, step],
                use_l2norm=use_l2norm,
                scale=scale,
                eps=eps,
            )
        state_accept[b] = s_b[0]

    return outputs, state_accept


# ---------------------------------------------------------------------------
# Strategy (b): Full Snapshot-Per-Node Copy
# ---------------------------------------------------------------------------


def tree_verify_snapshot_copy(
    state0: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    parents: Sequence[int],
    accepted_node: torch.Tensor | Sequence[int],
    *,
    use_l2norm: bool = True,
    scale: float = 1.0,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Strategy (b): Materialize a full [B, K, H, d_k, d_v] state snapshot per tree node.

    Requires Kx scratch VRAM and (2K + 2) full HBM state transfers (read parent + write
    snapshot for every node, plus read accepted snapshot + write committed state).
    """
    bsz, k_nodes, heads, d_k = q.shape
    d_v = v.shape[-1]
    _ = extract_ancestor_paths(parents)
    acc = _normalize_accepted_node(accepted_node, bsz, k_nodes, state0.device)

    s0 = state0.to(torch.float32)
    snapshots = torch.empty(
        (bsz, k_nodes, heads, d_k, d_v), dtype=torch.float32, device=s0.device
    )
    outputs = torch.empty((bsz, k_nodes, heads, d_v), dtype=torch.float32, device=s0.device)

    for i, p in enumerate(parents):
        s_parent = s0 if p == -1 else snapshots[:, p]
        o_i, s_i = deltanet_recurrent_step_ref(
            s_parent,
            q[:, i],
            k[:, i],
            v[:, i],
            g[:, i],
            beta[:, i],
            use_l2norm=use_l2norm,
            scale=scale,
            eps=eps,
        )
        outputs[:, i] = o_i
        snapshots[:, i] = s_i

    state_accept = s0.clone()
    for b in range(bsz):
        a = int(acc[b].item())
        if a >= 0:
            state_accept[b] = snapshots[b, a]

    return outputs, state_accept


# ---------------------------------------------------------------------------
# Strategy (c): Copy-on-Accept / Compact Rank-1 Checkpoint-Delta Rollback
# ---------------------------------------------------------------------------


@dataclass
class CompactDeltaLog:
    """Compact O(B * K * H * d_v) rank-1 delta log (d_k x smaller than full snapshots)."""

    k_norm: torch.Tensor  # [B, K, H, d_k] FP32
    u_deltas: torch.Tensor  # [B, K, H, d_v] FP32, u_i = beta_i * (v_i - exp(g_i) S_{p(i)}^T k_i)
    log_g: torch.Tensor  # [B, K, H] FP32
    cum_log_g: torch.Tensor  # [B, K, H] FP32, sum of g along root-to-node path
    parents: tuple[int, ...]


def tree_verify_checkpoint_delta_verify_phase(
    state0: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    parents: Sequence[int],
    *,
    use_l2norm: bool = True,
    scale: float = 1.0,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, CompactDeltaLog]:
    """Phase 1 of Copy-on-Accept rollback: verify all K tree nodes without copying S_0.

    Exploits the exact tree-structured WY / affine closed form of Gated DeltaNet:
        S_i = gamma_i * S_0 + sum_{j in path(i)} c_{i,j} * k_j (x) u_j^T
    where gamma_i = exp(sum_{r in path(i)} g_r) and
          c_{i,j} = exp(sum_{r in path(i), r after j} g_r).

    S_0 is read ONCE to project all K keys & queries via batched GEMM (S_0^T K, S_0^T Q),
    leaving S_0 untouched in HBM. All tree recurrences operate solely on d_v-dimensional
    vectors (d_k x = 128x less scratch memory than snapshot copy), and all K outputs are
    materialized simultaneously via a single batched matrix multiply O = scale*(gamma*S_0^T Q + M @ U).
    """
    bsz, k_nodes, heads, d_k = q.shape
    d_v = v.shape[-1]
    device = state0.device
    paths = extract_ancestor_paths(parents)

    s0 = state0.to(torch.float32)
    qf = l2_normalize(q, eps=eps) if use_l2norm else q.to(torch.float32)
    kf = l2_normalize(k, eps=eps) if use_l2norm else k.to(torch.float32)
    vf = v.to(torch.float32)
    gf = g.to(torch.float32)
    bf = beta.to(torch.float32)

    bh = bsz * heads
    s0_bh = s0.reshape(bh, d_k, d_v)
    k_bh = kf.permute(0, 2, 1, 3).reshape(bh, k_nodes, d_k)  # [BH, K, d_k]
    q_bh = qf.permute(0, 2, 1, 3).reshape(bh, k_nodes, d_k)  # [BH, K, d_k]
    v_bh = vf.permute(0, 2, 1, 3).reshape(bh, k_nodes, d_v)  # [BH, K, d_v]
    g_bh = gf.permute(0, 2, 1).reshape(bh, k_nodes)  # [BH, K]
    b_bh = bf.permute(0, 2, 1).reshape(bh, k_nodes)  # [BH, K]

    # Single read of S_0 to project all K keys & queries: [BH, K, d_v]
    base_k = torch.bmm(k_bh, s0_bh)
    base_q = torch.bmm(q_bh, s0_bh)

    # Pairwise key-key and query-key inner products: [BH, K, K]
    kk_dots = torch.bmm(k_bh, k_bh.transpose(1, 2))
    qk_dots = torch.bmm(q_bh, k_bh.transpose(1, 2))

    # Build static tree path indicator matrices on CPU once (tiny K x K)
    incl_mask_cpu = torch.zeros((k_nodes, k_nodes), dtype=torch.bool)
    for i, path in enumerate(paths):
        for j in path:
            incl_mask_cpu[i, j] = True
    incl_mask = incl_mask_cpu.to(device=device)  # [K, K]: j in path(i)
    strict_mask = incl_mask.clone()
    strict_mask.fill_diagonal_(False)  # [K, K]: j strictly before i on path(i)

    # Cumulative log-decay along every root-to-node path: cum_log_g = incl_mask @ g_bh
    cum_log_g_bh = torch.matmul(g_bh, incl_mask.to(torch.float32).T)  # [BH, K]
    gamma_bh = torch.exp(cum_log_g_bh)  # [BH, K]

    # Exact decay matrix C[i, j] = exp(cum_log_g[i] - cum_log_g[j]) for j in path(i), else 0
    # Clamp masked-out differences to 0 before exp so non-ancestor pairs never overflow.
    log_diff = cum_log_g_bh.unsqueeze(2) - cum_log_g_bh.unsqueeze(1)  # [BH, K, K]
    c_incl = torch.where(
        incl_mask.unsqueeze(0),
        torch.exp(torch.where(incl_mask.unsqueeze(0), log_diff, torch.zeros_like(log_diff))),
        torch.zeros_like(log_diff),
    )
    c_strict = c_incl * strict_mask.to(torch.float32).unsqueeze(0)

    # Vectorized unit-lower-triangular forward substitution for compact rank-1 deltas U [BH, K, d_v]:
    #   u_i = beta_i * (v_i - gamma_i * base_k_i) - sum_{j < i} (beta_i * c_strict[i, j] * k_i^T k_j) * u_j
    # Uses fixed-shape [BH, 1, K] @ [BH, K, d_v] (with zero-initialized u_bh and strictly lower l_mat)
    # to avoid per-step dynamic-shape graph recompilation while remaining exact even on collinear keys.
    l_mat = b_bh.unsqueeze(-1) * (c_strict * kk_dots)  # [BH, K, K], strictly lower triangular
    rhs = b_bh.unsqueeze(-1) * (v_bh - gamma_bh.unsqueeze(-1) * base_k)  # [BH, K, d_v]

    u_bh = torch.zeros((bh, k_nodes, d_v), dtype=torch.float32, device=device)
    u_bh[:, 0, :] = rhs[:, 0, :]
    for i in range(1, k_nodes):
        corr = torch.bmm(l_mat[:, i : i + 1, :], u_bh).squeeze(1)  # [BH, d_v]
        u_bh[:, i, :] = rhs[:, i, :] - corr

    # Single batched GEMM for ALL K tree outputs simultaneously:
    #   O = scale * (gamma * base_q + (c_incl * qk_dots) @ U)
    m_out = c_incl * qk_dots  # [BH, K, K]
    o_bh = (gamma_bh.unsqueeze(-1) * base_q + torch.bmm(m_out, u_bh)) * scale

    outputs = o_bh.reshape(bsz, heads, k_nodes, d_v).permute(0, 2, 1, 3).contiguous()
    u_deltas = u_bh.reshape(bsz, heads, k_nodes, d_v).permute(0, 2, 1, 3).contiguous()
    cum_log_g = cum_log_g_bh.reshape(bsz, heads, k_nodes).permute(0, 2, 1).contiguous()

    delta_log = CompactDeltaLog(
        k_norm=kf,
        u_deltas=u_deltas,
        log_g=gf,
        cum_log_g=cum_log_g,
        parents=tuple(parents),
    )
    return outputs, delta_log


def tree_verify_checkpoint_delta_commit_phase(
    state0: torch.Tensor,
    delta_log: CompactDeltaLog,
    accepted_node: torch.Tensor | Sequence[int],
) -> torch.Tensor:
    """Phase 2 of Copy-on-Accept rollback: commit ONLY the accepted path onto S_0.

    - If accepted_node[b] == -1 (0 tokens accepted): bit-exact preservation of S_0[b].
    - Otherwise: single batched GEMM pass across the entire batch:
        S_accept[b] = gamma_a * S_0[b] + sum_{j in path(a)} c_{a,j} * k_j (x) u_j^T
      using strictly non-positive log-decays (zero division, unconditionally stable).
    """
    bsz, heads, d_k, d_v = state0.shape
    k_nodes = len(delta_log.parents)
    device = state0.device
    paths = extract_ancestor_paths(delta_log.parents)
    acc = _normalize_accepted_node(accepted_node, bsz, k_nodes, device)

    s0 = state0.to(torch.float32)

    # Build [B, K] boolean mask of nodes lying on each batch item's accepted path
    acc_cpu = acc.tolist()
    path_mask_cpu = torch.zeros((bsz, k_nodes), dtype=torch.bool)
    safe_acc_cpu = [0] * bsz
    for b, a in enumerate(acc_cpu):
        if a >= 0:
            safe_acc_cpu[b] = a
            for j in paths[a]:
                path_mask_cpu[b, j] = True

    path_mask = path_mask_cpu.to(device=device)  # [B, K]
    safe_acc = torch.tensor(safe_acc_cpu, dtype=torch.int64, device=device)  # [B]
    is_noop = acc == -1  # [B]

    # Gather cum_log_g[b, safe_acc[b], :] -> [B, H]
    b_idx = torch.arange(bsz, device=device)
    acc_cum_g = delta_log.cum_log_g[b_idx, safe_acc]  # [B, H]
    gamma_a = torch.where(is_noop.unsqueeze(-1), torch.ones_like(acc_cum_g), torch.exp(acc_cum_g))

    # Weights W[b, j, h] = exp(cum_log_g[b, a, h] - cum_log_g[b, j, h]) if j in path(a) else 0
    log_diff = acc_cum_g.unsqueeze(1) - delta_log.cum_log_g  # [B, K, H]
    pm = path_mask.unsqueeze(-1)  # [B, K, 1]
    weights = torch.where(
        pm,
        torch.exp(torch.where(pm, log_diff, torch.zeros_like(log_diff))),
        torch.zeros_like(log_diff),
    )  # [B, K, H]

    # Single batched GEMM for all B items and H heads: (B*H, d_k, K) @ (B*H, K, d_v)
    bh = bsz * heads
    wk = (
        (delta_log.k_norm * weights.unsqueeze(-1))
        .permute(0, 2, 3, 1)
        .reshape(bh, d_k, k_nodes)
    )
    u_bh = delta_log.u_deltas.permute(0, 2, 1, 3).reshape(bh, k_nodes, d_v)
    delta_s = torch.bmm(wk, u_bh).reshape(bsz, heads, d_k, d_v)

    s_acc = s0 * gamma_a[:, :, None, None] + delta_s
    return torch.where(is_noop[:, None, None, None], s0, s_acc)


def tree_verify_checkpoint_delta_rollback(
    state0: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    parents: Sequence[int],
    accepted_node: torch.Tensor | Sequence[int],
    *,
    use_l2norm: bool = True,
    scale: float = 1.0,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Strategy (c): Two-phase Copy-on-Accept / Compact Rank-1 Delta Rollback."""
    outputs, delta_log = tree_verify_checkpoint_delta_verify_phase(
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
    state_accept = tree_verify_checkpoint_delta_commit_phase(state0, delta_log, accepted_node)
    return outputs, state_accept


# ---------------------------------------------------------------------------
# State Quantization Oracle (FP8 E4M3FN / INT8 / BF16 / FP16)
# ---------------------------------------------------------------------------


def _simulate_fp8_e4m3fn(x: torch.Tensor) -> torch.Tensor:
    """IEEE-like E4M3FN round-trip (4-bit exp bias 7, 3-bit mantissa, max normal 448.0).

    Used transparently on devices (such as CPU/MPS or SM75/SM80) where native
    `torch.float8_e4m3fn` arithmetic is unavailable.
    """
    xf = x.to(torch.float32)
    max_val = 448.0
    clamped = xf.clamp(-max_val, max_val)
    sign = torch.sign(clamped)
    abs_x = clamped.abs()

    # Subnormal threshold for E4M3FN: 2^(1 - 7) = 2^-6 = 0.015625; step = 2^-9
    min_normal = 2.0**-6
    subnormal_step = 2.0**-9

    is_zero = abs_x == 0.0
    is_sub = (abs_x > 0.0) & (abs_x < min_normal)

    # Normal numbers: quantize significand to 3 fractional bits (8 levels per binade)
    safe_abs = torch.where(abs_x >= min_normal, abs_x, torch.ones_like(abs_x))
    exp = torch.floor(torch.log2(safe_abs))
    step = torch.pow(2.0, exp - 3.0)
    normal_q = torch.round(safe_abs / step) * step
    normal_q = normal_q.clamp(max=max_val)

    sub_q = torch.round(abs_x / subnormal_step) * subnormal_step
    mag = torch.where(is_zero, torch.zeros_like(abs_x), torch.where(is_sub, sub_q, normal_q))
    return sign * mag


def quantize_dequantize_state(
    state: torch.Tensor,
    quant_mode: str = "none",
) -> tuple[torch.Tensor, float]:
    """Round-trip state through target storage precision and return (s_fp32, bytes_per_elem).

    Supported modes:
      - "none" / "fp32": 4.0 bytes/elem
      - "bf16":          2.0 bytes/elem
      - "fp16":          2.0 bytes/elem
      - "fp8_e4m3fn":    1.0 byte/elem + per-K-row fp32 scale (~1.03 bytes/elem at d_v=128)
      - "int8":          1.0 byte/elem + per-K-row fp32 scale (~1.03 bytes/elem at d_v=128)
    """
    d_v = state.shape[-1]
    s = state.to(torch.float32)
    if quant_mode in ("none", "fp32"):
        return s, 4.0
    if quant_mode == "bf16":
        return s.to(torch.bfloat16).to(torch.float32), 2.0
    if quant_mode == "fp16":
        return s.to(torch.float16).to(torch.float32), 2.0
    if quant_mode == "int8":
        amax = s.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        scale = amax / 127.0
        q = torch.round(s / scale).clamp(-127.0, 127.0).to(torch.int8)
        return q.to(torch.float32) * scale, 1.0 + 4.0 / d_v
    if quant_mode == "fp8_e4m3fn":
        amax = s.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        scale = amax / 448.0
        scaled = s / scale
        if hasattr(torch, "float8_e4m3fn") and state.device.type == "cuda":
            try:
                q_fp8 = scaled.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                return q_fp8.to(torch.float32) * scale, 1.0 + 4.0 / d_v
            except RuntimeError:
                pass
        return _simulate_fp8_e4m3fn(scaled) * scale, 1.0 + 4.0 / d_v
    raise ValueError(f"Unknown quant_mode: {quant_mode!r}")


def theoretical_state_hbm_bytes(
    batch_size: int,
    num_heads: int,
    d_k: int,
    d_v: int,
    elem_bytes: float,
    num_reads: int,
    num_writes: int,
) -> int:
    """Compute exact HBM state bytes transferred for roofline bandwidth accounting."""
    state_bytes = batch_size * num_heads * d_k * d_v * elem_bytes
    return int(round(state_bytes * (num_reads + num_writes)))
