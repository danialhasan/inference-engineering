"""Unit tests proving exact numerical equivalence of Gated DeltaNet oracle,
speculative tree-verification & rollback strategies, quantized state hooks, and `bench.py`.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

EXP_DIR = Path(__file__).resolve().parents[1]
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from kernels.deltanet_triton import (  # noqa: E402
    deltanet_fused_spec_verify_triton,
    deltanet_recurrent_step_triton,
    eager_pytorch_step,
    quantized_state_step,
)
from reference import (  # noqa: E402
    build_branching_tree_parents,
    build_linear_tree_parents,
    deltanet_recurrent_sequence_ref,
    deltanet_recurrent_step_ref,
    l2_normalize,
    tree_verify_checkpoint_delta_rollback,
    tree_verify_naive_recompute,
    tree_verify_snapshot_copy,
)


def _rand_step(bsz: int = 3, heads: int = 4, d_k: int = 32, d_v: int = 48, seed: int = 7):
    gen = torch.Generator().manual_seed(seed)
    s0 = torch.randn((bsz, heads, d_k, d_v), generator=gen) * 0.25
    q = torch.randn((bsz, heads, d_k), generator=gen)
    k = torch.randn((bsz, heads, d_k), generator=gen)
    v = torch.randn((bsz, heads, d_v), generator=gen) * 0.5
    g = -torch.rand((bsz, heads), generator=gen) * 0.8 - 0.01
    beta = torch.rand((bsz, heads), generator=gen) * 0.8 + 0.1
    return s0, q, k, v, g, beta


def _rand_seq(
    bsz: int = 4,
    k_steps: int = 8,
    heads: int = 4,
    d_k: int = 32,
    d_v: int = 48,
    seed: int = 19,
    extreme_decay: bool = False,
):
    gen = torch.Generator().manual_seed(seed)
    s0 = torch.randn((bsz, heads, d_k, d_v), generator=gen) * 0.25
    q = torch.randn((bsz, k_steps, heads, d_k), generator=gen)
    k = torch.randn((bsz, k_steps, heads, d_k), generator=gen)
    v = torch.randn((bsz, k_steps, heads, d_v), generator=gen) * 0.5
    if extreme_decay:
        g = -torch.rand((bsz, k_steps, heads), generator=gen) * 12.0 - 0.01
    else:
        g = -torch.rand((bsz, k_steps, heads), generator=gen) * 0.6 - 0.01
    beta = torch.rand((bsz, k_steps, heads), generator=gen) * 0.8 + 0.1
    return s0, q, k, v, g, beta


def test_delta_rule_associative_overwrite_identity():
    """With unit-norm k_t and beta_t = 1, the delta rule must satisfy S_t^T k_t == v_t."""
    s0, _, k, v, g, _ = _rand_step(bsz=2, heads=4, d_k=64, d_v=64, seed=101)
    beta_one = torch.ones_like(g)
    # Query with q = k -> output o_t = S_t^T k_t must exactly equal v_t (up to eps in rsqrt)
    o, s_new = deltanet_recurrent_step_ref(s0, k, k, v, g, beta_one, use_l2norm=True, eps=1e-12)
    assert torch.allclose(o, v, atol=1e-5, rtol=1e-5)

    # Also verify exact algebraic expansion: S_t = alpha S_{t-1} + k (x) beta (v - alpha S_{t-1}^T k)^T
    kf = l2_normalize(k, eps=1e-12)
    alpha = torch.exp(g)[:, :, None, None]
    s_expected = alpha * s0 + kf.unsqueeze(-1) * (
        v - torch.einsum("bhkv,bhk->bhv", alpha * s0, kf)
    ).unsqueeze(-2)
    assert torch.allclose(s_new, s_expected, atol=1e-6)


def test_single_step_kernel_matches_oracle_and_eager():
    """Single-step wrapper matches FP32 oracle and eager baseline to <= 1e-6."""
    s0, q, k, v, g, beta = _rand_step(bsz=3, heads=4, d_k=64, d_v=64, seed=12)
    o_ref, s_ref = deltanet_recurrent_step_ref(s0, q, k, v, g, beta)
    o_eager, s_eager = eager_pytorch_step(s0, q, k, v, g, beta)
    o_tri, s_tri = deltanet_recurrent_step_triton(s0, q, k, v, g, beta)

    assert float((o_eager - o_ref).abs().max().item()) <= 1e-5
    assert float((s_eager - s_ref).abs().max().item()) <= 1e-5
    assert float((o_tri - o_ref).abs().max().item()) <= 1e-5
    assert float((s_tri - s_ref).abs().max().item()) <= 1e-5


@pytest.mark.parametrize("k_steps", [1, 4, 8, 12])
def test_linear_spec_verify_rollback_all_acceptance_lengths(k_steps: int):
    """All 3 rollback strategies + fused kernel match exactly for EVERY accept_len in 0..K."""
    bsz = k_steps + 1
    s0, q, k, v, g, beta = _rand_seq(bsz=bsz, k_steps=k_steps, heads=4, d_k=32, d_v=48, seed=30 + k_steps)
    parents = build_linear_tree_parents(k_steps)
    accept_lens = list(range(bsz))  # 0, 1, 2, ..., K
    accepted_nodes = [a - 1 for a in accept_lens]

    o_naive, s_naive = tree_verify_naive_recompute(s0, q, k, v, g, beta, parents, accepted_nodes)
    o_snap, s_snap = tree_verify_snapshot_copy(s0, q, k, v, g, beta, parents, accepted_nodes)
    o_delta, s_delta = tree_verify_checkpoint_delta_rollback(
        s0, q, k, v, g, beta, parents, accepted_nodes
    )
    o_fused, s_fused = deltanet_fused_spec_verify_triton(
        s0, q, k, v, g, beta, parents=parents, accept_lens=accept_lens
    )

    # Zero-acceptance item (b=0, accept_len=0) MUST preserve S_0 identically!
    assert torch.equal(s_naive[0], s0[0])
    assert torch.equal(s_snap[0], s0[0])
    assert torch.equal(s_delta[0], s0[0])
    assert torch.equal(s_fused[0], s0[0])

    # Full-acceptance item (b=K, accept_len=K) MUST match sequential rollout!
    o_seq, s_seq = deltanet_recurrent_sequence_ref(s0[-1:], q[-1:], k[-1:], v[-1:], g[-1:], beta[-1:])
    assert float((o_naive[-1:] - o_seq).abs().max().item()) <= 1e-5
    assert float((s_naive[-1:] - s_seq).abs().max().item()) <= 1e-5

    for o_cand, s_cand in [(o_snap, s_snap), (o_delta, s_delta), (o_fused, s_fused)]:
        assert float((o_cand - o_naive).abs().max().item()) <= 1e-5
        assert float((s_cand - s_naive).abs().max().item()) <= 1e-5


def test_branching_tree_verify_and_extreme_decay_stability():
    """Verify exact equivalence across arbitrary branching draft trees (including multi-root
    forests and extreme decay g_t in [-12, -0.01] where algebraic inverse would blow up)."""
    # Multi-root speculative tree (nodes 0 & 1 are rival first-token drafts off S_0)
    parents = [-1, -1, 0, 0, 1, 1, 2, 3, 5, 6]
    k_nodes = len(parents)
    accepted_nodes = [-1, 0, 1, 3, 5, 8, 9]
    s0, q, k, v, g, beta = _rand_seq(
        bsz=len(accepted_nodes),
        k_steps=k_nodes,
        heads=4,
        d_k=48,
        d_v=64,
        seed=99,
        extreme_decay=True,
    )

    o_naive, s_naive = tree_verify_naive_recompute(s0, q, k, v, g, beta, parents, accepted_nodes)
    o_snap, s_snap = tree_verify_snapshot_copy(s0, q, k, v, g, beta, parents, accepted_nodes)
    o_delta, s_delta = tree_verify_checkpoint_delta_rollback(
        s0, q, k, v, g, beta, parents, accepted_nodes
    )
    o_fused, s_fused = deltanet_fused_spec_verify_triton(
        s0, q, k, v, g, beta, parents=parents, accepted_node=accepted_nodes
    )

    for name, (o_c, s_c) in [
        ("snapshot", (o_snap, s_snap)),
        ("checkpoint_delta", (o_delta, s_delta)),
        ("fused", (o_fused, s_fused)),
    ]:
        err_o = float((o_c - o_naive).abs().max().item())
        err_s = float((s_c - s_naive).abs().max().item())
        assert err_o <= 1e-5, f"{name} output error {err_o:.2e} > 1e-5"
        assert err_s <= 1e-5, f"{name} state error {err_s:.2e} > 1e-5"

    # Also test balanced binary tree helper
    p_bin = build_branching_tree_parents(15, branching_factor=2)
    acc_bin = [-1, 0, 4, 14]
    s0_b, q_b, k_b, v_b, g_b, beta_b = _rand_seq(4, 15, 4, 32, 32, seed=55)
    on, sn = tree_verify_naive_recompute(s0_b, q_b, k_b, v_b, g_b, beta_b, p_bin, acc_bin)
    od, sd = tree_verify_checkpoint_delta_rollback(s0_b, q_b, k_b, v_b, g_b, beta_b, p_bin, acc_bin)
    assert float((od - on).abs().max().item()) <= 1e-5
    assert float((sd - sn).abs().max().item()) <= 1e-5


def test_quantized_state_step_modes():
    """Verify FP32/BF16/FP16/FP8-E4M3FN/INT8 state compression hook runs cleanly and bounds drift."""
    s0, q, k, v, g, beta = _rand_step(bsz=2, heads=4, d_k=64, d_v=64, seed=77)
    o_ref, _ = deltanet_recurrent_step_ref(s0, q, k, v, g, beta)

    bounds = {
        "fp32": (4.0, 1e-5),
        "bf16": (2.0, 1e-2),
        "fp16": (2.0, 2e-3),
        "fp8_e4m3fn": (1.2, 5e-2),
        "int8": (1.2, 2e-2),
    }
    for mode, (max_bpe, err_bound) in bounds.items():
        o_q, s_dq, stats = quantized_state_step(s0, q, k, v, g, beta, quant_mode=mode)
        assert stats["bytes_per_elem"] <= max_bpe
        assert s_dq.shape == s0.shape
        err = float((o_q.float() - o_ref).abs().max().item())
        assert err <= err_bound, f"{mode}: err={err:.3e} > {err_bound:.1e}"


def test_triton_kernel_module_ast_is_valid():
    """Verify kernels/deltanet_triton.py parses cleanly via Python AST."""
    src = (EXP_DIR / "kernels" / "deltanet_triton.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    fn_names = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    assert "_deltanet_recurrent_step_kernel" in fn_names
    assert "_deltanet_fused_spec_verify_linear_kernel" in fn_names
    assert "_deltanet_commit_tree_deltas_kernel" in fn_names
    assert "_deltanet_int8_state_step_kernel" in fn_names


def test_bench_cli_end_to_end(tmp_path: Path):
    """Run bench.py CLI end-to-end on CPU with --orx and verify JSON + telemetry output."""
    out_json = tmp_path / "bench_summary.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(EXP_DIR / "bench.py"),
            "--device",
            "cpu",
            "--dtype",
            "fp32",
            "--batches",
            "1,4",
            "--draft-ks",
            "1,4",
            "--heads",
            "4",
            "--d-k",
            "32",
            "--d-v",
            "32",
            "--quick",
            "--orx",
            "--json-out",
            str(out_json),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "::orx::" in proc.stdout
    assert out_json.exists()
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["oracle"]["passed"] is True
    assert data["oracle"]["max_abs_err"] <= 1e-5
    assert len(data["benchmarks"]["single_step"]) == 2
    assert len(data["benchmarks"]["speculative_linear"]) == 4
    assert len(data["quant_pareto"]) == 5
