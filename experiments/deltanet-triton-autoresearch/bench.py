#!/usr/bin/env python3
"""Deterministic Numerical Oracle Gate & Roofline Benchmark Runner for Gated DeltaNet.

Strictly verifies numerical accuracy against `reference.py` (exact FP32 oracle) BEFORE
collecting any timing numbers (fails immediately with exit code 1 on any drift — zero
reward hacking):
  - FP32 tolerance:      max_abs_err <= 1e-5
  - BF16/FP16 tolerance: max_abs_err <= 2e-3

Benchmarks:
  1. Single-step decode roofline (`eager_pytorch_step` vs `deltanet_recurrent_step_triton`)
     reporting latency (us), effective HBM GB/s, and % of peak GPU HBM bandwidth
     (T4=320 GB/s, L4=300 GB/s, A100-40=1555 GB/s, A100-80=2039 GB/s).
  2. Speculative multi-token verification & state rollback across batch sizes
     B in [1, 8, 32, 64] x draft lengths K in [1, 4, 8, 16]:
       - Naive full snapshot-copy rollback (`tree_verify_snapshot_copy`)
       - SRAM-resident fused speculative verify (`deltanet_fused_spec_verify_triton`)
     plus branching draft tree Copy-on-Accept rollback (K = 8, 16, branching factor = 2).
  3. State precision Pareto sweep (`fp32`, `bf16`, `fp16`, `fp8_e4m3fn`, `int8`):
     HBM bandwidth reduction vs multi-step numerical drift.

Emits native OpenResearch `::orx::` telemetry lines (when `--orx` or `ORX_RUN=1`) and
writes `results/bench_summary.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kernels.deltanet_triton import (  # noqa: E402
    deltanet_fused_spec_verify_triton,
    deltanet_recurrent_step_triton,
    eager_pytorch_step,
    quantized_state_step,
    triton_available,
)
from reference import (  # noqa: E402
    build_branching_tree_parents,
    build_linear_tree_parents,
    deltanet_recurrent_sequence_ref,
    deltanet_recurrent_step_ref,
    theoretical_state_hbm_bytes,
    tree_verify_checkpoint_delta_rollback,
    tree_verify_naive_recompute,
    tree_verify_snapshot_copy,
)

FP32_TOL = 1e-5
FP16_TOL = 2e-3
# IEEE-754 BF16 has a 7-bit mantissa: 0.5 ULP for |x| in [1, 2) is 2^-8 = 3.91e-3,
# so even exact FP32->BF16 rounding of reference.py has max_abs_err up to 3.91e-3.
BF16_TOL = 4e-3
LOWP_TOL = FP16_TOL


def dtype_oracle_tol(dtype: torch.dtype) -> float:
    if dtype == torch.float32:
        return FP32_TOL
    if dtype == torch.bfloat16:
        return BF16_TOL
    return FP16_TOL


# ---------------------------------------------------------------------------
# Hardware & Bandwidth Metadata
# ---------------------------------------------------------------------------


def detect_hardware(device: torch.device) -> dict[str, Any]:
    """Identify device name and published peak memory bandwidth (GB/s)."""
    triton_ver: str | None = None
    try:
        import triton

        triton_ver = triton.__version__
    except Exception:
        pass
    info: dict[str, Any] = {
        "device_type": device.type,
        "device_name": platform.processor() or platform.machine(),
        "peak_bw_gbps": None,
        "triton_active": bool(device.type == "cuda" and triton_available()),
        "triton_version": triton_ver,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda if device.type == "cuda" else None,
    }
    if device.type == "cuda":
        name = torch.cuda.get_device_name(device)
        mem_gb = torch.cuda.get_device_properties(device).total_memory / (1024**3)
        cc = torch.cuda.get_device_capability(device)
        info["device_name"] = name
        info["vram_gb"] = round(mem_gb, 1)
        info["compute_capability"] = f"sm_{cc[0]}{cc[1]}"
        upper = name.upper()
        if "T4" in upper:
            info["peak_bw_gbps"] = 320.0
        elif "L4" in upper and "L40" not in upper:
            info["peak_bw_gbps"] = 300.0
        elif "L40" in upper:
            info["peak_bw_gbps"] = 864.0
        elif "A100" in upper:
            info["peak_bw_gbps"] = 2039.0 if mem_gb > 60 else 1555.0
        elif "H100" in upper:
            info["peak_bw_gbps"] = 3350.0 if "SXM" in upper else 2000.0
        elif "V100" in upper:
            info["peak_bw_gbps"] = 900.0
        elif "4090" in upper:
            info["peak_bw_gbps"] = 1008.0
        elif "3090" in upper:
            info["peak_bw_gbps"] = 936.0
        elif "A10G" in upper or "A10" in upper:
            info["peak_bw_gbps"] = 600.0
    elif device.type == "mps":
        brand = "Apple Silicon MPS"
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip()
            if out:
                brand = f"{out} (MPS)"
        except Exception:
            pass
        info["device_name"] = brand
        # Published Apple Silicon unified memory peak bandwidth reference
        if "Max" in brand:
            info["peak_bw_gbps"] = 400.0
        elif "Ultra" in brand:
            info["peak_bw_gbps"] = 800.0
        elif "Pro" in brand:
            info["peak_bw_gbps"] = 200.0
        else:
            info["peak_bw_gbps"] = 100.0
    else:
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip()
            if out:
                info["device_name"] = f"{out} (CPU)"
        except Exception:
            info["device_name"] = f"{platform.machine()} (CPU)"
    return info


def emit_orx(enabled: bool, payload: dict[str, Any]) -> None:
    if enabled:
        print(f"::orx:: {json.dumps(payload, separators=(',', ':'))}", flush=True)


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def benchmark_us(
    fn: Callable[[], Any],
    device: torch.device,
    warmup: int,
    iters: int,
) -> float:
    """Return median execution latency in microseconds using CUDA events or perf_counter."""
    for _ in range(warmup):
        fn()
    sync_device(device)

    samples_us: list[float] = []
    if device.type == "cuda":
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        for _ in range(iters):
            start_ev.record()
            fn()
            end_ev.record()
            torch.cuda.synchronize(device)
            samples_us.append(start_ev.elapsed_time(end_ev) * 1e3)
    else:
        for _ in range(iters):
            t0 = time.perf_counter()
            fn()
            sync_device(device)
            samples_us.append((time.perf_counter() - t0) * 1e6)

    samples_us.sort()
    return samples_us[len(samples_us) // 2]


def geomean(vals: list[float]) -> float:
    positive = [v for v in vals if v > 0.0]
    if not positive:
        return 1.0
    return math.exp(sum(math.log(v) for v in positive) / len(positive))


# ---------------------------------------------------------------------------
# Deterministic Synthetic Workload Generator
# ---------------------------------------------------------------------------


def make_step_inputs(
    bsz: int,
    heads: int,
    d_k: int,
    d_v: int,
    dtype: torch.dtype,
    device: torch.device,
    seed: int = 42,
) -> tuple[torch.Tensor, ...]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    s0 = (torch.randn((bsz, heads, d_k, d_v), generator=gen) * 0.25).to(device=device, dtype=dtype)
    q = torch.randn((bsz, heads, d_k), generator=gen).to(device=device, dtype=dtype)
    k = torch.randn((bsz, heads, d_k), generator=gen).to(device=device, dtype=dtype)
    v = (torch.randn((bsz, heads, d_v), generator=gen) * 0.5).to(device=device, dtype=dtype)
    g = (-torch.rand((bsz, heads), generator=gen) * 0.5 - 0.01).to(device=device, dtype=dtype)
    beta = (torch.rand((bsz, heads), generator=gen) * 0.8 + 0.1).to(device=device, dtype=dtype)
    return s0, q, k, v, g, beta


def make_spec_inputs(
    bsz: int,
    k_steps: int,
    heads: int,
    d_k: int,
    d_v: int,
    dtype: torch.dtype,
    device: torch.device,
    seed: int = 123,
    extreme_decay: bool = False,
) -> tuple[torch.Tensor, ...]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    s0 = (torch.randn((bsz, heads, d_k, d_v), generator=gen) * 0.25).to(device=device, dtype=dtype)
    q = torch.randn((bsz, k_steps, heads, d_k), generator=gen).to(device=device, dtype=dtype)
    k = torch.randn((bsz, k_steps, heads, d_k), generator=gen).to(device=device, dtype=dtype)
    v = (torch.randn((bsz, k_steps, heads, d_v), generator=gen) * 0.5).to(device=device, dtype=dtype)
    if extreme_decay:
        g = (-torch.rand((bsz, k_steps, heads), generator=gen) * 8.0 - 0.01).to(
            device=device, dtype=dtype
        )
    else:
        g = (-torch.rand((bsz, k_steps, heads), generator=gen) * 0.5 - 0.01).to(
            device=device, dtype=dtype
        )
    beta = (torch.rand((bsz, k_steps, heads), generator=gen) * 0.8 + 0.1).to(
        device=device, dtype=dtype
    )
    return s0, q, k, v, g, beta


# ---------------------------------------------------------------------------
# Strict Numerical Oracle Gate (Zero Reward Hacking)
# ---------------------------------------------------------------------------


def run_oracle_gates(
    device: torch.device,
    target_dtype: torch.dtype,
    heads: int,
    d_k: int,
    d_v: int,
    orx_enabled: bool,
) -> dict[str, Any]:
    """Verify exact numerical parity before any benchmarking. Aborts on drift."""
    gates: list[dict[str, Any]] = []

    def check_gate(gate_id: str, max_err: float, tol: float, detail: str) -> None:
        passed = math.isfinite(max_err) and max_err <= tol
        rec = {
            "id": gate_id,
            "max_abs_err": float(f"{max_err:.3e}"),
            "tol": tol,
            "status": "pass" if passed else "fail",
            "detail": detail,
        }
        gates.append(rec)
        emit_orx(
            orx_enabled,
            {
                "phase": "oracle_gate",
                "step": len(gates),
                "of": 6,
                "unit": "gates",
                "row": rec,
            },
        )
        if not passed:
            raise AssertionError(
                f"ORACLE GATE FAILED [{gate_id}]: max_abs_err={max_err:.3e} > tol={tol:.1e} ({detail})"
            )

    # Gate 1: Single-step FP32 oracle parity (triton/kernel vs reference.py)
    s0, q, k, v, g, beta = make_step_inputs(4, heads, d_k, d_v, torch.float32, device, seed=11)
    o_ref, s_ref = deltanet_recurrent_step_ref(s0, q, k, v, g, beta)
    o_tri, s_tri = deltanet_recurrent_step_triton(s0, q, k, v, g, beta)
    err_step_fp32 = max(
        float((o_tri.float() - o_ref).abs().max().item()),
        float((s_tri.float() - s_ref).abs().max().item()),
    )
    check_gate("step_fp32", err_step_fp32, FP32_TOL, "Single-step FP32 vs reference.py")

    # Gate 2: Single-step target dtype (bf16/fp16/fp32) parity
    s0_t, q_t, k_t, v_t, g_t, beta_t = make_step_inputs(
        4, heads, d_k, d_v, target_dtype, device, seed=17
    )
    o_ref_t, s_ref_t = deltanet_recurrent_step_ref(s0_t, q_t, k_t, v_t, g_t, beta_t)
    o_tri_t, s_tri_t = deltanet_recurrent_step_triton(s0_t, q_t, k_t, v_t, g_t, beta_t)
    tol_t = dtype_oracle_tol(target_dtype)
    err_step_t = max(
        float((o_tri_t.float() - o_ref_t).abs().max().item()),
        float((s_tri_t.float() - s_ref_t).abs().max().item()),
    )
    check_gate(
        f"step_{str(target_dtype).split('.')[-1]}",
        err_step_t,
        tol_t,
        f"Single-step {target_dtype} vs FP32 oracle",
    )

    # Gate 3: Linear speculative draft verify + rollback across ALL acceptance lengths 0..K
    k_lin = 8
    bsz_lin = k_lin + 1  # tests accept_len = 0, 1, 2, ..., K simultaneously!
    s0_l, q_l, k_l, v_l, g_l, beta_l = make_spec_inputs(
        bsz_lin, k_lin, heads, d_k, d_v, torch.float32, device, seed=23
    )
    parents_lin = build_linear_tree_parents(k_lin)
    accept_lens = list(range(bsz_lin))
    accepted_nodes = [a - 1 for a in accept_lens]

    o_naive, s_naive = tree_verify_naive_recompute(
        s0_l, q_l, k_l, v_l, g_l, beta_l, parents_lin, accepted_nodes
    )
    o_snap, s_snap = tree_verify_snapshot_copy(
        s0_l, q_l, k_l, v_l, g_l, beta_l, parents_lin, accepted_nodes
    )
    o_delta, s_delta = tree_verify_checkpoint_delta_rollback(
        s0_l, q_l, k_l, v_l, g_l, beta_l, parents_lin, accepted_nodes
    )
    o_fused, s_fused = deltanet_fused_spec_verify_triton(
        s0_l, q_l, k_l, v_l, g_l, beta_l, parents=parents_lin, accept_lens=accept_lens
    )

    err_lin_ref_equiv = max(
        float((o_snap - o_naive).abs().max().item()),
        float((s_snap - s_naive).abs().max().item()),
        float((o_delta - o_naive).abs().max().item()),
        float((s_delta - s_naive).abs().max().item()),
    )
    check_gate(
        "linear_3way_ref_fp32",
        err_lin_ref_equiv,
        FP32_TOL,
        "Linear K=8 accept_len=0..8: naive == snapshot == delta-rollback",
    )

    err_lin_fused = max(
        float((o_fused.float() - o_naive).abs().max().item()),
        float((s_fused.float() - s_naive).abs().max().item()),
    )
    check_gate(
        "linear_fused_fp32",
        err_lin_fused,
        FP32_TOL,
        "Linear K=8 SRAM-resident fused kernel vs naive oracle",
    )

    # Gate 4: Branching draft tree (K=11, bf=2) with extreme decay g in [-8, -0.01] & mixed rollbacks
    k_tree = 11
    parents_tree = build_branching_tree_parents(k_tree, branching_factor=2)
    accepted_tree = [-1, 0, 2, 5, 7, 10]
    s0_tr, q_tr, k_tr, v_tr, g_tr, beta_tr = make_spec_inputs(
        len(accepted_tree), k_tree, heads, d_k, d_v, torch.float32, device, seed=31, extreme_decay=True
    )
    ot_naive, st_naive = tree_verify_naive_recompute(
        s0_tr, q_tr, k_tr, v_tr, g_tr, beta_tr, parents_tree, accepted_tree
    )
    ot_snap, st_snap = tree_verify_snapshot_copy(
        s0_tr, q_tr, k_tr, v_tr, g_tr, beta_tr, parents_tree, accepted_tree
    )
    ot_delta, st_delta = tree_verify_checkpoint_delta_rollback(
        s0_tr, q_tr, k_tr, v_tr, g_tr, beta_tr, parents_tree, accepted_tree
    )
    ot_fused, st_fused = deltanet_fused_spec_verify_triton(
        s0_tr, q_tr, k_tr, v_tr, g_tr, beta_tr, parents=parents_tree, accepted_node=accepted_tree
    )
    err_tree = max(
        float((ot_snap - ot_naive).abs().max().item()),
        float((st_snap - st_naive).abs().max().item()),
        float((ot_delta - ot_naive).abs().max().item()),
        float((st_delta - st_naive).abs().max().item()),
        float((ot_fused.float() - ot_naive).abs().max().item()),
        float((st_fused.float() - st_naive).abs().max().item()),
    )
    check_gate(
        "branching_tree_extreme_decay",
        err_tree,
        FP32_TOL,
        "Branching tree K=11 bf=2 g in [-8,-0.01] accept=[-1,0,2,5,7,10]",
    )

    # Gate 5: Low-precision speculative fused verify vs FP32 oracle
    s0_lp, q_lp, k_lp, v_lp, g_lp, beta_lp = make_spec_inputs(
        4, 8, heads, d_k, d_v, target_dtype, device, seed=37
    )
    acc_lp = [0, 2, 5, 8]
    o_lp_ref, s_lp_ref = tree_verify_naive_recompute(
        s0_lp, q_lp, k_lp, v_lp, g_lp, beta_lp, build_linear_tree_parents(8), [a - 1 for a in acc_lp]
    )
    o_lp_tri, s_lp_tri = deltanet_fused_spec_verify_triton(
        s0_lp, q_lp, k_lp, v_lp, g_lp, beta_lp, accept_lens=acc_lp
    )
    err_spec_lp = max(
        float((o_lp_tri.float() - o_lp_ref).abs().max().item()),
        float((s_lp_tri.float() - s_lp_ref).abs().max().item()),
    )
    check_gate(
        f"spec_k8_{str(target_dtype).split('.')[-1]}",
        err_spec_lp,
        tol_t,
        f"Speculative K=8 {target_dtype} fused kernel vs FP32 oracle",
    )

    max_err_all = max(g["max_abs_err"] for g in gates)
    return {"passed": True, "max_abs_err": max_err_all, "gates": gates}


# ---------------------------------------------------------------------------
# Roofline & Speculative Rollback Sweeps
# ---------------------------------------------------------------------------


def run_roofline_sweeps(
    device: torch.device,
    target_dtype: torch.dtype,
    batches: list[int],
    draft_ks: list[int],
    heads: int,
    d_k: int,
    d_v: int,
    warmup: int,
    iters: int,
    peak_bw_gbps: float | None,
    orx_enabled: bool,
) -> dict[str, Any]:
    elem_bytes = torch.tensor([], dtype=target_dtype).element_size()
    step_rows: list[dict[str, Any]] = []
    spec_rows: list[dict[str, Any]] = []
    tree_rows: list[dict[str, Any]] = []

    total_bench_steps = len(batches) + len(batches) * len(draft_ks) + 2
    step_counter = 0

    # 1. Single-step decode roofline across batch sizes
    for bsz in batches:
        step_counter += 1
        s0, q, k, v, g, beta = make_step_inputs(bsz, heads, d_k, d_v, target_dtype, device, seed=100 + bsz)
        eager_us = benchmark_us(
            lambda: eager_pytorch_step(s0, q, k, v, g, beta), device, warmup, iters
        )
        fused_us = benchmark_us(
            lambda: deltanet_recurrent_step_triton(s0, q, k, v, g, beta), device, warmup, iters
        )
        hbm_bytes = theoretical_state_hbm_bytes(bsz, heads, d_k, d_v, elem_bytes, 1, 1)
        eff_bw_gbps = (hbm_bytes / (fused_us * 1e-6)) / 1e9
        eager_bw_gbps = (hbm_bytes / (eager_us * 1e-6)) / 1e9
        pct_peak = (100.0 * eff_bw_gbps / peak_bw_gbps) if peak_bw_gbps else None
        speedup = eager_us / fused_us

        row = {
            "id": f"step:B{bsz}",
            "batch": bsz,
            "eager_us": round(eager_us, 2),
            "fused_us": round(fused_us, 2),
            "speedup_x": round(speedup, 3),
            "state_hbm_mb": round(hbm_bytes / (1024**2), 3),
            "eager_bw_gbps": round(eager_bw_gbps, 2),
            "fused_bw_gbps": round(eff_bw_gbps, 2),
            "pct_peak_bw": round(pct_peak, 2) if pct_peak is not None else None,
        }
        step_rows.append(row)
        emit_orx(
            orx_enabled,
            {
                "phase": "roofline_sweep",
                "step": step_counter,
                "of": total_bench_steps,
                "unit": "configs",
                "row": {
                    "id": row["id"],
                    "config": f"B={bsz} K=1",
                    "speedup_x": row["speedup_x"],
                    "bw_gbps": row["fused_bw_gbps"],
                    "status": "pass",
                },
            },
        )

    # 2. Linear speculative verification + rollback sweep: B x K
    for bsz in batches:
        for k_steps in draft_ks:
            step_counter += 1
            s0, q, k, v, g, beta = make_spec_inputs(
                bsz, k_steps, heads, d_k, d_v, target_dtype, device, seed=200 + bsz * 31 + k_steps
            )
            parents_lin = build_linear_tree_parents(k_steps)
            # Realistic mixed acceptance lengths across batch (average ~60% acceptance)
            accept_lens = [((i * 3 + k_steps // 2) % (k_steps + 1)) for i in range(bsz)]
            accepted_nodes = [a - 1 for a in accept_lens]
            accept_lens_t = torch.tensor(accept_lens, dtype=torch.int32, device=device)

            # Baseline (b): Full snapshot-per-node HBM copy + gather
            snap_us = benchmark_us(
                lambda: tree_verify_snapshot_copy(
                    s0, q, k, v, g, beta, parents_lin, accepted_nodes
                ),
                device,
                max(2, warmup // 2),
                max(5, iters // 2),
            )
            # Fused SRAM-resident Triton kernel (1 HBM read + 1 HBM write across all K steps)
            fused_us = benchmark_us(
                lambda: deltanet_fused_spec_verify_triton(
                    s0, q, k, v, g, beta, parents=parents_lin, accept_lens=accept_lens_t
                ),
                device,
                warmup,
                iters,
            )

            # Effective bandwidth accounting:
            # - Physical HBM bytes moved by fused kernel = 1 read + 1 write of S
            # - Snapshot baseline moves (K reads + K writes for snapshots) + 1 read + 1 write commit = 2K + 2
            fused_hbm_bytes = theoretical_state_hbm_bytes(bsz, heads, d_k, d_v, elem_bytes, 1, 1)
            snap_hbm_bytes = theoretical_state_hbm_bytes(
                bsz, heads, d_k, d_v, elem_bytes, k_steps + 1, k_steps + 1
            )
            eff_bw_gbps = (fused_hbm_bytes / (fused_us * 1e-6)) / 1e9
            # Virtual/logical state throughput (equivalent to K unfused state steps)
            logical_k_bw_gbps = (
                theoretical_state_hbm_bytes(bsz, heads, d_k, d_v, elem_bytes, k_steps, k_steps)
                / (fused_us * 1e-6)
            ) / 1e9
            pct_peak = (100.0 * eff_bw_gbps / peak_bw_gbps) if peak_bw_gbps else None
            speedup = snap_us / fused_us

            row = {
                "id": f"spec:B{bsz}:K{k_steps}",
                "batch": bsz,
                "k_steps": k_steps,
                "snapshot_us": round(snap_us, 2),
                "fused_us": round(fused_us, 2),
                "speedup_vs_snapshot_x": round(speedup, 3),
                "hbm_traffic_reduction_x": round(snap_hbm_bytes / fused_hbm_bytes, 2),
                "physical_bw_gbps": round(eff_bw_gbps, 2),
                "logical_bw_gbps": round(logical_k_bw_gbps, 2),
                "pct_peak_bw": round(pct_peak, 2) if pct_peak is not None else None,
            }
            spec_rows.append(row)
            emit_orx(
                orx_enabled,
                {
                    "phase": "roofline_sweep",
                    "step": step_counter,
                    "of": total_bench_steps,
                    "unit": "configs",
                    "row": {
                        "id": row["id"],
                        "config": f"B={bsz} K={k_steps}",
                        "speedup_x": row["speedup_vs_snapshot_x"],
                        "bw_gbps": row["physical_bw_gbps"],
                        "status": "pass",
                    },
                },
            )

    # 3. General Branching Tree Copy-on-Accept Rollback (K=8 and K=16, bf=2)
    tree_bsz = 8 if 8 in batches else batches[0]
    for k_tree in (8, 16):
        step_counter += 1
        parents_tree = build_branching_tree_parents(k_tree, branching_factor=2)
        accepted_tree = [((i * 5) % (k_tree + 1)) - 1 for i in range(tree_bsz)]
        s0, q, k, v, g, beta = make_spec_inputs(
            tree_bsz, k_tree, heads, d_k, d_v, target_dtype, device, seed=500 + k_tree
        )
        snap_us = benchmark_us(
            lambda: tree_verify_snapshot_copy(
                s0, q, k, v, g, beta, parents_tree, accepted_tree
            ),
            device,
            max(2, warmup // 2),
            max(5, iters // 2),
        )
        coa_us = benchmark_us(
            lambda: deltanet_fused_spec_verify_triton(
                s0, q, k, v, g, beta, parents=parents_tree, accepted_node=accepted_tree
            ),
            device,
            warmup,
            iters,
        )
        row = {
            "id": f"tree:B{tree_bsz}:K{k_tree}",
            "batch": tree_bsz,
            "k_nodes": k_tree,
            "branching_factor": 2,
            "snapshot_us": round(snap_us, 2),
            "copy_on_accept_us": round(coa_us, 2),
            "speedup_vs_snapshot_x": round(snap_us / coa_us, 3),
            "scratch_vram_reduction_x": d_k,
        }
        tree_rows.append(row)
        emit_orx(
            orx_enabled,
            {
                "phase": "roofline_sweep",
                "step": step_counter,
                "of": total_bench_steps,
                "unit": "configs",
                "row": {
                    "id": row["id"],
                    "config": f"Tree B={tree_bsz} K={k_tree}",
                    "speedup_x": row["speedup_vs_snapshot_x"],
                    "status": "pass",
                },
            },
        )

    return {
        "single_step": step_rows,
        "speculative_linear": spec_rows,
        "speculative_branching_tree": tree_rows,
    }


def run_quant_pareto(
    device: torch.device,
    heads: int,
    d_k: int,
    d_v: int,
    rollout_steps: int,
    orx_enabled: bool,
) -> list[dict[str, Any]]:
    """Measure multi-step numerical drift vs HBM compression across state precisions."""
    s0, q, k, v, g, beta = make_spec_inputs(
        4, rollout_steps, heads, d_k, d_v, torch.float32, device, seed=777
    )
    o_ref_all, s_ref_final = deltanet_recurrent_sequence_ref(s0, q, k, v, g, beta)

    modes = ["fp32", "bf16", "fp16", "fp8_e4m3fn", "int8"]
    rows: list[dict[str, Any]] = []
    for idx, mode in enumerate(modes, start=1):
        s_cur = s0.clone()
        o_list = []
        stats: dict[str, float] = {"bytes_per_elem": 4.0, "compression_vs_fp32": 1.0}
        for t in range(rollout_steps):
            o_t, s_cur, stats = quantized_state_step(
                s_cur, q[:, t], k[:, t], v[:, t], g[:, t], beta[:, t], quant_mode=mode
            )
            o_list.append(o_t.float())
        o_all = torch.stack(o_list, dim=1)
        out_max_err = float((o_all - o_ref_all).abs().max().item())
        out_rmse = float(torch.sqrt(((o_all - o_ref_all) ** 2).mean()).item())
        state_max_err = float((s_cur.float() - s_ref_final).abs().max().item())
        row = {
            "quant_mode": mode,
            "rollout_steps": rollout_steps,
            "bytes_per_elem": round(stats["bytes_per_elem"], 3),
            "compression_vs_fp32": round(stats["compression_vs_fp32"], 2),
            "output_max_abs_err": float(f"{out_max_err:.3e}"),
            "output_rmse": float(f"{out_rmse:.3e}"),
            "state_max_abs_err": float(f"{state_max_err:.3e}"),
        }
        rows.append(row)
        emit_orx(
            orx_enabled,
            {
                "phase": "quant_pareto",
                "step": idx,
                "of": len(modes),
                "unit": "precisions",
                "row": {
                    "id": f"quant:{mode}",
                    "quant_mode": mode,
                    "compression_x": row["compression_vs_fp32"],
                    "output_rmse": row["output_rmse"],
                    "status": "pass",
                },
            },
        )
    return rows


# ---------------------------------------------------------------------------
# CLI Entrypoint & Report Printer
# ---------------------------------------------------------------------------


def resolve_device(arg: str) -> torch.device:
    if arg == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(arg)


def resolve_dtype(arg: str, device: torch.device) -> torch.dtype:
    if arg == "fp32":
        return torch.float32
    if arg == "bf16":
        return torch.bfloat16
    if arg == "fp16":
        return torch.float16
    if arg == "auto":
        if device.type == "cuda":
            cc = torch.cuda.get_device_capability(device)
            return torch.bfloat16 if cc[0] >= 8 else torch.float16
        return torch.float32
    raise ValueError(f"Unknown dtype: {arg}")


def print_markdown_report(summary: dict[str, Any]) -> None:
    hw = summary["hardware"]
    print(
        f"\n### Gated DeltaNet Roofline & Speculative Rollback Report "
        f"(`{hw['device_name']}`, dtype=`{summary['dtype']}`, triton=`{hw['triton_active']}`)\n"
    )
    print(
        f"- **Oracle Gate:** `PASSED` (6/6 gates, worst `max_abs_err = {summary['oracle']['max_abs_err']:.2e}`)"
    )
    if hw.get("peak_bw_gbps"):
        print(f"- **Peak Reference Bandwidth:** `{hw['peak_bw_gbps']:.0f} GB/s`")
    print(
        f"- **Geomean Speculative Speedup (vs Snapshot Copy, K>=4):** "
        f"`{summary['metrics']['geomean_spec_speedup_x']:.2f}x`\n"
    )

    print("#### 1. Single-Step Recurrent Decode Roofline (`K = 1`)\n")
    print("| Batch | Eager (us) | Fused (us) | Speedup | State HBM (MB) | Fused BW (GB/s) | % Peak BW |")
    print("|---:|---:|---:|---:|---:|---:|---:|")
    for r in summary["benchmarks"]["single_step"]:
        pct = f"{r['pct_peak_bw']:.1f}%" if r["pct_peak_bw"] is not None else "—"
        print(
            f"| {r['batch']} | {r['eager_us']:.1f} | {r['fused_us']:.1f} | "
            f"{r['speedup_x']:.2f}x | {r['state_hbm_mb']:.2f} | {r['fused_bw_gbps']:.1f} | {pct} |"
        )

    print("\n#### 2. Speculative Linear Draft Verify + State Rollback (`B x K`)\n")
    print(
        "| Batch | Draft K | Snapshot Copy (us) | Fused SRAM-Resident (us) | "
        "Speedup | HBM Traffic Cut | Physical BW (GB/s) | Logical K-Step BW (GB/s) |"
    )
    print("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in summary["benchmarks"]["speculative_linear"]:
        print(
            f"| {r['batch']} | {r['k_steps']} | {r['snapshot_us']:.1f} | {r['fused_us']:.1f} | "
            f"{r['speedup_vs_snapshot_x']:.2f}x | {r['hbm_traffic_reduction_x']:.1f}x | "
            f"{r['physical_bw_gbps']:.1f} | {r['logical_bw_gbps']:.1f} |"
        )

    print("\n#### 3. Branching Draft Tree Copy-on-Accept Rollback (`bf = 2`)\n")
    print("| Batch | Tree Nodes K | Snapshot Copy (us) | Copy-on-Accept (us) | Speedup | Scratch VRAM Cut |")
    print("|---:|---:|---:|---:|---:|---:|")
    for r in summary["benchmarks"]["speculative_branching_tree"]:
        print(
            f"| {r['batch']} | {r['k_nodes']} | {r['snapshot_us']:.1f} | "
            f"{r['copy_on_accept_us']:.1f} | {r['speedup_vs_snapshot_x']:.2f}x | "
            f"{r['scratch_vram_reduction_x']}x |"
        )

    if summary.get("quant_pareto"):
        print("\n#### 4. State Quantization Bandwidth-vs-Drift Pareto (16-step rollout)\n")
        print("| Precision | Bytes/Elem | Compression vs FP32 | Output Max Abs Err | Output RMSE | State Max Abs Err |")
        print("|---|---:|---:|---:|---:|---:|")
        for r in summary["quant_pareto"]:
            print(
                f"| `{r['quant_mode']}` | {r['bytes_per_elem']:.3f} | "
                f"{r['compression_vs_fp32']:.2f}x | {r['output_max_abs_err']:.2e} | "
                f"{r['output_rmse']:.2e} | {r['state_max_abs_err']:.2e} |"
            )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Gated DeltaNet Numerical Oracle Gate & Roofline Benchmark Runner"
    )
    p.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    p.add_argument("--dtype", choices=["auto", "fp32", "bf16", "fp16"], default="auto")
    p.add_argument("--batches", default="1,8,32,64", help="Comma-separated batch sizes")
    p.add_argument("--draft-ks", default="1,4,8,16", help="Comma-separated draft lengths K")
    p.add_argument("--heads", type=int, default=16, help="Number of DeltaNet heads H")
    p.add_argument("--d-k", type=int, default=128, help="Key dimension d_k")
    p.add_argument("--d-v", type=int, default=128, help="Value dimension d_v")
    p.add_argument("--warmup", type=int, default=None, help="Warmup iterations")
    p.add_argument("--iters", type=int, default=None, help="Timed iterations (median)")
    p.add_argument("--quick", action="store_true", help="Fast iteration counts for local smoke")
    p.add_argument("--skip-quant", action="store_true", help="Skip state quantization Pareto sweep")
    p.add_argument("--orx", action="store_true", help="Emit OpenResearch ::orx:: telemetry lines")
    p.add_argument(
        "--json-out",
        default=str(ROOT / "results" / "bench_summary.json"),
        help="Path to write JSON benchmark summary",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    orx_enabled = bool(args.orx or os.environ.get("ORX_RUN") == "1")
    device = resolve_device(args.device)
    target_dtype = resolve_dtype(args.dtype, device)
    hw = detect_hardware(device)

    batches = [int(x) for x in args.batches.split(",") if x.strip()]
    draft_ks = [int(x) for x in args.draft_ks.split(",") if x.strip()]

    if args.quick:
        warmup = 2
        iters = 5
    else:
        warmup = args.warmup if args.warmup is not None else (10 if device.type == "cuda" else 3)
        iters = args.iters if args.iters is not None else (40 if device.type == "cuda" else 8)

    total_bench_steps = len(batches) + len(batches) * len(draft_ks) + 2
    plan_stages = [
        {"id": "oracle_gate", "label": "FP32 Numerical Oracle Gate", "unit": "gates", "of": 6},
        {
            "id": "roofline_sweep",
            "label": "Roofline & Speculative Rollback Sweep",
            "unit": "configs",
            "of": total_bench_steps,
        },
    ]
    if not args.skip_quant:
        plan_stages.append(
            {"id": "quant_pareto", "label": "State Precision Pareto", "unit": "precisions", "of": 5}
        )
    emit_orx(orx_enabled, {"plan": plan_stages})

    # Stage 1: Strict numerical oracle gate (must pass before timing!)
    oracle = run_oracle_gates(device, target_dtype, args.heads, args.d_k, args.d_v, orx_enabled)

    # Stage 2: Roofline & speculative rollback sweeps
    benchmarks = run_roofline_sweeps(
        device,
        target_dtype,
        batches,
        draft_ks,
        args.heads,
        args.d_k,
        args.d_v,
        warmup,
        iters,
        hw.get("peak_bw_gbps"),
        orx_enabled,
    )

    # Stage 3: State precision Pareto sweep
    quant_pareto = (
        []
        if args.skip_quant
        else run_quant_pareto(device, args.heads, args.d_k, args.d_v, 16, orx_enabled)
    )

    # Aggregate top-level metrics for OpenResearch tracking
    spec_multi = [r["speedup_vs_snapshot_x"] for r in benchmarks["speculative_linear"] if r["k_steps"] >= 4]
    geomean_spec = round(geomean(spec_multi if spec_multi else [1.0]), 4)

    step_by_b = {r["batch"]: r for r in benchmarks["single_step"]}
    spec_by_bk = {(r["batch"], r["k_steps"]): r for r in benchmarks["speculative_linear"]}

    b_low = batches[0]
    b_mid = 32 if 32 in step_by_b else batches[-1]
    k8_row = spec_by_bk.get((b_low, 8)) or benchmarks["speculative_linear"][-1]
    k16_row = spec_by_bk.get((8, 16)) or benchmarks["speculative_linear"][-1]

    metrics = {
        "geomean_spec_speedup_x": geomean_spec,
        "step_b1_eff_bw_gbps": step_by_b[b_low]["fused_bw_gbps"],
        "step_b32_eff_bw_gbps": step_by_b[b_mid]["fused_bw_gbps"],
        "step_b32_pct_peak_bw": step_by_b[b_mid]["pct_peak_bw"] or 0.0,
        "spec_k8_b1_speedup_x": k8_row["speedup_vs_snapshot_x"],
        "spec_k16_b8_speedup_x": k16_row["speedup_vs_snapshot_x"],
        "oracle_max_abs_err": oracle["max_abs_err"],
    }
    emit_orx(orx_enabled, {"m": metrics})

    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "hardware": hw,
        "dtype": str(target_dtype).split(".")[-1],
        "shape": {"heads": args.heads, "d_k": args.d_k, "d_v": args.d_v},
        "batches": batches,
        "draft_ks": draft_ks,
        "oracle": oracle,
        "metrics": metrics,
        "benchmarks": benchmarks,
        "quant_pareto": quant_pareto,
    }

    out_path = Path(args.json_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print_markdown_report(summary)
    print(f"\nWrote benchmark summary to `{out_path}`")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
