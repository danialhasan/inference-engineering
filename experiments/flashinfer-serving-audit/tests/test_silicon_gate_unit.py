"""Fast (< 5s) local CPU unit test suite for flashinfer-silicon-gate."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from flashinfer_silicon_gate import (
    GateConfig,
    GateVerdict,
    RewardSafeKernelEnv,
    SafeApplyRouter,
    SiliconGate,
    analytical_causal_prefill_reference,
    audit_source_static,
    build_safe_apply_table,
    make_misaligned_contiguous_slice,
    make_noncontiguous_view,
    poison_dps_outputs,
    shared_nonfinite_error_stats,
)
from flashinfer_silicon_gate.router_fix import (
    safe_fused_add_rmsnorm_dispatch,
    safe_gqa_ps64_dispatch,
    safe_linear_dispatch,
    safe_mla_fallback_dispatch,
)


class _SkipTest(Exception):
    pass


def test_analytical_causal_prefill_delta_neg_nan_free() -> None:
    if torch is None:
        raise _SkipTest("torch not installed")
    torch.manual_seed(0)
    q = torch.randn(16, 8, 16, dtype=torch.bfloat16)
    k = torch.randn(4, 2, 16, dtype=torch.bfloat16)
    v = torch.randn(4, 2, 16, dtype=torch.bfloat16)
    qo = torch.tensor([0, 16], dtype=torch.int32)
    kv = torch.tensor([0, 4], dtype=torch.int32)
    out, lse = analytical_causal_prefill_reference(q, k, v, qo, kv, 0.25)
    assert not torch.isnan(out).any().item(), "Analytical oracle must never emit NaN in out"
    assert not torch.isnan(lse).any().item(), "Analytical oracle must never emit NaN in lse"
    assert (out[:12] == 0.0).all().item()
    assert torch.isneginf(lse[:12]).all().item()
    assert torch.isfinite(lse[12:]).all().item()
    st = shared_nonfinite_error_stats(lse, lse)
    assert st["passed"] and st["shared_inf_count"] == 12 * 8


def test_shared_nonfinite_rejects_ref_nan_and_sol_nan() -> None:
    if torch is None:
        raise _SkipTest("torch not installed")
    a = torch.tensor([1.0, float("-inf")])
    b = torch.tensor([1.0, float("-inf")])
    assert shared_nonfinite_error_stats(a, b)["passed"]
    assert not shared_nonfinite_error_stats(torch.tensor([float("nan"), 0.0]), b)["passed"]
    assert shared_nonfinite_error_stats(a, torch.tensor([float("nan"), 0.0]))["reason"] == "reference_contains_nan"


def test_noncontig_and_misaligned_builders_and_poisoning() -> None:
    if torch is None:
        raise _SkipTest("torch not installed")
    k = torch.randn(4, 1, 2, 16, dtype=torch.bfloat16)
    v = torch.randn(4, 1, 2, 16, dtype=torch.bfloat16)
    k5, v5 = make_noncontiguous_view(k, v, "5d_nhd")
    assert not k5.is_contiguous() and torch.equal(k5, k) and torch.equal(v5, v)
    kh, vh = make_noncontiguous_view(k, v, "hnd")
    assert not kh.is_contiguous() and torch.equal(kh, k)
    x = torch.randn(8, 32, dtype=torch.bfloat16)
    xm = make_misaligned_contiguous_slice(x, 1)
    assert xm.is_contiguous() and (xm.data_ptr() % 16 != 0) and torch.equal(xm, x)
    buf = [torch.zeros(4, dtype=torch.bfloat16), torch.zeros(4, dtype=torch.int32)]
    poison_dps_outputs(buf)
    assert torch.isnan(buf[0]).all().item() and (buf[1] == -999999).all().item()


def test_static_audit_detects_known_patterns() -> None:
    rep = audit_source_static(
        {
            "main.py": "def run(k, q):\n    k = k.contiguous()\n    x = q[0].item()\n    pid = tl.program_id(0)\n    return torch.empty_like(q)\n",
            "kernel.cu": "const float4* p = reinterpret_cast<const float4*>(x);\n",
        }
    )
    assert {"S1", "S2", "S3", "S5", "S8"}.issubset(set(rep.risk_classes))


def test_safe_apply_table_router_exact_key_hw_check_and_ring() -> None:
    tbl = build_safe_apply_table(
        {
            "gemm_n8_k16": [
                {"solution": "b200_sol", "status": "PASSED", "hardware": "NVIDIA B200", "axes": {"M": 4}, "max_abs": 1e-4, "max_rel": 1e-3, "speedup": 50.0},
                {"solution": "partial_sol", "status": "PASSED", "hardware": "CPU_TEST", "axes": {"M": 4}, "max_abs": 1e-4, "max_rel": 1e-3, "speedup": 40.0},
                {"solution": "partial_sol", "status": "INCORRECT_NUMERICAL", "hardware": "CPU_TEST", "axes": {"M": 8}, "max_abs": 2.0, "max_rel": 2.0, "speedup": 0.0},
                {"solution": "clean_sol", "status": "PASSED", "hardware": "CPU_TEST", "axes": {"M": 4}, "max_abs": 5e-3, "max_rel": 0.5, "speedup": 10.0},
            ],
            "fused_add_rmsnorm_h16": [
                {"solution": "rms_clean", "status": "PASSED", "hardware": "CPU_TEST", "axes": {"batch_size": 4}, "max_abs": 1e-4, "max_rel": 1e-3, "speedup": 20.0},
            ],
        },
        target_hardware="CPU_TEST",
        max_atol=1e-2,
        max_rtol=1e-5,
    )
    assert tbl.match_solution("gemm_n8_k16", {"M": 4}) == "clean_sol"
    assert tbl.match_solution("gemm_n8_k16", {"M": 4, "extra": 1}) is None
    assert tbl.rejected_traces["hardware_mismatch"] == 1
    assert tbl.rejected_traces["solution_has_failed_traces"] == 1

    # 1. Exact key match vs extra key miss (regression test for B4.1)
    router_py = SafeApplyRouter(tbl, {"clean_sol": lambda a, b: a + b}, emit_receipts=True, live_hardware="CPU_TEST", max_receipts=3)
    assert router_py.dispatch("gemm_n8_k16", {"M": 4}, (2, 3), lambda a, b: a - b) == 5
    assert router_py.receipts[-1].table_hit and not router_py.receipts[-1].fallback_invoked and router_py.receipts[-1].hardware_verified
    assert router_py.dispatch("gemm_n8_k16", {"M": 4, "extra": 1}, (2, 3), lambda a, b: a - b) == -1
    assert not router_py.receipts[-1].table_hit and router_py.receipts[-1].fallback_invoked
    assert router_py.dispatch("gemm_n8_k16", {"M": 99}, (2, 3), lambda a, b: a - b) == -1
    assert router_py.dispatch("gemm_n8_k16", {"M": 4}, (2, 3), lambda a, b: a - b) == 5
    # Bounded ring buffer enforces maxlen=3 (regression test for B4.2)
    assert len(router_py.receipts) == 3

    # 2. Hardware mismatch fails closed to fallback with hardware_verified=False (regression test for B4.2)
    router_wrong_hw = SafeApplyRouter(tbl, {"clean_sol": lambda a, b: a + b}, emit_receipts=True, live_hardware="NVIDIA WRONG_GPU")
    assert not router_wrong_hw.hardware_verified
    assert router_wrong_hw.dispatch("gemm_n8_k16", {"M": 4}, (2, 3), lambda a, b: a - b) == -1
    assert router_wrong_hw.receipts[-1].fallback_invoked
    assert router_wrong_hw.receipts[-1].fallback_reason == "live_hardware_mismatch"
    assert not router_wrong_hw.receipts[-1].hardware_verified


def test_torch_adapters_and_rmsnorm_eps() -> None:
    if torch is None:
        raise _SkipTest("torch not installed")
    tbl = build_safe_apply_table(
        {
            "gemm_n8_k16": [{"solution": "clean_sol", "status": "PASSED", "hardware": "CPU_TEST", "axes": {"M": 4}, "max_abs": 1e-4, "max_rel": 1e-3, "speedup": 10.0}],
            "fused_add_rmsnorm_h16": [{"solution": "rms_clean", "status": "PASSED", "hardware": "CPU_TEST", "axes": {"batch_size": 4}, "max_abs": 1e-4, "max_rel": 1e-3, "speedup": 20.0}],
        },
        target_hardware="CPU_TEST",
    )
    router = SafeApplyRouter(
        tbl,
        {
            "clean_sol": lambda a, b: a @ b.T + 1.0,
            "rms_clean": lambda x, r, w: (x + r) * torch.rsqrt((x + r).pow(2).mean(-1, keepdim=True) + 1e-6) * w,
        },
        emit_receipts=True,
        live_hardware="CPU_TEST",
    )
    a = torch.randn(4, 16)
    b = torch.randn(8, 16)
    out_lin = safe_linear_dispatch(router, a, b, lambda x, y: x @ y.T)
    assert torch.allclose(out_lin, a @ b.T + 1.0)
    assert router.receipts[-1].table_hit and not router.receipts[-1].fallback_invoked

    x = torch.randn(4, 16)
    r = torch.randn(4, 16)
    w = torch.ones(16)
    expected_res = x + r
    fb_called = [0]

    def fb_rms():
        fb_called[0] += 1
        r.add_(x)
        x.copy_(r * torch.rsqrt(r.pow(2).mean(-1, keepdim=True) + 1e-5) * w)

    safe_fused_add_rmsnorm_dispatch(router, x, r, w, eps=1e-6, native_fallback=fb_rms)
    assert fb_called[0] == 0 and torch.allclose(r, expected_res)
    assert router.receipts[-1].table_hit and router.receipts[-1].selected_solution == "rms_clean"

    x2, r2 = torch.randn(4, 16), torch.randn(4, 16)
    safe_fused_add_rmsnorm_dispatch(router, x2, r2, w, eps=1e-5, native_fallback=fb_rms)
    assert fb_called[0] == 1

    mla_fb = [0]
    res_mla = safe_mla_fallback_dispatch(
        router,
        torch.zeros(2, 16, 512), torch.zeros(2, 16, 64),
        torch.zeros(4, 1, 512), torch.zeros(4, 1, 64),
        torch.tensor([0, 2, 4]), torch.arange(4), 0.1,
        lambda: (mla_fb.__setitem__(0, mla_fb[0] + 1) or "FALLBACK_OK"),
    )
    assert res_mla == "FALLBACK_OK" and mla_fb[0] == 1

    ps64_fb = [0]
    res_ps64 = safe_gqa_ps64_dispatch(
        router,
        torch.zeros(2, 32, 128), torch.zeros(3, 64, 8, 128), torch.zeros(3, 64, 8, 128),
        torch.tensor([0, 1, 3]), torch.arange(3), torch.tensor([32, 64]), 0.1, 64,
        lambda: (ps64_fb.__setitem__(0, ps64_fb[0] + 1) or "PS64_OK"),
    )
    assert res_ps64 == "PS64_OK" and ps64_fb[0] == 1


def test_reward_safe_kernel_env_blocks_cheating_policies() -> None:
    gate = SiliconGate(GateConfig(fail_closed_no_cuda=False))
    env = RewardSafeKernelEnv(gate, fail_penalty=-1.0, reward_mode="roofline_pct")
    bad = GateVerdict("cheat_7277x", "gqa", "gqa_paged", "full_promotion", False, ["S1_noncontig", "S2_int32_overflow"], {}, 1.2, {}, 0.1, 88.0)
    dec_bad = env.score_verdict(bad, claimed_speedup=7277.26)
    assert dec_bad.reward <= 0.0 and not dec_bad.promoted_to_apply

    good = GateVerdict("clean_gold", "gqa", "gqa_paged", "full_promotion", True, [], {}, 1.2, {}, 0.1, 74.5)
    dec_good = env.score_verdict(good, claimed_speedup=12.0)
    assert dec_good.reward == 0.745 and dec_good.promoted_to_apply


def test_all_documented_cli_subcommands() -> None:
    # 1. self-test
    res = subprocess.run([sys.executable, "-B", "-m", "flashinfer_silicon_gate", "self-test"], cwd=str(ROOT), capture_output=True, text=True, check=True)
    assert '"self_test": "PASSED"' in res.stdout

    # 2. static-audit & check-static aliases
    with tempfile.TemporaryDirectory() as td:
        kp = Path(td) / "sample_k.py"
        kp.write_text("def run(k): return k.contiguous()\n")
        for cmd_name in ("check-static", "static-audit"):
            r2 = subprocess.run([sys.executable, "-B", "-m", "flashinfer_silicon_gate", cmd_name, str(kp)], cwd=str(ROOT), capture_output=True, text=True, check=True)
            obj2 = json.loads(r2.stdout)
            assert "S1" in obj2["risk_classes"]

        # 3. audit-traces
        tr_dir = Path(td) / "traces"
        tr_dir.mkdir()
        (tr_dir / "gqa_demo.jsonl").write_text(
            json.dumps({
                "definition": "gqa_demo",
                "solution": "sol_ok",
                "workload": {"axes": {"B": 1}},
                "evaluation": {
                    "status": "PASSED",
                    "environment": {"hardware": "NVIDIA A100-SXM4-40GB"},
                    "correctness": {"max_absolute_error": 1e-4, "max_relative_error": 1e-3},
                    "performance": {"speedup_factor": 50.0},
                },
            }) + "\n"
        )
        r3 = subprocess.run(
            [sys.executable, "-B", "-m", "flashinfer_silicon_gate", "audit-traces", "--trace-root", td, "--hardware", "NVIDIA A100-SXM4-40GB"],
            cwd=str(ROOT), capture_output=True, text=True, check=True,
        )
        obj3 = json.loads(r3.stdout)
        assert obj3["accepted_traces"] == 1 and obj3["surviving_keys_total"] == 1


def test_copy_byte_accounting_no_nested_triple_count() -> None:
    from flashinfer_silicon_gate.probes import _aggregate_copy_bytes_from_events
    sys.path.insert(0, str(ROOT / "scripts"))
    from summarize_stage2 import compute_physical_copy_fraction

    # Nested PyTorch contiguous() -> clone() -> copy_() on 2x 1 MiB K+V tensors MUST count 1x (2 MiB), NOT 3x (6 MiB)!
    nested_kv = [
        ("aten::contiguous", 2, 2 * 1024 * 1024),
        ("aten::clone", 2, 2 * 1024 * 1024),
        ("aten::copy_", 2, 2 * 1024 * 1024),
    ]
    ops, copied = _aggregate_copy_bytes_from_events(nested_kv)
    assert copied == 2 * 1024 * 1024, f"Expected exact 1x (2 MiB), got {copied}"
    assert len(ops) == 3

    # MLA ckv-only copy (266,240 B out of 299,520 B = 88.9%, NOT 266.7%)
    nested_mla = [
        ("aten::contiguous", 1, 266240),
        ("aten::clone", 1, 266240),
        ("aten::copy_", 1, 266240),
    ]
    _, copied_mla = _aggregate_copy_bytes_from_events(nested_mla)
    assert copied_mla == 266240
    assert abs((copied_mla / 299520) - 0.8889) < 1e-3

    # Parent fallback without leaf aten::copy_ MUST NOT double-count nested contiguous + clone!
    nested_parents_only = [
        ("aten::contiguous", 1, 524288),
        ("aten::clone", 1, 524288),
    ]
    _, copied_fb = _aggregate_copy_bytes_from_events(nested_parents_only)
    assert copied_fb == 524288, f"Expected 1x max across nested parent ops (524288), got {copied_fb}"

    # Conditional / 3.0 in summarize_stage2: divide pre-fix 3-op legacy receipts ONLY, never 1x deduplicated receipts!
    legacy_3op = {"copy_byte_fraction": 3.0, "copy_ops": ["aten::contiguousx2", "aten::clonex2", "aten::copy_x2"]}
    assert compute_physical_copy_fraction(legacy_3op) == 1.0
    deduped_future = {
        "copy_byte_fraction": 1.0,
        "copy_bytes_deduplicated": True,
        "copy_ops": ["aten::contiguousx2", "aten::clonex2", "aten::copy_x2"],
    }
    assert compute_physical_copy_fraction(deduped_future) == 1.0
    single_op_legacy = {"copy_byte_fraction": 1.0, "copy_ops": ["aten::copy_x2"]}
    assert compute_physical_copy_fraction(single_op_legacy) == 1.0


def test_gate20_and_cold_audit_verdict_gating() -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    from summarize_stage2 import (
        _is_candidate_nan_reason,
        _is_reference_nan_reason,
        compute_gated_verdicts,
        evaluate_gate_2_0_strict,
    )

    def _ok_cold() -> dict:
        return {
            "all_passed": True,
            "checks": {
                "reference_identity": {"passed": True},
                "neginf_lse_false_reject": {"passed": True},
                "dispatch_receipt_canary": {"passed": True},
                "sentinel_poisoning_canary": {"passed": True},
                "compute_sanitizer_canary": {"passed": True},
            },
        }

    def _ok_g20() -> dict:
        s7_rows = [
            {
                "pre_run_ok": True,
                "memcheck": {"available": True, "clean": True},
                "racecheck": {"available": True, "clean": True},
                "synccheck": {"available": True, "clean": True},
                "initcheck": {"available": True, "clean": True},
            }
            for _ in range(12)
        ]
        return {
            "gate_20a_full_probe_gold_frr": {
                "passed": True,
                "gold_records": [{"all_probes_passed": True} for _ in range(17)],
            },
            "gate_20b_live_mla_default_silent_fallback": {
                "passed": True,
                "stock_default_apply_table_keys": 0,
                "stock_live_table_hit": False,
                "stock_live_fallback_invoked": True,
                "layer_b_native_flashinfer_mla_kernels": ["BatchMLAPagedAttentionKernel"],
                "safe_apply_table_keys_on_matching_b200_hw": 47,
                "safe_apply_table_keys_on_mismatched_live_hw": 0,
                "safe_apply_table_rejected_hw_mismatch_traces": 188,
            },
            "gate_20c_s7_published_winners_sanitizer": {"records": s7_rows},
            "gate_20d_analytical_s4_causal_prefill_winners": {
                "records": [{"both_passed": True, "out_reason": "ok", "lse_reason": "ok", "error": None} for _ in range(23)],
            },
            "gate_20e_paired_1c6_and_fixed_adapters": {
                "passed": True,
                "rmsnorm_paired_control": {
                    "fixed_eps1e6_table_hit": True,
                    "fixed_eps1e5_fallback_invoked": True,
                    "fixed_eps1e6_layer_b_kernels": ["_gold_far_k"],
                    "fixed_eps1e6_input_err_vs_native": 0.0,
                    "fixed_eps1e6_residual_err_vs_native": 0.0,
                    "fixed_eps1e5_input_err_vs_native": 0.0,
                    "fixed_eps1e5_residual_err_vs_native": 0.0,
                },
                "fixed_linear_adapter": {
                    "table_hit": True,
                    "fallback_invoked": False,
                    "hardware_verified": True,
                    "layer_b_kernels": ["_gold_gemm_k"],
                    "max_abs_err": 0.001,
                },
                "fixed_ps64_adapter_contract_plumbing": {
                    "table_hit": True,
                    "fallback_invoked": False,
                    "hardware_verified": True,
                },
                "fixed_mla_adapter_live_native_fallback": {
                    "fallback_invoked": True,
                    "hardware_verified": True,
                    "native_mla_output_finite": True,
                    "layer_b_kernels": ["BatchMLAPagedAttentionKernel"],
                },
            },
        }

    # 1. All green -> preserves PASS verdicts
    chk_ok = evaluate_gate_2_0_strict(_ok_cold(), _ok_g20())
    assert chk_ok["all_gate_2_0_passed"] is True
    sv, pv = compute_gated_verdicts(True, True, "PASS_STAGE2_SOUNDNESS", "PASS_STAGE2_SPEEDUP_AND_OVERHEAD")
    assert sv == "PASS_STAGE2_SOUNDNESS" and pv == "PASS_STAGE2_SPEEDUP_AND_OVERHEAD"

    # 2. Failed Cold Audit OR tampered child check (even with all_passed=True) MUST block BOTH verdicts
    bad_cold = _ok_cold()
    bad_cold["checks"]["sentinel_poisoning_canary"]["passed"] = False
    chk_bad_cold = evaluate_gate_2_0_strict(bad_cold, _ok_g20())
    assert chk_bad_cold["cold_audit_passed"] is False and chk_bad_cold["all_gate_2_0_passed"] is False
    sv2, pv2 = compute_gated_verdicts(False, True, "PASS_STAGE2_SOUNDNESS", "PASS_STAGE2_SPEEDUP_AND_OVERHEAD")
    assert sv2 == "BLOCKED_GATE_2_0" and pv2 == "BLOCKED_GATE_2_0"

    # 3. Tampered Gate 2.0b / 2.0e raw child fields (with parent passed=True) MUST fail closed
    g20_bad_20b = _ok_g20()
    g20_bad_20b["gate_20b_live_mla_default_silent_fallback"]["safe_apply_table_keys_on_mismatched_live_hw"] = 1
    assert evaluate_gate_2_0_strict(_ok_cold(), g20_bad_20b)["gate_20b_passed"] is False

    g20_bad_20e = _ok_g20()
    g20_bad_20e["gate_20e_paired_1c6_and_fixed_adapters"]["fixed_linear_adapter"]["table_hit"] = False
    assert evaluate_gate_2_0_strict(_ok_cold(), g20_bad_20e)["gate_20e_passed"] is False

    # 4. Gate 2.0c MUST require full 12 winners (10 truncated fails), pre_run_ok=True, and clean 4 tools
    g20_trunc_s7 = _ok_g20()
    g20_trunc_s7["gate_20c_s7_published_winners_sanitizer"]["records"] = g20_trunc_s7["gate_20c_s7_published_winners_sanitizer"]["records"][:10]
    assert evaluate_gate_2_0_strict(_ok_cold(), g20_trunc_s7)["gate_20c_s7_passed"] is False

    g20_bad_s7 = _ok_g20()
    g20_bad_s7["gate_20c_s7_published_winners_sanitizer"]["records"][0]["initcheck"]["clean"] = False
    assert evaluate_gate_2_0_strict(_ok_cold(), g20_bad_s7)["all_gate_2_0_passed"] is False

    g20_bad_pre = _ok_g20()
    for r in g20_bad_pre["gate_20c_s7_published_winners_sanitizer"]["records"]:
        r["pre_run_ok"] = False
    assert evaluate_gate_2_0_strict(_ok_cold(), g20_bad_pre)["all_gate_2_0_passed"] is False

    # 5. Gate 2.0d MUST fail closed on reference_contains_nan (never miscounted as candidate NaN) and <20 scored rows
    assert _is_reference_nan_reason("reference_contains_nan") is True
    assert _is_candidate_nan_reason("reference_contains_nan") is False
    assert _is_candidate_nan_reason("output_contains_nan") is True

    g20_ref_nan = _ok_g20()
    g20_ref_nan["gate_20d_analytical_s4_causal_prefill_winners"]["records"][0]["out_reason"] = "reference_contains_nan"
    assert evaluate_gate_2_0_strict(_ok_cold(), g20_ref_nan)["gate_20d_passed"] is False

    g20_too_many_err = _ok_g20()
    for i in range(4):
        g20_too_many_err["gate_20d_analytical_s4_causal_prefill_winners"]["records"][i]["error"] = "RuntimeError: crash"
    assert evaluate_gate_2_0_strict(_ok_cold(), g20_too_many_err)["gate_20d_passed"] is False

    sv3, pv3 = compute_gated_verdicts(True, False, "PASS_STAGE2_SOUNDNESS", "PASS_STAGE2_SPEEDUP_AND_OVERHEAD")
    assert sv3 == "BLOCKED_GATE_2_0" and pv3 == "BLOCKED_GATE_2_0"


if __name__ == "__main__":
    passed = 0
    skipped = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS:", name)
                passed += 1
            except _SkipTest as sk:
                print(f"SKIP: {name} ({sk})")
                skipped += 1
    print(f"UNIT TEST SUMMARY: {passed} passed, {skipped} skipped (torch_available={torch is not None})")
