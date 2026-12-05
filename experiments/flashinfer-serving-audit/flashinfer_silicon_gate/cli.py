"""Command-line interface for flashinfer-silicon-gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

from .oracle import analytical_causal_prefill_reference, shared_nonfinite_error_stats
from .probes import GateConfig, GateVerdict, SiliconGate
from .reward_env import RewardSafeKernelEnv
from .router_fix import SafeApplyRouter, build_safe_apply_table
from .static_checks import audit_source_static


def _cmd_check_static(args: argparse.Namespace) -> int:
    sources: Dict[str, str] = {}
    for p_str in args.files:
        p = Path(p_str)
        sources[str(p)] = p.read_text()
    rep = audit_source_static(sources)
    print(json.dumps(rep.to_dict(), indent=2))
    return 0


def _cmd_audit_traces(args: argparse.Namespace) -> int:
    root = Path(args.trace_root)
    traces_dir = root / "traces" if (root / "traces").is_dir() else root
    traces_by_def: Dict[str, List[Dict[str, Any]]] = {}
    files_scanned = 0
    for jf in sorted(traces_dir.rglob("*.jsonl")):
        files_scanned += 1
        for ln in jf.read_text(encoding="utf-8", errors="replace").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                rec = json.loads(ln)
            except Exception:
                continue
            ev = rec.get("evaluation")
            sol = rec.get("solution")
            dn = rec.get("definition") or jf.stem
            if not ev or not sol:
                continue
            corr = ev.get("correctness") or {}
            perf = ev.get("performance") or {}
            env = ev.get("environment") or {}
            wl = rec.get("workload") or {}
            traces_by_def.setdefault(dn, []).append(
                {
                    "solution": sol,
                    "status": ev.get("status", "UNKNOWN"),
                    "hardware": env.get("hardware", "UNKNOWN"),
                    "axes": wl.get("axes") or {},
                    "max_abs": corr.get("max_absolute_error", float("inf")),
                    "max_rel": corr.get("max_relative_error", float("inf")),
                    "speedup": perf.get("speedup_factor", 0.0),
                }
            )
    tbl = build_safe_apply_table(
        traces_by_def,
        target_hardware=args.hardware,
        max_atol=args.max_atol,
        max_rtol=args.max_rtol,
    )
    out = {
        "trace_root": str(root),
        "files_scanned": files_scanned,
        "definitions_scanned": len(traces_by_def),
        "target_hardware": args.hardware,
        "accepted_traces": tbl.accepted_traces,
        "rejected_traces": tbl.rejected_traces,
        "definitions_with_survivors": len(tbl.index),
        "surviving_keys_total": sum(len(v) for v in tbl.index.values()),
    }
    print(json.dumps(out, indent=2))
    return 0


def _cmd_self_test(_args: argparse.Namespace) -> int:
    checks = 0
    if torch is not None:
        q = torch.randn(8, 4, 16, dtype=torch.float32)
        k = torch.randn(3, 2, 16, dtype=torch.float32)
        v = torch.randn(3, 2, 16, dtype=torch.float32)
        qo = torch.tensor([0, 8], dtype=torch.int32)
        kv = torch.tensor([0, 3], dtype=torch.int32)
        o, lse = analytical_causal_prefill_reference(q, k, v, qo, kv, 0.25)
        assert not torch.isnan(o).any().item()
        assert not torch.isnan(lse).any().item()
        assert torch.isneginf(lse[:5]).all().item()
        assert (o[:5] == 0.0).all().item()
        st = shared_nonfinite_error_stats(lse, lse)
        assert st["passed"] and st["shared_inf_count"] == 20
        checks += 1

    tbl = build_safe_apply_table(
        {
            "gqa_test": [
                {"solution": "b200_fast", "status": "PASSED", "hardware": "NVIDIA B200", "axes": {"B": 1}, "max_abs": 1e-3, "max_rel": 1e-2, "speedup": 5000.0},
                {"solution": "a100_partial", "status": "PASSED", "hardware": "NVIDIA A100", "axes": {"B": 1}, "max_abs": 1e-3, "max_rel": 1e-2, "speedup": 900.0},
                {"solution": "a100_partial", "status": "INCORRECT_NUMERICAL", "hardware": "NVIDIA A100", "axes": {"B": 2}, "max_abs": 1.0, "max_rel": 1.0, "speedup": 0.0},
                {"solution": "a100_clean", "status": "PASSED", "hardware": "NVIDIA A100", "axes": {"B": 1}, "max_abs": 1e-3, "max_rel": 0.005, "speedup": 300.0},
            ]
        },
        target_hardware="NVIDIA A100",
    )
    assert tbl.match_solution("gqa_test", {"B": 1}) == "a100_clean"
    assert tbl.def_best.get("gqa_test") == "a100_clean"
    rt = SafeApplyRouter(tbl, {"a100_clean": lambda x: x + 1}, live_hardware="NVIDIA A100", emit_receipts=True)
    assert rt.dispatch("gqa_test", {"B": 1}, (4,), lambda x: x - 1) == 5
    assert rt.dispatch("gqa_test", {"B": 1, "extra": 9}, (4,), lambda x: x - 1) == 3  # extra key misses!
    checks += 1

    env = RewardSafeKernelEnv(SiliconGate(GateConfig(fail_closed_no_cuda=False)), fail_penalty=0.0)
    bad_v = GateVerdict("opus_4080e2", "gqa", "gqa_paged", "fast_ci", False, ["S1_noncontig"], {}, 0.1, {})
    dec = env.score_verdict(bad_v, claimed_speedup=7277.26)
    assert dec.reward <= 0.0 and not dec.promoted_to_apply
    checks += 1

    print(json.dumps({"self_test": "PASSED", "checks": checks, "torch_available": torch is not None}, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="flashinfer-silicon-gate")
    sub = parser.add_subparsers(dest="cmd", required=True)

    for alias in ("check-static", "static-audit"):
        p_st = sub.add_parser(alias, help="Run fast <10ms static advisory audit on source files")
        p_st.add_argument("files", nargs="+")
        p_st.set_defaults(func=_cmd_check_static)

    p_tr = sub.add_parser("audit-traces", help="Audit FlashInfer-Bench JSONL traces with hardware-pinned SafeApplyTable")
    p_tr.add_argument("--trace-root", required=True)
    p_tr.add_argument("--hardware", required=True)
    p_tr.add_argument("--max-atol", type=float, default=1e-2)
    p_tr.add_argument("--max-rtol", type=float, default=1e-2)
    p_tr.set_defaults(func=_cmd_audit_traces)

    p_t = sub.add_parser("self-test", help="Run deterministic CPU self-test (<1s)")
    p_t.set_defaults(func=_cmd_self_test)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
