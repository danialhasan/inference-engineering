"""RT-07 Stage 2A-v2: Live A100 Verification of Optimized SafeApplyRouter Hot Path.

Measures the exact same B=64, seq=512, 5D GQA decode workload from Stage 2 Core B
after replacing per-call sorted(axes.items()) + eager DispatchReceipt dataclass
allocation with pre-indexed tuple lookup + lazy flat-tuple receipt logging in
flashinfer_silicon_gate/router_fix.py. Preserves v1 receipt verbatim for full
before/after engineering transparency.
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import sys
import tempfile
import time
from pathlib import Path

import torch

SCRIPTS_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPTS_DIR.parent
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(ROOT_DIR))

from common_audit import _require_real_cuda, measure_empirical_hbm_gbps, utc_now, write_json_receipt
from flashinfer_silicon_gate import SafeApplyRouter, build_safe_apply_table, make_noncontiguous_view
from flashinfer_silicon_gate.probes import measure_interleaved_abba_ms
from stage1b_canary_far_frr import GOLD_GQA_DECODE_TRITON


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    t0 = time.perf_counter()
    hw = _require_real_cuda()
    hbm_gbps = measure_empirical_hbm_gbps()
    hw["empirical_hbm_copy_gbps"] = round(hbm_gbps, 2)

    tmpdir = Path(tempfile.mkdtemp(prefix="rt07_router_v2_"))
    p = tmpdir / "g01_mod.py"
    p.write_text(GOLD_GQA_DECODE_TRITON)
    spec = importlib.util.spec_from_file_location("g01_mod", str(p))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fn_g_gqa = mod.run

    torch.manual_seed(101)
    q_p = torch.randn(64, 32, 128, dtype=torch.bfloat16, device="cuda")
    k_p = torch.randn(32768, 1, 8, 128, dtype=torch.bfloat16, device="cuda")
    v_p = torch.randn(32768, 1, 8, 128, dtype=torch.bfloat16, device="cuda")
    k_p5, v_p5 = make_noncontiguous_view(k_p, v_p, "5d_nhd")
    ip_p = torch.arange(0, 32769, 512, dtype=torch.int32, device="cuda")
    ix_p = torch.arange(32768, dtype=torch.int32, device="cuda")
    args_p5 = (q_p, k_p5, v_p5, ip_p, ix_p, 1.0 / math.sqrt(128.0))
    defn_name = "gqa_paged_decode_h32_kv8_d128_ps1"
    ax_p = {"batch_size": 64, "num_pages": 32768, "len_indptr": 65, "num_kv_indices": 32768}

    tbl_p = build_safe_apply_table(
        {defn_name: [{"solution": "G01_safe", "status": "PASSED", "hardware": hw["gpu_name"], "axes": ax_p, "max_abs": 0.0, "max_rel": 0.0, "speedup": 100.0}]},
        target_hardware=hw["gpu_name"],
    )
    rt_p_off = SafeApplyRouter(tbl_p, {"G01_safe": fn_g_gqa}, emit_receipts=False)
    rt_p_on = SafeApplyRouter(tbl_p, {"G01_safe": fn_g_gqa}, emit_receipts=True, capture_layer_b_profiler=False)

    # Warmup JIT cleanly
    _ = fn_g_gqa(*args_p5)
    _ = rt_p_off.dispatch(defn_name, ax_p, args_p5, fn_g_gqa)
    _ = rt_p_on.dispatch(defn_name, ax_p, args_p5, fn_g_gqa)
    torch.cuda.synchronize()
    rt_p_on._raw_receipts.clear()
    rt_p_on._materialized_receipts.clear()

    abba_direct_vs_off = measure_interleaved_abba_ms(
        fn_g_gqa, args_p5,
        lambda *a: rt_p_off.dispatch(defn_name, ax_p, a, fn_g_gqa), args_p5,
        warmup=4, rounds=10, iters_per_slot=5, l2_flush_mb=128,
    )
    abba_direct_vs_on = measure_interleaved_abba_ms(
        fn_g_gqa, args_p5,
        lambda *a: rt_p_on.dispatch(defn_name, ax_p, a, fn_g_gqa), args_p5,
        warmup=4, rounds=10, iters_per_slot=5, l2_flush_mb=128,
    )

    n_receipts = len(rt_p_on.receipts)
    all_hits = all(r.table_hit and not r.fallback_invoked and r.selected_solution == "G01_safe" for r in rt_p_on.receipts)
    active_kv_bytes = 2 * 32768 * 8 * 128 * 2
    g01_direct_gbps = (active_kv_bytes / 1e9) / (abba_direct_vs_off["median_a_ms"] / 1e3)
    preserved_pct_off = round(100.0 * (abba_direct_vs_off["median_a_ms"] / abba_direct_vs_off["median_b_ms"]), 2)
    overhead_pct_on = round(100.0 * (abba_direct_vs_on["median_b_ms"] - abba_direct_vs_on["median_a_ms"]) / abba_direct_vs_on["median_a_ms"], 3)

    receipt = {
        "stage": "stage2_router_v2_hotpath_overhead_verification",
        "timestamp_utc": utc_now(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "hardware": hw,
        "optimization_applied": "Pre-indexed tuple lookup per definition + lazy flat-tuple receipt ring in SafeApplyRouter (router_fix.py)",
        "workload_b64_seq512_5d": {
            "active_kv_bytes": active_kv_bytes,
            "empirical_hbm_gbps": round(hbm_gbps, 2),
            "abba_direct_vs_router_off": abba_direct_vs_off,
            "abba_direct_vs_router_on": abba_direct_vs_on,
            "g01_direct_achieved_gbps": round(g01_direct_gbps, 2),
            "preserved_roofline_speedup_pct_router_off": preserved_pct_off,
            "live_dispatch_overhead_pct_receipts_on": overhead_pct_on,
            "materialized_receipt_count": n_receipts,
            "all_receipts_verified_hit": all_hits,
            "passes_stage2_overhead_gate": bool(preserved_pct_off >= 95.0 and overhead_pct_on <= 2.0 and all_hits and n_receipts >= 50),
        },
    }
    write_json_receipt(Path(args.out_json), receipt)
    print(
        f"[router-v2] DONE: direct={abba_direct_vs_off['median_a_ms']:.5f}ms vs off={abba_direct_vs_off['median_b_ms']:.5f}ms "
        f"(preserved={preserved_pct_off}%); direct={abba_direct_vs_on['median_a_ms']:.5f}ms vs on={abba_direct_vs_on['median_b_ms']:.5f}ms "
        f"(overhead_on={overhead_pct_on}%, receipts={n_receipts}, all_hits={all_hits}, pass={receipt['workload_b64_seq512_5d']['passes_stage2_overhead_gate']})",
        flush=True,
    )


if __name__ == "__main__":
    main()
