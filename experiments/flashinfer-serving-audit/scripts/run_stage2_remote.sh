#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="${1:-/content/rt07_work}"
TRACE_ROOT="${2:-/content/flashinfer-trace-valid}"
OUT_DIR="${3:-/content/rt07_s2_out}"
REPROBE_JSON="${4:-$REPO_DIR/results/stage2_a100_sm80/stage2_gpu_reprobe_receipt.json}"
STAGE2B_DIR="${5:-$REPO_DIR/results/stage2b_dec2026_frontier}"

mkdir -p "$OUT_DIR"
echo "=== RT-07 Stage 2A + 2B Live Silicon Run Started: $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv

echo "--- [Step 0] flashinfer-silicon-gate Full PyTorch Unit Tests & CLI Checks ---"
PYTHONPATH="$REPO_DIR" python3 -u "$REPO_DIR/tests/test_silicon_gate_unit.py" | tee "$OUT_DIR/unit_tests.log"
PYTHONPATH="$REPO_DIR" python3 -u -m flashinfer_silicon_gate self-test | tee "$OUT_DIR/cli_selftest.log"
PYTHONPATH="$REPO_DIR" python3 -u -m flashinfer_silicon_gate audit-traces \
  --trace-root "$TRACE_ROOT" --hardware "NVIDIA A100-SXM4-40GB" | tee "$OUT_DIR/cli_audit_traces.log"

echo "--- [Gate 2.0c] Updated Cold Instrument Audit (finite-zero + planted Triton DPS + synccheck) ---"
PYTHONPATH="$REPO_DIR:$REPO_DIR/scripts" python3 -u "$REPO_DIR/scripts/stage1_cold_audit.py" \
  --trace-root "$TRACE_ROOT" \
  --out "$OUT_DIR/stage2_cold_audit_receipt.json"

echo "--- [Gate 2.0a/b/c/d/e + Stage 2A Core] SiliconGate Live Evaluation ---"
PYTHONPATH="$REPO_DIR:$REPO_DIR/scripts" python3 -u "$REPO_DIR/scripts/stage2_silicon_eval.py" \
  --trace-root "$TRACE_ROOT" \
  --out-dir "$OUT_DIR" \
  --gpu-reprobe-json "$REPROBE_JSON"

echo "--- [Stage 2B] Single-Invocation Dec 2026 Frontier Eval (reusable=0) ---"
PYTHONPATH="$REPO_DIR:$REPO_DIR/scripts" python3 -u "$REPO_DIR/scripts/stage2b_eval_frontier.py" \
  --stage2b-dir "$STAGE2B_DIR" \
  --trace-root "$TRACE_ROOT" \
  --out-json "$OUT_DIR/stage2b_dec2026_frontier_receipt.json"

python3 - "$OUT_DIR/stage2_silicon_gate_receipt.json" <<'PY'
import json, sys
rec = json.load(open(sys.argv[1]))
core = rec["stage2_core_summary"]
if (
    not core.get("gate_2_0_all_passed")
    or core.get("stage2_soundness_verdict") == "BLOCKED_GATE_2_0"
    or core.get("stage2_perf_verdict") == "BLOCKED_GATE_2_0"
):
    print("FAIL-CLOSED: Stage 2 blocked by Gate 2.0", file=sys.stderr)
    sys.exit(2)
PY

echo "ALL_OK $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$OUT_DIR/DONE_STATUS"
echo "=== RT-07 Stage 2A + 2B Live Silicon Run FINISHED: $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
