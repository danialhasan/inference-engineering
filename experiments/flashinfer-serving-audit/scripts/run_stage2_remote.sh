#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="${1:-/content/rt07_repo}"
TRACE_ROOT="${2:-/content/flashinfer-trace-valid}"
OUT_DIR="${3:-/content/rt07_s2_out}"

mkdir -p "$OUT_DIR"
echo "=== RT-07 Stage 2 Live Silicon Run Started: $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv

echo "--- [Step 0] flashinfer-silicon-gate Full PyTorch Unit Tests & CLI Self-Test ---"
PYTHONPATH="$REPO_DIR" python3 -u "$REPO_DIR/tests/test_silicon_gate_unit.py"
PYTHONPATH="$REPO_DIR" python3 -u -m flashinfer_silicon_gate self-test

echo "--- [Gate 2.0c] Updated Cold Instrument Audit (finite-zero + planted Triton DPS + synccheck) ---"
python3 -u "$REPO_DIR/scripts/stage1_cold_audit.py" \
  --trace-root "$TRACE_ROOT" \
  --out "$OUT_DIR/stage2_cold_audit_receipt.json"

echo "--- [Gate 2.0a/b/d/e + Stage 2 Core] SiliconGate Live Evaluation ---"
PYTHONPATH="$REPO_DIR:$REPO_DIR/scripts" python3 -u "$REPO_DIR/scripts/stage2_silicon_eval.py" \
  --trace-root "$TRACE_ROOT" \
  --out-dir "$OUT_DIR"

echo "STAGE2_ALL_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$OUT_DIR/STAGE2_ALL_DONE"
echo "=== RT-07 Stage 2 Live Silicon Run FINISHED: $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
