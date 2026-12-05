#!/usr/bin/env bash
set -euo pipefail

SCRIPTS_DIR="${1:-/content/rt07_scripts}"
TRACE_ROOT="${2:-/content/flashinfer-trace}"
OUT_DIR="${3:-/content/rt07_out}"

mkdir -p "$OUT_DIR"
echo "=== RT-07 Stage 1 Primary Silicon Run Started: $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv

if [ -f "$OUT_DIR/cold_audit_receipt.json" ] && python3 -c "import json; d=json.load(open('$OUT_DIR/cold_audit_receipt.json')); assert d.get('all_passed')" 2>/dev/null; then
  echo "--- [Phase 0] Cold Instrument Audit ALREADY PASSED (reusing receipt) ---"
else
  echo "--- [Phase 0] Cold Instrument Audit ---"
  python3 -u "$SCRIPTS_DIR/stage1_cold_audit.py" \
    --trace-root "$TRACE_ROOT" \
    --out "$OUT_DIR/cold_audit_receipt.json"
fi

echo "--- [Stage 1C] Live apply() & Adapter 3-Layer Dispatch Receipts ---"
python3 -u "$SCRIPTS_DIR/stage1c_apply_dispatch_receipts.py" \
  --trace-root "$TRACE_ROOT" \
  --out "$OUT_DIR/stage1c_apply_dispatch_receipts.json"

echo "--- [Stage 1B] TensorLean-Grounded Canary Panel + Gold Baseline FAR/FRR ---"
python3 -u "$SCRIPTS_DIR/stage1b_canary_far_frr.py" \
  --trace-root "$TRACE_ROOT" \
  --out "$OUT_DIR/stage1b_canary_far_frr.json"

echo "--- [Stage 1A] Published Frontier LLM Winners Live Audit ($0 API) ---"
python3 -u "$SCRIPTS_DIR/stage1a_frontier_winners.py" \
  --trace-root "$TRACE_ROOT" \
  --out "$OUT_DIR/stage1a_frontier_winners.json" \
  --run-sanitizer-sample

echo "ALL_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$OUT_DIR/ALL_DONE"
echo "=== RT-07 Stage 1 Primary Silicon Run FINISHED: $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
