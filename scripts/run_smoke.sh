#!/usr/bin/env bash
# Smoke test: 1 conversation, 5 QA items, 3 methods, budget=2000.
# Pass criteria (plan.md Section 13.1):
#   - non-empty answers
#   - memories generated once per method/budget/conversation
#   - no question leakage into SalienceCompact logs
#   - F1/EM/evidence metrics computed
#   - health_check exits 0
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT"

CONFIG="${CONFIG:-configs/debug_qwen7b.yaml}"
OUT="results/predictions/smoke_$(date +%Y%m%d_%H%M%S).jsonl"

echo "==> Running smoke test with config: $CONFIG"
echo "==> Output: $OUT"

python eval/answer_runner.py \
  --data data/locomo10.json \
  --config "$CONFIG" \
  --methods recency uniform salience \
  --budgets 2000 \
  --categories 1 4 \
  --out "$OUT" \
  --max-convs 1 \
  --max-qa-per-conv 5

echo ""
echo "==> Health check..."
python scripts/health_check.py --predictions "$OUT"

CSV="results/csv/smoke_summary.csv"
MD="results/smoke_summary.md"

echo ""
echo "==> Aggregating results..."
python eval/aggregate.py \
  --predictions "$OUT" \
  --out-csv "$CSV" \
  --out-md "$MD"

echo ""
echo "==> Smoke test complete. Results:"
cat "$MD"
