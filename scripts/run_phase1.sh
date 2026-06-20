#!/usr/bin/env bash
# Phase 1 full benchmark run.
# All 10 conversations, all QA categories, 4 methods, budgets=1000/2000/4000.
# Uses the final 70B model on Prime Intellect.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT"

CONFIG="${CONFIG:-configs/final_llama70b.yaml}"
RUN="phase1_llama70b"
OUT="results/predictions/${RUN}.jsonl"

echo "==> Phase 1 full run with config: $CONFIG"
echo "==> Output: $OUT"

python eval/answer_runner.py \
  --data data/locomo10.json \
  --config "$CONFIG" \
  --methods recency summary uniform salience \
  --budgets 1000 2000 4000 \
  --categories 1 2 3 4 5 \
  --out "$OUT"

echo ""
echo "==> Health check..."
python scripts/health_check.py --predictions "$OUT"

CSV="results/csv/${RUN}_summary.csv"
MD="results/${RUN}_summary.md"

echo ""
echo "==> Aggregating..."
python eval/aggregate.py \
  --predictions "$OUT" \
  --out-csv "$CSV" \
  --out-md "$MD"

echo ""
echo "==> Generating plots..."
python scripts/make_plots.py \
  --summary "$CSV" \
  --out-dir results/plots

echo ""
echo "==> Phase 1 complete. Summary:"
cat "$MD"
