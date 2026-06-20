#!/usr/bin/env bash
# Run SalienceCompact vs baselines on LOCOMO.
# Prereqs on the H100 box:
#   curl -fsSL https://ollama.com/install.sh | sh
#   ollama serve &           # starts the local model server on :11434
#   ollama pull gemma3:4b
#   pip install requests tqdm
set -euo pipefail

export OLLAMA_URL="${OLLAMA_URL:-http://localhost:11434}"
export SCORER_MODEL="${SCORER_MODEL:-gemma3:4b}"
export QA_MODEL="${QA_MODEL:-gemma3:4b}"

# Fast first pass: evidence-survival only (no QA), multi-hop vs single-hop,
# two budgets. Model-free metric + turn scoring -- finishes quickly.
python3 salience_locomo.py \
  --budgets 1000,2000 \
  --categories 1,4 \
  --workers 8 \
  --out salience_survival.json

echo
echo ">>> Survival pass done. Now the full QA accuracy pass (slower):"
echo

# Full pass: add QA accuracy (F1 + EM). Cap QA per conversation to keep it quick;
# raise --max-qa-per-conv (or remove it) for the final numbers.
python3 salience_locomo.py \
  --budgets 1000,2000 \
  --categories 1,4 \
  --max-qa-per-conv 25 \
  --workers 8 \
  --run-qa \
  --out salience_qa.json
