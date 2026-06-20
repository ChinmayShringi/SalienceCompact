#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 4 ]]; then
  echo "usage: $0 <api-base> <model> <config-name> <output-dir> [extra benchmark args...]" >&2
  exit 1
fi

API_BASE="$1"
MODEL="$2"
CONFIG_NAME="$3"
OUTPUT_DIR="$4"
shift 4

python3 scripts/benchmark_vllm.py \
  --api-base "${API_BASE}" \
  --model "${MODEL}" \
  --config-name "${CONFIG_NAME}" \
  --output-dir "${OUTPUT_DIR}" \
  "$@"
