#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MISS_TARGETS="${MISS_TARGETS:-10 50 90}"
BASE_PORT="${BASE_PORT:-8010}"

run_one() {
  local miss_target="$1"
  local port="$2"
  echo
  echo "=== running XL target miss profile ${miss_target}% on port ${port} ==="
  TARGET_MISS_RATE="${miss_target}" \
  PORT="${port}" \
  "${SCRIPT_DIR}/run_gemma4_prime_kv_xl.sh"
}

port="${BASE_PORT}"
for miss_target in ${MISS_TARGETS}; do
  run_one "${miss_target}" "${port}"
  port="$((port + 1))"
done
