#!/usr/bin/env bash
set -euo pipefail

MODEL="${MODEL:-google/gemma-4-31B-it}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
API_HOST="${API_HOST:-127.0.0.1}"
API_BASE="${API_BASE:-http://${API_HOST}:${PORT}}"
METRICS_URL="${METRICS_URL:-${API_BASE}/metrics}"
CONFIG_NAME="${CONFIG_NAME:-stock-gemma4-31b-prefix-reuse}"
OUTPUT_DIR="${OUTPUT_DIR:-benchmark-results}"
RESULT_DIR="${RESULT_DIR:-${OUTPUT_DIR}/${CONFIG_NAME}}"
CONTEXTS="${CONTEXTS:-8192,22000}"
CONCURRENCIES="${CONCURRENCIES:-1,4}"
REQUESTS_PER_CONFIG="${REQUESTS_PER_CONFIG:-4}"
TRAFFIC_MODES="${TRAFFIC_MODES:-unique,system_prompt_reuse,aggressive_prefix_reuse}"
PRIME_REUSE_MODES="${PRIME_REUSE_MODES:-system_prompt_reuse,aggressive_prefix_reuse}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-24000}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.92}"
DTYPE="${DTYPE:-bfloat16}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
VLLM_BIN="${VLLM_BIN:-vllm}"
START_SERVER="${START_SERVER:-1}"
WAIT_TIMEOUT_S="${WAIT_TIMEOUT_S:-900}"

mkdir -p "${RESULT_DIR}"
LOG_FILE="${RESULT_DIR}/vllm-server.log"

cleanup() {
  if [[ -n "${SERVER_PID:-}" ]]; then
    kill "${SERVER_PID}" >/dev/null 2>&1 || true
    wait "${SERVER_PID}" >/dev/null 2>&1 || true
  fi
}

wait_for_server() {
  local start_ts now
  start_ts="$(date +%s)"
  while true; do
    if curl -fsS "${API_BASE}/health" >/dev/null 2>&1; then
      return 0
    fi
    now="$(date +%s)"
    if (( now - start_ts > WAIT_TIMEOUT_S )); then
      echo "timed out waiting for vLLM at ${API_BASE}" >&2
      return 1
    fi
    sleep 5
  done
}

run_benchmark() {
  "${PYTHON_BIN}" scripts/benchmark_vllm.py \
    --api-base "${API_BASE}" \
    --model "${MODEL}" \
    --config-name "${CONFIG_NAME}" \
    --output-dir "${OUTPUT_DIR}" \
    --contexts "${CONTEXTS}" \
    --concurrencies "${CONCURRENCIES}" \
    --requests-per-config "${REQUESTS_PER_CONFIG}" \
    --traffic-modes "${TRAFFIC_MODES}" \
    --prime-reuse-modes "${PRIME_REUSE_MODES}" \
    --metrics-url "${METRICS_URL}"
}

if [[ "${START_SERVER}" == "1" ]]; then
  trap cleanup EXIT
  echo "starting vLLM for ${MODEL}"
  echo "server log: ${LOG_FILE}"
  "${VLLM_BIN}" serve "${MODEL}" \
    --host "${HOST}" \
    --port "${PORT}" \
    --max-model-len "${MAX_MODEL_LEN}" \
    --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
    --dtype "${DTYPE}" \
    >"${LOG_FILE}" 2>&1 &
  SERVER_PID="$!"
  wait_for_server
else
  echo "skipping server launch; assuming vLLM is already running at ${API_BASE}"
fi

echo "running prefix-reuse benchmark into ${RESULT_DIR}"
run_benchmark

echo
echo "benchmark complete"
echo "results: ${RESULT_DIR}"
echo "summary: ${RESULT_DIR}/summary.csv"
