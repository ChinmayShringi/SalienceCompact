#!/usr/bin/env bash
set -euo pipefail

MODEL="${MODEL:-google/gemma-4-31B-it}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
API_HOST="${API_HOST:-127.0.0.1}"
API_BASE="${API_BASE:-http://${API_HOST}:${PORT}}"
METRICS_URL="${METRICS_URL:-${API_BASE}/metrics}"
CONFIG_NAME="${CONFIG_NAME:-gemma4-31b-kv-xl}"
OUTPUT_DIR="${OUTPUT_DIR:-benchmark-results}"
PROFILE_NAME="${PROFILE_NAME:-XL}"
TARGET_MISS_RATE="${TARGET_MISS_RATE:-}"
CONTEXTS="${CONTEXTS:-26000}"
CONCURRENCIES="${CONCURRENCIES:-4}"
REQUESTS_PER_CONFIG="${REQUESTS_PER_CONFIG:-36}"
TRAFFIC_MODES="${TRAFFIC_MODES:-rotating_prefix_reuse}"
PRIME_REUSE_MODES="${PRIME_REUSE_MODES:-rotating_prefix_reuse}"
PREFIX_SET_SIZE="${PREFIX_SET_SIZE:-12}"
MAX_OUTPUT_TOKENS="${MAX_OUTPUT_TOKENS:-128}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-30000}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.94}"
DTYPE="${DTYPE:-bfloat16}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
VLLM_BIN="${VLLM_BIN:-vllm}"
START_SERVER="${START_SERVER:-1}"
WAIT_TIMEOUT_S="${WAIT_TIMEOUT_S:-1200}"
KV_MAX_OFFLOAD_TOKENS="${KV_MAX_OFFLOAD_TOKENS:-22000}"
KV_CPU_BYTES_TO_USE_GB="${KV_CPU_BYTES_TO_USE_GB:-12}"
KV_BLOCK_SIZE="${KV_BLOCK_SIZE:-}"
KV_EVICTION_POLICY="${KV_EVICTION_POLICY:-lru}"
KV_STORE_THRESHOLD="${KV_STORE_THRESHOLD:-0}"
KV_OFFLOAD_PROMPT_ONLY="${KV_OFFLOAD_PROMPT_ONLY:-true}"
KV_SPEC_NAME="${KV_SPEC_NAME:-CPUOffloadingSpec}"
EXTRA_BODY_JSON="${EXTRA_BODY_JSON:-}"

cleanup() {
  if [[ -n "${SERVER_PID:-}" ]]; then
    kill "${SERVER_PID}" >/dev/null 2>&1 || true
    wait "${SERVER_PID}" >/dev/null 2>&1 || true
  fi
}

apply_target_miss_profile() {
  case "${TARGET_MISS_RATE}" in
    "" )
      ;;
    "10" )
      PROFILE_NAME="${PROFILE_NAME}-MISS10"
      CONFIG_NAME="${CONFIG_NAME}-miss10"
      PREFIX_SET_SIZE="2"
      REQUESTS_PER_CONFIG="20"
      KV_CPU_BYTES_TO_USE_GB="20"
      KV_MAX_OFFLOAD_TOKENS="22000"
      ;;
    "50" )
      PROFILE_NAME="${PROFILE_NAME}-MISS50"
      CONFIG_NAME="${CONFIG_NAME}-miss50"
      PREFIX_SET_SIZE="6"
      REQUESTS_PER_CONFIG="24"
      KV_CPU_BYTES_TO_USE_GB="16"
      KV_MAX_OFFLOAD_TOKENS="22000"
      ;;
    "90" )
      PROFILE_NAME="${PROFILE_NAME}-MISS90"
      CONFIG_NAME="${CONFIG_NAME}-miss90"
      PREFIX_SET_SIZE="12"
      REQUESTS_PER_CONFIG="36"
      KV_CPU_BYTES_TO_USE_GB="12"
      KV_MAX_OFFLOAD_TOKENS="22000"
      ;;
    * )
      echo "unsupported TARGET_MISS_RATE=${TARGET_MISS_RATE}; expected one of: 10,50,90" >&2
      exit 1
      ;;
  esac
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

build_extra_body_json() {
  if [[ -n "${EXTRA_BODY_JSON}" ]]; then
    printf '%s' "${EXTRA_BODY_JSON}"
    return
  fi
  cat <<EOF
{"kv_transfer_params":{"max_offload_tokens":${KV_MAX_OFFLOAD_TOKENS}}}
EOF
}

build_kv_transfer_config_json() {
  local maybe_block_size=""
  if [[ -n "${KV_BLOCK_SIZE}" ]]; then
    maybe_block_size=",\"block_size\":${KV_BLOCK_SIZE}"
  fi
  cat <<EOF
{"kv_connector":"OffloadingConnector","kv_role":"kv_both","kv_connector_extra_config":{"spec_name":"${KV_SPEC_NAME}","cpu_bytes_to_use":$((KV_CPU_BYTES_TO_USE_GB * 1024 * 1024 * 1024))${maybe_block_size},"eviction_policy":"${KV_EVICTION_POLICY}","store_threshold":${KV_STORE_THRESHOLD},"offload_prompt_only":${KV_OFFLOAD_PROMPT_ONLY}}}
EOF
}

run_benchmark() {
  local extra_body_json
  extra_body_json="$(build_extra_body_json)"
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
    --prefix-set-size "${PREFIX_SET_SIZE}" \
    --max-output-tokens "${MAX_OUTPUT_TOKENS}" \
    --extra-body-json "${extra_body_json}" \
    --metrics-url "${METRICS_URL}"
}

apply_target_miss_profile

RESULT_DIR="${RESULT_DIR:-${OUTPUT_DIR}/${CONFIG_NAME}}"
mkdir -p "${RESULT_DIR}"
LOG_FILE="${RESULT_DIR}/vllm-server.log"

if [[ "${START_SERVER}" == "1" ]]; then
  trap cleanup EXIT
  KV_TRANSFER_CONFIG_JSON="$(build_kv_transfer_config_json)"
  echo "starting vLLM ${PROFILE_NAME} profile for ${MODEL}"
  echo "server log: ${LOG_FILE}"
  "${VLLM_BIN}" serve "${MODEL}" \
    --host "${HOST}" \
    --port "${PORT}" \
    --max-model-len "${MAX_MODEL_LEN}" \
    --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
    --dtype "${DTYPE}" \
    --enable-prefix-caching \
    --kv-transfer-config "${KV_TRANSFER_CONFIG_JSON}" \
    >"${LOG_FILE}" 2>&1 &
  SERVER_PID="$!"
  wait_for_server
else
  echo "skipping server launch; assuming vLLM is already running at ${API_BASE}"
fi

echo "running ${PROFILE_NAME} benchmark into ${RESULT_DIR}"
run_benchmark

echo
echo "benchmark complete"
echo "results: ${RESULT_DIR}"
echo "summary: ${RESULT_DIR}/summary.csv"
