#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"
source "${SCRIPT_DIR}/edge_job_defaults.sh"

OUTPUT_FILE="${OUTPUT_BASE}/deployment.json"
echo "正在评测模型：${MODEL_NAME}（${COMPRESSION_METHOD}）"
echo "正在评测指标：部署能力"

ARGS=(
  --model-path "${MODEL_PATH}"
  --model-name "${MODEL_NAME}"
  --compression-method "${COMPRESSION_METHOD}"
  --cache-dir "${HF_CACHE_DIR}"
  --hf-endpoint "${HF_ENDPOINT}"
  --min-free-gpu-memory-gb "${MIN_FREE_GPU_MEMORY_GB}"
  --dtype "${DTYPE}"
  --device "${DEVICE:-cuda:0}"
  --device-map "${DEVICE_MAP}"
  --input-length "${INPUT_LENGTH}"
  --max-new-tokens "${MAX_NEW_TOKENS}"
  --deployment-batch-size "${DEPLOYMENT_BATCH_SIZE}"
  --warmup "${WARMUP}"
  --repeat "${REPEAT}"
  --deployment-memory-limit-gb "${DEPLOYMENT_MEMORY_LIMIT_GB}"
  --output "${OUTPUT_FILE}"
)

if [[ -n "${PROMPT:-}" ]]; then
  ARGS+=(--prompt "${PROMPT}")
fi

if [[ -n "${PROMPT_FILE}" ]]; then
  ARGS+=(--prompt-file "${PROMPT_FILE}")
fi

if [[ -n "${ATTN_IMPLEMENTATION}" ]]; then
  ARGS+=(--attn-implementation "${ATTN_IMPLEMENTATION}")
fi

ARGS+=(--max-memory "${MAX_MEMORY}")

"${PYTHON_BIN}" -m edge_benchmark deploy "${ARGS[@]}"
"${PYTHON_BIN}" -m edge_benchmark.console_report \
  --job-root "${OUTPUT_BASE}" --model-name "${MODEL_NAME}" \
  --method "${COMPRESSION_METHOD}" --section deployment
