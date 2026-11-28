#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"
source "${SCRIPT_DIR}/edge_job_defaults.sh"

OUTPUT_FILE="${OUTPUT_BASE}/resource.json"
echo "正在评测模型：${MODEL_NAME}（${COMPRESSION_METHOD}）"
echo "正在评测指标：推理资源"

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
  --seqlen "${SEQLEN}"
  --input-length "${INPUT_LENGTH}"
  --max-new-tokens "${MAX_NEW_TOKENS}"
  --sparsity-sample-tensors "${SPARSITY_SAMPLE_TENSORS}"
  --quant-bits "${QUANT_BITS}"
  --group-size "${GROUP_SIZE}"
  --output "${OUTPUT_FILE}"
)

if [[ -n "${ATTN_IMPLEMENTATION}" ]]; then
  ARGS+=(--attn-implementation "${ATTN_IMPLEMENTATION}")
fi

ARGS+=(--max-memory "${MAX_MEMORY}")

if [[ -n "${PROMPT_FILE:-}" ]]; then
  ARGS+=(--prompt-file "${PROMPT_FILE}")
fi

"${PYTHON_BIN}" -m edge_benchmark resource "${ARGS[@]}"
"${PYTHON_BIN}" -m edge_benchmark.console_report \
  --job-root "${OUTPUT_BASE}" --model-name "${MODEL_NAME}" \
  --method "${COMPRESSION_METHOD}" --section resource
