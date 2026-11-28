#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"
source "${SCRIPT_DIR}/edge_job_defaults.sh"

OUTPUT_FILE="${OUTPUT_BASE}/accuracy.json"
LM_EVAL_OUTPUT="${OUTPUT_BASE}/lm_eval_raw"
echo "正在评测模型：${MODEL_NAME}（${COMPRESSION_METHOD}）"
echo "正在评测指标：稀疏量化精度"

ARGS=(
  --model-path "${MODEL_PATH}"
  --model-name "${MODEL_NAME}"
  --compression-method "${COMPRESSION_METHOD}"
  --cache-dir "${HF_CACHE_DIR}"
  --data-dir "${DATA_DIR}"
  --hf-endpoint "${HF_ENDPOINT}"
  --min-free-gpu-memory-gb "${MIN_FREE_GPU_MEMORY_GB}"
  --dtype "${DTYPE}"
  --tasks "${TASKS}"
  --batch-size "${BATCH_SIZE}"
  --device "${DEVICE:-cuda:0}"
  --lm-eval-output "${LM_EVAL_OUTPUT}"
  --output "${OUTPUT_FILE}"
)

if [[ -n "${NUM_FEWSHOT:-}" ]]; then
  ARGS+=(--num-fewshot "${NUM_FEWSHOT}")
fi

if [[ -n "${LIMIT:-}" ]]; then
  ARGS+=(--limit "${LIMIT}")
fi

if [[ -n "${ATTN_IMPLEMENTATION}" ]]; then
  ARGS+=(--attn-implementation "${ATTN_IMPLEMENTATION}")
fi

ARGS+=(--max-memory "${MAX_MEMORY}")

"${PYTHON_BIN}" -m edge_benchmark accuracy "${ARGS[@]}"
"${PYTHON_BIN}" -m edge_benchmark.console_report \
  --job-root "${OUTPUT_BASE}" --model-name "${MODEL_NAME}" \
  --method "${COMPRESSION_METHOD}" --section accuracy
