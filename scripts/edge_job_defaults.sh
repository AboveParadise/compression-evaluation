#!/usr/bin/env bash

# Shared standalone defaults. Edit these two values to select another prepared row.
MODEL_NAME="${MODEL_NAME:-Qwen3-8B}"
COMPRESSION_METHOD="${COMPRESSION_METHOD:-awq}"

SCRIPT_DIR="${SCRIPT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd -- "${SCRIPT_DIR}/.." && pwd)}"
RUNTIME_ROOT="${LLMCBENCH_ROOT:-${PROJECT_ROOT}/.llmcbench}"
CONFIG="${CONFIG:-${RUNTIME_ROOT}/outputs/llmcbench_edge_4090/edge_4090_prepared_models.json}"

if [[ -x "${RUNTIME_ROOT}/venv/bin/python3" ]]; then
  PYTHON_BIN="${PYTHON_BIN:-${RUNTIME_ROOT}/venv/bin/python3}"
else
  PYTHON_BIN="${PYTHON_BIN:-python3}"
fi

if [[ ! -f "${CONFIG}" ]]; then
  echo "缺少已准备模型配置：${CONFIG}" >&2
  echo "请先运行：bash scripts/prepare_4090_models.sh" >&2
  exit 1
fi

while IFS=$'\t' read -r key value; do
  printf -v "${key}" '%s' "${value}"
done < <("${PYTHON_BIN}" - "${CONFIG}" "${MODEL_NAME}" "${COMPRESSION_METHOD}" <<'PY'
import json
import sys
from pathlib import Path

config_path, model_name, method = sys.argv[1:]
config = json.loads(Path(config_path).read_text(encoding="utf-8"))
model = next((item for item in config["models"] if item["name"] == model_name), None)
if model is None:
    raise SystemExit(f"配置中不存在模型：{model_name}")

defaults = dict(config["defaults"])
for section, key in (
    ("method_overrides", method),
    ("model_overrides", model_name),
    ("model_method_overrides", f"{model_name}/{method}"),
):
    values = config.get(section, {}).get(key, {})
    if isinstance(values, dict):
        defaults.update(values)

if method == "dense":
    model_path = model["path"]
else:
    model_path = config.get("precompressed_paths", {}).get(model_name, {}).get(method)
if not model_path:
    raise SystemExit(f"配置中不存在已准备 checkpoint：{model_name}/{method}")

values = {
    "MODEL_PATH": model_path,
    "HF_ENDPOINT": defaults.get("hf_endpoint", "https://hf-mirror.com"),
    "HF_CACHE_DIR": defaults["hf_cache_dir"],
    "DATA_DIR": defaults["data_dir"],
    "CUDA_VISIBLE_DEVICES": defaults.get("cuda_visible_devices", "0"),
    "DTYPE": defaults.get("dtype", "fp16"),
    "TASKS": defaults.get("tasks", "mmlu,arc_challenge,hellaswag,piqa,winogrande"),
    "BATCH_SIZE": defaults.get("batch_size", "1"),
    "MAX_MEMORY": defaults.get("max_memory", "0:22GiB,cpu:120GiB"),
    "MIN_FREE_GPU_MEMORY_GB": defaults.get("min_free_gpu_memory_gb", 20),
    "DEVICE_MAP": defaults.get("device_map", "auto"),
    "ATTN_IMPLEMENTATION": defaults.get("attn_implementation", ""),
    "INPUT_LENGTH": defaults.get("input_length", 2048),
    "MAX_NEW_TOKENS": defaults.get("max_new_tokens", 128),
    "DEPLOYMENT_BATCH_SIZE": defaults.get("deployment_batch_size", 1),
    "WARMUP": defaults.get("warmup", 1),
    "REPEAT": defaults.get("repeat", 3),
    "DEPLOYMENT_MEMORY_LIMIT_GB": defaults.get("deployment_memory_limit_gb", 24),
    "SEQLEN": defaults.get("seqlen", 2048),
    "SPARSITY_SAMPLE_TENSORS": defaults.get("sparsity_sample_tensors", -1),
    "QUANT_BITS": defaults.get("quant_bits", 4),
    "GROUP_SIZE": defaults.get("group_size", 128),
    "PROMPT_FILE": defaults.get("prompt_file", ""),
}
for key, value in values.items():
    print(f"{key}\t{'' if value is None else value}")
PY
)

if [[ -z "${MODEL_PATH:-}" ]]; then
  echo "无法从配置解析模型：${MODEL_NAME}/${COMPRESSION_METHOD}" >&2
  exit 1
fi

OUTPUT_BASE="${OUTPUT_BASE:-${RUNTIME_ROOT}/outputs/standalone/${MODEL_NAME}/${COMPRESSION_METHOD}}"
export HF_ENDPOINT CUDA_VISIBLE_DEVICES
export LLMCBENCH_QUIET=1
export TRANSFORMERS_VERBOSITY=error
export HF_HUB_DISABLE_PROGRESS_BARS=1
export DATASETS_VERBOSITY=error
