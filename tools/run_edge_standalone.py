#!/usr/bin/env python3
"""Run one prepared checkpoint through one benchmark section."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from edge_benchmark.console_report import print_job_result_tables
from tools.run_edge_matrix import _job_defaults, _precompressed_path, _run_with_progress_output


RUNTIME_ROOT = Path(os.environ.get("LLMCBENCH_ROOT", PROJECT_ROOT / ".llmcbench")).expanduser()
DEFAULT_CONFIG = RUNTIME_ROOT / "outputs" / "llmcbench_edge_4090" / "edge_4090_prepared_models.json"
SECTION_LABELS = {
    "accuracy": "稀疏量化精度",
    "deploy": "部署能力",
    "resource": "推理资源",
}


def _append(args: List[str], flag: str, value) -> None:
    if value not in (None, ""):
        args.extend([flag, str(value)])


def _model(config: Dict, name: str) -> Dict:
    selected = next((item for item in config["models"] if item["name"] == name), None)
    if selected is None:
        raise SystemExit(f"配置中不存在模型：{name}")
    return selected


def _checkpoint(config: Dict, model: Dict, method: str) -> str:
    path = model["path"] if method == "dense" else _precompressed_path(config, model["name"], method)
    if not path:
        raise SystemExit(f"配置中不存在已准备 checkpoint：{model['name']}/{method}")
    return path


def _base_args(section: str, model: Dict, method: str, checkpoint: str, defaults: Dict, output: Path) -> List[str]:
    args = [
        section,
        "--model-path",
        checkpoint,
        "--model-name",
        model["name"],
        "--compression-method",
        method,
        "--cache-dir",
        str(defaults["hf_cache_dir"]),
        "--hf-endpoint",
        str(defaults.get("hf_endpoint", "https://hf-mirror.com")),
        "--min-free-gpu-memory-gb",
        str(defaults.get("min_free_gpu_memory_gb", 20)),
        "--dtype",
        str(defaults.get("dtype", "fp16")),
        "--device",
        "cuda:0",
        "--output",
        str(output),
    ]
    _append(args, "--revision", model.get("revision") or defaults.get("revision"))
    _append(args, "--max-memory", defaults.get("max_memory", "0:22GiB,cpu:120GiB"))
    _append(args, "--attn-implementation", defaults.get("attn_implementation"))
    if defaults.get("auto_quantized_memory_budget", True):
        args.append("--auto-quantized-memory-budget")
    return args


def _command(section: str, model: Dict, method: str, checkpoint: str, defaults: Dict, output_root: Path) -> List[str]:
    output_name = {"accuracy": "accuracy.json", "deploy": "deployment.json", "resource": "resource.json"}[section]
    args = _base_args(section, model, method, checkpoint, defaults, output_root / output_name)
    if section == "accuracy":
        args.extend(
            [
                "--data-dir",
                str(defaults["data_dir"]),
                "--tasks",
                str(defaults.get("tasks", "mmlu,arc_challenge,hellaswag,piqa,winogrande")),
                "--batch-size",
                str(defaults.get("batch_size", 1)),
                "--lm-eval-output",
                str(output_root / "lm_eval_raw"),
                "--split-tasks",
            ]
        )
        _append(args, "--num-fewshot", defaults.get("num_fewshot"))
        _append(args, "--limit", defaults.get("accuracy_limit"))
    elif section == "deploy":
        args.extend(
            [
                "--device-map",
                str(defaults.get("device_map", "auto")),
                "--input-length",
                str(defaults.get("input_length", 2048)),
                "--max-new-tokens",
                str(defaults.get("max_new_tokens", 128)),
                "--deployment-batch-size",
                str(defaults.get("deployment_batch_size", 1)),
                "--warmup",
                str(defaults.get("warmup", 1)),
                "--repeat",
                str(defaults.get("repeat", 3)),
                "--deployment-memory-limit-gb",
                str(defaults.get("deployment_memory_limit_gb", 24)),
            ]
        )
        _append(args, "--prompt-file", defaults.get("prompt_file"))
    else:
        args.extend(
            [
                "--device-map",
                str(defaults.get("device_map", "auto")),
                "--seqlen",
                str(defaults.get("seqlen", 2048)),
                "--input-length",
                str(defaults.get("input_length", 2048)),
                "--max-new-tokens",
                str(defaults.get("max_new_tokens", 128)),
                "--sparsity-sample-tensors",
                str(defaults.get("sparsity_sample_tensors", -1)),
                "--quant-bits",
                str(defaults.get("quant_bits", 4)),
                "--group-size",
                str(defaults.get("group_size", 128)),
            ]
        )
        _append(args, "--prompt-file", defaults.get("prompt_file"))
    return args


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("section", choices=tuple(SECTION_LABELS))
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--model", default="Qwen3-8B")
    parser.add_argument("--method", default="awq")
    args = parser.parse_args()

    config_path = Path(args.config).expanduser()
    if not config_path.is_file():
        raise SystemExit(f"缺少已准备模型配置：{config_path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    model = _model(config, args.model)
    defaults = _job_defaults(config, args.model, args.method)
    checkpoint = _checkpoint(config, model, args.method)
    output_root = RUNTIME_ROOT / "outputs" / "standalone" / args.model / args.method
    output_root.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": str(defaults.get("cuda_visible_devices", "0")),
            "HF_ENDPOINT": str(defaults.get("hf_endpoint", "https://hf-mirror.com")),
            "LLMCBENCH_QUIET": "1",
            "TRANSFORMERS_VERBOSITY": "error",
            "DATASETS_VERBOSITY": "error",
        }
    )
    print(f"正在评测模型：{args.model}（{args.method}）", flush=True)
    print(f"正在评测指标：{SECTION_LABELS[args.section]}", flush=True)
    command = _command(args.section, model, args.method, checkpoint, defaults, output_root)

    def run() -> None:
        from edge_benchmark.cli import build_parser as build_edge_parser
        from edge_benchmark.runtime_cleanup import checkpoint_runtime

        benchmark_args = build_edge_parser().parse_args(command)
        with checkpoint_runtime() as runtime:
            benchmark_args.func(benchmark_args, runtime)

    returncode = _run_with_progress_output(
        env,
        output_root / "job.log",
        f"edge_benchmark {args.section}",
        run,
    )
    if returncode != 0:
        raise SystemExit(returncode)
    report_section = "deployment" if args.section == "deploy" else args.section
    print_job_result_tables(output_root, args.model, args.method, (report_section,))


if __name__ == "__main__":
    main()
