#!/usr/bin/env python3
"""Prepare the two base models and twelve compressed checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from edge_benchmark.checkpoint_inspection import inspect_quantization_storage


RUNTIME_ROOT = Path(os.environ.get("LLMCBENCH_ROOT", PROJECT_ROOT / ".llmcbench")).expanduser()
MODEL_ROOT = RUNTIME_ROOT / "models"
COMPRESSED_ROOT = MODEL_ROOT / "precompressed"
HF_CACHE = RUNTIME_ROOT / "hf_cache"
DATASETS = RUNTIME_ROOT / "datasets"
OUTPUT_ROOT = RUNTIME_ROOT / "outputs" / "llmcbench_edge_4090"
OUTPUT_CONFIG = OUTPUT_ROOT / "edge_4090_prepared_models.json"
CALIBRATION_FILE = RUNTIME_ROOT / "calibration" / "wiki_samples.txt"
PROMPT_FILE = RUNTIME_ROOT / "prompts" / "edge_prompts.txt"
HF_ENDPOINT = "https://hf-mirror.com"
MAX_MEMORY = "0:22GiB,cpu:120GiB"

BASE_MODELS = {
    "LLaMA3-8B": {
        "repo": "LLM-Research/Meta-Llama-3-8B",
        "revision": "master",
        "path": MODEL_ROOT / "Meta-Llama-3-8B",
    },
    "Qwen3-8B": {
        "repo": "Qwen/Qwen3-8B",
        "revision": "master",
        "path": MODEL_ROOT / "Qwen3-8B",
    },
}
DOWNLOADS = {
    ("LLaMA3-8B", "gptq"): (
        "Ksgk-fy/Meta-Llama-3-8B-4bit-GPTQ",
        "0f30b0e053ba5d0b38b6bc2eb729dc48ab8edc5c",
    ),
    ("LLaMA3-8B", "awq"): (
        "solidrust/Meta-Llama-3-8B-hf-AWQ",
        "64bee1e93799fbfa1337fc8f824b0cc6569a7919",
    ),
    ("Qwen3-8B", "gptq"): (
        "kaitchup/Qwen3-8B-autoround-4bit-gptq",
        "b7e026b92d0019c20745eae7f843fac019c9c6e0",
    ),
    ("Qwen3-8B", "awq"): (
        "Qwen/Qwen3-8B-AWQ",
        "4da05a8edb55c6046cce958586c33b61da07bb79",
    ),
}
METHODS = ("wanda", "sparsegpt", "gptq", "awq", "smoothquant", "omniquant")
CHECKPOINT_NAMES = {
    "wanda": "{model}-wanda",
    "sparsegpt": "{model}-sparsegpt",
    "gptq": "{model}-gptq-g128",
    "awq": "{model}-awq",
    "smoothquant": "{model}-smoothquant-w8a8-adapted",
    "omniquant": "{model}-omniquant-w4g128-adapted",
}


def checkpoint_paths() -> Dict[tuple[str, str], Path]:
    return {
        (model, method): COMPRESSED_ROOT / CHECKPOINT_NAMES[method].format(model=model)
        for model in BASE_MODELS
        for method in METHODS
    }


def checkpoint_ready(root: Path) -> bool:
    if not (root / "config.json").is_file():
        return False
    expected = []
    for index_name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        index = root / index_name
        if index.is_file():
            payload = json.loads(index.read_text(encoding="utf-8"))
            expected.extend(set((payload.get("weight_map") or {}).values()))
    if expected:
        return all((root / name).is_file() and (root / name).stat().st_size > 0 for name in expected)
    return any(
        path.is_file() and path.stat().st_size > 0
        for pattern in ("*.safetensors", "pytorch_model*.bin")
        for path in root.glob(pattern)
    )


def run(command: list[str], env: Dict[str, str]) -> None:
    subprocess.run(command, cwd=PROJECT_ROOT, env=env, check=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def mark_base(root: Path, repo: str, revision: str) -> None:
    hashes = {
        name: sha256(root / name)
        for name in ("config.json", "model.safetensors.index.json")
        if (root / name).is_file()
    }
    payload = {
        "schema_version": 1,
        "provider": "modelscope",
        "repository": repo,
        "revision": revision,
        "local_path": str(root),
        "files_sha256": hashes,
    }
    (root / ".llmcbench_source.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def mark_download(root: Path, model: str, method: str, repo: str, revision: str) -> None:
    payload = {
        "schema_version": 1,
        "model": model,
        "method": method,
        "repo": repo,
        "revision": revision,
        "hf_endpoint": HF_ENDPOINT,
        "metadata_only": False,
    }
    (root / ".llmcbench_precompressed_source.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def download_base(model: str, force: bool, env: Dict[str, str]) -> None:
    spec = BASE_MODELS[model]
    output = spec["path"]
    if checkpoint_ready(output) and not force:
        print(f"[ready] {output}")
        return
    run(
        [
            "modelscope",
            "download",
            "--model",
            str(spec["repo"]),
            "--revision",
            str(spec["revision"]),
            "--local_dir",
            str(output),
        ],
        env,
    )
    mark_base(output, str(spec["repo"]), str(spec["revision"]))


def download_checkpoint(model: str, method: str, output: Path, force: bool, env: Dict[str, str]) -> bool:
    if checkpoint_ready(output) and not force:
        print(f"[ready] {output}")
        return True
    from huggingface_hub import snapshot_download

    repo, revision = DOWNLOADS[(model, method)]
    for attempt in range(1, 9):
        try:
            print(f"[download] {model}/{method} {attempt}/8")
            snapshot_download(
                repo_id=repo,
                revision=revision,
                local_dir=str(output),
                cache_dir=str(HF_CACHE),
                max_workers=2,
            )
            if checkpoint_ready(output):
                mark_download(output, model, method, repo, revision)
                return True
        except Exception as exc:
            print(f"[download failed] {type(exc).__name__}: {exc}", file=sys.stderr)
        if attempt < 8:
            time.sleep(min(30 * 2 ** (attempt - 1), 300))
    return False


def quarantine(path: Path, label: str) -> None:
    if not path.exists():
        return
    target = path.with_name(f"{path.name}.{label}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}")
    path.rename(target)
    print(f"未完成目录已移动到：{target}", file=sys.stderr)


def compress_preset(model: str, method: str, output: Path, force: bool, env: Dict[str, str]) -> None:
    if checkpoint_ready(output) and not force:
        print(f"[ready] {output}")
        return
    if output.exists() and not force:
        quarantine(output, "compression-failed")
    setting = "adapted" if method in {"smoothquant", "omniquant"} else "paper"
    command = [
        sys.executable,
        "-m",
        "compression",
        "--base-model",
        str(BASE_MODELS[model]["path"]),
        "--model-name",
        model,
        "--method",
        method,
        "--setting",
        setting,
        "--output-dir",
        str(output),
        "--cache-dir",
        str(HF_CACHE),
        "--dataset-cache",
        str(DATASETS),
        "--hf-endpoint",
        HF_ENDPOINT,
        "--device",
        "cuda:0",
        "--device-map",
        "auto",
        "--dtype",
        "fp16",
        "--max-memory",
        MAX_MEMORY,
        "--min-free-gpu-memory-gb",
        "20",
    ]
    if force:
        command.append("--overwrite")
    run(command, env)


def quantize_fallback(model: str, method: str, output: Path, force: bool, env: Dict[str, str]) -> None:
    command = [
        sys.executable,
        "-m",
        "edge_benchmark",
        "compress",
        "--model-path",
        str(BASE_MODELS[model]["path"]),
        "--model-name",
        model,
        "--compression-method",
        method,
        "--compressed-output-dir",
        str(output),
        "--cache-dir",
        str(HF_CACHE),
        "--hf-endpoint",
        HF_ENDPOINT,
        "--device",
        "cuda:0",
        "--device-map",
        "auto",
        "--dtype",
        "fp16",
        "--max-memory",
        MAX_MEMORY,
        "--min-free-gpu-memory-gb",
        "20",
        "--calibration-batch-size",
        "1",
        "--quant-bits",
        "4",
        "--group-size",
        "128",
    ]
    if method == "gptq":
        command.extend(
            [
                "--gptq-calibration-source", "c4",
                "--calibration-seed", "0",
                "--calibration-samples", "128",
                "--seqlen", "2048",
                "--gptq-damp-percent", "0.01",
            ]
        )
    else:
        command.extend(
            [
                "--awq-calibration-source", "pileval",
                "--awq-calibration-seed", "42",
                "--awq-calibration-samples", "128",
                "--awq-calibration-seqlen", "512",
                "--awq-grid-size", "20",
                "--awq-version", "GEMM",
            ]
        )
    if force:
        command.append("--overwrite-compressed")
    run(command, env)


def prepare_download(model: str, method: str, output: Path, force: bool, env: Dict[str, str]) -> None:
    if download_checkpoint(model, method, output, force, env):
        return
    if checkpoint_ready(output):
        return
    quarantine(output, "download-failed")
    if model == "Qwen3-8B" and method == "gptq":
        raise RuntimeError(
            "Qwen3 GPTQ 必须使用固定的 W4G128 checkpoint；AutoGPTQ 0.7.1 不支持本地量化 Qwen3。"
        )
    print(f"下载失败，改为本地生成：{model}/{method}", file=sys.stderr)
    quantize_fallback(model, method, output, force, env)


def write_config(paths: Dict[tuple[str, str], Path]) -> None:
    template = json.loads((PROJECT_ROOT / "configs" / "edge_4090_matrix.json").read_text(encoding="utf-8"))
    template["models"] = [
        {"name": name, "path": str(spec["path"])}
        for name, spec in BASE_MODELS.items()
    ]
    template["precompressed_paths"] = {
        model: {method: str(paths[(model, method)]) for method in METHODS}
        for model in BASE_MODELS
    }
    defaults = template["defaults"]
    defaults.update(
        {
            "output_root": str(OUTPUT_ROOT),
            "cuda_visible_devices": "0",
            "hf_cache_dir": str(HF_CACHE),
            "data_dir": str(DATASETS),
            "calibration_dataset_cache": str(DATASETS),
            "calibration_file": str(CALIBRATION_FILE),
            "prompt_file": str(PROMPT_FILE),
            "quant_bits": 4,
            "group_size": 128,
        }
    )
    template.setdefault("method_overrides", {}).setdefault("smoothquant", {})["quant_bits"] = 8
    OUTPUT_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_CONFIG.write_text(json.dumps(template, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def verify(paths: Dict[tuple[str, str], Path], env: Dict[str, str]) -> None:
    missing = [str(spec["path"]) for spec in BASE_MODELS.values() if not checkpoint_ready(spec["path"])]
    missing.extend(str(path) for path in paths.values() if not checkpoint_ready(path))
    if missing:
        raise RuntimeError(f"以下 checkpoint 不完整：{missing}")
    expected = {
        "gptq": {"weight_bits": 4, "group_size": 128},
        "awq": {"weight_bits": 4, "group_size": 128},
        "smoothquant": {"weight_bits": 8, "activation_bits": 8},
        "omniquant": {"weight_bits": 4, "activation_bits": 16, "group_size": 128},
    }
    failures = []
    for (model, method), path in paths.items():
        if method not in expected:
            continue
        status = inspect_quantization_storage(path)
        mismatch = {
            key: {"expected": value, "actual": status.get(key)}
            for key, value in expected[method].items()
            if status.get(key) != value
        }
        if status.get("is_real_quantized") is not True:
            mismatch["is_real_quantized"] = {"expected": True, "actual": status.get("is_real_quantized")}
        if mismatch:
            failures.append({"model": model, "method": method, "path": str(path), "mismatch": mismatch})
    if failures:
        raise RuntimeError(f"量化格式校验失败：{failures}")
    run([sys.executable, "tools/check_method_readiness.py", "--config", str(OUTPUT_CONFIG)], env)
    run(
        [
            sys.executable,
            "tools/prepare_target_paths.py",
            "--config",
            str(OUTPUT_CONFIG),
            "--output",
            str(OUTPUT_ROOT / "edge_target_paths_report.json"),
            "--fail-on-error",
        ],
        env,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--only-method", action="append", choices=METHODS, default=[], help="只准备指定压缩方法，其余复用已有 checkpoint。")
    parser.add_argument("--upgrade-smoothquant", action="store_true", help="复用旧 SmoothQuant 权重，仅升级 A8 运行配置。")
    args = parser.parse_args()
    for path in (MODEL_ROOT, COMPRESSED_ROOT, HF_CACHE, DATASETS, CALIBRATION_FILE.parent, PROMPT_FILE.parent):
        path.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(
        {
            "HF_ENDPOINT": HF_ENDPOINT,
            "HF_HOME": str(HF_CACHE),
            "HF_DATASETS_CACHE": str(DATASETS),
            "CUDA_VISIBLE_DEVICES": "0",
            "LLMCBENCH_QUIET": "1",
        }
    )
    os.environ.update(env)
    paths = checkpoint_paths()
    if args.upgrade_smoothquant:
        from edge_benchmark.adapted_quantization import adapted_checkpoint_metadata, upgrade_smoothquant_activation

        for model in BASE_MODELS:
            output = paths[(model, "smoothquant")]
            if not checkpoint_ready(output):
                raise RuntimeError(f"缺少可升级的 SmoothQuant checkpoint：{output}")
            changed = upgrade_smoothquant_activation(output)
            metadata = adapted_checkpoint_metadata(output)
            if metadata.get("schema_version", 1) < 2 or metadata.get("activation_bits") != 8:
                raise RuntimeError(f"无法升级为 W8A8：{output}")
            print(f"{'已升级' if changed else '已就绪'} SmoothQuant A8，量化权重保持不变：{output}")
    elif not args.verify_only:
        for model in BASE_MODELS:
            download_base(model, args.force and not args.only_method, env)
        for model in BASE_MODELS:
            for method in (method for method in METHODS if not args.only_method or method in args.only_method):
                output = paths[(model, method)]
                if method in {"gptq", "awq"}:
                    prepare_download(model, method, output, args.force, env)
                else:
                    compress_preset(model, method, output, args.force, env)
    write_config(paths)
    verify(paths, env)
    print(f"模型准备完成：{OUTPUT_CONFIG}")


if __name__ == "__main__":
    main()
