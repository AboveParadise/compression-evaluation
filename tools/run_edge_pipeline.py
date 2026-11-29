#!/usr/bin/env python3
"""Translate one matrix job into the edge_benchmark pipeline command."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


DEFAULTS = {
    "HF_ENDPOINT": "https://hf-mirror.com",
    "CUDA_VISIBLE_DEVICES": "0",
    "BASE_MODEL_PATH": "/path/to/prepared/model",
    "MODEL_NAME": "LLaMA3-8B",
    "COMPRESSION_METHOD": "dense",
    "HF_CACHE_DIR": ".llmcbench/hf_cache",
    "DATA_DIR": ".llmcbench/datasets",
    "OUTPUT_ROOT": ".llmcbench/outputs/pipeline",
    "DEVICE_MAP": "auto",
    "DTYPE": "fp16",
    "SEQLEN": "2048",
    "CALIBRATION_SAMPLES": "128",
    "CALIBRATION_BATCH_SIZE": "1",
    "PRUNING_CALIBRATION_SOURCE": "c4",
    "CALIBRATION_SEED": "0",
    "CALIBRATION_DATASET": "allenai/c4",
    "CALIBRATION_DATASET_CONFIG": "allenai--c4",
    "CALIBRATION_C4_DATA_FILE": "en/c4-train.00000-of-01024.json.gz",
    "CALIBRATION_C4_REVISION": "1588ec454efa1a09f29cd18ddd04fe05fc8653a2",
    "SPARSITY": "0.5",
    "PRUNE_PATTERN": "unstructured",
    "SPARSEGPT_BLOCKSIZE": "128",
    "SPARSEGPT_PERCDAMP": "0.01",
    "PRUNING_BUFFER_DEVICE": "cpu",
    "QUANT_BITS": "4",
    "GROUP_SIZE": "128",
    "GPTQ_CALIBRATION_SOURCE": "c4",
    "GPTQ_DAMP_PERCENT": "0.01",
    "AWQ_CALIBRATION_SOURCE": "pileval",
    "AWQ_CALIBRATION_SEED": "42",
    "AWQ_CALIBRATION_SAMPLES": "128",
    "AWQ_CALIBRATION_SEQLEN": "512",
    "AWQ_GRID_SIZE": "20",
    "SMOOTHQUANT_CALIBRATION_SOURCE": "pile_validation",
    "SMOOTHQUANT_CALIBRATION_SENTENCES": "512",
    "SMOOTHQUANT_ALPHA_SELECTION": "official_grid_search",
    "OMNIQUANT_ABITS": "16",
    "OMNIQUANT_EPOCHS": "20",
    "OMNIQUANT_NSAMPLES": "128",
    "OMNIQUANT_SEQLEN": "2048",
    "OMNIQUANT_SEED": "2",
    "OMNIQUANT_CALIBRATION_SOURCE": "wikitext2",
    "MIN_FREE_GPU_MEMORY_GB": "20",
    "AUTO_QUANTIZED_MEMORY_BUDGET": "1",
    "TASKS": "mmlu,arc_challenge,hellaswag,piqa,winogrande",
    "BATCH_SIZE": "1",
    "INPUT_LENGTH": "2048",
    "MAX_NEW_TOKENS": "128",
    "DEPLOYMENT_BATCH_SIZE": "1",
    "SPARSITY_SAMPLE_TENSORS": "-1",
    "WARMUP": "1",
    "REPEAT": "3",
    "DEPLOYMENT_MEMORY_LIMIT_GB": "24",
    "MAX_MEMORY": "0:22GiB,cpu:120GiB",
}


def value(name: str) -> str:
    return os.environ.get(name, DEFAULTS.get(name, ""))


def add(args: List[str], flag: str, name: str) -> None:
    resolved = value(name)
    if resolved:
        args.extend([flag, resolved])


def enabled(name: str) -> bool:
    return value(name) == "1"


def build_args() -> List[str]:
    args = [
        "pipeline",
        "--model-path", value("BASE_MODEL_PATH"),
        "--model-name", value("MODEL_NAME"),
        "--base-model-repository", value("BASE_MODEL_REPOSITORY"),
        "--base-model-revision", value("BASE_MODEL_REVISION"),
        "--base-model-attestation-path", value("BASE_MODEL_ATTESTATION_PATH"),
        "--compression-method", value("COMPRESSION_METHOD"),
        "--cache-dir", value("HF_CACHE_DIR"),
        "--hf-endpoint", value("HF_ENDPOINT"),
        "--device", "cuda:0",
        "--device-map", value("DEVICE_MAP"),
        "--dtype", value("DTYPE"),
        "--seqlen", value("SEQLEN"),
        "--calibration-samples", value("CALIBRATION_SAMPLES"),
        "--calibration-batch-size", value("CALIBRATION_BATCH_SIZE"),
        "--pruning-calibration-source", value("PRUNING_CALIBRATION_SOURCE"),
        "--calibration-seed", value("CALIBRATION_SEED"),
        "--calibration-dataset", value("CALIBRATION_DATASET"),
        "--calibration-dataset-config", value("CALIBRATION_DATASET_CONFIG"),
        "--calibration-c4-data-file", value("CALIBRATION_C4_DATA_FILE"),
        "--calibration-c4-revision", value("CALIBRATION_C4_REVISION"),
        "--sparsity", value("SPARSITY"),
        "--prune-pattern", value("PRUNE_PATTERN"),
        "--sparsegpt-blocksize", value("SPARSEGPT_BLOCKSIZE"),
        "--sparsegpt-percdamp", value("SPARSEGPT_PERCDAMP"),
        "--pruning-buffer-device", value("PRUNING_BUFFER_DEVICE"),
        "--quant-bits", value("QUANT_BITS"),
        "--group-size", value("GROUP_SIZE"),
        "--gptq-calibration-source", value("GPTQ_CALIBRATION_SOURCE"),
        "--gptq-damp-percent", value("GPTQ_DAMP_PERCENT"),
        "--awq-calibration-source", value("AWQ_CALIBRATION_SOURCE"),
        "--awq-calibration-seed", value("AWQ_CALIBRATION_SEED"),
        "--awq-calibration-samples", value("AWQ_CALIBRATION_SAMPLES"),
        "--awq-calibration-seqlen", value("AWQ_CALIBRATION_SEQLEN"),
        "--awq-grid-size", value("AWQ_GRID_SIZE"),
        "--smoothquant-calibration-source", value("SMOOTHQUANT_CALIBRATION_SOURCE"),
        "--smoothquant-calibration-sentences", value("SMOOTHQUANT_CALIBRATION_SENTENCES"),
        "--smoothquant-alpha-selection", value("SMOOTHQUANT_ALPHA_SELECTION"),
        "--omniquant-abits", value("OMNIQUANT_ABITS"),
        "--omniquant-epochs", value("OMNIQUANT_EPOCHS"),
        "--omniquant-nsamples", value("OMNIQUANT_NSAMPLES"),
        "--omniquant-seqlen", value("OMNIQUANT_SEQLEN"),
        "--omniquant-seed", value("OMNIQUANT_SEED"),
        "--omniquant-calibration-source", value("OMNIQUANT_CALIBRATION_SOURCE"),
        "--min-free-gpu-memory-gb", value("MIN_FREE_GPU_MEMORY_GB"),
        "--data-dir", value("DATA_DIR"),
        "--tasks", value("TASKS"),
        "--batch-size", value("BATCH_SIZE"),
        "--input-length", value("INPUT_LENGTH"),
        "--max-new-tokens", value("MAX_NEW_TOKENS"),
        "--deployment-batch-size", value("DEPLOYMENT_BATCH_SIZE"),
        "--sparsity-sample-tensors", value("SPARSITY_SAMPLE_TENSORS"),
        "--warmup", value("WARMUP"),
        "--repeat", value("REPEAT"),
        "--deployment-memory-limit-gb", value("DEPLOYMENT_MEMORY_LIMIT_GB"),
        "--output-root", value("OUTPUT_ROOT"),
        "--max-memory", value("MAX_MEMORY"),
    ]
    for flag, name in (
        ("--calibration-file", "CALIBRATION_FILE"),
        ("--calibration-dataset-cache", "CALIBRATION_DATASET_CACHE"),
        ("--revision", "REVISION"),
        ("--prompt-file", "PROMPT_FILE"),
        ("--external-command", "EXTERNAL_COMMAND"),
        ("--smoothquant-alpha", "SMOOTHQUANT_ALPHA"),
        ("--smoothquant-official-code-dir", "SMOOTHQUANT_OFFICIAL_CODE_DIR"),
        ("--smoothquant-official-repository", "SMOOTHQUANT_OFFICIAL_REPOSITORY"),
        ("--smoothquant-official-commit", "SMOOTHQUANT_OFFICIAL_COMMIT"),
        ("--omniquant-official-code-dir", "OMNIQUANT_OFFICIAL_CODE_DIR"),
        ("--omniquant-official-repository", "OMNIQUANT_OFFICIAL_REPOSITORY"),
        ("--omniquant-official-commit", "OMNIQUANT_OFFICIAL_COMMIT"),
        ("--awq-version", "AWQ_VERSION"),
        ("--paper-protocol", "PAPER_PROTOCOL"),
        ("--attn-implementation", "ATTN_IMPLEMENTATION"),
        ("--num-fewshot", "NUM_FEWSHOT"),
        ("--limit", "LIMIT"),
    ):
        add(args, flag, name)
    for flag, name in (
        ("--prune-lm-head", "PRUNE_LM_HEAD"),
        ("--desc-act", "DESC_ACT"),
        ("--gptq-true-sequential", "GPTQ_TRUE_SEQUENTIAL"),
        ("--gptq-static-groups", "GPTQ_STATIC_GROUPS"),
        ("--gptq-asymmetric", "GPTQ_ASYMMETRIC"),
        ("--omniquant-lwc", "OMNIQUANT_LWC"),
        ("--omniquant-let", "OMNIQUANT_LET"),
        ("--omniquant-aug-loss", "OMNIQUANT_AUG_LOSS"),
        ("--target-model-adaptation", "TARGET_MODEL_ADAPTATION"),
        ("--require-paper-protocol-attestation", "REQUIRE_PAPER_PROTOCOL_ATTESTATION"),
        ("--overwrite-compressed", "OVERWRITE_COMPRESSED"),
        ("--use-precompressed", "USE_PRECOMPRESSED"),
        ("--reuse-existing-compressed", "REUSE_EXISTING_COMPRESSED"),
        ("--auto-quantized-memory-budget", "AUTO_QUANTIZED_MEMORY_BUDGET"),
        ("--skip-accuracy", "SKIP_ACCURACY"),
        ("--split-accuracy-tasks", "SPLIT_ACCURACY_TASKS"),
        ("--continue-on-accuracy-error", "CONTINUE_ON_ACCURACY_ERROR"),
        ("--skip-deploy", "SKIP_DEPLOY"),
        ("--skip-resource", "SKIP_RESOURCE"),
    ):
        if enabled(name):
            args.append(flag)
    return args


def main() -> None:
    from edge_benchmark.cli import main as edge_main

    edge_main(build_args())


if __name__ == "__main__":
    main()
