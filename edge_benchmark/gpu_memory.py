"""Estimate startup memory for locally verified packed quantized checkpoints."""

from __future__ import annotations

import json
import os
from pathlib import Path

import torch

from .checkpoint_inspection import inspect_quantization_storage

GIB = 1024 ** 3
QUANTIZED_WORKSPACE_GB = 4.0


def memory_requirement(args) -> dict:
    requested = float(getattr(args, "min_free_gpu_memory_gb", 0.0) or 0.0)
    result = {"required_gb": requested, "basis": "fixed_minimum"}
    if requested <= 0 or not getattr(args, "auto_quantized_memory_budget", False):
        return result
    if getattr(args, "command", "") == "compress":
        return result
    if getattr(args, "compression_method", "") not in {"gptq", "awq"}:
        return result
    checkpoint = Path(args.model_path).expanduser()
    try:
        storage = inspect_quantization_storage(checkpoint)
        if (storage.get("is_real_quantized") is not True
                or storage.get("format") != "packed_integer"
                or storage.get("weight_bits") != 4):
            return result
        weights = sum(path.stat().st_size for path in checkpoint.glob("*.safetensors"))
        config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
        heads = int(config["num_attention_heads"])
        kv_heads = int(config.get("num_key_value_heads", heads))
        head_dim = int(config.get("head_dim") or int(config["hidden_size"]) // heads)
        layers = int(config["num_hidden_layers"])
        accuracy_batch = int(getattr(args, "batch_size", 1))
        batch = max(accuracy_batch, int(getattr(args, "deployment_batch_size", 1)), 1)
        sequence = max(int(getattr(args, "seqlen", 2048)), int(getattr(args, "input_length", 2048)))
        sequence += int(getattr(args, "max_new_tokens", 128))
        if min(weights, heads, kv_heads, head_dim, layers, sequence) <= 0:
            return result
    except (OSError, ValueError, TypeError, KeyError, ZeroDivisionError):
        return result
    # FP16 KV tensors: keys and values for every layer, head and input token.
    kv_cache_gb = 2 * layers * kv_heads * head_dim * sequence * batch * 2 / GIB
    weights_gb = weights / GIB
    workspace_gb = QUANTIZED_WORKSPACE_GB * batch
    return {
        "required_gb": min(requested, weights_gb + kv_cache_gb + workspace_gb),
        "basis": "packed_checkpoint_plus_kv_and_workspace",
        "weight_files_gb": weights_gb,
        "kv_cache_gb": kv_cache_gb,
        "workspace_gb": workspace_gb,
        "fixed_minimum_gb": requested,
    }


def gpu_memory_snapshot() -> list:
    records = []
    for index in range(torch.cuda.device_count()):
        free, total = torch.cuda.mem_get_info(index)
        records.append({
            "device": index,
            "free_gb": free / GIB,
            "total_gb": total / GIB,
            "allocated_gb": torch.cuda.memory_allocated(index) / GIB,
            "reserved_gb": torch.cuda.memory_reserved(index) / GIB,
        })
    return records


def log_gpu_memory(stage: str, **fields) -> list:
    try:
        records = gpu_memory_snapshot()
    except Exception as exc:
        fields["snapshot_error"] = str(exc)
        records = []
    print("LLMCBENCH_GPU_MEMORY\t" + json.dumps({
        "pid": os.getpid(), "stage": stage, "gpus": records, **fields,
    }, ensure_ascii=False), flush=True)
    return records
