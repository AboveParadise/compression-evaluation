"""Release checkpoint state before the next sequential benchmark."""

from __future__ import annotations

import gc
import sys
import traceback
from contextlib import contextmanager

import torch


def release_runtime(runtime: dict) -> None:
    """Release native GPTQ handles as well as Python-owned model tensors."""
    errors = []
    devices = range(torch.cuda.device_count()) if torch.cuda.is_initialized() else ()
    for device in devices:
        try:
            torch.cuda.synchronize(device)
        except Exception as exc:
            errors.append(f"CUDA synchronize ({device}): {exc}")

    # AutoGPTQ 0.7.1's ExLlama extensions retain matrices in C++ globals.
    # Their cleanup() frees those matrices and buffers; empty_cache() cannot.
    # Inspect loaded modules only, so cleanup never imports a new backend.
    for name in ("exllama_kernels", "exllamav2_kernels"):
        backend = sys.modules.get(name)
        cleanup = getattr(backend, "cleanup", None)
        if callable(cleanup):
            try:
                cleanup()
            except Exception as exc:
                errors.append(f"{name}.cleanup: {exc}")

    runtime.clear()
    gc.collect()
    for device in devices:
        try:
            with torch.cuda.device(device):
                torch.cuda.empty_cache()
        except Exception as exc:
            errors.append(f"CUDA empty_cache ({device}): {exc}")
    if errors:
        raise RuntimeError("Checkpoint cleanup failed: " + "; ".join(errors))


@contextmanager
def checkpoint_runtime():
    runtime = {}
    try:
        yield runtime
    finally:
        error = sys.exc_info()[1]
        if error is not None:
            # Failed evaluation/load frames can still own the model and inputs.
            traceback.clear_frames(error.__traceback__)
        try:
            release_runtime(runtime)
        except Exception as exc:
            if error is None:
                raise
            print(f"LLMCBENCH_PROGRESS\t模型清理失败：{exc}", flush=True)
