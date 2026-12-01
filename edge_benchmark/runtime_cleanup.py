"""Release checkpoint state before the next sequential benchmark."""

from __future__ import annotations

import gc
import sys
import traceback
import weakref
from contextlib import contextmanager

import torch

from .gpu_memory import gpu_memory_snapshot, log_gpu_memory


def _clear_triton_arguments() -> int:
    """Drop tensor arguments retained by module-level autotuner instances."""
    cleared = 0
    visited = set()
    for name, module in list(sys.modules.items()):
        if not name.startswith(("auto_gptq.nn_modules.", "awq.modules.triton.", "gptqmodel.nn_modules.", "bitsandbytes.triton.", "bitsandbytes.backends.")):
            continue
        if module is None:
            continue
        for value in list(vars(module).values()):
            current = value
            while type(current).__module__.startswith(("triton.", "auto_gptq.nn_modules.triton_utils.custom_autotune", "gptqmodel.nn_modules.triton_utils")):
                if id(current) in visited:
                    break
                visited.add(id(current))
                # AutoGPTQ 0.7.1's CustomizedTritonAutoTuner.run() retains nargs
                # after a successful call; failed stock Triton calls can too.
                if hasattr(current, "nargs"):
                    current.nargs = None
                    cleared += 1
                copies = getattr(current, "restore_copies", None)
                if isinstance(copies, dict):
                    copies.clear()
                current = getattr(current, "fn", None)
    return cleared


def _detach_runtime_wrappers(runtime: dict) -> None:
    hflm = runtime.pop("hflm", None)
    if hflm is not None:
        for name in ("_model", "pretrained"):
            if hasattr(hflm, name):
                setattr(hflm, name, None)
    hooks = sys.modules.get("accelerate.hooks")
    remove = getattr(hooks, "remove_hook_from_module", None)
    if callable(remove) and isinstance(runtime.get("model"), torch.nn.Module):
        remove(runtime["model"], recurse=True)


def release_runtime(runtime: dict, baseline: dict | None = None) -> None:
    """Release native GPTQ handles as well as Python-owned model tensors."""
    errors = []
    model_ref = None
    if "model" in runtime:
        try:
            model_ref = weakref.ref(runtime["model"])
        except TypeError:
            pass
    devices = range(torch.cuda.device_count()) if torch.cuda.is_initialized() else ()
    for device in devices:
        try:
            torch.cuda.synchronize(device)
        except Exception as exc:
            errors.append(f"CUDA synchronize ({device}): {exc}")

    try:
        _detach_runtime_wrappers(runtime)
        triton_arguments_cleared = _clear_triton_arguments()
        dynamo = sys.modules.get("torch._dynamo")
        reset = getattr(dynamo, "reset", None)
        if callable(reset):
            reset()
    except Exception as exc:
        triton_arguments_cleared = 0
        errors.append(f"Runtime wrapper/cache cleanup: {exc}")

    # AutoGPTQ 0.7.1's ExLlama extensions retain matrices in C++ globals.
    # Their cleanup() frees those matrices and buffers; empty_cache() cannot.
    # Inspect loaded modules only, so cleanup never imports a new backend.
    for name in ("exllama_kernels", "exllamav2_kernels", "gptqmodel_exllama_kernels", "gptqmodel_exllamav2_kernels"):
        backend = sys.modules.get(name)
        cleanup = getattr(backend, "cleanup", None)
        if callable(cleanup):
            try:
                cleanup()
            except Exception as exc:
                errors.append(f"{name}.cleanup: {exc}")

    runtime.clear()
    gc.collect()
    if devices:
        clear_workspaces = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
        if callable(clear_workspaces):
            try:
                clear_workspaces()
            except Exception as exc:
                errors.append(f"cuBLAS workspace cleanup: {exc}")
    for device in devices:
        try:
            with torch.cuda.device(device):
                torch.cuda.empty_cache()
        except Exception as exc:
            errors.append(f"CUDA empty_cache ({device}): {exc}")
    if devices:
        alive = model_ref is not None and model_ref() is not None
        records = log_gpu_memory("after_checkpoint_cleanup", model_still_referenced=alive, triton_arguments_cleared=triton_arguments_cleared)
        if alive:
            errors.append("Previous model is still referenced after checkpoint cleanup")
        if baseline is not None:
            for record in records:
                original = baseline.get(record["device"], 0.0)
                if record["allocated_gb"] > original + 0.125:
                    errors.append(
                        f"cuda:{record['device']} still has {record['allocated_gb']:.2f}GB allocated "
                        f"after cleanup (baseline={original:.2f}GB); stopping before the next model"
                    )
    if errors:
        raise RuntimeError("Checkpoint cleanup failed: " + "; ".join(errors))


@contextmanager
def checkpoint_runtime():
    runtime = {}
    baseline = {}
    if torch.cuda.is_initialized():
        try:
            baseline = {record["device"]: record["allocated_gb"] for record in gpu_memory_snapshot()}
        except Exception:
            baseline = None
    try:
        yield runtime
    finally:
        error = sys.exc_info()[1]
        if error is not None:
            # Failed evaluation/load frames can still own the model and inputs.
            traceback.clear_frames(error.__traceback__)
        try:
            release_runtime(runtime, baseline)
        except Exception as exc:
            print(f"LLMCBENCH_PROGRESS\t模型清理失败：{exc}", flush=True)
            if error is None:
                raise
