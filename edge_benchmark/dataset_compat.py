"""Route lm-eval dataset identifiers to prepared repository-local snapshots."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, MutableMapping, Optional


SNAPSHOT_DIR_BY_DATASET = {
    "cais/mmlu": "cais--mmlu",
    "allenai/ai2_arc": "allenai--ai2_arc",
    "hellaswag": "Rowan--hellaswag",
    "Rowan/hellaswag": "Rowan--hellaswag",
    "baber/piqa": "baber--piqa",
    "winogrande": "allenai--winogrande",
    "allenai/winogrande": "allenai--winogrande",
}


def configure_local_dataset_environment(
    env: MutableMapping[str, str], data_dir: Optional[str]
) -> Optional[Path]:
    """Configure one cache path and enable offline snapshots when available."""
    if not data_dir:
        return None
    cache = Path(data_dir).expanduser().resolve()
    env["HF_DATASETS_CACHE"] = str(cache)
    snapshot_root = cache / "snapshots"
    if not snapshot_root.is_dir():
        return None
    env["LLMCBENCH_DATASET_SNAPSHOT_ROOT"] = str(snapshot_root)
    env["HF_DATASETS_OFFLINE"] = "1"
    env["HF_HUB_OFFLINE"] = "1"
    return snapshot_root


def apply_local_dataset_snapshot_patch() -> Dict[str, str]:
    """Patch datasets.load_dataset before lm-eval constructs its tasks."""
    snapshot_root_value = os.environ.get("LLMCBENCH_DATASET_SNAPSHOT_ROOT")
    if not snapshot_root_value:
        return {}

    snapshot_root = Path(snapshot_root_value).expanduser().resolve()
    replacements = {
        dataset_id: str(snapshot_root / directory)
        for dataset_id, directory in SNAPSHOT_DIR_BY_DATASET.items()
        if (snapshot_root / directory).is_dir()
    }
    if not replacements:
        return {}

    import datasets

    original = datasets.load_dataset
    if getattr(original, "_llmcbench_local_snapshot_patch", False):
        return dict(getattr(original, "_llmcbench_replacements", replacements))

    def patched_load_dataset(*args, **kwargs):
        positional = list(args)
        requested = positional[0] if positional else kwargs.get("path")
        replacement = replacements.get(str(requested))
        if replacement:
            if positional:
                positional[0] = replacement
            else:
                kwargs["path"] = replacement
        return original(*positional, **kwargs)

    patched_load_dataset._llmcbench_local_snapshot_patch = True  # type: ignore[attr-defined]
    patched_load_dataset._llmcbench_replacements = replacements  # type: ignore[attr-defined]
    datasets.load_dataset = patched_load_dataset
    datasets.config.HF_DATASETS_OFFLINE = True
    try:
        import huggingface_hub.constants

        huggingface_hub.constants.HF_HUB_OFFLINE = True
    except (ImportError, AttributeError):
        pass
    if os.environ.get("LLMCBENCH_QUIET") != "1":
        print(f"[dataset] using local snapshots: {snapshot_root}", file=sys.stderr)
    return replacements
