#!/usr/bin/env python3
"""Create the repository-local LLMCBench directory tree."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / ".llmcbench"


def main() -> None:
    for name in (
        "models/precompressed",
        "hf_cache",
        "datasets",
        "calibration",
        "prompts",
        "outputs/llmcbench_edge_4090",
    ):
        (ROOT / name).mkdir(parents=True, exist_ok=True)
    print(f"本地工作目录已准备：{ROOT}")


if __name__ == "__main__":
    main()
