#!/usr/bin/env python3
"""Wait for GPU 1 and run the legacy H20 adapted matrix."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG = PROJECT_ROOT / "configs" / "edge_h20_adapted_full_matrix.json"
OUTPUT = Path("/data/outputs/llmcbench_h20_adapted_full")


def main() -> None:
    while True:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits", "-i", "1"],
            text=True,
        )
        utilization, memory = (int(item.strip()) for item in output.strip().split(","))
        if utilization <= 5 and memory <= 8000:
            break
        print(f"等待 GPU 1：利用率 {utilization}%，显存 {memory} MiB", flush=True)
        time.sleep(60)
    from tools.run_edge_matrix import build_parser, run_matrix

    args = build_parser().parse_args(
        ["--config", str(CONFIG), "--output-root", str(OUTPUT), "--stop-on-error", "--finalize"]
    )
    run_matrix(args)


if __name__ == "__main__":
    sys.path.insert(0, str(PROJECT_ROOT))
    main()
