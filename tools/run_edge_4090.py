#!/usr/bin/env python3
"""Run the prepared RTX 4090 benchmark matrix."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from tools.run_edge_matrix import build_parser as build_matrix_parser
from tools.run_edge_matrix import run_matrix
from edge_benchmark.console_report import METHOD_ORDER


RUNTIME_ROOT = Path(os.environ.get("LLMCBENCH_ROOT", PROJECT_ROOT / ".llmcbench")).expanduser()
DEFAULT_CONFIG = RUNTIME_ROOT / "outputs" / "llmcbench_edge_4090" / "edge_4090_prepared_models.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--cuda-visible-devices", default="0")
    parser.add_argument("--rerun", action="store_true", help="Re-run all evaluations without recompressing models.")
    parser.add_argument("--summary-only", action="store_true", help="只汇总已有结果，不运行模型或完成性检查。")
    parser.add_argument("--only-method", action="append", choices=METHOD_ORDER, default=[], help="只评测指定压缩方法。")
    args = parser.parse_args()
    config = Path(args.config).expanduser()
    if args.summary_only:
        from tools.summarize_available_results import DEFAULT_ROOT, summarize

        root = DEFAULT_ROOT
        if config.is_file():
            try:
                root = Path(json.loads(config.read_text(encoding="utf-8"))["defaults"]["output_root"])
            except (OSError, ValueError, KeyError, TypeError):
                pass
        summarize(root, only_method=args.only_method)
        return
    if not config.is_file():
        raise SystemExit(
            f"缺少已准备模型配置：{config}\n"
            "请先运行：bash scripts/prepare_4090_models.sh"
        )
    matrix_command = [
        "--config",
        str(config),
        "--cuda-visible-devices",
        args.cuda_visible_devices,
        "--stop-on-error",
        "--finalize",
    ]
    if args.rerun:
        matrix_command.append("--rerun")
    for method in args.only_method:
        matrix_command.extend(["--only-method", method])
    matrix_args = build_matrix_parser().parse_args(matrix_command)
    run_matrix(matrix_args)


if __name__ == "__main__":
    main()
