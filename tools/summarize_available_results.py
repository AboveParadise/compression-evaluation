#!/usr/bin/env python3
"""Summarize all available benchmark outputs without completion gates."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from edge_benchmark.console_report import matrix_result_tables
from tools.collect_edge_results import collect, write_outputs
from edge_benchmark.theoretical_compute import update_theoretical_rows

DEFAULT_ROOT = Path(os.environ.get("LLMCBENCH_ROOT", PROJECT_ROOT / ".llmcbench")) / "outputs" / "llmcbench_edge_4090"


def summarize(root: Path, only_model=(), only_method=()) -> dict:
    root = root.expanduser()
    rows = collect(root, inspect_checkpoints=False)
    rows = [row for row in rows if (not only_model or row["model_name"] in only_model) and (not only_method or row["compression_method"] in (*only_method, "dense"))]
    update_theoretical_rows(rows)
    output_json, output_csv = root / "matrix_results.json", root / "matrix_results.csv"
    report_path = root / "edge_report.md"
    write_outputs(rows, output_json, output_csv)
    tables = matrix_result_tables(rows)
    report_path.write_text("# 端侧大模型评测结果\n\n" + tables + "\n", encoding="utf-8")
    report = {
        "ok": True,
        "mode": "available_results",
        "output_root": str(root),
        "row_count": len(rows),
        "complete_row_count": sum(row.get("result_status") == "complete" for row in rows),
        "partial_row_count": sum(row.get("result_status") != "complete" for row in rows),
        "results_json": str(output_json),
        "results_csv": str(output_csv),
        "edge_report": str(report_path),
        "unreadable_result_files": [
            {"model": row["model_name"], "method": row["compression_method"], "files": row["unreadable_result_files"]}
            for row in rows if row.get("unreadable_result_files")
        ],
    }
    (root / "matrix_finalize_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(tables, flush=True)
    print(f"\n已汇总 {len(rows)} 个模型/方法的已有结果：{output_csv}", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(DEFAULT_ROOT))
    args = parser.parse_args()
    summarize(Path(args.root))


if __name__ == "__main__":
    main()
