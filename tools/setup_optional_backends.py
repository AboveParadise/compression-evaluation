#!/usr/bin/env python3
"""Install the optional compression backends with the pinned Torch constraint."""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import os
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONSTRAINTS = PROJECT_ROOT / "constraints-cu124.txt"
REQUIREMENTS = PROJECT_ROOT / "requirements-optional.txt"
PYPI_INDEX = "https://pypi.tuna.tsinghua.edu.cn/simple"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report",
        default=str(PROJECT_ROOT / ".llmcbench" / "outputs" / "llmcbench_edge_4090" / "edge_optional_backends_report.json"),
    )
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    env = os.environ.copy()
    env.update(
        {
            "PIP_INDEX_URL": PYPI_INDEX,
            "PIP_TRUSTED_HOST": "pypi.tuna.tsinghua.edu.cn",
            "PIP_DEFAULT_TIMEOUT": "600",
            "PIP_RETRIES": "20",
            "PIP_CONSTRAINT": str(CONSTRAINTS),
        }
    )
    if not args.check_only:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--constraint",
                str(CONSTRAINTS),
                "--index-url",
                PYPI_INDEX,
                "-r",
                str(REQUIREMENTS),
            ],
            cwd=PROJECT_ROOT,
            env=env,
            check=True,
        )
    imports = {}
    for module, package in (
        ("bitsandbytes", "bitsandbytes"),
        ("optimum", "optimum"),
        ("auto_gptq", "auto-gptq"),
        ("awq", "autoawq"),
        ("compressed_tensors", "compressed-tensors"),
    ):
        try:
            imported = importlib.import_module(module)
            imports[module] = {
                "ok": True,
                "version": getattr(imported, "__version__", None) or importlib.metadata.version(package),
            }
        except Exception as exc:
            imports[module] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    report = {
        "ok": all(item["ok"] for item in imports.values()),
        "check_only": args.check_only,
        "imports": imports,
    }
    output = Path(args.report).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if not report["ok"]:
        raise SystemExit(f"可选后端安装后仍有导入失败，详情见：{output}")
    print(f"可选后端安装完成：{output}")


if __name__ == "__main__":
    main()
