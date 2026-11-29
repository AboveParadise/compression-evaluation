#!/usr/bin/env python3
"""Install and verify the repository-local RTX 4090 runtime."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_ROOT = Path(os.environ.get("LLMCBENCH_ROOT", PROJECT_ROOT / ".llmcbench")).expanduser()
VENV_DIR = RUNTIME_ROOT / "venv"
PYPI_INDEX = "https://pypi.tuna.tsinghua.edu.cn/simple"
PYTORCH_INDEX = "https://mirror.sjtu.edu.cn/pytorch-wheels/cu124"
TORCH_PACKAGES = ("torch==2.6.0", "torchvision==0.21.0", "torchaudio==2.6.0")
MODELSCOPE_PACKAGE = "modelscope>=1.20,<2"
CONSTRAINTS = PROJECT_ROOT / "constraints-cu124.txt"
REPORT = RUNTIME_ROOT / "outputs" / "llmcbench_edge_4090" / "edge_env_report.json"
CHECK_BUILD_CODE = "from edge_benchmark.native_build import check_native_build_dependencies; check_native_build_dependencies()"


def run(command: list[str], env: dict[str, str]) -> None:
    subprocess.run(command, cwd=PROJECT_ROOT, env=env, check=True)


def python310() -> str:
    candidate = shutil.which("python3.10")
    if candidate:
        return candidate
    candidate = shutil.which("python3")
    if candidate:
        proc = subprocess.run(
            [candidate, "-c", "import sys; raise SystemExit(sys.version_info[:2] != (3, 10))"],
            check=False,
        )
        if proc.returncode == 0:
            return candidate
    raise SystemExit("需要 Python 3.10，请先安装 python3.10 和 python3.10-venv。")


def install(venv_python: Path, env: dict[str, str]) -> None:
    pip = [str(venv_python), "-m", "pip"]
    run([*pip, "install", "--upgrade", "pip", "setuptools", "wheel"], env)
    run(
        [
            *pip,
            "install",
            "--constraint",
            str(CONSTRAINTS),
            "--index-url",
            PYTORCH_INDEX,
            *TORCH_PACKAGES,
        ],
        env,
    )
    run(
        [
            *pip,
            "install",
            "--constraint",
            str(CONSTRAINTS),
            "--index-url",
            PYPI_INDEX,
            "-r",
            "requirements.txt",
            MODELSCOPE_PACKAGE,
        ],
        env,
    )
    run(
        [
            *pip,
            "install",
            "--constraint",
            str(CONSTRAINTS),
            "--index-url",
            PYPI_INDEX,
            "-r",
            "requirements-optional.txt",
        ],
        env,
    )


VERIFY_CODE = r'''
import json
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path
import bitsandbytes
import modelscope
import torch
import transformers
import triton
from edge_benchmark.native_build import check_native_build_dependencies
from triton.backends.nvidia.driver import CudaUtils

report = Path(sys.argv[1])
native_build = check_native_build_dependencies()
report.parent.mkdir(parents=True, exist_ok=True)
previous_cache = os.environ.get("TRITON_CACHE_DIR")
try:
    with tempfile.TemporaryDirectory(prefix="native-build-", dir=report.parent) as cache:
        os.environ["TRITON_CACHE_DIR"] = cache
        CudaUtils()
finally:
    if previous_cache is None:
        os.environ.pop("TRITON_CACHE_DIR", None)
    else:
        os.environ["TRITON_CACHE_DIR"] = previous_cache
assert sys.version_info[:2] == (3, 10), sys.version
assert torch.__version__.split("+", 1)[0] == "2.6.0", torch.__version__
assert torch.version.cuda and torch.version.cuda.startswith("12."), torch.version.cuda
assert torch.backends.cudnn.version() is not None
assert torch.cuda.is_available(), "CUDA is not available"
gpu = torch.cuda.get_device_properties(0)
assert "4090" in gpu.name, gpu.name
assert gpu.total_memory / 1024**3 >= 23
cli = subprocess.run([sys.executable, "-m", "edge_benchmark", "--help"], capture_output=True, text=True)
assert cli.returncode == 0, cli.stderr
payload = {
    "ok": True,
    "python": platform.python_version(),
    "torch": torch.__version__,
    "torch_cuda": torch.version.cuda,
    "cudnn": torch.backends.cudnn.version(),
    "bitsandbytes": getattr(bitsandbytes, "__version__", None),
    "modelscope": getattr(modelscope, "__version__", None),
    "transformers": transformers.__version__,
    "triton": triton.__version__,
    "native_build": native_build,
    "triton_cuda_utils": "compiled_and_loaded",
    "gpu": gpu.name,
    "gpu_total_gb": gpu.total_memory / 1024**3,
}
report.parent.mkdir(parents=True, exist_ok=True)
report.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print("环境验证通过：", payload["python"], payload["torch"], payload["gpu"])
'''


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    env = os.environ.copy()
    env.update(
        {
            "PIP_INDEX_URL": PYPI_INDEX,
            "PIP_TRUSTED_HOST": "pypi.tuna.tsinghua.edu.cn mirror.sjtu.edu.cn",
            "PIP_DEFAULT_TIMEOUT": "600",
            "PIP_RETRIES": "20",
            "PIP_CONSTRAINT": str(CONSTRAINTS),
            "CUDA_VISIBLE_DEVICES": "0",
        }
    )
    venv_python = VENV_DIR / "bin" / "python3"
    if not args.verify_only:
        run([python310(), "-m", "venv", str(VENV_DIR)], env)
        run([str(venv_python), "-c", CHECK_BUILD_CODE], env)
        install(venv_python, env)
    if not venv_python.is_file():
        raise SystemExit(f"虚拟环境不存在：{venv_python}")
    run([str(venv_python), "-c", VERIFY_CODE, str(REPORT)], env)


if __name__ == "__main__":
    main()
