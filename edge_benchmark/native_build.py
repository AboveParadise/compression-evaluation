"""Prerequisites and diagnostics for Triton's native compiler."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from contextlib import contextmanager
from pathlib import Path


def check_native_build_dependencies() -> dict:
    compiler = os.environ.get("CC") or shutil.which("gcc") or shutil.which("clang")
    if not compiler or not shutil.which(compiler):
        raise RuntimeError("缺少 C 编译器，请执行：sudo apt install -y build-essential")
    include = Path(sysconfig.get_path("include"))
    if not (include / "Python.h").is_file():
        version = f"{sys.version_info.major}.{sys.version_info.minor}"
        raise RuntimeError(
            f"缺少 Python.h：{include / 'Python.h'}。"
            f"请执行：sudo apt install -y python{version}-dev"
        )
    return {"compiler": compiler, "python_include": str(include)}


@contextmanager
def capture_native_stderr():
    """Capture compiler fd 2 output, which redirect_stderr cannot intercept."""
    saved_stderr = os.dup(2)
    try:
        with tempfile.TemporaryFile() as native_log:
            sys.stderr.flush()
            os.dup2(native_log.fileno(), 2)
            try:
                yield
            except subprocess.CalledProcessError as exc:
                native_log.seek(0)
                detail = native_log.read().decode("utf-8", errors="replace")
                if detail and not exc.stderr:
                    exc.stderr = detail
                raise
            finally:
                os.dup2(saved_stderr, 2)
                native_log.seek(0)
                detail = native_log.read().decode("utf-8", errors="replace")
                if detail:
                    sys.stderr.write(detail)
                    sys.stderr.flush()
    finally:
        os.close(saved_stderr)


def format_runtime_error(exc: Exception) -> str:
    message = f"{type(exc).__name__}: {exc}"
    if isinstance(exc, subprocess.CalledProcessError) and exc.stderr:
        if isinstance(exc.cmd, (list, tuple)) and exc.cmd:
            executable = Path(str(exc.cmd[0])).name
            message = f"CalledProcessError: {executable} 执行失败（退出码 {exc.returncode}）"
        stderr = exc.stderr
        if isinstance(stderr, bytes):
            stderr = stderr.decode("utf-8", errors="replace")
        message += "\n" + stderr.strip()[-3000:]
    return message
