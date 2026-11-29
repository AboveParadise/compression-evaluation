"""Verify native compiler errors survive the benchmark log filter."""

import contextlib
import io
import json
import os
import shutil
import subprocess
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from edge_benchmark import native_build


class NativeBuildTests(unittest.TestCase):
    def test_missing_python_headers_provide_matching_package(self):
        with tempfile.TemporaryDirectory() as root, \
                mock.patch.object(native_build.sysconfig, "get_path", return_value=root), \
                mock.patch.object(native_build.sys, "version_info", types.SimpleNamespace(major=3, minor=10)), \
                mock.patch.object(native_build.shutil, "which", return_value="/usr/bin/gcc"):
            with self.assertRaisesRegex(RuntimeError, "python3.10-dev"):
                native_build.check_native_build_dependencies()

    def test_missing_compiler_provides_system_package(self):
        with mock.patch.dict(os.environ, {"CC": ""}), \
                mock.patch.object(native_build.shutil, "which", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "build-essential"):
                native_build.check_native_build_dependencies()

    def test_existing_headers_and_compiler_pass(self):
        with tempfile.TemporaryDirectory() as root, \
                mock.patch.dict(os.environ, {"CC": "/usr/bin/gcc"}), \
                mock.patch.object(native_build.sysconfig, "get_path", return_value=root), \
                mock.patch.object(native_build.shutil, "which", return_value="/usr/bin/gcc"):
            (Path(root) / "Python.h").touch()
            result = native_build.check_native_build_dependencies()
            self.assertEqual(result, {"compiler": "/usr/bin/gcc", "python_include": root})

    @unittest.skipUnless(shutil.which("gcc"), "gcc unavailable")
    def test_real_compiler_error_is_attached_and_fd_restored(self):
        stderr_before = os.fstat(2)
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as root:
            source = Path(root) / "probe.c"
            source.write_text('#include "llmcbench_missing_header.h"\n')
            with contextlib.redirect_stderr(output):
                try:
                    with native_build.capture_native_stderr():
                        subprocess.check_call([shutil.which("gcc"), "-fsyntax-only", str(source)])
                except subprocess.CalledProcessError as exc:
                    self.assertIn("llmcbench_missing_header.h", exc.stderr)
                    self.assertIn("fatal error:", native_build.format_runtime_error(exc))
                else:
                    self.fail("Expected compilation failure")
        self.assertEqual(os.fstat(2), stderr_before)
        self.assertIn("fatal error:", output.getvalue())

    @unittest.skipUnless(shutil.which("gcc"), "gcc unavailable")
    def test_real_compiler_error_reaches_terminal_and_job_log(self):
        from tools.run_edge_matrix import _run_with_progress_output

        terminal = io.StringIO()
        with tempfile.TemporaryDirectory() as root:
            source = Path(root) / "probe.c"
            source.write_text('#include "llmcbench_missing_header.h"\n')
            log = Path(root) / "job.log"

            def fail():
                subprocess.check_call([shutil.which("gcc"), "-fsyntax-only", str(source)])

            with contextlib.redirect_stdout(terminal):
                code = _run_with_progress_output(os.environ.copy(), log, "compiler probe", fail)
            self.assertEqual(code, 1)
            self.assertIn("llmcbench_missing_header.h", log.read_text())
            self.assertIn("fatal error:", terminal.getvalue())

    def test_nested_capture_preserves_compiler_stderr(self):
        terminal = io.StringIO()
        error = subprocess.CalledProcessError(1, ["gcc", "main.c"])
        with contextlib.redirect_stderr(terminal), self.assertRaises(subprocess.CalledProcessError):
            with native_build.capture_native_stderr():
                with native_build.capture_native_stderr():
                    os.write(2, b"main.c:1: fatal error: Python.h: No such file\n")
                    raise error
        self.assertIn("Python.h", error.stderr)
        self.assertEqual(terminal.getvalue().count("fatal error:"), 1)

    @unittest.skipUnless(shutil.which("gcc"), "gcc unavailable")
    def test_real_linker_error_is_visible(self):
        from tools.run_edge_matrix import _run_with_progress_output

        terminal = io.StringIO()
        with tempfile.TemporaryDirectory() as root:
            source = Path(root) / "probe.c"
            source.write_text("int main(void) { return 0; }\n")
            log = Path(root) / "job.log"

            def fail():
                subprocess.check_call([
                    shutil.which("gcc"), str(source), "-lllmcbench_missing_library",
                    "-o", str(Path(root) / "probe"),
                ])

            with contextlib.redirect_stdout(terminal):
                code = _run_with_progress_output(os.environ.copy(), log, "linker probe", fail)
            self.assertEqual(code, 1)
            self.assertIn("cannot find -l", log.read_text())
            self.assertIn("cannot find -l", terminal.getvalue())

    def test_deployment_report_preserves_compiler_detail(self):
        from edge_benchmark import cli

        with tempfile.TemporaryDirectory() as root, \
                mock.patch.object(cli, "_runtime_metadata", return_value={}), \
                mock.patch.dict(os.environ, {"LLMCBENCH_QUIET": "1"}):
            report = Path(root) / "deployment.json"
            args = cli.build_parser().parse_args([
                "deploy", "--model-name", "LLaMA3-8B", "--model-path", root,
                "--compression-method", "awq", "--output", str(report),
            ])
            error = subprocess.CalledProcessError(
                1, ["gcc", "main.c"], stderr="main.c:1: fatal error: Python.h: No such file"
            )
            cli._write_deployment_error(args, error)
            self.assertIn("Python.h: No such file", json.loads(report.read_text())["deployment_error"])

    def test_runtime_error_remains_readable(self):
        self.assertEqual(native_build.format_runtime_error(RuntimeError("OOM")), "RuntimeError: OOM")


if __name__ == "__main__":
    unittest.main()
