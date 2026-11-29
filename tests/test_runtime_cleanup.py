"""Regression coverage for checkpoint lifetime across sequential backends."""

import contextlib
import io
import os
import sys
import tempfile
import types
import unittest
import weakref
from pathlib import Path
from unittest import mock

from edge_benchmark import cli, runtime_cleanup
from tools import run_edge_matrix, run_edge_pipeline


class Model:
    pass


class CheckpointLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        self.events = []
        cuda = self.stack.enter_context(mock.patch.object(runtime_cleanup.torch, "cuda"))
        cuda.is_initialized.return_value = True
        cuda.device_count.return_value = 1
        cuda.is_available.return_value = True
        cuda.mem_get_info.return_value = (23 * 1024**3, 24 * 1024**3)
        cuda.memory_allocated.return_value = 0
        cuda.memory_reserved.return_value = 0
        cuda.synchronize.side_effect = lambda device: self.events.append("sync")
        cuda.empty_cache.side_effect = lambda: self.events.append("empty_cache")
        self.retained = {}
        self.stack.enter_context(mock.patch.dict(sys.modules, {
            "exllama_kernels": types.SimpleNamespace(cleanup=self.native_cleanup),
            "exllamav2_kernels": types.SimpleNamespace(cleanup=lambda: self.events.append("v2_cleanup")),
        }))
        self.stack.enter_context(mock.patch.dict(sys.modules, {"torch._dynamo": types.SimpleNamespace(reset=lambda: None)}))
        self.stack.enter_context(mock.patch.object(runtime_cleanup.torch._C, "_cuda_clearCublasWorkspaces", lambda: None, create=True))

    def native_cleanup(self):
        self.events.append("native_cleanup")
        self.retained.clear()

    def add_model(self, runtime):
        model = Model()
        # A Python cycle plus a simulated C++ owner of the model's tensors.
        model.cycle = model
        runtime["model"] = model
        self.retained["native_tensor_owner"] = model
        return weakref.ref(model)

    def test_success_frees_native_owner_and_python_cycle(self):
        with runtime_cleanup.checkpoint_runtime() as runtime:
            model_ref = self.add_model(runtime)
            self.assertIsNotNone(model_ref())
        self.assertEqual(runtime, {})
        self.assertIsNone(model_ref())
        self.assertEqual(self.events, ["sync", "native_cleanup", "v2_cleanup", "empty_cache"])

    def test_failure_frees_model_even_when_exception_is_retained(self):
        references = []

        def fail(runtime):
            self.add_model(runtime)
            local_model = runtime["model"]
            references.append(weakref.ref(local_model))
            raise RuntimeError("evaluation failed")

        try:
            with runtime_cleanup.checkpoint_runtime() as runtime:
                fail(runtime)
        except RuntimeError as exc:
            # Keeping the traceback alive must no longer keep model tensors alive.
            self.assertIsNotNone(exc.__traceback__)
            self.assertIsNone(references[0]())
            self.assertEqual(runtime, {})
        else:
            self.fail("Expected evaluation failure")

    def test_interrupt_also_releases_model(self):
        with self.assertRaises(KeyboardInterrupt):
            with runtime_cleanup.checkpoint_runtime() as runtime:
                model_ref = self.add_model(runtime)
                raise KeyboardInterrupt()
        self.assertIsNone(model_ref())

    def test_cleanup_does_not_initialize_cuda(self):
        runtime_cleanup.torch.cuda.is_initialized.return_value = False
        with runtime_cleanup.checkpoint_runtime() as runtime:
            model_ref = self.add_model(runtime)
        self.assertIsNone(model_ref())
        runtime_cleanup.torch.cuda.device_count.assert_not_called()
        runtime_cleanup.torch.cuda.synchronize.assert_not_called()
        runtime_cleanup.torch.cuda.empty_cache.assert_not_called()

    def test_global_harness_wrapper_releases_both_model_references(self):
        with runtime_cleanup.checkpoint_runtime() as runtime:
            model_ref = self.add_model(runtime)
            wrapper = types.SimpleNamespace(_model=runtime["model"], pretrained=runtime["model"])
            runtime["hflm"] = wrapper
        self.assertIsNone(wrapper._model)
        self.assertIsNone(wrapper.pretrained)
        self.assertIsNone(model_ref())

    def test_autotuner_tensor_arguments_are_released_but_tuning_cache_is_kept(self):
        tuner_type = type("CustomizedTritonAutoTuner", (), {
            "__module__": "auto_gptq.nn_modules.triton_utils.custom_autotune",
        })
        tuner = tuner_type()
        tuner.cache = {"shape": "chosen_configuration"}
        with mock.patch.dict(sys.modules, {
            "auto_gptq.nn_modules.triton_utils.kernels": types.SimpleNamespace(kernel=tuner),
        }):
            with runtime_cleanup.checkpoint_runtime() as runtime:
                model_ref = self.add_model(runtime)
                tuner.nargs = {"tensor": runtime["model"]}
                tuner.restore_copies = {"copy": runtime["model"]}
            self.assertIsNone(tuner.nargs)
            self.assertEqual(tuner.restore_copies, {})
            self.assertEqual(tuner.cache, {"shape": "chosen_configuration"})
            self.assertIsNone(model_ref())

    def test_remaining_model_reference_stops_checkpoint(self):
        self.retained.clear()
        with self.assertRaisesRegex(RuntimeError, "Previous model is still referenced"):
            with runtime_cleanup.checkpoint_runtime() as runtime:
                self.add_model(runtime)
                leftover = runtime["model"]
        self.assertIsNotNone(leftover)

    def test_remaining_allocated_memory_stops_checkpoint(self):
        cuda = runtime_cleanup.torch.cuda
        cuda.mem_get_info.return_value = (17 * 1024**3, 24 * 1024**3)
        cuda.memory_allocated.side_effect = [0, 6 * 1024**3]
        cuda.memory_reserved.return_value = 6 * 1024**3
        with self.assertRaisesRegex(RuntimeError, "still has 6.00GB allocated"):
            with runtime_cleanup.checkpoint_runtime():
                pass

    def test_cleanup_error_is_reported_after_python_release(self):
        backend = sys.modules["exllama_kernels"]
        original = backend.cleanup

        def fail_cleanup():
            original()
            raise RuntimeError("native release failed")

        backend.cleanup = fail_cleanup
        with self.assertRaisesRegex(RuntimeError, "Checkpoint cleanup failed"):
            with runtime_cleanup.checkpoint_runtime() as runtime:
                model_ref = self.add_model(runtime)
        self.assertIsNone(model_ref())
        self.assertIn("empty_cache", self.events)

    def test_cleanup_preserves_original_evaluation_error(self):
        def fail_cleanup():
            self.retained.clear()
            raise RuntimeError("native release failed")

        sys.modules["exllama_kernels"].cleanup = fail_cleanup
        output = io.StringIO()
        with contextlib.redirect_stdout(output), self.assertRaisesRegex(ValueError, "original error"):
            with runtime_cleanup.checkpoint_runtime() as runtime:
                self.add_model(runtime)
                raise ValueError("original error")
        self.assertIn("模型清理失败", output.getvalue())

    def test_two_checkpoints_use_same_pid_and_release_before_next(self):
        references = []
        pids = []
        methods = []
        previous_env = os.environ.copy()
        previous_argv = sys.argv[:]

        def run():
            self.assertTrue(all(ref() is None for ref in references))
            pids.append(os.getpid())
            methods.append(os.environ["COMPRESSION_METHOD"])
            with runtime_cleanup.checkpoint_runtime() as runtime:
                references.append(self.add_model(runtime))
                os.environ["LLMCBENCH_TEST_TEMP"] = "generated by evaluator"
                print("LLMCBENCH_PROGRESS\t正在评测指标：稀疏量化精度")
                print("Loading checkpoint shards: 100%|test")
                print("LLMCBENCH_PROGRESS\t正在评测任务：MMLU")
                print("Running loglikelihood requests: 100%|test")
                print('hidden JSON {"result": 1}')

        terminal = io.StringIO()
        with tempfile.TemporaryDirectory() as root, contextlib.redirect_stdout(terminal), \
                mock.patch.object(run_edge_pipeline, "main", side_effect=run), \
                mock.patch.object(run_edge_matrix.subprocess, "Popen", side_effect=AssertionError("Unexpected subprocess")):
            for method in ("gptq", "awq"):
                code = run_edge_matrix._run_pipeline_inprocess(
                    {**previous_env, "COMPRESSION_METHOD": method}, Path(root) / method / "job.log"
                )
                self.assertEqual(code, 0)
                self.assertTrue(all(ref() is None for ref in references))
        self.assertEqual(pids, [os.getpid(), os.getpid()])
        self.assertEqual(methods, ["gptq", "awq"])
        self.assertEqual(dict(os.environ), previous_env)
        self.assertEqual(sys.argv, previous_argv)
        output = terminal.getvalue()
        self.assertLess(output.index("Loading checkpoint shards"), output.index("正在评测任务：MMLU"))
        self.assertIn("Running loglikelihood requests", output)
        self.assertNotIn("hidden JSON", output)

    def test_pipeline_phases_share_model_then_release(self):
        phases = []
        references = []

        def accuracy(args, path, root, runtime):
            references.append(self.add_model(runtime))
            phases.append("accuracy")
            return str(root / "accuracy.json")

        def phase(name):
            def evaluate(args, runtime):
                self.assertIs(runtime["model"], references[0]())
                phases.append(name)
            return evaluate

        with tempfile.TemporaryDirectory() as root, contextlib.redirect_stdout(io.StringIO()), \
                mock.patch.object(cli, "_apply_cuda_default_max_memory"), \
                mock.patch.object(cli, "_check_gpu_memory_budget"), \
                mock.patch.object(cli, "_runtime_metadata", return_value={}), \
                mock.patch.object(cli, "_run_split_accuracy", side_effect=accuracy), \
                mock.patch.object(cli, "run_deploy", side_effect=phase("deploy")), \
                mock.patch.object(cli, "run_resource", side_effect=phase("resource")), \
                mock.patch.dict(os.environ, {"LLMCBENCH_QUIET": "1"}):
            args = cli.build_parser().parse_args([
                "pipeline", "--model-name", "LLaMA3-8B", "--model-path", root,
                "--compression-method", "gptq", "--output-root", root,
                "--use-precompressed", "--split-accuracy-tasks",
            ])
            cli.run_pipeline(args)
        self.assertEqual(phases, ["accuracy", "deploy", "resource"])
        self.assertIsNone(references[0]())


if __name__ == "__main__":
    unittest.main()
