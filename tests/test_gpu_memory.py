"""Check packed model budgets and memory-owner diagnostics."""

import argparse
import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from edge_benchmark import cli, gpu_memory
from tools import run_edge_matrix, run_edge_pipeline


class MemoryBudgetTests(unittest.TestCase):
    def setUp(self):
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        root = self.stack.enter_context(tempfile.TemporaryDirectory())
        self.checkpoint = Path(root)
        with (self.checkpoint / "model.safetensors").open("wb") as handle:
            handle.truncate(6 * gpu_memory.GIB)
        (self.checkpoint / "config.json").write_text(json.dumps({
            "hidden_size": 4096, "num_attention_heads": 32, "num_key_value_heads": 8,
            "head_dim": 128, "num_hidden_layers": 32,
        }))
        self.storage = self.stack.enter_context(mock.patch.object(gpu_memory, "inspect_quantization_storage", return_value={
            "is_real_quantized": True, "format": "packed_integer", "weight_bits": 4,
        }))
        self.args = argparse.Namespace(
            min_free_gpu_memory_gb=20, auto_quantized_memory_budget=True,
            model_path=str(self.checkpoint), model_name="Qwen3-8B", compression_method="awq",
            command="pipeline", batch_size="1", deployment_batch_size=1,
            seqlen=2048, input_length=2048, max_new_tokens=128, device="cuda:0",
        )

    def test_qwen_packed_awq_passes_with_17gb_free(self):
        budget = gpu_memory.memory_requirement(self.args)
        self.assertAlmostEqual(budget["required_gb"], 10.265625)
        with mock.patch.object(gpu_memory.torch, "cuda") as cuda, contextlib.redirect_stdout(io.StringIO()) as output:
            cuda.is_available.return_value = True
            cuda.device_count.return_value = 1
            cuda.mem_get_info.return_value = (17.03 * gpu_memory.GIB, 23.51 * gpu_memory.GIB)
            cuda.memory_allocated.return_value = 6.0 * gpu_memory.GIB
            cuda.memory_reserved.return_value = 6.2 * gpu_memory.GIB
            cli._check_gpu_memory_budget(self.args)
        record = json.loads(output.getvalue().split("\t", 1)[1])
        self.assertEqual(record["gpus"][0]["allocated_gb"], 6.0)
        self.assertEqual(record["pid"], os.getpid())

    def test_packed_gptq_keeps_same_budget(self):
        self.args.compression_method = "gptq"
        self.assertAlmostEqual(gpu_memory.memory_requirement(self.args)["required_gb"], 10.265625)

    def test_dense_adapted_unknown_and_fake_formats_retain_fixed_guard(self):
        for method in ("dense", "wanda", "smoothquant", "omniquant"):
            self.args.compression_method = method
            self.assertEqual(gpu_memory.memory_requirement(self.args)["required_gb"], 20)
        self.args.compression_method = "awq"
        self.storage.return_value["is_real_quantized"] = False
        self.assertEqual(gpu_memory.memory_requirement(self.args)["required_gb"], 20)

    def test_fixed_override_local_compression_and_auto_batch_retain_guard(self):
        self.args.auto_quantized_memory_budget = False
        self.assertEqual(gpu_memory.memory_requirement(self.args)["required_gb"], 20)
        self.args.auto_quantized_memory_budget = True
        self.args.command = "compress"
        self.assertEqual(gpu_memory.memory_requirement(self.args)["required_gb"], 20)
        self.args.command = "pipeline"
        self.args.batch_size = "auto"
        self.assertEqual(gpu_memory.memory_requirement(self.args)["required_gb"], 20)

    def test_guard_reports_owner_and_checks_requested_gpu(self):
        with mock.patch.object(gpu_memory.torch, "cuda") as cuda, contextlib.redirect_stdout(io.StringIO()):
            cuda.is_available.return_value = True
            cuda.device_count.return_value = 2
            cuda.mem_get_info.side_effect = lambda index: (
                (5 if index == 0 else 22) * gpu_memory.GIB, 24 * gpu_memory.GIB
            )
            cuda.memory_allocated.return_value = 6 * gpu_memory.GIB
            cuda.memory_reserved.return_value = 7 * gpu_memory.GIB
            with self.assertRaisesRegex(RuntimeError, "current_process_allocated=6.00GB"):
                cli._check_gpu_memory_budget(self.args)

    def test_old_prepared_configs_enable_budget_without_repreparing_models(self):
        config = json.loads(Path("configs/edge_4090_matrix.json").read_text())
        defaults = config["defaults"]
        defaults.pop("auto_quantized_memory_budget", None)
        model = {"name": "Qwen3-8B", "path": str(self.checkpoint)}
        env = run_edge_matrix._build_env(defaults, model, "awq", self.checkpoint / "out", str(self.checkpoint))
        with mock.patch.dict(os.environ, env, clear=True):
            args = cli.build_parser().parse_args(run_edge_pipeline.build_args())
        self.assertTrue(args.auto_quantized_memory_budget)
        self.assertAlmostEqual(gpu_memory.memory_requirement(args)["required_gb"], 10.265625)


if __name__ == "__main__":
    unittest.main()
