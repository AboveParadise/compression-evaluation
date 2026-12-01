import contextlib
import hashlib
import json
import os
import sys
import types
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from torch import nn
from safetensors.torch import save_file

from edge_benchmark import adapted_quantization as adapted
from edge_benchmark.cli import _model_execution_info
from edge_benchmark.console_report import runtime_description
from edge_benchmark.native_adapted_runtime import native_omniquant_linear, native_smoothquant_linear


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(16, 128)
        self.linear = nn.Linear(128, 128, bias=False)

    def forward(self, values):
        return self.linear(values)


class NativeAdaptedRuntimeTests(unittest.TestCase):
    def fixture(self, root, method, schema=2):
        tensors = {"f__embed__weight": torch.zeros(16, 128, dtype=torch.float16)}
        if method == "smoothquant":
            tensors.update({"q__linear__weight": (torch.arange(128 * 128).reshape(128, 128) % 255 - 127).to(torch.int8),
                            "s__linear__weight": torch.full((128, 1), 0.005, dtype=torch.float16),
                            "i__linear__weight": torch.ones(128, dtype=torch.float16)})
        else:
            weight = (torch.arange(128 * 128).reshape(128, 128) % 61 - 30).float() / 100
            packed, scale, zero = adapted._omniquant_weight(weight, 128, None)
            tensors.update({"q__linear__weight": packed, "s__linear__weight": scale, "z__linear__weight": zero})
        metadata = {"method": method, "schema_version": schema, "source_model_path": str(root / "source"),
                    "weight_bits": 8 if method == "smoothquant" else 4, "activation_bits": 8 if schema >= 2 and method == "smoothquant" else 16,
                    "group_size": 128, "runtime_loading": "dequantize_to_fp16_transformers"}
        save_file(tensors, str(root / adapted.ADAPTATION_WEIGHTS))
        (root / adapted.ADAPTATION_METADATA).write_text(json.dumps(metadata))
        return tensors

    def test_new_activation_quantization_and_zero_rows(self):
        layer = nn.Linear(2, 2, bias=False).half()
        layer.weight.data.copy_(torch.eye(2, dtype=torch.float16))
        new = adapted._InputScaledLinear(layer, torch.ones(2), 8)
        old = adapted._InputScaledLinear(layer, torch.ones(2), 16)
        values = torch.tensor([[0.015, 0.7], [0.0, 0.0]], dtype=torch.float16)
        result = new(values)
        self.assertTrue(torch.isfinite(result).all())
        self.assertFalse(torch.equal(result[0], old(values)[0]))
        self.assertTrue(torch.equal(result[1], torch.zeros(2, dtype=torch.float16)))

    def test_legacy_and_new_cpu_reference_precision(self):
        for schema in (1, 2):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                self.fixture(root, "smoothquant", schema)
                with mock.patch.object(adapted.AutoModelForCausalLM, "from_pretrained", return_value=TinyModel().half()):
                    model = adapted.load_adapted_model(root, torch_dtype=torch.float16, native_low_bit=False)
                self.assertEqual(model.linear.activation_bits, 16 if schema == 1 else 8)
                self.assertFalse(model._llmcbench_adapted_runtime["native_low_bit_inference"])

    def test_activation_upgrade_preserves_quantized_weight_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root, "smoothquant", 1)
            file = root / adapted.ADAPTATION_WEIGHTS
            before = hashlib.sha256(file.read_bytes()).hexdigest()
            self.assertTrue(adapted.upgrade_smoothquant_activation(root))
            self.assertEqual(hashlib.sha256(file.read_bytes()).hexdigest(), before)
            self.assertEqual(json.loads((root / adapted.ADAPTATION_METADATA).read_text())["activation_bits"], 8)
            self.assertFalse(adapted.upgrade_smoothquant_activation(root))

    def test_backend_info_distinguishes_cuda_fallback_and_triton(self):
        for path, fields, expected in (
            ("auto_gptq.nn_modules.qlinear.qlinear_cuda", {"_autogptq_cuda_available": False}, "GPTQ PyTorch反量化回退"),
            ("awq.modules.linear.gemm", {"awq_ext": None, "TRITON_AVAILABLE": True}, "AWQ Triton"),
        ):
            cls = type("QuantLinear", (nn.Module,), {"__module__": path, "QUANT_TYPE": "cuda"})
            layer = cls()
            layer.bits = 4
            layer.register_buffer("qweight", torch.zeros(4, 4, dtype=torch.int32))
            with mock.patch.dict(sys.modules, {path: types.SimpleNamespace(**fields)}):
                info = _model_execution_info(layer)
            self.assertIn(expected, info["backends"])
            row = {"deployment_execution": info, "compression_runtime_loading": "dequantize_to_fp16_transformers"}
            self.assertEqual(runtime_description(row), expected)

    @unittest.skipUnless(os.environ.get("LLMCBENCH_TEST_NATIVE_CUDA") == "1", "native CUDA tests are opt-in")
    def test_real_cuda_loader_retains_integer_weights_and_matches_reference(self):
        for method in ("omniquant", "smoothquant"):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                tensors = self.fixture(root, method)
                base = TinyModel().half().cuda()
                with mock.patch.object(adapted.AutoModelForCausalLM, "from_pretrained", return_value=base):
                    model = adapted.load_adapted_model(root, torch_dtype=torch.float16)
                self.assertTrue(model._llmcbench_adapted_runtime["native_low_bit_inference"])
                values = torch.randn(1, 1, 128, device="cuda", dtype=torch.float16)
                with torch.inference_mode():
                    actual = model(values)
                    if method == "omniquant":
                        layer = model.linear
                        state, _ = adapted.dequantize_state_dict(root, torch.float16)
                        weight = state["linear.weight"].cuda()
                        expected = nn.functional.linear(values, weight)
                        self.assertEqual(layer.qweight.numel() * 4, 128 * 128 // 2)
                    else:
                        layer = model.linear.linear
                        scale = values.float().abs().amax(-1, keepdim=True) / 127
                        quantized = (values.float() / scale).round().clamp(-127, 127) * scale
                        weight = (tensors["q__linear__weight"].float() * tensors["s__linear__weight"].float()).half().cuda()
                        expected = nn.functional.linear(quantized.half(), weight)
                        self.assertEqual(layer.weight.dtype, torch.int8)
                        self.assertFalse(layer.state.has_fp16_weights)
                        self.assertTrue(torch.equal(layer.state.CB.cpu(), tensors["q__linear__weight"]))
                        self.assertTrue(torch.equal(layer.state.SCB.cpu(), tensors["s__linear__weight"].reshape(-1).float() * 127))
                    self.assertTrue(torch.allclose(actual, expected, rtol=0.02, atol=0.01))
                info = _model_execution_info(model)
                self.assertEqual(info["storage_weight_bits"], 4 if method == "omniquant" else 8)
                del model, base
        torch.cuda.empty_cache()


if __name__ == "__main__":
    unittest.main()
