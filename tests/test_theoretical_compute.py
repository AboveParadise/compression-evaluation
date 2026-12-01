import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from edge_benchmark.console_report import matrix_result_tables, sort_result_rows
from edge_benchmark.theoretical_compute import calculate_dense_cost, compression_cost, update_theoretical_rows
from tools.summarize_available_results import summarize


CONFIG = {"hidden_size": 8, "num_hidden_layers": 2, "intermediate_size": 16,
          "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 2, "vocab_size": 10}


class TheoreticalCostTests(unittest.TestCase):
    def test_gqa_projection_and_all_matrix_components(self):
        result = calculate_dense_cost(CONFIG, 3)
        self.assertEqual(result["linear_macs_num"], 3456)
        self.assertEqual(result["attention_macs_num"], 288)
        self.assertEqual(result["lm_head_macs_num"], 240)
        self.assertEqual(result["macs_num"], 3984)
        self.assertEqual(result["flops_num"], 7968)

    def test_pruning_halves_both_counts_and_is_idempotent(self):
        base = calculate_dense_cost(CONFIG, 3)
        for method in ("wanda", "sparsegpt"):
            result = compression_cost(base, method)
            self.assertEqual(result["flops_num"], 3984)
            self.assertEqual(result["macs_num"], 1992)
            self.assertEqual(compression_cost(result, method)["flops_num"], 3984)

    def test_quantization_keeps_arithmetic_count(self):
        base = calculate_dense_cost(CONFIG, 3)
        for method in ("dense", "gptq", "awq", "omniquant", "smoothquant"):
            result = compression_cost(base, method)
            self.assertEqual(result["flops_num"], 7968)
            self.assertEqual(result["macs_num"], 3984)

    def test_dense_rows_precede_every_compressed_row(self):
        rows = [{"model_name": model, "compression_method": method}
                for model in ("Qwen3-8B", "LLaMA3-8B") for method in ("awq", "gptq", "dense")]
        ordered = sort_result_rows(rows)
        self.assertEqual([row["compression_method"] for row in ordered[:2]], ["dense", "dense"])
        text = matrix_result_tables(rows)
        self.assertLess(text.index("dense"), text.index("awq"))

    def test_old_records_recalculate_from_architecture_without_changing_measurements(self):
        rows = [{"model_name": "model", "compression_method": method,
                 "compute_architecture": CONFIG, "resource_seqlen": 3,
                 "flops_num": 999, "flops": "999 FLOPs", "tokens_per_second": 12.3,
                 "deployment_memory_measured_peak_gb": 6.4}
                for method in ("dense", "wanda", "gptq")]
        update_theoretical_rows(rows)
        self.assertEqual([row["flops_num"] for row in rows], [7968, 3984, 7968])
        self.assertTrue(all(row["recorded_flops_num"] == 999 for row in rows))
        self.assertTrue(all(row["tokens_per_second"] == 12.3 for row in rows))
        update_theoretical_rows(rows)
        self.assertEqual(rows[1]["flops_num"], 3984)

    def test_summary_dense_first_and_old_sparse_cost_replaced(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for method in ("awq", "wanda", "dense"):
                job = root / "Qwen3-8B" / method
                job.mkdir(parents=True)
                (job / "resource.json").write_text(json.dumps({
                    "storage_gb": 4.2, "seqlen": 3,
                    "compute_complexity": {"flops_num": 999, "flops": "999 FLOPs", "macs": "499.5 MACs", "architecture": CONFIG},
                }))
            with contextlib.redirect_stdout(io.StringIO()):
                summarize(root)
            rows = json.loads((root / "matrix_results.json").read_text())
            self.assertEqual(rows[0]["compression_method"], "dense")
            sparse = next(row for row in rows if row["compression_method"] == "wanda")
            self.assertEqual(sparse["flops_num"], 3984)
            self.assertEqual(sparse["macs_num"], 1992)


if __name__ == "__main__":
    unittest.main()
