"""Available results must survive missing stages and failed completion gates."""

import contextlib
import csv
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tools import collect_edge_results as collector
from tools import run_edge_4090, run_edge_matrix, summarize_available_results


class AvailableResultsTests(unittest.TestCase):
    def setUp(self):
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.output = self.stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        self.stack.enter_context(mock.patch.object(collector, "inspect_quantization_storage", side_effect=AssertionError("Summary must not inspect checkpoints")))

    def save(self, job: str, name: str, payload) -> Path:
        path = self.root / job / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload))
        return path

    def complete_job(self, method="dense"):
        job = f"Qwen3-8B/{method}"
        self.save(job, "accuracy.json", {"results": {
            "mmlu": {"acc,none": 0.5}, "arc_challenge": {"acc_norm,none": 0.6},
            "hellaswag": {"acc_norm,none": 0.7}, "piqa": {"acc_norm,none": 0.8},
            "winogrande": {"acc,none": 0.9},
        }})
        self.save(job, "deployment.json", {"tokens_per_second": 34.79, "max_new_tokens": 128, "deployment_memory_measured_peak_gb": 8.5})
        self.save(job, "resource.json", {"storage_gb": 4.2, "compute_complexity": {"flops": "1.00 TFLOPs", "macs": "0.50 TMACs"}})
        return job

    def rows(self):
        return json.loads((self.root / "matrix_results.json").read_text())

    def test_partial_job_without_summary_is_exported(self):
        self.save("Qwen3-8B/awq", "accuracy.json", {"results": {"piqa": {"acc_norm,none": 0.8}}})
        report = summarize_available_results.summarize(self.root)
        row = self.rows()[0]
        self.assertTrue(report["ok"])
        self.assertEqual(row["piqa_score"], 0.8)
        self.assertIsNone(row.get("mmlu_score"))
        self.assertIsNone(row["tokens_per_second"])
        self.assertEqual(row["accuracy_status"], "partial")
        self.assertEqual(row["deployment_status"], "missing")
        self.assertIn("0.8000", self.output.getvalue())
        self.assertIn("缺失", self.output.getvalue())

    def test_task_files_recover_scores_and_show_partial_mmlu(self):
        self.save("Qwen3-8B/gptq", "accuracy_tasks/mmlu.json", {"results": {"mmlu_abstract_algebra": {"acc,none": 0.5}}})
        path = self.save("Qwen3-8B/gptq", "accuracy_tasks/piqa.json", {})
        path.write_text("{truncated")
        report = summarize_available_results.summarize(self.root)
        row = self.rows()[0]
        self.assertTrue(report["ok"])
        self.assertEqual(row["mmlu_score"], 0.5)
        self.assertEqual(row["mmlu_subject_count"], 1)
        self.assertIn("(1/57)", self.output.getvalue())
        self.assertEqual(row["unreadable_result_files"], ["accuracy_tasks/piqa.json"])

    def test_bad_component_and_failed_audit_do_not_drop_good_results(self):
        self.complete_job()
        self.save("Qwen3-8B/awq", "accuracy.json", {"results": {"piqa": {"acc_norm,none": 0.75}}})
        path = self.save("Qwen3-8B/awq", "deployment.json", {})
        path.write_text("{bad")
        self.save("", "completion_audit.json", {"ok": False})
        with mock.patch("subprocess.run", side_effect=AssertionError("No validator or backend subprocess")):
            report = summarize_available_results.summarize(self.root)
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(report["complete_row_count"], 1)
        rows = {row["compression_method"]: row for row in self.rows()}
        self.assertEqual(rows["awq"]["piqa_score"], 0.75)
        self.assertEqual(rows["awq"]["deployment_status"], "unreadable")
        self.assertIn("34.7900 tokens/s", self.output.getvalue())
        self.assertIn("8.5000 GB", self.output.getvalue())

    def test_empty_summary_overwrites_stale_exports(self):
        (self.root / "matrix_results.csv").write_text("stale")
        report = summarize_available_results.summarize(self.root)
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(self.rows(), [])
        self.assertNotIn("stale", (self.root / "matrix_results.csv").read_text())
        self.assertIn("暂无可汇总", (self.root / "edge_report.md").read_text())

    def test_failed_pipeline_still_writes_available_summary(self):
        config = json.loads(Path("configs/edge_4090_matrix.json").read_text())
        config["models"] = [{"name": "Qwen3-8B", "path": "/unused"}]
        config["methods"] = ["awq"]
        config["defaults"]["output_root"] = str(self.root)
        config_path = self.root / "config.json"
        config_path.write_text(json.dumps(config))

        def fail(*args):
            self.save("Qwen3-8B/awq", "accuracy.json", {"results": {"piqa": {"acc_norm,none": 0.8}}})
            return 1

        args = run_edge_matrix.build_parser().parse_args(["--config", str(config_path), "--finalize", "--stop-on-error"])
        with mock.patch.object(run_edge_matrix, "_write_resolved_config", return_value="unused"), \
                mock.patch.object(run_edge_matrix, "_run_pipeline_inprocess", side_effect=fail), \
                mock.patch("subprocess.run", side_effect=AssertionError("Unexpected subprocess")), \
                self.assertRaises(SystemExit) as raised:
            run_edge_matrix.run_matrix(args)
        self.assertEqual(raised.exception.code, 1)
        self.assertEqual(self.rows()[0]["piqa_score"], 0.8)
        self.assertTrue(json.loads((self.root / "matrix_finalize_report.json").read_text())["ok"])

    def test_summary_only_needs_no_model_config_or_pipeline(self):
        self.complete_job()
        with mock.patch.object(summarize_available_results, "DEFAULT_ROOT", self.root), \
                mock.patch.object(run_edge_4090, "run_matrix", side_effect=AssertionError("No model run")), \
                mock.patch.object(sys, "argv", ["run", "--summary-only", "--config", str(self.root / "absent.json")]), \
                mock.patch("subprocess.run", side_effect=AssertionError("No checks")):
            run_edge_4090.main()
        self.assertEqual(len(self.rows()), 1)
        self.assertNotIn('"ok":', self.output.getvalue())

    def test_legacy_finalize_only_skips_required_audit_checks(self):
        self.complete_job()
        with mock.patch.object(sys, "argv", [
            "matrix", "--finalize-only", "--output-root", str(self.root),
            "--config", str(self.root / "absent.json"), "--require-prewarm-report",
        ]), mock.patch.object(run_edge_matrix, "_validate_paper_protocol_preflight", side_effect=AssertionError("No preflight")), \
                mock.patch("subprocess.run", side_effect=AssertionError("No audit subprocess")):
            run_edge_matrix.main()
        self.assertEqual(len(self.rows()), 1)

    def test_bundle_and_checkpoint_copies_are_not_double_counted(self):
        self.complete_job()
        self.save("edge_results_bundle/Qwen3-8B/dense", "accuracy.json", {"results": {"piqa": {"acc,none": 0.2}}})
        self.save("Qwen3-8B/dense/compressed/model", "summary.json", {"model_name": "ignored"})
        report = summarize_available_results.summarize(self.root)
        self.assertEqual(report["row_count"], 1)

    def test_different_task_coverage_has_no_dense_retention_comparison(self):
        self.complete_job()
        self.save("Qwen3-8B/awq", "accuracy.json", {"results": {"piqa": {"acc_norm,none": 0.75}}})
        summarize_available_results.summarize(self.root)
        row = next(row for row in self.rows() if row["compression_method"] == "awq")
        self.assertIsNone(row.get("accuracy_retention_vs_dense"))
        with (self.root / "matrix_results.csv").open() as handle:
            self.assertEqual(len(list(csv.DictReader(handle))), 2)


if __name__ == "__main__":
    unittest.main()
