"""Compact lm-evaluation-harness-style terminal tables."""

from __future__ import annotations

import argparse
import json
import math
import unicodedata
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


TASK_ORDER = ("mmlu", "arc_challenge", "hellaswag", "piqa", "winogrande")
METHOD_ORDER = ("dense", "wanda", "sparsegpt", "gptq", "awq", "smoothquant", "omniquant")
TASK_METRIC_PREFERENCES = {
    "arc_challenge": ("acc_norm,none", "acc,none"),
    "hellaswag": ("acc_norm,none", "acc,none"),
    "piqa": ("acc_norm,none", "acc,none"),
}


def _load_json(path: Path) -> Dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def _metric(metrics: Dict, task: str) -> Tuple[Optional[str], Optional[float], Optional[float]]:
    preferences = TASK_METRIC_PREFERENCES.get(
        task,
        ("acc,none", "acc_norm,none", "exact_match,none"),
    )
    key = next(
        (
            candidate
            for candidate in preferences
            if isinstance(metrics.get(candidate), (int, float))
        ),
        None,
    )
    if key is None:
        key = next(
            (
                candidate
                for candidate, value in metrics.items()
                if candidate.startswith("acc")
                and "stderr" not in candidate
                and isinstance(value, (int, float))
            ),
            None,
        )
    if key is None:
        return None, None, None
    metric_name, _, filter_name = key.partition(",")
    stderr_key = f"{metric_name}_stderr,{filter_name}" if filter_name else f"{metric_name}_stderr"
    stderr = metrics.get(stderr_key)
    return key, float(metrics[key]), float(stderr) if isinstance(stderr, (int, float)) else None


def _mmlu_metric(results: Dict) -> Tuple[str, Optional[float], Optional[float]]:
    direct_key, direct_value, direct_stderr = _metric(results.get("mmlu", {}), "mmlu")
    if direct_value is not None:
        return direct_key or "acc,none", direct_value, direct_stderr

    values: List[float] = []
    stderrs: List[float] = []
    metric_names: List[str] = []
    for task, metrics in results.items():
        if not task.startswith("mmlu_") or not isinstance(metrics, dict):
            continue
        metric_name, value, stderr = _metric(metrics, task)
        if value is not None:
            values.append(value)
            metric_names.append(metric_name or "acc,none")
            if stderr is not None:
                stderrs.append(stderr)
    if not values:
        return "acc,none", None, None
    aggregate_stderr = (
        math.sqrt(sum(value * value for value in stderrs)) / len(values)
        if len(stderrs) == len(values)
        else None
    )
    metric_name = metric_names[0] if len(set(metric_names)) == 1 else "acc,none"
    return metric_name, sum(values) / len(values), aggregate_stderr


def _render_table(headers: Sequence[str], rows: Iterable[Sequence[object]]) -> str:
    rendered_rows = [[str(value) for value in row] for row in rows]
    if not rendered_rows:
        return ""
    widths = [
        max(_display_width(str(header)), *(_display_width(row[index]) for row in rendered_rows))
        for index, header in enumerate(headers)
    ]

    def line(values: Sequence[object]) -> str:
        return "| " + " | ".join(
            _display_ljust(str(value), widths[index]) for index, value in enumerate(values)
        ) + " |"

    separator = "|-" + "-|-".join("-" * width for width in widths) + "-|"
    return "\n".join([line(headers), separator, *(line(row) for row in rendered_rows)])


def _display_width(value: str) -> int:
    return sum(
        0 if unicodedata.combining(character) else 2 if unicodedata.east_asian_width(character) in {"W", "F"} else 1
        for character in value
    )


def _display_ljust(value: str, width: int) -> str:
    return value + " " * max(width - _display_width(value), 0)


def _accuracy_table(accuracy: Dict) -> str:
    results = accuracy.get("results") if isinstance(accuracy.get("results"), dict) else {}
    num_fewshot = accuracy.get("num_fewshot")
    shots = 0 if num_fewshot is None else num_fewshot
    rows = []
    for task in TASK_ORDER:
        if task == "mmlu":
            metric_key, value, stderr = _mmlu_metric(results)
        else:
            metric_key, value, stderr = _metric(results.get(task, {}), task)
            metric_key = metric_key or "-"
        metric_name, _, filter_name = metric_key.partition(",")
        rows.append(
            [
                task,
                shots,
                filter_name or "-",
                metric_name,
                "↑",
                f"{value:.4f}" if value is not None else "-",
                "±",
                f"{stderr:.4f}" if stderr is not None else "-",
            ]
        )
    return _render_table(
        ["Tasks", "n-shot", "Filter", "Metric", "", "Value", "", "Stderr"],
        rows,
    )


def _metric_table(deployment: Dict, resource: Dict, sections: set[str], method: str) -> str:
    compute = resource.get("compute_complexity") if isinstance(resource.get("compute_complexity"), dict) else {}
    rows = []
    metrics = []
    if "deployment" in sections:
        if isinstance(deployment.get("execution"), dict):
            metrics.append(("运行方式", runtime_description({"deployment_execution": deployment["execution"], "compression_method": method}), "text", ""))
        metrics.extend(
            [
                ("每条输出长度", deployment.get("max_new_tokens"), "number", "tokens/prompt"),
                ("推理速度", deployment.get("tokens_per_second"), "number", "tokens/s"),
                ("峰值显存", deployment.get("deployment_memory_measured_peak_gb"), "number", "GB"),
            ]
        )
    if "resource" in sections:
        semantic_sparsity = 0.5 if method in {"wanda", "sparsegpt"} else 0.0
        metrics.extend(
            [
                ("Checkpoint 存储", resource.get("storage_gb"), "number", "GB"),
                ("稀疏率", semantic_sparsity, "sparsity", ""),
                ("FLOPs", compute.get("flops"), "text", ""),
                ("MACs", compute.get("macs"), "text", ""),
            ]
        )
    for name, value, kind, unit in metrics:
        if kind == "sparsity" and isinstance(value, (int, float)):
            percent = value * 100
            rendered = "0" if percent == 0 else f"{percent:g}%"
        elif isinstance(value, float):
            rendered = f"{value:.4f}"
        elif value is None:
            rendered = "-"
        else:
            rendered = str(value)
        if rendered != "-" and unit:
            rendered = f"{rendered} {unit}"
        rows.append([name, rendered])
    return _render_table(["指标", "结果"], rows)


def print_job_result_tables(
    job_root: Path,
    model_name: str,
    method: str,
    sections: Sequence[str] = ("accuracy", "deployment", "resource"),
    line_prefix: str = "",
) -> None:
    selected = set(sections)
    accuracy = _load_json(job_root / "accuracy.json")
    deployment = _load_json(job_root / "deployment.json")
    resource = _load_json(job_root / "resource.json")
    lines = [f"{model_name}（{method}）结果"]
    if "accuracy" in selected and accuracy:
        lines.extend(_accuracy_table(accuracy).splitlines())
    if selected.intersection({"deployment", "resource"}) and (deployment or resource):
        if "accuracy" in selected and accuracy:
            lines.append("")
        lines.extend(_metric_table(deployment, resource, selected, method).splitlines())
    print(flush=True)
    for line in lines:
        print(f"{line_prefix}{line}", flush=True)
    print(flush=True)


def sort_result_rows(rows: Sequence[Dict]) -> List[Dict]:
    return sorted(rows, key=lambda row: (
        row.get("compression_method") != "dense", str(row.get("model_name", "")),
        METHOD_ORDER.index(row["compression_method"]) if row.get("compression_method") in METHOD_ORDER else len(METHOD_ORDER),
        str(row.get("compression_method", "")),
    ))


def runtime_description(row: Dict) -> str:
    execution = row.get("deployment_execution") or {}
    mode = execution.get("mode")
    loading = row.get("compression_runtime_loading", "")
    if mode in {"float_dequantized", "float_dequantized_qdq"} or (not mode and loading.startswith("dequantize_to_fp16")):
        weights = execution.get("storage_weight_bits") or row.get("compression_weight_bits") or row.get("compression_quant_bits")
        activations = execution.get("activation_numeric_bits") or (8 if loading == "dequantize_to_fp16_w8a8_qdq" else 16)
        dtype = execution.get("kernel_dtype", "torch.float16")
        name = {"torch.float16": "FP16", "torch.bfloat16": "BF16", "torch.float32": "FP32"}.get(dtype, dtype)
        return f"{name}仿真 W{weights}A{activations}" if activations == 8 else f"{name}反量化 W{weights}A{activations}"
    if mode in {"packed_quantized", "native_int4", "native_int8"}:
        label = "/".join(execution.get("backends") or [execution.get("backend", "量化内核")])
        devices = execution.get("resolved_device_map") or {}
        if any(value in {"cpu", "disk"} for value in devices.values()):
            label += "（CPU offload）"
        return label
    if mode == "floating":
        return {"torch.float16": "FP16", "torch.bfloat16": "BF16", "torch.float32": "FP32"}.get(execution.get("kernel_dtype"), "浮点推理")
    if row.get("compression_method") in {"dense", "wanda", "sparsegpt"}:
        return {"fp16": "FP16", "float16": "FP16", "bf16": "BF16", "bfloat16": "BF16", "fp32": "FP32", "float32": "FP32"}.get(row.get("deployment_dtype"), "未记录后端")
    return "未记录后端"


def matrix_result_tables(rows: Sequence[Dict]) -> str:
    if not rows:
        return "暂无可汇总的评测结果。"
    statuses = {"complete": "完成", "partial": "部分结果", "missing": "缺失", "failed": "失败", "unreadable": "文件无法读取"}

    def value(item, unit=""):
        if item is None:
            return "-"
        rendered = f"{item:.4f}" if isinstance(item, float) else str(item)
        return f"{rendered} {unit}" if unit else rendered

    accuracy_rows, deployment_rows, resource_rows = [], [], []
    for row in sort_result_rows(rows):
        identity = [row.get("model_name", "unknown"), row.get("compression_method", "unknown")]
        accuracy_identity = list(identity)
        precision = row.get("accuracy_execution") or {}
        legacy_smooth = row.get("compression_method") == "smoothquant" and (
            precision.get("activation_numeric_bits") == 16
            or (not precision and row.get("compression_runtime_loading") == "dequantize_to_fp16_transformers")
        )
        if legacy_smooth:
            accuracy_identity[1] += "（旧 W8A16）"
        mmlu = value(row.get("mmlu_score"))
        count = row.get("mmlu_subject_count", 0)
        expected = row.get("mmlu_expected_subject_count", 57)
        if 0 < count < expected:
            mmlu += f" ({count}/{expected})"
        accuracy_rows.append(accuracy_identity + [mmlu] + [value(row.get(f"{task}_score")) for task in TASK_ORDER[1:]] + [statuses.get(row.get("accuracy_status"), "缺失")])
        peak = row.get("deployment_memory_measured_peak_gb")
        if peak is None:
            peaks = [row.get(name) for name in ("peak_memory_allocated_gb", "peak_memory_reserved_gb") if isinstance(row.get(name), (int, float))]
            peak = max(peaks) if peaks else None
        deployment_rows.append(identity + [runtime_description(row), value(row.get("deployment_max_new_tokens"), "tokens/prompt"), value(row.get("tokens_per_second"), "tokens/s"), value(peak, "GB"), statuses.get(row.get("deployment_status"), "缺失")])
        sparsity = "50%" if row.get("compression_method") in {"wanda", "sparsegpt"} else "0"
        resource_rows.append(identity + [value(row.get("storage_gb"), "GB"), sparsity, value(row.get("flops")), value(row.get("macs")), statuses.get(row.get("resource_status"), "缺失")])
    lines = [
        "稀疏量化精度", "", _render_table(["模型", "方法", "MMLU", "ARC", "HellaSwag", "PIQA", "WinoGrande", "状态"], accuracy_rows),
        "", "部署能力", "", _render_table(["模型", "方法", "运行方式", "每条输出长度", "推理速度", "峰值显存", "状态"], deployment_rows),
        "", "推理资源", "", _render_table(["模型", "方法", "Checkpoint 存储", "稀疏率", "理论 FLOPs", "理论 MACs", "状态"], resource_rows),
        "", "缺失指标显示为 -；MMLU 子科目不全时标明已完成数量。",
        "理论 FLOPs 按矩阵乘加次数计算；50% 剪枝按理想值折半，量化改变位宽但不改变乘加次数。",
    ]
    unreadable = [f"{row['model_name']}/{row['compression_method']}：{', '.join(row['unreadable_result_files'])}" for row in rows if row.get("unreadable_result_files")]
    if unreadable:
        lines.extend(["", "无法读取的结果文件：", "", *(f"- {item}" for item in unreadable)])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-root", required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument(
        "--section",
        action="append",
        choices=("accuracy", "deployment", "resource"),
        default=[],
    )
    args = parser.parse_args()
    print_job_result_tables(
        Path(args.job_root).expanduser(),
        args.model_name,
        args.method,
        args.section or ("accuracy", "deployment", "resource"),
    )


if __name__ == "__main__":
    main()
