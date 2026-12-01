"""Pure arithmetic cost estimates; no model loading or runtime profiling."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path


def format_operations(value, unit: str) -> str | None:
    if value is None:
        return None
    for scale, prefix in ((1e15, "P"), (1e12, "T"), (1e9, "G"), (1e6, "M"), (1e3, "K")):
        if abs(value) >= scale:
            return f"{value / scale:.2f} {prefix}{unit}"
    return f"{value:.2f} {unit}"


def _field(config, name, default=None):
    return config.get(name, default) if isinstance(config, dict) else getattr(config, name, default)


def calculate_dense_cost(config, seqlen: int, total_params=None) -> dict:
    hidden = _field(config, "hidden_size") or _field(config, "n_embd")
    layers = _field(config, "num_hidden_layers") or _field(config, "n_layer")
    architecture = {}
    if hidden and layers:
        hidden, layers = int(hidden), int(layers)
        intermediate = int(_field(config, "intermediate_size") or 4 * hidden)
        heads = int(_field(config, "num_attention_heads") or 1)
        kv_heads = int(_field(config, "num_key_value_heads") or heads)
        head_dim = int(_field(config, "head_dim") or hidden // heads)
        vocab = int(_field(config, "vocab_size") or 0)
        q_dim, kv_dim = heads * head_dim, kv_heads * head_dim
        # Q/O project through all query heads; K/V only through the KV heads.
        linear_macs = layers * seqlen * (2 * hidden * (q_dim + kv_dim) + 3 * hidden * intermediate)
        attention_macs = 2 * layers * seqlen * seqlen * q_dim
        lm_head_macs = seqlen * hidden * vocab
        macs = float(linear_macs + attention_macs + lm_head_macs)
        architecture = {
            "hidden_size": hidden, "num_hidden_layers": layers,
            "intermediate_size": intermediate, "num_attention_heads": heads,
            "num_key_value_heads": kv_heads, "head_dim": head_dim, "vocab_size": vocab,
        }
        components = {"linear_macs_num": linear_macs, "attention_macs_num": attention_macs, "lm_head_macs_num": lm_head_macs}
        basis = "architecture_matmul_equivalent"
    else:
        macs = float(total_params * seqlen) if total_params else None
        components = {}
        basis = "parameter_count_fallback"
    flops = 2 * macs if macs is not None else None
    return {
        "flops": format_operations(flops, "FLOPs"), "macs": format_operations(macs, "MACs"),
        "flops_num": flops, "macs_num": macs,
        "dense_equivalent_flops_num": flops, "dense_equivalent_macs_num": macs,
        "architecture": architecture, "sequence_length": seqlen, "batch_size": 1,
        "basis": basis, "backend": "analytical_config_estimate", "params": str(total_params or 0),
        **components,
    }


def compression_cost(base: dict, method: str, sparsity=0.5) -> dict:
    dense = base.get("dense_equivalent_flops_num")
    if dense is None:
        dense = base.get("flops_num")
    if not isinstance(sparsity, (int, float)) or not math.isfinite(sparsity) or not 0 <= sparsity <= 1:
        sparsity = 0.5
    ratio = 1.0 - float(sparsity) if method in {"wanda", "sparsegpt"} else 1.0
    flops = dense * ratio if dense is not None else None
    result = dict(base)
    result.update({
        "flops_num": flops, "macs_num": flops / 2 if flops is not None else None,
        "flops": format_operations(flops, "FLOPs"),
        "macs": format_operations(flops / 2 if flops is not None else None, "MACs"),
        "dense_equivalent_flops_num": dense,
        "dense_equivalent_macs_num": dense / 2 if dense is not None else None,
        "theoretical_sparsity": 1.0 - ratio,
        "sparsity_scope": "whole_model_ideal_multiplier",
        "quantization_changes_operation_count": False,
        "cost_schema_version": 2,
    })
    return result


def _number(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
    if isinstance(value, str):
        match = re.fullmatch(r"\s*([\d.]+(?:[eE][+-]?\d+)?)\s*([KMGTPE]?)\s*(?:FLOPS?|MACS?)\s*", value, re.I)
        if match:
            try:
                result = float(match[1]) * {"": 1, "K": 1e3, "M": 1e6, "G": 1e9, "T": 1e12, "P": 1e15, "E": 1e18}[match[2].upper()]
                return result if math.isfinite(result) else None
            except ValueError:
                pass
    return None


def _saved_dense_flops(row):
    for key in ("dense_equivalent_flops_num", "flops_num", "flops"):
        result = _number(row.get(key))
        if result is not None:
            return result
    macs = _number(row.get("macs_num")) or _number(row.get("macs"))
    return 2 * macs if macs is not None else None


def _architecture(row):
    cached = row.get("compute_architecture")
    if isinstance(cached, dict) and cached.get("hidden_size") and cached.get("num_hidden_layers"):
        return cached
    # These small local JSON inputs supply dimensions, not checkpoint checks.
    for key in ("source_model_path", "compressed_model_path"):
        path = row.get(key)
        if not isinstance(path, str) or not path:
            continue
        try:
            config = json.loads((Path(path).expanduser() / "config.json").read_text(encoding="utf-8"))
            if isinstance(config, dict) and config.get("hidden_size") and config.get("num_hidden_layers"):
                return config
        except (OSError, ValueError, TypeError):
            pass
    return None


def update_theoretical_rows(rows: list[dict]) -> None:
    dense_rows = {row["model_name"]: row for row in rows if row.get("compression_method") == "dense"}
    architectures = {}
    for row in rows:
        architecture = _architecture(row)
        if architecture:
            architectures.setdefault(row["model_name"], architecture)
    for row in rows:
        dense_row = dense_rows.get(row["model_name"], {})
        sequence = row.get("resource_seqlen") or row.get("compression_seqlen") or dense_row.get("resource_seqlen") or 2048
        architecture = architectures.get(row["model_name"])
        base = None
        if architecture:
            try:
                base = calculate_dense_cost(architecture, int(sequence), row.get("total_params"))
            except (ValueError, TypeError, ZeroDivisionError, OverflowError):
                pass
        if base is None:
            number = _saved_dense_flops(dense_row)
            if number is None:
                number = _saved_dense_flops(row)
            if number is None:
                continue
            base = {"flops_num": number, "dense_equivalent_flops_num": number, "basis": "saved_dense_equivalent_estimate", "backend": "analytical_config_estimate"}
        cost = compression_cost(base, row["compression_method"], row.get("compression_sparsity") if row.get("compression_sparsity") is not None else 0.5)
        row.setdefault("recorded_flops", row.get("flops"))
        row.setdefault("recorded_flops_num", row.get("flops_num"))
        row.setdefault("recorded_macs", row.get("macs"))
        for key in ("flops", "macs", "flops_num", "macs_num", "dense_equivalent_flops_num", "dense_equivalent_macs_num", "theoretical_sparsity"):
            row[key] = cost[key]
        row["compute_basis"] = cost["basis"]
        row["compute_backend"] = cost["backend"]
        row["compute_architecture"] = cost.get("architecture", {})
        row["effective_flops_num_sparse_approx"] = cost["flops_num"]
        if row.get("resource_status") == "missing":
            row["resource_status"] = "partial"
