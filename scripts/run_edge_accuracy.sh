#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${ROOT}/.llmcbench/venv/bin/python3"
[[ -x "${PYTHON}" ]] || PYTHON=python3
exec "${PYTHON}" "${ROOT}/tools/run_edge_standalone.py" accuracy "$@"
