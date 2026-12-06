#!/usr/bin/env bash
set -euo pipefail

if (( $# != 1 )); then
    echo "Usage: bash setup_mist.sh BASE_PYTHON_EXECUTABLE" >&2
    exit 2
fi

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
base_python="$1"
venv="$script_dir/.venv"
if [[ ! -x "$venv/bin/python" ]]; then
    "$base_python" -m venv --system-site-packages "$venv"
fi
python_executable="$venv/bin/python"
if ! "$python_executable" -c 'import torch' >/dev/null 2>&1; then
    "$python_executable" -m pip install --no-cache-dir \
        --index-url https://download.pytorch.org/whl/cpu 'torch==2.7.1'
fi
"$python_executable" -m pip install --no-cache-dir \
    'numpy>=1.24,<3' 'pandas>=1.5,<4' 'tqdm>=4,<5' 'rdkit==2025.9.6' 'duckdb==1.4.3'
if [[ ! -f "$script_dir/assets/mist-cf/mist_cf_best.ckpt" ]]; then
    "$python_executable" "$script_dir/prepare_mist.py"
fi
"$python_executable" -c 'import duckdb, numpy, pandas, rdkit, torch, tqdm'
