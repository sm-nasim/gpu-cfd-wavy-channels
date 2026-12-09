#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
base=${1:?Supply an existing smoke result directory}
python_exec=${CFD_PYTHON:-.venv-hpc/bin/python}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUPY_CACHE_DIR="$PWD/.cache/cupy"
exec > >(tee "$base/experiment.log") 2>&1
sha256sum -c "$base/source.sha256"
"$python_exec" - "$base" <<'PY'
import json
from pathlib import Path
import sys

base = Path(sys.argv[1])
smoke = json.loads((base / "smoke/benchmark.json").read_text())
assert smoke["cuda_cache_analysis"] and smoke["warmup"]["pass"]
assert len(smoke["runs"]) == 1 and smoke["runs"][0]["pass"]
assert len(smoke["runs"][0]["cases"]) == 7
PY
nvidia-smi
for order in forward reverse; do
    sequence=data/gpu_sequence.json
    if [[ "$order" == reverse ]]; then sequence=data/gpu_sequence_reverse.json; fi
    for attempt in cpu cached stock; do
        sha256sum -c "$base/source.sha256"
        case "$attempt" in
            cpu) options=(--backend cpu --repeats 3) ;;
            cached) options=(--backend cuda --cuda-cache-analysis --repeats 3) ;;
            stock) options=(--backend cuda --policies adaptive --repeats 1) ;;
        esac
        "$python_exec" src/benchmark_sequence_solver.py "${options[@]}" \
            --sequence "$sequence" --out "$base/${attempt}_${order}"
    done
done
nvidia-smi
