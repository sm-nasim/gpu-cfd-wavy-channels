#!/usr/bin/env bash
# Run from a session with access to the allocated NVIDIA device.
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:?Supply a new result directory}
python_exec=${CFD_PYTHON:-.venv-hpc/bin/python}
mode=${2:-full}
case "$mode" in
    full) orders=(forward reverse) ;;
    reverse) orders=(reverse) ;;
    *) printf 'Expected full or reverse mode\n' >&2; exit 2 ;;
esac
mkdir "$out"
exec > >(tee "$out/run.log") 2>&1
set -x
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUPY_CACHE_DIR="$PWD/.cache/cupy"
export PYTHONUNBUFFERED=1

nvidia-smi -q > "$out/nvidia-before.txt"
{
    hostname
    date -u
    uname -a
    lscpu
    uptime
    ps -eo pid,comm,pcpu --sort=-pcpu | head -n 15
    "$python_exec" --version
    "$python_exec" -m pip freeze
    env | sort | awk -F= '$1 ~ /^(OPENBLAS_NUM_THREADS|OMP_NUM_THREADS|MKL_NUM_THREADS|CUDA_VISIBLE_DEVICES|CUPY_CACHE_DIR)$/'
    sha256sum src/benchmark_sequence_solver.py hpc/run_gpu_comparison.sh data/gpu_sequence*.json
} > "$out/environment.txt"

"$python_exec" - <<'PY' | tee "$out/cupy-config.txt"
import hashlib
import inspect
import json
from pathlib import Path

import cupy as cp
from cupyx.scipy.sparse.linalg import gmres, spilu

expected = json.loads(Path("data/gpu_systems_checksums.json").read_text())
for path, digest in expected.items():
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
        raise RuntimeError(f"Input checksum mismatch: {path}")
print(f"Verified {len(expected)} CFD input files")
if cp.cuda.runtime.getDeviceCount() != 1:
    raise RuntimeError("Make a single allocated CUDA device visible for the benchmark.")
print("GMRES", inspect.signature(gmres))
print("spilu", inspect.signature(spilu))
cp.show_config()
print("CUDA execution check:", (cp.arange(4) ** 2).sum().item())
PY

cp src/benchmark_sequence_solver.py "$out/benchmark_source.py"
benchmark=("$python_exec" -c '
from pathlib import Path
import sys
source = Path(sys.argv.pop(1))
entry = Path("src/benchmark_sequence_solver.py").resolve()
sys.path.insert(0, str(entry.parent))
exec(compile(source.read_bytes(), str(entry), "exec"),
     {"__name__": "__main__", "__file__": str(entry)})
' "$out/benchmark_source.py")
if [[ "$mode" == full ]]; then
    "${benchmark[@]}" --backend cuda --policies always --repeats 1 --out "$out/cuda_smoke"
fi
for order in "${orders[@]}"; do
    sequence=data/gpu_sequence.json
    if [[ "$order" == reverse ]]; then
        sequence=data/gpu_sequence_reverse.json
    fi
    for backend in cpu cuda; do
        nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv
        uptime
        "${benchmark[@]}" --backend "$backend" --sequence "$sequence" --repeats 3 --out "$out/${backend}_${order}"
    done
done
nvidia-smi -q > "$out/nvidia-after.txt"
