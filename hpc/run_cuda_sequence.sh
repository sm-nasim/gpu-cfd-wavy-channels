#!/usr/bin/env bash
# Run inside the copied project on a Jetstream2 NVIDIA GPU instance.
set -euo pipefail
project_root=$(cd "$(dirname "$0")/.." && pwd)
cd "$project_root"
nvidia-smi
python_exec=${CFD_PYTHON:-python3}
"$python_exec" - <<'PY'
import cupy as cp
assert cp.cuda.runtime.getDeviceCount()>0, 'No CUDA GPU visible; CPU fallback disabled'
print('CuPy:',cp.__version__)
print('GPU:',cp.cuda.runtime.getDeviceProperties(0)['name'])
PY
"$python_exec" src/benchmark_sequence_solver.py --backend cuda --repeats 3 --out results/gpu_sequence/cuda
