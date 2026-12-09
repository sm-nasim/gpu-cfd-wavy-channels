#!/bin/bash
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 CUPY_CACHE_DIR=$PWD/.cache/cupy
for lay in II III; do
  timeout 7000 .venv-hpc/bin/python src/asymmetric_branch.py 25 400x64 $lay 2>&1 | grep -vE 'multithreading|UserWarning|copy_\(' > runs/asym_25_$lay.log
  echo "EXIT $lay" >> runs/asym_25_$lay.log
done
echo ALLDONE > runs/asym_II_III.done
