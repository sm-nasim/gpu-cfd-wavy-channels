#!/bin/bash
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 CUPY_CACHE_DIR=$PWD/.cache/cupy
for L in 45 35; do for lay in I II III; do
  .venv-hpc/bin/python src/run_domain_study.py A1 $L $lay >> runs/outlet_rerun.log 2>&1; echo "rc=$? $L $lay" >> runs/outlet_rerun.log
done; done
echo ALLDONE >> runs/outlet_rerun.log
