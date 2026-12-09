#!/bin/bash
# Sequential GPU jobs (one at a time). Each step logs to results/chain_*.log
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 CUPY_CACHE_DIR=$PWD/.cache/cupy
while kill -0 21748 2>/dev/null; do sleep 10; done
echo "tiers done $(date)" > results/chain_status.log
.venv-hpc/bin/python src/benchmark_batch_designs.py 400 64 > results/chain_batch.log 2>&1; echo "batch rc=$? $(date)" >> results/chain_status.log
.venv-hpc/bin/python src/run_stability_map.py 200x32 100,200,300,400,500,600 > results/chain_stability.log 2>&1; echo "stability rc=$? $(date)" >> results/chain_status.log
.venv-hpc/bin/python src/run_fine_corner.py > results/chain_fine.log 2>&1; echo "fine rc=$? $(date)" >> results/chain_status.log
.venv-hpc/bin/python src/shape_sensitivity.py runs/placement_extension/upstream_400x64_re133.7662009 runs/placement_extension/downstream_400x64_re126.1660809 --h 0.001 --tag _h0.001 > results/chain_sens.log 2>&1; echo "sens rc=$? $(date)" >> results/chain_status.log
.venv-hpc/bin/python src/gpu_optimize.py --mesh 200x32 --objective peak --x0 5,12,0.4,0.4 > results/chain_opt_peak.log 2>&1; echo "opt_peak rc=$? $(date)" >> results/chain_status.log
.venv-hpc/bin/python src/gpu_optimize.py --mesh 200x32 --objective mean --x0 5,12,0.4,0.4 > results/chain_opt_mean.log 2>&1; echo "opt_mean rc=$? $(date)" >> results/chain_status.log
echo CHAIN_DONE >> results/chain_status.log
