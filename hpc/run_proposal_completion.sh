#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
cost=results/cost_policy
flow=results/proposal_gpu_flow
python_exec=${CFD_PYTHON:-.venv-hpc/bin/python}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUPY_CACHE_DIR="$PWD/.cache/cupy"
export PYTHONUNBUFFERED=1

sha256sum -c "$cost/benchmark_source.sha256"
sha256sum -c "$flow/source.sha256"
sha256sum -c "$cost/frozen_models.sha256"
nvidia-smi -q > "$flow/gpu_before.txt"
"$python_exec" -m pip freeze > "$flow/packages.txt"
failed=0
for size in 100x16 200x32; do
    for repeat in 0 1 2; do
        if (( repeat % 2 == 0 )); then backends=(scipy cuda); else backends=(cuda scipy); fi
        for backend in "${backends[@]}"; do
            sha256sum -c "$flow/source.sha256"
            out="runs/proposal_gpu_flow/${size}_${backend}_r$repeat"
            mkdir "$out"
            if ! "$python_exec" src/fem_reference_solver.py --layout I --nx "${size%x*}" --ny "${size#*x}" \
                --re 50 --thermal-order 2 --inlet-profile parabolic --graded-transitions \
                --streamline-length area --heating fixed-total-heat --flow-backend "$backend" \
                --thermal-backend "$backend" --out "$out" > "$out/solver.log" 2>&1; then
                printf 'Failed %s; see solver.log\n' "$out"
                failed=1
            fi
            printf 'Finished trial %s\n' "$out"
        done
    done
done

# Calibrations and data exports are complete before these timed trials.
for size in 400x64 600x96; do
    for backend in cpu cuda; do
        sha256sum -c "$cost/benchmark_source.sha256"
        sha256sum -c "$cost/frozen_models.sha256"
        flags=()
        if [[ "$backend" == cuda ]]; then flags+=(--cuda-cache-analysis); fi
        out="$cost/eval_${size}_$backend"
        mkdir "$out"
        if ! "$python_exec" src/benchmark_sequence_solver.py --backend "$backend" "${flags[@]}" \
            --cost-model "$cost/model_$backend.json" --policies always,periodic3,adaptive,cost \
            --repeats 3 --sequence "data/cost_policy_layout_I_$size.json" --out "$out" \
            > "$out/solver.log" 2>&1; then
            printf 'Failed %s; see solver.log\n' "$out"
            failed=1
        fi
        printf 'Finished %s\n' "$out"
    done
done
nvidia-smi -q > "$flow/gpu_after.txt"
exit "$failed"
