# Wall-mean stopping with adjoint refresh

A previous case's adjoint predicted the wrong sign of wall-mean error on one large Reynolds-number jump. This experiment implemented and tested a safeguard using the current equilibrated matrix. It refreshes the adjoint with a CPU FP64 direct transpose solve when the relative dual defect ‖g − Aᵀz‖/‖g‖ exceeds 0.05. The guarded and fresh-adjoint policies can stop after the relative equilibrated residual falls below 1e-5 and twice the magnitude of the estimated wall-mean error is below 1e-5 of the current mean. The strict reference policy uses the established 1e-9 residual criterion. The cap-only control stops at 1e-5 without computing an adjoint.

The CUDA runs used the GRID A100X-10C for FP32 GMRES sparse operations and cached cuSPARSE triangular solves. ILU setup, adjoint assessment and refresh, and FP64 outer residuals remained on the CPU. CPU and CUDA used the same per-case primal factor policy, prior-case warm starts and stopping thresholds. There were three repeats of each policy and order. Cap-only repeats were run as a separate sequential control. Timing includes adjoint work and factor setup and excludes initialization and independent direct primal reference computation.

| Backend and sequence | Strict residual | Residual cap only | Fresh adjoint | Guarded adjoint |
|---|---:|---:|---:|---:|
| CPU forward | 1.516 s | 1.417 s | 2.530 s | 2.530 s |
| CPU reverse | 1.457 s | 1.350 s | 2.452 s | 2.454 s |
| CUDA forward | 6.887 s | 4.643 s | 5.811 s | 5.812 s |
| CUDA reverse | 6.816 s | 4.584 s | 5.754 s | 5.760 s |

All 336 timed cases met the 1e-5 relative wall-mean error target. No goal stop exceeded that target. The largest relative goal error was 8.546e-7 on CPU and 4.247e-7 on CUDA. All tested candidate dual defects were between 0.827 and 18.927. The guard therefore refreshed at every case and agreed with the fresh-adjoint policy. Both adjoint policies made exactly the same correction counts and attained exactly the same wall-mean errors as cap-only on all tested cases. For CUDA, these three policies each took eight corrections per sequence, versus fourteen for the strict policy. The two adjoint policies added about 1.2 seconds per CUDA sequence.

On these systems and targets, loosening the residual criterion explains the reduction in work. The safeguarded adjoint added no observed protection over cap-only and incurred extra runtime. The goal tolerance is specific to mean wall temperature, and the looser residual criterion does not guarantee the accuracy of the full temperature field or the peak wall temperature. Both sequence orders use the same seven systems. The observed error rates are empirical and supply no certified bound or novelty claim.

An initial CPU run stalled while writing a partial file and was interrupted. Its output is retained in the `cpu/` directory. The comparison uses the replacement CPU and CUDA runs with atomic result writes. Source files and hashes for the accepted experiment are saved alongside the results.

[Plot](wall_mean_stopping.pdf) · [Summary CSV](summary.csv) · [Numerical checks](summary.json) · [Raw CUDA](cuda_verified/benchmark.json) · [Raw CPU](cpu_verified/benchmark.json) · [CUDA cap control](cuda_cap/benchmark.json) · [CPU cap control](cpu_cap/benchmark.json)

## Reproduction

Use the project virtual environment, one host thread, and CUDA device access. Set `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` and a project-local `CUPY_CACHE_DIR`. For the three principal policies use `.venv-hpc/bin/python src/benchmark_wall_mean_stopping.py --backend cuda --out <new-output-directory>`. Use `--backend cpu` for the CPU counterpart. For the cap control, use the same arguments with the following entry point.

```bash
PYTHONPATH="$PWD/src" .venv-hpc/bin/python -c '
import benchmark_wall_mean_stopping as bench
bench.POLICIES = ("residual",)
bench.RESIDUAL_RTOL = bench.RESIDUAL_CAP
bench.main()
' --backend cuda --out <new-output-directory>
```
