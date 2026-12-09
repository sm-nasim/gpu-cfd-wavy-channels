# End-to-end CPU and GPU-backed CFD comparison

The same body-fitted Taylor–Hood flow and quadratic thermal discretizations ran with either SciPy sparse direct solves or FP64 NVIDIA cuDSS solves for the initial Stokes problem, all Newton corrections, and the thermal system. The GPU path uses iterative refinement and verifies each returned linear solution. Mesh generation, assembly, Newton line search and postprocessing run on the CPU. Each mode starts from the original initialization and the same Re continuation on layout I at Re = 50 with fixed total heating. Three trials per mesh use alternating backend order on the same NVIDIA GRID A100X-10C VM, with one numerical-library host thread.

| Mesh | CPU median CFD time | GPU-backed median CFD time | CPU / GPU-backed |
|---|---:|---:|---:|
| 100 × 16 | 3.011 s | 3.500 s | 0.86× |
| 200 × 32 | 17.065 s | 9.596 s | 1.78× |

The timed workflow includes initialization, assembly, transfers, iterative refinement, checks and postprocessing. It excludes Python process launch and the final files being compressed and written. At 200 × 32, the flow linear solves fell from 11.398 s to 3.976 s. The thermal stage was slightly slower with CUDA. The size effect in the measured end-to-end workflow therefore comes primarily from the flow linear solves.

The paired CPU/GPU relative differences were below 3.3e-15 for velocity and pressure coefficients and below 2.0e-14 for temperature coefficients. Every timed run passed momentum, mass and heat-balance checks. This is numerical agreement on the same discretization and does not change the paper's conditional inlet validation. The result measures a hybrid CFD workflow and applies to the tested grids, Reynolds number and VM.

An unrefined cuDSS smoke run failed its linear residual check. The retained refined smoke and all timed CUDA trials used five permitted iterative refinement steps and the unchanged linear residual criterion.

[Timings plot](flow_and_thermal_timings.pdf) · [Trials and numerical checks](comparison.csv) · [Run log](full_run.log) · [NVIDIA direct solver API](https://docs.nvidia.com/cuda/nvmath-python/1.0.1/host-apis/sparse/generated/nvmath.sparse.advanced.DirectSolver.html)

## GPU demonstration

Run from the project root with CUDA device access and the documented local CuPy, nvmath-python and cuDSS packages. Use a new output directory for each trial.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUPY_CACHE_DIR="$PWD/.cache/cupy" \
  .venv-hpc/bin/python src/fem_reference_solver.py --layout I --nx 200 --ny 32 \
  --re 50 --thermal-order 2 --inlet-profile parabolic --graded-transitions \
  --streamline-length area --heating fixed-total-heat --flow-backend cuda \
  --thermal-backend cuda --out runs/proposal_gpu_flow/demo
```
