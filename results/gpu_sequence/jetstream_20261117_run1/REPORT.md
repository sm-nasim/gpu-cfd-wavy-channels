# Same-host CPU and CUDA thermal-system benchmark

The workload consists of seven exported finite-element thermal systems from the upstream corrugation layout with fixed total heating, a developed inlet and a 200×32 mesh. Each matrix has 28,600 unknowns and 324,956 nonzeros. All 21 input files matched their saved SHA-256 digests. The reverse experiment uses the same matrices in the opposite order.

## Environment and timing

The Linux VM `gpu-vm` exposes a GRID A100X-10C with 10 GiB of device memory and compute capability 8.0. The CPU is AMD EPYC-Milan with eight virtual CPUs visible. The NVIDIA driver is 580.159.03 and the project-local CUDA runtime is 12.9. Python 3.12.16, CuPy 14.2.0, SciPy 1.16.3 and NumPy 2.5.5 were used. Both backends used one host BLAS/OpenMP thread. GPU snapshots and the run log record device use at launch and between executable runs. Performance on a shared VM can vary.

Each timed sequence includes matrix configuration and transfers, ILU setup and uploads, defect probes, FP32 Krylov corrections, FP64 outer work and numerical verification. Input loading, equilibration, direct reference solves and startup before the timed repeats are excluded. Three repeats per policy used rotating policy order. Each process ran one excluded warmup. The preceding CUDA smoke test also built the local JIT cache.

The initial sandboxed NVIDIA check failed because its device namespace did not expose the GPU nodes. Running with authorized device access resolved this without a driver or system CUDA change. A sandboxed dependency install failed DNS resolution. Network access allowed the dependencies to be installed into the project virtual environment.

## Solver comparison

Both backends use the same sequence, preceding-case warm starts, ILU drop tolerance of 0.001 and fill factor of 8, defect cutoff of 0.35, and outer tolerances. The independently computed FP64 direct solutions are used for verification. CPU uses SciPy for all work. CUDA uses CuPy for sparse Krylov operations and cuSPARSE triangular applications, with CPU ILU setup, small least-squares solves and FP64 outer residuals and updates.

Both solvers use restart length 30, an inner relative tolerance of 0.01 and a 90-step maximum per correction. SciPy uses left preconditioning and can terminate inside a restart cycle. CuPy 14.2.0 uses right preconditioning and checks the true inner residual at 30-step cycle boundaries. The raw JSON records callback scope and the corresponding number of Arnoldi steps. Equal maximum budgets give a comparison of two library workflows. An estimate of hardware-only speedup would require matching their Krylov algorithms and work.

CuPy's triangular solve path creates descriptors and runs cuSPARSE sparse triangular analysis on each application. This is a plausible source of overhead in addition to the larger observed Arnoldi counts. These runs do not isolate the cost of that analysis.

## Results

All 336 timed cases, seven CUDA smoke cases and five excluded warmups passed. The maximum equilibrated residual was 8.349e-10 (limit 1e-9). The maximum original-system residual was 1.063e-9 (limit 1e-8). The maximum relative solution error against the independent direct CPU solution was 2.970e-10 (limit 1e-7). Some inner solves reached their cap, particularly with stale factors. The outer correction and verification criteria passed for every accepted case.

| Order | Policy | CPU seconds, median (range) | CUDA seconds, median (range) | Rebuilds, CPU / CUDA | Arnoldi steps, CPU / CUDA |
|---|---|---:|---:|---:|---:|
| Forward | always | 1.501 (1.489–1.512) | 31.520 (31.516–31.553) | 7 / 7 | 57 / 420 |
| Forward | periodic3 | 1.273 (1.265–1.281) | 35.304 (35.303–35.306) | 3 / 3 | 186 / 480 |
| Forward | never | 3.016 (3.014–3.029) | 64.257 (64.224–64.305) | 1 / 1 | 814 / 900 |
| Forward | adaptive | 1.041 (1.041–1.062) | 31.602 (31.601–31.610) | 4 / 4 | 62 / 420 |
| Reverse | always | 1.539 (1.516–1.601) | 31.509 (31.492–31.513) | 7 / 7 | 57 / 420 |
| Reverse | periodic3 | 2.589 (2.579–2.623) | 50.152 (50.085–50.207) | 3 / 3 | 567 / 690 |
| Reverse | never | 2.152 (2.143–2.168) | 50.040 (50.034–50.324) | 1 / 1 | 536 / 690 |
| Reverse | adaptive | 1.074 (1.068–1.079) | 31.525 (31.519–31.668) | 4 / 4 | 64 / 420 |

CPU was faster for every matched policy, by 19.4–30.4× across the sequence orders. CPU adaptive had the lowest CPU time in both orders. CUDA adaptive reduced factor builds from seven to four and approximately halved CUDA time relative to never rebuilding in the forward order. It stayed within 0.3% of always rebuilding in both orders. Forward CUDA median factor time fell from 1.280 s to 0.726 s, a small share of the roughly 32 s sequence. In both CUDA orders, always and adaptive each used 420 Arnoldi steps, while CPU adaptive used 62 forward and 64 reverse.

The first attempt was interrupted during its reverse CUDA run after a benchmark source mismatch was found. The original forward source was restored to its recorded SHA-256. The reverse trials were rerun using an immutable copy of that source. The interrupted attempt remains in this directory and only the replacement reverse trials contribute to the table.

- [Timing plot](policy_timings.pdf) and [numerical checks plot](numerical_checks.pdf)
- [Policy summary CSV](policy_summary.csv) and [machine-readable acceptance checks](numerical_checks.json)
- [Forward CPU](cpu_forward/benchmark.json), [forward CUDA](cuda_forward/benchmark.json) and [CUDA smoke](cuda_smoke/benchmark.json)
- [Verified reverse CPU](../jetstream_20261117_reverse_verified/cpu_reverse/benchmark.json) and [verified reverse CUDA](../jetstream_20261117_reverse_verified/cuda_reverse/benchmark.json)
- [Initial run log](run.log), [verified reverse log](../jetstream_20261117_reverse_verified/run.log) and [software and hardware provenance](environment.txt)

## Scope

These measurements cover the exported temperature linear systems. The paper comparison remains conditional on the adopted parabolic inlet, while the paper prints a uniform inlet. The uniform-inlet audit did not pass all three finest-grid reference checks. Published contours are qualitative comparisons and the documented raw temperature excursions are retained. The physical sweep has finest-grid confirmation for only the selected cases described in the project handoff. Preconditioner reuse and mixed precision have prior art. The ranking-preserving and temperature-adjoint precision controllers remain proposals.

[CuPy 14.2.0 GMRES implementation](https://github.com/cupy/cupy/blob/v14.2.0/cupyx/scipy/sparse/linalg/_iterative.py) · [CuPy ILU implementation](https://github.com/cupy/cupy/blob/v14.2.0/cupyx/scipy/sparse/linalg/_solve.py) · [CuPy cuSPARSE wrapper](https://github.com/cupy/cupy/blob/v14.2.0/cupyx/cusparse.py)
