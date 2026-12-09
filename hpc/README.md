# Jetstream2 GPU benchmark deployment

The user selected Jetstream2 and SSH. The instance IP/hostname, login and authentication route have not been supplied. No remote connection or CUDA run has been performed. Do not treat the local Metal results as Jetstream2 measurements.

The benchmark uses actual exported CFD thermal matrices and right-hand sides. It does not need to rerun the full CFD solver on the remote host. It tests a float32 sparse correction solve, float64 outer verification and four preconditioner-reuse policies. `adaptive` rebuilds after a normalized one-step defect greater than 0.35 or a convergence guard, rather than changing the equations.

## Before running

Use a Jetstream2 instance with an accessible NVIDIA GPU and a compatible NVIDIA driver/runtime. Check `nvidia-smi`. Ordinary Jetstream2 SSH access alone does not establish that a GPU is allocated. Never send passwords or private keys in chat.

Copy the portable benchmark bundle into a project directory on the instance. It contains only scripts and the actual sparse systems, not the Mac virtual environment or binary executables. On the host:

```sh
python3 -m venv .venv-hpc
source .venv-hpc/bin/activate
python -m pip install numpy scipy
# Choose the wheel matching the verified CUDA runtime, e.g. for CUDA 12:
python -m pip install 'cupy-cuda12x>=14,<15'
CFD_PYTHON=.venv-hpc/bin/python bash hpc/run_cuda_sequence.sh
```

The wheel choice above is an example pending hardware/runtime inspection, not a verified installation recipe for an unknown instance. Do not install GPU drivers or modify system CUDA as part of this script.

Run the CPU comparison on the same instance, without overlapping CFD/GPU workloads:

```sh
.venv-hpc/bin/python src/benchmark_sequence_solver.py --backend cpu --repeats 3 --out results/gpu_sequence/jetstream_cpu
```

Record `nvidia-smi`, CPU model, software versions, active threads and any competing workload. The benchmark excludes matrix loading and reference calculation from policy timing; device configuration/transfers, factor setup, defect probes, correction solves and verification are inside the timed policy. A warmup is excluded and policy order rotates across three repeats.

CuPy's fill-factor-8 ILU setup uses the CPU; factor applications run on GPU. The code does not claim fully GPU-resident CFD. CuPy's small solver control/least-squares implementation may also involve host work. Full PDE assembly, flow solution and mesh generation remain CPU work. The Metal backend has a more limited split: GPU CSR matvecs with CPU Krylov, ILU and residuals. Compare and label these paths explicitly.

No backend silently falls back to a CPU direct solve. Failed convergence is recorded; it is not a successful performance sample. The full float64 CPU direct solution is used only as independent verification, never as an initial guess for the iterative solve.

Primary references: [CuPy GMRES](https://docs.cupy.dev/en/stable/reference/generated/cupyx.scipy.sparse.linalg.gmres.html), [CuPy ILU and its CPU/GPU split](https://docs.cupy.dev/en/stable/reference/generated/cupyx.scipy.sparse.linalg.spilu.html).

## FP64 GPU-backed CFD

The optional cuDSS backend runs the Stokes and Newton linear systems and thermal solve with NVIDIA on the GPU. Assembly and nonlinear control remain on the host. The tested environment adds these project-local packages to the CuPy CUDA 12 setup:

```sh
.venv-hpc/bin/python -m pip install 'scikit-fem==11.0.0' 'nvmath-python==1.0.1' 'nvidia-cudss-cu12==0.8.0.10'
```

Use `--flow-backend cuda --thermal-backend cuda` with `src/fem_reference_solver.py`. The [GPU CFD report](../results/proposal_gpu_flow/REPORT.md) includes a reproducible demonstration command and paired numerical comparisons. The thermal-only cost-policy timings use a separate CuPy sparse GMRES path.
