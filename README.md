# GPU-Accelerated CFD of Partially Wavy Cooling Channels

![CUDA](https://img.shields.io/badge/CUDA-12.9-76B900?logo=nvidia&logoColor=white)
![cuDSS](https://img.shields.io/badge/NVIDIA-cuDSS-76B900?logo=nvidia&logoColor=white)
![CuPy](https://img.shields.io/badge/CuPy-GPU%20arrays-blue)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FEM](https://img.shields.io/badge/method-finite%20elements-C8102E)
![GPU](https://img.shields.io/badge/hardware-NVIDIA%20A100-76B900)

> **In one line:** a GPU-resident finite-element CFD solver, 17.9× faster than its CPU-assembly version and validated within 1.38% against a published COMSOL study. With it we found that the study's high-amplitude steady flows are physically unstable, and that the real flow transfers up to 11% more heat.

A finite-element flow and heat-transfer solver written from scratch that runs **entirely on an NVIDIA GPU**. We validated it against a published COMSOL study and then used its speed for analyses that study did not do: stability of the steady flows, the flow that actually occurs, second-law checks and design gradients at equal pumping power.

*Author: SM Nasim Uddin.*

<p align="center"><img src="results/presentation/flow_symmetry_breaking.gif" width="85%"><br>
<em>GPU time integration (Case I, α = 0.6, Re = 200): the published symmetric flow breaks symmetry and settles into a stable asymmetric flow with 11% more heat transfer.</em></p>

## Research contributions

1. **A GPU-resident FEM solver for coupled flow and heat transfer.**
   - Assembly, factorization and solves all run on the GPU.
   - A fixed-topology morphing mesh lets one cuDSS analysis be reused for every design, Reynolds number and Newton step.
2. **Independent reproduction of a published COMSOL study.** We covered all four amplitudes and all Re, with a mean error of 1.38%. We also identified the inlet profile that reproduces the published values, and the regime where the outlet condition becomes ill-posed.
3. **A new physical finding.**
   - GPU eigenvalue analysis shows the published high-amplitude steady flows lose stability through a symmetry-breaking pitchfork at Re ≈ 54.
   - We computed the stable flow that replaces them. Whether it helps heat transfer depends on wave-block spacing: +11% in Case I, under 2% in Cases II and III.
4. **Fair design comparison.**
   - An exact entropy identity: the published entropy number carries no information beyond Nu.
   - A direct pumping-power audit.
   - GPU tangent sensitivities with optimization at equal pumping power, where the straight channel remains best.

## Skills demonstrated

- **GPU computing:**
  - CUDA concepts in practice: data parallelism, atomic operations, device residency.
  - CuPy kernels.
  - NVIDIA cuDSS sparse direct solver: analysis reuse, complex factorizations, iterative refinement.
  - Profiling and Amdahl-driven optimization.
- **Numerical methods:**
  - Finite elements (Taylor–Hood, SUPG).
  - Newton and continuation.
  - Sparse linear algebra.
  - Shift-invert Arnoldi eigenvalue analysis.
  - Implicit time integration.
  - Tangent sensitivities and gradient-based optimization.
- **Fluid mechanics and heat transfer:** laminar convection, hydrodynamic stability and bifurcations, second-law (entropy generation) analysis.
- **Research practice:**
  - Verification against a CPU reference.
  - Validation against literature.
  - Mesh and domain-length studies.
  - Honest reporting of negative results and limits.
  - Fully scripted, reproducible figures and reports.

## Highlights

| Result | Value |
|---|---|
| Validation against the published COMSOL table (72 points) | mean error **1.38%**; 69/72 within 3% |
| GPU vs CPU matrix agreement | **3×10⁻¹⁶** (machine precision) |
| Full Reynolds-number sweep, finest mesh (600×96) | **258.5 s → 14.5 s (17.9× faster)** |
| Instability onset of the published symmetric flows (α = 0.6) | **Re ≈ 54** (pitchfork, symmetry breaking) |
| Heat-transfer gain of the real (asymmetric) flow | **+11% Case I**; under 2% for Cases II and III |
| Equal-pumping-power comparison | no tested wavy design beat the straight channel |

## What we did

1. **Solver.** We wrote a solver for steady, 2-D, incompressible, laminar flow with heat transfer.
   - Taylor–Hood P2/P1 finite elements, with SUPG for heat transport (Péclet number up to 2772).
   - Full Newton iteration with continuation in Re.
   - One morphed mesh topology for every design.
2. **GPU-resident pipeline.**
   - Element matrices are assembled as batched CuPy `einsum` kernels and scattered into fixed CSR slots with atomic adds (`cp.add.at`).
   - Every linear system is solved with **NVIDIA cuDSS**, called through nvmath-python.
   - The sparsity pattern never changes, so the cuDSS analysis phase runs once and is reused (4.6× faster solves).
   - No host transfers happen inside the Newton loop.
3. **Validation.** We compared against all published amplitudes α = 0.3–0.6 and Re = 5–400, on two meshes, plus an outlet-length study.
4. **Stability.** We solved the generalized eigenproblem `J q = σ M q` by shift-invert Arnoldi, using complex cuDSS factorizations on the GPU.
5. **The real flow.** We kicked the flow along the unstable mode, then marched in time with linearly implicit Euler, `(M/Δt + J) d = −R`, until it reached a stable asymmetric steady state.
6. **Second law and design.**
   - An entropy identity: the paper's entropy number follows exactly from Nu and the outlet temperature.
   - Where the pumping power goes: up to 28% of Δp × flow is not dissipated inside the channel.
   - GPU tangent sensitivities (`J dU/ds = −∂R/∂s`), within 0.3–1.5% of brute-force re-solves.
   - An optimizer at fixed pumping power.

| Validation | GPU speed-up |
|---|---|
| ![validation](results/presentation/fig_validation_pair.png) | ![speed-up](results/presentation/fig_speedup.png) |
| **Stability of the published flows** | **Real flow vs published flow** |
| ![stability](results/report_figures/fig_stability.png) | ![asymmetric](results/report_figures/fig_asym_all.png) |

![Case I contours](results/report_figures/fig_caseI_contours.png)
*Case I, α = 0.6, Re = 200: the published symmetric flow (a, c) and the stable asymmetric flow found on the GPU (b, d).*

## Repository layout

```
src/            solver and analysis code (flat, imported by each other)
  gpu_fem.py        GPU finite-element assembly (CuPy einsum + atomic scatter)
  gpu_solver.py     Newton solver, cuDSS wrapper, outputs (Nu, Δp, entropy)
  gpu_stability.py  mass matrix, shift-invert Arnoldi eigenvalues
  asymmetric_branch.py   kick + time marching to the real flow
  run_full_validation_gpu.py, run_stability_map.py, run_domain_study.py, shape_sensitivity.py, gpu_optimize.py, ...
  benchmark_*.py    GPU timing studies (tiers, analysis reuse, batching)
  build_*.py, make_*.py, plot_*.py   figures and animations
  metal/, *metal*.py, benchmark_sequence_solver.py   earlier Apple-GPU / iterative-solver experiments
hpc/            batch scripts for the cloud GPU (Jetstream2)
scripts/        long-running study drivers
cases/          case definitions and adopted assumptions
data/           solver inputs and the bibliography (published values are not redistributed; see data/README.md)
results/        figures, CSV/JSON results of every study
```

## Running it

Requirements: an NVIDIA GPU with CUDA 12, plus Python 3.11 or newer. We used one A100 virtual GPU with 10 GB.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # numpy, scipy, scikit-fem, matplotlib, ...
pip install imageio   # only for rebuilding the flow animation
pip install cupy-cuda12x nvmath-python[cu12] nvidia-cudss-cu12
python src/verify_gpu_solver.py I 0.4    # GPU vs CPU checks (layout, amplitude)
python src/run_full_validation_gpu.py    # validation sweep
python src/run_stability_map.py 200x32   # eigenvalue map (mesh)
python src/asymmetric_branch.py 25 400x64 I   # real flow: domain length, mesh, layout
```

Large intermediate files (`.npz` states, run folders and logs) are not tracked. Each script regenerates its own outputs under `results/`.

**Software:**
- CUDA 12.9
- NVIDIA cuDSS 0.8
- nvmath-python 1.0
- CuPy 14
- scikit-fem 11
- NumPy and SciPy
- Matplotlib and imageio

## Attribution and citation

This project validates against, and builds on, the following study. All credit for the original configuration and its published data belongs to its authors:

> F.Q. Al-Daamee, N.H. Hamza, M. Khoshvaght-Aliabadi, *On the corrugation effect on thermo-fluids characteristics and entropy generation in channels equipped with wavy and straight sections*, **Journal of Engineering Research** 13 (2025) 1785–1797. https://doi.org/10.1016/j.jer.2024.05.021

- **Not included:** the paper itself and its figures are **not redistributed** here. Please get them from the publisher through the DOI above.
- **Published values are not redistributed.** Our validation figures compare our results with the cited study's published values, for scholarly comparison only. To re-run the comparison scripts, take the values from your own copy of the paper (see [data/README.md](data/README.md)).
- **Who did what:** the solver, results and conclusions are the author's own work. Statements about the paper, such as the instability of its high-amplitude steady flows, concern the physical behaviour of the reported solutions. They are not a criticism of the authors' numerical work, which we reproduce within 1.38%.
- **Trademarks:** COMSOL, NVIDIA, CUDA and cuDSS are trademarks of their respective owners. This project is not affiliated with them.

Other literature we consulted is listed in [data/literature/references.bib](data/literature/references.bib).

To cite this repository, see [CITATION.cff](CITATION.cff).
