# Held-out cost-aware ILU and mesh-size experiment

The rule estimates the extra GMRES work from keeping a stale factor. It fits the log of the stale/fresh Arnoldi-step ratio against log(1 + defect), separately for CPU and CUDA, with a nonnegative slope and a predicted ratio clipped to [1, 12]. The six training pairs use only the existing upstream 200 × 32 sequence and compare always-rebuild against retaining the initial factor. The fit does not use calibration wall times. During evaluation the rule converts the predicted excess work into seconds using the most recent fresh correction time, then compares that estimate with the most recent setup time. It retains the previous adaptive policy's convergence guard. The model, its training data hashes, and its coefficients were frozen before any held-out timings.

The held-out series uses layout I at Re = 125.999, 250 and 400 with the adopted parabolic inlet and fixed total heat. Both meshes use the same three operating points. The thermal systems were assembled from the saved, converged flow fields. Mesh topology and flow coefficient locations were verified, and the resulting fixed-heat solutions passed the global energy balance check. Source maps and input hashes are in each `runs/cost_policy/<mesh>/case_*/flow_provenance.json`. Changing the wall heating does not affect the constant-property flow equations in this model.

| Mesh and backend | Unknowns | Always rebuild | Periodic3 | Fixed defect | Cost-aware |
|---|---:|---:|---:|---:|---:|
| 400 × 64 CPU | 107,328 | 3.362 s | Failed | 3.384 s | 3.391 s |
| 400 × 64 CUDA | 107,328 | 7.613 s | Failed | 7.646 s | 11.327 s |
| 600 × 96 CPU | 239,320 | 9.286 s | Failed | 9.361 s | 9.359 s |
| 600 × 96 CUDA | 239,320 | 15.402 s | Failed | 15.373 s | 21.757 s |

Times are medians of three repeats per policy on the same A100 VM with cached CUDA triangular analysis and one host numerical-library thread on both paths. Timing includes configuration, transfers, probes, factor setup, corrections and verification. Input loading, row equilibration, the independent direct solutions, and warmup are excluded. The accepted methods meet the same equilibrated residual, original residual and direct-reference accuracy checks. Failed sequences are kept in the raw results and have no accepted timing median.

The short series exposes periodic3 to both jumps with only the initial ILU. It failed at Re = 400. The fixed-defect policy rebuilt at both jumps and passed. On CUDA, the cost-aware policy underestimated the cost of late reuse at Re = 400 at both sizes. It attempted reuse, then obtained an acceptable solution by rebuilding through the guard. The measured cost includes the wasted work. CPU cost-aware behavior was essentially the same as fixed-defect or always-rebuild here. The strongest outcome is that the trained rule did not generalize better than the simpler policy on this transfer test. The short series and shared operating points do not support broad conclusions about all geometries or rebuild schedules.

CPU was still faster for the accepted thermal-only comparisons on both meshes. The CUDA-to-CPU fixed-defect time ratio narrowed from 2.26 to 1.64 as the mesh grew. A separate end-to-end CFD study did show a speedup at its larger tested grid using GPU direct solves for the flow equations. The two experiments use different sparse algorithms and workloads.

[Timing plot](mesh_size_timing.pdf) · [Comparison CSV and exact checks](comparison.csv) · [Frozen CPU model](model_cpu.json) · [Frozen CUDA model](model_cuda.json) · [End-to-end CFD report](../proposal_gpu_flow/REPORT.md)
