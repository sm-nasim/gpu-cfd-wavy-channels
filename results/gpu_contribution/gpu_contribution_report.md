# GPU-computing contribution: implemented local experiment

The primary contribution is now the GPU workflow and its ablation, with CFD supplying the related linear systems. ML is supplementary.

The residual-based rule reduces forward Metal sequence time by 29.88% versus rebuilding every case (1.2517s to 0.8777s median). This is a policy improvement within a hybrid GPU workflow, not a whole-CFD or hardware-only speedup.

All reported variants pass the original-system and independent CPU solution checks. Maximum relative solution error is 3.030e-10; maximum residual is 1.542e-09. Half storage reduces total CSR matrix bytes by 23.95%, while only the coefficient payload is halved. Indices remain full-width.

The custom half-storage GPU matvec reduces kernel command time by 21.58% versus the float32-storage kernel on this matrix. It increases full-sequence solve time because correction work grows; kernel improvement is not a whole-solver speedup.

The forward sequence contains actual thermal matrices at Re=100,105,110,160,165,250,120 on a common 200x32 CFD mesh. The reverse experiment changes the ordering of the same matrices; it is not a new independent matrix dataset. A manufactured cancellation example separately verifies the half-to-float32 precision upgrade.

Measured variants:

| Backend | Policy | Median seconds | Rebuilds |
|---|---|---:|---:|
| CPU mirror | always | 1.1950 | 7 |
| CPU mirror | periodic3 | 0.9824 | 3 |
| CPU mirror | never | 2.2827 | 1 |
| CPU mirror | adaptive | 0.8220 | 4 |
| Metal CSR32 | always | 1.2517 | 7 |
| Metal CSR32 | periodic3 | 1.0706 | 3 |
| Metal CSR32 | never | 2.5660 | 1 |
| Metal CSR32 | adaptive | 0.8777 | 4 |
| Metal guarded half | always | 1.4274 | 7 |
| Metal guarded half | periodic3 | 1.3731 | 3 |
| Metal guarded half | never | 2.8404 | 1 |
| Metal guarded half | adaptive | 1.0539 | 4 |
| Metal reverse order | always | 1.2410 | 7 |
| Metal reverse order | periodic3 | 2.1285 | 3 |
| Metal reverse order | never | 1.7791 | 1 |
| Metal reverse order | adaptive | 0.8775 | 4 |

The local backend executes CSR matvecs on GPU. ILU factor construction/application, Krylov control and float64 residuals remain on CPU. GPU command timestamps and positive matvec counts are retained. The CUDA backend is prepared but not remotely tested; fill-factor-8 CuPy ILU setup uses CPU, while its factor solves use GPU. No backend silently substitutes a CPU direct solve.

Policy timing includes operator configuration/transfers, defect probes, preconditioner setup, correction work and numerical verification. It excludes matrix loading, independent direct reference solutions and GPU server/JIT startup. Startup costs are not a claimed whole-simulation speedup. Three policy-order-rotated repetitions follow a warmup, after the background CFD calculations complete.

Reuse and mixed precision already have prior literature. The defensible contribution is the custom implementation and workload-specific study, including negative precision/performance tradeoffs. See [Anzt et al.](https://faculty.cc.gatech.edu/~echow/pubs/anzt-chow-saak-dongarra.pdf) and [CuPy ILU execution split](https://docs.cupy.dev/en/stable/reference/generated/cupyx.scipy.sparse.linalg.spilu.html).

Jetstream2 was selected, but the instance SSH destination/login is missing. No CUDA/HPC result is reported. Files in `hpc/` and the portable bundle prepare that step.
