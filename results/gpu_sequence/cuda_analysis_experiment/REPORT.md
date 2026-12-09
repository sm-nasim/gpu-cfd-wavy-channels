# CUDA triangular-analysis reuse for related CFD thermal systems

The original CuPy profile spent 33.92 s in 1,024 cuSPARSE triangular-analysis calls. The implemented option `--cuda-cache-analysis` prepares L and U once per immutable ILU factor, holds the cuSPARSE analysis workspace and dense buffers, and reuses them for Krylov solves and defect probes. A rebuild replaces the factor and its analysis. Stock CuPy remains the default. The new experiment preserves the FP32 Krylov method, the FP64 outer checks, the ILU controls, the defect threshold and the seven original CFD inputs.

## Measured effect

| Order | CPU adaptive, median | Stock CUDA adaptive, one repeat | Cached CUDA adaptive, median | Stock divided by cached |
|---|---:|---:|---:|---:|
| Forward | 1.081 s | 31.305 s | 6.290 s | 4.98× |
| Reverse | 1.054 s | 31.515 s | 6.315 s | 4.99× |

CPU and cached CUDA used three repeats of all four policies in each order, with one host thread on the same GRID A100X-10C VM. Each stock adaptive value is a single contemporaneous check. The earlier independent three-repeat stock medians were 31.602 s forward and 31.525 s reverse. Both CUDA modes used 420 Arnoldi steps and four factor builds for both adaptive sequences. Within cached CUDA, adaptive improved on always-rebuild by 9.3% forward and 8.8% reverse. CPU was faster for every matched policy.

All 350 timed cases passed. Maximum original relative residual was 1.063e-9 and maximum relative solution error against the direct CPU solve was 2.971e-10. The separate smoke and profile runs also passed. The cached forward always-rebuild profile recorded 16 analysis calls and 0.485 s in the host API, down from 1,024 calls and 33.92 s in the equivalent earlier stock profile. Both counts include one warmup. Profile timings are separate from benchmark repeats.

## Contribution and scope

cuSPARSE provides reusable analysis. The contribution is integrating its lifetime with the CFD solver's existing ILU rebuild policy and measuring the combination on an actual related-system sequence, with stock CUDA and matched CPU comparisons. This study measures the exported thermal linear solves. It does not establish whole-CFD acceleration or a new general algorithm. The selected paper comparison remains conditional on the adopted inlet assumption.

[cuSPARSE API and reuse requirements](https://docs.nvidia.com/cuda/archive/13.4.1/cusparse/generic-api/generic-api-functions.html) · [Stock baseline](../jetstream_20261117_run1/REPORT.md) · [Timing plot](comparison.pdf) · [All timings and numerical checks](comparison.json) · [Profile summary](profile_summary.json) · [Run log](experiment.log)
