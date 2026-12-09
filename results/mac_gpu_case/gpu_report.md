# MacBook GPU case

**An actual Apple M5 Metal thermal solve completed and passed a same-mesh CPU comparison.** This is a hybrid CFD execution, not a full-GPU Navier–Stokes solver.

Case I: Re=5, alpha=0.4, Pr=6.93, developed parabolic inlet, 100x16 mesh, quadratic temperature. This small-mesh case tests backend equivalence; it does not replace the finest reference-validation meshes.

Nu CPU=1.2813001701; Nu GPU=1.2813001701; relative difference=1.314e-09%. Temperature coefficient relative L2=9.465e-12; maximum absolute difference=5.077e-11.

Raw theta bounds: [-0.003829, 1.001112]. Mass imbalance=3.553e-15; heat imbalance=2.720e-11. Fields are not clipped.

## Execution and timing

Apple Metal Performance Shaders performs float32 dense LU factorization and triangular solves. Float64 CPU residuals drive GPU correction solves until the original float64 system residual passes. Flow, mesh/matrix assembly and postprocessing stay on CPU. No CPU-solver fallback is allowed in the Metal backend.

Median of three timed solves after one warmup: CPU sparse LU 0.015912s; Metal mixed solve 1.201390s. CPU/GPU time ratio=0.013. Measured acceleration: False.

This compares the existing sparse CPU algorithm with a dense GPU proof of concept. GPU timing includes synchronization and float64 residual/refinement but excludes dense conversion, input loading and process startup. It is not an end-to-end CFD speedup claim. Sparse storage and a GPU-suitable iterative/preconditioned method are required before production-scale performance claims.

The initial 50x12 Re250 experiment reproduced its CPU field but had unacceptable coarse-grid temperature oscillations on both backends. That field was excluded from the accepted GPU result and plots.

## Reproduce

Build: `xcrun swiftc -O -module-cache-path .cache/swift src/metal/thermal_lu.swift -o tools/metal_thermal_lu`.

Run `src/fem_reference_solver.py` with the same case parameters and `--thermal-backend metal`. Full commands are recorded in `docs/mac_gpu_execution.md`. Metal needs access to the host GPU; the restricted sandbox cannot enumerate it. No CUDA is used.

Official APIs: [MPS LU factorization](https://developer.apple.com/documentation/metalperformanceshaders/mpsmatrixdecompositionlu), [MPS LU solve](https://developer.apple.com/documentation/metalperformanceshaders/mpsmatrixsolvelu).

Artifacts: `mac_gpu_case_comparison.pdf`, `cpu_gpu_temperature_comparison.png`, `thermal_solve_timing.png`, `gpu_comparison.json`. Input matrices, GPU timing records and numerical fields remain in the raw run folders.
