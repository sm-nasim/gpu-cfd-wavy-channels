# Printed uniform inlet at low Reynolds numbers

All 18 simulations passed nonlinear residual and mass and energy balance checks. The sweep covered layouts I–III at Re = 5, 25 and 50, amplitude 0.4 and Pr = 6.93. The 200 × 32 to 400 × 64 refinement shifted average Nusselt numbers by at most 0.304%.

Against the digitized centers of Figure 6(b), the signed fine-grid differences ran from −0.07% to +4.08%. All nine comparison intervals straddled the existing 2% acceptance boundary when the estimated ±0.04 Nu reading uncertainty was propagated. The low-Re figure therefore cannot decide the 2% test. The tabulated Re = 250 comparison remains the stronger evidence because its reference values were transcribed directly and the discrepancy persists under refinement.

This sweep uses the original project FEM and the uniform inlet. The separate independent finite-volume cross-check verifies developing thermal transport for a straight channel with the developed inlet at Re = 50. It does not change the uniform-inlet result.

[Comparison plot](uniform_low_re.pdf) · [Raw comparison CSV](comparison.csv) · [Machine-readable checks and run paths](comparison_status.json) · [Independent finite-volume check](../fem_thermal_fv_crosscheck.json) · [Exact Table 1 audit](../uniform_inlet_audit/uniform_inlet_validation_audit.pdf)

## Reproduction

Each layout and mesh was run using the same settings as the previous uniform-inlet audit. For example, layout I on the finer mesh uses the command below. Substitute II and III and use 200 × 32 for the coarse comparison. Choose a new output folder for new runs.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv-hpc/bin/python src/fem_reference_solver.py --layout I --nx 400 --ny 64 --re 50 --sweep --thermal-order 2 --inlet-profile uniform --graded-transitions --streamline-length area --out runs/paper_uniform_low_re/I_400x64
MPLCONFIGDIR="$PWD/.cache/matplotlib" .venv-hpc/bin/python src/report_uniform_low_re.py
```
