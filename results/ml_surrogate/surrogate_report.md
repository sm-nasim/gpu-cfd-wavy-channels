# Supplementary design-surrogate evaluation

The GPU workflow is the main contribution. A small two-input Gaussian-process model was implemented and evaluated as an optional design tool. Its performance does not justify claiming it improves on simple interpolation.

Training data: five translated layouts at three power budgets, consistent 400x64 mesh. Straight and published Case I were excluded because they do not belong to the same translation family. Mesh refinements were not treated as independent physical samples. Scaling and kernel fitting used training points only in each predefined split.

| Target | Excluded design points | GP mean error | Linear interpolation mean error |
|---|---|---:|---:|
| theta_peak | unseen_placements | 0.577% | 0.549% |
| theta_peak | unseen_middle_power | 9.328% | 2.539% |
| theta_mean | unseen_placements | 0.643% | 0.567% |
| theta_mean | unseen_middle_power | 5.706% | 1.416% |

Predictions were then frozen for delta=1 and P_hat=3375000, before a new CFD case was run. The checksum verification confirms that these prediction files were not changed after observing the result.

| Target | Frozen prediction | New CFD | Difference |
|---|---:|---:|---:|
| theta_peak | 0.0147628 | 0.0148560 | 0.627% |
| theta_mean | 0.0080124 | 0.0079827 | 0.372% |

The model is useful only within the demonstrated scope. Excluding an entire power budget exposes weak generalization from the small dataset. Linear interpolation is the stronger baseline on those tests. No Bayesian-optimization simulation saving, calibrated physical uncertainty or globally optimal design is claimed. More CFD data or an independently assessed physical trend model would be needed before automated design selection.

GP posterior standard deviations are model estimates, not bounds on CFD mesh error. These data learn the 400x64 numerical response; only selected earlier middle-budget cases have 600x96 checks. The new confirmation uses the same mesh and does not replace a mesh convergence study.

Artifacts: `surrogate_status.json`, `heldout_predictions.csv`, `heldout_validation.png`, frozen prediction JSON files, `frozen_prediction_checksums.json`, and `independent_confirmation.json`.
