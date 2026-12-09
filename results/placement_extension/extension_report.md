# First fixed-power placement study

The project adopts developed parabolic inflow under the user-authorized assumption. The reference comparison remains qualified by this assumption. This extension changes the paper's isothermal walls to fixed total heating, and therefore has a different temperature metric.

All layouts are matched to P_hat=6,000,000, with maximum power mismatch 0.295%. Total heating is normalized by actual heated wall area and the temperature scale is theta_Q=k_fluid*(T-Tin)/Q_per_depth.

| Layout | Re | Peak theta_Q | Mean wall theta_Q | Last mesh change in peak |
|---|---:|---:|---:|---:|
| Straight | 200.000 | 0.006860 | 0.005127 | 0.007% |
| Published Case I | 125.999 | 0.014887 | 0.007173 | 0.091% |
| Upstream | 133.766 | 0.012462 | 0.007430 | 0.217% |
| Central | 131.127 | 0.013313 | 0.007284 | 0.210% |
| Downstream | 126.166 | 0.014237 | 0.006900 | 0.221% |

Among the three translated layouts, upstream has the lowest computed peak; its peak is 12.47% below downstream. The straight baseline has the lowest peak among all five layouts: True. No improvement over the straight channel is assumed or forced.

Upstream, central and downstream have equal wave count and a fixed 3L gap. Published Case I has a different gap; its comparison changes both position and spacing. Physical pumping power is proportional to Re^3*delta_p_star*flow_star at fixed fluid and length scale. All cases use inlet and outlet at the same x/L stations.

Each mesh separately rematches pumping power. Mesh changes are observed sensitivity, not a formal uncertainty bound or a GCI. Peak heated-wall temperature includes within-edge quadratic extrema, rather than only vertex values. These are steady 2D constant-property results at one power budget; no global optimum, experimental validation or transient stability claim is made.

Maximum relative mass imbalance: 2.887e-14; heat imbalance: 1.809e-10; total-heat normalization error: 2.044e-10. Raw small scalar undershoots are retained in the data and contour labels.

Files: `placement_extension_results.pdf`, `placement_performance.png`, `wall_profiles_and_mesh.png`, `placement_temperature_contours.png`, `placement_comparison.csv`, `run_manifest.json` and `extension_status.json`.

This is the first local CPU extension. GPU implementation and equivalence/timing tests remain pending. A sparse-solver speedup must be measured separately from whole-simulation speedup.
