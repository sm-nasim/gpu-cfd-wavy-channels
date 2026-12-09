# Reusing an adjoint for mean wall-temperature error

For each exported system, the pilot reconstructs the arclength-weighted mean heated-wall temperature from the saved P2 field. The reconstructed exact-solve mean agrees with the solver summary on every system. For objective weights g and residual r = b − Ax, the current adjoint solves Aᵀz = g. The product zᵀr then gives the algebraic error in the mean objective. The pilot verified this identity against independent direct primal solutions.

The pilot tests the previous case's adjoint in place of the current one for a previous-solution warm start and after one previous-factor ILU correction. It uses FP64 CPU calculations and covers 24 trial states in both traversal orders. The reused adjoint's relative error was below 3% for the tested Re jumps of five. For the forward 165 → 250 jump after one ILU correction, it gave the wrong sign and a 118% relative estimation error. The current-system adjoint recovered the correct sign and magnitude.

A potential next experiment is to refresh or correct the adjoint when its current-system defect ‖g − Aᵀz‖ grows, and compare its cost and unsafe acceptance rate against ordinary residual stopping. The pilot supplies evidence against unconditional adjoint reuse. It does not establish a reliable stopping controller, a ranking guarantee or a runtime benefit. Goal-oriented algebraic error estimation has prior art.

[Raw trial results](adjoint_error.csv) · [Project novelty assessment](../../docs/ranking_precision_novelty_audit.md)
