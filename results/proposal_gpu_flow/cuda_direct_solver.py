"""Run one FP64 sparse direct solve with NVIDIA cuDSS."""
import numpy as np


def solve_cuda_direct(matrix, rhs):
    import cupy as cp
    from cupyx.scipy.sparse import csr_matrix
    from nvmath.sparse.advanced import DirectSolverSolutionPreferences, direct_solver

    matrix = matrix.tocsr()
    matrix.sum_duplicates()
    matrix.sort_indices()
    preferences = DirectSolverSolutionPreferences(ir_num_steps=5)
    solution = cp.asnumpy(direct_solver(csr_matrix(matrix), cp.asarray(rhs),
                                        solution_preferences=preferences))
    scale = np.linalg.norm(rhs)
    residual = np.linalg.norm(matrix @ solution - rhs)
    if not np.isfinite(residual) or residual > 1e-8 * max(scale, 1e-30):
        raise RuntimeError(f"cuDSS solve failed the linear residual check: {residual:g}")
    return solution
