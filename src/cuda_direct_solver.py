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


class CudaReuseSolver:
    """cuDSS solver that keeps the symbolic analysis (reordering + symbolic factorization)
    for every sparsity pattern it has seen and only redoes the numeric factorization.

    In a Newton/Re-continuation sweep every Jacobian has the same pattern, so `plan()`
    runs once per pattern instead of once per linear solve. Accuracy safeguards are
    identical to `solve_cuda_direct` (5 refinement steps, 1e-8 relative residual).
    """
    def __init__(self):
        self.cache = {}
        self.stats = {'plans': 0, 'reuses': 0, 'solves': 0}

    def _key(self, m):
        import hashlib
        h = hashlib.blake2b(digest_size=16)
        h.update(np.int64(m.shape).tobytes()); h.update(m.indptr.tobytes()); h.update(m.indices.tobytes())
        return h.hexdigest()

    def __call__(self, matrix, rhs):
        import cupy as cp
        from cupyx.scipy.sparse import csr_matrix
        from nvmath.sparse.advanced import DirectSolver, DirectSolverSolutionPreferences
        matrix = matrix.tocsr(); matrix.sum_duplicates(); matrix.sort_indices()
        matrix.indptr = matrix.indptr.astype(np.int32); matrix.indices = matrix.indices.astype(np.int32)
        key = self._key(matrix)
        if key in self.cache:
            solver, a, b = self.cache[key]
            a.data[...] = cp.asarray(matrix.data)   # same device buffers: plan stays valid
            b[...] = cp.asarray(rhs)
            self.stats['reuses'] += 1
        else:
            from nvmath.sparse.advanced.direct_solver import update_config_with_preferences
            a = csr_matrix(matrix); b = cp.asarray(rhs).copy()
            solver = DirectSolver(a, b)
            update_config_with_preferences(solver.solution_config, DirectSolverSolutionPreferences(ir_num_steps=5))
            solver.plan()
            self.cache[key] = (solver, a, b)
            self.stats['plans'] += 1
        solver.factorize()
        solution = cp.asnumpy(solver.solve())
        self.stats['solves'] += 1
        scale = np.linalg.norm(rhs)
        residual = np.linalg.norm(matrix @ solution - rhs)
        if not np.isfinite(residual) or residual > 1e-8 * max(scale, 1e-30):
            raise RuntimeError(f"cuDSS (reused analysis) failed the linear residual check: {residual:g}")
        return solution
