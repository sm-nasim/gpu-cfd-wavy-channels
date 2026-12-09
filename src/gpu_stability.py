"""Linear (global) stability of steady channel flows, with GPU factorizations.

Perturbations q (free velocity+pressure dofs) obey  M dq/dt = -J q, with J the converged Newton
Jacobian and M the velocity mass matrix (zero pressure block). Eigenvalues -J q = lambda M q are
found by shift-invert Arnoldi: (-J - s M)^-1 M has eigenvalues 1/(lambda - s). The shifted matrix
is factorized once per shift with cuDSS (complex128 on the GPU); ARPACK on the host drives the
Arnoldi iteration, each step being one GPU triangular solve. Re(lambda) > 0 => unstable.
"""
import numpy as np, cupy as cp
from scipy.sparse.linalg import LinearOperator, eigs
from cupyx.scipy.sparse import csr_matrix as gcsr
from nvmath.sparse.advanced import DirectSolver, DirectSolverSolutionPreferences
from nvmath.sparse.advanced.direct_solver import update_config_with_preferences


def mass_values(batch):
    """Velocity mass matrix data in the flow CSR pattern, (K, nnz)."""
    t = batch.t; K = batch.K
    m = cp.einsum('sq,tq,kEq->kstE', t.phi, t.phi, batch.dx, optimize=True)
    Avv = cp.zeros((K, 6, 2, 6, 2, t.ne))
    for c in range(2): Avv[:, :, c, :, c] = m
    data = cp.zeros((K, t.Fpat.nnz))
    for k in range(K): cp.add.at(data[k], t.slot_uu.ravel(), Avv[k].reshape(12, 12, -1).ravel())
    return data


def leading_modes(jac_free, mass_free, indptr, indices, shifts, nev=6, tol=1e-8, vectors=False):
    """jac_free, mass_free: cupy data arrays on the reduced pattern. Returns eigenvalues near shifts."""
    n = len(indptr) - 1; ip = cp.asarray(indptr); ix = cp.asarray(indices)
    Mg = gcsr((mass_free.astype(cp.complex128), ix, ip), shape=(n, n))
    vals = []; vecs = []
    for s in shifts:
        A = gcsr(((-jac_free).astype(cp.complex128) - s * mass_free.astype(cp.complex128), ix, ip), shape=(n, n))
        b = cp.zeros(n, dtype=cp.complex128)
        solver = DirectSolver(A, b)
        update_config_with_preferences(solver.solution_config, DirectSolverSolutionPreferences(ir_num_steps=3))
        solver.plan(); solver.factorize()
        def mv(x):
            b[...] = Mg @ cp.asarray(x, dtype=cp.complex128)
            return cp.asnumpy(solver.solve().ravel())
        op = LinearOperator((n, n), matvec=mv, dtype=np.complex128)
        if vectors:
            mu, V = eigs(op, k=nev, which='LM', tol=tol, return_eigenvectors=True, ncv=max(2 * nev + 1, 20), maxiter=2000)
            vecs.extend(list(V.T))
        else:
            mu = eigs(op, k=nev, which='LM', tol=tol, return_eigenvectors=False, ncv=max(2 * nev + 1, 20), maxiter=2000)
        vals.extend(list(s + 1 / mu)); solver.free()
    vals = np.array(vals)
    if vectors:
        k = int(np.argmax(np.where(np.isfinite(vals), vals.real, -np.inf)))
        return vals[k], vecs[k]
    vals = vals[np.isfinite(vals)]
    # unique (shifts can return the same eigenvalue)
    out = []
    for v in sorted(vals, key=lambda z: -z.real):
        if all(abs(v - w) > 1e-6 * max(1, abs(v)) for w in out): out.append(v)
    return np.array(out)
