"""Batched GPU Newton/thermal solver on a shared topology (assembly + solves on the GPU).

K channel designs (different wall shapes, Reynolds numbers) are advanced together: one batched
GPU assembly per Newton step and one batched cuDSS factorization (explicit batch, single shared
symbolic analysis, values updated in place).
"""
import time
import numpy as np, cupy as cp
from cupyx.scipy.sparse import csr_matrix as gcsr
from nvmath.sparse.advanced import DirectSolver, DirectSolverSolutionPreferences
from nvmath.sparse.advanced.direct_solver import update_config_with_preferences
from skfem import MeshTri
from gpu_fem import Topology, Batch, PR


class BatchedDirect:
    """cuDSS explicit batch: K matrices with one sparsity pattern; plan once, refactor in place."""

    def __init__(self, indptr, indices, n, K):
        self.n, self.K = n, K
        self.mats = [gcsr((cp.ones(len(indices)), cp.asarray(indices), cp.asarray(indptr)), shape=(n, n)) for _ in range(K)]
        self.rhs = [cp.zeros(n) for _ in range(K)]
        self.solver = None; self.stats = dict(plans=0, factorizations=0, solves=0, seconds=0.0)

    def solve(self, data, rhs):
        t = time.perf_counter()
        for k in range(self.K):
            self.mats[k].data[...] = data[k]; self.rhs[k][...] = rhs[k]
        if self.solver is None:
            self.solver = DirectSolver(self.mats, self.rhs)
            update_config_with_preferences(self.solver.solution_config, DirectSolverSolutionPreferences(ir_num_steps=5))
            self.solver.plan(); self.stats['plans'] += 1
        self.solver.factorize(); self.stats['factorizations'] += 1
        x = self.solver.solve(); self.stats['solves'] += 1
        x = cp.stack([xi.ravel() for xi in x])
        for k in range(self.K):                                       # same acceptance test as the CPU path
            r = self.mats[k] @ x[k] - self.rhs[k]
            if not float(cp.linalg.norm(r)) <= 1e-8 * max(float(cp.linalg.norm(self.rhs[k])), 1e-30):
                raise RuntimeError(f'cuDSS batch member {k} failed the residual check')
        cp.cuda.Stream.null.synchronize(); self.stats['seconds'] += time.perf_counter() - t
        return x


def channel_height(x, blocks):
    """blocks: list of (start a, length l, amplitude alpha). h = 1 + alpha sin(pi (x-a)) on [a, a+l]."""
    h = np.ones_like(x)
    for a, l, al in blocks:
        use = (x >= a) & (x <= a + l)
        h[use] = 1 + al * np.sin(np.pi * (x[use] - a))
    return h


def morph_mesh(nx, ny, cluster=1.8, length=25.0):
    """Straight reference mesh with heating transitions at vertices and graded refinement there.
    Wave blocks are imposed later by moving nodes vertically, so topology is design independent."""
    base = np.linspace(0, length, int(round(nx * length / 25)) + 1); extra = []
    for c in (1, 20):
        for d in .5 ** np.arange(1, 9): extra += [c - d, c + d]
    x = np.unique(np.round(np.r_[base, 0, 1, 20, length, extra], 12))
    eta = np.tanh(cluster * np.linspace(-1, 1, ny + 1)) / np.tanh(cluster)
    m = MeshTri.init_tensor(x, eta)
    bnd = {'inlet': m.facets_satisfying(lambda X: np.isclose(X[0], 0)), 'outlet': m.facets_satisfying(lambda X: np.isclose(X[0], length)),
           'upper': m.facets_satisfying(lambda X: np.isclose(X[1], 1)), 'lower': m.facets_satisfying(lambda X: np.isclose(X[1], -1))}
    walls = np.r_[bnd['upper'], bnd['lower']]
    mid = m.p[0, m.facets[:, walls]].mean(0)
    bnd['hot'] = walls[(mid >= 1 - 1e-10) & (mid <= 20 + 1e-10)]; bnd['walls'] = walls
    return m.with_boundaries(bnd)


def design_points(mesh, blocks):
    p = mesh.p.copy(); p[1] = p[1] * channel_height(p[0], blocks); return p


class BatchSolver:
    def __init__(self, topo, points, heating='isothermal'):
        self.t = topo; self.b = Batch(topo, points); self.K = self.b.K; self.heating = heating
        rf = topo.reduced_flow
        self.flow_lin = BatchedDirect(rf['indptr'], rf['indices'], rf['n'], self.K)
        free_t = np.setdiff1d(np.arange(topo.nt), topo.Tin if heating == 'fixed-total-heat' else np.r_[topo.Tin, topo.Thot])
        self.tfree = free_t; self.tred = Topology._reduction(topo.Tpat, free_t)
        self.therm_lin = BatchedDirect(self.tred['indptr'], self.tred['indices'], self.tred['n'], self.K)
        self.free = cp.asarray(topo.free); self.Fpat = topo.Fpat; self.Tpat = topo.Tpat
        self.timing = dict(assembly=0.0, newton=0.0, thermal=0.0)

    def _full(self, pat, data):
        return gcsr((data, cp.asarray(pat.indices), cp.asarray(pat.indptr)), shape=pat.shape)

    def residual(self, S, re):
        t0 = time.perf_counter(); rd, _ = self.b.flow_values(S[:, :self.t.nu], re, jac=False); self.timing['assembly'] += time.perf_counter() - t0
        return cp.stack([(self._full(self.Fpat, rd[k]) @ S[k])[self.free] for k in range(self.K)])

    def newton(self, S, re, tol=1e-9, maxit=30):
        t0 = time.perf_counter(); hist = []
        for it in range(maxit):
            ta = time.perf_counter(); rd, jd = self.b.flow_values(S[:, :self.t.nu], re); self.timing['assembly'] += time.perf_counter() - ta
            R = cp.stack([(self._full(self.Fpat, rd[k]) @ S[k])[self.free] for k in range(self.K)])
            nr = cp.linalg.norm(R, axis=1); hist.append(cp.asnumpy(nr))
            if float(nr.max()) < tol: break
            d = self.flow_lin.solve(jd[:, self.t.reduced_flow['take']], -R)
            step = cp.ones(self.K); done = nr < tol
            for _ in range(10):                                          # per-design backtracking line search
                trial = S.copy(); trial[:, self.free] += (step * ~done)[:, None] * d
                nn = cp.linalg.norm(self.residual(trial, re), axis=1)
                bad = (nn >= nr) & ~done
                if not bool(bad.any()): break
                step = cp.where(bad, step / 2, step)
            S = trial
        else:
            raise RuntimeError(f'batched Newton did not converge: {hist[-1]}')
        self.timing['newton'] += time.perf_counter() - t0
        return S, hist

    def solve_flow(self, re_target, levels=(5, 25, 50, 100, 150, 200, 250, 400), S=None):
        re_target = np.asarray(re_target, float)
        if S is None:
            S = cp.tile(cp.asarray(self.t.bc_vals), (self.K, 1))
            S = self._stokes(S, cp.asarray(np.minimum(levels[0], re_target)))
            lv = [l for l in levels if l < re_target.max()] + [None]
        else:
            lv = [None]
        for l in lv:
            re = cp.asarray(re_target if l is None else np.minimum(l, re_target))
            S, h = self.newton(S, re)
        return S

    def _stokes(self, S, re):
        rd, _ = self.b.flow_values(cp.zeros((self.K, self.t.nu)), re, jac=False)
        R = cp.stack([(self._full(self.Fpat, rd[k]) @ S[k])[self.free] for k in range(self.K)])
        d = self.flow_lin.solve(rd[:, self.t.reduced_flow['take']], -R)
        S = S.copy(); S[:, self.free] += d; return S

    def solve_thermal(self, S, re):
        t0 = time.perf_counter(); re = cp.asarray(re, dtype=float)
        A = self.b.thermal_values(S[:, :self.t.nu], re)
        theta = cp.zeros((self.K, self.t.nt)); k = 1 / (re * PR)
        if self.heating == 'fixed-total-heat':
            f, L = self.b.hot_load(); rhs_full = (k / L)[:, None] * f
        else:
            theta[:, self.t.Thot] = 1.0; rhs_full = cp.zeros_like(theta)
        rhs = cp.stack([(rhs_full[i] - self._full(self.Tpat, A[i]) @ theta[i])[cp.asarray(self.tfree)] for i in range(self.K)])
        x = self.therm_lin.solve(A[:, self.tred['take']], rhs)
        theta[:, cp.asarray(self.tfree)] = x
        self.timing['thermal'] += time.perf_counter() - t0
        return theta, A

    def close(self):
        """Release cuDSS factorizations and cached GPU memory."""
        for lin in (self.flow_lin, self.therm_lin):
            if lin.solver is not None:
                lin.solver.free(); lin.solver = None
        cp.get_default_memory_pool().free_all_blocks()

    # ---------------- outputs
    def outputs(self, S, theta, A, re):
        t = self.t; re = cp.asarray(re, dtype=float); k = 1 / (re * PR); out = {}
        e = t.hot_edges; P = self.b.P
        L = cp.sqrt((P[:, 0, e[:, 1]] - P[:, 0, e[:, 0]]) ** 2 + (P[:, 1, e[:, 1]] - P[:, 1, e[:, 0]]) ** 2)
        wall = (L / 6 * (theta[:, e[:, 0]] + theta[:, e[:, 1]]) + 2 * L / 3 * theta[:, e[:, 2]]).sum(1) / L.sum(1)
        out['wall_mean'] = wall; out['wall_peak'] = theta[:, t.Thot].max(1)
        if self.heating != 'fixed-total-heat':
            heat = cp.stack([(self._full(self.Tpat, A[i]) @ theta[i])[cp.asarray(t.Thot)].sum() for i in range(self.K)])
            out['Nu'] = heat / k / 38
        # pressure drop: mean pressure over inlet/outlet (P1 vertex values, trapezoid in y)
        p = S[:, t.nu:]; xy = t.mesh.p
        dp = []
        for xx in (0, xy[0].max()):
            idx = np.flatnonzero(np.isclose(xy[0], xx)); idx = idx[np.argsort(xy[1, idx])]
            yy = P[:, 1, idx]; pv = p[:, idx]
            dp.append(((pv[:, 1:] + pv[:, :-1]) / 2 * (yy[:, 1:] - yy[:, :-1])).sum(1) / 2)
        out['dp'] = dp[0] - dp[1]
        # thermal entropy number N = (1/A) int |grad theta|^2
        c = theta[:, t.sdofs]
        g = cp.einsum('ksE,ksiEq->kiEq', c, self.b.G)
        o = np.isclose(xy[0], xy[0].max()); ux = S[:, 2 * np.flatnonzero(o)]
        out['outlet_backflow_fraction'] = (ux < 0).mean(1); out['theta_min'] = theta.min(1); out['theta_max'] = theta.max(1)
        out['N_thermal'] = (g ** 2).sum(1).__mul__(self.b.dx).sum((1, 2)) / self.b.dx.sum((1, 2))
        return {kk: cp.asnumpy(v) for kk, v in out.items()}
