"""GPU-resident Taylor-Hood flow + SUPG thermal FEM with batched multi-design solves.

All element integrals, sparse-matrix values, residuals, Newton updates and linear solves run on
the GPU (CuPy + NVIDIA cuDSS). The CPU only builds the topology once (sparsity pattern, dof maps)
and the reference-element tables. Every design in a batch shares the topology; only node
coordinates differ (morphing mesh), so one cuDSS analysis serves the whole batch and every
Newton step.

Forms are identical to fem_reference_solver.py (Laplacian viscosity, conservative P2 thermal
with consistent SUPG, area-based element length h=|det J|^(1/2), natural outflow); matrices are
verified against scikit-fem to round-off in verify_gpu_fem.py.
"""
import numpy as np, cupy as cp
from scipy.sparse import coo_matrix, csr_matrix
from cupyx.scipy.sparse import csr_matrix as gcsr
from skfem import MeshTri, Basis, ElementTriP1, ElementTriP2, ElementVector
from skfem.quadrature import get_quadrature
from skfem.refdom import RefTri

PR = 6.93


def _pattern(rows, cols, n):
    """CSR pattern of all element entries plus map entry -> CSR data slot."""
    m = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)).tocsr()
    m.sum_duplicates(); m.sort_indices()
    # slot of every (row,col) entry
    key = rows.astype(np.int64) * n + cols
    ptr_rows = np.repeat(np.arange(n), np.diff(m.indptr))
    csr_key = ptr_rows.astype(np.int64) * n + m.indices
    slot = np.searchsorted(csr_key, key)
    assert np.all(csr_key[slot] == key)
    return m, slot


class Topology:
    """Fixed connectivity + reference tables for P2 velocity / P1 pressure / P2 temperature."""

    def __init__(self, mesh, inlet_profile='parabolic'):
        self.mesh = mesh
        uv = Basis(mesh, ElementVector(ElementTriP2()), intorder=5)
        pb = Basis(mesh, ElementTriP1(), intorder=5)
        tb = Basis(mesh, ElementTriP2(), intorder=5)
        self.uv, self.pb, self.tb = uv, pb, tb
        self.nu, self.npp, self.nt = uv.N, pb.N, tb.N
        self.n = self.nu + self.npp
        self.ne = mesh.nelements
        X, W = get_quadrature(RefTri, 5)
        self.W = cp.asarray(W)
        e2, e1 = ElementTriP2(), ElementTriP1()
        phi = np.array([e2.lbasis(X, k)[0] for k in range(6)])            # (6,q)
        dphi = np.array([e2.lbasis(X, k)[1] for k in range(6)])           # (6,2,q) reference
        psi = np.array([e1.lbasis(X, k)[0] for k in range(3)])            # (3,q)
        h = 1e-3; Xc = np.array([[1 / 3], [1 / 3]])                       # P2 reference Hessian (constant)
        hes = np.zeros((6, 2, 2))
        for d in range(2):
            Xp, Xm = Xc.copy(), Xc.copy(); Xp[d] += h; Xm[d] -= h
            for k in range(6):
                hes[k, :, d] = (e2.lbasis(Xp, k)[1][:, 0] - e2.lbasis(Xm, k)[1][:, 0]) / (2 * h)
        self.phi, self.dphi, self.psi, self.hes = map(cp.asarray, (phi, dphi, psi, hes))
        # local -> global dofs
        sd = tb.element_dofs                                               # scalar P2 (6,ne)
        vd = uv.element_dofs                                               # vector (12,ne): local i -> scalar i//2, comp i%2
        self.vdofs = vd; self.pdofs = pb.element_dofs + self.nu; self.sdofs = sd
        self.tri = mesh.t
        # flow block pattern: velocity-velocity (12x12), velocity-pressure, pressure-velocity
        r_uu = np.repeat(vd[:, None, :], 12, 1); c_uu = np.repeat(vd[None, :, :], 12, 0)
        r_pu = np.repeat(self.pdofs[:, None, :], 12, 1); c_pu = np.repeat(vd[None, :, :], 3, 0)
        rows = np.r_[r_uu.ravel(), r_pu.ravel(), c_pu.ravel()]
        cols = np.r_[c_uu.ravel(), c_pu.ravel(), r_pu.ravel()]
        self.Fpat, slot = _pattern(rows, cols, self.n)
        nuu, npu = r_uu.size, r_pu.size
        self.slot_uu = cp.asarray(slot[:nuu].reshape(12, 12, -1))
        self.slot_pu = cp.asarray(slot[nuu:nuu + npu].reshape(3, 12, -1))
        self.slot_up = cp.asarray(slot[nuu + npu:].reshape(3, 12, -1))
        r_tt = np.repeat(sd[:, None, :], 6, 1); c_tt = np.repeat(sd[None, :, :], 6, 0)
        self.Tpat, slot = _pattern(r_tt.ravel(), c_tt.ravel(), self.nt)
        self.slot_tt = cp.asarray(slot.reshape(6, 6, -1))
        # boundary conditions
        D = uv.get_dofs(['walls', 'inlet']).all()
        self.D = D; self.free = np.setdiff1d(np.arange(self.n), D)
        inlet_u = uv.get_dofs('inlet').all('u^1')
        self.bc_vals = np.zeros(self.n)
        self.bc_vals[inlet_u] = 1.0 if inlet_profile == 'uniform' else 1.5 * (1 - uv.doflocs[1, inlet_u] ** 2)
        self.Tin = tb.get_dofs('inlet').all(); self.Thot = tb.get_dofs('hot').all()
        # edges for boundary integrals: (vertex a, vertex b, P2 midpoint dof)
        f = mesh.facets
        def edges(name):
            fa = mesh.boundaries[name]
            return np.c_[f[0, fa], f[1, fa], tb.facet_dofs[0, fa]]
        self.hot_edges = edges('hot'); self.out_edges = edges('outlet')
        self.reduced_flow = self._reduction(self.Fpat, self.free)

    @staticmethod
    def _reduction(pat, free):
        """Map full-CSR data slots onto the CSR of the free-free submatrix."""
        m = pat.copy(); m.data = np.arange(1, m.nnz + 1, dtype=float)
        sub = m[free][:, free].tocsr(); sub.sort_indices()
        return dict(take=cp.asarray(sub.data.astype(np.int64) - 1), indptr=sub.indptr.astype(np.int32),
                    indices=sub.indices.astype(np.int32), n=len(free))


class Batch:
    """K designs sharing a Topology; geometry arrays live on the GPU, shape (K, ...)."""

    def __init__(self, topo, points):                      # points: (K, 2, nv) numpy or cupy
        self.t = topo
        P = cp.asarray(points); self.K = P.shape[0]
        tri = cp.asarray(topo.tri)
        p0, p1, p2 = P[:, :, tri[0]], P[:, :, tri[1]], P[:, :, tri[2]]   # (K,2,ne)
        J = cp.stack([p1 - p0, p2 - p0], axis=-1).transpose(0, 2, 1, 3)  # (K,ne,2(x),2(ref))
        det = J[..., 0, 0] * J[..., 1, 1] - J[..., 0, 1] * J[..., 1, 0]
        inv = cp.stack([cp.stack([J[..., 1, 1], -J[..., 0, 1]], -1), cp.stack([-J[..., 1, 0], J[..., 0, 0]], -1)], -2) / det[..., None, None]
        self.P = P; self.detabs = cp.abs(det)                             # (K,ne)
        self.dx = self.detabs[..., None] * topo.W                          # (K,ne,q)
        # global gradients: dN/dx_i = sum_r dN/dxi_r * inv[r,i]
        self.G = cp.einsum('srq,keri->ksieq', topo.dphi, inv, optimize=True)   # (K,6,2,ne,q)
        self.Hs = cp.einsum('srt,keri,ketj->ksije', topo.hes, inv, inv, optimize=True)  # (K,6,2,2,ne)
        self.h = cp.sqrt(self.detabs)                                      # skfem w.h for 2-D

    # ---------------- helpers
    def interp_u(self, U):                                                # U (K,nu) -> value (K,2,ne,q), grad (K,2,2,ne,q)
        t = self.t; c = U[:, t.vdofs]                                      # (K,12,ne)
        cs = c.reshape(self.K, 6, 2, -1)                                   # scalar k, comp
        val = cp.einsum('kscE,sq->kcEq', cs, t.phi, optimize=True)
        grd = cp.einsum('kscE,ksiEq->kciEq', cs, self.G, optimize=True)
        return val, grd

    def flow_values(self, U, re, jac=True):
        """CSR data (K,nnz) of Stokes+convection (residual operator) and of the Newton Jacobian."""
        t = self.t; K = self.K
        w, gw = self.interp_u(U)
        G, phi, dx = self.G, t.phi, self.dx
        lap = cp.einsum('ksiEq,ktiEq,kEq->kstE', G, G, dx, optimize=True)                 # (K,6,6,ne)
        conv = cp.einsum('kiEq,ktiEq,sq,kEq->kstE', w, G, phi, dx, optimize=True)         # (w.grad phi_t) phi_s
        Auu = cp.zeros((K, 6, 2, 6, 2, t.ne))
        for c in range(2):
            Auu[:, :, c, :, c] = lap / re[:, None, None, None] + conv
        Ares = Auu.copy()
        B = -cp.einsum('pq,ktiEq,kEq->kptiE', t.psi, G, dx, optimize=True)                # (K,3,6,2,ne)
        def pack(Avv):
            data = cp.zeros((K, t.Fpat.nnz))
            Avv = Avv.reshape(K, 12, 12, -1)
            Bf = B.reshape(K, 3, 12, -1)
            for k in range(K):
                cp.add.at(data[k], t.slot_uu.ravel(), Avv[k].ravel())
                cp.add.at(data[k], t.slot_pu.ravel(), Bf[k].ravel())
                cp.add.at(data[k], t.slot_up.ravel(), Bf[k].ravel())
            return data
        res = pack(Ares)
        if not jac:
            return res, None
        # Newton part: ((grad w) u_t) . v_s : row comp c, col comp d -> d w_c / d x_d phi_t phi_s
        Nm = cp.einsum('kcdEq,tq,sq,kEq->kscdtE', gw, phi, phi, dx, optimize=True)        # (K,6,2,2,6,ne) s,c,d,t
        Jac = Auu + Nm.transpose(0, 1, 2, 4, 3, 5)                                          # -> (K,6,2,6,2,ne) s,c,t,d
        return res, pack(Jac)

    def thermal_values(self, U, re):
        t = self.t; K = self.K; k = 1.0 / (re * PR)
        w, gw = self.interp_u(U)
        G, phi, dx = self.G, t.phi, self.dx
        kk = k[:, None, None]
        speed = cp.sqrt((w ** 2).sum(1) + 1e-24)                           # (K,ne,q)
        hE = self.h[..., None]
        pe = speed * hE / (2 * kk)
        xi = cp.where(pe < 1e-3, pe / 3, 1 / cp.tanh(cp.maximum(pe, 1e-3)) - 1 / cp.maximum(pe, 1e-3))
        tau = hE / (2 * speed) * xi
        adv = cp.einsum('kiEq,ksiEq->ksEq', w, G, optimize=True)            # u.grad N_s  (K,6,ne,q)
        divw = gw[:, 0, 0] + gw[:, 1, 1]                                   # (K,ne,q)
        lapN = self.Hs[:, :, 0, 0] + self.Hs[:, :, 1, 1]                   # (K,6,ne)
        # A_vt (row s = test v, col t = trial)
        A = cp.einsum('ksiEq,ktiEq,kEq->kstE', G, G, kk * dx, optimize=True)
        A -= cp.einsum('tq,ksEq,kEq->kstE', phi, adv, dx, optimize=True)                    # -t (u.grad v)
        trial = adv + phi[None, :, None, :] * divw[:, None] - kk[..., None] * lapN[..., None]   # (K,6,ne,q) for t
        A += cp.einsum('ksEq,ktEq,kEq->kstE', adv, trial, tau * dx, optimize=True)
        data = cp.zeros((K, t.Tpat.nnz))
        for b in range(K):
            cp.add.at(data[b], t.slot_tt.ravel(), A[b].ravel())
        # outlet advective term: int_out (u.n) t v ds, n=(1,0), P2 traces on straight edges
        self._edge_term(data, U)
        return data

    def _edge_term(self, data, U):
        t = self.t; e = t.out_edges
        s = np.array([0.5 - 0.5 * np.sqrt(3 / 5), 0.5, 0.5 + 0.5 * np.sqrt(3 / 5)]); wq = np.array([5, 8, 5]) / 18
        tr = np.array([(1 - s) * (1 - 2 * s), s * (2 * s - 1), 4 * s * (1 - s)])          # (3 local: a,b,mid; q)
        P = self.P; L = cp.abs(P[:, 1, e[:, 1]] - P[:, 1, e[:, 0]])                           # (K,ned)
        ux = U[:, 2 * e]                                                                     # x-velocity dofs of the 3 nodes
        # vector dof of scalar dof j, component 0, is 2*j in skfem's interleaved ordering
        uq = cp.einsum('kEa,aq->kEq', ux, cp.asarray(tr))
        M = cp.einsum('kEq,aq,bq,q,kE->kEab', uq, cp.asarray(tr), cp.asarray(tr), cp.asarray(wq), L)
        rows = np.repeat(e[:, :, None], 3, 2); cols = np.repeat(e[:, None, :], 3, 1)
        pat = self.t.Tpat; key = rows.astype(np.int64) * pat.shape[0] + cols
        pr = np.repeat(np.arange(pat.shape[0]), np.diff(pat.indptr)).astype(np.int64) * pat.shape[0] + pat.indices
        slot = cp.asarray(np.searchsorted(pr, key.ravel()))
        for b in range(self.K):
            cp.add.at(data[b], slot, M[b].ravel())

    def hot_load(self):
        """Fixed-heat load vector and heated arc length (straight P2 edge traces)."""
        e = self.t.hot_edges; P = self.P
        L = cp.sqrt((P[:, 0, e[:, 1]] - P[:, 0, e[:, 0]]) ** 2 + (P[:, 1, e[:, 1]] - P[:, 1, e[:, 0]]) ** 2)
        f = cp.zeros((self.K, self.t.nt))
        for b in range(self.K):
            cp.add.at(f[b], cp.asarray(e[:, 0]), L[b] / 6); cp.add.at(f[b], cp.asarray(e[:, 1]), L[b] / 6)
            cp.add.at(f[b], cp.asarray(e[:, 2]), 2 * L[b] / 3)
        return f, L.sum(1)

