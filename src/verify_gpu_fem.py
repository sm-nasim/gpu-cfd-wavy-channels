"""Verify GPU element assembly against scikit-fem on a saved converged state (same mesh, same forms)."""
import json, sys
from pathlib import Path
import numpy as np, cupy as cp
from scipy.sparse import bmat, csr_matrix
from skfem import Basis, FacetBasis, ElementTriP2G, asm
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'src'))
import fem_reference_solver as F
from gpu_fem import Topology, Batch


def compare(folder):
    s = json.loads((ROOT / folder / 'summary.json').read_text()); a = np.load(ROOT / folder / 'fields.npz')
    mesh = F.build_mesh(s['layout'], s['nx_requested'], s['ny'], s['alpha'], s['cluster'], s['graded_heating_transitions'])
    topo = Topology(mesh, s['inlet_profile']); uv, pb = topo.uv, topo.pb
    U = a['velocity_coefficients']; re = s['Re']
    # CPU reference (exactly the solver's assembly calls)
    lap = asm(F.viscosity, uv, symmetric=False); b = asm(F.continuity, uv, pb)
    vel = uv.interpolate(U); c = asm(F.convection, uv, velocity=vel); nm = asm(F.newton_part, uv, velocity=vel)
    Rcpu = bmat([[lap / re + c, b.T], [b, None]], format='csr'); Jcpu = bmat([[lap / re + c + nm, b.T], [b, None]], format='csr')
    tb = Basis(mesh, ElementTriP2G(), intorder=5); k = 1 / (re * 6.93)
    vt = uv.interpolate(U)
    A = asm(F.thermal, tb, velocity=vt, k=k, stabilize=True, directional=False, streamline_h=0 * vt[0], conservative=True)
    tf = FacetBasis(mesh, tb.elem, facets=mesh.boundaries['outlet'], intorder=5); uf = FacetBasis(mesh, uv.elem, facets=mesh.boundaries['outlet'], intorder=5)
    A = (A + asm(F.thermal_outlet, tf, velocity=uf.interpolate(U))).tocsr()
    # GPU
    bt = Batch(topo, mesh.p[None])
    rd, jd = bt.flow_values(cp.asarray(U)[None], cp.asarray([re]))
    td = bt.thermal_values(cp.asarray(U)[None], cp.asarray([re]))
    def tocsr(pat, d): m = pat.copy(); m.data = cp.asnumpy(d[0]); return m
    out = {}
    for name, cpu, pat, d in [('flow_operator', Rcpu, topo.Fpat, rd), ('newton_jacobian', Jcpu, topo.Fpat, jd), ('thermal', A, topo.Tpat, td)]:
        g = tocsr(pat, d); diff = (g - cpu).tocsr()
        out[name] = float(abs(diff).max() / abs(cpu).max())
    st = np.r_[U, a['pressure']]
    out['residual_cpu'] = float(np.linalg.norm((Rcpu @ st)[topo.free]))
    out['residual_gpu'] = float(np.linalg.norm((tocsr(topo.Fpat, rd) @ st)[topo.free]))
    return out


if __name__ == '__main__':
    for f in sys.argv[1:]:
        print(f, json.dumps(compare(f)))
