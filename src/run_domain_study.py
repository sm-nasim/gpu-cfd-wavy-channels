"""Outlet-length study + stability diagnostics (GPU-resident solver, one design at a time).

Part A: alpha = 0.6 layouts I-III and the straight channel, isothermal, Re up to 400, with outlet at
x = 25 (paper), 35 and 45 (heated section 1-20 unchanged). Records Nu, ER, outlet backflow, theta bounds.
Part B: leading eigenmode for layout II at alpha 0.5/0.6, Re 50-150, outlet 25 vs 45: growth rate,
frequency, fraction of mode energy downstream of the last wave (x > 20) and its top-bottom symmetry.
"""
import json, sys, time
from pathlib import Path
import numpy as np, cupy as cp
from scipy.spatial import cKDTree
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'src'))
from prepare_su2_case import WAVES
from gpu_fem import Topology
from gpu_solver import BatchSolver, morph_mesh, design_points
from gpu_stability import mass_values, leading_modes
OUT = ROOT / 'results/domain_study'; OUT.mkdir(parents=True, exist_ok=True)
NX, NY = 400, 64
part = sys.argv[1] if len(sys.argv) > 1 else 'AB'


def solve_case(topo, mesh, layout, alpha, res):
    pts = design_points(mesh, [(s, e - s, alpha) for s, e in WAVES[layout]])[None]
    bs = BatchSolver(topo, pts); S = None; out = {}
    try:
        for re in res:
            S = bs.solve_flow(np.array([float(re)]), S=S) if S is not None else bs.solve_flow(np.array([float(re)]))
            th, A = bs.solve_thermal(S, np.array([float(re)])); o = bs.outputs(S, th, A, np.array([float(re)]))
            out[re] = {k: float(v[0]) for k, v in o.items()}
    finally:
        bs.close(); cp.get_default_memory_pool().free_all_blocks()
    return out, None, None


def solve_case_adaptive(topo, mesh, layout, alpha, re_max=400.0, step=25.0, min_step=3.125):
    """Re continuation that halves the step on Newton failure and keeps every converged point."""
    pts = design_points(mesh, [(s, e - s, alpha) for s, e in WAVES[layout]])[None]
    bs = BatchSolver(topo, pts); out = {}; err = None
    try:
        S = bs.solve_flow(np.array([5.0])); re = 5.0
        while re < re_max - 1e-9:
            nxt = min(re_max, re + step, (np.floor(re / 25 + 1e-9) + 1) * 25)
            try:
                S = bs.solve_flow(np.array([nxt]), S=S.copy()); re = nxt
                if abs(re / 25 - round(re / 25)) < 1e-9 or re == re_max:
                    th, A = bs.solve_thermal(S, np.array([re])); o = bs.outputs(S, th, A, np.array([re]))
                    out[int(round(re))] = {k: float(v[0]) for k, v in o.items()}
                step = min(25.0, step * 2)
            except Exception as e:
                step /= 2; err = str(e)[:200]
                if step < min_step: break
    finally:
        bs.close(); cp.get_default_memory_pool().free_all_blocks()
    return out, (None if 400 in out else err)


if part == 'A1':   # one (length, layout) case per process -> GPU memory fully released between cases
    length, layout = float(sys.argv[2]), sys.argv[3]
    mesh = morph_mesh(NX, NY, length=length); topo = Topology(mesh); t = time.perf_counter()
    res, err = solve_case_adaptive(topo, mesh, layout, 0.6)
    row = dict(length=length, layout=layout, alpha=0.6, results=res, seconds=time.perf_counter() - t, reached_Re=max(res) if res else None)
    if err: row['error'] = err
    (OUT / f'case_{int(length)}_{layout}.json').write_text(json.dumps(row, indent=1) + '\n')
    print(json.dumps({k: v for k, v in row.items() if k != 'results'}), flush=True); sys.exit(0)

if 'A' in part:
    rows = []
    lengths = [float(v) for v in sys.argv[2].split(',')] if len(sys.argv) > 2 else (25.0, 35.0, 45.0)
    for length in lengths:
        mesh = morph_mesh(NX, NY, length=length); topo = Topology(mesh)
        for layout in ('straight', 'I', 'II', 'III'):
            t = time.perf_counter()
            try:
                res, _, _ = solve_case(topo, mesh, layout, 0.6, [5] + list(range(25, 401, 25)))
                rows.append(dict(length=length, layout=layout, alpha=0.6, results=res, seconds=time.perf_counter() - t))
                print(json.dumps({'length': length, 'layout': layout, 'Re400': res[400]}), flush=True)
            except Exception as e:
                rows.append(dict(length=length, layout=layout, alpha=0.6, error=str(e)[:200])); print(json.dumps(rows[-1]), flush=True)
            cp.get_default_memory_pool().free_all_blocks()
        (OUT / f"outlet_length_{'_'.join(str(int(l)) for l in lengths)}.json").write_text(json.dumps(rows, indent=1) + '\n')

if 'B' in part:
    rows = []
    for length in (25.0, 45.0):
        mesh = morph_mesh(200, 32, length=length); topo = Topology(mesh)
        uvx = topo.uv.doflocs[:, 0::2]; tree = cKDTree(uvx.T); _, mirror = tree.query(np.c_[uvx[0], -uvx[1]])
        for alpha in (0.5, 0.6):
            pts = design_points(mesh, [(s, e - s, alpha) for s, e in WAVES['II']])[None]
            bs = BatchSolver(topo, pts); S = None; M = mass_values(bs.b); take = topo.reduced_flow['take']; rf = topo.reduced_flow
            for re in (25, 50, 75, 100, 125, 150):
                S = bs.solve_flow(np.array([float(re)]), S=S) if S is not None else bs.solve_flow(np.array([float(re)]))
                _, jd = bs.b.flow_values(S[:, :topo.nu], cp.full(1, float(re)))
                lam, vec = leading_modes(jd[0][take], M[0][take], rf['indptr'], rf['indices'], [0.05, 0.05 + 0.5j, 0.05 + 1.0j], nev=4, vectors=True)
                q = np.zeros(topo.n, complex); q[topo.free] = vec; ux = q[:topo.nu][0::2]; uy = q[:topo.nu][1::2]
                e = np.abs(ux) ** 2 + np.abs(uy) ** 2
                down = float(e[uvx[0] > 20].sum() / e.sum())
                sym = float(np.abs(ux + ux[mirror]).sum() / (np.abs(ux - ux[mirror]).sum() + np.abs(ux + ux[mirror]).sum()))
                rows.append(dict(length=length, layout='II', alpha=alpha, Re=re, growth=float(lam.real), omega=float(abs(lam.imag)),
                                 energy_fraction_downstream_x20=down, symmetric_fraction=sym))
                print(json.dumps(rows[-1]), flush=True)
            (OUT / 'stability_diagnostics.json').write_text(json.dumps(rows, indent=1) + '\n')
