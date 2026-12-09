"""GPU global stability map: layouts I-III x alpha 0.3-0.6 (12 designs on one morphing mesh, batched base flows),
Re = 100..maxRe. Leading eigenvalues of -J q = lambda M q near several shifts (cuDSS complex factorizations)."""
import json, sys, time
from pathlib import Path
import numpy as np, cupy as cp
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'src'))
from prepare_su2_case import WAVES
from gpu_fem import Topology
from gpu_solver import BatchSolver, morph_mesh, design_points
from gpu_stability import mass_values, leading_modes
nx, ny = map(int, (sys.argv[1] if len(sys.argv) > 1 else '200x32').split('x'))
RES = [float(r) for r in (sys.argv[2] if len(sys.argv) > 2 else '100,200,300,400,500,600').split(',')]
SHIFTS = [0.05, 0.05 + 0.5j, 0.05 + 1.0j, 0.05 + 1.5j, 0.05 + 2.0j, 0.05 + 3.0j]
mesh = morph_mesh(nx, ny); topo = Topology(mesh)
cases = [(L, a) for a in (0.3, 0.4, 0.5, 0.6) for L in ('I', 'II', 'III')] + [('straight', 0.0)]
pts = np.stack([design_points(mesh, [(s, e - s, a) for s, e in WAVES[L]]) for L, a in cases])
bs = BatchSolver(topo, pts); M = mass_values(bs.b); take = topo.reduced_flow['take']
rf = topo.reduced_flow; out = []; S = None; t0 = time.perf_counter()
OUT = ROOT / 'results/gpu_stability'; OUT.mkdir(parents=True, exist_ok=True)
for re in RES:
    S = bs.solve_flow(np.full(len(cases), re), S=S) if S is not None else bs.solve_flow(np.full(len(cases), re))
    _, jd = bs.b.flow_values(S[:, :topo.nu], cp.full(len(cases), re))
    for k, (L, a) in enumerate(cases):
        t = time.perf_counter()
        ev = leading_modes(jd[k][take], M[k][take], rf['indptr'], rf['indices'], SHIFTS, nev=4)
        lead = ev[np.argmax(ev.real)]
        out.append(dict(layout=L, alpha=a, Re=re, growth=float(lead.real), omega=float(abs(lead.imag)),
                        top=[[float(v.real), float(v.imag)] for v in ev[:6]], seconds=time.perf_counter() - t))
        print(json.dumps(out[-1]), flush=True)
    (OUT / f'stability_{nx}x{ny}.json').write_text(json.dumps(dict(shifts=[str(s) for s in SHIFTS], rows=out, total_seconds=time.perf_counter() - t0), indent=1) + '\n')
