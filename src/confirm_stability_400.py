"""Confirm onset of the symmetry-breaking mode on 400x64 (layouts I-III, alpha 0.5/0.6, 25L outlet)."""
import json, sys
from pathlib import Path
import numpy as np, cupy as cp
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'src'))
from prepare_su2_case import WAVES
from gpu_fem import Topology
from gpu_solver import BatchSolver, morph_mesh, design_points
from gpu_stability import mass_values, leading_modes
mesh = morph_mesh(400, 64); topo = Topology(mesh); rf = topo.reduced_flow; rows = []
for layout in ('I', 'II', 'III'):
    for alpha, res in ((0.5, (75, 100, 125)), (0.6, (40, 50, 60, 75))):
        bs = BatchSolver(topo, design_points(mesh, [(s, e - s, alpha) for s, e in WAVES[layout]])[None]); S = None; M = mass_values(bs.b)
        for re in res:
            S = bs.solve_flow(np.array([float(re)]), S=S) if S is not None else bs.solve_flow(np.array([float(re)]))
            _, jd = bs.b.flow_values(S[:, :topo.nu], cp.full(1, float(re)))
            ev = leading_modes(jd[0][rf['take']], M[0][rf['take']], rf['indptr'], rf['indices'], [0.05, 0.05 + 0.5j], nev=4)
            lead = ev[np.argmax(ev.real)]; rows.append(dict(layout=layout, alpha=alpha, Re=re, growth=float(lead.real), omega=float(abs(lead.imag))))
            print(json.dumps(rows[-1]), flush=True)
        bs.close()
(ROOT / 'results/domain_study/stability_confirm_400x64.json').write_text(json.dumps(rows, indent=1) + '\n')
