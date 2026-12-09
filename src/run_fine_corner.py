"""GPU-resident refinement study for the non-converged corner (alpha 0.6, Re = 400): 800x128 and 1000x160."""
import json, sys, time
from pathlib import Path
import numpy as np, cupy as cp
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'src'))
import fem_reference_solver as F
from gpu_fem import Topology
from gpu_solver import BatchSolver
OUT = ROOT / 'results/fine_corner'; OUT.mkdir(parents=True, exist_ok=True); rows = []
for nx, ny in [(800, 128), (1000, 160)]:
    for layout, alpha in [('straight', 0.4), ('I', 0.6), ('II', 0.6), ('III', 0.6)]:
        t = time.perf_counter()
        try:
            m = F.build_mesh(layout, nx, ny, alpha, 1.8, True); bs = BatchSolver(Topology(m), m.p[None]); S = None; res = {}
            for re in [5, 25, 50, 100, 150, 200, 250, 300, 350, 400]:
                S = bs.solve_flow(np.array([float(re)]), S=S) if S is not None else bs.solve_flow(np.array([float(re)]))
                if re in (250, 400):
                    th, A = bs.solve_thermal(S, np.array([float(re)])); o = bs.outputs(S, th, A, np.array([float(re)]))
                    res[re] = dict(Nu=float(o['Nu'][0]), N=float(o['N_thermal'][0]))
            rows.append(dict(mesh=f'{nx}x{ny}', layout=layout, alpha=alpha, triangles=int(m.nelements), results=res, seconds=time.perf_counter() - t))
        except Exception as e:
            rows.append(dict(mesh=f'{nx}x{ny}', layout=layout, alpha=alpha, error=str(e)[:300]))
        print(json.dumps(rows[-1]), flush=True); cp.get_default_memory_pool().free_all_blocks()
        (OUT / 'fine_corner.json').write_text(json.dumps(rows, indent=1) + '\n')
