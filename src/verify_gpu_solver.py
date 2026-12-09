"""End-to-end: GPU-resident solver (GPU assembly + cuDSS) vs the hybrid solver's saved results, same mesh."""
import json, sys, time
from pathlib import Path
import numpy as np, cupy as cp
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'src'))
import fem_reference_solver as F
from gpu_fem import Topology
from gpu_solver import BatchSolver
layout, alpha = sys.argv[1], float(sys.argv[2])
mesh = F.build_mesh(layout, 400, 64, alpha, 1.8, True)
t0 = time.perf_counter(); topo = Topology(mesh); t_topo = time.perf_counter() - t0
bs = BatchSolver(topo, mesh.p[None], heating='isothermal')
rows = []; S = None; t1 = time.perf_counter()
for re in [5, 25, 50, 100, 150, 200, 250, 400]:
    S = bs.solve_flow(np.array([re]), S=S) if S is not None else bs.solve_flow(np.array([re]))
    th, A = bs.solve_thermal(S, np.array([float(re)])); o = bs.outputs(S, th, A, np.array([float(re)]))
    ref = json.loads((ROOT / f'runs/full_validation_gpu/{layout}_a{alpha}_400x64/re_{re}/summary.json').read_text())
    rows.append(dict(Re=re, Nu_gpu=float(o['Nu'][0]), Nu_hybrid=ref['Nu_projected_reaction'], rel=float(o['Nu'][0] / ref['Nu_projected_reaction'] - 1)))
cp.cuda.Stream.null.synchronize(); total = time.perf_counter() - t1
print(json.dumps(dict(layout=layout, alpha=alpha, setup_seconds=t_topo, sweep_seconds=total, timing=bs.timing,
                      flow_solver=bs.flow_lin.stats, rows=rows), indent=1))
