"""Batch scaling: K different wave layouts solved together (one batched cuDSS factorization per Newton step)
vs the same K designs solved one at a time on the GPU. Morphing 400x64 mesh, isothermal, Re 5..200 continuation."""
import json, sys, time
from pathlib import Path
import numpy as np, cupy as cp
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'src'))
from gpu_fem import Topology
from gpu_solver import BatchSolver, morph_mesh, design_points
mesh = morph_mesh(int(sys.argv[1]) if len(sys.argv) > 1 else 400, int(sys.argv[2]) if len(sys.argv) > 2 else 64); topo = Topology(mesh)
rng = np.random.default_rng(0)
def designs(K):  # two 4L blocks, random admissible positions and amplitudes
    out = []
    for _ in range(K):
        a1 = rng.uniform(1, 6); a2 = rng.uniform(a1 + 5, 16); out.append([(a1, 4, rng.uniform(.3, .5)), (a2, 4, rng.uniform(.3, .5))])
    return out
def solve(ds):
    pts = np.stack([design_points(mesh, d) for d in ds]); t = time.perf_counter()
    bs = BatchSolver(topo, pts); S = bs.solve_flow(np.full(len(ds), 200.0)); th, A = bs.solve_thermal(S, np.full(len(ds), 200.0))
    o = bs.outputs(S, th, A, np.full(len(ds), 200.0)); cp.cuda.Stream.null.synchronize()
    return time.perf_counter() - t, o['Nu']
solve(designs(1))                                                          # warm-up (CUDA/JIT)
rows = []
for K in [1, 2, 4, 8, 16]:
    ds = designs(K)
    try:
        tb, nub = solve(ds)
    except Exception as e:
        rows.append(dict(K=K, error=str(e)[:200])); print(rows[-1], flush=True); break
    ts = 0.0; nus = []
    for d in ds:
        t, nu = solve([d]); ts += t; nus.append(nu[0])
    rows.append(dict(K=K, batched_seconds=tb, sequential_seconds=ts, per_design_batched=tb / K, per_design_sequential=ts / K,
                     speedup=ts / tb, max_Nu_rel_diff=float(np.max(np.abs(np.array(nub) / np.array(nus) - 1))),
                     gpu_mem_GB=cp.get_default_memory_pool().total_bytes() / 1e9))
    print(rows[-1], flush=True); cp.get_default_memory_pool().free_all_blocks()
OUT = ROOT / 'results/gpu_batch'; OUT.mkdir(parents=True, exist_ok=True)
(OUT / f'batch_scaling_{mesh.nelements}.json').write_text(json.dumps(rows, indent=1) + '\n')
