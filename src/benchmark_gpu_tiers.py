"""Timing tiers for a full Re = 5..400 sweep (case III, alpha 0.4, isothermal), same mesh and tolerances:
  hybrid       : CPU assembly + cuDSS per solve (re-analysed each time)
  hybrid_reuse : CPU assembly + cuDSS with analysis reuse
  gpu_resident : GPU assembly + batched cuDSS, all on device
Hybrid timings for 200x32/400x64 come from the earlier run log (results/analysis_reuse_run_part1.log)."""
import json, os, re, subprocess, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / 'results/gpu_tiers'; OUT.mkdir(parents=True, exist_ok=True)
env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', CUPY_CACHE_DIR=str(ROOT / '.cache/cupy'))
rows = []
for line in open(ROOT / 'results/analysis_reuse_run_part1.log'):
    m = re.match(r'(\d+x\d+) (cuda-reuse|cuda) (\d) ([\d.]+) ([\d.]+)', line)
    if m: rows.append(dict(mesh=m[1], tier='hybrid_reuse' if m[2] == 'cuda-reuse' else 'hybrid', trial=int(m[3]), seconds=float(m[4]), source='earlier log'))
def run_hybrid(mesh, backend, trial):
    nx, ny = mesh.split('x'); out = ROOT / f'runs/analysis_reuse_benchmark/{mesh}_{backend}_t{trial}'
    cmd = [sys.executable, str(ROOT / 'src/fem_reference_solver.py'), '--layout', 'III', '--alpha', '0.4', '--nx', nx, '--ny', ny, '--re', '400', '--sweep',
           '--thermal-order', '2', '--inlet-profile', 'parabolic', '--graded-transitions', '--streamline-length', 'area',
           '--flow-backend', backend, '--thermal-backend', 'cuda', '--out', str(out)]
    t = time.perf_counter(); subprocess.run(cmd, env=env, cwd=ROOT, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return time.perf_counter() - t
def run_resident(mesh):
    nx, ny = mesh.split('x')
    code = f"""
import sys,time,json;sys.path.insert(0,'src');t=time.perf_counter()
import numpy as np,cupy as cp,fem_reference_solver as F
from gpu_fem import Topology;from gpu_solver import BatchSolver
m=F.build_mesh('III',{nx},{ny},0.4,1.8,True);bs=BatchSolver(Topology(m),m.p[None]);S=None;nu=[]
for re in [5,25,50,100,150,200,250,400]:
    S=bs.solve_flow(np.array([re]),S=S) if S is not None else bs.solve_flow(np.array([re]))
    th,A=bs.solve_thermal(S,np.array([float(re)]));nu.append(float(bs.outputs(S,th,A,np.array([float(re)]))['Nu'][0]))
cp.cuda.Stream.null.synchronize();print(json.dumps(dict(nu=nu)))"""
    t = time.perf_counter(); r = subprocess.run([sys.executable, '-c', code], env=env, cwd=ROOT, check=True, capture_output=True, text=True)
    return time.perf_counter() - t, json.loads(r.stdout.strip().splitlines()[-1])['nu']
for trial in range(3):
    for backend in ['cuda', 'cuda-reuse']:
        s = run_hybrid('600x96', backend, trial)
        rows.append(dict(mesh='600x96', tier='hybrid_reuse' if backend == 'cuda-reuse' else 'hybrid', trial=trial, seconds=s, source='this run'))
        print(rows[-1], flush=True)
    for mesh in ['200x32', '400x64', '600x96']:
        s, nu = run_resident(mesh)
        rows.append(dict(mesh=mesh, tier='gpu_resident', trial=trial, seconds=s, Nu=nu, source='this run')); print(rows[-1], flush=True)
summary = {}
for mesh in ['200x32', '400x64', '600x96']:
    med = {t: float(np.median([r['seconds'] for r in rows if r['mesh'] == mesh and r['tier'] == t])) for t in ['hybrid', 'hybrid_reuse', 'gpu_resident']}
    summary[mesh] = dict(median_seconds=med, speedup_resident_vs_hybrid=med['hybrid'] / med['gpu_resident'], speedup_resident_vs_reuse=med['hybrid_reuse'] / med['gpu_resident'])
(OUT / 'benchmark.json').write_text(json.dumps(dict(rows=rows, summary=summary, note='process wall time incl. Python start-up, imports, mesh, setup'), indent=1) + '\n')
print(json.dumps(summary, indent=1))
