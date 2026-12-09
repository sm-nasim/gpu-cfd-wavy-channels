"""Run the full alpha=0.3-0.6 paper-validation sweep with CUDA (cuDSS) flow and thermal solves.

Each job is one layout/alpha continuation sweep (Re=5..400) on one mesh. Jobs run
sequentially (or `--parallel N` at a time) on the GPU; finished sweeps are skipped.
"""
import argparse, os, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'runs/full_validation_gpu'

def jobs(mesh):
    nx,ny=mesh
    yield ('straight',0.4,nx,ny)
    for a in (0.3,0.4,0.5,0.6):
        for lay in ('I','II','III'):
            yield (lay,a,nx,ny)

def cmd(lay,a,nx,ny):
    out=OUT/f'{lay}_a{a}_{nx}x{ny}'
    return out,[sys.executable,str(ROOT/'src/fem_reference_solver.py'),'--layout',lay,'--alpha',str(a),
        '--nx',str(nx),'--ny',str(ny),'--re','400','--sweep','--thermal-order','2',
        '--inlet-profile','parabolic','--graded-transitions','--streamline-length','area',
        '--flow-backend','cuda','--thermal-backend','cuda','--out',str(out)]

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mesh',default='400x64');p.add_argument('--parallel',type=int,default=2)
    p.add_argument('--only',nargs='*')
    a=p.parse_args();mesh=tuple(map(int,a.mesh.split('x')))
    env=dict(os.environ,OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',CUPY_CACHE_DIR=str(ROOT/'.cache/cupy'))
    todo=[]
    for j in jobs(mesh):
        out,c=cmd(*j)
        if a.only and f'{j[0]}_a{j[1]}' not in a.only: continue
        if (out/'re_400/summary.json').exists(): print('skip',out.name,flush=True);continue
        todo.append((out,c))
    running=[]
    while todo or running:
        while todo and len(running)<a.parallel:
            out,c=todo.pop(0);out.mkdir(parents=True,exist_ok=True)
            log=open(str(out)+'.log','w');print('start',out.name,flush=True)
            running.append((out,subprocess.Popen(c,stdout=log,stderr=subprocess.STDOUT,env=env,cwd=ROOT)))
        out,pr=running[0]
        for o,pp in running:
            if pp.poll() is not None: out,pr=o,pp;break
        pr.wait();running.remove((out,pr))
        print('done' if pr.returncode==0 else f'FAILED rc={pr.returncode}',out.name,flush=True)
