"""#3: time Re-continuation sweeps with per-solve cuDSS analysis ('cuda') vs analysis reuse ('cuda-reuse').

Same layout, mesh, equations and tolerances; alternating order; three trials per mesh.
Compares flow linear-solve time, end-to-end time and the saved Nu/fields.
"""
import json, os, subprocess, sys, time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'runs/analysis_reuse_benchmark';RES=ROOT/'results/analysis_reuse'
RES.mkdir(parents=True,exist_ok=True)
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',CUPY_CACHE_DIR=str(ROOT/'.cache/cupy'))
rows=[]
for mesh in ['200x32','400x64','600x96']:
    nx,ny=mesh.split('x')
    for trial in range(3):
        for backend in (['cuda','cuda-reuse'] if trial%2==0 else ['cuda-reuse','cuda']):
            out=OUT/f'{mesh}_{backend}_t{trial}'
            cmd=[sys.executable,str(ROOT/'src/fem_reference_solver.py'),'--layout','III','--alpha','0.4','--nx',nx,'--ny',ny,
                 '--re','400','--sweep','--thermal-order','2','--inlet-profile','parabolic','--graded-transitions',
                 '--streamline-length','area','--flow-backend',backend,'--thermal-backend','cuda','--out',str(out)]
            t=time.perf_counter();subprocess.run(cmd,env=env,cwd=ROOT,check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            wall=time.perf_counter()-t
            s=json.loads((out/'re_400/summary.json').read_text());fm=s['flow_solver_metrics']
            nus=[json.loads((out/f're_{r}/summary.json').read_text())['Nu_projected_reaction'] for r in [5,25,50,100,150,200,250,400]]
            rows.append(dict(mesh=mesh,backend=backend,trial=trial,process_seconds=wall,flow_seconds=fm['wall_seconds'],
                             flow_linear_seconds=fm['linear_seconds'],linear_solves=fm['linear_solves'],
                             reuse=fm.get('analysis_reuse'),Nu=nus))
            print(mesh,backend,trial,round(wall,2),round(fm['linear_seconds'],2),fm.get('analysis_reuse'),flush=True)
summ={}
for mesh in ['200x32','400x64','600x96']:
    g={b:[r for r in rows if r['mesh']==mesh and r['backend']==b] for b in ['cuda','cuda-reuse']}
    med=lambda b,k:float(np.median([r[k] for r in g[b]]))
    summ[mesh]=dict(linear_cuda=med('cuda','flow_linear_seconds'),linear_reuse=med('cuda-reuse','flow_linear_seconds'),
        linear_speedup=med('cuda','flow_linear_seconds')/med('cuda-reuse','flow_linear_seconds'),
        flow_cuda=med('cuda','flow_seconds'),flow_reuse=med('cuda-reuse','flow_seconds'),
        flow_speedup=med('cuda','flow_seconds')/med('cuda-reuse','flow_seconds'),
        process_cuda=med('cuda','process_seconds'),process_reuse=med('cuda-reuse','process_seconds'),
        max_Nu_rel_diff=float(max(abs(a/b-1) for x in g['cuda'] for y in g['cuda-reuse'] for a,b in zip(x['Nu'],y['Nu']))),
        linear_solves=g['cuda'][0]['linear_solves'],reuse_stats=g['cuda-reuse'][0]['reuse'])
(RES/'benchmark.json').write_text(json.dumps(dict(rows=rows,summary=summ),indent=1)+'\n')
print(json.dumps(summ,indent=1))
