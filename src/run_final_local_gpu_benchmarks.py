"""Final sequential local timing, after CFD jobs have finished."""
import subprocess,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
# Both markers are written only after the required CFD cases finish.
assert len(json.loads((ROOT/'results/research_study/high/run_manifest.json').read_text())['results'])==14
assert (ROOT/'results/ml_surrogate/independent_CFD/run_manifest.json').exists()
base=[str(ROOT/'.venv/bin/python'),str(ROOT/'src/benchmark_sequence_solver.py')]
experiments=[('cpu',base+['--backend','cpu']),('metal',base+['--backend','metal']),
             ('metal_adaptive',base+['--backend','metal','--metal-precision','adaptive']),
             ('metal_reverse',base+['--backend','metal','--sequence','data/gpu_sequence_reverse.json','--out','results/gpu_sequence/metal_reverse'])]
for name,cmd in experiments:
 with (ROOT/f'results/gpu_sequence_{name}_final.log').open('w') as log:
  subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
 print('Completed timing:',name,flush=True)
with (ROOT/'results/gpu_kernel_final.log').open('w') as log:
 subprocess.run([str(ROOT/'.venv/bin/python'),str(ROOT/'src/benchmark_metal_spmv.py')],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
print('Completed kernel benchmark',flush=True)
