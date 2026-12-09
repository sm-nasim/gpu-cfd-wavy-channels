"""Export actual fixed-heat CFD systems for related-system GPU experiments."""
import subprocess,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
base=ROOT/'runs/gpu_sequence';base.mkdir(exist_ok=True)
initial=ROOT/'runs/placement_extension/upstream_600x96_re133.7662009'
sequence=[]
for re in [100,105,110,160,165,250,120]:
    out=base/f'upstream_re{re}_200x32'
    if not (out/'thermal_system/matrix.npz').exists():
        out.mkdir(exist_ok=True)
        cmd=[str(ROOT/'.venv/bin/python'),str(ROOT/'src/fem_reference_solver.py'),
             '--layout','upstream','--nx','200','--ny','32','--re',str(re),
             '--thermal-order','2','--inlet-profile','parabolic','--graded-transitions',
             '--streamline-length','area','--heating','fixed-total-heat',
             '--export-thermal-system','--initial-state',str(initial/'fields.npz'),'--out',str(out)]
        with (out/'solver.log').open('w') as log:subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    sequence.append(str((out/'thermal_system').relative_to(ROOT)));initial=out
    print('Exported Re',re,flush=True)
(ROOT/'data/gpu_sequence.json').write_text(json.dumps({'description':'Actual fixed-heat upstream channel matrices; nearby Re and larger jumps; fixed mesh/topology.','systems':sequence},indent=2)+'\n')
