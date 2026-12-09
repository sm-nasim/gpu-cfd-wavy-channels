"""Re-solve start design, both optima and the straight channel at matched pumping power, on 200x32 and 400x64."""
import json, sys
from pathlib import Path
import numpy as np, cupy as cp
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'src'))
import gpu_optimize as G
rows = []
opt = {k: json.load(open(ROOT / f'results/gpu_optimization/opt_{k}_200x32.json'))['result']['x'] for k in ('peak', 'mean')}
designs = {'start': [5, 12, .4, .4], 'opt_peak': opt['peak'], 'opt_mean': opt['mean'], 'straight': [5, 12, 0.0, 0.0]}
for nx, ny in ((200, 32), (400, 64)):
    pr = G.Problem(nx, ny, 'peak')
    for name, x in designs.items():
        pr.state = None; pr.re = 200.0
        re, o, _ = pr.match_power(np.asarray(x, float))
        rows.append(dict(mesh=f'{nx}x{ny}', design=name, x=list(map(float, x)), Re=float(re), peak=float(o['wall_peak'][0]), mean=float(o['wall_mean'][0]), P=float(o['P'][0])))
        print(json.dumps(rows[-1]), flush=True)
(ROOT / 'results/gpu_optimization/verify_optimum.json').write_text(json.dumps(rows, indent=1) + '\n')
