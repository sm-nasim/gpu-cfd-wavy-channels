"""Small-system Metal GPU thermal solve, with no CPU-solver fallback.

This deliberately bounded dense LU prototype establishes real GPU execution.
The production FEM matrix stays sparse on CPU and in any future CUDA path.
"""
import json,subprocess,time
from pathlib import Path
import numpy as np
from scipy.sparse import diags
ROOT=Path(__file__).resolve().parents[1]


def solve_metal(matrix,rhs,out,repeats=3):
    n=matrix.shape[0]
    if n>7000:raise ValueError('Metal dense prototype limited to 7000 unknowns; use sparse CPU/HPC for larger cases')
    binary=ROOT/'tools/metal_thermal_lu'
    if not binary.exists():raise RuntimeError('Build src/metal/thermal_lu.swift first; CPU fallback is disabled')
    started=time.perf_counter();out=Path(out)/'metal_thermal';out.mkdir(parents=True,exist_ok=True)
    # Algebraic row equilibration, independent of any reference solution.
    scale=np.asarray(abs(matrix).max(axis=1).toarray()).ravel()
    if np.any(scale==0):raise ValueError('Zero thermal matrix row')
    scaled=(diags(1/scale)@matrix).tocsr()
    scaled.toarray().astype('<f8').tofile(out/'matrix.f64')
    (rhs/scale).astype('<f8').tofile(out/'rhs.f64')
    (out/'input.json').write_text(json.dumps({'n':n,'repeats':repeats}))
    t0=time.perf_counter()
    p=subprocess.run([str(binary),str(out.resolve())],capture_output=True,text=True)
    (out/'execution.log').write_text(p.stdout+p.stderr)
    if p.returncode:raise RuntimeError('Metal solve failed; no CPU fallback. See '+str(out/'execution.log'))
    process_time=time.perf_counter()-t0
    x=np.fromfile(out/'solution.f64',dtype='<f8')
    rel=float(np.linalg.norm(matrix@x-rhs)/np.linalg.norm(rhs))
    if not np.isfinite(rel) or rel>1e-8:raise RuntimeError(f'Original float64 system residual failed: {rel}')
    metrics=json.loads((out/'metal_metrics.json').read_text())
    metrics.update({'original_system_relative_residual':rel,'subprocess_seconds_including_warmup_and_repeats':process_time,
                    'preparation_and_subprocess_seconds':time.perf_counter()-started,
                    'scope':'Thermal linear solve only; flow, assembly, row equilibration and float64 residuals remain on CPU.'})
    (out/'metal_metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
    return x,metrics
