"""Manufactured cancellation test for the Metal precision-upgrade guard.

This is an algebraic safeguard check, explicitly separate from CFD evidence.
"""
import json
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve
from benchmark_sequence_solver import Backend,execute,pattern,ROOT
out=ROOT/'results/gpu_sequence/precision_guard';out.mkdir(parents=True,exist_ok=True)
a=csr_matrix(np.array([[1.,1.],[1.,1.0001]]));b=a@np.ones(2)
item={'a':a,'b':b,'original':a,'original_rhs':b,'a32':a.astype(np.float32),
      'reference':spsolve(a,b),'pattern':pattern(a),'metadata':{'Re':'manufactured cancellation test'},'source':'manufactured 2x2 matrix; not CFD'}
backend=Backend('metal',out,'adaptive')
try:
 result=execute([item],backend,'always',residual_tolerance=1e-13)
 (out/'guard_check.json').write_text(json.dumps(result,indent=2)+'\n')
 assert result['pass'] and result['cases'][0]['Metal_precision_upgrades']==1
 print('PASS: half-precision cancellation triggered GPU float32 upgrade and recovered the original system solution.')
finally:backend.close()
