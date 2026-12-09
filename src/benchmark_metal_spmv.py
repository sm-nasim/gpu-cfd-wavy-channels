"""Controlled custom CSR kernel timing and storage comparison on an actual CFD matrix."""
import argparse,json,time
from pathlib import Path
import numpy as np
from scipy.sparse import load_npz,diags
from metal_sparse_client import MetalCSR,ROOT
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=ROOT/'results/gpu_sequence/kernel');args=p.parse_args()
args.out.mkdir(parents=True,exist_ok=True)
folder=ROOT/json.loads((ROOT/'data/gpu_sequence.json').read_text())['systems'][0]
a=load_npz(folder/'matrix.npz').tocsr();scale=np.asarray(abs(a).max(axis=1).toarray()).ravel();a=(diags(1/scale)@a).tocsr();a.sort_indices()
x=np.random.default_rng(2026).normal(size=a.shape[0]).astype(np.float32);reference=a@x
results=[]
with MetalCSR(args.out/'workspace') as gpu:
 for precision in ['float32','float16']:
    gpu.precision=precision;gpu.update(a)
    for _ in range(10):gpu.matvec(x)
    runs=[]
    for repeat in range(3):
        times=[];start=time.perf_counter()
        for _ in range(100):
            before=gpu.gpu_seconds;y=gpu.matvec(x);times.append(gpu.gpu_seconds-before)
        runs.append({'host_dispatch_seconds_per_call':(time.perf_counter()-start)/100,
                     'median_GPU_command_seconds':float(np.median(times)),'GPU_command_samples_seconds':times})
    error=float(np.linalg.norm(y-reference)/np.linalg.norm(reference))
    assert error<(.002 if precision=='float16' else 2e-6)
    results.append({'precision':precision,'matvec_relative_error':error,
        'GPU_matrix_bytes':int(a.indptr.nbytes+a.indices.nbytes+a.data.size*(2 if precision=='float16' else 4)),
        'runs':runs})
 result={'device':gpu.device,'n':a.shape[0],'nnz':a.nnz,'source':str(folder.relative_to(ROOT)),
    'scope':'Custom sparse matvec kernel only; GPU timestamps exclude CPU dispatch, file loading and preconditioner work.',
    'full_float32_single_dense_matrix_bytes':a.shape[0]**2*4,
    'results':results,'accuracy_scope':'Half-storage matvec has quantization error; final CFD-system accuracy is checked separately using float64 residual correction.'}
 (args.out/'kernel_benchmark.json').write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps({k:v for k,v in result.items() if k!='results'},indent=2))
