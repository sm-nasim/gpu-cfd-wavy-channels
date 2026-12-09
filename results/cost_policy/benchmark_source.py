"""Related CFD systems: sparse mixed-precision solves with reuse policies.

CPU or Metal (GPU CSR matvec / CPU ILU and Krylov), or CUDA (CuPy sparse
Krylov and factor applications / CPU ILU setup). No backend fallback.
"""
import argparse,hashlib,json,time,platform
from pathlib import Path
import numpy as np
from scipy.sparse import load_npz,diags
from scipy.sparse.linalg import spilu,spsolve,gmres,LinearOperator
ROOT=Path(__file__).resolve().parents[1]
POLICIES=['always','periodic3','never','adaptive']
GMRES_RESTART = 30
GMRES_CYCLES = 3

def pattern(a):
    h=hashlib.sha256();h.update(str(a.shape).encode());h.update(a.indptr.tobytes());h.update(a.indices.tobytes());return h.hexdigest()

class Backend:
    def __init__(self,name,out,metal_precision='float32',cuda_cache_analysis=False):
        self.name=name;self.calls=0;self.gpu=None;self.device='CPU';self.cuda_pattern=None
        self.metal_precision=metal_precision
        self.cuda_cache_analysis = cuda_cache_analysis
        self.cached_factor = None
        if name=='metal':
            from metal_sparse_client import MetalCSR
            self.gpu=MetalCSR(out/'metal_workspace',precision='float16' if metal_precision in ['float16','adaptive'] else 'float32');self.device=self.gpu.device['device']
        elif name=='cuda':
            import cupy as cp
            import cupyx.scipy.sparse as cs
            import cupyx.scipy.sparse.linalg as cl
            if cp.cuda.runtime.getDeviceCount()<1:raise RuntimeError('No CUDA GPU; no fallback')
            self.cp=cp;self.cs=cs;self.cl=cl
            name = cp.cuda.runtime.getDeviceProperties(0)['name']
            self.device = name.decode() if isinstance(name, bytes) else name
    def sync(self):
        if self.name=='cuda':self.cp.cuda.get_current_stream().synchronize()
    def configure(self,a):
        if self.name=='metal':
            if self.metal_precision=='adaptive':self.gpu.precision='float16'
            self.gpu.update(a);self.operator=LinearOperator(a.shape,matvec=self.gpu.matvec,dtype=np.float32)
        elif self.name=='cuda':
            signature=pattern(a)
            if signature==self.cuda_pattern:
                self.matrix.data.set(a.data)
            else:
                self.matrix=self.cs.csr_matrix(a);self.cuda_pattern=signature
            self.operator=self.matrix;self.sync()
        else:self.operator=a
        self.a=a
    def upgrade_precision(self):
        if self.gpu and self.metal_precision=='adaptive' and self.gpu.precision=='float16':
            self.gpu.precision='float32';self.gpu.update(self.a);return True
        return False
    def factor(self):
        if self.name=='cuda':
            self.release_cached_factor()
            result=self.cl.spilu(self.matrix,drop_tol=1e-3,fill_factor=8)
            if self.cuda_cache_analysis:
                from cuda_cached_ilu import CachedILU
                result = self.cached_factor = CachedILU(result)
        else:result=spilu(self.a.tocsc(),drop_tol=1e-3,fill_factor=8)
        self.sync();return result
    def apply(self,factor,r):
        if self.name=='cuda':return self.cp.asnumpy(factor.solve(self.cp.asarray(r,dtype=self.cp.float32)))
        return factor.solve(r.astype(np.float32))
    def matvec(self,x):
        if self.name=='cuda':return self.cp.asnumpy(self.matrix@self.cp.asarray(x,dtype=self.cp.float32))
        return self.operator@x.astype(np.float32)
    def correction(self,r,factor):
        count=[0]
        def callback(_):count[0]+=1
        if self.name=='cuda':
            cp=self.cp
            pre=self.cl.LinearOperator(self.a.shape,matvec=factor.solve,dtype=cp.float32)
            dx,info=self.cl.gmres(self.matrix,cp.asarray(r,dtype=cp.float32),M=pre,
                rtol=.01,atol=0,restart=GMRES_RESTART,maxiter=GMRES_RESTART*GMRES_CYCLES,
                callback=callback,callback_type='pr_norm')
            self.sync();return cp.asnumpy(dx),int(info),count[0]
        pre=LinearOperator(self.a.shape,matvec=factor.solve,dtype=np.float32)
        dx,info=gmres(self.operator,r.astype(np.float32),M=pre,rtol=.01,atol=0,
                restart=GMRES_RESTART,maxiter=GMRES_CYCLES,callback=callback,callback_type='pr_norm')
        return dx,int(info),count[0]
    def release_cached_factor(self):
        if self.cached_factor is not None:
            self.cached_factor.close()
            self.cached_factor = None

    def close(self):
        self.release_cached_factor()
        if self.gpu:self.gpu.close()


def execute(systems,backend,policy,residual_tolerance=1e-9,*,cost_model=None,collect_probe=False):
    previous=None;factor=None;oldpattern=None;age=0;records=[];totalstart=time.perf_counter()
    recent_fresh = None
    for item in systems:
        start=time.perf_counter();a,b=item['a'],item['b'];a32=item['a32'];sig=item['pattern']
        gpu_calls_before=backend.gpu.calls if backend.gpu else 0
        gpu_seconds_before=backend.gpu.gpu_seconds if backend.gpu else 0.
        transfer=time.perf_counter();backend.configure(a32);transfer=time.perf_counter()-transfer
        x=previous.copy() if previous is not None and len(previous)==len(b) else np.zeros_like(b)
        residual=b-a@x;bn=np.linalg.norm(b);build=False;why='reuse';score=None;factor_time=0.
        if factor is None or sig!=oldpattern:build=True;why='first or changed sparsity'
        elif policy=='always':build=True;why='always'
        elif policy=='periodic3' and age>=3:build=True;why='periodic age'
        cost_prediction = None
        if (policy in ('adaptive','cost') or collect_probe) and not build and np.linalg.norm(residual)>1e-30:
            z=backend.apply(factor,residual)
            score=float(np.linalg.norm(residual-backend.matvec(z))/np.linalg.norm(residual))
            if policy == 'adaptive' and score > .35:
                build=True;why='preconditioner defect > 0.35'
            if policy == 'cost' and recent_fresh is not None:
                seconds, setup = recent_fresh
                log_ratio = cost_model['intercept'] + cost_model['slope'] * np.log1p(score)
                predicted_ratio = float(np.exp(np.clip(log_ratio, 0., np.log(12.))))
                expected_extra = seconds * (predicted_ratio - 1.)
                cost_prediction = {'predicted_work_ratio': predicted_ratio,
                                   'extra_seconds_if_reused': expected_extra,
                                   'setup_seconds_if_rebuilt': setup}
                if expected_extra > setup:
                    build=True;why='predicted reuse costs more than rebuild'
        if build:
            t=time.perf_counter();factor=backend.factor();factor_time+=time.perf_counter()-t;age=0;oldpattern=sig
        corrections=0;callbacks=0;recovered=False;precision_upgrades=0
        rebuild_count = int(build)
        correction_info = []
        correction_seconds = 0.
        for outer in range(12):
            residual=b-a@x;relative=float(np.linalg.norm(residual)/bn)
            scaled_rel = relative
            if relative<residual_tolerance:break
            t = time.perf_counter()
            dx,info,ncallback=backend.correction(residual,factor);corrections+=1;callbacks+=ncallback
            correction_seconds += time.perf_counter() - t
            correction_info.append(info)
            x+=dx.astype(np.float64)
            new_norm=np.linalg.norm(b-a@x)
            scaled_rel = float(new_norm/bn)
            if (info!=0 or new_norm>.8*np.linalg.norm(residual)) and backend.upgrade_precision():
                precision_upgrades+=1
            if (info!=0 or new_norm>.8*np.linalg.norm(residual)) and policy in ('adaptive','cost') and age>0 and not recovered:
                t=time.perf_counter();factor=backend.factor();factor_time+=time.perf_counter()-t
                rebuild_count += 1
                age=0;build=True;why='convergence guard';recovered=True
        converged = scaled_rel < residual_tolerance
        original_rel=float(np.linalg.norm(item['original']@x-item['original_rhs'])/np.linalg.norm(item['original_rhs']))
        error=float(np.linalg.norm(x-item['reference'])/np.linalg.norm(item['reference']))
        passed=converged and original_rel<1e-8 and error<1e-7
        if build and not recovered and corrections:
            recent_fresh = correction_seconds, factor_time
        elapsed=time.perf_counter()-start
        records.append({'Re':item['metadata']['Re'],'n':a.shape[0],'nnz':a.nnz,
            'seconds':elapsed,'configure_seconds':transfer,'factor_seconds':factor_time,
            'rebuild':build,'reason':why,'probe_defect':score,'age_before_increment':age,
            'rebuild_count':rebuild_count,'gmres_info':correction_info,
            'correction_seconds':correction_seconds,'cost_prediction':cost_prediction,
            'correction_solves':corrections,'krylov_callbacks':callbacks,
            'callback_scope':'CuPy restart callbacks' if backend.name=='cuda' else 'SciPy inner-iteration callbacks',
            'arnoldi_steps':callbacks*min(GMRES_RESTART, a.shape[0]) if backend.name=='cuda' else callbacks,
            'equilibrated_relative_residual':scaled_rel,
            'original_relative_residual':original_rel,'relative_solution_error_vs_direct_CPU':error,'pass':passed,
            'matrix_CSR_bytes':int(a32.data.nbytes+a32.indices.nbytes+a32.indptr.nbytes),
            'Metal_GPU_matvec_calls':backend.gpu.calls-gpu_calls_before if backend.gpu else None,
            'Metal_GPU_command_seconds':backend.gpu.gpu_seconds-gpu_seconds_before if backend.gpu else None,
            'Metal_value_precision_final':backend.gpu.precision if backend.gpu else None,
            'Metal_precision_upgrades':precision_upgrades,
            'Metal_CSR_bytes':int(a32.data.size*(2 if backend.gpu.precision=='float16' else 4)+a32.indices.nbytes+a32.indptr.nbytes) if backend.gpu else None,
            'source_folder':item['source']})
        print(backend.name,policy,item['metadata']['Re'],f'{elapsed:.4f}s',why,'error',f'{error:.2e}',flush=True)
        if not passed:break
        previous=x;age+=1
    backend.release_cached_factor()
    return {'policy':policy,'seconds':time.perf_counter()-totalstart,'rebuilds':sum(r['rebuild_count'] for r in records),
            'pass':len(records)==len(systems) and all(r['pass'] for r in records),'cases':records}


def main():
    p=argparse.ArgumentParser();p.add_argument('--backend',choices=['cpu','metal','cuda'],default='cpu')
    p.add_argument('--sequence',type=Path,default=ROOT/'data/gpu_sequence.json')
    p.add_argument('--repeats',type=int,default=3);p.add_argument('--policies',default=','.join(POLICIES))
    p.add_argument('--out',type=Path)
    p.add_argument('--metal-precision',choices=['float32','float16','adaptive'],default='float32')
    p.add_argument('--cuda-cache-analysis', action='store_true',
                   help='Reuse cuSPARSE triangular analysis for each immutable CUDA ILU factor')
    p.add_argument('--cost-model', type=Path, help='Frozen calibrated model for the cost policy')
    p.add_argument('--collect-cost-calibration', action='store_true',
                   help='Record stale-factor probes in the calibration runs')
    args=p.parse_args()
    policies = args.policies.split(',')
    cost_model = json.loads(args.cost_model.read_text()) if args.cost_model else None
    if 'cost' in policies and (cost_model is None or cost_model['backend'] != args.backend):
        p.error('the cost policy requires a frozen --cost-model for the selected backend')
    if any(policy not in (*POLICIES, 'cost') for policy in policies):
        p.error('unknown policy')
    if args.cuda_cache_analysis and args.backend != 'cuda':
        p.error('--cuda-cache-analysis requires --backend cuda')
    tag=args.backend if args.backend!='metal' or args.metal_precision=='float32' else 'metal_'+args.metal_precision
    if args.cuda_cache_analysis:
        tag = 'cuda_cached_analysis'
    out=args.out or ROOT/f'results/gpu_sequence/{tag}';out.mkdir(parents=True,exist_ok=True)
    systems=[];direct=[]
    for folder in json.loads(args.sequence.read_text())['systems']:
        folder=ROOT/folder;a=load_npz(folder/'matrix.npz').tocsr();a.sort_indices()
        vectors=np.load(folder/'vectors.npz');b=vectors['rhs'];meta=json.loads((folder/'metadata.json').read_text())
        norm=np.asarray(abs(a).max(axis=1).toarray()).ravel();scaled=(diags(1/norm)@a).tocsr();scaled.sort_indices()
        t=time.perf_counter();reference=spsolve(a,b);direct.append(time.perf_counter()-t)
        systems.append({'original':a,'original_rhs':b,'a':scaled,'a32':scaled.astype(np.float32),
            'b':b/norm,'reference':reference,'pattern':pattern(scaled),'metadata':meta,'source':str(folder.relative_to(ROOT))})
    backend=Backend(args.backend,out,args.metal_precision,args.cuda_cache_analysis)
    try:
        warmup=execute(systems[:1],backend,'always')
        (out/'warmup.json').write_text(json.dumps(warmup,indent=2)+'\n')
        if not warmup['pass']:raise RuntimeError('Warmup failed numerical checks')
        runs=[]
        for repeat in range(args.repeats):
            order=policies[repeat%len(policies):]+policies[:repeat%len(policies)]
            for policy in order:
                result=execute(systems,backend,policy,cost_model=cost_model,
                               collect_probe=args.collect_cost_calibration)
                result['repeat']=repeat;runs.append(result)
                status={'backend':args.backend,'device':backend.device,'repeats_requested':args.repeats,
                    'metal_precision':args.metal_precision if args.backend=='metal' else None,
                    'platform':platform.platform(),'numpy_version':np.__version__,
                    'cuda_cache_analysis':args.cuda_cache_analysis,
                    'cost_model':cost_model,'collect_cost_calibration':args.collect_cost_calibration,
                    'gmres':{'rtol':.01,'restart':GMRES_RESTART,'max_arnoldi_steps':GMRES_RESTART*GMRES_CYCLES,
                             'preconditioning':'right' if args.backend=='cuda' else 'left'},
                    'precision_upgrade_rule':'For adaptive Metal storage, use float16 values first; upgrade to float32 if inner GMRES fails or the true residual reduction is less than 20%.',
                    'excluded_preprocessing':'Input loading, row equilibration, reference solves and GPU server/JIT startup.',
                    'scope':{'metal':'GPU CSR matvec; CPU ILU/Krylov/float64 residuals',
                             'cuda':'CuPy GPU sparse Krylov and triangular solves; CPU ILU setup and float64 outer residuals',
                             'cpu':'CPU sparse Krylov, ILU and float64 outer residuals'}[args.backend],
                    'algorithm':'float32 preconditioned GMRES corrections, float64 outer residual/update',
                    'adaptive_rule':'Rebuild if normalized one-step preconditioner defect >0.35, pattern changes, or a stale factor fails the convergence guard. No timing-based tuning.',
                    'ILU':{'drop_tol':.001,'fill_factor':8},'direct_CPU_reference_solve_seconds':direct,
                    'warmup':warmup,'runs':runs,'completed':len(runs)==args.repeats*len(policies)}
                (out/'benchmark.tmp').write_text(json.dumps(status,indent=2)+'\n');(out/'benchmark.tmp').replace(out/'benchmark.json')
        if not all(r['pass'] for r in runs):raise RuntimeError('Some policies failed; failures retained in benchmark.json')
    finally:backend.close()

if __name__=='__main__':main()
