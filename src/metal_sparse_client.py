"""Persistent Metal CSR operator; GPU matvecs, no CPU fallback."""
import json,subprocess,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]

class MetalCSR:
    def __init__(self,folder,precision='float32'):
        self.precision=precision
        self.folder=Path(folder);self.folder.mkdir(parents=True,exist_ok=True)
        self.log=(self.folder/'server.stderr.log').open('w')
        self.proc=subprocess.Popen([str(ROOT/'tools/metal_sparse_server')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,text=True,bufsize=1)
        line=self.proc.stdout.readline()
        if not line:raise RuntimeError('Metal server failed; see '+str(self.folder/'server.stderr.log'))
        self.device=json.loads(line)
        self.signature=None;self.calls=0;self.gpu_seconds=0.;self.update_seconds=0.
    def command(self,obj):
        self.proc.stdin.write(json.dumps(obj)+'\n');self.proc.stdin.flush()
        line=self.proc.stdout.readline()
        if not line:raise RuntimeError('Metal server stopped; no CPU fallback')
        return json.loads(line)
    def update(self,a):
        start=time.perf_counter();a=a.tocsr();a.sort_indices()
        sig=(a.shape,a.indptr.tobytes(),a.indices.tobytes(),self.precision)
        suffix='f16' if self.precision=='float16' else 'f32'
        a.data.astype('<f2' if self.precision=='float16' else '<f4').tofile(self.folder/('values.'+suffix))
        if sig!=self.signature:
            n=a.shape[0];a.indptr.astype('<i4').tofile(self.folder/'row.i32');a.indices.astype('<i4').tofile(self.folder/'col.i32')
            size=((n*4+4095)//4096)*4096
            for name in ['x.f32','y.f32']:
                with (self.folder/name).open('wb') as f:f.truncate(size)
            self.x=np.memmap(self.folder/'x.f32',dtype='<f4',mode='r+',shape=(n,))
            self.y=np.memmap(self.folder/'y.f32',dtype='<f4',mode='r+',shape=(n,))
            self.command({'op':'load','n':n,'dir':str(self.folder.resolve()),'precision':self.precision})
            self.signature=sig
        else:self.command({'op':'update','path':str((self.folder/('values.'+suffix)).resolve())})
        self.update_seconds+=time.perf_counter()-start
    def matvec(self,x):
        self.x[:]=np.asarray(x,dtype=np.float32)
        result=self.command({'op':'matvec'})
        self.calls+=1;self.gpu_seconds+=result['gpu_seconds']
        return np.array(self.y)
    def close(self):
        if self.proc.poll() is None:
            self.command({'op':'close'});self.proc.wait(timeout=10)
        self.log.close()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
