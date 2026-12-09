"""Discrete design sensitivity of wall temperature to wave-block position (GPU linear solves).

For a converged fixed-heat placement state (u, p, theta) on mesh X(s), design parameters are
s_k = position of wave block k (rigid x-translation of the block with a 0.5L taper), and Re.
Tangent (direct) equations, sharing the converged flow Jacobian and thermal matrix:
    J_F  du/ds     = - dR_F/ds |_(u fixed)
    A_T  dth/ds    = - [dR_T/ds + dR_T/du du/ds]
dR/ds terms are central finite differences of residual *assembly only* (no solves).
For few design variables this equals the adjoint gradient at the same cost.

Gradient at constant pumping power P = Re^3 dp* flow*:
    dJ/ds|_P = dJ/ds|_Re - (dJ/dRe) (dP/ds) / (dP/dRe)
Checked against (1) brute-force re-solves on +/-eps perturbed meshes (same construction),
(2) the independent remeshed matched-power translation sweep.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
from scipy.sparse import bmat
from skfem import MeshTri, Basis, FacetBasis, ElementTriP1, ElementTriP2, ElementTriP2G, ElementVector, asm, condense
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import fem_reference_solver as F
from prepare_su2_case import WAVES
from cuda_direct_solver import CudaReuseSolver

PR=6.93

class Problem:
    def __init__(self,folder):
        self.folder=ROOT/folder
        s=json.loads((self.folder/'summary.json').read_text());self.s=s
        self.layout=s['layout'];self.alpha=s['alpha'];self.re=s['Re']
        self.mesh0=F.build_mesh(self.layout,s['nx_requested'],s['ny'],self.alpha,s['cluster'],s['graded_heating_transitions'])
        a=np.load(self.folder/'fields.npz')
        assert np.allclose(self.mesh0.p,a['points']),'mesh rebuild mismatch'
        self.blocks=WAVES[self.layout]
        self.h0=self.height(self.blocks)
        self.y0=self.mesh0.p[1]/self.h0
        uv,pb,tb=self.bases(self.mesh0.p)
        self.state=np.r_[a['velocity_coefficients'],a['pressure']]
        self.theta=a['temperature_coefficients']
        self.D=uv.get_dofs(['walls','inlet']).all();self.free=np.setdiff1d(np.arange(uv.N+pb.N),self.D)
        self.DT=tb.get_dofs('inlet').all();self.tfree=np.setdiff1d(np.arange(tb.N),self.DT)
        self.hot=tb.get_dofs('hot').all()
        self.lin=CudaReuseSolver()

    def height(self,blocks,shift=None):
        x=self.mesh0.p[0];h=np.ones_like(x)
        for k,(a,b) in enumerate(WAVES[self.layout]):
            use=(x>=a-1e-10)&(x<=b+1e-10)
            aa=a+(shift[k] if shift is not None else 0)
            h[use]=1+self.alpha*np.sin(np.pi*(x[use]-aa))
        return h

    def points(self,shift):
        """Rigid translation of each wave block: nodes inside [a,b] move by s_k in x (the wall
        shape travels with them, so y is unchanged); displacement tapers linearly to zero over
        0.5L outside the block and is zero on the fixed lines x = 0, 1, 20, 25 (inlet, heating
        start/end, outlet). Topology is unchanged."""
        p=self.mesh0.p.copy();x=self.mesh0.p[0];dx=np.zeros_like(x)
        for k,(a,b) in enumerate(self.blocks):
            v=np.clip(1-np.maximum(a-x,x-b)/0.5,0,1)
            v[np.isclose(x[:,None],[0,1,20,25]).any(axis=1)]=0
            dx+=shift[k]*v
        p[0]=x+dx;return p

    def bases(self,pts):
        m=MeshTri(pts,self.mesh0.t).with_boundaries(self.mesh0.boundaries)
        return Basis(m,ElementVector(ElementTriP2()),intorder=5),Basis(m,ElementTriP1(),intorder=5),Basis(m,ElementTriP2G(),intorder=5)

    def flow(self,state,pts,re,jac=False):
        uv,pb,_=self.bases(pts)
        lap=asm(F.viscosity,uv,symmetric=False);b=asm(F.continuity,uv,pb)
        vel=uv.interpolate(state[:uv.N]);c=asm(F.convection,uv,velocity=vel)
        stokes=bmat([[lap/re,b.T],[b,None]],format='csr')
        r=stokes@state;r[:uv.N]+=c@state[:uv.N]
        if not jac: return r
        J=bmat([[lap/re+c+asm(F.newton_part,uv,velocity=vel),b.T],[b,None]],format='csr')
        return r,J

    def thermal(self,state,pts,re):
        uv,pb,tb=self.bases(pts);m=tb.mesh;k=1/(re*PR)
        vel=uv.interpolate(state[:uv.N])
        A=asm(F.thermal,tb,velocity=vel,k=k,stabilize=True,directional=False,streamline_h=0*vel[0],conservative=True)
        tf=FacetBasis(m,tb.elem,facets=m.boundaries['outlet'],intorder=5);uf=FacetBasis(m,uv.elem,facets=m.boundaries['outlet'],intorder=5)
        A=A+asm(F.thermal_outlet,tf,velocity=uf.interpolate(state[:uv.N]))
        hotf=FacetBasis(m,tb.elem,facets=m.boundaries['hot'],intorder=5)
        L=float(asm(F.boundary_length,hotf));rhs=k/L*asm(F.unit_boundary_load,hotf)
        return A.tocsr(),rhs,hotf,L

    def objectives(self,theta,state,pts,re):
        _,_,hotf,L=self.thermal(state,pts,re)
        mean=float(asm(F.boundary_temperature,hotf,temperature=hotf.interpolate(theta)))/L
        return np.array([mean,float(theta[self.hot].max())])

    def dp(self,state,pts):
        uv,pb,_=self.bases(pts);p=state[uv.N:];xy=pb.mesh.p;m=[]
        for xx in (0,25):
            idx=np.flatnonzero(np.isclose(xy[0],xx));idx=idx[np.argsort(xy[1,idx])]
            m.append(float(np.trapezoid(p[idx],xy[1,idx])/2))
        return m[0]-m[1]

    def tangent(self,dshift=None,dre=0.0,eps=1e-5):
        """Return d(objectives), d(dp) for a direction in (block shifts, Re)."""
        nb=len(self.blocks);dshift=np.zeros(nb) if dshift is None else np.asarray(dshift,float)
        P=lambda e:self.points(e*dshift)
        r0,J=self.flow(self.state,self.mesh0.p,self.re,jac=True)
        dRf=(self.flow(self.state,P(eps),self.re+eps*dre)-self.flow(self.state,P(-eps),self.re-eps*dre))/(2*eps)
        du=np.zeros_like(self.state);du[self.free]=self.lin(J[self.free][:,self.free],-dRf[self.free])
        def RT(e):
            st=self.state+e*du;A,rhs,_,_=self.thermal(st,P(e),self.re+e*dre);return A@self.theta-rhs
        A0,_,_,_=self.thermal(self.state,self.mesh0.p,self.re)
        dRt=(RT(eps)-RT(-eps))/(2*eps)
        dth=np.zeros_like(self.theta);dth[self.tfree]=self.lin(A0[self.tfree][:,self.tfree],-dRt[self.tfree])
        dJ=(self.objectives(self.theta+eps*dth,self.state+eps*du,P(eps),self.re+eps*dre)
            -self.objectives(self.theta-eps*dth,self.state-eps*du,P(-eps),self.re-eps*dre))/(2*eps)
        # peak: derivative at the arg-max dof (one-sided max is not differentiable at ties)
        imax=self.hot[np.argmax(self.theta[self.hot])];dJ[1]=dth[imax]
        ddp=(self.dp(self.state+eps*du,P(eps))-self.dp(self.state-eps*du,P(-eps)))/(2*eps)
        return dJ,ddp,float(np.linalg.norm(r0[self.free]))

    def resolve(self,shift,re=None,tol=1e-9):
        """Brute force: Newton from the base state on the perturbed mesh, then thermal solve."""
        re=self.re if re is None else re;pts=self.points(shift);st=self.state.copy()
        for it in range(20):
            r,J=self.flow(st,pts,re,jac=True);nr=np.linalg.norm(r[self.free])
            if nr<tol: break
            d=np.zeros_like(st);d[self.free]=self.lin(J[self.free][:,self.free],-r[self.free]);st+=d
        else: raise RuntimeError('brute-force Newton failed')
        A,rhs,_,_=self.thermal(st,pts,re);th=np.zeros_like(self.theta)
        th[self.tfree]=self.lin(A[self.tfree][:,self.tfree],-(A[:,self.DT]@th[self.DT])[self.tfree]+rhs[self.tfree])
        return self.objectives(th,st,pts,re),self.dp(st,pts)

def analyse(folder,check=True,h=0.02):
    t0=time.perf_counter();pr=Problem(folder);nb=len(pr.blocks);out=dict(folder=folder,layout=pr.layout,Re=pr.re,blocks=pr.blocks)
    base=pr.objectives(pr.theta,pr.state,pr.mesh0.p,pr.re);dp0=pr.dp(pr.state,pr.mesh0.p)
    out.update(theta_mean=base[0],theta_peak=base[1],dp=dp0)
    rows={}
    for k in range(nb):
        e=np.zeros(nb);e[k]=1;dJ,ddp,res=pr.tangent(dshift=e);rows[f'block{k}']=(dJ,ddp)
    dJre,ddpre,res=pr.tangent(dre=1.0)
    out['flow_residual_at_base']=res
    # P = Re^3 dp flow*, flow* = 2 (fixed by inlet)
    dPdRe=3*pr.re**2*dp0*2+pr.re**3*2*ddpre
    sens={}
    for name,(dJ,ddp) in list(rows.items())+[('both_blocks',(sum(r[0] for r in rows.values()),sum(r[1] for r in rows.values())))]:
        dP=pr.re**3*2*ddp
        sens[name]=dict(dmean_ds_fixedRe=dJ[0],dpeak_ds_fixedRe=dJ[1],ddp_ds=ddp,
                        dmean_ds_fixedPower=dJ[0]-dJre[0]*dP/dPdRe,dpeak_ds_fixedPower=dJ[1]-dJre[1]*dP/dPdRe,
                        dRe_ds_fixedPower=-dP/dPdRe)
    out['sensitivity']=sens;out['dRe']=dict(dmean=dJre[0],dpeak=dJre[1],ddp=ddpre,dPdRe=dPdRe)
    out['tangent_seconds']=time.perf_counter()-t0;out['linear_solver_stats']=dict(pr.lin.stats)
    if check:
        t1=time.perf_counter();e=np.ones(nb)
        jp,dpp=pr.resolve(h*e);jm,dpm=pr.resolve(-h*e)
        out['bruteforce_both_blocks']=dict(h=h,dmean=(jp[0]-jm[0])/(2*h),dpeak=(jp[1]-jm[1])/(2*h),ddp=(dpp-dpm)/(2*h),
              rel_err_mean=sens['both_blocks']['dmean_ds_fixedRe']/((jp[0]-jm[0])/(2*h))-1,
              rel_err_dp=sens['both_blocks']['ddp_ds']/((dpp-dpm)/(2*h))-1)
        jp,_=pr.resolve(np.zeros(nb),pr.re*(1+1e-3));jm,_=pr.resolve(np.zeros(nb),pr.re*(1-1e-3))
        fd=(jp[0]-jm[0])/(2e-3*pr.re);out['bruteforce_Re']=dict(dmean=fd,rel_err=dJre[0]/fd-1)
        out['bruteforce_seconds']=time.perf_counter()-t1
    return out

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('folders',nargs='+');ap.add_argument('--no-check',action='store_true');ap.add_argument('--h',type=float,default=0.02);ap.add_argument('--tag',default='')
    a=ap.parse_args()
    res=[analyse(f,check=not a.no_check,h=a.h) for f in a.folders]
    OUT=ROOT/'results/shape_sensitivity';OUT.mkdir(parents=True,exist_ok=True)
    for r in res:
        (OUT/f"{r['layout']}_sensitivity{a.tag}.json").write_text(json.dumps(r,indent=1,default=float)+'\n')
        print(json.dumps(r,indent=1,default=float),flush=True)
