"""Independent Taylor-Hood steady incompressible FEM + thermal transport.

scikit-fem assembles P2 velocity/P1 pressure. Newton iterations solve the
steady momentum equations, with continuation in Reynolds number. Temperature
is P1 or P2, with optional consistent streamline stabilization. Conservative
and advective thermal forms and two viscous forms support discrepancy audits.
All equations use the paper's L, Uin and Tw-Tin scales, without fitted inputs.
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
from scipy.sparse import bmat
from scipy.sparse.linalg import spsolve
from skfem import MeshTri, Basis, FacetBasis, ElementTriP1, ElementTriP2, ElementTriP2G, ElementVector, BilinearForm, Functional, asm, condense, solve
from skfem.helpers import dot, ddot, grad, div
from prepare_su2_case import WAVES


@BilinearForm
def viscosity(u,v,w):
    gu=grad(u)
    return ddot(gu+np.swapaxes(gu,0,1) if w.symmetric else gu,grad(v))


@BilinearForm
def continuity(u,q,w):
    return -q*div(u)


@BilinearForm
def convection(u,v,w):
    return dot(np.einsum('ij...,j...->i...',grad(u),w.velocity),v)


@BilinearForm
def newton_part(u,v,w):
    return dot(np.einsum('ij...,j...->i...',w.velocity.grad,u),v)


@BilinearForm
def thermal(t,v,w):
    adv_t=dot(w.velocity,grad(t))
    adv_v=dot(w.velocity,grad(v))
    # Conservative weak form; open-outlet advective term is assembled separately.
    result=w.k*dot(grad(t),grad(v))
    result+=-t*adv_v if w.conservative else adv_t*v
    if w.stabilize:
        speed=np.sqrt(dot(w.velocity,w.velocity)+1e-24)
        h=w.streamline_h if w.directional else w.h
        pe=speed*h/(2*w.k)
        xi=np.where(pe<1e-3,pe/3,1/np.tanh(pe)-1/pe)
        tau=h/(2*speed)*xi
        lap_t=0 if t.hess is None else t.hess[0,0]+t.hess[1,1]
        result+=tau*adv_v*(adv_t+(t*div(w.velocity) if w.conservative else 0)-w.k*lap_t)
    return result


@BilinearForm
def thermal_outlet(t,v,w):
    return dot(w.velocity,w.n)*t*v


@Functional
def flow_rate(w):
    return dot(w.velocity,w.n)


@Functional
def heat_advection(w):
    return dot(w.velocity,w.n)*w.temperature


@Functional
def wall_gradient(w):
    return dot(w.temperature.grad,w.n)


@Functional
def boundary_length(w):
    return np.ones_like(w.x[0])


@Functional
def boundary_temperature(w):
    return w.temperature


from skfem import LinearForm


@LinearForm
def unit_boundary_load(v,w):
    return v


@Functional
def divergence_squared(w):
    return div(w.velocity)**2


def build_mesh(layout,nx,ny,alpha,cluster,graded=False):
    # Heat and wave transitions explicitly occur at mesh vertices.
    base=np.linspace(0,25,nx+1)
    transitions=[0,1,20,25]+[v for pair in WAVES[layout] for v in pair]
    extra=[]
    if graded:
        for centre in [1,20]:
            for delta in .5**np.arange(1,9):
                extra.extend([centre-delta,centre+delta])
    x=np.unique(np.round(np.r_[base,transitions,extra],12))
    eta=np.tanh(cluster*np.linspace(-1,1,ny+1))/np.tanh(cluster)
    original=MeshTri.init_tensor(x,eta)
    boundary={
        'inlet':original.facets_satisfying(lambda X:np.isclose(X[0],0)),
        'outlet':original.facets_satisfying(lambda X:np.isclose(X[0],25)),
        'upper':original.facets_satisfying(lambda X:np.isclose(X[1],1)),
        'lower':original.facets_satisfying(lambda X:np.isclose(X[1],-1)),
    }
    points=original.p.copy()
    h=np.ones(points.shape[1])
    for a,b in WAVES[layout]:
        use=(points[0]>=a-1e-10)&(points[0]<=b+1e-10)
        h[use]=1+alpha*np.sin(np.pi*(points[0,use]-a))
    points[1]*=h
    mesh=MeshTri(points,original.t).with_boundaries(boundary)
    walls=np.r_[boundary['upper'],boundary['lower']]
    midx=mesh.p[0,mesh.facets[:,walls]].mean(axis=0)
    boundary['hot']=walls[(midx>=1-1e-10)&(midx<=20+1e-10)]
    boundary['walls']=walls
    mesh=mesh.with_boundaries(boundary)
    return mesh


def structured_transfer(old,mesh,uv,pb):
    """Barycentric P2/P1 transfer using the saved tensor-grid topology.

    Restricts element searches to the containing column and nearby rows,
    avoiding an unbounded global search at points on a polygon boundary.
    """
    points=old['points'];tri=old['triangles']
    ox=np.unique(points[0]);oh=np.array([points[1,points[0]==v].max() for v in ox])
    eta=points[1]/np.interp(points[0],ox,oh)
    oe=np.unique(np.round(eta,12));nxc=len(ox)-1;nyc=len(oe)-1
    centx=points[0,tri].mean(axis=0);cente=eta[tri].mean(axis=0)
    ix=np.searchsorted(ox,centx,side='right')-1
    iy=np.searchsorted(oe,cente,side='right')-1
    keys=ix*nyc+iy
    assert np.array_equal(np.sort(keys),np.repeat(np.arange(nxc*nyc),2))
    lookup=np.argsort(keys,kind='stable').reshape(nxc,nyc,2)
    om=MeshTri(points,tri);ob=Basis(om,ElementTriP2())
    xx=np.unique(mesh.p[0]);hh=np.array([mesh.p[1,mesh.p[0]==v].max() for v in xx])
    def weights(query):
        query=query.copy()
        query[1]*=np.interp(query[0],ox,oh)/np.interp(query[0],xx,hh)
        query[1]*=(1-1e-11)
        qi=np.clip(np.searchsorted(ox,query[0],side='right')-1,0,nxc-1)
        qe=query[1]/np.interp(query[0],ox,oh)
        qj=np.clip(np.searchsorted(oe,qe,side='right')-1,0,nyc-1)
        ids=np.full(query.shape[1],-1,dtype=int);lam=np.zeros((3,query.shape[1]))
        for shift in [0,-1,1]:
            for side in [0,1]:
                todo=np.flatnonzero(ids<0)
                if not len(todo): break
                jj=np.clip(qj[todo]+shift,0,nyc-1)
                cand=lookup[qi[todo],jj,side]
                p0,p1,p2=[points[:,tri[k,cand]] for k in range(3)]
                d1=p1-p0;d2=p2-p0;r=query[:,todo]-p0
                det=d1[0]*d2[1]-d2[0]*d1[1]
                l1=(r[0]*d2[1]-r[1]*d2[0])/det
                l2=(d1[0]*r[1]-d1[1]*r[0])/det
                ll=np.array([1-l1-l2,l1,l2]);inside=ll.min(axis=0)>-1e-8
                ids[todo[inside]]=cand[inside];lam[:,todo[inside]]=ll[:,inside]
        if np.any(ids<0): raise ValueError('Initial-state transfer found points outside old mesh')
        return ids,lam
    state=np.zeros(uv.N+pb.N)
    idx=uv.split_indices()[0];cells,ll=weights(uv.doflocs[:,idx])
    l0,l1,l2=ll
    shape=np.array([l0*(2*l0-1),l1*(2*l1-1),l2*(2*l2-1),4*l0*l1,4*l1*l2,4*l0*l2])
    for component,idx in enumerate(uv.split_indices()):
        coef=old['velocity_coefficients'][component::2]
        state[idx]=np.sum(shape*coef[ob.element_dofs[:,cells]],axis=0)
    cells,ll=weights(pb.doflocs)
    state[uv.N:]=np.sum(ll*old['pressure'][tri[:,cells]],axis=0)
    return state


def run(args):
    started=time.perf_counter()
    args.out.mkdir(parents=True,exist_ok=True)
    mesh=build_mesh(args.layout,args.nx,args.ny,args.alpha,args.cluster,args.graded_transitions)
    uv=Basis(mesh,ElementVector(ElementTriP2()),intorder=5)
    pb=Basis(mesh,ElementTriP1(),intorder=5)
    lap=asm(viscosity,uv,symmetric=args.viscous_form=='symmetric')
    b=asm(continuity,uv,pb)
    n=uv.N+pb.N
    D=uv.get_dofs(['walls','inlet']).all()
    state=np.zeros(n)
    inlet_u=uv.get_dofs('inlet').all('u^1')
    state[inlet_u]=1 if args.inlet_profile=='uniform' else 1.5*(1-uv.doflocs[1,inlet_u]**2)
    state[uv.get_dofs('walls').all()]=0
    free=np.setdiff1d(np.arange(n),D)
    history=[]
    flow_metrics = {'backend': args.flow_backend, 'linear_solves': 0, 'linear_seconds': 0.}
    direct = spsolve
    if args.flow_backend == 'cuda':
        from cuda_direct_solver import solve_cuda_direct
        direct = solve_cuda_direct
    elif args.flow_backend == 'cuda-reuse':
        from cuda_direct_solver import CudaReuseSolver
        direct = CudaReuseSolver()
        flow_metrics['analysis_reuse'] = direct.stats

    def solve_flow(matrix, rhs):
        solve_started = time.perf_counter()
        solution = direct(matrix, rhs)
        flow_metrics['linear_solves'] += 1
        flow_metrics['linear_seconds'] += time.perf_counter() - solve_started
        return solution

    prescribed=state.copy()
    if args.initial_state:
        print('Interpolating initial state in bounded batches',flush=True)
        old=np.load(args.initial_state)
        om=MeshTri(old['points'],old['triangles'])
        ob=Basis(om,ElementTriP2())
        op=Basis(om,ElementTriP1())
        ox=np.unique(om.p[0]);oh=np.array([om.p[1,om.p[0]==v].max() for v in ox])
        xx=np.unique(mesh.p[0]);hh=np.array([mesh.p[1,mesh.p[0]==v].max() for v in xx])
        def mapped(points):
            pp=points.copy()
            pp[1]*=np.interp(pp[0],ox,oh)/np.interp(pp[0],xx,hh)
            pp[1]*=(1-1e-10)
            return pp
        if np.array_equal(om.p,mesh.p) and np.array_equal(om.t,mesh.t):
            state[:uv.N]=old['velocity_coefficients']
            state[uv.N:]=old['pressure']
        else:
            state=structured_transfer(old,mesh,uv,pb)
        state[D]=prescribed[D]
        print('Initial state interpolation complete',flush=True)
    levels=sorted(set([min(r,args.re) for r in [5,25,50,100,150,200,250,400]]+[args.re]))
    if args.initial_state and not args.sweep:
        levels=[args.re]
    snapshots={}
    for re in levels:
        stokes=bmat([[lap/re,b.T],[b,None]],format='csr')
        if args.exact_straight:
            if args.layout!='straight' or args.inlet_profile!='parabolic':
                raise ValueError('Exact Poiseuille baseline requires a straight channel and parabolic inlet')
            state[:uv.N]=0
            ux=uv.split_indices()[0]
            state[ux]=1.5*(1-uv.doflocs[1,ux]**2)
            state[uv.N:]=3*(25-pb.doflocs[0])/re
        elif re==levels[0] and not args.initial_state:
            state=solve(*condense(stokes,np.zeros(n),x=state,D=D), solver=solve_flow)
        for iteration in range(args.max_newton):
            velocity=uv.interpolate(state[:uv.N])
            c=asm(convection,uv,velocity=velocity)
            residual=stokes@state
            residual[:uv.N]+=c@state[:uv.N]
            norm=float(np.linalg.norm(residual[free]))
            if norm<args.tolerance:
                history.append({'Re':re,'iteration':iteration,'residual':norm,'step':0})
                print(f'Re={re:g} converged in {iteration} steps; residual={norm:.3e}',flush=True)
                break
            jac_extra=asm(newton_part,uv,velocity=velocity)
            jac=bmat([[lap/re+c+jac_extra,b.T],[b,None]],format='csr')
            delta=np.zeros(n)
            delta[free]=solve_flow(jac[free][:,free],-residual[free])
            step=1.
            for _ in range(10):
                trial=state+step*delta
                cc=asm(convection,uv,velocity=uv.interpolate(trial[:uv.N]))
                rr=stokes@trial
                rr[:uv.N]+=cc@trial[:uv.N]
                new_norm=float(np.linalg.norm(rr[free]))
                if new_norm<norm:
                    break
                step*=.5
            state=trial
            history.append({'Re':re,'iteration':iteration,'residual':norm,'new_residual':new_norm,'step':step})
            print(f'Re={re:g} Newton {iteration}: {norm:.3e} -> {new_norm:.3e}, step={step:g}',flush=True)
        else:
            raise RuntimeError(f'Newton did not converge at Re={re}')
        snapshots[re]=state.copy()
    flow_metrics['wall_seconds'] = time.perf_counter() - started
    for re,case_state in (snapshots.items() if args.sweep else [(args.re,state)]):
        case_args=argparse.Namespace(**vars(args))
        case_args.re=re
        case_args.flow_solver_metrics = flow_metrics
        if args.sweep:
            case_args.out=args.out/f're_{re:g}'
            case_args.out.mkdir(parents=True,exist_ok=True)
        finish(case_args,mesh,uv,pb,case_state,[h for h in history if h['Re']==re],started)


def finish(args,mesh,uv,pb,state,history,started):
    thermal_started = time.perf_counter()
    k=1/(args.re*6.93)
    tb=Basis(mesh,ElementTriP1() if args.thermal_order==1 else ElementTriP2G(),intorder=5)
    velocity=uv.interpolate(state[:uv.N])
    speed=np.sqrt(dot(velocity,velocity)+1e-24)
    denom=sum(np.abs(dot(velocity,shape[0].grad)) for shape in tb.basis)
    streamline_h=2*speed/(denom+1e-24)
    A=asm(thermal,tb,velocity=velocity,k=k,stabilize=args.supg=='streamline',
          directional=args.streamline_length=='directional',streamline_h=streamline_h,
          conservative=args.thermal_form=='conservative')
    tf=FacetBasis(mesh,tb.elem,facets=mesh.boundaries['outlet'],intorder=5)
    uf=FacetBasis(mesh,uv.elem,facets=mesh.boundaries['outlet'],intorder=5)
    if args.thermal_form=='conservative':
        A+=asm(thermal_outlet,tf,velocity=uf.interpolate(state[:uv.N]))
    hotf=FacetBasis(mesh,tb.elem,facets=mesh.boundaries['hot'],intorder=5)
    hot_length=float(asm(boundary_length,hotf))
    fixed_heat=args.heating=='fixed-total-heat'
    DT=tb.get_dofs('inlet').all() if fixed_heat else tb.get_dofs(['hot','inlet']).all()
    rhs=k/hot_length*asm(unit_boundary_load,hotf) if fixed_heat else np.zeros(tb.N)
    temperature=np.zeros(tb.N)
    if not fixed_heat:
        temperature[tb.get_dofs('hot').all()]=1
    temperature[tb.get_dofs('inlet').all()]=0
    thermal_backend_metrics=None
    if args.export_thermal_system:
        from scipy.sparse import save_npz
        reduced,load,known,free_indices=condense(A,rhs,x=temperature,D=DT)
        export=args.out/'thermal_system';export.mkdir(exist_ok=True)
        save_npz(export/'matrix.npz',reduced.tocsr())
        np.savez_compressed(export/'vectors.npz',rhs=load,known=known,free_indices=free_indices)
        (export/'metadata.json').write_text(json.dumps({
            'layout':args.layout,'Re':args.re,'Pr':6.93,'alpha':args.alpha,
            'heating':args.heating,'thermal_order':args.thermal_order,
            'source_folder':str(args.out),'n':reduced.shape[0],'nnz':reduced.nnz},indent=2)+'\n')
    if args.thermal_backend=='metal':
        from metal_thermal_solver import solve_metal
        reduced,load,temperature,free_thermal=condense(A,rhs,x=temperature,D=DT)
        temperature[free_thermal],thermal_backend_metrics=solve_metal(reduced,load,args.out)
    elif args.thermal_backend == 'cuda':
        from cuda_direct_solver import solve_cuda_direct
        temperature=solve(*condense(A,rhs,x=temperature,D=DT), solver=solve_cuda_direct)
    else:
        temperature=solve(*condense(A,rhs,x=temperature,D=DT))
    thermal_wall_seconds = time.perf_counter() - thermal_started
    reaction=A@temperature-rhs
    heat=float(rhs.sum()) if fixed_heat else float(reaction[tb.get_dofs('hot').all()].sum())
    inlet_reaction=float(reaction[tb.get_dofs('inlet').all()].sum())
    flux_grad=float(asm(wall_gradient,hotf,temperature=hotf.interpolate(temperature)))
    wall_mean=float(asm(boundary_temperature,hotf,temperature=hotf.interpolate(temperature)))/hot_length
    wall_max=float(temperature[tb.get_dofs('hot').all()].max())
    if args.thermal_order==2:
        facets=mesh.boundaries['hot']
        end=temperature[tb.nodal_dofs[0,mesh.facets[:,facets]]]
        mid=temperature[tb.facet_dofs[0,facets]]
        aa=2*(end[0]+end[1]-2*mid);bb=4*mid-3*end[0]-end[1]
        ss=np.divide(-bb,2*aa,out=np.full_like(aa,-1),where=abs(aa)>1e-20)
        valid=(ss>0)&(ss<1)
        if valid.any():
            wall_max=max(wall_max,float((aa[valid]*ss[valid]**2+bb[valid]*ss[valid]+end[0,valid]).max()))
    rates={}
    for name in ['inlet','outlet']:
        fb=FacetBasis(mesh,uv.elem,facets=mesh.boundaries[name],intorder=5)
        rates[name]=float(asm(flow_rate,fb,velocity=fb.interpolate(state[:uv.N])))
    hout=float(asm(heat_advection,tf,velocity=uf.interpolate(state[:uv.N]),temperature=tf.interpolate(temperature)))
    divnorm=float(np.sqrt(asm(divergence_squared,uv,velocity=uv.interpolate(state[:uv.N]))))
    thermal_free=np.setdiff1d(np.arange(tb.N),DT)
    summary={
        'status':'diagnostic; acceptance requires independent comparison and mesh checks',
        'solver':'scikit-fem Taylor-Hood Newton + conservative thermal FEM',
        'layout':args.layout,'Re':args.re,'Pr':6.93,'alpha':args.alpha,'inlet_profile':args.inlet_profile,
        'thermal_form':args.thermal_form,'viscous_form':args.viscous_form,
        'heating':args.heating,
        'thermal_backend':args.thermal_backend,'thermal_backend_metrics':thermal_backend_metrics,
        'thermal_wall_seconds': thermal_wall_seconds,
        'flow_solver_metrics': getattr(args, 'flow_solver_metrics', None),
        'temperature_scale':'k_fluid*(T-Tin)/Q_per_depth' if fixed_heat else '(T-Tin)/(Tw-Tin)',
        'heated_arclength':hot_length,'heated_wall_theta_mean':wall_mean,'heated_wall_theta_max':wall_max,
        'flow_source':'exact Poiseuille benchmark' if args.exact_straight else 'Taylor-Hood Newton solve',
        'nx_requested':args.nx,'ny':args.ny,'cluster':args.cluster,'thermal_order':args.thermal_order,'stabilization':args.supg,'streamline_length':args.streamline_length,'graded_heating_transitions':args.graded_transitions,
        'triangles':int(mesh.nelements),'velocity_dofs':int(uv.N),'pressure_dofs':int(pb.N),'temperature_dofs':int(tb.N),
        'momentum_residual':history[-1]['residual'],
        'thermal_free_residual':float(np.linalg.norm(reaction[thermal_free])),
        'inlet_flow':-rates['inlet'],'outlet_flow':rates['outlet'],
        'mass_imbalance_relative':abs(rates['inlet']+rates['outlet'])/abs(rates['inlet']),
        'divergence_L2':divnorm,'theta_min':float(temperature.min()),'theta_max':float(temperature.max()),
        'wall_heat_reaction':heat,'inlet_thermal_reaction':inlet_reaction,'outlet_advective_heat':hout,
        'energy_imbalance_relative':abs(heat+inlet_reaction-hout)/abs(heat),
        'Nu_projected_reaction':None if fixed_heat else heat/k/38,
        'Nu_projected_boundary_gradient':None if fixed_heat else flux_grad/38,
        'integrated_wall_normal_temperature_gradient':flux_grad,
        'runtime_seconds':time.perf_counter()-started,
    }
    (args.out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (args.out/'newton_history.json').write_text(json.dumps(history,indent=2)+'\n')
    # Mesh vertices, raw coefficients and dof locations are retained for reproduction.
    vp=state[uv.nodal_dofs]
    t_vertices=temperature[tb.nodal_dofs[0]]
    np.savez_compressed(args.out/'fields.npz',points=mesh.p,triangles=mesh.t,velocity=vp,theta=t_vertices,
                        velocity_coefficients=state[:uv.N],pressure=state[uv.N:],temperature_coefficients=temperature,
                        velocity_doflocs=uv.doflocs,temperature_doflocs=tb.doflocs)
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--layout',choices=list(WAVES),default='I')
    p.add_argument('--nx',type=int,default=100)
    p.add_argument('--ny',type=int,default=16)
    p.add_argument('--re',type=float,default=250)
    p.add_argument('--alpha',type=float,default=.4)
    p.add_argument('--cluster',type=float,default=1.8)
    p.add_argument('--thermal-order',type=int,choices=[1,2],default=1)
    p.add_argument('--inlet-profile',choices=['uniform','parabolic'],default='uniform')
    p.add_argument('--thermal-form',choices=['conservative','advective'],default='conservative')
    p.add_argument('--heating',choices=['isothermal','fixed-total-heat'],default='isothermal')
    p.add_argument('--flow-backend',choices=['scipy','cuda','cuda-reuse'],default='scipy')
    p.add_argument('--thermal-backend',choices=['scipy','metal','cuda'],default='scipy')
    p.add_argument('--export-thermal-system',action='store_true')
    p.add_argument('--viscous-form',choices=['laplacian','symmetric'],default='laplacian')
    p.add_argument('--supg',choices=['none','streamline'],default='streamline')
    p.add_argument('--initial-state',type=Path)
    p.add_argument('--sweep',action='store_true')
    p.add_argument('--graded-transitions',action='store_true')
    p.add_argument('--streamline-length',choices=['area','directional'],default='directional')
    p.add_argument('--exact-straight',action='store_true')
    p.add_argument('--max-newton',type=int,default=30)
    p.add_argument('--tolerance',type=float,default=1e-9)
    p.add_argument('--out',type=Path,required=True)
    run(p.parse_args())
