"""First local fixed-power/fixed-total-heating placement comparison.

P_hat=Re^3 * pressure_drop_star * flow_star holds L,rho,nu fixed.
The thermal solution uses theta_Q=k_fluid*(T-Tin)/Q_per_depth.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
LAYOUTS=['straight','I','upstream','central','downstream']


def pressure_drop(path):
    a=np.load(path/'fields.npz');xy=a['points'];p=a['pressure'];means=[]
    for x in [0,25]:
        idx=np.flatnonzero(np.isclose(xy[0],x));idx=idx[np.argsort(xy[1,idx])]
        means.append(float(np.trapezoid(p[idx],xy[1,idx])/2))
    return means[0]-means[1]


def run_case(layout,re,nx,ny,base,initial=None):
    out=base/f'{layout}_{nx}x{ny}_re{re:.7f}'
    if not (out/'summary.json').exists():
        out.mkdir(parents=True,exist_ok=True)
        cmd=[sys.executable,str(ROOT/'src/fem_reference_solver.py'),
             '--layout',layout,'--nx',str(nx),'--ny',str(ny),'--re',str(re),
             '--thermal-order','2','--inlet-profile','parabolic','--graded-transitions',
             '--streamline-length','area','--heating','fixed-total-heat','--out',str(out)]
        if layout=='straight':cmd+=['--exact-straight']
        elif initial:cmd+=['--initial-state',str(initial/'fields.npz')]
        with (out/'solver.log').open('w') as f:subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
    s=json.loads((out/'summary.json').read_text())
    assert s['inlet_profile']=='parabolic' and s['heating']=='fixed-total-heat'
    assert s['mass_imbalance_relative']<1e-8 and s['energy_imbalance_relative']<1e-7
    assert s['momentum_residual']<1e-8 and s['thermal_free_residual']<1e-10
    # P2G quadrature on graded facets accumulates roundoff at about 1e-10.
    assert abs(s['wall_heat_reaction']*s['Re']*s['Pr']-1)<1e-8
    s['delta_p_star']=pressure_drop(out)
    s['power_hat']=s['Re']**3*s['delta_p_star']*s['inlet_flow']
    s['source_folder']=str(out.relative_to(ROOT))
    print(f"{layout} {nx}x{ny} Re={re:.5f} P_hat={s['power_hat']:.5g} theta_wall_max={s['heated_wall_theta_max']:.7f}",flush=True)
    return s,out


def match(layout,nx,ny,target,base,initial,seed=None):
    if layout=='straight':
        s,p=run_case(layout,np.sqrt(target/150),nx,ny,base,initial)
        s['power_error_percent']=100*(s['power_hat']/target-1)
        return s,p
    trial=seed if seed is not None else np.sqrt(target/300)
    samples=[]
    for attempt in range(9):
        s,p=run_case(layout,trial,nx,ny,base,initial)
        error=100*(s['power_hat']/target-1)
        if abs(error)<.3:
            s['power_error_percent']=error
            return s,p
        samples.append((trial,s['power_hat']))
        samples.sort()
        initial=p
        if len(samples)==1:
            trial*= (target/s['power_hat'])**.42
        else:
            lower=[a for a in samples if a[1]<target];upper=[a for a in samples if a[1]>target]
            if lower and upper:
                lo=lower[-1];hi=upper[0]
            else:
                lo,hi=samples[-2:]
            exponent=np.log(hi[1]/lo[1])/np.log(hi[0]/lo[0])
            trial=lo[0]*(target/lo[1])**(1/exponent)
            if lower and upper:trial=float(np.clip(trial,lo[0]+.02*(hi[0]-lo[0]),hi[0]-.02*(hi[0]-lo[0])))
        if not 5<=trial<=400:raise RuntimeError('Requested power outside locally checked Reynolds range')
    raise RuntimeError('Power matching did not converge')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--power',type=float,default=6e6)
    parser.add_argument('--grids',default='200x32,400x64')
    parser.add_argument('--layouts',default=','.join(LAYOUTS))
    parser.add_argument('--report-dir',type=Path,default=ROOT/'results/placement_extension')
    args=parser.parse_args();base=ROOT/'runs/placement_extension';base.mkdir(exist_ok=True)
    results=[];previous={}
    for spec in args.grids.split(','):
        nx,ny=map(int,spec.split('x'))
        for c in args.layouts.split(','):
            seed=previous[c][0]['Re'] if c in previous else None
            initial=previous[c][1] if c in previous else ROOT/'runs/fem_final_parabolic_I_re250_600x96'
            s,path=match(c,nx,ny,args.power,base,initial,seed)
            results.append(s);previous[c]=(s,path)
            status={'assumptions_file':'cases/project_assumptions.json','target_power_hat':args.power,
                    'power_tolerance_percent':.3,'results':results,'GPU_runs':False}
            out=args.report_dir;out.mkdir(parents=True,exist_ok=True)
            destination=out/'run_manifest.json'
            temporary=out/'run_manifest.tmp'
            temporary.write_text(json.dumps(status,indent=2)+'\n')
            temporary.replace(destination)

if __name__=='__main__':main()
