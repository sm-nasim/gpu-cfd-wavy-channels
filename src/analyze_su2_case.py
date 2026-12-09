"""Audit SU2 CSV output without substituting a built-in HTC for paper Nu."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def analyze(folder):
    meta=json.loads((folder/'metadata.json').read_text())
    f=folder/'restart.csv'
    if (folder/'full_restart.csv').exists():
        f=folder/'full_restart.csv'
    if (folder/'polished_restart.csv').exists():
        f=folder/'polished_restart.csv'
    a=np.genfromtxt(f, delimiter=',', names=True)
    a=a[np.argsort(a['PointID'])]
    nx,ny=meta['nx'],meta['ny']
    shape=(nx+1,ny+1)
    fields={name:a[name].reshape(shape) for name in a.dtype.names if name != 'PointID'}
    x,y,u,v,p=[fields[n] for n in ['x','y','Velocity_x','Velocity_y','Pressure']]
    if 'Temperature' not in fields:
        raise ValueError('Run with WRT_RESTART_COMPACT=NO to export temperature and wall flux.')
    t=fields['Temperature']
    # Older diagnostic cases used a 1K inlet; later cases use SU2's enthalpy reference.
    tin=298.15 if '298.15' in meta['units'] else 1.0
    theta=t-tin
    trap=np.trapezoid
    mass_in=trap(u[0], y[0])
    mass_out=trap(u[-1],y[-1])
    thermal_in=trap(u[0]*theta[0],y[0])
    thermal_out=trap(u[-1]*theta[-1],y[-1])
    pressure_in=trap(p[0],y[0])/(y[0,-1]-y[0,0])
    pressure_out=trap(p[-1],y[-1])/(y[-1,-1]-y[-1,0])
    heated=(x[:,0]>=1-1e-10)&(x[:,0]<=20+1e-10)
    q=[]
    nu_x=[]
    lengths=[]
    # SU2 CHeatSolver uses positive wall-to-fluid flux; CIncNSSolver uses negative.
    flux_sign=1 if meta.get('thermal_formulation','').startswith('weakly') else -1
    for j in [0,-1]:
        xx=x[heated,j]; yy=y[heated,j]
        s=np.r_[0,np.cumsum(np.hypot(np.diff(xx),np.diff(yy)))]
        inward=flux_sign*fields['Heat_Flux'][heated,j]
        q.append(float(trap(inward,s)))
        nu_x.append(float(trap(inward,xx)*meta['Re_half_height']*meta['Pr']/19))
        lengths.append(float(s[-1]))
    total_heat=sum(q)
    k=1/(meta['Re_half_height']*meta['Pr'])
    inlet_grad=(theta[1]-theta[0])/(x[1]-x[0])
    # Positive value denotes heat leaving upstream by diffusion.
    inlet_diffusion=k*trap(inlet_grad,y[0])
    out_grad=(theta[-1]-theta[-2])/(x[-1]-x[-2])
    outlet_diffusion=-k*trap(out_grad,y[-1])
    history_name='export_history.csv' if (folder/'export_history.csv').exists() else 'history.csv'
    if (folder/'polished_history.csv').exists():
        history_name='polished_history.csv'
    with (folder/history_name).open() as hf:
        hist=list(csv.DictReader(hf))
    last={k.strip().strip('"'):float(v) for k,v in hist[-1].items()}
    rms={k:v for k,v in last.items() if k.startswith('rms[')}
    report={
        'status': 'DIAGNOSTIC ONLY; not a validation pass',
        'layout':meta['layout'], 'Re_half_height':meta['Re_half_height'],
        'analyzed_solution_file':f.name, 'analyzed_history_file':history_name,
        'nx':nx,'ny':ny,'iterations_last_index':last['Inner_Iter'],
        'last_log10_residuals':rms,
        'residual_target_met':all(val < -9 for val in rms.values()),
        'mass_in_trapezoid':float(mass_in), 'mass_out_trapezoid':float(mass_out),
        'mass_imbalance_relative_trapezoid':float(abs(mass_out-mass_in)/abs(mass_in)),
        'intended_inlet_flow':2.0,
        'inlet_flow_deviation_relative':float(abs(mass_in/2-1)),
        'delta_p_area_averaged':float(pressure_in-pressure_out),
        'wall_heat_input_surface_quadrature':float(total_heat),
        'wall_heat_input_solver_history':float(flux_sign*last['HF']),
        'outlet_minus_inlet_advective_heat':float(thermal_out-thermal_in),
        'inlet_diffusion_estimate':float(inlet_diffusion),
        'outlet_diffusion_estimate':float(outlet_diffusion),
        'energy_imbalance_relative_surface_quadrature':float(abs(total_heat-(thermal_out-thermal_in)-inlet_diffusion-outlet_diffusion)/abs(total_heat)),
        'energy_imbalance_relative_solver_heat':float(abs(flux_sign*last['HF']-(thermal_out-thermal_in)-inlet_diffusion-outlet_diffusion)/abs(last['HF'])),
        'theta_min':float(theta.min()), 'theta_max':float(theta.max()),
        'paper_Nu_projected_length_normalization':float(total_heat/k/38),
        'Nu_arc_length_normalization':float(total_heat/k/sum(lengths)),
        'Nu_x_integration_diagnostic':float(np.mean(nu_x)),
        'Nu_projected_from_solver_heat_total':float(flux_sign*last['HF']/k/38),
        'wall_heat_top_bottom_relative_difference':float(abs(q[0]-q[1])/max(abs(q[0]),abs(q[1]))),
        'interpretation': 'Paper Eq.11 states ds integral with l=19. Arc- and x-based alternatives are reported explicitly. No normalization is selected to force agreement.',
    }
    if meta['layout']=='I' and meta['Re_half_height']==250 and meta['alpha']==.4:
        target=5.2577
        report['published_finest_grid_Nu']=target
        report['paper_projected_Nu_discrepancy_percent']=abs(report['paper_Nu_projected_length_normalization']/target-1)*100
        report['alternative_arc_Nu_discrepancy_percent']=abs(report['Nu_arc_length_normalization']/target-1)*100
    (folder/'analysis.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path)
    print(json.dumps(analyze(p.parse_args().folder),indent=2))
