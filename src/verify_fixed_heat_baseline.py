"""Independent finite-volume thermal check for fixed-total-heating extension."""
import json,os
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
ROOT=Path(__file__).resolve().parents[1]


def solve_fv(nx,ny,re=200):
    dx=25/nx;dy=2/ny;k=1/(re*6.93)
    x=(np.arange(nx)+.5)*dx;y=-1+(np.arange(ny)+.5)*dy
    u=1.5*(1-y*y);hot=(x>=1)&(x<20)
    rows=[];cols=[];vals=[];rhs=np.zeros(nx*ny)
    for i in range(nx):
        for j in range(ny):
            p=i*ny+j;diag=u[j]*dy
            if i:rows.append(p);cols.append(p-ny);vals.append(-u[j]*dy)
            for di in [-1,1]:
                ii=i+di
                if 0<=ii<nx:
                    c=k*dy/dx;diag+=c;rows.append(p);cols.append(ii*ny+j);vals.append(-c)
                elif ii<0:diag+=2*k*dy/dx
            for dj in [-1,1]:
                jj=j+dj
                if 0<=jj<ny:
                    c=k*dx/dy;diag+=c;rows.append(p);cols.append(i*ny+jj);vals.append(-c)
                elif hot[i]:rhs[p]+=k*dx/38
            rows.append(p);cols.append(p);vals.append(diag)
    a=coo_matrix((vals,(rows,cols)),shape=(nx*ny,nx*ny)).tocsr()
    tt=spsolve(a,rhs).reshape(nx,ny)
    # Neumann wall gradient determines the half-cell wall reconstruction.
    wall=tt[hot,-1]+dy/(2*38)
    loss=np.sum(tt[0])*2*k*dy/dx;out=np.sum(u*tt[-1])*dy
    return {'nx':nx,'ny':ny,'Re':re,'peak_wall_theta_Q':float(wall.max()),
            'energy_imbalance_relative':float(abs(rhs.sum()-loss-out)/rhs.sum()),
            'minimum_cell_theta':float(tt.min())}


def main():
    values=[solve_fv(nx,ny) for nx,ny in [(500,100),(1000,200)]]
    m=json.loads((ROOT/'results/placement_extension/run_manifest.json').read_text())
    fem=max([r for r in m['results'] if r['layout']=='straight'],key=lambda r:r['nx_requested'])
    error=100*abs(values[-1]['peak_wall_theta_Q']/fem['heated_wall_theta_max']-1)
    report={'scope':'Independent thermal-method check, straight fixed-total-heat baseline only; not paper validation',
            'method':'Cell-centered conservative finite volume, prescribed analytical Poiseuille velocity, upwind convection, centered diffusion, Neumann heater',
            'finite_volume_mesh_study':values,'FEM_peak_wall_theta_Q':fem['heated_wall_theta_max'],
            'finest_FV_FEM_peak_difference_percent':error,
            'check':'PASS' if error<2 and max(v['energy_imbalance_relative'] for v in values)<1e-8 else 'FAIL'}
    (ROOT/'results/placement_extension/independent_baseline_check.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    assert report['check']=='PASS'

if __name__=='__main__':main()
