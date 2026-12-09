"""CPU prerequisites, NOT reproduction of the corrugated-channel paper.

Cell-centred finite volumes, y in [-1,1], Umean=1, Dh=4.
1. Solve fully developed momentum with no-slip walls; compare to Poiseuille.
2. Solve the Graetz eigenproblem for asymptotic constant-wall-T Nu.
3. Solve the fully developed constant-flux thermal profile, Nu=140/17.
4. Solve 2D steady advection-diffusion with heated middle walls and audit fluxes.
The fourth check prescribes developed inlet flow, unlike the paper's uniform inlet.
No GPU, transverse momentum, entrance-flow or corrugated-wall solver is included.
"""
import json
import os
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.cache' / 'matplotlib'))
os.environ.setdefault('XDG_CACHE_HOME', str(ROOT / '.cache'))
import numpy as np
from scipy.linalg import eigh, solve
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def cross_section(n):
    dy = 2 / n
    y = -1 + (np.arange(n) + .5) * dy
    a = np.diag(np.full(n, 2.)) - np.diag(np.ones(n-1), 1) - np.diag(np.ones(n-1), -1)
    a[0, 0] = a[-1, -1] = 3.  # zero wall value at a half-cell distance
    a /= dy**2
    u = solve(a, np.ones(n), assume_a='pos')
    pressure_gradient = 1 / u.mean() / 50  # Re based on half-height
    u /= u.mean()
    exact_u = 1.5 * (1-y*y)
    eig = eigh(a, np.diag(u), subset_by_index=[0, 0])[0][0]
    # T''=u for unit inward flux on both walls. Fix the arbitrary constant.
    aq = a.copy()
    aq[0, 0] -= 2 / dy**2
    aq[-1, -1] -= 2 / dy**2
    rhs = -u.copy()
    rhs[[0, -1]] += 1 / dy
    aq[0, :] = 0
    aq[0, 0] = 1
    rhs[0] = 0
    temp = solve(aq, rhs)
    bulk = np.sum(u * temp) / np.sum(u)
    wall = .5 * (temp[0] + temp[-1]) + dy/2
    nu_q = 4 / (wall-bulk)
    f_re_dh = pressure_gradient * 2 * 4**2 * 50
    return y, u, {
        'ny': n,
        'velocity_relative_L2_error': float(np.linalg.norm(u-exact_u)/np.linalg.norm(exact_u)),
        'Darcy_f_times_Re_Dh': float(f_re_dh),
        'constant_temperature_Nu_Dh': float(4*eig),
        'constant_flux_Nu_Dh': float(nu_q),
        'constant_T_error_percent': float(abs(4*eig/7.5407-1)*100),
        'constant_flux_error_percent': float(abs(nu_q/(140/17)-1)*100),
        'friction_error_percent': float(abs(f_re_dh/96-1)*100),
    }


def developing_energy(nx, ny, reynolds=50):
    started = perf_counter()
    dx, dy = 25/nx, 2/ny
    x = (np.arange(nx)+.5)*dx
    y, u, _ = cross_section(ny)
    kappa = 1/(reynolds*6.93)
    rows, cols, vals = [], [], []
    rhs = np.zeros(nx*ny)
    heated = (x >= 1) & (x < 20)
    # Integrated conservative balance. First-order upwind convection;
    # centred diffusion. Inlet theta=0, outlet zero diffusive flux.
    for i in range(nx):
        for j in range(ny):
            p = i*ny+j
            diag = u[j]*dy
            if i:
                rows.append(p); cols.append(p-ny); vals.append(-u[j]*dy)
            for di in [-1, 1]:
                ni = i+di
                if 0 <= ni < nx:
                    c = kappa*dy/dx
                    diag += c
                    rows.append(p); cols.append(ni*ny+j); vals.append(-c)
                elif ni < 0:
                    diag += 2*kappa*dy/dx
            for dj in [-1, 1]:
                nj = j+dj
                if 0 <= nj < ny:
                    c = kappa*dx/dy
                    diag += c
                    rows.append(p); cols.append(i*ny+nj); vals.append(-c)
                elif heated[i]:
                    c = 2*kappa*dx/dy
                    diag += c
                    rhs[p] += c  # heated wall theta=1
            rows.append(p); cols.append(p); vals.append(diag)
    a = coo_matrix((vals, (rows, cols)), shape=(nx*ny, nx*ny)).tocsr()
    tflat = spsolve(a, rhs)
    t = tflat.reshape(nx, ny)
    wall_input = np.sum((2-t[heated, 0]-t[heated, -1])*2*kappa*dx/dy)
    outlet_advection = np.sum(u*t[-1])*dy
    inlet_diffusive_loss = np.sum(t[0])*2*kappa*dy/dx
    imbalance = wall_input-outlet_advection-inlet_diffusive_loss
    metrics = {
        'nx': nx, 'ny': ny, 'Re_half_height': reynolds, 'Pr': 6.93,
        'outlet_bulk_theta': float(np.sum(u*t[-1])/np.sum(u)),
        'wall_heat_input_dimensionless': float(wall_input),
        'outlet_advective_heat_dimensionless': float(outlet_advection),
        'inlet_diffusive_heat_loss_dimensionless': float(inlet_diffusive_loss),
        'energy_imbalance_relative': float(abs(imbalance)/wall_input),
        'linear_residual_relative': float(np.linalg.norm(a@tflat-rhs)/np.linalg.norm(rhs)),
        'minimum_theta': float(t.min()), 'maximum_theta': float(t.max()),
        'elapsed_seconds': perf_counter()-started,
    }
    return x, y, t, metrics


def main():
    out = ROOT / 'results'
    out.mkdir(exist_ok=True)
    sections = [cross_section(n)[2] for n in [16, 32, 64, 128]]
    energy = []
    for nx, ny in [(100, 16), (200, 32), (400, 64)]:
        x, y, t, m = developing_energy(nx, ny)
        energy.append(m)
    # Exit status is evidence-based; do not relabel as paper validation.
    finest = sections[-1]
    passed = all(finest[k] < .1 for k in ['constant_T_error_percent', 'constant_flux_error_percent', 'friction_error_percent'])
    passed &= all(m['energy_imbalance_relative'] < 1e-8 and m['linear_residual_relative'] < 1e-8 and 0 <= m['minimum_theta'] <= m['maximum_theta'] <= 1 for m in energy)
    report = {
        'status': 'PASS' if passed else 'FAIL',
        'scope': 'straight-channel CPU prerequisites only; published wavy cases NOT validated',
        'precision': 'float64',
        'reference': {'Nu_Dh_constant_T': 7.5407, 'Nu_Dh_constant_flux': 140/17, 'Darcy_f_Re_Dh': 96},
        'cross_section_mesh_study': sections,
        'developing_energy_mesh_study': energy,
    }
    (out/'straight_channel_verification.json').write_text(json.dumps(report, indent=2)+'\n')
    np.savez_compressed(out/'straight_channel_temperature.npz', x=x, y=y, theta=t)
    fig, ax = plt.subplots(figsize=(11, 2.8))
    im = ax.pcolormesh(x, y, t.T, shading='nearest', vmin=0, vmax=1, cmap='inferno')
    fig.colorbar(im, ax=ax, label='Dimensionless temperature')
    ax.set(xlabel='x/L', ylabel='y/L', title='CPU prerequisite: straight channel, developed inlet, Re_L=50, Pr=6.93')
    fig.tight_layout()
    fig.savefig(out/'straight_channel_temperature.png', dpi=170)
    plt.close(fig)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if passed else 1)


if __name__ == '__main__':
    main()
