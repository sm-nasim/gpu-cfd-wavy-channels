"""Generate a 2D body-conforming quad mesh and SU2 8.6 configuration.

Similarity units: L=Uin=rho=cp=1, mu=1/Re_L, k=mu/Pr.
Tin=298.15 and Tw=299.15, so theta=T-298.15. These are not water SI properties.
Tin matches SU2's standard enthalpy reference, avoiding a large enthalpy offset.
They reproduce the paper's constant-property nondimensional equations.
"""
import argparse
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WAVES = {
    'straight': [],
    'I': [(1, 5), (16, 20)],
    'II': [(1, 5), (8.5, 12.5), (16, 20)],
    'III': [(1, 5), (6, 10), (11, 15), (16, 20)],
    'upstream': [(1, 5), (8, 12)],
    'check1': [(2, 6), (9, 13)],
    'shift2': [(3, 7), (10, 14)],
    'central': [(5, 9), (12, 16)],
    'shift6': [(7, 11), (14, 18)],
    'downstream': [(9, 13), (16, 20)],
    'length2': [(3, 5), (16, 18)],
    'length4': [(2, 6), (15, 19)],
    'length6': [(1, 7), (14, 20)],
}


def make_case(layout, nx, ny, reynolds, alpha, iterations, out, weak_heat=False, cluster=1.7, flow_limiter='VENKATAKRISHNAN'):
    if nx % 50:
        raise ValueError('nx must be divisible by 50 to align all segment endpoints.')
    out.mkdir(parents=True, exist_ok=True)
    x = np.linspace(0, 25, nx+1)
    eta = np.tanh(cluster*np.linspace(-1, 1, ny+1))/np.tanh(cluster)
    h = np.ones_like(x)
    for start, stop in WAVES[layout]:
        select = (x >= start) & (x <= stop)
        h[select] = 1 + alpha*np.sin(np.pi*(x[select]-start))
    coords = np.stack(np.broadcast_arrays(x[:, None], h[:, None]*eta[None, :]), axis=-1).reshape(-1, 2)
    ids = np.arange((nx+1)*(ny+1)).reshape(nx+1, ny+1)
    cells = np.stack([ids[:-1, :-1], ids[1:, :-1], ids[1:, 1:], ids[:-1, 1:]], axis=-1).reshape(-1, 4)
    c = coords[cells]
    areas = .5*np.sum(c[:, :, 0]*np.roll(c[:, :, 1], -1, axis=1)-c[:, :, 1]*np.roll(c[:, :, 0], -1, axis=1), axis=1)
    if not np.all(areas > 0):
        raise ValueError('Non-positive cell area')
    boundaries = {
        'inlet': [(int(ids[0,j+1]), int(ids[0,j])) for j in range(ny)],
        'outlet': [(int(ids[-1,j]), int(ids[-1,j+1])) for j in range(ny)],
        'hot_top': [], 'hot_bottom': [], 'adiabatic': [],
    }
    for i in range(nx):
        heated = 1 <= (x[i]+x[i+1])/2 < 20
        boundaries['hot_top' if heated else 'adiabatic'].append((int(ids[i+1,-1]), int(ids[i,-1])))
        boundaries['hot_bottom' if heated else 'adiabatic'].append((int(ids[i,0]), int(ids[i+1,0])))
    with (out/'mesh.su2').open('w') as f:
        f.write(f'NDIME= 2\nNELEM= {len(cells)}\n')
        for q, nodes in enumerate(cells):
            f.write('9 '+' '.join(map(str,nodes))+f' {q}\n')
        f.write(f'NPOIN= {len(coords)}\n')
        for i,(xx,yy) in enumerate(coords):
            f.write(f'{xx:.16g} {yy:.16g} {i}\n')
        f.write(f'NMARK= {len(boundaries)}\n')
        for name, edges in boundaries.items():
            f.write(f'MARKER_TAG= {name}\nMARKER_ELEMS= {len(edges)}\n')
            for a,b in edges:
                f.write(f'3 {a} {b}\n')
    config = f'''% Generated reproducibly by src/prepare_su2_case.py
% Similarity units; paper Reynolds number is based on half-height.
SOLVER= INC_NAVIER_STOKES
KIND_TURB_MODEL= NONE
MATH_PROBLEM= DIRECT
RESTART_SOL= NO
INC_DENSITY_MODEL= CONSTANT
INC_ENERGY_EQUATION= YES
INC_DENSITY_INIT= 1.0
INC_VELOCITY_INIT= (1.0, 0.0, 0.0)
INC_TEMPERATURE_INIT= 298.15
INC_NONDIM= DIMENSIONAL
INC_INLET_TYPE= VELOCITY_INLET
INC_OUTLET_TYPE= PRESSURE_OUTLET
VISCOSITY_MODEL= CONSTANT_VISCOSITY
MU_CONSTANT= {1/reynolds:.16g}
SPECIFIC_HEAT_CP= 1.0
CONDUCTIVITY_MODEL= CONSTANT_CONDUCTIVITY
THERMAL_CONDUCTIVITY_CONSTANT= {1/(reynolds*6.93):.16g}
PRANDTL_LAM= 6.93
MARKER_ISOTHERMAL= (hot_top, 299.15, hot_bottom, 299.15)
MARKER_HEATFLUX= (adiabatic, 0.0)
MARKER_INLET= (inlet, 298.15, 1.0, 1.0, 0.0, 0.0)
MARKER_OUTLET= (outlet, 0.0)
MARKER_PLOTTING= (hot_top, hot_bottom, adiabatic, inlet, outlet)
MARKER_MONITORING= (hot_top, hot_bottom)
MARKER_ANALYZE= (inlet, outlet)
REF_LENGTH= 1.0
REF_AREA= 1.0
NUM_METHOD_GRAD= WEIGHTED_LEAST_SQUARES
CONV_NUM_METHOD_FLOW= FDS
MUSCL_FLOW= YES
SLOPE_LIMITER_FLOW= {flow_limiter}
TIME_DISCRE_FLOW= EULER_IMPLICIT
CFL_NUMBER= 10.0
CFL_ADAPT= YES
CFL_ADAPT_PARAM= (0.5, 1.1, 1.0, 100.0)
LINEAR_SOLVER= FGMRES
LINEAR_SOLVER_PREC= ILU
LINEAR_SOLVER_ERROR= 0.01
LINEAR_SOLVER_ITER= 15
ENABLE_CUDA= NO
MGLEVEL= 0
ITER= {iterations}
CONV_FIELD= (RMS_PRESSURE, RMS_VELOCITY-X, RMS_VELOCITY-Y, RMS_ENTHALPY)
CONV_RESIDUAL_MINVAL= -9
CONV_STARTITER= 20
MESH_FILENAME= mesh.su2
MESH_FORMAT= SU2
TABULAR_FORMAT= CSV
CONV_FILENAME= history
RESTART_FILENAME= restart
WRT_RESTART_COMPACT= NO
VOLUME_FILENAME= flow
SURFACE_FILENAME= surface
OUTPUT_FILES= (RESTART_ASCII, CSV, SURFACE_CSV)
OUTPUT_WRT_FREQ= 100000
VOLUME_OUTPUT= (COORDINATES, SOLUTION, PRIMITIVE)
VOLUME_OUTPUT_PRECISION= DOUBLE
SCREEN_OUTPUT= (INNER_ITER, RMS_PRESSURE, RMS_VELOCITY-X, RMS_VELOCITY-Y, RMS_ENTHALPY, TOTAL_HEATFLUX)
SCREEN_WRT_FREQ_INNER= 100
HISTORY_OUTPUT= (ITER, RMS_RES, HEAT, FLOW_COEFF_SURF)
WRT_PERFORMANCE= YES
'''
    if weak_heat:
        config=config.replace('INC_ENERGY_EQUATION= YES','INC_ENERGY_EQUATION= NO\nWEAKLY_COUPLED_HEAT_EQUATION= YES\nFREESTREAM_TEMPERATURE= 1.0\nCONV_NUM_METHOD_HEAT= SCALAR_UPWIND\nMUSCL_HEAT= YES\nSLOPE_LIMITER_HEAT= VENKATAKRISHNAN\nTIME_DISCRE_HEAT= EULER_IMPLICIT')
        config=config.replace('298.15','1.0').replace('299.15','2.0')
        config=config.replace('RMS_ENTHALPY','RMS_TEMPERATURE')
        # Keep the flow discretization identical to the initial accurate flow candidate;
        # limit the separate scalar equation independently.
        config=config.replace('SLOPE_LIMITER_FLOW= VENKATAKRISHNAN','SLOPE_LIMITER_FLOW= NONE')
    (out/'case.cfg').write_text(config)
    lengths = {}
    for name in ['hot_top','hot_bottom']:
        e = np.array(boundaries[name])
        lengths[name] = float(np.linalg.norm(coords[e[:,1]]-coords[e[:,0]], axis=1).sum())
    meta = {
        'layout': layout, 'nx': nx, 'ny': ny, 'Re_half_height': reynolds, 'Pr': 6.93,
        'alpha': alpha, 'gamma_over_L': 1.0, 'full_wave_period_over_L': 2.0,
        'wave_intervals': WAVES[layout], 'heated_x': [1,20],
        'equations': 'Paper Equations 2-8 in similarity units; pressure outlet replaces ambiguous printed Equation 9.',
        'units': 'L=Uin=rho=cp=1; Tin=298.15, Tw=299.15; mu=1/Re, k=1/(Re*Pr). Similarity model, not physical SI water properties.',
        'wall_lengths': lengths, 'minimum_cell_area': float(areas.min()),
        'mesh_validity': 'all quad signed areas positive; each exterior edge has one marker',
        'status': 'prepared, not yet a validated published case',
        'thermal_formulation': 'weakly coupled scalar temperature' if weak_heat else 'coupled sensible enthalpy',
        'wall_clustering': cluster, 'flow_limiter': 'NONE' if weak_heat else flow_limiter,
    }
    if weak_heat:
        meta['units']=meta['units'].replace('Tin=298.15, Tw=299.15','Tin=1, Tw=2')
    # Mesh audit: count all exterior edges and check exact boundary coverage.
    from collections import Counter
    edges = Counter(tuple(sorted((int(q[j]),int(q[(j+1)%4])))) for q in cells for j in range(4))
    exterior = {e for e,count in edges.items() if count == 1}
    marked = [tuple(sorted(e)) for group in boundaries.values() for e in group]
    if len(marked) != len(set(marked)) or set(marked) != exterior:
        raise ValueError('Boundary marker coverage error')
    (out/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    np.savez_compressed(out/'mesh_arrays.npz', coords=coords, cells=cells, x=x, eta=eta)
    print(json.dumps(meta,indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--layout', choices=list(WAVES), default='I')
    p.add_argument('--nx',type=int,default=150)
    p.add_argument('--ny',type=int,default=32)
    p.add_argument('--re',type=float,default=50)
    p.add_argument('--alpha',type=float,default=.4)
    p.add_argument('--iterations',type=int,default=3000)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--weak-heat',action='store_true')
    p.add_argument('--cluster',type=float,default=1.7)
    p.add_argument('--flow-limiter',choices=['NONE','VENKATAKRISHNAN'],default='VENKATAKRISHNAN')
    a=p.parse_args()
    make_case(a.layout,a.nx,a.ny,a.re,a.alpha,a.iterations,a.out,a.weak_heat,a.cluster,a.flow_limiter)
