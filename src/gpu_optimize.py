"""Gradient-based layout optimization at matched pumping power, fully on the GPU.

Design x = (a1, a2, alpha1, alpha2): start and amplitude of two 4L wave blocks (fixed period 2L).
Heating: fixed total heat (the placement study's setting). Pumping power P = Re^3 dp* flow* is held
at the middle budget (straight channel at Re = 200, P0 = 6e6) by adjusting Re.
Objective: smooth peak heated-wall temperature (KS aggregate) or mean wall temperature.
Gradient: all 2*4 design perturbations and 2 Re perturbations are solved together as ONE batched
GPU problem (one batched cuDSS factorization per Newton step); then
    dJ/dx|_P = dJ/dx|_Re - dJ/dRe * (dP/dx) / (dP/dRe).
"""
import argparse, json, time, sys
from pathlib import Path
import numpy as np, cupy as cp
from scipy.optimize import minimize
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'src'))
from gpu_fem import Topology
from gpu_solver import BatchSolver, morph_mesh, design_points

P0 = 6.0e6; L_BLOCK = 4.0


class Problem:
    def __init__(self, nx, ny, objective):
        self.mesh = morph_mesh(nx, ny); self.topo = Topology(self.mesh); self.obj = objective
        self.state = None; self.re = 200.0; self.log = []; self.t0 = time.perf_counter()
        self.cache = {}

    def blocks(self, x): return [(x[0], L_BLOCK, x[2]), (x[1], L_BLOCK, x[3])]

    def evaluate(self, designs, res, S0):
        """Solve each design on its own (one cuDSS factorization in memory at a time)."""
        outs = []; states = []; stats = 0
        for x, re in zip(designs, res):
            pts = design_points(self.mesh, self.blocks(x))[None]
            bs = BatchSolver(self.topo, pts, heating='fixed-total-heat')
            S = bs.solve_flow(np.array([re]), S=S0[None] if S0 is not None else None)
            th, A = bs.solve_thermal(S, np.array([re])); o = bs.outputs(S, th, A, np.array([re]))
            tv = th[0, cp.asarray(self.topo.Thot)]; rho = 3000.0; mx = tv.max()
            o['ks_peak'] = np.array([float(mx + cp.log(cp.exp(rho * (tv - mx)).sum()) / rho)])
            o['P'] = np.array([re ** 3 * o['dp'][0] * 2])
            outs.append(o); states.append(S[0].copy()); stats += bs.flow_lin.stats['factorizations']
            bs.close()
        merged = {k: np.concatenate([o[k] for o in outs]) for k in outs[0]}
        self.last_factorizations = stats
        return merged, cp.stack(states), None

    def J(self, o): return o['ks_peak'] if self.obj == 'peak' else o['wall_mean']

    def match_power(self, x):
        re = self.re
        for _ in range(8):
            o, S, _ = self.evaluate([x, x], [re, re * 1.002], self.state)
            P, P2 = o['P']; dPdRe = (P2 - P) / (0.002 * re)
            if abs(P / P0 - 1) < 1e-4: break
            re = re + (P0 - P) / dPdRe
        self.re = re; self.state = S[0]
        return re, o, S[0]

    def value_and_grad(self, x):
        x = np.asarray(x, float); key = tuple(np.round(x, 12))
        if key in self.cache: return self.cache[key]
        re, o0, S = self.match_power(x)
        J0 = self.J(o0)[0]
        hs = np.array([0.02, 0.02, 0.005, 0.005]); designs = []; res = []
        for i in range(4):
            for sgn in (1, -1):
                xx = x.copy(); xx[i] += sgn * hs[i]; designs.append(xx); res.append(re)
        designs += [x, x]; res += [re * 1.001, re * 0.999]
        o, _, _ = self.evaluate(designs, res, S)
        Jv = self.J(o); P = o['P']
        dJdx = np.array([(Jv[2 * i] - Jv[2 * i + 1]) / (2 * hs[i]) for i in range(4)])
        dPdx = np.array([(P[2 * i] - P[2 * i + 1]) / (2 * hs[i]) for i in range(4)])
        dJdRe = (Jv[8] - Jv[9]) / (0.002 * re); dPdRe = (P[8] - P[9]) / (0.002 * re)
        g = dJdx - dJdRe * dPdx / dPdRe
        rec = dict(x=x.tolist(), Re=float(re), J=float(J0), peak=float(o0['wall_peak'][0]), mean=float(o0['wall_mean'][0]),
                   grad=g.tolist(), elapsed=time.perf_counter() - self.t0, batch=len(designs),
                   factorizations=self.last_factorizations)
        self.log.append(rec); print(json.dumps(rec), flush=True)
        self.cache[key] = (J0, g); return J0, g


def run(nx, ny, objective, x0, maxiter):
    pr = Problem(nx, ny, objective)
    cons = [{'type': 'ineq', 'fun': lambda x: x[1] - x[0] - L_BLOCK - 1.0, 'jac': lambda x: np.array([-1, 1, 0, 0.])}]
    bounds = [(1.0, 15.0), (6.0, 16.0), (0.2, 0.6), (0.2, 0.6)]
    scale = np.array([1, 1, 0.1, 0.1])                                   # positions ~L, amplitudes ~0.1
    f = lambda z: pr.value_and_grad(z * scale)[0] / 1e-3
    g = lambda z: pr.value_and_grad(z * scale)[1] * scale / 1e-3
    res = minimize(f, np.asarray(x0) / scale, jac=g, method='SLSQP', bounds=[(lo / s, hi / s) for (lo, hi), s in zip(bounds, scale)],
                   constraints=[{'type': 'ineq', 'fun': lambda z: cons[0]['fun'](z * scale), 'jac': lambda z: cons[0]['jac'](z * scale) * scale}],
                   options=dict(maxiter=maxiter, ftol=1e-6))
    return pr, res


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--mesh', default='200x32'); ap.add_argument('--objective', default='peak')
    ap.add_argument('--x0', default='8,15,0.4,0.4'); ap.add_argument('--maxiter', type=int, default=25)
    a = ap.parse_args(); nx, ny = map(int, a.mesh.split('x'))
    pr, res = run(nx, ny, a.objective, [float(v) for v in a.x0.split(',')], a.maxiter)
    OUT = ROOT / 'results/gpu_optimization'; OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f'opt_{a.objective}_{a.mesh}.json').write_text(json.dumps(dict(result=dict(x=(res.x * np.array([1, 1, .1, .1])).tolist(), fun=float(res.fun) * 1e-3,
        success=bool(res.success), message=res.message, nit=int(res.nit)), log=pr.log), indent=1) + '\n')
    print('DONE', res.message, res.x * np.array([1, 1, .1, .1]))
