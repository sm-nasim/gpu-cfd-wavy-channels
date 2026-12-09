"""Asymmetric steady branch for Case I (alpha = 0.6) by branch switching at the pitchfork.

1. Continue the symmetric solution to Re_switch (just above the onset of Section 5.2).
2. Compute the leading (real, antisymmetric) eigenmode of -J q = lambda M q.
3. Perturb the symmetric state by +eps * mode and Newton-solve: converges to the asymmetric branch.
4. Continue the asymmetric branch in Re up to 400; at each Re record Nu, ER-relevant outputs, the
   asymmetry ||u - Ru|| / ||u|| (R = mirror y -> -y) and the leading growth rate (stability of the branch).
The symmetric branch is solved at the same Re for comparison.
Usage: asymmetric_branch.py [length=25] [mesh=400x64]
"""
import json, sys, time
from pathlib import Path
import numpy as np, cupy as cp
from scipy.spatial import cKDTree
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'src'))
from prepare_su2_case import WAVES
from gpu_fem import Topology
from gpu_solver import BatchSolver, morph_mesh, design_points
from gpu_stability import mass_values, leading_modes

LENGTH = float(sys.argv[1]) if len(sys.argv) > 1 else 25.0
NX, NY = map(int, (sys.argv[2] if len(sys.argv) > 2 else '400x64').split('x'))
LAYOUT = sys.argv[3] if len(sys.argv) > 3 else 'I'
ALPHA, RE_SWITCH = 0.6, 70.0
RES = [70, 80, 100, 125, 150, 175, 200, 250, 300, 350, 400]
OUT = ROOT / 'results/asymmetric_branch'; OUT.mkdir(parents=True, exist_ok=True)

mesh = morph_mesh(NX, NY, length=LENGTH); topo = Topology(mesh)
uvx = topo.uv.doflocs[:, 0::2]; _, mirror = cKDTree(uvx.T).query(np.c_[uvx[0], -uvx[1]])
pts = design_points(mesh, [(s, e - s, ALPHA) for s, e in WAVES[LAYOUT]])[None]
bs = BatchSolver(topo, pts); M = mass_values(bs.b); rf = topo.reduced_flow; take = rf['take']
mirror_c = cp.asarray(mirror)


CL = cp.asarray(np.where(np.abs(uvx[1]) < 1e-12)[0])          # velocity nodes on the centreline y = 0


def asym(S):
    """max |v| on the centreline / max |u|: exactly 0 for a mirror-symmetric flow."""
    u = S[0, :topo.nu]; return float(cp.abs(u[1::2][CL]).max() / cp.abs(u[0::2]).max())


def pseudo_transient(S, re, dt=1.0, t_end=3000.0, tol=1e-8):
    """Linearly implicit Euler, (M/dt + J) d = -R: follows the physical evolution, so it settles on the
    STABLE steady state (Newton just converges to the nearest root, stable or not)."""
    t = 0.0; hist = []
    while t < t_end:
        _, jd = bs.b.flow_values(S[:, :topo.nu], cp.full(1, float(re)))
        R = bs.residual(S, cp.full(1, float(re))); nr = float(cp.linalg.norm(R)); hist.append((t, nr, asym(S)))
        if nr < tol: break
        d = bs.flow_lin.solve(jd[:, take] + M[:, take] / dt, -R); S = S.copy(); S[:, bs.free] += d; t += dt
        if nr < 1e-6: dt = min(dt * 1.2, 4.0)                      # stay time-accurate-ish: no Newton-like jumps
    return S, hist


def growth(S, re, vectors=False):
    _, jd = bs.b.flow_values(S[:, :topo.nu], cp.full(1, float(re)))
    return leading_modes(jd[0][take], M[0][take], rf['indptr'], rf['indices'], [0.05, 0.05 + 0.5j], nev=4, vectors=vectors)


def record(S, re, branch):
    th, A = bs.solve_thermal(S, np.array([float(re)])); o = bs.outputs(S, th, A, np.array([float(re)]))
    lam = growth(S, re)
    r = dict(branch=branch, Re=re, asymmetry=asym(S), growth=float(np.max(np.real(np.atleast_1d(lam)))), omega=float(abs(np.atleast_1d(lam)[np.argmax(np.real(np.atleast_1d(lam)))].imag)), **{k: float(v[0]) for k, v in o.items()})
    print(json.dumps(r), flush=True); return r


def newton_to(S, re_from, re_to, max_halvings=5):
    """Continuation with step halving; returns the state at re_to (raises if it cannot get there)."""
    re, step = re_from, re_to - re_from
    while re < re_to - 1e-9:
        nxt = min(re_to, re + step)
        try:
            S = bs.solve_flow(np.array([nxt]), S=S.copy()); re = nxt; step = min(step * 2, re_to - re_from)
        except Exception:
            step /= 2
            if step < (re_to - re_from) / 2 ** max_halvings: raise
    return S


t0 = time.perf_counter(); rows = []
# 1. symmetric branch to the switching point
Ssym = bs.solve_flow(np.array([RE_SWITCH]))
lam, vec = growth(Ssym, RE_SWITCH, vectors=True)
if np.ndim(vec) > 1: i = int(np.argmax(np.real(lam))); lam, vec = lam[i], vec[:, i]
print('switch Re', RE_SWITCH, 'leading eigenvalue', lam, flush=True)
q = np.zeros(topo.n); q[topo.free] = np.real(vec * np.exp(-1j * np.angle(vec[np.argmax(np.abs(vec))])))
q /= np.abs(q[:topo.nu]).max()
umax = float(cp.abs(Ssym[0, :topo.nu]).max())

# 2-3. small kick along the unstable mode, then follow the dynamics
S = Ssym.copy(); S[0] += cp.asarray(1e-2 * umax * q)
S, hist = pseudo_transient(S, RE_SWITCH); HIST = {RE_SWITCH: hist[::5]}
print('pseudo-transient: t, |R|, asym ->', hist[0], hist[len(hist) // 2], hist[-1], flush=True)
Sasym = bs.solve_flow(np.array([RE_SWITCH]), S=S)
print('after Newton polish asymmetry', asym(Sasym), 'symmetric', asym(Ssym), flush=True)
if asym(Sasym) < 1e-4: raise SystemExit('branch switching failed: returned to the symmetric state')

# 4. continue both branches
prev_a, prev_s, re_prev = Sasym, Ssym, RE_SWITCH
for re in RES:
    try:
        if re > re_prev:
            Sn, h = pseudo_transient(prev_a, re, t_end=2500.0); HIST[re] = h[::5]
            if h[-1][1] > 1e-8: raise RuntimeError(f'no steady state reached (|R|={h[-1][1]:.2e}, asym={h[-1][2]:.3f}): branch unsteady?')
            prev_a = Sn
        rows.append(record(prev_a, re, 'asymmetric'))
    except Exception as e:
        rows.append(dict(branch='asymmetric', Re=re, error=str(e)[:200])); print(json.dumps(rows[-1]), flush=True); prev_a = None
    try:
        prev_s = newton_to(prev_s, re_prev, re) if re > re_prev else prev_s
        rows.append(record(prev_s, re, 'symmetric'))
    except Exception as e:
        rows.append(dict(branch='symmetric', Re=re, error=str(e)[:200])); print(json.dumps(rows[-1]), flush=True)
    re_prev = re
    (OUT / f'case{LAYOUT}_a0.6_{int(LENGTH)}L_{NX}x{NY}.json').write_text(json.dumps(dict(seconds=time.perf_counter() - t0, rows=rows, history={str(k): v for k, v in HIST.items()}), indent=1) + '\n')
    if prev_a is None: break
cp.savez(OUT / f'state_asym_{LAYOUT}_{int(LENGTH)}L_{NX}x{NY}.npz', S=prev_a if prev_a is not None else Sasym)
bs.close(); print('DONE', time.perf_counter() - t0)
