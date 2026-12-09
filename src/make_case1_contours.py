"""Journal-style contours of the Case I channel (alpha = 0.6, Re = 200, 400x64): symmetric (paper) vs stable asymmetric
flow. Rows: velocity magnitude (white line: u = 0, edge of reverse-flow zones) and temperature theta, for each branch.
States are computed on the GPU exactly as in asymmetric_branch.py (mode kick at Re = 70 + implicit time stepping)."""
import json, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.cache/matplotlib'))
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np, cupy as cp, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.tri as mtri
from build_full_validation_report import journal_style
from prepare_su2_case import WAVES
from gpu_fem import Topology
from gpu_solver import BatchSolver, morph_mesh, design_points, channel_height
from gpu_stability import mass_values, leading_modes
journal_style(); OUT = ROOT / 'results/report_figures'; RE = 200.0
LAYOUT = sys.argv[1] if len(sys.argv) > 1 else 'I'

mesh = morph_mesh(400, 64); topo = Topology(mesh); blocks = [(s, e - s, 0.6) for s, e in WAVES[LAYOUT]]
bs = BatchSolver(topo, design_points(mesh, blocks)[None]); M = mass_values(bs.b); rf = topo.reduced_flow; take = rf['take']
def eig(S, re, vectors=False):
    _, jd = bs.b.flow_values(S[:, :topo.nu], cp.full(1, re))
    return leading_modes(jd[0][take], M[0][take], rf['indptr'], rf['indices'], [0.05, 0.05 + 0.5j], nev=4, vectors=vectors)
def march(S, re, t_end, dt=1.0):
    t = 0.0
    while t < t_end:
        _, jd = bs.b.flow_values(S[:, :topo.nu], cp.full(1, re)); R = bs.residual(S, cp.full(1, re)); nr = float(cp.linalg.norm(R))
        if nr < 1e-8: break
        d = bs.flow_lin.solve(jd[:, take] + M[:, take] / dt, -R); S = S.copy(); S[:, bs.free] += d; t += dt
        if nr < 1e-6: dt = min(dt * 1.2, 4.0)
    return S
Ssym = bs.solve_flow(np.array([RE]))
S70 = bs.solve_flow(np.array([70.0])); lam, vec = eig(S70, 70.0, vectors=True)
if np.ndim(vec) > 1: vec = vec[:, int(np.argmax(np.real(lam)))]
q = np.zeros(topo.n); q[topo.free] = np.real(vec * np.exp(-1j * np.angle(vec[np.argmax(np.abs(vec))])))
q /= np.abs(q[:topo.nu]).max(); S = S70.copy(); S[0] += cp.asarray(1e-2 * float(cp.abs(S70[0, :topo.nu]).max()) * q)
S = march(S, 70.0, 3000.0)
for re in (100.0, 150.0, 200.0): S = march(S, re, 2500.0)
Sasym = bs.solve_flow(np.array([RE]), S=S)
res = {}
for name, St in (('symmetric', Ssym), ('asymmetric', Sasym)):
    th, A = bs.solve_thermal(St, np.array([RE])); o = bs.outputs(St, th, A, np.array([RE]))
    res[name] = dict(S=cp.asnumpy(St[0]), th=cp.asnumpy(th[0]), Nu=float(o['Nu'][0]), growth=float(np.max(np.real(np.atleast_1d(eig(St, RE))))))
bs.close()
np.savez(ROOT / f'results/asymmetric_branch/case{LAYOUT}_Re200_states.npz', **{f'{k}_{f}': v[f] for k, v in res.items() for f in ('S', 'th')})
(ROOT / f'results/asymmetric_branch/case{LAYOUT}_Re200_contours.json').write_text(json.dumps({k: {f: v[f] for f in ('Nu', 'growth')} for k, v in res.items()}, indent=1))

def tri_of(xy):
    x, yref = xy; y = yref * channel_height(x, blocks); tr = mtri.Triangulation(x, y)
    xm, ym = x[tr.triangles].mean(1), y[tr.triangles].mean(1); tr.set_mask(np.abs(ym) > channel_height(xm, blocks) * 0.999); return tr
tv = tri_of(topo.uv.doflocs[:, 0::2]); tt = tri_of(topo.tb.doflocs)
fig, axs = plt.subplots(4, 1, figsize=(6.8, 4.6), sharex=True)
panels = [('symmetric', 'u'), ('asymmetric', 'u'), ('symmetric', 't'), ('asymmetric', 't')]
for ax, (name, kind), lab in zip(axs, panels, 'abcd'):
    r = res[name]
    if kind == 'u':
        u = r['S'][:topo.nu]; ux, uy = u[0::2], u[1::2]
        cs = ax.tricontourf(tv, np.hypot(ux, uy), levels=np.linspace(0, 2.2, 23), cmap='viridis', extend='max')
        ax.tricontour(tv, ux, levels=[0.0], colors='w', linewidths=0.6)
        cl = '|u|'
    else:
        cs = ax.tricontourf(tt, np.clip(r['th'], 0, 1), levels=np.linspace(0, 1, 21), cmap='inferno'); cl = r'$\theta$'
    ax.set_aspect('equal'); ax.set_ylim(-1.65, 1.65); ax.set_xlim(0, 25); ax.set_yticks([-1, 0, 1])
    ttl = ('Symmetric (as in [1])' if name == 'symmetric' else 'Asymmetric (stable)') + f', Nu = {r["Nu"]:.2f}, $\\sigma$ = {r["growth"]:+.2f}'
    ax.text(0.005, 1.04, f'({lab}) ' + ttl, transform=ax.transAxes, fontsize=7.5)
    cb = fig.colorbar(cs, ax=ax, pad=0.01, fraction=0.025, aspect=8); cb.ax.tick_params(labelsize=6); cb.set_label(cl, fontsize=7)
    ax.tick_params(labelsize=7)
axs[-1].set_xlabel('x / L', fontsize=8)
fig.tight_layout(h_pad=0.6); fig.savefig(OUT / f'fig_case{LAYOUT}_contours_draft.pdf'); fig.savefig(OUT / f'fig_case{LAYOUT}_contours_draft.png', dpi=600)
print({k: (v['Nu'], v['growth']) for k, v in res.items()})
