"""Animated GIF of symmetry breaking, Case I, alpha = 0.6, Re = 200 (real GPU time integration).

Start: the published symmetric steady flow + a 1% kick along the unstable eigenmode at Re = 200.
Integrate with linearly implicit Euler (M/dt + J) d = -R, dt = 1, and render every step:
velocity magnitude with stream-function streamlines, temperature, and the live Nu.
Output: results/presentation/flow_symmetry_breaking.gif (+ first/last frame PNGs).
"""
import json, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.cache/matplotlib'))
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np, cupy as cp, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.tri as mtri
from PIL import Image
from prepare_su2_case import WAVES
from gpu_fem import Topology
from gpu_solver import BatchSolver, morph_mesh, design_points, channel_height
from gpu_stability import mass_values, leading_modes

OUT = ROOT / 'results/presentation'; OUT.mkdir(parents=True, exist_ok=True)
RE = 200.0; LAYOUT = sys.argv[1] if len(sys.argv) > 1 else 'I'; SUF = '' if LAYOUT == 'I' else f'_{LAYOUT}'
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'font.size': 12})

mesh = morph_mesh(400, 64); topo = Topology(mesh); blocks = [(s, e - s, 0.6) for s, e in WAVES[LAYOUT]]
bs = BatchSolver(topo, design_points(mesh, blocks)[None]); M = mass_values(bs.b); rf = topo.reduced_flow; take = rf['take']
S = bs.solve_flow(np.array([RE]))
_, jd = bs.b.flow_values(S[:, :topo.nu], cp.full(1, RE))
lam, vec = leading_modes(jd[0][take], M[0][take], rf['indptr'], rf['indices'], [0.05, 0.05 + 0.5j], nev=4, vectors=True)
if np.ndim(vec) > 1: vec = vec[:, int(np.argmax(np.real(lam)))]
q = np.zeros(topo.n); q[topo.free] = np.real(vec * np.exp(-1j * np.angle(vec[np.argmax(np.abs(vec))])))
q /= np.abs(q[:topo.nu]).max(); S = S.copy(); S[0] += cp.asarray(1e-2 * float(cp.abs(S[0, :topo.nu]).max()) * q)

# geometry for plotting
uvx = topo.uv.doflocs[:, 0::2]
def triang(xy):
    x, yr = xy; y = yr * channel_height(x, blocks); tr = mtri.Triangulation(x, y)
    xm, ym = x[tr.triangles].mean(1), y[tr.triangles].mean(1); tr.set_mask(np.abs(ym) > channel_height(xm, blocks) * 0.999); return tr
tv = triang(uvx); tt = triang(topo.tb.doflocs)
gx = np.linspace(0, 25, 1400); gy = np.linspace(-1.62, 1.62, 360); GX, GY = np.meshgrid(gx, gy)
hgrid = channel_height(gx, blocks)[None, :]; inside = np.abs(GY) < hgrid * 0.995
xw = np.linspace(0, 25, 3000); hw = channel_height(xw, blocks); heated = (xw >= 1) & (xw <= 20)
CL = cp.asarray(np.where(np.abs(uvx[1]) < 1e-12)[0])


def frame(Sn, t, asym):
    u = cp.asnumpy(Sn[0, :topo.nu]); ux, uy = u[0::2], u[1::2]
    th, A = bs.solve_thermal(Sn, np.array([RE])); thv = np.clip(cp.asnumpy(th[0]), 0, 1)
    nu = float(bs.outputs(Sn, th, A, np.array([RE]))['Nu'][0])
    fig, axs = plt.subplots(2, 1, figsize=(14, 5.2), dpi=100); fig.patch.set_facecolor('white')
    fig.subplots_adjust(left=0.05, right=0.99, top=0.86, bottom=0.04, hspace=0.12)
    ax = axs[0]
    ax.tricontourf(tv, np.hypot(ux, uy), levels=np.linspace(0, 3.4, 35), cmap='viridis', extend='max')
    U = mtri.LinearTriInterpolator(tv, ux)(GX, GY).filled(0.0); U[~inside] = 0.0
    pb = np.concatenate([np.zeros((1, gx.size)), np.cumsum(0.5 * (U[1:] + U[:-1]) * np.diff(gy)[:, None], axis=0)])
    Q = np.median(pb[-1]); pt = Q - (pb[-1] - pb); w = np.clip((hgrid - GY) / (2 * hgrid), 0, 1)
    psi = np.ma.masked_where(~inside, w * pb + (1 - w) * pt)
    ax.contour(GX, GY, psi, levels=np.linspace(0, Q, 11)[1:-1], colors='white', linewidths=0.6)
    ax.contour(GX, GY, psi, levels=np.sort(np.r_[-np.array([0.004, 0.02]) * Q, Q * (1 + np.array([0.004, 0.02]))]), colors='#ff9f1c', linewidths=0.6)
    axs[1].tricontourf(tt, thv, levels=np.linspace(0, 1, 31), cmap='inferno')
    for a, lab in zip(axs, ('Velocity and streamlines', 'Temperature')):
        for sg in (1, -1):
            a.plot(xw, sg * hw, 'k', lw=1.0); a.plot(xw[heated], sg * hw[heated], color='#d62728', lw=1.4)
        a.set_xlim(0, 25); a.set_ylim(-1.7, 1.7); a.set_aspect('equal'); a.axis('off')
        a.text(0.0, 1.0, lab, transform=a.transAxes, fontsize=12, va='bottom')
    fig.text(0.05, 0.93, f'Case {LAYOUT}, α = 0.6, Re = 200      time t = {t:5.0f}', fontsize=16, va='center')
    fig.text(0.965, 0.93, f'Nu = {nu:.2f}     asymmetry = {asym:.3f}', fontsize=16, va='center', ha='right', color='#14213D', fontweight='bold')
    fig.canvas.draw(); img = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()); plt.close(fig)
    return img, nu


frames = []; log = []; t = 0.0; dt = 1.0
def asymm(Sn): u = Sn[0, :topo.nu]; return float(cp.abs(u[1::2][CL]).max() / cp.abs(u[0::2]).max())
while t <= 440:
    img, nu = frame(S, t, asymm(S)); frames.append(img); log.append(dict(t=t, Nu=nu, asym=asymm(S)))
    for _ in range(1 if t < 30 else 4):
        _, jd = bs.b.flow_values(S[:, :topo.nu], cp.full(1, RE)); R = bs.residual(S, cp.full(1, RE))
        d = bs.flow_lin.solve(jd[:, take] + M[:, take] / dt, -R); S = S.copy(); S[:, bs.free] += d; t += dt
    print(log[-1], flush=True)
bs.close()
small = [f.resize((1050, 390), Image.LANCZOS) for f in frames]
durs = [1500] + [90] * (len(small) - 2) + [3000]
small[0].save(OUT / f'flow_symmetry_breaking{SUF}.gif', save_all=True, append_images=small[1:], duration=durs, loop=0, optimize=True)
frames[0].save(OUT / f'flow_frame_first{SUF}.png'); frames[-1].save(OUT / f'flow_frame_last{SUF}.png')
(OUT / f'flow_animation_log{SUF}.json').write_text(json.dumps(log, indent=1))
print('frames', len(frames), 'gif MB', (OUT / f'flow_symmetry_breaking{SUF}.gif').stat().st_size / 1e6)
