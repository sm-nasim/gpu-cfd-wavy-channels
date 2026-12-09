"""Journal-quality contour figure, Case I, alpha = 0.6, Re = 200 (states from make_case1_contours.py).
(a, b) velocity magnitude with streamlines, symmetric vs asymmetric flow; (c, d) temperature.
Shared colour bars, black wall outline, heated section marked, fields rasterized at 600 dpi, lines/text vector.
"""
import json, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.cache/matplotlib'))
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.tri as mtri
from matplotlib.gridspec import GridSpec
from build_full_validation_report import journal_style
from prepare_su2_case import WAVES
from gpu_fem import Topology
from gpu_solver import morph_mesh, channel_height

journal_style()
plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.linewidth': 0.6,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.direction': 'in', 'ytick.direction': 'in'})
OUT = ROOT / 'results/report_figures'; LAYOUT = sys.argv[1] if len(sys.argv) > 1 else 'I'
st = np.load(ROOT / f'results/asymmetric_branch/case{LAYOUT}_Re200_states.npz')
meta = json.loads((ROOT / f'results/asymmetric_branch/case{LAYOUT}_Re200_contours.json').read_text())
topo = Topology(morph_mesh(400, 64)); blocks = [(s, e - s, 0.6) for s, e in WAVES[LAYOUT]]
LX = 25.0


def triang(xy):
    x, yr = xy; y = yr * channel_height(x, blocks); tr = mtri.Triangulation(x, y)
    xm, ym = x[tr.triangles].mean(1), y[tr.triangles].mean(1)
    tr.set_mask(np.abs(ym) > channel_height(xm, blocks) * 0.999); return tr


tv = triang(topo.uv.doflocs[:, 0::2]); tt = triang(topo.tb.doflocs)
# regular grid for streamlines (masked outside the fluid)
gx = np.linspace(0, LX, 2500); gy = np.linspace(-1.62, 1.62, 700); GX, GY = np.meshgrid(gx, gy)
inside = np.abs(GY) < channel_height(GX.ravel(), blocks).reshape(GX.shape) * 0.995
xw = np.linspace(0, LX, 4000); hw = channel_height(xw, blocks)

fig = plt.figure(figsize=(7.0, 5.0))
gs = GridSpec(4, 2, width_ratios=[1, 0.018], wspace=0.02, hspace=0.16, left=0.075, right=0.925, top=0.985, bottom=0.075)
_um = []
for _l in ('I', 'II', 'III'):                      # one colour scale shared by all three layouts
    _f = ROOT / f'results/asymmetric_branch/case{_l}_Re200_states.npz'
    if _f.exists():
        _d = np.load(_f)
        for _b in ('symmetric', 'asymmetric'): _u = _d[f'{_b}_S'][:topo.nu]; _um.append(np.hypot(_u[0::2], _u[1::2]).max())
vmax = float(np.ceil(max(_um) * 5) / 5)
for row, (branch, kind) in enumerate([('symmetric', 'u'), ('asymmetric', 'u'), ('symmetric', 't'), ('asymmetric', 't')]):
    ax = fig.add_subplot(gs[row, 0])
    if kind == 'u':
        u = st[f'{branch}_S'][:topo.nu]; ux, uy = u[0::2], u[1::2]
        cf = ax.tricontourf(tv, np.hypot(ux, uy), levels=np.linspace(0, vmax, 65), cmap='viridis')
        # stream function psi(x, y) = integral of u dy from the lower wall (u = 0 outside the fluid, no-slip walls)
        U = mtri.LinearTriInterpolator(tv, ux)(GX, GY).filled(0.0); U[~inside] = 0.0
        seg = 0.5 * (U[1:] + U[:-1]) * np.diff(gy)[:, None]
        pb = np.concatenate([np.zeros((1, gx.size)), np.cumsum(seg, axis=0)])           # integrated up from the lower wall
        Q = np.median(pb[-1]); pt = Q - (pb[-1] - pb)                                     # integrated down from the upper wall
        hgrid = channel_height(gx, blocks)[None, :]; w = np.clip((hgrid - GY) / (2 * hgrid), 0, 1)
        psi = np.ma.masked_where(~inside, w * pb + (1 - w) * pt)
        ax.contour(GX, GY, psi, levels=np.linspace(0, Q, 13)[1:-1], colors='white', linewidths=0.4)
        rec = np.r_[-np.array([0.002, 0.008, 0.02]) * Q, Q + np.array([0.002, 0.008, 0.02]) * Q]
        ax.contour(GX, GY, psi, levels=np.sort(rec), colors='#ff9f1c', linewidths=0.4)
        if row == 0: cfu = cf
    else:
        cf = ax.tricontourf(tt, np.clip(st[f'{branch}_th'], 0, 1), levels=np.linspace(0, 1, 65), cmap='inferno')
        ax.tricontour(tt, np.clip(st[f'{branch}_th'], 0, 1), levels=[0.1, 0.3, 0.5, 0.7, 0.9], colors='white', linewidths=0.25, alpha=0.7)
        if row == 2: cft = cf
    for c in cf.collections if hasattr(cf, 'collections') else [cf]: c.set_rasterized(True)
    heated = (xw >= 1) & (xw <= 20)
    for sgn in (1, -1):
        ax.plot(xw, sgn * hw, 'k', lw=0.8)
        ax.plot(xw[heated], sgn * hw[heated], color='#d62728', lw=1.0, solid_capstyle='butt')
    ax.set_xlim(0, LX); ax.set_ylim(-1.75, 1.75); ax.set_aspect('equal'); ax.set_yticks([-1, 0, 1]); ax.set_ylabel('$y/L$')
    ax.set_xticks(np.arange(0, 26, 5)); ax.minorticks_off(); ax.tick_params(which='both', top=False, right=False)
    for sp in ax.spines.values(): sp.set_visible(False)
    if row < 3: ax.tick_params(which='both', bottom=False, labelbottom=False)
    else: ax.set_xlabel('$x/L$')
    m = meta[branch]
    lab = f'({"abcd"[row]})  {"Symmetric" if branch == "symmetric" else "Asymmetric"}, {"$|\\mathbf{u}|$" if kind == "u" else "$\\theta$"}'
    ax.set_title(lab, loc='left', fontsize=7.5, pad=1.5)
    ax.set_title(f'Nu = {m["Nu"]:.2f},  $\\sigma$ = {m["growth"]:+.2f}', loc='right', fontsize=7.5, pad=1.5)
cbu = fig.colorbar(cfu, cax=fig.add_subplot(gs[0:2, 1]), ticks=np.arange(0, vmax + 1e-9, 1.0)); cbu.set_label('$|\\mathbf{u}|/U_{m}$')
cbt = fig.colorbar(cft, cax=fig.add_subplot(gs[2:4, 1]), ticks=np.linspace(0, 1, 6)); cbt.set_label('$\\theta$')
for cb in (cbu, cbt): cb.ax.tick_params(labelsize=7, width=0.5); cb.outline.set_linewidth(0.5); cb.solids.set_rasterized(True)
fig.savefig(OUT / f'fig_case{LAYOUT}_contours.pdf', dpi=600); fig.savefig(OUT / f'fig_case{LAYOUT}_contours.png', dpi=600)
print('saved')
