"""Three small result plots of further GPU-solver results (Cardinal accent, journal style).
1. Entropy identity: paper's entropy number N vs the exact identity, all 78 cases (parity plot).
2. Pumping power: share of the conventional pumping power Δp·Q NOT dissipated inside the channel, per layout (high budget).
3. GPU sensitivities: tangent (GPU) vs brute-force re-solve, mean wall temperature w.r.t. block position.
Output: results/presentation/mini_entropy.png, mini_pumping.png, mini_sensitivity.png
"""
import csv, json, os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.cache/matplotlib'))
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

R = ROOT / 'results'; OUT = R / 'presentation'
CARD, GREY, LGREY = '#C8102E', '#5F5F5F', '#BFBFBF'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.linewidth': 0.7, 'axes.edgecolor': '#444444',
                     'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.major.size': 3, 'ytick.major.size': 3,
                     'axes.spines.top': False, 'axes.spines.right': False})
SIZE = (3.0, 2.15)

# 1 entropy identity ------------------------------------------------------------------------------------
rows = list(csv.DictReader(open(R / 'entropy_identity/identity_400x64.csv')))
N = np.array([float(r['N']) for r in rows]); Ni = np.array([float(r['N_identity_outlet']) for r in rows])
err = np.median(np.abs(np.array([float(r['rel_err_outlet']) for r in rows]))) * 100
fig, ax = plt.subplots(figsize=SIZE, dpi=300)
lim = [N.min() * 0.8, N.max() * 1.25]
ax.plot(lim, lim, color=LGREY, lw=1.2, zorder=1)
ax.scatter(N, Ni, s=14, color=CARD, edgecolor='white', linewidth=0.4, zorder=2)
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(lim); ax.set_ylim(lim)
from matplotlib.ticker import FixedLocator, NullLocator, FormatStrFormatter
for a_ in (ax.xaxis, ax.yaxis):
    a_.set_major_locator(FixedLocator([0.5, 1, 2, 5, 10])); a_.set_minor_locator(NullLocator()); a_.set_major_formatter(FormatStrFormatter('%g'))
ax.set_xlabel('N, volume integral'); ax.set_ylabel('N from Nu + outlet')
ax.text(0.04, 0.95, f'{len(N)} cases\nmedian error {err:.3f}%', transform=ax.transAxes, va='top', fontsize=8.5, color=GREY)
fig.tight_layout(pad=0.3); fig.savefig(OUT / 'mini_entropy.png', transparent=True); plt.close(fig)

# 2 pumping power ---------------------------------------------------------------------------------------
pts = list(csv.DictReader(open(R / 'second_law/second_law_points.csv')))
share = {}
for r in pts:
    if r['budget'] == 'high':
        P, D = float(r['pumping_work_nondim']), float(r['viscous_dissipation_integral'])
        share[r['layout']] = 100 * (P - D) / P
order = [l for l in ('straight', 'upstream', 'central', 'I', 'downstream') if l in share]
names = {'straight': 'straight', 'upstream': 'upstream', 'central': 'central', 'I': 'Case I', 'downstream': 'downstream'}
vals = [share[l] for l in order]; top = int(np.argmax(vals))
fig, ax = plt.subplots(figsize=SIZE, dpi=300)
b = ax.bar(range(len(order)), vals, color=[CARD if i == top else LGREY for i in range(len(order))], width=0.65)
for i, v in enumerate(vals): ax.text(i, v + 0.8, f'{abs(v):.0f}%', ha='center', fontsize=8, color=CARD if i == top else GREY, fontweight='bold' if i == top else None)
ax.set_xticks(range(len(order))); ax.set_xticklabels([names[l] for l in order], rotation=20, fontsize=8)
ax.set_ylabel('Δp·Q not dissipated (%)'); ax.set_ylim(0, max(vals) * 1.25)
fig.tight_layout(pad=0.3); fig.savefig(OUT / 'mini_pumping.png', transparent=True); plt.close(fig)

# 3 sensitivities ---------------------------------------------------------------------------------------
tan, bru = [], []
for name in ('upstream', 'downstream'):
    d = json.loads((R / f'shape_sensitivity/{name}_sensitivity_h0.001.json').read_text())
    b = d['bruteforce_both_blocks']['dmean']; t = b * (1 + d['bruteforce_both_blocks']['rel_err_mean'])
    tan.append(t * 1e4); bru.append(b * 1e4)
fig, ax = plt.subplots(figsize=SIZE, dpi=300)
x = np.arange(2); w = 0.36
ax.bar(x - w / 2, tan, w, color=CARD, label='GPU tangent')
ax.bar(x + w / 2, bru, w, color=LGREY, label='brute force')
ax.axhline(0, color='#444444', lw=0.7)
ax.set_xticks(x); ax.set_xticklabels(['upstream\nblocks', 'downstream\nblocks'], fontsize=8)
ax.set_ylabel('dθ$_{mean}$/ds  (×10$^{-4}$)'); ax.legend(frameon=False, fontsize=7.5, loc='lower left')
for i in range(2):
    e = 100 * abs(tan[i] - bru[i]) / abs(bru[i])
    ax.text(i, max(tan[i], bru[i], 0) + 0.12, f'{e:.1f}%', ha='center', fontsize=8, color=GREY)
ax.set_ylim(min(tan + bru) * 1.35, max(tan + bru) * 1.45)
fig.tight_layout(pad=0.3); fig.savefig(OUT / 'mini_sensitivity.png', transparent=True); plt.close(fig)
print('max share', max(vals), 'tangent', tan, 'brute', bru)
