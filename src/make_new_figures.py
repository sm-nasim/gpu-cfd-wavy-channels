"""Journal-style figures for GPU tiers, stability, optimization (+ outlet study if available)."""
import json, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.cache/matplotlib'))
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from build_full_validation_report import journal_style, STY
journal_style(); OUT = ROOT / 'results/report_figures'; OUT.mkdir(parents=True, exist_ok=True)
def save(fig, n): fig.savefig(OUT / f'{n}.pdf'); fig.savefig(OUT / f'{n}.png', dpi=600); plt.close(fig)

# 1. GPU tiers
d = json.load(open(ROOT / 'results/gpu_tiers/benchmark.json'))
meshes = ['200x32', '400x64', '600x96']; tiers = [('hybrid', 'CPU assembly + cuDSS', '#999999', '//'), ('hybrid_reuse', 'CPU assembly + cuDSS (analysis reuse)', '#0072B2', '..'), ('gpu_resident', 'GPU-resident (assembly + cuDSS)', '#D55E00', '')]
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.7)); w = 0.26; x = np.arange(3)
for i, (k, lab, c, h) in enumerate(tiers):
    v = [d['summary'][m]['median_seconds'][k] for m in meshes]
    axs[0].bar(x + (i - 1) * w, v, w, color=c, hatch=h, edgecolor='k', linewidth=.4, label=lab)
axs[0].set_yscale('log'); axs[0].set_xticks(x); axs[0].set_xticklabels([m.replace('x', '×') for m in meshes]); axs[0].minorticks_off()
axs[0].set_ylabel('Sweep wall time (s)'); axs[0].set_xlabel('Mesh'); axs[0].legend(loc='upper left', fontsize=6.5)
tri = [26112, 53248, 119040]
axs[1].plot(tri, [d['summary'][m]['speedup_resident_vs_hybrid'] for m in meshes], 'o-', color='#D55E00', label='vs CPU assembly + cuDSS')
axs[1].plot(tri, [d['summary'][m]['speedup_resident_vs_reuse'] for m in meshes], 's--', color='#0072B2', label='vs CPU assembly + cuDSS reuse')
axs[1].set_xlabel('Triangles'); axs[1].set_ylabel('Speed-up of GPU-resident solver'); axs[1].legend(loc='upper left')
for ax, l in zip(axs, 'ab'): ax.text(.97, .05, f'({l})', transform=ax.transAxes, ha='right')
fig.tight_layout(w_pad=1.5); save(fig, 'fig_gpu_tiers')

# 2. stability growth vs Re (400x64 confirmation + 200x32 outlet comparison)
s4 = json.load(open(ROOT / 'results/domain_study/stability_confirm_400x64.json'))
sd = json.load(open(ROOT / 'results/domain_study/stability_diagnostics.json'))
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.7))
for L in ('I', 'II', 'III'):
    for a, mk in ((0.5, 'o'), (0.6, 's')):
        r = [x for x in s4 if x['layout'] == L and x['alpha'] == a]
        axs[0].plot([x['Re'] for x in r], [x['growth'] for x in r], marker=mk, color=STY[L]['color'], ls=STY[L]['ls'], label=f'Case {L}, $\\alpha$={a}')
axs[0].axhline(0, color='k', lw=.6); axs[0].set_xlabel('$Re$'); axs[0].set_ylabel('Leading growth rate $\\sigma$'); axs[0].legend(fontsize=6, ncol=1, loc='lower right')
for Lx, ls in ((25.0, '-'), (45.0, '--')):
    for a, mk in ((0.5, 'o'), (0.6, 's')):
        r = [x for x in sd if x['length'] == Lx and x['alpha'] == a]
        axs[1].plot([x['Re'] for x in r], [x['growth'] for x in r], marker=mk, ls=ls, color='#0072B2' if a == 0.5 else '#D55E00', label=f'$\\alpha$={a}, outlet {Lx:g}$L$')
axs[1].axhline(0, color='k', lw=.6); axs[1].set_xlabel('$Re$'); axs[1].set_ylabel('$\\sigma$ (Case II, 200×32)'); axs[1].legend(fontsize=6, loc='upper left')
for ax, l in zip(axs, 'ab'): ax.text(.97, .05, f'({l})', transform=ax.transAxes, ha='right')
fig.tight_layout(w_pad=1.5); save(fig, 'fig_stability')

# 3. optimization histories + geometries
from gpu_solver import channel_height
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6))
for k, c, mk in (('peak', '#D55E00', 'o'), ('mean', '#0072B2', 's')):
    o = json.load(open(ROOT / f'results/gpu_optimization/opt_{k}_200x32.json'))
    axs[0].plot(range(len(o['log'])), [r[k] / o['log'][0][k] for r in o['log']], marker=mk, ms=3, color=c, label=f'objective: {k} wall $\\theta$')
axs[0].set_xlabel('Function/gradient evaluation'); axs[0].set_ylabel('Objective / initial'); axs[0].legend()
xx = np.linspace(0, 25, 2000)
for lab, xv, c, ls in (('start', [5, 12, .4, .4], 'k', '-'), ('opt. peak', json.load(open(ROOT / 'results/gpu_optimization/opt_peak_200x32.json'))['result']['x'], '#D55E00', '--'),
                        ('opt. mean', json.load(open(ROOT / 'results/gpu_optimization/opt_mean_200x32.json'))['result']['x'], '#0072B2', '-.')):
    axs[1].plot(xx, channel_height(xx, [(xv[0], 4, xv[2]), (xv[1], 4, xv[3])]), color=c, ls=ls, label=lab)
axs[1].axvspan(1, 20, color='#eeeeee', zorder=0); axs[1].set_xlabel('$x/L$'); axs[1].set_ylabel('Wall half-height $h/L$'); axs[1].legend(loc='upper right', fontsize=6.5)
for ax, l in zip(axs, 'ab'): ax.text(.03, .05, f'({l})', transform=ax.transAxes)
fig.tight_layout(w_pad=1.5); save(fig, 'fig_optimization')
print('ok')
