"""Two-panel validation figure for the README: (a) parity of Nu enhancement, all points; (b) enhancement vs Re at alpha = 0.6.
Output: results/presentation/fig_validation_pair.png"""
import csv, os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.cache/matplotlib'))
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'font.size': 11, 'axes.linewidth': 0.8,
                     'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True})
rows = [r for r in csv.DictReader(open(ROOT / 'results/full_validation/full_comparison.csv')) if r['mesh'] == '600x96' and r['enhancement_paper'] and r['layout'] != 'straight']
C = {'I': '#C8102E', 'II': '#F1BE48', 'III': '#444444'}; M = {'I': 'o', 'II': 's', 'III': '^'}
ex = lambda r: r['alpha'] == '0.6' and r['Re'] == '400'
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.2), dpi=300, gridspec_kw={'width_ratios': [1, 1.25]})
kept = [r for r in rows if not ex(r)]
for lay in ('I', 'II', 'III'):
    rr = [r for r in kept if r['layout'] == lay]
    a.scatter([float(r['enhancement_paper']) for r in rr], [float(r['enhancement_percent']) for r in rr], s=26, marker=M[lay], color=C[lay], edgecolor='black', linewidth=0.4, label=f'Case {lay}', zorder=3)
lim = [-5, 55]; a.plot(lim, lim, 'k', lw=0.8)
a.set_xlim(lim); a.set_ylim(lim); a.set_aspect('equal')
a.set_xlabel('Nu enhancement, paper (%)'); a.set_ylabel('Nu enhancement, GPU solver (%)'); a.legend(frameon=False, fontsize=9.5, loc='upper left')
a.text(0.97, 0.04, f'{len(kept)} points\nmean error {np.mean([abs(float(r["ER_error_percent"])) for r in kept]):.2f}%', transform=a.transAxes, ha='right', fontsize=10); a.set_title('(a)', loc='left', fontsize=11)
for lay in ('I', 'II', 'III'):
    rr = sorted([r for r in rows if r['layout'] == lay and r['alpha'] == '0.6'], key=lambda r: float(r['Re']))
    re_ = [float(r['Re']) for r in rr if not ex(r)]
    b.plot(re_, [float(r['enhancement_percent']) for r in rr if not ex(r)], '-', color=C[lay], lw=1.6, label=f'Case {lay}, GPU')
    b.scatter(re_, [float(r['enhancement_paper']) for r in rr if not ex(r)], s=34, marker=M[lay], facecolor='white', edgecolor=C[lay] if lay != 'II' else '#B8860B', linewidth=1.3, zorder=3, label=f'Case {lay}, paper')
b.set_xlabel('Re'); b.set_ylabel('Nu enhancement (%)'); b.set_title('(b)  α = 0.6', loc='left', fontsize=11)
b.legend(frameon=False, fontsize=9, ncol=2, loc='upper left')
fig.tight_layout(pad=0.4); fig.savefig(ROOT / 'results/presentation/fig_validation_pair.png')
d = np.array([float(r['enhancement_percent']) - float(r['enhancement_paper']) for r in kept]); print(len(kept), np.abs(d).mean(), (np.abs(d) <= 3).sum())
