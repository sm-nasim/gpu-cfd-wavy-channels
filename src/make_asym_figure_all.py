"""Asymmetric vs symmetric steady branches, Cases I-III, alpha = 0.6 (25L, 400x64)."""
import json, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.cache/matplotlib'))
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from build_full_validation_report import journal_style
journal_style(); OUT = ROOT / 'results/report_figures'
fig, ax = plt.subplots(1, 2, figsize=(6.8, 2.5))
for lay, c, m in (('I', '#2a6fb0', 'o'), ('II', '#c2491d', 's'), ('III', '#3a8a3a', '^')):
    d = json.loads((ROOT / f'results/asymmetric_branch/case{lay}_a0.6_25L_400x64.json').read_text())['rows']
    a = {r['Re']: r for r in d if r['branch'] == 'asymmetric' and 'Nu' in r}; s = {r['Re']: r for r in d if r['branch'] == 'symmetric' and 'Nu' in r}
    R = sorted(set(a) & set(s)); ok = [x for x in R if s[x]['theta_min'] > -0.05 and a[x]['theta_min'] > -0.05]
    ax[0].plot(ok, [100 * (a[x]['Nu'] / s[x]['Nu'] - 1) for x in ok], '-' + m, color=c, ms=4, lw=1.2, label=f'Case {lay}')
    ax[1].plot(R, [a[x]['growth'] for x in R], '-' + m, color=c, ms=4, lw=1.2, label=f'Case {lay}, asymmetric')
    ax[1].plot(R, [s[x]['growth'] for x in R], '--' + m, color=c, mfc='none', ms=4, lw=1.0)
ax[0].axhline(0, color='0.5', lw=0.6); ax[0].set_xlabel('Re'); ax[0].set_ylabel(r'Nu$_{asym}$/Nu$_{sym}$ $-$ 1 (%)')
ax[0].legend(frameon=False, fontsize=7); ax[0].text(0.03, 0.92, '(a)', transform=ax[0].transAxes)
ax[1].axhline(0, color='0.5', lw=0.6); ax[1].set_xlabel('Re'); ax[1].set_ylabel(r'Leading growth rate $\sigma$')
ax[1].text(0.03, 0.92, '(b)', transform=ax[1].transAxes); ax[1].text(0.97, 0.80, 'symmetric (open, dashed)', transform=ax[1].transAxes, ha='right', fontsize=7)
ax[1].text(0.97, 0.12, 'asymmetric (filled)', transform=ax[1].transAxes, ha='right', fontsize=7)
fig.tight_layout(); fig.savefig(OUT / 'fig_asym_all.pdf'); fig.savefig(OUT / 'fig_asym_all.png', dpi=600)
