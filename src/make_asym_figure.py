"""Figure: symmetric vs asymmetric steady branches, Case I, alpha = 0.6 (25L, 400x64)."""
import json, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.cache/matplotlib'))
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from build_full_validation_report import journal_style
journal_style(); OUT = ROOT / 'results/report_figures'
d = json.loads((ROOT / 'results/asymmetric_branch/caseI_a0.6_25L_400x64.json').read_text())['rows']
br = {b: [r for r in d if r['branch'] == b and 'Nu' in r] for b in ('symmetric', 'asymmetric')}
fig, ax = plt.subplots(1, 2, figsize=(6.8, 2.6))
for b, c, m, ls, lab in (('symmetric', '#2a6fb0', 'o', '--', 'Symmetric (unstable)'), ('asymmetric', '#c2491d', 's', '-', 'Asymmetric (stable)')):
    R = np.array([r['Re'] for r in br[b]]); Nu = np.array([r['Nu'] for r in br[b]]); ok = np.array([r['theta_min'] > -0.05 for r in br[b]])
    ax[0].plot(R, Nu, ls, color=c, lw=1.2, label=lab)
    ax[0].plot(R[ok], Nu[ok], m, color=c, ms=4); ax[0].plot(R[~ok], Nu[~ok], m, mfc='none', color=c, ms=4)
    ax[1].plot(R, [r['asymmetry'] for r in br[b]], ls + m, color=c, lw=1.2, ms=4, label=lab)
ax[0].set_xlabel('Re'); ax[0].set_ylabel('Nu'); ax[0].legend(frameon=False, fontsize=7); ax[0].text(0.03, 0.92, '(a)', transform=ax[0].transAxes)
ax[1].set_xlabel('Re'); ax[1].set_ylabel(r'max$|v(x,0)|$ / max$|u|$'); ax[1].text(0.03, 0.92, '(b)', transform=ax[1].transAxes)
fig.tight_layout(); fig.savefig(OUT / 'fig_asym_branch.pdf'); fig.savefig(OUT / 'fig_asym_branch.png', dpi=600)
