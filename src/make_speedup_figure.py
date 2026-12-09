"""Journal-style grouped bar chart of the GPU speed-up. Output: results/presentation/fig_speedup.png"""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.cache/matplotlib'))
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'mathtext.fontset': 'dejavuserif', 'font.size': 11,
                     'axes.linewidth': 0.8, 'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': False, 'ytick.right': True,
                     'ytick.minor.visible': True})
mesh = ['200×32\n(13k elements)', '400×64\n(53k)', '600×96\n(119k)']
data = [('CPU assembly + GPU solve', (31.0, 106.0, 258.5), 'white', '////'),
        ('+ cuDSS analysis reuse', (22.8, 78.9, 197.4), '#9E9E9E', None),
        ('GPU-resident (this work)', (3.0, 6.7, 14.5), '#C8102E', None)]
fig, ax = plt.subplots(figsize=(9.2, 4.1), dpi=300)
x = np.arange(3); w = 0.26
for k, (lab, v, c, h) in enumerate(data):
    b = ax.bar(x + (k - 1) * w, v, w, color=c, edgecolor='black', linewidth=0.7, hatch=h, label=lab)
    for xi, vi in zip(x + (k - 1) * w, v): ax.text(xi, vi * 1.1, f'{vi:.1f}' if vi < 10 else f'{vi:.0f}', ha='center', va='bottom', fontsize=9.5)
for i in range(3):
    sp = data[0][1][i] / data[2][1][i]
    ax.annotate(f'{sp:.1f}×', xy=(x[i] + w, data[2][1][i] * 2.6), ha='center', fontsize=12, fontweight='bold', color='#C8102E')
ax.set_yscale('log'); ax.set_ylim(1, 1000); ax.set_ylabel('Wall time of one Re sweep (s)')
ax.set_xticks(x); ax.set_xticklabels(mesh); ax.set_xlabel('Mesh')
ax.legend(frameon=False, ncol=3, loc='upper center', bbox_to_anchor=(0.5, 1.13), fontsize=10.5, handlelength=1.5)
fig.tight_layout(pad=0.3); fig.savefig(ROOT / 'results/presentation/fig_speedup.png'); print('ok')
