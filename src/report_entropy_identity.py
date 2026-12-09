"""#1: verify N = Pe/A int_out u th(1-th/2) on every validation run; consistency check of Fig. 9 vs Table 3."""
import csv, json, os, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
sys.path.insert(0,str(ROOT/'src'))
import numpy as np, matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
from entropy_identity import check
from build_full_validation_report import journal_style, STY
OUT=ROOT/'results/entropy_identity';OUT.mkdir(parents=True,exist_ok=True)
mesh=sys.argv[1] if len(sys.argv)>1 else '400x64'
rows=[]
for d in sorted((ROOT/'runs/full_validation_gpu').glob(f'*_{mesh}')):
    for re in [5,25,50,100,200,400]:
        r=check(d/f're_{re}');r['folder']=str(Path(r['folder']).relative_to(ROOT));rows.append(r)
with open(OUT/f'identity_{mesh}.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
err=np.array([abs(r['rel_err_outlet']) for r in rows])
# Paper consistency: N_case/N_straight implied by Table 3 through our computed N/Nu ratio
t3={(float(r['alpha']),int(r['Re_half_height']),c):float(r[f'case_{c}_enhancement_percent']) for r in csv.DictReader(open(ROOT/'data/published_table3_all_alpha.csv')) for c in ['I','II','III']}
fig9={(float(r['alpha']),int(r['Re']),r['case']):float(r['N']) for r in csv.DictReader(open(ROOT/'data/published_figure9_N_digitized.csv')) if r['N']}
st={r['Re']:r for r in rows if r['layout']=='straight'}
cons=[]
for r in rows:
    if r['layout']=='straight':continue
    key=(r['alpha'],int(r['Re']),r['layout'])
    if key not in fig9:continue
    # implied N = (Table-3 Nu) x (our N/Nu ratio of this geometry): uses the identity's near-proportionality
    nu_paper=st[r['Re']]['Nu']*(1+t3[key]/100)
    cons.append(dict(alpha=r['alpha'],Re=r['Re'],layout=r['layout'],N_fig9=fig9[key],N_implied_by_table3=nu_paper*r['N']/r['Nu'],N_present=r['N']))
with open(OUT/'fig9_consistency.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=list(cons[0]));w.writeheader();w.writerows(cons)
by={a:np.median([c['N_fig9']/c['N_implied_by_table3']-1 for c in cons if c['alpha']==a and c['Re']>=50])*100 for a in [0.3,0.4,0.5,0.6]}
status=dict(mesh=mesh,cases=len(rows),identity_max_rel_err=float(err.max()),identity_median_rel_err=float(np.median(err)),
            N_over_0p76Nu_range=[float(min(r['N_over_0p76Nu'] for r in rows)),float(max(r['N_over_0p76Nu'] for r in rows))],
            fig9_minus_table3_implied_median_percent_Re_ge_50=by)
(OUT/'status.json').write_text(json.dumps(status,indent=1)+'\n');print(json.dumps(status,indent=1))
journal_style()
fig,axs=plt.subplots(1,2,figsize=(7.0,2.8))
for c in ['straight','I','II','III']:
    rr=[r for r in rows if r['layout']==c];st_=STY[c]
    axs[0].plot([r['N'] for r in rr],[r['N_identity_outlet'] for r in rr],ls='none',marker=st_['marker'],mfc='none',mec=st_['color'],label='Straight' if c=='straight' else f'Case {c}')
    axs[1].plot([0.76*r['Nu'] for r in rr],[r['N'] for r in rr],ls='none',marker=st_['marker'],mfc='none',mec=st_['color'])
lim=[0,8];axs[0].plot(lim,lim,'k-',lw=.6);axs[0].set_xlim(lim);axs[0].set_ylim(lim)
axs[0].set_xlabel('$N=A^{-1}\\int|\\nabla\\theta|^2\\,dA$ (volume integral)');axs[0].set_ylabel('$A^{-1}Pe\\int_{out}u\\,\\theta(1-\\theta/2)\\,dy$')
axs[1].plot(lim,lim,'k-',lw=.6);axs[1].set_xlim(lim);axs[1].set_ylim(lim)
axs[1].set_xlabel('$0.76\\,Nu_{avg}$ (wall heat flux $/A$)');axs[1].set_ylabel('$N$')
for ax,l in zip(axs,'ab'):ax.set_aspect('equal');ax.text(.04,.94,f'({l})',transform=ax.transAxes,va='top')
axs[0].legend(loc='lower right');fig.tight_layout(w_pad=2)
fig.savefig(OUT/'fig_entropy_identity.pdf');fig.savefig(OUT/'fig_entropy_identity.png',dpi=600)
