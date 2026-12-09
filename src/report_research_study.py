"""Aggregate isolated three-budget placement runs, preserving mesh provenance."""
import json,csv,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
PLAN=json.loads((ROOT/'cases/research_gap_study_plan.json').read_text())
OUT=ROOT/'results/research_study';OUT.mkdir(exist_ok=True)
DELTA={r['name']:r['translation_delta_L'] for r in PLAN['layouts']}

def main():
    rows=[]
    for budget in PLAN['power_budgets']:
        raw=json.loads((OUT/budget['label']/'run_manifest.json').read_text())['results']
        for c in ['straight','I']+list(DELTA):
            fine=next(r for r in raw if r['layout']==c and r['nx_requested']==400)
            coarse=next(r for r in raw if r['layout']==c and r['nx_requested']==200)
            assert abs(fine['power_error_percent'])<.3
            rows.append({'budget':budget['label'],'target_power_hat':budget['power_hat'],
                'layout':c,'delta_L':DELTA.get(c,''),'Re':fine['Re'],'power_error_percent':fine['power_error_percent'],
                'theta_peak':fine['heated_wall_theta_max'],'theta_mean':fine['heated_wall_theta_mean'],
                'peak_change_200_to_400_percent':100*abs(fine['heated_wall_theta_max']/coarse['heated_wall_theta_max']-1),
                'mean_change_200_to_400_percent':100*abs(fine['heated_wall_theta_mean']/coarse['heated_wall_theta_mean']-1),
                'heated_arclength':fine['heated_arclength'],'theta_min':fine['theta_min'],
                'mass_imbalance':fine['mass_imbalance_relative'],'energy_imbalance':fine['energy_imbalance_relative'],
                'source_folder':fine['source_folder'],'mesh':'400x64'})
    with (OUT/'operating_points.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    rankings=[]
    for b in PLAN['power_budgets']:
        r=[v for v in rows if v['budget']==b['label'] and v['layout'] in DELTA]
        rankings.append({'budget':b['label'],'best_peak':min(r,key=lambda v:v['theta_peak'])['layout'],
            'best_mean':min(r,key=lambda v:v['theta_mean'])['layout'],
            'straight_peak':next(v['theta_peak'] for v in rows if v['budget']==b['label'] and v['layout']=='straight')})
    status={'completed_operating_points':len(rows),'mesh_levels_per_point':2,'rankings_screening':rankings,
            'scope':'Consistent 400x64 screening dataset; selected 600x96 confirmations reported separately. Not all 21 cases are finest-grid validated.',
            'inlet':'Adopted developed parabolic inflow','GPU_for_these_flow_runs':False}
    (OUT/'study_status.json').write_text(json.dumps(status,indent=2)+'\n')
    fig,axes=plt.subplots(1,2,figsize=(12,5),constrained_layout=True)
    for b,color in zip(PLAN['power_budgets'],['#228466','#2768bd','#cf6a32']):
        r=sorted([v for v in rows if v['budget']==b['label'] and v['layout'] in DELTA],key=lambda v:v['delta_L'])
        for ax,key in zip(axes,['theta_peak','theta_mean']):
            ax.plot([v['delta_L'] for v in r],[v[key] for v in r],'o-',color=color,label=b['label']+' power')
            straight=next(v[key] for v in rows if v['budget']==b['label'] and v['layout']=='straight')
            ax.axhline(straight,ls=':',color=color,alpha=.6)
            ax.set_xlabel('Axial translation delta/L');ax.set_ylabel(key+' (theta_Q)');ax.grid(alpha=.25);ax.legend()
    fig.suptitle('Five placements at three matched-power budgets\nFixed total heating, developed inlet; 400x64 screening; dotted lines are straight baselines')
    fig.savefig(OUT/'three_budget_placement.png',dpi=180);fig.savefig(OUT/'three_budget_placement.pdf');plt.close(fig)
    print(json.dumps(status,indent=2))

if __name__=='__main__':main()
