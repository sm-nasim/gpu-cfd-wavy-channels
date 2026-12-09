"""Report first fixed-power/fixed-total-heating placement results."""
import csv,json,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
os.environ.setdefault('XDG_CACHE_HOME',str(ROOT/'.cache'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from build_paper_validation_report import p2_field
from skfem import MeshTri,Basis,ElementTriP2G
OUT=ROOT/'results/placement_extension';OUT.mkdir(exist_ok=True)
LAYOUTS=['straight','I','upstream','central','downstream']
LABELS={'straight':'Straight','I':'Published Case I','upstream':'Upstream','central':'Central','downstream':'Downstream'}
COLORS=['#555555','#ac65aa','#1b8d6d','#3176bb','#d97a32']


def wall_profile(path):
    a=np.load(path/'fields.npz');mesh=MeshTri(a['points'],a['triangles']);tb=Basis(mesh,ElementTriP2G())
    facets=mesh.boundary_facets();f=facets[np.all(mesh.p[1,mesh.facets[:,facets]]>0,axis=0)]
    ids=np.unique(np.r_[tb.nodal_dofs[0,mesh.facets[:,f]].ravel(),tb.facet_dofs[0,f]])
    x=tb.doflocs[0,ids];use=(x>=1-1e-10)&(x<=20+1e-10);ids=ids[use];ii=np.argsort(tb.doflocs[0,ids])
    return tb.doflocs[0,ids[ii]],a['temperature_coefficients'][ids[ii]]


def main():
    m=json.loads((OUT/'run_manifest.json').read_text());raw=m['results']
    grids=sorted(set(r['nx_requested'] for r in raw))
    assert len(grids)>=2
    assert all(any(r['layout']==c and r['nx_requested']==nx for r in raw) for nx in grids for c in LAYOUTS)
    fine=[next(r for r in raw if r['layout']==c and r['nx_requested']==grids[-1]) for c in LAYOUTS]
    previous={c:next(r for r in raw if r['layout']==c and r['nx_requested']==grids[-2]) for c in LAYOUTS}
    changes={r['layout']:100*abs(r['heated_wall_theta_max']/previous[r['layout']]['heated_wall_theta_max']-1) for r in fine}
    rows=[]
    for r in fine:
        c=r['layout'];rows.append({'layout':c,'Re':r['Re'],'power_hat':r['power_hat'],'power_error_percent':r['power_error_percent'],
            'theta_wall_max':r['heated_wall_theta_max'],'theta_wall_mean':r['heated_wall_theta_mean'],
            'heated_arclength':r['heated_arclength'],'delta_p_star':r['delta_p_star'],
            'relative_change_peak_last_mesh_percent':changes[c],'mass_imbalance_relative':r['mass_imbalance_relative'],
            'energy_imbalance_relative':r['energy_imbalance_relative'],'theta_min':r['theta_min'],
            'theta_max_nodal':r['theta_max'],'source_folder':r['source_folder']})
    with (OUT/'placement_comparison.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    selected=[r for r in fine if r['layout'] in ['upstream','central','downstream']]
    best=min(selected,key=lambda r:r['heated_wall_theta_max']);worst=max(selected,key=lambda r:r['heated_wall_theta_max'])
    reduction=100*(1-best['heated_wall_theta_max']/worst['heated_wall_theta_max'])
    baseline=fine[0]
    status={'inlet_assumption':'Fully developed parabolic inflow, explicitly adopted by user; not a confirmed reference-author setting.',
        'stage':'First local fixed-power budget; bounded comparison, not global optimization.',
        'target_power_hat':m['target_power_hat'],'temperature_scale':'theta_Q=k_fluid*(T-Tin)/Q_per_depth',
        'finest_nx':grids[-1],'grids_checked':grids,'mesh_change_peak_percent':changes,
        'best_of_translated_layouts':best['layout'],'peak_reduction_vs_worst_translated_percent':reduction,
        'translated_layout_ranking_largest_gap_exceeds_mesh_changes':reduction>2*max(changes[r['layout']] for r in selected),
        'straight_baseline_has_lowest_peak':baseline['heated_wall_theta_max']<min(r['heated_wall_theta_max'] for r in fine[1:]),
        'max_power_error_percent':max(abs(r['power_error_percent']) for r in fine),
        'max_mass_imbalance':max(r['mass_imbalance_relative'] for r in fine),
        'max_energy_imbalance':max(r['energy_imbalance_relative'] for r in fine),
        'max_total_heat_normalization_error':max(abs(r['wall_heat_reaction']*r['Re']*r['Pr']-1) for r in fine),
        'GPU_runs':False}
    (OUT/'extension_status.json').write_text(json.dumps(status,indent=2)+'\n')
    with PdfPages(OUT/'placement_extension_results.pdf') as pdf:
        fig,axes=plt.subplots(1,2,figsize=(12,6),constrained_layout=True)
        labels=[LABELS[r['layout']] for r in fine];x=np.arange(5)
        axes[0].bar(x,[r['heated_wall_theta_max'] for r in fine],color=COLORS,label='Peak')
        axes[0].plot(x,[r['heated_wall_theta_mean'] for r in fine],'ko--',label='Wall mean')
        axes[0].set_ylabel('theta_Q = k_fluid (T-Tin) / Q per depth');axes[0].legend()
        axes[1].bar(x,[r['Re'] for r in fine],color=COLORS);axes[1].set_ylabel('Matched-power Reynolds number')
        for ax in axes:ax.set_xticks(x,labels,rotation=20);ax.grid(axis='y',alpha=.25)
        fig.suptitle(f"Fixed pumping power and total heat: first placement comparison\nP_hat={m['target_power_hat']:,.0f}; developed inlet; alpha=0.4; Pr=6.93")
        fig.savefig(OUT/'placement_performance.png',dpi=190,bbox_inches='tight');pdf.savefig(fig);plt.close(fig)
        fig,axes=plt.subplots(2,1,figsize=(12,8),constrained_layout=True)
        for r,col in zip(fine,COLORS):
            c=r['layout'];xx,tt=wall_profile(ROOT/r['source_folder']);axes[0].plot(xx,tt,label=LABELS[c],color=col)
            series=[next(v for v in raw if v['layout']==c and v['nx_requested']==nx) for nx in grids]
            axes[1].plot([v['triangles'] for v in series],[v['heated_wall_theta_max'] for v in series],'o-',label=LABELS[c],color=col)
        axes[0].set_xlabel('x/L, heated upper wall');axes[0].set_ylabel('theta_Q');axes[0].legend(ncol=3)
        axes[1].set_xlabel('Triangle count (power rematched on each mesh)');axes[1].set_ylabel('Peak heated-wall theta_Q');axes[1].legend(ncol=3)
        for ax in axes:ax.grid(alpha=.25)
        fig.suptitle('Wall temperature profiles and mesh sensitivity\nPublished Case I has different block spacing; upstream/central/downstream isolate translation')
        fig.savefig(OUT/'wall_profiles_and_mesh.png',dpi=190,bbox_inches='tight');pdf.savefig(fig);plt.close(fig)
        fig,axes=plt.subplots(5,1,figsize=(12,10),constrained_layout=True)
        levels=np.linspace(0,max(r['heated_wall_theta_max'] for r in fine)*1.02,36)
        for ax,r in zip(axes,fine):
            a,tr=p2_field(ROOT/r['source_folder']);ax.set_rasterization_zorder(1)
            plot=ax.tricontourf(tr,a['temperature_coefficients'],levels=levels,cmap='inferno',extend='both',zorder=0)
            ax.set_xlim(0,25);ax.set_ylim(-1.45,1.45);ax.set_ylabel('y/L')
            ax.set_title(f"{LABELS[r['layout']]}: Re={r['Re']:.2f}, peak={r['heated_wall_theta_max']:.6f}; raw nodal min={r['theta_min']:.2e}",fontsize=10)
        axes[-1].set_xlabel('x/L');fig.colorbar(plot,ax=axes.tolist(),label='theta_Q',shrink=.7)
        fig.suptitle('Computed fixed-total-heating contours at matched pumping power\nCommon temperature scale; developed inlet; this heating condition differs from the paper')
        fig.savefig(OUT/'placement_temperature_contours.png',dpi=190,bbox_inches='tight');pdf.savefig(fig,dpi=190);plt.close(fig)
    lines=['# First fixed-power placement study','',
        'The project adopts developed parabolic inflow under the user-authorized assumption. The reference comparison remains qualified by this assumption. This extension changes the paper\'s isothermal walls to fixed total heating, and therefore has a different temperature metric.','',
        f"All layouts are matched to P_hat={m['target_power_hat']:,.0f}, with maximum power mismatch {status['max_power_error_percent']:.3f}%. Total heating is normalized by actual heated wall area and the temperature scale is theta_Q=k_fluid*(T-Tin)/Q_per_depth.",'',
        '| Layout | Re | Peak theta_Q | Mean wall theta_Q | Last mesh change in peak |','|---|---:|---:|---:|---:|']
    for r in fine:lines.append(f"| {LABELS[r['layout']]} | {r['Re']:.3f} | {r['heated_wall_theta_max']:.6f} | {r['heated_wall_theta_mean']:.6f} | {changes[r['layout']]:.3f}% |")
    lines+=['',f"Among the three translated layouts, {best['layout']} has the lowest computed peak; its peak is {reduction:.2f}% below {worst['layout']}. The straight baseline has the lowest peak among all five layouts: {status['straight_baseline_has_lowest_peak']}. No improvement over the straight channel is assumed or forced.",'',
        'Upstream, central and downstream have equal wave count and a fixed 3L gap. Published Case I has a different gap; its comparison changes both position and spacing. Physical pumping power is proportional to Re^3*delta_p_star*flow_star at fixed fluid and length scale. All cases use inlet and outlet at the same x/L stations.','',
        'Each mesh separately rematches pumping power. Mesh changes are observed sensitivity, not a formal uncertainty bound or a GCI. Peak heated-wall temperature includes within-edge quadratic extrema, rather than only vertex values. These are steady 2D constant-property results at one power budget; no global optimum, experimental validation or transient stability claim is made.','',
        f"Maximum relative mass imbalance: {status['max_mass_imbalance']:.3e}; heat imbalance: {status['max_energy_imbalance']:.3e}; total-heat normalization error: {status['max_total_heat_normalization_error']:.3e}. Raw small scalar undershoots are retained in the data and contour labels.",'',
        'Files: `placement_extension_results.pdf`, `placement_performance.png`, `wall_profiles_and_mesh.png`, `placement_temperature_contours.png`, `placement_comparison.csv`, `run_manifest.json` and `extension_status.json`.','',
        'This is the first local CPU extension. GPU implementation and equivalence/timing tests remain pending. A sparse-solver speedup must be measured separately from whole-simulation speedup.']
    (OUT/'extension_report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(status,indent=2))

if __name__=='__main__':main()
