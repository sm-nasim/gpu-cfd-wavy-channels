"""Full-amplitude (alpha=0.3-0.6) paper validation from the CUDA sweeps.

Inputs : runs/full_validation_gpu/<layout>_a<alpha>_<mesh>/re_<Re>/  (fields.npz, summary.json)
         data/published_table3_all_alpha.csv          (exact Table 3, Nu enhancement %)
         data/published_figure8_all_alpha_digitized.csv (Fig. 8, PF, +/-0.005)
         data/published_figure9_N_digitized.csv          (Fig. 9, N, +/-0.05-0.1)
Outputs: results/full_validation/ (CSV, JSON status, REPORT.md, journal-style PDF/PNG figures)

Entropy: the paper's Eq. 16-21 give N = S L^2/k averaged over the fluid area but never
state T_in, Delta T, mu or L. We test the parameter-free reading
    N = (1/A) int |grad theta|^2 dA      (thermal part, theta=(T-Tin)/(Tw-Tin))
and report the viscous integral (1/A) int Phi dA separately. Nothing is fitted.
"""
import csv, json, os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.ticker import AutoMinorLocator
from skfem import MeshTri, Basis, ElementTriP1, ElementTriP2, BilinearForm, LinearForm
from skfem.helpers import grad, dot
import sys
sys.path.insert(0,str(ROOT/'src'))
from entropy_postprocess import entropy
from build_paper_validation_report import p2_field, recovered_streamfunction

RUNS=ROOT/'runs/full_validation_gpu'
OUT=ROOT/'results/full_validation'; OUT.mkdir(parents=True,exist_ok=True)
ALPHAS=[0.3,0.4,0.5,0.6]; CASES=['I','II','III']; RES=[5,25,50,100,200,400]
MESHES=['400x64','600x96']
# Okabe-Ito (colour-blind safe) + distinct markers/line styles: identity never colour-alone.
STY={'straight':dict(color='#000000',marker='s',ls='-'),
     'I':dict(color='#D55E00',marker='o',ls='-'),
     'II':dict(color='#0072B2',marker='^',ls='--'),
     'III':dict(color='#009E73',marker='v',ls='-.')}

def journal_style():
    plt.rcParams.update({
        'font.family':'serif','font.serif':['Times New Roman','Times','Nimbus Roman','DejaVu Serif'],
        'mathtext.fontset':'stix','font.size':8,'axes.labelsize':9,'axes.titlesize':9,
        'legend.fontsize':7,'xtick.labelsize':8,'ytick.labelsize':8,
        'axes.linewidth':0.6,'lines.linewidth':1.0,'lines.markersize':4,
        'xtick.direction':'in','ytick.direction':'in','xtick.top':True,'ytick.right':True,
        'xtick.major.size':3.5,'ytick.major.size':3.5,'xtick.minor.size':2,'ytick.minor.size':2,
        'xtick.major.width':0.6,'ytick.major.width':0.6,'xtick.minor.visible':True,'ytick.minor.visible':True,
        'legend.frameon':False,'savefig.dpi':600,'savefig.bbox':'tight','savefig.pad_inches':0.02,
        'pdf.fonttype':42,'ps.fonttype':42})

def save(fig,name):
    fig.savefig(OUT/f'{name}.pdf');fig.savefig(OUT/f'{name}.png',dpi=600);plt.close(fig)

def folder(layout,alpha,mesh,re):
    a=0.4 if layout=='straight' else alpha
    return RUNS/f'{layout}_a{a}_{mesh}'/f're_{re}'

def delta_p(a):
    xy=a['points'];p=a['pressure'];m=[]
    for xx in [0,25]:
        idx=np.flatnonzero(np.isclose(xy[0],xx));idx=idx[np.argsort(xy[1,idx])]
        m.append(float(np.trapezoid(p[idx],xy[1,idx])/2))
    return m[0]-m[1]

def case_metrics(layout,alpha,mesh,re):
    f=folder(layout,alpha,mesh,re)
    s=json.loads((f/'summary.json').read_text());a=np.load(f/'fields.npz')
    e=entropy(f)
    return dict(layout=layout,alpha=alpha,mesh=mesh,Re=re,Nu=s['Nu_projected_reaction'],
                Nu_gradient=s['Nu_projected_boundary_gradient'],delta_p=delta_p(a),
                N_thermal=e['G_T']/e['area'],viscous_dissipation_mean=e['G_V']/e['area'],
                mass_imbalance=s['mass_imbalance_relative'],energy_imbalance=s['energy_imbalance_relative'],
                momentum_residual=s['momentum_residual'],theta_min=s['theta_min'],theta_max=s['theta_max'],
                flow_backend=(s.get('flow_solver_metrics') or {}).get('backend','cuda'),
                thermal_backend=s['thermal_backend'],source=str(f.relative_to(ROOT)))

def read(path): return list(csv.DictReader(open(path)))

def main():
    journal_style()
    t3=read(ROOT/'data/published_table3_all_alpha.csv')
    pf=read(ROOT/'data/published_figure8_all_alpha_digitized.csv')
    nd=read(ROOT/'data/published_figure9_N_digitized.csv')
    # Straight N is alpha-independent in the paper: use the cross-panel median (robust to marker occlusion).
    st_N={re:float(np.median([float(r['N']) for r in nd if r['case']=='straight' and int(r['Re'])==re and r['N']])) for re in RES}
    T3={(float(r['alpha']),int(r['Re_half_height']),c):float(r[f'case_{c}_enhancement_percent']) for r in t3 for c in CASES}
    PF={(float(r['alpha']),int(r['Re']),r['case']):float(r['PF']) for r in pf if r['PF']}
    NP={(float(r['alpha']),int(r['Re']),r['case']):float(r['N']) for r in nd if r['N'] and r['case']!='straight'}
    NU={(float(r['alpha']),int(r['Re']),r['case']):float(r['reading_uncertainty']) for r in nd}

    rows=[];avail=[]
    for mesh in MESHES:
        if not all(folder(l,a,mesh,400).joinpath('summary.json').exists() for l in CASES for a in ALPHAS) or not folder('straight',0,mesh,400).joinpath('summary.json').exists():
            print('incomplete mesh',mesh);continue
        avail.append(mesh)
        base={re:case_metrics('straight',0.4,mesh,re) for re in RES}
        for re in RES:
            b=base[re]
            rows.append(dict(b,alpha='',ER=1,enhancement_percent=0,enhancement_paper=0,PR=1,PF=1,PF_paper='',
                             N_paper=st_N[re],N_error_percent=100*(b['N_thermal']/st_N[re]-1)))
        for a in ALPHAS:
            for c in CASES:
                for re in RES:
                    m=case_metrics(c,a,mesh,re);b=base[re]
                    er=m['Nu']/b['Nu'];pr=m['delta_p']/b['delta_p'];pfv=er/pr**(1/3)
                    rows.append(dict(m,ER=er,enhancement_percent=100*(er-1),enhancement_paper=T3[(a,re,c)],
                        enhancement_diff_points=100*(er-1)-T3[(a,re,c)],
                        ER_error_percent=100*(er/(1+T3[(a,re,c)]/100)-1),
                        PR=pr,PF=pfv,PF_paper=PF.get((a,re,c),''),
                        PF_error_percent=100*(pfv/PF[(a,re,c)]-1) if (a,re,c) in PF else '',
                        N_paper=NP.get((a,re,c),''),N_reading_uncertainty=NU[(a,re,c)],
                        N_error_percent=100*(m['N_thermal']/NP[(a,re,c)]-1) if (a,re,c) in NP else ''))
    if not rows: raise SystemExit('no complete mesh')
    keys=sorted({k for r in rows for k in r},key=lambda k:list(rows[-1]).index(k) if k in rows[-1] else 99)
    with open(OUT/'full_comparison.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

    fine=avail[-1];R=[r for r in rows if r['mesh']==fine]
    # Outflow reverse flow makes the energy problem ill-posed (theta far below 0): excluded from statistics, shown separately.
    for r in rows: r['ill_posed_outflow']=bool(r['theta_min']<-0.05)
    def sel(c,a=None): return [r for r in R if r['layout']==c and (a is None or r['alpha']==a)]
    # ---- mesh sensitivity between the two meshes
    mesh_change={}
    if len(avail)==2:
        lo={(r['layout'],r['alpha'],r['Re']):r for r in rows if r['mesh']==avail[0]}
        for q in ['Nu','PF','N_thermal']:
            mesh_change[q]=max(abs(r[q]/lo[(r['layout'],r['alpha'],r['Re'])][q]-1)*100 for r in R)

    # ---- Figures: 2x2 panels (a)-(d) by alpha, paper = open markers, present = filled + line
    def panel_fig(qty,paper_key,ylabel,name,include_straight=False,err=None):
        fig,axs=plt.subplots(2,2,figsize=(7.0,5.2),sharex=True)
        for ax,a,lab in zip(axs.flat,ALPHAS,'abcd'):
            series=(['straight'] if include_straight else [])+CASES
            for c in series:
                rr=sel(c,'' if c=='straight' else a);st=STY[c]
                bad=[r for r in rr if r['ill_posed_outflow']]
                if bad: ax.plot([r['Re'] for r in bad],[r[qty] for r in bad],ls='none',marker='x',color=st['color'],ms=6,mew=1.2)
                rr=[r for r in rr if not r['ill_posed_outflow']]
                ax.plot([r['Re'] for r in rr],[r[qty] for r in rr],color=st['color'],ls=st['ls'],marker=st['marker'],
                        mfc=st['color'],mec=st['color'],label=f'{"Straight" if c=="straight" else "Case "+c} (present, GPU)')
                pp=[(r['Re'],r[paper_key]) for r in rr if r[paper_key]!='']
                if pp:
                    yerr=None if err is None else [err(c,a,re) for re,_ in pp]
                    ax.errorbar([p[0] for p in pp],[p[1] for p in pp],yerr=yerr,ls='none',marker=st['marker'],ms=6,
                                mfc='none',mec=st['color'],ecolor=st['color'],elinewidth=.5,capsize=1.5,
                                label=f'{"Straight" if c=="straight" else "Case "+c} (Al-Daamee et al.)')
            ax.text(0.03,0.95,f'({lab}) $\\alpha$ = {a}',transform=ax.transAxes,va='top')
            ax.set_xlim(0,420)
            ax.xaxis.set_minor_locator(AutoMinorLocator(2));ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        for ax in axs[1]: ax.set_xlabel('$Re$')
        for ax in axs[:,0]: ax.set_ylabel(ylabel)
        h,l=axs[0,0].get_legend_handles_labels()
        fig.legend(h,l,loc='lower center',ncol=4 if include_straight else 3,bbox_to_anchor=(0.5,-0.06),columnspacing=1.2,handlelength=2.2)
        fig.tight_layout(h_pad=0.6,w_pad=0.8);save(fig,name)
    panel_fig('enhancement_percent','enhancement_paper','$\\Delta Nu_{avg}$ (%)','fig_enhancement_table3')
    panel_fig('PF','PF_paper','$PF$','fig_performance_factor',err=lambda c,a,re:0.005)
    panel_fig('N_thermal','N_paper','$N$','fig_entropy_generation',include_straight=True,
              err=lambda c,a,re:NU.get((a,re,c),0.1))
    # Nu with straight
    fig,axs=plt.subplots(2,2,figsize=(7.0,5.2),sharex=True)
    for ax,a,lab in zip(axs.flat,ALPHAS,'abcd'):
        for c in ['straight']+CASES:
            rr=sel(c,'' if c=='straight' else a);st=STY[c]
            ax.plot([r['Re'] for r in rr],[r['Nu'] for r in rr],color=st['color'],ls=st['ls'],marker=st['marker'],
                    label='Straight' if c=='straight' else f'Case {c}')
            if c!='straight':
                b=sel('straight','')
                ax.plot([r['Re'] for r in rr],[bb['Nu']*(1+r['enhancement_paper']/100) for r,bb in zip(rr,b)],ls='none',
                        marker=st['marker'],ms=6,mfc='none',mec=st['color'],label=f'Case {c}, Table 3 x present straight')
        ax.text(0.03,0.95,f'({lab}) $\\alpha$ = {a}',transform=ax.transAxes,va='top');ax.set_xlim(0,420)
    for ax in axs[1]: ax.set_xlabel('$Re$')
    for ax in axs[:,0]: ax.set_ylabel('$Nu_{avg}$')
    h,l=axs[0,0].get_legend_handles_labels();fig.legend(h,l,loc='lower center',ncol=4,bbox_to_anchor=(.5,-.07))
    fig.tight_layout(h_pad=.6,w_pad=.8);save(fig,'fig_nusselt_all_alpha')
    # Parity plots
    fig,axs=plt.subplots(1,3,figsize=(7.0,2.5))
    for ax,(q,pk,lab,unc) in zip(axs,[('ER',None,'$ER$',0),('PF','PF_paper','$PF$',.005),('N_thermal','N_paper','$N$',.1)]):
        for c in CASES+(['straight'] if q=='N_thermal' else []):
            st=STY[c];rr=[r for r in R if r['layout']==c and not r['ill_posed_outflow']]
            if q=='ER': xs=[1+r['enhancement_paper']/100 for r in rr];ys=[r['ER'] for r in rr]
            else: pr=[(r[pk],r[q]) for r in rr if r[pk]!=''];xs=[p[0] for p in pr];ys=[p[1] for p in pr]
            ax.plot(xs,ys,ls='none',marker=st['marker'],mfc='none',mec=st['color'],ms=4,label='Straight' if c=='straight' else f'Case {c}')
        lo,hi=ax.get_xlim();lo=min(lo,ax.get_ylim()[0]);hi=max(hi,ax.get_ylim()[1])
        xx=np.array([lo,hi]);ax.plot(xx,xx,'k-',lw=.6);ax.plot(xx,xx*1.02,'k:',lw=.5);ax.plot(xx,xx*.98,'k:',lw=.5)
        ax.set_xlim(lo,hi);ax.set_ylim(lo,hi);ax.set_aspect('equal')
        ax.set_xlabel(f'{lab}, Al-Daamee et al.');ax.set_ylabel(f'{lab}, present (GPU)')
    axs[2].legend(loc='lower right',handletextpad=.2)
    axs[0].text(.04,.94,'(a)',transform=axs[0].transAxes,va='top');axs[1].text(.04,.94,'(b)',transform=axs[1].transAxes,va='top');axs[2].text(.04,.94,'(c)',transform=axs[2].transAxes,va='top')
    fig.tight_layout(w_pad=1.0);save(fig,'fig_parity')

    contours(fine)

    # ---- statistics
    def stats(key):
        v=[abs(r[key]) for r in R if r.get(key,'')!='' and r['layout']!='straight' and not r['ill_posed_outflow']]
        return dict(n=len(v),mean_abs=float(np.mean(v)),max_abs=float(np.max(v)))
    status={
      'overall_status':'CONDITIONAL FULL-AMPLITUDE REPRODUCTION (parabolic developed inlet); see limits',
      'meshes':avail,'compared_on':fine,'gpu':'all flow (Stokes+Newton) and thermal linear systems solved with CUDA cuDSS FP64 on NVIDIA A100',
      'cases':len([r for r in R if r['layout']!='straight']),
      'excluded_ill_posed_outflow':[(r['layout'],r['alpha'],r['Re']) for r in R if r['ill_posed_outflow']],
      'ER_vs_Table3_exact_percent':stats('ER_error_percent'),
      'enhancement_diff_percentage_points':stats('enhancement_diff_points'),
      'PF_vs_Fig8_digitized_percent':stats('PF_error_percent'),
      'N_vs_Fig9_digitized_percent':stats('N_error_percent'),
      'N_straight_vs_Fig9_percent':[r['N_error_percent'] for r in R if r['layout']=='straight'],
      'mesh_change_percent_max':mesh_change,
      'max_mass_imbalance':max(r['mass_imbalance'] for r in R),'max_energy_imbalance':max(r['energy_imbalance'] for r in R),
      'max_momentum_residual':max(r['momentum_residual'] for r in R),
      'entropy_definition':'N=(1/A) int |grad theta|^2 dA (thermal); viscous term reported separately; no fitted parameters',
      'not_validated':['printed uniform inlet (Eq. 7)','Bejan-number magnitudes (unstated Brinkman/temperature ratio)',
                       'Table 2 and Fig. 3 external benchmarks (different geometries)'],
    }
    (OUT/'validation_status.json').write_text(json.dumps(status,indent=2)+'\n')
    worst=sorted([r for r in R if r['layout']!='straight'],key=lambda r:-abs(r['enhancement_diff_points']))[:5]
    print(json.dumps(status,indent=1))
    print('largest enhancement differences (pp):',[(r['layout'],r['alpha'],r['Re'],round(r['enhancement_percent'],2),r['enhancement_paper']) for r in worst])

def element_thermal_entropy(folder):
    """Element-average |grad theta|^2 (exact quadrature of the P2 field; no nodal smoothing)."""
    a=np.load(folder/'fields.npz');m=MeshTri(a['points'],a['triangles'])
    tb=Basis(m,ElementTriP2(),intorder=5);g=tb.interpolate(a['temperature_coefficients']).grad
    dx=tb.dx;val=((g**2).sum(0)*dx).sum(1)/dx.sum(1)
    return a,np.maximum(val,1e-12)

def local_thermal_entropy(folder):
    """L2-projected |grad theta|^2 on P1 vertices for contouring."""
    a=np.load(folder/'fields.npz');m=MeshTri(a['points'],a['triangles'])
    from skfem import ElementTriP2
    from skfem.element import ElementTriP2 as P2
    tb=Basis(m,ElementTriP2(),intorder=5)
    p1=Basis(m,ElementTriP1(),intorder=5)
    t=tb.interpolate(a['temperature_coefficients'])
    M=BilinearForm(lambda u,v,w:u*v).assemble(p1)
    b=LinearForm(lambda v,w:dot(grad(w['t']),grad(w['t']))*v).assemble(p1,t=t)
    from scipy.sparse.linalg import spsolve
    return a,np.maximum(spsolve(M.tocsc(),b),1e-12)

def contours(mesh):
    """Fig. 4/5/10 analogues at alpha=0.4: streamlines (Re=50), theta (Re=50, 400), local N_T (Re=50, 400)."""
    lay=['I','II','III']
    def frame(ax,lab):
        ax.set_aspect('equal');ax.set_xlim(0,25);ax.set_ylim(-1.45,1.45)
        ax.set_yticks([-1,0,1]);ax.set_xticks([0,5,10,15,20,25]);ax.tick_params(labelsize=7)
        ax.text(-0.01,1.02,lab,transform=ax.transAxes,fontsize=8,va='bottom')
    # theta
    fig,axs=plt.subplots(3,2,figsize=(7.0,2.55),sharex=True,sharey=True)
    lv=np.linspace(0,1,21)
    for i,c in enumerate(lay):
        for j,re in enumerate([50,400]):
            a,tr=p2_field(folder(c,0.4,mesh,re));th=a['temperature_coefficients']
            cs=axs[i,j].tricontourf(tr,np.clip(th,0,1-1e-9),levels=lv,cmap='inferno')
            axs[i,j].tricontour(tr,th,levels=lv[1:-1:2],colors='w',linewidths=.2)
            frame(axs[i,j],f'({"abc"[i]}{j+1}) Case {c}, $Re$ = {re}')
    for ax in axs[-1]: ax.set_xlabel('$x/L$')
    for ax in axs[:,0]: ax.set_ylabel('$y/L$')
    fig.tight_layout(h_pad=.3,w_pad=.6)
    cb=fig.colorbar(cs,ax=axs,shrink=.85,pad=.015,ticks=[0,.25,.5,.75,1]);cb.set_label('$\\theta$');cb.ax.tick_params(labelsize=7)
    fig.text(0.01,-0.01,'Colour scale shows theta clipped to [0, 1]; raw FE bounds are in full_comparison.csv.',fontsize=6)
    save(fig,'fig_contour_temperature')
    # streamlines Re=50 and 400
    fig,axs=plt.subplots(3,2,figsize=(7.0,2.55),sharex=True,sharey=True)
    for i,c in enumerate(lay):
        for j,re in enumerate([50,400]):
            f=folder(c,0.4,mesh,re);a=np.load(f/'fields.npz')
            tr=mtri.Triangulation(a['points'][0],a['points'][1],a['triangles'].T)
            psi=recovered_streamfunction(a);sp=np.hypot(*a['velocity'])
            cs=axs[i,j].tricontourf(tr,np.clip(sp,0,2.4-1e-9),levels=np.linspace(0,2.4,25),cmap='viridis')
            q=2.0  # flow rate per depth: psi = 0 on the lower wall, 2 on the upper wall
            through=np.linspace(0,q,11)[1:-1]
            lo=psi.min();hi=psi.max()
            recirc=np.r_[np.linspace(lo,0,4)[:-1] if lo<-2e-3*q else [],np.linspace(q,hi,4)[1:] if hi>q+2e-3*q else []]
            recirc=recirc[(recirc<-2e-3*q)|(recirc>q*(1+2e-3))]
            axs[i,j].tricontour(tr,psi,levels=through,colors='w',linewidths=.35)
            if len(recirc):axs[i,j].tricontour(tr,psi,levels=np.sort(recirc),colors='#ff4d4d',linewidths=.35,linestyles='solid')
            frame(axs[i,j],f'({"abc"[i]}{j+1}) Case {c}, $Re$ = {re}')
    for ax in axs[-1]: ax.set_xlabel('$x/L$')
    for ax in axs[:,0]: ax.set_ylabel('$y/L$')
    fig.tight_layout(h_pad=.3,w_pad=.6)
    cb=fig.colorbar(cs,ax=axs,shrink=.85,pad=.015,ticks=[0,.6,1.2,1.8,2.4]);cb.set_label('$|\\mathbf{u}|/u_{in}$');cb.ax.tick_params(labelsize=7)
    save(fig,'fig_contour_streamlines')
    # local thermal entropy generation (log)
    fig,axs=plt.subplots(3,2,figsize=(7.0,2.55),sharex=True,sharey=True)
    lv=np.linspace(-3,3,25)
    for i,c in enumerate(lay):
        for j,re in enumerate([50,400]):
            f=folder(c,0.4,mesh,re);a,nt=element_thermal_entropy(f)
            tr=mtri.Triangulation(a['points'][0],a['points'][1],a['triangles'].T)
            cs=axs[i,j].tripcolor(tr,facecolors=np.clip(np.log10(nt),-3,3),cmap='magma',vmin=-3,vmax=3,shading='flat',rasterized=True)
            frame(axs[i,j],f'({"abc"[i]}{j+1}) Case {c}, $Re$ = {re}')
    for ax in axs[-1]: ax.set_xlabel('$x/L$')
    for ax in axs[:,0]: ax.set_ylabel('$y/L$')
    fig.tight_layout(h_pad=.3,w_pad=.6)
    cb=fig.colorbar(cs,ax=axs,shrink=.85,pad=.015,ticks=[-3,-2,-1,0,1,2,3]);cb.set_label('$\\log_{10} N_T$');cb.ax.tick_params(labelsize=7)
    save(fig,'fig_contour_entropy')

if __name__=='__main__': main()
