"""Second-law (entropy-generation) evaluation of the matched-pumping-power, fixed-heat designs.

Uses the saved 400x64 placement (21 points) and wave-length fields; no re-solve.
Dimensional per-unit-depth entropy generation (Bejan):
  S'_T = (Q^2/k) int |grad* th|^2 / (T_in + (Q/k) th)^2 dA*
  S'_V = mu U^2   int Phi*        / (T_in + (Q/k) th)   dA*,   U = Re nu / L
with th = k (T - T_in)/Q (saved fixed-heat scaling), water at 20 C, T_in = 293.15 K.
Check: int Phi* dA* must equal the mechanical pumping work dp* x flow* x Re (exact energy balance
for the Laplacian form with no-slip walls), tested per case.
Ranking robustness: L in {0.5, 1, 2} mm, Q/k in {500, 1000, 2000} K.
"""
import csv, json, os, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
from skfem import MeshTri, Basis, ElementTriP2, ElementVector, Functional
from skfem.helpers import grad, dot
from build_full_validation_report import journal_style, STY, delta_p
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

OUT=ROOT/'results/second_law'; OUT.mkdir(parents=True,exist_ok=True)
K,MU,NU,TIN=0.598,1.002e-3,1.004e-6,293.15

@Functional
def fT(w):
    return dot(grad(w['t']),grad(w['t']))/(w['tin']+w['s']*w['t'].value)**2
@Functional
def fV(w):
    g=grad(w['u']);return (2*(g[0][0]**2+g[1][1]**2)+(g[0][1]+g[1][0])**2)/(w['tin']+w['s']*w['t'].value)
@Functional
def fPhi(w):
    g=grad(w['u']);return 2*(g[0][0]**2+g[1][1]**2)+(g[0][1]+g[1][0])**2

def load(folder):
    a=np.load(ROOT/folder/'fields.npz');s=json.loads((ROOT/folder/'summary.json').read_text())
    m=MeshTri(a['points'],a['triangles'])
    tb=Basis(m,ElementTriP2(),intorder=6);ub=Basis(m,ElementVector(ElementTriP2()),intorder=6)
    assert np.allclose(tb.doflocs,a['temperature_doflocs'])
    return s,a,tb,ub,tb.interpolate(a['temperature_coefficients']),ub.interpolate(a['velocity_coefficients'])

def evaluate(folder,L,QK):
    s,a,tb,ub,t,u=load(folder);re=s['Re'];U=re*NU/L;Q=QK*K
    tq=tb.interpolate(a['temperature_coefficients'])
    ST=Q**2/K*float(fT.assemble(tb,t=tq,tin=TIN,s=QK))
    tv=tq  # same mesh and quadrature order, so quadrature points coincide
    SV=MU*U**2*float(fV.assemble(ub,u=u,t=tv,tin=TIN,s=QK))
    return ST,SV

def mech_check(folder):
    s,a,tb,ub,t,u=load(folder)
    phi=float(fPhi.assemble(ub,u=u))
    work=delta_p(a)*2.0*s['Re']        # dp* (rho U^2) x flow (2 U L) / (mu U^2/L^2 x L^2) = dp* flow* Re
    return phi,work

def main():
    journal_style()
    pts=list(csv.DictReader(open(ROOT/'results/research_study/operating_points.csv')))
    for r in csv.DictReader(open(ROOT/'results/wave_length_study/comparison.csv')):
        if r['nx_requested']=='400':
            pts.append(dict(budget='middle',layout=f"length{r['block_length_L']}",Re=r['Re'],source_folder=r['source_folder'],
                            theta_peak=r['heated_wall_theta_max'],theta_mean=r['heated_wall_theta_mean'],delta_L=''))
    rows=[]
    for p in pts:
        phi,work=mech_check(p['source_folder'])
        for L in (0.5e-3,1e-3,2e-3):
            for QK in (500.,1000.,2000.):
                ST,SV=evaluate(p['source_folder'],L,QK)
                rows.append(dict(budget=p['budget'],layout=p['layout'],Re=float(p['Re']),L_mm=L*1e3,Q_over_k_K=QK,
                                 S_thermal=ST,S_viscous=SV,S_total=ST+SV,Be=ST/(ST+SV),
                                 theta_peak=float(p['theta_peak']),theta_mean=float(p['theta_mean']),
                                 viscous_dissipation_integral=phi,pumping_work_nondim=work,
                                 mechanical_balance_error=phi/work-1,source=p['source_folder']))
        print(p['budget'],p['layout'],f"mech balance err {phi/work-1:+.2e}",flush=True)
    with open(OUT/'second_law_points.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    # rankings
    summary={}
    for b in ['low','middle','high']:
        for L in (0.5,1,2):
            for QK in (500.,1000.,2000.):
                rr=sorted([r for r in rows if r['budget']==b and r['L_mm']==L and r['Q_over_k_K']==QK and not r['layout'].startswith('length')],key=lambda r:r['S_total'])
                summary[f'{b}|L={L}mm|Q/k={QK:g}K']=[(r['layout'],round(r['S_total'],6),round(r['Be'],4)) for r in rr]
    rr=[r for r in rows if r['layout'].startswith('length') and r['L_mm']==1 and r['Q_over_k_K']==1000]
    summary['wave_length_middle|L=1mm|Q/k=1000K']=[(r['layout'],round(r['S_total'],6),round(r['Be'],4)) for r in sorted(rr,key=lambda r:r['S_total'])]
    base=[r for r in rows if r['L_mm']==1 and r['Q_over_k_K']==1000]
    stable={}
    for b in ['low','middle','high']:
        orders={k:[x[0] for x in v] for k,v in summary.items() if k.startswith(b+'|')}
        stable[b]=dict(identical_order_all_parameters=len({tuple(o) for o in orders.values()})==1,
                       best_each=sorted({o[0] for o in orders.values()}))
    status=dict(parameters=dict(fluid='water 20C',k=K,mu=MU,nu=NU,T_in=TIN,L_mm=[0.5,1,2],Q_over_k_K=[500,1000,2000]),
                max_abs_mechanical_balance_error=max(abs(r['mechanical_balance_error']) for r in rows),
                ranking_stability=stable,rankings=summary)
    (OUT/'second_law_status.json').write_text(json.dumps(status,indent=1)+'\n')
    # figure: S_total vs layout per budget at the base parameters, plus Be
    order=['straight','I','upstream','shift2','central','shift6','downstream']
    fig,axs=plt.subplots(1,2,figsize=(7.0,2.6))
    mk={'low':('o','#0072B2','-'),'middle':('s','#D55E00','--'),'high':('^','#009E73','-.')}
    for b,(m,c,ls) in mk.items():
        rr={r['layout']:r for r in base if r['budget']==b}
        s0=rr['straight']['S_total']
        axs[0].plot(range(len(order)),[rr[o]['S_total']/s0 for o in order],marker=m,color=c,ls=ls,label=f'{b.capitalize()} budget')
        axs[1].plot(range(len(order)),[rr[o]['Be'] for o in order],marker=m,color=c,ls=ls,label=f'{b.capitalize()} budget')
    for ax,lab,yl in zip(axs,'ab',["$S'_{gen}/S'_{gen,straight}$",'$Be$']):
        ax.set_xticks(range(len(order)));ax.set_xticklabels(['Straight','I','Up.','Shift 2','Central','Shift 6','Down.'],rotation=35,ha='right')
        ax.minorticks_off();ax.yaxis.set_minor_locator(matplotlib.ticker.AutoMinorLocator(2))
        ax.set_ylabel(yl);ax.text(.03,.95,f'({lab})',transform=ax.transAxes,va='top')
    axs[0].legend(loc='upper right');fig.tight_layout(w_pad=1.2)
    fig.savefig(OUT/'fig_second_law_placement.pdf');fig.savefig(OUT/'fig_second_law_placement.png',dpi=600)
    print(json.dumps({k:v for k,v in status.items() if k!='rankings'},indent=1))
    for k in ['low|L=1mm|Q/k=1000K','middle|L=1mm|Q/k=1000K','high|L=1mm|Q/k=1000K','wave_length_middle|L=1mm|Q/k=1000K']:
        print(k,summary[k])

if __name__=='__main__': main()
