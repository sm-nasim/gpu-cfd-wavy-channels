"""Check the exact energy identity behind the paper's entropy number.

Multiplying the steady dimensionless energy equation  u.grad(theta) = (1/Pe) lap(theta)
(div u = 0, Pe = Re Pr) by theta and integrating over the channel gives, for theta=1 on
heated walls, theta=0 at the inlet, insulated unheated walls and zero outlet gradient:

  int |grad theta|^2 dA = Q_w - (Pe/2) int_out u theta^2 dy
                        = Pe int_out u theta (1 - theta/2) dy,      Q_w = int_hot d theta/dn ds = 38 Nu

Hence N = (1/A) int |grad theta|^2 dA (which reproduces the paper's Fig. 9) is fixed
entirely by Nu and outlet mixing; in particular N <= Pe*Qflow/(2A) = Re Pr/50 and
N = 0.76 Nu - (Pe/2A) int u theta^2.
"""
import json, sys, numpy as np
from pathlib import Path
from skfem import MeshTri, Basis, FacetBasis, ElementTriP2, ElementVector, Functional
sys.path.insert(0,str(Path(__file__).parent))
from entropy_postprocess import entropy

@Functional
def out_u_t(w): return w['u'].value[0]*w['t'].value
@Functional
def out_u_t2(w): return w['u'].value[0]*w['t'].value**2

def check(folder):
    folder=Path(folder);s=json.loads((folder/'summary.json').read_text())
    a=np.load(folder/'fields.npz');m=MeshTri(a['points'],a['triangles'])
    fac=m.facets_satisfying(lambda x:np.isclose(x[0],25.0))
    tb=FacetBasis(m,ElementTriP2(),facets=fac,intorder=6);ub=FacetBasis(m,ElementVector(ElementTriP2()),facets=fac,intorder=6)
    t=tb.interpolate(a['temperature_coefficients']);u=ub.interpolate(a['velocity_coefficients'])
    pe=s['Re']*s['Pr']
    I1=float(out_u_t.assemble(tb,u=u,t=t));I2=float(out_u_t2.assemble(tb,u=u,t=t))
    e=entropy(folder);A=e['area']
    Qw=s['wall_heat_reaction']*pe          # reaction heat / k
    lhs=e['G_T']
    rhs_wall=Qw-pe/2*I2
    rhs_out=pe*(I1-I2/2)
    return dict(folder=str(folder),Re=s['Re'],layout=s['layout'],alpha=s['alpha'],Nu=s['Nu_projected_reaction'],
                N=lhs/A,N_identity_wall=rhs_wall/A,N_identity_outlet=rhs_out/A,
                rel_err_wall=rhs_wall/lhs-1,rel_err_outlet=rhs_out/lhs-1,
                outlet_bulk_theta=I1/2,N_upper_bound=pe*2/(2*A),N_over_0p76Nu=lhs/A/(0.76*s['Nu_projected_reaction']))

if __name__=='__main__':
    for f in sys.argv[1:]: print(json.dumps(check(f)))
