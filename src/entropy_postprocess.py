"""Entropy-generation postprocessing from saved P2/P2/P1 fields (no re-solve).

Returns area integrals over the fluid domain:
  G_T = int |grad theta|^2 dA                  (thermal, wall-temperature scaling)
  G_V = int Phi dA, Phi = 2(u_x^2+v_y^2)+(u_y+v_x)^2   (viscous, nondimensional)
  area
The paper's Eq.16-21 need T_in, Delta T, mu, L that it never states. Eq. forms used:
  N_T = Omega^2 |grad theta|^2/(1+Omega theta)^2,  N_V = Ec*Pr*Omega/(Re... ) etc. are applied in the report
  with the parameters stated there; G_T/area and G_V/area are the parameter-free ingredients.
"""
import numpy as np, sys, json
from pathlib import Path
from skfem import MeshTri, Basis, ElementTriP2, ElementVector, ElementTriP2G, Functional
from skfem.helpers import grad, dot

try:
    ElementTriP2G
except Exception:
    pass

@Functional
def gT(w): return dot(grad(w['t']),grad(w['t']))
@Functional
def gTw(w):
    o=w['omega'];return o**2*dot(grad(w['t']),grad(w['t']))/(1+o*w['t'].value)**2
@Functional
def phi(w):
    g=grad(w['u']);ux,uy,vx,vy=g[0][0],g[0][1],g[1][0],g[1][1]
    return 2*(ux**2+vy**2)+(uy+vx)**2
@Functional
def one(w): return 1+0*w.x[0]

def entropy(folder, omega=None):
    a=np.load(Path(folder)/'fields.npz')
    m=MeshTri(a['points'],a['triangles'])
    uv=Basis(m,ElementVector(ElementTriP2()),intorder=5)
    tb=Basis(m,ElementTriP2G() if len(a['temperature_coefficients'])!=m.nvertices else __import__('skfem').ElementTriP1(),intorder=5)
    assert np.allclose(uv.doflocs,a['velocity_doflocs']) and np.allclose(tb.doflocs,a['temperature_doflocs'])
    t=tb.interpolate(a['temperature_coefficients']);u=uv.interpolate(a['velocity_coefficients'])
    r={'area':float(one.assemble(tb)),'G_T':float(gT.assemble(tb,t=t)),'G_V':float(phi.assemble(uv,u=u))}
    if omega: r['G_T_omega']=float(gTw.assemble(tb,t=t,omega=omega))
    return r

if __name__=='__main__':
    for f in sys.argv[1:]: print(f, json.dumps(entropy(f)))
