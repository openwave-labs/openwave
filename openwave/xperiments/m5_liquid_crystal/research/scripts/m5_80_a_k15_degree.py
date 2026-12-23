# M5.80, K-15
# reader A
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_a_k15_degree.py
"""K-15: does an invertible E keep the baryon number? Two objects: the ungauged degree of the top line, and the winding relative to the Higgs, V = H^-1 U (p. 34, B_3)."""
import numpy as np
rng=np.random.default_rng(5); eta=np.diag([-1.,1,1,1])
n=[(np.linalg.eigvalsh(E@eta@E.T)<0).sum() for E in rng.normal(size=(20000,4,4))]; print("M = E g^-1 E^T (p. 15, eq. (4)), 20000 random invertible E: number of negative eigenvalues always",set(n),"-> the top line is defined and separated wherever E is invertible (Sylvester)")
r=np.concatenate([np.linspace(0,12,24001)])
F=2*np.arctan(np.exp(0)*1/np.maximum(r,1e-12)**2)*1.0; F[0]=np.pi     # profile pi -> 0
def deg(a4,a):   # field (a4, a rhat) on R^3, hedgehog: degree from the unwound angle
    th=np.unwrap(np.arctan2(a,a4)); f=th-th[-1]; g=lambda x:(x-np.sin(x)*np.cos(x))/np.pi; return g(th[0])-g(th[-1])
u=(np.cos(F),np.sin(F))
print("degree of the top line u, fixed in time: %.4f"%deg(*u))
def E_of(F,rh):  # invertible E with top line u: rotation of e0 toward rhat, times diag(2,1,1,1)
    e=np.eye(4); v=np.r_[0,rh]; a=np.r_[1.,0,0,0]; c,s=np.cos(F),np.sin(F)
    O=e+(c-1)*(np.outer(a,a)+np.outer(v,v))+s*(np.outer(v,a)-np.outer(a,v)); return O@np.diag([2.,1,1,1])
d=[np.linalg.det(E_of(f,rng.normal(size=3)/1.0 if False else np.array([0,0,1.]))) for f in F[::600]]; print("det E on the profile: min %.3f, max %.3f"%(min(d),max(d)))
print("path of the Higgs vector, n_t = (1-t) e0 + t u (E and u untouched, n -> v e0 at infinity):")
for t in(0,.25,.45,.49,.51,.55,.75,1):
    h4=(1-t)+t*u[0]; h=t*u[1]; m=np.hypot(h4,h)
    # V = H^-1 U : for coaxial hedgehogs the angles subtract
    a=np.unwrap(np.arctan2(u[1],u[0]))-np.unwrap(np.arctan2(h,h4)); V=deg(np.cos(a),np.sin(a))
    print(f"  t={t}: min|n|/v = {m.min():.3f}, degree of n {deg(h4,h):+.3f}, degree of u {deg(*u):+.3f}, degree of V = H^-1 U {V:+.3f}")
print("-> at t = 1/2 the Higgs vanishes at the center; the relative winding jumps by one while det E stays 2: COUNTEREXAMPLE for the current B_3 of p. 34; the ungauged degree is constant")
print("derivation for the ungauged degree: E(t,x) invertible and continuous -> M has one negative eigenvalue -> continuous u: R x R^3 -> RP^3, constant at infinity -> lifts to S^3 (S^3 simply connected) -> degree is an integer and continuous in t -> constant")
print("FAILING INPUT, a path through det E = 0:")
fl=False
for t in(0,.4,.5,.6,1):
    a4=(1-t)*u[0]+t; a=(1-t)*u[1]; m=np.hypot(a4,a).min(); D=deg(a4,a); fl|=m<1e-2; print(f"  t={t}: smallest top amplitude {m:.3f} (det E proportional to it), degree {D:+.3f}")
print("flagged (det E reaches 0 where the degree changes):",fl)
