# M5.80, K-15
# reader B
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_b_k15_degree.py
"""K-15: degree of the top line and of the relative field, with E invertible and not."""
import numpy as np
rng=np.random.default_rng(3); eta=np.diag([-1.,1,1,1]); bad=0; gap=9
for _ in range(20000):
    E=rng.normal(size=(4,4)); w=np.linalg.eigvalsh(E@eta@E.T); bad+= (w<0).sum()!=1; gap=min(gap,w[1]-w[0])
print("20000 random invertible E: cases without exactly one negative eigenvalue of E g^-1 E^T:",bad,"; smallest gap %.2e > 0"%gap)
r=np.tan(np.linspace(0,np.pi/2-1e-5,40001))
def deg(a,b):       # hedgehog (a(r), b(r) rhat): degree = (1/pi)[F - sinF cosF] between the ends, F unwrapped
    F=np.unwrap(np.arctan2(b,a)); g=F-np.sin(F)*np.cos(F); return (g[0]-g[-1])/np.pi
def field(l): return (r*r-1)/(r*r+1)+l, 2*r/(r*r+1)
print("path n(x;l) = v[(r^2-1)/(r^2+1)+l, 2x/(1+r^2)], u = e0 constant, E = 1 (det E = 1 everywhere, always)")
for l in(2.,1.5,1.05,.95,.5,0.):
    a,b=field(l); print("  l=%.2f  min|n|/v=%.3f  det E=1  degree of the top line u: 0   winding of V=H^-1 U: %+.4f"%(l,np.hypot(a,b).min(),-deg(a,b)))
print("  -> the winding of the relative field, the baryon number of the gauged action (p.34), changes by one at the Higgs zero l=1 while E stays invertible")
print("pages that say the same: p.4 (PRESENT) 'at a Higgs zero the winding is released while E stays invertible (S)', 'B changes only at a Higgs zero'; p.132 'holds for the ungauged degree'")
print("FAILING INPUT, path through det E = 0 (E = |w| R(w), same w for the top line):")
D=[]
for l in(1.05,1.0,.95):
    a,b=field(l); m=np.hypot(a,b).min(); D.append(m); print("  l=%.2f  min det E = %.2e  degree of u: %s"%(l,m**4,"undefined" if m<1e-6 else "%+.4f"%deg(a,b)))
print("  flagged: det E reaches zero" if min(D)<1e-6 else "  NOT FLAGGED")
