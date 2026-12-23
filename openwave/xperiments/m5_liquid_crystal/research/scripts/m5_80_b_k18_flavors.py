# M5.80, K-18
# reader B
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_b_k18_flavors.py
"""K-18: two flavors."""
import itertools, math
def iv(f, *q):
    """q: (value, half-width) pairs; interval of f over all corners"""
    v=[f(*c) for c in itertools.product(*[(a-h,a,a+h) for a,h in q])]
    return min(v),max(v)
def meet(name, i, p, h):
    ok = i[0]<=p+h and i[1]>=p-h
    print("  %-46s recomputed [%.6g, %.6g]  printed %g +- %g  -> %s"%(name,i[0],i[1],p,h,"meets" if ok else "OUTSIDE"))
    return ok

import numpy as np
from scipy.linalg import expm
rng=np.random.default_rng(5)
def U(n): A=rng.normal(size=(n,n))+1j*rng.normal(size=(n,n)); A=A-A.conj().T; A-=np.trace(A)/n*np.eye(n); return expm(A)
def dep(n):
    w=0
    for _ in range(300):
        u=U(n); X=u+u.conj().T; d=np.zeros((n,n)); d[0,0],d[1,1]=.5,-.5; w=max(w,abs(np.trace(d@X)),abs(np.trace(d@X@X)))
    return w
a=dep(2); print("  SU(2): largest |tr tau3/2 (U+U+)^k|, k=1,2: %.1e -> no term in m_u-m_d"%a)
print("  derivation: U = c 1 + i s.tau, U+U+ = 2c 1, tr M(U+U+) = 2c(m_u+m_d); any function of it depends on m_u+m_d only")
print("  what the argument does not cover: terms on the field that are not functions of U+U+ (tr M(U-U+), its square, a term with the baryon current); the release leaves this open ('open: WZW', p.3)")
print("printed ranges of the strong m_n-m_p, MeV, that stand (A.43's are WITHDRAWN and left out):")
for x in("1.8 to 5.4  pp.3, 5, 134 (PRESENT) 'on the cards, by the projection used'","2.9 to 4.0 cranked, 5.0 projected  p.119 (RECORD)","1.16 to 2.00 times the data  p.5 Fig.2 (PRESENT) = %.2f to %.2f with 2.52"%(1.16*2.52,2*2.52),"2.1 'rest'  p.2 (PRESENT): measured difference less a Coulomb part, 2.118 on pp.39, 96: an anchor, not computed","2.52(17)(24) measured on the lattice (V-65); release 2.52(29); in quadrature %.2f"%math.hypot(.17,.24)): print("   ",x)
print("  low end 1.8: no standing place gives a computed value below 2.9; high end 5.4: none above 5.04+-0.01; Fig.2's low end needs %.2f >= 1.8: gap %.2f"%(1.155*2.52,1.155*2.52-1.8))
print("  distance of the ends from 2.52(29): 1.8 -> %.1f, 5.4 -> %.1f, 2.9 -> %.1f, 5.0 -> %.1f errors"%tuple((x-2.52)/.29 for x in(1.8,5.4,2.9,5.0)))
b=dep(3); print("FAILING INPUT, SU(3): %.2f -> %s"%(b,"flagged: a term in m_u-m_d" if b>1e-6 else "NOT FLAGGED"))
