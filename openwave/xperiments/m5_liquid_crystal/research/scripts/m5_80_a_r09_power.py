# M5.80, F-9, F-10
# reader A
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_a_r09_power.py
"""F-9, F-10: exact mass from the coupled equations of motion, then powers."""
import numpy as np
from math import log
F,v0,m0=92.2,246000.,138.04
print("inputs: F = 92.2, m = 138.04 (p. 9), v = 246 GeV (p. 33); pins c u.n (eq. (2), p. 9) and c (u.n)^2 (p. 10)")
def mass(c,v,n,F=F,h=1e-4):   # numerical Hessian of V(a,b) = -c v^n cos^n(a-b); kinetic F^2 a'^2/2 + v^2 b'^2/2
    V=lambda a,b:-c*v**n*np.cos(a-b)**n
    H=np.array([[V(h,0)+V(-h,0)-2*V(0,0),(V(h,h)-V(h,-h)-V(-h,h)+V(-h,-h))/4],[0,V(0,h)+V(0,-h)-2*V(0,0)]])/h/h; H[1,0]=H[0,1]
    k=np.array([F,v]); return np.sqrt(max(np.linalg.eigvalsh(H/np.outer(k,k))))
def power(n,Ff=lambda v:F,cf=lambda v:1.):
    c=1.; a,b=v0*.99,v0*1.01; return (log(mass(c*cf(b),b,n,Ff(b)))-log(mass(c*cf(a),a,n,Ff(a))))/log(b/a)
print("B1, c u.n, c and F fixed: power %.4f"%power(1)); print("bare even / B2, c (u.n)^2, c and F fixed: power %.4f"%power(2))
print("even form, coefficient falling as 1/v (source linear in v): power %.4f"%power(2,cf=lambda v:v0/v))
print("c of the odd pin from m: c = %.1f^3 MeV^3 (p. 8 prints 8.7)"%((m0**2/(v0*(F**-2+v0**-2)))**(1/3)))
p=power(1,Ff=lambda v:F*v/v0); print("FAILING INPUT F proportional to v: power %.4f, flagged %s"%(p,abs(p-.5)>.1))
print("-- F-10. m_pi^2 = a m_q + b m_q^2, share linear = a/(a + b m_q). Ke4: more than 94 percent (p. 119; V-66)")
def share(a,b): return a/(a+b)
print("quadratic spurion only (B2 as on p. 77): linear share",share(0,1),"-> excluded; power of m_pi in v 1; linear source: share",share(1,0),"-> passes; power 1/2")
for s in(.94,.5): print(f"mixed, linear share {s}: d ln m_pi/d ln v = {(s+2*(1-s))/2:.3f}")
print("chiral logarithm (V-67) at lbar3 = 3.53, 3.07, 3.41 (V-69): departure x lbar3/2 = "+", ".join("%.3f"%(.5*138.04**2/(4*np.pi*92.2)**2*l) for l in(3.53,3.07,3.41))+": a few percent at most, so it does not turn the test")
print("FAILING INPUT quadratic spurion with 95 percent linear part must pass:",share(.95,.05)>.94)
