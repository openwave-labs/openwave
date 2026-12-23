# M5.80, K-13
# reader B
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_b_k13_powers.py
"""K-13: power of m_pi in v for each candidate, numerically from the 2x2 tilt problem."""
import math
import numpy as np
F0,v0=92.2,246e3; print("inputs: F_pi=92.2, v=246 GeV (p.10); held fixed: c, g, F_pi, Lambda_QCD unless said")
def mpi(pot,v,F):
    # one plane: u=(cos a, sin a), n=v(cos b, sin b); kinetic F^2 a'^2/2 + v^2 b'^2/2; V=pot(a-b, v)
    h=1e-3; k=(pot(h,v)-2*pot(0,v)+pot(-h,v))/h**2     # V''
    K=np.array([[k/F**2,-k/F/v],[-k/F/v,k/v**2]]); w=np.linalg.eigvalsh(K); return math.sqrt(w[1]),w[0]
P={"bare even pin, -c (u.n)^2":(lambda t,v:-v**2*math.cos(t)**2),"B1, -c u.n":(lambda t,v:-v*math.cos(t)),
"B2, even with its quartic, both x v^2":(lambda t,v:v**2*(math.sin(t)**2+.2466*math.sin(t)**4)),"B3, quadratic spurion (p.77)":(lambda t,v:v**2*math.sin(t)**2),
"B4, quark mass m0 = y v in the level":(lambda t,v:-v*math.cos(t)),"B5, share s=0.06 even":(lambda t,v:-(.94*v/v0*math.cos(t)*2+.06*(v/v0)**2*math.cos(t)**2))}
pr={"bare even pin, -c (u.n)^2":1,"B1, -c u.n":.5,"B2, even with its quartic, both x v^2":1,"B3, quadratic spurion (p.77)":1,"B4, quark mass m0 = y v in the level":.5}
def slope(p,mv=0): e=1e-3; f=lambda q:math.log(mpi(p,v0*q,F0*(q if mv else 1))[0]); return (f(1+e)-f(1-e))/(math.log(1+e)-math.log(1-e))
for n,p in P.items(): print("  %-42s d ln m_pi/d ln v = %.4f   printed %s   massless common tilt %.1e"%(n,slope(p),pr.get(n,"not printed"),abs(mpi(p,v0,F0)[1])))
c=138.04**2/(v0*(F0**-2+v0**-2)); print("  c from m_pi^2=c v(F^-2+v^-2): (%.2f MeV)^3, printed (8.7 MeV)^3 (p.8)"%c**(1/3))
print("  sentence of p.9 (PRESENT): 'a pin on the field alone would give m_pi ~ v'; p.3 and p.134 count B1, odd, among the pins on the field alone; B1's power is 1/2 (above; p.77) -> the sentence holds for the even pins only")
print("  sentence of p.9 on the coefficient: the even power 1 needs c independent of v (p.35 says so)")
print("  factor two for the deuteron: not computed; conditions as printed: 'its coefficient does not depend on v (an assumption, not forced)' (p.35); 'only at fixed Lambda_QCD' (p.237)")
s=slope(P["B1, -c u.n"],1); print("FAILING INPUT, F_pi moving with v: B1 slope %.4f against 0.5 ->"%s,"flagged" if abs(s-.5)>.01 else "NOT FLAGGED")
