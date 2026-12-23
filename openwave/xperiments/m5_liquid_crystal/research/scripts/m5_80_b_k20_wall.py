# M5.80, K-20
# reader B
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_b_k20_wall.py
"""K-20: quark mass powers and the wall."""
import itertools, math
def iv(f, *q):
    """q: (value, half-width) pairs; interval of f over all corners"""
    v=[f(*c) for c in itertools.product(*[(a-h,a,a+h) for a,h in q])]
    return min(v),max(v)
def meet(name, i, p, h):
    ok = i[0]<=p+h and i[1]>=p-h
    print("  %-46s recomputed [%.6g, %.6g]  printed %g +- %g  -> %s"%(name,i[0],i[1],p,h,"meets" if ok else "OUTSIDE"))
    return ok

from scipy.integrate import quad
print("inputs: F_pi=92.2, m_pi=138.04 (p.9); wall (133 MeV)^3 against (0.93 MeV)^3 (p.134); V-66..V-70")
for n,p in(("bare even pin",2),("B1 (m_q as the linear spurion)",1),("B2",2),("B3 (quadratic spurion, p.77)",2),("B4",1),("B5, share s even","1 and 2 mixed")): print("  %-34s m_pi^2 ~ m_q^%s"%(n,p))
print("  literature: V-67 m_pi^2 = 2B m_q[1 - (x/2) ln(L3^2/M^2)], V-68 describes lattice data to about 300 MeV; V-66 more than 94 percent from the condensate, the term linear in m_q")
x=138.04**2/(4*math.pi*88.0)**2
for l3 in(2.5,3.53): print("  curvature at the physical point, l3bar=%.2f, F=88.0 (V-68, V-69): %.1f percent of m_pi^2"%(l3,-50*x*l3))
F,m=92.2,138.04
w=lambda c:F*F*m*quad(lambda t:math.sin(t)*math.sqrt(1+c*math.sin(t)**2),0,math.pi)[0]
print("  derivation: L = (F^2/2)|du|^2 - (1/2)F^2 m^2 (x+chi x^2), x=sin^2 t; sigma = int F sqrt(2V) dt = F^2 m int sin t sqrt(1+chi sin^2 t) dt; chi=0: 2F^2 m")
meet("bare even pin, 2F^2 m, cube root 133",iv(lambda F,m:(2*F*F*m)**(1/3),(92.2,.05),(138.04,.005)),133,.5)
for c in(.2466,.25): print("  B2 with chi=%.4f: sigma = %.4f x 2F^2 m, cube root %.1f MeV"%(c,w(c)/(2*F*F*m),w(c)**(1/3)))
hc=197.3269804; kg=9.1093837139e-31/0.51099895069
s=lambda E:E**3/hc**2*kg*1e30; print("  V-70: (0.93 MeV)^3 = %.2e kg/m^2, printed there 3.85e-9 kg/m^2 = (%.3f MeV)^3; the wall (133 MeV)^3 = %.1f kg/m^2: above both, by %.0e and %.0e"%(s(.93),.93*(3.85e-9/s(.93))**(1/3),s(133),s(133)/s(.93),s(133)/3.85e-9))
print("  premise: u carries an orientation, u and -u differ. With u headless (the bare pin's own case, p.10) u = n and u = -n are one vacuum and there is no wall; the limit also needs a wall network that formed and stayed")
o=8*F*F*m; print("FAILING INPUT, the odd pin's closed wall (0 to 2 pi), 8F^2 m: cube root %.1f against 133 ->"%o**(1/3),"flagged" if abs(o**(1/3)-133)>.5 else "NOT FLAGGED")
