# M5.80, K-20 (E6)
# reader A
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_a_k20_wall.py
"""K-20 (E6): wall of the pin with an oriented u."""
import sympy as sp
from math import *
from scipy.integrate import quad
F,m=92.2,138.04; print("inputs: F = 92.2, m = 138.04 (p. 9); printed 2 F^2 m = (133 MeV)^3 (p. 134); chi 0.2466 (p. 10); 0.93 MeV (p. 134; V-70)")
print("derivation: E/A = int (F^2/2) th'^2 + V(th); bound sigma = int_0^pi F sqrt(2V) dth. Even: V = F^2 m^2 sin^2(th)/2, minima at 0 and pi")
s=quad(lambda t:F*sqrt(2*.5*F*F*m*m*sin(t)**2),0,pi)[0]; print("bare even: sigma/(F^2 m) = %.6f, sigma^(1/3) = %.2f MeV (printed 133)"%(s/F/F/m,s**(1/3)))
s2=quad(lambda t:F*F*m*sqrt(sin(t)**2+.2466*sin(t)**4),0,pi)[0]; print("B2, with the quartic: sigma/(F^2 m) = %.4f, %.2f MeV"%(s2/F/F/m,s2**(1/3)))
h=5e5/F; 
f=lambda e,t:(1-e)*(1-cos(t))+e*.5*sin(t)**2
for e in(0,.06,.5,.51,.9,1):
    import numpy as np
    T=np.linspace(0,pi,20001); V=(1-e)*(1-np.cos(T))+e*.5*np.sin(T)**2; print(f"even share {e} of m^2: V(pi)/F^2m^2 = {V[-1]:.3f}, local minimum at u=-n: {V[-1]<V[-2]}, degenerate with u=n: {abs(V[-1])<1e-12}")
g=quad(lambda t:F*F*m*sqrt(2*(1-cos(t))),0,2*pi)[0]; print("odd pin: V(pi) = 2F^2m^2 is a maximum, no wall between u=n and u=-n; its 2pi soliton 8F^2m = %.1f MeV^3^(1/3) is a loop of S^3 and can be undone"%(g**(1/3)))
print("FAILING INPUT the odd pin as a wall between n and -n: flagged, V(pi) =",f(0,pi),"is not zero")
print("ratio of tensions (133/0.93)^3 = %.1e"%((133/.93)**3)); print("V-70: 0.93 MeV and the surface density of the source do not go together as a cube root; with 0.044 MeV instead the ratio is %.1e: the exclusion does not depend on which is meant"%((133/.044)**3))
print("-- E10, E11 (onset and pressure, added after the wall part; formula derived here)")
print("static pion field turned at rate mu about isospin: Omega = V(th) - F^2 mu^2 sin^2(th)/2. At mu = m: bare even: 0 for every angle; odd: F^2m^2(1-cos th)^2/2 >= 0; B2: F^2m^2 chi sin^4(th)/2 >= 0")
def pres(mu,V): 
    T=np.linspace(0,pi,200001); return -(V(T)-.5*F*F*mu*mu*np.sin(T)**2).min()
odd=lambda T:F*F*m*m*(1-np.cos(T)); ev=lambda T:.5*F*F*m*m*np.sin(T)**2; b2=lambda T:ev(T)+.5*F*F*m*m*.2466*np.sin(T)**4
for n,V in(("odd",odd),("bare even",ev),("B2",b2)): print(f"  {n}: gain at mu/m = 0.99: {max(pres(.99*m,V),0):.3g}, at 1.01: {pres(1.01*m,V)/197.327**3:.4f}, at 180 MeV: {pres(180,V)/197.327**3:.3f} MeV/fm^3 (p. 66 prints 3.04 for the odd pin)")
print("  bare even at mu = m is flat, so any further negative term decides ('already lowers the energy at threshold', p. 111)")
print("E12: T flips u, so c u.n -> -c u.n; with n -> -n it returns to c u.n; the Higgs potential and (Dn)^2 are even in n: the combined transformation holds")
