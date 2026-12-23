# M5.80, J-11, J-12
# refutation attempt 2
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_x2_j11_j12_length.py
"""J-11, J-12: a02 at tree level as a function of chi, and the largest even share.
Own derivation of the amplitude from the potential, by expansion with sympy, before the numbers."""
import sympy as sp, numpy as np
from scipy.stats import norm
# Amplitude A(s) = (s - 4 chi m^2)/F^2 derived: sigma-model coordinates, pi^a tangent, u0 = sqrt(1-pi^2/F^2)
F,m,c,s,t,u=sp.symbols("F m chi s t u"); 
# L4 = (pi.dpi)^2/(2F^2) - (m^2 chi/(2F^2)) (pi^2)^2 : x = 1-u0^2 = pi^2/F^2, V = F^2 m^2 (x + chi x^2)/2
# contact vertex: (d^ab d^cd): from (pi.dpi)^2/2F^2 = (d(pi^2))^2/8F^2 -> s/F^2 ; from quartic -> -4 chi m^2/F^2
A=(s-4*c*m**2)/F**2
T2=A.subs(s,t)+A.subs(s,u); a2=sp.simplify(T2.subs({t:0,u:0})/(32*sp.pi)); print("a02 =",a2,"(p. 99 prints -8 chi m^2/(32 pi F^2))")
a0=sp.simplify((3*A.subs(s,4*m**2)+2*A.subs(s,0))/(32*sp.pi)); print("a00 =",sp.factor(a0),"; odd pin: 1-sqrt(1-x) =",sp.series(1-sp.sqrt(1-sp.Symbol('x')),sp.Symbol('x'),0,3))
Fp,mp0=92.2,138.04 # p. 9
A0,E0=-0.0444,0.0010 # V-2
f=lambda ch,M=mp0,FF=Fp: -8*ch*M**2/(32*np.pi*FF**2)
print("J-12")
for ch,pg in ((.2466,"10"),(.247,"73, 119"),(.25,"10"),(.262,"73"),(.266,"119")):
    d=.00005 if ch==.2466 else (0 if ch==.25 else .0005)
    n=lambda q:abs(f(q)-A0)/E0
    print(f"  chi={ch} (p. {pg}): a02={f(ch):.5f}, {n(ch):.2f} errors; last digit moved {min(n(ch-d),n(ch+d)):.2f} to {max(n(ch-d),n(ch+d)):.2f}; with 139.57 MeV {abs(f(ch,139.57)-A0)/E0:.2f}")
print("  failing input chi=0:",f(0),"FLAGGED" if abs(f(0)-A0)/E0>3 else "NOT")
print("J-11: largest even share s, chi(1-s), percent")
cls=[("central",0),("68",1),("90",norm.ppf(.95)),("95",norm.ppf(.975)),("99",norm.ppf(.995)),("99.7",norm.ppf(.9985)),("3 errors",3)]
for M in (mp0,139.57):
    print("  m_pi =",M)
    for ch in (.2466,.247,.25,.262,.266):
        print(f"   chi={ch}: "+", ".join(f"{n}: {100*(1-(abs(A0)-k*E0)/abs(f(ch,M))):.1f}" for n,k in cls))
sh=[1-(abs(A0)-3*E0)/abs(f(ch)) for ch in (.2466,.247,.25,.262,.266)]
print("  failing input, a share of 0.2 at 3 errors:", "REJECTED for every chi" if max(sh)<.2 else "NOT")
