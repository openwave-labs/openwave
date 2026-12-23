# M5.80, K-5
# reader B
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_b_k05_a02.py
"""K-5: a02 against chi."""
import itertools, math
def iv(f, *q):
    """q: (value, half-width) pairs; interval of f over all corners"""
    v=[f(*c) for c in itertools.product(*[(a-h,a,a+h) for a,h in q])]
    return min(v),max(v)
def meet(name, i, p, h):
    ok = i[0]<=p+h and i[1]>=p-h
    print("  %-46s recomputed [%.6g, %.6g]  printed %g +- %g  -> %s"%(name,i[0],i[1],p,h,"meets" if ok else "OUTSIDE"))
    return ok

import sympy as sp
print("inputs: pin (1/2)F^2 m^2 (x+chi x^2), x=1-(Re V)^2 (pp.35, 99); m_pi=138.04, F=92.2 (p.9); chi=0.2466 (p.36)")
# expansion: Re V = sqrt(1-phi^2/F^2) in the coordinates V = sqrt(1-phi^2/F^2)+i tau.phi/F: x = phi^2/F^2 exactly
s,t,u,m,F,c=sp.symbols('s t u m F chi')
# kinetic: L = 1/2 (d phi)^2 + (phi.d phi)^2/(2F^2)+..., V = m^2 phi^2/2 + chi m^2 phi^4/(2F^2)
# off-shell-safe on shell: A(s) = s/F^2 from the kinetic term, minus 4 chi m^2/F^2 from phi^4 (delta_ab delta_cd coefficient: -(chi m^2/(2F^2))*8)
A=lambda x:(x-4*c*m**2)/F**2
T0=3*A(s)+A(t)+A(u); T2=A(t)+A(u); th={s:4*m**2,t:0,u:0}
a00=sp.simplify(T0.subs(th)/(32*sp.pi)); a02=sp.simplify(T2.subs(th)/(32*sp.pi)); print("  a00 =",a00,"  a02 =",a02)
f=lambda X,M,Fp:float(a02.subs({c:X,m:M,F:Fp})) 
f=lambda X,M,Fp:-8*X*M*M/(32*math.pi*Fp*Fp)
meet("a02 at 0.2466, gate -0.0440",iv(f,(.2466,.00005),(138.04,.005),(92.2,.05)),-.0440,.00005)
meet("a02 at 1/4, p.99 -0.0446",iv(f,(.25,0),(138.04,.005),(92.2,.05)),-.0446,.00005)
print("  chi that gives -0.0444 exactly: %.4f (F=92.2, m=138.04); -0.0440: %.4f"%(.0444/-f(1,138.04,92.2),.0440/-f(1,138.04,92.2)))
print("  p.5, Fig.2: computed/measured 0.96-0.97 of -0.0444 = %.4f to %.4f; the gate's -0.0440 would be %.3f"%(-.0444*.96,-.0444*.97,.0440/.0444))
print("  distance of -0.0440 from V-2 (-0.0444 +- 0.0010): %.1f sigma"%(.0004/.0010))
print("  origin of chi: p.36 'card (L15)'; p.10 'the fitted quartic'; p.119 'the fit to a02 0.247'; p.88 a02 listed among 'anchors'; p.238 a02 'a prediction only if chi was not fixed on it' -> two origins that differ")
print("FAILING INPUT chi=0:"); meet("a02",iv(f,(0,0),(138.04,.005),(92.2,.05)),-.0440,.00005)
