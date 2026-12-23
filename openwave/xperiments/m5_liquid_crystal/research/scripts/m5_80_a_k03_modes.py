# M5.80, K-3
# reader A
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_a_k03_modes.py
"""K-3: l2 = 1/(4 eS^2), shift of l1 by the amplitude modes, weights derived from eq. (11).
Derivation (sympy): eq. (11), p. 35, D = diag(z, s 1_3), vacuum z = 1, s = 0. The quadratic part gives
L/(F^2/2) = -(z-s_i)^2 average * X - (1/2) MZ^2 zeta^2 - (1/2) MH^2 tr S^2 (static amplitudes), X = q.q."""
import sympy as sp
print("inputs: F_pi = 92.2 MeV (p. 9, 36); eS = 4.73 (p. 35), 4.727 (p. 256); MZ = 889 MeV (pp. 41, 256); MH = 5000 MeV (p. 256); l2r(Mrho) = 1.8e-3 (p. 41)")
F,X,MZ,MH,z,s=sp.symbols('F X M_Z M_H zeta s',real=True)
# -1/2<tr Y Y>: commutator [L(Oq),D] has entries q(z-s) twice -> -(z-s)^2 X ; S = s*1_3 (scalar part after the Haar average)
L=F**2/2*(-(1+z-s)**2*X-MZ**2*z**2/2-MH**2*3*s**2/2)
sol=sp.solve([sp.diff(L,z),sp.diff(L,s)],[z,s],dict=True)[0]
Leff=sp.series(sp.simplify(L.subs(sol)),X,0,3).removeO()
c2=sp.simplify(sp.expand(Leff).coeff(X,2))
print("coefficient of X^2 after eliminating both amplitudes:",sp.apart(sp.expand(c2),MH))
# l1/4 <d U d U+>^2 with <dU dU+> = 2X -> l1 X^2
w1=sp.simplify(sp.limit(c2,MH,sp.oo)*MZ**2/F**2); w2=sp.simplify(sp.limit(c2,MZ,sp.oo)*MH**2/F**2)
print("weights of F^2/M^2 in l1: Z mode",w1,", lower isotropic mode",w2)
def iv(f,*q):
    import itertools
    v=[f(*[c+d*h for (c,h),d in zip(q,ds)]) for ds in itertools.product((-1,1),repeat=len(q))]
    return min(v),max(v)
def meet(name,rng,pr,h):
    ok=rng[1]>=pr-h and rng[0]<=pr+h
    print(f"{name}: recomputed [{rng[0]:.6f},{rng[1]:.6f}] printed {pr} +- {h}: {'MEETS' if ok else 'DOES NOT MEET'}"); return ok
l2=lambda e:1/(4*e*e)
meet("l2 at eS=4.73 vs 0.0112 (p. 35)",iv(l2,(4.73,.005)),.0112,.00005)
meet("l2 at eS=4.727 vs 0.01119 (p. 256)",iv(l2,(4.727,.0005)),.01119,.000005)
one=lambda F,M:F*F/M/M
two=lambda F,M,H:F*F/M/M+F*F/3/H/H
meet("one mode 889 vs 0.0107 (p. 41)",iv(one,(92.2,.05),(889,.5)),.0107,.00005)
meet("two modes 889, 5000 vs 0.01086 (p. 256)",iv(two,(92.2,.05),(889,.5),(5000,.5)),.01086,.000005)
meet("two modes vs 0.0109 (p. 35)",iv(two,(92.2,.05),(889,.5),(5000,.5)),.0109,.00005)
r=(-l2(4.725)+two(92.15,889.5,5000), -l2(4.735)+two(92.25,888.5,5000)); meet("l1 left vs -0.0003 (p. 35)",(min(r),max(r)),-.0003,.00005)
for l,p in((1.75e-3,'p. 41 low'),(1.8e-3,'p. 41'),(1.85e-3,'p. 41 high'),(1.87e-3,'p. 62')): print("ratio l2(card)/l2r(Mrho)",p,round(l2(4.73)/l,2))
print("ratio at 547 MeV, l2 = 0.00326 (p. 217):",round(l2(4.73)/.00326,2),"(the factor six belongs to the matching scale Mrho)")
bad=meet("FAILING INPUT mode mass 950 vs 0.0107",iv(one,(92.2,.05),(950,.5)),.0107,.00005)
print("failing input flagged:",not bad)
