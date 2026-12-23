# M5.80, K-13, K-20
# reader A
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_a_k13_powers.py
"""K-13, K-20 powers of v and of the quark mass; wall energy."""
import sympy as sp
v,F,c,w,m,th,chi,mq,B,y,a=sp.symbols('v F c w m theta chi m_q B y a',positive=True)
p=lambda e,x=v:sp.simplify(sp.diff(sp.log(e),x)*x/2)
print("inputs: m^2 = c v (F^-2 + v^-2) (p. 10); even form m^2 = 2 c (v^2-w)(g^2-lam^2)(F^-2+f_n^-2) (p. 10); 'its coefficient does not depend on v' (p. 35)")
# derivation of the odd mass: relative angle between u (stiffness F^2) and n (stiffness v^2): L = F^2/2 a'^2 + v^2/2 b'^2 - cv(1-cos(a-b))
aa,bb=sp.symbols('aa bb'); K=sp.diag(F**2,v**2); V=sp.hessian(c*v*(1-sp.cos(aa-bb)),(aa,bb)).subs({aa:0,bb:0})
print("odd pin, derived masses^2:",[sp.factor(e) for e in (K.inv()*V).eigenvals()])
V2=sp.hessian(c*v**2*sp.sin(aa-bb)**2,(aa,bb)).subs({aa:0,bb:0}); print("even pin (c (u.n)^2), derived masses^2:",[sp.factor(e) for e in (K.inv()*V2).eigenvals()])
odd=c*v*(F**-2+v**-2); even=2*c*v**2*(F**-2+v**-2)
print("d ln m/d ln v, odd, F fixed:",p(odd),"->",sp.limit(p(odd),v,sp.oo),"; at F/v=92.2/246000:",float(p(odd).subs({F:92.2,v:246000.})))
print("even, F fixed:",p(even),"->",sp.limit(p(even),v,sp.oo)); print("even with the spectator eigenvalue w of N kept fixed (eq. (1), p. 9): limit",sp.simplify(sp.limit(p(2*c*(v**2-w)*(F**-2+v**-2)),F,0)),"(1 only for w = 0)")
print("ratio of log-sensitivities of m_pi, even over odd:",sp.limit(p(even)/p(odd),v,sp.oo))
print("quark mass, v read as m_q at fixed Yukawa coupling: m_pi^2 ~ m_q^1 for c u.n and for a mass in the level; ~ m_q^2 for (u.n)^2, for B2 (same v^2, p. 99) and B3 ('quadratic', p. 77). A source linear in m_q in front of the even form restores power 1 (c ~ 1/v): E9")
print("grandparent quartic (n^T M^2 n)^2 scales as v^4 against v^2 of the mass term: p. 99's constraint on B2")
print("FAILING INPUT F proportional to v, odd pin: power",sp.limit(p(odd.subs(F,a*v)),v,sp.oo),"-> flagged (1/2 not obtained)")
