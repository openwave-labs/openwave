# M5.80, J-18
# refutation attempt 3
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_x3_j18.py
"""J-18: which printed mass terms change when u and d are exchanged. Terms: Eqs. (2), (10), (11), level of p. 1; tr M(U+U+) p. 134; q_L Y' Sigma tau3 q_R p. 141."""
import sympy as sp
mu,md,m,m0,c,mp,chi=sp.symbols('m_u m_d m m_0 c m_pi chi',real=True)
u=sp.symbols('u0:4',real=True); n=sp.symbols('n0:4',real=True); I=sp.I
s=[sp.eye(2),sp.Matrix([[0,1],[1,0]]),sp.Matrix([[0,-I],[I,0]]),sp.Matrix([[1,0],[0,-1]])]
mat=lambda a:a[0]*s[0]+I*(a[1]*s[1]+a[2]*s[2]+a[3]*s[3])
U=mat(u); N=mat(n)
# exchange u<->d: conjugation by i tau1: components (0,1) kept, (2,3) reversed
X=I*s[1]; sw=lambda A:X*A*X.H
fl={**{u[2]:-u[2],u[3]:-u[3],n[2]:-n[2],n[3]:-n[3]}}
Mq=sp.diag(mu,md)
T=sp.expand((Mq*(U+U.H)).trace()); print("tr M(U+U+) =",sp.factor(T)," isovector derivative:",sp.simplify(sp.diff(T,mu)-sp.diff(T,md)))
print("isovector part of any power f(T): f'(T)*(dT/dmu-dT/dmd) = 0")
scal={"c u.n (2),(10)":c*sum(a*b for a,b in zip(u,n)),"(11) m_pi^2(x+chi x^2)":mp**2*((1-u[0]**2)+chi*(1-u[0]**2)**2)}
for k,e in scal.items(): print(k,": change under u<->d =",sp.simplify(e-e.subs(fl,simultaneous=True)))
ops={"m Gamma.u (p. 1, (11))":lambda f:m*f(U),"m0 Gamma.n (p. 1)":lambda f:m0*f(N)}
for k,o in ops.items():
    A=o(lambda z:z); B=A.subs(fl,simultaneous=True); print(k,": operator covariant under u<->d:",sp.simplify(sw(A)-B)==sp.zeros(2))
A=mp*N*s[3]; B=A.subs(fl,simultaneous=True); r=sp.simplify(sw(A)-B)
print("term of p. 141, Sigma tau3: covariant:",r==sp.zeros(2)," (at Sigma = v it is",sp.simplify((N*s[3]).subs({n[1]:0,n[2]:0,n[3]:0})).tolist(),")")
print("failing input: the tau3 term must be flagged ->","FLAGGED" if r!=sp.zeros(2) else "not flagged")
