# M5.80, J-19
# refutation attempt 3
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_x3_j19.py
"""J-19: the printed quartic, Eq. (10) p. 33 and p. 1, against l2 = 1/4e_S^2, p. 41. Spectrum (g,1,eps,eps) p. 10; g >= 17 p. 34; Eq. (11) p. 35."""
import sympy as sp, numpy as np
e=sp.Symbol('e_S',positive=True)
# route: explicit S^3 chart and derivatives at a generic point, two directions
a,b,d,x,y=sp.symbols('a b d x y',real=True)
A=[sp.Function(k)(x,y) for k in 'abd']
u=sp.Matrix([sp.cos(A[0]),sp.sin(A[0])*sp.cos(A[1]),sp.sin(A[0])*sp.sin(A[1])*sp.cos(A[2]),sp.sin(A[0])*sp.sin(A[1])*sp.sin(A[2])])
pt={}
def ev(M):
    rep=[(sp.Derivative(f,v),r) for f,rr in zip(A,((2,-1),(sp.Rational(1,3),3),(-2,sp.Rational(1,2)))) for v,r in zip((x,y),rr)]
    return M.subs(rep).subs(dict(zip(A,(sp.pi/3,sp.pi/4,sp.pi/6))))
def comm2(P):
    C=P[0]*P[1]-P[1]*P[0]; return sp.simplify(2*(C*C).trace())      # sum over (xy),(yx)
Mx=[ev((u*u.T).diff(v)) for v in (x,y)]; ux=[ev(u.diff(v)) for v in (x,y)]
gm=lambda i,j:sp.simplify((ux[i].T*ux[j])[0]); S=sp.simplify(2*(gm(0,1)**2-gm(0,0)*gm(1,1)))
lit=sp.simplify(comm2(Mx)/32/S)
I=sp.I; s=[sp.eye(2),I*sp.Matrix([[0,1],[1,0]]),I*sp.Matrix([[0,-I],[I,0]]),I*sp.diag(1,-1)]
mat=lambda q:sum((q[k]*s[k] for k in range(4)),sp.zeros(2)); U0=mat(ev(u)); L=[sp.simplify(U0.H*mat(q)) for q in ux]
sky=sp.simplify(comm2(L)/32/S)
print("l2*e_S^2: printed term on M=u u^T:",lit,"; same prefactor on U+dU (Skyrme's own):",sky,"; p. 41:",sp.Rational(1,4),"; ratio",sky/lit)
# spectrum of the release, and Eq. (11) with its Haar average
rng=np.random.default_rng(7)
def q4(D,L1,L2):
    Y=[l@D-D@l for l in(L1,L2)]; C=Y[0]@Y[1]-Y[1]@Y[0]; return 2*np.trace(C@C)
def tilt(q): L=np.zeros((4,4)); L[1:,0]=q; L[0,1:]=-q; return L
q1,q2=rng.normal(size=(2,3)); S0=2*((q1@q2)**2-(q1@q1)*(q2@q2))
haar=lambda D,n=4000:np.mean([q4(D,tilt(O@q1),tilt(O@q2)) for O in (np.linalg.qr(rng.normal(size=(3,3)))[0] for _ in range(n))])
print("Eq. (11), D_b = diag(1,0,0,0): Haar <tr[Y,Y]^2>/S =",round(haar(np.diag([1.,0,0,0]),200)/S0,6),"-> l2 = (F^2/2)(b4/4)*2 = F^2 b4/4, so p. 41 needs b4 = 1/(e_S F)^2, the literal (10) b4 = 1/(4 e_S^2 F^2); no such relation is printed")
for g in (np.sqrt(2),17.,27.):
    for ep in (0.,.1):
        print(f"literal term, spectrum ({g:.3f},1,{ep},{ep}), averaged: l2*e_S^2 = {haar(np.diag([g,1,ep,ep]))/32/S0:.4g}")
print("top eigenvalue sqrt2, lower 0: l2*e_S^2 =",q4(np.diag([np.sqrt(2),0,0,0]),tilt(q1),tilt(q2))/32/S0)
print("failing input: 'the printed term gives 1/4' ->","FLAGGED" if lit!=sp.Rational(1,4) else "not flagged")
