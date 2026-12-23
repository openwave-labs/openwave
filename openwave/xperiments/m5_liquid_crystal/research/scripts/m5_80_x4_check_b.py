# M5.80, J-23, J-24, J-25
# refutation attempt 4
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_x4_check_b.py
"""Powers of v (J-23, J-24) and the two-flavor argument (J-25)."""
import sympy as sp, numpy as np
F,v,c,l,y,a,b,k=sp.symbols('F v c lambda y a b k',positive=True)
print("inputs: potentials of pp. 9, 10, 73, 77; F = 92.2 MeV, v = 246 GeV (pp. 9, 10)")
def mass2(V):   # one tilt a of u (stiffness F^2) and one tilt b of n (stiffness v^2); generalized eigenvalues
    H=sp.hessian(V,(a,b)).subs({a:0,b:0}); K=sp.diag(F**2,v**2)
    ev=[sp.simplify(e) for e in (K.inv()*H).eigenvals()]; return [e for e in ev if e!=0][0], ev
d=sp.cos(a-b)
P=lambda m2:sp.simplify(sp.diff(sp.log(m2),v)*v/2)
for n,V in(("odd c u.n (B1)",-c*v*d),("bare even c (u.n)^2",-c*v**2*d**2/2),("even with quartic (B2)",c*v**2*((1-d**2)+k*(1-d**2)**2)/2)):
    m2,ev=mass2(V); p=P(m2); print("  %-24s m^2 = %s, power of v: %s = %.6f"%(n,m2,p,p.subs({F:92.2,v:246000})))
m2,_=mass2(-c*v*d); print("  failing input, F = f v: odd power",sp.simplify(sp.diff(sp.log(m2.subs(F,k*v)),v)*v/2))
print("  p. 10 prints c v (F^-2 + v^-2): difference",sp.simplify(m2-c*v*(1/F**2+1/v**2)))
print("[J-24] mass term by source; quark mass m_q = y v; linear share = d ln m^2 / d ln m_q read as the exponent")
for n,M in(("quadratic, c fixed",c*v**2),("linear in m_q, v only through m_q",c*y*v),("even pin n n^T, coefficient c = k y",k*y*v**2),("even pin n n^T, coefficient c = k y v",k*y*v*v**2)):
    print("  %-40s exponent in m_q at fixed y: %s, at fixed v (through y): %s; power of v in m_pi: %s"%(n,sp.simplify(sp.diff(sp.log(M),v)*v),sp.simplify(sp.diff(sp.log(M),y)*y),sp.simplify(sp.diff(sp.log(M),v)*v/2)))
s=sp.Rational(94,100); print("  mixture with linear share 0.94: power",float((s+2*(1-s))/2))
print("[J-25] V-65 strong 2.52 MeV")
rng=np.random.default_rng(4); t=[np.array([[0,1],[1,0]],complex),np.array([[0,-1j],[1j,0]]),np.array([[1,0],[0,-1]],complex)]
def su(n):
    X=rng.normal(size=(n,n))+1j*rng.normal(size=(n,n)); H=X+X.conj().T; H-=np.trace(H)/n*np.eye(n); w,V=np.linalg.eigh(H); return V@np.diag(np.exp(1j*w))@V.conj().T
off=lambda A:np.abs(A-np.trace(A)/len(A)*np.eye(len(A))).max()
print("  SU(2): off-unit part of U+U^+ %.1e; SU(3) (failing input) %.2f"%(max(off(U+U.conj().T) for U in(su(2) for _ in range(50))),min(off(U+U.conj().T) for U in(su(3) for _ in range(50)))))
# hedgehog on a product quadrature, turned by random A
xr,wr=np.polynomial.legendre.leggauss(40); rr=4*(xr+1); wr=4*wr*rr**2; xc,wc=np.polynomial.legendre.leggauss(16); ph=np.arange(32)*2*np.pi/32
Rr,Cc,Ph=np.meshgrid(rr,xc,ph,indexing='ij'); W=(wr[:,None,None]*wc[None,:,None]*np.ones_like(Ph)*2*np.pi/32)
Sn=np.sqrt(1-Cc**2); nh=np.stack((Sn*np.cos(Ph),Sn*np.sin(Ph),Cc)); Fp=np.pi*np.exp(-Rr); sig,pi3=np.cos(Fp),np.sin(Fp)*nh
def rot():
    q=rng.normal(size=4); q/=np.linalg.norm(q); w,x,yy,z=q
    return np.array([[1-2*(yy*yy+z*z),2*(x*yy-w*z),2*(x*z+w*yy)],[2*(x*yy+w*z),1-2*(x*x+z*z),2*(yy*z-w*x)],[2*(x*z-w*yy),2*(yy*z+w*x),1-2*(x*x+yy*yy)]])
Rs=[np.eye(3)]+[rot() for _ in range(5)]
terms={"tr[t3(U+U^+)]":lambda p:0*p[2],"(i/2)tr[t3(U^+-U)] = 2 pi_3 type":lambda p:2*p[2],"(tr t3 U)^2 type: pi_3^2":lambda p:p[2]**2,"sigma pi_3^2":lambda p:sig*p[2]**2,"static gradient (d_i pi_3)^2 (finite differences below)":None}
for n,f in terms.items():
    if f is None: continue
    vals=[np.sum(W*f(np.tensordot(R,pi3,1))) for R in Rs]; print("  static, no derivative: %-34s over 6 orientations: %+.6f, spread %.1e"%(n,vals[0],np.ptp(vals)))
# charge symmetry: turn by pi about axis 2
C=np.diag([-1,1,-1.]); p=pi3; q=np.tensordot(C,pi3,1); print("  charge symmetry leaves sigma and pi_3^2 unchanged: %.1e; it sends I_3 to -I_3, so any function of (sigma, pi_3^2) splits n and p by zero"%np.abs(q[2]**2-p[2]**2).max())
# term odd in the rate: B^0 V_0^3, isorotation about axis 3 at rate w: V_0^3 density = w (pi_1^2+pi_2^2)
dF=-Fp; B0=-dF*np.sin(Fp)**2/(2*np.pi**2*Rr**2)
print("  degree of the profile %.4f"%np.sum(W*B0))
for w in(+1,-1): print("  term B^mu V_mu^3, rate %+d about axis 3: %+.5f (odd in the rate; not zero)"%(w,np.sum(W*B0*w*(pi3[0]**2+pi3[1]**2))))
print("[J-25] rows against B1: E2 chi=1/4: %.2f errors (V-2); E5 criterion of p. 119, 40/1.25 or 40*0.75 to 63*1.25: static 43 to 48, lag 32 to 36: inside; B2 35 to 37 inside, 23 to 25 outside; E7 (50.5-44.3)/5.4 = %.2f errors (V-15)"%(abs(-8*.25*138.04**2/(32*np.pi*92.2**2)+.0444)/.001,(50.5-44.3)/5.4))
print("  odd pin with chi 0.35 (failing input): %.1f errors, excluded"%(abs(-8*.35*138.04**2/(32*np.pi*92.2**2)+.0444)/.001))
