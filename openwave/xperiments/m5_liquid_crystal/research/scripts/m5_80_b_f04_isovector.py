# M5.80, F-4
# reader B
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_b_f04_isovector.py
"""F-4: isovector part of each printed mass term."""
import numpy as np
from scipy.linalg import expm
rng=np.random.default_rng(7); T=[np.array([[0,1],[1,0]],complex),np.array([[0,-1j],[1j,0]]),np.array([[1,0],[0,-1]],complex)]; I=np.eye(2)
def su2(): a=rng.normal(size=3); return expm(1j*sum(x*t for x,t in zip(a,T)))
vec=lambda U:np.array([np.trace(U).real/2]+[(np.trace(-1j*t@U)/2).real for t in T])
print("inputs: c u.n, eq.(2) p.9, eq.(10) p.33, p.1; m_pi^2(z-s)^2(x+chi x^2), x=1-(Re V)^2 and m Gamma.u, eq.(11) p.35; m Gamma.u + m0 Gamma.n^, p.1; m_u/m_d=0.462(20) p.119")
# isospin: vector rotations R act as U -> R U R^+, n = v e0 fixed. isovector part of a term = change under the flip of u and d, R = i tau1
R=1j*T[0]; n=np.array([1.,0,0,0]); w={}
G=lambda q:np.block([[np.zeros((2,2)),q],[q.conj().T,np.zeros((2,2))]])   # Gamma.q for q=q0+i q.tau in the chiral basis
def iso(M4): t3=np.kron(I,T[2]); return max(abs(np.trace(t3@M4)),abs(np.trace(t3@np.kron(T[0],I)@M4)),abs(np.trace(t3@np.kron(T[1],I)@M4)))
for _ in range(400):
    U=su2(); F=R@U@R.conj().T; u,uf=vec(U),vec(F); x=1-u[0]**2; xf=1-uf[0]**2
    for k,d in(("c u.n",u@n-uf@n),("(u.n)^2",(u@n)**2-(uf@n)**2),("x+chi x^2",x+.2466*x*x-xf-.2466*xf*xf),("tr diag(mu,md)(U+U^+)",np.trace(np.diag([.462,1])@(U+U.conj().T-F-F.conj().T)).real)): w[k]=max(w.get(k,0),abs(d))
w["m0 Gamma.n^ (one mass)"]=iso(G(I)); w["m Gamma.u"]=max(abs(np.trace(np.kron(I,T[2])@G(su2()))) for _ in range(50))
for k,d in w.items(): print("  %-26s largest change under u<->d, or tau3 part: %.1e"%(k,d))
print("  m Gamma.u: covariant under SU(2)LxSU(2)R, one mass; its field direction u rotates with isospin, no fixed tau3 is picked")
print("what brings m_u-m_d: p.8 'Not counted here is what the chain inherits: m_u-m_d'; p.10 'Only m_u != m_d remains explicit'; p.44 'mass splitting of a spin x isospin level (Yukawa), not yet in Eq. (10)'; p.119 uses 0.462(20)")
print("  other terms of eq.(10) that see isospin are the gauge couplings (g' Y), electromagnetic and not a mass term")
bad=iso(G(np.diag([.462,1.]).astype(complex))); print("FAILING INPUT, mass matrix diag(m_u, m_d) in place of m0: tau3 part %.3f -> %s"%(bad,"flagged" if bad>1e-6 else "NOT FLAGGED"))
