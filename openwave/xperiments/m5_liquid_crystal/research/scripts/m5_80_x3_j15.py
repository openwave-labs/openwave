# M5.80, J-15
# refutation attempt 3
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_x3_j15.py
"""J-15: power of v of the even pin. Inputs: Eq. (1) p. 9; m_b^2 formula p. 10; F_pi = 92.2 MeV p. 9; v = 246 GeV p. 10."""
import sympy as sp
v,w,c,g,l,F,fn,k=sp.symbols('v w c g l F f_n k',positive=True)
print("inputs: m2 = 2c(v^2-w)(g^2-l^2)(F^-2+f_n^-2) (p. 10); F=92.2 MeV (p. 9); v=246 GeV (p. 10)")
m2=2*c*(v**2-w)*(g**2-l**2)*(F**-2+fn**-2)
P=lambda e: sp.factor(sp.simplify(v*sp.diff(sp.log(e),v)/2))
print("A) w and f_n fixed:            power =",P(m2))
print("B) w = k v^2 (one scale in V_N): power =",P(m2.subs(w,k*v**2)))
e=P(m2.subs(w,0).subs(fn,v)); print("C) w = 0 and f_n = v (N = n n^T with kinetic term of Eq. (2)): power =",e,"; 1 - power =",sp.N(1-e.subs({F:92.2,v:246000}),4))
# route 2: potential of a relative tilt, computed on matrices, no use of the printed mass formula
import numpy as np
def m2num(v,w,g=20.,lam=1.,F=92.2,fn=1e5,c=1e-3):
    def V(a):   # relative tilt a between top line of M and n, in the plane (0,b)
        u=np.array([np.cos(a),np.sin(a)]); p=np.array([-u[1],u[0]])
        M=g*np.outer(u,u)+lam*np.outer(p,p); n=np.array([1.,0.]); N=(v*v-w)*np.outer(n,n)+w*np.eye(2)
        return -c*np.trace(M@M@N)
    h=1e-3; k2=(V(h)-2*V(0)+V(-h))/h**2
    return k2*(1/F**2+1/fn**2)     # reduced stiffness of the relative tilt
def pw(r,track=False,v0=1e3,d=1e-4):
    w0=r*v0**2; f=lambda v: m2num(v,w0*(v/v0)**2 if track else w0)
    return (np.log(f(v0*(1+d)))-np.log(f(v0*(1-d))))/(np.log(1+d)-np.log(1-d))/2
for r in (0,.01,.1,.5): print(f"route 2, w/v^2={r}: w fixed {pw(r):.4f} (closed form {1/(1-r):.4f}); w tracking v^2 {pw(r,True):.4f}")
x=pw(.1); print("failing input: 'power 1 at w/v^2 = 0.1, w fixed' ->", "FLAGGED" if abs(x-1)>1e-3 else "not flagged")
