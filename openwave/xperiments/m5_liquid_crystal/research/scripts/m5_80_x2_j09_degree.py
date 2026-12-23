# M5.80, J-9
# refutation attempt 2
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_x2_j09_degree.py
"""J-9: degree of V = H^-1 U along paths with E invertible. Own route: the volume form of S^3
integrated over space in three dimensions, with numerical derivatives; no radial reduction."""
import numpy as np
def qmul(a,b):
    a0,a1,a2,a3=a; b0,b1,b2,b3=b
    return np.array([a0*b0-a1*b1-a2*b2-a3*b3,a0*b1+a1*b0+a2*b3-a3*b2,a0*b2-a1*b3+a2*b0+a3*b1,a0*b3+a1*b2-a2*b1+a3*b0])
conj=lambda a: np.array([a[0],-a[1],-a[2],-a[3]])
unit=lambda a: a/np.sqrt((a**2).sum(0))
def hedgehog(x,sgn=1):       # unit quaternion, winding one, -> e0 at infinity, -e0 at 0
    r2=(x**2).sum(0); return np.array([(r2-1)/(r2+1),*(sgn*2*x/(1+r2))])
# path A: u wound, n = (1-t) e0 + t u.  path B': u = e0, n = hedgehog + l*w(r) e0, w -> 0 at infinity
def V_A(x,t):
    u=hedgehog(x); e0=np.zeros_like(u); e0[0]=1; n=(1-t)*e0+t*u; return unit(qmul(conj(n),u)), n
def V_B(x,l,local=True):
    n=hedgehog(x); r2=(x**2).sum(0); n=n.copy(); n[0]=n[0]+l*(np.exp(-r2/4) if local else 1.0)
    return unit(conj(n)), n
def V_U(x,t): u=hedgehog(x); return u,u
def degree(f,p,Nr=160,Nth=40,Nph=40):
    # Gauss quadrature in s (r=s/(1-s)), cos theta, uniform phi; Jacobian by central differences
    s,ws=np.polynomial.legendre.leggauss(Nr); s=(s+1)/2; ws=ws/2
    c,wc=np.polynomial.legendre.leggauss(Nth); ph=np.arange(Nph)*2*np.pi/Nph
    S,C,P=np.meshgrid(s,c,ph,indexing="ij"); r=S/(1-S); st=np.sqrt(1-C**2)
    x=np.array([r*st*np.cos(P),r*st*np.sin(P),r*C]).reshape(3,-1)
    W=(ws[:,None,None]*wc[None,:,None]*(2*np.pi/Nph)*(r**2/(1-S)**2)).reshape(-1)
    h=1e-4*(1+np.sqrt((x**2).sum(0))); d=[]
    for i in range(3):
        e=np.zeros((3,1)); e[i]=1; d.append((f(x+e*h,p)[0]-f(x-e*h,p)[0])/(2*h))
    M=np.array([f(x,p)[0],*d]).transpose(2,0,1)
    return float((np.linalg.det(M)*W).sum()/(2*np.pi**2))
ax=np.linspace(-0.999,0.999,2001)
def min_n(f,p):
    z=np.sign(ax)*np.abs(ax)/(1-np.abs(ax)); x=np.array([0*z,0*z,z]); return float(np.sqrt((f(x,p)[1]**2).sum(0)).min())
print("inputs: V = H^-1 U and its current, p. 34; tr(V^-1 dV)^3/24 pi^2 at A = 0, p. 34; Higgs zero, pp. 4, 132")
print("ungauged degree of u, path A:", round(degree(V_U,0),4), "for every t; E = left translation of the frame by u, det E constant")
for t in (0,.25,.4,.6,.75,1): print(f"A  t={t:4}: relative degree {degree(V_A,t):+.4f}  min|n|/v on an axis {min_n(V_A,t):.3f}")
for l in (0,.5,.8,1.2,1.5,2): print(f"B' l={l:4}: relative degree {degree(V_B,l):+.4f}  min|n|/v on an axis {min_n(V_B,l):.3f}  (E = 1)")
for l in (0,.5,1.5,2): print(f"B as printed l={l:4}: relative degree {degree(lambda x,p:V_B(x,p,False),l):+.4f}; n at infinity / v = {1+l}")
# frames: E built from u by left multiplication; det
rng=np.random.default_rng(1); x=rng.normal(size=(3,2000))*2; u=hedgehog(x); I=np.eye(4)
D=np.diag([2.,1,1,1]); dets=[]
eta=np.diag([-1.,1,1,1]); neg=[]
for k in range(2000):
    L=np.array([qmul(u[:,k],I[:,j]) for j in range(4)]).T; E=L@D; dets.append(np.linalg.det(E))
for k in range(20000):
    E=rng.normal(size=(4,4)); neg.append((np.linalg.eigvalsh(E@eta@E.T)<0).sum())
print("path A, det E range:", min(dets), max(dets)); print("negative eigenvalues of M = E g^-1 E^T, 20000 random invertible E:", set(int(a) for a in neg))
# failing input: E(s) = diag(1-2s,1,1,1) crosses det E = 0
d=[np.linalg.det(np.diag([1-2*s,1,1,1])) for s in np.linspace(0,1,11)]
print("failing input, a path through det E = 0:", "FLAGGED" if min(d)<=0 else "NOT FLAGGED")
