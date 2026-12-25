"""M5.65, plan-time probe (2026-12-25): the loop reader of M5.44 and the closed-surface reader of M5.46 on manufactured
fields: a ring without a whole turn, three closed lines (two coaxial rings of opposite sense and a ring without a whole
turn), and two coaxial rings of one formula. Spacing 0.5, fields without a core, the ring angle taken in the meridian
plane. Run from the research folder: python scripts/m5_65_probe_rings.py"""
import os, sys
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS"): os.environ[k]="1"
import numpy as np
sys.path.insert(0, "scripts")
import m5_44_loops as L
import m5_46_degree as D
half=12.0; h=0.5; N=int(round(2*half/h))+1
x=np.linspace(-half,half,N)
X=np.stack(np.meshgrid(x,x,x,indexing="ij"),-1)
delta=0.4
def m6_of(n):
    # m: any unit vector orthogonal to n
    a=np.cross(n,[0.0,1.0,0.0]); bad=np.linalg.norm(a,axis=-1)<1e-6
    a[bad]=np.cross(n[bad],[1.0,0.0,0.0]); m=a/np.linalg.norm(a,axis=-1,keepdims=True)
    M=np.einsum("...i,...j->...ij",n,n)+delta*np.einsum("...i,...j->...ij",m,m)
    return np.stack([M[...,a_,b_] for a_,b_ in L.PAIRS],-1)
def neutral_n(X,center,R):
    Y=X-np.asarray(center); rho=np.hypot(Y[...,0],Y[...,1]); z=Y[...,2]
    zeta=rho+1j*z
    psi=np.angle(zeta-R)-np.angle(zeta+R)
    return psi
def surf(lo,hi):
    il=[int(np.searchsorted(x,v-1e-9)) for v in lo]; ih=[int(np.searchsorted(x,v-1e-9)) for v in hi]
    return D.Surface(N,il,ih)
def reads(m6,surfs):
    w,n=L.eigen(m6); gap=w[...,2]-w[...,1]
    r=L.read_state(m6,x,second=False)
    print("  loops",r["loops"],"fragments",r["fragments"],[ (round(l["radius"],2),[round(c,1) for c in l["center"]]) for l in ([r["loop"]] if r["loop"] else [])+r["other_loops"]])
    for name,s in surfs:
        o=s.read(n,gap); print("  ",name,"liftable",o["liftable"],"|q|",o["abs_q"],"reason",o["reason"])
off=np.array([0.11,0.17,0.07])
# 1. the neutral ring alone (the seed of the N rows, without the core blend)
psi=neutral_n(X,off,4.5)
n=np.cos(psi/2)[...,None]*np.array([1.0,0,0])+np.sin(psi/2)[...,None]*np.array([0,0,1.0])
print("neutral ring R0 4.5")
reads(m6_of(n),[("cuboid around it",surf((-7,-7,-3),(7,7,3))),("box surface",surf((-11.5,)*3,(11.5,)*3))])
# 2. three loops: +1 at z=+5, -1 at z=-5 (coaxial, radius 3), neutral ring radius 2 at (8,0,0)
Y=X-off; rho=np.hypot(Y[...,0],Y[...,1]); rho_hat=np.stack([Y[...,0]/rho,Y[...,1]/rho,np.zeros_like(rho)],-1)
zeta=rho+1j*Y[...,2]; z1=3+5j; z2=3-5j
psi=np.pi+np.angle((zeta-z1)*(zeta+np.conj(z1)))-np.angle((zeta-z2)*(zeta+np.conj(z2)))
n=np.cos(psi/2)[...,None]*rho_hat+np.sin(psi/2)[...,None]*np.array([0,0,1.0])
psi3=neutral_n(X,(8.13,0.21,0.07),2.0)
c,s=np.cos(psi3/2),np.sin(psi3/2)   # rotation about y by psi3/2
n3=np.stack([c*n[...,0]+s*n[...,2], n[...,1], -s*n[...,0]+c*n[...,2]],-1)
print("three loops (+1, -1, neutral)")
reads(m6_of(n3),[("around the upper ring",surf((-5,-5,3),(5,5,7.5))),("around the lower ring",surf((-5,-5,-7.5),(5,5,-3))),
                 ("around the neutral ring",surf((5.5,-3,-2),(11,3,2))),("around upper and lower",surf((-5,-5,-7.5),(5,5,7.5))),("box surface",surf((-11.5,)*3,(11.5,)*3))])
# 3. two rings of the same sense, as the case the pair surface must tell apart
psi=np.pi+np.angle((zeta-z1)*(zeta+np.conj(z1)))+np.angle((zeta-z2)*(zeta+np.conj(z2)))
n=np.cos(psi/2)[...,None]*rho_hat+np.sin(psi/2)[...,None]*np.array([0,0,1.0])
print("two rings of the same sense")
reads(m6_of(n),[("around the upper ring",surf((-5,-5,3),(5,5,7.5))),("around upper and lower",surf((-5,-5,-7.5),(5,5,7.5)))])
