# M5.80, J-7, J-12, J-14, J-21, F-12, F-15
# refutation attempt 4
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_x4_check_a.py
"""Size bound (J-7 second part), even share (J-12), wall (J-14, F-12, F-15), pion-exchange ratio (J-21)."""
import numpy as np
from math import pi, sqrt
from scipy.integrate import quad
from scipy.optimize import brentq, minimize
from scipy.stats import norm
F,m=92.2,138.04; mch=139.57
print("inputs: F_pi 92.2, m_pi 138.04 and 139.57 MeV (p. 9); alpha*hbar*c from 0.424 MeV fm = (3 pi/32) alpha hbar c (p. 19)")
ahc=0.424*32/(3*pi); print("  alpha hbar c = %.4f MeV fm"%ahc)
print("\n[J-7 second part] V-50 0.84087(39), V-51 0.8482(38), V-52 0.833(10), V-53 0.877(13) and 0.8335(95), V-54 0.8529(43)/0.84060(66)")
def bound(h,sh,mu,sm,cl):
    # exact distribution of h^2-mu^2 for two normals, by quadrature over mu (no linear error, no random draws)
    def cdf(d):
        f=lambda z: norm.pdf(z)*(norm.cdf((sqrt(d+(mu+sm*z)**2)-h)/sh)-norm.cdf((-sqrt(d+(mu+sm*z)**2)-h)/sh))
        return quad(f,-8,8,epsabs=1e-11)[0]
    d=brentq(lambda d:cdf(d)-cl,-0.3,0.6); return d
floor=lambda r:0.6*ahc/(sqrt(5/3)*r)
rows=[("0.8482(38) V-51",.8482,.0038,.84087,.00039),("0.8529(43) V-54",.8529,.0043,.84060,.00066),("0.877(13) V-53",.877,.013,.84087,.00039),("0.833(10) V-52",.833,.010,.84087,.00039),("0.8335(95) V-53",.8335,.0095,.84087,.00039),("equal radii (failing input)",.84087,.0038,.84087,.00039)]
for n,h,sh,mu,sm in rows:
    d=bound(h,sh,mu,sm,.95); dl=h*h-mu*mu+1.644854*2*sqrt((h*sh)**2+(mu*sm)**2)
    print("  %-28s centre %+.4f fm2  95%% one-sided %.4f fm (linear %.4f), floor %.2f MeV"%(n,h*h-mu*mu,sqrt(d),sqrt(dl),floor(sqrt(d))))
print("  p. 66: 0.012 +- 0.006 -> %.3f fm"%sqrt(.012+1.644854*.006))
print("  floor from r with the ball's radius put for its rms (failing input): %.2f MeV"%(0.6*ahc/.15))
print("\n[J-12 second part] a02 = -8 chi m^2/(32 pi F^2) (p. 99); V-2 -0.0444(10); share s: chi -> chi(1-s)")
a=lambda c,mm:-8*c*mm**2/(32*pi*F*F)
for mm in(m,mch):
  for c in(.262,.266,.25):
    v=a(c,mm); s=lambda t:1-t/v
    print("  m=%.2f chi=%.3f a=%.5f off %.2f errors; central share %.2f%%; per error %.2f points; upper 68%% two-sided %.2f%%; with a common factor 0.98: %.2f%%"%(mm,c,v,abs(v+.0444)/.001,100*s(-.0444),-100*.001/v,100*s(-.0434),100*(1-(-.0444)/(.98*v))))
for dc in(-.0005,.0005): print("  chi last digit: .262%+.4f -> %.2f%%, .266%+.4f -> %.2f%%"%(dc,100*(1+.0444/a(.262+dc,m)),dc,100*(1+.0444/a(.266+dc,m))))
print("\n[J-14] energy per area of the bare even pin: (F^2/2) phi'^2 + (F^2 m^2/2) sin^2 phi")
# direct minimisation on a mesh, no Bogomolny argument
N=241; L=14/m; x=np.linspace(-L/2,L/2,N); h=x[1]-x[0]
def tension(V,ends):
    def E(p):
        q=np.concatenate(([ends[0]],p,[ends[1]])); return np.sum(np.diff(q)**2)/(2*h)*1.0+h*np.sum(V(q))
    def G(p):
        q=np.concatenate(([ends[0]],p,[ends[1]])); e=1e-5
        g=np.zeros(N); dq=np.diff(q)/h; g[1:]+=dq; g[:-1]-=dq; g+=h*(V(q+e)-V(q-e))/(2*e); return g[1:-1]
    p0=np.linspace(ends[0],ends[1],N)[1:-1]
    r=minimize(E,p0,jac=G,method='L-BFGS-B',options=dict(maxiter=20000,maxfun=40000,ftol=1e-15,gtol=1e-9)); return F*F*r.fun
even=lambda p:m*m/2*np.sin(p)**2
chi=.2466; b2=lambda p:m*m/2*(np.sin(p)**2+chi*np.sin(p)**4)
odd=lambda p:m*m*(1-np.cos(p))
for n,V,e in(("bare even, 0 to pi",even,(0,pi)),("with chi x^2 (B2)",b2,(0,pi)),("odd pin, 0 to 2 pi (closed)",odd,(0,2*pi))):
    t=tension(V,e); print("  %-30s tension %.4e MeV^3, cube root %.1f MeV"%(n,t,t**(1/3)))
print("  printed: 2 F^2 m = %.4e, cube root %.2f"%(2*F*F*m,(2*F*F*m)**(1/3)))
print("  odd pin at phi = pi: V/m^2 = %.1f, not a vacuum (failing input for two vacua)"%(odd(pi)/m**2))
ph=np.linspace(0,pi,7); P=[np.outer(*(2*[[np.cos(p),np.sin(p)]])) for p in ph]
print("  headless: |P(pi)-P(0)| = %.1e (one point of RP3), oriented |u(pi)-u(0)| = 2; path closed, not shrinkable (lift ends at -u): soliton of the same tension"%np.abs(P[-1]-P[0]).max())
print("\n[J-14, F-15] V-70: 0.93 MeV with 3.85e-9 kg/m2; 0.96 MeV with 4.22e-9")
# e, c, hbar exact SI by definition of the units
e,c,hb=1.602176634e-19,299792458.,1.054571817e-34
MeV=1e6*e; kgm2=lambda M:(M*MeV)**3/(hb*c)**2/c**2
root=lambda s:(s*c**2*(hb*c)**2)**(1/3)/MeV
for M,s in((.93,3.85e-9),(.96,4.22e-9)): print("  (%.2f MeV)^3 = %.3e kg/m2, ratio to printed %.0f; density is the cube of %.4f MeV"%(M,kgm2(M),kgm2(M)/s,root(s)))
W=(2*F*F*m)**(1/3); print("  wall / density limit %.2e; wall / cube limit %.2e"%(kgm2(W)/3.85e-9,(W/.93)**3)); print("  factor for 0.93 with its last digit: %.0f to %.0f"%(kgm2(.925)/3.85e-9,kgm2(.935)/3.85e-9)); print("  factor for 0.96: %.0f to %.0f"%(kgm2(.955)/4.22e-9,kgm2(.965)/4.22e-9))
print("\n[F-12] degree of the body-frame axis conj(u) e1 (p. 18), u = random smooth map, e1 = u r-hat")
def qm(a,b): 
    a0,a1=a[...,:1],a[...,1:]; b0,b1=b[...,:1],b[...,1:]
    return np.concatenate((a0*b0-np.sum(a1*b1,-1,keepdims=True),a0*b1+b0*a1+np.cross(a1,b1)),-1)
cj=lambda a:a*np.array([1,-1,-1,-1])
nt,np_=200,400; th=(np.arange(nt+1))*pi/nt; phi=np.arange(np_+1)*2*pi/np_
T,Pp=np.meshgrid(th,phi,indexing='ij'); r=np.stack((np.sin(T)*np.cos(Pp),np.sin(T)*np.sin(Pp),np.cos(T)),-1)
u=np.concatenate((1.0+0*r[...,:1],.7*r[...,1:2],.4*r[...,2:]*r[...,:1],-.5*r[...,:1]),-1); u/=np.linalg.norm(u,axis=-1,keepdims=True)
e1=qm(u,np.concatenate((0*r[...,:1],r),-1))
def degree(U,E1):
    d=qm(cj(U),E1)[...,1:]
    A,B,C,D=d[:-1,:-1],d[1:,:-1],d[1:,1:],d[:-1,1:]
    def om(a,b,c): return 2*np.arctan2(np.sum(a*np.cross(b,c),-1),1+np.sum(a*b,-1)+np.sum(b*c,-1)+np.sum(c*a,-1))
    return (om(A,B,C).sum()+om(A,C,D).sum())/(4*pi)
for su in(1,-1):
  for se in(1,-1): print("  (%+d u, %+d e1): degree %+.4f"%(su,se,degree(su*u,se*e1)))
print("  failing input: 'a flip of u alone leaves the charge' -> change %.0f, flagged"%(degree(-u,e1)-degree(u,e1)))
print("\n[J-21] M_N 938.9 (p. 9); A = 2(g'/g - sigma/M)")
MN=938.9
print("  118 MeV: ratio %.4f (117.5 to 118.5: %.4f to %.4f)"%(118/MN,117.5/MN,118.5/MN))
for A,s,dA,ds,pl in((.205,22.2,.0005,.05,"p. 30 with 22.20 of p. 95"),(.2028,22.2,.00005,.005,"p. 95"),(.16,44,.005,.5,"p. 30"),(.13,59,.005,.5,"p. 30")):
    print("  A=%.4f sigma=%.1f (%s): ratio %.4f (%.4f to %.4f)"%(A,s,pl,A/2+s/MN,(A-dA)/2+(s-ds)/MN,(A+dA)/2+(s+ds)/MN))
hc=e and hb*c/e/1e6*1e15
for A in(.205,.2028): print("  k* for A=%.4f: %.3f fm^-1; with 100 MeV (failing input) %.3f"%(A,m/hc*sqrt(1/A-1),100/hc*sqrt(1/A-1)))
