# M5.80, J-6
# refutation attempt 1
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_x1_j6_stars.py
"""J-6. Own route: units of the star equation calibrated on the release's own symmetric star (p.237), enthalpy form of TOV
(Lindblom), offset fixed by the neutral minimum of p.233. No astronomical constant is typed."""
import numpy as np, math
from scipy.optimize import brentq, minimize_scalar
from scipy.interpolate import CubicSpline
from scipy.integrate import solve_ivp
hc=(2*782.65**2*1578.9/15.867**2)**(1/3)
print("INPUTS: L14 split 578.6/10.8/232.7/43.5, ns=0.243, e0=58 (p.31), star 2.629 Msun, 11.26 km (p.237);")
print("        P90 split 718.2/7.0/330.7/94.2, ns=0.209, S=32.02, minimum 953.5 at 0.202, xp 0.035, 0.060, p(0.079)=-35 (p.233); gamma 2/3 or 1 (Fig.127, p.31); hbar c=%.2f (pp.31, 230, 256)"%hc)
L14=((578.6,10.8,232.7,43.5),.243); P90=((718.2,7.0,330.7,94.2),.209)
def esym(n,c):
    (a,b,s,v),ns=c; x=(ns/n)**(1/3); return a*x+b/x+s/x**3+v*x**3
def beta(n,c,S0,g):
    S=S0*(n/c[1])**g
    x=brentq(lambda x:4*S*(1-2*x)-hc*(3*math.pi**2*n*x)**(1/3),1e-12,.5)
    return S*(1-2*x)**2+.75*hc*(3*math.pi**2*n)**(1/3)*x**(4/3),x
def star(c,e0,S0=None,g=2/3,hmax=1.35):
    ns=c[1]; N=np.geomspace(.5*ns,14*ns,1400)
    E=np.array([esym(n,c)+e0+(beta(n,c,S0,g)[0] if S0 else 0) for n in N]); sp=CubicSpline(N,E); d=sp.derivative()
    n0=brentq(lambda n:float(d(n)),.7*ns,1.3*ns)                       # p=0 surface
    n=np.geomspace(n0,13.9*ns,4000); p=n**2*d(n); eps=n*sp(n); p[0]=0
    mu=(eps+p)/n; H=np.log(mu/mu[0])                                  # p=0 there
    pi=lambda h:np.interp(h,H,p); ei=lambda h:np.interp(h,H,eps)
    def run(hc_):
        e,pc=ei(hc_),pi(hc_); dh=1e-5*hc_
        r=math.sqrt(3*dh/(2*math.pi*(e+3*pc))); m=4*math.pi/3*e*r**3
        f=lambda h,y:[-y[0]*(y[0]-2*y[1])/(y[1]+4*math.pi*y[0]**3*pi(h)),0] 
        def f(h,y):
            r,m=y; dr=-r*(r-2*m)/(m+4*math.pi*r**3*pi(h)); return [dr,4*math.pi*r*r*ei(h)*dr]
        s=solve_ivp(f,(hc_-dh,0),[r,m],rtol=1e-8,atol=1e-14); return s.y[0,-1],s.y[1,-1]
    top=min(H[-1]*.98,hmax)
    o=minimize_scalar(lambda h:-run(h)[1],bounds=(.05,top),method='bounded',options={'xatol':1e-4})
    return n0,float(sp(n0)),run,o.x,-o.fun
# calibration
_,_,run,hm,Mm=star(L14,58.); k=Mm/2.629                                # dimensionless mass of one Msun
R14=lambda run,hm:run(brentq(lambda h:run(h)[1]-1.4*k,.01,hm))[0]
km=11.26/R14(run,hm)
print("calibration: G Msun/c^2 comes out as %.4f km"%(k*km))
print("check on p.31: R at 2.0 Msun %.2f km (printed 12.3)"%(km*run(brentq(lambda h:run(h)[1]-2*k,.01,hm))[0]))
base=None
def report(t,c,e0,S0=None,g=2/3):
    n0,e,run,hm,Mm=star(c,e0,S0,g); r=R14(run,hm)*km
    print("%-42s e0=%7.1f  surface %.3f fm^-3, E/A %.1f  Mmax %.3f  R1.4 %.3f"%(t,e0,n0,e,Mm/k,r)); return Mm/k,r
res={}
for g in(2/3,1.):
    f=lambda n:esym(n,P90)+beta(n,P90,32.02,g)[0]
    o=minimize_scalar(f,bounds=(.15,.25),method='bounded',options={'xatol':1e-7}); e0=953.5-o.fun
    h=1e-5; pr=.079**2*(f(.079+h)-f(.079-h))/(2*h)
    print("gamma=%.2f: minimum at %.3f; offset %.1f; symmetric E/A at ns %.1f; xp %.3f %.3f; p(0.079)=%.1f"%(g,o.x,e0,esym(.209,P90)+e0,beta(.209,P90,32.02,g)[1],beta(.418,P90,32.02,g)[1],pr))
    res[g]=(report("  P90, electrons",P90,e0,32.02,g),report("  P90, symmetric, same offset",P90,e0))
print("symmetric P90 with other offsets (sum of the split 1150.1):")
for t,e0 in(("  E/A = 938.9-16 = 922.9",922.9-1150.1),("  E/A = 938.9 (isolated mass)",938.9-1150.1),("  static mass kept, offset 0",0.),("  offset 58 as on L14",58.),("  neutral minimum's 953.5 for symmetric",953.5-1150.1)): report(t,P90,e0)
# which symmetric offset would give 3.1411, 12.061?
g=lambda e0:star(P90,e0)[4]/k-3.1411
try:
    x=brentq(g,-235,-150,xtol=.05); report("  symmetric, offset solved for 3.1411",P90,x)
except ValueError as ex: print("no symmetric offset gives 3.1411",ex)
print("neutral matter on L14, S0=24.4 and 32, for p.31:"); 
for S0 in(24.4,32.): report("  L14, electrons, S0=%.1f"%S0,L14,58.,S0)
# last digits of the split, symmetric and neutral
import itertools
print("last digits (each input moved to both ends, extremes):")
out=[]
for d6 in(-.05,.05):
  for dn in(-.0005,.0005):
    c=((718.2,7.0,330.7+d6,94.2),.209+dn); f=lambda n:esym(n,c)+beta(n,c,32.02,2/3)[0]
    e0=953.5-minimize_scalar(f,bounds=(.15,.25),method='bounded').fun
    a=star(c,e0,32.02); b=star(c,e0); out.append((a[4]/k,b[4]/k))
print("  electrons %.3f to %.3f ; symmetric %.3f to %.3f"%(min(o[0] for o in out),max(o[0] for o in out),min(o[1] for o in out),max(o[1] for o in out)))
print("  (2.629 itself is good to 0.0005/2.629, that is +-0.0006 on 3.14)")
# failing input: rest mass left out of eps
n0,e,run,hm,Mm=star(P90,-1150.1+30.,None)
print("FAILING INPUT rest mass left out (E/A about 30 MeV at ns): Mmax %.2f"%(Mm/k),"FLAGGED" if abs(Mm/k-3.14)>.02 else "MISSED")
