# M5.80, K-10
# reader B
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_b_k10_stars.py
"""K-10: stars of the uniform-cell proxy; arithmetic of the cohesion numbers."""
import math
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.interpolate import CubicSpline
hc=197.3269804; G=6.67430e-11; c=299792458.; kg=9.1093837139e-31/0.51099895069  # kg per MeV; Table 1.1 (sheet_check.md)
kap=G/c**2*kg*1e45*1e6      # (MeV/fm^3 -> 1/km^2): G/c^2 [m/kg]*kg/MeV*1e45/m^3 = 1/m^2 -> *1e6 1/km^2
mn,mp,me=939.56542,938.27209,0.51099895; MN=938.92
C={"L14 (superseded, p.31)":(578.6,10.8,232.7,43.5,232.7/958),"P90 (current, p.233)":(718.2,7.0,330.7,94.2,.209)}
def eos(E,ns,off,S0=None,gam=1.,rest=True):
    E2,E4,E6,V=E
    def pt(n):
        x=(ns/n)**(1/3); e=E2*x+E4/x+E6/x**3+V*x**3+off; de=(-E2*x+E4/x+3*E6/x**3-3*V*x**3)/(3*n); xp=0.
        if S0:
            S=S0*(n/ns)**gam; f=lambda y:4*S*(1-2*y)+mn-mp-hc*(3*math.pi**2*n*y)**(1/3)
            xp=brentq(f,1e-9,.5); mu=hc*(3*math.pi**2*n*xp)**(1/3)
            e+=S*(1-2*xp)**2+(1-xp)*(mn-MN)+xp*(mp-MN)+.75*mu*xp; de+=gam*S/n*(1-2*xp)**2+.25*mu*xp/n
        return e,n*n*de,xp
    return pt
def star(pt,ns,rest=True):
    n=np.linspace(.55*ns,9*ns,6000); A=np.array([pt(a) for a in n]); e,p=A[:,0],A[:,1]
    i=np.where(p<=0)[0][-1]; n0=brentq(lambda a:pt(a)[1],n[i],n[i+1]); e0=pt(n0)[0]
    nn=np.r_[n0,n[i+1:]]; pp=np.r_[0,p[i+1:]]; ee=np.r_[e0,e[i+1:]]*nn
    if not rest: ee=ee-nn*MN; 
    eps=lambda q:np.interp(q,pp,ee); M,R,N=[],[],[]
    for k in range(6,len(nn),30):
        def f(r,y):
            m,q=y; q=max(q,0.); E=eps(q); return [4*math.pi*r*r*E*kap,-(E+q)*kap*(m/kap+4*math.pi*r**3*q)/(r*(r-2*m))]
        ev=lambda r,y:y[1]-1e-9; ev.terminal=True
        s=solve_ivp(f,(1e-3,60),[4/3*math.pi*1e-9*ee[k]*kap,pp[k]],events=ev,rtol=1e-8,atol=1e-11,max_step=.1)
        M.append(s.y[0,-1]);R.append(s.t[-1]);N.append(nn[k])
        if len(M)>6 and M[-1]<M[-6]: break
    M,R=np.array(M),np.array(R); j=M.argmax(); a=np.polyfit(np.arange(max(0,j-2),j+3)[:len(M[max(0,j-2):j+3])],M[max(0,j-2):j+3],2); Mx=a[2]-a[1]**2/4/a[0]
    return Mx,lambda m:float(CubicSpline(M[:j-2],R[:j-2])(m)),n0,e0,N[j]
E,ns=C["L14 (superseded, p.31)"][:4],C["L14 (superseded, p.31)"][4]
sym=lambda E:922.92-sum(E)                    # E/A = 938.92-16 at n_s (p.31: 'putting E/A at its measured value')
print("offset e0 for L14: %.1f MeV (printed 58)"%sym(E))
Mk,R,_,_,nc=star(eos(E,ns,sym(E)),ns); sun=Mk/2.629
print("unit of mass set once, on the 2.629 solar masses of p.237 for the symmetric L14 proxy: G M_sun/c^2 = %.4f km (no source open to the reader prints it)"%sun)
print("L14 symmetric: R1.4 = %.2f km (printed 11.26, p.237; 11.2, p.31), R2.0 = %.2f (12.3), central density %.2f n_s"%(R(1.4*sun),R(2*sun),nc/ns))
for S0,g in((24.4,2/3),(24.4,1.),(32.,2/3),(32.,1.)):
    m,r,n0,e0,_=star(eos(E,ns,sym(E),S0,g),ns); print("L14 beta, S0=%.1f gamma=%.2f: Mmax %.3f (2.63-2.67) R1.4 %.2f (11.3-11.4), min E/A %.1f (947-954)"%(S0,g,m/sun,r(1.4*sun),e0))
E,ns=C["P90 (current, p.233)"][:4],330.7/1578.9; print("P90: n_s = E6/K = %.5f (printed 0.209)"%ns)
for n,off in(("saturation offset",sym(E)),("isolated static mass anchor",MN-sum(E)),("raw classical",0.)):
    m,r,n0,e0,_=star(eos(E,ns,off),ns); print("P90 SYMMETRIC, %-28s Mmax %.4f R1.4 %.3f"%(n,m/sun,r(1.4*sun)))
for g in(2/3,1.):
    pt=eos(E,ns,sym(E),32.02,g); m,r,n0,e0,_=star(pt,ns); print("P90 BETA (S0=32.02, gamma=%.2f): Mmax %.4f R1.4 %.3f; min E/A %.1f at n=%.3f (printed 953.5 at 0.202); xp(ns) %.3f xp(2ns) %.3f (0.035, 0.060); P(0.079)=%.0f (-35)"%(g,m/sun,r(1.4*sun),e0,n0,pt(ns)[2],pt(2*ns)[2],pt(.079*1.0)[1]))
def shift(g):
    f=lambda o:star(eos(E,ns,sym(E)+o,32.02,g),ns)
    o=brentq(lambda o:f(o)[3]-953.5,-3,3,xtol=.02); return o,f(o)
for g in(2/3,1.):
    o,(m,r,n0,e0,_)=shift(g); a=star(eos(E,ns,sym(E)+o),ns); print("P90 with the offset that the printed minimum 953.5 fixes (gamma=%.2f, shift %.2f MeV): BETA Mmax %.4f R1.4 %.3f; SYMMETRIC with the same offset Mmax %.4f R1.4 %.3f"%(g,o,m/sun,r(1.4*sun),a[0]/sun,a[1](1.4*sun)))
print("printed for P90: 3.14, 12.06 (pp.31, 35, 233), 3.1411, 12.061 (p.230)")
o,(m,_,_,_,_)=shift(2/3); print("the two maximal masses share one mass unit: ratio P90 beta / L14 symmetric = %.4f, printed 3.1411/2.629 = %.4f; with the unit set on 3.1411 instead, L14 gives %.3f (printed 2.63)"%(m/Mk,3.1411/2.629,Mk/m*3.1411))
print("arithmetic: 305-16=%d (289); 289+73.25=%.2f (362); 938.92-865.67=%.2f (73.25); 865.67-560.42=%.2f (305)"%(305-16,289+73.25,938.92-865.67,865.67-560.42))
print("rotor (3/4)hbar Omega from (3/2)/I=293 MeV: (3/8)/I = %.2f"%(293/4))
print("V1 range of the gate, -287 to -357 with K 2.5-3.0 GeV: places p.68 (-287, 2.89 at its own zero of pressure; -329, 2.52), p.69 (-357, 2.57), p.123; the gate names 'page 3', which prints none of them")
E1,n1=C["L14 (superseded, p.31)"][:4],C["L14 (superseded, p.31)"][4]
try:
    m,r,*_=star(eos(E1,n1,sym(E1)+16),n1,rest=False); print("FAILING INPUT, rest mass left out: Mmax %.2f against 2.63 ->"%(m/sun),"flagged" if abs(m/sun-2.63)>.005 else "NOT FLAGGED")
except Exception as x: print("FAILING INPUT, rest mass left out: no star solution ->flagged",type(x).__name__)
print("FAILING INPUT, rotor counted twice: 289+2*73.25=%.1f against 362 -> flagged"%(289+146.5))
