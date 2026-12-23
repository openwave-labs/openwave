# M5.80, K-10
# reader A
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_a_k10_stars.py
"""K-10: TOV stars from the printed energy splits; arithmetic of the cohesion numbers. No muons, no crust."""
import numpy as np
from math import pi,sqrt
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
print("inputs L14 (superseded, p. 31): E2/E4/E6/V = 578.6/10.8/232.7/43.5 MeV, n_s = 0.243 fm^-3, e0 = 58 MeV; P90 (p. 233): 718.2/7.0/330.7/94.2, n_s = 0.209, S = 32.02 MeV")
print("e(n) = E2 x + E4/x + E6/x^3 + V x^3 + e0, x = (n_s/n)^(1/3) (p. 31); eps = n e (rest mass included), P = n^2 de/dn; S0 = 24.4 or 32, gamma = 2/3 or 1 (p. 31)")
G=1.3238e-6  # G Msun/c^2 km -> with MeV/fm^3
# conversion: 1 MeV/fm^3 = 1.60217663e32 Pa; G=6.6743e-11, c=2.99792458e8, Msun=1.98841e30 (standard unit conversions only)
g_,c_,Ms=6.6743e-11,2.99792458e8,1.98841e30; J=1.602176634e32
k=g_*J*1e6/c_**4   # geometric km^-2 per MeV/fm^3
RS=g_*Ms/c_**2/1e3 # km per solar mass
hc=197.3269804
class EOS:
    def __init__(s,E,ns,e0,S0=0,gam=1,mass=True):
        s.E,s.ns,s.e0,s.S0,s.gam,s.mass=E,ns,e0,S0,gam,mass
        n=np.concatenate([np.linspace(.3,1.6,900),np.geomspace(1.601,14,1400)])*ns
        x=(ns/n)**(1/3);E2,E4,E6,V=E
        e=E2*x+E4/x+E6/x**3+V*x**3+e0; de=(-E2*x+E4/x+3*E6/x**3-3*V*x**3)/3/n
        if S0:
            S=S0*(n/ns)**gam; dS=gam*S/n; xp=np.array([brentq(lambda y:4*Si*(1-2*y)-hc*(3*pi**2*ni*y)**(1/3),1e-12,.5) for Si,ni in zip(S,n)])
            s.xp=xp; e=e+S*(1-2*xp)**2; de=de+dS*(1-2*xp)**2
            kf=hc*(3*pi**2*n*xp)**(1/3); ee=.75*kf*xp; e=e+ee; de=de+ee/3/n
        s.n=n; s.e=e; s.P=n*n*de; s.eps=n*(e if mass else e-sum(E)-e0)
        i=np.where(s.P>0)[0]; j=i[0]
        while j>0 and s.P[j-1]>0: j-=1
        # keep the branch above the last zero of P
        z=np.where(s.P<=0)[0]; j=z[-1]+1 if len(z) else 0
        n0=np.interp(0,[s.P[j-1],s.P[j]],[n[j-1],n[j]]); eps0=np.interp(0,[s.P[j-1],s.P[j]],[s.eps[j-1],s.eps[j]])
        s.p=np.r_[0,s.P[j:]]; s.ep=np.r_[eps0,s.eps[j:]]; s.nn=np.r_[n0,n[j:]]; s.n0=n0; s.e_at0=np.interp(n0,n,e)
    def cs2(s,r): i=np.searchsorted(s.nn,r*s.ns); return (s.p[i+1]-s.p[i-1])/(s.ep[i+1]-s.ep[i-1])
    def star(s,pc):
        ef=lambda p:np.interp(p,s.p,s.ep)
        def f(r,y):
            p,m=y; 
            if p<=0: return [0,0]
            e=ef(p)*k; q=p*k
            return [-(e+q)*(m+4*pi*r**3*q)/(r*(r-2*m))/k,4*pi*r*r*e]
        ev=lambda r,y:y[0]-1e-7*pc; ev.terminal=True
        r0=1e-3; o=solve_ivp(f,(r0,40),[pc,4*pi/3*r0**3*ef(pc)*k],events=ev,rtol=1e-8,atol=1e-12,max_step=.2)
        return o.y[1,-1]/RS,o.t[-1]
    def curve(s):
        ps=np.geomspace(3,s.p[-1]*.98,70); a=np.array([s.star(p) for p in ps]); i=a[:,0].argmax(); M,R=a[:i+1].T
        from scipy.interpolate import PchipInterpolator
        lo=ps[max(i-1,0)];hi=ps[min(i+1,len(ps)-1)]; best=max((s.star(p)+(p,) for p in np.linspace(lo,hi,25)))
        rad=lambda m:float(PchipInterpolator(M,R)(m)) if m<M[-1] else None
        return dict(Mmax=best[0],RMmax=best[1],nc=np.interp(best[2],s.p,s.nn)/s.ns,R14=rad(1.4),R20=rad(2.0))
def show(n,E):
    d=E.curve(); print(f"{n}: E/B at P=0 {E.e_at0:.1f} MeV at n = {E.n0:.3f}; Mmax {d['Mmax']:.3f} Msun at n_c/n_s = {d['nc']:.2f}; R1.4 = {d['R14']:.2f}, R2.0 = {d['R20']:.2f} km"); return d
L=(578.6,10.8,232.7,43.5);P=(718.2,7.0,330.7,94.2)
print("sums: L14 %.1f, P90 %.1f; Derrick residual E2+... : L14 %.2f, P90 %.2f MeV"%(sum(L),sum(P),-L[0]+L[1]+3*L[2]-3*L[3],-P[0]+P[1]+3*P[2]-3*P[3]))
a=EOS(L,.243,58); d=show("L14 symmetric, eps = n e",a); print("  c_s^2 at 2 and 5 n_s: %.2f, %.2f (printed 0.37, 0.63)"%(a.cs2(2),a.cs2(5)))
print("  printed p. 31: 2.63 at 4.8 n0-units, 11.2, 12.3; p. 237: 2.629, 11.26; with crust 0.3-0.5: %.1f to %.1f (printed 11.5-11.7)"%(d['R14']+.3,d['R14']+.5))
for h in((.2425,),(.2435,)): show(f"L14 at n_s={h[0]}",EOS(L,h[0],58))
for S0 in(24.4,32):
    for g in(2/3,1): b=EOS(L,.243,58,S0,g); show(f"L14 beta, S0={S0}, gamma={g:.2f}",b); print("  proton fraction at n_s, 2 n_s: %.3f, %.3f (printed 1.4-3 %%, 3-9 %%)"%(np.interp(.243,b.n,b.xp),np.interp(.486,b.n,b.xp)))
print("  printed: Mmax 2.63-2.67, R1.4 11.3-11.4, minimum E/A 947-954")
for n,e0 in(("saturation anchor, E/A = 923 at n_s",923-sum(P)),("isolated static mass",0.),("same offset as L14 +58",58)):
    for ns in(.2095,.2085): show(f"P90 symmetric, {n}, n_s={ns}",EOS(P,ns,e0))
for g in(2/3,1): b=EOS(P,.209,923-sum(P),32.02,g); show(f"P90 beta, saturation anchor, gamma={g:.2f}",b); print("  x_p at n_s, 2n_s: %.3f %.3f (printed 0.035, 0.060); minimum E/A %.1f at %.3f (printed 953.5 at 0.202)"%(np.interp(.209,b.n,b.xp),np.interp(.418,b.n,b.xp),b.e_at0,b.n0))
print("  printed p. 233: 3.14, 12.06; p. 230: 3.1411, 12.061, c_s^2 0.534-0.859")
print("n_s from E6/K: L14 %.4f (0.243), P90 %.4f (0.209)"%(232.7/958,330.7/1578.9))
print("cohesion: 865.67-560.42 = %.2f (305); 305-16 = %d (289); 289+73.25 = %.2f (362); (Delta-N)/4 = %.2f (73.25); M_N-865.6 = %.1f (73.3)"%(865.67-560.42,305-16,289+73.25,293/4,938.9-865.6))
print("V1 crystals: -329 with K 2.52, -287 with 2.89 (p. 68), -357 with 2.57 (p. 69) GeV: range -287 to -357, K 2.52 to 2.89 against the gate's 2.5-3.0")
bad=EOS(L,.243,58,mass=False); print("FAILING INPUT rest mass left out: c_s^2 at 2, 5 n_s = %.2f, %.2f -> flagged %s"%(bad.cs2(2),bad.cs2(5),abs(bad.cs2(2)-.37)>.02))
print("FAILING INPUT rotor counted twice: %.1f, flagged %s"%(289+146.5,abs(289+146.5-362)>.5))

print("where the printed sound speeds 0.37, 0.63 (pp. 31, 223) come from:")
for add in(0,865.6,938.9): c=EOS(L,.243,58+add); d=c.curve(); print(f"  offset e0 = 58 + {add}: E/A at n_s = {c.e_at0:.0f} MeV, c_s^2(2), c_s^2(5) = {c.cs2(2):.2f}, {c.cs2(5):.2f}, Mmax = {d['Mmax']:.2f}, R1.4 = {d['R14']:.2f}")
b=EOS(P,.209,923-sum(P),32.02,2/3); print("P90 beta: c_s^2 at 1, 2, 3, 4, 5 n_s:",[round(b.cs2(x),3) for x in(1,2,3,4,5)],"at the center of the heaviest star",round(b.cs2(2.66),3),"(printed range 0.534-0.859, p. 230)")
for ea in(922.9,923.6,930,934,938.9): d=EOS(P,.209,ea-sum(P)).curve(); print(f"P90 symmetric with E/A = {ea} at n_s: Mmax {d['Mmax']:.3f}, R1.4 {d['R14']:.2f}")
