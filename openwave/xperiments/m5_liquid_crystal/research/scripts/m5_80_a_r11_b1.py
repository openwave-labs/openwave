# M5.80, F-11
# reader A
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_a_r11_b1.py
"""F-11: does a second row exclude B1; does a field term outside U+U^+ split n from p."""
import numpy as np
from scipy.integrate import quad
print("inputs: chi = 1/4 for the odd pin, a02 -0.0444(10) (p. 10); 44.3 against 50.5(5.4) deg (p. 77); sigma_N B1 43-48 (32-36 lag), criterion 40-63 by more than 25 percent (p. 119); share > 94 percent (p. 119); m, F (p. 9)")
m,F=138.04,92.2
R={}
R["E2"]=abs(-.25*m*m/4/np.pi/F/F+.0444)/.001>3; R["E3"]=False  # no even share in B1
R["E4, E9"]=1.0<.94                                             # linear share of B1 is 1
R["E5"]=(43<40*.75 or 48>63*1.25) and (32<40*.75 or 36>63*1.25)
T=np.linspace(0,np.pi,20001); V=1-np.cos(T); R["E6"]=V[-1]<V[-2]  # second minimum at u=-n
R["E7"]=abs(44.3-50.5)/5.4>3; R["E10"]=(V-.5*np.sin(T)**2).min()<-1e-12
print("exclusion of B1 by each row's own number:",R,"; E8 'a genuine choice', E11 favours it, E12 a combined transformation keeps it")
s=[np.array([[0,1],[1,0]],complex),np.array([[0,-1j],[1j,0]]),np.diag([1.,-1]).astype(complex)]
e=np.eye(2)
def rot(ax,t): ax=np.array(ax)/np.linalg.norm(ax); return np.cos(t/2)*e+1j*np.sin(t/2)*sum(a*x for a,x in zip(ax,s))
gx,gw=np.polynomial.legendre.leggauss(24); ph=np.arange(24)*2*np.pi/24
G=0
def split(op,spin,N=120,r1=6.):
    r=(np.arange(N)+.5)*r1/N; tot=0
    for ri in r:
        f=2*np.arctan(1/ri**2); fp=-4*ri/(1+ri**4)
        B0=-fp*np.sin(f)**2/(2*np.pi**2*ri**2)
        for c,w in zip(gx,gw):
            for p in ph:
                n=np.array([np.sqrt(1-c*c)*np.cos(p),np.sqrt(1-c*c)*np.sin(p),c]); U=np.cos(f)*e+1j*np.sin(f)*sum(a*x for a,x in zip(n,s))
                Ud=1j*spin/2*(s[2]@U-U@s[2]); tot+=op(U,Ud,B0*(fp**2+2*np.sin(f)**2/ri**2)**G)*ri**2*w*2*np.pi/24*r1/N
    return tot
X=lambda U:U+U.conj().T
pin=lambda U,Ud,B:B*0+np.trace(s[2]@X(U)).real
cur=lambda U,Ud,B:B*np.trace(X(U)@s[2]@((-1j)*(U.conj().T@Ud-Ud@U.conj().T))).real
print("test term (reader's): O = B^mu tr[tau3 (U+U^+) V_mu], V_mu = -i(U^+ d_mu U - d_mu U U^+), coefficient m_u - m_d. Even under parity and charge conjugation; built from the field, with derivatives. Hedgehog turned about isospin axis 3 at rate w:")
print("  pin without derivatives, tr tau3 (U+U^+): %.1e"%split(pin,1.,N=60))
print("  O itself: %.1e at w = +1. It vanishes on a hedgehog for a reason of its own: the radial integrand is F' sin^4 F cos F, a total derivative"%split(cur,1.))
G=1; a,b,c0=split(cur,1.),split(cur,-1.),split(cur,0.)
print("  O times the invariant density -tr(d_i U d_i U^+)/2 ... = F'^2 + 2 sin^2 F/r^2 (two more gradients): w = +1, -1, 0: %.4f, %.4f, %.4f, in the script's units"%(a,b,c0))
print("  odd in w, so opposite for I3 = +1/2 and -1/2: a term on the field alone with derivatives that splits n from p:",abs(a)>1e-3 and abs(a+b)<1e-9)
print("  no such term is in eq. (10); p. 3 leaves open 'a pin on the field that tells u from d (open: WZW ...)'. No size is claimed")
print("FAILING INPUT a B1 with chi = 0.35 must be excluded by E2:",abs(-.35*m*m/4/np.pi/F/F+.0444)/.001>3)
