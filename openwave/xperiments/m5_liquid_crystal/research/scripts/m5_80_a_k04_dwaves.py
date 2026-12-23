# M5.80, K-4
# reader A
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_a_k04_dwaves.py
"""K-4: scale of l1+l2=0, eS there, one-loop D waves. Formula: value sheet V-12 (a20, a22) and V-13; running: V-11."""
from math import *
print("inputs: lbar1=-0.4(6), lbar2=4.3(1) (p. 41; V-9); gamma 1/3, 2/3 (p. 41; V-11); M_pi+ = 139.57, F = 92.2 (p. 9); MZ, MH as named")
M=139.57;F=92.2
def scale(b1,b2,g1=1/3,g2=2/3): return M*exp((g1*b1+g2*b2)/(g1+g2)/2)
def lr(b,g,mu): return g/(32*pi**2)*(b+log(M*M/mu/mu))
def bar(l,g,mu): return 32*pi**2*l/g+log(mu*mu/M/M)
mu=scale(-.4,4.3); l2=lr(4.3,2/3,mu); l1=lr(-.4,1/3,mu); e=1/sqrt(4*l2)
print(f"mu* = {mu:.1f} MeV (printed 547); l1 = {l1:.5f}, l2 = {l2:.5f} (p. 76: -0.00333, +0.00326 at 547.4); eS = {e:.2f} (printed 8.7)")
rng=[(scale(-.4+a*.6,4.3+b*.1),1/sqrt(4*lr(4.3+b*.1,2/3,scale(-.4+a*.6,4.3+b*.1)))) for a in(-1,0,1) for b in(-1,0,1)]
print("over the errors, corners: mu* %.0f to %.0f (printed 480-630), eS %.2f to %.2f"%(min(r[0] for r in rng),max(r[0] for r in rng),min(r[1] for r in rng),max(r[1] for r in rng)))
q=[(rng[1][1]-rng[7][1])/2,(rng[3][1]-rng[5][1])/2]; print("errors on eS in quadrature: %.2f (printed 0.6)"%hypot(*q))
print("eS if matched at 770 MeV: %.1f (printed 11.6); lr2(770)=%.5f; l2/l1 at 770 = %.3f (printed about -0.45, p. 35, p. 89)"%(1/sqrt(4*lr(4.3,2/3,770)),lr(4.3,2/3,770),lr(4.3,2/3,770)/lr(-.4,1/3,770)))
rr=[lr(4.3+b*.1,2/3,770)/lr(-.4+a*.6,1/3,770) for a in(-1,0,1) for b in (-1,0,1)]; print("ratio over the errors %.2f to %.2f"%(min(rr),max(rr)))
def D(b1,b2,m=M): p=m**4/(1440*pi**3*F**4); return 1e3*p*(b1+4*b2-53/8),1e3*p*(b1+b2-103/40)
def show(n,t,pr): print(f"{n}: 10^3 a20 = {t[0]:.3f}, 10^3 a22 = {t[1]:.3f}; printed {pr}")
show("data's constants (p. 44)",D(-.4,4.3),"1.20, 0.156"); print("a22 over lbar1's error: %.3f to %.3f (printed 0.085-0.226)"%(D(-1,4.3)[1],D(.2,4.3)[1]))
def card(eS,MZ,MH,mu):
    a=1/(4*eS**2); l1=-a+(F*F/MZ**2 if MZ else 0)+(F*F/3/MH**2 if MH else 0); return bar(l1,1/3,mu),bar(a,2/3,mu)
for MZ,n in((4180,"1.26, 0.223; lbar1 = 0.17 at 0.95 sigma"),(None,"1.21, 0.168 as MZ to infinity")):
    b=card(e,MZ,5000,mu); show(f"card eS={e:.3f} MZ={MZ} MH=5000 lbar1={b[0]:.3f} ({(b[0]+.4)/.6:.2f} sigma) lbar2={b[1]:.3f}",D(*b),n)
b=card(e,None,None,mu); show(f"commutator alone lbar1={b[0]:.3f} lbar2={b[1]:.3f} (returns the input constants)",D(*b),"none")
for m in(547.4,770,775.26):
  b=card(4.727,889,5000,m)
  for mp in(139.57,138.04): show(f"old card eS=4.727 MZ=889 MH=5000 at mu={m}, length with m={mp}",D(*b,mp),"3.54, 1.05 (pp. 35, 256; scale not printed there; p. 89 names Mrho for this test; p. 9: cards use 138.04, running 139.57)")
g=scale(-.4,4.3,2/3,1/3); print(f"FAILING INPUT gammas exchanged: mu* = {g:.0f} -> flagged {not 546.5<=g<=547.5}")
b=(bar(+l2,1/3,mu),bar(l2,2/3,mu)); t=D(*b); print(f"FAILING INPUT sign of l1 changed: 10^3 a20 = {t[0]:.2f} -> flagged {abs(t[0]-1.2)>.05}")
