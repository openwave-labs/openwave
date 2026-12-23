# M5.80, K-4
# the comparison
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_c_d_scale.py
"""Which matching scales return both printed D-wave numbers of the old card, 3.54 and 1.05 (pp. 35, 256), and what each scale gives.
Inputs: e_S = 4.727, M_Z = 889, M_H = 5000 MeV (p. 256); F = 92.2, running 139.57 and cards 138.04 MeV (p. 9); gamma 1/3, 2/3 (V-11); formula V-12."""
import itertools
from math import pi,log
def D(e,Z,H,F,mu,mr,ml):
    l2=1/(4*e*e); l1=-l2+F*F/Z**2+F*F/3/H**2; b=lambda l,g:32*pi**2*l/g+log(mu*mu/mr/mr); a,c=b(l1,1/3),b(l2,2/3); p=1e3*ml**4/(1440*pi**3*F**4); return p*(a+4*c-53/8),p*(a+c-103/40)
Q=((4.727,.0005),(889,.5),(5000,.5),(92.2,.05))
print(__doc__)
def rng(mu,mr,ml):
    v=[D(*q,mu,mr,ml) for q in itertools.product(*[(x-h,x,x+h) for x,h in Q])]; return [(min(x[k] for x in v),max(x[k] for x in v)) for k in(0,1)]
def ok(mu,mr,ml): a,b=rng(mu,mr,ml); return a[1]>=3.535 and a[0]<=3.545 , b[1]>=1.045 and b[0]<=1.055
for n,mr,ml in(("p. 9 as printed: running 139.57, lengths 138.04",139.57,138.04),("one mass 138.04",138.04,138.04),("one mass 139.57",139.57,139.57)):
    A=[m for m in range(400,1201) if ok(m,mr,ml)[0]]; B=[m for m in range(400,1201) if ok(m,mr,ml)[1]]; J=sorted(set(A)&set(B))
    print(n,": 3.54 for scales",(A[0],A[-1]) if A else None,"; 1.05 for",(B[0],B[-1]) if B else None,"; both for",(J[0],J[-1]) if J else None)
print("FAILING INPUT, the scale 547 MeV of the later card:",[tuple(round(x,3) for x in r) for r in rng(547.4,139.57,138.04)],"flagged",not any(ok(547.4,139.57,138.04)))
