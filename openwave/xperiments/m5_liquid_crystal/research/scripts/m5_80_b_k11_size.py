# M5.80, K-11
# reader B
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_b_k11_size.py
"""K-11: the electron size."""
import itertools, math
def iv(f, *q):
    """q: (value, half-width) pairs; interval of f over all corners"""
    v=[f(*c) for c in itertools.product(*[(a-h,a,a+h) for a,h in q])]
    return min(v),max(v)
def meet(name, i, p, h):
    ok = i[0]<=p+h and i[1]>=p-h
    print("  %-46s recomputed [%.6g, %.6g]  printed %g +- %g  -> %s"%(name,i[0],i[1],p,h,"meets" if ok else "OUTSIDE"))
    return ok

from scipy.special import k1
from scipy.stats import norm
aem=1/137.035999177; hc=197.3269804
print("inputs: 0.012 +- 0.006 fm^2 (p.66); alpha V-58; hbar c Table 1.1; V-49, V-50, V-51, V-52, V-53, V-54")
z1,z2=norm.ppf(.95),norm.ppf(.975); lim=lambda c,s,z:math.sqrt(c+z*s)
for n,z in(("95% one-sided",z1),("95% two-sided",z2)): meet("size, "+n,iv(lambda c,s:lim(c,s,z),(.012,.0005),(.006,.0005)),.15,.005)
U=lambda r:.6*aem*hc/(math.sqrt(5/3)*r)
meet("floor at 0.15 fm, 4.4 MeV",iv(U,(.15,.005)),4.4,.05); meet("floor at 0.17 fm, 3.94",iv(U,(.17,.0)),3.94,.005); meet("floor at <r2>=0.03, 3.86",iv(lambda q:U(math.sqrt(q)),(.03,0)),3.86,.005)
F=lambda a:(1e4*a/hc)*k1(1e4*a/hc); meet("form factor at 10 GeV, 7e-4",iv(F,(.17,.005)),7e-4,.5e-4); print("   at a=0.17 exactly %.2e; at 0.15 %.2e"%(F(.17),F(.15)))
q=1e4/hc; r=2.8e-4; print("  published limit V-49: r<2.8e-4 fm, so |F-1| < q^2 r^2/6 = %.1e at 10 GeV; the core of 0.17 fm has 1-F = %.4f -> excluded; the bound 0.15 fm of hydrogen lies %.0f times above V-49 and %.0f above V-48"%(q*q*r*r/6,1-F(.17),.15/2.8e-4,.15/1.1e-4))
d=lambda a,sa,b,sb:(a*a-b*b,math.hypot(2*a*sa,2*b*sb))
print("  difference of squared radii, electronic minus muonic (0.84087(39), V-50), and the size at 95% one-sided:")
for n,a,sa in(("V-51 1S-3S, 0.8482(38)",.8482,.0038),("V-52 Lamb, 0.833(10)",.833,.010),("V-53 1S-3S 2018, 0.877(13)",.877,.013),("V-53 2S-4P, 0.8335(95)",.8335,.0095)):
    c,s=d(a,sa,.84087,.00039); print("    %-28s %.4f +- %.4f  -> %s"%(n,c,s,"%.3f fm"%lim(c,s,z1) if c+z1*s>0 else "none"))
c,s=d(.8529,.0043,.84060,.00066); print("    V-54, all electronic 0.8529(43) against all muonic 0.84060(66): %.4f +- %.4f -> %.3f fm one-sided, floor %.2f MeV"%(c,s,lim(c,s,z1),U(lim(c,s,z1))))
print("FAILING INPUT, ball radius taken for its rms:"); meet("floor at 0.15",iv(lambda r:.6*aem*hc/r,(.15,.005)),4.4,.05)
