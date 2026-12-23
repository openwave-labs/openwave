# M5.80, K-8
# reader B
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_b_k08_kstar.py
"""K-8: zero of A - m^2/(k^2+m^2)."""
import itertools, math
def iv(f, *q):
    """q: (value, half-width) pairs; interval of f over all corners"""
    v=[f(*c) for c in itertools.product(*[(a-h,a,a+h) for a,h in q])]
    return min(v),max(v)
def meet(name, i, p, h):
    ok = i[0]<=p+h and i[1]>=p-h
    print("  %-46s recomputed [%.6g, %.6g]  printed %g +- %g  -> %s"%(name,i[0],i[1],p,h,"meets" if ok else "OUTSIDE"))
    return ok

hc=(197.3269804,0); m=(138.04,.005); print("inputs: m_pi=138.04 (p.9); A and k* pp.30, 95; hbar c from Table 1.1 (sheet_check.md); M_N=938.9 (p.9), sigma_N=22.20 (p.95)")
k=lambda A,m,h:m/h*math.sqrt(1/A-1)
meet("p.30 A=0.205, k*=1.38",iv(k,(.205,.0005),m,hc),1.38,.005); meet("p.95 A=0.2028, k*=1.387",iv(k,(.2028,.00005),m,hc),1.387,.0005)
g=lambda A,s,M:A/2+s/M
r=iv(g,(.205,.0005),(22.2,.05),(938.9,.05)); print("  g'/g implied by A = 0.205: %.5f to %.5f; it is printed nowhere"%r)
r=iv(g,(.2028,.00005),(28.4,.05),(938.9,.05)); print("  same for the pair of p.95 if it belongs to the card with sigma_N=28.4: %.5f to %.5f; if to 22.20: %.5f"%(r[0],r[1],g(.2028,22.2,938.9)))
meet("sigma_N that removes the zero, 118 MeV",iv(lambda A,s,M:M*g(A,s,M),(.205,.0005),(22.2,.05),(938.9,.05)),118,.5)
for s,p,kp in((44,.16,1.6),(59,.13,1.9)):
    f=lambda A:2*(g(A,22.2,938.9)-s/938.9); meet("A at sigma_N=%d"%s,iv(f,(.205,.0005)),p,.005); meet("k* there",iv(lambda A:k(f(A),138.04,hc[0]),(.205,.0005)),kp,.05)
print("  a doubled sigma_N (44.4) leaves A = %.4f > 0: the zero stays"%(2*(g(.205,22.2,938.9)-44.4/938.9)))
print("FAILING INPUT, m_pi=100:"); meet("p.30",iv(k,(.205,.0005),(100,.005),hc),1.38,.005)
