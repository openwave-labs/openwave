# M5.80, K-7
# reader B
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_b_k07_ndelta.py
"""K-7: N-Delta moment."""
import itertools, math
def iv(f, *q):
    """q: (value, half-width) pairs; interval of f over all corners"""
    v=[f(*c) for c in itertools.product(*[(a-h,a,a+h) for a,h in q])]
    return min(v),max(v)
def meet(name, i, p, h):
    ok = i[0]<=p+h and i[1]>=p-h
    print("  %-46s recomputed [%.6g, %.6g]  printed %g +- %g  -> %s"%(name,i[0],i[1],p,h,"meets" if ok else "OUTSIDE"))
    return ok

print("inputs: mu_V = 4.706 on C5 (pp. 214, 216: 'V1 ... odd 0.9224, 10.976 ... mu_V = 4.706 held'); relation mu_V/sqrt2 (pp. 74, 205)")
meet("3.33 (p.74)",iv(lambda m:m/2**.5,(4.706,.0005)),3.33,.005); meet("3.328 (p.205)",iv(lambda m:m/2**.5,(4.706,.0005)),3.328,.0005)
d=2.79284734463+1.91304276; print("  measured mu_p-mu_n (V-19, V-20) = %.4f; over sqrt2 = %.4f: the printed 3.328 is the measured moment over sqrt2"%(d,d/2**.5))
print("  origin of the input: C5 is 'anchored to M_N and mu_V' (p.74)")
print("FAILING INPUT, factor 1:"); meet("3.33",iv(lambda m:m,(4.706,.0005)),3.33,.005)
