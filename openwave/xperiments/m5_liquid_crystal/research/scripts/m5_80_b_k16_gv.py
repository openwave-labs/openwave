# M5.80, K-16
# reader B
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_b_k16_gv.py
"""K-16: electron couplings to the Z."""
import itertools, math
def iv(f, *q):
    """q: (value, half-width) pairs; interval of f over all corners"""
    v=[f(*c) for c in itertools.product(*[(a-h,a,a+h) for a,h in q])]
    return min(v),max(v)
def meet(name, i, p, h):
    ok = i[0]<=p+h and i[1]>=p-h
    print("  %-46s recomputed [%.6g, %.6g]  printed %g +- %g  -> %s"%(name,i[0],i[1],p,h,"meets" if ok else "OUTSIDE"))
    return ok

g=lambda s:-.5+2*s; print("inputs V-62: on-shell 0.22342(9), effective 0.23154(6), MS-bar 0.23122(6); g_V=T3-2Q sin^2 (V-63)")
for n,s,e in(("on-shell",.22342,9e-5),("effective, leptons",.23154,6e-5),("MS-bar at M_Z",.23122,6e-5)): meet("g_V^e, "+n,iv(g,(s,e)),-.04,.005)
print("  measured (V-63) -0.03817(47): meets -0.04; g_A^e measured (V-64) -0.50111(35): the gate's -1/2 is %.1f of its errors away"%(.00111/.00035))
print("  printed current g'Y.J_top + kappa_Z Z~.J_top: J_top is a degree density of e1, one conserved vector current; no term with gamma5 -> axial coupling 0 for any kappa_Z; the release says so ('vector-like', p.35)")
print("  Table 6 anchors kappa_Z on the electron's vector Z coupling: once closed, G9.2 would test its own anchor")
print("FAILING INPUT, sin^2=1/4:"); meet("g_V^e",iv(g,(.25,0)),-.04,.005)
