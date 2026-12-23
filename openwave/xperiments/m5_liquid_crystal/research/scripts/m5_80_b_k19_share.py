# M5.80, K-19
# reader B
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_b_k19_share.py
"""K-19: even share allowed by a02."""
import itertools, math
def iv(f, *q):
    """q: (value, half-width) pairs; interval of f over all corners"""
    v=[f(*c) for c in itertools.product(*[(a-h,a,a+h) for a,h in q])]
    return min(v),max(v)
def meet(name, i, p, h):
    ok = i[0]<=p+h and i[1]>=p-h
    print("  %-46s recomputed [%.6g, %.6g]  printed %g +- %g  -> %s"%(name,i[0],i[1],p,h,"meets" if ok else "OUTSIDE"))
    return ok

from scipy.stats import norm
import sympy as sp
k=138.04**2/(4*math.pi*92.2**2); a,e=.0444,.0010; print("inputs: a02=-chi m^2/(4 pi F^2) (K-5), m_pi=138.04, F=92.2 (p.9); -0.0444(10) V-2 (no confidence printed there; the release's file reads it as one sigma)")
Z={68:norm.ppf(.84),95:norm.ppf(.975),99.7:norm.ppf(.9985)}
def smax(c,z): return 1-(a-z*e)/(c*k)
print("  chi      place            a02       s(68)   s(95)   s(99.7)  share at the central value   z for 6 percent (confidence)")
for c,p in((.2466,"p.36"),(.247,"pp.73, 119"),(.25,"pp.10, 119"),(.262,"p.73"),(.266,"p.119")):
    z=(a-.94*c*k)/e; s=[100*smax(c,x) for x in Z.values()]
    print("  %.4f   %-14s %.5f   %5.1f   %5.1f   %5.1f      %5.1f                      %.2f  (%s)"%(c,p,-c*k,*s,100*smax(c,0),z,"%.1f%%"%(100*(2*norm.cdf(abs(z))-1)) if z>0 else "central value already below"))
    print("       6 percent (5.5 to 6.5) obtained at:",[n for n,x in zip(Z,s) if 5.5<=x<=6.5] or "none of the three")
for n,z in Z.items(): print("  chi at which the share is 6 percent at %s%%: %.4f"%(n,(a-z*e)/(.94*k)))
x=sp.symbols('x'); print("  sign-invariant pin of p.66, x+chi x^2+x^3/8+5x^4/64: series of 2(1-sqrt(1-x)) =",sp.series(2*(1-sp.sqrt(1-x)),x,0,5),"-> chi = 1/4")
print("  a02 also carries loops: V-2's source, eq. (12.1), prints -0.0402, -0.0446, -0.0444 order by order; its first step moves a02 by %.0f percent, more than the 6 percent read from a tree formula"%(100*(.0446/.0402-1)))
print("  other place from which 6 follows by arithmetic: p.119, 'more than 94 percent' of the Ke4 data: 100-94 = 6; pages 3, 5, 134 name a02 and not Ke4")
print("FAILING INPUT, share 0.2 at 99.7%:",["%.3f: rejected"%c if smax(c,Z[99.7])<.2 else "%.3f: ALLOWED"%c for c in(.2466,.247,.25,.262,.266)])
