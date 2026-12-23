# M5.80, K-17
# reader B
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_b_k17_alpha.py
"""K-17: alpha from G_F, m_W, m_Z."""
import itertools, math
def iv(f, *q):
    """q: (value, half-width) pairs; interval of f over all corners"""
    v=[f(*c) for c in itertools.product(*[(a-h,a,a+h) for a,h in q])]
    return min(v),max(v)
def meet(name, i, p, h):
    ok = i[0]<=p+h and i[1]>=p-h
    print("  %-46s recomputed [%.6g, %.6g]  printed %g +- %g  -> %s"%(name,i[0],i[1],p,h,"meets" if ok else "OUTSIDE"))
    return ok

GF=(1.1663788e-5,6e-12); W=(80.3692,.0133); Z=(91.1880,.0020); a0=1/137.035999084
print("inputs, 2024 edition: V-57, V-55, V-56, V-58; running V-60")
t=lambda G,w,z:math.sqrt(2)*G*w*w*(1-w*w/z/z)/math.pi
lo,hi=iv(t,GF,W,Z); a=t(GF[0],W[0],Z[0]); print("  tree 1/alpha = %.3f, over the errors %.3f to %.3f; Delta r = %.4f"%(1/a,1/hi,1/lo,a/a0-1))
da=(314.979+276.09-.7201)*1e-4; ed=1.12e-4; print("  running Delta alpha = %.5f +- %.5f; alpha(M_Z)^-1 = %.3f (V-59 128.946)"%(da,ed,(1-da)/a0))
r=lambda A,d:(1/A)/(1-d); i=iv(r,((lo+hi)/2,(hi-lo)/2),(da,ed)); print("  1/alpha(0) from the tree value and the running: %.2f, interval [%.2f, %.2f]"%(r(a,da),*i))
print("  V-58 137.036 ->","inside" if i[0]<=1/a0<=i[1] else "OUTSIDE; off by %.2f percent, %.0f times the half-width"%(100*(r(a,da)*a0-1),abs(r(a,da)-1/a0)/((i[1]-i[0])/2)))
print("  what is missing: Delta r = %.4f is not Delta alpha = %.4f; the rest, %.4f, is the custodial (top) term and the remainder (V-61: about -3 percent and about +1 percent), so alpha(0) needs m_t and m_H as inputs as well"%(a/a0-1,da,a/a0-1-da))
w=math.sqrt(.5+math.sqrt(.25-math.pi*a0/(1-da)/math.sqrt(2)/GF[0]/Z[0]**2))*Z[0]; print("  same gap seen in m_W: alpha with the running alone gives m_W = %.2f GeV against 80.369"%w)
g=math.pi*a0/math.sqrt(2)/W[0]**2/(1-W[0]**2/Z[0]**2); print("  p.234 of the release: tree G_F = %.4g (printed 1.124e-5) and 'the 7 percent is the known loop correction': the full correction is known there"%g)
print("FAILING INPUT, running left out: 1/alpha = %.2f against 137.036 ->"%(1/a),"flagged" if not 1/hi<=1/a0<=1/lo else "NOT FLAGGED")
