# M5.80, K-4
# reader B
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_b_k04_dwaves.py
"""K-4: matching scale, e_S, one-loop D waves."""
import itertools, math
def iv(f, *q):
    """q: (value, half-width) pairs; interval of f over all corners"""
    v=[f(*c) for c in itertools.product(*[(a-h,a,a+h) for a,h in q])]
    return min(v),max(v)
def meet(name, i, p, h):
    ok = i[0]<=p+h and i[1]>=p-h
    print("  %-46s recomputed [%.6g, %.6g]  printed %g +- %g  -> %s"%(name,i[0],i[1],p,h,"meets" if ok else "OUTSIDE"))
    return ok

print("inputs: l1bar=-0.4(6), l2bar=4.3(1) (p.41, V-9); gamma (V-11); M_pi+-=139.57, F=92.2, m_pi=138.04 (p.9); formula V-12; M_Z=4.18 GeV (p.44); M_H=5000 (p.256)")
Mp=139.57; F=92.2; P=math.pi
mus=lambda a,b,g1=1/3,g2=2/3:Mp*math.exp((g1*a+g2*b)/(2*(g1+g2)))
eS=lambda a,b,g1=1/3,g2=2/3:.5/math.sqrt(g2*(b-math.log(mus(a,b,g1,g2)**2/Mp**2))/(32*P*P))
print("  scale %.1f MeV, e_S %.3f"%(mus(-.4,4.3),eS(-.4,4.3)))
r=[mus(-.4+i*.6,4.3+j*.1) for i in(-1,1) for j in(-1,1)]; print("  scale over the errors %.0f to %.0f (printed 480-630)"%(min(r),max(r)))
de=math.hypot((eS(.2,4.3)-eS(-1.,4.3))/2,(eS(-.4,4.4)-eS(-.4,4.2))/2); print("  error of e_S in quadrature %.2f (printed 0.6)"%de)
meet("scale 547",iv(mus,(-.4,.05),(4.3,.05)),547,.5); meet("e_S 8.7",iv(eS,(-.4,.05),(4.3,.05)),8.7,.05)
def D(a,b,m=Mp): c=1e3*(m/F)**4/(1440*P**3); return c*(a+4*b-53/8),c*(a+b-103/40)
def show(n,a,b,p,h,m=Mp,w=.0):
    for k in(0,1): meet(n+" 10^3 a2^%d"%(2*k),iv(lambda x,y:D(x,y,m)[k],(a,w),(b,w)),p[k],h[k])
show("data's constants",-.4,4.3,(1.20,.156),(.005,.0005),w=.05 if 0 else 0)
bar=lambda l,g,mu,m=Mp:32*P*P*l/g+math.log(mu**2/m**2)
mu=547.4
for MZ,p in((4180.,(1.26,.223)),(1e12,(1.21,.168))):
    l2=1/(4*eS(-.4,4.3)**2); l1=-l2+F*F/MZ**2+F*F/(3*5000**2)
    a,b=bar(l1,1/3,mu),bar(l2,2/3,mu); print("  card, M_Z=%g MeV: l1bar=%.3f l2bar=%.3f, distance from -0.4 in units of 0.6: %.2f"%(MZ,a,b,(a+.4)/.6)); show("card",a,b,p,(.005,.0005))
print("  V-0 card: l1=-0.01119+0.01086, l2=0.01119 (p.256); scale not printed beside 3.54 and 1.05")
for mu0,m in((547.4,138.04),(770.,138.04),(770.,139.57),(1000.,138.04)):
    a,b=bar(-.01119+.01086,1/3,mu0,m),bar(.01119,2/3,mu0,m); print("   mu=%.0f m_pi=%.2f: 10^3 a20=%.3f  10^3 a22=%.3f"%(mu0,m,*D(a,b,m)))
print("  counting: at one loop the two lengths are linear and invertible in (l1bar, l2bar) (determinant of ((1,4),(1,1)) = -3). e_S and the scale are fixed by l1bar and l2bar; M_Z by l1bar within 1 sigma (p.36).")
print("  with no amplitude shift the card's lengths equal the data's one-loop values identically: free quantities left = 0")
l2=1/(4*eS(-.4,4.3)**2); print("   difference without amplitude modes:",[round(x-y,12) for x,y in zip(D(bar(-l2,1/3,mus(-.4,4.3)),bar(l2,2/3,mus(-.4,4.3))),D(-.4,4.3))])
print("  against V-5, V-6 (1.75 +- 0.03, 0.170 +- 0.013): the data's own one-loop value misses a20 by %.1f of its errors"%((1.75-1.20)/.03))
print("FAILING INPUTS: gamma exchanged:"); meet("scale 547",iv(lambda a,b:mus(a,b,2/3,1/3),(-.4,.05),(4.3,.05)),547,.5); print("  sign of l1bar changed:"); meet("scale 547",iv(mus,(.4,.05),(4.3,.05)),547,.5)
