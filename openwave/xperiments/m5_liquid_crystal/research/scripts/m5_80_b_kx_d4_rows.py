# M5.80, K-6, K-20 (evidence rows E5, E7, E8, E12)
# reader B
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_b_kx_d4_rows.py
"""Extra to K-6, K-20: arithmetic of the evidence rows E5, E7, E8, E12."""
print("E7 (pp.76, 77; V-15 50.5 +- 5.4): 44.3 is %.1f errors away, 88.6 is %.1f; at 2 sigma both of V-15's neighbors aside, only 88.6 is out"%((50.5-44.3)/5.4,(88.6-50.5)/5.4))
M,F=938.92,92.2
for n,g,G,p in(("even",.912,11.30,17.79),("odd",.910,11.20,17.27)):
    v=[100*(1-a*M/F/b) for a in(g-.0005,g+.0005) for b in(G-.005,G+.005)]; print("E8 card, %s (p.256): 1-gA M/(F g) = %.2f to %.2f percent, printed %.2f -> %s"%(n,min(v),max(v),p,"meets" if min(v)-.005<=p<=max(v)+.005 else "OUTSIDE"))
lo,hi=40*.75,63*1.25; print("E5 criterion of p.119: outside 40-63 by more than 25 percent, that is below %.0f or above %.1f, with and without the lag"%(lo,hi))
for n,r in(("B2",(35,37,23,25)),("B1",(43,48,32,36)),("B4",(69,73,49,55))):
    f=lambda a,b:b<lo or a>hi; print("   %s rigid %d-%d %s, lag %d-%d %s -> %s"%(n,r[0],r[1],f(r[0],r[1]),r[2],r[3],f(r[2],r[3]),"excluded" if f(r[0],r[1]) and f(r[2],r[3]) else "not excluded"))
import math
a=lambda t:2*(1-math.cos(t))-math.sin(t)**2; b=lambda t:0.0
print("E10, homogeneous charged field at mu=m (one weight), energy over F^2 m^2/2: odd 2(1-cos t)-sin^2 t = (1-cos t)^2 =",[round(a(t),4) for t in(.2,.6,1.)],">0; bare even sin^2-sin^2 = 0 (marginal: any attraction from the other terms then lowers it); B2 chi sin^4 >0")
print("FAILING INPUT, gA of the even card with g of the odd one: %.2f against 17.79 -> flagged"%(100*(1-.912*M/F/11.20)))
