# M5.80, K-8
# the comparison
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_c_d_kstar.py
"""K-8: the printed upper end k* = 1.9 at sigma_N = 59 MeV (p. 30), on the inputs of each reader and with every quoted input moved across its last digit.
Inputs: A = 0.205 at sigma_N = 22.20 (pp. 30, 95), or 118 MeV = M_N g'/g (p. 30); M_N = 938.9, m_pi = 138.04 MeV (p. 9); hbar c = 197.3269804 MeV fm (as both readers)."""
import itertools
from math import sqrt
print(__doc__); hc=197.3269804
k=lambda A,m:m/hc*sqrt(1/A-1)
fB=lambda A0,s0,s,M,m:k(A0+2*(s0-s)/M,m); fA=lambda T,s,M,m:k(2*(T-s)/M,m)
def iv(f,*q): v=[f(*c) for c in itertools.product(*[(x-h,x,x+h) for x,h in q])]; return min(v),max(v)
def show(n,r): print("  %-58s [%.3f, %.3f] printed 1.9 +- 0.05: %s"%(n,*r,"meets" if r[1]>=1.85 and r[0]<=1.95 else "OUTSIDE"))
show("B: A0 moved, sigma_N held at 59",iv(fB,(.205,.0005),(22.2,0),(59,0),(938.9,0),(138.04,0)))
show("B's inputs, sigma_N = 59 moved as well",iv(fB,(.205,.0005),(22.2,.005),(59,.5),(938.9,.05),(138.04,.005)))
show("A: 118 MeV held, sigma_N held",iv(fA,(118,0),(59,0),(938.9,0),(138.04,0)))
show("A's inputs, all moved",iv(fA,(118,.5),(59,.5),(938.9,.05),(138.04,.005)))
show("FAILING INPUT, sigma_N = 44",iv(fA,(118,.5),(44,.5),(938.9,.05),(138.04,.005)))
