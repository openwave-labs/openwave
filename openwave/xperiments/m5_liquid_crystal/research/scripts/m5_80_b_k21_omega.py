# M5.80, K-21
# reader B
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_b_k21_omega.py
"""K-21: static omega and the local constant."""
import itertools, math
def iv(f, *q):
    """q: (value, half-width) pairs; interval of f over all corners"""
    v=[f(*c) for c in itertools.product(*[(a-h,a,a+h) for a,h in q])]
    return min(v),max(v)
def meet(name, i, p, h):
    ok = i[0]<=p+h and i[1]>=p-h
    print("  %-46s recomputed [%.6g, %.6g]  printed %g +- %g  -> %s"%(name,i[0],i[1],p,h,"meets" if ok else "OUTSIDE"))
    return ok

import numpy as np
hc=(197.3269804,0); mw=(782.65,.005); print("inputs: g_omega=12.36, 15.87 (pp.31, 35); m_omega=782.65 (pp.243, 256); E6=232.7, 330.7 (p.31)")
K=lambda g,m,h:g*g*h**3/2/m/m
meet("K at 12.36 (superseded card), 958",iv(K,(12.36,.005),mw,hc),958,.5); meet("K at 15.87 (P90), 1578.9",iv(K,(15.87,.005),mw,hc),1578.9,.05)
meet("n_s = E6/K, 0.243",iv(lambda E,k:E/k,(232.7,.05),(958,.5)),.243,.0005); meet("n_s = E6/K, 0.209",iv(lambda E,k:E/k,(330.7,.05),(1578.9,.05)),.209,.0005)
meet("g^2/4pi, 20.0",iv(lambda g:g*g/4/math.pi,(15.87,.005)),20.0,.05)
# static limit on a Gaussian baryon density: E = (g^2/2) int d3k/(2pi)^3 B(k)^2/(k^2+m^2)
from scipy.integrate import quad
m=782.65/197.3269804
def ratio(R): s=R/math.sqrt(3); f=lambda k,l:k*k*math.exp(-k*k*s*s)/(1 if l else 1+k*k/m/m); return quad(f,0,np.inf,args=(0,))[0]/quad(f,0,np.inf,args=(1,))[0]
print("  static energy with the propagator over the local form, Gaussian B of rms R: "+", ".join("R=%.1f fm: %.3f"%(R,ratio(R)) for R in(.4,.6,.8,2.,5.))+"; uniform matter: 1")
print("  so K is the right constant for uniform matter; for one nucleon the local form is too large, as p.35 says it is a low-momentum limit")
print("FAILING INPUT, m_omega halved:"); meet("K at 15.87",iv(K,(15.87,.005),(782.65/2,.005),hc),1578.9,.05)
