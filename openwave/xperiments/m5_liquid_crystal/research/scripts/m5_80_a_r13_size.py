# M5.80, F-13
# reader A
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_a_r13_size.py
"""F-13"""
import numpy as np
from math import sqrt,hypot
print("inputs: 0.012(6), 0.15 fm, 95 percent, floor 4.4 (pp. 66, 9); V-50, 51, 52, 53, 54; V-49; alpha V-58")
mu=(.84087,.00039); cases={"V-51 (1S-3S, 2020)":((.8482,.0038),mu),"V-54, no muonic against no electronic":((.8529,.0043),(.84060,.00066)),"V-53 (1S-3S, 2018)":((.877,.013),mu),"V-52 (Lamb shift, 2019)":((.833,.010),mu),"V-53 (2S-4P, 2017)":((.8335,.0095),mu)}
rng=np.random.default_rng(1); U=lambda r:.6*197.3269804/137.035999177/(r*sqrt(5/3))
for n,(a,b) in cases.items():
    x=rng.normal(*a,2_000_000)**2-rng.normal(*b,2_000_000)**2; c,s=x.mean(),x.std(); o,t=np.quantile(x,.95),np.quantile(x,.975); f=lambda y:sqrt(y) if y>0 else float('nan')
    print(f"{n}: difference {c:+.4f}({s:.4f}) fm^2; r < {f(o):.3f} (95% one-sided), {f(t):.3f} (two-sided); floor {U(f(o)):.2f} MeV")
print("spread one-sided 0.12 to 0.32 fm: 'give 0.15 alike' is false; the entry V-54 holds electronic hydrogen and deuterium data together")
print("V-49: 2.8e-4 fm is %.0f times below 0.15 fm"%(.15/2.8e-4))
x=rng.normal(.8482,.0038,10**6)**2-rng.normal(.8482,.0004,10**6)**2; print("FAILING INPUT equal radii: central difference %.4f (must be 0) and bound %.3f, not the printed one: flagged %s"%(x.mean(),sqrt(np.quantile(x,.95)),abs(sqrt(np.quantile(x,.95))-.15)>.02))
