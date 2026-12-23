# M5.80, K-11
# reader A
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_a_k11_size.py
"""K-11: size from r_e^2 - r_mu^2 = 0.012(6) fm^2 (p. 66), least energy, form factor (p. 19), against V-48, V-49, V-50, V-52, V-51."""
from math import *
from scipy.special import k1
from scipy.integrate import quad
ahc=197.3269804/137.035999177; hc=.1973269804
print("inputs: 0.012 +- 0.006 (p. 66); alpha V-58; bounds 0.15 (pp. 9, 19, 35), 0.17 (p. 19); floors 4.4, 3.94, 3.86 MeV (pp. 9, 19); 7e-4 at 10 GeV (p. 19)")
for n,z in(("68% two-sided",1),("90% one-sided",1.2816),("95% one-sided",1.6449),("95% two-sided",1.95996),("99.7% two-sided",2.9677)): print(f"{n}: r^2 < {.012+z*.006:.4f} fm^2, r < {sqrt(.012+z*.006):.4f} fm")
U=lambda r:.6*ahc/(r*sqrt(5/3))
print("least energy, derivation: minimise (1/2) int rho phi at fixed int rho = 1, int r^2 rho = <r^2>, rho >= 0. Stationarity on the support: phi = a - b r^2, so rho = -lap phi/4pi = const: a uniform ball, <r^2> = 3R^2/5; the functional is convex (Coulomb kernel positive), so this is the minimum. U = (3/5) alpha hbar c / R.")
for r,p in((.15,4.4),(.17,3.94),(sqrt(.03),3.86)): print(f"rms {r:.4f}: U_min = {U(r):.3f} MeV, printed {p}")
print("interval at 0.15 +- 0.005: %.2f to %.2f"%(U(.155),U(.145)))
F=lambda a,q=10:(q*a/hc)*k1(q*a/hc)
# density of the core: Q(r)=g^3, g=r/sqrt(r^2+a^2) -> rho ~ 3a^2/(r^2+a^2)^{5/2}/4pi, a Plummer density
num=quad(lambda r:3*r*r/(r*r+1)**2.5*(sin(2*r)/(2*r) if r else 1),0,200,limit=800)[0]; print("check of qa K1(qa) at qa=2 by direct transform of dQ/dr: %.6f against %.6f"%(num,2*k1(2)))
print("F(10 GeV) at a=0.17: %.3e (0.165: %.2e, 0.175: %.2e), printed 7e-4; at a=0.15: %.3e"%(F(.17),F(.165),F(.175),F(.15)))
for r,n in((2.8e-4,"V-49"),(1.1e-4,"V-48")): print(f"published radius {n} {r} fm: |F-1| at 10 GeV <= {(10/hc*r)**2/6:.1e}; F of the core differs from 1 by {1-F(.17):.4f}")
print("other pairs of radii: V-50/V-51: %.4f(%.4f) fm^2; V-50/V-52: %.4f(%.4f) fm^2"%(.8482**2-.84087**2,hypot(2*.8482*.0038,2*.84087*.00039),.833**2-.84087**2,hypot(2*.833*.010,2*.84087*.00039)))
print("FAILING INPUT ball radius taken for rms: U = %.3f, flagged %s"%(.6*ahc/.15,not 4.32<=.6*ahc/.15<=4.63))
