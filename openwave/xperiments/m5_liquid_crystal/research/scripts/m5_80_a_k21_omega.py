# M5.80, K-21
# reader A
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_a_k21_omega.py
"""K-21: static limit of the propagating omega."""
from math import *
import numpy as np
hc=197.3269804
print("inputs: g = 12.36, K = 958 (p. 31, superseded card); g = 15.87 (p. 35), K = 1578.9 (p. 31); m_omega = 782.66 MeV (p. 228), 782.65 (p. 256)")
print("derivation: L = -w_mn^2/4 - m^2 w^2/2 + g w_mu B^mu; static: (-lap+m^2) w0 = g B0, E = (g^2/2) int B (m^2-lap)^-1 B; low momentum: E = (g^2/2m^2) int B^2, in MeV fm^3: K = g^2 (hbar c)^3/(2 m^2) for eps = K n^2")
K=lambda g,m=782.66:g*g*hc**3/2/m/m
for g,p,h in((12.36,958,.5),(15.87,1578.9,.05),(15.867,1578.9,.05)):
    a,b=K(g-(.005 if g!=15.867 else .0005)),K(g+(.005 if g!=15.867 else .0005)); print(f"g={g}: K in [{a:.1f},{b:.1f}], printed {p}: {'MEETS' if b>=p-h and a<=p+h else 'NO'}")
print("g from K = 1578.88 (p. 228): %.4f"%sqrt(1578.88*2*782.66**2/hc**3))
# finite range for one nucleon: Gaussian B of rms r
m=782.66/hc; k=np.linspace(1e-4,40,40001)
for r2,n in((.42,"0.42 fm^2 (p. 118, winding density)"),(.66,"0.66 fm^2 (p. 118, the level's own)")):
    B2=np.exp(-k*k*r2/3); full=np.trapezoid(k*k*B2/(k*k+m*m),k); loc=np.trapezoid(k*k*B2/m/m,k); print(f"one Gaussian baryon of mean square radius {n}: propagating over local energy = {full/loc:.3f}")
print("FAILING INPUT m_omega halved: K = %.0f, flagged %s"%(K(12.36,391.33),abs(K(12.36,391.33)-958)>5))
