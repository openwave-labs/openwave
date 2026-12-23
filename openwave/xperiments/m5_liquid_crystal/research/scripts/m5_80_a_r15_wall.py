# M5.80, F-15
# reader A
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_a_r15_wall.py
"""F-15"""
from scipy.constants import c,hbar,e
print("inputs: (0.93 MeV)^3, 2F^2 m = (133 MeV)^3 (p. 134); 3.85e-9 and 4.22e-9 kg/m^2, 0.93 and 0.96 MeV (V-70, p. 5 of the source, seen as image); F = 92.2, m = 138.04 (p. 9); SI constants c, hbar, e from scipy")
MeV=1e6*e; k=lambda E:(E*MeV)**3/(hbar*c)**2/c**2   # E^3 -> energy/area -> mass/area
inv=lambda s:(s*c**4*(hbar)**2)**(1/3)/MeV
for E,s in((.93,3.85e-9),(.96,4.22e-9)): print(f"({E} MeV)^3 = {k(E):.3e} kg/m^2 against {s:.2e}: factor {k(E)/s:.0f}; cube root of {s:.2e}: {inv(s):.4f} MeV")
print("ratios inside the source: 3.85/4.22 = %.3f, (0.93/0.96)^3 = %.3f: the two scales go as the cube root of the two densities, so one constant factor separates them"%(3.85/4.22,(.93/.96)**3))
W=2*92.2**2*138.04; w=k(W**(1/3)); print("wall of the even pin: (%.1f MeV)^3 = %.1f kg/m^2; above the density limit by %.1e, above the cube of 0.93 MeV by %.1e"%(W**(1/3),w,w/3.85e-9,w/k(.93)))
print("FAILING INPUT: the cube of 0.0438 MeV must equal the density:",abs(k(inv(3.85e-9))/3.85e-9-1)<1e-9,"; 0.93 must not:",abs(k(.93)/3.85e-9-1)>.1)
