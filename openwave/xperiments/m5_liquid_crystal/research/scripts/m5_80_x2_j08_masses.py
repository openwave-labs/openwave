# M5.80, J-8
# refutation attempt 2
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_x2_j08_masses.py
"""J-8: masses printed for the three classes named in G7, against m_pi. Inputs read on the page images."""
MPI = 138.04  # p. 9, conventions
rows = [  # class, object, low MeV, page, on the action in use?
 ("extra scalar", "scalar at 2m, 768(50)", 768-50, "8", True),
 ("extra scalar", "scalar at 2m, 660 to 900 on the cards", 660, "125", True),
 ("extra scalar", "light isosinglet at 2m, 758(56)", 758-56, "4", True),
 ("extra scalar", "softest radial mode, 801 to 804", 801, "144", True),
 ("extra scalar", "amplitude M_Z of the card, 889", 889, "41", True),
 ("extra scalar", "lower trace, near 5 GeV, at least 2.2 GeV", 2200, "55", True),
 ("doublet", "core doublet of the split modes, 4913", 4913, "250", True),
 ("doublet", "the two minor-split fields (minor doublet of pp. 11, 16), M_H = 5 GeV", 5000, "250, 62", True),
 ("doublet", "lower tensor modes on V1, about 5 GeV", 5000, "3, 80", True),
 ("charged vector", "isovector pole of the card's own pi-pi constants, 824.5 - 105.4i (a resonance, not a field)", 824.5, "65, 73", True),
 ("charged vector", "body W of the two-photon branch, upper bound 70.025", 70.025, "19", False),
 ("charged vector", "body W of the two-photon branch, upper bound 163.3", 163.3, "19", False),
]
print("m_pi =", MPI, "MeV (p. 9)")
def scan(rs):
    return [r for r in rs if r[2] < MPI and r[4]]
for r in rows: print(f"  {r[0]:15s} {r[1]:70s} p. {r[3]:8s} in use: {r[4]}  below m_pi: {r[2] < MPI}")
for c in ("extra scalar", "doublet", "charged vector"):
    n = sum(1 for r in rows if r[0] == c and r[4]); print(f"class {c}: {n} printed mass(es) on the action in use")
print("states below m_pi on the action in use:", scan(rows))
bad = scan(rows + [("planted", "planted state", 100.0, "none", True)])
print("failing input, planted state at 100 MeV:", "FLAGGED" if bad else "NOT FLAGGED")
