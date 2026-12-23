# M5.80, K-14
# reader A
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_a_k14_states.py
"""K-14: extra states named in the passages of section 2 and on pp. 1 to 5, against m_pi = 138.04 MeV (p. 9)."""
S=[("scalar at 2m, the pair's attraction (p. 3, 5, 8)",768,"extra scalar"),("omega (p. 8)",783,"vector, neutral"),("light isosinglet at 2m = 758(56) (p. 4)",758,"extra scalar"),("lower tensor modes on V1 (p. 3)",5000,"extra scalar"),("minor block M_H (pp. 62, 256)",5000,"extra scalar"),("amplitude M_Z of the old card (p. 41)",889,"extra scalar"),("neutral V1 clock >= 200 (p. 3)",200,"clock"),
("body W, canonical monopole <= m_e/alpha (p. 19, a branch the page does not keep)",70.025,"charged vector"),("body W, L14 normalisation <= (p. 19)",163.3,"charged vector"),("light minor exterior m_out (p. 223, a branch p. 62 closes)",2.044,"charged vector or scalar"),
("X17, 'a field mode of the flux tube' (p. 4, H)",17,"scalar of nuclei, conditional"),("two cores twisting, standing mode (p. 142, nuclear, not a vacuum state)",114,"nuclear mode"),("doublet levels, any",None,"doublet level"),("charged vectors of the final action (eq. (10): W only)",None,"charged vector")]
def flag(L): return [s for s in L if s[1] is not None and s[1]<138.04]
for s in S: print(s, "BELOW" if s[1] is not None and s[1]<138.04 else ("NO MASS PRINTED" if s[1] is None else "above"))
print("classes of the gate: charged vectors, extra scalars, doublet levels; class without a printed mass for the action in use:",[s[0] for s in S if s[1] is None])
print("p. 146: the dust of a held twist has a scale M >~ 10 eV (0.2 keV), 'There is no particle'")
print("FAILING INPUT planted 100 MeV:",("planted",100,"x") in flag(S+[("planted",100,"x")]))
