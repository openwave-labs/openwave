# M5.80, K-6
# reader A
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_a_k06_nucleon.py
"""K-6: g_A, moments, radii, sigma_N over the places that are not withdrawn."""
R=[("g_A","L14/product card (V0)","0.9124","pp. 95, 96"),("g_A","L16 even/odd (V0)","0.912, 0.910","pp. 10, 256"),("g_A","gate G2, V0 and V1","0.91-0.92","p. 35"),("g_A","C5 (V1)","0.9224","p. 214"),("g_A","finite matching m = 360, 500 (T72)","1.10, 0.94","pp. 35, 112"),("g_A","first level test (L19), m = 326-335","1.276-1.260","p. 45"),("g_A","quark level at rest","1.37-1.51","pp. 3, 5, 140"),
("mu_p-mu_n","product card (V0)","3.2045","p. 256"),("mu_p-mu_n","C5 (V1), anchored","4.706","pp. 74, 214"),("mu_p-mu_n","L19, m = 326-335","4.93-4.86","p. 45"),("mu_p-mu_n","quark level at rest","3.9-4.8","pp. 3, 5, 140"),
("mu_S half","product card","0.4424","p. 256"),("mu_p+mu_n whole","quark level at rest","0.58-0.68","pp. 3, 140"),
("sigma_N","L14 (V0)","22.20","p. 96"),("sigma_N","L10 (V0)","22.00","p. 95"),("sigma_N","L16 odd (V0)","25.9","p. 256"),("sigma_N","gate G2","22 to 46","p. 35"),("sigma_N","C5 (V1)","46.149","p. 205"),("sigma_N","V1 cards","31-46","p. 32"),("sigma_N","level, static field m = 330-500","54, 55, 54, 52, 49","p. 119"),("sigma_N","level, ordered field m = 360-450","64, 62, 58","p. 119"),("sigma_N","present state","49-64","pp. 3, 5")]
for r in R: print(" | ".join(r))
g=1.2754; print("Fig. 2 ratios times the measured value against the printed range:")
def cmp(n,a,b,m,lo,hi,h):
    ok=(a-.005)*m<=lo+h<=(a+.005)*m+2*h and (b-.005)*m-h<=hi<=(b+.005)*m+h; print(f"  {n}: {a}-{b} x {m} = {a*m:.2f}-{b*m:.2f}; printed {lo}-{hi}: {'AGREES' if ok else 'DIFFERS'}"); return ok
cmp("g_A",1.08,1.19,g,1.37,1.51,.005); cmp("mu_V",.83,1.03,4.706,3.9,4.8,.05); cmp("mu_p+mu_n",.66,.77,.880,.58,.68,.005)
cmp("sigma_N, data 44-59 taken at 51.5",1.12,1.23,51.5,49,64,.5); cmp("sigma_N, ordered field only",1.12,1.23,51.5,58,64,.5)
print("sigma_N 49-64 joins the static-field cards (49-55) and the ordered-field cards (58-64) of p. 119; p. 5, row nucleon (D7), drops the static field: 'static field (PCAC to 15 %; 5 % of the weight): an approximation'; p. 138: 'It is an approximation, not a choice'")
print("overlap with 44-59: static 49-55 inside; ordered 58-64 meets it on 58-59 only; m = 400 (the best card, p. 119): 62; p. 135: 62")
print("sigma_N outside values (V-28 to V-33): 59.1(3.5), 59.0(3.5), 55.9(2.5), 59.6(7.4), 41.9(4.9), 60.9(6.5), 42.2(2.4), 57(7)")
print("g_piNN: 0.96-1.20 x 13.07 = %.1f-%.1f; printed 12.6-15.7 (p. 8)"%(.96*13.07,1.2*13.07))
print("isoscalar: abstract 'isoscalar magnetic moment (23-34 % low)': 1-0.68/0.880 = {:.0f} %, 1-0.58/0.880 = {:.0f} %".format(100-68/.88,100-58/.88))
print("FAILING INPUT half and whole exchanged: 0.4424 read as mu_p+mu_n against 0.880: ratio %.2f, flagged %s; as half against 0.440: %.3f"%(.4424/.88,abs(.4424/.88-1)>.1,.4424/.44))
