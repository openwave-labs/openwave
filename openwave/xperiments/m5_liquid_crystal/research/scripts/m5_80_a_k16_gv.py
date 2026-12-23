# M5.80, K-16
# reader A
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_a_k16_gv.py
"""K-16: electron couplings to the Z."""
S={"on-shell 0.22342(9)":(.22342,.00009),"effective 0.23154(6)":(.23154,.00006),"MS-bar 0.23122(6)":(.23122,.00006)}
print("inputs: V-62 (angles), V-63 g_V = T3 - 2 Q sin^2, V-63 -0.03817(47), V-64 -0.50111(35); printed -0.04, -1/2 (p. 35)")
f=lambda s:-.5+2*s
for n,(s,d) in S.items(): print(f"{n}: g_V = {f(s):.5f} +- {2*d:.5f}; meets 'about -0.04' (-0.045 to -0.035): {-.045<=f(s)<=-.035}")
print("on-shell from masses 2024 (V-55, V-56): sin^2 = %.5f"%(1-80.3692**2/91.1880**2))
print("current of eq. (10): g' Y (J_top + B/2) + kZ Z~ J_top. J_top is a degree current, a vector; it has no axial part: g_A = 0, against -1/2. The gate says so itself (p. 35)")
s=.23154; print("vector part from the hypercharge alone, -e tan(thW) Z J_top (p. 34), charge -1, in the convention g_V = T3 - 2Q s^2: %+.4f; kZ must supply %+.4f: one free number for one measured number"%(2*s,-.5))
print("FAILING INPUT sin^2 = 1/4: g_V =",f(.25),"flagged",not -.045<=f(.25)<=-.035)
