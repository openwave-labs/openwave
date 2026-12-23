# M5.80, K-1
# reader A
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_a_k01_ledger.py
"""K-1: coefficients against anchors over the ledgers; numbered statements that stand on an anchor."""
led={ # coefficient: {ledger: anchor}
"kappa":{"T6 p.34":"G_N","Fig10 p.33":"G_N"},
"v,lambda_H,g_w,g'":{"T6 p.34":"G_F m_H m_W m_Z","Fig10 p.33":"fixed at the electroweak level (no anchor named)","p.8":"G_F m_H m_W m_Z"},
"c (or m0)":{"T6 p.34":"m_pi","Fig10 p.33":"m_pi","p.8":"m_pi","p.36":"m_pi"},
"f_pi^2":{"T6 p.34":"f_pi","Fig10 p.33":"f_pi","p.8":"f_pi","p.36":"f_pi"},
"e_S":{"T6 p.34 (V1)":"l1+l2=0","T6 p.34 (V0)":"Delta-N","Fig10 p.33":"M_N Delta-N","p.36":"l1+l2=0","p.88":"stands itself as an anchor","p.8":"pi pi scattering"},
"c6, g_omega, b6":{"T6 p.34":"M_N","Fig10 p.33":"M_N Delta-N","p.36":"E_cl Delta-N; or mu_V, M_cl = 1150","p.8":"M_N"},
"A":{"p.36":"E_cl Delta-N; or mu_V, M_cl = 1150"},
"chi (quartic pin)":{"p.36":"card (L15), a02 as test","p.88":"a02 = -0.0440 as anchor","p.99":"'the fitted chi'","p.119":"'the fit to a02'","p.10":"'the fitted quartic'"},
"M_Z":{"p.36 (WITHDRAWN p.258)":"lbar1 within 1 sigma"},"M_Z/sqrt(beta)":{"p.36":"M_N Delta-N"},
"m (level)":{"p.36":"g_A (one ordering), open","p.8":"fitted to the data of p. 5"},
"core size a":{"T6 p.34":"m_e; static size < 0.15 fm (H vs muH)","Fig10 p.33":"m_e"},
"kappa_theta, delta(r)":{"T6 p.34":"m_e (to be shown)","p.36":"m_e (to be shown)"},
"kappa_Z":{"T6 p.34":"the electron's vector Z coupling","T6 note p.34":"not yet fixed","Fig10 p.33":"fixed in the lower block","p.8":"no data fix yet"},
"alpha_str":{"p.8":"Delta-N"},"m_omega":{"p.8":"m_omega"},"g, epsilon":{"T6 p.34":"bounded only"}}
def twice(L):
    out=[]
    for c,d in L.items():
        s={v for v in d.values() if 'no anchor' not in v and 'bounded' not in v}
        if len(s)>1: out.append((c,d))
    return out
for c,d in twice(led): print("MORE THAN ONE ENTRY:",c,d)
st={"G1b.2":"e_S = 8.7 at l1+l2=0 is the anchor of e_S (Table 6, p. 36, p. 88)",
"G1b.3":"the D waves are functions of lbar1, lbar2 alone; e_S is set on them (Table 6, p. 36), M_Z on lbar1 within 1 sigma (p. 36)",
"G1c.1":"a02 stands under 'anchors' on p. 88, chi is 'the fit to a02' on p. 119; p. 36 has it as a test: LEDGERS DISAGREE",
"G2a.1":"g_A fixes m in p. 36 (one ordering); not on the cards of the gate","G2a.4":"mu_V fixes A, b6 in p. 36 (alternative) and C5 (p. 74); Fig. 10 has mu as a test: LEDGERS DISAGREE",
"G2a.6":"g_A fixes m (p. 36), mu_V is then the test",
"G2b.1":"mu_V/sqrt2 with mu_V the anchor of C5 (p. 74) and of p. 36's alternative row",
"G5a.2":"m_e is the anchor of the core and of the clock (Table 6)","G5b.1":"the static size against H and muH stands in the anchor column of the core (Table 6)","G5b.2":"follows from that size by the uniform ball (p. 19)",
"G9.2":"kZ is fixed by the electron's vector coupling (Table 6)","G2a.2":"none (Fig. 10: test)","G4b.*":"none"}
for k,v in st.items(): print("STATEMENT",k,":",v)
print("one measured number, two coefficients: m_e for the core size and its potential and for the clock (Table 6)")
print("coefficients of eq. (10), p. 33: kappa, lambda_H, v, c, K's stiffnesses, e_S, c6, V6, g', kZ; of eq. (11), p. 35, not in eq. (10): chi, M_Z, beta, A, M_H, m, N, Z_k")
toy={"x":{"L1":"q1"},"y":{"L1":"q2"},"z":{"L1":"q3","L2":"q1"}}; print("FAILING INPUT planted second anchor for z: flagged",[c for c,_ in twice(toy)]==["z"])
