# M5.80, K-1
# reader B
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_b_k01_ledger.py
"""K-1: coefficients against anchors over the ledgers; statements that are their own input."""
L={ # ledger: {coefficient: anchors}
"Table 6 p.34":{"kappa":"G_N","v,lH,gw,g'w":"G_F m_H m_W m_Z","c":"m_pi","f_pi":"f_pi","e_S (V1)":"l1+l2=0","e_S (V0)":"Delta-N","c6/g_omega":"M_N","a, core":"m_e; static size (H vs muH)","g'":"G_F m_W m_Z","kappa_Z":"electron vector Z coupling"},
"Fig.10 p.33":{"kappa":"G_N","v,lH,gw,g'w":"(electroweak)","f_pi":"f_pi","c":"m_pi","e_S":"M_N Delta-N","c6/g_omega":"M_N Delta-N","a, core":"m_e","kappa_Z":"(lower block)"},
"table p.36":{"f_pi":"f_pi","c":"m_pi","chi":"card (L15)","e_S":"l1+l2=0","M_Z [WITHDRAWN bound]":"l1bar within 1 sigma","beta":"M_N Delta-N","A,b6":"E_cl Delta-N","A,b6 (alternative)":"mu_V M_cl"},
"table p.88":{"e_S":"l1+l2=0","chi":"a02 (named an anchor)"},
"p.119":{"chi":"fit to a02","g_omega (level)":"M_N"},
"p.8":{"e_S":"pi-pi scattering","g_omega (level)":"M_N","alpha_str":"Delta-N","m":"data of p.5"},
"p.74 card C5":{"C5 inertia":"mu_V","C5 mass":"M_N"}}
def clashes(L):
    d={}
    for led,c in L.items():
        for k,a in c.items(): d.setdefault(k.split(" (")[0].split(" [")[0],{})[led+" / "+k]=a
    return {k:v for k,v in d.items() if len(set(v.values()))>1}
for led,c in L.items(): print(led); [print("   ",k,"<-",a) for k,a in c.items()]
print("\nCoefficients whose ledgers do not name the same anchor:")
for k,v in clashes(L).items(): print(" ",k); [print("     ",a,":",b) for a,b in v.items()]
S={ # statement: (quantity tested, anchors that fix it by a printed relation, same measured quantity?)
"G1b.2":("e_S at l1+l2=0","l1bar,l2bar",True),
"G1b.3":("one-loop D waves of the card against those of the data's constants","l1bar,l2bar",True),
"G1c.1":("a02","a02 (pp. 88, 119); card L15 (p. 36)",True),
"G5b.1":("static spread <~ 0.15 fm, hydrogen against muonic hydrogen","static size <~ 0.15 fm (H vs. muH), Table 6, row charge core",True),
"G2b.1":("mu_V/sqrt2 on C5","mu_V (pp. 74, 216)",True)}
def own(S): return [k for k,v in S.items() if v[2]]
print("\nStatements that are their own input:",own(S)); [print("  ",k,":",v[0],"<-",v[1]) for k,v in S.items()]
toy={"T":{"x":"A"},"U":{"x":"B"}}; print("\nFAILING INPUT, toy ledger with one planted fit: flagged" if clashes(toy) else "NOT FLAGGED")
