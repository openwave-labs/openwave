# M5.80, K-6
# reader B
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_b_k06_nucleon.py
"""K-6: the nucleon, place by place."""
import itertools, math
def iv(f, *q):
    """q: (value, half-width) pairs; interval of f over all corners"""
    v=[f(*c) for c in itertools.product(*[(a-h,a,a+h) for a,h in q])]
    return min(v),max(v)
def meet(name, i, p, h):
    ok = i[0]<=p+h and i[1]>=p-h
    print("  %-46s recomputed [%.6g, %.6g]  printed %g +- %g  -> %s"%(name,i[0],i[1],p,h,"meets" if ok else "OUTSIDE"))
    return ok

R=[# quantity, card, definition, lo, hi, page, standing
("g_A","V0/V1 (gate)","static bosonic card",.91,.92,"35","RECORD"),("g_A","V0 product card","static",.912,.912,"21, 95","RECORD"),("g_A","V1 odd C5","static",.922,.922,"66, 216","RECORD"),
("g_A","finite matching m=360/500","static, no rotational term",1.10,.94,"35, 112","RECORD"),("g_A","level, m=330-500","ordered",1.27,1.47,"119","RECORD"),
("g_A","the combination left","at rest, spins exact",1.37,1.51,"2, 3 (row 1), 5, 140, 257","PRESENT"),("g_A","the combination left","'now', third table column of p.3 (P2)",1.40,1.51,"3","PRESENT"),
("g_A","localized","before recoil",1.31,1.41,"140","PRESENT"),("g_A","at rest","before exact spins",1.36,1.45,"140","PRESENT"),
("sigma_N","V0","pin plus induced",22,22,"32, 35, 95","RECORD"),("sigma_N","V1","",31,46,"32, 35, 66, 216","RECORD"),("sigma_N","level (B4)","both fields, m=330-500",49,64,"3, 5, 119","PRESENT"),("sigma_N","level (B4) static field, no lag","",69,73,"119","RECORD"),
("mu_V","the combination left","whole mu_p-mu_n",3.9,4.8,"3, 5, 140","PRESENT"),("mu_S","the combination left","whole mu_p+mu_n",.58,.68,"3, 140","PRESENT"),("mu_S","product card","HALF of mu_p+mu_n",.4424,.4424,"237, 256","RECORD")]
for r in R: print("  %-8s | %-32s | %-34s | %s to %s | p. %s | %s"%r)
gA=1.2754; mp,mn=2.79284734463,-1.91304276; V,S=mp-mn,mp+mn
print("data: g_A 1.2754 (V-17); mu_p-mu_n=%.4f, mu_p+mu_n=%.4f, half %.4f (V-19, V-20)"%(V,S,S/2))
def rat(n,lo,hi,d,p,w=.005,h=.005):
    a=meet(n+" low /data",iv(lambda x:x/d,(lo,h)),p[0],w); b=meet(n+" high/data",iv(lambda x:x/d,(hi,h)),p[1],w); return a and b
rat("g_A 1.37-1.51 against Fig.2 1.08-1.19",1.37,1.51,gA,(1.08,1.19)); rat("mu_V 3.9-4.8 against Fig.2 0.83-1.03",3.9,4.8,V,(.83,1.03),h=.05); rat("mu_S 0.58-0.68 against Fig.2 0.66-0.77",.58,.68,S,(.66,.77))
print("  sigma_N: Fig.2 1.12-1.23; the table of p.5 prints 49-64 against 44-59 (middle 51.5):"); rat("sigma_N 49-64",49,64,51.5,(1.12,1.23),h=.5)
print("    Fig.2 as MeV with the middle 51.5: %.1f to %.1f; with V-28 59.1: %.1f to %.1f"%(1.12*51.5,1.23*51.5,1.12*59.1,1.23*59.1))
print("  p.3 row 1 1.37-1.51 against p.3 P2 'now 1.40-1.51': low ends 1.37 +- .005 and 1.40 +- .005 ->","meet" if 1.375>=1.395 else "DO NOT MEET")
print("  radii: p.119 at m=360: p 0.69, sum 0.58, n -0.11 (sum minus n = 0.69); V-21^2 %.4f, V-23 -0.1155; Fig.2 ratios p 0.90-1.17 = %.2f-%.2f fm^2"%(.84075**2,.9*.84075**2,1.17*.84075**2))
print("  gate's own numbers against data: g_A 0.92/1.2754 = %.2f (short), 1.10 -> %.2f, 0.94 -> %.2f; sigma_N 22 and 46 below V-28 59.1(3.5) by %.1f and %.1f sigma"%(.92/gA,1.10/gA,.94/gA,(59.1-22)/3.5,(59.1-46)/3.5))
print("FAILING INPUT, half and whole exchanged:"); rat("0.58-0.68 over the half",.58,.68,S/2,(.66,.77))
