# M5.80, K-22
# reader A
# run from the repository root: M5_80_PAGES_DIR=<folder> python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_a_k22_sweep.py
# reads pages of the paper (version 4.0), which is not in the repository: without it the stored output is the record; <folder> is made by python3 openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_run_all.py --pages <folder>
"""K-22: standing sweep. usage: k22_sweep.py txtdir . For every passage: the name of the number, card or calculation, searched
within 160 characters of a word of withdrawal."""
import sys,re,glob,os
d=os.environ["M5_80_PAGES_DIR"]; T={int(os.path.basename(f)[1:4]):re.sub(r'\s+',' ',open(f,encoding='utf-8').read()) for f in sorted(glob.glob(d+'/p*.txt'))}
W=r"withdr\w+|dropped|supersed\w+|correct(?:ed|ion)|counted (?:them |most of it )?twice|must be recomputed|no longer|not binding|excluded|wrong|stale"
P={"G1a card's l1, l2, eS = 4.73":r"4\.73|4\.727|0\.0112|0\.01119","G1a 0.0107, 0.0109, M_Z 889":r"889|0\.0107|0\.01086|0\.0109","G1b.1 3.54":r"3\.54,|= 3\.54","G1b eS = 8.7":r"eS = 8\.7|8\.7 ± 0\.6|547 MeV","G1b.3 D waves one loop":r"D.waves?|D-wave","M_Z bound 4.2 GeV":r"4\.2 GeV|3\.7 GeV|4\.18 GeV","G1c a02, chi":r"0\.2466|0\.0440|quartic pin","G2a gA 0.91-0.92":r"gA = 0\.91|0\.912","G2a T72 1.10/0.94":r"1\.10/0\.94|T72","G2a sigma 22, 46":r"σN = 22|46\.1|46 MeV","G2a level L19":r"L19-T5|326.335","moments at rest A.51":r"3\.9.4\.8|0\.58.0\.68","A.43 quark dressing":r"A\.43|pion loop|dress\w+","G2b C5 moment":r"3\.33 µN|3\.328|T36d","G3a A, k*":r"0\.205|0\.2028|1\.387|118 MeV|doubled σ","G3b counterflow":r"counterflow","G4a P90 star":r"3\.14 M|12\.06|P90","G4a L14 star":r"2\.63|SO4-L14","G4b V0 cohesion":r"305 MeV|\b289\b|362 with","G4b V1 crystals":r"−357|−287","G5a clock":r"assignment A|clock core","G5b 0.15 fm":r"0\.15 fm|4\.4 MeV","G5c 0.17 fm, form factor":r"0\.17 fm|form factor","G6 scaling":r"mπ ∝|doubles? the sensitivity|sensitivity of","G7 light states":r"G7|light states|light particles","G8 B exact, det E":r"E is invertible|stays invertible|det E = 0","G9 couplings":r"G9|κZ|axial Z","alpha check":r"α\(0\)|∆r = 0\.036","B1 B2 pins":r"\(B1\)|\(B2\)|even pin","B3 gap weight":r"gap.(?:product )?weight|B3","B4, mass in the level":r"\(B4\)|quark mass in the level","E1 range 1.8-5.4":r"1\.8.5\.4","E3 share 6 %":r"even share|admixture a","E4 Ke4":r"Ke4","E5 sigma 49-64":r"49.64|69.73","E6 wall":r"two vacua|133 MeV","E7 phase":r"88\.[56]|44\.3","E8 GT":r"17\.79|4\.8 %","E9 GMOR":r"linear in mq","E10 onset":r"onset at|isospin onset|untested","E11 four counts":r"four counts","E12 T-odd":r"T-odd","relative-sign lift p. 19":r"relative-sign lift","sextic K, g_omega":r"15\.87|1578|K = 958"}
def sweep(rx):
    h=[]
    for p,t in T.items():
        for m in re.finditer(rx,t):
            a=max(0,m.start()-160); s=t[a:m.end()+160]; k=re.findall(W,s,re.I)
            if k: h.append((p,sorted(set(x.lower() for x in k)),s))
    return h
for n,rx in P.items():
    h=sweep(rx); pages={}
    for p,k,_ in h: pages.setdefault(p,set()).update(k)
    print(f"## {n} [{rx}] named on pages {[p for p,t in T.items() if re.search(rx,t)]}"); print("   beside a term:",{p:sorted(v) for p,v in pages.items()} or "none")
    if '-v' in sys.argv: [print("     p.",p,s) for p,k,s in h]
h=sweep(P["A.43 quark dressing"]); print("FAILING INPUT: the dressing of A.43 found withdrawn on",sorted({p for p,k,_ in h if any('withdr' in x or 'twice' in x for x in k)}))
