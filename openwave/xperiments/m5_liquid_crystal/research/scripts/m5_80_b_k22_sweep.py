# M5.80, K-22
# reader B
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_b_k22_sweep.py
# reads the text of the paper (version 4.0), which is not in the repository: without it this script cannot run; its output prints passages of the paper at length and is kept with the working files, and the findings page carries the result
"""K-22: withdrawal sweep. usage: k22 article.txt ; for each passage: the terms, near its key names (window 140 characters), every page."""
import re,sys,os
P=[re.sub(r'\s+',' ',p).replace('\u2013','-').replace('\u2014','-') for p in open(os.environ.get("M5_80_PAPER_TXT","openwave/xperiments/m5_liquid_crystal/theory/duda_2026-12-22_ldgs_chain_grandparent_to_neutron_stars_v4_0/article.txt")).read().split('\f')[:283]]
T=r'withdrawn|dropped|superseded|corrected|counted (them )?twice|counted most|must be recomputed|recomputed|no longer|not binding|excluded|wrong|stale|overtaken|historical'
K=[("G1a.1, .3 l2/l1, measured l",r'l2 ?/l1|l1 \+ l2|l1r|l2r|¯l1'),("G1a.2 e_S 4.73",r'4\.73|4\.727|0\.0112|0\.01119'),("G1a.4 M_Z 889, 0.0107-0.0109",r'889 ?MeV|0\.0107|0\.0109 to|0\.01086|MZ ?[=≳]|amplitude mode'),
("G1b.1 3.54",r'3\.54 against|3\.54, 103|a02 miss'),("G1b.2 e_S 8.7",r'eS ?= ?8\.7|547 MeV'),("G1b.3 D waves",r'D waves|D-wave (len|form)'),("G1c, E2, E3 a02, chi",r'0\.0440|0\.2466|χ ?=|quartic pin|6 % \(a|a20 bounds'),
("G2a.1 g_A 0.91-0.92",r'gA ?[=≈] ?0\.9[12]'),("G2a.2 sigma_N 22-46",r'σN ?= ?(22|31|46)|22 \(V0\)'),("G2a.3 finite matching, T72",r'finite matching|1\.10/0\.94|T72'),("G2a.4 moments",r'µp ?[+−] ?µn|µV 3\.9|µS'),("G2a.5 radii",r'⟨r ?2 ⟩[pn]|rp2|three radii'),("G2a.6 Sec 10.9 one mass",r'10\.9\b|one mass gives'),
("G2b.1 N-Delta moment, C5",r'N ?∆ moment|3\.328|T36d|\bC5\b'),("G3a A, k*",r'0\.205|0\.2028|1\.387|1\.38 fm|crossing'),("G3b counterflow",r'counterflow'),
("G4a P90 stars",r'3\.14 M|12\.06|P90 (card|proxy)|neutron-star proxy'),("G4a L14 stars",r'2\.63 M|SO4- ?L14|K ?= ?958|11\.2 km'),("G4b cohesion V0",r'305 MeV|289|362 (MeV|with)'),("G4b.4 V1 crystal",r'287 to|−287|crystal is|static crystal'),
("G5a electron equalities",r'assignment A|lifted frame|clock core|g ?= ?2\b'),("G5b, G5c size",r'0\.15 fm|0\.17 ?fm|Bhabha|0\.012 ±|4\.4 MeV'),("G6 power of v",r'mπ ∝|GMOR|even pin'),("G7 light states",r'light (states|particles)|\bG7\b|MW ≤'),
("G8a B conserved",r'E is invertible|Higgs zero|winding current'),("G9 couplings",r'κZ|gVe|axial Z'),("anchors, alpha",r'α from|α\(0\)|fix α|electroweak inputs'),
("E1 strong m_n-m_p",r'mn ?− ?mp|1\.8-5\.4|2\.9-4\.0'),("E4 Ke4",r'Ke4|94 % of'),("E5 sigma_N by branch",r'49-64|σN ?= ?35|\(B2\)|weakened'),("E6 wall",r'\(133 MeV|two vacua'),("E7 gap weight",r'gap[- ](product )?weight|\bB3\b|88\.6'),("E8 GT",r'17\.27|17\.79|4\.8 %|Goldberger-Treiman discrepancy'),
("E9 source linear in m_q",r'linear in mq|Even pins need'),("E10 onset",r'isospin onset|onset exactly|pass the onset'),("E11 four counts",r'four counts|single vacuum'),("E12 T-odd",r'T-odd'),("action, eq (10), (11)",r'Eq\. \(1[01]\)|one-weight'),("p.234 tree G_F",r'1\.124|2\.35 µs'),
("CONTROL: the quark's dressing, A.43",r'dress|pion loop')]
for n,k in K:
    h=[]
    for i,p in enumerate(P,1):
        for m in re.finditer(T,p,re.I):
            a=p[max(0,m.start()-140):m.end()+140]
            if re.search(k,a): h.append((i,m.group(0).lower(),p[max(0,m.start()-60):m.end()+60]))
    print("## %s   key /%s/   pages: %s"%(n,k,sorted({x[0] for x in h}) or "NO HIT"))
    s=set()
    for i,t,c in h:
        if (i,t) in s: continue
        s.add((i,t)); print("   p.%d [%s] ...%s..."%(i,t,c))
c=[x for x in P if re.search(r'counted (them|most of it) twice',x)]; print("FAILING INPUT, the quark's dressing in A.43:", "found withdrawn on %d pages"%len(c) if c else "NOT FOUND")
