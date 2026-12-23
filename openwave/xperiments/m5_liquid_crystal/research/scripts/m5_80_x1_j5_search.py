# M5.80, J-5
# refutation attempt 1
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_x1_j5_search.py
# reads the text of the paper (version 4.0), which is not in the repository: without it this script cannot run; its output prints passages of the paper at length and is kept with the working files, and the findings page carries the result
"""J-5. Search for the limit, its density, condition, object. Arg: text of the release."""
import sys,re,os
P=[re.sub(r'\s+',' ',p) for p in open(os.environ.get("M5_80_PAPER_TXT","openwave/xperiments/m5_liquid_crystal/theory/duda_2026-12-22_ldgs_chain_grandparent_to_neutron_stars_v4_0/article.txt"),encoding='utf8').read().replace('\u2013','-').replace('\u2014','-').split('\f')][:283]
print("INPUT: text of the release,",len(P),"pages")
pats={'counterflow':r'counter-? ?flow','relative current/flow':r'relative[- ](neutron.proton )?(current|flow)|relative neutron.proton current|relative-current',
 'range 35 to 39':r'35 ?[\u2013-] ?39','35 or 39 beside the coupling':r'πN ?N[^.;]{0,25}\b(3[5-9])(\.\d)?\b','pion residue':r'pion residue','rejects':r'reject[s]? (its|the) pion',
 'CONTROL known phrase':r'not a healthy card'}
for k,r in pats.items():
    hits=[(i+1,P[i][max(0,m.start()-70):m.end()+90]) for i in range(len(P)) for m in re.finditer(r,P[i],re.I)]
    print("\n##",k,sorted({h[0] for h in hits}))
    for h in hits[:14]: print("  p.%d: %s"%h)
print("\nFAILING INPUT: a phrase that is not there, 'counterflow limit 99':", "FLAGGED (0 hits)" if not any('counterflow limit 99' in p for p in P) else "MISSED")
