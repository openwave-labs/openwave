# M5.80, K-9
# reader B
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_b_k09_counterflow.py
# reads the text of the paper (version 4.0), which is not in the repository: without it this script cannot run; its output prints passages of the paper at length and is kept with the working files, and the findings page carries the result
"""K-9: search for origin, unit, object of 'g_piNN <~ 35-39' (p.35). usage: k09 article.txt"""
import re,sys,os
P=[re.sub(r'\s+',' ',p) for p in open(os.environ.get("M5_80_PAPER_TXT","openwave/xperiments/m5_liquid_crystal/theory/duda_2026-12-22_ldgs_chain_grandparent_to_neutron_stars_v4_0/article.txt")).read().split('\f')]
def f(t): return [(i,m.start()) for i,p in enumerate(P,1) for m in re.finditer(t,p,re.I)]
for t in ('counterflow','35.39','relative-current','current stiffness','pion residue','formal gA anchor'):
    h=f(t); print("term /%s/: pages %s"%(t,[a for a,_ in h]))
    for a,b in h[:6]: print("    p.%d ...%s..."%(a,P[a-1][max(0,b-110):b+150].replace('\u2013','-').replace('\u2014','-')))
print("object: g_piNN (p.35). unit: a pure number, by the definition of g_piNN; not stated. origin: the companion nuclear model; pages 30, 89, 257 name the test, none prints the limit's number, its condition or its density")
print("CONTROL, must be found: /crust onset/ pages",[a for a,_ in f('crust onset')]); print("CONTROL, must not be found: /planted phrase xyz/",f('planted phrase xyz'))
