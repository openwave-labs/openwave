# M5.80, K-9, K-14, K-22
# reader A
# run from the repository root: M5_80_PAGES_DIR=<folder> python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_a_k09_search.py
# reads pages of the paper (version 4.0), which is not in the repository: its output prints passages of the paper at length and is kept with the working files, and the findings page carries the result; <folder> is made by python3 openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_run_all.py --pages <folder>
"""K-9, K-14, K-22 searches. usage: k09_search.py txtdir"""
import sys,re,glob,os
d=os.environ["M5_80_PAGES_DIR"]; T={int(os.path.basename(f)[1:4]):open(f,encoding='utf-8').read() for f in sorted(glob.glob(d+'/p*.txt'))}
def find(rx,w=70):
    o=[]
    for p,t in T.items():
        u=re.sub(r'\s+',' ',t)
        for m in re.finditer(rx,u,re.I): o.append((p,u[max(0,m.start()-w):m.end()+w]))
    return o
print("pages",len(T))
for n,rx in(("origin","counterflow|counter-flow|relative-current|relative flow|relative-flow"),("the limit","35.{0,3}39"),("35 or 39 beside a coupling","g ?πN ?N[^.]{0,30}\\b3[5-9]\\b"),("names of the test","Landau|entrainment|current stiffness|pion residue"),("anchor card's coupling","69\\.76")):
    h=find(rx); print(f"== {n} [{rx}]: {len(h)} hits on pages {sorted({p for p,_ in h})}"); [print("  p.",p,":",c) for p,c in h[:14]]
print("FAILING INPUT (must be found): 'one weight for the pion'",[p for p,_ in find('one weight for the pion')]); print("absent phrase:",find('zzqx'))
