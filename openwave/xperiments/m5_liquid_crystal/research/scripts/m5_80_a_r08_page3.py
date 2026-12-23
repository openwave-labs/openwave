# M5.80, F-8
# reader A
# run from the repository root: M5_80_PAGES_DIR=<folder> python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_a_r08_page3.py
# reads pages of the paper (version 4.0), which is not in the repository: without it the stored output is the record; <folder> is made by python3 openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_run_all.py --pages <folder>
"""F-8. usage: r08_page3.py txtdir"""
import sys,re,glob,os
T={int(os.path.basename(f)[1:4]):re.sub(r'\s+',' ',open(f,encoding='utf-8').read()) for f in sorted(glob.glob(os.environ["M5_80_PAGES_DIR"]+'/p*.txt'))}
print("inputs: the gate, p. 35: V1 crystal -287 to -357 MeV/B, K = 2.5 to 3.0 GeV, 'page 3'; 'the current P90 card'; pages 1 to 5")
for n,rx in(("-287","287"),("-357","357"),("2.5 to 3.0 GeV","2\\.5.3(\\.0)? GeV|3\\.0 GeV"),("P90","P90"),("quark mass of the best card m = 400","m = 400 MeV"),("quark level","quark level")):
    print(n,[p for p,t in T.items() if re.search(rx,t)][:40],"on pp. 1-5:",[p for p in range(1,6) if re.search(rx,T[p])])
for p in(1,2,3,4,5):
    for m in re.finditer(r"R1\.4|Mmax|neutron star",T[p]): print("  p.",p,T[p][max(0,m.start()-60):m.end()+80])
print("FAILING INPUT a string known to be on p. 3 is found there:",bool(re.search("static crystal",T[3])))
