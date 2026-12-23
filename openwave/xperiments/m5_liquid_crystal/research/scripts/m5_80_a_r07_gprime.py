# M5.80, F-7
# reader A
# run from the repository root: M5_80_PAGES_DIR=<folder> python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_a_r07_gprime.py
# reads pages of the paper (version 4.0), which is not in the repository: its output prints passages of the paper at length and is kept with the working files, and the findings page carries the result; <folder> is made by python3 openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_run_all.py --pages <folder>
"""F-7. usage: r07_gprime.py txtdir"""
import sys,re,glob,os
T={int(os.path.basename(f)[1:4]):re.sub(r'\s+',' ',open(f,encoding='utf-8').read()) for f in sorted(glob.glob(os.environ["M5_80_PAGES_DIR"]+'/p*.txt'))}
print("inputs: A = 0.205, k* = 1.38, 118 MeV, 44-59, 0.16-0.13 (p. 30); 0.2028, 22.20 (p. 95); M_N 938.9 (p. 9)")
def f(rx): return [(p,t[max(0,m.start()-60):m.end()+60]) for p,t in T.items() for m in re.finditer(rx,t)]
for rx in("g ?π ?N ?N? ?′|g ?πN ?′|′ ?N ?/ ?g|gπN ?′","MN g ?πN","(derivative|logarithmic|slope)[^.]{0,60}g ?πN|g ?πN ?N[^.]{0,60}(derivative|per MeV|with mπ|on mπ)","118 MeV","OPE derivative|one-pion-exchange matching|pion-exchange kernel|kernel matching"):
    h=f(rx); print("==",rx,len(h)); [print("  p.",*x) for x in h]
print("forward from what p. 30 prints: M_N g'/g = 118 MeV gives g'/g = %.4f (117.5 to 118.5: %.4f to %.4f)"%(118/938.9,117.5/938.9,118.5/938.9))
lo,hi=2*(117.5-22.205)/938.9,2*(118.5-22.195)/938.9; print("A = [%.4f, %.4f]; meets 0.205: %s; meets 0.2028: %s"%(lo,hi,lo<=.2055 and hi>=.2045,lo<=.20285))
print("backward from A = 0.205: M_N g'/g = %.1f MeV; so 118 is at the same time the crossing value A = 0"%(938.9*.205/2+22.2))
print("FAILING INPUT, a value known to be printed (g_piNN = 11.30, pp. 41, 96) is found:",sorted({p for p,_ in f(r'11\.30')}))
