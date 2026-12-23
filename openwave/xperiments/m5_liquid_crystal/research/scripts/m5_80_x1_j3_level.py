# M5.80, J-3
# refutation attempt 1
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_x1_j3_level.py
"""J-3. The joint value against the two measured numbers, on the kernels printed."""
print("INPUTS: measured gA 1.2754, muV 4.706 (p.45); L19: m=326-335, gA 1.276-1.260, muV 4.93-4.86 (p.45);")
print("        complete kernel, 400 MeV: 1.437 (1.45-1.49 extrapolated), 5.39 (p.46); 400-700 MeV: gA 1.44-1.36, muV 5.39-4.93 (p.99)")
rows={'L19 326':(1.276,4.93),'L19 335':(1.260,4.86),'complete 400':(1.437,5.39),'complete 700':(1.36,4.93)}
for k,(a,b) in rows.items(): print("%-13s gA %+5.1f %%  muV %+5.1f %%  ratio %.3f"%(k,100*(a/1.2754-1),100*(b/4.706-1),b/a), "both within 5 %" if abs(a/1.2754-1)<.05 and abs(b/4.706-1)<.05 else "not both within 5 %")
print("FAILING INPUT gA=0.92, muV=3.1:", "FLAGGED" if abs(.92/1.2754-1)>.05 else "MISSED")
