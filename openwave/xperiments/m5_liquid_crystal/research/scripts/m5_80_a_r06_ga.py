# M5.80, F-6
# reader A
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_a_r06_ga.py
"""F-6"""
col={"localized":(1.31,1.41),"at rest":(1.36,1.45),"at rest, spins exact":(1.37,1.51)}
print("inputs: p. 3 first table 1.37 to 1.51, second table 'now' 1.40 to 1.51 with band 1.1 to 1.4; p. 140 columns",col,"; p. 143 'v4.0-rc2 had 1.48 (with the exact spins 1.40 to 1.51)'; p. 257 'v4.0-rc1' 1.36 to 1.47")
h=.005
def belongs(r): return [k for k,v in col.items() if all(abs(a-b)<=2*h+1e-12 for a,b in zip(r,v))]
for r in((1.37,1.51),(1.40,1.51)): print(r,"column of p. 140:",belongs(r) or "NONE","; part below 1.4:",round(max(0,1.4-r[0]),3),"; meets the band 1.1-1.4 at its edge or inside:",r[0]<=1.4)
print("low ends as intervals: [1.365,1.375] and [1.395,1.405] meet:",1.375>=1.395)
print("p. 3 evidence cell: +8 to +19 percent of 1.2754 = %.2f to %.2f, i.e. the first range"%(1.08*1.2754,1.19*1.2754))
print("FAILING INPUT 1.36 to 1.45 must be recognised as the second column:",belongs((1.36,1.45))==["at rest"])
