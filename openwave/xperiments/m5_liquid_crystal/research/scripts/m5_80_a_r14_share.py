# M5.80, F-14
# reader A
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_a_r14_share.py
"""F-14"""
from math import pi
print("inputs: a02 = -8 chi m^2/(32 pi F^2) (p. 99); chi 0.262 (p. 73), 0.266 (p. 119), 0.2618 (p. 100); -0.0444(10) (V-2); F = 92.2, m = 138.04 (cards), 139.57 (p. 9); source series (12.1): -0.0402, -0.0446, -0.0444 and (12.2): -0.0454, -0.0445, -0.0445, pp. 20, 21 of the source")
for m in(138.04,139.57):
    k=m*m/4/pi/92.2**2
    for c in(.262,.2618,.266,.25): print(f"m={m} chi={c}: a02={-k*c:.5f}, off by {(k*c-.0444)/.001:+.2f} errors; central even share {100*(1-.0444/k/c):.1f} percent, one error on a02 is {100*.001/k/c:.1f} points of share")
print("loop shift as a fraction of the length: series (12.1), expansion of the subtraction coefficients, first to last: %.1f percent; series (12.2), the threshold expansion whose first term is Weinberg's formula, that is p. 99's formula at chi = 1/4: %.1f percent"%(100*(.0444/.0402-1),100*(.0445/.0454-1)))
print("Weinberg's term with p. 9's F and 139.57: %.4f; the source's -0.0454"%(-.25*139.57**2/4/pi/92.2**2))
s=.0445/.0454; k=138.04**2/4/pi/92.2**2
for c in(.262,.266): print(f"if the same threshold correction (factor {s:.3f}) is applied to the tree length at chi={c}: {-k*c*s:.5f}, {(k*c*s-.0444)/.001:+.2f} errors, central share {100*(1-.0444/(k*c*s)):.1f} percent (an assumption: the correction was computed for chi = 1/4)")
print("FAILING INPUT chi = 0.25: within one error:",abs(k*.25-.0444)<.001,"-> not flagged as asking for an even part")
