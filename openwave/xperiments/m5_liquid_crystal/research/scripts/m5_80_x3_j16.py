# M5.80, J-16
# refutation attempt 3
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_x3_j16.py
"""J-16. Inputs: Q coupling through g'Y = eA - e tan(th)Z (p. 34); kappa_Z Z J_top (p. 33); s2 by V-62; g_V^e by V-63."""
s2={'on-shell':.22342,'effective':.23154,'MSbar':.23122}; gv=-.03817; dgv=.00047
print("inputs: V-62",s2,"; V-63 g_V =",gv,"+-",dgv,"; p. 35 prints -0.04; electron degree -1, pp. 33-34")
# coupling of a unit charge q=-1 to Z: -e tan(th) q Z. Unit of g_V: L = -(g/2cos) gV Z.J_e, e = g sin
import math
for n,s in s2.items():
    th=math.asin(math.sqrt(s)); e=1.; g=e/math.sin(th)
    lag=-e*math.tan(th)*(-1)                 # coefficient of Z.J_number from the hypercharge term
    # Standard Model form with neutral-current sign: coefficient +(g/cos) (T3 - Q s2) up to the overall sign convention
    pure=abs(lag)/(g/(2*math.cos(th)))       # = 2 s2
    print(f"{n:10s} without kappa_Z g_V={pure:+.4f}; tree g_V={-.5+2*s:+.4f}; kappa_Z part needed for the measured value {gv-pure:+.4f}, for -0.04 {-.04-pure:+.4f}")
    a,b=[pure+k for k in (0,-.25)],pure-.5
    assert abs((a[1]-a[0])-(b-a[1]))<1e-12   # linear
print("any target t is reached by the part t - 2 s2: the gate cannot fail while kappa_Z is free; axial part 0 (vector current, p. 35)")
print("failing input: 'follows without kappa_Z' ->", "FLAGGED" if abs(2*s2['effective']-gv)>5*dgv else "not flagged")
