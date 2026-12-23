# M5.80, F-7, F-14 and the closed soliton
# the comparison
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_c_d_second.py
"""Second step: halves on which finder and other side differ, and the closed soliton.
Inputs: A = 0.205, 118 MeV (p. 30), sigma_N 22.20 (p. 95), M_N 938.9, m 138.04, F 92.2 (p. 9), chi 0.262, 0.266 (pp. 73, 119), 0.2466 (p. 10), -0.0444(10) (V-2)."""
from math import pi,sin,sqrt
from scipy.integrate import quad
print(__doc__)
print("F-7, forward from 118 MeV (method of A): A = %.4f to %.4f; printed 0.2045 to 0.2055"%tuple(2*(t-s)/938.9 for t,s in((117.5,22.205),(118.5,22.195))))
print("F-7, backward from A (method of B): ratio %.5f to %.5f; from 118 MeV: %.5f to %.5f; the two intervals overlap"%(.2045/2+22.2/938.9,.2055/2+22.2/938.9,117.5/938.9,118.5/938.9))
k=138.04**2/(4*pi*92.2**2)
for c in(.262,.266): print("F-14, chi %.3f: %.5f, %.2f errors off, central share %.1f percent; one error is %.1f points"%(c,-k*c,(k*c-.0444)/.001,100*(1-.0444/k/c),100*.001/k/c))
F,m=92.2,138.04
def half(chi,a,b): return quad(lambda t:F*F*m*sqrt(sin(t)**2+chi*sin(t)**4),a,b)[0]
for chi in(0,.2466): print("half turn of u from n to -n, chi %.4f: cube root %.1f MeV. The integrand depends on (u.n)^2 only, so it is the same for an oriented and a headless u"%(chi,half(chi,0,pi)**(1/3)))
print("oriented u: the ends n and -n are two states, a wall. Headless u: the ends are one state, the path is a closed loop; a full turn costs twice the tension: ratio %.3f"%(half(0,0,2*pi) and quad(lambda t:abs(sin(t)),0,2*pi)[0]/quad(sin,0,pi)[0]))
print("FAILING INPUT, half path read as the full wall: cube root %.1f against 133, flagged"%(half(0,0,pi/2)**(1/3)))
