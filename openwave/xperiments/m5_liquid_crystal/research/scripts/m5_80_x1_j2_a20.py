# M5.80, J-2
# refutation attempt 1
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_x1_j2_a20.py
"""J-2. Own route: expand the pin on the sphere, take the tree amplitude, project the isospin-2 S wave. Then invert for chi."""
import sympy as sp, math
print("INPUTS: chi=0.2466, a20=-0.0440, datum -0.0444(10) (p.36, V-2); mpi=138.04, Fpi=92.2 (p.9); fit 0.247 (p.119)")
# L = 1/2 (dpi)^2 + (pi.dpi)^2/(2F^2) - F^2 m^2/2 (x + chi x^2), x = pi^2/F^2 (sigma-model coordinates)
s,t,u,m,F,chi=sp.symbols('s t u m F chi')
# (pi.dpi)^2/(2F^2) = (d(pi^2))^2/(8F^2) -> A = s/F^2 ; -m^2 chi (pi^2)^2/(2F^2) -> A = -4 chi m^2/F^2 
A=lambda x:(x-4*chi*m**2)/F**2
thr={'s':4*m**2,'t':0}
a20=sp.simplify((A(thr['t'])*2)/(32*sp.pi)); a00=sp.simplify((3*A(4*m**2)+2*A(0))/(32*sp.pi))
print("a20 =",a20,"  a00 =",sp.factor(a00))
f=sp.lambdify((chi,m,F),a20)
lo=[f(c,mm,FF) for c in(.24655,.24665) for mm in(138.035,138.045) for FF in(92.15,92.25)]
print("chi=0.2466: a20=%.5f, interval %.5f to %.5f; printed -0.0440"%(f(.2466,138.04,92.2),min(lo),max(lo)))
inv=lambda a:-a*4*math.pi*92.2**2/138.04**2
for a in(-.0440,-.0444,-.0434,-.0454): print("  chi that returns a20=%.4f: %.4f"%(a,inv(a)))
print("FAILING INPUT chi=0:",f(0,138.04,92.2),"FLAGGED" if abs(f(0,138.04,92.2)+.0444)>.003 else "MISSED")
