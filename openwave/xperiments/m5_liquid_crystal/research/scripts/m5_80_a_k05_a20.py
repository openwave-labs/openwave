# M5.80, K-5
# reader A
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_a_k05_a20.py
"""K-5: a_0^2 as a function of chi, from V = F^2 m^2 (x + chi x^2)/2, x = phi^2/F^2."""
import sympy as sp
from math import pi
m,F,c,s,t,u=sp.symbols('m F chi s t u',positive=True)
# U=(sqrt(1-p^2/F^2),p/F): L4 = (1/8F^2)(d p^2)^2 - (chi m^2/2F^2)(p^2)^2 ; each (p^2)^2 gives 8 (dab dcd+..), momentum square s
A=lambda s:s/F**2-4*c*m**2/F**2
T2=(A(t)+A(u)).subs({t:0,u:0}); T0=(3*A(s)+A(t)+A(u)).subs({s:4*m**2,t:0,u:0})
a2=sp.simplify(T2/(32*sp.pi));a0=sp.simplify(T0/(32*sp.pi)); print("a_0^2 =",a2,"; a_0^0 =",a0,"(p. 99 prints -8 chi m^2/32 pi F^2 and (12-20 chi) m^2/32 pi F^2)")
print("inputs: m = 138.04, 139.57, F = 92.2 (p. 9); data -0.0444(10) (p. 10; V-2)")
f=sp.lambdify((c,m,F),a2)
for x,p in((0,'pp. 10, 99'),(.2466,'pp. 10, 36, 99'),(.247,'pp. 73, 119'),(.25,'pp. 10, 119'),(.2618,'p. 100'),(.262,'p. 73'),(.266,'p. 119')):
    v=f(x,138.04,92.2); w=f(x,139.57,92.2); print(f"chi={x:6} ({p}): a02={v:.5f} (138.04), {w:.5f} (139.57); distance from -0.0444(10): {(v+.0444)/.001:+.2f} sigma")
lo,hi=f(.24665,138.045,92.15),f(.24655,138.035,92.25); print("interval at 0.2466: [%.5f,%.5f], printed -0.0440 +- 0.00005: %s"%(lo,hi,"MEETS" if lo<=-.04395 and hi>=-.04405 else "NO"))
print("chi that gives -0.0444 exactly: %.4f; chi that gives -0.0440: %.4f to %.4f"%(.0444*4*pi*92.2**2/138.04**2,.04395*4*pi*92.2**2/138.04**2,.04405*4*pi*92.2**2/138.04**2))
print("origins of chi as printed: p. 10 'the fitted quartic'; p. 36 'fixed by card (L15)', a02 listed as its test; p. 88 a02 = -0.0440 listed under 'anchors'; p. 99 'the fitted chi'; p. 119 'the fit to a02 0.247'; p. 238 'a prediction only if chi was not fixed on it' -> DIFFERENT ORIGINS")
print("FAILING INPUT chi=0:",f(0,138.04,92.2),"flagged",abs(f(0,138.04,92.2)+.044)>.00005)
