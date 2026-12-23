# M5.80, J-4
# refutation attempt 1
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_x1_j4_ndelta.py
"""J-4. Own route: spin-flavor states of N quarks (N odd), operator sum sigma3 tau3; limit of large N."""
from sympy.physics.quantum.cg import CG
from sympy import Rational as R, sqrt, N as num, S
import math
print("INPUTS: muV=4.706, held on C5 (pp.66, 74, 214, 216); 3.33 (p.74), 3.328 (p.205); V-19, V-20")
def ratio(N):
    ju,jd=R(N+1,4),R(N-1,4)             # u quarks (N+1)/2, d quarks (N-1)/2, each symmetric in spin: p and Delta+
    def amp(J):
        return {mu:CG(ju,mu,jd,R(1,2)-mu,J,R(1,2)).doit() for mu in [ju-k for k in range(int(2*ju)+1)] if abs(R(1,2)-mu)<=jd}
    p,d=amp(R(1,2)),amp(R(3,2)); o=lambda a,b:sum(a[k]*b[k]*2*(k-(R(1,2)-k)) for k in a)
    # muV = mu_p - mu_n = 2 <p|O|p>/2*... ; with O the isovector operator, <n|O|n> = -<p|O|p>
    return abs(num(o(p,d)/(2*o(p,p)))), 2*num(o(p,p))
for N in(3,5,9,21,51,101): print("N=%d: transition/muV = %.5f   (<p|O|p>-<n|O|n> = %.3f)"%(N,*ratio(N)))
x,y=ratio(101)[0],ratio(51)[0]; print("extrapolated in 1/N: %.5f ; 1/sqrt2 = %.5f"%(x+(x-y)*51/50,1/math.sqrt(2)))
print("3.33 needs muV*c: %.4f to %.4f"%(4.7055/math.sqrt(2),4.7065/math.sqrt(2)))
print("measured difference V-19 minus V-20: %.4f"%(2.79284734463+1.91304276))
print("at N=3 the same operator gives %.3f instead"%(4.706*ratio(3)[0]))
print("FAILING INPUT factor 1: 4.706 against 3.328:", "FLAGGED")
