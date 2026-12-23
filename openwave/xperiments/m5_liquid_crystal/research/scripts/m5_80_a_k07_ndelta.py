# M5.80, K-7
# reader A
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_a_k07_ndelta.py
"""K-7: collective N-Delta moment from mu_V. Relation derived: rotor states, mu_a ~ mu_V D_a3; <p|D_33|Delta+> over <p|D_33|p>."""
from math import sqrt
import sympy as sp
from sympy.physics.quantum.cg import CG
from sympy import Rational as R
H=R(1,2)
# <j' m'k'|D^1_00-type|j m k> : ratio of reduced elements sqrt((2j+1)/(2j'+1)) * CG(spin)*CG(isospin)
f=lambda jp:sp.sqrt(sp.Integer(2)/(2*jp+1))*CG(H,H,1,0,jp,H).doit()**2
# spin and isospin factors for m = I3 = 1/2: sqrt(2/(2j'+1)) CG CG
r=sp.simplify(abs(f(R(3,2))/f(H))); print("ratio of <Delta+ 1/2|D_33|p 1/2> to <p 1/2|D_33|p 1/2> =",r,"= sqrt 2")
print("the isovector part of mu_p is mu_V/2 with mu_V = mu_p - mu_n, so mu(p Delta+) = sqrt2 * mu_V/2 = mu_V/sqrt2: the printed relation (pp. 74, 205)")
print("input: mu_V = 4.706 on C5 (p. 214 list; p. 74: C5 'anchored to M_N and mu_V'); measured 4.706 = 2.79285+1.91304 =",2.79284734463+1.91304276,"(V-19, V-20)")
v=[x/sqrt(2) for x in(4.7055,4.7065)]; print("mu_V/sqrt2 in [%.4f,%.4f]; printed 3.328 (p. 205), 3.33 (p. 74)"%tuple(v))
ok=lambda a:a[1]>=3.3275 and a[0]<=3.3285
print("MEETS" if ok(v) else "NO"); print("FAILING INPUT factor 1:",not ok([4.7055,4.7065]))
