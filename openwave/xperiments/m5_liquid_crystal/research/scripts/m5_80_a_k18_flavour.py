# M5.80, K-18
# reader A
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_a_k18_flavour.py
"""K-18: tr M(U+U^+) and powers with m_u != m_d; ranges of the strong m_n - m_p."""
import sympy as sp
a=sp.symbols('a1:4',real=True);s=sp.symbols('sigma',real=True);mu,md=sp.symbols('m_u m_d')
pa=[sp.Matrix([[0,1],[1,0]]),sp.Matrix([[0,-sp.I],[sp.I,0]]),sp.Matrix([[1,0],[0,-1]])]
U=s*sp.eye(2)+sp.I*sum((x*p for x,p in zip(a,pa)),sp.zeros(2)); X=(U+U.H).applyfunc(sp.simplify); M=sp.diag(mu,md)
print("U+U^+ =",X.tolist())
for n in(1,2,3): print(f"tr M (U+U^+)^{n} =",sp.factor(sp.expand((M*X**n).trace())),"; coefficient of (m_u-m_d):",sp.simplify(sp.expand((M*X**n).trace()).coeff(mu)-sp.expand((M*X**n).trace()).coeff(md)))
t3=pa[2]; print("tr t3 (U+U^+) =",sp.simplify((t3*X).trace()),"; tr M(U-U^+) =",sp.factor(sp.expand((M*(U-U.H)).trace())),"(odd under parity: excluded as a mass term, but it is where m_u-m_d sits)")
print("tr M U^+ dU dU^+ dU-type terms: derivative terms can carry t3 with the field; the statement holds for terms without derivatives ('a pin')")
import random; random.seed(3)
import numpy as np
from scipy.linalg import expm
g=np.random.default_rng(1); H=g.normal(size=(3,3))+1j*g.normal(size=(3,3)); H=H+H.conj().T; H-=np.trace(H)/3*np.eye(3); W=expm(1j*H); Y=(W+W.conj().T).real
print("FAILING INPUT U in SU(3): (U+U^+)_11 - (U+U^+)_22 = %.3f, flagged %s"%(Y[0,0]-Y[1,1],abs(Y[0,0]-Y[1,1])>1e-6))
print("level mass operator (B4): m V + diag(m_u, m_d): isovector part (m_u-m_d)/2 t3 is present by insertion; mu/md = 0.462(20) is an input (p. 119)")
D=2.52
print("printed ranges, WITHDRAWN pp. 121, 122 left out: pp. 3, 5, 134 '1.8-5.4'; Fig. 2 (p. 5) ratio 1.16-2.00 = %.2f to %.2f MeV; p. 119 2.9-4.0 cranked, 5.0 projected; data 2.52(29) (V-65)"%(1.16*D,2*D))
print("Fig. 2 against p. 119: consistent. Against 1.8-5.4: the range on the same page is wider at both ends; lower end 1.8/2.52 = %.2f, upper 5.4/2.52 = %.2f; no page read lists the cards that give 1.8 and 5.4"%(1.8/D,5.4/D))
print("distance of 1.16 from 1 in units of the data's error: %.1f; of 2.00: %.1f; 1.8: %.1f; 5.4: %.1f"%((.16*D)/.29,D/.29,(1.8-D)/.29,(5.4-D)/.29))
