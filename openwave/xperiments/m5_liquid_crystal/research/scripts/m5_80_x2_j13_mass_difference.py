# M5.80, J-13
# refutation attempt 2
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_x2_j13_mass_difference.py
"""J-13: the ranges of the strong m_n - m_p."""
import numpy as np
from scipy.linalg import expm
M,e=2.52,.29; eq=np.hypot(.17,.24)
print("data 2.52(29), pp. 5, 134; V-65: 0.17 and 0.24 in quadrature =",round(eq,3))
lo,hi=1.16*M,2.00*M; print(f"Fig. 2, p. 5: 1.16 to 2.00 times 2.52 = {lo:.2f} to {hi:.2f}; digits moved {1.155*2.515:.2f} to {1.165*2.525:.2f}, {1.995*2.515:.2f} to {2.005*2.525:.2f}")
print(f"p. 5 table 1.8 to 5.4 = {1.8/M:.2f} to {5.4/M:.2f} times the data; contains 2.52: {1.8<M<5.4}; figure contains it: {lo<M<hi}")
print(f"low ends above the data: figure {(lo-M)/e:.2f} errors, p. 119 {(2.9-M)/e:.2f}")
print("standing prints of the quantity: 2.9 to 4.0, 5.0 (p. 119); 2.1 'rest' (p. 2) = 1.293 + 0.83 =",1.293+.83,"; 2.118 (pp. 39, 96) = 1.2933 + 0.825 =",1.2933+.825,": set by the measured difference, not computed")
r=lambda q:(1-q)/(1+q); print("5.0 with m_u/m_d = 0.462(20) moved by one error:",round(5*r(.442)/r(.462),2),round(5*r(.482)/r(.462),2),"; 2.9:",round(2.9*r(.482)/r(.462),2))
rng=np.random.default_rng(3)
def spread(n,k):
    H=rng.normal(size=(n,n))+1j*rng.normal(size=(n,n)); H=(H+H.conj().T)/2; H-=np.trace(H)/n*np.eye(n); U=expm(1j*H); W=U+U.conj().T
    P=np.linalg.matrix_power(W,k); d=np.zeros((n,n)); d[0,0],d[1,1]=1,-1; return abs(np.trace(d@P))
print("tr[(1,-1) (U+U^+)^k], SU(2), k=1..3, largest of 200:",[float(max(spread(2,k) for _ in range(200))) for k in (1,2,3)])
print("failing input, SU(3):",max(spread(3,1) for _ in range(200)),"FLAGGED")
