# M5.80, K-8
# reader A
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_a_k08_kstar.py
"""K-8: zero of A - m^2/(k^2+m^2). Derived: V = g^2 k^2/(k^2+m^2)/M^2 up to constants, d/dlambda with lambda = ln m^2 of ln|V| = 2 dln g - 2 dln M ... - m^2/(k^2+m^2)."""
from math import sqrt
hc=197.3269804
print("inputs: m = 138.04 MeV (p. 9); pairs (0.205, 1.38) p. 30, (0.2028, 1.387) and product card 1.378 p. 95; sigma_N 22.20, M_N 938.9 (pp. 95, 9); hbar c = 197.327 MeV fm (unit conversion)")
print("derivation: with lambda = ln m^2, dM/dlambda = sigma_N, so dln(g/M)^2/dlambda = 2(g'/g - sigma_N/M_N) = A, and dln[1/(k^2+m^2)]/dlambda = -m^2/(k^2+m^2)")
k=lambda A,m=138.04:m/hc*sqrt(1/A-1)
def t(A,h,p,hp,m=138.04):
    r=(k(A+h,m),k(A-h,m)); ok=r[1]>=p-hp and r[0]<=p+hp; print(f"A={A}: k* in [{r[0]:.4f},{r[1]:.4f}] printed {p}: {'CLOSES' if ok else 'DOES NOT CLOSE'}"); return ok
t(.205,.0005,1.38,.005); t(.2028,.00005,1.387,.0005); t(.205,.0005,1.378,.0005)
for th in(117.5,118,118.5): print(f"A from the printed 118 MeV = M_N g'/g (p. 30) at {th}: {2*(th-22.2)/938.9:.4f}")
for s in(44,59): print(f"sigma_N={s}: A={2*(118-s)/938.9:.3f}, k*={k(2*(118-s)/938.9):.3f} (printed 0.16-0.13, 1.6-1.9)")
for s in(49,58,64): print(f"present-state sigma_N={s} with the OLD card's 118 MeV (no g'/g is printed for a card of the quark level): A={2*(118-s)/938.9:.3f}, k*={k(2*(118-s)/938.9):.3f}")
print("inputs of A with a place: sigma_N (p. 95), M_N; g'/g only through 118 MeV (p. 30); g' itself has no printed value found")
print("FAILING INPUT m=100: flagged",not t(.205,.0005,1.38,.005,100))
