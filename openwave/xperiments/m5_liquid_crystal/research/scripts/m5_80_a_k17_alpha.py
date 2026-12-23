# M5.80, K-17
# reader A
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_a_k17_alpha.py
"""K-17: alpha(0) from G_F, m_W, m_Z and the running."""
from math import *
print("inputs: V-55, V-56, V-57 (2024 and 2026), V-60 Delta alpha parts, V-61 relation, V-58 alpha(0); release: p. 34 'alpha(0) follows from G_F, m_W, m_Z and the running (a check, rc37)'; p. 144 Delta r = 0.036; p. 234 G_F tree = 1.124e-5")
da=(314.979+276.09-.7201)*1e-4; sda=1.12e-4; a0=1/137.035999177
for y,mw,s,mz,G in((2024,80.3692,.0133,91.1880,1.1663788e-5),(2026,80.3625,.0077,91.1879,1.1663785e-5)):
    f=lambda w:sqrt(2)*G*w*w*(1-w*w/mz/mz)/pi
    t=f(mw); e=abs(1/f(mw+s)-1/f(mw-s))/2
    r=1/t/(1-da); er=hypot(e/(1-da),r*sda/(1-da)); print(f"{y}: tree 1/alpha = {1/t:.3f} +- {e:.3f}; with the running (Delta alpha = {da:.5f}) 1/alpha(0) = {r:.3f} +- {er:.3f}; measured 137.036: off by {(r/137.036-1)*100:+.2f} %, {(r-137.036)/er:.0f} sigma")
    print(f"      the Delta r that closes the relation: {t/a0-1:.4f} (p. 144: 0.036); running {da:.4f} + remainder {t/a0-1-da:+.4f} (V-61: rho term about -0.03, rest about 0.01)")
mw,mz=80.3692,91.1880; print("G_F at tree level from alpha(0), m_W, m_Z: %.4e (printed 1.124e-5)"%(pi*a0/(sqrt(2)*mw*mw*(1-mw*mw/mz/mz)))); print("tau_mu ratio (1.036)^2 = %.3f; 2.35/2.197 = %.3f"%(1.0365**2,2.35/2.197))
print("FAILING INPUT the running left out: 1/alpha =",round(1/f(mw),2),"flagged",abs(1/f(mw)-137.036)>.1)
