# M5.80, F-2
# reader B
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_b_f02_kz.py
"""F-2: the electron's vector coupling from the hypercharge term alone and with kappa_Z."""
import math
print("inputs: 'g'Y = eA - e tan(theta_W) Z', p.34; kappa_Z Z~.J_top, eq.(10) p.33; V-62 effective 0.23154(6), on-shell 0.22342(9); V-63 -0.03817(47), g_V=T3-2Q sin^2; m_Z V-56 91.1880 GeV; v=246 GeV p.10")
print("derivation: J=Q x (vector current). A-part: eQ. Z-part: -e tan Q. Convention of V-63: the Z couples as -(g/2cos)(g_V) where the photon couples as -eQ,")
print("  so relative to the photon's sign (g/2cos) g_V = -e tan Q; e = g sin -> g_V = -2 Q sin^2, that is the T3 term is missing")
for n,s in(("effective",.23154),("on-shell",.22342)):
    a=2*s; b=-.5+2*s; print("  %-9s Q=-1: hypercharge alone g_V=%+.4f; with T3 %+.4f; measured -0.0382; off by %.0f errors of V-63"%(n,a,b,(a+.03817)/.00047))
s=.23154; gz=2*91.1880/246.; k=lambda t:(2*s-t)*gz/2   # kappa_Z in units of the vector current per unit degree
f=lambda K:2*s-2*K/gz
print("  g_V(kappa_Z) = 2 sin^2 - 2 kappa_Z/(g/cos), linear; g/cos=2m_Z/v=%.4f; slope %.3f"%(gz,-2/gz))
for t in(-.038,0,.3): print("   target g_V=%+.3f <- kappa_Z=%+.4f (gives back %+.4f)"%(t,k(t),f(k(t))))
print("  every target is reached: with kappa_Z free, G9.2 has no content; axial coupling stays 0 for all kappa_Z")
print("passages on kappa_Z: p.34 Table 6, anchor column: 'kappa_Z from the electron's vector Z coupling'; p.34 caption: 'Not yet fixed (review, rc38): ... and kappa_Z'; p.33 Fig.10: 'fixes kappa_Z'; p.8 (PRESENT): 'which no data fix yet and which is not needed if leptons are quanta of the level'; p.1 'To derive'")
print("FAILING INPUT, the claim g_V follows without kappa_Z: |%.3f+0.038| -> %s"%(2*s,"flagged" if abs(2*s+.03817)>.005 else "NOT FLAGGED"))
