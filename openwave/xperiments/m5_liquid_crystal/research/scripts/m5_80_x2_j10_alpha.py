# M5.80, J-10
# refutation attempt 2
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_x2_j10_alpha.py
"""J-10: alpha from G_F, m_W, m_Z (value sheet V-55 to V-61)."""
import numpy as np
ai=137.035999177  # V-58
lep,had,top=314.979e-4,276.09e-4,-0.7201e-4; ehad=1.12e-4 # V-60
sets={"2024":(80.3692,.0133,91.1880,.0020,1.1663788e-5),"2026":(80.3625,.0077,91.1879,.0020,1.1663785e-5)} # V-55..57
inv=lambda w,z,g: np.pi/(np.sqrt(2)*g*w*w*(1-w*w/z/z))
dA=lep+had+top; print("Delta alpha(M_Z) =",dA,"; 1/alpha(M_Z) from it:",ai*(1-dA),"(V-59: 128.946)")
for k,(w,dw,z,dz,g) in sets.items():
    a=inv(w,z,g); e=np.hypot(inv(w+dw,z,g)-a,inv(w,z+dz,g)-a)
    res=a/(1-dA); er=np.hypot(e/(1-dA),a*ehad/(1-dA)**2)
    print(k,f"tree {a:.3f}({e:.3f}); running, resummed {res:.3f}({er:.3f}); running, first order {a*(1+dA):.3f}")
    print(f"   off 137.036 by {100*(res/ai-1):.2f} % and {100*(a*(1+dA)/ai-1):.2f} %, {(res-ai)/er:.0f} errors; Delta r needed: {ai/a-1:.4f} (alpha_G = alpha(1+Dr)), {1-a/ai:.4f} (alpha_G = alpha/(1-Dr))")
    ws=np.linspace(79,82,300001); print(f"   W mass that the running alone would need: {ws[np.argmin(abs(inv(ws,z,g)/(1-dA)-ai))]:.3f} GeV")
print("p. 144, Delta r = 0.036: 1/alpha(0) =",{k:float(round(inv(v[0],v[2],v[4])*1.036,2)) for k,v in sets.items()},"or",{k:float(round(inv(v[0],v[2],v[4])/(1-.036),2)) for k,v in sets.items()})
gf=1.124e-5; print("p. 234, tree G_F = 1.124e-5 with alpha as input: ratio to the measured",gf/1.1663788e-5)
print("failing input, running left out:",round(float(inv(80.3692,91.1880,1.1663788e-5)),2),"FLAGGED" if abs(inv(80.3692,91.1880,1.1663788e-5)-ai)>.5 else "NOT FLAGGED")
