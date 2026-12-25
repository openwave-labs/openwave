"""M5.65 and M5.78, plan-time probe (2026-12-25): the loop radius by the two methods of M5.44, and the three terms of the
energy, on the four stored base states of M5.46 (delta = 0.05, L1 = 0.03). Run from the research folder:
python scripts/m5_65_probe_loop.py (needs the local end fields of M5.46)."""
import os, sys, glob
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS"): os.environ[k]="1"
import numpy as np
sys.path.insert(0, "scripts")
import m5_42_eq42 as Q
import m5_44_loops as LP
def rd(path, delta, L1, half):
    d=np.load(path)
    keys=list(d.keys())
    m6=d["m6"] if "m6" in keys else d[keys[0]]
    N=m6.shape[0]
    x=np.linspace(-half,half,N)
    mod=Q.Model(N, half, delta=delta, L1=L1)
    o=mod.evaluate(np.ascontiguousarray(m6).reshape(-1), 0.0, need_grad=False, need_I=False)
    r=LP.read_state(m6.reshape(N,N,N,6), x, second=True)
    lp=r["loop"]
    print(os.path.basename(path), keys, "N",N,"half",half,"U %.4f U2 %.4f U4 %.4f UV %.4f"%(o["U"],o["U2"],o["U4"],o["UV"]),
          "loops",r["loops"],"R %.3f R2 %.3f off %.2f gap %.3f"%(lp["radius"],lp["second_method"]["radius"],lp["off_plane"],lp["gap_mean"]) if lp else "no loop")
for name,half in (("B0a",8),("B0b",8),("B0c",10),("B0d",10)):
    rd(f"data/m5_46_{name}_end.npz",0.05,0.03,half)
