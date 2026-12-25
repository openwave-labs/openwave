"""M5.65, plan-time probe (2026-12-25): the stored relaxed lines of M5.63 at delta = 0.4 split into the three terms of the energy.
Run from the research folder: python scripts/m5_65_probe_terms.py (needs the local end fields of M5.63)."""
import os, sys
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS"): os.environ[k]="1"
import numpy as np
sys.path.insert(0, "scripts")
import m5_42_eq42 as Q
for row in ("R-I40-030","R-I40-025","R-K40-030"):
    d=np.load(f"checkpoints/m5_63/s40/rows/{row}/end.npz")
    m6=d["m6"]; x=d["x"]; N=len(x)
    mod=Q.Model(N, float(x[-1]), delta=0.4, L1=0.03)
    o=mod.evaluate(m6.reshape(-1), 0.0, need_grad=False, need_I=False)
    L=2*float(x[-1])
    print(row, N, "U",o["U"], "U2",o["U2"],"U4",o["U4"],"UV",o["UV"], "per L:", o["U2"]/L, o["U4"]/L, o["UV"]/L)
