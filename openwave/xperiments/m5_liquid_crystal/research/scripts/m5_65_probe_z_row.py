"""M5.65, plan-time probe (2026-12-25): the upright class I line without the quadratic term, 81 nodes, half-width 12,
delta = 0.4. Does L-BFGS-B reach an end, or does the energy keep falling? Prints every 100 iterations.
Run from the research folder: python scripts/m5_65_probe_z_row.py"""
import os, sys, time, json
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS"): os.environ[k]="1"
import numpy as np
from scipy.optimize import minimize
sys.path.insert(0, "scripts")
import m5_42_eq42 as Q
import m5_63_s_seeds as S
N, half, d = 81, 12.0, 0.4
x = np.linspace(-half, half, N); h = x[1]-x[0]
mod = Q.Model(N, half, delta=d, L1=0.0)
m0 = np.ascontiguousarray(S.row_seed(x, d, "I", 0.0)).reshape(-1)
state = dict(it=0, t=time.time(), log=[])
def f(m):
    o = mod.evaluate(m, 0.0, need_grad=True, need_I=False)
    state["last"] = o
    return o["U"], o["grad"].reshape(-1)
def cb(m):
    state["it"] += 1
    if state["it"] % 100 == 0 or state["it"] in (1, 10, 30):
        o = mod.evaluate(m, 0.0, need_grad=True, need_I=False)
        M = Q.from6(m.reshape(mod.shape6))
        jump = max(np.abs(np.diff(M, axis=a)).max() for a in range(3))          # largest change of an entry between neighbors, all nodes
        mid = np.abs(x) <= half / 2
        lean = float(max(np.abs(M[mid][..., 0, 1]).max(), np.abs(M[mid][..., 0, 2]).max()))   # the long axis off the line (x)
        lam = np.linalg.eigvalsh(M[N // 2])                                       # the lengths in the plane x = 0
        row = dict(it=state["it"], U_per_len=o["U"]/(2*half), U4=o["U4"]/(2*half), UV=o["UV"]/(2*half),
                   gate=float(np.abs(o["grad"]).max()/h**3), max_jump=float(jump), lean=lean,
                   top_length_min=float(lam[..., 2].min()), top_length_max=float(lam[..., 2].max()),
                   least_gap_max=float(np.minimum(lam[..., 1]-lam[..., 0], lam[..., 2]-lam[..., 1]).max()),
                   sec=round(time.time()-state["t"]))
        state["log"].append(row); print(json.dumps(row), flush=True)
o0 = mod.evaluate(m0, 0.0, need_grad=True, need_I=False)
print(json.dumps(dict(it=0, U_per_len=o0["U"]/(2*half), U4=o0["U4"]/(2*half), UV=o0["UV"]/(2*half), gate=float(np.abs(o0["grad"]).max()/h**3))), flush=True)
r = minimize(f, m0, jac=True, method="L-BFGS-B", callback=cb, options=dict(maxiter=int(sys.argv[1]) if len(sys.argv) > 1 else 1500, maxfun=40000, maxcor=20, ftol=1e-15, gtol=0.0))
print("END", r.message, r.nit, r.fun/(2*half), flush=True)
