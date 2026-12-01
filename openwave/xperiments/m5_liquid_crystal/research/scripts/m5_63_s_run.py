"""M5.63 stage S: the static rows (plan sections S.4, S.6, S.8 of m5_63_task_details.md), one row per process,
single thread.

The action is that of M5.42 at J = 0 on the mirror-averaged stencil (m5_42_eq42.Model, unchanged), L1 = 0.03,
kappa = v = 1, c_k = 1 + delta^k, half-width 12, N = 2H / h + 1 (a node on the axis), the outer shell of nodes held
at the untilted analytic line:

    U = h^3 sum_n [ L1 sum_i ||d_i M||^2 + kappa sum_{i<j} ||[d_i M, d_j M]||^2 + v sum_k (tr M^k - c_k)^2 ]

The relaxation is that of the rows R of part E of M5.62 (m5_62_e_run.run_R): L-BFGS-B over the free nodes, memory
20, no restart, ftol 1e-15, gtol 0, a cap of 10000 iterations. The gate is max |dU/dm| / h^3 at the optimizer's
stop. End words (S.4): CONVERGED if the gate is at most 1e-5 whatever the optimizer's message; LOOSE if above 1e-5
and at most 1e-3; CAPPED at 10000 iterations; ABNORMAL at any other stop with the gate above 1e-3; CUT at the cap of
the stage (the deadline argument) or at the launcher's stop flag, read every 25 iterations, the state saved first.

Printed: e_sym (m5_63_s_reads.esym) of the seed and every 100 iterations; U and the energy per unit length (the
trapezoid over the planes of the slab |x| <= 6, end planes at half weight, over 12). The reads of an ended row are
made by m5_63_s_report.py from its end field.

    --row NAME --deadline EPOCH    run (or resume) one row of S.6
    --list                         the rows
    --time N DELTA                 one evaluation of U and its gradient on N^3 (a timing, on the untilted K line)
    --smoke                        a few iterations on a small grid at delta 0.4 (output discarded)
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m5_42_eq42 as Q  # noqa: E402
import m5_62_e_run as RUN  # noqa: E402
import m5_63_s_reads as RD3  # noqa: E402
import m5_63_s_seeds as S  # noqa: E402

L1 = 0.03
H = 12.0
CAP = 10000
GATE_CONVERGED = 1e-5
GATE_LOOSE = 1e-3
WORK = Path(os.environ.get("M563S_WORK", str(HERE.parent / "checkpoints" / "m5_63" / "s")))
ROWS_DIR = WORK / "rows"


def tag_h(h):
    return {0.5: "050", 0.375: "0375", 0.3: "030", 0.25: "025"}[h]


def build_rows():
    """In the queue order of S.8: delta 0.5 (rows T), then delta 0.32 (rows R, then rows T)."""
    R = {}
    for h in (0.5, 0.375):
        for sz, eps in (("a", 0.1), ("b", 0.3)):
            R[f"T-J50-{tag_h(h)}-{sz}"] = dict(kind="T", cls="J", delta=0.5, h=h, eps=eps)
    for h in (0.3, 0.25):
        for c in "JK":
            R[f"R-{c}32-{tag_h(h)}"] = dict(kind="R", cls=c, delta=0.32, h=h, eps=0.0)
    for h in (0.3, 0.25):
        for sz, eps in (("a", 0.1), ("b", 0.3)):
            R[f"T-J32-{tag_h(h)}-{sz}"] = dict(kind="T", cls="J", delta=0.32, h=h, eps=eps)
    return R


ROWS = build_rows()
# the rows at delta 0.5 that are not rerun: the stored end fields of part E of M5.62 (read-only inputs)
STORED = {"R-J50-050": "R-J50-050", "R-J50-0375": "R-J50-0375", "R-K50-050": "R-K50-050", "R-K50-0375": "R-K50-0375"}
STORED_DIR = HERE.parent / "checkpoints" / "m5_62" / "e" / "rows"


def n_of(h):
    return int(round(2 * H / h)) + 1


def energy_line(mod, m6):
    """U (h^3 sum of the density), the slab |x| <= 6 at full weight, and the energy per unit length by the trapezoid."""
    u = np.zeros(m6.shape[:3])
    RUN.udens(np.ascontiguousarray(m6), mod.wts, mod.h, mod.L1, mod.kappa, mod.v, mod.ck[0], mod.ck[1], mod.ck[2], Q.IDX, u)
    per_plane = u.sum((1, 2)) * mod.h ** 3
    sl = np.abs(mod.x) <= 6.0 + 1e-9
    w = np.where(sl, 1.0, 0.0)
    ends = np.where(sl)[0][[0, -1]]
    w[ends] = 0.5
    return dict(U_density_sum=float(per_plane.sum()), U_slab_full=float(per_plane[sl].sum()), per_length=float((w * per_plane).sum() / 12.0))


def write_end(name, d):
    ROWS_DIR.mkdir(parents=True, exist_ok=True)
    (ROWS_DIR / f"{name}.end.json").write_text(json.dumps(RD3.jsonable(d), indent=1) + "\n")


def read_end(name):
    f = ROWS_DIR / f"{name}.end.json"
    return json.loads(f.read_text()) if f.exists() else None


def end_word(cut, it, gate):
    if cut == "cap" or it >= CAP:
        return "CAPPED"
    if gate <= GATE_CONVERGED:
        return "CONVERGED"
    if gate <= GATE_LOOSE:
        return "LOOSE"
    return "ABNORMAL"


def run_row(name, spec, deadline, log, work=None, cap=CAP, delta=None, N=None):
    delta = spec["delta"] if delta is None else delta
    h = spec["h"]
    N = n_of(h) if N is None else N
    half = H if N == n_of(h) else (N - 1) * h / 2
    mod = Q.Model(N, half, delta=delta, L1=L1)
    x = mod.x
    assert np.allclose(x, S.grid(h, half)), "the grid of the model differs from the grid of the seeds"
    work = ROWS_DIR / name if work is None else work
    work.mkdir(parents=True, exist_ok=True)
    st_f = work / "state.json"
    st = json.loads(st_f.read_text()) if st_f.exists() else dict(iteration=0, resumes=[], nfev=0)
    if time.time() >= deadline and st["iteration"] == 0:
        return dict(row=name, end="CUT", iteration=0, reason="not started before the cap of the stage")
    seed = S.row_seed(x, delta, spec["cls"], spec["eps"])
    if "esym_seed" not in st:
        p0 = mod.evaluate(seed, 0.0, need_grad=True, need_I=False)
        st.update(esym_seed=RD3.esym(seed), U_seed=float(p0["U"]), gate_seed=float(np.abs(p0["grad"]).max() / h ** 3))
        st_f.write_text(json.dumps(st))
    log(f"seed: U {st['U_seed']:.8f} e_sym {st['esym_seed']:.6e} gate {st['gate_seed']:.3e} (N {N}, delta {delta}, eps {spec['eps']})")
    x0 = seed.reshape(-1).copy()
    if st["iteration"] > 0 and (work / "ckpt.npz").exists():
        x0 = np.load(work / "ckpt.npz", allow_pickle=False)["m6"].reshape(-1)
        st["resumes"].append(st["iteration"])
        log(f"resumes at it {st['iteration']} with a fresh optimizer memory")
    box = dict(it=st["iteration"], nfev=0, cut=None, last=time.time(), t0=time.time())
    guard = RUN.power_guard(log)
    esym_log = st.get("esym_log", [])

    def fun(z):
        p = mod.evaluate(z, 0.0, need_grad=True, need_I=False)
        box["nfev"] += 1
        box["U"] = p["U"]
        return p["U"], p["grad"].ravel()

    def save(z):
        np.savez(work / "ckpt.npz", m6=np.asarray(z).reshape(mod.shape6))
        st_f.write_text(json.dumps(dict(st, iteration=box["it"], nfev=st["nfev"] + box["nfev"], esym_log=esym_log)))

    def cb(z, *args):
        box["it"] += 1
        it = box["it"]
        if it % 100 == 0:
            e = RD3.esym(np.asarray(z).reshape(mod.shape6))
            esym_log.append([it, e, box.get("U")])
            log(f"it {it} U {box.get('U'):.10f} e_sym {e:.6e} evaluations {st['nfev'] + box['nfev']}")
        if it % 25 == 0:
            if time.time() - box["last"] > 600 or it % 500 == 0:
                save(z)
                box["last"] = time.time()
            if time.time() >= deadline:
                save(z)
                box["cut"] = "deadline"
                raise StopIteration
            if RUN.stop_raised():
                save(z)
                box["cut"] = "stop"
                raise StopIteration
            if guard is not None:
                try:
                    if guard.wrap_up():
                        save(z)
                        box["cut"] = "power"
                        raise StopIteration
                except StopIteration:
                    raise
                except Exception:  # noqa: BLE001
                    pass
        if it >= cap:
            box["x"] = np.asarray(z).copy()
            box["cut"] = "cap"
            raise StopIteration

    left = cap - box["it"]
    res = minimize(fun, x0, jac=True, method="L-BFGS-B", callback=cb,
                   options=dict(maxiter=max(left, 1), maxfun=20 * cap, ftol=1e-15, gtol=0.0, maxcor=20))
    if box["cut"] == "power":
        log("power warning: state saved, exit 75")
        sys.exit(75)
    if box["cut"] in ("deadline", "stop"):
        why = "the cap of the stage" if box["cut"] == "deadline" else "the stop flag of the launcher"
        log(f"CUT at {why}, it {box['it']}")
        return dict(row=name, end="CUT", iteration=box["it"], reason=why, esym_log=esym_log, esym_seed=st["esym_seed"], U_seed=st["U_seed"])
    xe = box.get("x", res.x) if box["cut"] == "cap" else res.x
    m6 = np.asarray(xe).reshape(mod.shape6)
    p = mod.evaluate(m6, 0.0, need_grad=True, need_I=False)
    gate = float(np.abs(p["grad"]).max() / h ** 3)
    it = box["it"]
    end = end_word(box["cut"], it, gate)
    np.savez(work / "end.npz", m6=m6, x=x)
    en = energy_line(mod, m6)
    e_end = RD3.esym(m6)
    d = dict(row=name, spec=spec, N=N, end=end, iteration=it, evaluations=st["nfev"] + box["nfev"], message=str(res.message), gate=gate,
             resumes=st["resumes"], U=float(p["U"]), energy=en, U_seed=st["U_seed"], gate_seed=st["gate_seed"], esym_seed=st["esym_seed"],
             esym_end=e_end, esym_log=esym_log, end_file=str(work.relative_to(WORK.parent.parent.parent)) + "/end.npz")
    log(f"END {end} it {it} gate {gate:.3e} U {p['U']:.10f} per length {en['per_length']:.8f} e_sym {e_end:.6e} message {res.message}")
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--row")
    ap.add_argument("--deadline", type=float)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--time", nargs=2, type=float)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.list:
        for k, v in ROWS.items():
            print(k, v, "N", n_of(v["h"]))
        return
    if a.time:
        N, delta = int(a.time[0]), a.time[1]
        mod = Q.Model(N, H, delta=delta, L1=L1)
        import m5_62_e_seeds as SD
        m6 = SD.grid_m6(mod.x, lambda X, Y, Z: S.line_x(X, Y, Z, delta, "K", 0.7, (0.2, 0.1)))
        mod.evaluate(m6, 0.0, need_grad=True, need_I=False)
        t0 = time.time()
        for _ in range(3):
            mod.evaluate(m6, 0.0, need_grad=True, need_I=False)
        print("N", N, "seconds per evaluation %.3f" % ((time.time() - t0) / 3))
        return
    if a.smoke:
        work = WORK / "smoke" / "row"
        log = RUN.make_logger(work / "log.txt")
        d = run_row("smoke", dict(kind="T", cls="J", delta=0.4, h=0.5, eps=0.3), time.time() + 600, log, work=work, cap=60, delta=0.4, N=25)
        (work / "end.json").write_text(json.dumps(RD3.jsonable(d), indent=1) + "\n")
        print("smoke end", d["end"], d.get("iteration"), d.get("gate"))
        return
    if a.row:
        name = a.row
        assert a.deadline is not None, "--deadline EPOCH is required"
        spec = ROWS[name]
        e = read_end(name)
        if e is not None and e.get("end") in ("CONVERGED", "LOOSE", "CAPPED", "ABNORMAL", "CUT"):
            print("already ended:", e["end"])
            return
        log = RUN.make_logger(ROWS_DIR / name / "log.txt")
        log(f"starts {name} {json.dumps(spec)} deadline {a.deadline:.0f}")
        d = run_row(name, spec, a.deadline, log)
        write_end(name, d)
        return
    ap.print_help()


if __name__ == "__main__":
    main()
