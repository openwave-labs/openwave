"""M5.63 stage S at delta = 0.4 (plan sections S40.2, S40.3, S40.4, S40.9, S40.10 of m5_63_task_details.md): the
rows, one row per process, single thread; the continuation of S40.3; the isometric step of S40.4; control CR; the
optional part.

The action and the seeds are those of stage S, unchanged (m5_42_eq42.Model at J = 0, L1 = 0.03, kappa = v = 1,
c_k = 1 + delta^k, half-width 12, N = 2H / h + 1, the outer shell held at the untilted analytic line;
m5_63_s_seeds.row_seed). The gate is max |dU/dm| / h^3 on the six-component gradient, at every stop.

The continuation (S40.3):
    segment 1   L-BFGS-B over the free nodes, memory 20, ftol 1e-15, gtol 0, from the seed (stage S's optimizer)
    a stop      any end of a segment other than the iteration cap and a cut
    at a stop   gate <= 1e-5: the row ends CONVERGED; above it, a restart while restarts remain
    a restart   from the last iterate of the stopped segment, bit for bit, with a fresh memory; L-BFGS-B, memory 20,
                ftol 0, gtol 1e-6 h^3; at most three; a restart that makes no iteration ends the continuation
    the cap     10000 iterations in total over the segments; CAPPED wins over CONVERGED
    LOOSE       the continuation ended with the gate above 1e-5 and at most 1e-3; ABNORMAL above 1e-3
    CUT         the wall cap (--deadline) or the launcher's stop flag, the state saved
At the stop of every segment: reader (k) on the five planes (pieces per plane, their classes, the core cluster's
centroid) and U. A restart after which the pieces per plane or their classes differ from those at the stop before it,
or the core cluster's centroid moved by more than 0.5 in any plane, is flagged RESTART MOVED.

The isometric step (S40.4), for the rows R-J40-*-S: the optimizer's variables are
    u = (m11, m22, m33, sqrt2 m12, sqrt2 m13, sqrt2 m23),   ||u||^2 = ||M||_F^2,
so a gradient step changes M by -alpha dU/dM; its gtol is read on the gradient in u, its gate on the six-component
gradient. The stored order of the six components is (m11, m12, m13, m22, m23, m33).

    --row NAME --deadline EPOCH        run (or resume) one row of S40.2
    --continue NAME --deadline EPOCH   the optional part: continue the stopped end of stage S row NAME (S40.10)
    --selftest-cr --out FILE           control CR: the toy chains at delta 0.2 (the only mode with test settings)
    --list                             the rows
    --time N                           one evaluation of U and its gradient on N^3 at delta 0.2 (a timing)
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m5_42_eq42 as Q  # noqa: E402
import m5_62_e_run as RUN  # noqa: E402
import m5_63_s40_reads as R40  # noqa: E402
import m5_63_s_reads as RD3  # noqa: E402
import m5_63_s_run as RUN3  # noqa: E402
import m5_63_s_seeds as S  # noqa: E402

L1 = 0.03
H = 12.0
CAP = 10000
GATE_CONVERGED = 1e-5
GATE_LOOSE = 1e-3
MAX_RESTARTS = 3
SEG1 = dict(method="L-BFGS-B", maxcor=20, ftol=1e-15, gtol=0.0)
RESEARCH = HERE.parent
WORK = Path(os.environ.get("M563S40_WORK", str(RESEARCH / "checkpoints" / "m5_63" / "s40")))
ROWS_DIR = WORK / "rows"
CONT_DIR = WORK / "cont"
STAGE_S_ROWS = RUN3.ROWS_DIR  # read-only: the ends of stage S (the optional part)
SCALE = np.array([1.0, np.sqrt(2.0), np.sqrt(2.0), 1.0, np.sqrt(2.0), 1.0])
CONT_ROWS = ("T-J50-0375-b", "R-J32-030", "R-J32-025", "T-J32-030-a", "T-J32-030-b", "T-J32-025-a", "T-J32-025-b")


def restart_settings(h):
    return dict(method="L-BFGS-B", maxcor=20, ftol=0.0, gtol=1e-6 * h ** 3)


def build_rows():
    """In the queue order of S40.9."""
    R = {}
    for h in (0.3, 0.25):
        t = RUN3.tag_h(h)
        R[f"R-K40-{t}"] = dict(kind="R", cls="K", delta=0.4, h=h, eps=0.0, step="six")
        R[f"R-J40-{t}"] = dict(kind="R", cls="J", delta=0.4, h=h, eps=0.0, step="six")
        R[f"R-J40-{t}-S"] = dict(kind="R", cls="J", delta=0.4, h=h, eps=0.0, step="iso")
    for h in (0.3, 0.25):
        for sz, eps in (("a", 0.1), ("b", 0.3)):
            R[f"T-J40-{RUN3.tag_h(h)}-{sz}"] = dict(kind="T", cls="J", delta=0.4, h=h, eps=eps, step="six")
    for h in (0.3, 0.25):
        R[f"R-I40-{RUN3.tag_h(h)}"] = dict(kind="R", cls="I", delta=0.4, h=h, eps=0.0, step="six")
    return R


ROWS = build_rows()


def n_of(h, half=H):
    return int(round(2 * half / h)) + 1


def end_word_stop(gate):
    """S40.3 at a stop: CONVERGED, or None (a restart while restarts remain)."""
    return "CONVERGED" if gate <= GATE_CONVERGED else None


def end_word_final(gate):
    """S40.3 when the continuation has ended above the gate."""
    return "LOOSE" if gate <= GATE_LOOSE else "ABNORMAL"


def s4_word(gate, capped=False):
    """Stage S's end word (S.4) of a segment's stop, printed for comparison with stage S."""
    if capped:
        return "CAPPED"
    return "CONVERGED" if gate <= GATE_CONVERGED else ("LOOSE" if gate <= GATE_LOOSE else "ABNORMAL")


def is_rel_reduction(msg):
    m = str(msg).upper()
    return "RELATIVE REDUCTION" in m or "REL_REDUCTION" in m


def is_gtol(msg):
    return "PROJECTED GRADIENT" in str(msg).upper() or "PGTOL" in str(msg).upper()


# ----------------------------------------------------------------------------- the continuation

def run_cont(name, spec, deadline, log, work, seed6, x, prior=None, test=None):
    """Run (or resume) one row under S40.3. seed6: the start field (the seed, or for the optional part the stored end
    of stage S). prior: for the optional part, segment 1 as stage S ran it (its iterations, message, gate). test: the
    test-only settings of control CR (refused elsewhere)."""
    if test is not None:
        assert test.get("mode") == "selftest-cr", "test-only settings are accepted by --selftest-cr only"
    test = test or {}
    delta, h = spec["delta"], spec["h"]
    N = len(x)
    half = float(x[-1])
    mod = Q.Model(N, half, delta=delta, L1=L1)
    assert np.allclose(mod.x, x), "the grid of the model differs from the grid of the seeds"
    iso = spec.get("step") == "iso"
    scale = SCALE if iso else np.ones(6)
    cap = int(test.get("cap", CAP))
    wdelta = test.get("wdelta", delta)
    work.mkdir(parents=True, exist_ok=True)
    st_f = work / "state.json"
    st = json.loads(st_f.read_text()) if st_f.exists() else None
    z_seed = (np.asarray(seed6, float) * scale).reshape(-1) if iso else np.asarray(seed6, float).reshape(-1).copy()

    def m6_of(z):
        z = np.asarray(z, float).reshape(mod.shape6)
        return z / scale if iso else z

    def evaluate(z):
        p = mod.evaluate(m6_of(z), 0.0, need_grad=True, need_I=False)
        return p

    if st is None:
        p0 = evaluate(z_seed)
        st = dict(row=name, spec=spec, N=N, iteration=0, nfev=0, segments=[], resumes=[], esym_log=[], current=None,
                  U_seed=float(p0["U"]), gate_seed=float(np.abs(p0["grad"]).max() / h ** 3), esym_seed=RD3.esym(seed6),
                  test={k: v for k, v in test.items()} or None)
        if prior is not None:
            # segment 1 is stage S's own run; its stop is the stored end (seed6), read here
            r0 = R40.stop_reads(np.asarray(seed6, float), x, delta, wdelta)
            st["segments"].append(dict(k=1, kind="segment 1 (stage S)", settings=dict(SEG1), start_iteration=0,
                                       end_iteration=int(prior["iteration"]), iterations=int(prior["iteration"]),
                                       message=prior["message"], gate=st["gate_seed"],
                                       gate_stage_s=prior.get("gate"), U_stop=float(p0["U"]), U_first=None, reads=r0,
                                       s4_word=s4_word(st["gate_seed"])))
            st["iteration"] = int(prior["iteration"])
            np.savez(work / "stop.npz", z=z_seed, k=1)
        st_f.write_text(json.dumps(RD3.jsonable(st)))
    if time.time() >= deadline and st["iteration"] == 0 and not st["segments"]:
        return dict(row=name, end="CUT", iteration=0, reason="not started before the cap of the stage")
    log(f"seed: U {st['U_seed']:.10f} e_sym {st['esym_seed']:.6e} gate {st['gate_seed']:.3e} (N {N}, delta {delta}, eps {spec.get('eps')}, step {spec.get('step', 'six')})")
    guard = RUN.power_guard(log) if not test else None
    esym_log = st["esym_log"]

    def save_state():
        st_f.write_text(json.dumps(RD3.jsonable(st)))

    def classify(gate, msg, k, iters):
        """The decision at a stop: ('end', word) or ('restart', None). The failing input of CR reads the word from
        the message (test only)."""
        if test.get("classifier") == "message":
            if is_gtol(msg):
                return "end", "CONVERGED"
            if "ABNORMAL" in str(msg).upper():
                return "end", "ABNORMAL"
            if k - 1 >= MAX_RESTARTS or (k > 1 and iters == 0):
                return "end", end_word_final(gate)
            return "restart", None
        w = end_word_stop(gate)
        if w is not None:
            return "end", w
        if k > 1 and iters == 0:
            return "end", end_word_final(gate)
        if k - 1 >= MAX_RESTARTS:
            return "end", end_word_final(gate)
        return "restart", None

    end = None
    while end is None:
        cur = st["current"]
        if cur is None:
            k = len(st["segments"]) + 1
            settings = dict(SEG1) if k == 1 else restart_settings(h)
            if k == 1:
                if "seg1_ftol" in test:
                    settings["ftol"] = test["seg1_ftol"]
                if "seg1_maxiter" in test:
                    settings["maxiter"] = test["seg1_maxiter"]
            cur = dict(k=k, settings=settings, start_iteration=st["iteration"], U_first=None)
            st["current"] = cur
            save_state()
            if k > 1:
                log(f"restart {k - 1} at it {st['iteration']} from the last iterate, fresh memory, settings {json.dumps(settings)}")
        k = cur["k"]
        settings = cur["settings"]
        flip = bool(test.get("flip_all")) or (bool(test.get("flip_restarts")) and k > 1)
        # the start of this segment
        z0 = None
        resumed = False
        if (work / "ckpt.npz").exists():
            c = np.load(work / "ckpt.npz", allow_pickle=False)
            if int(c["k"]) == k and int(c["it"]) > cur["start_iteration"]:
                z0 = np.asarray(c["z"], float).reshape(-1)
                resumed = True
                st["iteration"] = int(c["it"])
                st["resumes"].append(dict(k=k, iteration=int(c["it"])))
                log(f"resumes segment {k} at it {st['iteration']} with a fresh optimizer memory (a resume, not a restart)")
        if z0 is None:
            st["iteration"] = cur["start_iteration"]
            if k == 1:
                z0 = z_seed.copy()
            elif test.get("restart_from") == "seed":
                z0 = z_seed.copy()
            else:
                z0 = np.asarray(np.load(work / "stop.npz", allow_pickle=False)["z"], float).reshape(-1)
        if st["iteration"] >= cap:
            # nothing left of the cap for this segment
            box = dict(it=st["iteration"], nfev=0, cut="cap", x=z0, first_U=None)
            res = None
        else:
            box = dict(it=st["iteration"], nfev=0, cut=None, last=time.time(), first_U=None)

            def fun(z):
                p = evaluate(z)
                box["nfev"] += 1
                if box["first_U"] is None:
                    box["first_U"] = float(p["U"])
                box["U"] = p["U"]
                g = (p["grad"] / scale) if iso else p["grad"]
                if flip:
                    g = -g
                return p["U"], g.ravel()

            def save(z):
                np.savez(work / "ckpt.npz", z=np.asarray(z), k=k, it=box["it"])
                st["nfev"] = st.get("nfev", 0)
                save_state()

            def cb(z, *args):
                box["it"] += 1
                it = box["it"]
                st["iteration"] = it
                if it % 100 == 0:
                    e = RD3.esym(m6_of(z))
                    esym_log.append([it, e, box.get("U")])
                    log(f"it {it} U {box.get('U'):.10f} e_sym {e:.6e} segment {k}")
                if it % 25 == 0:
                    if time.time() - box["last"] > 600 or it % 500 == 0:
                        save(z)
                        box["last"] = time.time()
                    past = time.time() >= deadline or ("deadline_iter" in test and it >= test["deadline_iter"])
                    if past:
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

            left = cap - st["iteration"]
            maxiter = min(left, int(settings.get("maxiter", left)))
            res = minimize(fun, z0, jac=True, method="L-BFGS-B", callback=cb,
                           options=dict(maxiter=max(maxiter, 1), maxfun=20 * CAP, ftol=settings["ftol"], gtol=settings["gtol"], maxcor=settings["maxcor"]))
            st["nfev"] = st.get("nfev", 0) + box["nfev"]
            if cur.get("U_first") is None and box["first_U"] is not None and not resumed:
                cur["U_first"] = box["first_U"]  # the first U of the segment from its start field (not of a resume)
        if box["cut"] == "power":
            save_state()
            log("power warning: state saved, exit 75")
            sys.exit(75)
        if box["cut"] in ("deadline", "stop"):
            why = "the cap of the stage" if box["cut"] == "deadline" else "the stop flag of the launcher"
            st["iteration"] = box["it"]
            save_state()
            log(f"CUT at {why}, it {box['it']}, segment {k}")
            return dict(row=name, end="CUT", iteration=box["it"], reason=why, segments=st["segments"], current=cur,
                        esym_log=esym_log, esym_seed=st["esym_seed"], U_seed=st["U_seed"], test=st.get("test"))
        if box["cut"] == "cap":
            ze = np.asarray(box["x"], float).reshape(-1)
            p = evaluate(ze)
            gate = float(np.abs(p["grad"]).max() / h ** 3)
            seg = dict(k=k, kind="segment 1" if k == 1 else f"restart {k - 1}", settings=settings, start_iteration=cur["start_iteration"],
                       end_iteration=box["it"], iterations=box["it"] - cur["start_iteration"], message="the iteration cap",
                       gate=gate, U_stop=float(p["U"]), U_first=cur.get("U_first"), reads=None, s4_word="CAPPED", cap=True)
            st["segments"].append(seg)
            st["current"] = None
            st["iteration"] = box["it"]
            end, z_end = "CAPPED", ze
            log(f"segment {k} reached the cap at it {box['it']}: gate {gate:.3e}")
            break
        # a stop
        zs = np.asarray(res.x, float).reshape(-1)
        p = evaluate(zs)
        gate = float(np.abs(p["grad"]).max() / h ** 3)
        iters = box["it"] - cur["start_iteration"]
        reads = R40.stop_reads(m6_of(zs), x, delta, wdelta)
        seg = dict(k=k, kind="segment 1" if k == 1 else f"restart {k - 1}", settings=settings, start_iteration=cur["start_iteration"],
                   end_iteration=box["it"], iterations=iters, message=str(res.message), gate=gate, U_stop=float(p["U"]),
                   U_first=cur.get("U_first"), reads=reads, s4_word=s4_word(gate))
        if k > 1:
            prev = st["segments"][-1]["reads"]
            seg["restart_moved"] = bool(prev is not None and R40.restart_moved(prev, reads))
            seg["U_first_equals_previous_stop"] = bool(cur.get("U_first") == st["segments"][-1]["U_stop"])
        st["segments"].append(seg)
        st["current"] = None
        st["iteration"] = box["it"]
        np.savez(work / "stop.npz", z=zs, k=k)
        if (work / "ckpt.npz").exists():
            (work / "ckpt.npz").unlink()
        save_state()
        log(f"segment {k} stopped at it {box['it']} ({iters} iterations): gate {gate:.3e} U {p['U']:.12f} message {res.message}"
            + (f" | restart moved: {seg['restart_moved']}" if k > 1 else ""))
        what, word = classify(gate, res.message, k, iters)
        if what == "end":
            end, z_end = word, zs
            break
    # the end
    m6 = m6_of(z_end)
    p = mod.evaluate(m6, 0.0, need_grad=True, need_I=False)
    gate = float(np.abs(p["grad"]).max() / h ** 3)
    np.savez(work / "end.npz", m6=m6, x=x)
    en = RUN3.energy_line(mod, m6)
    e_end = RD3.esym(m6)
    flags = [s["k"] - 1 for s in st["segments"] if s.get("restart_moved")]
    d = dict(row=name, spec=spec, N=N, end=end, iteration=st["iteration"], evaluations=st.get("nfev"), gate=gate,
             message=st["segments"][-1]["message"], segments=st["segments"], restarts=len(st["segments"]) - 1,
             restart_moved=bool(flags), restart_moved_at=flags, resumes=st["resumes"], U=float(p["U"]), energy=en,
             U_seed=st["U_seed"], gate_seed=st["gate_seed"], esym_seed=st["esym_seed"], esym_end=e_end, esym_log=esym_log,
             segment1_s4_word=st["segments"][0]["s4_word"], iterations_sum=int(sum(s["iterations"] for s in st["segments"])),
             test=st.get("test"), end_file=str((work / "end.npz").relative_to(RESEARCH)))
    if iso:
        above = [q for q in esym_log if q[1] > 1e-8]
        d["symmetry"] = "SYMMETRY KEPT" if not above else f"above 1e-8 first at iteration {above[0][0]}"
    log(f"END {end} it {st['iteration']} restarts {d['restarts']} gate {gate:.3e} U {p['U']:.12f} per length {en['per_length']:.10f} "
        f"e_sym {e_end:.6e} restart moved {flags}")
    return d


# ----------------------------------------------------------------------------- the rows and the optional part

def write_end(path, d):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(RD3.jsonable(d), indent=1) + "\n")


def read_end(path):
    return json.loads(path.read_text()) if path.exists() else None


ENDED = ("CONVERGED", "LOOSE", "CAPPED", "ABNORMAL", "CUT")


def do_row(name, deadline):
    spec = ROWS[name]
    ef = ROWS_DIR / f"{name}.end.json"
    e = read_end(ef)
    if e is not None and e.get("end") in ENDED:
        print("already ended:", e["end"])
        return
    work = ROWS_DIR / name
    log = RUN.make_logger(work / "log.txt")
    log(f"starts {name} {json.dumps(spec)} deadline {deadline:.0f}")
    x = S.grid(spec["h"])
    seed = S.row_seed(x, spec["delta"], spec["cls"], spec["eps"])
    d = run_cont(name, spec, deadline, log, work, seed, x)
    write_end(ef, d)


def do_continue(name, deadline):
    assert name in CONT_ROWS, "not a row of S40.10"
    spec = dict(RUN3.ROWS[name], step="six")
    cname = f"C-{name}"
    ef = CONT_DIR / f"{cname}.end.json"
    e = read_end(ef)
    if e is not None and e.get("end") in ENDED:
        print("already ended:", e["end"])
        return
    se = json.loads((STAGE_S_ROWS / f"{name}.end.json").read_text())
    z = np.load(STAGE_S_ROWS / name / "end.npz", allow_pickle=False)
    m6, x = np.array(z["m6"], float), np.array(z["x"], float)
    work = CONT_DIR / cname
    log = RUN.make_logger(work / "log.txt")
    log(f"starts {cname}: the end of stage S row {name} ({se['end']}, it {se['iteration']}, gate {se['gate']:.3e}), deadline {deadline:.0f}")
    prior = dict(iteration=se["iteration"], message=se["message"], gate=se["gate"])
    d = run_cont(cname, spec, deadline, log, work, m6, x, prior=prior)
    d["stage_s"] = dict(end=se["end"], iteration=se["iteration"], gate=se["gate"], U=se["U"], esym_seed=se.get("esym_seed"), U_seed=se.get("U_seed"))
    # the seed's e_sym and U of a continued row are those of stage S's seed (the continuation starts from its end)
    d["esym_seed_stage_s"] = se.get("esym_seed")
    write_end(ef, d)


# ----------------------------------------------------------------------------- control CR

CR_CHAINS = dict(
    a=dict(seg1_ftol=1e-6),
    b=dict(seg1_maxiter=15, cap=40),
    c=dict(seg1_ftol=1e-6, flip_restarts=True),
    d=dict(flip_all=True),
    e=dict(deadline_iter=10),
)


def cr_expected(rec, test, h):
    """An independent replay of S40.3 on the recorded stops of a chain: what each stop should have led to, and the
    end word. Returns (expected end word, list of problems)."""
    cap = int(test.get("cap", CAP))
    probs = []
    segs = rec.get("segments", [])
    want = None
    for i, s in enumerate(segs):
        k = s["k"]
        if k > 1:
            if s.get("U_first") is None or s["U_first"] != segs[i - 1]["U_stop"]:
                probs.append(f"restart {k - 1}: first U {s.get('U_first')!r} differs from the previous stop's {segs[i - 1]['U_stop']!r}")
            rs = restart_settings(h)
            if any(s["settings"].get(q) != rs[q] for q in rs):
                probs.append(f"restart {k - 1}: settings {s['settings']} differ from S40.3")
        if s.get("cap"):
            want = "CAPPED"
            if i != len(segs) - 1:
                probs.append(f"segment {k}: the cap reached but the loop went on")
            break
        if s["end_iteration"] >= cap:
            want = "CAPPED"
            break
        if s["gate"] <= GATE_CONVERGED:
            want = "CONVERGED"
        elif k > 1 and s["iterations"] == 0:
            want = "LOOSE" if s["gate"] <= GATE_LOOSE else "ABNORMAL"
        elif k - 1 >= MAX_RESTARTS:
            want = "LOOSE" if s["gate"] <= GATE_LOOSE else "ABNORMAL"
        else:
            want = None  # a restart
        if want is not None and i != len(segs) - 1:
            probs.append(f"segment {k}: S40.3 ends here ({want}) but the loop restarted")
            break
        if want is None and i == len(segs) - 1 and rec["end"] != "CUT":
            probs.append(f"segment {k}: S40.3 restarts here but the loop ended")
    if rec["end"] == "CUT":
        want = "CUT"
    if rec["end"] != "CUT" and rec.get("iterations_sum") != rec.get("iteration"):
        probs.append(f"iteration count {rec.get('iteration')} differs from the sum over the segments {rec.get('iterations_sum')}")
    if want != rec["end"]:
        probs.append(f"end word {rec['end']} differs from S40.3's {want}")
    return want, probs


def cr_types(rec):
    """The end types of S40.3 a chain exercised."""
    t = set()
    segs = rec.get("segments", [])
    for i, s in enumerate(segs):
        nxt = segs[i + 1] if i + 1 < len(segs) else None
        if nxt is not None and not s.get("cap"):
            if is_rel_reduction(s["message"]):
                t.add("a restart after a relative-reduction stop")
            else:
                t.add("a restart after another stop")
        if s["k"] > 1 and s["iterations"] == 0 and nxt is None and rec["end"] in ("LOOSE", "ABNORMAL"):
            t.add("a restart with no iteration")
    if rec["end"] == "CONVERGED" and len(segs) > 1:
        t.add("CONVERGED at a stop")
    if rec["end"] == "CONVERGED":
        t.add("CONVERGED at a stop")
    if rec["end"] == "CAPPED" and len(segs) > 1:
        t.add("CAPPED across segments")
    if rec["end"] == "ABNORMAL":
        t.add("ABNORMAL")
    if rec["end"] == "LOOSE":
        t.add("LOOSE")
    if rec["end"] == "CUT":
        t.add("CUT")
    return t


CR_TYPES = ("CONVERGED at a stop", "CAPPED across segments", "a restart after a relative-reduction stop", "a restart after another stop",
            "a restart with no iteration", "ABNORMAL", "CUT")


def cr_run(variant, base):
    """Run the five toy chains with an optional failing variant; returns the records and the verdict."""
    delta, h, half = 0.2, 0.5, 4.0
    x = S.grid(h, half)
    assert len(x) == 17
    seed = S.row_seed(x, delta, "J", 0.0)
    out = dict(chains={}, variant=variant)
    seen = set()
    ok = True
    for c, t in CR_CHAINS.items():
        test = dict(t, mode="selftest-cr", wdelta=0.4)
        if variant == "message":
            test["classifier"] = "message"
        if variant == "seed":
            test["restart_from"] = "seed"
        work = base / f"CR-{c}"
        if work.exists():
            shutil.rmtree(work)
        log = RUN.make_logger(base / f"CR-{c}.log")
        spec = dict(kind="toy", cls="J", delta=delta, h=h, eps=0.0, step="six")
        rec = run_cont(f"CR-{c}", spec, time.time() + 3600, log, work, seed, x, test=test)
        if rec["end"] == "CUT":
            st = json.loads((work / "state.json").read_text())
            rec["state_saved"] = bool((work / "ckpt.npz").exists() and st["iteration"] == rec["iteration"])
            rec["iterations_sum"] = rec["iteration"]
        want, probs = cr_expected(rec, test, h)
        if rec["end"] == "CUT" and not rec.get("state_saved"):
            probs.append("CUT without the state saved")
        types = cr_types(rec)
        seen |= types
        ok &= not probs
        out["chains"][c] = dict(test=test, end=rec["end"], expected=want, problems=probs, types=sorted(types), iteration=rec.get("iteration"),
                                segments=[dict(k=s["k"], kind=s["kind"], iterations=s["iterations"], end_iteration=s["end_iteration"], message=s["message"],
                                               gate=s["gate"], U_stop=s["U_stop"], U_first=s.get("U_first"), settings=s["settings"],
                                               restart_moved=s.get("restart_moved")) for s in rec.get("segments", [])])
    missing = [q for q in CR_TYPES if q not in seen]
    out.update(types_seen=sorted(seen), types_missing=missing, passed=bool(ok and not missing))
    return out


def selftest_cr(out):
    base = WORK / "controls" / "cr"
    base.mkdir(parents=True, exist_ok=True)
    res = dict(note="toy chains of control CR: the analytic J line at delta 0.2, half-width 4, spacing 0.5 (N 17); test-only settings named per chain")
    t0 = time.time()
    res["CR"] = cr_run(None, base / "real")
    print("CR", "met" if res["CR"]["passed"] else "NOT MET", res["CR"]["types_missing"], "%.1f s" % (time.time() - t0), flush=True)
    for v in ("message", "seed"):
        r = cr_run(v, base / f"failing_{v}")
        res[f"failing_{v}"] = r
        print("failing", v, "fails" if not r["passed"] else "DOES NOT FAIL", flush=True)
    res["summary"] = dict(passed=res["CR"]["passed"], failing_message_fails=not res["failing_message"]["passed"],
                          failing_seed_fails=not res["failing_seed"]["passed"])
    Path(out).write_text(json.dumps(RD3.jsonable(res), indent=1) + "\n")
    print(json.dumps(res["summary"]))


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--row")
    ap.add_argument("--continue", dest="cont")
    ap.add_argument("--deadline", type=float)
    ap.add_argument("--selftest-cr", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--time", type=int)
    a = ap.parse_args()
    if a.list:
        for k, v in ROWS.items():
            print(k, v, "N", n_of(v["h"]))
        return
    if a.time:
        N = a.time
        h = 2 * H / (N - 1)
        mod = Q.Model(N, H, delta=0.2, L1=L1)  # a timing only: delta 0.2, no field at delta 0.4 (S40.8)
        import m5_62_e_seeds as SD
        m6 = SD.grid_m6(mod.x, lambda X, Y, Z: S.line_x(X, Y, Z, 0.2, "K", 0.7, (0.2, 0.1)))
        mod.evaluate(m6, 0.0, need_grad=True, need_I=False)
        t0 = time.time()
        for _ in range(3):
            mod.evaluate(m6, 0.0, need_grad=True, need_I=False)
        print("N", N, "h", h, "seconds per evaluation %.3f" % ((time.time() - t0) / 3))
        return
    if a.selftest_cr:
        assert a.out, "--out FILE"
        selftest_cr(a.out)
        return
    if a.row:
        assert a.deadline is not None, "--deadline EPOCH is required"
        do_row(a.row, a.deadline)
        return
    if a.cont:
        assert a.deadline is not None, "--deadline EPOCH is required"
        do_continue(a.cont, a.deadline)
        return
    ap.print_help()


if __name__ == "__main__":
    main()
