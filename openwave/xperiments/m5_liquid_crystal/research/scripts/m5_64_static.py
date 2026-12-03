"""M5.64 stage S (section 5 of m5_64_task_details.md): the 18 static rows, one row per process, single thread; the
continuation and the repeat test; the reads every 10 iterations and at every stop; controls C4 (the stencil), C5 (the
gradient), C6 (the end rule) and C9 (the pin, amendment A3).

The rows: H48, H72, H96 (spectrum frozen, a quaternion per node); S<K>-<N> for K = 150 (N = 48, 72, 96) and K = 300,
500, 1000 (N = 48, 72, 96, 144) on equations (1) and (2) over the six components (m5_64_energy). Half-width 6, faces
held at the vacuum, the seed of section 5 (m5_64_energy.seed_m6 / seed_q).

The continuation (the mechanics of M5.63 S40.3, unchanged):
    segment 1   L-BFGS-B, memory 20, ftol 1e-15, gtol 0, from the seed
    a stop      any end of a segment other than the iteration cap and a cut
    at a stop   G = max |dE/dm| / h^3 <= 1e-5: CONVERGED; above it, a restart while restarts remain
    a restart   from the last iterate, fresh memory, ftol 0, gtol 1e-6 h^3; at most three; a restart with no iteration
                ends the continuation
    the cap     10000 iterations at N <= 96, 15000 at 144, over the segments; CAPPED wins over CONVERGED
    the band    ended with 1e-5 < G <= 1e-3: the repeat test decides SETTLED (passed) or LOOSE (failed); above 1e-3
                ABNORMAL
    CUT         the wall cap (--deadline) or the launcher's stop flag (M5_64_STOP_FLAG), the state saved
The repeat test: from the end plus 1e-4 times a standard normal field (generator seeded 6402) on every interior
component (on the hard rows on q, then normalized), a second continuation under the same rule capped at 2000
iterations; passed if |E2 - E1| <= 1e-9 |E1|, the same B read, h_min within 1e-4, the energy centroid within 0.05 h, and
no narrow slip signal, top-gap closure or J or K plaquette at the second end unless the first end had one of that kind
(the exempt class I plaquettes are printed, not tested). The word SETTLED is given only once control C6 is met.

    --row NAME --deadline EPOCH       run (or resume) one row; end file rows/NAME.end.json
    --c6 --deadline EPOCH             control C6 on the end of H48 (after H48 has ended)
    --selftest C4,C5,C9 --out FILE    controls C4, C5, C9 with their failing inputs
    --time N --kind soft|hard         one evaluation and one read on N^3 (a timing, on a field that is not a row)
    --list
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
import m5_64_energy as EN  # noqa: E402
import m5_64_reads as RD  # noqa: E402

GATE_CONVERGED = 1e-5
GATE_LOOSE = 1e-3
MAX_RESTARTS = 3
SEG1 = dict(maxcor=20, ftol=1e-15, gtol=0.0)
REPEAT_SEED = 6402
REPEAT_AMP = 1e-4
REPEAT_CAP = 2000
READ_EVERY = 10
WORK = RD.WORK
ROWS_DIR = WORK / "rows"


def restart_settings(h):
    return dict(maxcor=20, ftol=0.0, gtol=1e-6 * h ** 3)


def build_rows():
    R = {}
    for N in (48, 72, 96):
        R[f"H{N}"] = dict(kind="hard", K=None, N=N)
    for K in (150, 300, 500, 1000):
        for N in ((48, 72, 96) if K == 150 else (48, 72, 96, 144)):
            R[f"S{K}-{N}"] = dict(kind="soft", K=K, N=N)
    for v in R.values():
        v["cap"] = 15000 if v["N"] == 144 else 10000
    return R


ROWS = build_rows()


def stop_raised():
    flag = os.environ.get("M5_64_STOP_FLAG")
    return bool(flag and os.path.exists(flag))


def power_guard(log):
    try:
        sys.path.insert(0, os.path.expanduser("~/Library/Application Support/UPSSentinel"))
        import ups_guard
        ups_guard.register()
        return ups_guard
    except Exception as e:  # noqa: BLE001
        log(f"no power guard: {e}")
        return None


def make_logger(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    f = open(path, "a")

    def log(msg):
        line = f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        f.write(line + "\n")
        f.flush()
    return log


class Row:
    """The model, its variable and its reads for one row."""

    def __init__(self, spec):
        self.spec = spec
        self.N = spec["N"]
        if spec["kind"] == "hard":
            self.mod = EN.Hard(self.N)
            self.K = None
        else:
            self.mod = EN.Soft(self.N, spec["K"])
            self.K = float(spec["K"])
        self.x, self.h = self.mod.x, self.mod.h
        self.shape = self.mod.shape

    def seed(self):
        return (EN.seed_q(self.N) if self.spec["kind"] == "hard" else EN.seed_m6(self.N)).reshape(-1)

    def M_of(self, z):
        z = np.asarray(z, float).reshape(self.shape)
        return self.mod.M_of(z) if self.spec["kind"] == "hard" else EN.from6(z)

    def evaluate(self, z, need_grad=True):
        return self.mod.evaluate(z, need_grad)

    def gate(self, z):
        p = self.evaluate(z)
        return float(np.abs(p["grad"]).max() / self.h ** 3), p

    def read(self, z, it, kind):
        r = RD.read_state(self.M_of(z), self.x, K=self.K)
        r.update(iteration=int(it), kind=kind)
        if self.spec["kind"] == "hard":
            e24 = r["texture"]["U2"] + r["texture"]["U4"]
            r["floor_broken"] = bool(r["B"] == 1 and e24 < EN.FLOOR)
        return r

    def perturbed(self, z, seed, amp):
        z = np.asarray(z, float).reshape(self.shape).copy()
        rng = np.random.default_rng(seed)
        N = self.N
        z[1:-1, 1:-1, 1:-1] += amp * rng.standard_normal((N - 2, N - 2, N - 2, self.shape[-1]))
        if self.spec["kind"] == "hard":
            z /= np.linalg.norm(z, axis=-1, keepdims=True)
        return z.reshape(-1)


def lean_read(r):
    keep = ("iteration", "kind", "B", "hopf", "hopf_int", "hopf_valid", "degree", "degree_valid", "closure", "closure_robust",
            "top_closed_nodes", "closure_plaquettes", "slip_narrow", "slip_wide", "slip_narrow_plaquettes", "slip_narrow_links",
            "slip_wide_plaquettes", "slip_wide_links", "exempt_I", "amb_e1", "amb_other", "min_margin", "counts", "jk_plaquettes",
            "lower_closure", "lower_closure_robust", "lower_closed_nodes", "lower_closure_plaquettes", "closure_point",
            "closure_point_h", "rho_t", "rho_t_spacings", "closed_set", "loop_radius", "line_length", "texture", "floor_broken",
            "E_model", "gate")
    return RD.jsonable({k: r[k] for k in keep if k in r})


def run_cont(row, z_start, cap, work, deadline, log, guard, reads_on=True, snaps=True):
    """The continuation from z_start (resumable from work/). Returns a dict with the end word of the continuation
    (CONVERGED, CAPPED, BAND, ABNORMAL, CUT), the end iterate's file and the segments."""
    work.mkdir(parents=True, exist_ok=True)
    st_f = work / "state.json"
    hist_f = work / "history.jsonl"
    st = json.loads(st_f.read_text()) if st_f.exists() else None
    h = row.h

    def save_state():
        tmp = st_f.with_suffix(".tmp")
        tmp.write_text(json.dumps(RD.jsonable(st)))
        os.replace(tmp, st_f)

    def add_read(r):
        d = lean_read(r)
        d["wall"] = time.time()
        with open(hist_f, "a") as f:
            f.write(json.dumps(d) + "\n")

    def snap(z, tag):
        if snaps and not (work / f"snap_{tag}.npz").exists():
            np.savez(work / f"snap_{tag}.npz", M=row.M_of(z), x=row.x, iteration=st["iteration"])
            st.setdefault("snaps", {})[tag] = int(st["iteration"])

    def watch(r, z):
        """Field snapshots at the first closure, the first narrow slip signal and the first read with B other than 1."""
        if r["closure"]:
            snap(z, "first_closure")
        if r["slip_narrow"] > 0:
            snap(z, "first_slip")
        if r["B"] != 1:
            snap(z, "first_B_not_1")

    if st is None:
        p0 = row.evaluate(z_start)
        st = dict(iteration=0, nfev=0, segments=[], resumes=[], current=None, E_start=float(p0["E"]),
                  gate_start=float(np.abs(p0["grad"]).max() / h ** 3), reads=0)
        if hist_f.exists():
            hist_f.unlink()
        save_state()
        if reads_on:
            r = row.read(z_start, 0, "start")
            r["E_model"] = float(p0["E"])
            add_read(r)
            watch(r, z_start)
            st["reads"] = 1
            save_state()
            log(f"start read: B {r['B']} H {r['hopf']} closure {r['closure']} narrow {r['slip_narrow']} E {p0['E']:.8f}")
    else:
        # resume: keep the reads up to the checkpoint's iteration
        ck = work / "ckpt.npz"
        cur0 = st["current"]
        if cur0 is None:
            it_ck = st["iteration"]
        else:
            it_ck = cur0["start_iteration"]
            if ck.exists():
                c = np.load(ck, allow_pickle=False)
                if int(c["k"]) == cur0["k"] and int(c["it"]) > cur0["start_iteration"]:
                    it_ck = int(c["it"])
        if hist_f.exists():
            lines = [ln for ln in hist_f.read_text().splitlines() if ln.strip()]
            kept = [ln for ln in lines if json.loads(ln)["iteration"] <= it_ck]
            hist_f.write_text("".join(ln + "\n" for ln in kept))
            st["reads"] = len(kept)

    end = None
    z_end = None
    while end is None:
        cur = st["current"]
        if cur is None:
            k = len(st["segments"]) + 1
            settings = dict(SEG1) if k == 1 else restart_settings(h)
            cur = dict(k=k, settings=settings, start_iteration=st["iteration"], E_first=None)
            st["current"] = cur
            save_state()
            if k > 1:
                log(f"restart {k - 1} at it {st['iteration']} from the last iterate, fresh memory")
        k = cur["k"]
        settings = cur["settings"]
        z0 = None
        ck = work / "ckpt.npz"
        if ck.exists():
            c = np.load(ck, allow_pickle=False)
            if int(c["k"]) == k and int(c["it"]) > cur["start_iteration"]:
                z0 = np.asarray(c["z"], float).reshape(-1)
                st["iteration"] = int(c["it"])
                st["resumes"].append(dict(k=k, iteration=int(c["it"])))
                log(f"resumes segment {k} at it {st['iteration']} with a fresh optimizer memory (a resume, not a restart)")
        if z0 is None:
            st["iteration"] = cur["start_iteration"]
            z0 = np.asarray(z_start, float).reshape(-1).copy() if k == 1 else np.asarray(np.load(work / "stop.npz", allow_pickle=False)["z"], float).reshape(-1)
        box = dict(it=st["iteration"], nfev=0, cut=None, last=time.time(), E=None)
        if st["iteration"] >= cap:
            box["cut"] = "cap"
            box["x"] = z0
            res = None
        else:
            def fun(z):
                p = row.evaluate(z)
                box["nfev"] += 1
                box["E"] = p["E"]
                if cur.get("E_first") is None and box["nfev"] == 1:
                    cur["E_first"] = float(p["E"])
                return p["E"], p["grad"].ravel()

            def save(z):
                np.savez(work / "ckpt.npz", z=np.asarray(z), k=k, it=box["it"])
                save_state()

            def cb(z, *args):
                box["it"] += 1
                it = box["it"]
                st["iteration"] = it
                if reads_on and it % READ_EVERY == 0:
                    r = row.read(z, it, "every 10")
                    r["E_model"] = box["E"]
                    add_read(r)
                    watch(r, z)
                    st["reads"] += 1
                    if it % 500 == 0:
                        log(f"it {it} E {box['E']:.10f} B {r['B']} closure {r['closure']} narrow {r['slip_narrow']} wide {r['slip_wide']} "
                            f"h_min {r['texture']['h_min']:.5f} r_E {r['texture']['r_E']:.4f}")
                if it % 25 == 0:
                    if time.time() - box["last"] > 600 or it % 500 == 0:
                        save(z)
                        box["last"] = time.time()
                    if time.time() >= deadline:
                        save(z)
                        box["cut"] = "deadline"
                        raise StopIteration
                    if stop_raised():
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
            res = minimize(fun, z0, jac=True, method="L-BFGS-B", callback=cb,
                           options=dict(maxiter=max(left, 1), maxfun=20 * cap, ftol=settings["ftol"], gtol=settings["gtol"],
                                        maxcor=settings["maxcor"]))
            st["nfev"] = st.get("nfev", 0) + box["nfev"]
        if box["cut"] == "power":
            save_state()
            log("power warning: state saved, exit 75")
            sys.exit(75)
        if box["cut"] in ("deadline", "stop"):
            st["iteration"] = box["it"]
            save_state()
            why = "the wall cap" if box["cut"] == "deadline" else "the stop flag of the launcher"
            log(f"CUT at {why}, it {box['it']}, segment {k}")
            return dict(end="CUT", reason=why, iteration=box["it"], segments=st["segments"], resumes=st["resumes"])
        if box["cut"] == "cap":
            ze = np.asarray(box["x"], float).reshape(-1)
            gate, p = row.gate(ze)
            st["segments"].append(dict(k=k, settings=settings, start_iteration=cur["start_iteration"], end_iteration=box["it"],
                                       iterations=box["it"] - cur["start_iteration"], message="the iteration cap", gate=gate,
                                       E_stop=float(p["E"]), E_first=cur.get("E_first"), cap=True))
            st["current"] = None
            st["iteration"] = box["it"]
            end, z_end = "CAPPED", ze
            if reads_on:
                r = row.read(ze, box["it"], "stop (cap)")
                r["E_model"] = float(p["E"])
                r["gate"] = gate
                add_read(r)
                watch(r, ze)
            log(f"segment {k} reached the cap at it {box['it']}: gate {gate:.3e}")
            break
        zs = np.asarray(res.x, float).reshape(-1)
        gate, p = row.gate(zs)
        iters = box["it"] - cur["start_iteration"]
        st["segments"].append(dict(k=k, settings=settings, start_iteration=cur["start_iteration"], end_iteration=box["it"],
                                   iterations=iters, message=str(res.message), gate=gate, E_stop=float(p["E"]),
                                   E_first=cur.get("E_first")))
        st["current"] = None
        st["iteration"] = box["it"]
        np.savez(work / "stop.npz", z=zs, k=k)
        if (work / "ckpt.npz").exists():
            (work / "ckpt.npz").unlink()
        if reads_on:
            r = row.read(zs, box["it"], "stop")
            r["E_model"] = float(p["E"])
            r["gate"] = gate
            add_read(r)
            watch(r, zs)
            st["reads"] += 1
        save_state()
        log(f"segment {k} stopped at it {box['it']} ({iters} iterations): gate {gate:.3e} E {p['E']:.12f} message {res.message}")
        if gate <= GATE_CONVERGED:
            end, z_end = "CONVERGED", zs
        elif k > 1 and iters == 0:
            end, z_end = ("BAND" if gate <= GATE_LOOSE else "ABNORMAL"), zs
        elif k - 1 >= MAX_RESTARTS:
            end, z_end = ("BAND" if gate <= GATE_LOOSE else "ABNORMAL"), zs
    np.savez(work / "end.npz", z=z_end, M=row.M_of(z_end), x=row.x)
    save_state()
    return dict(end=end, iteration=st["iteration"], segments=st["segments"], resumes=st["resumes"], nfev=st["nfev"],
                E_start=st["E_start"], gate_start=st["gate_start"])


def repeat_compare(row, r1, E1, r2, E2):
    t1, t2 = r1["texture"], r2["texture"]
    dE = abs(E2 - E1) / abs(E1)
    dh = abs(t2["h_min"] - t1["h_min"])
    dc = float(np.linalg.norm(np.array(t2["centroid"]) - np.array(t1["centroid"])))
    kinds = dict(narrow_slip=(r1["slip_narrow"] > 0, r2["slip_narrow"] > 0), closure=(r1["closure"], r2["closure"]),
                 jk_plaquette=(r1["jk_plaquettes"] > 0, r2["jk_plaquettes"] > 0))
    new_kind = [k for k, (a, b) in kinds.items() if b and not a]
    checks = dict(energy=dE <= 1e-9, B=r1["B"] == r2["B"], h_min=dh <= 1e-4, centroid=dc <= 0.05 * row.h, kinds=not new_kind)
    return dict(passed=bool(all(checks.values())), checks=checks, dE_rel=dE, E1=E1, E2=E2, B1=r1["B"], B2=r2["B"], dh_min=dh,
                d_centroid=dc, d_centroid_spacings=dc / row.h, new_kinds=new_kind, exempt_I=[r1["exempt_I"], r2["exempt_I"]])


def repeat_test(row, z_end, work, deadline, log, guard):
    """The repeat test of section 5 from z_end (resumable in work/)."""
    z1 = np.asarray(z_end, float).reshape(-1)
    r1 = row.read(z1, 0, "first end")
    E1 = float(row.evaluate(z1, False)["E"])
    zs = row.perturbed(z1, REPEAT_SEED, REPEAT_AMP)
    c = run_cont(row, zs, REPEAT_CAP, work, deadline, log, guard, reads_on=False, snaps=False)
    if c["end"] == "CUT":
        return dict(end="CUT", second=c)
    z2 = np.asarray(np.load(work / "end.npz", allow_pickle=False)["z"], float)
    r2 = row.read(z2, c["iteration"], "second end")
    E2 = float(row.evaluate(z2, False)["E"])
    out = repeat_compare(row, r1, E1, r2, E2)
    out.update(second_end=c["end"], second_iteration=c["iteration"], first_read=lean_read(r1), second_read=lean_read(r2))
    return out


def write_json(path, d):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(RD.jsonable(d), indent=1) + "\n")
    os.replace(tmp, path)


def do_row(name, deadline):
    spec = ROWS[name]
    ef = ROWS_DIR / f"{name}.end.json"
    if ef.exists() and json.loads(ef.read_text()).get("end") not in (None,):
        print("already ended:", json.loads(ef.read_text()).get("end"))
        return
    work = ROWS_DIR / name
    log = make_logger(work / "log.txt")
    log(f"starts {name} {json.dumps(spec)} deadline {deadline:.0f}")
    if time.time() >= deadline and not (work / "state.json").exists():
        write_json(ef, dict(row=name, spec=spec, end="CUT", reason="not started before the wall cap"))
        return
    row = Row(spec)
    guard = power_guard(log)
    c = run_cont(row, row.seed(), spec["cap"], work / "cont", deadline, log, guard)
    d = dict(row=name, spec=spec, N=row.N, h=row.h, continuation=c)
    if c["end"] == "CUT":
        d.update(end="CUT", reason=c["reason"])
        write_json(ef, d)
        log("END CUT")
        return
    z_end = np.asarray(np.load(work / "cont" / "end.npz", allow_pickle=False)["z"], float)
    gate, p = row.gate(z_end)
    d.update(gate=gate, E=float(p["E"]), parts={k: float(p[k]) for k in ("U2", "U4", "W12", "W23", "Wpin")},
             iteration=c["iteration"], restarts=len(c["segments"]) - 1, message=c["segments"][-1]["message"])
    if c["end"] == "BAND":
        log(f"the continuation ended in the band (gate {gate:.3e}): the repeat test runs")
        rt = repeat_test(row, z_end, work / "repeat", deadline, log, guard)
        d["repeat_test"] = rt
        if rt.get("end") == "CUT":
            d.update(end="CUT", reason="the repeat test was cut at the wall cap (the word between SETTLED and LOOSE is not read)")
            write_json(ef, d)
            log("END CUT (in the repeat test)")
            return
        d["end"] = "SETTLED" if rt["passed"] else "LOOSE"
        d["settled_needs_C6"] = True
        log(f"repeat test {'passed' if rt['passed'] else 'failed'}: {json.dumps(RD.jsonable(rt['checks']))} dE_rel {rt['dE_rel']:.3e}")
    else:
        d["end"] = c["end"]
    hist = [json.loads(ln) for ln in (work / "cont" / "history.jsonl").read_text().splitlines() if ln.strip()]
    d["reads"] = len(hist)
    d["end_read"] = hist[-1] if hist else None
    d["history_file"] = str((work / "cont" / "history.jsonl").relative_to(WORK))
    d["end_field"] = str((work / "cont" / "end.npz").relative_to(WORK))
    write_json(ef, d)
    log(f"END {d['end']} it {c['iteration']} gate {gate:.3e} E {p['E']:.10f}")


# ----------------------------------------------------------------------------- control C6

def do_c6(deadline, src="H48", tag=""):
    """Control C6 on the end of the hard row src and on its state stopped after 200 iterations (amendment 2: the
    first hard row, in the order H72, H96, whose end reads B = 1; the first try on H48 is kept)."""
    out_f = WORK / "controls" / f"C6{tag}.json"
    if out_f.exists() and json.loads(out_f.read_text()).get("finished"):
        print("C6 already finished")
        return
    work = WORK / "controls" / f"c6{tag}"
    log = make_logger(work / "log.txt")
    spec = ROWS[src]
    row = Row(spec)
    eh = json.loads((ROWS_DIR / f"{src}.end.json").read_text())
    log(f"C6 on the end of {src} ({eh.get('end')}, it {eh.get('iteration')}, gate {eh.get('gate')})")
    if eh.get("end") == "CUT":
        write_json(out_f, dict(finished=True, met=False, reason=f"{src} was cut"))
        return
    z_end = np.asarray(np.load(ROWS_DIR / src / "cont" / "end.npz", allow_pickle=False)["z"], float)
    a = repeat_test(row, z_end, work / "end_repeat", deadline, log, None)
    log(f"(a) the end of {src}: repeat test {'passed' if a.get('passed') else 'failed'} {a.get('checks')} dE_rel {a.get('dE_rel')}")
    # (b) the state of H48 stopped after 200 iterations of segment 1
    zf = work / "stopped200.npz"
    if not zf.exists():
        z0 = row.seed()
        box = dict(it=0)

        def fun(z):
            p = row.evaluate(z)
            return p["E"], p["grad"].ravel()

        def cb(z, *args):
            box["it"] += 1
        res = minimize(fun, z0, jac=True, method="L-BFGS-B", callback=cb,
                       options=dict(maxiter=200, maxfun=20 * 200, ftol=SEG1["ftol"], gtol=SEG1["gtol"], maxcor=SEG1["maxcor"]))
        np.savez(zf, z=res.x, it=box["it"], message=str(res.message))
    zst = np.asarray(np.load(zf, allow_pickle=False)["z"], float)
    it_b = int(np.load(zf, allow_pickle=False)["it"])
    b = repeat_test(row, zst, work / "stopped_repeat", deadline, log, None)
    log(f"(b) the state stopped after {it_b} iterations: repeat test {'passed' if b.get('passed') else 'failed'} {b.get('checks')} dE_rel {b.get('dE_rel')}")
    met = bool(a.get("passed") and b.get("passed") is False and b.get("checks", {}).get("energy") is False)
    write_json(out_f, dict(finished=True, met=met, row=src, end_word_of_row=eh.get("end"), end_of_row=a,
                           stopped_state=dict(iterations=it_b, repeat=b),
                           failing_input="none for the stopped state: a test that passes it is not met"))
    log(f"C6 {'met' if met else 'NOT MET'}")


# ----------------------------------------------------------------------------- controls C4, C5, C9

def checkerboards(N=17, eps=0.1, seed=6404):
    x, h = EN.grid(N)
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((3, 3))
    A = A + A.T
    B = rng.standard_normal((3, 3))
    B = B + B.T
    I, J, Kk = np.meshgrid(np.arange(N), np.arange(N), np.arange(N), indexing="ij")
    M0 = np.diag(EN.LAM)
    one = M0 + eps * ((-1.0) ** (I + J + Kk))[..., None, None] * A
    two = M0 + eps * (((-1.0) ** I)[..., None, None] * A + ((-1.0) ** J)[..., None, None] * B)
    return x, h, one, two


def kernel_U(M, h):
    N = M.shape[0]
    G = np.zeros(M.shape)
    g = np.zeros((1, 1, 1, 3, 3))
    idn = np.zeros((N, N, N))
    U2, U4, _, _, _ = Q.kernel(np.ascontiguousarray(M), G, Q.AVERAGED, h, EN.C2, EN.C4, 0.0, 0.0, 0.0, 0.0, False, False, 0.0, 0.0,
                               0.0, g, g, idn)
    return U2, U4


def loop_U4(M, h):
    """An independent loop over the bond pairs: at each node, for each axis pair (a, b) in (x, y), (y, z), (z, x) and
    each pair of signs whose neighbors exist, the weight (1/8) times the number of signs of the third axis whose
    neighbor exists, times |[D_a^s, D_b^t]|^2."""
    N = M.shape[0]
    tot = 0.0
    for i in range(N):
        for j in range(N):
            for k in range(N):
                n = (i, j, k)
                for a in range(3):
                    b = (a + 1) % 3
                    c = (a + 2) % 3
                    for s in (-1, 1):
                        na = list(n)
                        na[a] += s
                        if not 0 <= na[a] < N:
                            continue
                        for t in (-1, 1):
                            nb = list(n)
                            nb[b] += t
                            if not 0 <= nb[b] < N:
                                continue
                            nc = sum(1 for q in (-1, 1) if 0 <= n[c] + q < N)
                            Da = (M[tuple(na)] - M[n]) / h
                            Db = (M[tuple(nb)] - M[n]) / h
                            C = Da @ Db - Db @ Da
                            tot += nc / 8.0 * (C * C).sum()
    return EN.C4 * h ** 3 * tot


def centred_U(M, h):
    D = [(np.roll(M, -1, ax) - np.roll(M, 1, ax))[1:-1, 1:-1, 1:-1] / (2 * h) for ax in range(3)]
    U2 = EN.C2 * h ** 3 * sum((d * d).sum() for d in D)
    U4 = 0.0
    for a, b in ((0, 1), (1, 2), (0, 2)):
        C = D[a] @ D[b] - D[b] @ D[a]
        U4 += (C * C).sum()
    return U2, EN.C4 * h ** 3 * U4


def control_C4():
    x, h, one, two = checkerboards()
    U2a, U4a = kernel_U(one, h)
    U2b, U4b = kernel_U(two, h)
    L4b = loop_U4(two, h)
    rel = abs(U4b - L4b) / abs(L4b)
    met = U2a > 0 and abs(U4a) <= 1e-12 * U2a and U4b > 0 and rel <= 1e-12
    c2a, c4a = centred_U(one, h)
    c2b, c4b = centred_U(two, h)
    fail_met = c2a > 0 and abs(c4a) <= 1e-12 * max(c2a, 1e-300) and c4b > 0
    res = dict(one_matrix=dict(U2=U2a, U4=U4a), two_matrix=dict(U2=U2b, U4=U4b, loop_U4=L4b, rel=rel), met=bool(met),
               failing_input=dict(what="a centred stencil", one_matrix=dict(U2=c2a, U4=c4a), two_matrix=dict(U2=c2b, U4=c4b),
                                  passes=bool(fail_met)),
               plan_time=dict(one_matrix_U2_nearest=16.96, two_matrix_U4_nearest=4.356, note="plan time used its own amplitude"))
    print("C4", "met" if met else "NOT MET", res["one_matrix"], res["two_matrix"], "| centred", res["failing_input"]["one_matrix"],
          res["failing_input"]["two_matrix"], "passes" if fail_met else "fails", flush=True)
    return res


def local_energy(kind, z, N, ijk, K, pair_rule=True, rand=None):
    """E restricted to the 5^3 block about node ijk (two nodes from every face): the terms that involve the node are
    evaluated exactly as on the full grid."""
    i, j, k = ijk
    sub = np.ascontiguousarray(z[i - 2:i + 3, j - 2:j + 3, k - 2:k + 3])
    x, h = EN.grid(N)
    if kind == "hard":
        M = EN.q_to_M(sub)[0]
    else:
        M = EN.from6(sub)
    G = np.zeros(M.shape)
    g = np.zeros((1, 1, 1, 3, 3))
    idn = np.zeros((5, 5, 5))
    U2, U4, _, _, _ = Q.kernel(M, G, Q.AVERAGED, h, EN.C2, EN.C4, 0.0, 0.0, 0.0, 0.0, False, False, 0.0, 0.0, 0.0, g, g, idn)
    E = U2 + U4
    if kind != "hard":
        W12, W23, WP = EN.wpot(M, float(K), EN.W_PIN, False, np.zeros((1, 1, 1, 3, 3)), pair_rule, np.zeros((1, 1, 1)))
        E += h ** 3 * (W12 + W23 + WP)
    return E


def fd_check(kind, z, N, K, entries, eps=1e-5, model=None, one_sided=False):
    """Finite differences of the local energy: a central difference of fourth order, or (one_sided, at the degenerate
    nodes) the mean of the two one-sided derivatives, each by a one-sided difference of third order (the energy is
    smooth on each side of a degenerate pair, not across it)."""
    rows = []
    worst = 0.0
    p = model.evaluate(z.reshape(-1))
    g = p["grad"].reshape(z.shape)
    for e in entries:
        i, j, k, c = e

        def El(d):
            zz = z.copy()
            zz[i, j, k, c] += d
            return local_energy(kind, zz, N, (i, j, k), K)
        if one_sided:
            f0 = El(0.0)
            dp = (-11 * f0 + 18 * El(eps) - 9 * El(2 * eps) + 2 * El(3 * eps)) / (6 * eps)
            dm = (11 * f0 - 18 * El(-eps) + 9 * El(-2 * eps) - 2 * El(-3 * eps)) / (6 * eps)
            fd = 0.5 * (dp + dm)
        else:
            fd = (-El(2 * eps) + 8 * El(eps) - 8 * El(-eps) + El(-2 * eps)) / (12 * eps)
        an = float(g[i, j, k, c])
        rel = abs(fd - an) / max(abs(an), abs(fd), 1e-300)
        worst = max(worst, rel)
        rows.append(dict(entry=[int(v) for v in e], fd=fd, analytic=an, rel=rel))
    return worst, rows


def degenerate_field(N, K, seed=6405, n=200):
    """The seed with n interior nodes replaced by R diag(0.5, 0.5, 0.15) R^T: l1 = l2 to rounding, and a lower gap of
    0.35, off its vacuum value, so that the kink of the g23 term at the pair is not zero."""
    m6 = EN.seed_m6(N).reshape(N, N, N, 6)
    rng = np.random.default_rng(seed)
    nodes = set()
    while len(nodes) < n:
        nodes.add(tuple(int(v) for v in rng.integers(2, N - 2, 3)))
    nodes = sorted(nodes)
    for nd in nodes:
        q = rng.standard_normal(4)
        q /= np.linalg.norm(q)
        R = EN.rot_of_q(q)
        M = R @ np.diag([0.5, 0.5, 0.15]) @ R.T
        m6[nd] = EN.to6(M)
    return m6, nodes


def control_C5():
    N, K = 48, 300.0
    rng = np.random.default_rng(6406)
    res = {}
    ok = True
    # (i) the soft seed
    soft = EN.Soft(N, K)
    z = EN.seed_m6(N).reshape(N, N, N, 6)
    ent = [tuple(int(v) for v in rng.integers(2, N - 2, 3)) + (int(rng.integers(0, 6)),) for _ in range(200)]
    w, rows = fd_check("soft", z, N, K, ent, model=soft)
    res["soft_seed"] = dict(worst_rel=w, rows=rows)
    ok &= w <= 1e-6
    print("C5 soft seed worst rel %.2e" % w, flush=True)
    # (ii) degenerate nodes
    zd, nodes = degenerate_field(N, K)
    ent = [nodes[a] + (int(rng.integers(0, 6)),) for a in range(200)]
    lam = np.empty((len(nodes), 3))
    for a, nd in enumerate(nodes):
        lam[a] = np.sort(np.linalg.eigvalsh(EN.from6(zd[nd])))[::-1]
    w, rows = fd_check("soft", zd, N, K, ent, model=soft, one_sided=True)
    res["soft_degenerate"] = dict(worst_rel=w, rows=rows, max_pair_split=float((lam[:, 0] - lam[:, 1]).max()))
    ok &= w <= 1e-6
    print("C5 degenerate nodes worst rel %.2e (largest l1 - l2 at those nodes %.1e)" % (w, (lam[:, 0] - lam[:, 1]).max()), flush=True)
    # the failing input: the pair rule removed
    soft_f = EN.Soft(N, K)
    soft_f.pair_rule = False
    soft_f.rand_angle = np.random.default_rng(6407).uniform(0, 2 * np.pi, (N, N, N))
    wf, rows_f = fd_check("soft", zd, N, K, ent, model=soft_f, one_sided=True)
    res["failing_input"] = dict(what="the pair rule removed (eigenvectors of a degenerate pair turned at random)", worst_rel=wf,
                                passes=bool(wf <= 1e-6))
    print("C5 failing input worst rel %.2e" % wf, "passes" if wf <= 1e-6 else "fails", flush=True)
    # (iii) the hard chain rule
    hard = EN.Hard(N)
    zq = EN.seed_q(N)
    ent = [tuple(int(v) for v in rng.integers(2, N - 2, 3)) + (int(rng.integers(0, 4)),) for _ in range(200)]
    w, rows = fd_check("hard", zq, N, None, ent, model=hard)
    res["hard_seed"] = dict(worst_rel=w, rows=rows)
    ok &= w <= 1e-6
    print("C5 hard seed worst rel %.2e" % w, flush=True)
    res["met"] = bool(ok)
    return res


def ring_trace_fields(N, mode):
    x, h, P = RD.grid_P(N)
    prof = RD.profile("fact8", 1.5 * h)
    d, th = RD.geom(P, "ring", 1.0)
    g = prof(d)
    if mode == "fixed trace":
        l3 = (EN.S12 - g) / 3.0
        lam = np.stack([l3 + 0.4 + g, l3 + 0.4, l3], -1)
    else:
        lam = np.stack([0.4 + g, np.full_like(g, 0.4), np.zeros_like(g)], -1)
    M = EN.field_of_R(RD.rot_axis(2, th), lam)
    return M, g, h


def control_C9():
    res = {}
    ok = True
    rng = np.random.default_rng(6408)
    worst = 0.0
    for N in (24, 48):
        x, h = EN.grid(N)
        A = rng.standard_normal((N, N, N, 3, 3)) * 0.3
        M = np.diag(EN.LAM) + A + np.swapaxes(A, -1, -2)
        m6 = EN.to6(M)
        E = EN.Soft(N, 300.0).evaluate(m6, False)["E"]
        t = np.trace(M, axis1=-2, axis2=-1)
        Mt = M - (t / 3.0)[..., None, None] * np.eye(3)
        E0 = EN.Soft(N, 300.0, w=0.0).evaluate(EN.to6(Mt), False)["E"]
        U2t, _ = kernel_U((t / 3.0)[..., None, None] * np.eye(3), h)
        pin = h ** 3 * (EN.W_PIN * (t / 3.0 - EN.TRACE0 / 3.0) ** 2).sum()
        rhs = E0 + U2t + pin
        rel = abs(E - rhs) / abs(E)
        worst = max(worst, rel)
        print("C9 (a) N", N, "E %.10f rhs %.10f rel %.2e" % (E, rhs, rel), flush=True)
    res["identity_A1"] = dict(worst_rel=worst)
    ok &= worst <= 1e-12
    rows = []
    for N in (96, 97):
        for mode in ("fixed trace", "held"):
            M, g, h = ring_trace_fields(N, mode)
            soft = EN.Soft(N, 300.0)
            p = soft.evaluate(EN.to6(M), False)
            Ep = p["Wpin"]
            closed = (EN.W_PIN / 9.0) * h ** 3 * ((g - EN.S12) ** 2).sum()
            lam = np.linalg.eigvalsh(M)
            g12 = lam[..., 2] - lam[..., 1]
            g23 = lam[..., 1] - lam[..., 0]
            meangap = h ** 3 * (EN.W_PIN * (0.5 * (g12 + g23) - 0.5) ** 2).sum()
            tr = np.trace(M, axis1=-2, axis2=-1)
            no_third = h ** 3 * (EN.W_PIN * (tr - EN.TRACE0) ** 2).sum()
            if mode == "fixed trace":
                good = abs(Ep) <= 1e-12
            else:
                good = abs(Ep - closed) <= 1e-12 * abs(closed)
            ok &= bool(good)
            rows.append(dict(N=N, mode=mode, E_pin=Ep, closed_form=closed if mode == "held" else 0.0, K_terms=p["W12"] + p["W23"],
                             failing_mean_gap_pin=meangap, failing_no_third=no_third, good=bool(good)))
            print("C9 (b)", N, mode, "E_pin %.6e" % Ep, "closed %.6f" % closed, "K terms %.4f" % (p["W12"] + p["W23"]),
                  "| mean-gap pin %.4f" % meangap, "| no 1/3 %.6f (x%.3f)" % (no_third, no_third / closed), "ok" if good else "NO", flush=True)
    res["rings"] = rows
    res["failing_inputs"] = dict(mean_gap_pin_on_fixed_trace=[r["failing_mean_gap_pin"] for r in rows if r["mode"] == "fixed trace"],
                                 no_third_over_closed_form=[r["failing_no_third"] / r["closed_form"] for r in rows if r["mode"] == "held"])
    res["met"] = bool(ok)
    return res


def selftest(names, out):
    res = {}
    for n in names:
        t = time.time()
        res[n] = dict(C4=control_C4, C5=control_C5, C9=control_C9)[n]()
        print(n, "met" if res[n]["met"] else "NOT MET", "(%.0f s)" % (time.time() - t), flush=True)
        write_json(Path(out), res)


def do_time(N, kind):
    spec = dict(kind=kind, K=300 if kind == "soft" else None, N=N, cap=10)
    row = Row(spec)
    x, h, X, Y, Z = EN.mesh(N)
    z = row.seed()  # a timing on the seed field of N (a field that no row reads for a word)
    row.evaluate(z)
    t0 = time.time()
    for _ in range(3):
        row.evaluate(z)
    te = (time.time() - t0) / 3
    t0 = time.time()
    r = row.read(z, 0, "timing")
    tr = time.time() - t0
    print(f"N {N} kind {kind}: evaluation {te:.3f} s, read {tr:.3f} s (B {r['B']})", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--row")
    ap.add_argument("--deadline", type=float)
    ap.add_argument("--c6", action="store_true")
    ap.add_argument("--c6-row", default="H48")
    ap.add_argument("--c6-tag", default="")
    ap.add_argument("--selftest")
    ap.add_argument("--out")
    ap.add_argument("--time", type=int)
    ap.add_argument("--kind", default="soft")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--smoke", help="soft or hard: a tiny row (N 20, cap 60) in the smoke folder, output discarded")
    a = ap.parse_args()
    if a.smoke:
        global ROWS_DIR
        ROWS_DIR = WORK / "smoke" / "rows"
        ROWS["smoke"] = dict(kind=a.smoke, K=300 if a.smoke == "soft" else None, N=20, cap=60)
        do_row("smoke", time.time() + 3600)
        return
    if a.list:
        for k, v in ROWS.items():
            print(k, v)
        return
    if a.time:
        do_time(a.time, a.kind)
        return
    if a.selftest:
        selftest(a.selftest.split(","), a.out)
        return
    if a.c6:
        assert a.deadline is not None
        do_c6(a.deadline, a.c6_row, a.c6_tag)
        return
    if a.row:
        assert a.deadline is not None, "--deadline EPOCH is required"
        do_row(a.row, a.deadline)
        return
    ap.print_help()


if __name__ == "__main__":
    main()
