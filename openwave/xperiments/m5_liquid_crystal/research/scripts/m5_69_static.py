"""M5.69: the relaxation rows of section 5 of m5_69_task_details.md (one row per process, one thread), the
continuation and the repeat test with the inertia clause, the end words, the row words and the pair words, the reads at
an end; controls C3, C5 and C6 of section 7.

The energy is equation (8) of the task document (m5_69_energy.Lattice); the variable is q in R^4 at every interior
node, the energy evaluated on q / |q|, the outer shell held at (1, 0, 0, 0). The gate G = max_n |g_n| / (A h^3) in
fm^-2, g_n the projected gradient at node n.

The continuation (the rule of M5.63 S40.3, as section 5 writes it; the mechanics follow m5_64_static.run_cont, rewritten
for this field):
    segment 1   L-BFGS-B, memory 20, ftol 1e-15, gtol 0, from the seed
    a stop      any end of a segment other than the iteration cap and a cut
    at a stop   G <= 1e-4: the continuation ends; above it, a restart while restarts remain
    a restart   from the last iterate, fresh memory, ftol 0, gtol 1e-5 A h^3; at most three; a restart with no
                iteration ends the continuation
    the cap     8000 iterations over the segments (2000 in the repeat test); CAPPED wins over CONVERGED
    CUT         the wall cap (the epoch in the run folder's cap_epoch.txt), the state saved
Reads every 10 iterations and at every stop: the degree at two points (m5_64_reads.degree_of on q itself, imported
unchanged), E and its four parts, G, the largest link angle.

The end words, in this order: CUT; B LOST (the degree not 1 at both points, or not read: an unresolved link, a link
above pi / 2); CAPPED; ABNORMAL (the continuation ended with G > 1e-2); otherwise the repeat test runs (the end has
degree 1 and stopped with G <= 1e-2): from the end plus 1e-4 times a standard normal field on every interior component
(generator 6904), normalized, a second continuation under the same rule capped at 2000 iterations; passed if
|E2 - E1| <= 1e-9 E1, degree 1 at the second end, the mean of the three moments within 1e-5 of itself (relative), the
baryon rms within 1e-5 fm and the energy centroid within 0.05 h; CONVERGED (G <= 1e-4) or SETTLED (1e-4 < G <= 1e-2)
if it passed, LOOSE if it failed, CUT if the second continuation was cut.

The row words: HEDGEHOG END (degree 1, CONVERGED or SETTLED, spread of the inertia tensor at most 1e-3), DEFORMED END
(the same with a spread above 1e-3), none otherwise. The pair word at N from the end files of RH-N and RD-N: SAME
HEDGEHOG (both HEDGEHOG END and |E_RD - E_RH| <= 1e-6 E_RH); LOWER STATE FROM THE DEFORMED START (RD a DEFORMED END
with E_RD < (1 - 1e-6) E_RH); none otherwise.

The reads at an end: E and its parts; the degree at two points; the largest link angle; G; the baryon sum and radius
about the energy centroid; the energy centroid and r_E; the inertia tensor (9), its eigenvalues and spread; the lattice
Derrick ratio (E2 - E4 - 3 E6 + 3 E0) / E; Delta - N = 3 (hbar c)^2 / (2 Ibar) and M_N = E + (Delta - N) / 4 with the
mean moment (equation (7); read as such only on a HEDGEHOG END).

Equation-to-code map:

    term or read                                   function
    the continuation, its segments, CUT, resume     run_cont
    the reads every 10 iterations                   Row.read_light
    the reads at an end                             Row.read_end (m5_69_energy readers; m5_64_reads.degree_of)
    the repeat test and its clauses                 repeat_test, repeat_compare
    the end word, the row word, the pair word       end_word, row_word, pair_word
    controls C3, C5, C6                             control_C3, control_C5, control_C6
    a row and its end file                          do_row

Commands (from this folder, with the interpreter's -I flag):

    --list-rows                       the relaxation units as one JSON list on stdout
    --row ID --out DIR                run or resume RH-72, RH-96, RH-144, RD-96 or RD-144; DIR/end.json at the end (on a
                                      power warning the state is saved and the process exits 75 with no end file)
    --timing-relax ID --out DIR       the timing unit's part for one row: 50 iterations of segment 1 from the row's seed
                                      with the reads every 10 iterations; walls, counts and peak memory only
                                      (DIR/relax_ID.json); every state is discarded
    --control C3|C5|C6 --out DIR      one try of the control; DIR/result.json
    --selftest [--out FILE]           toy-size checks of this script (not controls of the plan)
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m5_64_reads as RD64  # noqa: E402
import m5_64_static as ST64  # noqa: E402
import m5_69_energy as EN  # noqa: E402
import m5_69_radial as RAD  # noqa: E402

A = EN.A
HBARC = EN.HBARC
KDIR = RAD.KDIR
CAP_FILE = KDIR / "cap_epoch.txt"
GATE_CONV = 1e-4
GATE_BAND = 1e-2
MAX_RESTARTS = 3
SEG1 = dict(maxcor=20, ftol=1e-15, gtol=0.0)
CAP = 8000
REPEAT_CAP = 2000
REPEAT_SEED = 6904
REPEAT_AMP = 1e-4
READ_EVERY = 10
SPREAD_BAR = 1e-3
PAIR_REL = 1e-6
UNIT_PER_ITER = 1.3  # section 13: an iteration with its line search and a read every 10
RELAX_MEM_GB = {72: 0.75, 96: 1.8, 144: 6.0}  # section 13, replaced by the timing unit's peaks at the projection
ROWS = {"RH-72": dict(seed="hedgehog", N=72), "RH-96": dict(seed="hedgehog", N=96), "RH-144": dict(seed="hedgehog", N=144),
        "RD-96": dict(seed="deformed", N=96), "RD-144": dict(seed="deformed", N=144)}
ROW_ORDER = ("RH-144", "RD-144", "RH-96", "RD-96", "RH-72")
HEDGEHOG, DEFORMED = "HEDGEHOG END", "DEFORMED END"
SAME, LOWER = "SAME HEDGEHOG", "LOWER STATE FROM THE DEFORMED START"
write_json = RAD.write_json
jsonable = RAD.jsonable


def restart_settings(h):
    return dict(maxcor=20, ftol=0.0, gtol=1e-5 * A * h ** 3)


def cap_epoch():
    try:
        return float(CAP_FILE.read_text().split()[0])
    except Exception:  # noqa: BLE001
        return float("inf")


def make_logger(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    f = open(path, "a")

    def log(msg):
        line = f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        f.write(line + "\n")
        f.flush()
    return log


def peak_rss_gb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e9 if sys.platform == "darwin" else r * 1024 / 1e9


# ----------------------------------------------------------------------------- the row's model and its reads

class Row:
    """Equation (8) on N^3 for one row (or a control's toy): the variable, the seed, the reads."""

    def __init__(self, N, half=EN.HALF, seed=None, faces=None, degree=1, rms_clause=True, **sw):
        self.N = int(N)
        self.degree_expected = int(degree)
        self.rms_clause = bool(rms_clause)
        self.lat = EN.Lattice(N, half, **sw)
        self.lat2 = EN.Lattice(N, half, **sw)  # the reads' own buffers
        if faces is not None:
            for lt in (self.lat, self.lat2):
                fq = lt.q
                fq[0] = faces
                fq[-1] = faces
                fq[:, 0] = faces
                fq[:, -1] = faces
                fq[:, :, 0] = faces
                fq[:, :, -1] = faces
        self.h, self.x, self.half = self.lat.h, self.lat.x, float(half)
        self.seed_kind = seed
        self.reads_done = 0

    def seed(self):
        q = EN.hedgehog_seed(self.N, half=self.half) if self.seed_kind == "hedgehog" else EN.deformed_seed(self.N, half=self.half)
        return self.lat.interior(q)

    def fg(self, x):
        return self.lat.fg(x)

    def evaluate(self, x):
        """E, parts, G and the normalized full field at x (the reads' buffers)."""
        self.lat2.set_interior(x)
        E = self.lat2.evaluate(self.lat2.q)
        return float(E), self.lat2.part_dict(), self.lat2.gate(), self.lat2.qh

    def degree(self, qh):
        d = RD64.degree_of(qh)
        return [int(v) for v in d]

    def read_light(self, x, it, kind):
        E, parts, G, qh = self.evaluate(x)
        lk = EN.link_stats(qh)
        d = self.degree(qh)
        self.reads_done += 1
        return dict(iteration=int(it), kind=kind, E=E, parts=parts, gate=G, degree=d, largest_link_angle=lk["largest_angle"],
                    unresolved_links=lk["links_above_half_pi"], wall=time.time())

    def read_end(self, x):
        E, parts, G, qh = self.evaluate(x)
        qh = qh.copy()
        lk = EN.link_stats(qh)
        d = self.degree(qh)
        c, rE, _ = EN.centroid_rE(qh, self.x, self.h)
        b = EN.baryon(qh, self.x, self.h, c)
        In = EN.inertia(qh, self.h)
        Ibar = In["mean"]
        dn = 3.0 * HBARC ** 2 / (2.0 * Ibar)
        self.reads_done += 1
        return dict(E=E, parts=parts, gate=G, degree=d, degree_one=degree_one(d, lk["links_above_half_pi"], self.degree_expected),
                    largest_link_angle=lk["largest_angle"], rms_clause=self.rms_clause,
                    unresolved_links=lk["links_above_half_pi"], B_sum=b["B_sum"], rms=b["rms"], centroid=c.tolist(),
                    centroid_spacings=(c / self.h).tolist(), r_E=rE, inertia=In["tensor"], inertia_eig=In["eig"], I_mean=Ibar,
                    spread=In["spread"], derrick=(parts["E2"] - parts["E4"] - 3 * parts["E6"] + 3 * parts["E0"]) / E,
                    DeltaN=dn, MN=E + dn / 4.0)

    def perturbed(self, x, seed=REPEAT_SEED, amp=REPEAT_AMP):
        N = self.N
        q = np.asarray(x, float).reshape(N - 2, N - 2, N - 2, 4).copy()
        q += amp * np.random.default_rng(seed).standard_normal(q.shape)
        q /= np.linalg.norm(q, axis=-1, keepdims=True)
        return q.reshape(-1)


def degree_one(d, unresolved, expected=1):
    """The degree read: both points equal to the expected degree (1 on every row; 0 on the toy of C5, whose field
    stays in one plane of S^3) and no unresolved link."""
    return bool(unresolved == 0 and len(d) == 2 and d[0] == expected and d[1] == expected)


# ----------------------------------------------------------------------------- the continuation

class Cut(Exception):
    pass


def run_cont(row, x_start, cap, work, deadline, log, guard, reads_on=True):
    """The continuation from x_start, resumable from work/. Returns a dict with end (CONVERGED, BAND, ABNORMAL, CAPPED,
    CUT), the iteration count, the segments and the gate at the end; the end iterate in work/end.npz."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    st_f = work / "state.json"
    hist_f = work / "history.jsonl"
    st = json.loads(st_f.read_text()) if st_f.exists() else None
    h = row.h

    def save_state():
        write_json(st_f, st)

    def add_read(r):
        with open(hist_f, "a") as f:
            f.write(json.dumps(jsonable(r)) + "\n")

    if st is None:
        st = dict(iteration=0, nfev=0, segments=[], resumes=[], current=None, reads=0)
        if hist_f.exists():
            hist_f.unlink()
        if reads_on:
            r = row.read_light(x_start, 0, "start")
            add_read(r)
            st["reads"] = 1
            log(f"start read: degree {r['degree']} E {r['E']:.8f} G {r['gate']:.3e} largest link {r['largest_link_angle']:.4f}")
        save_state()
    elif st.get("end") is not None:
        log(f"the continuation had ended ({st['end']}, it {st['iteration']}): its record is reused")
        return dict(end=st["end"], iteration=st["iteration"], segments=st["segments"], resumes=st["resumes"], nfev=st.get("nfev", 0),
                    gate=st.get("gate_end"))
    else:
        cur0 = st["current"]
        it_ck = st["iteration"] if cur0 is None else cur0["start_iteration"]
        ck = work / "ckpt.npz"
        if cur0 is not None and ck.exists():
            with np.load(ck, allow_pickle=False) as c:
                if int(c["k"]) == cur0["k"] and int(c["it"]) > cur0["start_iteration"]:
                    it_ck = int(c["it"])
        if hist_f.exists():
            lines = [ln for ln in hist_f.read_text().splitlines() if ln.strip()]
            kept = [ln for ln in lines if json.loads(ln)["iteration"] <= it_ck]
            tmp_h = hist_f.with_suffix(".tmp")
            tmp_h.write_text("".join(ln + "\n" for ln in kept))
            os.replace(tmp_h, hist_f)
            st["reads"] = len(kept)

    end = None
    x_end = None
    gate_end = None
    while end is None:
        cur = st["current"]
        if cur is None:
            k = len(st["segments"]) + 1
            settings = dict(SEG1) if k == 1 else restart_settings(h)
            cur = dict(k=k, settings=settings, start_iteration=st["iteration"])
            st["current"] = cur
            save_state()
            if k > 1:
                log(f"restart {k - 1} at it {st['iteration']} from the last iterate, fresh memory")
        k = cur["k"]
        settings = cur["settings"]
        x0 = None
        ck = work / "ckpt.npz"
        if ck.exists():
            with np.load(ck, allow_pickle=False) as c:
                if int(c["k"]) == k and int(c["it"]) > cur["start_iteration"]:
                    x0 = np.array(c["x"], float)
                    st["iteration"] = int(c["it"])
                    st["resumes"].append(dict(k=k, iteration=int(c["it"])))
                    log(f"resumes segment {k} at it {st['iteration']} with a fresh optimizer memory (a resume, not a restart)")
        if x0 is None:
            st["iteration"] = cur["start_iteration"]
            if k == 1:
                x0 = np.asarray(x_start, float).copy()
            else:
                with np.load(work / "stop.npz", allow_pickle=False) as c:
                    x0 = np.array(c["x"], float)
        box = dict(it=st["iteration"], nfev=0, cut=None, last=time.time())

        def save(x):
            tmp = work / "ckpt.tmp.npz"
            np.savez(tmp, x=np.asarray(x), k=k, it=box["it"])
            os.replace(tmp, work / "ckpt.npz")
            st["iteration"] = box["it"]
            save_state()

        res = None
        if st["iteration"] >= cap:
            box["cut"] = "cap"
            box["x"] = x0
        else:
            def fun(x):
                box["nfev"] += 1
                return row.fg(x)

            def cb(intermediate_result):
                x = intermediate_result.x
                box["it"] += 1
                it = box["it"]
                st["iteration"] = it
                if reads_on and it % READ_EVERY == 0:
                    add_read(row.read_light(x, it, "every 10"))
                    st["reads"] += 1
                    if it % 500 == 0:
                        rr = json.loads(hist_f.read_text().splitlines()[-1])
                        log(f"it {it} E {rr['E']:.10f} G {rr['gate']:.3e} degree {rr['degree']} largest link {rr['largest_link_angle']:.4f}")
                if it >= cap:
                    box["x"] = np.array(x)
                    box["cut"] = "cap"
                    raise StopIteration
                if it % 25 == 0:
                    if time.time() - box["last"] > 600 or it % 500 == 0:
                        save(x)
                        box["last"] = time.time()
                    if time.time() >= deadline:
                        save(x)
                        box["cut"] = "deadline"
                        raise StopIteration
                    if guard is not None:
                        try:
                            if guard.wrap_up():
                                save(x)
                                box["cut"] = "power"
                                raise StopIteration
                        except StopIteration:
                            raise
                        except Exception:  # noqa: BLE001
                            pass

            left = cap - st["iteration"]
            res = minimize(fun, x0, jac=True, method="L-BFGS-B", callback=cb,
                           options=dict(maxiter=max(left, 1), maxfun=20 * cap, ftol=settings["ftol"], gtol=settings["gtol"],
                                        maxcor=settings["maxcor"]))
            st["nfev"] = st.get("nfev", 0) + box["nfev"]
        if box["cut"] == "power":
            save_state()
            log("power warning: state saved, exit 75")
            sys.exit(75)
        if box["cut"] == "deadline":
            st["iteration"] = box["it"]
            save_state()
            log(f"CUT at the wall cap, it {box['it']}, segment {k}")
            return dict(end="CUT", reason="the wall cap", iteration=box["it"], segments=st["segments"], resumes=st["resumes"], nfev=st["nfev"])
        if box["cut"] == "cap":
            xe = np.asarray(box["x"], float)
            E, parts, G, _ = row.evaluate(xe)
            st["segments"].append(dict(k=k, settings=settings, start_iteration=cur["start_iteration"], end_iteration=box["it"],
                                       iterations=box["it"] - cur["start_iteration"], message="the iteration cap", gate=G, E_stop=E))
            st["current"] = None
            st["iteration"] = box["it"]
            end, x_end, gate_end = "CAPPED", xe, G
            if reads_on:
                add_read(row.read_light(xe, box["it"], "stop (cap)"))
            log(f"segment {k} reached the cap at it {box['it']}: G {G:.3e}")
            break
        xs = np.asarray(res.x, float)
        E, parts, G, _ = row.evaluate(xs)
        iters = box["it"] - cur["start_iteration"]
        st["segments"].append(dict(k=k, settings=settings, start_iteration=cur["start_iteration"], end_iteration=box["it"],
                                   iterations=iters, message=str(res.message), gate=G, E_stop=E))
        st["current"] = None
        st["iteration"] = box["it"]
        np.savez(work / "stop.tmp.npz", x=xs, k=k)
        os.replace(work / "stop.tmp.npz", work / "stop.npz")
        if (work / "ckpt.npz").exists():
            (work / "ckpt.npz").unlink()
        if reads_on:
            add_read(row.read_light(xs, box["it"], "stop"))
            st["reads"] += 1
        save_state()
        log(f"segment {k} stopped at it {box['it']} ({iters} iterations): G {G:.3e} E {E:.12f} message {res.message}")
        if G <= GATE_CONV:
            end, x_end, gate_end = "CONVERGED", xs, G
        elif (k > 1 and iters == 0) or k - 1 >= MAX_RESTARTS:
            end, x_end, gate_end = ("BAND" if G <= GATE_BAND else "ABNORMAL"), xs, G
    tmp = work / "end.tmp.npz"
    np.savez(tmp, x=x_end)
    os.replace(tmp, work / "end.npz")
    st["end"] = end
    st["gate_end"] = gate_end
    save_state()
    return dict(end=end, iteration=st["iteration"], segments=st["segments"], resumes=st["resumes"], nfev=st["nfev"], gate=gate_end)


# ----------------------------------------------------------------------------- the repeat test and the words

def repeat_compare(h, r1, r2):
    """The clauses of the repeat test on the reads of the two ends."""
    dE = abs(r2["E"] - r1["E"]) / abs(r1["E"])
    dI = abs(r2["I_mean"] - r1["I_mean"]) / abs(r1["I_mean"])
    drms = abs(r2["rms"] - r1["rms"]) if (r1["rms"] is not None and r2["rms"] is not None) else float("inf")
    dc = float(np.linalg.norm(np.array(r2["centroid"]) - np.array(r1["centroid"])))
    checks = dict(energy=bool(dE <= 1e-9), degree=bool(r2["degree_one"]), inertia=bool(dI <= 1e-5), rms=bool(drms <= 1e-5),
                  centroid=bool(dc <= 0.05 * h))
    if not r1.get("rms_clause", True):
        checks.pop("rms")  # the toy of C5 only: its baryon density vanishes identically, so the radius is not defined
    return dict(passed=bool(all(checks.values())), checks=checks, dE_rel=dE, dI_rel=dI, d_rms=drms, d_centroid=dc, d_centroid_spacings=dc / h,
                E1=r1["E"], E2=r2["E"])


def repeat_test(row, x_end, r1, work, deadline, log, guard, cap=REPEAT_CAP):
    xs = row.perturbed(x_end)
    c = run_cont(row, xs, cap, work, deadline, log, guard, reads_on=False)
    if c["end"] == "CUT":
        return dict(end="CUT", second=c)
    with np.load(Path(work) / "end.npz", allow_pickle=False) as d:
        x2 = np.array(d["x"], float)
    r2 = row.read_end(x2)
    out = repeat_compare(row.h, r1, r2)
    out.update(second_end=c["end"], second_iteration=c["iteration"], second_segments=c["segments"], second_read=r2)
    return out


def end_word(cont_end, read, repeat=None):
    """The end word of section 5 from the continuation's end, the reads at the end and the repeat test (None where it
    did not run). Returns (word, whether the repeat test is needed)."""
    if cont_end == "CUT":
        return "CUT", False
    if not read["degree_one"]:
        return "B LOST", False
    if cont_end == "CAPPED":
        return "CAPPED", False
    if cont_end == "ABNORMAL" or read["gate"] > GATE_BAND:
        return "ABNORMAL", False
    if repeat is None:
        return None, True
    if repeat.get("end") == "CUT":
        return "CUT", True
    if not repeat["passed"]:
        return "LOOSE", True
    return ("CONVERGED" if cont_end == "CONVERGED" and read["gate"] <= GATE_CONV else "SETTLED"), True


def row_word(end, read):
    if end not in ("CONVERGED", "SETTLED") or read is None or not read.get("degree_one"):
        return None
    return HEDGEHOG if read["spread"] <= SPREAD_BAR else DEFORMED


def pair_word(rh, rd):
    """The pair word from the end records of RH-N and RD-N (None for either missing). The energies are those of the
    ends; an end without an energy (cut, or not run) gives no word."""
    if rh is None or rd is None:
        return None
    Erh = rh.get("E")
    Erd = rd.get("E")
    if Erh is None or Erd is None:
        return None
    if rh.get("row_word") == HEDGEHOG and rd.get("row_word") == HEDGEHOG and abs(Erd - Erh) <= PAIR_REL * abs(Erh):
        return SAME
    if rd.get("row_word") == DEFORMED and Erd < (1.0 - PAIR_REL) * Erh:
        return LOWER
    return None


# ----------------------------------------------------------------------------- a row

def do_row(rid, out, spec=None, half=EN.HALF, cap=CAP, repeat_cap=REPEAT_CAP, deadline=None, guard="default", x_start=None, row=None):
    """One relaxation with its repeat test in the same process, resumable from out/. out/end.json is written at the
    end whatever happened (atomic), except on a power warning (exit 75, the state on disk)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ef = out / "end.json"
    if ef.exists():
        print("already ended:", json.loads(ef.read_text()).get("end"))
        return json.loads(ef.read_text())
    log = make_logger(out / "log.txt")
    spec = dict(ROWS[rid]) if spec is None else spec
    deadline = cap_epoch() if deadline is None else deadline
    N = spec["N"]
    base = dict(id=rid, N=N, h=EN.h_of(N, half), seed=spec.get("seed"), cap=cap, repeat_cap=repeat_cap, deadline=deadline)

    def finish(d):
        d = dict(base, **d)
        d["finished"] = time.time()
        d["peak_rss_gb"] = peak_rss_gb()
        write_json(ef, d)
        log(f"END {d.get('end')} row word {d.get('row_word')}")
        return d

    if time.time() >= deadline and not (out / "cont" / "state.json").exists():
        return finish(dict(end="CUT", reason="not started before the wall cap", node_evals=0))
    row = Row(N, half, seed=spec.get("seed")) if row is None else row
    guard = ST64.power_guard(log) if guard == "default" else guard
    try:
        log(f"starts {rid} {json.dumps(spec)} deadline {deadline:.0f}")
        xs = row.seed() if x_start is None else x_start
        c = run_cont(row, xs, cap, out / "cont", deadline, log, guard)
        d = dict(continuation=c, iteration=c["iteration"], restarts=max(len(c["segments"]) - 1, 0))
        if c["end"] == "CUT":
            d.update(end="CUT", reason=c["reason"], node_evals=evals_of(row))
            return finish(d)
        with np.load(out / "cont" / "end.npz", allow_pickle=False) as z:
            x_end = np.array(z["x"], float)
        r1 = row.read_end(x_end)
        d.update(read=r1, E=r1["E"], parts=r1["parts"], gate=r1["gate"])
        word, need = end_word(c["end"], r1)
        if need:
            log(f"the repeat test runs (continuation end {c['end']}, G {r1['gate']:.3e})")
            rt = repeat_test(row, x_end, r1, out / "repeat", deadline, log, guard, cap=repeat_cap)
            d["repeat_test"] = rt
            word, _ = end_word(c["end"], r1, rt)
            if word == "CUT":
                d["reason"] = "the repeat test was cut at the wall cap"
            else:
                log(f"repeat test {'passed' if rt['passed'] else 'failed'}: {json.dumps(jsonable(rt['checks']))} dE_rel {rt['dE_rel']:.3e}")
        d["end"] = word
        d["row_word"] = row_word(word, r1)
        d["hedgehog_reads"] = dict(DeltaN=r1["DeltaN"], MN=r1["MN"]) if d["row_word"] == HEDGEHOG else None
        d["history_file"] = "cont/history.jsonl"
        d["end_field"] = "cont/end.npz"
        d["node_evals"] = evals_of(row)
        return finish(d)
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001
        import traceback
        log(f"error: {type(e).__name__}: {e}")
        return finish(dict(end="ABNORMAL", reason=f"error: {type(e).__name__}: {e}", traceback=traceback.format_exc(), node_evals=evals_of(row)))


def evals_of(row):
    """Node-evaluations spent by this process: kernel calls (optimizer and reads) times N^3, a degree read counted as one."""
    return float((row.lat.evals + row.lat2.evals + row.reads_done) * row.N ** 3)


def list_rows():
    out = []
    for rid in ROW_ORDER:
        N = ROWS[rid]["N"]
        out.append({"id": rid, "cap_evals": float(UNIT_PER_ITER * (CAP + REPEAT_CAP) * N ** 3), "cap_evals_relaxation": float(UNIT_PER_ITER * CAP * N ** 3),
                    "cap_evals_repeat": float(UNIT_PER_ITER * REPEAT_CAP * N ** 3), "cap_evals_extra": 0.0, "mem_gb": RELAX_MEM_GB[N],
                    "procs": 1, "deps": [], "kind": "relax", "N": N,
                    "argv": [str(HERE / "m5_69_static.py"), "--row", rid, "--out", str(KDIR / "rows" / rid)]})
    return out


# ----------------------------------------------------------------------------- the timing unit's relaxations

def timing_relax(rid, out, iters=50):
    """50 iterations of segment 1 from the row's seed with the reads every 10 iterations; records the wall, the counts
    and the peak resident memory only (no energy, gradient or read value is stored); the state is discarded."""
    spec = ROWS[rid]
    N = spec["N"]
    row = Row(N, seed=spec["seed"])
    x0 = row.seed()
    box = dict(it=0, nfev=0)

    def fun(x):
        box["nfev"] += 1
        return row.fg(x)

    def cb(intermediate_result):
        box["it"] += 1
        if box["it"] % READ_EVERY == 0:
            row.read_light(intermediate_result.x, box["it"], "timing")
        if box["it"] >= iters:
            raise StopIteration

    row.fg(x0)  # compile and warm outside the clock
    row.read_light(x0, 0, "timing")
    t0 = time.time()
    res = minimize(fun, x0, jac=True, method="L-BFGS-B", callback=cb, options=dict(maxiter=iters + 1, maxfun=20 * iters, ftol=SEG1["ftol"],
                                                                                  gtol=SEG1["gtol"], maxcor=SEG1["maxcor"]))
    wall = time.time() - t0
    del res
    d = dict(id=rid, N=N, iterations=box["it"], nfev=box["nfev"], reads=box["it"] // READ_EVERY, wall_s=wall,
             wall_per_unit=wall / (box["it"] * UNIT_PER_ITER * N ** 3), wall_per_kernel_node=None, peak_rss_gb=peak_rss_gb())
    # the kernel alone: three evaluations at the seed (values discarded)
    t0 = time.time()
    for _ in range(3):
        row.fg(x0)
    d["wall_per_kernel_node"] = (time.time() - t0) / (3 * N ** 3)
    write_json(Path(out) / f"relax_{rid}.json", d)
    print(json.dumps(jsonable(d)), flush=True)
    return d


# ----------------------------------------------------------------------------- controls C3, C5, C6

next_try = RAD.next_try
finish_control = RAD.finish_control


def conj(q):
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def c3_inputs(N, half=EN.HALF, Rc=EN.RC_SEED, sep=2.5, seeds=True):
    x, h, X, Y, Z = EN.mesh(N, half)
    hs = EN.set_faces(EN.EN64.tex_q(X, Y, Z, Rc=Rc))
    two = EN.set_faces(EN.EN64.tex_q(X, Y, Z, degree=2, Rc=Rc))
    qa = EN.EN64.tex_q(X, Y, Z, Rc=Rc, centre=(-sep, 0.0, 0.0))
    qb = conj(EN.EN64.tex_q(X, Y, Z, Rc=Rc, centre=(sep, 0.0, 0.0)))
    pair = EN.set_faces(EN.EN64.qmul(qa, qb))
    out = {"hedgehog": (hs, 1), "two_pi": (two, 2), "reversed": (conj(hs), -1), "pair": (pair, 0)}
    if seeds:
        out.update(seed_hedgehog=(EN.hedgehog_seed(N, half=half), 1), seed_deformed=(EN.deformed_seed(N, half=half), 1))
    return out


def degree_read(q):
    lk = EN.link_stats(q)
    d = [int(v) for v in RD64.degree_of(np.ascontiguousarray(q))]
    val = d[0] if (d[0] == d[1] and lk["links_above_half_pi"] == 0) else None
    return dict(points=d, unresolved=lk["links_above_half_pi"], read=val)


def control_C3(out, Ns=(72, 96, 97), flip_seed=6909):
    """C3: at 72, 96 and 97 nodes the degrees 1, 2, -1, 0, 1, 1 at both points of the hedgehog profile, the profile with
    2 pi, the reversed seed (q -> q*), the pair of opposite seeds of compact radius 2 at x = -2.5 and 2.5 fm (their
    product), and the two seeds of section 5. The failing input: each node's sign flipped at random (generator 6909)."""
    n = next_try(out)
    res = dict(id="C3", started=time.time(), grids={})
    ok = True
    fail = False
    rng = np.random.default_rng(flip_seed)
    for N in Ns:
        g = {}
        for k, (q, want) in c3_inputs(N).items():
            r = degree_read(q)
            sg = np.where(rng.random(q.shape[:3]) < 0.5, -1.0, 1.0)[..., None]
            rf = degree_read(q * sg)
            g[k] = dict(expected=want, read=r, flipped=rf, met=bool(r["read"] == want and r["points"] == [want, want]))
            ok &= g[k]["met"]
            fail |= rf["read"] != want or rf["points"] != [want, want]
        res["grids"][str(N)] = g
        print(f"C3 N {N}:", {k: v["read"]["points"] for k, v in g.items()}, "| flipped", {k: v["flipped"]["points"] for k, v in g.items()}, flush=True)
    res["met"] = bool(ok)
    res["fail_input_fails"] = bool(fail)
    res["fail_input_as_plan_says"] = bool(all(any(v["flipped"]["points"] != [v["expected"]] * 2 for v in g.values()) for g in res["grids"].values()))
    return finish_control(out, n, res)


def linear_solve(N, half, theta_b, wm=1.0):
    """The discrete (-Delta_h + mbar^2) theta = 0 with theta = theta_b on the faces, by the type-I sine transform; its
    quadratic energy h^3 [A sum_bonds (d theta / h)^2 + wm D_pi sum_nodes theta^2] (all bonds, all nodes)."""
    import scipy.fft as sfft
    h = EN.h_of(N, half)
    n = N - 2
    m2 = wm * EN.MB ** 2
    k = np.arange(1, n + 1)
    mu = 4.0 * np.sin(np.pi * k / (2.0 * (N - 1))) ** 2 / h ** 2
    lam = mu[:, None, None] + mu[None, :, None] + mu[None, None, :] + m2
    rhs = np.full((n, n, n), -m2 * theta_b)
    phi = sfft.idstn(sfft.dstn(rhs, type=1, norm="ortho") / lam, type=1, norm="ortho")
    th = np.full((N, N, N), theta_b)
    th[1:-1, 1:-1, 1:-1] += phi
    E = 0.0
    for ax in range(3):
        d = np.diff(th, axis=ax)
        E += A * (d * d).sum() / h ** 2
    E += wm * EN.DPI * (th * th).sum()
    return th, float(h ** 3 * E)


def c5_run(work, N=24, half=EN.HALF, angle=0.01, wm=1.0, stop_after=None, log=None):
    """The descent of section 5 on the toy of C5: faces at (cos angle, sin angle, 0, 0), q = 1 inside. Returns the end
    record (with the repeat test) and the linear solve's energy."""
    qb = np.array([np.cos(angle), np.sin(angle), 0.0, 0.0])
    row = Row(N, half, faces=qb, wm=wm, degree=0, rms_clause=False)
    x0 = np.zeros((N - 2) ** 3 * 4)
    x0[0::4] = 1.0
    log = log or make_logger(Path(work) / "log.txt")
    th, Elin = linear_solve(N, half, angle, wm=1.0)
    if stop_after is None:
        rec = do_row("C5", Path(work), spec=dict(N=N, seed=None), half=half, deadline=float("inf"), guard=None, x_start=x0, row=row)
        return rec, Elin
    box = dict(it=0)

    def cb(intermediate_result):
        box["it"] += 1
        if box["it"] >= stop_after:
            raise StopIteration
    res = minimize(row.fg, x0, jac=True, method="L-BFGS-B", callback=cb, options=dict(maxiter=stop_after + 1, maxfun=20 * stop_after,
                                                                                    ftol=SEG1["ftol"], gtol=SEG1["gtol"], maxcor=SEG1["maxcor"]))
    xs = np.asarray(res.x, float)
    r1 = row.read_end(xs)
    rt = repeat_test(row, xs, r1, Path(work) / "stopped_repeat", float("inf"), log, None)
    return dict(iterations=box["it"], read=r1, repeat_test=rt), Elin


def control_C5(out, N=24, half=EN.HALF, angle=0.01):
    """C5: the toy of 24^3 nodes on the box of half-width 5 with the faces at (cos 0.01, sin 0.01, 0, 0) from q = 1
    inside: the end CONVERGED with the repeat test passed and its energy within 1e-3 relative of the linear solve; the
    same descent stopped after 5 iterations fails the repeat test. The failing input of the energy: the mass term
    dropped (the end's energy against the same linear solve)."""
    n = next_try(out)
    work = Path(out) / f"try{n}"
    rec, Elin = c5_run(work / "end", N=N, half=half, angle=angle)
    rel = abs(rec.get("E", np.nan) - Elin) / abs(Elin)
    stopped, _ = c5_run(work / "stopped", N=N, half=half, angle=angle, stop_after=5)
    st_failed = stopped["repeat_test"].get("passed") is False
    fail_rec, _ = c5_run(work / "no_mass", N=N, half=half, angle=angle, wm=0.0)
    rel_f = abs(fail_rec.get("E", np.nan) - Elin) / abs(Elin)
    met = rec.get("end") == "CONVERGED" and bool(rec.get("repeat_test", {}).get("passed")) and rel <= 1e-3 and st_failed
    res = dict(id="C5", started=time.time(), end=dict(word=rec.get("end"), E=rec.get("E"), gate=rec.get("gate"), iteration=rec.get("iteration"),
                                                       repeat=rec.get("repeat_test", {}).get("checks")),
               E_linear=Elin, rel=rel, stopped=dict(iterations=stopped["iterations"], passed=stopped["repeat_test"].get("passed"),
                                                     checks=stopped["repeat_test"].get("checks"), dE_rel=stopped["repeat_test"].get("dE_rel")),
               met=bool(met), fail_input=dict(what="the mass term dropped", end=fail_rec.get("end"), E=fail_rec.get("E"), rel=rel_f))
    res["fail_input_fails"] = bool(rel_f > 1e-3)
    res["fail_input_as_plan_says"] = res["fail_input_fails"]
    print(f"C5: end {rec.get('end')} E {rec.get('E')} linear {Elin} rel {rel:.2e}; stopped after 5: repeat passed {stopped['repeat_test'].get('passed')};"
          f" without the mass term rel {rel_f:.2e}", flush=True)
    return finish_control(out, n, res)


def control_C6(out, twist_N=96):
    """C6: the placed ball of radius 5 (control R2) at 72, 96, 144 centered at (0.31, 0.17, 0.07) h: the energy centroid
    at the offset within 1e-3 h (plan time below 5e-5 h); the three-grid fit of r_E within 1e-4 relative of the
    continuum (R2's; plan 0.665789); the twist (cos k x, sin k x, 0, 0), k = 0.5 fm^-1, on every node of the 96 grid:
    the largest link angle k h to 1e-12 relative; the placed field at 96 with the interior node nearest the center set
    to -q reads UNRESOLVED LINK. The failing inputs: the density without its sextic term (the fit of r_E); the link
    angle read as |q_n - q_m|."""
    n = next_try(out)
    prof = EN.control_profile("ball5")
    r2 = EN.control_result("R2")
    rE_c = r2["r_E_continuum"]
    rows = {}
    rE, rE_f = [], []
    cen_ok = True
    for N in EN.GRID_NS:
        x, h = EN.grid(N)
        off = np.array(EN.OFFSET_D) * h
        q = EN.placed(N, *prof, center=tuple(off))
        c, r, _ = EN.centroid_rE(q, x, h)
        cf, rf, _ = EN.centroid_rE(q, x, h, w3=0.0)
        err = float(np.abs(c - off).max() / h)
        cen_ok &= err <= 1e-3
        rows[str(N)] = dict(centroid=c.tolist(), offset=off.tolist(), err_spacings=err, r_E=r, r_E_without_sextic=rf)
        rE.append(r)
        rE_f.append(rf)
    hs = [EN.h_of(N) for N in EN.GRID_NS]
    fit = EN.fit3(hs, rE)
    fit_f = EN.fit3(hs, rE_f)
    rel = (fit[0] - rE_c) / rE_c
    rel_f = (fit_f[0] - rE_c) / rE_c
    N = twist_N
    x, h = EN.grid(N)
    X = np.meshgrid(x, x, x, indexing="ij")[0]
    k = 0.5
    tw = np.stack([np.cos(k * X), np.sin(k * X), 0 * X, 0 * X], -1)
    la = EN.link_stats(tw)["largest_angle"]
    la_rel = abs(la - k * h) / (k * h)
    chord = float(np.sqrt(((tw[1:] - tw[:-1]) ** 2).sum(-1)).max())
    chord_rel = abs(chord - k * h) / (k * h)
    qf = EN.placed(N, *prof)
    i0 = int(np.argmin(np.abs(x)))
    qf[i0, i0, i0] *= -1.0
    fl = EN.link_stats(qf)
    met = cen_ok and abs(rel) <= 1e-4 and la_rel <= 1e-12 and fl["links_above_half_pi"] > 0
    res = dict(id="C6", started=time.time(), grids=rows, fit_rE=fit, rE_continuum=rE_c, rE_plan=0.665789, rel=rel, twist=dict(k=k, h=h, angle=la, rel=la_rel),
               flipped=fl, met=bool(met), plan_time=dict(centroid="below 5e-5 h", fit_rE=0.665781),
               fail_input=dict(without_sextic=dict(fit=fit_f, rel=rel_f), chord=dict(angle=chord, rel=chord_rel)))
    res["fail_input_fails"] = bool(abs(rel_f) > 1e-4 and chord_rel > 1e-12)
    res["fail_input_as_plan_says"] = res["fail_input_fails"]
    print(f"C6: centroid errors {[round(v['err_spacings'], 6) for v in rows.values()]} h; r_E fit {fit[0]:.6f} vs {rE_c:.6f} ({rel:+.1e}); twist {la_rel:.1e};"
          f" flipped {fl['links_above_half_pi']} links | without sextic {rel_f:+.1e}, chord {chord_rel:.1e}", flush=True)
    return finish_control(out, n, res)


CONTROLS = dict(C3=control_C3, C5=control_C5, C6=control_C6)


# ----------------------------------------------------------------------------- the script's own checks

def _rec(word, E, row_w=None):
    return dict(end=word, E=E, row_word=row_w)


def selftest(tmp):
    out = {}
    ok = True
    log = make_logger(Path(tmp) / "selftest_log.txt")
    # (a) the words on synthetic records (one input per rule that must not reach it)
    rd = dict(degree_one=True, gate=5e-5, spread=1e-4)
    cases = [("CUT", rd, None, "CUT"), ("CONVERGED", dict(rd, degree_one=False), None, "B LOST"), ("CAPPED", rd, None, "CAPPED"),
             ("CAPPED", dict(rd, degree_one=False), None, "B LOST"), ("ABNORMAL", dict(rd, gate=0.5), None, "ABNORMAL"),
             ("BAND", dict(rd, gate=0.02), None, "ABNORMAL"),
             ("CONVERGED", rd, dict(passed=True), "CONVERGED"), ("CONVERGED", rd, dict(passed=False), "LOOSE"),
             ("BAND", dict(rd, gate=3e-3), dict(passed=True), "SETTLED"), ("BAND", dict(rd, gate=3e-3), dict(passed=False), "LOOSE"),
             ("BAND", dict(rd, gate=3e-3), dict(end="CUT"), "CUT")]
    got = []
    for ce, r, rt, want in cases:
        w, need = end_word(ce, r)
        if rt is not None:
            w, _ = end_word(ce, r, rt)
        got.append((ce, want, w))
        ok &= w == want
    out["end_words"] = got
    rw = [(row_word("CONVERGED", rd), HEDGEHOG), (row_word("SETTLED", dict(rd, spread=2e-3)), DEFORMED), (row_word("LOOSE", rd), None),
          (row_word("CONVERGED", dict(rd, degree_one=False)), None), (row_word("CAPPED", rd), None)]
    ok &= all(a == b for a, b in rw)
    out["row_words"] = rw
    pw = [(pair_word(_rec("CONVERGED", 100.0, HEDGEHOG), _rec("CONVERGED", 100.00005, HEDGEHOG)), SAME),
          (pair_word(_rec("CONVERGED", 100.0, HEDGEHOG), _rec("CONVERGED", 100.0002, HEDGEHOG)), None),
          (pair_word(_rec("CONVERGED", 100.0, HEDGEHOG), _rec("CONVERGED", 99.9998, HEDGEHOG)), None),
          (pair_word(_rec("CONVERGED", 100.0, HEDGEHOG), _rec("SETTLED", 99.9998, DEFORMED)), LOWER),
          (pair_word(_rec("CONVERGED", 100.0, HEDGEHOG), _rec("SETTLED", 99.99995, DEFORMED)), None),
          (pair_word(_rec("CONVERGED", 100.0, HEDGEHOG), _rec("LOOSE", 99.0, None)), None),
          (pair_word(_rec("CUT", None, None), _rec("SETTLED", 99.0, DEFORMED)), None)]
    ok &= all(a == b for a, b in pw)
    out["pair_words"] = pw
    r1 = dict(E=100.0, I_mean=50.0, rms=0.5, centroid=[0.0, 0.0, 0.0], degree_one=True)
    rc = [(repeat_compare(0.1, r1, dict(r1))["passed"], True),
          (repeat_compare(0.1, r1, dict(r1, E=100.0 + 2e-7))["passed"], False),
          (repeat_compare(0.1, r1, dict(r1, I_mean=50.001))["passed"], False),
          (repeat_compare(0.1, r1, dict(r1, rms=0.50002))["passed"], False),
          (repeat_compare(0.1, r1, dict(r1, centroid=[0.006, 0.0, 0.0]))["passed"], False),
          (repeat_compare(0.1, r1, dict(r1, degree_one=False))["passed"], False)]
    ok &= all(a == b for a, b in rc)
    out["repeat_clauses"] = rc
    # (b) a small relaxation on a toy that is not a row (16^3 nodes, half-width 2.5, hedgehog seed of the box): the
    # continuation, the repeat test, the reads, the end file; then a process killed after a checkpoint resumes
    N, half = 24, 2.0
    rec = do_row("toy16", Path(tmp) / "toy16", spec=dict(N=N, seed="hedgehog"), half=half, cap=400, repeat_cap=200, deadline=float("inf"), guard=None)
    out["toy16"] = dict(end=rec["end"], row_word=rec.get("row_word"), iteration=rec.get("iteration"), gate=rec.get("gate"), E=rec.get("E"),
                        repeat=rec.get("repeat_test", {}).get("checks"), degree=rec.get("read", {}).get("degree"), spread=rec.get("read", {}).get("spread"))
    ok &= rec["end"] in ("CONVERGED", "SETTLED", "LOOSE", "CAPPED") and rec.get("read", {}).get("degree") == [1, 1]
    ok &= (Path(tmp) / "toy16" / "end.json").exists()
    # resume: a run cut at a deadline in the past at its first checkpoint boundary, then resumed to the same end
    rowA = Row(N, half, seed="hedgehog")
    t_cut = time.time() + 0.05
    recA = do_row("toyA", Path(tmp) / "toyA", spec=dict(N=N, seed="hedgehog"), half=half, cap=120, repeat_cap=60, deadline=t_cut, guard=None, row=rowA)
    cut_ok = recA["end"] == "CUT"
    (Path(tmp) / "toyA" / "end.json").unlink()
    recB = do_row("toyA", Path(tmp) / "toyA", spec=dict(N=N, seed="hedgehog"), half=half, cap=120, repeat_cap=60, deadline=float("inf"), guard=None)
    recC = do_row("toyC", Path(tmp) / "toyC", spec=dict(N=N, seed="hedgehog"), half=half, cap=120, repeat_cap=60, deadline=float("inf"), guard=None)
    (Path(tmp) / "toyC" / "end.json").unlink()
    recC2 = do_row("toyC", Path(tmp) / "toyC", spec=dict(N=N, seed="hedgehog"), half=half, cap=120, repeat_cap=60, deadline=float("inf"), guard=None)
    ok &= recC2["end"] == recC["end"] and recC2.get("iteration") == recC.get("iteration") and recC2.get("E") == recC.get("E")
    out["resume"] = dict(cut=recA["end"], rerun_after_end=dict(end=recC2["end"], iteration=recC2.get("iteration")), cut_iteration=recA.get("iteration"), resumed=recB["end"], resumed_iteration=recB.get("iteration"),
                         straight=recC["end"], straight_iteration=recC.get("iteration"),
                         resumes=recB.get("continuation", {}).get("resumes"))
    ok &= cut_ok and recB["end"] != "CUT" and bool(recB.get("continuation", {}).get("resumes")) and recC["end"] != "CUT"
    # (c) the C5 machinery on another toy (16^3 nodes, half-width 4, angle 0.02)
    rec5, Elin = c5_run(Path(tmp) / "c5toy", N=16, half=4.0, angle=0.02, log=log)
    st5, _ = c5_run(Path(tmp) / "c5toy_stopped", N=16, half=4.0, angle=0.02, stop_after=5, log=log)
    out["c5_toy"] = dict(end=rec5["end"], E=rec5.get("E"), Elin=Elin, rel=abs(rec5.get("E", 0) - Elin) / Elin, stopped_passed=st5["repeat_test"].get("passed"))
    ok &= rec5["end"] == "CONVERGED" and out["c5_toy"]["rel"] < 1e-3 and st5["repeat_test"].get("passed") is False
    # (d) the C3 inputs at 20 and 21 nodes (not the control's grids; the profile with 2 pi needs a finer spacing than
    # these grids give on the box of half-width 5, so it is read at 24 nodes on half-width 2.2 and 2.3)
    for N in (20, 21):
        dd = {k: degree_read(q)["points"] for k, (q, want) in c3_inputs(N).items() if k != "two_pi"}
        want = {k: [w, w] for k, (q, w) in c3_inputs(N).items() if k != "two_pi"}
        out[f"c3_{N}"] = dd
        ok &= dd == want
    for half in (2.2, 2.3):
        q2, w2 = c3_inputs(24, half=half, seeds=False)["two_pi"]
        out[f"c3_two_pi_{half}"] = degree_read(q2)
        ok &= degree_read(q2)["read"] == 2
    out["ok"] = bool(ok)
    print("static selftest", "PASSED" if ok else "FAILED", json.dumps(jsonable(out))[:4000], flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--list-rows", action="store_true")
    ap.add_argument("--row")
    ap.add_argument("--timing-relax")
    ap.add_argument("--control")
    ap.add_argument("--out")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.list_rows:
        print(json.dumps(list_rows()))
        return
    if a.selftest:
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            r = selftest(tmp)
        if a.out:
            write_json(Path(a.out), r)
        sys.exit(0 if r["ok"] else 1)
    if a.row:
        if a.row not in ROWS:
            raise SystemExit(f"unknown row {a.row}")
        do_row(a.row, Path(a.out) if a.out else KDIR / "rows" / a.row)
        return
    if a.timing_relax:
        timing_relax(a.timing_relax, Path(a.out) if a.out else KDIR / "timing")
        return
    if a.control:
        if a.control not in CONTROLS:
            raise SystemExit(f"unknown control {a.control}")
        CONTROLS[a.control](Path(a.out) if a.out else KDIR / "controls" / a.control)
        return
    ap.print_help()


if __name__ == "__main__":
    main()
