"""M5.62 part D (the plan of M5.60): one chain (or one K5 re-relaxation) per process, single thread; the end rules of
plan section 1; the status reads, the controls that are chains (C7, C8, C9) and the scheduler that queues the rows of
plan section 7 on the task's launcher; control C0 under --c0.

The descent is M5.57's: `run` and `converged` of m5_57_relax.py are imported unchanged (L-BFGS-B, maxcor 10, ftol 0,
gtol 1e-7 with the factor h^3, maxfun 1.25 times the cap, the gate G, the minor torque, the restarts, rules (a) to
(c), the second step, the stops). This part replaces, at the stops, the readers that `run` calls (route_read,
major_read, own_tube) with readers that know the one-ring moment D'_nu and the grid H2, and adds:

  CONVERGED (d)  the last end by an abnormal line search after the restarts, G <= 1e-5, the second step met, the
                 torque met, and K5 met (a K5 relaxation is judged by (a) to (c) only; no K5 of a K5)
  STALLED        an end after the restarts, under the iteration cap, that meets none of (a) to (d)
  CAPPED         the iteration cap (or the optimizer's evaluation cap, 1.25 times it); CUT at the task's wall cap
  the second step of a chain with no hold leaves out the D' clause (printed)
  K5             1e-4 normal noise, default_rng(62700 + n), the row's hold, cap 10000
  noise          1e-4 normal draws on each free component, default_rng(62400 + n); continuation rungs, refinement
                 starts and the starts of rows 3 and 5 none
  stop flag      at each stop the file named by M5_62_STOP_FLAG is read; when it exists the state is saved and the
                 row's end file reads CUT

Usage (cwd: the research folder):
  python m5_62_d_relax.py --row N | --k5 N | --list | --tick | --c0 [--try N]
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m5_51_action as A  # noqa: E402
import m5_51_reads as RD  # noqa: E402
import m5_56_turn as T  # noqa: E402
import m5_57_hold as H  # noqa: E402
import m5_57_relax as R57  # noqa: E402
import m5_62_d_hold as DH  # noqa: E402

RES = HERE.parent
KD = DH.KD
CHAINS = KD / "chains"
POOL = KD.parent / "pool"
PY = sys.executable
R57.WORK = CHAINS

IN_T = [23.5, 21.5, 19.5, 17.5, 15.5, 14.5, 13.5, 12.5, 11.5, 9.5, 7.5, 5.5, 3.5, 1.5]
OUT_T = [9.5, 11.5, 13.5, 15.5, 19.5, 23.5]
C9_T = [19.5, 15.5, 11.5]
SEC_T = [19.5, 14.5, 11.5]
JS = [1, 2, 4, 6]
MU = 20.0


# ----------------------------------------------------------------------------- the readers at the stops

def route_read(j, m6, it, major):
    """M5.57's route read, with the held moment of this part (D'_nu on the one-ring rows, D' on the pair rows)."""
    m6 = np.asarray(m6, float).reshape(j.N, j.N, j.N, 6)
    p = j.E.evaluate(m6, need_grad=True)
    G = float(np.abs(p["grad"]).max() / j.h ** 3)
    out = dict(iteration=it, major=bool(major), U=p["U"], U4=p["U4"], UV=p["UV"], ULV=p["ULV"], E=p["E"], gate=G)
    out["torque"] = H.torque(j.mod, None, m6, j.mod.gU)
    eig = T.eigs(m6)
    if j.onering:
        out.update(Dprime=DH.dprime_nu(m6, j.x, j.nu, eig=eig)["value"])
    else:
        dp = H.dprime(m6, j.x, eig=eig)
        out.update(Dprime=dp["D"], Dprime_plus=dp["Dp"], Dprime_minus=dp["Dm"], offset=dp["Dp"] - dp["Dm"])
    if j.held:
        out.update(f=p["f"], F=p["F"], hold_energy=p["hold_energy"], gate_threshold=j.E.gate_threshold(p["F"]))
    else:
        out["gate_threshold"] = 1e-3
    if major:
        out.update(major_read(j, m6, eig))
    return out


def major_read(j, m6, eig):
    out = {}
    if j.onering:
        r = RD.read_state(m6, j.x, float(j.x[-1]), "mid", with_grad=False)
        keep = ("RL", "center", "normal", "line_regime", "line_gmax", "halfturn_all", "cls", "one_ring", "all_crossings", "far_nodes", "degree")
        out.update({"line_reader_" + k: r.get(k) for k in keep})
        out.update(one_ring=r.get("one_ring"), cls=r.get("cls"))
        fit = DH.ring_fit(m6, j.x)
        out.update(center=None if fit is None else fit["c"].tolist(), normal=None if fit is None else fit["nu"].tolist(),
                   RL=None if fit is None else fit["RL"], fit_regime=None if fit is None else fit["regime"],
                   fit_components=None if fit is None else fit["components"])
        out["dprime_regime"] = H.dprime_regime(m6, j.x, eig=eig)
        return out
    pr = T.two_ring_reader(m6, j.x)
    out["pair"] = pr
    out["dprime_regime"] = H.dprime_regime(m6, j.x, eig=eig)
    dc = pr.get("separation") if pr["word"] != "ONE OBJECT" and pr.get("separation") is not None else 0.0
    out["dmoment"] = H.dmoment(m6, j.x, dc, eig=eig)
    if pr.get("separation") is not None:
        out["s"] = pr["separation"]
    return out


def own_tube(j, e):
    if j.onering:
        if e.get("RL") is None:
            return np.zeros(j.free.shape, bool)
        return T.tubes(j.x, [dict(c=np.asarray(e["center"]), nu=np.asarray(e["normal"]), RL=e["RL"])])
    rings = (e.get("pair") or {}).get("rings") or []
    return T.tubes(j.x, [dict(c=np.asarray(q["c"]), nu=np.asarray(q["nu"]), RL=q["RL"]) for q in rings]) if rings else np.zeros(j.free.shape, bool)


R57.route_read = route_read
R57.major_read = major_read
R57.own_tube = own_tube


# ----------------------------------------------------------------------------- the rows of plan section 7

def build_rows():
    R = {}

    def add(n, name, grid, kind, start, cap=10000, noise=False, form="pair", target=None, mu=MU, **kw):
        R[n] = dict(n=n, name=name, grid=grid, kind=kind, start=start, cap=cap, noise=noise, form=form, target=target,
                    mu=mu if kind == "held" else None, **kw)
    add(1, "B05t", "P", "free", ("interp57", "r06_F375"), 30000, True, group="branch", spacing=0.5)
    add(2, "B05h", "P", "free", ("hybrid", ("start", 1), ("s56", 30)), 30000, True, group="branch", spacing=0.5)
    add(3, "B375c", "P375", "free", ("interp56", 30), 30000, False, group="branch", spacing=0.375)
    add(4, "B375h", "P375", "free", ("hybrid", ("e57", "r06_F375"), ("start", 3)), 30000, True, group="branch", spacing=0.375)
    add(5, "R375m2", "P375", "free", ("e57", "k5_r07_M375"), 10000, False, group="merged", spacing=0.375)
    add(6, "R375mK5", "P375", "free", ("e57", "k5_r07_M375"), 10000, True, group="merged", spacing=0.375)
    for base, grid, ref, sp in ((11, "H1", 22, 0.5), (21, "H2", 24, 0.375)):
        for i, jj in enumerate(JS):
            add(base + i, f"C7{'H1' if grid == 'H1' else 'H2'}d{jj}", grid, "held", ("s56", ref), noise=True, form="nu", target=("a", jj),
                group="C7", spacing=sp, j=jj, start_type="direct")
            add(base + 4 + i, f"C7{'H1' if grid == 'H1' else 'H2'}m{jj}", grid, "held", ("moved56", ref, jj), noise=True, form="nu", target=("a", jj),
                group="C7", spacing=sp, j=jj, start_type="moved")
        add(base + 8, f"C7{'H1' if grid == 'H1' else 'H2'}r2", grid, "release", ("end", base + 1), noise=True, form="nu", group="C7", spacing=sp, j=2)
        add(base + 9, f"C7{'H1' if grid == 'H1' else 'H2'}r6", grid, "release", ("end", base + 3), noise=True, form="nu", group="C7", spacing=sp, j=6)
    for base, grid, sp in ((31, "P", 0.5), (41, "P375", 0.375)):
        tag = "05" if sp == 0.5 else "375"
        for k in range(1, 5):
            add(base + k - 1, f"C8_{tag}c{k}", grid, "held", ("ref", sp) if k == 1 else ("end", base + k - 2), noise=False, target=("t", k), group="C8",
                spacing=sp, k=k, start_type="continuation")
            add(base + 3 + k, f"C8_{tag}m{k}", grid, "held", ("halves_ref", sp, ("k", k)), noise=True, target=("t", k), group="C8", spacing=sp, k=k,
                start_type="moved")
        add(base + 8, f"C8_{tag}r2", grid, "release", ("end", base + 1), noise=True, group="C8", spacing=sp, k=2)
        add(base + 9, f"C8_{tag}r4", grid, "release", ("end", base + 3), noise=True, group="C8", spacing=sp, k=4)
    for off, grid, sp in ((0, "P", 0.5), (30, "P375", 0.375)):
        tag = "05" if sp == 0.5 else "375"
        for i, t in enumerate(IN_T):
            add(51 + off + i, f"I{tag}_{t}", grid, "held", ("decided",), target=t, group="ladder", ladder="in", spacing=sp, pos=i)
        for i, t in enumerate(OUT_T):
            add(65 + off + i, f"O{tag}_{t}", grid, "held", ("decided",), target=t, group="ladder", ladder="out", spacing=sp, pos=i)
        for i, t in enumerate(C9_T):
            add(71 + off + i, f"C9_{tag}_{t}", grid, "held", ("same_start", 51 + off + IN_T.index(t)), target=t, mu=1.0, group="C9", spacing=sp,
                pair_with=51 + off + IN_T.index(t))
        for i, t in enumerate(SEC_T):
            add(74 + off + i, f"S{tag}_{t}", grid, "held", ("decided",), target=t, group="second", spacing=sp, pair_with=51 + off + IN_T.index(t))
        add(77 + off, f"Rel{tag}_in", grid, "release", ("decided",), noise=True, group="ladder_release", spacing=sp, ladder="in")
        add(78 + off, f"Rel{tag}_out", grid, "release", ("decided",), noise=True, group="ladder_release", spacing=sp, ladder="out")
    for n in (1, 2, 3, 4):
        add(200 + n, R[n]["name"] + "res", R[n]["grid"], "free", ("resume", n), 30000, False, group="branch_resume", spacing=R[n]["spacing"], resumes=n)
    return R


ROWS = build_rows()


def cname(n):
    return f"r{n:03d}_{ROWS[n]['name']}"


def kname(n, k5=False):
    return ("k5_" if k5 else "") + cname(n)


# ----------------------------------------------------------------------------- records

def decisions():
    f = KD / "decisions.json"
    return json.loads(f.read_text()) if f.exists() else {}


def save_decisions(d):
    tmp = KD / "decisions.json.tmp"
    tmp.write_text(json.dumps(d, indent=1, default=T._jsonable) + "\n")
    os.replace(tmp, KD / "decisions.json")


def load_rec(name):
    f = CHAINS / f"{name}.json"
    if not f.exists():
        return None
    try:
        d = json.loads(f.read_text())
    except json.JSONDecodeError:
        return None
    return d if d.get("finished") else None


def rec(n, k5=False):
    return load_rec(kname(n, k5))


def end_field(n, k5=False):
    name = kname(n, k5)
    r = load_rec(name)
    z = np.load(CHAINS / name / r["end_file"], allow_pickle=False)
    return np.asarray(z["m6"], float)


def last_field(n):
    """The last saved state of row n (its end, or its last stop)."""
    name = kname(n)
    st = json.loads((CHAINS / name / "state.json").read_text())
    if (CHAINS / name / "end.npz").exists():
        f = "end.npz"
    else:
        f = [s for s in st["saved"] if not s.get("deleted")][-1]["file"]
    return np.asarray(np.load(CHAINS / name / f, allow_pickle=False)["m6"], float)


class NotRun(Exception):
    pass


def write_rec(name, d):
    CHAINS.mkdir(parents=True, exist_ok=True)
    tmp = CHAINS / f"{name}.json.tmp"
    tmp.write_text(json.dumps(d, indent=1, default=T._jsonable) + "\n")
    os.replace(tmp, CHAINS / f"{name}.json")


def write_not_run(n, reason, k5=False, word="NOT RUN"):
    write_rec(kname(n, k5), dict(name=kname(n, k5), row=n, k5=k5, finished=True, end_state=word, reason=reason))


# ----------------------------------------------------------------------------- references and fields

_C = {}


def free_one(grid):
    """The free one-ring reference of C7: M5.56 row 22 (H1) or row 24 (H2): field, end reads, nu, D'_nu."""
    if grid not in _C:
        row = 22 if grid == "H1" else 24
        m6, x, r = H.load56(row)
        nu, snapped = DH.axis_snap(r["end"]["normal"])
        _C[grid] = dict(m6=m6, x=x, rec=r, end=r["end"], nu=nu, snapped=snapped, Dnu=DH.dprime_nu(m6, x, nu)["value"], row=row)
    return _C[grid]


def ref_field(dec_ref):
    src = dec_ref["source"]
    if src.startswith("m5_56:"):
        return H.load56(int(src.split(":")[1]))[0]
    if src.startswith("m5_57:"):
        return DH.load57(src.split(":")[1])[0]
    return end_field(int(src.split(":")[1]))


def r375m():
    if "r375m" not in _C:
        m6, x, r = DH.load57("k5_r07_M375")
        _C["r375m"] = (m6, x, r)
    return _C["r375m"]


def start_field(n, spec, dec, x, hold):
    """The clean start of row n (before noise) and its description."""
    st = spec["start"]
    kind = st[0]
    if kind == "decided":
        ds = dec.get("start", {}).get(str(n))
        if ds is None:
            raise NotRun("not run: no decision")
        if isinstance(ds, str):
            raise NotRun(ds)
        st = tuple(tuple(v) if isinstance(v, list) else v for v in ds)
        kind = st[0]
    if kind == "interp57":
        m6, xs, _ = DH.load57(st[1])
        return DH.reset_faces(H.interp(m6, xs, x), hold), dict(start=f"M5.57 {st[1]} interpolated (order 3), faces reset")
    if kind == "interp56":
        m6, xs, _ = H.load56(st[1])
        return DH.reset_faces(H.interp(m6, xs, x), hold), dict(start=f"M5.56 row {st[1]} interpolated (order 3), faces reset")
    if kind == "e57":
        m6, xs, _ = DH.load57(st[1])
        assert np.allclose(xs, x)
        return DH.reset_faces(m6, hold), dict(start=f"M5.57 {st[1]}")
    if kind == "s56":
        m6, xs, _ = H.load56(st[1])
        assert np.allclose(xs, x)
        return DH.reset_faces(m6, hold), dict(start=f"M5.56 row {st[1]}")
    if kind == "start":
        m6, _ = start_field(st[1], ROWS[st[1]], dec, x, hold)
        return m6, dict(start=f"the start of row {st[1]}")
    if kind == "hybrid":
        p, _ = start_field(n, dict(start=st[1]), dec, x, hold)
        m, _ = start_field(n, dict(start=st[2]), dec, x, hold)
        return DH.hybrid(p, m, x, hold), dict(start=f"hybrid: {st[1]} at x > 0, {st[2]} at x <= 0, faces reset")
    if kind == "moved56":
        fo = free_one(spec["grid"])
        b = (2 * st[2] - 1) * (x[1] - x[0]) / 2
        return DH.translate(fo["m6"], x, b * fo["nu"], hold), dict(start=f"M5.56 row {st[1]} moved by {b} along nu", shift=b)
    if kind == "end":
        r = rec(st[1])
        if r is None or r.get("end_state") in ("NOT RUN", "DIED"):
            raise NotRun(f"not run: no source (row {st[1]})")
        if r.get("end_state") == "CUT":
            raise NotRun("not run: the task's cap")
        return DH.reset_faces(end_field(st[1]), hold), dict(start=f"the end of row {st[1]}")
    if kind == "child":
        r = rec(st[1])
        if r is None or r.get("end_state") in ("NOT RUN", "DIED", "CUT"):
            raise NotRun("not run: no parent")
        xs = DH.axis_of(ROWS[st[1]]["grid"])
        return DH.reset_faces(H.interp(end_field(st[1]), xs, x), hold), dict(start=f"refinement start from row {st[1]}")
    if kind == "ref":
        R = dec.get(f"R{'50' if st[1] == 0.5 else '375'}")
        if R is None:
            raise NotRun("not run: no reference")
        return DH.reset_faces(ref_field(R), hold), dict(start=f"the reference {R['name']}")
    if kind == "halves_ref":
        R = dec.get(f"R{'50' if st[1] == 0.5 else '375'}")
        h = x[1] - x[0]
        b = (2 * st[2][1] - 1.5) * h if st[2][0] == "k" else (R["Dprime"] - st[2][1]) / 2
        return DH.halves_toward(ref_field(R), x, b, hold), dict(start=f"the reference {R['name']}, each half moved toward the mid-plane by {b}", shift=b)
    if kind == "r375m":
        m6, xs, _ = r375m()
        return DH.reset_faces(m6, hold), dict(start="R375m (the end of M5.57's K5 of M375)")
    if kind == "resume":
        r = rec(st[1])
        return DH.reset_faces(last_field(st[1]), hold), dict(start=f"the last state of row {st[1]} ({r.get('end_state')})")
    if kind == "same_start":
        m6, info = start_field(st[1], ROWS[st[1]], dec, x, hold)
        info = dict(info, start=f"the start of row {st[1]}: " + info["start"])
        return m6, info
    raise ValueError(st)


def target_of(n, spec, dec, x):
    t = spec.get("target")
    if t is None:
        return None
    if isinstance(t, (int, float)):
        return float(t)
    if t[0] == "a":
        fo = free_one(spec["grid"])
        return fo["Dnu"] + (2 * t[1] - 1) * (x[1] - x[0]) / 2
    if t[0] == "t":
        R = dec.get(f"R{'50' if spec['spacing'] == 0.5 else '375'}")
        return R["Dprime"] - (4 * t[1] - 3) * (x[1] - x[0])
    raise ValueError(t)


def noise_of(n, spec, dec):
    """The noise seed of row n's start (None: no noise)."""
    st = spec["start"]
    if st[0] == "same_start":
        return noise_of(st[1], ROWS[st[1]], dec)
    if st[0] == "decided":
        ds = dec.get("start", {}).get(str(n))
        if not isinstance(ds, list):
            return None
        if spec["kind"] == "release":
            return 62400 + n
        if ds[0] in ("end", "child", "ref", "resume", "e57", "r375m", "s56"):
            return None
        return 62400 + n
    return (62400 + n) if spec["noise"] else None


def build(n, k5=False):
    spec = dict(ROWS[n])
    dec = decisions()
    j = R57.Job()
    j.n, j.spec, j.k5 = n, spec, k5
    j.name = kname(n, k5)
    j.grid = spec["grid"]
    j.x = DH.axis_of(j.grid)
    j.h = j.x[1] - j.x[0]
    j.N = len(j.x)
    j.info = {}
    j.onering = j.grid in ("H1", "H2")
    j.nu = free_one(j.grid)["nu"] if j.onering else None
    hold = DH.far_of(j.grid, j.x)
    j.mod = H.make_model(j.x, hold)
    if k5:
        r = rec(n)
        if r is None or r.get("end_state") in ("NOT RUN", "DIED", "CUT"):
            raise NotRun("not run: no end to re-relax")
        m6 = end_field(n)
        j.info.update(start=f"K5 of row {n}: its end with noise")
    else:
        m6, info = start_field(n, spec, dec, j.x, hold)
        j.info.update(info)
    m6 = j.mod.hold_faces(m6)
    j.hold6 = hold
    j.free = j.mod.mask.copy()
    j.held = spec["kind"] == "held"
    j.target = target_of(n, spec, dec, j.x) if j.held else None
    j.mu = spec["mu"] if j.held else None
    j.form = "nu" if j.onering else "pair"
    j.E = DH.Held(j.mod, j.x, j.target, j.mu, j.form, j.nu)
    j.start_clean = m6.copy()
    j.noise_seed = (62700 + n) if k5 else noise_of(n, spec, dec)
    j.cap = 10000 if k5 else spec["cap"]
    j.collar = None
    return j


# ----------------------------------------------------------------------------- the end rules

def cap_epoch():
    return int((POOL / "cap_epoch.txt").read_text().strip())


class Guard:
    """The stop flag of the task's launcher, read at each stop, and M5.57's optional power-warning hook."""

    def __init__(self, ups):
        self.ups = ups
        self.why = None

    def wrap_up(self):
        flag = os.environ.get("M5_62_STOP_FLAG")
        if flag and os.path.exists(flag):
            self.why = "stop"
            return True
        if self.ups is not None:
            try:
                if self.ups.wrap_up():
                    self.why = "power"
                    return True
            except Exception:  # noqa: BLE001
                pass
        return False


def classify(j, r, work):
    """The end word of section 1 for one chain, as far as the chain itself decides it (rule (d) waits for K5)."""
    ss = r.get("second_step") or {}
    if not j.held and ss.get("checks"):
        ss["ok_with_the_Dprime_clause"] = ss["ok"]
        ss["ok"] = bool(all(v for k, v in ss["checks"].items() if k != "Dprime"))
        ss["Dprime_clause_left_out"] = True
        r["second_step"] = ss
        r["converged_check"] = R57.converged(j, r, work)
    cc = r["converged_check"]
    e = r["end"]
    msg = str(r["message"]).upper()
    r["run_end_state"] = r.get("end_state")
    rule = None
    if r.get("cut_by_wall"):
        word = "CUT"
    elif r.get("ended_at_cap") or msg in ("CAP", "MAXFUN") or "TOTAL NO" in msg or "EXCEEDS LIMIT" in msg:
        word = "CAPPED"
    elif cc["converged"]:
        word = "CONVERGED"
        rule = "a" if cc["rule_a"] else ("b" if cc["rule_b"] else "c")
    elif "ABNORMAL" in msg and e["gate"] <= 1e-5 and cc["torque_ok"] and ss.get("ok") is not False and not j.k5 and j.n != 6:
        word = "D_CANDIDATE"
    else:
        word = "STALLED"
    r["end_state"] = word
    r["rule"] = rule
    return r


def run_row(n, k5=False, cap=None):
    name = kname(n, k5)
    work = CHAINS / name
    jf = CHAINS / f"{name}.json"
    if load_rec(name) is not None:
        print("already finished")
        return
    work.mkdir(parents=True, exist_ok=True)
    logf = open(work / "log.txt", "a")

    def log(msg):
        line = f"[{time.strftime('%m-%d %H:%M:%S')}] {name} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    try:
        j = build(n, k5=k5)
    except NotRun as err:
        write_rec(name, dict(name=name, row=n, k5=k5, finished=True, end_state="NOT RUN", reason=str(err)))
        log(f"NOT RUN: {err}")
        return
    ups = None
    try:
        sys.path.insert(0, os.path.expanduser("~/Library/Application Support/UPSSentinel"))
        import ups_guard
        ups_guard.register()
        ups = ups_guard
    except Exception as e:  # noqa: BLE001
        log(f"no power guard: {e}")
    guard = Guard(ups)
    rec_ = dict(name=name, row=n, k5=k5, chain=ROWS[n]["name"], grid=j.grid, kind=ROWS[n]["kind"], group=ROWS[n].get("group"),
                spacing=ROWS[n].get("spacing"), target=j.target, mu=j.mu, form=j.form, nu=None if j.nu is None else list(j.nu),
                noise_seed=j.noise_seed, info=j.info, cap=j.cap, finished=False)
    if k5:
        m6_0 = R57.add_noise(j, j.start_clean)
        rec_["k5_of"] = cname(n)
    else:
        if ROWS[n]["group"] == "branch" and not (work / "state.json").exists():
            rule = H.rungA_rule(j.start_clean, j.x)
            rec_["start_rule"] = rule
            if not rule["passes"]:
                rec_.update(finished=True, end_state="NOT RUN", reason="not run: the start rule")
                write_rec(name, rec_)
                log(f"NOT RUN: start rule {rule}")
                return
        m6_0 = R57.add_noise(j, j.start_clean)
    if cap:
        j.cap = cap
        rec_["cap"] = cap
    log(f"starts: {json.dumps({k: v for k, v in rec_.items() if k != 'finished'}, default=T._jsonable)}")
    deadline = cap_epoch() + 300
    try:
        rec_ = R57.run(j, m6_0, work, rec_, log, guard, deadline)
    except SystemExit as ex:
        if guard.why == "stop":
            st = json.loads((work / "state.json").read_text())
            rec_.update(finished=True, end_state="CUT", reason="stopped by the task's wall cap (stop flag)", iterations=st["iteration"],
                        last_stop=st["stops"][-1] if st["stops"] else None)
            write_rec(name, rec_)
            log(f"CUT at it {st['iteration']} (stop flag)")
            return
        raise ex
    rec_ = classify(j, rec_, work)
    if k5:
        src = rec(n)
        rec_["k5"] = R57.k5_compare(j, rec_, src, CHAINS / cname(n), work)
        log(f"K5 {'MET' if rec_['k5']['passed'] else 'NOT MET'} {json.dumps(rec_['k5'], default=T._jsonable)}")
    if n in (5, 6) and not k5:
        m6m, _, rm = r375m()
        er = route_read(j, j.mod.hold_faces(m6m), 0, True)
        fe = np.load(work / "end.npz", allow_pickle=False)["m6"]
        if n == 5:
            rec_["against_R375m"] = R57.compare(j, rec_["end"], er, fe, j.mod.hold_faces(m6m), 1e-6, 0.002, 1e-4, 0.003)
        else:
            c = R57.compare(j, rec_["end"], er, fe, j.mod.hold_faces(m6m), 1e-6, 0.002, 1e-4, 0.01)
            c["checks"]["own_relaxation_converged"] = bool(rec_["end_state"] == "CONVERGED")
            c["passed"] = bool(all(c["checks"].values()))
            rec_["k5_of_R375m"] = c
    rec_["finished"] = True
    write_rec(name, rec_)
    log(f"END it {rec_['iterations']} {rec_['message']} {rec_['end_state']} {rec_.get('rule')} gate {rec_['end']['gate']:.3e} U {rec_['end']['U']:.10f}")


# ----------------------------------------------------------------------------- status reads

def k5_state(n):
    k = rec(n, k5=True)
    if k is None:
        return "not run"
    if k.get("end_state") == "NOT RUN":
        return "not run"
    if k.get("end_state") == "CUT":
        return "not met (cut)"
    if k.get("end_state") != "CONVERGED":
        return "not met (capped)" if k.get("end_state") == "CAPPED" else "not met (stalled)"
    return "met" if k["k5"]["passed"] else "not met"


def k5_finished(n):
    return rec(n, k5=True) is not None


def word(n):
    """The final end word of row n: CONVERGED, STALLED, CAPPED, CUT, NOT RUN, DIED, or None while pending (the row, or
    the K5 that decides rule (d))."""
    r = rec(n)
    if r is None:
        return None
    w = r.get("end_state")
    if w == "D_CANDIDATE":
        k = k5_state(n)
        if not k5_finished(n):
            return None
        return "CONVERGED" if k == "met" else "STALLED"
    return w


def rule_of(n):
    r = rec(n)
    if r is None:
        return None
    if r.get("end_state") == "D_CANDIDATE":
        return "d" if word(n) == "CONVERGED" else None
    return r.get("rule")


def second_step_ok(n):
    """True / False / None (pending a K5)."""
    r = rec(n)
    if r is None or r.get("end_state") in ("NOT RUN", "DIED", "CUT"):
        return False
    ss = r.get("second_step") or {}
    if ss.get("ok") is not None:
        return bool(ss["ok"])
    if not k5_finished(n):
        return None
    return k5_state(n) == "met"


def needs_k5(n):
    """K5 for rule (d) or for a second step with no saved stop (section 1)."""
    r = rec(n)
    if r is None or r.get("k5"):
        return False
    if r.get("end_state") == "D_CANDIDATE":
        return n != 6
    return bool(r.get("end_state") == "CONVERGED" and (r.get("second_step") or {}).get("ok") is None and n not in (5, 6))


def in_hold(n):
    """A held row CONVERGED (a) to (d), its second step met, its moment in regime. None while pending."""
    w = word(n)
    if w is None:
        return None
    if w != "CONVERGED":
        return False
    ss = second_step_ok(n)
    if ss is None:
        return None
    return bool(ss and rec(n)["end"]["dprime_regime"]["in_regime"])


def converged_full(n):
    """CONVERGED (a) to (d) with the second step met (None pending)."""
    w = word(n)
    if w is None:
        return None
    if w != "CONVERGED":
        return False
    return second_step_ok(n)


def pword(n):
    r = rec(n)
    if r is None or "end" not in r:
        return None
    e = r["end"]
    return e["pair"]["word"] if "pair" in e else ("one ring" if e.get("one_ring") else "not one ring")


def theta(nu):
    return RD.angle(nu, [1.0, 0, 0])


def pair_reads(e):
    pr = e["pair"]
    out = dict(U=e["U"], word=pr["word"], Dprime=e.get("Dprime"))
    if pr["word"] == "TWO RINGS" or len(pr.get("rings", [])) == 2:
        rg = pr["rings"]
        out.update(s=pr.get("separation"), s_x=rg[0]["c"][0] - rg[1]["c"][0], theta=[theta(q["nu"]) for q in rg], RL=[q["RL"] for q in rg],
                   c=[q["c"] for q in rg], nu=[q["nu"] for q in rg])
    return out


def branch_word(th):
    return "COAXIAL" if all(t <= 5.0 for t in th) else "TURNED"


def record_end(name):
    """The end reads of a reference on record (M5.56 row 30, M5.57 F375, M5.56 row 33)."""
    if name == "m5_56:30":
        m6, x, r = H.load56(30)
    elif name == "m5_56:33":
        m6, x, r = H.load56(33)
    else:
        m6, x, r = DH.load57(name.split(":")[1])
    e = r["end"]
    out = pair_reads(e)
    out["Dprime"] = H.dprime(m6, x)["D"]
    return out


def ref_decision(sp):
    """The reference of a spacing by section 4: returns (decision or None while pending, actions)."""
    rows = (1, 2) if sp == 0.5 else (3, 4)
    rec_name = "m5_56:30" if sp == 0.5 else "m5_57:r06_F375"
    cands = [dict(name=rec_name, source=rec_name, **record_end(rec_name), eligible=True, on_record=True)]
    acts = []
    pending = False
    for n in list(rows) + [200 + r for r in rows]:
        r = rec(n)
        if n > 200 and r is None and not queued_or_running(n):
            continue
        if r is None:
            pending = True
            continue
        w = word(n)
        if w is None or (r.get("end_state") not in ("NOT RUN", "CUT", "DIED") and not k5_finished(n)):
            pending = True
            continue
        if r.get("end_state") in ("NOT RUN", "DIED"):
            continue
        e = r["end"]
        pr = pair_reads(e)
        el = bool(converged_full(n) and k5_state(n) == "met" and pr["word"] == "TWO RINGS")
        cands.append(dict(name=cname(n), source=f"row:{n}", row=n, end_word=w, rule=rule_of(n), k5=k5_state(n), eligible=el, **pr))
    if pending:
        return None, acts
    el = [c for c in cands if c["eligible"]]
    R = min(el, key=lambda c: c["U"])
    flag = False
    for c in cands:
        n = c.get("row")
        if n is None or n > 200:
            continue
        if c["end_word"] in ("CAPPED", "STALLED") and c["word"] == "TWO RINGS" and c["U"] < R["U"] * (1 - 1e-6):
            rr = rec(200 + n)
            if rr is None:
                acts.append(("resume", n))
                return None, acts
            cr = [q for q in cands if q.get("row") == 200 + n]
            if not cr or not cr[0]["eligible"]:
                flag = True
    same = [c["name"] for c in el if c is not R and abs(c["U"] / R["U"] - 1) <= 1e-6 and abs(c["s"] - R["s"]) <= 0.05
            and all(RD.angle(a, b) <= 2.0 for a, b in zip(c["nu"], R["nu"]))]
    d = dict(R, branch=branch_word(R["theta"]), candidates=cands, one_state_with=same, lower_end_not_converged=flag)
    return d, acts


# ----------------------------------------------------------------------------- the controls that are chains

def c7_verdict(sp):
    """C7 at a spacing (None while pending)."""
    base = 11 if sp == 0.5 else 21
    grid = "H1" if sp == 0.5 else "H2"
    fo = free_one(grid)
    fe = fo["end"]
    nu = fo["nu"]
    held = list(range(base, base + 8))
    rels = [base + 8, base + 9]
    for n in held + rels:
        if word(n) is None:
            return None
        if in_hold(n) is None and word(n) == "CONVERGED":
            return None
    U0 = fe["U"]
    c0 = np.asarray(fe["center"])
    out = dict(spacing=sp, grid=grid, nu=list(nu), free=dict(U=U0, center=list(c0), normal=fe["normal"], RL=fe["RL"], Dnu=fo["Dnu"]),
               rows={}, clauses={})
    h = DH.GRIDS[grid][1]
    out["free_center_offset_from_node_plane"] = float(abs(c0 @ nu - h * np.round((c0 @ nu) / h)))
    for n in held + rels:
        r = rec(n)
        e = r.get("end") or {}
        d = dict(row=n, word=word(n), rule=rule_of(n), in_hold=in_hold(n) if ROWS[n]["kind"] == "held" else None, start_type=ROWS[n].get("start_type"),
                 j=ROWS[n].get("j"), target=r.get("target"))
        if e:
            c = np.asarray(e["center"]) if e.get("center") is not None else None
            d.update(U=e["U"], Dnu=e["Dprime"], center=None if c is None else list(c), RL=e.get("RL"), normal=e.get("normal"),
                     share=e["dprime_regime"]["share"], one_ring=e.get("one_ring"))
            if c is not None:
                dc = c - c0
                d["coord"] = float(c @ nu)
                d["drift"] = float(np.linalg.norm(dc - (dc @ nu) * nu))
                d["DRIFT"] = bool(d["drift"] > 0.1)
                d["normal_deg_from_free"] = RD.angle(e["normal"], fe["normal"])
            fell = bool((e.get("normal") is not None and RD.angle(e["normal"], fe["normal"]) > 10.0)
                        or (ROWS[n]["kind"] == "release" and e["U"] < U0 * (1 - 1e-6)))
            d["FELL"] = fell
        else:
            d["FELL"] = False
        out["rows"][n] = d
    R = out["rows"]
    kept = [jj for i, jj in enumerate(JS) if not R[base + i]["FELL"] and not R[base + 4 + i]["FELL"]]
    out["targets_kept"] = kept
    rel_kept = [n for n in rels if not R[n]["FELL"]]
    if len(kept) < 3 or not rel_kept:
        out["word"] = "no label (FELL)"
        out["met"] = False
        return out
    idx = [JS.index(jj) for jj in kept]
    ci = all(R[base + i]["in_hold"] and R[base + 4 + i]["in_hold"] for i in idx)
    gains = {}
    cia = True
    for st, off in (("direct", 0), ("moved", 4)):
        seq = [(fo["Dnu"], float(c0 @ nu))] + [(R[base + off + i]["target"], R[base + off + i].get("coord")) for i in idx]
        g = []
        for (a0, x0), (a1, x1) in zip(seq[:-1], seq[1:]):
            g.append(None if x0 is None or x1 is None else (x1 - x0) / (a1 - a0))
        gains[st] = g
        cia &= all(v is not None and v >= 0.2 for v in g)
    cib = True
    pairs = []
    for i in idx:
        a, b = R[base + i], R[base + 4 + i]
        ok = bool(a["in_hold"] and b["in_hold"] and a.get("coord") is not None and b.get("coord") is not None and abs(a["coord"] - b["coord"]) <= 0.01
                  and abs(a["U"] / b["U"] - 1) <= 1e-6 and a.get("one_ring") == b.get("one_ring") and RD.angle(a["normal"], b["normal"]) <= 2.0)
        pairs.append(dict(j=JS[i], d_coord=None if a.get("coord") is None or b.get("coord") is None else abs(a["coord"] - b["coord"]),
                          dU_rel=abs(a["U"] / b["U"] - 1), normal_deg=RD.angle(a["normal"], b["normal"]) if a.get("normal") and b.get("normal") else None, ok=ok))
        cib &= ok
    ciii = True
    rr = []
    for n in rel_kept:
        a = R[n]
        ok = bool(converged_full(n) and abs(a["U"] / U0 - 1) <= 1e-6 and a.get("center") is not None and np.linalg.norm(np.asarray(a["center"]) - c0) <= 0.05
                  and abs(a["RL"] - fe["RL"]) <= 0.02 and RD.angle(a["normal"], fe["normal"]) <= 2.0)
        rr.append(dict(row=n, ok=ok, dU_rel=abs(a["U"] / U0 - 1) if "U" in a else None))
        ciii &= ok
    out["clauses"] = dict(i=bool(ci), ii_a=bool(cia), ii_b=bool(cib), iii=bool(ciii), gains=gains, reproducible=pairs, releases=rr)
    out["met"] = bool(ci and cia and cib and ciii)
    out["word"] = "met" if out["met"] else "not met"
    return out


def step_identity(Ua, Ub, fa, fb, Da, Db, rel, floor):
    dU = Ub - Ua
    Tk = 0.5 * (fa + fb) * (Db - Da)
    return dict(dU=dU, T=Tk, err=abs(dU - Tk), bound=max(rel * abs(dU), floor), passes=bool(abs(dU - Tk) <= max(rel * abs(dU), floor)))


def c8_verdict(sp, R):
    """C8 at a spacing on its reference R (None while pending)."""
    base = 31 if sp == 0.5 else 41
    cont, moved, rels = [base + i for i in range(4)], [base + 4 + i for i in range(4)], [base + 8, base + 9]
    for n in cont + moved + rels:
        if word(n) is None:
            return None
        if word(n) == "CONVERGED" and in_hold(n) is None:
            return None
    out = dict(spacing=sp, reference=R["name"], rows={})
    for n in cont + moved + rels:
        r = rec(n)
        e = r.get("end")
        d = dict(row=n, word=word(n), rule=rule_of(n), target=r.get("target"), start_type=ROWS[n].get("start_type"))
        if e:
            d.update(pair_reads(e))
            d.update(f=e.get("f"), in_hold=in_hold(n) if ROWS[n]["kind"] == "held" else None)
            if d.get("c") is not None and R.get("c") is not None:
                d["drift"] = [float(np.linalg.norm((np.asarray(c) - np.asarray(cr)) - ((np.asarray(c) - np.asarray(cr)) @ [1.0, 0, 0]) * np.array([1.0, 0, 0])))
                              for c, cr in zip(d["c"], R["c"])]
                d["DRIFT"] = bool(max(d["drift"]) > 0.1)
        out["rows"][n] = d
    Rw = out["rows"]
    ci = all(Rw[n].get("in_hold") for n in cont + moved)
    gains = {}
    cia = True
    for st, rows in (("continuation", cont), ("moved", moved)):
        seq = [(R["Dprime"], R["s"])] + [(Rw[n]["target"], Rw[n].get("s") if Rw[n].get("word") == "TWO RINGS" else None) for n in rows]
        g = [None if a[1] is None or b[1] is None else (b[1] - a[1]) / (b[0] - a[0]) for a, b in zip(seq[:-1], seq[1:])]
        gains[st] = g
        cia &= all(v is not None and v >= 0.2 for v in g)
    cib = True
    pairs = []
    for a_, b_ in zip(cont, moved):
        a, b = Rw[a_], Rw[b_]
        ok = bool(a.get("in_hold") and b.get("in_hold") and a.get("word") == b.get("word") == "TWO RINGS" and abs(a["s"] - b["s"]) <= 0.01
                  and abs(a["U"] / b["U"] - 1) <= 1e-6 and all(RD.angle(p, q) <= 2.0 for p, q in zip(a["nu"], b["nu"])))
        pairs.append(dict(k=ROWS[a_]["k"], ds=abs(a["s"] - b["s"]) if a.get("s") is not None and b.get("s") is not None else None,
                          dU_rel=abs(a["U"] / b["U"] - 1) if "U" in a and "U" in b else None, ok=ok))
        cib &= ok
    ciii = True
    rr = []
    for n in rels:
        a = Rw[n]
        ok = bool(converged_full(n) and a.get("word") == "TWO RINGS" and abs(a["U"] / R["U"] - 1) <= 1e-6 and abs(a["s"] - R["s"]) <= 0.01
                  and all(RD.angle(p, q) <= 2.0 for p, q in zip(a["nu"], R["nu"])))
        rr.append(dict(row=n, ok=ok, dU_rel=abs(a["U"] / R["U"] - 1) if "U" in a else None, ds=abs(a["s"] - R["s"]) if a.get("s") is not None else None))
        ciii &= ok
    r_ = 0.05 if sp == 0.5 else 0.10
    steps = []
    counted = 0
    sid = True
    prev = None
    for n in cont:
        a = Rw[n]
        if prev is None:
            if "U" in a and a.get("f") is not None:
                s0 = step_identity(R["U"], a["U"], 0.0, a["f"], R["Dprime"], a["Dprime"], r_, 1e-4)
                s0["rows"] = ["reference", n]
                out["step_from_reference"] = s0
        else:
            b = Rw[prev]
            if "U" in a and "U" in b and a.get("f") is not None and b.get("f") is not None:
                s = step_identity(b["U"], a["U"], b["f"], a["f"], b["Dprime"], a["Dprime"], r_, 1e-4)
                s["rows"] = [prev, n]
                s["counted"] = bool(b.get("in_hold") and a.get("in_hold") and abs(s["dU"]) >= 2e-4)
                if s["counted"]:
                    counted += 1
                    sid &= s["passes"]
                steps.append(s)
        prev = n
    sid_ok = bool(sid and counted >= 2)
    out["clauses"] = dict(i=bool(ci), ii_a=bool(cia), ii_b=bool(cib), iii=bool(ciii), step_identity=sid_ok, gains=gains, reproducible=pairs,
                          releases=rr, steps=steps, counted=counted)
    out["met"] = bool(ci and cia and cib and ciii and sid_ok)
    out["word"] = "met" if out["met"] else "not met"
    return out


def ladder_gate(sp, v7, v8):
    """True / False / None. The ladder at sp runs when C8 at sp is met and C7 at sp is met, or C7 at sp reads
    'no label (FELL)' and C7 at the other spacing is met."""
    o = 0.375 if sp == 0.5 else 0.5
    if v8.get(sp) is not None and not v8[sp]["met"]:
        return False
    if v7.get(sp) is not None and not v7[sp]["met"] and v7[sp]["word"] != "no label (FELL)":
        return False
    if v7.get(sp) is not None and v7[sp]["word"] == "no label (FELL)" and v7.get(o) is not None and not v7[o]["met"]:
        return False
    if v8.get(sp) is None or v7.get(sp) is None:
        return None
    if v7[sp]["met"]:
        return True
    if v7[sp]["word"] == "no label (FELL)":
        if v7.get(o) is None:
            return None
        return bool(v7[o]["met"])
    return False


def gate_reason(sp, v7, v8):
    o = 0.375 if sp == 0.5 else 0.5
    parts = [f"C{c} at {sp}: {v[sp]['word']}" for c, v in ((7, v7), (8, v8)) if v.get(sp) is not None and not v[sp]["met"]]
    if v7.get(sp) is not None and v7[sp]["word"] == "no label (FELL)" and v7.get(o) is not None:
        parts.append(f"C7 at {o}: {v7[o]['word']}")
    return "not run: the hold is not accepted (" + ", ".join(parts) + ")"


def c9_verdict(sp):
    base, rbase = (71, 51) if sp == 0.5 else (101, 81)
    r_ = 0.05 if sp == 0.5 else 0.10
    out = dict(spacing=sp, targets=[])
    read = flat = 0
    ok = True
    for i, t in enumerate(C9_T):
        n1 = base + i
        n20 = rbase + IN_T.index(t)
        if word(n1) is None or word(n20) is None or (word(n1) == "CONVERGED" and in_hold(n1) is None) or (word(n20) == "CONVERGED" and in_hold(n20) is None):
            return None
        d = dict(target=t, rows=[n20, n1])
        r1, r20 = rec(n1), rec(n20)
        if "end" not in r1 or "end" not in r20:
            d["read"] = "not read (not run)"
        else:
            e1, e20 = r1["end"], r20["end"]
            si = step_identity(e20["U"], e1["U"], e20["f"], e1["f"], e20["Dprime"], e1["Dprime"], r_, 1e-4)
            d.update(si, words=[e20["pair"]["word"], e1["pair"]["word"]], in_hold=[in_hold(n20), in_hold(n1)])
            if in_hold(n1) and in_hold(n20) and e1["pair"]["word"] == "TWO RINGS" and e20["pair"]["word"] == "TWO RINGS":
                if abs(si["dU"]) >= 2e-4:
                    d["read"] = "read"
                    read += 1
                    ok &= si["passes"]
                else:
                    d["read"] = "not read (flat)"
                    flat += 1
            else:
                d["read"] = "not read"
        out["targets"].append(d)
    out["read"] = read
    if read >= 2:
        out["word"] = "met" if ok else "not met"
    elif read + flat >= 2:
        out["word"] = "NOT READABLE"
    else:
        out["word"] = "not met"
    return out


# ----------------------------------------------------------------------------- the scheduler (one short process per tick)

def jobs_file():
    f = KD / "jobs.json"
    return json.loads(f.read_text()) if f.exists() else {}


def pool_state(job):
    for kind in ("queue", "running", "done"):
        f = POOL / kind / "D" / f"{job}.json"
        if f.exists():
            try:
                return kind, json.loads(f.read_text())
            except json.JSONDecodeError:
                return kind, {}
    return None, None


def queued_or_running(n, k5=False):
    js = jobs_file().get(kname(n, k5), {}).get("jobs", [])
    return any(pool_state(jb)[0] in ("queue", "running") for jb in js)


PRIO = dict(branch=100, merged=120, C7=200, C8=300, ladder=400, C9=420, second=430, ladder_release=500, branch_resume=110)


def prio(n, k5):
    g = ROWS[n]["group"]
    p = PRIO[g]
    if g == "C7" and ROWS[n]["grid"] == "H2":
        p -= 10
    if g == "ladder" and ROWS[n]["spacing"] == 0.375:
        p += 5
    if g == "C7" and ROWS[n]["kind"] == "release":
        p += 20
    if g == "C8" and ROWS[n]["kind"] == "release":
        p += 20
    return p + (5 if k5 else 0)


class Sched:
    def __init__(self, submit=None, log=None):
        self.jobs = jobs_file()
        self.dec = decisions()
        self.submit_fn = submit or self._submit
        self.events = []
        self.logf = log

    def note(self, msg):
        self.events.append(msg)
        with open(KD / "tick_log.txt", "a") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")

    def _submit(self, job, argv, logp):
        r = subprocess.run([PY, "-I", str(POOL / "submit.py"), "add", "D", job, str(logp), "--"] + argv, cwd=str(RES), capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(r.stdout + r.stderr)

    def save(self):
        tmp = KD / "jobs.json.tmp"
        tmp.write_text(json.dumps(self.jobs, indent=1) + "\n")
        os.replace(tmp, KD / "jobs.json")
        save_decisions(self.dec)

    def want(self, n, k5=False, argv=None):
        """Queue row n (or its K5) once; relaunch once a job that ended without a record."""
        name = kname(n, k5) if argv is None else n
        if argv is None and load_rec(name) is not None:
            return
        ent = self.jobs.setdefault(name, dict(jobs=[]))
        for jb in ent["jobs"]:
            if pool_state(jb)[0] in ("queue", "running", None):
                return
        if argv is None:
            p = prio(n, k5)
            argv = [PY, "-I", str(HERE / "m5_62_d_relax.py"), "--k5" if k5 else "--row", str(n)]
        else:
            p = 0
        if len(ent["jobs"]) >= 2:
            if argv is not None and isinstance(n, int):
                write_rec(name, dict(name=name, row=n, k5=k5, finished=True, end_state="DIED", reason="died twice without a record",
                                     jobs=ent["jobs"]))
            self.note(f"DIED {name} (two jobs ended without a record)")
            return
        if ent["jobs"]:
            self.note(f"RELAUNCH {name}: job {ent['jobs'][-1]} ended without a record (deviation, logged)")
        job = f"{p:03d}_{name}" + ("" if not ent["jobs"] else f"_x{len(ent['jobs']) + 1}")
        self.submit_fn(job, argv, KD / "logs" / f"{job}.log")
        ent["jobs"].append(job)
        self.note(f"queued {job}")

    def not_run(self, n, reason, k5=False):
        if load_rec(kname(n, k5)) is None and not queued_or_running(n, k5):
            write_not_run(n, reason, k5)
            self.note(f"NOT RUN {kname(n, k5)}: {reason}")

    def done(self, n):
        return rec(n) is not None

    # ------------------------------------------------------------------ one tick
    def tick(self):
        stop = (POOL / "STOP").exists()
        if stop:
            self.at_cap()
            self.save()
            return "stop"
        c0 = control_word("C0")
        if c0 is None:
            if not self.jobs.get("c0", {}).get("jobs"):
                self.want("c0", argv=[PY, "-I", str(HERE / "m5_62_d_relax.py"), "--c0"])
            elif pool_state(self.jobs["c0"]["jobs"][-1])[0] == "done":
                self.note("ATTENTION: C0 ended without its record")
            self.save()
            return "c0"
        if c0 is False:
            self.note("ATTENTION: C0 not met")
            self.save()
            return "c0 not met"
        ctl = control_word("controls")
        if ctl is None:
            if not self.jobs.get("controls", {}).get("jobs"):
                self.want("controls", argv=[PY, "-I", str(HERE / "m5_62_d_hold.py"), "--selftest"])
            elif pool_state(self.jobs["controls"]["jobs"][-1])[0] == "done" and control_word("controls") is None:
                self.note("ATTENTION: the controls ended without their record")
            self.save()
            return "controls"
        if ctl is False:
            self.note("ATTENTION: a control of C1 to C6 not met")
            self.save()
            return "controls not met"
        # stage 1
        for n in [1, 2, 3, 4, 5, 6] + list(range(11, 19)) + list(range(21, 29)):
            self.want(n)
        for rel, src in ((19, 12), (20, 14), (29, 22), (30, 24)):
            if self.done(src):
                self.want(rel)
        for n in (1, 2, 3, 4):
            if self.done(n) and rec(n).get("end_state") not in ("NOT RUN", "CUT", "DIED"):
                self.want(n, k5=True)
        for n in list(ROWS):
            if self.done(n) and needs_k5(n):
                self.want(n, k5=True)
        # references
        for sp, key in ((0.5, "R50"), (0.375, "R375")):
            if key in self.dec:
                continue
            d, acts = ref_decision(sp)
            for a in acts:
                if a[0] == "resume":
                    self.want(200 + a[1])
                    self.note(f"resume of row {a[1]} as row {200 + a[1]} (a lower end not converged)")
            for n in ((201, 202) if sp == 0.5 else (203, 204)):
                if self.done(n) and rec(n).get("end_state") not in ("NOT RUN", "CUT", "DIED"):
                    self.want(n, k5=True)
            if d is not None:
                self.dec[key] = d
                self.note(f"reference {key}: {d['name']} U {d['U']:.6f} {d['branch']} theta {d['theta']} flag {d['lower_end_not_converged']}")
        # C8 rows
        for sp, key, base in ((0.5, "R50", 31), (0.375, "R375", 41)):
            if key not in self.dec:
                continue
            self.want(base)
            for k in range(2, 5):
                if self.done(base + k - 2):
                    self.want(base + k - 1)
            for k in range(1, 5):
                self.want(base + 3 + k)
            if self.done(base + 1):
                self.want(base + 8)
            if self.done(base + 3):
                self.want(base + 9)
        # verdicts
        v7 = {sp: c7_verdict(sp) for sp in (0.5, 0.375)}
        v8 = {}
        for sp, key in ((0.5, "R50"), (0.375, "R375")):
            v8[sp] = c8_verdict(sp, self.dec[key]) if key in self.dec else None
        for sp in (0.5, 0.375):
            for c, v in (("C7", v7), ("C8", v8)):
                k = f"{c}_{sp}"
                if v[sp] is not None and k not in self.dec:
                    self.dec[k] = v[sp]["word"]
                    self.note(f"verdict {k}: {v[sp]['word']}")
        g = {sp: ladder_gate(sp, v7, v8) for sp in (0.5, 0.375)}
        for sp in (0.5, 0.375):
            k = f"gate_{sp}"
            if g[sp] is not None and k not in self.dec:
                self.dec[k] = g[sp]
                self.note(f"ladder gate at {sp}: {g[sp]}")
        self.ladder05(g, v7, v8)
        self.ladder375(g, v7, v8)
        self.rung_k5s()
        self.save()
        return self.finish_if_done()

    def ladder05(self, g, v7, v8):
        off = 0
        if g[0.5] is None:
            return
        rows = list(range(51, 79))
        if g[0.5] is False:
            for n in rows:
                self.not_run(n, gate_reason(0.5, v7, v8))
            return
        R = self.dec["R50"]
        st = self.dec.setdefault("start", {})
        prev = None
        for i, t in enumerate(IN_T):
            n = 51 + i
            if abs(t - R["Dprime"]) <= 0.5:
                st[str(n)] = "not run: at the reference"
                self.not_run(n, "not run: at the reference")
                continue
            if str(n) not in st:
                if prev is None:
                    st[str(n)] = ["ref", 0.5]
                elif self.done(prev):
                    st[str(n)] = ["end", prev]
            if str(n) in st:
                self.want(n)
            if not self.done(n):
                prev = n
                break
            prev = n
        prev = None
        for i, t in enumerate(OUT_T):
            n = 65 + i
            if str(n) not in st:
                if prev is None:
                    st[str(n)] = ["s56", 33]
                elif self.done(prev):
                    st[str(n)] = ["end", prev]
            if str(n) in st:
                self.want(n)
            if not self.done(n):
                break
            prev = n
        self.c9_and_second(0.5, off)
        self.releases(0.5, off)

    def c9_and_second(self, sp, off):
        st = self.dec.setdefault("start", {})
        for i, t in enumerate(C9_T):
            n20 = 51 + off + IN_T.index(t)
            s20 = st.get(str(n20))
            if isinstance(s20, str):
                self.not_run(71 + off + i, s20)
            elif s20 is not None:
                src = s20[1] if s20[0] in ("end", "child") else None
                if src is None or self.done(src):
                    self.want(71 + off + i)
        mode = self.dec.get("mode_in_375") if sp == 0.375 else "continuation"
        for i, t in enumerate(SEC_T):
            n = 74 + off + i
            n20 = 51 + off + IN_T.index(t)
            s20 = st.get(str(n20))
            if str(n) not in st:
                if sp == 0.5 or mode == "children":
                    st[str(n)] = ["halves_ref", sp, ["t", t]]
                elif mode == "moved":
                    above = n20 - 1
                    if self.done(above):
                        st[str(n)] = ["end", above]
            if str(n) in st:
                if isinstance(s20, str):
                    self.not_run(n, s20)
                else:
                    self.want(n)

    def releases(self, sp, off):
        st = self.dec.setdefault("start", {})
        inw = [51 + off + i for i in range(len(IN_T))]
        outw = [65 + off + i for i in range(len(OUT_T))]
        for n, ladder, want_word in ((77 + off, inw, "ONE OBJECT"), (78 + off, outw, "TWO RINGS")):
            if str(n) in st:
                self.want(n)
                continue
            for m in ladder:
                if not self.done(m):
                    break
                if pword(m) == want_word:
                    st[str(n)] = ["end", m]
                    self.want(n)
                    break
            else:
                st[str(n)] = f"not run: no {want_word} rung on the ladder"
                self.not_run(n, st[str(n)])

    def ladder375(self, g, v7, v8):
        off = 30
        if g[0.375] is None:
            return
        rows = list(range(81, 109))
        if g[0.375] is False:
            for n in rows:
                self.not_run(n, gate_reason(0.375, v7, v8))
            return
        if g[0.5] is None or "R50" not in self.dec or "R375" not in self.dec:
            return
        R50, R375 = self.dec["R50"], self.dec["R375"]
        st = self.dec.setdefault("start", {})
        if "mode_in_375" not in self.dec:
            agree = bool(R50["branch"] == R375["branch"] and all(RD.angle(a, b) <= 10.0 for a, b in zip(R50["nu"], R375["nu"])))
            self.dec["mode_in_375"] = "children" if (g[0.5] and agree) else "moved"
            self.note(f"0.375 inward: {self.dec['mode_in_375']} (0.5 ladder runs {g[0.5]}, branches agree {agree})")
        if "mode_out_375" not in self.dec:
            if g[0.5]:
                self.dec["mode_out_375"] = "children"
            else:
                m5, m6 = rec(5), rec(6)
                if m5 is None or m6 is None or word(5) is None:
                    return
                self.dec["mode_out_375"] = "R375m" if merged375_met() else "none"
            self.note(f"0.375 outward: {self.dec['mode_out_375']}")
        mode = self.dec["mode_in_375"]
        prev = None
        for i, t in enumerate(IN_T):
            n = 81 + i
            if abs(t - R375["Dprime"]) <= 0.5:
                st[str(n)] = "not run: at the reference"
                self.not_run(n, "not run: at the reference")
                continue
            if mode == "children":
                par = n - 30
                if str(n) not in st and self.done(par):
                    pin = in_hold(par)
                    if pin is None:
                        continue
                    st[str(n)] = ["child", par] if pin else "not run: no parent"
                if isinstance(st.get(str(n)), str):
                    self.not_run(n, st[str(n)])
                elif str(n) in st:
                    self.want(n)
            else:
                if t >= 11.5:
                    st.setdefault(str(n), ["halves_ref", 0.375, ["t", t]])
                    self.want(n)
                    prev = n
                else:
                    if str(n) not in st and prev is not None and self.done(prev):
                        st[str(n)] = ["end", prev]
                    if str(n) in st:
                        self.want(n)
                    prev = n
                    if not self.done(n):
                        break
        mo = self.dec["mode_out_375"]
        prev = None
        for i, t in enumerate(OUT_T):
            n = 95 + i
            if mo == "children":
                par = n - 30
                if str(n) not in st and self.done(par):
                    pin = in_hold(par)
                    if pin is None:
                        continue
                    st[str(n)] = ["child", par] if pin else "not run: no parent"
            elif mo == "R375m":
                if str(n) not in st:
                    if prev is None:
                        st[str(n)] = ["r375m"]
                    elif self.done(prev):
                        st[str(n)] = ["end", prev]
            else:
                st[str(n)] = "not run: no parent"
            if isinstance(st.get(str(n)), str):
                self.not_run(n, st[str(n)])
            elif str(n) in st:
                self.want(n)
            prev = n
            if mo == "R375m" and not self.done(n):
                break
        self.c9_and_second(0.375, off)
        self.releases(0.375, off)

    def rung_k5s(self):
        """K5 on the rung that holds E*, its two neighbors on the same ladder, and the first inward ONE OBJECT rung."""
        for sp, off in ((0.5, 0), (0.375, 30)):
            if self.dec.get(f"gate_{sp}") is not True:
                continue
            inw = [51 + off + i for i in range(len(IN_T))]
            outw = [65 + off + i for i in range(len(OUT_T))]
            for m in inw:
                if not self.done(m):
                    break
                if pword(m) == "ONE OBJECT":
                    self.want(m, k5=True)
                    break
            key = f"Estar_{sp}"
            if key in self.dec:
                continue
            need = inw + outw + [74 + off + i for i in range(3)]
            if not all(word(m) is not None and (word(m) != "CONVERGED" or in_hold(m) is not None) for m in need):
                continue
            lv = levels(sp, self.dec)
            if lv is None or lv.get("Estar") is None:
                self.dec[key] = dict(rung=None)
                self.note(f"E* at {sp}: none")
                continue
            r = lv["Estar_rung"]
            lad = inw if r in inw else (outw if r in outw else None)
            if lad is None:
                pw = ROWS[r].get("pair_with")
                lad = inw
                r = pw
            i = lad.index(r)
            k5s = [m for m in lad[max(0, i - 1): i + 2] if rec(m) is not None and "end" in rec(m)]
            if lv["Estar_rung"] not in k5s:
                k5s.append(lv["Estar_rung"])
            self.dec[key] = dict(rung=lv["Estar_rung"], target=lv["Estar_target"], k5=k5s)
            self.note(f"E* at {sp}: row {lv['Estar_rung']} target {lv['Estar_target']}; K5 on {k5s}")
            for m in k5s:
                self.want(m, k5=True)
        for sp in (0.5, 0.375):
            e = self.dec.get(f"Estar_{sp}")
            if e and e.get("k5"):
                for m in e["k5"]:
                    self.want(m, k5=True)

    def at_cap(self):
        """At the task's wall cap: rows never started read 'not run: the task's cap'; a job killed without a record
        reads CUT."""
        for name, ent in self.jobs.items():
            if load_rec(name) is not None or not ent["jobs"]:
                continue
            kind, j = pool_state(ent["jobs"][-1])
            if kind == "done" and name not in ("c0", "controls"):
                n, k5 = parse_name(name)
                if j.get("started"):
                    write_rec(name, dict(name=name, row=n, k5=k5, finished=True, end_state="CUT", reason="ended by the launcher at the task's wall cap"))
                    self.note(f"CUT {name}")
            elif kind == "queue":
                n, k5 = parse_name(name)
                write_not_run(n, "not run: the task's cap", k5)
                self.note(f"NOT RUN {name}: the task's cap")
        live = [nm for nm, ent in self.jobs.items() if ent["jobs"] and pool_state(ent["jobs"][-1])[0] == "running"]
        if not live:
            for n in ROWS:
                if n < 200 and load_rec(kname(n)) is None:
                    write_not_run(n, "not run: the task's cap")
            if not (KD / "PART_END").exists():
                (KD / "PART_END").write_text(time.strftime("%Y-%m-%d %H:%M:%S (at the task's cap)\n"))
                self.note("PART_END at the task's cap")

    def finish_if_done(self):
        """The part ends when every row of section 7 has a record or a rule that keeps it out, and no job is in flight."""
        inflight = [nm for nm, ent in self.jobs.items() if ent["jobs"] and pool_state(ent["jobs"][-1])[0] in ("queue", "running")]
        if inflight:
            return f"{len(inflight)} in flight"
        main = [n for n in ROWS if n < 200]
        missing = [n for n in main if rec(n) is None]
        if missing:
            return f"waiting: {len(missing)} rows without a record (first {missing[:6]})"
        (KD / "PART_END").write_text(time.strftime("%Y-%m-%d %H:%M:%S\n"))
        self.note("PART_END: every row has a record and no job is in flight")
        return "PART_END"


def parse_name(name):
    k5 = name.startswith("k5_")
    s = name[3:] if k5 else name
    return int(s[1:4]), k5


def merged375_met():
    """R375m is the merged reference at 0.375 when row 5 (its second step) and row 6 (its K5) are both met."""
    r5, r6 = rec(5), rec(6)
    if r5 is None or r6 is None:
        return None
    if word(5) is None:
        return None
    a = bool(converged_full(5) is not False and word(5) == "CONVERGED" and r5.get("against_R375m", {}).get("ok")
             and r5["end"]["pair"]["word"] == "ONE OBJECT")
    b = bool(r6.get("k5_of_R375m", {}).get("passed"))
    return bool(a and b)


def control_word(which):
    """C0, or the controls C1 to C6 (latest try): True met, False not met, None not run."""
    if which == "C0":
        fs = sorted(KD.glob("control_C0_try*.json"))
        if not fs:
            return None
        return bool(json.loads(fs[-1].read_text())["passed"])
    fs = sorted(KD.glob("controls_try*.json"))
    if not fs:
        return None
    d = json.loads(fs[-1].read_text())
    return bool(all(d.get(k) for k in ("C1", "C2", "C3", "C4", "C5", "C6")))


# ----------------------------------------------------------------------------- the levels (section 5)

def rung_info(n):
    r = rec(n)
    if r is None or "end" not in r:
        return dict(row=n, end_word=word(n) if r else None, word=None, reason=r.get("reason") if r else None)
    e = r["end"]
    d = dict(row=n, end_word=word(n), rule=rule_of(n), target=r.get("target"), in_hold=in_hold(n), **pair_reads(e))
    d["usable"] = bool(d["in_hold"] and not (d["word"] == "TWO RINGS" and d.get("s") is not None and abs(d["Dprime"] - d["s"]) > 0.5))
    d["EVADED"] = bool(d["word"] == "TWO RINGS" and d.get("s") is not None and abs(d["Dprime"] - d["s"]) > 0.5)
    d["f"] = e.get("f")
    d["hold_energy"] = e.get("hold_energy")
    return d


def levels(sp, dec):
    """E_low per target of the range, E*, its rung, with the second starts entering at TWO STATES (section 5)."""
    off = 0 if sp == 0.5 else 30
    R = dec.get("R50" if sp == 0.5 else "R375")
    if R is None:
        return None
    merged = record_end("m5_56:33") if sp == 0.5 else merged_end375()
    if merged is None:
        return None
    lo, hi = merged["Dprime"], R["Dprime"]
    rng = sorted({t for t in IN_T + OUT_T if lo < t < hi}, reverse=True)
    tg = {}
    for i, t in enumerate(IN_T):
        tg.setdefault(t, []).append(rung_info(51 + off + i) | dict(ladder="in"))
    for i, t in enumerate(OUT_T):
        tg.setdefault(t, []).append(rung_info(65 + off + i) | dict(ladder="out"))
    sec = {}
    for i, t in enumerate(SEC_T):
        a = rung_info(51 + off + IN_T.index(t))
        b = rung_info(74 + off + i)
        if not (a.get("in_hold") and b.get("in_hold")):
            sec[t] = dict(word="NOT READ", rows=[a["row"], b["row"]])
        else:
            one = bool(a["word"] == b["word"] and abs(a["U"] / b["U"] - 1) <= 1e-6
                       and (a["word"] != "TWO RINGS" or (abs(a["s"] - b["s"]) <= 0.01 and all(RD.angle(p, q) <= 2.0 for p, q in zip(a["nu"], b["nu"])))))
            sec[t] = dict(word="ONE STATE" if one else "TWO STATES", rows=[a["row"], b["row"]], U=[a["U"], b["U"]])
            if not one and b["usable"]:
                tg[t].append(b | dict(ladder="second"))
    out = dict(range=rng, D_merged=lo, D_ref=hi, targets={}, second=sec)
    for t in sorted(tg, reverse=True):
        us = [q for q in tg[t] if q.get("usable")]
        d = dict(rungs=tg[t])
        if us:
            b = min(us, key=lambda q: q["U"])
            d.update(E_low=b["U"], rung=b["row"], ladder=b["ladder"], word=b["word"])
        else:
            d["E_low"] = None
        out["targets"][t] = d
    inr = [(out["targets"][t]["E_low"], t) for t in rng if out["targets"][t]["E_low"] is not None]
    if inr:
        Es, ts = max(inr)
        out.update(Estar=Es, Estar_target=ts, Estar_rung=out["targets"][ts]["rung"])
    else:
        out.update(Estar=None)
    return out


def merged_end375():
    m6, x, r = r375m()
    e = r["end"]
    return dict(U=e["U"], word=e["pair"]["word"], Dprime=H.dprime(m6, x)["D"], name="R375m")


# ----------------------------------------------------------------------------- C0

ABN = "ABNORMAL_TERMINATION_IN_LNSRCH"
REL_NEW = "CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH"
REL_OLD = "CONVERGENCE: REL_REDUCTION_OF_F_<=_FACTR*EPSMCH"


def _toy_field(x, rng):
    """A synthetic field on a 33^3 grid: the vacuum diag(1, delta, 0) turned about z at a uniform rate along x."""
    X = T.mesh(x)
    ang = 2 * np.pi / 16 * X[..., 0]
    c, s = np.cos(ang), np.sin(ang)
    R = np.zeros(X.shape[:-1] + (3, 3))
    R[..., 0, 0], R[..., 0, 1], R[..., 1, 0], R[..., 1, 1], R[..., 2, 2] = c, -s, s, c, 1.0
    M = R @ np.diag([1.0, DH.DELTA, 0.0]) @ np.swapaxes(R, -1, -2)
    return A.to6(M)


def _toy_job(name, cap=10000, k5=False):
    x = np.linspace(-8.0, 8.0, 33)
    j = R57.Job()
    j.n, j.k5, j.name, j.grid, j.x = 0, k5, name, "T33", x
    j.h, j.N, j.info = x[1] - x[0], len(x), {}
    j.onering, j.nu = False, None
    hold = _toy_field(x, None)
    j.mod = H.make_model(x, hold)
    j.hold6, j.free = hold, j.mod.mask.copy()
    j.held, j.target, j.mu, j.form = False, None, None, "pair"
    j.E = DH.Held(j.mod, x, None, None, "pair")
    j.cap, j.collar = cap, None
    return j


def _fake_minimize(script, real):
    """Drive the optimizer by a script: each call is ('natural', msg) (the real L-BFGS-B, its message replaced when
    msg is given) or (k, msg) (k small gradient steps through the callback, then the message)."""
    calls = [0]

    def fake(fun, x, jac=True, method=None, callback=None, options=None):
        i = calls[0]
        calls[0] += 1
        kind, msg = script[min(i, len(script) - 1)]
        if kind == "natural":
            res = real(fun, x, jac=jac, method=method, callback=callback, options=options)
            if msg:
                res.message = msg
            return res
        z = np.asarray(x, float).copy()
        for _ in range(min(kind, options["maxiter"])):
            f, g = fun(z)
            z = z - 1e-3 * g
            try:
                callback(z)
            except StopIteration:
                break
        from scipy.optimize import OptimizeResult
        return OptimizeResult(x=z, message=msg, fun=fun(z)[0], success=False)
    return fake


def _c0_chain(work, name, script, cap=10000, k5_of=None, noise=1e-3, seed=0):
    real = R57.minimize
    R57.minimize = _fake_minimize(script, real)
    try:
        j = _toy_job(name, cap=cap, k5=k5_of is not None)
        wd = work / name
        if wd.exists():
            shutil.rmtree(wd)
        wd.mkdir(parents=True)
        rng = np.random.default_rng(seed)
        if k5_of is None:
            m0 = j.mod.hold_faces(_toy_field(j.x, None))
            m0 = m0.copy()
            m0[j.free] += noise * rng.standard_normal((int(j.free.sum()), 6))
        else:
            m0 = np.load(work / k5_of / "end.npz", allow_pickle=False)["m6"].copy()
            m0[j.free] += 1e-4 * rng.standard_normal((int(j.free.sum()), 6))
        r = dict(name=name, finished=False)
        r = R57.run(j, m0, wd, r, lambda m: None, None, time.time() + 3600)
        r = classify(j, r, wd)
        if k5_of is not None:
            src = json.loads((work / f"{k5_of}.json").read_text())
            r["k5"] = R57.k5_compare(j, r, src, work / k5_of, wd)
        r["finished"] = True
        (work / f"{name}.json").write_text(json.dumps(r, default=T._jsonable) + "\n")
        return r
    finally:
        R57.minimize = real


def _final(r, k):
    """The end word of section 1 of a toy chain given its K5 record k (or None)."""
    if r["end_state"] != "D_CANDIDATE":
        return r["end_state"] + (f" ({r['rule']})" if r.get("rule") else "")
    if k is None:
        return "pending K5"
    ok = k["end_state"] == "CONVERGED" and k["k5"]["passed"]
    return "CONVERGED (d)" if ok else ("STALLED (K5 not met (stalled))" if k["end_state"] == "STALLED" else "STALLED (K5 not met)")


def control_c0(tryn):
    work = KD / "c0" / f"try{tryn}"
    work.mkdir(parents=True, exist_ok=True)
    out = dict(control="C0 the end rules and the queue", chains={})
    plan = [
        ("t1_gtol", [("natural", None)], 10000, "CONVERGED (a)"),
        ("t2_relred_new", [("natural", REL_NEW), (300, REL_NEW), (300, REL_NEW), (300, REL_NEW)], 10000, "CONVERGED (c)"),
        ("t3_relred_old", [("natural", REL_OLD), (300, REL_OLD), (300, REL_OLD), (300, REL_OLD)], 10000, "CONVERGED (c)"),
        ("t4_abn_step", [("natural", ABN), (300, ABN), (300, ABN), (300, ABN)], 10000, "CONVERGED (d)"),
        ("t5_abn_nostep", [("natural", ABN), (900, ABN), (0, ABN)], 10000, "STALLED (K5 not met (stalled))"),
        ("t6_abn_unconverged", [(5, ABN), (0, ABN)], 10000, "STALLED"),
        ("t7_cap", [("natural", None)], 30, "CAPPED"),
    ]
    k5plan = {"t4_abn_step": [("natural", None)], "t5_abn_nostep": [("natural", ABN), (0, ABN)]}
    ok = True
    recs = {}
    for name, script, cap, want in plan:
        r = _c0_chain(work, name, script, cap)
        recs[name] = r
        k = None
        queue_k5 = bool(r["end_state"] == "D_CANDIDATE")
        if queue_k5 and name in k5plan:
            k = _c0_chain(work, "k5_" + name, k5plan[name], 10000, k5_of=name, seed=1)
            recs["k5_" + name] = k
        got = _final(r, k)
        good = got == want
        ok &= good
        row = dict(want=want, got=got, passed=good, iterations=r["iterations"], message=r["message"], restarts=[q["iteration"] for q in r["restarts"]],
                   gate=r["end"]["gate"], second_step=(r.get("second_step") or {}).get("ok"), k5_queued=queue_k5)
        if k is not None:
            row["k5"] = dict(end_state=k["end_state"], iterations=k["iterations"], message=k["message"], passed=k["k5"]["passed"],
                             k5_of_k5_queued=bool(k["end_state"] == "D_CANDIDATE"))
            ok &= not row["k5"]["k5_of_k5_queued"]
        out["chains"][name] = row
    # the failing input: a classifier that knows one spelling of the relative-reduction message
    real_is = R57.is_rel_reduction
    R57.is_rel_reduction = lambda m: "RELATIVE REDUCTION" in str(m).upper()
    try:
        r = _c0_chain(work, "f_one_spelling", plan[2][1], 10000)
        got = _final(r, None)
    finally:
        R57.is_rel_reduction = real_is
    out["failing_input"] = dict(input="a classifier that knows one spelling of the relative-reduction message, on t3's script", got=got,
                                want_of_the_true_classifier="CONVERGED (c)", fails_as_planned=bool(got != "CONVERGED (c)"))
    # the queue on a mock: a job that ends without a record is relaunched once, then DIED; a NOT RUN record is an end
    out["mock_queue"] = _c0_mock(work)
    ok &= out["mock_queue"]["passed"]
    out["passed"] = bool(ok)
    (KD / f"control_C0_try{tryn}.json").write_text(json.dumps(out, indent=1, default=T._jsonable) + "\n")
    print(f"C0: {'MET' if out['passed'] else 'NOT MET'}", flush=True)
    return out["passed"]


def _c0_mock(work):
    """The scheduler on a mock pool and a mock chains folder: (1) a row whose job ended with no record is queued again
    once, then reads DIED; (2) a source with a NOT RUN record lets its dependent run (and the dependent's build reads
    'not run: no source'); (3) with every row recorded and nothing in flight the end file is written."""
    global CHAINS, POOL, KD
    saved = (CHAINS, POOL, KD)
    base = work / "mock"
    if base.exists():
        shutil.rmtree(base)
    for k in ("queue", "running", "done"):
        (base / "pool" / k / "D").mkdir(parents=True)
    (base / "kd" / "chains").mkdir(parents=True)
    CHAINS, POOL, KD = base / "kd" / "chains", base / "pool", base / "kd"
    R57.WORK = CHAINS
    sub = []

    def submit(job, argv, logp):
        sub.append(job)
        (POOL / "queue" / "D" / f"{job}.json").write_text(json.dumps(dict(argv=argv)))
    res = {}
    try:
        (KD / "control_C0_try1.json").write_text(json.dumps(dict(passed=True)))
        (KD / "controls_try1.json").write_text(json.dumps({k: True for k in ("C1", "C2", "C3", "C4", "C5", "C6")}))
        s = Sched(submit=submit)
        s.tick()
        first = list(sub)
        res["first_tick_queued"] = len(first)
        job12 = [j for j in first if "r012_" in j][0]
        os.replace(POOL / "queue" / "D" / f"{job12}.json", POOL / "done" / "D" / f"{job12}.json")
        (POOL / "done" / "D" / f"{job12}.json").write_text(json.dumps(dict(rc=1, started="x")))
        s = Sched(submit=submit)
        s.tick()
        again = [j for j in sub[len(first):] if "r012_" in j]
        res["relaunched_once"] = again
        os.replace(POOL / "queue" / "D" / f"{again[0]}.json", POOL / "done" / "D" / f"{again[0]}.json")
        s = Sched(submit=submit)
        s.tick()
        r12 = load_rec(kname(12))
        res["after_second_death"] = None if r12 is None else r12["end_state"]
        n_before = len(sub)
        write_not_run(14, "not run: a mock record")
        s = Sched(submit=submit)
        s.tick()
        res["dependent_of_a_not_run_queued"] = any("r020_" in j for j in sub[n_before:])
        try:
            build(20)
            res["dependent_build"] = "built"
        except NotRun as e:
            res["dependent_build"] = str(e)
        for f in list((POOL / "queue" / "D").glob("*.json")):
            f.unlink()
        for n in ROWS:
            if n < 200 and load_rec(kname(n)) is None:
                write_not_run(n, "not run: a mock record")
        s = Sched(submit=submit)
        res["end"] = s.finish_if_done()
        res["end_file"] = (KD / "PART_END").exists()
    finally:
        CHAINS, POOL, KD = saved
        R57.WORK = CHAINS
    res["passed"] = bool(res["first_tick_queued"] == 22 and len(res["relaunched_once"]) == 1 and res["after_second_death"] == "DIED"
                         and res["dependent_of_a_not_run_queued"] and res["dependent_build"].startswith("not run: no source")
                         and res["end"] == "PART_END" and res["end_file"])
    return res


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--row", type=int)
    ap.add_argument("--k5", type=int)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--tick", action="store_true")
    ap.add_argument("--c0", action="store_true")
    ap.add_argument("--try", dest="tryn", type=int, default=1)
    ap.add_argument("--cap", type=int, default=None, help="smoke tests only")
    a = ap.parse_args()
    if a.list:
        for n in ROWS:
            print(n, cname(n), ROWS[n]["grid"], ROWS[n]["kind"], ROWS[n]["start"], ROWS[n].get("target"))
        return
    CHAINS.mkdir(parents=True, exist_ok=True)
    if a.c0:
        sys.exit(0 if control_c0(a.tryn) else 1)
    if a.tick:
        s = Sched()
        r = s.tick()
        print(r)
        for e in s.events:
            print(e)
        return
    n = a.row if a.row is not None else a.k5
    run_row(n, k5=a.k5 is not None, cap=a.cap)


if __name__ == "__main__":
    main()
