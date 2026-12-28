#!/usr/bin/env python3
"""m5_81_read.py: the readers of M5.81 (plan: ../tasks/m5_81_task_details.md).

Reads the printed lines of the two programs of the author's kit that M5.81 runs
(flux4d.c: all histories of one axis; dual4d.c: closed lines of charges with light
summed exactly). It runs nothing of the kit.

  m5_81_read.py rerun <out folder>                  part R: the checks each script printed (section 3)
  m5_81_read.py gate <R_quick405.json | R_quick408.json>   a gate from a script's own rows (section 3)
  m5_81_read.py build <out folder> <kit runs407>    the build gate of part D (section 3)
  m5_81_read.py pilot <out folder>                  the pilot of part D and its cut list (section 5)
  m5_81_read.py flux <out folder>                   the table and the words of part F (section 6)
  m5_81_read.py dual <out folder>                   the table and the words of part D (section 6)
  m5_81_read.py extra <out folder>                  the extra reading of amendment 1, a table without a word (section 10)
  m5_81_read.py selftest [kit histories dir]        the controls of the plan (section 7)

Two rules of construction. (1) No printed error bar of either program is used: flux4d.c prints
the squared mean axis and its error with five decimals, which is zero on the side of light in
large boxes, and block errors inside one run miss what differs between runs. Every rule compares
independent runs, and every error is the spread of independent runs. (2) A word names what its
rule measures and nothing more: STARTS APART says that the runs of the two starts ended apart,
not why; WITHIN 5 PERCENT says how far the four waves stand from a fitted loop, not what the
charge is.

File names: F_L<L>_K<K, five decimals>_s<0|1>_t<thermalization>.txt (X_L16_... for the runs of amendment 1), D_L<L>_mu<mu>_t<thermalization>.txt,
P_L<L>_mu<mu>_t<thermalization>.txt, G_L8_mu1.930_seed<n>.txt. A file whose line does not carry the
box, coupling and core of its name is set aside and listed. Every threshold is a module constant.
"""
import json
import math
import os
import re
import sys

import numpy as np

# ---- what the plan fixes (sections 4 and 5)
K_SCAN = (0.0500, 0.05061, 0.0512, 0.0516, 0.0520, 0.0530)
F_SIZES = (24, 32)
D_SIZE, P_SIZE = 24, 16                  # the box of part D and of its pilot
F_THERM = (10000, 15000, 20000)          # three runs of each start, one at each thermalization
D_K = 0.0023228
D_CORES = (1.895, 1.900, 1.905, 1.910)
D_THERM = (1000, 1500, 2000)             # three runs of each core, one at each thermalization
X_SIZE, X_PAIR = 16, 32                  # amendment 1: the longest wave of the first box is as long as the second wave of the other

# ---- thresholds of part F
TOGETHER = 1.5           # STARTS TOGETHER: the six V*m2 of a coupling lie within this factor
APART = 3.0              # STARTS APART: every V*m2 of one start is more than this factor over every V*m2 of the other ...
HIGH_KEPT = 0.8          # ... the higher start at the longest thermalization keeps at least this share of its value at the shortest ...
LOW_KEPT = 2.0           # ... and the lower start at the longest thermalization is at most this many times its value at the shortest

# ---- thresholds of part D
FILLED = 4.0             # the kit's read (quick407.py): response, longest over fourth wave, above this in every run: filled
LIGHT = 2.2              # ... under this in every run: light
LOOP_TOL = 0.05          # the kit's own tolerance on the response over one free loop (quick407.py)
PRECISION = 0.025        # LOW PRECISION: the scatter of the mean at a wave is over this share of the response
M_RANGE = (0.005, 3.0)   # range of the fitted mass, in units of the cell
X_FLOOR = 0.01           # a V*m2 printed as 0.00 is taken as this, the step of the print
EPS = 1e-9               # a tie at a threshold is read by the words of the plan: "within", "at least" and "at most" hold, "more than" does not
PILOT_ACC = 0.0045       # the cut rule of the pilot

# ---- the gates
GATE_MISS = 2.0          # one failed check is allowed if it misses by less than this many tolerances
BUILD_SIGMA = 4.0        # the build gate: each quantity within this many combined errors of the kit's kept runs
BUILD_MIN = 4            # ... from at least this many runs on each side
BUILD_SCATTER = 3.0      # ... and the fresh runs do not scatter more than this many times the kept ones

FLUX = re.compile(
    r"L (\d+) T (\d+) K ([\d.]+) B ([\d.]+) R (\d+) \| m2 [\d.eE+-]+\([\d.eE+-]+\) V\*m2 ([\d.eE+-]+)"
    r".*?K\*Fin\(k\) (-?[\d.eE+-]+)\([\d.eE+-]+\)")
FLUX2 = re.compile(r"K\*Fin\(2k\) (-?\d+\.\d+(?:[eE][+-]?\d+)?)(?= |$)")   # amendment 1: the strength of light at the second wave, printed without an error
DUAL = re.compile(
    r"(?:dual L (\d+)|L (\d+) T \d+) K ([\d.]+) mu ([\d.]+).*?direction ([\d.]+).*?acc ([\d.]+) \| alpha\(k\)/alpha(.*)")
PAIR = re.compile(r" (-?[\d.]+)\(([\d.na]+)\)")


def parse_flux(line):
    """One printed line of flux4d.c: V*m2 (two decimals) and the strength of light at the longest wave."""
    m = FLUX.search(line)
    if not m:
        return None
    L, T, K, B, R, vm2, lk = m.groups()
    V = int(L) ** 3 * int(T)
    return dict(L=int(L), T=int(T), B=float(B), R=int(R), V=V, K=float(K), x=float(vm2), m2=float(vm2) / V, light=float(lk))


def parse_flux2(line):
    """Amendment 1: the same line with the strength of light at the second wave, None where the line has none."""
    r = parse_flux(line)
    if r:
        m = FLUX2.search(line)
        r["light2"] = float(m.group(1)) if m else None
    return r


def parse_dual(line):
    m = DUAL.search(line)
    if not m:
        return None
    L = int(m.group(1) or m.group(2))
    a = np.array([float(p[0]) for p in PAIR.findall(m.group(7))[:4]])
    return dict(L=L, K=float(m.group(3)), mu=float(m.group(4)), lines=float(m.group(5)), acc=float(m.group(6)), a=a,
                dual=line.lstrip().startswith("dual"))


def last_line(path, parse):
    r = None
    for line in open(path, errors="replace"):
        r = parse(line) or r
    return r


def mean_err(vals):
    v = np.array(vals, float)
    return v.mean(0), v.std(0, ddof=1) / math.sqrt(len(v))


# ---- part R and the gates ------------------------------------------------------
SUMMARY_LINE = re.compile(r"^\d+ checks\b|^\d+ of \d+ PASS\b|^ALL PASS$|^\d+ FAIL$")   # the last line of a script, not a check


def rerun_file(path, rc=None):
    """The checks a quick script printed: its own word at the start or the end of a line. NOT RUN when the
    script ended on an error (an exit code other than 0 or 1, or a Python traceback) or printed no check."""
    ok, failed, trace = 0, [], False
    for line in open(path, errors="replace"):
        t = line.strip()
        trace = trace or t.startswith("Traceback (most recent call last)")
        if SUMMARY_LINE.search(t):
            continue
        if t.startswith("PASS ") or t.endswith(" PASS") or t.endswith(" ok"):
            ok += 1
        elif t.startswith("FAIL ") or t.endswith(" FAIL"):
            failed.append(t)
    ended = not trace and (rc is None or rc in (0, 1)) and ok + len(failed) > 0
    return dict(word="RUN" if ended else "NOT RUN", reproduced=ok, not_reproduced=len(failed), failed_lines=failed, exit_code=rc)


def read_rerun(folder):
    out = {}
    for f in sorted(os.listdir(folder)):
        if re.fullmatch(r"R_quick\d+\.txt", f):
            rcf = os.path.join(folder, f[:-4] + ".rc")
            rc = int(open(rcf).read().strip()) if os.path.exists(rcf) else None
            out[f[2:-4]] = rerun_file(os.path.join(folder, f), rc)
    return out


def gate(rows):
    """rows: the checks a quick script wrote (got, want, tol each). OPEN or CLOSED, with the failed checks."""
    rows = [r for r in rows if isinstance(r, dict) and all(k in r for k in ("got", "want", "tol"))]
    bad = [r for r in rows if not abs(r["got"] - r["want"]) <= r["tol"] * (1 + EPS)]
    narrow = [r for r in bad if r["tol"] > 0 and abs(r["got"] - r["want"]) < GATE_MISS * r["tol"] * (1 - EPS)]
    word = "OPEN" if rows and (not bad or (len(bad) == 1 and len(narrow) == 1)) else "CLOSED"
    return dict(word=word, checks=len(rows), failed=[dict(what=r.get("what", ""), got=r["got"], want=r["want"], tol=r["tol"]) for r in bad])


def build_gate(fresh, kept):
    """This build of dual4d.c against the kit's kept runs of the same program, box, coupling and core:
    the density of lines and the four ratios alpha(k)/alpha, each mean within BUILD_SIGMA combined errors, with a scatter
    of the fresh runs at most BUILD_SCATTER times the kept one. The error of both means is taken from the spread of the
    kept runs, which are the more numerous: the spread of a handful of fresh runs is itself too uncertain to carry it."""
    if len(fresh) < BUILD_MIN or len(kept) < BUILD_MIN:
        return dict(word="CLOSED", why="too few runs", fresh=len(fresh), kept=len(kept))
    out = dict(fresh=len(fresh), kept=len(kept), rows=[])
    for name, get in (("lines", lambda r: [r["lines"]]), ("alpha(k)/alpha", lambda r: r["a"])):
        f, k = np.array([get(r) for r in fresh], float), np.array([get(r) for r in kept], float)
        sk = np.maximum(k.std(0, ddof=1), 1e-300)
        z = np.abs(f.mean(0) - k.mean(0)) / (sk * math.sqrt(1 / len(f) + 1 / len(k)))
        wide = f.std(0, ddof=1) / sk
        out["rows"].append(dict(what=name, fresh=f.mean(0).tolist(), kept=k.mean(0).tolist(), errors_apart=z.tolist(), scatter_ratio=wide.tolist()))
    ok = all(max(r["errors_apart"]) <= BUILD_SIGMA and max(r["scatter_ratio"]) <= BUILD_SCATTER for r in out["rows"])
    out["word"] = "OPEN" if ok else "CLOSED"
    return out


def kept_dual(runs407, L=8, mu=1.93, K=D_K):
    out = []
    for f in ("dual.txt", "dual2.txt"):
        for line in open(os.path.join(runs407, f)):
            r = parse_dual(line)
            if r and r["dual"] and r["L"] == L and abs(r["mu"] - mu) < 1e-9 and abs(r["K"] - K) < 1e-9 and len(r["a"]) == 4:
                out.append(r)
    return out


def read_build(folder, runs407):
    fresh = []
    for f in sorted(os.listdir(folder)):
        if re.fullmatch(r"G_L8_mu1\.930_seed\d+\.txt", f):
            r = last_line(os.path.join(folder, f), parse_dual)
            if r and r["dual"] and r["L"] == 8 and abs(r["mu"] - 1.93) < 1e-9 and abs(r["K"] - D_K) < 1e-9 and len(r["a"]) == 4:
                fresh.append(r)
    return build_gate(fresh, kept_dual(runs407))


# ---- part F ------------------------------------------------------------------
def point_word(p):
    """p: start (0 ordered, 1 random) -> thermalization -> run, complete (three runs of each start)."""
    xs = {s: [max(p[s][t]["x"], X_FLOOR) for t in F_THERM] for s in (0, 1)}
    every = xs[0] + xs[1]
    if max(every) <= TOGETHER * min(every) * (1 + EPS):
        return "STARTS TOGETHER"
    hi, lo = (0, 1) if min(xs[0]) > max(xs[1]) else (1, 0)
    if (min(xs[hi]) > APART * max(xs[lo]) * (1 + EPS) and xs[hi][-1] >= HIGH_KEPT * xs[hi][0] * (1 - EPS)
            and xs[lo][-1] <= LOW_KEPT * xs[lo][0] * (1 + EPS)):
        return "STARTS APART"
    return "NEITHER"


def force_of(K, lights):
    """The force read from the waves, alpha over the mean strength of light of the given runs, with the error from their spread."""
    if len(lights) < 2 or min(lights) <= 0:
        return None
    m, e = mean_err(lights)
    return dict(force=math.pi * K / float(m), force_err=math.pi * K * float(e) / float(m) ** 2, light=float(m), light_factor=max(lights) / min(lights))


def point_row(K, p):
    """The row of one coupling. p: start -> thermalization -> run, with whatever runs are on file."""
    get = lambda key: [[p.get(s, {}).get(t, {}).get(key) for t in F_THERM] for s in (0, 1)]
    li = get("light")
    row = dict(K=K, alpha=math.pi * K, Vm2=get("x"), light=li,
               force_each=[[math.pi * K / l if l is not None and l > 0 else None for l in ls] for ls in li])
    if not all(len(p.get(s, {})) == len(F_THERM) for s in (0, 1)):
        row["word"] = "INCOMPLETE"
        return row
    row["word"] = point_word(p)
    row["force_by_start"] = [force_of(K, ls) for ls in li]          # of each start, from its three runs
    if row["word"] == "STARTS TOGETHER":                             # of the six runs, only where they are one group
        row["force_of_six"] = force_of(K, li[0] + li[1])
    return row


def size_table(points):
    """points: K -> start -> thermalization -> run, for the couplings of the scan that have a run on file."""
    near = lambda K: next((k for k in points if abs(K - k) < 1e-9), None)
    rows = [point_row(K, points[near(K)]) for K in K_SCAN if near(K) is not None]
    out = dict(rows=rows, longest_wave="one turn over the side of the box")
    for w, key in (("STARTS APART", "apart"), ("STARTS TOGETHER", "together"), ("NEITHER", "neither"), ("INCOMPLETE", "incomplete")):
        out[key] = [r["K"] for r in rows if r["word"] == w]
    out["without_a_run"] = [K for K in K_SCAN if near(K) is None]
    out["word"] = "RUN" if any(r["word"] != "INCOMPLETE" for r in rows) else "NOT RUN"
    return out


def read_flux(folder):
    sizes, aside = {L: {} for L in F_SIZES}, []
    for f in sorted(os.listdir(folder)):
        if not f.startswith("F_") or not f.endswith(".txt"):
            continue
        m = re.fullmatch(r"F_L(\d+)_K(\d\.\d{5})_s([01])_t(\d+)\.txt", f)
        run = last_line(os.path.join(folder, f), parse_flux) if m else None
        ok = bool(run) and int(m.group(1)) in F_SIZES and int(m.group(4)) in F_THERM and any(abs(float(m.group(2)) - k) < 1e-9 for k in K_SCAN)
        ok = ok and run["L"] == run["T"] == int(m.group(1)) and run["B"] == 0 and run["R"] == 0 and abs(run["K"] - float(m.group(2))) < 1e-9
        if not ok:
            aside.append(f)
            continue
        sizes[int(m.group(1))].setdefault(float(m.group(2)), {}).setdefault(int(m.group(3)), {})[int(m.group(4))] = run
    out = {}
    for L, pts in sorted(sizes.items()):
        out[str(L)] = size_table(pts)
    out["set_aside"] = aside
    return out


# ---- amendment 1: the extra reading -------------------------------------------
def three(vals):
    """The mean of the three runs of one start with the error from their spread; none unless the three are on file."""
    if any(v is None for v in vals):
        return None
    m, e = mean_err(vals)
    return dict(mean=float(m), err=float(e))


def read_extra(folder):
    """A table without a word. The strength of light at a wave 16 cells long on two boxes: the longest wave of 16^4
    (the runs of part X, files X_L16_...) and the second wave of 32^4 (the runs of part F on that size), at each coupling
    and start, run by run, with V*m2 of the same runs beside them. Files are checked as those of part F are, and one
    that fails is set aside and listed, on either box. A line without a readable second wave is listed: on 32^4 the run
    is not used, on 16^4 its first wave is. What is compared with the printed line: the size, T, the coupling, B = 0 and
    R = 0. The start and the thermalization are in the name only, since the program does not print them."""
    runs, aside, no_second = {X_SIZE: {}, X_PAIR: {}}, [], []
    for f in sorted(os.listdir(folder)):
        if not f.endswith(".txt") or not f.startswith(("X_", "F_L%d_" % X_PAIR)):
            continue
        m = re.fullmatch(r"([XF])_L(\d+)_K(\d\.\d{5})_s([01])_t(\d+)\.txt", f)
        L = X_SIZE if f.startswith("X_") else X_PAIR
        run = last_line(os.path.join(folder, f), parse_flux2) if m else None
        ok = bool(run) and int(m.group(2)) == L and int(m.group(5)) in F_THERM and any(abs(float(m.group(3)) - k) < 1e-9 for k in K_SCAN)
        ok = ok and run["L"] == run["T"] == L and run["B"] == 0 and run["R"] == 0 and abs(run["K"] - float(m.group(3))) < 1e-9
        if not ok:
            aside.append(f)
            continue
        if run["light2"] is None:
            no_second.append(f)
            if L == X_PAIR:                                # on 32^4 the second wave is the reading
                continue
        runs[L].setdefault(float(m.group(3)), {}).setdefault(int(m.group(4)), {})[int(m.group(5))] = run
    rows = []
    for K in K_SCAN:
        pick = lambda L, s, key: [runs[L].get(next((k for k in runs[L] if abs(K - k) < 1e-9), None), {}).get(s, {}).get(t, {}).get(key) for t in F_THERM]
        starts = []
        for s in (0, 1):
            a, b = pick(X_SIZE, s, "light"), pick(X_PAIR, s, "light2")
            starts.append(dict(start=s, box16_first_wave=a, box16_Vm2=pick(X_SIZE, s, "x"), box16_second_wave=pick(X_SIZE, s, "light2"),
                               box32_second_wave=b, box32_Vm2=pick(X_PAIR, s, "x"), box16_first_wave_of_three=three(a), box32_second_wave_of_three=three(b)))
        rows.append(dict(K=K, alpha=math.pi * K, starts=starts))
    return dict(wave="16 cells long: the longest wave of 16^4 and the second wave of 32^4", thermalizations=list(F_THERM), rows=rows,
                set_aside=aside, without_a_second_wave=no_second)


def extra_gate(records):
    """Amendment 1: the gate of part X, read from the records of the driver's manifest. OPEN only when the last call of
    parts F and D that ran (not a listing, at full scale) took no option of the cut order, ran at least one job and has
    ended with return code 0 (every job ended) or 5 (a job ended on its own error); CLOSED when it returned at the cap (3)
    or on a power warning (4), when it has no end record, when it ran no job, and when there is no such call."""
    last, rc, jobs, mine = None, None, 0, False
    for r in records:
        if not isinstance(r, dict):
            continue
        if r.get("part") == "call":
            mine = r.get("which") == "FD" and r.get("scale") == "full" and r.get("listing") is False
            if mine:
                last, rc, jobs = r, None, 0
        elif r.get("part") == "end":
            if last is not None and r.get("id") is not None and r.get("id") == last.get("id"):
                rc = r.get("rc")
        elif mine and r.get("part") == "FD" and "name" in r:   # a job of that call: its records stand before the next call record
            jobs += 1
    if last is None:
        return dict(word="CLOSED", why="no call of parts F and D has run at full scale")
    if last.get("d_runs") != 3 or last.get("sizes") != "24,32":
        return dict(word="CLOSED", why="that call took a cut of section 8")
    if rc is None:
        return dict(word="CLOSED", why="that call has no end record")
    if rc not in (0, 5):
        return dict(word="CLOSED", why="that call returned at the cap or on a power warning (return code %s)" % rc)
    if jobs == 0:
        return dict(word="CLOSED", why="that call ran no job")
    return dict(word="OPEN", why="")


# ---- part D ------------------------------------------------------------------
def loop(L, m, _cache={}):
    """One closed loop of a free charge without spin and of mass m on L^4 cells, for the four
    longest waves, in the normalization of the kit's histories/quick407.py (re-derived here):
    hopping w = 1/(2(3 + cosh m)), G(p) = 1/(1 - 2w sum_mu cos p_mu),
    loop_k = < 4 w^2 sin^2(p_0) G(p) (G(p) - G(p + k e_1)) >_p."""
    if L not in _cache:
        p = 2 * math.pi * np.arange(L) / L
        a, b, c, d = np.meshgrid(p, p, p, p, indexing="ij", sparse=True)
        _cache[L] = (np.cos(a) + np.cos(b) + np.cos(c) + np.cos(d), np.sin(a) ** 2)
    C, S = _cache[L]
    w = 1 / (2 * (3 + math.cosh(m)))
    G = 1 / (1 - 2 * w * C)
    s = 4 * w * w * S * G
    return np.array([np.mean(s * (G - np.roll(G, -k, 1))) for k in (1, 2, 3, 4)])


def response(L, K, a):
    """(1 - alpha(k)/alpha) khat^2 / (4 pi^2 K), k = 1..4."""
    return (1 - np.asarray(a, float)) * 4 * np.sin(math.pi * np.arange(1, 5) / L) ** 2 / (4 * math.pi ** 2 * K)


GRID = np.geomspace(M_RANGE[0], M_RANGE[1], 400)


def worst(L, y, m):
    """The largest relative deviation of the four waves from the loop of mass m at strength one."""
    return float(np.max(np.abs(y / loop(L, m) - 1)))


def fit_mass(L, y):
    """The mass of the free loop at strength one whose largest relative deviation from the four waves is
    smallest (a ladder over the range, refined by golden section). Returns the mass, that deviation, and
    whether the mass sits at an end of the range. No weights and no errors enter."""
    i = int(np.argmin([worst(L, y, m) for m in GRID]))
    lo, hi = GRID[max(i - 1, 0)], GRID[min(i + 1, len(GRID) - 1)]
    g = (math.sqrt(5) - 1) / 2
    x1, x2 = hi - g * (hi - lo), lo + g * (hi - lo)
    f1, f2 = worst(L, y, x1), worst(L, y, x2)
    for _ in range(40):
        if f1 < f2:
            hi, x2, f2 = x2, x1, f1
            x1 = hi - g * (hi - lo)
            f1 = worst(L, y, x1)
        else:
            lo, x1, f1 = x1, x2, f2
            x2 = lo + g * (hi - lo)
            f2 = worst(L, y, x2)
    m = (lo + hi) / 2
    return m, worst(L, y, m), bool(m < M_RANGE[0] * 1.02 or m > M_RANGE[1] / 1.02)


def fit_two(L, y):
    """A print without a word: strength and mass both free. At each mass of the ladder the strength that makes
    the largest relative deviation smallest is the middle of the largest and the smallest ratio of wave to loop."""
    best = None
    for m in GRID:
        r = y / loop(L, m)
        if r.min() <= 0:
            continue
        d = float((r.max() - r.min()) / (r.max() + r.min()))
        if best is None or d < best[2]:
            best = (float(m), float((r.max() + r.min()) / 2), d)
    return None if best is None else dict(mass=best[0], strength=best[1], worst=best[2])


def core_row(runs):
    """runs: parsed lines of one core, one per run. The row of that core: its table, its word and its flags."""
    L, K, mu, n = runs[0]["L"], runs[0]["K"], runs[0]["mu"], len(runs)
    row = dict(L=L, K=K, mu=mu, runs=n, flags=[], lines=[r["lines"] for r in runs], acc=[r["acc"] for r in runs])
    if any(len(r["a"]) < 4 for r in runs):                 # a box under 8 cells a side prints fewer than four waves
        row["word"] = "TOO FEW WAVES"
        return row
    raw = np.array([1 - r["a"] for r in runs])             # 1 - alpha(k)/alpha, the quantity the kit's ratio is taken of
    Y = np.array([response(L, K, r["a"]) for r in runs])   # the same times khat^2 / (4 pi^2 K), the quantity the loop is fitted to
    y = Y.mean(0)
    ratios = [float(q[0] / q[3]) if q[0] > 0 and q[3] > 0 else float("nan") for q in raw]
    row.update(one_minus_ratio=raw.mean(0).tolist(), response=y.tolist(), ratio_1_over_4=ratios,
               scatter_of_mean=(Y.std(0, ddof=1) / math.sqrt(n) / np.maximum(np.abs(y), 1e-300)).tolist() if n > 1 else None)
    if n > 1 and all(q > FILLED * (1 + EPS) for q in ratios):   # nan compares false: a run without a positive response is not filled
        row["word"] = "FILLED"
        return row
    if not all(q < LIGHT for q in ratios):
        row["flags"].append("BETWEEN")
    if n > 1 and max(row["scatter_of_mean"]) > PRECISION:
        row["flags"].append("LOW PRECISION")
    each = [fit_mass(L, Y[i]) for i in range(n)]           # the mass of each run by itself: their spread is the error of the mass
    m, dev, at_end = fit_mass(L, y)
    masses = [e[0] for e in each]
    if at_end or any(e[2] for e in each):
        row["flags"].append("MASS AT AN END OF THE RANGE")
    row.update(mass=float(np.mean(masses)), mass_err=float(np.std(masses, ddof=1) / math.sqrt(n)) if n > 1 else None, mass_each=masses,
               mass_of_mean=m, deviation=(y / loop(L, m) - 1).tolist(), worst_deviation=dev, free_strength=fit_two(L, y))
    row["word"] = "ONE RUN" if n < 2 else ("WITHIN 5 PERCENT" if dev <= LOOP_TOL * (1 + EPS) else "NOT WITHIN 5 PERCENT")
    return row


def read_dual(folder):
    cores, aside = {c: {} for c in D_CORES}, []
    for f in sorted(os.listdir(folder)):
        if not f.startswith("D_") or not f.endswith(".txt"):
            continue
        m = re.fullmatch(r"D_L(\d+)_mu(\d\.\d{3})_t(\d+)\.txt", f)
        r = last_line(os.path.join(folder, f), parse_dual) if m else None
        core = next((c for c in D_CORES if m and abs(float(m.group(2)) - c) < 1e-9), None)
        ok = bool(r) and core is not None and int(m.group(1)) == D_SIZE and int(m.group(3)) in D_THERM and r["dual"]
        ok = ok and r["L"] == D_SIZE and abs(r["mu"] - core) < 1e-9 and abs(r["K"] - D_K) < 1e-9
        if not ok:
            aside.append(f)
            continue
        cores[core][int(m.group(3))] = r
    rows = []
    for c in D_CORES:
        rows.append(core_row([cores[c][t] for t in sorted(cores[c])]) if cores[c] else dict(mu=c, runs=0, flags=[], word="NOT RUN"))
    return dict(rows=rows, set_aside=aside)


def read_pilot(folder):
    """The pilot has one run per core, so no word of part D is read from it: the cut rule uses its printed
    acceptance and the kit's ratio of the longest to the fourth wave. A core without a readable pilot is cut."""
    rows = []
    for c in D_CORES:
        f = os.path.join(folder, "P_L%d_mu%.3f_t500.txt" % (P_SIZE, c))
        r = last_line(f, parse_dual) if os.path.exists(f) else None
        if r and r["dual"] and len(r["a"]) == 4 and r["L"] == P_SIZE and abs(r["mu"] - c) < 1e-9 and abs(r["K"] - D_K) < 1e-9:
            ratio = float((1 - r["a"][0]) / (1 - r["a"][3])) if r["a"][0] < 1 and r["a"][3] < 1 else float("nan")
            rows.append(dict(mu=c, acc=r["acc"], lines=r["lines"], ratio_1_over_4=ratio, cut=bool(not ratio <= FILLED * (1 + EPS) or r["acc"] > PILOT_ACC * (1 + EPS))))
        else:
            rows.append(dict(mu=c, cut=True, why="no readable pilot"))
    return dict(rows=rows, cut_cores=[r["mu"] for r in rows if r["cut"]])


# ---- controls ------------------------------------------------------------------
def _flux(L, K, x, light, T=None, B=0.0, R=0, light2=None):
    """A made line in the print format of flux4d.c (m2 and its error with five decimals, V*m2 with two)."""
    T = T or L
    line = ("L %d T %d K %.5f B %.4f R %d | m2 %.5f(%.5f) V*m2 %.2f nem 0.0 nn 0.0 | K<F^2> 0.4 "
            "K*Fin(k) %.4f(%.4f) K*Fin(2k) 0.5 Fout 0 | xi 1 acc 0.5 link 0.05 del 1 km 1\n" % (L, T, K, B, R, x / L ** 4, 0.0, x, light, 0.0))
    return line if light2 is None else line.replace("K*Fin(2k) 0.5 ", "K*Fin(2k) %.4f " % light2)


# a line as flux4d.c printed it in a timing run of PLAN (16^4, a coupling outside the scan): the print format itself
PRINTED = ("L 16 T 16 K 0.05100 B 0.0000 R 0 | m2 0.00134(0.00008) V*m2 87.86 nem 0.00001 nn 0.0241 | K<F^2> 0.3466 "
           "K*Fin(k) 0.1867(0.0150) K*Fin(2k) 0.3422 Fout 9.5e-29 | xi 12.78 acc 0.69 link 0.048 del 1.23 km 1\n")


def _point(L, K, ordered, random):
    """ordered, random: three (V*m2, light) each, at the three thermalizations."""
    return {s: {t: parse_flux(_flux(L, K, *v)) for t, v in zip(F_THERM, vals)} for s, vals in ((0, ordered), (1, random))}


def selftest(kit=None):
    import tempfile
    bad = 0

    def chk(name, got, want):
        nonlocal bad
        ok = want[0] <= got <= want[1] if isinstance(want, tuple) and not isinstance(got, tuple) else got == want
        bad += not ok
        print("%-4s %-100s got %s, expected %s" % ("PASS" if ok else "FAIL", name, got, want))

    for L in F_SIZES:
        V = L ** 4
        li, ln_ = [(1.7, 0.70)] * 3, [(0.009 * V, 0.10)] * 3
        pw = lambda o, r: point_word(_point(L, 0.0516, o, r))
        t = "C-4 %d^4 " % L
        chk(t + "the six runs equal", pw(li, li), "STARTS TOGETHER")
        step = 0.5e-5 * V                                   # V*m2 where the five-decimal print of m2 steps from 0.00000 to 0.00001
        chk(t + "V*m2 just over and just under the step of the five-decimal print", pw([(step * 1.03, 0.7)] * 3, [(step * 0.97, 0.7)] * 3), "STARTS TOGETHER")
        chk(t + "a factor of 1.4 with scatter inside each start", pw([(2.0, 0.7), (2.3, 0.7), (2.1, 0.7)], [(1.7, 0.7), (1.8, 0.7), (1.65, 0.7)]), "STARTS TOGETHER")
        chk(t + "a factor of exactly 1.5 is within it", pw([(0.15, 0.7)] * 3, [(0.10, 0.7)] * 3), "STARTS TOGETHER")
        chk(t + "a factor of 1.6", pw([(2.72, 0.7)] * 3, li), "NEITHER")
        chk(t + "V*m2 printed as 0.00 in one run is taken as 0.01", pw([(0.0, 0.7), (1.7, 0.7), (1.7, 0.7)], li), "NEITHER")
        chk(t + "the ordered start high, the random one low", pw(ln_, li), "STARTS APART")
        chk(t + "the same with the starts exchanged", pw(li, ln_), "STARTS APART")
        chk(t + "the same with the low start scattering by 30 percent", pw(ln_, [(1.7, 0.7), (1.9, 0.7), (2.2, 0.7)]), "STARTS APART")
        chk(t + "a weak high start: squared mean axis 0.0008 against 1.7 over the cells", pw([(0.0008 * V, 0.3)] * 3, li), "STARTS APART")
        chk(t + "a factor of exactly 3 is not more than 3", pw([(0.45, 0.3)] * 3, [(0.15, 0.7)] * 3), "NEITHER")
        chk(t + "the high start at 20,000 at exactly 0.8 of its value at 10,000", pw([(8.50, 0.3), (8.50, 0.3), (6.80, 0.3)], [(1.0, 0.7)] * 3), "STARTS APART")
        chk(t + "the low start at 20,000 at exactly twice its value at 10,000", pw([(85.0, 0.3)] * 3, [(1.0, 0.7), (1.5, 0.7), (2.0, 0.7)]), "STARTS APART")
        chk(t + "the high start falling as one over the sweeps", pw([(0.0693 * V, 0.1), (0.0511 * V, 0.1), (0.0405 * V, 0.1)], li), "NEITHER")
        chk(t + "the high start falling as the sweeps to the power minus 0.4 passes (the limit the plan states)", pw([(2.053 * V / 100, 0.1), (1.9 * V / 100, 0.1), (1.662 * V / 100, 0.1)], li), "STARTS APART")
        chk(t + "the low start rising toward the high one", pw(ln_, [(1.7, 0.7), (40, 0.5), (0.002 * V, 0.3)]), "NEITHER")
        chk(t + "the low start more than doubling while still far below", pw(ln_, [(1.7, 0.7), (3.0, 0.7), (4.3, 0.7)]), "NEITHER")
        chk(t + "a factor of 2.9", pw([(0.0029 * V, 0.2)] * 3, [(0.0010 * V, 0.3)] * 3), "NEITHER")
        chk(t + "the runs of the two starts interleaved", pw([(1.7, 0.7), (300, 0.5), (1.7, 0.7)], [(300, 0.5), (1.7, 0.7), (300, 0.5)]), "NEITHER")
        pts = {K: _point(L, K, *v) for K, v in zip(K_SCAN, [(li, li), (li, li), (li, li), (ln_, li), (ln_, ln_)])}
        pts[K_SCAN[4]][1].pop(F_THERM[2])                   # one run of the fifth coupling is not on file; the sixth has none
        tab = size_table(pts)
        chk(t + "table: the couplings sorted by word, the incomplete one kept with its runs, the absent one listed",
            (tab["together"], tab["apart"], tab["incomplete"], tab["without_a_run"]), ([K_SCAN[0], K_SCAN[1], K_SCAN[2]], [K_SCAN[3]], [K_SCAN[4]], [K_SCAN[5]]))
        chk(t + "table: an incomplete coupling prints the runs it has", (tab["rows"][4]["word"], tab["rows"][4]["Vm2"][1][2], tab["rows"][4]["Vm2"][1][0] is not None), ("INCOMPLETE", None, True))
        chk(t + "table: where the starts are together the force is alpha over the mean light of the six runs", round(tab["rows"][0]["force_of_six"]["force"], 4), round(math.pi * K_SCAN[0] / 0.70, 4))
        r3 = tab["rows"][3]
        chk(t + "table: where the starts are apart no force of the six runs is printed", "force_of_six" in r3, False)
        chk(t + "table: ... and each start has its own force", [round(f["force"], 3) for f in r3["force_by_start"]], [round(math.pi * K_SCAN[3] / 0.10, 3), round(math.pi * K_SCAN[3] / 0.70, 3)])
        chk(t + "table: a coupling outside the scan is not taken", len(size_table({0.0555: _point(L, 0.0555, li, li)})["rows"]), 0)
    with tempfile.TemporaryDirectory() as td:
        def put(name, text):
            open(os.path.join(td, name), "w").write(text)
        for K in K_SCAN[:2]:
            for s in (0, 1):
                for th in F_THERM:
                    put("F_L24_K%.5f_s%d_t%d.txt" % (K, s, th), _flux(24, K, 1.7, 0.7))
        put("F_L24_K0.05120_s0_t10000.txt", _flux(24, 0.0512, 1.7, 0.7, T=12))          # another T
        put("F_L24_K0.05120_s0_t15000.txt", _flux(24, 0.0512, 1.7, 0.7, B=0.0132))      # the quadratic term on
        put("F_L24_K0.05120_s0_t20000.txt", _flux(24, 0.0512, 1.7, 0.7, R=5))           # a pair put in
        put("F_L24_K0.05120_s1_t10000.txt", _flux(24, 0.0516, 1.7, 0.7))                # another coupling than the name
        put("F_L24_K0.0500_s0_t10000.txt", _flux(24, 0.05, 99.0, 0.7))                  # four decimals in the name
        put("F_L16_K0.05000_s0_t10000.txt", _flux(16, 0.05, 1.7, 0.7))                  # a size outside the plan
        put("F_L24_K0.05000_s0_t5000.txt", _flux(24, 0.05, 1.7, 0.7))                   # a thermalization outside the plan
        r = read_flux(td)
        chk("C-4 files: two couplings read, seven files set aside, the other size listed as not run", (len(r["24"]["rows"]), len(r["set_aside"]), r["32"]["word"]), (2, 7, "NOT RUN"))
        chk("C-4 files: the file with four decimals did not replace the run of its coupling", r["24"]["rows"][0]["Vm2"][0][0], 1.7)
    # C-3: the reader of part D on made lines
    L, K, m0 = 8, D_K, 0.30
    kh = 4 * np.sin(math.pi * np.arange(1, 5) / L) ** 2 / (4 * math.pi ** 2 * K)
    made = lambda m, s=1.0, L_=8: 1 - s * loop(L_, m) / (4 * np.sin(math.pi * np.arange(1, 5) / L_) ** 2 / (4 * math.pi ** 2 * K))
    rng = np.random.default_rng(81)

    def runs(a4, noise=0.01, n=3, mu=1.9):
        a4 = np.array(a4, float)
        return [dict(L=L, K=K, mu=mu, lines=0.01, acc=0.003, dual=True, a=1 - (1 - a4) * (1 + noise * rng.standard_normal(4))) for _ in range(n)]
    r = core_row(runs(made(m0)))
    chk("C-3 a made free loop of mass 0.30, three runs with one percent of scatter", r["word"], "WITHIN 5 PERCENT")
    chk("C-3 ... its mass", round(r["mass"], 3), (0.28, 0.32))
    chk("C-3 ... the error of the mass is the spread of the three runs' own masses", round(r["mass_err"], 4), round(float(np.std(r["mass_each"], ddof=1) / math.sqrt(3)), 4))
    bent = made(m0)
    bent[1] = 1 - (1 - bent[1]) * 1.25
    chk("C-3 the second wave 25 percent off the loop", core_row(runs(bent))["word"], "NOT WITHIN 5 PERCENT")
    chk("C-3 a loop of strength 1.5 at mass 0.1", core_row(runs(made(0.1, 1.5)))["word"], "NOT WITHIN 5 PERCENT")
    alt = np.array([1.0, 1.085, 1.0, 1.085]) * (1 - made(0.45))             # two waves 8.5 percent up: the best loop splits the difference
    r = core_row(runs(1 - alt, noise=0.0005))
    chk("C-3 waves alternately 0 and 8.5 percent over a loop: the loop that splits the difference lies within 5 percent", r["word"], "WITHIN 5 PERCENT")
    chk("C-3 ... at a largest deviation between 3 and 5 percent", round(r["worst_deviation"], 3), (0.03, 0.05))
    alt = np.array([1.0, 1.12, 1.0, 1.12]) * (1 - made(0.45))
    chk("C-3 waves alternately 0 and 12 percent over a loop: no loop of the range lies within 5 percent", core_row(runs(1 - alt, noise=0.0005))["word"], "NOT WITHIN 5 PERCENT")
    fl = 1 - (loop(L, m0)[0] / kh[0]) * np.array([1, 0.2, 0.08, 0.04]) * 6
    chk("C-3 a response that falls as for light with a mass", core_row(runs(fl))["word"], "FILLED")
    lost = [dict(L=L, K=K, mu=1.9, lines=0.01, acc=0.003, dual=True, a=np.array([fl[0], fl[1], fl[2], 1 + q])) for q in (2e-4, -1e-4, 3e-4)]
    chk("C-3 a fourth wave lost in its scatter is not read as filled", core_row(lost)["word"] != "FILLED", True)
    r = core_row(runs(made(m0), n=1))
    chk("C-3 one run alone: the word, a mass, no error and no scatter", (r["word"], r["mass_err"], r["scatter_of_mean"], 0.28 < r["mass"] < 0.32), ("ONE RUN", None, None, True))
    chk("C-3 eight percent of scatter between the runs carries the flag of low precision", "LOW PRECISION" in core_row(runs(made(m0), noise=0.08))["flags"], True)
    r = core_row(runs(made(0.002), noise=0.001))
    chk("C-3 a loop lighter than the range carries the flag of the end of the range", "MASS AT AN END OF THE RANGE" in r["flags"], True)
    r = core_row(runs(made(0.002, 1.5), noise=0.001))
    chk("C-3 ... also when it is not within 5 percent", (r["word"], "MASS AT AN END OF THE RANGE" in r["flags"]), ("NOT WITHIN 5 PERCENT", True))
    r = core_row(runs(1 - (loop(L, m0)[0] / kh[0]) * np.array([1, 0.60, 0.50, 0.42]), noise=0.001))
    chk("C-3 a ratio of the longest to the fourth wave of 2.4 carries the flag", "BETWEEN" in r["flags"], True)
    r = core_row(runs(made(0.2, 0.8), noise=0.001))
    chk("C-3 a loop of strength 0.8: the free fit prints the strength", round(r["free_strength"]["strength"], 2), (0.78, 0.82))
    chk("C-3 ... and its mass", round(r["free_strength"]["mass"], 2), (0.19, 0.21))
    r = core_row(runs(made(0.2, L_=8), noise=0.0))
    chk("C-3 the printed ratio is that of 1 - alpha(k)/alpha, not of the response the loop is fitted to", round(r["ratio_1_over_4"][0] / (r["one_minus_ratio"][0] / r["one_minus_ratio"][3]), 6), 1.0)
    neg = parse_dual("dual L 8 K 0.0023228 mu 1.7000 | charge per cell and direction 0.100000 acc 0.0200 | alpha(k)/alpha -0.200000(0.001000) 0.500000(0.001000) 0.800000(0.001000) 0.900000(0.001000)")
    chk("C-3 a printed ratio below zero is read", len(neg["a"]), 4)
    with tempfile.TemporaryDirectory() as td:
        def dline(L_, mu, acc, a4, K_=D_K):
            return ("dual L %d K %.7f mu %.4f | charge per cell and direction 0.012000 acc %.4f | alpha(k)/alpha" % (L_, K_, mu, acc)
                    + "".join(" %.6f(%.6f)" % (v, 2e-6) for v in a4) + "\n")
        put = lambda name, text: open(os.path.join(td, name), "w").write(text)
        m16 = made(m0, L_=16)
        put("P_L16_mu1.895_t500.txt", dline(16, 1.895, 0.0030, [0.99, 0.998, 0.9992, 0.9996]))   # ratio 25: filled
        put("P_L16_mu1.900_t500.txt", dline(16, 1.900, 0.0060, m16))                              # acceptance over the limit
        put("P_L16_mu1.905_t500.txt", dline(16, 1.905, 0.0030, m16))                              # kept
        put("P_L8_mu1.910_t500.txt", dline(8, 1.910, 0.0030, made(m0)))                           # a pilot of another size is no pilot
        chk("C-3 the pilot: a filled core, a core with an acceptance of 0.0060 and a core with a pilot of another size are cut, one is kept", read_pilot(td)["cut_cores"], [1.895, 1.9, 1.91])
        put("P_L16_mu1.905_t500.txt", dline(16, 1.905, 0.0030, [0.9, 0.95, 0.97, 1.0002]))
        chk("C-3 the pilot: a fourth ratio printed above one cuts the core", 1.905 in read_pilot(td)["cut_cores"], True)
        put("P_L16_mu1.905_t500.txt", dline(16, 1.905, 0.0030, [0.9988, 0.9992, 0.9995, 0.9997]))
        chk("C-3 the pilot: a ratio of exactly 4 is not more than 4, and the core is kept", 1.905 in read_pilot(td)["cut_cores"], False)
        m24 = made(m0, L_=24)
        for th in D_THERM:
            put("D_L24_mu1.910_t%d.txt" % th, dline(24, 1.910, 0.003, m24))
        put("D_L24_mu1.905_t1000.txt", dline(24, 1.910, 0.003, m24))                              # another core than the name
        put("D_L24_mu1.900_t1000.txt", dline(24, 1.900, 0.003, m24, K_=0.03))                     # another coupling
        put("D_L16_mu1.895_t1000.txt", dline(16, 1.895, 0.003, m16))                              # another size
        r = read_dual(td)
        chk("C-3 files of part D: one core read from three runs, three files set aside, three cores listed as not run, no pilot file taken",
            ([x["word"] for x in r["rows"]], len(r["set_aside"])), (["NOT RUN", "NOT RUN", "NOT RUN", "WITHIN 5 PERCENT"], 3))
        put("R_quick000.txt", "PASS row a: 1 (expected 1)  [3s]\nsome text 1.0 1.0 +- 0.1 ok\nother 2.0 1.0 +- 0.1 FAIL\n3 checks, 1 FAIL\n")
        put("R_quick001.txt", "a 1.0 1.0 +- 0.1 PASS\nb 1.0 1.0 +- 0.1 PASS\nALL PASS\n")
        put("R_quick002.txt", "a 1.0 1.0 +- 0.1 PASS\nTraceback (most recent call last):\n  File x\nValueError\n")
        put("R_quick003.txt", "a 1.0 1.0 +- 0.1 PASS\n")
        put("R_quick003.rc", "139\n")
        rr = read_rerun(td)
        chk("C-6 part R: two reproduced and one not, the last line not counted", [rr["quick000"][k] for k in ("word", "reproduced", "not_reproduced")], ["RUN", 2, 1])
        chk("C-6 part R: a last line ALL PASS is not counted as a check", rr["quick001"]["reproduced"], 2)
        chk("C-6 part R: a script that ends on a traceback, and one with an exit code of 139", (rr["quick002"]["word"], rr["quick003"]["word"]), ("NOT RUN", "NOT RUN"))
    g = lambda rows: gate(rows)["word"]
    row = lambda got, want=1.0, tol=0.1: dict(what="x", got=got, want=want, tol=tol)
    chk("C-6 gate: every check inside its tolerance", g([row(1.05), row(0.95)]), "OPEN")
    chk("C-6 gate: one check out by less than twice its tolerance", g([row(1.15), row(0.95)]), "OPEN")
    chk("C-6 gate: one check out by twice its tolerance", g([row(1.25, 1.0, 0.125), row(0.95)]), "CLOSED")
    chk("C-6 gate: two checks out narrowly", g([row(1.15), row(0.85)]), "CLOSED")
    chk("C-6 gate: two checks at exactly their tolerance are inside", g([row(1.1), row(0.9)]), "OPEN")
    chk("C-6 gate: no rows written", g([]), "CLOSED")
    fr = lambda shift=0.0, n=6, sc=1.0: [dict(lines=0.0102 + 1e-4 * rng.standard_normal(), a=np.array([0.99968, 0.99974, 0.99978, 0.99979]) + shift + sc * 1.5e-5 * rng.standard_normal(4)) for _ in range(n)]
    kept20 = fr(n=20)
    chk("C-6 build gate: fresh runs like the kept ones", build_gate(fr(), kept20)["word"], "OPEN")
    chk("C-6 build gate: fresh ratios lower by 0.0002", build_gate(fr(-2e-4), kept20)["word"], "CLOSED")
    chk("C-6 build gate: fresh ratios lower by 0.0002 behind six times the scatter", build_gate(fr(-2e-4, sc=6.0), kept20)["word"], "CLOSED")
    chk("C-6 build gate: three fresh runs", build_gate(fr(n=3), kept20)["word"], "CLOSED")
    # C-8: amendment 1, the extra reading
    r = parse_flux2(PRINTED)
    chk("C-8 a line as the program printed it: the first and the second wave", (r["light"], r["light2"], r["x"]), (0.1867, 0.3422, 87.86))
    chk("C-8 a second wave printed below zero is read", parse_flux2(_flux(16, 0.05, 1.7, 0.7, light2=-0.0125))["light2"], -0.0125)
    cut = PRINTED.replace(" K*Fin(2k) 0.3422", "")
    chk("C-8 a line without the second wave: none is read, and the reader of part F reads the line as before", (parse_flux2(cut)["light2"], parse_flux(cut) == parse_flux(PRINTED)), (None, True))
    broken = [PRINTED.replace("K*Fin(2k) 0.3422", "K*Fin(2k) " + t) for t in ("-", "nan", "inf", "0.34.22", "0.3422x")]
    chk("C-8 a second wave that is no number (cut short, nan, inf, two points, a letter) is read as none, and the line is still read", [parse_flux2(t)["light2"] for t in broken], [None] * 5)
    with tempfile.TemporaryDirectory() as td:
        def put(name, text):
            open(os.path.join(td, name), "w").write(text)
        val = lambda L, i, s, j: round(0.1 * L / 16 + 0.01 * i + 0.001 * s + 0.0001 * j, 4)   # a strength of its own for each box, coupling, start and run
        vm2 = lambda L, i, s, j: float(100 * L + 10 * i + 3 * s + j)                           # and a V*m2 of its own
        for i, K in enumerate(K_SCAN[:3]):
            for s in (0, 1):
                for j, th in enumerate(F_THERM):
                    put("X_L16_K%.5f_s%d_t%d.txt" % (K, s, th), _flux(16, K, vm2(16, i, s, j), val(16, i, s, j), light2=0.9 + 0.01 * s + 0.001 * j))
                    put("F_L32_K%.5f_s%d_t%d.txt" % (K, s, th), _flux(32, K, vm2(32, i, s, j), 0.8, light2=val(32, i, s, j)))
                    put("F_L24_K%.5f_s%d_t%d.txt" % (K, s, th), _flux(24, K, 24.0, 0.8, light2=0.777))
        K2, K3, K4 = K_SCAN[2], K_SCAN[3], K_SCAN[4]
        os.remove(os.path.join(td, "X_L16_K%.5f_s1_t%d.txt" % (K2, F_THERM[1])))                          # one run of the third coupling is not on file
        no2 = lambda L, K: _flux(L, K, 5.0, 0.4444).replace(" K*Fin(2k) 0.5", "")
        put("F_L32_K%.5f_s0_t%d.txt" % (K2, F_THERM[0]), no2(32, K2))                                      # a run of 32^4 without a second wave in its line
        put("X_L16_K%.5f_s0_t%d.txt" % (K2, F_THERM[2]), no2(16, K2))                                      # a run of 16^4 without one
        off = ["X_L16_K%.5f_s0_t10000.txt" % K3, "X_L24_K%.5f_s0_t10000.txt" % K3, "X_L16_K%.5f_s0_t15000.txt" % K3, "X_L16_K%.5f_s0_t20000.txt" % K3,
               "X_L16_K%.5f_s1_t10000.txt" % K3, "X_L16_K%.5f_s1_t5000.txt" % K3, "X_L16_K0.05550_s0_t10000.txt", "X_L16_K%.5f_s1_t15000.txt" % K3,
               "F_L32_K%.5f_s0_t10000.txt" % K3, "F_L32_K%.5f_s0_t15000.txt" % K3]
        put(off[0], _flux(24, K3, 1.7, 0.7))                         # another box than the name
        put(off[1], _flux(24, K3, 1.7, 0.7))                         # a size that is not the extra's
        put(off[2], _flux(16, K3, 1.7, 0.7, B=0.0132))               # the quadratic term on
        put(off[3], _flux(16, K3, 1.7, 0.7, R=5))                    # a pair put in
        put(off[4], _flux(16, K4, 1.7, 0.7))                         # another coupling than the name
        put(off[5], _flux(16, K3, 1.7, 0.7))                         # a thermalization in the name that is outside the plan
        put(off[6], _flux(16, 0.0555, 1.7, 0.7))                     # a coupling outside the scan
        put(off[7], _flux(16, K3, 1.7, 0.7, T=12))                   # another T
        put(off[8], _flux(32, K4, 1.7, 0.7, light2=0.6))             # a file of part F on 32^4 with another coupling than its name
        put(off[9], _flux(32, K3, 1.7, 0.7, T=16, light2=0.6))       # ... and one with another T
        put("F_L16_K%.5f_s0_t10000.txt" % K3, _flux(16, K3, 1.7, 0.7))                                     # a file of part F on 16^4 is no run of the extra
        e = read_extra(td)
        st = lambda i, s: e["rows"][i]["starts"][s]
        keys = ("box16_Vm2", "box16_first_wave", "box16_first_wave_of_three", "box16_second_wave", "box32_Vm2", "box32_second_wave", "box32_second_wave_of_three", "start")
        chk("C-8 table: six couplings with their alpha, two starts each, and no entry beyond those of the table (no word)",
            (sorted(e), [sorted(r) for r in e["rows"]] == [["K", "alpha", "starts"]] * 6, all(tuple(sorted(x)) == keys for r in e["rows"] for x in r["starts"]),
             [round(r["alpha"] / r["K"], 9) for r in e["rows"]] == [round(math.pi, 9)] * 6, [r["K"] for r in e["rows"]] == list(K_SCAN)),
            (["rows", "set_aside", "thermalizations", "wave", "without_a_second_wave"], True, True, True, True))
        chk("C-8 table: the first wave of 16^4 beside the second wave of 32^4, run by run (second coupling, random start)",
            (st(1, 1)["box16_first_wave"], st(1, 1)["box32_second_wave"]), ([val(16, 1, 1, j) for j in range(3)], [val(32, 1, 1, j) for j in range(3)]))
        chk("C-8 table: V*m2 of the same runs, at each start", (st(1, 0)["box16_Vm2"], st(1, 0)["box32_Vm2"], st(1, 1)["box16_Vm2"], st(1, 1)["box32_Vm2"]),
            ([1610.0, 1611.0, 1612.0], [3210.0, 3211.0, 3212.0], [1613.0, 1614.0, 1615.0], [3213.0, 3214.0, 3215.0]))
        chk("C-8 table: the second wave of 16^4 is printed at each start, and no value of 24^4 enters",
            (st(0, 0)["box16_second_wave"], st(0, 1)["box16_second_wave"], 0.777 in [v for r in e["rows"] for x in r["starts"] for k in x if isinstance(x[k], list) for v in x[k]]), ([0.9, 0.901, 0.902], [0.91, 0.911, 0.912], False))
        m16, m32 = st(0, 1)["box16_first_wave_of_three"], st(0, 1)["box32_second_wave_of_three"]
        chk("C-8 table: the mean of three runs and the error from their spread, on each box from its own wave",
            (round(m16["mean"], 5), round(m16["err"], 6), round(m32["mean"], 5), round(m32["err"], 6)), (round(val(16, 0, 1, 1), 5), round(1e-4 / math.sqrt(3), 6), round(val(32, 0, 1, 1), 5), round(1e-4 / math.sqrt(3), 6)))
        chk("C-8 table: a start with a run missing prints the runs it has and no mean", (st(2, 1)["box16_first_wave"][1], st(2, 1)["box16_first_wave"][0], st(2, 1)["box16_first_wave_of_three"]), (None, val(16, 2, 1, 0), None))
        chk("C-8 table: a run of 32^4 without a second wave is listed, not paired, and its start has no mean", ("F_L32_K%.5f_s0_t%d.txt" % (K2, F_THERM[0]) in e["without_a_second_wave"], st(2, 0)["box32_second_wave"][0], st(2, 0)["box32_second_wave_of_three"]), (True, None, None))
        chk("C-8 table: a run of 16^4 without a second wave is listed, and its first wave is used", (e["without_a_second_wave"], st(2, 0)["box16_first_wave"][2], st(2, 0)["box16_second_wave"][2], st(2, 0)["box16_first_wave_of_three"] is not None),
            (["F_L32_K%.5f_s0_t%d.txt" % (K2, F_THERM[0]), "X_L16_K%.5f_s0_t%d.txt" % (K2, F_THERM[2])], 0.4444, None, True))
        chk("C-8 table: a coupling without a run prints none", (st(5, 0)["box16_first_wave"], st(5, 0)["box32_second_wave"]), ([None] * 3, [None] * 3))
        chk("C-8 files: eight files of the extra and two of part F on 32^4 that do not fit their names are set aside and listed, and none is read",
            (e["set_aside"] == sorted(off), st(3, 0)["box16_first_wave"], st(3, 1)["box16_first_wave"], st(3, 0)["box32_second_wave"]), (True, [None] * 3, [None] * 3, [None] * 3))
        rf = read_flux(td)
        chk("C-8 files: the reader of part F takes no file of the extra, and sets aside its own files alone", (rf["set_aside"], sorted(k for k in rf if k != "set_aside")), (["F_L16_K%.5f_s0_t10000.txt" % K3, off[8], off[9]], ["24", "32"]))
        chk("C-8 files: with the files of the extra beside them, the reader of part F reads the first two couplings of 32^4 as before", [(r["word"], r["Vm2"][0]) for r in rf["32"]["rows"][:2]], [("STARTS TOGETHER", [3200.0, 3201.0, 3202.0]), ("STARTS TOGETHER", [3210.0, 3211.0, 3212.0])])
    # C-9: amendment 1, the gate of part X on made records of the manifest
    call = lambda i, which="FD", scale="full", listing=False, d_runs=3, sizes="24,32": dict(part="call", id=i, which=which, scale=scale, listing=listing, d_runs=d_runs, sizes=sizes)
    end = lambda i, rc=0: dict(part="end", id=i, rc=rc)
    job = dict(part="FD", name="F_L32_K0.05000_s0_t20000", rc=0, seconds=1.0)
    ran = lambda i, rc=0, **kw: [call(i, **kw), dict(part="queue", sizes=[24, 32], d_runs=3), job, end(i, rc)]   # a call that ran a job and ended
    xg = lambda *recs: extra_gate([x for r in recs for x in (r if isinstance(r, list) else [r])])["word"]
    why = lambda *recs: extra_gate([x for r in recs for x in (r if isinstance(r, list) else [r])])["why"]
    chk("C-9 no record, and a call of another part alone", (xg(), xg(ran("a", which="P"))), ("CLOSED", "CLOSED"))
    chk("C-9 a call of parts F and D that ran at full scale without a cut and ended with every job ended", xg(ran("a")), "OPEN")
    chk("C-9 ... ended with a job on its own error", xg(ran("a", 5)), "OPEN")
    chk("C-9 ... returned at the cap, on a power warning, and with another code", (xg(ran("a", 3)), xg(ran("a", 4)), xg(ran("a", 1))), ("CLOSED", "CLOSED", "CLOSED"))
    chk("C-9 ... with no end record (still running, or stopped from outside), with its reason", (xg(call("a"), job), why(call("a"), job)), ("CLOSED", "that call has no end record"))
    chk("C-9 ... that ran no job (its gates closed), with its reason", (xg(call("a"), end("a")), why(call("a"), end("a"))), ("CLOSED", "that call ran no job"))
    chk("C-9 a listing alone, and a trial at a reduced scale alone", (xg(ran("a", listing=True)), xg(ran("a", scale="tiny"))), ("CLOSED", "CLOSED"))
    chk("C-9 a call with the first cut, one with both, and one with the second alone", (xg(ran("a", d_runs=2)), xg(ran("a", d_runs=2, sizes="32")), xg(ran("a", sizes="32"))), ("CLOSED", "CLOSED", "CLOSED"))
    chk("C-9 a run without a cut, then a listing with a cut option and a reduced trial with a cut option: they do not count", xg(ran("a"), ran("b", listing=True, d_runs=2), ran("c", scale="tiny", d_runs=2)), "OPEN")
    chk("C-9 a run with a cut, then a listing and a reduced trial without one: they do not count", xg(ran("a", d_runs=2), ran("b", listing=True), ran("c", scale="tiny")), "CLOSED")
    chk("C-9 a call that ran no job, then a reduced trial that ran one: its job is not counted", xg(call("a"), end("a"), ran("b", scale="tiny")), "CLOSED")
    chk("C-9 two runs: the last one decides", (xg(ran("a"), ran("b", d_runs=2)), xg(ran("a", d_runs=2), ran("b"))), ("CLOSED", "OPEN"))
    chk("C-9 a run that ended, then a second call of parts F and D with no end yet", xg(ran("a"), call("b"), job), "CLOSED")
    chk("C-9 the end record of another call between is not taken for that of parts F and D", (xg(call("a"), job, call("x", which="X"), end("x")), xg(call("a"), job, call("x", which="X"), end("x"), end("a"))), ("CLOSED", "OPEN"))
    chk("C-9 an end record without an id is not taken", xg(call("a"), job, dict(part="end", rc=0)), "CLOSED")
    chk("C-9 records written before this amendment (no part, scale or end in them), and a line that is no record", (xg(dict(part="call", argv=["--part", "FD"]), dict(part="queue", sizes=[24, 32], d_runs=3), job), xg("x", 3, ran("a"))), ("CLOSED", "OPEN"))
    if kit:
        runs407 = os.path.join(kit, "runs407")

        def kept(f, L, mu, K=D_K):
            out = []
            for line in open(os.path.join(runs407, f)):
                r = parse_dual(line)
                if r and r["L"] == L and abs(r["mu"] - mu) < 1e-9 and abs(r["K"] - K) < 1e-9 and len(r["a"]) == 4:
                    out.append(r)
            return out
        # C-1: on the kit's kept runs (of charge4d.c, the program with the axis; the same printed ratios) the kit's own
        # check comes back with this reader's response and loop: response over a loop at the kit's stated mass within 0.05
        for f, L, mu, m_kit in (("near16.txt", 16, 1.91, 0.18), ("near1.txt", 12, 1.91, 0.18), ("near1.txt", 12, 1.93, 0.37)):
            rs = kept(f, L, mu)
            r = core_row(rs)
            q = np.array(r["response"]) / loop(L, m_kit)
            chk("C-1 kept runs of charge4d.c %s, %d^4, core %.2f (%d runs): response over a loop of mass %.2f, worst of waves 1 and 4"
                % (f, L, mu, len(rs), m_kit), round(float(max(abs(q[0] - 1), abs(q[3] - 1))), 3), (0.0, 0.05))
            print("PRINT C-1 %s, %d^4, core %.2f: word %s, flags %s, mass %.3f(%.3f), worst deviation %.3f; with the strength free: strength %.2f, mass %.2f"
                  % (f, L, mu, r["word"], r["flags"], r["mass"], r["mass_err"], r["worst_deviation"], r["free_strength"]["strength"], r["free_strength"]["mass"]))
        # C-2: the kit's kept runs under its border are read as filled, those over it are not
        r = core_row(kept("border.txt", 12, 1.88))
        chk("C-2 kept runs of charge4d.c at the core 1.88 (%d runs, ratios %s)" % (r["runs"], np.round(r["ratio_1_over_4"], 1).tolist()), r["word"], "FILLED")
        for mu in (1.89, 1.90):
            r = core_row(kept("border.txt", 12, mu))
            if mu == 1.90:
                chk("C-2 kept runs of charge4d.c at the core 1.90 (%d runs): not filled" % r["runs"], r["word"] != "FILLED", True)
            print("PRINT C-2 kept runs of charge4d.c at the core %.2f, 12^4 (%d runs): word %s, flags %s, ratios %s, mass %.3f(%.3f), worst deviation %.3f"
                  % (mu, r["runs"], r["word"], r["flags"], np.round(r["ratio_1_over_4"], 2).tolist(), r["mass"], r["mass_err"], r["worst_deviation"]))
        k8 = kept_dual(runs407)
        r = core_row(k8)
        print("PRINT C-2 the kit's %d kept runs of dual4d.c, 8^4, core 1.93: word %s, flags %s, mass %.3f(%.3f), worst deviation %.3f; free: strength %.2f, mass %.2f"
              % (len(k8), r["word"], r["flags"], r["mass"], r["mass_err"], r["worst_deviation"], r["free_strength"]["strength"], r["free_strength"]["mass"]))
        chk("C-6 build gate: the kit's kept runs of dual4d.c at 8^4 and the core 1.93 are found", len(k8), 20)
        chk("C-6 build gate: one half of the kept runs against the other", build_gate(k8[::2], k8[1::2])["word"], "OPEN")
        # C-7: a print without a word: what the error of a mass from three runs is worth, on the kit's 32 kept 16^4 runs
        rs = kept("near16.txt", 16, 1.91)
        full = core_row(rs)["mass"]
        tr = np.random.default_rng(7)
        hit1 = hit2 = 0
        N = 200
        for _ in range(N):
            r = core_row([rs[i] for i in tr.choice(len(rs), 3, replace=False)])
            hit1 += abs(r["mass"] - full) <= r["mass_err"]
            hit2 += abs(r["mass"] - full) <= 2 * r["mass_err"]
        print("PRINT C-7 %d random triples of the kit's 32 kept 16^4 runs at the core 1.91 (mass of all 32: %.3f): within one error of it %d percent, within two %d percent"
              % (N, full, round(100 * hit1 / N), round(100 * hit2 / N)))
        # C-5: a print without a word: the wave reading on the kit's kept scans beside the paper's 0.232(2) at alpha = 0.159
        d = json.load(open(os.path.join(kit, "flux405.json")))
        for key in ("scan8", "scan12"):
            for x in d[key]:
                if x.get("B", 0) == 0 and 0.049 <= x["K"] <= 0.0525:
                    print("PRINT C-5 %s L %d K %.4f alpha %.4f start %r: light %.4f, force from the waves %.4f, V*m2 %.2f, squared mean axis %.5f"
                          % (key, x["L"], x["K"], math.pi * x["K"], x.get("start", ""), x["light"], math.pi * x["K"] / x["light"], x["Vm2"], x["m2"]))
    print("controls:", "ALL PASS" if not bad else "%d FAIL" % bad)
    return bad


def main(argv):
    if len(argv) >= 2 and argv[1] == "selftest":
        return 1 if selftest(argv[2] if len(argv) > 2 else None) else 0
    if len(argv) == 3 and argv[1] == "rerun":
        print(json.dumps(read_rerun(argv[2]), indent=1, sort_keys=True))
        return 0
    if len(argv) == 3 and argv[1] == "gate":
        g = gate(json.load(open(argv[2])) if os.path.exists(argv[2]) else [])
        print(json.dumps(g, indent=1, sort_keys=True))
        return 0 if g["word"] == "OPEN" else 1
    if len(argv) == 4 and argv[1] == "build":
        g = read_build(argv[2], argv[3])
        print(json.dumps(g, indent=1, sort_keys=True))
        return 0 if g["word"] == "OPEN" else 1
    if len(argv) == 3 and argv[1] in ("pilot", "flux", "dual", "extra"):
        print(json.dumps({"pilot": read_pilot, "flux": read_flux, "dual": read_dual, "extra": read_extra}[argv[1]](argv[2]), indent=1, sort_keys=True))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
