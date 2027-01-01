"""M5.85, the maintainers' checks of the record of the registered run (review of pull request #878).

Written by an AI agent working for the maintainers. It reads files as text and JSON and imports or
runs no program of the task. No program of the task was run for this review.

Taken from the contribution, and nothing else:
  1. the 22 records, seed.json, lines.json, run_info.json and the receipt, read as JSON text; the
     findings page and section 3 of the plan, read as text
  2. the table of the jobs, and the order and the ranges of the random draws of record85.draw()
     (the seed sequence [850, integer], the calls)
  3. the radial energy density of the action with its card (kappa = 0.35), and the weight of a
     shell (the expressions in record85.ball_density)
  4. the form (r/L)^10 of the box term on a shell mean (record85.limit)
  5. the closed form of a ring, 2 pi T a + 4 pi^2 c4/a, with the tension T as stored
  6. the bars and the order of the 54 lines (section 4 of the plan, as coded in read_E and read_Q)
  7. the two ball energies printed in run.txt, used once, to try our radial solve against them

Own routes: Maxwell's potential of point charges in a grounded cube by a sum over neutral cells of
eight images (green() of the task uses a sine series with a closed form in the third direction;
its term of a charge's own images is a sum over images as well, with half weights on the last
cells); the radial equation by a boundary value solve; the energy of the Coulomb field outside a
cube by a quadrature; every ratio, fit and count below. Each route is tried first on a quantity
whose value is known before it is used; for the radial solve that quantity is the run's own ball
energies taken to zero spacing, a comparison with the record and not a value known apart from it.

Computed here from the stored energies, densities, places and letters: 40 of the 42 lines that
carry a value, and 5 of the 12 that carry a word (the interaction at the start, the rising cost of
the rings, the paths of the three exits). For the three lines "in the box of 28 a" the value is a
stored density and the wanted value is ours. Read as stored, and not computed again: the field at
20,000 sites (two lines with a value, one with a word), the densities at the start, the degrees of
the boxes, the readings of the ring surfaces, and the melted regions of the three exits.

  python3 m5_85_maintainer_record_checks.py

The recorded output is data/m5_85_maintainer_record_checks.txt.
"""

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import dblquad, solve_bvp

RESEARCH = Path(__file__).resolve().parent.parent
OUTPUTS = RESEARCH / "data" / "m5_85_outputs"
OUT = OUTPUTS / "out"
K = 16 * np.pi  # energy of two unit charges at the distance 1, in c4/a
KAP = 0.35
RADII = [10, 12, 14]
PAIRS = [
    "pair1_opposite_h5",
    "pair1_equal_h5",
    "pair2_opposite_h5",
    "pair2_opposite_h4",
    "pair2_opposite_wide",
    "pair2_equal_h5",
    "pair2_equal_h4",
    "pair2_equal_wide",
    "pair3_opposite_h5",
    "pair3_equal_h5",
]
results = []
mine = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print("%s  %s%s" % ("PASS" if ok else "FAIL", name, (": " + detail) if detail else ""))


def line(group, label, value, wanted, bar, ok, how):
    mine.append(dict(g=group, label=label, value=value, wanted=wanted, bar=bar, ok=bool(ok)))
    mine[-1]["how"] = how


def load(path):
    with open(path) as f:
        return json.load(f)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------- what the integer draws
def draw(seed):
    r = np.random.default_rng([850, seed])

    def way():
        while True:
            v = r.normal(size=3)
            v /= np.linalg.norm(v)
            if max(np.abs(v).max(), np.abs(v).sum() / np.sqrt(3)) < np.cos(np.radians(10)):
                return [round(float(x), 4) for x in v]

    def wrong():
        s = r.uniform(2.0, 2.4)
        return round(float(s if r.random() < 0.5 else 1 / s), 3)

    def u(a, b):
        return round(float(r.uniform(a, b)), 1)

    tail = [way(), wrong()]
    pairs = []
    for near, far, L in ((17.5, 19, 21), (19.5, 21.5, 22), (22, 24, 24)):
        x = u(near, far)
        for q in (-1, 1):
            pairs.append([x, q, wrong(), way(), L])
    radii = [u(2.8, 3.6), u(4.6, 5.6), u(6.4, 7.4), u(8.3, 9.2)]
    exits = []
    for h, L in ((0.5, 9), (0.5, 10), (0.4, 8)):
        exits.append([h, L, [u(1.8, 2.8), u(1.0, 1.6), u(0.3, 0.9)]])
    return tail, pairs, radii, exits


def given(seed):
    tail, pairs, radii, exits = draw(seed)
    ax, s = tail
    G = {}
    for h, L in ((0.5, 16), (0.5, 20), (0.5, 24), (0.5, 28), (0.4, 20)):
        G["one_h%d_L%d.json" % (10 * h, L)] = dict(h=h, L=L, s=s, ax=ax, T=64.0, radii=RADII)
    G["one_right.json"] = dict(h=0.5, L=20, s=1.0, ax=ax, T=64.0, radii=RADII)
    name = {1: "equal", -1: "opposite"}
    for i, (d, q, s2, ax2, L) in enumerate(pairs):
        a = dict(L=L, d=d, q=q, s=s2, ax=ax2, T=64.0)
        G["pair%d_%s_h5.json" % (i // 2 + 1, name[q])] = dict(a, h=0.5)
        if i // 2 == 1:
            G["pair2_%s_h4.json" % name[q]] = dict(a, h=0.4)
            G["pair2_%s_wide.json" % name[q]] = dict(a, h=0.5, L=L + 4)
    for h, L in ((0.4, 16), (0.4, 20), (0.5, 20)):
        G["ladder_h%d_L%d.json" % (10 * h, L)] = dict(h=h, L=L, radii=radii)
    for i, (h, L, off) in enumerate(exits):
        G["exit%d.json" % (i + 1)] = dict(h=h, L=L, off=off)
    return G


# ---------- Maxwell in a grounded cube |x_i| < L: neutral cells of eight images, period 4L
def cells(L, y, M):
    m = np.arange(-M, M + 1)
    c = np.stack(np.meshgrid(m, m, m, indexing="ij"), -1).reshape(-1, 3)
    y = np.asarray(y, float)
    P, W = [], []
    for e in np.ndindex(2, 2, 2):
        e = np.array(e)
        P.append(4 * L * c + np.where(e == 0, y, 2 * L - y))
        W.append(np.full(len(c), (-1.0) ** e.sum()))
    return np.concatenate(P), np.concatenate(W)


def green(L, x, y, M=12):
    """potential at x of a unit charge at y, 1/r close to it"""
    P, W = cells(L, y, M)
    return float((W / np.linalg.norm(P - np.asarray(x, float), axis=1)).sum())


def selfterm(L, y, M=12):
    """1/r less the potential at the charge itself: minus the potential of its images there"""
    P, W = cells(L, y, M)
    r = np.linalg.norm(P - np.asarray(y, float), axis=1)
    i = r > 1e-9
    return -float((W[i] / r[i]).sum())


def sphere_mean(L, y, c, rad):
    """mean of the potential over a sphere round c"""
    P, W = cells(L, y, 9)
    mu, wt = np.polynomial.legendre.leggauss(24)
    ph = 2 * np.pi * (np.arange(48) + 0.5) / 48
    mean = 0.0
    for m, w in zip(mu, wt):
        for f in ph:
            t = np.array([np.sqrt(1 - m * m) * np.cos(f), np.sqrt(1 - m * m) * np.sin(f), m])
            mean += w / 2 / 48 * (W / np.linalg.norm(P - (c + rad * t), axis=1)).sum()
    return float(mean)


# ---------- the radial equation of the action, from its energy density
def radial():
    """e = 2(1-C^2)^2/r^4 + 4C'^2/r^2 + k(2/3 s'^2 + 4 s^2 C^2/r^2) + s^4/9 - 4s^3/27 + 1/27"""

    def f(r, u):
        C, Cp, s, sp = u
        return np.array(
            [
                Cp,
                -C * (1 - C * C) / r**2 + KAP * s * s * C,
                sp,
                -2 * sp / r + 6 * s * C * C / r**2 + (s**3 - s**2) / (3 * KAP),
            ]
        )

    def bc(a, b):
        return np.array([a[0] - 1, a[2], b[0], b[2] - 1])

    r0, R = 1e-3, 45.0
    x = np.concatenate([np.linspace(r0, 3, 600), np.linspace(3, R, 1200)[1:]])
    u = np.array([1 / np.cosh(x), -np.tanh(x) / np.cosh(x), np.tanh(x), 1 / np.cosh(x) ** 2])
    sol = solve_bvp(f, bc, x, u, tol=1e-8, max_nodes=200000)
    if sol.status != 0:
        sys.exit("the radial equation did not converge: " + sol.message)

    def dens(r):
        C, Cp, s, sp = sol.sol(r)
        e = 2 * (1 - C * C) ** 2 / r**4 + 4 * Cp**2 / r**2
        e += KAP * (2 / 3 * sp**2 + 4 * s * s * C * C / r**2)
        return e + s**4 / 9 - 4 * s**3 / 27 + 1 / 27

    r = np.linspace(r0, R, 400001)
    E = 4 * np.pi * np.trapezoid(dens(r) * r * r, r) + 8 * np.pi / R  # Coulomb's beyond R
    want = []
    for q in RADII:
        t = np.linspace(q - 1, q + 1, 4001)
        w = (1 - np.abs(t - q)) * t * t
        want.append(float((w * dens(t) * t**4 / 2).sum() / w.sum()))
    return float(E), want


def runs(path):
    """a path of letters as runs: 1x159 Cx10 0x1"""
    return " ".join(
        "%s×%d" % (m.group(0)[0], len(m.group(0))) for m in re.finditer(r"(.)\1*", path)
    )


def main():
    # ---------------------------------------------------------------- 1. the record against itself
    print("1. THE RECORD AGAINST ITSELF AND AGAINST THE PLAN\n")
    rec = load(RESEARCH / "data" / "m5_85_receipt.json")
    bad = [k for k, v in rec["outputs"].items() if sha(OUTPUTS / k) != v]
    there = {str(p.relative_to(OUTPUTS)) for p in OUTPUTS.rglob("*") if p.is_file()}
    check(
        "receipt: every digest holds, and no file of the outputs folder is unlisted",
        not bad and there == set(rec["outputs"]),
        "%d of %d digests, %d files"
        % (len(rec["outputs"]) - len(bad), len(rec["outputs"]), len(there)),
    )
    altered = hashlib.sha256((OUT / "seed.json").read_bytes() + b" ").hexdigest()
    check("   the same test on an altered copy fails", altered != rec["outputs"]["out/seed.json"])
    plan = (RESEARCH / "tasks" / "m5_85_task_details.md").read_text()
    pins = dict(re.findall(r"\| `(\w+\.py)`, \d+ lines \|[^|]*\| `([0-9a-f]{64})` \|", plan))
    here = {n: sha(RESEARCH / "scripts" / "m5_85" / n) for n in pins}
    check(
        "the five programs: the files equal the digests of section 3 of the plan and of the receipt",
        len(pins) == 5 and here == pins == rec["programs"],
    )
    merge = "770effb1be157e5e1127aa30358314ffa59cb2e7"
    seed = load(OUT / "seed.json")["seed"]
    check(
        "the integer: the first eight hexadecimal digits of the merge commit of the plan",
        seed == int(merge[:8], 16) == rec["integer"] and rec["merge"] == merge,
        str(seed),
    )
    info = load(OUTPUTS / "run_info.json")
    check(
        "order: the run starts after the merge of the plan (2027-01-01T01:14:09Z), by the stored clock",
        "2027-01-01T01:14:09" < info["start"] < info["end_run"],
        "%s to %s" % (info["start"][:19], info["end_run"][:19]),
    )
    G = given(seed)
    files = sorted(p.name for p in OUT.iterdir() if p.name != "seed.json")
    diff = [
        n for n in G if n not in files or load(OUT / n)["given"] != json.loads(json.dumps(G[n]))
    ]
    check(
        "settings: the 22 records are the jobs that our own draw of the integer gives",
        set(files) == set(G) and not diff,
        "%d records" % len(files),
    )
    R = {n: load(OUT / n)["result"] for n in files}

    def finite(x):
        if isinstance(x, dict):
            return all(map(finite, x.values()))
        if isinstance(x, list):
            return all(map(finite, x))
        return isinstance(x, (str, bool)) or bool(np.isfinite(x))

    check("every number of every record is finite", all(finite(r) for r in R.values()))

    # ---------------------------------------------------------------- 2. the routes, armed
    print("\n2. OUR ROUTES, EACH ON A QUANTITY KNOWN BEFOREHAND\n")
    L, x, y = 20.0, np.array([3.0, -2.0, 5.0]), np.array([-4.0, 6.0, 1.0])
    g = [green(L, x, y, M) for M in (6, 9, 12)]
    check(
        "the sum over images settles: 6, 9 and 12 cells each way",
        abs(g[2] - g[1]) < 1e-8 and abs(g[1] - g[0]) < 1e-7,
        "%.9f %.9f %.9f" % tuple(g),
    )
    a, b = green(L, x, y) - green(L, y, x), green(L, np.array([20.0, 1.0, 2.0]), y)
    check("   the places exchanged; the potential on a face", abs(a) < 1e-12 and abs(b) < 1e-12)
    c = np.array([1.0, 2.0, -3.0])
    a, b = sphere_mean(L, y, c, 2.0), green(L, c, y, 9)
    check(
        "   its mean over a sphere with no charge inside is its value at the middle",
        abs(a - b) < 1e-7,
    )
    a, b = sphere_mean(L, y, y, 2.0), 0.5 - selfterm(L, y, 9)
    check(
        "   round the charge: the mean is 1/2 less the term of its own images", abs(a - b) < 1e-7
    )
    quad = dblquad(lambda p, q: 2 / (1 + p * p + q * q) ** 2, -1, 1, -1, 1)[0]
    outside = 6 * quad
    check(
        "the Coulomb field of a unit charge outside a cube of half side L: 20.890 c4/L",
        abs(outside - 20.890) < 1e-3,
        "%.4f" % outside,
    )
    E0, want = radial()
    balls = 31.9860 + (31.9860 - 31.9528) * 0.16 / 0.09  # run.txt, 0.4 a and 0.5 a, as h^2
    check(
        "the radial equation: its energy is that of the run's balls taken to zero spacing",
        abs(E0 - balls) < 0.005,
        "%.4f against %.4f" % (E0, balls),
    )

    # ---------------------------------------------------------------- 3. the 54 lines
    print("\n3. THE 54 LINES, BY OUR OWN READER\n")
    one = {n: R[n] for n in R if n.startswith("one_h5")}
    Ls = [r["L"] for r in one.values()]
    every = [R[n] for n in R if n.startswith("one_h")]
    s = min(min(abs(v - 1) for v in r["density_start"]) for r in every)
    line("E", "tail wrong at the start", s, None, "> 0.25", s > 0.25, "read")
    for i, q in enumerate(RADII):
        yv = np.array([r["density"][i] for r in one.values()])
        A = np.stack([np.ones(4), (q / np.array(Ls, float)) ** 10], 1)
        lim = float(np.linalg.lstsq(A, yv, rcond=None)[0][0])
        ok = abs(lim - want[i]) <= 0.01
        line("E", "shell %d a, box to infinity" % q, lim, want[i], 0.01, ok, "our fit and solve")
        ok = abs(yv[-1] - want[i]) <= 0.01
        line("E", "shell %d a, box of 28 a" % q, float(yv[-1]), want[i], 0.01, ok, "our solve")
    z = np.array(R["one_h5_L20.json"]["density"]) / np.array(R["one_h4_L20.json"]["density"])
    f = float(max(z, key=lambda t: abs(t - 1)))
    line("E", "tail, 0.5 a over 0.4 a", f, 1, 0.01, abs(f - 1) <= 0.01, "ratio of stored")

    def rest_of(r):
        return r["E"] + K / 2 * selfterm(r["L"], r["centre"])

    m = [rest_of(r) for r in one.values()]
    sp = (max(m) - min(m)) / np.mean(m)
    line("E", "rest energy in four boxes, spread", sp, 0, 0.0015, sp <= 0.0015, "our images")
    e = R["one_h5_L20.json"]["E"] / R["one_right.json"]["E"]
    line("E", "energy over a charge started right", e, 1, 0.001, abs(e - 1) <= 0.001, "ratio")
    rest = {0.5: rest_of(R["one_right.json"]), 0.4: rest_of(R["one_h4_L20.json"])}
    pairs = {n: R[n + ".json"] for n in PAIRS}

    def strength(r, i=-1, scale=1.0):
        st = r["steps"][i]
        a, c = np.array(st[1:4]), np.array(st[4:7])
        alone = sum(rest[r["h"]] - K / 2 * selfterm(r["L"], p) for p in (a, c))
        d = float(np.linalg.norm(a - c))
        gm = green(r["L"], a, c)
        inter = scale * st[7] + st[8] + st[9] - alone
        return dict(
            d=d, ratio=inter / (r["q"] * K * gm), gd=gm * d, inter=inter, move=sum(st[10:12])
        )

    st0 = min(abs(strength(r, 0)["ratio"] - 1) for r in pairs.values())
    line("E", "interaction wrong at the start", st0, None, "> 3", st0 > 3, "our images")
    fs = min(r["field_start"][1] for r in every + list(pairs.values()))
    line("E", "field off the cores wrong at the start", fs, None, "> 0.4", fs > 0.4, "read")
    g = {n: strength(r) for n, r in pairs.items()}
    for n in PAIRS:
        v = g[n]["ratio"]
        line("E", "%s at %.1f a" % (n, g[n]["d"]), v, 1, 0.012, abs(v - 1) <= 0.012, "our images")
    for q in ("opposite", "equal"):
        v = g["pair2_%s_h5" % q]["ratio"] - g["pair2_%s_wide" % q]["ratio"]
        line("E", "%s: box less the wider box" % q, v, 0, 0.01, abs(v) <= 0.01, "ours")
        v = g["pair2_%s_h5" % q]["ratio"] - g["pair2_%s_h4" % q]["ratio"]
        line("E", "%s: 0.5 a less 0.4 a" % q, v, 0, 0.01, abs(v) <= 0.01, "ours")
    h5 = [g[n] for n in PAIRS if n.endswith("h5")]
    lx = np.log([t["d"] for t in h5])
    p = float(np.polyfit(lx, np.log([t["ratio"] / t["d"] for t in h5]), 1)[0])
    line("E", "power of the distance", p, -1, 0.1, abs(p + 1) <= 0.1, "our fit")
    fe = [r["field_end"] for r in every + list(pairs.values())]
    v = float(max((t[0] for t in fe), key=lambda t: abs(t - 1)))
    line("E", "size of the field over Maxwell's", v, 1, 0.015, abs(v - 1) <= 0.015, "read")
    v = max(t[1] for t in fe)
    line("E", "left over, largest", v, 0, 0.07, v <= 0.07, "read")
    v = max(sum(r["steps"][-1][10:12]) / r["steps"][-1][7] for r in pairs.values())
    line("E", "energy of motion over that of the field", v, 0, 0.002, v <= 0.002, "ratio")
    ok = all(r["degree"] == {1: "2", -1: "0"}[r["q"]] for r in pairs.values())
    line("E", "degree of the box", ok, None, "2 or 0", ok, "read")

    def row(n):
        return {t["a"]: t for t in R[n]["rows"]}

    a, b, c = (row("ladder_h%s.json" % t) for t in ("4_L16", "4_L20", "5_L20"))
    T = R["ladder_h4_L20.json"]["T"]
    for q in a:
        v = a[q]["E"] / b[q]["E"]
        line("Q", "ring %.1f a, box 16 over 20" % q, v, 1, 0.0015, abs(v - 1) <= 0.0015, "ratio")
        v = c[q]["E"] / b[q]["E"]
        line("Q", "ring %.1f a, 0.5 a over 0.4 a" % q, v, 1, 0.01, abs(v - 1) <= 0.01, "ratio")
        v = b[q]["E"] / (2 * np.pi * T * q + 4 * np.pi**2 / q)
        line(
            "Q", "ring %.1f a, over the closed form" % q, v, 1, 0.015, abs(v - 1) <= 0.015, "ours"
        )
    rr = sorted(b)
    sl = np.diff([b[t]["E"] for t in rr]) / np.diff(rr) / (2 * np.pi * T)
    ok = bool((np.diff(sl) > 0).all() and sl[0] > 0.5 and sl[-1] < 1)
    line("Q", "cost per unit of radius rises", ok, None, "yes", ok, "differences")
    rows = [t for n in R if n.startswith("ladder") for t in R[n]["rows"]]
    ok = all(set(t["inside"]) <= {"0"} and set(t["outside"]) == {"1"} for t in rows)
    ok = ok and any(t["inside"] for t in rows)
    line("Q", "surfaces inside every ring 0, outside 1", ok, None, "yes", ok, "read")
    exits = {}
    for n in ("exit1", "exit2", "exit3"):
        st = R[n + ".json"]["steps"]
        ns = len(st[0][3])
        cols = ["".join(t[3][i] for t in st) for i in range(ns)]
        path = [i for i in range(ns) if cols[i][0] == "1"]
        good = [bool(re.fullmatch("1+C+0+", cols[i])) for i in path]
        exits[n] = dict(st=st, cols=cols, path=path)
        ok = all(good) and len(path) >= 5
        label = "%s: %d of %d surfaces, %d readings" % (n, sum(good), len(path), len(st))
        line("Q", label, ok, None, "all", ok, "our match")
        ok = max(t[2] for t in st) == 1 and st[-1][2] == 0 and set(st[-1][3]) == {"0"}
        line("Q", "%s: never two regions, none at the end" % n, ok, None, "yes", ok, "read")
        v = R[n + ".json"]["after"] / st[0][1]
        line("Q", "%s: energy 40 a/c later" % n, v, 0, 0.02, v <= 0.02, "ratio")

    print("%-2s %-44s %10s %8s %7s  %s" % ("", "line", "ours", "wanted", "bar", "how"))
    for t in mine:
        val = "%.4f" % t["value"] if isinstance(t["value"], float) else str(t["value"])
        wn = "" if t["wanted"] is None else "%.4f" % t["wanted"]
        print(
            "%-2s %-44s %10s %8s %7s  %s" % (t["g"], t["label"][:44], val, wn, t["bar"], t["how"])
        )
    print()
    nE = [t["ok"] for t in mine if t["g"] == "E"]
    nQ = [t["ok"] for t in mine if t["g"] == "Q"]
    check(
        "our reader: every line inside its bar",
        all(nE) and all(nQ) and len(nE) == 31 and len(nQ) == 23,
        "E %d of %d, Q %d of %d" % (sum(nE), len(nE), sum(nQ), len(nQ)),
    )
    J = load(OUTPUTS / "lines.json")
    A = J["lines"]
    worst, nnum, nword, same = 0.0, 0, 0, len(A) == len(mine)
    for t, o in zip(mine, A):
        same = same and t["g"] == o["row"] and t["ok"] == o["ok"]
        if isinstance(o["value"], float):
            nnum += 1
            worst = max(worst, abs(t["value"] - o["value"]))
            if t["wanted"] is not None:
                worst = max(worst, abs(t["wanted"] - o["wanted"]))
        else:
            nword += 1
    check(
        "against the author's lines.json: the same 54 verdicts, the values and wanted values equal",
        same and worst < 1e-4 and J["words"] == dict(E="MET", Q="MET") and not J["not_whole"],
        "%d lines with a value, largest difference %.1e; %d with a word" % (nnum, worst, nword),
    )
    bent = strength(pairs["pair2_opposite_h5"], scale=1.001)["ratio"]
    theirs = [o["value"] for o in A if o["what"].startswith("pair2, opposite, h5")][0]
    check(
        "   the same comparison on a record altered by one part in 1,000 of one energy fails",
        abs(bent - theirs) > 1e-4,
        "%.4f against %.4f" % (bent, theirs),
    )

    # ---------------------------------------------------------------- 4. the findings page
    print("\n4. THE FINDINGS PAGE AGAINST THE STORED LINES AND RECORDS\n")
    txt = (RESEARCH / "tasks" / "m5_85_findings.md").read_text()
    sec4 = txt.split("## 4. Every line")[1].split("## 5.")[0]
    trows = [r for r in sec4.splitlines() if r.startswith(("| E |", "| Q |"))]
    bad, shares = 0, []
    for r, o in zip(trows, A):
        cgroup, what, read, wanted, bar, share = [
            t.strip() for t in r.strip().strip("|").split("|")
        ]
        ok = cgroup == o["row"] and what == o["what"].strip()
        if "wanted" in o:
            sh = abs(o["value"] - o["wanted"]) / o["bar"]
            shares.append(sh)
            ok = ok and read in ("%.4f" % o["value"], "%.1e" % o["value"])
            ok = ok and wanted == "%.4f" % o["wanted"] and bar == "± %g" % o["bar"]
            ok = ok and share == "%d %%" % round(100 * sh)
        else:
            ok = (
                ok
                and read.startswith("yes")
                and o["ok"]
                and (not o["value"] or o["value"] in read)
            )
        bad += not ok
    check(
        "section 4 of the findings: 54 rows, each value, wanted value, bar and share as stored",
        len(trows) == 54 and not bad,
        "largest share %.1f %% of a bar" % (100 * max(shares)),
    )
    sec5 = txt.split("## 5. The exits")[1].split("## 6.")[0]
    ok = True
    for n, x in exits.items():
        ours = ["- " + runs(x["cols"][i]) for i in x["path"]]
        blk = sec5.split("**%s**" % n)[1].split("**exit")[0]
        ok = ok and ours == [t.strip() for t in blk.splitlines() if t.strip().startswith("- ")]
    check("section 5 of the findings: the runs of letters of the 36 surfaces as stored", ok)

    # ---------------------------------------------------------------- 5. beyond the scored lines
    print("\n5. WHAT THE RECORDS HOLD BEYOND THE SCORED LINES (no verdict; for the review)\n")
    print(
        "the radial equation, our solve: %s; energy of the wrong start over the right one, less 1: %.1e"
        % (" ".join("%.4f" % w for w in want), e - 1)
    )
    print(
        "rest energies in the four boxes: %s; energies in the boxes alone: %s"
        % (" ".join("%.5f" % v for v in m), " ".join("%.4f" % r["E"] for r in one.values()))
    )
    print(
        "\npairs at the end. cube: Maxwell's interaction in the cube over 16 pi c4/d. direct: the"
    )
    print(
        "interaction with the images' part taken off, over 16 pi c4/d. above: energy above Maxwell's,"
    )
    print(
        "in c4/a. left: what is left over of the field. move: energy of motion over the interaction."
    )
    print(
        "speed: change of the distance over the last 8 a/c, in c. moved: distance at the end less start."
    )
    print(
        "%-20s %6s %7s %6s %7s %8s %6s %6s %7s %6s"
        % ("pair", "d", "ratio", "cube", "direct", "above", "left", "move", "speed", "moved")
    )
    dd, dv = [], []
    for n in PAIRS:
        r, t = pairs[n], g[n]
        free = r["q"] * K / t["d"]
        direct = (t["inter"] - free * (t["gd"] - 1)) / free
        above = t["inter"] - free * t["gd"]
        pv = strength(r, -2)["d"]
        moved = t["d"] - strength(r, 0)["d"]
        vals = (n, t["d"], t["ratio"], t["gd"], direct, above, r["field_end"][1])
        vals += (t["move"] / abs(t["inter"]), (t["d"] - pv) / 8, moved)
        print("%-20s %6.2f %7.4f %6.3f %7.4f %+8.4f %6.3f %6.3f %+7.3f %+6.2f" % vals)
        if n.endswith("h5"):
            dd.append(t["d"])
            dv.append(abs(direct * free))
    raw = float(np.polyfit(lx, np.log([abs(t["inter"]) for t in h5]), 1)[0])
    dp = float(np.polyfit(np.log(dd), np.log(dv), 1)[0])
    print(
        "power of the distance, six pairs at 0.5 a: of the interaction itself %.2f; of the direct part %.3f"
        % (raw, dp)
    )
    for q in ("opposite", "equal"):
        t = [g[n] for n in PAIRS if n.endswith("h5") and q in n]
        ps = float(
            np.polyfit(np.log([v["d"] for v in t]), np.log([v["ratio"] / v["d"] for v in t]), 1)[0]
        )
        print("   the scored power, fitted on the three %s pairs alone: %.3f" % (q, ps))
    print("\nratio to Maxwell's at 0, 8, ..., 64 a/c")
    for n in PAIRS:
        print(
            "%-20s %s" % (n, " ".join("%8.4f" % strength(pairs[n], i)["ratio"] for i in range(9)))
        )
    print(
        "\nfield at the start (size, left over), ten pairs: %s"
        % " ".join("(%.3f, %.3f)" % tuple(pairs[n]["field_start"]) for n in PAIRS)
    )
    print(
        "\nrings at 0.4 a, box of 16 a over 20 a: with the closed form (scored); the energy in the box"
    )
    print("alone (closed form %.4f/L taken off); the cost above the ball (field 'over')" % outside)
    for q in a:
        alone = (a[q]["E"] - outside / 16) / (b[q]["E"] - outside / 20)
        print(
            "   ring %.1f a: %.5f  %.5f  %.5f"
            % (q, a[q]["E"] / b[q]["E"], alone, a[q]["over"] / b[q]["over"])
        )
    print(
        "\nexits. A reading of C on a surface of a path either has a surface farther out that still"
    )
    print("reads 1 at that time, or has none.")
    for n, x in exits.items():
        st, yes, no = x["st"], 0, 0
        for t in st:
            for i in x["path"]:
                if t[3][i] == "C":
                    yes, no = yes + ("1" in t[3][:i]), no + ("1" not in t[3][:i])
        last1 = max(i for i, t in enumerate(st) if "1" in t[3])
        letters = "".join(sorted(set("".join(x["cols"]))))
        most = max(t[3].count("C") for t in st)
        vals = (
            n,
            letters,
            yes,
            no,
            len(st) - 1 - last1,
            most,
            len(x["cols"]),
            st[-1][1] / st[0][1],
        )
        print(
            "   %s: letters on all surfaces at all readings '%s'; C with a 1 farther out %d, without %d; readings after the last 1 anywhere: %d; most surfaces at C at once %d of %d; energy at the last reading over the start %.2f"
            % vals
        )

    print("\n%d checks, %d fail" % (len(results), len(results) - sum(results)))
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
