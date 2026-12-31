#!/usr/bin/env python3
"""record85.py expect SEED                what the integer draws
record85.py run SEED OUT [group ...]   the runs of plan M5.85, files into OUT
record85.py read OUT [--json FILE]     the bars of the plan applied to these files

E  the electric force: pairs and single charges whose field far out is started wrong (far85.py), in
   boxes with free faces: does Coulomb's field come back, at every distance, sign and box?
Q  the unit of charge: what it costs to hold a charge open as a ring, at the fine spacing in two
   boxes (rows17.ladder of M5.82), and how a charge leaves a box, read by a reader that tells a
   surface cut by the core from one that is blind (exits85.py)

The action, its card and the box are those of M5.82, and its files are held against their digests.
The integer draws directions, distances, radii, the wrong starts and the places of the charges. A
file that is there is not made again. With a record of a group missing, cut short, made for another
integer or not readable the group is NOT RUN, and `read` says which record it is and what it lacks.
Exit code of `read`: 0 only if every group is MET.
"""

import hashlib
import json
import os
import sys
import time
from functools import lru_cache

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(HERE, "..", "m5_82")
sys.path[:0] = [HERE, BASE]
os.environ.setdefault("OMP_NUM_THREADS", str(min(os.cpu_count() or 2, 8)))

import numpy as np

import exits85
import far85
import radial17
import rows17

PINNED = {
    "eq17.c": "febbc1f3ea5d8fe1c91b64a1471aa28c4b7d3fa53f69215d962b56f987e977b7",
    "eq17.py": "d3dccae3bfb45309fed8b5b1f910016401593d642acc7114ee0b45ac38d93ba2",
    "radial17.py": "84083ddefc7249d513909db0ec2a6b417ebbe94310f4c22ba8eebe6ec7029ddf",
    "rows17.py": "8a948b5ea40b9d442b85a9c3f72cc2af9198a35c22047706a5cd7687c721e8e1",
}
TIME = 64.0  # how long a pair or a charge is let go, in a/c
RADII = [10, 12, 14]
OUT = []


def pinned():
    for f, want in PINNED.items():
        with open(os.path.join(BASE, f), "rb") as g:
            if hashlib.sha256(g.read()).hexdigest() != want:
                sys.exit("m5_82/%s is not the file of M5.82" % f)


def draw(seed):
    """settings of all runs"""
    r = np.random.default_rng([850, seed])

    def way():  # at least 10 degrees from the axes and the diagonals of the grid
        while True:
            v = r.normal(size=3)
            v /= np.linalg.norm(v)
            if max(np.abs(v).max(), np.abs(v).sum() / np.sqrt(3)) < np.cos(np.radians(10)):
                return [round(float(x), 4) for x in v]

    def wrong():  # squeezed or spread by a half, more or less
        s = r.uniform(2.0, 2.4)
        return round(float(s if r.random() < 0.5 else 1 / s), 3)

    u = lambda a, b, n=1: round(float(r.uniform(a, b)), n)
    d = dict(tail=[way(), wrong()], pairs=[], radii=[], exits=[])
    for near, far, L in ((17.5, 19, 21), (19.5, 21.5, 22), (22, 24, 24)):
        x = u(near, far)
        for q in (-1, 1):
            d["pairs"].append([x, q, wrong(), way(), L])
    d["radii"] = [u(2.8, 3.6), u(4.6, 5.6), u(6.4, 7.4), u(8.3, 9.2)]
    for h, L in ((0.5, 9), (0.5, 10), (0.4, 8)):
        d["exits"].append([h, L, [u(1.8, 2.8), u(1.0, 1.6), u(0.3, 0.9)]])
    return d


def jobs(seed):
    """group: file: program, what it is given"""
    D = draw(seed)
    ax, s = D["tail"]
    E = {}
    for h, L in ((0.5, 16), (0.5, 20), (0.5, 24), (0.5, 28), (0.4, 20)):
        a = dict(h=h, L=L, s=s, ax=ax, T=TIME, radii=RADII)
        E["one_h%d_L%d.json" % (10 * h, L)] = (far85.one, a)
    E["one_right.json"] = (far85.one, dict(h=0.5, L=20, s=1.0, ax=ax, T=TIME, radii=RADII))
    sign = {1: "equal", -1: "opposite"}
    for i, (d, q, s, ax, L) in enumerate(D["pairs"]):
        a = dict(L=L, d=d, q=q, s=s, ax=ax, T=TIME)
        E["pair%d_%s_h5.json" % (i // 2 + 1, sign[q])] = (far85.pair, dict(a, h=0.5))
        if i // 2 == 1:  # the middle distance: finer, and in a wider box
            E["pair2_%s_h4.json" % sign[q]] = (far85.pair, dict(a, h=0.4))
            E["pair2_%s_wide.json" % sign[q]] = (far85.pair, dict(a, h=0.5, L=L + 4))
    Q = {}
    for h, L in ((0.4, 16), (0.4, 20), (0.5, 20)):
        a = dict(h=h, L=L, radii=D["radii"])
        Q["ladder_h%d_L%d.json" % (10 * h, L)] = (rows17.ladder, a)
    for i, (h, L, off) in enumerate(D["exits"]):
        Q["exit%d.json" % (i + 1)] = (exits85.leave, dict(h=h, L=L, off=off))
    return {"E": E, "Q": Q}


def expect(seed):
    D = draw(seed)
    print("integer %d" % seed)
    print("  one charge: field wrong by %.3f across %s" % (D["tail"][1], D["tail"][0]))
    for d, q, s, ax, L in D["pairs"]:
        what = "opposite" if q < 0 else "equal"
        print("  %s charges %.1f a apart, wrong by %.3f across %s, box %d" % (what, d, s, ax, L))
    print("  rings of", *D["radii"], "a")
    for h, L, off in D["exits"]:
        print("  a charge at %s in the box of %d a, spacing %.1f a" % (off, L, h))


def run(seed, folder, groups):
    pinned()
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "seed.json"), "w") as f:
        json.dump(dict(seed=seed), f)
    expect(seed)
    for g, files in jobs(seed).items():
        for name, (program, a) in files.items():
            path = os.path.join(folder, name)
            if g not in groups or os.path.exists(path):
                continue
            t = time.time()
            r = program(**a)
            with open(path + ".work", "w") as f:
                json.dump(dict(given=a, seconds=round(time.time() - t), result=r), f)
            os.replace(path + ".work", path)
            print("== %s: %s, %.0f s" % (g, name, time.time() - t), flush=True)


# ---- the reader
def say(row, what, x, want, tol):
    ok = bool(np.isfinite(x) and abs(x - want) <= tol)
    OUT.append(dict(row=row, what=what, value=float(x), wanted=float(want), bar=float(tol), ok=ok))
    print("  %s  %s: %.4f (%.4f +- %.4f)" % ("PASS" if ok else "FAIL", what, x, want, tol))


def true(row, what, ok, note=""):
    OUT.append(dict(row=row, what=what, value=str(note), ok=bool(ok)))
    print("  %s  %s %s" % ("PASS" if ok else "FAIL", what, note))


def farthest(v, want=1.0):
    return float(max(v, key=lambda x: abs(x - want)))


@lru_cache
def solved():
    return radial17.ball(rows17.KAP)[1]


def ball_density(radii):
    """mean energy density on the same shells over 2 c4/r^4, from the radial equation alone"""
    k = rows17.KAP
    q = solved()
    out = []
    for r0 in radii:
        r = np.linspace(r0 - 1, r0 + 1, 401)
        s, sp, C, Cp = q.sol(r)
        e = 2 * (1 - C * C) ** 2 / r**4 + 4 * Cp**2 / r**2
        e += k * (2 / 3 * sp**2 + 4 * s * s * C * C / r**2) + s**4 / 9 - 4 * s**3 / 27 + 1 / 27
        w = (1 - np.abs(r - r0)) * r * r
        out.append(float((w * e * r**4 / 2).sum() / w.sum()))
    return out


def limit(L, y, r):
    """box to infinity: the faces add (r/L)^10 to the mean over a shell; least squares"""
    A = np.stack([np.ones(len(L)), (r / np.array(L, float)) ** 10], 1)
    return float(np.linalg.lstsq(A, np.array(y), rcond=None)[0][0])


def rest_energy(r):
    return r["E"] + far85.K / 2 * far85.self_image(r["L"], r["centre"])


def read_E(R):
    one = {n: r for n, r in R.items() if n.startswith("one_h5")}
    L = [r["L"] for r in one.values()]
    want = ball_density(RADII)
    every = [r for n, r in R.items() if n.startswith("one_h")]
    s = min(min(abs(x - 1) for x in r["density_start"]) for r in every)
    true(
        "E",
        "one charge: density of energy wrong at the start by over 0.25",
        s > 0.25,
        "(%.2f)" % s,
    )
    for i, r in enumerate(RADII):
        y = [x["density"][i] for x in one.values()]
        what = "   64 a/c later, mean at %d a over 2 c4/r^4, box to infinity" % r
        say("E", what, limit(L, y, r), want[i], 0.01)
        say("E", "      in the box of 28 a", y[-1], want[i], 0.01)
    y, z = R["one_h4_L20.json"]["density"], R["one_h5_L20.json"]["density"]
    say("E", "      spacing 0.5 a over 0.4 a", farthest(np.array(z) / np.array(y)), 1, 0.01)
    m = [rest_energy(r) for r in one.values()]
    what = "   its energy in four boxes, with Maxwell's outside: the spread over the mean"
    say("E", what, (max(m) - min(m)) / np.mean(m), 0, 0.0015)
    a, b = R["one_h5_L20.json"], R["one_right.json"]
    say("E", "   its energy over that of a charge started right", a["E"] / b["E"], 1, 0.001)
    rest = {0.5: rest_energy(b), 0.4: rest_energy(R["one_h4_L20.json"])}
    pairs = {n: r for n, r in R.items() if n.startswith("pair")}
    g = {n: far85.strength(r, rest[r["h"]]) for n, r in pairs.items()}
    start = [abs(far85.strength(r, rest[r["h"]], 0)[1] - 1) for r in pairs.values()]
    note = "(%.1f)" % min(start)
    true(
        "E",
        "pairs: interaction wrong at the start by over three times itself",
        min(start) > 3,
        note,
    )
    f = [r["field_start"][1] for r in every + list(pairs.values())]
    true(
        "E",
        "all: field off the cores wrong at the start by over 0.4",
        min(f) > 0.4,
        "(%.2f)" % min(f),
    )
    for n, (d, x) in g.items():
        what = "%s at %.1f a: interaction over Maxwell's" % (n[:-5].replace("_", ", "), d)
        say("E", what, x, 1, 0.012)
    for q in ("opposite", "equal"):
        x = g["pair2_%s_h5.json" % q][1] - g["pair2_%s_wide.json" % q][1]
        say("E", "   %s, middle distance: box less the wider box" % q, x, 0, 0.01)
        x = g["pair2_%s_h5.json" % q][1] - g["pair2_%s_h4.json" % q][1]
        say("E", "   %s, middle distance: spacing 0.5 a less 0.4 a" % q, x, 0, 0.01)
    # the power of the distance, from the runs alone: interaction with Maxwell's factor of the box taken off
    x = np.log([d for n, (d, _) in g.items() if n.endswith("h5.json")])
    y = np.log([v / d for n, (d, v) in g.items() if n.endswith("h5.json")])
    say("E", "interaction ~ d^p, both signs, three distances: p", np.polyfit(x, y, 1)[0], -1, 0.1)
    f = [r["field_end"] for r in every + list(pairs.values())]
    say(
        "E",
        "all: size of the field off the cores over Maxwell's",
        farthest([x[0] for x in f]),
        1,
        0.015,
    )
    say("E", "   what is left over, largest", max(x[1] for x in f), 0, 0.07)
    move = max(sum(r["steps"][-1][10:12]) / r["steps"][-1][7] for r in pairs.values())
    say("E", "pairs at the end: energy of motion over that of the field", move, 0, 0.002)
    ok = all(r["degree"] == {1: "2", -1: "0"}[r["q"]] for r in pairs.values())
    true("E", "the degree of the box: 2 for equal, 0 for opposite charges", ok)


def read_Q(R):
    row = lambda n: {x["a"]: x for x in R[n]["rows"]}
    a, b, c = (row("ladder_h%s.json" % x) for x in ("4_L16", "4_L20", "5_L20"))
    T = R["ladder_h4_L20.json"]["T"]
    for r in a:
        e = a[r]["E"] / b[r]["E"]
        say("Q", "ring of %.1f a at the fine spacing, box of 16 a over 20 a" % r, e, 1, 0.0015)
        say("Q", "   spacing 0.5 a over 0.4 a", c[r]["E"] / b[r]["E"], 1, 0.01)
        want = 2 * np.pi * T * r + 4 * np.pi**2 / r
        say("Q", "   over 2 pi T a + 4 pi^2 c4/a", b[r]["E"] / want, 1, 0.015)
    r = sorted(b)
    s = np.diff([b[x]["E"] for x in r]) / np.diff(r) / (2 * np.pi * T)
    ok = bool((np.diff(s) > 0).all() and s[0] > 0.5 and s[-1] < 1)
    true(
        "Q",
        "the cost per unit of radius rises towards 2 pi T",
        ok,
        "(%s)" % " ".join("%.2f" % x for x in s),
    )
    every = [x for n in R if n.startswith("ladder") for x in R[n]["rows"]]
    ok = all(set(x["inside"]) <= {"0"} and set(x["outside"]) == {"1"} for x in every)
    true(
        "Q", "surfaces inside every ring read 0, outside 1", ok and any(x["inside"] for x in every)
    )
    for n in ("exit1.json", "exit2.json", "exit3.json"):
        p = exits85.paths(R[n])
        k = sum(map(exits85.good, p))
        steps = R[n]["steps"]
        note = "(%d of %d surfaces, %d readings)" % (k, len(p), len(steps))
        what = "%s: every surface reads 1, is cut by the core, reads 0" % n[:-5]
        true("Q", what, k == len(p) >= 5, note)
        ok = max(x[2] for x in steps) == 1 and steps[-1][2] == 0 and set(steps[-1][3]) == {"0"}
        true("Q", "   never two melted regions, none at the end", ok)
        x = R[n]["after"] / steps[0][1]
        say("Q", "   40 a/c later: energy in the box over that at the start", x, 0, 0.02)


def whole(x):
    """every number in a record is a number"""
    if isinstance(x, dict):
        return all(map(whole, x.values()))
    if isinstance(x, list):
        return all(map(whole, x))
    return isinstance(x, (str, bool)) or (isinstance(x, (int, float)) and np.isfinite(x))


def wrong(path, a):
    """what is wrong with a record, or nothing"""
    try:
        with open(path) as f:
            d = json.load(f)
        if d["given"] != json.loads(json.dumps(a)):
            return "was not made with the settings of the plan"
        r = d["result"]
        if not whole(r):
            return "holds something that is no number"
        if "tmax" not in r and "off" in a:
            if len({len(x[3]) for x in r["steps"]}) != 1 or any(len(x) != 4 for x in r["steps"]):
                return "lacks a surface"
            float(r["after"])
            if [x[0] for x in r["steps"]] != [float(i) for i in range(len(r["steps"]))]:
                return "lacks a reading"
        elif "T" in a and "d" in a:
            n = int(round(a["T"] / 8)) + 1
            if len(r["steps"]) != n or any(len(x) != 12 for x in r["steps"]):
                return "lacks a step"
            r["field_start"][1], r["field_end"][1], r["degree"]
        elif "T" in a:
            if len(r["density"]) != 3 or len(r["density_start"]) != 3 or len(r["centre"]) != 3:
                return "lacks a shell"
            r["field_start"][1], r["field_end"][1], r["E"]
        else:
            if [x["a"] for x in r["rows"]] != a["radii"]:
                return "lacks a ring"
            [(x["E"], x["inside"], x["outside"]) for x in r["rows"]], r["T"]
    except FileNotFoundError:
        return "is not there"
    except (KeyError, TypeError, ValueError, IndexError, AttributeError) as e:
        return "cannot be read: %r" % e
    return ""


def load(path):
    with open(path) as f:
        return json.load(f)


def read(folder, js):
    seed = load(os.path.join(folder, "seed.json"))["seed"]
    expect(seed)
    words, broken = {}, []
    for g, files in jobs(seed).items():
        print("\n" + g)
        bad = [(n, wrong(os.path.join(folder, n), a)) for n, (_, a) in files.items()]
        for n, w in bad:
            if w:
                broken.append(n + " " + w)
                print("  " + broken[-1])
        there = not any(w for _, w in bad)
        if there:
            R = {n: load(os.path.join(folder, n))["result"] for n in files}
            try:
                dict(E=read_E, Q=read_Q)[g](R)
            except Exception as e:
                true(g, "the reader stopped: %r" % e, False)
        k = [o["ok"] for o in OUT if o["row"] == g]
        words[g] = "NOT RUN" if not there else "MET" if k and all(k) else "NOT MET"
        print("  -> " + words[g])
    if js:
        with open(js, "w") as f:
            json.dump(dict(seed=seed, words=words, not_whole=broken, lines=OUT), f, indent=1)
    return 0 if all(w == "MET" for w in words.values()) else 1


def main():
    arg = sys.argv[1:]
    js = None
    if "--json" in arg:
        i = arg.index("--json")
        js = arg[i + 1]
        del arg[i : i + 2]
    if len(arg) == 2 and arg[0] == "expect" and arg[1].isdigit():
        return expect(int(arg[1]))
    if len(arg) == 2 and arg[0] == "read":
        return read(arg[1], js)
    groups = arg[3:] or ["E", "Q"]
    if len(arg) < 3 or arg[0] != "run" or not arg[1].isdigit() or set(groups) - {"E", "Q"}:
        sys.exit(__doc__)
    return run(int(arg[1]), arg[2], groups)


if __name__ == "__main__":
    sys.exit(main())
