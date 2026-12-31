#!/usr/bin/env python3
"""record17.py run OUT [name ...]        the fixed runs of plan M5.82, one JSON file for each job
record17.py read OUT [--json FILE]    the bars of the plan applied to these files

Names: the groups charge coulomb release lorentz spin light stability annihilation, or single
jobs, as listed in JOBS. A job whose file is there is not run again.

The reader needs every record of a group, whole: with one that is missing, cut short, made with
another card or not readable the row is NOT RUN, and the reader says which and why. It takes no
number from what the runs print. Predictions come from the radial equations (radial17.py) and, for the
largest box of the Coulomb row, from the four smaller ones. Exit code of `read`: 0 only if every
row is MET.

About five core-hours, ten minutes on a desktop with 16 cores. Needs a C compiler, numpy and
scipy. No network.
"""

import json
import os
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

import class17
import light17
import radial17
import rows17
import two_body17

TILTED = "ring of 3 a, tilted and shaken"
LINE = (1, 2, 2)  # the direction of the thrown and of the opposite charges: no axis of the grid


def card(program, *a, **k):
    """a job: the program and what it is given; the reader holds the record against the same card"""
    return program, a, k


def throw(h, v):
    return card(rows17.lorentz, h, v, ax=LINE, margin=6.0 / v + 0.5)


JOBS = {
    "charge": {
        "ladder_h5_L16": card(rows17.ladder, 0.5, 16, [3, 5, 7, 9], letgo=5),
        "ladder_h5_L20": card(rows17.ladder, 0.5, 20, [3, 5, 7, 9]),
        "ladder_h4_L16": card(rows17.ladder, 0.4, 16, [3, 5, 7, 9], letgo=5),
        "ladder_h5_L22": card(rows17.ladder, 0.5, 22, [4, 6, 10]),
        "ladder_h4_L22": card(rows17.ladder, 0.4, 22, [4, 6, 10]),
        "exit_h5_L10": card(rows17.leave, 0.5, 10, [2.5, 1.5, 1.0]),
        "exit_h4_L9": card(rows17.leave, 0.4, 9, [2.0, 1.2, 0.8]),
    },
    "coulomb": {
        "tail_h5_L18": card(rows17.tail, 0.5, 18, [12, 14, 16]),
        "pair_h5_L14": card(rows17.coulomb, 0.5, 14, [12, 16]),
        "pair_h5_L18": card(rows17.coulomb, 0.5, 18, [12, 16]),
        "pair_h5_L22": card(rows17.coulomb, 0.5, 22, [12, 16]),
        "pair_h5_L26": card(rows17.coulomb, 0.5, 26, [12, 16]),
        "pair_h5_L30": card(rows17.coulomb, 0.5, 30, [12, 16]),
        "pair_h4_L20": card(rows17.coulomb, 0.4, 20, [12, 16]),
    },
    "release": {
        "release_h5_L26": card(rows17.release, 0.5, 26, 10, 1, 42),
    },
    "lorentz": {
        "throw_v3_h4": throw(0.4, 0.3),
        "throw_v3_h33": throw(1 / 3, 0.3),
        "throw_v5_h4": throw(0.4, 0.5),
        "throw_v5_h33": throw(1 / 3, 0.5),
        "throw_v5_h25": throw(0.25, 0.5),
        "throw_v6_h4": throw(0.4, 0.6),
        "throw_v6_h33": throw(1 / 3, 0.6),
        "throw_v6_h25": throw(0.25, 0.6),
        "throw_v8_h33": throw(1 / 3, 0.8),
        "throw_v8_h25": throw(0.25, 0.8),
        "throw_v8_h20": throw(0.2, 0.8),
    },
    "spin": {
        "class_ball": card(class17.one, "ball, shaken", 0.5, 8),
        "class_ring": card(class17.one, TILTED, 0.5, 8),
        "class_ring_h4": card(class17.one, TILTED, 0.4, 8, rng=1, dirs=6),
    },
    "light": {
        "light_h5": card(light17.run, 0.5),
        "light_h4": card(light17.run, 0.4),
        "light_h33": card(light17.run, 1 / 3),
    },
    "stability": {
        "shake_h5": card(rows17.stability, 0.5, 12, [0.3, 0.6, 1.0]),
        "shake_h4": card(rows17.stability, 0.4, 12, [0.3, 0.6, 1.0]),
    },
    "annihilation": {
        "meet_h5": card(rows17.annihilation, 0.5, 14, 10, ax=LINE, T=40.0),
        "meet_h4": card(rows17.annihilation, 0.4, 14, 10, ax=LINE, T=40.0),
    },
}
OUT = []


def run(folder, wanted):
    os.makedirs(folder, exist_ok=True)
    for g in JOBS:
        for name, job in JOBS[g].items():
            path = os.path.join(folder, name + ".json")
            if os.path.exists(path) or (wanted and g not in wanted and name not in wanted):
                continue
            t = time.time()
            print("\n== %s: %s" % (g, name), flush=True)
            program, a, k = job
            result = program(*a, **k)
            with open(path + ".part", "w") as f:
                json.dump(dict(job=name, seconds=round(time.time() - t), result=result), f)
            os.replace(path + ".part", path)


def numbers(*x):
    """only finite numbers, and at least one"""
    return bool(x) and all(type(v) in (int, float) and np.isfinite(v) for v in x)


def surfaces(h, L, a):
    """how many closed surfaces rows17.ladder reads inside a ring of radius a, and round it"""
    n = [m for m in range(2, int(0.6 * a / h)) if m * h * np.sqrt(2) < a - 1.2]
    return len(n), len(range(int((a + 1.5) / h) + 1, round(L / h)))


def lacks(job, x):
    """what the record x of a job does not have, though its card asks for it"""
    program, a, k = job
    c = {}
    if program is rows17.ladder:
        r = x["rows"]
        c["the rings of the card"] = [(y["h"], y["L"], y["a"]) for y in r] == [
            (*a[:2], z) for z in a[2]
        ]
        n = [(len(y["inside"]), len(y["outside"])) for y in r]
        c["every surface inside and outside"] = n == [surfaces(*a[:2], z) for z in a[2]]
        c["numbers"] = numbers(x["ball"], *(y["E"] for y in r))
        free = [y["let_go"] for y in r if y["a"] == k.get("letgo", y["a"]) and "let_go" in y]
        c["the ring that is let go"] = len(free) == ("letgo" in k)
        c["what became of it"] = all(numbers(y["E"]) and len(y["degree"]) == 3 for y in free)
    if program is rows17.leave:
        r = x["steps"]
        c["the card"] = (x["h"], x["L"], x["off"]) == a
        c["a reading every 2 a/c"] = len(r) > 2 and [y[0] for y in r] == [
            2 * i for i in range(len(r))
        ]
        c["the same surfaces each time"] = len({len(y[2]) for y in r}) == 1
        c["three surfaces round the core at the start"] = r[0][2].count("1") >= 3
        c["numbers"] = all(len(y) == 5 and numbers(y[1], y[4]) for y in r)
        stop = [i for i, y in enumerate(r) if set(y[2]) == {"0"} and y[4] > 0.5]
        c["the reading that ends the run"] = stop == [len(r) - 1] or r[-1][0] >= 1498
    if program is rows17.tail:
        c["the card"] = (x["h"], x["L"], x["radii"]) == a
        c["numbers"] = len(x["density"]) == len(a[2]) and numbers(*x["density"])
    if program is rows17.coulomb:
        want = [(*a[:2], d, q) for d in a[2] for q in (-1, 1)]
        c["both signs at each distance"] = [(y["h"], y["L"], y["d"], y["q"]) for y in x] == want
        c["numbers"] = numbers(*(y[n] for y in x for n in ("raw", "strength", "D")))
    if program is rows17.release:
        r = x["rec"]
        c["the card"] = (x["h"], x["L"], x["d"], x["q"]) == a[:4]
        c["every a/c to the end"] = [y["t"] for y in r] == list(range(a[4] + 1))
        c["numbers"] = numbers(*(y["D"] for y in r)) and len(x["ledger"]) == 2
        c["the energy"] = numbers(*x["ledger"])
    if program is rows17.lorentz:
        c["the card"] = (x["h"], x["v"], *x["ax"], x["margin"]) == (*a, *k["ax"], k["margin"])
        c["seven readings of the widths"] = len(x["along"]) == len(x["across"]) == 7
        c["numbers"] = numbers(x["speed"], x["E_end"], *x["along"], *x["across"])
    if program is class17.one:
        c["the card"] = (x["start"], x["h"], x["L"]) == a
        c["twelve axes, turned once and twice"] = len(x["once"]) == len(x["twice"]) == 12
        c["whole numbers"] = all(type(y) is int for y in x["once"] + x["twice"])
        c["two surfaces"] = len(x["degree"]) == 2
        c["numbers"] = numbers(x["off"], x["E"], x["bad"])
    if program is light17.run:
        c["the card"] = (x["h"],) == a
        c["five directions"] = len(x["polarization"]) == 5
        c["numbers"] = numbers(x["speed"], x["crossing"], x["EB"], *x["polarization"])
    if program is rows17.stability:
        c["every shake of the card"] = [(y["h"], y["kick"]) for y in x] == [
            (a[0], p) for p in a[2]
        ]
        c["twenty readings of each"] = all([len(d) for d in y["degrees"]] == [2] * 20 for y in x)
        c["numbers"] = numbers(*(y["back"] for y in x))
    if program is rows17.annihilation:
        r = x["rec"]
        c["the card"] = (x["h"], x["L"], x["d"], *x["ax"]) == (*a, *k["ax"])
        c["every a/c to the end"] = [y[0] for y in r] == list(range(int(k["T"]) + 1))
        c["numbers"] = all(len(y) == 6 and numbers(*y) for y in r)
        c["one charge at each end at the start, none round both"] = x["start"] == "110"
    return [t for t, ok in c.items() if not ok] if c else ["a card"]


def wrong(name, job, d):
    """what is wrong with d, the content of a record, or nothing"""
    try:
        w = lacks(job, d["result"]) + ["its own name"] * (d["job"] != name)
        return "lacks " + ", ".join(w) if w else ""
    except (KeyError, TypeError, ValueError, IndexError, AttributeError) as e:
        return "cannot be read: %r" % e


def fetch(folder, name, job):
    """the result in the record of a job, and what is wrong with it"""
    try:
        with open(os.path.join(folder, name + ".json")) as f:
            d = json.load(f)
    except FileNotFoundError:
        return None, "no file"
    except ValueError as e:
        return None, "cannot be read: %r" % e
    w = wrong(name, job, d)
    return None if w else d["result"], w


def say(row, what, values, want, tol):
    """every value within tol of the number wanted; an empty list is a miss"""
    v = [float(x) for x in np.atleast_1d(values)]
    ok = bool(v) and all(np.isfinite(x) and abs(x - want) <= tol for x in v)
    OUT.append(dict(row=row, what=what, values=v, wanted=float(want), bar=float(tol), ok=ok))
    form = "%.4f" if tol >= 1e-3 else "%.6f" if want else "%.1e"
    text = " ".join(form % x for x in v)
    print("  %s  %s: %s (%.4f +- %g)" % ("PASS" if ok else "FAIL", what, text, want, tol))


def true(row, what, ok, note=""):
    OUT.append(dict(row=row, what=what, values=str(note), ok=bool(ok)))
    print("  %s  %s %s" % ("PASS" if ok else "FAIL", what, note))


def read_charge(J, R):
    ring = lambda a: 2 * np.pi * R["T"] * a + 4 * np.pi**2 / a
    rows = {n: {x["a"]: x for x in J[n]["rows"]} for n in J if n.startswith("ladder")}
    for a in (3, 5, 7, 9):
        e = [rows[n][a]["E"] for n in ("ladder_h5_L16", "ladder_h5_L20", "ladder_h4_L16")]
        what = "held as a ring of %d a, energy over 2 pi T a + 4 pi^2 c4/a" % a
        say("charge", what + ", three runs", np.array(e) / ring(a), 1, 0.015)
        say("charge", "   the same, box of 16 a over box of 20 a", e[0] / e[1], 1, 0.005)
        say("charge", "   the same, spacing 0.5 a over 0.4 a", e[0] / e[2], 1, 0.01)
    X = lambda r: 2 * r[4]["E"] - 3 * r[6]["E"] + r[10]["E"]
    c = [X(rows[n]) / (2 * np.pi**2 / 5) for n in ("ladder_h5_L22", "ladder_h4_L22")]
    what = "2E(4a) - 3E(6a) + E(10a), free of the tension, over 4 pi^2 c4/10a"
    say("charge", what, c, 1, 0.06)
    every = [x for r in rows.values() for x in r.values()]
    inside = all(set(x["inside"]) == {"0"} for x in every)
    outside = all(set(x["outside"]) == {"1"} for x in every)
    true("charge", "surfaces inside every ring read 0, outside 1", inside and outside)
    free = [J[n]["rows"][1]["let_go"] for n in ("ladder_h5_L16", "ladder_h4_L16")]
    ball = [J[n]["ball"] for n in ("ladder_h5_L16", "ladder_h4_L16")]
    e = [x["E"] / b for x, b in zip(free, ball)]
    say("charge", "let go from 5 a, energy over that of the ball", e, 1, 0.001)
    true("charge", "and one charge", all(set(x["degree"]) == {"1"} for x in free))
    say("charge", "the ball over the radial equation", np.array(ball) / R["ball"], 1, 0.004)
    for n in ("exit_h5_L10", "exit_h4_L9"):
        s = [x[2] for x in J[n]["steps"]]
        k = [i for i in range(len(s[0])) if s[0][i] == "1"]
        path = ["".join(x[i] for x in s) for i in k]
        good = bool(path) and all(p.lstrip("1").lstrip("L").strip("0") == "" for p in path)
        good = good and all("L" in p and p.endswith("0") for p in path)
        note = "(%d surfaces, %d readings)" % (len(k), len(s))
        true("charge", "free faces: every surface reads 1, is cut, reads 0", good, note)


def read_coulomb(J, R):
    say(
        "coulomb",
        "tail: density x r^4 / 2 c4 at 12, 14, 16 a",
        J["tail_h5_L18"]["density"],
        1,
        0.01,
    )
    P = [x for n in J if n.startswith("pair") for x in J[n]]
    what = "|E12| d / 16 pi c4, the outside of the box added, all boxes and spacings"
    say("coulomb", what + ", 12 a", [x["strength"] for x in P if x["d"] == 12], 1, 0.03)
    say("coulomb", "   the same, 16 a", [x["strength"] for x in P if x["d"] == 16], 1, 0.012)
    for d in (12, 16):
        for q in (-1, 1):
            x = {y["L"]: y for y in P if y["h"] == 0.5 and y["d"] == d and y["q"] == q}
            small = [14.0, 18.0, 22.0, 26.0]
            A = lambda L: np.array([[1, 1 / l, l**-3.0, l**-5.0] for l in L])
            c = np.linalg.solve(A(small), [x[l]["raw"] for l in small])
            name = "%s charges, %d a" % ("opposite" if q < 0 else "equal", d)
            what = name + ": energy in a box of 30 a over the prediction from 14 to 26 a"
            say("coulomb", what, x[30.0]["raw"] / (A([30.0]) @ c)[0], 1, 0.001)
            L = small + [30.0]
            c, *_ = np.linalg.lstsq(A(L), [x[l]["raw"] for l in L], rcond=None)
            s = q * c[0] * x[30.0]["D"] / rows17.FP
            what = name + ": strength from five boxes alone, over that with the outside added"
            say("coulomb", what, s / x[30.0]["strength"], 1, 0.01)


def read_release(J, R):
    r = J["release_h5_L26"]
    t = np.array([x["t"] for x in r["rec"]], float)
    D = np.array([x["D"] for x in r["rec"]])
    g = two_body17.static(1)
    A = two_body17.two(D[0], 1, t, M=R["ball"], g=g)[0]
    N = two_body17.two(D[0], 1, t, M=R["ball"], rr=False, ret=False, g=g)[0]
    i = [20, 30, 40]
    what = "equal charges let go: distance after 20, 30, 40 a/c over classical electrodynamics"
    say("release", what, D[i] / A[i], 1, 0.01)
    true(
        "release",
        "nearer to it than to the same force without delay and radiation",
        all(abs(D[k] - A[k]) < abs(D[k] - N[k]) for k in i),
        "(%s)" % " ".join("%.3f" % (D[k] / N[k]) for k in i),
    )
    say("release", "energy in the box and at the walls over the start", r["ledger"], 1, 1e-4)


def read_lorentz(J, R):
    for v in (0.3, 0.5, 0.6, 0.8):
        x = sorted((y for y in J.values() if y["v"] == v), key=lambda y: y["h"])
        f = x[0]
        name = "%.1f c, spacing %.2f a: " % (v, f["h"])
        say("lorentz", name + "speed kept", f["speed"], 1, 0.008)
        say("lorentz", name + "width along the path x gamma", f["along"][-1], 1, 0.01)
        say("lorentz", name + "width across", f["across"][-1], 1, 0.01)
        say("lorentz", name + "energy over gamma M", f["E_end"], 1, 0.005)
        a, b = x[0], x[1]
        w = b["h"] ** 2 / (b["h"] ** 2 - a["h"] ** 2)
        s = w * a["speed"] + (1 - w) * b["speed"]
        say("lorentz", "%.1f c, two finest grids, spacing to zero: speed kept" % v, s, 1, 0.002)


def read_spin(J, R):
    once = [k for x in J.values() for k in x["once"]]
    twice = [k for x in J.values() for k in x["twice"]]
    note = "(%d axes, %d charges)" % (len(once), len(J))
    true("spin", "the axes turned once: odd", bool(once) and all(k % 2 for k in once), note)
    true("spin", "turned twice: even", bool(twice) and all(k % 2 == 0 for k in twice), note)
    say("spin", "distance of a winding from an integer", [x["off"] for x in J.values()], 0, 1e-6)
    say("spin", "energy over that of the ball", [x["E"] / R["ball"] for x in J.values()], 1, 0.004)
    good = all(x["degree"] == "11" and x["bad"] == 0 for x in J.values())
    true("spin", "one charge on both surfaces, and no point of a path lost", good)


def read_light(J, R):
    x = sorted(J.values(), key=lambda y: y["h"])
    say("light", "speed over c, finest grid", x[0]["speed"], 1, 0.004)
    say("light", "speed over c, all grids", [y["speed"] for y in x], 1, 0.01)
    true("light", "nearer to c on every finer grid", x[0]["speed"] > x[1]["speed"] > x[2]["speed"])
    turned = [z - 60 for y in x for z in y["polarization"]]
    say("light", "turn of the field's direction, degrees", turned, 0, 0.1)
    say("light", "two that cross against the sum", [abs(y["crossing"]) for y in x], 0, 1e-3)
    true(
        "light", "with E.B of a third of the largest field squared", all(y["EB"] > 0.3 for y in x)
    )


def read_stability(J, R):
    x = [y for r in J.values() for y in r]
    deg = [d for y in x for d in y["degrees"]]
    note = "(%d readings)" % len(deg)
    true("stability", "one charge at every reading", bool(deg) and set(deg) == {"11"}, note)
    what = "cooled down, energy over that of the ball, 30, 60, 100 % on two grids"
    say("stability", what, [1 + y["back"] for y in x], 1, 0.002)


def read_annihilation(J, R):
    x = [y["rec"] for y in J.values()]  # t, largest melt, point charges, energy, absorbed, middle
    met = [next((r[0] for r in y if r[2] == 0), np.inf) for y in x]
    last = [max([r[0] for r in y if r[2] > 0] + [0]) for y in x]
    say("annihilation", "first time without a charge, a/c", met, 12, 3)
    note = "(last seen at %s a/c)" % last
    true("annihilation", "none seen from 20 to 40 a/c", all(t < 20 for t in last), note)
    what = "energy within 5 a of the middle at the end, over the start"
    say("annihilation", what, [y[-1][5] / y[0][3] for y in x], 0.125, 0.125)
    e = [(r[3] + r[4]) / y[0][3] for y in x for r in y]
    what = "energy in the box and at the walls over the start, smallest and largest"
    say("annihilation", what, [min(e), max(e)], 1, 0.012)


READ = dict(
    charge=read_charge,
    coulomb=read_coulomb,
    release=read_release,
    lorentz=read_lorentz,
    spin=read_spin,
    light=read_light,
    stability=read_stability,
    annihilation=read_annihilation,
)


def read(folder, js):
    ball, _ = radial17.ball(0.35, R=60.0)
    line, _ = radial17.line(0.35, R=40.0)
    R = dict(ball=ball["E"], T=line["T"])
    print("radial equations: ball %.4f c4/a, tension %.5f c4/a^2" % (R["ball"], R["T"]))
    words = {}
    broken = []
    for g in JOBS:
        J, wrong = {}, []
        for n, job in JOBS[g].items():
            J[n], w = fetch(folder, n, job)
            wrong += ["%s %s" % (n, w)] if w else []
        print("\n%s (%d of %d records whole)" % (g.upper(), len(J) - len(wrong), len(J)))
        broken += wrong
        for w in wrong:
            print("  " + w)
        if wrong:
            words[g] = "NOT RUN"
        else:
            try:
                READ[g](J, R)
            except Exception as e:
                true(g, "the reader stopped: %r" % e, False)
            k = [o["ok"] for o in OUT if o["row"] == g]
            words[g] = "MET" if k and all(k) else "NOT MET"
        print("  -> %s" % words[g])
    if js:
        with open(js, "w") as f:
            json.dump(dict(words=words, not_whole=broken, lines=OUT), f, indent=1)
    return 0 if all(w == "MET" for w in words.values()) else 1


def main():
    arg = sys.argv[1:]
    js = None
    if "--json" in arg:
        i = arg.index("--json")
        js = arg[i + 1]
        del arg[i : i + 2]
    if len(arg) < 2 or arg[0] not in ("run", "read"):
        sys.exit(__doc__)
    known = [n for g in JOBS for n in (g, *JOBS[g])]
    bad = [n for n in arg[2:] if n not in known]
    if bad:
        sys.exit("unknown: %s\ngroups and jobs: %s" % (bad, " ".join(known)))
    if arg[0] == "run":
        return run(arg[1], arg[2:])
    return read(arg[1], js)


if __name__ == "__main__":
    sys.exit(main())
