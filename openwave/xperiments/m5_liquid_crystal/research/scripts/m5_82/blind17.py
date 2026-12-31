#!/usr/bin/env python3
"""blind17.py SEED [row ...] [--json out.json]

A blind test of seven rows on one action with one card (Eq. (17), kappa = 0.35, three dimensions,
no symmetry imposed). You choose the integer SEED. It draws the settings (spacing, box, radii,
distances, directions, speeds, shakes); the program writes down what it expects, with a bar, and
only then runs. Formulas and bars are fixed in this file: the plan m5_82_task_details.md lists
them. A row is RETURNED when it has printed every line that it owes (OWED) and all are inside their
bars, NOT RETURNED otherwise; the exit code is 1 if any row is not returned.

Rows: charge coulomb lorentz spin light stability annihilation. Needs a C compiler (CC names one),
numpy and scipy. No network; it writes to a temporary folder of its own and to the --json file.
"""

import contextlib
import io
import json
import os
import sys
import time

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", str(min(os.cpu_count() or 2, 8)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

import class17
import light17
import rows17
import two_body17

# lines that each row owes
OWED = dict(charge=7, coulomb=7, lorentz=8, spin=3, light=3, stability=2, annihilation=4)
ORDER = list(OWED)
OUT = []
T_ = 1.40509  # tension of the straight half-turn line, radial17.line(0.35)
SEED = 0
BALL = 31.97  # one charge at rest on these spacings; radial17.ball(0.35) has 32.04


def quiet(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a, **k)


def rng(row):
    """each row has its own numbers: a row run alone gives what it gives in the full test"""
    return np.random.default_rng([SEED, ORDER.index(row)])


def way(r):
    v = r.normal(size=3)
    return v / np.linalg.norm(v)


def aside(r):
    """a direction at least 10 degrees from the axes and the body diagonals of the grid. On these a
    pair that meets head-on stays exactly symmetric, and a short-lived pair comes back"""
    while True:
        v = way(r)
        a = np.abs(v)
        if max(a.max(), a.sum() / np.sqrt(3)) < np.cos(np.radians(10)):
            return v


def expect(t):
    print("   expects: " + t, flush=True)


def bar(row, what, x, want, tol):
    ok = bool(np.isfinite(x) and abs(x - want) <= tol)
    OUT.append(
        dict(row=row, what=what, value=float(x), predicted=float(want), bar=float(tol), ok=ok)
    )
    print(
        "   %-4s%s: %.4f (expected %.4f +- %.4f)" % ("in" if ok else "OUT", what, x, want, tol),
        flush=True,
    )


def yes(row, what, ok, x=""):
    OUT.append(dict(row=row, what=what, value=str(x), ok=bool(ok)))
    print("   %-4s%s %s" % ("in" if ok else "OUT", what, x), flush=True)


def ring_energy(a):
    """tension of the line times its length + Coulomb energy of a charged disc; the line's own bend
    adds 0 to 1 %"""
    return 1.0075 * (2 * np.pi * T_ * a + 4 * np.pi**2 / a)


def strength(D, q):
    """|E12| d / 16 pi c4 of resting pairs: 1, and a part that falls off within a few a, read from
    the author's runs in a box of 26 a"""
    if q < 0:
        near = [0.3278, 0.0775, 0.0229, 0.0032, 0.0013]
        return 1 + np.exp(np.interp(D, [6.547, 9.495, 11.714, 15.855, 19.909], np.log(near)))
    return 1 - 0.0217 * np.exp(-0.818 * (D - 8.429))


def slow(h, v, ax):
    """share of the speed that the grid leaves: 1 - h^2 c(v, direction), four numbers fitted once to
    20 throws along four directions; 33 other throws lie within 0.0005"""
    ax = np.asarray(ax)
    n4 = float((ax**4).sum() / (ax**2).sum() ** 2)
    return 1 - h * h * (0.0377 + 0.0027 * v * v + (n4 - 1 / 3) * (0.0442 * v * v - 0.0037))


def charge(R):
    g = rng(R)
    h = [0.4, 0.45, 0.5][g.integers(3)]
    a = np.sort(g.uniform([3.0, 5.0, 7.0], [4.5, 6.5, 9.0])).round(2).tolist()
    L = round((a[2] + g.uniform(6.0, 8.0)) / h) * h
    off = way(g) * g.uniform(1.0, 3.0)
    print(
        "   spacing %g a, box %g a; rings of %s a, the middle one let go; a second box with free faces, the charge at %s"
        % (h, L, a, np.round(off, 2))
    )
    expect(
        "ring energies %s +- 1 %%; let go %.2f +- 0.05; surfaces round the core read 1, are cut, read 0"
        % (", ".join("%.2f" % ring_energy(x) for x in a), BALL)
    )
    l = quiet(rows17.ladder, h, L, a, letgo=a[1])
    for x in l["rows"]:
        bar(
            R,
            "held open on a ring of %g a, energy in c4/a" % x["a"],
            x["E"],
            ring_energy(x["a"]),
            0.01 * ring_energy(x["a"]),
        )
    yes(
        R,
        "every surface inside the ring reads 0, every one outside 1",
        all(set(x["inside"]) == {"0"} and set(x["outside"]) == {"1"} for x in l["rows"]),
    )
    y = l["rows"][1]["let_go"]
    bar(R, "let go, energy", y["E"], BALL, 0.05)
    yes(R, "and degree 1", set(y["degree"]) == {"1"})
    x = quiet(rows17.leave, 0.5, 8.5, off.tolist())
    yes(
        R,
        "free faces: every surface around the core reads 1, then is cut, then 0, and never anything else",
        x["held"],
        "(%d readings)" % len(x["steps"]),
    )


def coulomb(R):
    g = rng(R)
    h = [0.45, 0.5][g.integers(2)]
    d = [round(g.uniform(11.5, 13.5), 2), round(g.uniform(15.0, 17.5), 2)]
    L = round(g.uniform(17.0, 19.0) / h) * h
    d0 = round(g.uniform(9.5, 12.5), 2)
    ax = way(g)
    T = float(g.integers(18, 27))
    print(
        "   spacing %g a, box %g a; opposite and equal charges started %s a apart; then two equal ones let go from %g a on the line %s, spacing 0.5 a, box 20 a, for %g a/c"
        % (h, L, d, d0, np.round(ax, 2), T)
    )
    expect(
        "the strength of the 1/d law at the distance that the run settles to: %s +- 0.007; for the pair let go: retarded electrodynamics from the distance at the start, +- 0.12 a"
        % ", ".join("%.3f/%.3f" % (strength(x, -1), strength(x, 1)) for x in d)
    )
    o = quiet(rows17.coulomb, h, L, d)
    for x in o:
        bar(
            R,
            "|E12| d/16 pi c4, %s charges %.2f a apart"
            % ("opposite" if x["q"] < 0 else "equal", x["D"]),
            x["strength"],
            strength(x["D"], x["q"]),
            0.007,
        )
    v = quiet(rows17.release, 0.5, 20.0, d0, 1, T, ax)
    D0, D1 = v["rec"][0]["D"], v["rec"][-1]["D"]
    T1 = np.array([float(v["rec"][-1]["t"])])
    a, n = (
        float(
            two_body17.two(D0, 1, T1, M=BALL, g=two_body17.static(1), rr=k, ret=k, dt=0.02)[0][0]
        )
        for k in (True, False)
    )
    bar(R, "let go at rest %.2f a apart: distance after %g a/c" % (D0, T1[0]), D1, a, 0.12)
    yes(
        R,
        "and not what the same force and inertia give without delay and radiation (%.2f)" % n,
        abs(D1 - n) > abs(D1 - a) and T1[0] == T,
        "(followed for %g a/c)" % T1[0],
    )
    e = max(v["ledger"], key=lambda y: abs(y - 1))
    bar(R, "energy in the box and at the walls over the start, farthest from 1", e, 1.0, 1e-4)


def lorentz(R):
    g = rng(R)
    for k in range(2):
        h = [0.4, 0.45, 0.5][g.integers(3)]
        v = round(g.uniform(0.3, 0.45) if k == 0 else g.uniform(0.45, 0.6), 3)
        ax = way(g)
        print("   thrown at %g c along %s on spacing %g a" % (v, np.round(ax, 3), h))
        expect(
            "speed kept to %.4f +- 0.0015 (the loss is the grid's: it goes as h^2 and is largest along an axis of the grid), width 1/gamma and 1 across +- 0.009, E = gamma M +- 0.006"
            % slow(h, v, ax)
        )
        x = quiet(rows17.lorentz, h, v, ax=ax.tolist(), margin=6.0 / v + 0.5)
        bar(R, "speed over the speed given", x["speed"], slow(h, v, ax), 0.0015)
        bar(R, "width along the path times gamma", x["along"][-1], 1.0, 0.009)
        bar(R, "width across", x["across"][-1], 1.0, 0.009)
        bar(R, "energy over gamma M", x["E_end"], 1.0, 0.006)


def spin(R):
    g = rng(R)
    h = [0.4, 0.45, 0.5][g.integers(3)]
    k = int(g.integers(1, 10**6))
    print(
        "   a tilted ring shaken with random numbers %d, spacing %g a, relaxed; its axes turned as a whole about 12 random directions"
        % (k, h)
    )
    expect("odd class for one turn, even for two, for all 12")
    o = quiet(
        class17.one, "ring of 3 a, tilted and shaken", h, round(8.0 / h) * h, rng=k, dirs=k + 1
    )
    odd, even = ([j % 2 for j in o[k]] for k in ("once", "twice"))
    yes(R, "one turn: odd for each of 12 axes", odd == [1] * 12, o["once"])
    yes(R, "two turns: even for each", even == [0] * 12, o["twice"])
    yes(
        R,
        "the state is a relaxed charge, and no point of a path is lost",
        o["degree"] == "11" and abs(o["E"] - BALL) < 0.12 and o["bad"] == 0,
        "(E %.3f, degree %s, %d lost)" % (o["E"], o["degree"], o["bad"]),
    )


def light(R):
    g = rng(R)
    h = [0.4, 0.45, 0.5][g.integers(3)]
    d = round(g.uniform(5.0, 85.0), 1)
    v = 1 - 0.0076 * (h / 0.5) ** 3.6
    print("   a pulse polarized at %g degrees, spacing %g a" % (d, h))
    expect(
        "speed %.4f c +- 0.002 (1 without the grid), direction kept to 0.1 degrees; two pulses that cross add to 1e-3"
        % v
    )
    o = quiet(light17.run, h, deg=d)
    bar(R, "speed over c", o["speed"], v, 0.002)
    bar(R, "direction at the end, degrees", o["polarization"][-1], d, 0.1)
    yes(
        R,
        "two that cross with E.B not zero add",
        0 <= o["crossing"] < 1e-3 and o["EB"] > 0.3,
        "(to %.0e of the field)" % o["crossing"],
    )


def stability(R):
    g = rng(R)
    h = [0.45, 0.5][g.integers(2)]
    p = round(g.uniform(0.1, 1.0), 2)
    k = int(g.integers(1, 10**6))
    print(
        "   shaken in all components with %d %% of its energy, random numbers %d, spacing %g a"
        % (100 * p, k, h)
    )
    expect("one charge at every reading; cooled down, back to the ball within 0.2 %")
    x = quiet(rows17.stability, h, round(10.0 / h) * h, [p], T=14.0, rng=k)[0]
    yes(
        R,
        "one charge at each reading, one every a/c",
        x["degrees"] == ["11"] * 14,
        "(%d readings)" % len(x["degrees"]),
    )
    bar(R, "cooled down, energy over that of the ball", 1 + x["back"], 1.0, 0.002)


def annihilation(R):
    g = rng(R)
    d = round(g.uniform(8.0, 10.5), 2)
    ax = aside(g)
    fall = float(np.interp(d, [8.0, 9.0, 10.0, 10.5], [5.5, 8.0, 12.0, 13.5]))
    print(
        "   opposite charges from rest %g a apart on the line %s, spacing 0.5 a, box 15 a"
        % (d, np.round(ax, 2))
    )
    expect(
        "no charge left at %.0f +- 3 a/c, and none from 20 to 36 a/c; a quarter of the energy at most left near the middle; energy kept to 1.2 %%"
        % fall
    )
    x = quiet(rows17.annihilation, 0.5, 15.0, d, ax=ax.tolist(), T=36.0)
    met = np.inf if x["met"] is None else x["met"]
    bar(R, "first time without a charge", met, fall, 3.0)
    seen = [r[2] for r in x["rec"]]
    yes(
        R,
        "one at each end at the start, none round both; read every a/c: none from 20 a/c on",
        x["start"] == "110" and len(seen) == 37 and seen[0] > 0 and not any(seen[20:]),
        "(surfaces at the start %s, last seen at %s)" % (x["start"], x["last"]),
    )
    bar(R, "energy within 5 a of the middle at the end, over the start", x["middle"], 0.125, 0.125)
    e = max(x["ledger"], key=lambda y: abs(y - 1))
    bar(R, "energy in the box and at the walls over the start, farthest from 1", e, 1.0, 0.012)


ROWS = dict(
    charge=charge,
    coulomb=coulomb,
    lorentz=lorentz,
    spin=spin,
    light=light,
    stability=stability,
    annihilation=annihilation,
)


def main():
    global SEED
    arg = sys.argv[1:]
    js = None
    if "--json" in arg:
        i = arg.index("--json")
        js = arg[i + 1]
        del arg[i : i + 2]
    if not arg or not arg[0].lstrip("-").isdigit():
        sys.exit(__doc__)
    SEED = abs(int(arg.pop(0)))
    bad = [a for a in arg if a not in ORDER]
    if bad:
        sys.exit("unknown row: %s (rows: %s)" % (bad, " ".join(ORDER)))
    rows = list(dict.fromkeys(arg)) or ORDER
    good = []
    start = time.time()
    print("blind test, seed %d" % SEED)
    for n in rows:
        t = time.time()
        print("\n%s" % n.upper(), flush=True)
        try:
            ROWS[n](n)
        except Exception as e:
            yes(n, "stopped: %r" % e, False)
        k = [o["ok"] for o in OUT if o["row"] == n]
        if len(k) != OWED[n]:
            yes(n, "lines printed: %d of the %d that the row owes" % (len(k), OWED[n]), False)
            k.append(False)
        word = "RETURNED" if all(k) else "NOT RETURNED"
        good += [n] if all(k) else []
        print(
            "   -> %s (%d of %d lines inside their bars, %.0f s)"
            % (word, sum(k), len(k), time.time() - t),
            flush=True,
        )
    rest = [n for n in rows if n not in good]
    print(
        "\nseed %d: returned %s; not returned %s; %.0f s"
        % (SEED, ", ".join(good) or "none", ", ".join(rest) or "none", time.time() - start)
    )
    if js:
        with open(js, "w") as f:
            json.dump(dict(seed=SEED, lines=OUT), f, indent=1)
    return 0 if len(good) == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
