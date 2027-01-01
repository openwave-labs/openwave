#!/usr/bin/env python3
"""check85.py [--json FILE]   the programs of M5.85 against other routes to the same numbers

Maxwell in the grounded cube: series, images, gradient, force; the wrong starts: right degree, wrong
field; the free faces: where they are; the reader of the exits on fields that are made to deceive it;
the reader's own numbers on made records. Three minutes on two cores. Exit code 1 if a line fails.
"""

import json
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "m5_82")]
os.environ.setdefault("OMP_NUM_THREADS", str(min(os.cpu_count() or 2, 8)))

import numpy as np

import exits85
import far85
import record85
import rows17
from eq17 import Box, nline, rad, six, sol, sol_line, uni

LINES = []
AX = far85.unit((1, 2, 3))


def line(what, x, want, tol):
    ok = bool(np.isfinite(x) and abs(x - want) <= tol)
    LINES.append(dict(what=what, value=float(x), wanted=float(want), bar=tol, ok=ok))
    print(
        "%s  %s: %.6g (%.6g +- %.2g)" % ("PASS" if ok else "FAIL", what, x, want, tol), flush=True
    )


def same(what, x, want):
    LINES.append(dict(what=what, value=str(x), wanted=str(want), ok=x == want))
    print("%s  %s: %s" % ("PASS" if x == want else "FAIL", what, x), flush=True)


def cube_of_maxwell():
    L, x, y = 11.0, np.array([1.0, -4.0, 6.5]), np.array([-2.0, 3.0, 1.0])
    p, w = far85.images(L, y, 9)
    V = lambda z: float((w / np.sqrt(((p - z) ** 2).sum(1))).sum())
    line("the series against a sum over images", far85.green(L, x, y), V(x), 2e-5)
    line("   the same with the places exchanged", far85.green(L, y, x), far85.green(L, x, y), 1e-9)
    face = np.array([2.0, 5.0, L - 1e-6])
    line("   nothing on a face", far85.green(L, face, y), 0, 1e-6)
    e = 0.3 * np.concatenate([np.eye(3), -np.eye(3)])
    v = np.mean([1 / 0.3 - far85.green(L, x + z, x, 400) for z in e])
    line("a charge and its own images, from the series round it", v, far85.self_image(L, x), 1e-5)
    d = 1e-3
    g = [-(V(x + d * a) - V(x - d * a)) / 2 / d for a in np.eye(3)]
    B = far85.maxwell(L, x[None], [(y, 1.0)])[0]
    line("the field against the slope of the potential", np.abs(B - g).max(), 0, 2e-5)
    # the energy of two charges against the work that Maxwell's field does on one of them
    E = lambda z: far85.energy(L, 32.0, [(z, 1.0), (y, -1.0)])
    for q in (-1.0,):
        F = [-(E(x + d * a) - E(x - d * a)) / 2 / d for a in np.eye(3)]
        i = np.sqrt(((p - x) ** 2).sum(1)) > 1e-9
        r = x - p[i]
        W = far85.K * q * (w[i, None] * r / ((r**2).sum(1) ** 1.5)[:, None]).sum(0)
        p1, w1 = far85.images(L, x, 9)
        i = np.sqrt(((p1 - x) ** 2).sum(1)) > 1e-9
        r = x - p1[i]
        W = W + far85.K * (w1[i, None] * r / ((r**2).sum(1) ** 1.5)[:, None]).sum(0)
        line(
            "the slope of the energy against the force of the images", np.abs(W - F).max(), 0, 1e-3
        )


def starts():
    for name, r in (
        ("opposite charges", far85.pair(0.5, 13, 12, -1, 0.5, AX, 0)),
        ("equal charges", far85.pair(0.5, 13, 12, 1, 2.0, AX, 0)),
        ("equal charges, right field", far85.pair(0.5, 13, 12, 1, 1.0, AX, 0)),
    ):
        same(name + " at the start: degree of the box", r["degree"], "0" if r["q"] < 0 else "2")
        left = r["field_start"][1]
        if r["s"] == 1:
            line(
                "   the exact lines without a box: field against Maxwell's in one", left, 0.35, 0.2
            )
        else:
            line("   squeezed or spread: field against Maxwell's", left, 0.8, 0.35)
    X = np.random.default_rng(1).normal(size=(4000, 3)) * 4
    n = nline(far85.squeeze(X, 1.0, AX), [-3, 3], 1, AX) - nline(X, [-3, 3], 1, AX)
    line("the factor 1 leaves the lines as they are", np.abs(n).max(), 0, 1e-9)
    Y = far85.squeeze(X, 2.0, AX)
    line("the factor 2 does not move the line of the charges", np.abs((Y - X) @ AX).max(), 0, 1e-9)
    across = np.linalg.norm(Y - (Y @ AX)[:, None] * AX, axis=1)
    before = np.linalg.norm(X - (X @ AX)[:, None] * AX, axis=1)
    line("   and doubles what is across", float((across / before).mean()), 2, 1e-9)


def faces():
    a, c = (far85.one(0.5, L, 1.0, AX, 32, [5]) for L in (9, 12))
    m = [record85.rest_energy(r) for r in (a, c)]
    line("free faces lie at L: rest energies from boxes of 9 and 12 a", m[0] / m[1], 1, 0.0007)
    line("   and the field in the box is Maxwell's in a grounded cube", c["field_end"][1], 0, 0.03)
    line("   its size", c["field_end"][0], 1, 0.012)
    line("a shell, solved charge", c["density"][0], record85.ball_density([5])[0], 0.03)
    b = Box(0.5, 9)
    _, S, C = sol(b.k)
    b.start(lambda X: X, uni(lambda X: S(rad(X))), lambda X: C(rad(X)))
    f = np.linalg.norm(far85.flux(b), axis=-1) * rad(b.X) ** 2
    i = (rad(b.X) > 6) & (np.abs(b.X).max(-1) < 7)
    line("flux density of the solved charge over 1/r^2", float(f[i].mean()), 1, 0.01)


def deceive():
    ms = range(1, 13)
    b = Box(0.5, 8)
    rows17.charge(b, [0, 0, 4.0])
    s, k = exits85.letters(b, ms)
    same("a charge: outer surfaces, surfaces through the core, inner ones", s, "11111CCCCC00")
    Q = b.Q.copy()
    b.Q *= np.clip(rad(b.X, (0, 6.0, 0)) / 1.5, 0, 1)[..., None]
    s, k = exits85.letters(b, ms)
    what = "   and a spot melted by hand at 6 a: no surface through either is read"
    same(what, s, "111B1BBBBB00")
    b.Q[:] = Q
    n = b.axes()[1]
    f = lambda c: 0.5 * (1 + np.tanh((rad(b.X, (0, 6.0, 0)) - c) * 9))[..., None]
    turned = np.array([1.0, 0, 0]) * np.ones_like(n)
    b.Q[:] = f(1.2) * Q + (1 - f(1.2)) * (six(turned, turned) - np.array([1, 1, 1, 0, 0, 0]) / 3)
    s, k = exits85.letters(b, ms)
    same("   and the axis turned by hand in a spot", "1" in s and "B" in s and "?" not in s, True)
    rows17.ring(b, 3.0)
    s, k = exits85.letters(b, ms)
    same("a ring of 3 a: every surface through it", s, "111111111BBB")
    _, q1, q2, _ = sol_line()
    f = np.arctan2(b.X[..., 1], b.X[..., 0]) / 2
    r = np.hypot(b.X[..., 0], b.X[..., 1])
    o = 0 * f
    e, g, z = (
        np.stack(x, -1)
        for x in ((np.cos(f), np.sin(f), o), (-np.sin(f), np.cos(f), o), (o, o, o + 1))
    )
    A, B = q1(r)[..., None], q2(r)[..., None]
    b.Q[:] = A * six(e, e) + B * six(g, g) - (A + B) * six(z, z)
    s, k = exits85.letters(b, ms)
    same("a straight half-turn line", s, "B" * 12)
    T = np.array([[0, 1, 2], [1, 3, 2]])
    a = np.radians([0, 60, -60, 120])
    n = np.stack([np.cos(a), np.sin(a), 0 * a], 1)
    same(
        "four corners round half a turn have no sign", exits85.lifts(n, T, np.ones(4, bool)), False
    )
    n = np.stack([np.cos(a / 3), np.sin(a / 3), 0 * a], 1) * np.array([1, -1, 1, -1])[:, None]
    same("   four corners close to one axis have", exits85.lifts(n, T, np.ones(4, bool)), True)
    p = ["11CC00", "1CB0", "1100", "11CC", "1C1C0", "1C0"]
    same(
        "words for a path", [exits85.good(x) for x in p], [True, False, False, False, False, True]
    )


def leaves():
    r = exits85.leave(0.5, 7, [1.5, 1.0, 0.6])
    p = exits85.paths(r)
    same(
        "a charge that leaves a small box: surfaces, all read 1, cut, 0",
        (len(p), all(map(exits85.good, p))),
        (8, True),
    )
    same(
        "   the surfaces that are not round the core at the start read no charge",
        len(r["steps"][0][3]) - len(p) > 0,
        True,
    )


def made_records():
    L, D, m = 20.0, np.array([0, 0, 8.0]), 31.95
    for q in (-1, 1):
        e = far85.energy(L, m, [(D, 1.0), (-D, float(q))])
        r = dict(L=L, q=q, steps=[[0, *D, *(-D), 0.7 * e, 0.2 * e, 0.1 * e, 0, 0]])
        d, x = far85.strength(r, m)
        line("a made pair with Maxwell's energy, sign %+d: read as" % q, x, 1, 1e-6)
        line("   at the distance", d, 16, 1e-9)
    y = [1.002 + 0.3 * (14 / x) ** 10 for x in (16, 20, 24, 28)]
    line(
        "a made tail in four boxes: its limit",
        record85.limit([16, 20, 24, 28], y, 14),
        1.002,
        1e-6,
    )
    a, b = record85.draw(5), record85.draw(6)
    same("another integer draws other settings", any(a[k] == b[k] for k in a), False)
    same("the same integer the same", a == record85.draw(5), True)


def main():
    js = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
    record85.pinned()
    for part in (cube_of_maxwell, starts, faces, deceive, leaves, made_records):
        try:
            part()
        except Exception as e:
            same("%s ends" % part.__name__, repr(e), "")
    bad = sum(not x["ok"] for x in LINES)
    print("%d lines, %d fail" % (len(LINES), bad))
    if js:
        with open(js, "w") as f:
            json.dump(dict(lines=LINES), f, indent=1)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
