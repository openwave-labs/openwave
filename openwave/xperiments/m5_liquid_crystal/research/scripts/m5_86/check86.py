#!/usr/bin/env python3
"""check86.py [--json FILE]   the programs of M5.86 against other routes to the same numbers

The reader of half-turn lines on fields whose lines are known, and with all frames turned at random;
the energy and the forces of the vector field; that the control has the numbers of the action; the
starts. One minute on two cores. Exit code 1 if a line fails.
"""

import json
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "m5_82")]
os.environ.setdefault("OMP_NUM_THREADS", str(min(os.cpu_count() or 2, 8)))

import numpy as np

import polar86
import quench86
import record86
import rows17
from eq17 import ONE, Box, six, sol_line, uni

LINES = []
RNG = np.random.default_rng(7)


def line(what, x, want, tol):
    ok = bool(np.isfinite(x) and abs(x - want) <= tol)
    LINES.append(dict(what=what, value=float(x), wanted=float(want), bar=tol, ok=ok))
    print(
        "%s  %s: %.6g (%.6g +- %.2g)" % ("PASS" if ok else "FAIL", what, x, want, tol), flush=True
    )


def same(what, x, want):
    LINES.append(dict(what=what, value=str(x), wanted=str(want), ok=x == want))
    print("%s  %s: %s" % ("PASS" if x == want else "FAIL", what, x), flush=True)


def quaternions(shape):
    q = RNG.normal(size=shape + (4,))
    return q / np.sqrt((q * q).sum(-1, keepdims=True))


def matrix(u):
    return np.stack(
        [quench86.carry(u, np.broadcast_to(e, u.shape[:-1] + (3,))) for e in np.eye(3)], -1
    )


def turned(b):
    """the same state of a box with the frame of every site turned at random"""
    c = Box(b.h, b.L)
    g = quaternions(b.sh)
    G = matrix(g)
    q = b.Q
    M = np.stack([q[..., [0, 3, 4]], q[..., [3, 1, 5]], q[..., [4, 5, 2]]], -2)
    M = np.einsum("...ij,...jk,...lk->...il", G, M, G)
    c.Q[:] = M[..., [0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]
    for d in range(3):
        c.u[..., d, :] = polar86.qm(g, polar86.qm(b.u[..., d, :], polar86.back(np.roll(g, -1, d))))
    return c


def known_lines():
    b = Box(0.5, 7)
    _, q1, q2, _ = sol_line()
    x, y = b.X[..., 0] - 0.1, b.X[..., 1] + 0.15
    f, r, o = np.arctan2(y, x) / 2, np.hypot(x, y), 0 * x
    e, g, z = (
        np.stack(v, -1)
        for v in ((np.cos(f), np.sin(f), o), (-np.sin(f), np.cos(f), o), (o, o, o + 1))
    )
    A, B = q1(r)[..., None], q2(r)[..., None]
    b.Q[:] = A * six(e, e) + B * six(g, g) - (A + B) * six(z, z)
    X, N = quench86.lines(b)
    X = X * b.h - np.array(b.L)
    same("a straight half-turn line: one pierced face in each layer", len(X), b.sh[2] - 5)
    line("   and at its place, farthest", np.hypot(X[:, 0] - 0.1, X[:, 1] + 0.15).max(), 0, 0.5)
    v = quench86.lengths(*quench86.lines(b), b.h)
    line("   its length, of 24 cells", v[1], 12, 0.05)
    c = turned(b)
    same("   the same with all frames turned at random", len(quench86.lines(c)[0]), len(X))
    line("   and the same energy", c.en()[:3].sum() / b.en()[:3].sum(), 1, 1e-9)
    f = 2 * f
    n = np.stack([np.cos(f), np.sin(f), o], -1)
    b.Q[:] = np.minimum(r, 1)[..., None] * (six(n, n) - ONE / 3)
    X = quench86.lines(b)[0]
    k = [int((np.abs(X[:, 2] - z) < 1e-9).sum()) % 2 for z in np.unique(X[:, 2])]
    same("a line round which the axis makes a whole turn: an even number in each layer", sum(k), 0)
    for a in (3.0, 4.5):
        rows17.ring(b, a)
        v = quench86.lengths(*quench86.lines(b), b.h)
        line(
            "a ring of %.1f a: its length over that of the circle" % a,
            v[1] / (2 * np.pi * a),
            1,
            0.03,
        )
    slope = np.array([1.0, 2, 3]) / np.sqrt(14)
    x = np.arange(0, 20, 0.002)[:, None] * slope
    d = np.argwhere(np.diff(np.floor(x), axis=0) > 0)
    v = quench86.lengths(x[d[:, 0]], d[:, 1], 0.5)
    line("a made line along (1,2,3), 20 cells long: its length", v[1], 10, 0.25)
    rows17.charge(b, [0.1, 0.1, 0.1])
    v = quench86.lengths(*quench86.lines(b), b.h)
    same("a charge: a spot, and no line", (0 < v[0] < 3, v[1]), (True, 0.0))
    b.start(
        lambda X: 0 * X + np.array([0.3, 0.5, 0.8]),
        uni(lambda X: 1 + 0 * X[..., 0]),
        lambda X: 0 * X[..., 0],
    )
    same("one axis everywhere: none", len(quench86.lines(b)[0]), 0)


def vector_field():
    n, h = 5, 0.5
    f = RNG.normal(size=(n, n, n, 3))
    u = quaternions((n, n, n, 3))
    E, G, T = polar86.forces(f, u, h)
    e, bad = 1e-5, [0.0, 0.0]
    for _ in range(4):
        a = RNG.normal(size=f.shape)
        g = [sum(polar86.forces(f + s * e * a, u, h)[0]) for s in (1, -1)]
        bad[0] = max(bad[0], abs((g[0] - g[1]) / 2 / e / -(G * a).sum() - 1))
        a = RNG.normal(size=T.shape)
        g = [
            sum(polar86.forces(f, polar86.qm(polar86.small(s * e * a), u), h)[0]) for s in (1, -1)
        ]
        bad[1] = max(bad[1], abs((g[0] - g[1]) / 2 / e / -(T * a).sum() - 1))
    line("vector field: force on the field against its energy", bad[0], 0, 1e-6)
    line("   force on the links against its energy", bad[1], 0, 1e-6)
    g = quaternions((n, n, n))
    v = np.stack(
        [
            polar86.qm(g, polar86.qm(u[..., d, :], polar86.back(np.roll(g, -1, d))))
            for d in range(3)
        ],
        -2,
    )
    F = polar86.forces(quench86.carry(g, f), v, h)[0]
    line("   the same energy with all frames turned at random", sum(F) / sum(E), 1, 1e-12)


def same_numbers():
    """a smooth state of the action with |f| = 1, put into both programs: the first two energies agree"""
    b = Box(0.25, 6)
    s = np.exp(-(b.X**2).sum(-1) / 5)[..., None]
    n = np.array([0.0, 0, 1]) + s * np.stack(
        [b.X[..., 1], -0.5 * b.X[..., 2], 0.4 * b.X[..., 0]], -1
    )
    n /= np.sqrt((n**2).sum(-1, keepdims=True))
    b.Q[:] = six(n, n) - ONE / 3
    A = s[..., None] * np.stack([0.5 * n, np.roll(b.X, 1, -1) * 0.3, 0.2 * b.X], -2)
    b.u[:] = polar86.small(b.h * A)
    E = b.en()[:3]
    P = polar86.forces(n, b.u, b.h)[0]
    line("control and action on one smooth state: curvature", P[0] / E[0], 1, 0.02)
    line("   stiffness", P[1] / E[1], 1, 0.02)
    # the length: Q = s (n n - 1/3) and f = s n near s = 1: mass^2 = curvature of U over stiffness
    d = 1e-3
    U = lambda s: s**4 / 9 - 4 * s**3 / 27 + 1 / 27
    V = lambda s: polar86.LA * (s * s - 1) ** 2
    second = lambda f: (f(1 + d) - 2 * f(1) + f(1 - d)) / d**2
    m = second(U) / (2 * 0.35 * 2 / 3), second(V) / (2 * polar86.K)
    line("   mass of the length, squared", m[1] / m[0], 1, 1e-3)


def starts():
    b = Box(0.5, 6)
    quench86.disorder(b, 5, "signed")
    w = b.axes()[0]
    line(
        "signed start: the smaller two lengths are equal, off by",
        (w[..., 1] - w[..., 0]).max(),
        0,
        1e-9,
    )
    a = b.Q.copy()
    quench86.disorder(b, 5, "tensor")
    line("start without a sign: mean square of Q over 2/3", mean_square(b), 1, 0.3)
    same("   the two starts differ", bool(np.abs(a - b.Q).max() > 0.1), True)
    a = b.Q.copy()
    quench86.disorder(b, 6, "tensor")
    same("   and another number another start", bool(np.abs(a - b.Q).max() > 0.1), True)
    same("the integer draws the disorder", record86.jobs(5) == record86.jobs(5), True)
    s = [{x[1]["seed"] for x in record86.jobs(i).values()} for i in (5, 6)]
    same(
        "   another integer another one, and no two runs the same",
        (len(s[0]), len(s[0] & s[1])),
        (14, 0),
    )


def mean_square(b):
    q = b.Q[1:-1, 1:-1, 1:-1]
    return float(((q[..., :3] ** 2).sum(-1) + 2 * (q[..., 3:] ** 2).sum(-1)).mean() * 1.5)


def main():
    js = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
    record86.pinned()
    for part in (known_lines, vector_field, same_numbers, starts):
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
