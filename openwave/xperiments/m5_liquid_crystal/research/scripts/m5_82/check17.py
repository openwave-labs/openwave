#!/usr/bin/env python3
"""check17.py [--json FILE]     the programs against other routes to the same numbers, one minute

energies   the five terms of a random field: eq17.c against numpy with 3x3 matrices, written here
forces     the work of the forces on random velocities against the change of the energy
gauge      the energies after the frame of every site is turned at random
gauss      Gauss's law after a run without friction, against its size before it was imposed
degree     director fields of known degree 0, 1, 2, 3 on closed surfaces
points     vacuum, one charge, two equal and two opposite charges: 0, 1, 2, 2 points
outside    the energy of a charge outside a cube against its closed form
virial     Derrick's identity, which nothing in the radial equations imposes: ball and line
two_body   two charges without delay and radiation against the closed form of the motion
Exit code 0 only if every line is a PASS.
"""

import json
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

import eq17
import radial17
import two_body17
from eq17 import Box, charge, pair, rad

OUT = []


def say(what, x, tol):
    ok = bool(np.isfinite(x) and x <= tol)
    OUT.append(dict(row="check", what=what, value=float(x), bar=tol, ok=ok))
    print("%s  %s: %.1e (at most %.0e)" % ("PASS" if ok else "FAIL", what, x, tol), flush=True)


def matrix(q):
    M = np.zeros(q.shape[:-1] + (3, 3))
    for k, (i, j) in enumerate(((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))):
        M[..., i, j] = M[..., j, i] = q[..., k]
    return M


def six(M):
    return np.stack(
        [M[..., i, j] for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))], -1
    )


def rotation(u):
    w, v = u[..., 0], u[..., 1:]
    X = np.zeros(u.shape[:-1] + (3, 3))
    X[..., 0, 1], X[..., 0, 2], X[..., 1, 2] = -v[..., 2], v[..., 1], -v[..., 0]
    X -= np.swapaxes(X, -1, -2)
    return np.eye(3) + 2 * w[..., None, None] * X + 2 * X @ X


def random_box(seed=1, n=(5, 4, 6), h=0.5):
    r = np.random.default_rng(seed)
    b = Box(h, np.array(n) * h)
    b.Q[:] = r.normal(size=b.Q.shape) * 0.4
    b.Q[..., 2] = -b.Q[..., 0] - b.Q[..., 1]
    b.u[:] = r.normal(size=b.u.shape) * 0.12  # plaquettes stay under half a turn
    b.u[..., 0] = 1
    b.u /= np.sqrt((b.u**2).sum(-1))[..., None]
    lib = eq17.lib()
    lib.kick.argtypes = [eq17.P] * 4 + [eq17.ct.c_double]
    lib.drift.argtypes = [eq17.P] * 4 + [eq17.ct.c_double]
    lib.gauss.argtypes = [eq17.P] * 5
    lib.kick(b.Q, b.u, b.V, b.E, 1.0)  # what moves: inner sites, links with an end inside
    V, E = b.V != 0, b.E != 0
    b.V[:] = r.normal(size=b.V.shape)
    b.V[..., 2] = -b.V[..., 0] - b.V[..., 1]
    b.V *= V.any(-1)[..., None]
    b.E[:] = r.normal(size=b.E.shape) * E
    return b, r


def by_hand(b):
    """the energies of the lattice from their definition"""
    h, Q, R = b.h, matrix(b.Q), rotation(b.u)
    on = lambda F, d: np.roll(F, -1, axis=d)
    cut = (slice(None, -1),) * 3
    tr = lambda M: np.trace(M, axis1=-2, axis2=-1)
    T = lambda M: np.swapaxes(M, -1, -2)
    o = np.zeros(5)
    for d in range(3):
        D = R[..., d, :, :] @ on(Q, d) @ T(R[..., d, :, :]) - Q
        o[1] += b.k * h * tr(D @ T(D))[cut].sum()
        for e in range(d + 1, 3):
            P = R[..., d, :, :] @ on(R[..., e, :, :], d) @ T(on(R[..., d, :, :], e))
            P = P @ T(R[..., e, :, :])
            half = np.sqrt(np.clip((1 + tr(P)) / 4, 0, None))  # cosine of half the angle
            o[0] += 16 / h * (1 - half)[cut].sum()
        W = np.zeros(b.sh + (3, 3))
        for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            W[..., i, j], W[..., j, i] = -b.E[..., d, k], b.E[..., d, k]
        o[3] += h**3 * tr(W @ T(W))[cut].sum()
    U = tr(Q @ Q) ** 2 / 4 - 2 / 3 * tr(Q @ Q @ Q) + 1 / 27
    V = matrix(b.V)
    o[2] = h**3 * U[cut].sum()
    o[4] = b.k * h**3 * tr(V @ V)[cut].sum()
    return o


def fields():
    b, r = random_box()
    e = b.en()
    say(
        "energies: largest relative difference of the five terms",
        np.abs(by_hand(b) / e - 1).max(),
        1e-10,
    )
    lib, x = eq17.lib(), 1e-4
    keep = [a.copy() for a in (b.Q, b.u, b.V, b.E)]

    def after(step, x):
        for a, k in zip((b.Q, b.u, b.V, b.E), keep):
            a[:] = k
        step(b.Q, b.u, b.V, b.E, x)
        return b.en()

    moved = (after(lib.drift, x)[:3].sum() - after(lib.drift, -x)[:3].sum()) / (2 * x)
    pushed = (after(lib.kick, x)[3:].sum() - after(lib.kick, -x)[3:].sum()) / (2 * x)
    after(lib.drift, 0.0)
    say(
        "forces: their work + the change of the energy, over the latter",
        abs(pushed / moved + 1),
        1e-6,
    )
    g = r.normal(size=b.sh + (4,))
    g /= np.sqrt((g**2).sum(-1))[..., None]
    G = rotation(g)
    b.Q[:] = six(G @ matrix(b.Q) @ np.swapaxes(G, -1, -2))
    b.V[:] = six(G @ matrix(b.V) @ np.swapaxes(G, -1, -2))
    b.E[:] = np.einsum("...ab,...db->...da", G, b.E)
    minus = g * np.array([1, -1, -1, -1])
    for d in range(3):
        b.u[..., d, :] = eq17.qm(eq17.qm(g, b.u[..., d, :]), np.roll(minus, -1, axis=d))
    say("gauge: largest relative change of the five terms", np.abs(b.en() / e - 1).max(), 1e-10)


def gauss():
    b = Box(0.5, 6.0)
    charge(b)
    r = np.random.default_rng(2)
    w = np.exp(-((rad(b.X) / 2.0) ** 2))
    b.V[:] = 0.3 * r.normal(size=b.V.shape) * w[..., None]
    b.V[..., 2] = -b.V[..., 0] - b.V[..., 1]
    b.E[:] = 0.3 * r.normal(size=b.E.shape) * w[..., None, None]
    b.zero(b.V)
    b.zero(b.E)
    G = np.zeros(b.sh + (3,))
    rms = lambda: float(np.sqrt((G**2).mean()))
    eq17.lib().gauss(b.Q, b.u, b.V, b.E, G)
    g0 = rms()
    b.gauss(1e-10)
    b.go(3.0, dt=0.1)
    eq17.lib().gauss(b.Q, b.u, b.V, b.E, G)
    say("gauss: the law after 3 a/c, over its size before it was imposed", rms() / g0, 1e-7)


def degrees():
    bad = 0
    for h in (0.4, 0.5):
        b = Box(h, 5.0)
        x, y, z = np.moveaxis(b.X - np.array([0.13, -0.08, 0.21]), -1, 0)
        r, f = np.sqrt(x * x + y * y + z * z), np.arctan2(y, x)
        for k in (0, 1, 2, 3):
            s = np.hypot(x, y) / r
            n = np.stack([s * np.cos(k * f), s * np.sin(k * f), z / r], -1)
            b.Q[:] = eq17.six(n, n) - eq17.ONE / 3
            bad += sum(a != str(k) for a in b.read([0, 1, 2, 3]))
    say("degree: wrong readings of 32", bad, 0)
    n = []
    for q in (None, 0, 1, -1):
        b = Box(0.5, 9.0)
        if q is None:
            b.Q[:] = np.array([-1, -1, 2, 0, 0, 0]) / 3
        elif q == 0:
            charge(b, (0.3, 0.1, -0.2))
        else:
            pair(b, 8.0, q, (1, 2, 2))
        n.append(b.points()[0])
    say(
        "points: wrong counts of 4 (found %s)" % n, sum(a != w for a, w in zip(n, (0, 1, 2, 2))), 0
    )


def outer():
    # the integral of r^-4 outside |x_i| < L is 24/L times the integral of (1+x^2+y^2)^-2 over
    # the unit square, which is atan(1/sqrt 2)/sqrt 2
    exact = 2 * 24 * np.arctan(np.sqrt(0.5)) / np.sqrt(2) / 7.0
    say(
        "outside: a cube of half width 7 a",
        abs(eq17.outside([[0, 0, 0]], [1], [7.0] * 3) / exact - 1),
        1e-6,
    )


def radial():
    for name, f in (("ball", radial17.ball), ("line", radial17.line)):
        say("virial: %s, over its energy" % name, abs(f(0.35)[0]["virial"]), 2e-4)


def bodies():
    # from rest: t = sqrt(M D0^3 / 4K) (sqrt(y(y-1)) + ln(sqrt y + sqrt(y-1))), y = D/D0
    M, D0 = 4e4, 10.0
    y = np.array([1.5, 2.0, 3.0])
    t = np.sqrt(M * D0**3 / (4 * two_body17.K))
    t = t * (np.sqrt(y * (y - 1)) + np.log(np.sqrt(y) + np.sqrt(y - 1)))
    D = two_body17.two(D0, 1, t, M=M, rr=False, ret=False, dt=0.5)[0]
    say("two_body: distance, largest relative difference", np.abs(D / (y * D0) - 1).max(), 1e-3)


def main():
    arg = sys.argv[1:]
    if arg and not (len(arg) == 2 and arg[0] == "--json"):
        sys.exit(__doc__)
    for f in (fields, gauss, degrees, outer, radial, bodies):
        f()
    good = sum(o["ok"] for o in OUT)
    print("check17: %d passed, %d failed" % (good, len(OUT) - good))
    if arg:
        with open(arg[1], "w") as f:
            json.dump(dict(lines=OUT), f, indent=1)
    return 0 if good == len(OUT) else 1


if __name__ == "__main__":
    sys.exit(main())
