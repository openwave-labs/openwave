#!/usr/bin/env python3
"""check87.py - the programs of plan M5.87 against other routes to the same numbers (about two minutes)

Small boxes of 2^4 cells have two links between neighbours and 64 signs. There sums over random signs can be made
directly, and compared with what is known (the dimer coverings of the four-dimensional cube) and with the steps."""

import ctypes
import itertools
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

import signs87 as S

BAD = 0


def line(what, ok, note):
    global BAD
    BAD += not ok
    print("%s  %s: %s" % ("PASS" if ok else "FAIL", what, note), flush=True)


def coverings():
    """dimer coverings of the cube of sixteen corners, each pair of neighbours joined once"""
    from functools import lru_cache

    @lru_cache(None)
    def n(free):
        if not free:
            return 1
        i = min(free)
        return sum(n(free - {i, i ^ (1 << m)}) for m in range(4) if i ^ (1 << m) in free)

    return n(frozenset(range(16)))


def main():
    rng = np.random.default_rng(87)
    b2, b4, b6 = S.Box(2), S.Box(4), S.Box(6)

    # the matrix of the waves: the mean of (det T)^2 over all signs counts the dimer coverings
    n = coverings()
    d2, F, rs = [], [], []
    for _ in range(200000):
        s = rng.choice([-1, 1], 64).astype(np.int8)
        rs.append(s)
        d2.append(np.linalg.det(b2.T(s)) ** 2)
        F.append(np.prod(s[b2.faces], axis=1).mean())
    d2, F = np.array(d2), np.array(F)
    want = n * (2 * 0.25) ** 8  # two links for each pair, each with weight 1/4
    err = d2.std() / len(d2) ** 0.5
    line("mean of (det T)^2 over all signs, 2^4 cells", abs(d2.mean() - want) < 4 * err, "%.4f +- %.4f; %d coverings give %.4f" % (d2.mean(), err, n, want))

    # the steps: mean sign of a face in the sum with one wave against the direct sum, and with two waves against the
    # states of the sum with one, each with the weight of the second wave
    def chain(W, **k):
        R = [S.histories(L=2, waves=W, sweeps=4000, seed=r, **k) for r in range(6)]
        return [np.array(r["face"][200:]) for r in R], [r["states"] for r in R]

    def ratio(w, f, n=60):
        x = [(a.sum(), b.sum()) for a, b in zip(np.array_split(w * f, n), np.array_split(w, n))]
        J = np.array([(sum(a for a, _ in x) - p) / (sum(b for _, b in x) - q) for p, q in x])
        return (w * f).sum() / w.sum(), np.sqrt((n - 1) / n * ((J - J.mean()) ** 2).sum())

    f1, st = chain(1, every=1, keep=3800)
    f2, _ = chain(2, keep=0)
    m1, m2 = ratio(np.ones(sum(map(len, f1))), np.concatenate(f1)), ratio(np.ones(sum(map(len, f2))), np.concatenate(f2))
    direct = ratio(d2, F)
    s1 = [S.signs(u) for r in st for u in r]
    second = ratio(np.array([np.linalg.det(b2.T(u)) ** 2 for u in s1]), np.array([b2.face(u).mean() for u in s1]))
    for what, x, y in (("one wave, steps and direct sum", m1, direct), ("two waves, steps and the sum with one weighed again", m2, second)):
        line("mean sign of a face, 2^4 cells, " + what, abs(x[0] - y[0]) < 4 * np.hypot(x[1], y[1]), "%.4f +- %.4f and %.4f +- %.4f" % (x + y))

    # the change of the determinant and of the inverse, kept over a sweep, for both kinds
    for kind in "-+":
        r = S.histories(L=4, waves=3, kind=kind, sweeps=5, seed=3, keep=0)
        line("determinant kept over a sweep, kind %s" % kind, r["off"] < 1e-8 and r["taken"] > 0.05, "off by %.1e, %.2f of the steps taken" % (r["off"], r["taken"]))

        line("faces kept over a sweep, kind %s" % kind, abs(r["last"] - r["face"][-1]) < 1e-12, "%.6f and %.6f" % (r["face"][-1], r["last"]))

    # kind +, 2^4 cells: the steps against the direct sum
    kp = np.array([np.linalg.slogdet(b2.K(u, 0.5))[1] for u in rs[:40000]])
    w = np.exp(-8 * (kp - kp.max()))
    x = ratio(w, F[:40000])
    f = np.concatenate([S.histories(L=2, waves=8, kind="+", mass2=0.5, sweeps=1500, seed=r, keep=0)["face"][200:] for r in range(4)])
    y = ratio(np.ones(len(f)), f)
    line("mean sign of a face, 2^4 cells, kind +, steps and direct sum", abs(x[0] - y[0]) < 4 * np.hypot(x[1], y[1]) and min(x[0] / x[1], y[0] / y[1]) > 5, "%.4f +- %.4f and %.4f +- %.4f" % (y + x))

    # the matrices of both kinds
    s = S.start(b4, "random", rng)
    K = b4.K(s, 0.01)
    line("kind +: steps forth and back alike, all levels above zero", np.allclose(K, K.T) and np.linalg.eigvalsh(K)[0] > 0, "lowest %.4f" % np.linalg.eigvalsh(K)[0])
    D = b4.D(s)
    a, c = np.linalg.slogdet(D)[1], 2 * np.linalg.slogdet(b4.T(s))[1]
    line("kind -: det D = (det T)^2", np.allclose(D, -D.T) and abs(a - c) < 1e-9, "%.6f and %.6f" % (a, c))

    # the reading: signs with half a turn everywhere, and without any
    for b in (b4, b6):
        t = S.turn(b, S.start(b, "half", rng))
        line("full turn in perfect order, %d cells" % b.L, abs(t["full_turn"] + 1) < 1e-9 and abs(t["spin2"] - 0.75) < 1e-9 and t["algebra"] < 1e-9, "%.6f, S^2 %.6f" % (t["full_turn"], t["spin2"]))
    t, u = S.turn(b6, S.start(b6, "half", rng)), S.turn(b6, S.start(b6, "none", rng))
    line("sixteen lowest waves stand apart in order only", t["next"] - t["low"] > 0.5 and u["next"] < 1e-9, "the next level lies %.3f above them, without any half turn %.3f" % (t["next"] - t["low"], u["next"] - u["low"]))
    # a change of the sign of the wave in each cell changes no face and no reading
    s = S.start(b6, "half", rng)
    z = rng.choice([-1, 1], b6.V)
    u = (s * z[b6.x] * z[b6.y]).astype(np.int8)
    for l in rng.integers(0, 4 * b6.V, 40):
        u[l] *= -1
        s[l] *= -1
    p, q = S.turn(b6, s), S.turn(b6, u)
    line("the sign of the wave in a cell is free", (b6.face(s) == b6.face(u)).all() and abs(p["full_turn"] - q["full_turn"]) < 1e-6 and abs(p["low"] - q["low"]) < 1e-9, "full turn %.6f and %.6f with forty signs changed" % (p["full_turn"], q["full_turn"]))

    # the count of families
    order, tree, N = S.count()
    line("the count", abs(N - 2.432) < 0.002 and abs(order - 1.99970764) < 1e-6, "3 ln 2 / (%.6f - %.6f) = %.3f families" % (order, tree, N))
    print("%d lines outside" % BAD)
    return BAD


if __name__ == "__main__":
    sys.exit(main() > 0)
