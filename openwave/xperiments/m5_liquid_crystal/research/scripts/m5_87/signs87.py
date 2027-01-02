#!/usr/bin/env python3
"""signs87.py - runs of signs87.c, and the sign of a full turn read on the states that come out

  histories(**keys)  free signs in a box of L^4 cells with `waves` waves of `kind`, from a start, for `sweeps` sweeps
  turn(L, s)         the sixteen waves of lowest energy in given signs: do they have a spin, and what does a turn by
                     2 pi do to them

The reading (turn) is for kind '-'.  H = -iD.  A small twist exp(i t) of the steps in direction m changes H by t V_m.
Between the sixteen lowest waves V_m is a matrix of sixteen rows, and divided by its own size it is G_m.  If these waves
are those of a moving body with half a turn, the four G_m obey G_m G_n + G_n G_m = 2 delta_mn.  The sixteen matrices that
commute best with the four turn the copies of the wave among themselves; the G_m averaged over them are Dirac's.  Then
S_3 = -i/4 [G_1, G_2] and so on are the turns of the spin alone, and R = exp(2 pi i S_3) is a full turn.  Nothing is
fitted, and for signs without order none of these sentences holds: `algebra` says by how much."""

import ctypes
import itertools
import os
import subprocess
import tempfile

import numpy as np
from scipy.linalg import eigh, expm

HERE = os.path.dirname(os.path.abspath(__file__))
KEYS = dict(L=4, waves=6, kind="-", start="random", sweeps=300, seed=1, mass2=0.01, every=10, keep=4)
_lib = None


def lib():
    global _lib
    if _lib is None:
        so = os.path.join(tempfile.mkdtemp(), "signs87.so")
        src = os.environ.get("SIGNS87_C", os.path.join(HERE, "signs87.c"))
        subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math", "-fno-finite-math-only", "-shared", "-fPIC", src, "-o", so, "-lm"], check=True)
        _lib = ctypes.CDLL(so)
        p, i, d = ctypes.c_void_p, ctypes.c_int, ctypes.c_double
        _lib.sweep_minus.argtypes = [p, i, p, p, p, p, p, p, p, i, d, p]
        _lib.sweep_plus.argtypes = [p, i, p, p, p, p, p, p, i, d, p]
    return _lib


def ptr(a):
    return a.ctypes.data_as(ctypes.c_void_p)


def count(n=48):
    """families of sixteen at which signs in order and signs at random weigh the same (section 3 of the plan)"""
    k = 2 * np.pi * (np.arange(n) + 0.5) / n
    two = np.add.outer(np.cos(k), np.cos(k)).ravel()
    order = np.mean([np.log(8 - 2 * (x + two)).mean() for x in two])
    tree = 7 * np.log(7) - 6 * np.log(8)
    return order, tree, 3 * np.log(2) / (order - tree)


class Box:
    """cells, links 4 x + m, faces and the blocks of the two kinds of waves"""

    def __init__(self, L):
        V = L ** 4
        x = np.arange(V)
        self.L, self.V = L, V
        self.q = np.stack([x // L ** m % L for m in range(4)], 1)
        self.up = np.stack([x + ((self.q[:, m] + 1) % L - self.q[:, m]) * L ** m for m in range(4)], 1)
        self.par = self.q.sum(1) % 2
        self.faces = np.array([[4 * a + m, 4 * self.up[a, m] + k, 4 * self.up[a, k] + m, 4 * a + k] for a in range(V) for m in range(4) for k in range(m + 1, 4)])
        own = [[] for _ in range(4 * V)]
        for i, f in enumerate(self.faces):
            for l in f:
                own[l].append(i)
        self.fb = np.array(own, np.int32)
        self.x, self.y = np.repeat(x, 4).astype(np.int32), self.up.ravel().astype(np.int32)
        ix = np.empty(V, int)
        ix[self.par == 0] = np.arange(V // 2)
        ix[self.par == 1] = np.arange(V // 2)
        even = self.par[self.x] == 0
        self.e = ix[np.where(even, self.x, self.y)].astype(np.int32)
        self.o = ix[np.where(even, self.y, self.x)].astype(np.int32)
        self.c = 0.5 * np.where(even, 1.0, -1.0)

    def face(self, s):
        return np.ascontiguousarray(np.prod(s[self.faces], axis=1).astype(np.int8))

    def T(self, s):
        a = np.zeros((self.V // 2, self.V // 2))
        np.add.at(a, (self.e, self.o), self.c * s)
        return a

    def D(self, s):
        a = np.zeros((self.V, self.V))
        np.add.at(a, (self.x, self.y), 0.5 * s)
        return a - a.T

    def K(self, s, mass2):
        a = np.zeros((self.V, self.V))
        np.add.at(a, (self.x, self.y), -1.0 * s)
        return a + a.T + (mass2 + 8) * np.eye(self.V)

    def half(self):
        """signs with -1 round every face: the steps of a wave with half a turn (Kogut and Susskind)"""
        k = np.cumsum(np.c_[np.zeros(self.V, int), self.q[:, :3]], axis=1) % 2
        return np.where(k == 1, -1, 1).ravel().astype(np.int8)

    def wall(self, m, where=0):
        return 4 * np.flatnonzero(self.q[:, m] == where) + m


def start(b, name, rng):
    if name == "random":
        return rng.choice([-1, 1], 4 * b.V).astype(np.int8)
    s = b.half() if name == "half" else np.ones(4 * b.V, np.int8)  # "none": +1 round every face, no half turn anywhere
    s[b.wall(3)] *= -1  # the wave is opposite after one way through the box in the last direction, so that no wave has energy zero
    return np.ascontiguousarray(s)


def histories(**kw):
    k = dict(KEYS, **kw)
    b, C, W = Box(k["L"]), lib(), float(k["waves"])
    rng = np.random.default_rng([870, k["seed"], k["L"], k["waves"], ord(k["kind"]), len(k["start"])])
    C.seed(ctypes.c_uint64(int(rng.integers(1, 2 ** 62))))
    nl, minus = 4 * b.V, k["kind"] == "-"
    mat = (lambda u: b.T(u)) if minus else (lambda u: b.K(u, k["mass2"]))
    P = 2 * W if minus else -W  # weight exp(P ln|det|)
    while True:  # signs with a wave of energy zero have no weight: draw again
        s = np.ascontiguousarray(start(b, k["start"], rng))
        l0 = np.linalg.slogdet(mat(s))[1]
        if l0 > -1e3:
            break
    F = b.face(s)
    faces, taken, off, states = [float(F.mean())], 0, 0.0, []
    for it in range(1, k["sweeps"] + 1):
        G = np.ascontiguousarray(np.linalg.inv(mat(s)))
        d, order = ctypes.c_double(0), rng.permutation(nl).astype(np.int32)
        if minus:
            taken += C.sweep_minus(ptr(G), b.V // 2, ptr(s), ptr(b.e), ptr(b.o), ptr(b.c), ptr(F), ptr(b.fb), ptr(order), nl, W, ctypes.byref(d))
        else:
            taken += C.sweep_plus(ptr(G), b.V, ptr(s), ptr(b.x), ptr(b.y), ptr(F), ptr(b.fb), ptr(order), nl, W, ctypes.byref(d))
        l1 = np.linalg.slogdet(mat(s))[1]
        off = max(off, abs(l1 - l0 - d.value))
        l0 = l1
        for m in range(4):  # the sign of the box
            w = b.wall(m, int(rng.integers(b.L)))
            s[w] *= -1
            l2 = np.linalg.slogdet(mat(s))[1]
            if np.log(rng.random()) < P * (l2 - l0):
                l0 = l2
            else:
                s[w] *= -1
        faces.append(float(F.mean()))
        if it > k["sweeps"] - k["keep"] * k["every"] and (k["sweeps"] - it) % k["every"] == 0:
            states.append(s.copy())
    return dict(keys=k, face=faces, taken=taken / nl / k["sweeps"], off=off, last=float(b.face(s).mean()), states=["".join("+" if x > 0 else "-" for x in u) for u in states])


def white(G):
    g = np.array([[np.trace(a @ b) / len(a) for b in G] for a in G])
    w, u = np.linalg.eigh(g)
    r = (u * w ** -0.5) @ u.T
    return [sum(r[i, j] * G[j] for j in range(4)) for i in range(4)]


def turn(b, s, n=16):
    """the sixteen lowest waves of H = -iD in the signs s, in the box signs in which they can be at rest"""
    even, best = b.par == 0, None
    for box in itertools.product((1, -1), repeat=4):
        u = s.copy()
        for m in range(4):
            if box[m] < 0:
                u[b.wall(m)] *= -1
        K = b.D(u)[np.ix_(even, ~even)]
        w, E = eigh(K @ K.T, subset_by_index=[0, n // 2])
        if best is None or w[: n // 2].mean() < best[0]:
            best = (w[: n // 2].mean(), u, E[:, : n // 2], eigh(K.T @ K, subset_by_index=[0, n // 2 - 1])[1], w, box)
    low, u, E, O, w, box = best
    B = np.zeros((b.V, n))
    B[np.ix_(even, np.arange(n // 2))] = E
    B[np.ix_(~even, np.arange(n // 2, n))] = O
    G = []
    for m in range(4):  # d(-i D)/dt = A + A^T
        A = np.zeros((b.V, b.V))
        A[np.arange(b.V), b.up[:, m]] = 0.5 * u[4 * np.arange(b.V) + m]
        M = B.T @ ((A + A.T) @ B)
        G.append(M / (np.linalg.norm(M) / np.sqrt(n)))
    I = np.eye(n)
    algebra = np.sqrt(np.mean([np.linalg.norm(G[i] @ G[j] + G[j] @ G[i] - 2 * (i == j) * I) ** 2 / (4 * n) for i in range(4) for j in range(4)]))
    G = white(G)
    C = [np.kron(I, g) - np.kron(g.T, I) for g in G]
    v, X = np.linalg.eigh(sum(c.T @ c for c in C))
    Q = [X[:, i].reshape(n, n, order="F") for i in range(16)]  # what commutes best with the four
    w2, y = np.linalg.eigh(sum(a @ a.T for a in Q))
    r = (y * w2 ** -0.5) @ y.T
    G = white([(lambda z: (z + z.T) / 2)(r @ sum(a @ g @ a.T for a in Q) @ r) for g in G])
    S = [-0.25j * (G[i] @ G[j] - G[j] @ G[i]) for i, j in ((1, 2), (2, 0), (0, 1))]
    R = expm(2j * np.pi * S[2])
    spin2 = np.linalg.eigvalsh(sum(z @ z for z in S))
    return dict(box=box, low=float(low), next=float(w[n // 2]), algebra=float(algebra), spin2=float(spin2.mean()), spin2_min=float(spin2.min()), spin2_max=float(spin2.max()),
                full_turn=float(np.trace(R).real / n), off=float(np.linalg.norm(R + I) / np.sqrt(n)), closed=float(v[15]), beyond=float(v[16]))


def signs(text):
    return np.array([1 if c == "+" else -1 for c in text], np.int8)


if __name__ == "__main__":
    import sys, time
    kw = dict(a.split("=") for a in sys.argv[1:])
    kw = {a: type(KEYS[a])(v) for a, v in kw.items()}
    t = time.time()
    r = histories(**kw)
    b = Box(r["keys"]["L"])
    f = r["face"]
    n = len(f)
    print(r["keys"])
    print("mean sign round a face:", " ".join("%.3f" % x for x in f[:: max(1, n // 20)]), "| last third %.4f | taken %.3f | off %.1e | %.0f s" % (np.mean(f[2 * n // 3:]), r["taken"], r["off"], time.time() - t))
    for u in r["states"]:
        q = turn(b, signs(u))
        print("  ".join("%s %s" % (a, q[a] if isinstance(q[a], tuple) else "%.4f" % q[a]) for a in q))
