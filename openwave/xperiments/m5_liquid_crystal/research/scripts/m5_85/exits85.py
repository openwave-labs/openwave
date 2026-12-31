"""A charge let go near a free face, and a reader of closed surfaces that says why it cannot read one.

0, 1, ..  the whole degree of the surface
C         cut by the core: one melted region in the whole box, one spot of it on the surface, and round
          the spot the axis can be given a sign. Round a half-turn line it cannot
B         blind: anything else (two regions, two spots, a line, an axis that does not lift)
?         no whole number
"""

import os
import re
import sys

import numpy as np
from scipy.ndimage import label
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "m5_82"))
import rows17
from eq17 import Box, cube, degree, lib

GAP = 0.2  # a site is melted if the gap of its two upper lengths is below this (1 in the vacuum)
SPOT = 2.0  # half the largest width of one spot on a surface
FRICTION = 0.6


def look(b):
    """gap and axis on all sites, and the number of melted regions"""
    w, n = b.axes()
    g = w[..., 2] - w[..., 1]
    return g, n, label(g < GAP, np.ones((3, 3, 3)))[1]


def lifts(n, T, keep):
    """can the axis be given a sign on the kept corners of the triangles T?"""
    T = T[keep[T].all(1)]
    E = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    if not len(E):
        return False
    N = len(n)
    G = coo_matrix(
        (np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (N, N)
    ).tocsr()
    o, before = breadth_first_order(G, int(E[0, 0]))
    n = n.copy()
    for i in o[1:]:
        if n[i] @ n[before[i]] < 0:
            n[i] = -n[i]
    return len(o) == len(np.unique(E)) and bool(((n[E[:, 0]] * n[E[:, 1]]).sum(1) > 0).all())


def surface(b, seen, m):
    """one letter for the cube m layers inside the faces"""
    g, n, regions = seen
    V, T = cube(b.sh, m)
    I = (V[:, 0], V[:, 1], V[:, 2])
    low = g[I] < GAP
    if not low.any():
        d, bad = degree(n[I], V, T)
        d = abs(d)
        return "B" if bad else str(int(round(d))) if abs(d - round(d)) < 0.05 else "?"
    X = V * b.h
    p = 0.5 * (X[low].min(0) + X[low].max(0))
    if regions != 1 or np.linalg.norm(X[low] - p, axis=1).max() > SPOT:
        return "B"
    return "C" if lifts(n[I], T, np.linalg.norm(X - p, axis=1) > SPOT) else "B"


def letters(b, ms):
    seen = look(b)
    return "".join(surface(b, seen, m) for m in ms), int(seen[2])


def leave(h, L, off, every=1.0, tmax=900.0, after=40.0):
    """a charge at `off` in the box |x_i| < L with free faces, under friction, until it is gone, and
    what is left of the energy a time `after` later"""
    b = Box(h, L)
    rows17.charge(b, off)
    lib().freewall(b.Q, b.u, b.V, b.E)
    ms = list(range(1, min(b.sh) // 2 - 2))
    steps, t = [], 0.0
    while True:
        s, k = letters(b, ms)
        steps.append([t, float(b.en()[:3].sum()), k, s])
        if (not k and set(s) == {"0"}) or t >= tmax:
            break
        b.go(every, free=True, fr=FRICTION, dt=0.4 * h)
        t += every
    b.go(after, free=True, fr=FRICTION, dt=0.4 * h)
    return dict(h=h, L=L, off=list(off), steps=steps, after=float(b.en()[:3].sum()))


def paths(r):
    """what each surface read from start to end: those round the core at the start"""
    s = ["".join(x[3][i] for x in r["steps"]) for i in range(len(r["steps"][0][3]))]
    return [x for x in s if x[0] == "1"]


def good(path):
    """1, then cut by the core, then 0, and nothing else"""
    return bool(re.fullmatch("1+C+0+", path))
