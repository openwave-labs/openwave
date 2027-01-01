"""The action of M5.82 cooled from disorder, and a reader of half-turn lines.

Start: a smooth random field on every site, no connection. `tensor`: six random numbers for Q, so the
axis has no sign. `signed`: the axis is a smooth random vector, so at the start it has a sign
everywhere. Friction everywhere, free faces, nothing held.

A face of the grid is pierced by a half-turn line if the axis, carried round it with the connection,
comes back with the other sign. Turning the frame of a site changes nothing in this.
"""

import os
import sys

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "m5_82"))
from eq17 import ONE, Box, lib, six

FRICTION = 0.3
GAP = 0.2  # a site is melted below this gap of the two upper lengths (1 in the vacuum)


def carry(u, v):
    """the vectors v turned by the unit quaternions u, both with the components last"""
    t = 2 * np.cross(u[..., 1:], v)
    return v + u[..., :1] * t + np.cross(u[..., 1:], t)


def pierced(n, u):
    """for the planes 01, 12, 20: is the face at x pierced? u[..., d, :] carries from x + d to x"""
    s = [np.sign((n * carry(u[..., d, :], np.roll(n, -1, d))).sum(-1)) for d in range(3)]
    return [
        s[i] * np.roll(s[j], -1, i) * np.roll(s[i], -1, j) * s[j] < 0
        for i, j in ((0, 1), (1, 2), (2, 0))
    ]


def faces(n, u, edge):
    """places (in cells) and normals of the pierced faces, `edge` cells inside the box"""
    X, N = [], []
    k = slice(edge, -edge - 1 if edge else None)
    for (i, j), f in zip(((0, 1), (1, 2), (2, 0)), pierced(n, u)):
        at = np.argwhere(f[k, k, k]) + float(edge)
        at[:, [i, j]] += 0.5
        X.append(at)
        N.append(np.full(len(at), 3 - i - j))
    return np.concatenate(X), np.concatenate(N)


def lengths(X, N, h, near=2.5, least=4.0):
    """length of all lines, and of those at least `least` wide. A line of direction t meets |t_d|/h
    faces of normal d on each unit of its length, so its length is the sum of h |t_d| over its faces.
    t is the direction of the faces within `near`"""
    if not len(X):
        return 0.0, 0.0
    X = X * h
    tree = cKDTree(X)
    part = np.zeros(len(X))
    for a, i in enumerate(tree.query_ball_point(X, near)):
        Y = X[i] - X[i].mean(0)
        t = np.linalg.eigh(Y.T @ Y)[1][:, 2]
        part[a] = h * abs(t[N[a]])
    pairs = tree.query_pairs(1.5 * h, output_type="ndarray")
    m = len(X)
    G = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), (m, m))
    k, own = connected_components(G, directed=False)
    long = [c for c in range(k) if np.ptp(X[own == c], axis=0).max() >= least]
    return float(part.sum()), float(part[np.isin(own, long)].sum())


def lines(b, edge=2):
    return faces(b.axes()[1], b.u, edge)


def disorder(b, seed, kind, smooth=1.0):
    r = np.random.default_rng(seed)
    f = lambda: gaussian_filter(r.normal(size=b.sh), smooth / b.h)
    if kind == "signed":
        v = np.stack([f() for _ in range(3)], -1)
        a = np.sqrt((v**2).sum(-1))
        n = v / a[..., None]
        s = np.minimum(a / np.sqrt((a**2).mean()), 1) ** 2
        b.Q[:] = s[..., None] * (six(n, n) - ONE / 3)
    else:
        x = np.stack([f() for _ in range(6)], -1)
        x[..., 3:] /= np.sqrt(2)
        x[..., :3] -= x[..., :3].mean(-1, keepdims=True)
        size = (x[..., :3] ** 2).sum(-1).mean() + 2 * (x[..., 3:] ** 2).sum(-1).mean()
        b.Q[:] = x * np.sqrt(2 / 3 / size)
    lib().freewall(b.Q, b.u, b.V, b.E)


def cool(h, L, seed, kind, T, every=4.0, edge=2):
    """friction from disorder for the time T. For each reading: time, energy with that of motion,
    length of the lines at least 4 a wide, share of melted sites, and the energy of the field in the
    part of the box in which the lines are read"""
    b = Box(h, L)
    disorder(b, seed, kind)
    steps, t = [], 0.0
    while True:
        w = b.axes()[0]
        _, line = lengths(*lines(b, edge), h) if t >= 8 else (0, 0.0)
        e, x = b.en(True)
        k = slice(edge, -edge)
        inside = float(x[k, k, k].sum() * e[:3].sum() / x.sum())
        melted = float((w[..., 2] - w[..., 1] < GAP).mean())
        steps.append([t, float(e.sum()), line, melted, inside])
        if t >= T:
            break
        b.go(every, free=True, fr=FRICTION, dt=0.35 * h)
        t += every
    return dict(h=h, L=L, seed=seed, kind=kind, steps=steps)
