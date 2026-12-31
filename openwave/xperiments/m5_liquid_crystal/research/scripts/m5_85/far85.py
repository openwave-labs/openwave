"""Charges whose field far out is started wrong, on the action of M5.82, let go in a box with free faces.

The start is the exact set of field lines, squeezed or spread across the line through the charges by
a factor s, so the degree is right and the field is not. Nothing is held. With free faces the field
lines may leave anywhere and meet the faces at right angles, so the state that a relaxation returns
is compared with Maxwell's field of point charges in a grounded cube |x_i| < L.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "m5_82"))
from eq17 import Box, lib, nline, rad, sol, uni

K = 16 * np.pi  # energy of two unit charges at the distance 1, in c4/a
FRICTION = 0.2


# ---- Maxwell in a grounded cube
def green(L, x, y, n=120):
    """potential at x of a unit charge at y (1/r close to it): sines in two directions, closed form in the third"""
    a = 2 * L
    X, Y = np.asarray(x, float) + L, np.asarray(y, float) + L
    o = np.argsort(np.abs(X - Y))  # the closed form goes along the largest distance
    X, Y = X[o], Y[o]
    p = np.pi * np.arange(1, n + 1) / a
    k = np.sqrt(p[:, None] ** 2 + p[None] ** 2)
    lo, hi = min(X[2], Y[2]), max(X[2], Y[2])
    g = np.exp(-k * (hi - lo)) / (2 * k)
    g *= (1 - np.exp(-2 * k * lo)) * (1 - np.exp(-2 * k * (a - hi))) / (1 - np.exp(-2 * k * a))
    s = np.outer(np.sin(p * X[0]) * np.sin(p * Y[0]), np.sin(p * X[1]) * np.sin(p * Y[1]))
    return 4 * np.pi * (2 / a) ** 2 * float((s * g).sum())


def images(L, y, M):
    """places and signs of the charge at y (sign 1) and of its images, cells -M..M, the last at half weight"""
    r = np.arange(-M, M + 1)
    i = np.stack(np.meshgrid(r, r, r, indexing="ij"), -1).reshape(-1, 3)
    w = (-1.0) ** (i.sum(1) % 2) * np.where(np.abs(i) == M, 0.5, 1).prod(1)
    return 2 * L * i + (-1.0) ** (i % 2) * np.asarray(y, float), w


def self_image(L, y, M=7):
    """potential of all images at the charge itself, with the sign turned: 1/r - green there"""
    p, w = images(L, y, M)
    r = np.sqrt(((p - np.asarray(y, float)) ** 2).sum(1))
    i = r > 1e-9
    return -float((w[i] / r[i]).sum())


def maxwell(L, X, charges, M=4):
    """the field at the points X of charges [(place, sign)] in the grounded cube"""
    B = np.zeros((len(X), 3))
    for y, q in charges:
        for p, w in zip(*images(L, y, M)):
            d = X - p
            B += q * w * d / ((d**2).sum(1) ** 1.5)[:, None]
    return B


def energy(L, rest, charges):
    """rest energies and Maxwell's energy of point charges in the grounded cube"""
    e = sum(rest - K / 2 * self_image(L, y) for y, _ in charges)
    for i, (y, q) in enumerate(charges):
        e += sum(K * q * p * green(L, y, z) for z, p in charges[i + 1 :])
    return e


# ---- the runs
def unit(ax):
    ax = np.asarray(ax, float)
    return ax / np.linalg.norm(ax)


def squeeze(X, s, ax):
    """the part of X across ax times s"""
    along = (X @ ax)[..., None] * ax
    return along + s * (X - along)


def flux(b):
    """n . F on the sites, a vector up to its sign: the flux density of the axis"""
    F = np.zeros(b.sh + (3, 3))
    lib().clover(b.u, F)
    _, n = b.axes()
    return np.einsum("...ia,...a->...i", F, n)


def compare(b, charges, seed, N=20000, near=5.0, wall=1.0):
    """flux density against Maxwell's at N sites off the charges and the faces: size, and what is left over"""
    ok = np.all([rad(b.X, y) > near for y, _ in charges], 0)
    ok &= np.abs(b.X).max(-1) < min(b.L) - wall
    i = np.flatnonzero(ok.ravel())
    i = np.random.default_rng(seed).permutation(i)[:N]
    f = flux(b).reshape(-1, 3)[i]
    X = b.X.reshape(-1, 3)[i]
    B = maxwell(min(b.L), X, charges)
    f = f * np.where((f * B).sum(1) < 0, -1, 1)[:, None]  # the axis has no sign
    size = float((f * B).sum() / (B * B).sum())
    left = float(np.sqrt(((f - B) ** 2).sum() / (B * B).sum()))
    return size, left


def pair(h, L, d, q, s, ax, T, every=8.0, seed=1):
    """two charges d apart on the line ax, started with a field that is wrong by the factor s"""
    b = Box(h, L)
    _, S, C = sol(b.k)
    ax = unit(ax)
    z = [-d / 2, d / 2]
    c = [z[0] * ax, z[1] * ax]
    p0, p1 = c
    b.start(
        lambda X: nline(squeeze(X, s, ax), z, q, ax),
        uni(lambda X: S(rad(X, p0)) * S(rad(X, p1))),
        lambda X: 1 - (1 - C(rad(X, p0))) * (1 - C(rad(X, p1))),
    )
    sign = (1.0, float(q))
    steps = []
    n = int(round(T / every))
    first = compare(b, list(zip(c, sign)), seed)
    for i in range(n + 1):
        if i:
            b.go(every, free=True, fr=FRICTION, dt=0.4 * h)
            c = [b.centre(x) for x in c]
        e = b.en()
        steps.append([i * every, *map(float, c[0]), *map(float, c[1]), *map(float, e)])
    last = compare(b, list(zip(c, sign)), seed)
    m = int(round((b.L[0] - max(np.abs(c).max(), 0) - 2.5) / h))
    return dict(
        h=h,
        L=L,
        d=d,
        q=q,
        s=s,
        ax=list(map(float, ax)),
        steps=steps,
        field_start=first,
        field_end=last,
        degree="".join(b.read([max(m, 1)])),
    )


def strength(r, rest, i=-1):
    """distance, and energy of the pair without that of the two alone, over Maxwell's, at step i"""
    x = r["steps"][i]
    a, c = np.array(x[1:4]), np.array(x[4:7])
    L = r["L"]
    alone = energy(L, rest, [(a, 1)]) + energy(L, rest, [(c, 1)])
    return float(np.linalg.norm(a - c)), (sum(x[7:10]) - alone) / (r["q"] * K * green(L, a, c))


def one(h, L, s, ax, T, radii, every=8.0, seed=1):
    """one charge whose field is started wrong by the factor s: mean energy density on shells of width 1 over 2 c4/r^4"""
    b = Box(h, L)
    _, S, C = sol(b.k)
    ax = unit(ax)
    b.start(lambda X: squeeze(X, s, ax), uni(lambda X: S(rad(X))), lambda X: C(rad(X)))
    R = rad(b.X)

    def shells():
        e, x = b.en(True)
        x = x * e[:3].sum() / x.sum() / b.h**3
        out = []
        for r in radii:
            w = np.clip(1 - np.abs(R - r), 0, None)
            out.append(float((w * x * R**4 / 2).sum() / w.sum()))
        return float(e[:3].sum()), out

    E0, first = shells()
    f0 = compare(b, [(np.zeros(3), 1.0)], seed)
    for _ in range(int(round(T / every))):
        b.go(every, free=True, fr=FRICTION, dt=0.4 * h)
    E, last = shells()
    f1 = compare(b, [(np.zeros(3), 1.0)], seed)
    return dict(
        h=h,
        L=L,
        s=s,
        ax=list(map(float, ax)),
        radii=list(radii),
        density_start=first,
        density=last,
        E_start=E0,
        E=E,
        centre=list(map(float, b.centre([0, 0, 0]))),
        field_start=f0,
        field_end=f1,
    )
