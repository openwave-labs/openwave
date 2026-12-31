"""The class of the loop in which a relaxed charge of Eq. (17) turns once.

Its axes are turned as a whole, the frame at the faces of the box is the reference, and the class
is read on a closed surface around the charge from the run's own field. A map of degree one from
a sphere to a sphere has two classes of loops: how often the place where the axis points to p'
winds round the place where it points to p, modulo 2 (Pontryagin).
"""

import numpy as np
from scipy.spatial.transform import Rotation as Ro

from eq17 import Box, charge, cube, outside, rad, ring


def lift(nv, T):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import breadth_first_order

    E = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    N = len(nv)
    G = coo_matrix(
        (np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (N, N)
    ).tocsr()
    o, pr = breadth_first_order(G, 0)
    n = nv.copy()
    for i in o[1:]:
        if n[i] @ n[pr[i]] < 0:
            n[i] = -n[i]
    return n


def place(q, x, n, T, Mi):
    l = np.einsum("tij,j->ti", Mi, q)
    k = np.argmax(l.min(1))
    w = np.clip(l[k], 0, None)
    w /= w.sum()
    return (w[:, None] * x[T[k]]).sum(0), l[k].min()


def winding(x, n, T, axis, turns, p, pp, m=240):
    Mi = np.linalg.inv(np.transpose(n[T], (0, 2, 1)))
    A = []
    B = []
    bad = 0
    for t in np.arange(m * turns + 1) / m:
        R = Ro.from_rotvec(2 * np.pi * t * axis).as_matrix().T
        a, b1 = place(R @ p, x, n, T, Mi)
        b, b2 = place(R @ pp, x, n, T, Mi)
        bad += (b1 < -1e-9) + (b2 < -1e-9)
        A.append(a / np.linalg.norm(a))
        B.append(b / np.linalg.norm(b))
    A = np.array(A)
    B = np.array(B)
    # chart: stereographic from a point far from both paths
    c = Ro.random(400, random_state=1).as_matrix()[:, :, 0]
    d = np.minimum(
        (np.arccos(np.clip(c @ A.T, -1, 1))).min(1), (np.arccos(np.clip(c @ B.T, -1, 1))).min(1)
    )
    s = c[d.argmax()]
    e1 = np.cross(s, [0.3, 0.5, 0.81])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(s, e1)
    st = lambda Y: np.stack([Y @ e1, Y @ e2], 1) / (1 - Y @ s)[:, None]
    D = st(B) - st(A)
    ph = np.unwrap(np.arctan2(D[:, 1], D[:, 0]))
    return (ph[-1] - ph[0]) / (2 * np.pi), bad


def one(name, h, L, rng=0, dirs=5):
    b = Box(h, L)
    if name == "ball, shaken":
        charge(b)
        a = 0.5
    else:
        c, s = np.cos(0.9), np.sin(0.9)
        ring(b, 3.0, z=(0.6, -0.4, 0.3), R=[[c, 0, s], [0, 1, 0], [-s, 0, c]])
        a = 0.6
    r = np.random.default_rng(rng)
    b.V[:] = r.normal(size=b.V.shape) * a * np.exp(-((rad(b.X) / 5.0) ** 2))[..., None]
    b.zero(b.V)
    b.gauss(1e-7)
    b.go(4.0, fr=0.3)
    e, t = b.relax(1e-6, 300.0)
    m = 5
    V, T = cube(b.sh, m)
    w, n = b.axes((V[:, 0], V[:, 1], V[:, 2]))
    x = np.stack([b.g[k][V[:, k]] for k in range(3)], 1) - b.centre((0, 0, 0), 4.0)
    n = lift(n, T)
    u = x / np.linalg.norm(x, axis=1)[:, None]
    if (n * u).sum() < 0:
        n = -n
    g = np.random.default_rng(dirs)
    W = [[], []]
    bad = 0
    for k in range(12):
        ax = g.normal(size=3)
        ax /= np.linalg.norm(ax)
        p = g.normal(size=3)
        p /= np.linalg.norm(p)
        d = g.normal(size=3)
        pp = p + 0.35 * np.cross(p, d) / np.linalg.norm(np.cross(p, d))
        pp /= np.linalg.norm(pp)
        for i in (0, 1):
            y, z = winding(x, n, T, ax, i + 1, p, pp)
            W[i].append(y)
            bad += z
    r1, r2 = (np.round(y).astype(int) for y in W)
    off = float(np.abs(np.r_[W[0] - r1, W[1] - r2]).max())
    o = dict(
        start=name,
        h=h,
        L=L,
        E=float(e + outside([[0, 0, 0]], [1], b.L)),
        degree="".join(b.read([0, m])),
        tilt=float(np.degrees(np.arccos(np.clip(np.abs((u * n).sum(1)), 0, 1))).max()),
        once=r1.tolist(),
        twice=r2.tolist(),
        off=off,
        bad=int(bad),
    )
    print(
        "%s, relaxed (E %.3f, degree %s; axis on the surface up to %.1f degrees off the radius): turned once about 12 axes: windings %s, odd for %d; turned twice: %s, even for %d; farthest from an integer %.0e"
        % (
            name,
            o["E"],
            o["degree"],
            o["tilt"],
            o["once"],
            sum(abs(k) % 2 for k in o["once"]),
            o["twice"],
            sum(k % 2 == 0 for k in o["twice"]),
            off,
        ),
        flush=True,
    )
    return o
