#!/usr/bin/env python3
"""beside86.py starts|control|weight SEED OUT    files into OUT

What the review of the plan of M5.86 asked to see beside the bars. Not scored. The pinned programs
are imported and not changed.

starts   the three signed starts of the integer, read again on grids two and four times as fine.
         The vector of the start is smooth over 1 a, so cubic splines carry it to the finer grid.
         A place where the vector is short is a point: its faces get closer with the grid. A line
         would keep its length.
control  the three runs of the vector field, each reading also with the distance across the faces
         of the periodic box.
weight   the runs without a sign: the energy at rest of the sites inside, site by site, beside the
         number that cool() stores.
"""

import json, os, sys, time

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "m5_82")]
import numpy as np
from scipy.ndimage import gaussian_filter, spline_filter, map_coordinates
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
import polar86, quench86, record86


def clusters(X, N, h, size=None, near=2.5):
    """number, length by the rule and width of each set of faces closer than 1.5 cells

    size: the side of a periodic box
    """
    if not len(X):
        return []
    X = X * h
    if size:
        X = X % size
    tree = cKDTree(X, boxsize=size)
    part = np.zeros(len(X))
    near = min(near, (size or 1e9) / 2 - 1e-9)
    for a, i in enumerate(tree.query_ball_point(X, near)):
        Y = X[i] - X[a]
        if size:
            Y -= size * np.round(Y / size)
        Y = Y - Y.mean(0)
        t = np.linalg.eigh(Y.T @ Y)[1][:, 2]
        part[a] = h * abs(t[N[a]])
    P = tree.query_pairs(1.5 * h, output_type="ndarray")
    m = len(X)
    k, own = connected_components(
        coo_matrix((np.ones(len(P)), (P[:, 0], P[:, 1])), (m, m)), directed=False
    )
    out = []
    order = np.argsort(own)
    cut = np.searchsorted(own[order], np.arange(k + 1))
    for c in range(k):
        Z = X[order[cut[c] : cut[c + 1]]]
        w = 0
        for d in range(3):
            z = np.sort(Z[:, d])
            w = max(
                w,
                (
                    z[-1] - z[0]
                    if not size
                    else size - max(np.diff(z).max() if len(z) > 1 else 0, z[0] + size - z[-1])
                ),
            )
        out.append((len(Z), float(part[order[cut[c] : cut[c + 1]]].sum()), float(w)))
    return out


def told(C, least=4.0):
    return dict(
        faces=sum(c[0] for c in C),
        pieces=len(C),
        all=sum(c[1] for c in C),
        counted=sum(c[1] for c in C if c[2] >= least),
        widest=max([c[2] for c in C] or [0]),
    )


def starts(a, fine=(1, 2, 4)):
    h, L = a["h"], a["L"]
    n = 2 * int(round(L / h)) + 1
    r = np.random.default_rng(a["seed"])
    v = [gaussian_filter(r.normal(size=(n,) * 3), 1 / h) for _ in range(3)]
    rms = np.sqrt(sum(x**2 for x in v).mean())
    out = []
    c = [spline_filter(x, 3) for x in v]
    for k in fine:
        m = (n - 1) * k + 1
        g = np.arange(m) / k
        w = np.empty((m,) * 3 + (3,), np.float32)
        for i, x in enumerate(c):
            for z in range(m):
                w[z, ..., i] = map_coordinates(
                    x, np.stack(np.meshgrid([g[z]], g, g, indexing="ij")), order=3, prefilter=False
                )[0]
        s = [np.sign((w * np.roll(w, -1, d)).sum(-1)) for d in range(3)]
        X, N = [], []
        e = 2 * k
        q = slice(e, -e - 1)
        for i, j in ((0, 1), (1, 2), (2, 0)):
            f = s[i] * np.roll(s[j], -1, i) * np.roll(s[i], -1, j) * s[j] < 0
            at = np.argwhere(f[q, q, q]) + float(e)
            at[:, [i, j]] += 0.5
            X.append(at)
            N.append(np.full(len(at), 3 - i - j))
        X, N = np.concatenate(X), np.concatenate(N)
        l = np.sqrt((w[tuple(np.round(X).astype(int).T)] ** 2).sum(-1)) / rms
        out.append(
            dict(
                spacing=h / k,
                **told(clusters(X, N, h / k)),
                short=float(np.median(l)) if len(l) else None,
            )
        )
    return out


def control(a):
    seen = []
    keep = polar86.lengths
    size = 2 * a["L"]

    def both(X, N, h, **k):
        r = keep(X, N, h, **k)
        seen.append([told(clusters(X, N, h)), told(clusters(X, N, h, size))])
        return r

    polar86.lengths = both
    r = polar86.cool(**a)
    polar86.lengths = keep
    t = [s for s in r["steps"] if s[0] >= 8]
    return [dict(t=s[0], stored=s[2], plain=x, across=y) for s, (x, y) in zip(t, seen)]


def weight(a):
    out = []
    Box = quench86.Box

    class B(Box):
        def en(b, *k):
            e, x = Box.en(b, *k)
            V, E = b.V.copy(), b.E.copy()
            b.V[:] = 0
            b.E[:] = 0
            e0, y = Box.en(b, *k)
            b.V[:] = V
            b.E[:] = E
            i = slice(2, -2)
            z = y[i, i, i].copy()
            z *= b.h**3
            full = float(z.sum())
            for d in range(3):
                for p in (0, -1):
                    z[(slice(None),) * d + (p,)] *= 0.5
            out.append(
                [
                    float(x[i, i, i].sum() * e[:3].sum() / x.sum()),
                    full,
                    float(z.sum()),
                    float(e[:3].sum()),
                    float(e.sum()),
                ]
            )
            return e, x

    quench86.Box = B
    r = quench86.cool(**a)
    quench86.Box = Box
    return [
        dict(
            t=s[0],
            line=s[2],
            stored=s[4],
            by_site=o[1],
            by_site_52=o[2],
            rest_box=o[3],
            all_box=o[4],
        )
        for s, o in zip(r["steps"], out)
    ]


if __name__ == "__main__":
    what, seed, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    only = sys.argv[4:]
    J = record86.jobs(seed)
    kind = dict(starts="signed", control="polar", weight="tensor")[what]
    os.makedirs(out, exist_ok=True)
    for n, (_, a) in J.items():
        if not n.startswith(kind) or (only and n[:-5] not in only):
            continue
        p = os.path.join(out, "%s_%d_%s" % (what, seed, n))
        if os.path.exists(p):
            continue
        t = time.time()
        r = globals()[what](a)
        json.dump(dict(given=a, result=r), open(p + ".work", "w"))
        os.replace(p + ".work", p)
        print(what, seed, n, "%.0f s" % (time.time() - t), flush=True)
