"""M5.86, the 14 runs of the registered integer built again (review of pull request #880).

Written by AI agents working for the maintainers: an independent agent wrote the integrators for
its audit of the results, and the reviewing agent read them, ran them again and laid them out
here. It imports and runs no program of the task.

What it is. The action of M5.82 and the vector field of the control, stepped in NumPy with the
scheme of the task: the same grid, the same start, the same step, the same friction, the same
free faces, the same order of the half steps. It was written after the programs of the task
(eq17.c, eq17.py, quench86.py, polar86.py) had been read as text. So the route is separate in its
code and its language, and it ran on another machine; it is not separate in its method. It
shows that the stored numbers are what that scheme gives from those starts. It does not show that
the scheme is the right one for the action: that was the subject of the review of M5.82.

Taken from the contribution, and nothing else:
  1. the settings of each job (spacing, half-box, disorder number, kind, time), from the `given`
     block of its file; the review draws the same settings from the integer by itself
     (m5_86_maintainer_record_checks.py)
  2. the stored readings of each job, to compare with: time, energy with that of motion, length
     of the counted lines, share of melted sites, energy inside
  3. the scheme, as read in the programs of the task: the two starts and the start of the control
     (a normal number on every site, smoothed by a Gaussian of 1 a, mirrored at free faces and
     wrapped in the periodic box), the lattice energy (curvature 16 (1 - c0) / h in the action,
     8 (1 - p0^2) / h in the control; stiffness 0.35; the potential), the leapfrog with the
     friction 0.3, the step 0.35 h (0.3 h in the control), the free faces, the share of all
     energy that lies two cells inside the faces, and the rule of the reader (section 2 of the
     plan)

What it compares, at every reading of every run: the energy with that of motion, the share of
melted sites, and for the action the energy inside, each against the stored number; the length of
the counted lines from 8 a/c on, where a reading has fewer than 4,000 pierced faces (the rule is
applied with a full table of distances); for the control the number of pieces at least 4 a wide,
which must be none from 16 a/c on.

What it prints beside, which no record holds: the mean square of Q over that of the vacuum and
the share of sites under a tenth of it, and the counted pieces with their lengths and widths.

  python3 m5_86_maintainer_rebuild.py            all 14 runs, as many at a time as there are cores
  python3 m5_86_maintainer_rebuild.py signed1    one run
  python3 m5_86_maintainer_rebuild.py --friction 0.31 fine2 polar3
                                                 the same with another friction than the task's:
                                                 the lines on the energies, the melted share
                                                 and the lengths must fail

One thread a run is enough: set OMP_NUM_THREADS=1 and the like. All 14 take about six minutes on
twelve cores. The recorded output is data/m5_86_maintainer_rebuild.txt: all 14 runs, and after
them the two runs with the friction 0.31.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

RESEARCH = Path(__file__).resolve().parent.parent
OUT = RESEARCH / "data" / "m5_86_outputs" / "out"
NAMES = (
    ["tensor%d" % i for i in range(1, 7)]
    + ["signed%d" % i for i in range(1, 4)]
    + ["fine1", "fine2"]
    + ["polar%d" % i for i in range(1, 4)]
)
KAPPA = 0.35
FRICTION = 0.3
EYE = np.eye(3)


# ---- tools shared by the action and the control
def smooth(x, s, mode):
    """a Gaussian of width s cells along each axis, cut at four widths; mode as numpy.pad"""
    r = int(4 * s + 0.5)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / s) ** 2)
    k /= k.sum()
    for a in range(3):
        x = np.moveaxis(x, a, 0)
        p = np.pad(x, ((r, r), (0, 0), (0, 0)), mode=mode)
        y = sum(w * p[i : i + x.shape[0]] for i, w in enumerate(k))
        x = np.moveaxis(y, 0, a)
    return x


def qm(a, b):
    """product of quaternions, components last"""
    w = a[..., 0] * b[..., 0] - (a[..., 1:] * b[..., 1:]).sum(-1)
    v = a[..., :1] * b[..., 1:] + b[..., :1] * a[..., 1:] + np.cross(a[..., 1:], b[..., 1:])
    return np.concatenate([w[..., None], v], -1)


def cj(a):
    return a * np.array([1, -1, -1, -1.0])


def rot(u):
    """the turn of the unit quaternion u, as a matrix"""
    w, x, y, z = np.moveaxis(u, -1, 0)
    R = np.empty(u.shape[:-1] + (3, 3))
    R[..., 0, 0] = 1 - 2 * (y * y + z * z)
    R[..., 0, 1] = 2 * (x * y - w * z)
    R[..., 0, 2] = 2 * (x * z + w * y)
    R[..., 1, 0] = 2 * (x * y + w * z)
    R[..., 1, 1] = 1 - 2 * (x * x + z * z)
    R[..., 1, 2] = 2 * (y * z - w * x)
    R[..., 2, 0] = 2 * (x * z - w * y)
    R[..., 2, 1] = 2 * (y * z + w * x)
    R[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def worse(a, b):
    """the larger of two differences; one that is no number stays no number"""
    if a != a or b != b:
        return float("nan")
    return max(a, b)


def tr(A):
    return np.swapaxes(A, -1, -2)


def up(a, d):
    return np.roll(a, -1, d)


def dn(a, d):
    return np.roll(a, 1, d)


def pieces(X, N, h):
    """the rule of section 2 of the plan on faces at the places X (in a) with the normals N:
    for each set of faces closer than 1.5 cells, its length, its three sides, its number of faces
    """
    D2 = ((X[:, None] - X[None]) ** 2).sum(-1)
    part = np.empty(len(X))
    for a in range(len(X)):
        Y = X[D2[a] <= 2.5**2]
        Y = Y - Y.mean(0)
        part[a] = h * abs(np.linalg.eigh(Y.T @ Y)[1][N[a], 2])
    near = D2 <= (1.5 * h) ** 2 + 1e-12
    own = np.arange(len(X))
    while True:
        new = np.array([own[near[a]].min() for a in range(len(X))])
        if (new == own).all():
            break
        own = new
    out = []
    for c in np.unique(own):
        Z = X[own == c]
        out.append((float(part[own == c].sum()), np.ptp(Z, axis=0), len(Z)))
    return out


def faces(sg, cut):
    """places (in cells) and normals of the faces round which the product of the signs is odd"""
    X, N = [], []
    for i, j in ((0, 1), (1, 2), (2, 0)):
        f = sg[i] * up(sg[j], i) * up(sg[i], j) * sg[j] < 0
        p = np.argwhere(f[cut, cut, cut]) + float(cut.start or 0)
        p[:, [i, j]] += 0.5
        X.append(p)
        N += [3 - i - j] * len(p)
    return np.concatenate(X), np.array(N)


# ---- the action
def matrix(q):
    M = np.empty(q.shape[:-1] + (3, 3))
    for (a, b), c in {(0, 0): 0, (1, 1): 1, (2, 2): 2, (0, 1): 3, (0, 2): 4, (1, 2): 5}.items():
        M[..., a, b] = M[..., b, a] = q[..., c]
    return M


def start(h, L, seed, kind):
    n = 2 * int(round(L / h)) + 1
    r = np.random.default_rng(seed)

    def f():
        return smooth(r.normal(size=(n,) * 3), 1 / h, "symmetric")

    if kind == "signed":
        v = np.stack([f() for _ in range(3)], -1)
        a = np.sqrt((v**2).sum(-1))
        m = v / a[..., None]
        s = np.minimum(a / np.sqrt((a**2).mean()), 1) ** 2
        return s[..., None, None] * (m[..., :, None] * m[..., None, :] - EYE / 3)
    x = np.stack([f() for _ in range(6)], -1)
    x[..., 3:] /= np.sqrt(2)
    x[..., :3] -= x[..., :3].mean(-1, keepdims=True)
    size = (x[..., :3] ** 2).sum(-1).mean() + 2 * (x[..., 3:] ** 2).sum(-1).mean()
    return matrix(x * np.sqrt(2 / 3 / size))


class Action:
    """Q as a 3 x 3 matrix on every site, a unit quaternion on every link, and their speeds"""

    def __init__(s, M, h):
        n = M.shape[0]
        s.h = h
        s.M = M
        s.u = np.zeros((n,) * 3 + (3, 4))
        s.u[..., 0] = 1
        s.V = np.zeros_like(M)
        s.E = np.zeros((n,) * 3 + (3, 3))
        c = np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), -1)
        mid = (c >= 1) & (c <= n - 2)
        s.inn = mid.all(-1)[..., None, None]
        s.act = np.stack(
            [
                mid[..., (d + 1) % 3] & mid[..., (d + 2) % 3] & (c[..., d] <= n - 2)
                for d in range(3)
            ],
            -1,
        )[..., None]

    def kick(s, dt):
        h = s.h
        M, u = s.M, s.u
        f = -6 * M
        dE = np.zeros_like(s.E)
        for d in range(3):
            R = rot(u[..., d, :])
            p = R @ up(M, d) @ tr(R)
            f = f + p + dn(tr(R) @ M @ R, d)
            C = p @ M - M @ p
            g = 2 * np.stack([C[..., 1, 2], C[..., 2, 0], C[..., 0, 1]], -1)
            W = 0
            for e in range(3):
                if e == d:
                    continue
                W = W + qm(qm(up(u[..., e, :], d), cj(up(u[..., d, :], e))), cj(u[..., e, :]))
                x = qm(qm(cj(up(u[..., e, :], d)), cj(u[..., d, :])), u[..., e, :])
                W = W + dn(x, e)
            dE[..., d, :] = -2 / h**3 * qm(u[..., d, :], W)[..., 1:] + KAPPA / (2 * h) * g
        q2 = M @ M
        t2 = np.trace(q2, axis1=-2, axis2=-1)[..., None, None]
        s.V += dt * s.inn * (f / h**2 - 1 / (2 * KAPPA) * (t2 * M - 2 * q2 + 2 / 3 * t2 * EYE))
        s.E += dt * s.act * dE

    def drift(s, dt):
        s.M = s.M + dt * s.inn * s.V
        n = np.sqrt((s.E**2).sum(-1, keepdims=True))
        t = 0.5 * s.h * dt * n
        g = np.concatenate(
            [
                np.cos(t),
                np.where(n > 1e-14, np.sin(t) / np.maximum(n, 1e-300), 0.5 * s.h * dt) * s.E,
            ],
            -1,
        )
        b = qm(g, s.u)
        b /= np.sqrt((b**2).sum(-1, keepdims=True))
        s.u = np.where(s.act, b, s.u)

    def free(s):
        for f in range(3):
            o = [(f + 1) % 3, (f + 2) % 3]
            M, u, V, E = (np.moveaxis(a, f, 0) for a in (s.M, s.u, s.V, s.E))
            for x, y, last in ((0, 1, 0), (-1, -2, -2)):
                M[x] = M[y]
                V[x] = 0
                u[last][..., f, :] = [1, 0, 0, 0]
                E[last][..., f, :] = 0
                for t in o:
                    u[x][..., t, :] = u[y][..., t, :]
                    E[x][..., t, :] = 0

    def go(s, T):
        n = max(1, int(round(T / (0.35 * s.h))))
        dt = T / n
        c = np.exp(-FRICTION * dt)
        for i in range(n):
            s.kick(dt if i else dt / 2)
            s.V *= c
            s.E *= c
            s.drift(dt)
            s.free()
        s.kick(dt / 2)

    def density(s):
        """energy at rest and energy of motion, on every site but the last layer"""
        h = s.h
        M, u = s.M, s.u
        a = 0
        g = 0
        for d in range(3):
            R = rot(u[..., d, :])
            z = R @ up(M, d) @ tr(R) - M
            g = g + KAPPA * h * (z**2).sum((-1, -2))
            for e in range(d + 1, 3):
                c = qm(
                    qm(qm(u[..., d, :], up(u[..., e, :], d)), cj(up(u[..., d, :], e))),
                    cj(u[..., e, :]),
                )
                a = a + 16 / h * ((c[..., 1:] ** 2).sum(-1) / (1 + c[..., 0]))
        t2 = (M**2).sum((-1, -2))
        t3 = np.einsum("...ij,...jk,...ki->...", M, M, M)
        rest = a + g + h**3 * (t2**2 / 4 - 2 / 3 * t3 + 1 / 27)
        motion = h**3 * (2 * (s.E**2).sum((-1, -2)) + KAPPA * (s.V**2).sum((-1, -2)))
        return rest[:-1, :-1, :-1], motion[:-1, :-1, :-1]

    def read(s):
        h = s.h
        w, v = np.linalg.eigh(s.M)
        n = v[..., 2]
        rest, motion = s.density()
        k = slice(2, -1)  # the densities already lack the last layer
        inside = (rest + motion)[k, k, k].sum() * rest.sum() / (rest + motion).sum()
        sg = [
            np.sign((n * np.einsum("...ij,...j->...i", rot(s.u[..., d, :]), up(n, d))).sum(-1))
            for d in range(3)
        ]
        X, N = faces(sg, slice(2, -3))
        found = [] if not len(X) else pieces(X * h, N, h) if len(X) < 4000 else None
        size = 1.5 * (s.M**2).sum((-1, -2))  # the square of Q over that of the vacuum
        return dict(
            energy=float((rest + motion).sum()),
            inside=float(inside),
            melted=float((w[..., 2] - w[..., 1] < 0.2).mean()),
            faces=len(X),
            pieces=found,
            size=float(size.mean()),
            low=float((size < 0.1).mean()),
        )


def action(name, given, steps):
    h = given["h"]
    s = Action(start(h, given["L"], given["seed"], given["kind"]), h)
    s.free()
    out, worst = [], dict(energy=0.0, inside=0.0, melted=0.0, length=0.0, lengths=0)
    for x in steps:
        if x[0] > 0:
            s.go(4.0)
        r = s.read()
        worst["energy"] = worse(worst["energy"], abs(r["energy"] / x[1] - 1))
        worst["inside"] = worse(worst["inside"], abs(r["inside"] / x[4] - 1))
        worst["melted"] = worse(worst["melted"], abs(r["melted"] - x[3]))
        line = "%-8s %2d  energy %+.1e  inside %+.1e  melted %+.1e  faces %5d" % (
            name,
            x[0],
            r["energy"] / x[1] - 1,
            r["inside"] / x[4] - 1,
            r["melted"] - x[3],
            r["faces"],
        )
        if r["pieces"] is not None and x[0] >= 8:
            long = [p for p in r["pieces"] if p[1].max() >= 4.0]
            own = sum(p[0] for p in long)
            worst["length"] = worse(worst["length"], abs(own - x[2]))
            worst["lengths"] += 1
            line += "  line %7.3f (stored %7.3f)" % (own, x[2])
            if len(long) <= 6:
                line += "  pieces: " + ", ".join(
                    "%.1f a in %.1f x %.1f x %.1f" % ((p[0],) + tuple(p[1])) for p in long
                )
        else:
            line += "  line not formed here (stored %7.3f)" % x[2]
        line += "  |  Q^2 over the vacuum's %.3f, sites under a tenth %.3f" % (r["size"], r["low"])
        out.append(line)
    return out, worst


# ---- the control
def control(name, given, steps):
    h, L = given["h"], given["L"]
    n = int(round(2 * L / h))
    r = np.random.default_rng(given["seed"])
    f = np.stack([smooth(r.normal(size=(n,) * 3), 1 / h, "wrap") for _ in range(3)], -1)
    f /= np.sqrt((f * f).sum(-1).mean())
    u = np.zeros((n,) * 3 + (3, 4))
    u[..., 0] = 1
    v = np.zeros_like(f)
    w = np.zeros((n,) * 3 + (3, 3))
    m = int(np.ceil(4 / (0.3 * h)))
    dt = 4 / m
    c = np.exp(-FRICTION * dt)
    K = 2 * KAPPA

    def act(q, x):
        return np.einsum("...ij,...j->...i", rot(q), x)

    def forces():
        a = (f * f).sum(-1, keepdims=True) - 1
        G = -(4 / 6) * a * f * h**3
        e = h**3 / 6 * (a**2).sum()
        Q = np.zeros_like(w)
        for d in range(3):
            y = act(u[..., d, :], up(f, d))
            r_ = f - y
            e += K * h * (r_ * r_).sum()
            G += 2 * K * h * (dn(act(cj(u[..., d, :]), r_), d) - r_)
            Q[..., d, :] = 2 * K * h * np.cross(y, f)
            for k in range(3):
                if k == d:
                    continue
                A, B = u[..., d, :], u[..., k, :]
                p = qm(qm(qm(A, up(B, d)), cj(up(A, k))), cj(B))
                if d < k:
                    e += 8 / h * (1 - p[..., 0] ** 2).sum()
                Q[..., d, :] -= 8 / h * p[..., :1] * p[..., 1:]
                C = dn(B, k)
                p = qm(qm(qm(A, cj(up(C, d))), cj(dn(A, k))), C)
                Q[..., d, :] -= 8 / h * p[..., :1] * p[..., 1:]
        return e, G, Q

    out, worst = [], dict(energy=0.0, melted=0.0, late=0)
    due = {int(round(x[0] / dt)): x for x in steps}
    for i in range(max(due) + 1):
        e, G, Q = forces()
        if i in due:
            x = due[i]
            size = np.sqrt((f * f).sum(-1))
            axis = f / size[..., None]
            sg = [np.sign((axis * act(u[..., d, :], up(axis, d))).sum(-1)) for d in range(3)]
            X, N = faces(sg, slice(None))
            found = [] if not len(X) else pieces(X * h, N, h) if len(X) < 4000 else None
            energy = e + K * h**3 * (v * v).sum() + 2 * h * (w * w).sum()
            worst["energy"] = worse(worst["energy"], abs(energy / x[1] - 1))
            worst["melted"] = worse(worst["melted"], abs((size < 0.45).mean() - x[3]))
            line = "%-8s %2d  energy %+.1e  melted %+.1e  faces %5d" % (
                name,
                x[0],
                energy / x[1] - 1,
                (size < 0.45).mean() - x[3],
                len(X),
            )
            if found is not None:
                wide = sum(1 for p in found if p[1].max() >= 4.0)
                widest = max([p[1].max() for p in found] or [0.0])
                line += "  pieces %3d, widest %.1f a, at least 4 a wide %d" % (
                    len(found),
                    widest,
                    wide,
                )
                if x[0] >= 16:
                    worst["late"] += wide
            else:
                line += "  pieces not formed here"
                if x[0] >= 16:
                    worst["late"] += 1
            line += "  (stored line %.3f)  |  f^2 %.3f" % (x[2], (size**2).mean())
            out.append(line)
        v = c * v + dt * G / (2 * K * h**3)
        w = c * w + dt * Q / (4 * h)
        f = f + dt * v
        q = np.concatenate([np.ones(w.shape[:-1] + (1,)), dt * w / 2], -1)
        q /= np.sqrt((q * q).sum(-1, keepdims=True))
        u = qm(q, u)
    return out, worst


def friction(value):
    global FRICTION
    FRICTION = value


def one(name):
    with open(OUT / (name + ".json")) as g:
        J = json.load(g)
    run = control if name.startswith("polar") else action
    return (name,) + run(name, J["given"], J["result"]["steps"])


def main():
    names = sys.argv[1:]
    value = FRICTION
    if names[:1] == ["--friction"]:
        value = float(names[1])
        names = names[2:]
    names = names or NAMES
    if any(n not in NAMES for n in names):
        sys.exit(__doc__)
    print("M5.86, the runs of the integer 3507127025 built again in NumPy.")
    if value != FRICTION:
        print(
            "WITH THE FRICTION %g IN PLACE OF %g: the lines on the energies, the melted share and the lengths must fail."
            % (value, FRICTION)
        )
    print("Each reading: our number over the stored one, minus one (the melted share: minus it).")
    print()
    with ProcessPoolExecutor(initializer=friction, initargs=(value,)) as pool:
        results = list(pool.map(one, names))
    E = I = M = L = 0.0
    readings = lengths = late = inside = 0
    for name, out, worst in results:
        print("\n".join(out))
        print()
        readings += len(out)
        E = worse(E, worst["energy"])
        M = worse(M, worst["melted"])
        if "inside" in worst:
            I = worse(I, worst["inside"])
            L = worse(L, worst["length"])
            lengths += worst["lengths"]
            inside += len(out)
        else:
            late += worst["late"]
    ok = [
        (
            "the energy with that of motion: %d readings within 1e-9 of the stored one" % readings,
            E,
        ),
        ("the share of melted sites: within 1e-9 of the stored one", M),
    ]
    if inside:
        what = "the energy inside, %d readings of the action: within 1e-9 of the stored one"
        ok.insert(1, (what % inside, I))
    fail = 0
    for what, x in ok:
        good = x < 1e-9
        fail += not good
        print("%s  %s (largest difference %.1e)" % ("PASS" if good else "FAIL", what, x))
    if any(not n.startswith("polar") for n in names):
        good = L < 0.01
        fail += not good
        print(
            "%s  the length of the counted lines, %d readings with under 4,000 faces: within 0.01 a "
            "(largest difference %.4f a)" % ("PASS" if good else "FAIL", lengths, L)
        )
    if any(n.startswith("polar") for n in names):
        good = late == 0
        fail += not good
        print(
            "%s  the control: no piece at least 4 a wide in any reading from 16 a/c on"
            % ("PASS" if good else "FAIL")
        )
    print("%d run(s), %d reading(s), %d line(s) failed" % (len(results), readings, fail))
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())
