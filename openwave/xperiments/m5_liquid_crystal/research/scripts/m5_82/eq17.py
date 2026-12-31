"""Eq. (17) in three dimensions: boxes, seeds, energies, relaxation, evolution, degrees.

    L = c4 (sum_i |F_0i|^2 - sum_{i<j} |F_ij|^2) + kappa (|D_t Q|^2 - sum_i |D_i Q|^2) - C U(Q)
    U = (tr Q^2)^2 / 4 - (2/3) tr Q^3 + 1/27,   c4 = C = 1,   kappa = 0.35

The forces and energies are in eq17.c. Lengths in a = (c4/C)^(1/4), times in a/c, energies in c4/a.
A charge is a hedgehog of the long axis; its field far out is that of a Coulomb charge with
|E_12| = 16 pi c4 / d between two of them.
"""

import ctypes as ct
import os
import subprocess
import tempfile

import numpy as np
from radial17 import ball, line

H_ = os.path.dirname(os.path.abspath(__file__))
P = np.ctypeslib.ndpointer(np.float64, flags="C")
C = None
FP = 4 * np.pi * 4  # 16 pi


def build():
    """compiles eq17.c into a temporary folder of its own; CC names another compiler"""
    global _TMP
    _TMP = tempfile.TemporaryDirectory(prefix="eq17_")
    so = os.path.join(_TMP.name, "eq17.so")
    err = ""
    compilers = [os.environ["CC"]] if "CC" in os.environ else ["gcc", "cc", "clang"]
    ways = (["-march=native", "-fopenmp"], ["-fopenmp"], ["-march=native", "-DNOOMP"], ["-DNOOMP"])
    for cc in compilers:
        for way in ways:
            cmd = [cc, "-O3", "-ffast-math", *way, "-shared", "-fPIC"]
            cmd += [os.path.join(H_, "eq17.c"), "-o", so, "-lm"]
            try:
                r = subprocess.run(cmd, capture_output=True, text=True)
            except OSError:
                err = "no " + cc
                break
            if not r.returncode:
                return ct.CDLL(so)
            err = r.stderr
    raise SystemExit("no C compiler worked: " + err[-600:])


def lib():
    global C
    if C is None:
        C = build()
        D = ct.c_double
        I = ct.c_int
        V = ct.c_void_p
        C.setup.argtypes = [I, I, I, D, D, D, D]
        C.energy.argtypes = [P] * 5 + [V]
        C.project.argtypes = [P] * 4 + [D, I, P]
        C.project.restype = I
        C.clover.argtypes = [P] * 2
        C.tolinks.argtypes = [P] * 3
        C.slopes.argtypes = [P] * 3
        C.freewall.argtypes = [P] * 4
        C.evolve.argtypes = [P] * 4 + [V, V, D, I, I, I, V]
        C.evolve.restype = D
    return C


def qm(a, b):
    return np.stack(
        [
            a[..., 0] * b[..., 0] - (a[..., 1:] * b[..., 1:]).sum(-1),
            *(
                np.moveaxis(
                    a[..., :1] * b[..., 1:]
                    + b[..., :1] * a[..., 1:]
                    + np.cross(a[..., 1:], b[..., 1:]),
                    -1,
                    0,
                )
            ),
        ],
        -1,
    )


vp = lambda a: None if a is None else a.ctypes.data_as(ct.c_void_p)
KAPPA = 0.35  # the one number of Eq. (17), the same for every row


class Box:
    def __init__(b, h, L, kap=None):
        kap = KAPPA if kap is None else kap
        L = np.broadcast_to(np.asarray(L, float), (3,))
        n = [int(round(l / h)) for l in L]
        b.h, b.k, b.L = h, kap, [m * h for m in n]
        b.g = [np.arange(-m, m + 1) * h for m in n]
        b.sh = tuple(len(x) for x in b.g)
        b.X = np.stack(np.meshgrid(*b.g, indexing="ij"), -1)
        b.use()
        b.Q = np.zeros(b.sh + (6,))
        b.u = np.zeros(b.sh + (3, 4))
        b.u[..., 0] = 1
        b.V = np.zeros_like(b.Q)
        b.E = np.zeros(b.sh + (3, 3))
        b.fr = None
        b.mask = None
        b.loss = 0.0

    def use(b):
        lib().setup(*b.sh, b.h, b.k, 1.0, 1.0)

    def start(b, n, q, K):
        """n(x): axis (its sign may jump); q(x,n): the six numbers of Q; K(x): 1 = no connection, 0 = the axis is carried along"""
        m = n(b.X)
        m = m / np.maximum(np.sqrt((m**2).sum(-1)), 1e-12)[..., None]
        b.n = m
        b.Q[:] = q(b.X, m)
        for d in range(3):
            e = np.zeros(3)
            e[d] = b.h
            a = n(b.X + e)
            a = a / np.maximum(np.sqrt((a**2).sum(-1)), 1e-12)[..., None]
            a = a * np.where((a * m).sum(-1) < 0, -1, 1)[..., None]
            w = np.cross(a, m)
            c = (a * m).sum(-1)
            l = np.sqrt((w**2).sum(-1))
            th = np.arctan2(l, c) * (1 - K(b.X + e / 2))
            b.u[..., d, 0] = np.cos(th / 2)
            f = np.where(l > 1e-12, np.sin(th / 2) / np.maximum(l, 1e-12), 0)
            b.u[..., d, 1:] = f[..., None] * w
        b.V[:] = 0
        b.E[:] = 0
        b.loss = 0.0

    def en(b, dens=False):
        o = np.zeros(5)
        r = np.zeros(b.sh) if dens else None
        lib().energy(b.Q, b.u, b.V, b.E, o, vp(r))
        return (o, r) if dens else o

    def go(b, T, free=False, arrest=False, dt=None, fr="own"):
        dt = dt or 0.35 * b.h
        n = max(1, int(round(T / dt)))
        f = b.fr if isinstance(fr, str) else fr
        f = np.full(b.sh, float(f)) if np.isscalar(f) and f is not None else f
        l = np.zeros(1)
        x = lib().evolve(
            b.Q, b.u, b.V, b.E, vp(f), vp(b.mask), T / n, n, int(free), int(arrest), vp(l)
        )
        b.loss += x
        return float(l[0])

    def relax(b, tol=1e-5, tmax=400.0, free=False, every=4.0, g=0.5):
        """friction everywhere until the static energy changes by less than tol (relative) in `every`"""
        e = b.en()[:3].sum()
        t = 0.0
        while t < tmax:
            b.go(every, free=free, fr=g, dt=0.4 * b.h)
            t += every
            x = b.en()[:3].sum()
            if abs(x - e) < tol * x:
                break
            e = x
        b.V[:] = 0
        b.E[:] = 0
        return x, t

    def move(b, v, tol=1e-9):
        """the whole field gets the velocity v: F_0i = -v^k F_ki, D_t Q = -v^k D_k Q; then Gauss's law"""
        v = np.asarray(v, float)
        F = np.zeros(b.sh + (3, 3))
        lib().clover(b.u, F)
        Es = np.stack(
            [
                v[1] * F[..., 2, :] - v[2] * F[..., 1, :],
                v[2] * F[..., 0, :] - v[0] * F[..., 2, :],
                v[0] * F[..., 1, :] - v[1] * F[..., 0, :],
            ],
            -2,
        )
        dQ = np.zeros(b.sh + (3, 6))
        lib().slopes(b.Q, b.u, dQ)
        b.V[:] = -np.einsum("k,...ka->...a", v, dQ)
        b.zero(b.V)
        b.E[:] = 0
        lib().tolinks(b.u, Es, b.E)
        r = np.zeros(2)
        lib().project(b.Q, b.u, b.V, b.E, tol, 4000, r)
        return r

    def gauss(b, tol=1e-9):
        r = np.zeros(2)
        lib().project(b.Q, b.u, b.V, b.E, tol, 4000, r)
        return r

    def zero(b, a):
        a[[0, -1]] = 0
        a[:, [0, -1]] = 0
        a[:, :, [0, -1]] = 0

    def U(b):
        q = b.Q
        s0 = q[..., 0] ** 2 + q[..., 3] ** 2 + q[..., 4] ** 2
        s1 = q[..., 3] ** 2 + q[..., 1] ** 2 + q[..., 5] ** 2
        s2 = q[..., 4] ** 2 + q[..., 5] ** 2 + q[..., 2] ** 2
        t2 = s0 + s1 + s2
        d = (
            q[..., 0] * (q[..., 1] * q[..., 2] - q[..., 5] ** 2)
            - q[..., 3] * (q[..., 3] * q[..., 2] - q[..., 4] * q[..., 5])
            + q[..., 4] * (q[..., 3] * q[..., 5] - q[..., 1] * q[..., 4])
        )
        return 0.25 * t2 * t2 - 2 * d + 1 / 27

    def centre(b, z, R=3.0, p=2):
        u = b.U() ** p
        z = np.array(z, float)
        for _ in range(8):
            i = tuple(
                slice(
                    max(0, np.searchsorted(b.g[a], z[a] - R)),
                    np.searchsorted(b.g[a], z[a] + R) + 1,
                )
                for a in range(3)
            )
            X = b.X[i]
            r = np.sqrt(((X - z) ** 2).sum(-1))
            w = u[i] * np.clip((R - r) / (0.4 * R), 0, 1)
            z = (X * w[..., None]).sum((0, 1, 2)) / w.sum()
        return z

    def shape(b, z, R=4.5, p=2):
        """second moments of U^p about z: 3x3"""
        u = b.U() ** p
        i = tuple(
            slice(max(0, np.searchsorted(b.g[a], z[a] - R)), np.searchsorted(b.g[a], z[a] + R) + 1)
            for a in range(3)
        )
        X = b.X[i] - np.asarray(z)
        w = (u[i] * ((X**2).sum(-1) < R * R)).ravel()
        X = X.reshape(-1, 3)
        return (X * w[:, None]).T @ X / w.sum()

    def axes(b, I=None):
        q = b.Q if I is None else b.Q[I]
        M = np.zeros(q.shape[:-1] + (3, 3))
        M[..., 0, 0], M[..., 1, 1], M[..., 2, 2] = q[..., 0], q[..., 1], q[..., 2]
        M[..., 0, 1] = M[..., 1, 0] = q[..., 3]
        M[..., 0, 2] = M[..., 2, 0] = q[..., 4]
        M[..., 1, 2] = M[..., 2, 1] = q[..., 5]
        w, v = np.linalg.eigh(M)
        return w, v[..., 2]

    def read(b, ms, c=None):
        """degree on the surfaces of index cubes m layers inside the faces (or of half width m around the site c): '1','0', 'L' = pierced by a core"""
        r = []
        for m in ms:
            V, T = cube(b.sh, m, c)
            w, n = b.axes((V[:, 0], V[:, 1], V[:, 2]))
            if (w[:, 2] - w[:, 1]).min() < 0.2:
                r.append("L")
                continue
            d, bad = degree(n, V, T)
            r.append(
                "?"
                if bad
                else str(int(round(abs(d)))) if abs(abs(d) - round(abs(d))) < 0.05 else "%.2f" % d
            )
        return r


def points(b, step=None, gapmin=0.15):
    """point charges in the box: the grid is tiled by cubes of `step` spacings in all step^3 ways; degree of the director on every cube whose corners are not melted. Returns (largest number found in one tiling, sum of the degrees' sizes in the median tiling)"""
    step = step or int(round(3.0 / b.h))
    w, n = b.axes()
    g = (w[..., 2] - w[..., 1]) > gapmin
    c = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
    num = []
    for o in np.ndindex(step, step, step):
        q = n[o[0] :: step, o[1] :: step, o[2] :: step]
        G = g[o[0] :: step, o[1] :: step, o[2] :: step]
        sh = q.shape
        N = [q[i : sh[0] - 1 + i, j : sh[1] - 1 + j, k : sh[2] - 1 + k] for i, j, k in c]
        ok = np.ones(N[0].shape[:3], bool)
        for i, j, k in c:
            ok &= G[i : sh[0] - 1 + i, j : sh[1] - 1 + j, k : sh[2] - 1 + k]
        S = 0
        for i, j in ((1, 0), (3, 0), (4, 0), (2, 1), (5, 1), (7, 3), (6, 2)):
            N[i] = (
                N[i] * np.where((N[i] * N[j]).sum(-1) < 0, -1, 1)[..., None]
            )  # lifted along edges
        for i, j in ((2, 3), (5, 4), (7, 4), (6, 5), (6, 7)):
            ok &= (N[i] * N[j]).sum(-1) > 0  # and it does lift
        for f in (
            (0, 3, 2, 1),
            (4, 5, 6, 7),
            (0, 1, 5, 4),
            (1, 2, 6, 5),
            (2, 3, 7, 6),
            (3, 0, 4, 7),
        ):
            for t in ((f[0], f[1], f[2]), (f[0], f[2], f[3])):
                x, y, z = (N[i] for i in t)
                S = S + 2 * np.arctan2(
                    (x * np.cross(y, z)).sum(-1),
                    1 + (x * y).sum(-1) + (y * z).sum(-1) + (z * x).sum(-1),
                )
        num.append(int((np.abs(np.rint(S / (4 * np.pi))) * ok).sum()))
    return max(num), float(np.median(num))


Box.points = points
_C = {}


def cube(sh, m, c=None):
    key = (sh, m, None if c is None else tuple(c))
    if key in _C:
        return _C[key]
    lo = [m] * 3 if c is None else [c[a] - m for a in range(3)]
    hi = [sh[a] - 1 - m for a in range(3)] if c is None else [c[a] + m for a in range(3)]
    idx = {}
    V = []
    T = []

    def vid(p):
        if p not in idx:
            idx[p] = len(V)
            V.append(p)
        return idx[p]

    for ax in range(3):
        a1, a2 = (ax + 1) % 3, (ax + 2) % 3
        for side in (lo[ax], hi[ax]):
            for u in range(lo[a1], hi[a1]):
                for v in range(lo[a2], hi[a2]):
                    Pq = []
                    for du, dv in ((0, 0), (1, 0), (1, 1), (0, 1)):
                        p = [0, 0, 0]
                        p[ax] = side
                        p[a1] = u + du
                        p[a2] = v + dv
                        Pq.append(vid(tuple(p)))
                    if side == lo[ax]:
                        Pq = Pq[::-1]
                    T += [(Pq[0], Pq[1], Pq[2]), (Pq[0], Pq[2], Pq[3])]
    _C[key] = (np.array(V), np.array(T))
    return _C[key]


def degree(n, V, T):
    """the director lifted over the surface by a walk, then solid angles; second number: edges that do not lift"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import breadth_first_order

    E = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    N = len(V)
    G = coo_matrix(
        (np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (N, N)
    ).tocsr()
    o, pr = breadth_first_order(G, 0)
    n = n.copy()
    for i in o[1:]:
        if n[i] @ n[pr[i]] < 0:
            n[i] = -n[i]
    bad = ((n[E[:, 0]] * n[E[:, 1]]).sum(1) < 0).sum()
    a, b, c = n[T[:, 0]], n[T[:, 1]], n[T[:, 2]]
    num = np.einsum("ij,ij->i", a, np.cross(b, c))
    den = 1 + (a * b).sum(1) + (b * c).sum(1) + (c * a).sum(1)
    return 2 * np.arctan2(num, den).sum() / (4 * np.pi), bad


# ---- solved pieces and seeds
_S = {}


def sol(k=None):
    k = KAPPA if k is None else k
    if k not in _S:
        r_, q = ball(k, R=max(60.0, 30 * np.sqrt(3 * k)))
        _S[k] = (
            r_,
            lambda r: np.where(
                r < 1e-3, q.sol(1e-3)[0] * (r / 1e-3) ** 2, q.sol(np.clip(r, 1e-3, 59.0))[0]
            ),
            lambda r: np.where(r > 59, 0, q.sol(np.clip(r, 1e-3, 59.0))[2]),
        )
    return _S[k]


def sol_line(k=None):
    k = KAPPA if k is None else k
    if ("l", k) not in _S:
        r_, q = line(k, R=max(40.0, 14 * np.sqrt(3 * k)))
        f = lambda i, far: (lambda r: np.where(r > 39, far, q.sol(np.clip(r, 1e-3, 39.0))[i]))
        _S[("l", k)] = (r_, f(0, 2 / 3), f(1, -1 / 3), f(4, 1.0))
    return _S[("l", k)]


six = lambda a, b: np.stack(
    [
        a[..., 0] * b[..., 0],
        a[..., 1] * b[..., 1],
        a[..., 2] * b[..., 2],
        0.5 * (a[..., 0] * b[..., 1] + a[..., 1] * b[..., 0]),
        0.5 * (a[..., 0] * b[..., 2] + a[..., 2] * b[..., 0]),
        0.5 * (a[..., 1] * b[..., 2] + a[..., 2] * b[..., 1]),
    ],
    -1,
)
ONE = np.array([1, 1, 1, 0, 0, 0.0])
uni = lambda s: (lambda X, n: s(X)[..., None] * (six(n, n) - ONE / 3))
rad = lambda X, z=(0, 0, 0): np.sqrt(((X - np.asarray(z, float)) ** 2).sum(-1))


def lam(v):
    """x -> x' = x + (gamma-1)(x.v)v/v^2"""
    v = np.asarray(v, float)
    s = v @ v
    g = 1 / np.sqrt(1 - s)
    A = np.eye(3) + (g - 1) * np.outer(v, v) / s if s else np.eye(3)
    return lambda X: X @ A


def charge(b, z=(0, 0, 0), v=(0, 0, 0)):
    r_, s, K = sol(b.k)
    f = lam(v)
    z = np.asarray(z, float)
    y = lambda X: f(X - z)
    b.start(lambda X: y(X), uni(lambda X: s(rad(y(X)))), lambda X: K(rad(y(X))))
    return r_["E"]


def ring(b, a, z=(0, 0, 0), R=None):
    """closed half-turn line of radius a in the plane z=0 (turned by the matrix R): the line's own solved profile around the circle"""
    r_, q1, q2, hh = sol_line(b.k)
    R = np.eye(3) if R is None else np.asarray(R, float)
    z = np.asarray(z, float)
    y = lambda X: (X - z) @ R

    def ang(Y):
        rho = np.hypot(Y[..., 0], Y[..., 1])
        return rho, 0.5 * (np.arctan2(rho - a, Y[..., 2]) + np.arctan2(rho + a, Y[..., 2]))

    def frame(Y):
        rho, t = ang(Y)
        c = np.where(rho > 1e-9, Y[..., 0] / np.maximum(rho, 1e-9), 1.0)
        s = np.where(rho > 1e-9, Y[..., 1] / np.maximum(rho, 1e-9), 0.0)
        return np.stack([np.sin(t) * c, np.sin(t) * s, np.cos(t)], -1), np.stack(
            [np.cos(t) * c, np.cos(t) * s, -np.sin(t)], -1
        )

    d = lambda Y: np.hypot(np.hypot(Y[..., 0], Y[..., 1]) - a, Y[..., 2])

    def q(X, n):
        Y = y(X)
        n_, m_ = frame(Y)
        n_, m_ = n_ @ R.T, m_ @ R.T
        r = d(Y)
        A, B = q1(r), q2(r)
        return (
            A[..., None] * six(n_, n_)
            + B[..., None] * six(m_, m_)
            - (A + B)[..., None] * (ONE - six(n_, n_) - six(m_, m_))
        )

    b.start(lambda X: frame(y(X))[0] @ R.T, q, lambda X: 1 - hh(d(y(X))))
    b.dline = d(y(b.X))
    return r_["T"]


def nline(X, z, q, ax):
    """axis of two charges at z1<z2 on the line ax (unit vector): the exact Coulomb field, equal (q=1) or opposite (q=-1)"""
    ax = np.asarray(ax, float)
    t = np.array([0, 0, 1.0]) if abs(ax[2]) < 0.9 else np.array([1.0, 0, 0])
    e1 = np.cross(ax, t)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(ax, e1)
    Z = X @ ax
    x, y = X @ e1, X @ e2
    rho = np.hypot(x, y) + 1e-12
    c1 = (Z - z[0]) / np.sqrt(rho**2 + (Z - z[0]) ** 2)
    c2 = (Z - z[1]) / np.sqrt(rho**2 + (Z - z[1]) ** 2)
    mid = 0.5 * (z[0] + z[1])
    if q > 0:
        ca = np.where(Z < mid, 1 + c1 + c2, 1 - c1 - c2)
        sg = np.where(Z < mid, 1, -1)
    else:
        ca = c1 - c2 - 1
        sg = 1.0
    sa = np.sqrt(np.clip(1 - ca * ca, 0, None))
    return (
        (x / rho * sa)[..., None] * e1
        + (sg * y / rho * sa)[..., None] * e2
        + np.clip(ca, -1, 1)[..., None] * ax
    )


def pair(b, d, q, ax=(1, 0, 0)):
    r_, s, K = sol(b.k)
    ax = np.asarray(ax, float) / np.linalg.norm(ax)
    z = [-d / 2, d / 2]
    p = [z[0] * ax, z[1] * ax]
    b.start(
        lambda X: nline(X, z, q, ax),
        uni(lambda X: s(rad(X, p[0])) * s(rad(X, p[1]))),
        lambda X: 1 - (1 - K(rad(X, p[0]))) * (1 - K(rad(X, p[1]))),
    )
    return p


def outside(pos, q, L, v=None):
    """energy outside the box |x_i| < L_i of resting charges (or of one moving with v): 2 c4 int (B^2 + E^2), B = sum q r/r^3"""
    from numpy.polynomial.legendre import leggauss

    x, w = leggauss(48)
    u, wu = leggauss(32)
    u = 0.5 * (u + 1)
    wu = 0.5 * wu
    S = 0.0
    A, B_ = np.meshgrid(x, x, indexing="ij")
    W = np.outer(w, w)
    L = np.broadcast_to(np.asarray(L, float), (3,))
    v = None if v is None else np.asarray(v, float)
    for ax in range(3):
        o = [i for i in range(3) if i != ax]
        for sg in (-1, 1):
            dr = np.zeros(A.shape + (3,))
            dr[..., ax] = sg * L[ax]
            dr[..., o[0]] = A * L[o[0]]
            dr[..., o[1]] = B_ * L[o[1]]
            vol = L.prod()
            for ui, wi in zip(u, wu):
                X = dr / ui
                if v is None:
                    F = sum(
                        qi * (X - p) / np.maximum(((X - p) ** 2).sum(-1), 1e-9)[..., None] ** 1.5
                        for p, qi in zip(np.asarray(pos, float), q)
                    )
                    f2 = (F**2).sum(-1)
                else:
                    Y = X - np.asarray(pos[0], float)
                    y = lam(v)(Y)
                    g = 1 / np.sqrt(1 - v @ v)
                    F = g * Y / np.maximum((y**2).sum(-1), 1e-9)[..., None] ** 1.5
                    f2 = (F**2).sum(-1) + (np.cross(v, F) ** 2).sum(-1)
                S += (W * f2).sum() * vol * wi / ui**4
    return 2 * S
