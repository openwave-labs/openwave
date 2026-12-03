"""M5.64: the action of the plan (equations (1) and (2) of m5_64_task_details.md, section 2), the hard branch's
chain rule, the seed of stage S, and the energy density used by the readers.

The field is a real symmetric 3 x 3 matrix M on an N^3 grid of half-width 6, spacing h = 12 / (N - 1), the outer shell
held at the vacuum Lambda = diag(1, 0.4, 0). With the mirror-averaged nearest-bond stencil of M5.42
(m5_42_eq42.kernel, imported unchanged, with L1 = c2 = 1, kappa = c4 = 4, v = 0):

    E = h^3 sum_n [ c2 sum_i |d_i M|^2 + c4 sum_{i<j} |[d_i M, d_j M]|^2 + W(M_n) ]                         (1)
    W = K [ (1 - (g12 / s12)^2)^2 + (1 - (g23 / s23)^2)^2 ] + w (tr M / 3 - 1.4 / 3)^2,   w = 10              (2)

with the eigenvalues l1 >= l2 >= l3, g12 = l1 - l2, g23 = l2 - l3, s12 = 0.6, s23 = 0.4. The gradient of W is
sum_k (dW / dl_k) v_k v_k^T (a cyclic Jacobi eigen-solve per node, new code); where two eigenvalues agree to 1e-10 the
pair's two terms are replaced by their mean times the projector on the pair's plane (three equal: the mean of the
three times the identity).

The hard branch: the spectrum frozen at Lambda, a quaternion per node, M = R(q^) Lambda R(q^)^T with q^ = q / |q|,
so M = r1 r1^T + 0.4 r2 r2^T with r1, r2 the first two columns of R(q^); the gradient over q by the chain rule.

The seed (section 5): f = pi (1 - s)^3 (1 + 3 s), s = min(r / 4, 1), q = (cos f, sin f rhat), M = R(q) Lambda R(q)^T,
centred on the box centre, plus 1e-3 times a standard normal field (generator seeded 6401) on every interior component
(on the hard rows added to q, then normalized).
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from numba import njit  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m5_42_eq42 as Q  # noqa: E402

C2 = 1.0
C4 = 4.0
S12 = 0.6
S23 = 0.4
LAM = np.array([1.0, 0.4, 0.0])
W_PIN = 10.0
TRACE0 = 1.4
HALF = 6.0
DEGEN = 1e-10
SEED_NOISE = 6401
FLOOR = 12.0 * np.sqrt(C2 * C4) * (S12 * (S12 + S23) * S23) * 16.0 * np.pi ** 2  # equation (3): 909.58


def grid(N, half=HALF):
    x = np.linspace(-half, half, N)
    return x, x[1] - x[0]


def from6(m6):
    return Q.from6(m6)


def to6(M):
    return Q.to6(M)


# ----------------------------------------------------------------------------- the 3 x 3 eigen-solve

@njit(cache=True, inline="always")
def jacobi3(A, lam, V):
    """Cyclic Jacobi on a symmetric 3 x 3 matrix A (not modified). lam receives the eigenvalues in descending order,
    V the unit eigenvectors as columns in the same order."""
    a00 = A[0, 0]
    a11 = A[1, 1]
    a22 = A[2, 2]
    a01 = 0.5 * (A[0, 1] + A[1, 0])
    a02 = 0.5 * (A[0, 2] + A[2, 0])
    a12 = 0.5 * (A[1, 2] + A[2, 1])
    v = np.eye(3)
    for sweep in range(60):
        off = a01 * a01 + a02 * a02 + a12 * a12
        scale = a00 * a00 + a11 * a11 + a22 * a22 + off
        if off <= 1e-36 * scale or off == 0.0:
            break
        for pq in range(3):
            if pq == 0:
                apq = a01
                app = a00
                aqq = a11
            elif pq == 1:
                apq = a02
                app = a00
                aqq = a22
            else:
                apq = a12
                app = a11
                aqq = a22
            if apq == 0.0:
                continue
            theta = (aqq - app) / (2.0 * apq)
            if abs(theta) > 1e150:
                t = 0.5 / theta
            else:
                t = 1.0 / (abs(theta) + np.sqrt(theta * theta + 1.0))
                if theta < 0.0:
                    t = -t
            c = 1.0 / np.sqrt(t * t + 1.0)
            s = t * c
            if pq == 0:
                # rotate rows / columns 0, 1; other index 2
                a00 = app - t * apq
                a11 = aqq + t * apq
                a01 = 0.0
                r0 = a02
                r1 = a12
                a02 = c * r0 - s * r1
                a12 = s * r0 + c * r1
                for k in range(3):
                    x0 = v[k, 0]
                    x1 = v[k, 1]
                    v[k, 0] = c * x0 - s * x1
                    v[k, 1] = s * x0 + c * x1
            elif pq == 1:
                a00 = app - t * apq
                a22 = aqq + t * apq
                a02 = 0.0
                r0 = a01
                r1 = a12
                a01 = c * r0 - s * r1
                a12 = s * r0 + c * r1
                for k in range(3):
                    x0 = v[k, 0]
                    x1 = v[k, 2]
                    v[k, 0] = c * x0 - s * x1
                    v[k, 2] = s * x0 + c * x1
            else:
                a11 = app - t * apq
                a22 = aqq + t * apq
                a12 = 0.0
                r0 = a01
                r1 = a02
                a01 = c * r0 - s * r1
                a02 = s * r0 + c * r1
                for k in range(3):
                    x0 = v[k, 1]
                    x1 = v[k, 2]
                    v[k, 1] = c * x0 - s * x1
                    v[k, 2] = s * x0 + c * x1
    d0 = a00
    d1 = a11
    d2 = a22
    # sort descending
    i0 = 0
    i1 = 1
    i2 = 2
    dd = np.empty(3)
    dd[0] = d0
    dd[1] = d1
    dd[2] = d2
    if dd[i0] < dd[i1]:
        i0, i1 = i1, i0
    if dd[i0] < dd[i2]:
        i0, i2 = i2, i0
    if dd[i1] < dd[i2]:
        i1, i2 = i2, i1
    lam[0] = dd[i0]
    lam[1] = dd[i1]
    lam[2] = dd[i2]
    for k in range(3):
        V[k, 0] = v[k, i0]
        V[k, 1] = v[k, i1]
        V[k, 2] = v[k, i2]


@njit(cache=True)
def eig_field(M, lam, F):
    """Eigenvalues (descending) and eigenvector columns at every node of M (N, N, N, 3, 3)."""
    N0, N1, N2 = M.shape[0], M.shape[1], M.shape[2]
    L = np.empty(3)
    V = np.empty((3, 3))
    for i in range(N0):
        for j in range(N1):
            for k in range(N2):
                jacobi3(M[i, j, k], L, V)
                for a in range(3):
                    lam[i, j, k, a] = L[a]
                    for b in range(3):
                        F[i, j, k, a, b] = V[a, b]


# ----------------------------------------------------------------------------- the gap potential W

@njit(cache=True)
def wpot(M, K, w, need_grad, gW, pair_rule, rand_angle):
    """Equation (2) summed over the nodes (without h^3): returns (W12, W23, Wpin). With need_grad, gW receives dW/dM
    (symmetric, nine entries) per node. pair_rule False is the failing input of control C5: at a degenerate pair the
    eigenvectors are turned in the pair's plane by rand_angle[node] and the one-sided formula is used."""
    N0, N1, N2 = M.shape[0], M.shape[1], M.shape[2]
    L = np.empty(3)
    V = np.empty((3, 3))
    d = np.empty(3)
    W12 = 0.0
    W23 = 0.0
    WP = 0.0
    for i in range(N0):
        for j in range(N1):
            for k in range(N2):
                A = M[i, j, k]
                tr = A[0, 0] + A[1, 1] + A[2, 2]
                pin = tr / 3.0 - TRACE0 / 3.0
                WP += w * pin * pin
                jacobi3(A, L, V)
                g12 = L[0] - L[1]
                g23 = L[1] - L[2]
                u12 = 1.0 - (g12 / S12) ** 2
                u23 = 1.0 - (g23 / S23) ** 2
                W12 += K * u12 * u12
                W23 += K * u23 * u23
                if not need_grad:
                    continue
                dg12 = K * 2.0 * u12 * (-2.0 * g12 / (S12 * S12))
                dg23 = K * 2.0 * u23 * (-2.0 * g23 / (S23 * S23))
                d[0] = dg12
                d[1] = -dg12 + dg23
                d[2] = -dg23
                deg01 = (L[0] - L[1]) < DEGEN
                deg12 = (L[1] - L[2]) < DEGEN
                if pair_rule:
                    if deg01 and deg12:
                        m = (d[0] + d[1] + d[2]) / 3.0
                        d[0] = m
                        d[1] = m
                        d[2] = m
                    elif deg01:
                        m = 0.5 * (d[0] + d[1])
                        d[0] = m
                        d[1] = m
                    elif deg12:
                        m = 0.5 * (d[1] + d[2])
                        d[1] = m
                        d[2] = m
                else:
                    if deg01 or deg12:
                        p = 0 if deg01 else 1
                        c = np.cos(rand_angle[i, j, k])
                        s = np.sin(rand_angle[i, j, k])
                        for r in range(3):
                            x0 = V[r, p]
                            x1 = V[r, p + 1]
                            V[r, p] = c * x0 - s * x1
                            V[r, p + 1] = s * x0 + c * x1
                for a in range(3):
                    for b in range(3):
                        gW[i, j, k, a, b] = d[0] * V[a, 0] * V[b, 0] + d[1] * V[a, 1] * V[b, 1] + d[2] * V[a, 2] * V[b, 2]
                    gW[i, j, k, a, a] += w * 2.0 * pin / 3.0
    return W12, W23, WP


# ----------------------------------------------------------------------------- the energy density per node

@njit(cache=True)
def edens(M, h, c2, c4, out2, out4):
    """The density of the two gradient terms per node, attributed to the node where the kernel evaluates them
    (h^3 sum out2 = U2, h^3 sum out4 = U4 of m5_42_eq42.kernel with the averaged stencil)."""
    N = M.shape[0]
    D = np.zeros((3, 2, 3, 3))
    val = np.zeros((3, 2), dtype=np.bool_)
    T = np.zeros((3, 3))
    C = np.zeros((3, 3))
    idx = np.zeros(3, dtype=np.int64)
    w8 = 0.125
    for i in range(N):
        for j in range(N):
            for k in range(N):
                idx[0] = i
                idx[1] = j
                idx[2] = k
                for ax in range(3):
                    val[ax, 0] = idx[ax] > 0
                    val[ax, 1] = idx[ax] < N - 1
                for ax in range(3):
                    for s in range(2):
                        if val[ax, s]:
                            ii = i
                            jj = j
                            kk = k
                            st = 2 * s - 1
                            if ax == 0:
                                ii += st
                            elif ax == 1:
                                jj += st
                            else:
                                kk += st
                            for a in range(3):
                                for b in range(3):
                                    D[ax, s, a, b] = (M[ii, jj, kk, a, b] - M[i, j, k, a, b]) / h
                e2 = 0.0
                for ax in range(3):
                    o1 = (ax + 1) % 3
                    o2 = (ax + 2) % 3
                    for s in range(2):
                        if not val[ax, s]:
                            continue
                        wd = 0.0
                        for p in range(2):
                            if val[o1, p]:
                                for q in range(2):
                                    if val[o2, q]:
                                        wd += w8
                        s2 = 0.0
                        for a in range(3):
                            for b in range(3):
                                s2 += D[ax, s, a, b] * D[ax, s, a, b]
                        e2 += wd * s2
                e4 = 0.0
                for ax in range(3):
                    bx = (ax + 1) % 3
                    cx = (ax + 2) % 3
                    for s in range(2):
                        if not val[ax, s]:
                            continue
                        for t in range(2):
                            if not val[bx, t]:
                                continue
                            wc = 0.0
                            for q in range(2):
                                if val[cx, q]:
                                    wc += w8
                            if wc <= 0.0:
                                continue
                            for a in range(3):
                                for b in range(3):
                                    acc = 0.0
                                    for m in range(3):
                                        acc += D[ax, s, a, m] * D[bx, t, m, b] - D[bx, t, a, m] * D[ax, s, m, b]
                                    C[a, b] = acc
                            s2 = 0.0
                            for a in range(3):
                                for b in range(3):
                                    s2 += C[a, b] * C[a, b]
                            e4 += wc * s2
                out2[i, j, k] = c2 * e2
                out4[i, j, k] = c4 * e4
    return 0


@njit(cache=True)
def wdens(M, K, w, out):
    """W per node (equation (2))."""
    N0, N1, N2 = M.shape[0], M.shape[1], M.shape[2]
    L = np.empty(3)
    V = np.empty((3, 3))
    for i in range(N0):
        for j in range(N1):
            for k in range(N2):
                A = M[i, j, k]
                jacobi3(A, L, V)
                tr = A[0, 0] + A[1, 1] + A[2, 2]
                u12 = 1.0 - ((L[0] - L[1]) / S12) ** 2
                u23 = 1.0 - ((L[1] - L[2]) / S23) ** 2
                out[i, j, k] = K * (u12 * u12 + u23 * u23) + w * (tr / 3.0 - TRACE0 / 3.0) ** 2
    return 0


# ----------------------------------------------------------------------------- quaternions and frames

def qmul(a, b):
    w1, x1, y1, z1 = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    w2, x2, y2, z2 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


def qconj(a):
    return a * np.array([1.0, -1.0, -1.0, -1.0])


def rot_of_q(q):
    """Rotation matrices of unit quaternions (w, x, y, z): R v = q v q*."""
    a, b, c, d = np.moveaxis(q, -1, 0)
    return np.stack([np.stack([a * a + b * b - c * c - d * d, 2 * (b * c - a * d), 2 * (b * d + a * c)], -1),
                     np.stack([2 * (b * c + a * d), a * a - b * b + c * c - d * d, 2 * (c * d - a * b)], -1),
                     np.stack([2 * (b * d - a * c), 2 * (c * d + a * b), a * a - b * b - c * c + d * d], -1)], -2)


def field_of_R(R, lam=LAM):
    lam = np.asarray(lam, float)
    if lam.ndim == 1:
        return np.einsum("...ia,a,...ja->...ij", R, lam, R)
    return np.einsum("...ia,...a,...ja->...ij", R, lam, R)


def field_of_q(q, lam=LAM):
    return field_of_R(rot_of_q(q), lam)


def tex_q(X, Y, Z, degree=1, Rc=4.0, centre=(0.0, 0.0, 0.0)):
    """The kit's profile f = degree pi (1 - s)^3 (1 + 3 s), s = min(r / Rc, 1), on q = (cos f, sin f rhat)."""
    x, y, z = X - centre[0], Y - centre[1], Z - centre[2]
    r = np.sqrt(x * x + y * y + z * z)
    s = np.clip(r / Rc, 0.0, 1.0)
    f = degree * np.pi * (1 - s) ** 3 * (1 + 3 * s)
    rr = np.maximum(r, 1e-300)
    return np.stack([np.cos(f), np.sin(f) * x / rr, np.sin(f) * y / rr, np.sin(f) * z / rr], -1)


def mesh(N):
    x, h = grid(N)
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    return x, h, X, Y, Z


def seed_q(N, noise=True):
    """The seed as a quaternion field (the hard rows' variable), faces at q = 1."""
    x, h, X, Y, Z = mesh(N)
    q = tex_q(X, Y, Z)
    if noise:
        rng = np.random.default_rng(SEED_NOISE)
        q[1:-1, 1:-1, 1:-1] += 1e-3 * rng.standard_normal((N - 2, N - 2, N - 2, 4))
        q /= np.linalg.norm(q, axis=-1, keepdims=True)
    return q


def seed_m6(N, noise=True):
    """The seed as six components (the soft rows' variable), faces at Lambda."""
    x, h, X, Y, Z = mesh(N)
    m6 = to6(field_of_q(tex_q(X, Y, Z)))
    if noise:
        rng = np.random.default_rng(SEED_NOISE)
        m6[1:-1, 1:-1, 1:-1] += 1e-3 * rng.standard_normal((N - 2, N - 2, N - 2, 6))
    return m6


# ----------------------------------------------------------------------------- the energies

class Soft:
    """Equations (1) and (2) over the six components; faces held."""

    def __init__(self, N, K, w=W_PIN, half=HALF):
        self.N, self.K, self.w = N, float(K), float(w)
        self.x, self.h = grid(N, half)
        self.G = np.zeros((N, N, N, 3, 3))
        self.gU = np.zeros((N, N, N, 3, 3))
        self.gI = np.zeros((1, 1, 1, 3, 3))
        self.gW = np.zeros((N, N, N, 3, 3))
        self.idn = np.zeros((N, N, N))
        self.mask = np.zeros((N, N, N), bool)
        self.mask[1:-1, 1:-1, 1:-1] = True
        self.shape = (N, N, N, 6)
        self.pair_rule = True
        self.rand_angle = np.zeros((1, 1, 1))

    def evaluate(self, m6, need_grad=True):
        M = from6(np.asarray(m6, float).reshape(self.shape))
        h3 = self.h ** 3
        U2, U4, _, _, _ = Q.kernel(M, self.G, Q.AVERAGED, self.h, C2, C4, 0.0, 0.0, 0.0, 0.0, need_grad, False,
                                   0.0, 0.0, 0.0, self.gU, self.gI, self.idn)
        ra = self.rand_angle if self.rand_angle.shape[0] == self.N else np.zeros((self.N, self.N, self.N))
        W12, W23, WP = wpot(M, self.K, self.w, need_grad, self.gW, self.pair_rule, ra)
        out = dict(U2=U2, U4=U4, W12=h3 * W12, W23=h3 * W23, Wpin=h3 * WP)
        out["E"] = U2 + U4 + out["W12"] + out["W23"] + out["Wpin"]
        if need_grad:
            g = self.gU + h3 * self.gW
            out["grad"] = Q.grad_to6(g) * self.mask[..., None]
        return out


def q_to_M(q):
    """M = r1 r1^T + 0.4 r2 r2^T with r1, r2 the first two columns of R(q / |q|); returns M, qhat, |q|, r1, r2."""
    n = np.linalg.norm(q, axis=-1)
    qh = q / n[..., None]
    a, b, c, d = np.moveaxis(qh, -1, 0)
    r1 = np.stack([a * a + b * b - c * c - d * d, 2 * (b * c + a * d), 2 * (b * d - a * c)], -1)
    r2 = np.stack([2 * (b * c - a * d), a * a - b * b + c * c - d * d, 2 * (c * d + a * b)], -1)
    M = LAM[0] * np.einsum("...i,...j->...ij", r1, r1) + LAM[1] * np.einsum("...i,...j->...ij", r2, r2)
    return M, qh, n, r1, r2


class Hard:
    """Equation (1) on the frozen spectrum (W = 0 there); the variable is a quaternion per node; faces held."""

    def __init__(self, N, half=HALF):
        self.N = N
        self.x, self.h = grid(N, half)
        self.G = np.zeros((N, N, N, 3, 3))
        self.gU = np.zeros((N, N, N, 3, 3))
        self.gI = np.zeros((1, 1, 1, 3, 3))
        self.idn = np.zeros((N, N, N))
        self.mask = np.zeros((N, N, N), bool)
        self.mask[1:-1, 1:-1, 1:-1] = True
        self.shape = (N, N, N, 4)

    def M_of(self, q4):
        return q_to_M(np.asarray(q4, float).reshape(self.shape))[0]

    def evaluate(self, q4, need_grad=True):
        q = np.asarray(q4, float).reshape(self.shape)
        M, qh, n, r1, r2 = q_to_M(q)
        U2, U4, _, _, _ = Q.kernel(M, self.G, Q.AVERAGED, self.h, C2, C4, 0.0, 0.0, 0.0, 0.0, need_grad, False,
                                   0.0, 0.0, 0.0, self.gU, self.gI, self.idn)
        out = dict(U2=U2, U4=U4, W12=0.0, W23=0.0, Wpin=0.0, E=U2 + U4)
        if need_grad:
            S = self.gU + np.swapaxes(self.gU, -1, -2)
            g1 = LAM[0] * np.einsum("...ij,...j->...i", S, r1)
            g2 = LAM[1] * np.einsum("...ij,...j->...i", S, r2)
            a, b, c, d = np.moveaxis(qh, -1, 0)
            # d r1 / d(a, b, c, d) and d r2 / d(a, b, c, d), each a 3-vector
            J1 = [(2 * a, 2 * d, -2 * c), (2 * b, 2 * c, 2 * d), (-2 * c, 2 * b, -2 * a), (-2 * d, 2 * a, 2 * b)]
            J2 = [(-2 * d, 2 * a, 2 * b), (2 * c, -2 * b, 2 * a), (2 * b, 2 * c, 2 * d), (-2 * a, -2 * d, 2 * c)]
            gh = np.stack([g1[..., 0] * J1[k][0] + g1[..., 1] * J1[k][1] + g1[..., 2] * J1[k][2]
                           + g2[..., 0] * J2[k][0] + g2[..., 1] * J2[k][1] + g2[..., 2] * J2[k][2] for k in range(4)], -1)
            gq = (gh - (gh * qh).sum(-1, keepdims=True) * qh) / n[..., None]
            out["grad"] = gq * self.mask[..., None]
        return out


def energy_density(M, K, w=W_PIN):
    """Per node: the density of E (E = h^3 sum), and the totals of its parts (without h^3)."""
    N = M.shape[0]
    x, h = grid(N)
    o2 = np.zeros((N, N, N))
    o4 = np.zeros((N, N, N))
    edens(M, h, C2, C4, o2, o4)
    ow = np.zeros((N, N, N))
    if K is not None:
        wdens(M, float(K), float(w), ow)
    return o2 + o4 + ow, o2, o4, ow
