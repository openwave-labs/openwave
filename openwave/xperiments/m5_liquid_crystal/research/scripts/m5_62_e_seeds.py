"""M5.62 part E: the seeds of the line crossing (plan section E.5 of m5_62_task_details.md).

The vacuum is D = diag(1, delta, 0) with eigenvectors e1, e2, e3. A half-turn line about e_a turns the two other
eigenvectors by pi once around it; the classes are named by the axis: I about e1, J about e2, K about e3.

The pair (E.5). Line A along x at y = 0, z = z_A > 0, class a; line B along y at x = 0, z = z_B < 0, class b. Each
angle lives in its own half-space, with a zero on the midplane (an image line):

    theta_A = 1/2 [ atan2(z - z_A, y) - atan2(-z - z_A, y) ]                 (z > 0),   0 (z <= 0)
    theta_B = sgn(z_B) 1/2 [ atan2(z - z_B, x) - atan2(-z - z_B, x) ]        (z < 0),   0 (z >= 0)

In each half-space the core blend D' replaces the two eigenvalues turned by that half-space's line by
m +- w(r) Delta / 2 (m their mean, Delta their difference, w = 1 - exp(-(r / r_s)^2), r the distance to that line),
and

    M = R_A R_B D' R_B^T R_A^T,      R_A = exp(theta_A G_a),  R_B = exp(theta_B G_b)

At every node one of R_A, R_B is the identity, so the two product orders give the same field.

The motion. z_A(t) = d0 - u t, z_B(t) = -d0 + u t; each line's coordinates (its angle and core distance, and its
image's) contracted along z by gamma = (1 - u^2)^(-1/2). The rate at t = 0 is [M(tau) - M(-tau)] / 2 tau,
tau = 1e-4, times a smooth taper from 0 on the held shell to 1 at distance 2 from it.

Also here: the straight lines and the two-strand fields with disjoint supports used by the reader controls (H1 to
H8), the harmonic product (the failing input of H6), and the calibration line along x of rows R.
"""

import numpy as np

AXIS = {"I": 0, "J": 1, "K": 2}  # index of the rotation axis e_a in D = diag(1, delta, 0)
TAU = 1e-4


def dvals(delta):
    return np.array([1.0, delta, 0.0])


def rot(a, th):
    """exp(th G_a), the rotation by th about e_a, for an array of angles: (..., 3, 3)."""
    th = np.asarray(th, float)
    c, s = np.cos(th), np.sin(th)
    b, d = (a + 1) % 3, (a + 2) % 3
    R = np.zeros(th.shape + (3, 3))
    R[..., a, a] = 1.0
    R[..., b, b] = c
    R[..., d, d] = c
    R[..., b, d] = -s
    R[..., d, b] = s
    return R


def blend(delta, a, w):
    """The diagonal of D' for a line about e_a with the core weight w (array): (..., 3)."""
    lam = dvals(delta)
    i, j = [q for q in range(3) if q != a]
    hi, lo = (i, j) if lam[i] > lam[j] else (j, i)
    m, dl = 0.5 * (lam[i] + lam[j]), abs(lam[i] - lam[j])
    out = np.broadcast_to(lam, np.shape(w) + (3,)).copy()
    out[..., hi] = m + 0.5 * w * dl
    out[..., lo] = m - 0.5 * w * dl
    return out


def weight(r, rs):
    return 1.0 - np.exp(-(r / rs) ** 2)


def compose(R, d, R2=None):
    """R2 R diag(d) R^T R2^T (R2 optional)."""
    M = np.einsum("...ik,...k,...jk->...ij", R, d, R)
    if R2 is not None:
        M = np.einsum("...ik,...kl,...jl->...ij", R2, M, R2)
    return M


def to6(M):
    return np.stack([M[..., 0, 0], M[..., 0, 1], M[..., 0, 2], M[..., 1, 1], M[..., 1, 2], M[..., 2, 2]], -1)


def from6(m6):
    m6 = np.asarray(m6)
    M = np.empty(m6.shape[:-1] + (3, 3), dtype=m6.dtype)
    M[..., 0, 0] = m6[..., 0]
    M[..., 0, 1] = M[..., 1, 0] = m6[..., 1]
    M[..., 0, 2] = M[..., 2, 0] = m6[..., 2]
    M[..., 1, 1] = m6[..., 3]
    M[..., 1, 2] = M[..., 2, 1] = m6[..., 4]
    M[..., 2, 2] = m6[..., 5]
    return M


# ----------------------------------------------------------------------------- the pair of E.5

def pair_M(X, Y, Z, delta, ca, cb, d0, rs, u=0.0, t=0.0, A_on=True, B_on=True, order="AB"):
    """The field of E.5 at the points (X, Y, Z) at time t: (..., 3, 3)."""
    g = 1.0 / np.sqrt(1.0 - u * u)
    zA, zB = d0 - u * t, -d0 + u * t
    up = Z > 0
    lam = dvals(delta)
    d = np.broadcast_to(lam, X.shape + (3,)).copy()
    thA = np.zeros(X.shape)
    thB = np.zeros(X.shape)
    if A_on:
        a = AXIS[ca]
        th = 0.5 * (np.arctan2(g * (Z - zA), Y) - np.arctan2(-g * (Z + zA), Y))
        thA = np.where(up, th, 0.0)
        rA = np.sqrt(Y * Y + (g * (Z - zA)) ** 2)
        d = np.where(up[..., None], blend(delta, a, weight(rA, rs)), d)
    if B_on:
        b = AXIS[cb]
        th = np.sign(zB) * 0.5 * (np.arctan2(g * (Z - zB), X) - np.arctan2(-g * (Z + zB), X))
        thB = np.where(~up, th, 0.0)
        rB = np.sqrt(X * X + (g * (Z - zB)) ** 2)
        d = np.where((~up)[..., None], blend(delta, b, weight(rB, rs)), d)
    RA = rot(AXIS[ca], thA)
    RB = rot(AXIS[cb], thB)
    if order == "AB":
        return compose(RB, d, RA)
    return compose(RA, d, RB)


def taper(x, half_box):
    """0 on the held shell, 1 at distance 2 from it, smooth (a squared sine of the distance)."""
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    dist = np.minimum(np.minimum(half_box - np.abs(X), half_box - np.abs(Y)), half_box - np.abs(Z))
    s = np.clip(dist / 2.0, 0.0, 1.0)
    return np.sin(0.5 * np.pi * s) ** 2


def pair_state(x, delta, ca, cb, d0, rs, u, A_on=True, B_on=True, order="AB", slab=8):
    """(m6, rate6) on the cube grid x (the same axis for x, y, z), built slab by slab along the first axis.
    The rate is the central difference at +- tau, times the taper of E.5."""
    N = len(x)
    m6 = np.zeros((N, N, N, 6))
    r6 = np.zeros((N, N, N, 6))
    for i0 in range(0, N, slab):
        X, Y, Z = np.meshgrid(x[i0:i0 + slab], x, x, indexing="ij")
        m6[i0:i0 + slab] = to6(pair_M(X, Y, Z, delta, ca, cb, d0, rs, u, 0.0, A_on, B_on, order))
        if u != 0.0:
            mp = to6(pair_M(X, Y, Z, delta, ca, cb, d0, rs, u, TAU, A_on, B_on, order))
            mm = to6(pair_M(X, Y, Z, delta, ca, cb, d0, rs, u, -TAU, A_on, B_on, order))
            r6[i0:i0 + slab] = (mp - mm) / (2 * TAU)
    if u != 0.0:
        r6 *= taper(x, x[-1])[..., None]
    return m6, r6


def harmonic_product_M(X, Y, Z, delta, ca, cb, d0):
    """The failing input of H6: two harmonic half-turn fields in one support, R_A(phi_A / 2) R_B(phi_B / 2) D (...)^T,
    with no core blend."""
    thA = 0.5 * np.arctan2(Z - d0, Y)
    thB = -0.5 * np.arctan2(Z + d0, X)
    return compose(rot(AXIS[cb], thB), np.broadcast_to(dvals(delta), X.shape + (3,)), rot(AXIS[ca], thA))


# ----------------------------------------------------------------------------- straight lines and strands

def line_M(P, Q, Zl, delta, cls, rs, sense=1.0, turn=0.5):
    """A straight line whose cross-section coordinates are (P, Q) (the line at P = Q = 0), class cls, angle
    sense * turn * atan2(Q, P) about e_cls, full space (no image), core blend with r = sqrt(P^2 + Q^2).
    turn = 1 gives a full (2 pi) turn. Zl is unused (the field does not depend on the coordinate along the line)."""
    a = AXIS[cls]
    th = sense * turn * np.arctan2(Q, P)
    r = np.sqrt(P * P + Q * Q)
    return compose(rot(a, th), blend(delta, a, weight(r, rs)))


def calib_line_M(X, Y, Z, delta, cls, rs):
    """The calibration line of rows R and P: along x through the center, angle atan2(z, y) / 2."""
    return line_M(Y, Z, X, delta, cls, rs)


def strands_M(X, Y, Z, delta, strands, rs):
    """One or two straight strands along z with disjoint supports. Each strand is dict(pos=(x, y), cls, sense,
    turn). With two strands the plane that bisects them splits the space; each strand's angle lives in its own
    half, with its image across the bisector (the construction of E.5), and D' is blended by that half's strand.
    M = R_1 R_2 D' R_2^T R_1^T, one of the two the identity at every point."""
    if len(strands) == 1:
        s = strands[0]
        return line_M(X - s["pos"][0], Y - s["pos"][1], Z, delta, s["cls"], rs, s.get("sense", 1.0), s.get("turn", 0.5))
    p1, p2 = np.asarray(strands[0]["pos"], float), np.asarray(strands[1]["pos"], float)
    n = (p2 - p1) / np.linalg.norm(p2 - p1)
    nperp = np.array([-n[1], n[0]])
    mid = 0.5 * (p1 + p2)
    xi = (X - mid[0]) * n[0] + (Y - mid[1]) * n[1]
    eta = (X - mid[0]) * nperp[0] + (Y - mid[1]) * nperp[1]
    lam = dvals(delta)
    d = np.broadcast_to(lam, X.shape + (3,)).copy()
    Rs = []
    for k, s in enumerate(strands):
        xk = float(np.dot(np.asarray(s["pos"], float) - mid, n))
        side = (xi > 0) if xk > 0 else (xi <= 0)
        a = AXIS[s["cls"]]
        th = s.get("sense", 1.0) * 2 * s.get("turn", 0.5) * 0.5 * (np.arctan2(xi - xk, eta) - np.arctan2(-xi - xk, eta))
        th = np.where(side, th, 0.0)
        r = np.sqrt(eta * eta + (xi - xk) ** 2)
        d = np.where(side[..., None], blend(delta, a, weight(r, rs)), d)
        Rs.append(rot(a, th))
    return compose(Rs[1], d, Rs[0])


def grid_m6(x, fn, slab=8, dtype=float):
    """m6 of fn(X, Y, Z) -> (..., 3, 3) on the cube grid x."""
    N = len(x)
    out = np.zeros((N, N, N, 6), dtype=dtype)
    for i0 in range(0, N, slab):
        X, Y, Z = np.meshgrid(x[i0:i0 + slab], x, x, indexing="ij")
        out[i0:i0 + slab] = to6(fn(X, Y, Z))
    return out


def axis(half_box, h):
    n = int(round(2 * half_box / h)) + 1
    return np.linspace(-half_box, half_box, n)
