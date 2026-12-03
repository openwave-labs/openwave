"""M5.63 stage S: the seeds of the static rows and the control fields (plan sections S.2, S.4, S.5 of
m5_63_task_details.md).

The vacuum is D = diag(1, delta, 0) with eigenvectors e1, e2, e3; a half-turn line about e_a is named I, J, K for
a = 1, 2, 3. Every line of this stage runs along the box axis x; its cross-section coordinates are (y, z).

The analytic line (part E's calib_line_M): a line of class a at (y0, z0) with core blend r_s,

    M = R_a(theta) D' R_a(theta)^T,    theta = 1/2 atan2(z - z0, y - y0)

D' the vacuum with the two eigenvalues turned by the line replaced by m +- w Delta / 2 (m their mean, Delta their
difference, w = 1 - exp(-(r / r_s)^2), r the distance to the line).

Two parallel lines with disjoint supports (part E's strands_M, with one core blend per line): the plane bisecting
the two lines splits the cross-section; each line's angle lives in its own half with an image across the
bisector, and D' there is blended by that half's line with that line's own r_s.

The tilted seed of S.4:

    M_T(x) = R_t(x) M_R(x) R_t(x)^T,   R_t = exp(eps b G_1),   b = exp(-(r / 5)^2) cos^2(pi x / 2H)

M_R the analytic J line on the axis with r_s = 0.6, r the distance to the axis, H = 12, G_1 the generator of
rotations about e1. The outer shell of nodes is held at the untilted analytic line M_R.

The field of H9 (a rank exchange), with phi the angle about the axis:

    M = R_e2(phi / 2) diag(m + w / 2, b, m - w / 2) R_e2(phi / 2)^T,
    b = delta + (-0.165 - delta) s,  m = 0.5 + 0.269 s,  s = exp(-(r / 3)^2),  w = 1 - exp(-(r / 0.6)^2)

H10 (3): the analytic J line with a tube along x at (0, 3) in which the two lowest eigenvalues of each node are set
to lambda_1 and lambda_1 + (lambda_2 - lambda_1)(1 - exp(-(rho / 0.6)^2)), rho the distance to the tube's axis, the
eigenvectors kept. H10 (4): the field of H9 turned by exp(eps exp(-(r / 3)^2) G_1). H10 (5): the field of H9 with
w and phi centered at (0, s), b and m about the axis.

Every control field is independent of x: it is built on one cross-section and repeated along x (`plane_cube`), which
is the field on the whole grid.
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m5_62_e_seeds as SD  # noqa: E402

H_BOX = 12.0
RS_ROW = 0.6
TILT_WIDTH = 5.0
# H10: the record's core radii, as core blends (K at delta 0.32, 0.5; I at delta 0.32, 0.5)
BLEND_K = {0.32: 0.66, 0.5: 0.95}
BLEND_I = {0.32: 1.26, 0.5: 1.23}


def grid(h, half=H_BOX):
    """The axis of the cube of half-width `half` and spacing h, with a node on the axis."""
    return SD.axis(half, h)


# ----------------------------------------------------------------------------- lines along x

def line_x(X, Y, Z, delta, cls, rs, pos=(0.0, 0.0)):
    """The analytic line of class cls along x at (y0, z0) = pos with core blend rs."""
    return SD.line_M(Y - pos[0], Z - pos[1], X, delta, cls, rs)


def two_lines_x(X, Y, Z, delta, strands):
    """Two parallel lines along x with disjoint supports, each dict(pos=(y, z), cls, rs). The construction of part
    E's strands_M (the bisecting plane, each line's angle in its own half with its image), with one core blend per
    line."""
    p1, p2 = np.asarray(strands[0]["pos"], float), np.asarray(strands[1]["pos"], float)
    n = (p2 - p1) / np.linalg.norm(p2 - p1)
    nperp = np.array([-n[1], n[0]])
    mid = 0.5 * (p1 + p2)
    P, Q = Y, Z
    xi = (P - mid[0]) * n[0] + (Q - mid[1]) * n[1]
    eta = (P - mid[0]) * nperp[0] + (Q - mid[1]) * nperp[1]
    lam = SD.dvals(delta)
    d = np.broadcast_to(lam, np.shape(X) + (3,)).copy()
    Rs = []
    for s in strands:
        xk = float(np.dot(np.asarray(s["pos"], float) - mid, n))
        side = (xi > 0) if xk > 0 else (xi <= 0)
        a = SD.AXIS[s["cls"]]
        th = 0.5 * (np.arctan2(xi - xk, eta) - np.arctan2(-xi - xk, eta))
        th = np.where(side, th, 0.0)
        r = np.sqrt(eta * eta + (xi - xk) ** 2)
        d = np.where(side[..., None], SD.blend(delta, a, SD.weight(r, s["rs"])), d)
        Rs.append(SD.rot(a, th))
    return SD.compose(Rs[1], d, Rs[0])


# ----------------------------------------------------------------------------- the seeds of the rows (S.4, S.6)

def tilt_angle(X, Y, Z, eps, half=H_BOX):
    r = np.sqrt(Y * Y + Z * Z)
    return eps * np.exp(-(r / TILT_WIDTH) ** 2) * np.cos(np.pi * X / (2 * half)) ** 2


def tilted_M(X, Y, Z, delta, eps, half=H_BOX):
    MR = line_x(X, Y, Z, delta, "J", RS_ROW)
    if eps == 0.0:
        return MR
    Rt = SD.rot(0, tilt_angle(X, Y, Z, eps, half))
    return np.einsum("...ik,...kl,...jl->...ij", Rt, MR, Rt)


def row_seed(x, delta, cls, eps):
    """The seed of a row on the cube axis x: the analytic line of class cls (r_s = 0.6) on the axis, tilted by eps
    (J only), the outer shell of nodes held at the untilted analytic line."""
    half = float(x[-1])
    if cls == "J":
        m6 = SD.grid_m6(x, lambda X, Y, Z: tilted_M(X, Y, Z, delta, eps, half))
    else:
        assert eps == 0.0
        m6 = SD.grid_m6(x, lambda X, Y, Z: line_x(X, Y, Z, delta, cls, RS_ROW))
    if eps != 0.0:
        un = SD.grid_m6(x, lambda X, Y, Z: line_x(X, Y, Z, delta, "J", RS_ROW))
        shell = np.ones(m6.shape[:3], bool)
        shell[1:-1, 1:-1, 1:-1] = False
        m6[shell] = un[shell]
    return m6


# ----------------------------------------------------------------------------- the control fields (S.5)

def h9_M(X, Y, Z, delta, core=(0.0, 0.0)):
    """The field of H9. core: the center of w and phi (H10 (5)); b and m are always about the axis."""
    r = np.sqrt(Y * Y + Z * Z)
    s = np.exp(-(r / 3.0) ** 2)
    b = delta + (-0.165 - delta) * s
    m = 0.5 + 0.269 * s
    rc = np.sqrt((Y - core[0]) ** 2 + (Z - core[1]) ** 2)
    w = 1.0 - np.exp(-(rc / 0.6) ** 2)
    phi = np.arctan2(Z - core[1], Y - core[0])
    d = np.stack([m + 0.5 * w, b, m - 0.5 * w], -1)
    return SD.compose(SD.rot(1, 0.5 * phi), d)


def h9_crossing_radius(delta):
    """The radius at which the two lowest branches of the field of H9 cross (b = m - w / 2)."""
    r = np.linspace(0.01, 10.0, 200001)
    s = np.exp(-(r / 3.0) ** 2)
    f = (delta + (-0.165 - delta) * s) - (0.5 + 0.269 * s - 0.5 * (1.0 - np.exp(-(r / 0.6) ** 2)))
    k = np.where(np.sign(f[:-1]) != np.sign(f[1:]))[0]
    return [float(r[i]) for i in k]


def h9_turned_M(X, Y, Z, delta, eps):
    """H10 (4): the field of H9 turned by exp(eps exp(-(r / 3)^2) G_1)."""
    M = h9_M(X, Y, Z, delta)
    r = np.sqrt(Y * Y + Z * Z)
    R = SD.rot(0, eps * np.exp(-(r / 3.0) ** 2))
    return np.einsum("...ik,...kl,...jl->...ij", R, M, R)


def tube_M(X, Y, Z, delta, pos=(0.0, 3.0)):
    """H10 (3): the analytic J line (r_s 0.6) with the two lowest eigenvalues blended in a tube along x at pos."""
    M = line_x(X, Y, Z, delta, "J", RS_ROW)
    lam, vec = np.linalg.eigh(M)
    rho = np.sqrt((Y - pos[0]) ** 2 + (Z - pos[1]) ** 2)
    f = 1.0 - np.exp(-(rho / 0.6) ** 2)
    lam = lam.copy()
    lam[..., 1] = lam[..., 0] + (lam[..., 1] - lam[..., 0]) * f
    return np.einsum("...ak,...k,...bk->...ab", vec, lam, vec)


def k_and_i(X, Y, Z, delta, posK, posI, rsK, rsI):
    """H10 (2), (6), (7): a K line and an I line with disjoint supports and the given core blends."""
    return two_lines_x(X, Y, Z, delta, [dict(pos=posK, cls="K", rs=rsK), dict(pos=posI, cls="I", rs=rsI)])


# ----------------------------------------------------------------------------- x-independent fields on the cube

def plane_m6(x, fn):
    """m6 of fn(X, Y, Z) on the cross-section x = 0 of the cube axis x: (N, N, 6), indexed [y, z]."""
    Y, Z = np.meshgrid(x, x, indexing="ij")
    return SD.to6(fn(np.zeros_like(Y), Y, Z))


def plane_cube(p6):
    """The cube (N, N, N, 6) whose every plane x = const is the cross-section p6 (a read-only view)."""
    N = p6.shape[0]
    return np.broadcast_to(p6[None], (N,) + p6.shape)
