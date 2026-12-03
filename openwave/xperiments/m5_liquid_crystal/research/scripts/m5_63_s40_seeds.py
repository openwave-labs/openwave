"""M5.63 stage S at delta = 0.4: the new constructions of the controls (plan sections S40.5, S40.6 of
m5_63_task_details.md). Every other seed and control field is that of m5_63_s_seeds.py, unchanged.

The three-line construction (S40.6). Lines along x at (0, s), (0, 0), (0, -s) in the cross-section coordinates
(y, z). The outer two each live in their half-plane beyond z = +-s/2, with an image across it (the construction of
m5_63_s_seeds.two_lines_x). The middle one lives in the strip |z| <= s/2; its angle is that of a line at u = 1 with
its image at u = -1 under the conformal map

    u = exp(pi (y + i z) / s)

of the strip onto the half-plane Re u > 0, measured as in two_lines_x (the angle vanishes on the mirror line,
here Re u = 0, which is the boundary z = +-s/2 of the strip), so that every angle vanishes on the cell boundaries.
Each cell is blended by its own line (D' with w = 1 - exp(-(r / r_s)^2), r the distance to the cell's line).

The cube with different cross-sections (S40.6): the planes of reader (k) nearest x = 0, +-1 carry one cross-section,
every other plane of x (those nearest +-2 among them) another.
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m5_62_e_seeds as SD  # noqa: E402


def _half_line(Y, Z, delta, pos_z, sgn, cls, rs):
    """A line at (0, pos_z) living in the half-plane sgn * z > sgn * pos_z / 2, with its image across z = pos_z / 2.
    Returns (in_cell mask, the rotation field, the diagonal D')."""
    zb = 0.5 * pos_z
    xi = sgn * (Z - zb)  # the coordinate along the normal of the mirror line, pointing toward the line
    eta = Y
    xk = sgn * (pos_z - zb)
    th = 0.5 * (np.arctan2(xi - xk, eta) - np.arctan2(-xi - xk, eta))
    cell = xi > 0
    th = np.where(cell, th, 0.0)
    r = np.sqrt(Y * Y + (Z - pos_z) ** 2)
    a = SD.AXIS[cls]
    return cell, SD.rot(a, th), SD.blend(delta, a, SD.weight(r, rs))


def three_lines_x(X, Y, Z, delta, s, lines):
    """Three parallel lines along x: lines = [top at (0, s), middle at (0, 0), bottom at (0, -s)], each
    dict(cls, rs)."""
    top, mid, bot = lines
    lam = SD.dvals(delta)
    d = np.broadcast_to(lam, np.shape(Y) + (3,)).copy()
    c1, R1, d1 = _half_line(Y, Z, delta, s, 1.0, top["cls"], top["rs"])
    c3, R3, d3 = _half_line(Y, Z, delta, -s, -1.0, bot["cls"], bot["rs"])
    c2 = ~(c1 | c3)
    # the middle cell: the conformal map of the strip |z| <= s/2 onto Re u > 0
    yy = np.clip(Y, -40.0 * s / np.pi, 40.0 * s / np.pi)
    mag = np.exp(np.pi * yy / s)
    ure, uim = mag * np.cos(np.pi * Z / s), mag * np.sin(np.pi * Z / s)
    th2 = 0.5 * (np.arctan2(ure - 1.0, uim) - np.arctan2(-ure - 1.0, uim))
    th2 = np.where(c2, th2, 0.0)
    a2 = SD.AXIS[mid["cls"]]
    R2 = SD.rot(a2, th2)
    d2 = SD.blend(delta, a2, SD.weight(np.sqrt(Y * Y + Z * Z), mid["rs"]))
    d = np.where(c1[..., None], d1, d)
    d = np.where(c2[..., None], d2, d)
    d = np.where(c3[..., None], d3, d)
    # at each point at most one rotation differs from the identity (each vanishes outside its own cell)
    M = SD.compose(R2, d)
    M = np.einsum("...ik,...kl,...jl->...ij", R1, M, R1)
    M = np.einsum("...ik,...kl,...jl->...ij", R3, M, R3)
    return M


def mixed_cube(x, plane_idx_A, pA, pB):
    """The cube (N, N, N, 6) whose planes plane_idx_A carry the cross-section pA and every other plane pB."""
    N = len(x)
    cube = np.empty((N,) + pA.shape, float)
    cube[:] = pB[None]
    for i in plane_idx_A:
        cube[i] = pA
    return cube
