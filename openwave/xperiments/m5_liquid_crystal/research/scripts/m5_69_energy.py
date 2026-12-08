"""M5.69: the lattice energy of calibration D at a frozen gap on a unit quaternion per node (section 4 of
m5_69_task_details.md), its gradient, the lattice inertia tensor, the readers that act on a field, the seeds of
section 5 and the placed radial fields; controls C1, C2, C4, C7 and R3 of section 7.

The equations (numbering of the task document):

    E = h^3 sum_c (1/8) sum_{v in c} e_grad(D^(c,v)) + h^3 sum_n D_pi (1 - q_{n,0}^2) ,   D_ij = 2 L_i . L_j ,
    L_i = (q_{v_i} - q_v) / h ,   e_grad(D) = (A / 2 kappa) [det(1 + kappa D) - 1]
            = (A/2) [sigma_1(D) + kappa sigma_2(D) + kappa^2 sigma_3(D)]                                       (8)
    dE_grad / dD = (A/2) cof(1 + kappa D) ,   dE_grad / dL_i = 4 sum_j (dE_grad / dD)_ij L_j
    I_ab = A h^3 sum_c (1/8) sum_{v in c} [ 2 det K (T_a q_v) . (T_b q_v) - 4 kappa w_a^T cof(K) w_b ] ,
    K = 1 + kappa D ,   (w_a)_i = (T_a q_v) . L_i ,   T_a q = (0, e_a x qvec)                                    (9)

The cells c of the N^3 grid on [-5, 5]^3 fm (h = 10 / (N - 1)), the eight corners v of each cell, v_i the neighbor of v
along axis i inside c. The energy is evaluated on qhat = q / |q| and the gradient of E(q / |q|) over q is
(1 - qhat qhat^T) grad E(qhat) / |q| (the projection of the hard branch of m5_64_energy.Hard, as a pattern); the outer
shell is held at q = (1, 0, 0, 0) and carries no gradient. The energy is accumulated as (A/2)(s1 + kappa s2 +
kappa^2 s3) term by term, which equals the determinant form without its cancellation; the gradient carries
P = 1 + kappa (s1 1 - D) + kappa^2 cof(D) = cof(1 + kappa D).

The kernel is one compiled pass over the cells (numba, float64, one thread, no temporary arrays); a NumPy path of the
same equations is kept for control C7 only. Switches of the kernel serve the failing inputs of the controls only:
the strain factor (2), the weights of sigma_2 and sigma_3 (1, 1), the weight of the mass term (1), the cofactor replaced
by the identity (C1), one corner dropped (C7).

The readers on a field: the energy centroid and r_E on the density of (8) (the gradient part of each cell at its
center, the mass term at its node); the baryon density B0_n = det[q, d1 q, d2 q, d3 q] / (2 pi^2) by central
differences at the interior nodes, its sum h^3 sum B0 and the radius <r^2>_B about the energy centroid; the inertia
tensor (9), its eigenvalues and the spread (largest minus least over the mean); the largest link angle
arccos(q_n . q_m) over the links of the grid and the count of links above pi / 2.

The seeds (section 5): the hedgehog f = pi (1 - s)^3 (1 + 3 s), s = min(r / 2, 1), q = (cos f, sin f rhat)
(m5_64_energy.tex_q with the compact radius 2), at the box center, plus 1e-3 times a standard normal field on every
interior component (generator 6901), normalized; the deformed start: the same profile on (x e^-0.26, y e^0.26, z)
about (0.31, 0.17, 0.07) h, qvec turned by the rotation of generator 6902 (the orthogonal factor of a 3 x 3 standard
normal matrix, signs fixed by the diagonal of the triangular factor, det +1), plus 1e-2 times a standard normal field
(generator 6903), normalized.

Equation-to-code map:

    term or read                                  function
    (8) and its gradient, the projection           _kernel (numba); Lattice.evaluate, Lattice.fg
    (8) and its gradient, the NumPy path (C7)      numpy_energy
    the density of (8), centroid and r_E           _centroid_pass, centroid_rE
    the baryon density, its sum, the radius        _bdens, baryon
    (9), eigenvalues, spread                       _inertia, inertia
    the largest link angle                         _links, link_stats
    the seeds; the placed radial fields            hedgehog_seed, deformed_seed, rotation_6902; placed
    the three-grid fit X(h) = a + b h^2 + c h^4     fit3
    controls C1, C2, C4, C7, R3                     control_C1, control_C2, control_C4, control_C7, control_R3

Commands (from this folder, with the interpreter's -I flag):

    --selftest [--out FILE]                       toy-size checks of this script (not controls of the plan)
    --control C1|C2|C4|C7|R3 --out DIR            one try of the control; DIR/result.json and DIR/result_try<n>.json
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from numba import njit  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m5_64_energy as EN64  # noqa: E402
import m5_69_radial as RAD  # noqa: E402

A = RAD.A
KAP = RAD.KAP
DPI = RAD.DPI
HBARC = RAD.HBARC
MB = RAD.MB
HALF = 5.0
KDIR = RAD.KDIR
SEED_H = 6901
SEED_ROT = 6902
SEED_D = 6903
NOISE_H = 1e-3
NOISE_D = 1e-2
SQUEEZE = 0.26
OFFSET_D = (0.31, 0.17, 0.07)
RC_SEED = 2.0
BSIGN = -1.0  # fixed so that the hedgehog seed reads a positive baryon density (the script's own checks)
GRID_NS = (72, 96, 144)


def grid(N, half=HALF):
    x = np.linspace(-half, half, N)
    return x, 2.0 * half / (N - 1)


# ----------------------------------------------------------------------------- the kernel of (8)

@njit(cache=True)
def _kernel(q, qh, gr, gp, nrm, h, dfac, w2, w3, wm, cofid, drop, normalize, parts):
    """One pass: qh = q / |q| (or q itself without normalize), the energy (8) of qh with its four parts in parts[0:4]
    (E2, E4, E6, E0), gr = dE/dqhat on every node, gp = the gradient over q at the interior nodes (the projection
    (1 - qh qh^T) gr / |q|; gr itself without normalize), zero on the outer shell. Returns E."""
    N = q.shape[0]
    for i in range(N):
        for j in range(N):
            for k in range(N):
                s = 0.0
                for m in range(4):
                    s += q[i, j, k, m] * q[i, j, k, m]
                n = np.sqrt(s)
                if not normalize:
                    n = 1.0
                nrm[i, j, k] = n
                for m in range(4):
                    qh[i, j, k, m] = q[i, j, k, m] / n
                    gr[i, j, k, m] = 0.0
    ih = 1.0 / h
    w8 = h * h * h / 8.0
    k1 = KAP * w2
    k2 = KAP * KAP * w3
    gscale = w8 * A * dfac  # dE/dL_a = 2 dfac (A/2) w8 sum_b P_ab L_b
    S1 = 0.0
    S2 = 0.0
    S3 = 0.0
    L = np.empty((3, 4))
    for i in range(N - 1):
        for j in range(N - 1):
            for k in range(N - 1):
                for c in range(8):
                    if c == drop:
                        continue
                    ox = c & 1
                    oy = (c >> 1) & 1
                    oz = (c >> 2) & 1
                    vi = i + ox
                    vj = j + oy
                    vk = k + oz
                    xi = i + 1 - ox
                    yj = j + 1 - oy
                    zk = k + 1 - oz
                    for m in range(4):
                        b = qh[vi, vj, vk, m]
                        L[0, m] = (qh[xi, vj, vk, m] - b) * ih
                        L[1, m] = (qh[vi, yj, vk, m] - b) * ih
                        L[2, m] = (qh[vi, vj, zk, m] - b) * ih
                    d00 = 0.0
                    d11 = 0.0
                    d22 = 0.0
                    d01 = 0.0
                    d02 = 0.0
                    d12 = 0.0
                    for m in range(4):
                        a0 = L[0, m]
                        a1 = L[1, m]
                        a2 = L[2, m]
                        d00 += a0 * a0
                        d11 += a1 * a1
                        d22 += a2 * a2
                        d01 += a0 * a1
                        d02 += a0 * a2
                        d12 += a1 * a2
                    d00 *= dfac
                    d11 *= dfac
                    d22 *= dfac
                    d01 *= dfac
                    d02 *= dfac
                    d12 *= dfac
                    s1 = d00 + d11 + d22
                    c00 = d11 * d22 - d12 * d12
                    c11 = d00 * d22 - d02 * d02
                    c22 = d00 * d11 - d01 * d01
                    c01 = d02 * d12 - d01 * d22
                    c02 = d01 * d12 - d02 * d11
                    c12 = d01 * d02 - d00 * d12
                    s2 = c00 + c11 + c22
                    s3 = d00 * c00 + d01 * c01 + d02 * c02
                    S1 += s1
                    S2 += s2
                    S3 += s3
                    if cofid:
                        p00 = 1.0
                        p11 = 1.0
                        p22 = 1.0
                        p01 = 0.0
                        p02 = 0.0
                        p12 = 0.0
                    else:
                        p00 = 1.0 + k1 * (s1 - d00) + k2 * c00
                        p11 = 1.0 + k1 * (s1 - d11) + k2 * c11
                        p22 = 1.0 + k1 * (s1 - d22) + k2 * c22
                        p01 = -k1 * d01 + k2 * c01
                        p02 = -k1 * d02 + k2 * c02
                        p12 = -k1 * d12 + k2 * c12
                    f = gscale * ih
                    for m in range(4):
                        a0 = L[0, m]
                        a1 = L[1, m]
                        a2 = L[2, m]
                        g0 = f * (p00 * a0 + p01 * a1 + p02 * a2)
                        g1 = f * (p01 * a0 + p11 * a1 + p12 * a2)
                        g2 = f * (p02 * a0 + p12 * a1 + p22 * a2)
                        gr[xi, vj, vk, m] += g0
                        gr[vi, yj, vk, m] += g1
                        gr[vi, vj, zk, m] += g2
                        gr[vi, vj, vk, m] -= g0 + g1 + g2
    E2 = w8 * 0.5 * A * S1
    E4 = w8 * 0.5 * A * KAP * w2 * S2
    E6 = w8 * 0.5 * A * KAP * KAP * w3 * S3
    h3 = h * h * h
    E0 = 0.0
    cm = 2.0 * wm * DPI * h3
    for i in range(N):
        for j in range(N):
            for k in range(N):
                a = qh[i, j, k, 0]
                E0 += 1.0 - a * a
                gr[i, j, k, 0] -= cm * a
    E0 *= wm * DPI * h3
    for i in range(N):
        for j in range(N):
            for k in range(N):
                face = i == 0 or j == 0 or k == 0 or i == N - 1 or j == N - 1 or k == N - 1
                if face:
                    for m in range(4):
                        gp[i, j, k, m] = 0.0
                    continue
                if normalize:
                    dot = 0.0
                    for m in range(4):
                        dot += gr[i, j, k, m] * qh[i, j, k, m]
                    inv = 1.0 / nrm[i, j, k]
                    for m in range(4):
                        gp[i, j, k, m] = (gr[i, j, k, m] - dot * qh[i, j, k, m]) * inv
                else:
                    for m in range(4):
                        gp[i, j, k, m] = gr[i, j, k, m]
    parts[0] = E2
    parts[1] = E4
    parts[2] = E6
    parts[3] = E0
    return E2 + E4 + E6 + E0


class Lattice:
    """Equation (8) on an N^3 grid of half-width `half`, faces held at q = (1, 0, 0, 0). Buffers are allocated once.
    The keyword switches serve the failing inputs of the controls only."""

    def __init__(self, N, half=HALF, dfac=2.0, w2=1.0, w3=1.0, wm=1.0, cofid=False, drop=-1):
        self.N = int(N)
        self.half = float(half)
        self.x, self.h = grid(N, half)
        self.sw = (float(dfac), float(w2), float(w3), float(wm), bool(cofid), int(drop))
        self.dfac = float(dfac)
        shape = (N, N, N, 4)
        self.shape = shape
        self.q = np.zeros(shape)
        self.q[..., 0] = 1.0
        self.qh = np.empty(shape)
        self.gr = np.empty(shape)
        self.gp = np.empty(shape)
        self.nrm = np.empty((N, N, N))
        self.parts = np.zeros(4)
        self.nint = 4 * (N - 2) ** 3
        self.evals = 0

    def evaluate(self, q, normalize=True):
        """E, its parts and the gradients for the full field q (N, N, N, 4); gp (over q) and gr (over qhat) are the
        model's buffers, overwritten by the next call."""
        E = _kernel(np.ascontiguousarray(q, dtype=np.float64), self.qh, self.gr, self.gp, self.nrm, self.h, *self.sw, normalize, self.parts)
        self.evals += 1
        return E

    def set_interior(self, x):
        self.q[1:-1, 1:-1, 1:-1] = np.asarray(x).reshape(self.N - 2, self.N - 2, self.N - 2, 4)

    def fg(self, x):
        """For L-BFGS-B over the interior components: (E, gradient as a flat interior array)."""
        self.set_interior(x)
        E = self.evaluate(self.q)
        return E, np.ascontiguousarray(self.gp[1:-1, 1:-1, 1:-1]).reshape(-1)

    def interior(self, q):
        return np.ascontiguousarray(np.asarray(q)[1:-1, 1:-1, 1:-1]).reshape(-1)

    def full(self, x):
        q = self.q.copy()
        q[1:-1, 1:-1, 1:-1] = np.asarray(x).reshape(self.N - 2, self.N - 2, self.N - 2, 4)
        return q

    def part_dict(self):
        return dict(E2=float(self.parts[0]), E4=float(self.parts[1]), E6=float(self.parts[2]), E0=float(self.parts[3]))

    def gate(self):
        """G = max_n |g_n| / (A h^3) in fm^-2 on the projected gradient of the last evaluation."""
        return float(np.sqrt((self.gp * self.gp).sum(-1)).max() / (A * self.h ** 3))


# ----------------------------------------------------------------------------- the NumPy path of (8) (control C7 only)

def numpy_energy(q, h, normalize=True):
    """(E, parts, gr, gp) by array operations over the eight corner classes (the determinant and the inverse by
    numpy.linalg; no shared code with the kernel)."""
    q = np.asarray(q, float)
    N = q.shape[0]
    n = np.linalg.norm(q, axis=-1, keepdims=True) if normalize else np.ones(q.shape[:3] + (1,))
    qh = q / n
    gr = np.zeros_like(q)
    w8 = h ** 3 / 8.0
    E2 = E4 = E6 = 0.0
    for c in range(8):
        o = ((c >> 0) & 1, (c >> 1) & 1, (c >> 2) & 1)
        base = tuple(slice(oo, N - 1 + oo) for oo in o)
        nbs = []
        for ax in range(3):
            sl = list(base)
            sl[ax] = slice(1 - o[ax], N - o[ax])
            nbs.append(tuple(sl))
        qb = qh[base]
        Ls = np.stack([(qh[nb] - qb) / h for nb in nbs], -2)  # (..., 3, 4)
        D = 2.0 * np.einsum("...im,...jm->...ij", Ls, Ls)
        tr = np.trace(D, axis1=-2, axis2=-1)
        s2 = 0.5 * (tr ** 2 - np.einsum("...ij,...ji->...", D, D))
        s3 = np.linalg.det(D)
        E2 += w8 * 0.5 * A * tr.sum()
        E4 += w8 * 0.5 * A * KAP * s2.sum()
        E6 += w8 * 0.5 * A * KAP ** 2 * s3.sum()
        K = np.eye(3) + KAP * D
        P = np.linalg.det(K)[..., None, None] * np.linalg.inv(K)
        dL = w8 * 0.5 * A * 4.0 * np.einsum("...ij,...jm->...im", P, Ls)  # dE/dL_i
        for ax in range(3):
            gr[nbs[ax]] += dL[..., ax, :] / h
            gr[base] -= dL[..., ax, :] / h
    E0 = h ** 3 * DPI * (1.0 - qh[..., 0] ** 2).sum()
    gr[..., 0] -= 2.0 * h ** 3 * DPI * qh[..., 0]
    gp = (gr - (gr * qh).sum(-1, keepdims=True) * qh) / n if normalize else gr.copy()
    gp[0] = gp[-1] = 0.0
    gp[:, 0] = gp[:, -1] = 0.0
    gp[:, :, 0] = gp[:, :, -1] = 0.0
    return E2 + E4 + E6 + E0, dict(E2=E2, E4=E4, E6=E6, E0=E0), gr, gp


# ----------------------------------------------------------------------------- readers on a field

@njit(cache=True)
def _centroid_pass(q, h, x, w3, c0, c1, c2, mode, out):
    """mode 0: out = (sum e, sum e x, sum e y, sum e z); mode 1: out[0] = sum e |r - c|^2. e: the gradient part of (8)
    of each cell at its center (its eight corners' mean times h^3), the mass term of each node at the node; w3 the
    weight of sigma_3 (1; 0 for the failing input of C6)."""
    N = q.shape[0]
    ih = 1.0 / h
    h3 = h * h * h
    L = np.empty((3, 4))
    for t in range(4):
        out[t] = 0.0
    for i in range(N - 1):
        for j in range(N - 1):
            for k in range(N - 1):
                ec = 0.0
                for c in range(8):
                    ox = c & 1
                    oy = (c >> 1) & 1
                    oz = (c >> 2) & 1
                    vi = i + ox
                    vj = j + oy
                    vk = k + oz
                    for m in range(4):
                        b = q[vi, vj, vk, m]
                        L[0, m] = (q[i + 1 - ox, vj, vk, m] - b) * ih
                        L[1, m] = (q[vi, j + 1 - oy, vk, m] - b) * ih
                        L[2, m] = (q[vi, vj, k + 1 - oz, m] - b) * ih
                    d00 = d11 = d22 = d01 = d02 = d12 = 0.0
                    for m in range(4):
                        d00 += 2.0 * L[0, m] * L[0, m]
                        d11 += 2.0 * L[1, m] * L[1, m]
                        d22 += 2.0 * L[2, m] * L[2, m]
                        d01 += 2.0 * L[0, m] * L[1, m]
                        d02 += 2.0 * L[0, m] * L[2, m]
                        d12 += 2.0 * L[1, m] * L[2, m]
                    c00 = d11 * d22 - d12 * d12
                    c11 = d00 * d22 - d02 * d02
                    c22 = d00 * d11 - d01 * d01
                    s3 = d00 * c00 + d01 * (d02 * d12 - d01 * d22) + d02 * (d01 * d12 - d02 * d11)
                    ec += 0.5 * A * ((d00 + d11 + d22) + KAP * (c00 + c11 + c22) + KAP * KAP * w3 * s3)
                ec *= h3 / 8.0
                px = 0.5 * (x[i] + x[i + 1])
                py = 0.5 * (x[j] + x[j + 1])
                pz = 0.5 * (x[k] + x[k + 1])
                if mode == 0:
                    out[0] += ec
                    out[1] += ec * px
                    out[2] += ec * py
                    out[3] += ec * pz
                else:
                    out[0] += ec * ((px - c0) ** 2 + (py - c1) ** 2 + (pz - c2) ** 2)
    for i in range(N):
        for j in range(N):
            for k in range(N):
                a = q[i, j, k, 0]
                em = DPI * h3 * (1.0 - a * a)
                if mode == 0:
                    out[0] += em
                    out[1] += em * x[i]
                    out[2] += em * x[j]
                    out[3] += em * x[k]
                else:
                    out[0] += em * ((x[i] - c0) ** 2 + (x[j] - c1) ** 2 + (x[k] - c2) ** 2)


def centroid_rE(qh, x, h, w3=1.0):
    """The energy centroid and r_E on the density of (8)."""
    out = np.zeros(4)
    q = np.ascontiguousarray(qh, dtype=np.float64)
    _centroid_pass(q, h, x, w3, 0.0, 0.0, 0.0, 0, out)
    E = out[0]
    if E <= 0.0:
        return np.zeros(3), 0.0, float(E)  # the vacuum: no density, the center taken as the box center
    c = out[1:] / E
    _centroid_pass(q, h, x, w3, c[0], c[1], c[2], 1, out)
    return c, float(np.sqrt(out[0] / E)), float(E)


@njit(cache=True)
def _bdens(q, h, out):
    N = q.shape[0]
    s = 1.0 / (2.0 * h)
    M = np.empty((4, 4))
    for i in range(1, N - 1):
        for j in range(1, N - 1):
            for k in range(1, N - 1):
                for m in range(4):
                    M[m, 0] = q[i, j, k, m]
                    M[m, 1] = (q[i + 1, j, k, m] - q[i - 1, j, k, m]) * s
                    M[m, 2] = (q[i, j + 1, k, m] - q[i, j - 1, k, m]) * s
                    M[m, 3] = (q[i, j, k + 1, m] - q[i, j, k - 1, m]) * s
                out[i, j, k] = np.linalg.det(M) / (2.0 * np.pi ** 2)


def baryon(qh, x, h, center):
    """The baryon density B0 per node (sign BSIGN), its sum h^3 sum B0 and the radius sqrt(<r^2>_B) about center."""
    N = qh.shape[0]
    B = np.zeros((N, N, N))
    _bdens(np.ascontiguousarray(qh, dtype=np.float64), h, B)
    B *= BSIGN
    X = x - center[0]
    Y = x - center[1]
    Z = x - center[2]
    r2 = X[:, None, None] ** 2 + Y[None, :, None] ** 2 + Z[None, None, :] ** 2
    sB = float(B.sum())
    m2 = float((r2 * B).sum() / sB) if sB > 0 else -1.0
    return dict(B_sum=sB * h ** 3, rms=float(np.sqrt(m2)) if m2 > 0 else None)


@njit(cache=True)
def _inertia(q, h, dfac, cofterm, I):
    """Equation (9) with D = dfac L . L (2 in the plan); cofterm False drops the cofactor term (failing input of C4)."""
    N = q.shape[0]
    ih = 1.0 / h
    L = np.empty((3, 4))
    T = np.empty((3, 4))
    W = np.empty((3, 3))
    D = np.empty((3, 3))
    for a in range(3):
        for b in range(3):
            I[a, b] = 0.0
    for i in range(N - 1):
        for j in range(N - 1):
            for k in range(N - 1):
                for c in range(8):
                    ox = c & 1
                    oy = (c >> 1) & 1
                    oz = (c >> 2) & 1
                    vi = i + ox
                    vj = j + oy
                    vk = k + oz
                    for m in range(4):
                        b = q[vi, vj, vk, m]
                        L[0, m] = (q[i + 1 - ox, vj, vk, m] - b) * ih
                        L[1, m] = (q[vi, j + 1 - oy, vk, m] - b) * ih
                        L[2, m] = (q[vi, vj, k + 1 - oz, m] - b) * ih
                    for p in range(3):
                        for r in range(3):
                            s = 0.0
                            for m in range(4):
                                s += L[p, m] * L[r, m]
                            D[p, r] = dfac * s
                    K00 = 1.0 + KAP * D[0, 0]
                    K11 = 1.0 + KAP * D[1, 1]
                    K22 = 1.0 + KAP * D[2, 2]
                    K01 = KAP * D[0, 1]
                    K02 = KAP * D[0, 2]
                    K12 = KAP * D[1, 2]
                    C00 = K11 * K22 - K12 * K12
                    C11 = K00 * K22 - K02 * K02
                    C22 = K00 * K11 - K01 * K01
                    C01 = K02 * K12 - K01 * K22
                    C02 = K01 * K12 - K02 * K11
                    C12 = K01 * K02 - K00 * K12
                    detK = K00 * C00 + K01 * C01 + K02 * C02
                    qv0 = q[vi, vj, vk, 1]
                    qv1 = q[vi, vj, vk, 2]
                    qv2 = q[vi, vj, vk, 3]
                    # T_a q = (0, e_a x qvec)
                    for a in range(3):
                        T[a, 0] = 0.0
                    T[0, 1] = 0.0
                    T[0, 2] = -qv2
                    T[0, 3] = qv1
                    T[1, 1] = qv2
                    T[1, 2] = 0.0
                    T[1, 3] = -qv0
                    T[2, 1] = -qv1
                    T[2, 2] = qv0
                    T[2, 3] = 0.0
                    for a in range(3):
                        for p in range(3):
                            s = 0.0
                            for m in range(4):
                                s += T[a, m] * L[p, m]
                            W[a, p] = s
                    for a in range(3):
                        for b2 in range(a, 3):
                            tt = 0.0
                            for m in range(4):
                                tt += T[a, m] * T[b2, m]
                            val = dfac * detK * tt
                            if cofterm:
                                cw = (W[a, 0] * (C00 * W[b2, 0] + C01 * W[b2, 1] + C02 * W[b2, 2])
                                      + W[a, 1] * (C01 * W[b2, 0] + C11 * W[b2, 1] + C12 * W[b2, 2])
                                      + W[a, 2] * (C02 * W[b2, 0] + C12 * W[b2, 1] + C22 * W[b2, 2]))
                                val -= KAP * dfac * dfac * cw
                            I[a, b2] += val
    s = A * h * h * h / 8.0
    for a in range(3):
        for b2 in range(a, 3):
            I[a, b2] *= s
            I[b2, a] = I[a, b2]


def inertia(qh, h, dfac=2.0, cofterm=True):
    I = np.zeros((3, 3))
    _inertia(np.ascontiguousarray(qh, dtype=np.float64), h, float(dfac), bool(cofterm), I)
    ev = np.linalg.eigvalsh(I)
    return dict(tensor=I.tolist(), eig=ev.tolist(), mean=float(ev.mean()), spread=float((ev.max() - ev.min()) / ev.mean()))


@njit(cache=True)
def _links(q):
    """The least dot product over the links of the grid and the number of links with a negative dot product."""
    N = q.shape[0]
    least = 2.0
    neg = 0
    for i in range(N):
        for j in range(N):
            for k in range(N):
                for ax in range(3):
                    ii = i + (ax == 0)
                    jj = j + (ax == 1)
                    kk = k + (ax == 2)
                    if ii >= N or jj >= N or kk >= N:
                        continue
                    d = 0.0
                    for m in range(4):
                        d += q[i, j, k, m] * q[ii, jj, kk, m]
                    if d < least:
                        least = d
                    if d < 0.0:
                        neg += 1
    return least, neg


def link_stats(qh):
    least, neg = _links(np.ascontiguousarray(qh, dtype=np.float64))
    return dict(largest_angle=float(np.arccos(min(1.0, max(-1.0, least)))), links_above_half_pi=int(neg))


# ----------------------------------------------------------------------------- seeds and placed fields

def mesh(N, half=HALF):
    x, h = grid(N, half)
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    return x, h, X, Y, Z


def set_faces(q):
    for sl in ((0,), (-1,)):
        q[sl[0]] = (1.0, 0.0, 0.0, 0.0)
        q[:, sl[0]] = (1.0, 0.0, 0.0, 0.0)
        q[:, :, sl[0]] = (1.0, 0.0, 0.0, 0.0)
    return q


def add_noise(q, amp, seed):
    N = q.shape[0]
    rng = np.random.default_rng(seed)
    q[1:-1, 1:-1, 1:-1] += amp * rng.standard_normal((N - 2, N - 2, N - 2, 4))
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    return q


def rotation_6902(seed=SEED_ROT):
    rng = np.random.default_rng(seed)
    Q, R = np.linalg.qr(rng.standard_normal((3, 3)))
    Q = Q * np.sign(np.diag(R))[None, :]
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1.0
    return Q


def profile_field(X, Y, Z, fun_f, rot=None):
    """q = (cos f, sin f R rhat) on the coordinates (X, Y, Z) relative to the center, f = fun_f(r)."""
    r = np.sqrt(X * X + Y * Y + Z * Z)
    f = fun_f(r)
    rr = np.maximum(r, 1e-300)
    v = np.stack([X / rr, Y / rr, Z / rr], -1)
    if rot is not None:
        v = v @ np.asarray(rot).T
    return np.concatenate([np.cos(f)[..., None], np.sin(f)[..., None] * v], -1)


def hedgehog_seed(N, noise=True, half=HALF, degree=1):
    x, h, X, Y, Z = mesh(N, half)
    q = EN64.tex_q(X, Y, Z, degree=degree, Rc=RC_SEED)
    set_faces(q)
    if noise:
        add_noise(q, NOISE_H, SEED_H)
    return q


def deformed_seed(N, noise=True, half=HALF):
    x, h, X, Y, Z = mesh(N, half)
    c = [o * h for o in OFFSET_D]
    Xs = (X - c[0]) * np.exp(-SQUEEZE)
    Ys = (Y - c[1]) * np.exp(SQUEEZE)
    Zs = Z - c[2]
    q0 = EN64.tex_q(Xs, Ys, Zs, Rc=RC_SEED)
    q = np.concatenate([q0[..., :1], q0[..., 1:] @ rotation_6902().T], -1)
    set_faces(q)
    if noise:
        add_noise(q, NOISE_D, SEED_D)
    return q


def placed(N, prof_r, prof_f, center=(0.0, 0.0, 0.0), scale=(1.0, 1.0, 1.0), rot=None, half=HALF):
    """A radial profile placed on the grid: f interpolated linearly in the distance from `center` on the coordinates
    ((x - c_x) scale_x, (y - c_y) scale_y, (z - c_z) scale_z), f = 0 beyond the profile; faces at the vacuum."""
    x, h, X, Y, Z = mesh(N, half)
    Xs = (X - center[0]) * scale[0]
    Ys = (Y - center[1]) * scale[1]
    Zs = (Z - center[2]) * scale[2]
    q = profile_field(Xs, Ys, Zs, lambda r: np.interp(r, prof_r, prof_f, right=0.0), rot)
    return set_faces(q)


def fit3(hs, vals):
    """X(h) = a + b h^2 + c h^4 through three points; returns (a, b, c)."""
    hs = np.asarray(hs, float)
    M = np.stack([np.ones(3), hs ** 2, hs ** 4], 1)
    a, b, c = np.linalg.solve(M, np.asarray(vals, float))
    return float(a), float(b), float(c)


def h_of(N, half=HALF):
    return 2.0 * half / (N - 1)


def field_reads(qh, N, half=HALF, dfac=2.0, w3=1.0, cofterm=True, lat=None):
    """E and parts, the energy centroid and r_E, the inertia tensor and the baryon reads of a field (no gradient)."""
    lat = Lattice(N, half, dfac=dfac, w3=w3) if lat is None else lat
    E = lat.evaluate(qh)
    c, rE, Ed = centroid_rE(lat.qh, lat.x, lat.h)
    In = inertia(lat.qh, lat.h, dfac=dfac, cofterm=cofterm)
    b = baryon(lat.qh, lat.x, lat.h, c)
    return dict(E=float(E), parts=lat.part_dict(), centroid=c.tolist(), r_E=rE, I=In, I_mean=In["mean"], spread=In["spread"], B_sum=b["B_sum"],
                rms=b["rms"], h=lat.h, N=N)


# ----------------------------------------------------------------------------- controls

TRY_LIMIT = 3
write_json = RAD.write_json
jsonable = RAD.jsonable
next_try = RAD.next_try
finish_control = RAD.finish_control


def control_profile(kind):
    """The profiles written by the controls R1 (infinite space) and R2 (ball of radius 5)."""
    f = KDIR / "controls" / ("R1/prof_inf.npz" if kind == "inf" else "R2/prof_ball5.npz")
    if not f.exists():
        raise SystemExit(f"{f.name}: control {'R1' if kind == 'inf' else 'R2'} has not run")
    return RAD.load_profile(f)


def control_result(cid):
    f = KDIR / "controls" / cid / "result.json"
    if not f.exists():
        raise SystemExit(f"control {cid} has not run")
    return json.loads(f.read_text())


def c1_toy(N=10, half=1.0, seed=5, amp=0.05):
    """The toy of C1 (the plan-time probe's): the kit profile of compact radius `half` about the center, plus amp times
    a standard normal field on the interior (generator `seed`), normalized; faces at the vacuum."""
    x, h, X, Y, Z = mesh(N, half)
    q = EN64.tex_q(X, Y, Z, Rc=half)
    set_faces(q)
    rng = np.random.default_rng(seed)
    q[1:-1, 1:-1, 1:-1] += amp * rng.standard_normal((N - 2, N - 2, N - 2, 4))
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    return q, h, rng


def fd_gradient_check(q, half, entries, eps=1e-6, normalize=True, **sw):
    """Central differences of (8) (of E(q / |q|) with normalize) at the entries against the kernel's gradient (gr
    without normalize, gp with it); the error is max |fd - g| over the largest component of g."""
    N = q.shape[0]
    lat = Lattice(N, half, **sw)
    lat.evaluate(q, normalize)
    g = (lat.gp if normalize else lat.gr).copy()
    gmax = float(np.abs(g).max())
    worst = 0.0
    rows = []
    ref = Lattice(N, half)
    for e in entries:
        qp = q.copy()
        qp[e] += eps
        qm = q.copy()
        qm[e] -= eps
        fd = (ref.evaluate(qp, normalize) - ref.evaluate(qm, normalize)) / (2 * eps)
        err = abs(fd - g[e]) / gmax
        worst = max(worst, err)
        rows.append(dict(entry=[int(v) for v in e], fd=fd, kernel=float(g[e]), err=err))
    return worst, rows


def control_C1(out, N=10, half=1.0, seed=5):
    """C1: (8) on the perturbed toy of 10^3 nodes, 40 random entries, central differences; the error at most 1e-6 of
    the largest component (plan time 1.9e-9), for the gradient of (8) over qhat and for the projected gradient of
    E(q / |q|). The failing input: the cofactor replaced by the identity."""
    n = next_try(out)
    q, h, rng = c1_toy(N, half, seed)
    entries = [tuple(int(v) for v in rng.integers(1, N - 1, 3)) + (int(rng.integers(0, 4)),) for _ in range(40)]
    w_raw, rows_raw = fd_gradient_check(q, half, entries, normalize=False)
    w_prj, rows_prj = fd_gradient_check(q, half, entries, normalize=True)
    f_raw, _ = fd_gradient_check(q, half, entries, normalize=False, cofid=True)
    f_prj, _ = fd_gradient_check(q, half, entries, normalize=True, cofid=True)
    res = dict(id="C1", started=time.time(), N=N, half=half, seed=seed, entries=40, raw=dict(worst=w_raw, rows=rows_raw),
               projected=dict(worst=w_prj, rows=rows_prj), bar=1e-6, plan_time=1.9e-9,
               met=bool(w_raw <= 1e-6 and w_prj <= 1e-6), fail_input=dict(what="the cofactor replaced by the identity", raw=f_raw, projected=f_prj))
    res["fail_input_fails"] = bool(f_raw > 1e-6 and f_prj > 1e-6)
    res["fail_input_as_plan_says"] = res["fail_input_fails"]
    print(f"C1: worst {w_raw:.2e} (over qhat), {w_prj:.2e} (projected); identity in place of the cofactor {f_raw:.2e}, {f_prj:.2e}", flush=True)
    return finish_control(out, n, res)


def checkerboard(N=12, amp=0.05, faces_held=True):
    x = np.arange(N)
    I, J, K = np.meshgrid(x, x, x, indexing="ij")
    q = np.zeros((N, N, N, 4))
    q[..., 0] = 1.0
    q[..., 1] = amp * (-1.0) ** (I + J + K)
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    if faces_held:
        set_faces(q)
    return q


def centered_E2(q, h):
    """The failing input of C2: E2 = h^3 sum_n (A/2) sigma_1 with D_ij = 2 L_i . L_j, L_i the centered difference at the
    interior nodes."""
    L = [(q[2:, 1:-1, 1:-1] - q[:-2, 1:-1, 1:-1]) / (2 * h), (q[1:-1, 2:, 1:-1] - q[1:-1, :-2, 1:-1]) / (2 * h),
         (q[1:-1, 1:-1, 2:] - q[1:-1, 1:-1, :-2]) / (2 * h)]
    return float(h ** 3 * 0.5 * A * sum((2.0 * (l * l).sum(-1)).sum() for l in L))


def control_C2(out, N=12, h=0.1, amp=0.05, seed=6908):
    """C2: (i) det(1 + kappa D) against 1 + kappa s1 + kappa^2 s2 + kappa^3 s3 on 1000 random positive D (D = B B^T, B
    standard normal, generator 6908), the largest difference over the largest value at most 1e-14 (plan time
    4e-16); (ii) a one-vector checkerboard of amplitude 0.05 on a toy box of 12^3 nodes, h = 0.1 fm: E2 > 0 for the
    cube-corner stencil, read with the faces held at the vacuum (the plan-time field, 61.4) and with the checkerboard
    on every node. The failing input: the centered-difference stencil on the checkerboard on every node (E2 = 0)."""
    n = next_try(out)
    rng = np.random.default_rng(seed)
    B = rng.standard_normal((1000, 3, 3))
    D = B @ np.swapaxes(B, -1, -2)
    s1 = np.trace(D, axis1=1, axis2=2)
    s2 = 0.5 * (s1 ** 2 - np.trace(D @ D, axis1=1, axis2=2))
    s3 = np.linalg.det(D)
    lhs = np.linalg.det(np.eye(3) + KAP * D)
    rhs = 1.0 + KAP * s1 + KAP ** 2 * s2 + KAP ** 3 * s3
    ident = float(np.abs(lhs - rhs).max() / np.abs(lhs).max())
    half = h * (N - 1) / 2.0
    lat = Lattice(N, half)
    qa = checkerboard(N, amp, True)
    lat.evaluate(qa)
    E2a = lat.part_dict()
    qb = checkerboard(N, amp, False)
    lat.evaluate(qb, normalize=True)
    E2b = lat.part_dict()
    cen = centered_E2(qb, h)
    met = ident <= 1e-14 and E2a["E2"] > 0 and E2b["E2"] > 0
    res = dict(id="C2", started=time.time(), identity=dict(worst_rel=ident, bar=1e-14, plan_time=4e-16),
               checkerboard=dict(N=N, h=h, amp=amp, faces_held=E2a, every_node=E2b, plan_time_E2=61.4), met=bool(met),
               fail_input=dict(what="the centered-difference stencil, checkerboard on every node", E2=cen))
    res["fail_input_fails"] = bool(not cen > 0)
    res["fail_input_as_plan_says"] = bool(abs(cen) <= 1e-12 * E2b["E2"])
    print(f"C2: identity {ident:.1e}; checkerboard E2 {E2a['E2']:.4f} (faces held), {E2b['E2']:.4f} (every node); centered {cen:.3e}", flush=True)
    return finish_control(out, n, res)


def c4_fields(N, prof, h=None):
    pr, pf = prof
    x, h = grid(N)
    off = (0.3 * h, 0.2 * h, 0.1 * h)
    cD = tuple(o * h for o in OFFSET_D)
    return {"centered": placed(N, pr, pf),
            "off_center": placed(N, pr, pf, center=off),
            "stretch_0.02": placed(N, pr, pf, scale=(np.exp(-0.02), np.exp(0.02), 1.0)),
            "deformed_form": placed(N, pr, pf, center=cD, scale=(np.exp(-SQUEEZE), np.exp(SQUEEZE), 1.0), rot=rotation_6902())}


def control_C4(out, N=48):
    """C4: the placed ball solution of radius 5 (control R2) at 48 nodes: centered and off-center by (0.3, 0.2, 0.1)
    spacings: spread at most 1e-6; the stretch (x e^-0.02, y e^0.02, z) and the deformed form of section 5 (squeeze
    0.26, the rotation of generator 6902, centered at (0.31, 0.17, 0.07) h, no noise): spread above 1e-3 (plan time
    1e-15, 3.2e-7; 3.75e-3, 4.59e-2). The failing input: the cofactor term of (9) dropped, read through R3's fit of the
    mean moment against R2 (bar 1e-4)."""
    n = next_try(out)
    prof = control_profile("ball5")
    res = dict(id="C4", started=time.time(), N=N, plan_time=dict(centered=1e-15, off_center=3.2e-7, stretch=3.75e-3, deformed=4.59e-2))
    sp = {}
    for k, q in c4_fields(N, prof).items():
        In = inertia(q, h_of(N))
        sp[k] = dict(spread=In["spread"], eig=In["eig"])
    res["fields"] = sp
    res["met"] = bool(sp["centered"]["spread"] <= 1e-6 and sp["off_center"]["spread"] <= 1e-6 and sp["stretch_0.02"]["spread"] > 1e-3
                      and sp["deformed_form"]["spread"] > 1e-3)
    r2 = control_result("R2")["reads"]
    Is = []
    for Ng in GRID_NS:
        q = placed(Ng, *prof)
        Is.append(inertia(q, h_of(Ng), cofterm=False)["mean"])
    a, b, c = fit3([h_of(Ng) for Ng in GRID_NS], Is)
    rel = (a - r2["I"]) / r2["I"]
    res["fail_input"] = dict(what="the cofactor term of (9) dropped", I_lattice=Is, fit=a, R2_I=r2["I"], rel=rel)
    res["fail_input_fails"] = bool(abs(rel) > 1e-4)
    res["fail_input_as_plan_says"] = res["fail_input_fails"]
    print("C4:", {k: f"{v['spread']:.2e}" for k, v in sp.items()}, f"| without the cofactor term the fit of I is {a:.4f} ({rel:+.2e} of R2)", flush=True)
    return finish_control(out, n, res)


def control_C7(out, N=72, toy=None):
    """C7: the compiled kernel against the NumPy path on the placed ball of radius 5 at 72 nodes and on the toy of C1:
    energies equal to 1e-12 relative, gradients (over qhat and projected) to 1e-10 of the largest component. The
    failing input: the kernel with one of the eight corners dropped (corner 5)."""
    n = next_try(out)
    pr, pf = control_profile("ball5")
    q72 = placed(N, pr, pf)
    toy = dict(N=10, half=1.0, seed=5) if toy is None else toy
    qt, ht, _ = c1_toy(**toy)
    cases = {f"placed_{N}": (q72, HALF), "toy_C1": (qt, toy["half"])}
    res = dict(id="C7", started=time.time(), cases={})
    ok = True
    fail = True
    for k, (q, half) in cases.items():
        N = q.shape[0]
        lat = Lattice(N, half)
        E = lat.evaluate(q)
        Enp, parts, gr, gp = numpy_energy(q, lat.h)
        dE = abs(E - Enp) / abs(Enp)
        dgr = float(np.abs(lat.gr - gr).max() / np.abs(gr).max())
        dgp = float(np.abs(lat.gp - gp).max() / np.abs(gp).max())
        good = dE <= 1e-12 and dgr <= 1e-10 and dgp <= 1e-10
        ok &= good
        bad = Lattice(N, half, drop=5)
        Eb = bad.evaluate(q)
        dEb = abs(Eb - Enp) / abs(Enp)
        dgb = float(np.abs(bad.gp - gp).max() / np.abs(gp).max())
        fail &= not (dEb <= 1e-12 and dgb <= 1e-10)
        res["cases"][k] = dict(E_numba=E, E_numpy=Enp, dE_rel=dE, dgrad_raw=dgr, dgrad_projected=dgp, met=bool(good),
                               fail_input=dict(E=Eb, dE_rel=dEb, dgrad_projected=dgb))
        print(f"C7 {k}: dE {dE:.1e} dg {dgr:.1e} {dgp:.1e} | one corner dropped dE {dEb:.1e} dg {dgb:.1e}", flush=True)
    res["met"] = bool(ok)
    res["fail_input_fails"] = bool(fail)
    res["fail_input_as_plan_says"] = bool(fail)
    return finish_control(out, n, res)


R3_BARS = dict(E_rel=(4.5e-2, 2.6e-2, 1.2e-2), fit_E=2e-4, fit_I=1e-4, fit_rms=1e-4)
R3_PLAN_TIME = {72: dict(E=1390.946, I=197.371, rms=0.53218), 96: dict(E=1416.973, I=198.045, rms=0.52904),
                144: dict(E=1435.827, I=198.481, rms=0.52684), "fit": dict(E=1450.989, I=198.802, rms=0.525113)}


def r3_reads(prof, **sw):
    rows = {}
    for N in GRID_NS:
        q = placed(N, *prof)
        rows[N] = field_reads(q, N, **sw)
    hs = [h_of(N) for N in GRID_NS]
    fits = {k: fit3(hs, [rows[N][src] for N in GRID_NS]) for k, src in (("E", "E"), ("I", "I_mean"), ("rms", "rms"))}
    return rows, fits


def r3_judge(rows, fits, ref):
    rel = [(rows[N]["E"] - ref["E"]) / ref["E"] for N in GRID_NS]
    e_ok = all(abs(r) < b for r, b in zip(rel, R3_BARS["E_rel"])) and abs(rel[0]) > abs(rel[1]) > abs(rel[2])
    fr = {k: (fits[k][0] - ref[k]) / ref[k] for k in ("E", "I", "rms")}
    f_ok = abs(fr["E"]) <= R3_BARS["fit_E"] and abs(fr["I"]) <= R3_BARS["fit_I"] and abs(fr["rms"]) <= R3_BARS["fit_rms"]
    return dict(E_rel=rel, E_rel_ok=bool(e_ok), fit_rel=fr, fit_ok=bool(f_ok), met=bool(e_ok and f_ok))


def control_R3(out):
    """R3: the ball solution of radius 5 (control R2) placed at 72, 96, 144 nodes, f interpolated linearly in the
    distance from the box center, f = 0 beyond 5: |relative error of E| below 4.5, 2.6, 1.2 percent and falling with h;
    the three-grid fits of E, the mean moment and the baryon rms (about the energy centroid) within 2e-4, 1e-4, 1e-4
    of R2, relative. The failing inputs: the sextic weight doubled; D without the factor 2."""
    n = next_try(out)
    prof = control_profile("ball5")
    r2 = control_result("R2")["reads"]
    ref = dict(E=r2["E"], I=r2["I"], rms=r2["rms"])
    rows, fits = r3_reads(prof)
    j = r3_judge(rows, fits, ref)
    res = dict(id="R3", started=time.time(), reference_R2=ref, rows={str(N): rows[N] for N in GRID_NS}, fits=fits, judge=j, met=j["met"],
               plan_time=R3_PLAN_TIME, bars=R3_BARS)
    fails = {}
    for tag, sw in (("sextic_doubled", dict(w3=2.0)), ("no_factor_2", dict(dfac=1.0))):
        rf, ff = r3_reads(prof, **sw)
        jf = r3_judge(rf, ff, ref)
        fails[tag] = dict(fits=ff, judge=jf, E=[rf[N]["E"] for N in GRID_NS])
    res["fail_input"] = fails
    res["fail_input_fails"] = bool(all(not v["judge"]["fit_ok"] for v in fails.values()))
    res["fail_input_as_plan_says"] = bool(all(abs(v["judge"]["fit_rel"]["E"]) > R3_BARS["fit_E"] for v in fails.values()))
    print("R3:", {N: round(rows[N]["E"], 3) for N in GRID_NS}, "fits", {k: round(v[0], 6) for k, v in fits.items()}, "met", j["met"],
          "| failing", {k: round(v["fits"]["E"][0], 3) for k, v in fails.items()}, flush=True)
    return finish_control(out, n, res)


CONTROLS = dict(C1=control_C1, C2=control_C2, C4=control_C4, C7=control_C7, R3=control_R3)


# ----------------------------------------------------------------------------- the script's own checks

def toy_profile():
    """A radial profile for the script's own checks: the infinite-space solve at 300 cells (not a control's)."""
    s = RAD.solve_inf(300)
    return RAD.profile_arrays(s), s


def selftest():
    out = {}
    ok = True
    # (a) gradient of the kernel against central differences on a toy that is not C1's (12^3, half-width 1.4, seed 77)
    q, h, rng = c1_toy(N=12, half=1.4, seed=77, amp=0.08)
    ent = [tuple(int(v) for v in rng.integers(1, 11, 3)) + (int(rng.integers(0, 4)),) for _ in range(30)]
    w_raw, _ = fd_gradient_check(q, 1.4, ent, normalize=False)
    w_prj, _ = fd_gradient_check(q, 1.4, ent, normalize=True)
    f_raw, _ = fd_gradient_check(q, 1.4, ent, normalize=False, cofid=True)
    out["gradient"] = dict(raw=w_raw, projected=w_prj, identity_cofactor=f_raw)
    ok &= w_raw < 1e-7 and w_prj < 1e-7 and f_raw > 1e-4
    # (b) numba against NumPy on the same toy and on a 16^3 hedgehog seed of another box
    for tag, (qq, half) in {"toy": (q, 1.4), "seed16": (hedgehog_seed(16, half=3.0), 3.0)}.items():
        lat = Lattice(qq.shape[0], half)
        E = lat.evaluate(qq)
        En, parts, gr, gp = numpy_energy(qq, lat.h)
        d = (abs(E - En) / abs(En), float(np.abs(lat.gp - gp).max() / np.abs(gp).max()), float(np.abs(lat.gr - gr).max() / np.abs(gr).max()))
        lb = Lattice(qq.shape[0], half, drop=2)
        Eb = lb.evaluate(qq)
        out[f"numba_numpy_{tag}"] = dict(dE=d[0], dgp=d[1], dgr=d[2], parts=lat.part_dict(), parts_np=parts, dropped_dE=abs(Eb - En) / abs(En))
        ok &= d[0] < 1e-12 and d[1] < 1e-10 and d[2] < 1e-10 and abs(Eb - En) / abs(En) > 1e-6
        ok &= all(abs(lat.part_dict()[k] - parts[k]) <= 1e-11 * abs(En) for k in parts)
    # (c) the vacuum: zero energy and gradient; a field in one plane of S^3 has sigma_3 = 0 (the chords span the plane,
    # so sigma_2 is of the order of the lattice, not zero)
    lat = Lattice(10, 2.0)
    qv = set_faces(np.zeros((10, 10, 10, 4)))
    qv[..., 0] = 1.0
    out["vacuum"] = dict(E=lat.evaluate(qv), g=float(np.abs(lat.gp).max()))
    ok &= out["vacuum"]["E"] == 0.0 and out["vacuum"]["g"] == 0.0
    x, hh, X, Y, Z = mesh(10, 2.0)
    th = 0.3 * np.sin(X) * np.cos(Y + Z)
    qp = np.stack([np.cos(th), np.sin(th), 0 * th, 0 * th], -1)
    lat.evaluate(qp)
    out["plane"] = lat.part_dict()
    ok &= abs(out["plane"]["E4"]) < 1e-4 * out["plane"]["E2"] and abs(out["plane"]["E6"]) < 1e-12 * out["plane"]["E2"]
    # (d) isorotation invariance: E and the inertia eigenvalues of a seed turned by a constant isorotation
    qs = hedgehog_seed(14, half=3.0)
    R = rotation_6902(321)
    qr = np.concatenate([qs[..., :1], qs[..., 1:] @ R.T], -1)
    l1, l2 = Lattice(14, 3.0), Lattice(14, 3.0)
    E1, E2 = l1.evaluate(qs), l2.evaluate(qr)
    i1, i2 = inertia(qs, l1.h), inertia(qr, l1.h)
    out["isorotation"] = dict(dE=abs(E1 - E2) / E1, deig=float(np.abs(np.array(i1["eig"]) - np.array(i2["eig"])).max() / i1["mean"]))
    ok &= out["isorotation"]["dE"] < 1e-13 and out["isorotation"]["deig"] < 1e-12
    # (e) the inertia (9) against the kinetic energy by finite differences in time: T = 1/2 Omega^T I Omega for a slow
    # isorotation, read from the time part of the determinant at each corner (independent NumPy code)
    Om = np.array([0.3, -0.2, 0.5])
    In = np.array(i1["tensor"])
    out["inertia_kinetic"] = dict(T_tensor=0.5 * Om @ In @ Om, T_direct=kinetic_direct(qs, l1.h, Om))
    ok &= abs(out["inertia_kinetic"]["T_tensor"] - out["inertia_kinetic"]["T_direct"]) <= 1e-12 * abs(out["inertia_kinetic"]["T_direct"])
    # (f) seeds: unit norm, faces at the vacuum, deformed spread larger than the hedgehog's, the baryon sign
    (pr, pf), sol = toy_profile()
    for N in (16, 24):
        hs = hedgehog_seed(N)
        ds = deformed_seed(N)
        nrm = max(float(np.abs(np.linalg.norm(hs, axis=-1) - 1).max()), float(np.abs(np.linalg.norm(ds, axis=-1) - 1).max()))
        faces = all(np.array_equal(f[0], np.broadcast_to([1.0, 0, 0, 0], f[0].shape)) for f in (hs, ds))
        bh = baryon(hs, grid(N)[0], h_of(N), (0.0, 0.0, 0.0))
        out[f"seeds_{N}"] = dict(norm=nrm, faces=faces, B_sum_hedgehog=bh["B_sum"], spread_h=inertia(hs, h_of(N))["spread"],
                                 spread_d=inertia(ds, h_of(N))["spread"])
        ok &= nrm < 1e-14 and faces and bh["B_sum"] > 0.2 and out[f"seeds_{N}"]["spread_d"] > out[f"seeds_{N}"]["spread_h"]
    # (g) the readers on a placed toy profile at 20 and 24 nodes in a box of half-width 2.5 (not R3's): centroid at the
    # offset, r_E near the continuum's, B_sum below 1
    rE_cont = RAD.r_energy(sol)
    for N in (20, 24):
        x, h = grid(N, 2.5)
        off = (0.31 * h, 0.17 * h, 0.07 * h)
        qq = placed(N, pr, pf, center=off, half=2.5)
        c, rE, _ = centroid_rE(qq, x, h)
        lk = link_stats(qq)
        out[f"readers_{N}"] = dict(centroid_err_h=float(np.abs(c - np.array(off)).max() / h), r_E=rE, r_E_continuum_inf=rE_cont, links=lk)
        ok &= out[f"readers_{N}"]["centroid_err_h"] < 2e-2 and lk["links_above_half_pi"] == 0
    # (h) the twist's link angle k h and the flipped node
    N = 20
    x, h = grid(N, 2.0)
    X = np.meshgrid(x, x, x, indexing="ij")[0]
    kk = 0.37
    tw = np.stack([np.cos(kk * X), np.sin(kk * X), 0 * X, 0 * X], -1)
    la = link_stats(tw)["largest_angle"]
    fl = tw.copy()
    fl[7, 8, 9] *= -1.0
    out["twist"] = dict(angle=la, kh=kk * h, rel=abs(la - kk * h) / (kk * h), flipped=link_stats(fl))
    ok &= out["twist"]["rel"] < 1e-12 and out["twist"]["flipped"]["links_above_half_pi"] == 6
    # (i) the fit through a known polynomial
    a, b, c = fit3([0.3, 0.2, 0.1], [2 + 3 * hh ** 2 - 5 * hh ** 4 for hh in (0.3, 0.2, 0.1)])
    ok &= abs(a - 2) < 1e-12 and abs(b - 3) < 1e-10 and abs(c + 5) < 1e-8
    # (j) the switches of the failing inputs change the energy
    lat = Lattice(16, 3.0)
    E = lat.evaluate(hedgehog_seed(16, half=3.0))
    for tag, sw in (("w3=2", dict(w3=2.0)), ("dfac=1", dict(dfac=1.0)), ("wm=0", dict(wm=0.0))):
        Ev = Lattice(16, 3.0, **sw).evaluate(hedgehog_seed(16, half=3.0))
        out[f"switch_{tag}"] = Ev / E
        ok &= abs(Ev / E - 1) > 1e-3
    # (k) C2's checkerboard on a toy of 8 nodes: E2 > 0 for the cube-corner stencil, 0 for the centered one
    lat = Lattice(8, 0.35)
    lat.evaluate(checkerboard(8, 0.03, False))
    cen = centered_E2(checkerboard(8, 0.03, False), 0.1)
    out["checkerboard_8"] = dict(E2=lat.part_dict()["E2"], centered=cen)
    ok &= lat.part_dict()["E2"] > 0 and abs(cen) < 1e-12
    out["ok"] = bool(ok)
    print("energy selftest", "PASSED" if ok else "FAILED", json.dumps(jsonable(out))[:3000], flush=True)
    return out


def kinetic_direct(q, h, Om):
    """The time part of the determinant at each corner for qdot = Omega x qvec: (A/2) det K (D00 - kappa D0^T K^-1 D0),
    D00 = 2 |qdot|^2, D0i = 2 qdot . L_i, averaged over the corners and summed over the cells (NumPy, independent of
    _inertia)."""
    N = q.shape[0]
    T = 0.0
    for c in range(8):
        o = ((c >> 0) & 1, (c >> 1) & 1, (c >> 2) & 1)
        base = tuple(slice(oo, N - 1 + oo) for oo in o)
        Ls = []
        for ax in range(3):
            sl = list(base)
            sl[ax] = slice(1 - o[ax], N - o[ax])
            Ls.append((q[tuple(sl)] - q[base]) / h)
        Ls = np.stack(Ls, -2)
        qb = q[base]
        qd = np.concatenate([np.zeros(qb.shape[:3] + (1,)), np.cross(np.broadcast_to(Om, qb[..., 1:].shape), qb[..., 1:])], -1)
        D = 2.0 * np.einsum("...im,...jm->...ij", Ls, Ls)
        K = np.eye(3) + KAP * D
        D00 = 2.0 * (qd * qd).sum(-1)
        D0 = 2.0 * np.einsum("...im,...m->...i", Ls, qd)
        val = 0.5 * A * np.linalg.det(K) * (D00 - KAP * np.einsum("...i,...ij,...j->...", D0, np.linalg.inv(K), D0))
        T += h ** 3 / 8.0 * val.sum()
    return float(T)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--control")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.selftest:
        r = selftest()
        if a.out:
            write_json(Path(a.out), r)
        sys.exit(0 if r["ok"] else 1)
    if a.control:
        if a.control not in CONTROLS:
            raise SystemExit(f"unknown control {a.control}")
        CONTROLS[a.control](Path(a.out) if a.out else KDIR / "controls" / a.control)
        return
    ap.print_help()


if __name__ == "__main__":
    main()
