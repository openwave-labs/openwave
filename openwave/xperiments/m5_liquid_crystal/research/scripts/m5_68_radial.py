"""M5.68 part a, the radial and polar instrument IR: the one-dimensional functional in the sector of equation (5) and
the polar grid, actions (i) and (ii), the stages a1 to a3, the rows R1-i, R1-ii, R1-i0 with their reruns, PS, PR, PH,
PS0, PR0, PH0, the direct reader, the measures and the words of section 4.4 as amended (m5_68_task_details.md, TASK
PLANNING sections 2, 4 and 9; PLAN AMENDMENT 1 sections II, III, VI, VII); controls C6, C8, C10 (polar part), C12, C13,
C17, C19, C20.

EQUATIONS FIRST
---------------
Action (i), equation (1), with kappa = H = 1, g = 3, K = sqrt(10) (no 1/2), sqrt(10)/2 (with 1/2) or 0; action (ii),
equation (2), N = M eta, eta = diag(-1, 1, 1, 1), vacuum diag(8, 1, delta, 0), w = 25 W1:
    E_ii = int d^2x [ 4 <F_xy, F_xy>_eta + w sum_{p=1..4} (tr N^p - C_p)^2 ],  F_xy = A_x eta A_y - A_y eta A_x,
the trace brackets telescoped, tr N^p - C_p = sum_k tr(N^k eps N0^(p-1-k)), eps = (M - M0) eta (M5.32 R26-2).
The index layout: 0 time, 1 and 2 the pair plane, 3 director. The sector (5):
    M(rho, phi) = U(phi/2) Mt(rho) U(phi/2)^T,  d_phi M = (1/2) U [J, Mt] U^T,
so per unit length T = 2 pi int rho d rho [ quartic(Mt', (1/2)[J, Mt]) / rho^2 + K sum_a (lambda_a')^2 + pin ],
with Mt per radius carried by (s, u, v, e0, e3, m03): the pair block s I + u sz + v sx, the time slot g + e0 (8 + e0
on (ii)), the director slot 1 + e3, the (time, director) entry m03. The stages: a1 (s, u, v), a2 (+ e0, e3), a3
(+ m03); the axis holds u = v = 0 (the line continuous at its axis, b(0) = 0), the wall holds the far field.
IR (a): linear elements on a geometric grid (r = 0 and 1500 or 3000 radii from 1e-7, (i), or 1e-5, (ii)), six Gauss
points per segment; the eigenvalue term and the pin on the ordered nodal eigenvalues interpolated linearly (the
plan-time solver's b linear in rho). IR (b): the polar grid, N_rho geometric radii times N_phi = 32 angles, the same
radial elements, the Fourier derivative in phi (the Nyquist mode zeroed), the innermost and outermost rings held;
on a field of the sector it equals IR (a) on the same radii (selftest).
The bound and the closed form (4): T >= (pi/3) sqrt(kappa H) delta^3; at K = 0 equality on
-b - b0 ln(1 - b/b0) = (1/4) sqrt(H/kappa) rho^2.
The measures (section 4.4, amendment 1 section III): S_lambda (the largest over radii of the RMS in phi of the
phi-dependent part of each ordered eigenvalue and of Q), D_A (the largest over q = 0.1, 0.5, 0.9 of
|A_q / A_q^PS - 1|, A_q the area inside the first crossing of b = q b0 along each ray), Q, Delta_d.
The direct reader (amendment 1 section III): the Hessian block-tridiagonal over the rings, assembled by central
differences (three ring colors x N_phi x components products), the count of generalized eigenvalues below sigma by a
block LDL^T over the rings (the inertia of the Schur complements), the lowest 8 by bisection on the count, one
factorization per value for its inverse iteration.

EQUATION-TO-CODE MAP
--------------------
    (1), (2) in sector (5), one dimension      energy_1d (both actions, a stage mask)
    (1), (2) on the polar grid                 energy_polar
    (4), the bound and the closed form         bound, bps_profile (closed form), m5_68_terms.closed_form_b
    the symmetric minimum on the polar grid    relax_polar_symmetric
    the 1D solver of amendment 2 section VI     solve_1d (descent with u >= 0, v and m03 held), newton_polish_1d,
                                               hess_1d_banded; the replaced solver solve_1d_old (C24's failing input)
    S_lambda, D_A, Q, Delta_d                  asym_measure, area_measure
    the flat span on the polar grid            polar_flat
    the polar Hessian (iterative, direct)      hess_polar, direct_read
    the PR word, the PR0 word, the gate        pr_word, pr0_word, gate (mode --words)

MODES
-----
    python3 m5_68_radial.py --list-rows
    python3 m5_68_radial.py --row ID --out ../checkpoints/m5_68/rows/ID
    python3 m5_68_radial.py --timing pa_r1|pa_pr|pa_ph|pa_direct --out ../checkpoints/m5_68/timing/CLS.json
    python3 m5_68_radial.py --control C6|C6-0|C8|C12|C13|C13-0|C17|C19|C20|C24 --out ../checkpoints/m5_68/controls/ID
    python3 m5_68_radial.py --words --out FILE
    python3 m5_68_radial.py --selftest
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
import scipy.sparse as sp  # noqa: E402
from scipy.linalg import solve_banded  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m5_68_terms as TM  # noqa: E402
import m5_68_lattice as LT  # noqa: E402

GX6, GW6 = np.polynomial.legendre.leggauss(6)
GX6 = 0.5 * (GX6 + 1.0)
GW6 = 0.5 * GW6
W1 = 0.000724023879
W_II = 25.0 * W1
ETA = np.diag([-1.0, 1.0, 1.0, 1.0])
NVAR = 6
STAGE_VARS = {"a1": [0, 1, 2], "a1m": [1, 2], "a2": [0, 1, 2, 3, 4], "a3": [0, 1, 2, 3, 4, 5]}
R1I_WALLS = (0.5, 1, 2, 4, 8, 15, 32, 128, 471)
R1II_WALLS = (4, 8, 15, 24, 48, 96, 471)
CAP_R1 = 20000  # amendment 2 section VI (was 1e5)
CAP_R10 = 20000
R1_PER_NODE = CAP_R1 * 1.5 + 40 * 30  # amendment 2 section VIII: the descent at its cap and 40 Newton steps
CAP_PS = 20000
CAP_PR = 20000
NR_POLAR = 400
NPHI = 32
ROWS_DIR = LT.ROWS_DIR
CTRL_DIR = LT.CTRL_DIR


# ============================================================================= configuration
def cfg_of(action, delta, norm="f"):
    if action == "i":
        c = TM.cfg_i(delta, norm)
        c.update(action="i", t0=TM.G_TIME)
        return c
    return dict(action="ii", delta=float(delta), w=W_II, t0=8.0, kappa=1.0, K=0.0, H=0.0, g=8.0, norm="-")


def bound(delta, kappa=TM.KAPPA, H=TM.H_PIN):
    return TM.bound4(delta, kappa, H)


def kappa_bps(delta, w):
    s0 = delta / 2.0
    return float(np.sqrt(w * (4.0 + 36.0 * s0 ** 2 + 144.0 * s0 ** 4) / 32.0))


def T_bps_ii(delta, w):
    s0 = delta / 2.0
    return float(np.pi * np.sqrt(32.0 * w * (4.0 + 36.0 * s0 ** 2 + 144.0 * s0 ** 4)) * s0 ** 4)


def bps_profile(r, delta, cfg):
    """the start of R1: the closed form of (4) at K = 0 on (i), R25-1's BPS profile on (ii)."""
    if cfg["action"] == "i":
        return TM.closed_form_b(r, delta, cfg["kappa"], cfg["H"])
    b0 = delta / 2.0
    return b0 * np.sqrt(1.0 - np.exp(-kappa_bps(delta, cfg["w"]) * np.asarray(r) ** 2))


# ============================================================================= the sector matrices
def comm(A, B):
    return A @ B - B @ A


def build_M(X, cfg):
    s, u, v, e0, e3, m03 = (X[..., k] for k in range(6))
    M = np.zeros(X.shape[:-1] + (4, 4))
    M[..., 0, 0] = cfg["t0"] + e0
    M[..., 3, 3] = 1.0 + e3
    M[..., 0, 3] = M[..., 3, 0] = m03
    M[..., 1, 1] = s + u
    M[..., 2, 2] = s - u
    M[..., 1, 2] = M[..., 2, 1] = v
    return M


def X_grad_from_G(G):
    return np.stack([G[..., 1, 1] + G[..., 2, 2], G[..., 1, 1] - G[..., 2, 2], 2.0 * G[..., 1, 2], G[..., 0, 0],
                     G[..., 3, 3], 2.0 * G[..., 0, 3]], axis=-1)


def sector_eigs(X, cfg, unsorted=False):
    """the ordered eigenvalues of Mt in the sector and their gradients in (s, u, v, e0, e3, m03): the pair s -+ b and
    the (time, director) block c -+ r, sorted per node. unsorted=True takes them in the fixed order (pair low,
    director, pair high, time) whatever their values (control C13's failing input)."""
    s, u, v, e0, e3, m03 = (X[..., k] for k in range(6))
    b = np.sqrt(u * u + v * v)
    bs = np.where(b > 0, b, 1.0)
    m00 = cfg["t0"] + e0
    m33 = 1.0 + e3
    c = 0.5 * (m00 + m33)
    dlt = 0.5 * (m00 - m33)
    r = np.sqrt(dlt * dlt + m03 * m03)
    rs = np.where(r > 0, r, 1.0)
    lam = np.stack([s - b, s + b, c - r, c + r], axis=-1)
    dl = np.zeros(X.shape[:-1] + (4, 6))
    gub = np.where(b > 0, u / bs, 0.0)
    gvb = np.where(b > 0, v / bs, 0.0)
    dl[..., 0, 0], dl[..., 0, 1], dl[..., 0, 2] = 1.0, -gub, -gvb
    dl[..., 1, 0], dl[..., 1, 1], dl[..., 1, 2] = 1.0, gub, gvb
    dr0 = np.where(r > 0, dlt / (2 * rs), 0.0)
    drm = np.where(r > 0, m03 / rs, 0.0)
    dl[..., 2, 3], dl[..., 2, 4], dl[..., 2, 5] = 0.5 - dr0, 0.5 + dr0, -drm
    dl[..., 3, 3], dl[..., 3, 4], dl[..., 3, 5] = 0.5 + dr0, 0.5 - dr0, drm
    if unsorted:
        order = [0, 2, 1, 3]
        return lam[..., order], dl[..., order, :]
    order = np.argsort(lam, axis=-1)
    return np.take_along_axis(lam, order, -1), np.take_along_axis(dl, order[..., None], -2)


def quartic_i(A, B, kap):
    C = comm(A, B)
    dens = kap * np.einsum("...ij,...ij->...", C, C)
    return dens, 2.0 * kap * comm(C, B), 2.0 * kap * comm(A, C)


def quartic_ii(A, B):
    F = A @ ETA @ B - B @ ETA @ A
    W = ETA @ F @ ETA
    dens = 4.0 * np.einsum("...ij,...ij->...", W, F)
    gA = 8.0 * (W @ B @ ETA - ETA @ B @ W)
    gB = 8.0 * (ETA @ A @ W - W @ A @ ETA)
    return dens, TM.sym(gA), TM.sym(gB)


def quartic_ii_block(A, B):
    """quartic_ii when the time-space entries vanish (stages a1, a2 of action (ii)): F lives in the spatial block,
    where eta acts as the identity, so 4 <F, F>_eta = 4 ||[A_s, B_s]||_F^2."""
    As, Bs = A[..., 1:, 1:], B[..., 1:, 1:]
    C = comm(As, Bs)
    dens = 4.0 * np.einsum("...ij,...ij->...", C, C)
    gA = np.zeros_like(A)
    gB = np.zeros_like(B)
    gA[..., 1:, 1:] = 8.0 * comm(C, Bs)
    gB[..., 1:, 1:] = 8.0 * comm(As, C)
    return dens, gA, gB


def pot_ii_block(M, delta, w, need_grad=True):
    """pot_ii when the time-space entries vanish: tr N^p = (-m00)^p + tr S^p (S the spatial block), the time bracket
    by the binomial in e = m00 - 8 and the spatial bracket telescoped against S0 = diag(delta, 0, 1)."""
    from math import comb
    e = M[..., 0, 0] - 8.0
    S = M[..., 1:, 1:]
    s0 = np.array([delta, 0.0, 1.0])
    eps = S - np.diag(s0)
    Sp = [np.broadcast_to(np.eye(3), S.shape).copy()]
    for _ in range(3):
        Sp.append(Sp[-1] @ S)
    x = -(8.0 + e)
    B = []
    for p in range(1, 5):
        bt = sum(comb(p, k) * (-8.0) ** (p - k) * (-e) ** k for k in range(1, p + 1))
        bs = 0.0
        for k in range(p):
            bs = bs + np.einsum("...ij,...ji->...", Sp[k], eps * (s0 ** (p - 1 - k))[None, :])
        B.append(bt + bs)
    V = w * sum(b * b for b in B)
    if not need_grad:
        return V, None
    G = np.zeros_like(M)
    for p in range(1, 5):
        coef = 2.0 * w * B[p - 1]
        G[..., 0, 0] += coef * (-p * x ** (p - 1))
        G[..., 1:, 1:] += (coef * p)[..., None, None] * Sp[p - 1]
    return V, TM.sym(G)


def no_time_space(M):
    return not np.any(M[..., 0, 1:])


def pot_ii(M, delta, w, need_grad=True):
    """w sum_p (tr N^p - C_p)^2 with the telescoped brackets (no 8^p formed), and its symmetric gradient."""
    M0 = np.diag([8.0, delta, 0.0, 1.0])
    N0 = M0 @ ETA
    eps = (M - M0) @ ETA
    N = N0 + eps
    N0p = [np.eye(4)]
    for _ in range(3):
        N0p.append(N0p[-1] @ N0)
    Np = [np.broadcast_to(np.eye(4), M.shape).copy()]
    for _ in range(3):
        Np.append(Np[-1] @ N)
    B = []
    for p in range(1, 5):
        acc = 0.0
        for k in range(p):
            acc = acc + np.einsum("...ij,...jk,ki->...", Np[k], eps, N0p[p - 1 - k])
        B.append(acc)
    V = w * sum(b * b for b in B)
    if not need_grad:
        return V, None
    G = np.zeros_like(M)
    for p in range(1, 5):
        coef = 2.0 * w * B[p - 1] * p
        G += coef[..., None, None] * np.swapaxes(ETA @ Np[p - 1], -1, -2)
    return V, TM.sym(G)


# ============================================================================= IR (a): the one-dimensional functional
class Grid1D:
    """radial nodes r (with r = 0 when axis=True); held: the axis holds u, v; the inner node (axis=False) and the wall
    hold every variable; the variables outside the stage are held everywhere."""

    def __init__(self, r, stage, axis=True):
        self.r = np.asarray(r, float)
        self.N = len(self.r)
        self.L = np.diff(self.r)
        self.stage = stage
        self.axis = axis
        free = np.zeros((self.N, NVAR), bool)
        for k in STAGE_VARS[stage]:
            free[:, k] = True
        free[-1, :] = False
        if axis:
            free[0, 1] = free[0, 2] = False
        else:
            free[0, :] = False
        self.free = free
        self.nodes = self.N


def grid_1d(R, n, rmin, stage):
    return Grid1D(np.concatenate([[0.0], np.geomspace(rmin, R, n)]), stage, axis=True)


def far_X(cfg, N):
    X = np.zeros((N, NVAR))
    X[:, 0] = cfg["delta"] / 2.0
    X[:, 1] = cfg["delta"] / 2.0
    return X


def energy_1d(X, g1, cfg, need_grad=True, parts=False, unsorted_pin=False):
    """T[Mt] per unit length on the radial grid of g1 (sector (5)); gradient in X (N, 6)."""
    r, L = g1.r, g1.L
    act = cfg["action"]
    M = build_M(X, cfg)
    blockwise = act == "ii" and no_time_space(M)
    A = (M[1:] - M[:-1]) / L[:, None, None]
    E4 = EK = EP = EV = 0.0
    gM = np.zeros_like(M)
    gA = np.zeros_like(A)
    if act == "i":
        lam, dl = sector_eigs(X, cfg, unsorted_pin)
        d = TM.d_target(cfg)
        glam = np.zeros_like(lam)
    for t, wt in zip(GX6, GW6):
        Mt = (1 - t) * M[:-1] + t * M[1:]
        Kt = 0.5 * comm(TM.J_PAIR, Mt)
        rho = r[:-1] + t * L
        wq = 2.0 * np.pi * wt * L * rho
        c = wq / (rho * rho)
        if act == "i":
            dens, ga, gb = quartic_i(A, Kt, cfg["kappa"])
        elif blockwise:
            dens, ga, gb = quartic_ii_block(A, Kt)
        else:
            dens, ga, gb = quartic_ii(A, Kt)
        E4 += float(np.sum(c * dens))
        if need_grad:
            gA += c[:, None, None] * ga
            gMt = 0.5 * comm(c[:, None, None] * gb, TM.J_PAIR)
        if act == "ii":
            V, gV = (pot_ii_block if blockwise else pot_ii)(Mt, cfg["delta"], cfg["w"], need_grad)
            EV += float(np.sum(wq * V))
            if need_grad:
                gMt = gMt + wq[:, None, None] * gV
        else:
            lt = (1 - t) * lam[:-1] + t * lam[1:]
            dd = lt - d
            EP += cfg["H"] * float(np.sum(wq[:, None] * dd * dd))
            if need_grad:
                gl = 2.0 * cfg["H"] * wq[:, None] * dd
                glam[:-1] += (1 - t) * gl
                glam[1:] += t * gl
        if need_grad:
            gMt = TM.sym(gMt)
            gM[:-1] += (1 - t) * gMt
            gM[1:] += t * gMt
    if act == "i":
        dlam = lam[1:] - lam[:-1]
        wK = 2.0 * np.pi * cfg["K"] * 0.5 * (r[1:] + r[:-1]) / L
        EK = float(np.sum(wK[:, None] * dlam * dlam))
        if need_grad:
            gk = 2.0 * wK[:, None] * dlam
            glam[1:] += gk
            glam[:-1] -= gk
    E = E4 + EK + EP + EV
    if not need_grad:
        return (E, dict(E4=E4, EK=EK, EP=EP, EV=EV)) if parts else E
    gM[1:] += gA / L[:, None, None]
    gM[:-1] -= gA / L[:, None, None]
    GX = X_grad_from_G(gM)
    if act == "i":
        GX = GX + np.einsum("na,nak->nk", glam, dl)
    if parts:
        return E, GX, dict(E4=E4, EK=EK, EP=EP, EV=EV)
    return E, GX


class Obj1D:
    """the 1D objective in the free variables, divided by `scale` (the start's energy), so that the optimizer's
    relative tolerances act on an objective of order one (the energies run from 1e-3 to 1e-9)."""

    def __init__(self, g1, cfg, X_base, unsorted_pin=False, scale=1.0):
        self.g1, self.cfg, self.X_base = g1, cfg, X_base
        self.mask = g1.free
        self.unsorted = unsorted_pin
        self.nodes = g1.N
        self.scale = scale

    def X(self, x):
        X = self.X_base.copy()
        X[self.mask] = x
        return X

    def pack(self, X):
        return X[self.mask].copy()

    def energy(self, x):
        return energy_1d(self.X(x), self.g1, self.cfg, need_grad=False, unsorted_pin=self.unsorted)

    def __call__(self, x):
        E, G = energy_1d(self.X(x), self.g1, self.cfg, unsorted_pin=self.unsorted)
        return E / self.scale, G[self.mask] / self.scale


def seed_1d(g1, cfg):
    X = far_X(cfg, g1.N)
    X[:, 1] = bps_profile(g1.r, cfg["delta"], cfg)
    X[-1, 1] = cfg["delta"] / 2.0
    if g1.axis:
        X[0, 1] = 0.0
    return X


def solve_1d_old(X0, g1, cfg, cap, ctx, tag, unsorted_pin=False):
    """the solver the amendment 2 section VI replaces (kept for C24's failing input): one L-BFGS-B call, memory 50,
    ftol 1e-16, gtol 1e-18, unbounded, the twist free, on the objective divided by the start's energy."""
    E0 = abs(energy_1d(X0, g1, cfg, need_grad=False, unsorted_pin=unsorted_pin))
    ob = Obj1D(g1, cfg, X0, unsorted_pin, scale=E0 if E0 > 0 else 1.0)
    x, st = LT.lbfgs_run(ob, ob.pack(X0), cap, ctx, tag, g1.N, chunk=cap, maxcor=50, ftol=1e-16, gtol=1e-18,
                         maxfun_factor=20)
    return ob.X(x), st


NEWTON_MAX = 40
NEWTON_DEC = 1e-13


def descended_mask(g1):
    """the stage's free entries per node, less the twist entry v and the (time, director) entry m03, held at their
    seed values (amendment 2 section VI)."""
    m = g1.free.copy()
    m[:, 2] = False
    m[:, 5] = False
    return m


def hess_1d_banded(ob, x, b0):
    """the banded Hessian of the 1D objective in the descended variables (node-major): three node colors times the
    free entries, central differences of the gradient with the step 1e-4 max(b, 1e-3 b0) per node (as (13)), the
    response at each neighbor divided by its perturbed node's step; symmetrized. Returns (ab, bw), solve_banded form."""
    idx = np.argwhere(ob.mask)
    n = x.size
    node = idx[:, 0]
    X = ob.X(x)
    bnode = np.sqrt(X[:, 1] ** 2 + X[:, 2] ** 2)
    step = 1e-4 * np.maximum(bnode, 1e-3 * b0)
    pos = {(int(a), int(c)): i for i, (a, c) in enumerate(idx)}
    lo = np.empty(n, int)
    hi = np.empty(n, int)
    for i, (a, c) in enumerate(idx):
        nb = [pos[(a + da, v)] for da in (-1, 0, 1) for v in range(NVAR) if (a + da, v) in pos]
        lo[i], hi[i] = min(nb), max(nb)
    bw = int(max(np.max(np.arange(n) - lo), np.max(hi - np.arange(n))))
    raw = np.zeros((2 * bw + 1, n))
    for col in range(3):
        for var in range(NVAR):
            sel = np.where((node % 3 == col) & (idx[:, 1] == var))[0]
            if sel.size == 0:
                continue
            pvec = np.zeros(n)
            pvec[sel] = step[node[sel]]
            hv = 0.5 * (ob(x + pvec)[1] - ob(x - pvec)[1])
            for j in sel:
                rows = np.arange(lo[j], hi[j] + 1)
                raw[bw + rows - j, j] = hv[rows] / step[node[j]]
    ab = np.zeros_like(raw)
    for d in range(0, bw + 1):
        a1 = raw[bw + d, :n - d]   # H[j + d, j]
        a2 = raw[bw - d, d:]       # H[j, j + d]
        m = 0.5 * (a1 + a2)
        ab[bw + d, :n - d] = m
        ab[bw - d, d:] = m
    return ab, bw, 2 * len([1 for col in range(3) for var in range(NVAR)
                            if np.any((node % 3 == col) & (idx[:, 1] == var))])


def newton_polish_1d(ob, x, b0, ui, max_steps=NEWTON_MAX, dec_bar=NEWTON_DEC):
    """at most max_steps damped Newton steps on the banded Hessian, each halved until it lowers the energy and keeps
    u >= 0. The end word: CONVERGED when half the Newton decrement g^T H^-1 g / 2 (in absolute value) is at most
    dec_bar of the energy and the banded Hessian is positive definite (a banded Cholesky succeeds); STATIONARY, NOT A
    MINIMUM when the decrement bar is met and the Cholesky fails; CAPPED when the steps are spent; NOT CONVERGED when a
    step lowers nothing."""
    from scipy.linalg import cholesky_banded, solve_banded
    f, g = ob(x)
    rec = dict(steps=[], evals=0)
    for it in range(max_steps + 1):
        ab, bw, ne = hess_1d_banded(ob, x, b0)
        rec["evals"] += ne
        try:
            d = solve_banded((bw, bw), ab, -g)
            dec = 0.5 * float(-g @ d)
        except Exception:  # noqa: BLE001
            d, dec = None, float("inf")
        if d is not None and abs(dec) <= dec_bar * abs(f):
            try:
                cholesky_banded(ab[:bw + 1], lower=False)
                pd = True
            except Exception:  # noqa: BLE001
                pd = False
            rec.update(word="CONVERGED" if pd else "STATIONARY, NOT A MINIMUM", half_decrement=dec,
                       half_decrement_over_T=abs(dec) / abs(f), hessian_positive_definite=pd, newton_steps=it)
            return x, rec
        if it == max_steps:
            rec.update(word="CAPPED", half_decrement=dec, half_decrement_over_T=abs(dec) / abs(f), newton_steps=it)
            return x, rec
        t = 1.0
        moved = False
        if d is not None:
            for _ in range(60):
                xn = x + t * d
                if np.all(xn[ui] >= 0.0):
                    fn, gn = ob(xn)
                    rec["evals"] += 1
                    if fn < f:
                        moved = True
                        break
                t *= 0.5
        if not moved:
            rec.update(word="NOT CONVERGED", reason="a Newton step that lowers nothing", half_decrement=dec,
                       half_decrement_over_T=abs(dec) / abs(f), newton_steps=it)
            return x, rec
        rec["steps"].append(dict(t=t, drop_rel=(f - fn) / abs(f), half_decrement_over_T=abs(dec) / abs(f)))
        x, f, g = xn, fn, gn
    return x, rec


def solve_1d(X0, g1, cfg, cap, ctx, tag, unsorted_pin=False):
    """the one-dimensional solver of amendment 2 section VI: L-BFGS-B in the descended variables (the twist entry and
    the (time, director) entry held at their seed values), the half-gap u bounded below by 0, memory 50, cap `cap`
    iterations, no library stop on the relative reduction (ftol = gtol = 0: it ends at the cap or when its line search
    makes no progress); then the Newton polish and the end word (CONVERGED, STATIONARY, NOT A MINIMUM, CAPPED, NOT
    CONVERGED). Resumable: the descent from its checkpoint, the polish from the descent's end."""
    from scipy.optimize import minimize
    import warnings
    E0 = abs(energy_1d(X0, g1, cfg, need_grad=False, unsorted_pin=unsorted_pin))
    ob = Obj1D(g1, cfg, X0, unsorted_pin, scale=E0 if E0 > 0 else 1.0)
    ob.mask = descended_mask(g1)
    idx = np.argwhere(ob.mask)
    ui = np.where(idx[:, 1] == 1)[0]
    bounds = [(0.0, None) if v == 1 else (None, None) for v in idx[:, 1]]
    x, st = ctx.load_x(tag)
    if st is None:
        x = ob.pack(X0)
        st = dict(done=0, nfev=0, phase="descent", finished=False)
    if st.get("finished"):
        return ob.X(x), st
    if st["phase"] == "descent":
        while st["done"] < cap:
            box = dict(its=0, cut=None, x=None)

            def make_cb(box):
                def cb(intermediate_result):
                    box["its"] += 1
                    box["x"] = intermediate_result.x
                    if box["its"] % 25 == 0:
                        why = ctx.check()
                        if why:
                            box["cut"] = why
                            raise StopIteration
                return cb
            nf = [0]

            def counted(z):
                nf[0] += 1
                return ob(z)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = minimize(counted, x, jac=True, method="L-BFGS-B", bounds=bounds, callback=make_cb(box),
                               options=dict(maxcor=50, maxiter=cap - st["done"], maxfun=20 * cap, ftol=0.0, gtol=0.0))
            x = np.asarray(res.x, float)
            its = int(res.nit)
            st["done"] += max(1, its)
            st["nfev"] += nf[0]
            st["descent_message"] = str(res.message)
            ctx.evals += nf[0] * g1.N
            ctx.evals_plan += 1.5 * max(1, its) * g1.N
            ctx.save_x(tag, x, st)
            if box["cut"]:
                raise LT.Cut(box["cut"])
            break
        st["phase"] = "polish"
        st["E_descent_end"] = float(energy_1d(ob.X(x), g1, cfg, need_grad=False, unsorted_pin=unsorted_pin))
        ctx.save_x(tag, x, st)
    x, pol = newton_polish_1d(ob, x, cfg["delta"] / 2.0, ui)
    ctx.evals += pol["evals"] * g1.N
    ctx.evals_plan += pol["evals"] * g1.N
    st.update(polish=pol, end=pol["word"], verdict=pol["word"], finished=True,
              u_min=float(np.min(x[ui])) if ui.size else None,
              chunks=[dict(f=float(ob(x)[0]), msg=st.get("descent_message", ""), done=st["done"])])
    ctx.save_x(tag, x, st)
    return ob.X(x), st


def profile_reads(X, r, delta):
    b = np.sqrt(X[:, 1] ** 2 + X[:, 2] ** 2)
    b0 = delta / 2.0
    out = {}
    for q in (0.1, 0.5, 0.9):
        k = int(np.argmax(b >= q * b0))
        if k == 0:
            out[f"rho_{q:g}"] = float(r[0])
        else:
            out[f"rho_{q:g}"] = float(r[k - 1] + (q * b0 - b[k - 1]) / (b[k] - b[k - 1]) * (r[k] - r[k - 1]))
    return out


class _NullCtx:
    """a context for solves inside controls (no folder state, no cap)."""

    def __init__(self, out):
        self.inner = LT.RowCtx("ctl", out, deadline=float("inf"))

    def __getattr__(self, k):
        return getattr(self.inner, k)


def solve_profile(delta, K, R, n=1500, rmin=1e-7, cap=CAP_R1, out=None, stage="a1", action="i", norm=None):
    """a one-dimensional solve for a control or a seed (not a row): returns X, the grid and the record."""
    import tempfile
    tmp = Path(out) if out else Path(tempfile.mkdtemp())
    tmp.mkdir(parents=True, exist_ok=True)
    for f in tmp.glob("*"):
        if f.is_file():
            f.unlink()
    nm = norm or ("0" if K == 0 else "f")
    cfg = cfg_of(action, delta, nm)
    if action == "i":
        cfg["K"] = K
    g1 = grid_1d(R, n, rmin, stage)
    ctx = LT.RowCtx("ctl", tmp, deadline=float("inf"))
    X, st = solve_1d(seed_1d(g1, cfg), g1, cfg, cap, ctx, "s")
    return X, g1, cfg, st


def profile_R2(delta, K):
    """the R1 profile at R = 2 (1500 nodes) for the S seed of controls: (r, b)."""
    X, g1, cfg, st = solve_profile(delta, K, 2.0, out=LT.KDIR / "pa" / f"seed_R2_d{delta:g}_K{K:.3f}")
    return g1.r, np.sqrt(X[:, 1] ** 2 + X[:, 2] ** 2)


# ============================================================================= IR (b): the polar grid (amendment 2 section II)
# The grid carries the co-rotating field Mt(rho, phi), M = U(phi/2) Mt U(phi/2)^T, with
# d_phi M = U (D_phi Mt) U^T, D_phi Mt = d_phi Mt + (1/2)[J, Mt]  (11), the derivative (12): the six entries inside the
# pair block and the (time, director) block periodic (integer numbers, the Nyquist number zeroed), the four entries that
# couple the pair plane to the other axes antiperiodic (half-integer numbers).
PER_PAIRS = [(1, 1), (1, 2), (2, 2), (0, 0), (3, 3), (0, 3)]
ANTI_PAIRS = [(1, 3), (2, 3), (0, 1), (0, 2)]
COMP_ANTI = np.array([(i in (1, 2)) != (j in (1, 2)) for i, j in TM.ENT])
ANTI4 = np.zeros((4, 4), bool)
for _i, _j in ANTI_PAIRS:
    ANTI4[_i, _j] = ANTI4[_j, _i] = True


def fourier_D(n):
    """the derivative of the periodic entries: integer numbers |m| < n/2, the Nyquist number zeroed."""
    k = np.fft.fftfreq(n, 1.0 / n)
    k[n // 2] = 0
    I = np.eye(n)
    return np.real(np.fft.ifft(1j * k[:, None] * np.fft.fft(I, axis=0), axis=0))


def fourier_D_anti(n):
    """the derivative of the antiperiodic entries (12): g = e^{-i phi/2} f, numbers m + 1/2 for m = -n/2 .. n/2 - 1."""
    phi = 2 * np.pi * np.arange(n) / n
    m = np.fft.fftfreq(n, 1.0 / n)
    I = np.eye(n)
    g = np.exp(-0.5j * phi)[:, None] * I
    d = np.exp(0.5j * phi)[:, None] * np.fft.ifft(1j * (m + 0.5)[:, None] * np.fft.fft(g, axis=0), axis=0)
    return np.real(d)


class Polar:
    def __init__(self, Nr, Nphi, rmin, R, name="G1"):
        self.r = np.geomspace(rmin, R, Nr)
        self.Nr, self.Np, self.name = Nr, Nphi, name
        self.phi = 2 * np.pi * np.arange(Nphi) / Nphi
        self.dphi = 2 * np.pi / Nphi
        self.D = fourier_D(Nphi)
        self.Da = fourier_D_anti(Nphi)
        self.L = np.diff(self.r)
        self.free = np.zeros((Nr, Nphi), bool)
        self.free[1:-1] = True
        self.nfree = int(self.free.sum())
        rr = self.r
        dr = np.zeros(Nr)
        dr[1:-1] = 0.5 * (rr[2:] - rr[:-2])
        dr[0] = 0.5 * (rr[1] - rr[0])
        dr[-1] = 0.5 * (rr[-1] - rr[-2])
        self.area = (rr * dr)[:, None] * self.dphi * np.ones((1, Nphi))
        self.nodes = Nr * Nphi
        R_, P_ = np.meshgrid(self.r, self.phi, indexing="ij")
        self.X, self.Y = R_ * np.cos(P_), R_ * np.sin(P_)
        self.rho = R_

    def U(self, alpha):
        """the rotation by alpha in the pair plane, per angle (Nphi, 4, 4)."""
        Uu = np.tile(np.eye(4), (len(alpha), 1, 1))
        Uu[:, 1, 1] = Uu[:, 2, 2] = np.cos(alpha)
        Uu[:, 1, 2], Uu[:, 2, 1] = -np.sin(alpha), np.sin(alpha)
        return Uu


def phi_deriv(F, pg):
    """d_phi of every entry of a co-rotating field by (12) (periodic or antiperiodic per entry)."""
    Bp = np.einsum("jk,rkab->rjab", pg.D, F)
    Ba = np.einsum("jk,rkab->rjab", pg.Da, F)
    return np.where(ANTI4, Ba, Bp)


def phi_deriv_adj(gB, pg):
    return (np.einsum("jk,rjab->rkab", pg.D, np.where(ANTI4, 0.0, gB))
            + np.einsum("jk,rjab->rkab", pg.Da, np.where(ANTI4, gB, 0.0)))


def D_phi(F, pg):
    """D_phi Mt = d_phi Mt + (1/2)[J, Mt] (11)."""
    return phi_deriv(F, pg) + 0.5 * comm(TM.J_PAIR, F)


def sym_field(X, pg, cfg):
    """the field of sector (5) on the polar grid, co-rotating: Mt(rho) at every angle."""
    Mt = build_M(X, cfg)
    return np.broadcast_to(Mt[:, None], (pg.Nr, pg.Np, 4, 4)).copy()


def to_lab(F, pg):
    Uu = pg.U(pg.phi / 2.0)
    return np.einsum("jab,rjbc,jdc->rjad", Uu, F, Uu)


def from_lab(F, pg):
    Uu = pg.U(pg.phi / 2.0)
    return np.einsum("jba,rjbc,jcd->rjad", Uu, F, Uu)


def sym_field_lab(X, pg, cfg):
    """the lab-frame field of sector (5) (the plan's form; C21 (i)'s failing input)."""
    return to_lab(sym_field(X, pg, cfg), pg)


def _energy_core(F, Bn, pg, cfg, need_grad, parts, eig_fn=None):
    act = cfg["action"]
    L = pg.L
    A = (F[1:] - F[:-1]) / L[:, None, None, None]
    E4 = EK = EP = EV = 0.0
    gF = np.zeros_like(F)
    gA = np.zeros_like(A)
    gB = np.zeros_like(F)
    blockwise = act == "ii" and no_time_space(F)
    if act == "i":
        lam, V = (eig_fn or np.linalg.eigh)(F)
        lph = np.einsum("jk,rka->rja", pg.D, lam)
        d = TM.d_target(cfg)
        glam = np.zeros_like(lam)
        glph = np.zeros_like(lam)
        dlr = (lam[1:] - lam[:-1]) / L[:, None, None]
    for t, wt in zip(GX6, GW6):
        Bt = (1 - t) * Bn[:-1] + t * Bn[1:]
        rho = (pg.r[:-1] + t * L)[:, None]
        wq = wt * L[:, None] * rho * pg.dphi
        c = wq / (rho * rho)
        if act == "i":
            dens, ga, gb = quartic_i(A, Bt, cfg["kappa"])
        elif blockwise:
            dens, ga, gb = quartic_ii_block(A, Bt)
        else:
            dens, ga, gb = quartic_ii(A, Bt)
        E4 += float(np.sum(c * dens))
        if need_grad:
            gA += c[..., None, None] * ga
            gbt = c[..., None, None] * gb
            gB[:-1] += (1 - t) * gbt
            gB[1:] += t * gbt
        if act == "ii":
            Mt = (1 - t) * F[:-1] + t * F[1:]
            Vv, gV = (pot_ii_block if blockwise else pot_ii)(Mt, cfg["delta"], cfg["w"], need_grad)
            EV += float(np.sum(wq * Vv))
            if need_grad:
                gm = wq[..., None, None] * gV
                gF[:-1] += (1 - t) * gm
                gF[1:] += t * gm
        else:
            K = cfg["K"]
            lpt = (1 - t) * lph[:-1] + t * lph[1:]
            EK += K * float(np.sum(wq[..., None] * (dlr * dlr + lpt * lpt / (rho * rho)[..., None])))
            lt = (1 - t) * lam[:-1] + t * lam[1:]
            dd = lt - d
            EP += cfg["H"] * float(np.sum(wq[..., None] * dd * dd))
            if need_grad:
                gr = 2.0 * K * wq[..., None] * dlr / L[:, None, None]
                glam[1:] += gr
                glam[:-1] -= gr
                gp = 2.0 * K * (wq / (rho * rho))[..., None] * lpt
                glph[:-1] += (1 - t) * gp
                glph[1:] += t * gp
                gpin = 2.0 * cfg["H"] * wq[..., None] * dd
                glam[:-1] += (1 - t) * gpin
                glam[1:] += t * gpin
    E = E4 + EK + EP + EV
    if not need_grad:
        return E, dict(E4=E4, EK=EK, EP=EP, EV=EV), None, None, None
    gF[1:] += gA / L[:, None, None, None]
    gF[:-1] -= gA / L[:, None, None, None]
    if act == "i":
        glam = glam + np.einsum("jk,rja->rka", pg.D, glph)
        gF += np.einsum("rjia,rja,rjka->rjik", V, glam, V)
    return E, dict(E4=E4, EK=EK, EP=EP, EV=EV), gF, gB, None


def energy_polar(F, pg, cfg, need_grad=True, parts=False, eig_fn=None):
    """Equations (1) or (2) on the polar grid in the co-rotating form (11), (12): the plan's density with
    d_rho M -> d_rho Mt, d_phi M -> D_phi Mt and the eigenvalues of Mt. F: (Nr, Nphi, 4, 4), co-rotating."""
    Bn = D_phi(F, pg)
    E, pr, gF, gB, _ = _energy_core(F, Bn, pg, cfg, need_grad, parts, eig_fn)
    if not need_grad:
        return (E, pr) if parts else E
    gF = gF + phi_deriv_adj(gB, pg) + 0.5 * comm(gB, TM.J_PAIR)
    gF = TM.sym(gF)
    return (E, gF, pr) if parts else (E, gF)


def energy_polar_lab(F, pg, cfg, need_grad=True, parts=False):
    """the plan's form (the lab field, the Fourier derivative with its Nyquist entry zeroed on every entry):
    kept only as C21 (i)'s failing input."""
    Bn = np.einsum("jk,rkab->rjab", pg.D, F)
    E, pr, gF, gB, _ = _energy_core(F, Bn, pg, cfg, need_grad, parts)
    if not need_grad:
        return (E, pr) if parts else E
    gF = TM.sym(gF + np.einsum("jk,rjab->rkab", pg.D, gB))
    return (E, gF, pr) if parts else (E, gF)


def metric_polar(pg, stage):
    nc = TM.NCOMP[stage]
    a = pg.area[pg.free]
    return np.concatenate([a * TM.OFF[c] for c in range(nc)])


class PolarObj:
    def __init__(self, pg, cfg, stage, F_base, scale=1.0, energy=None):
        self.pg, self.cfg, self.stage, self.F_base, self.scale = pg, cfg, stage, F_base, scale
        self.nodes = pg.nodes
        self.efn = energy or energy_polar

    def F(self, x):
        return TM.unpack(x, self.F_base, self.pg, self.stage)

    def energy(self, x):
        return self.efn(self.F(x), self.pg, self.cfg, need_grad=False)

    def energy_grad(self, x):
        E, G = self.efn(self.F(x), self.pg, self.cfg)
        return E, TM.grad_pack(G, self.pg, self.stage)

    def __call__(self, x):
        E, g = self.energy_grad(x)
        return E / self.scale, g / self.scale


# ============================================================================= the measures (invariant under U)
def pair_b(F):
    lam = np.linalg.eigvalsh(F)
    return 0.5 * (lam[..., 1] - lam[..., 0])


def asym_measure(F, pg):
    """S_lambda: the largest over radii (free rings) of the RMS in phi of the phi-dependent part of each ordered
    eigenvalue and of Q."""
    lam = np.linalg.eigvalsh(F)
    Q = TM.block_coupling(F)
    best = 0.0
    for arr in [lam[..., a] for a in range(4)] + [Q]:
        x = arr[1:-1]
        best = max(best, float(np.max(np.sqrt(np.mean((x - x.mean(1, keepdims=True)) ** 2, 1)))))
    return best


def area_measure(F, pg, delta, qs=(0.1, 0.5, 0.9)):
    """A_q (the area inside the first crossing of b = q b0 along each ray) and the largest number of crossings."""
    b = pair_b(F) / (delta / 2.0)
    A, ncross = [], []
    for q in qs:
        rq = np.empty(pg.Np)
        nc = 0
        for j in range(pg.Np):
            col = b[:, j]
            above = col >= q
            k = int(np.argmax(above))
            if not above.any():
                rq[j] = pg.r[-1]
            elif k == 0:
                rq[j] = pg.r[0]
            else:
                rq[j] = pg.r[k - 1] + (q - col[k - 1]) / (col[k] - col[k - 1]) * (pg.r[k] - pg.r[k - 1])
            nc = max(nc, int(np.sum(np.diff(above.astype(int)) != 0)))
        A.append(0.5 * float(np.sum(rq ** 2)) * pg.dphi)
        ncross.append(nc)
    return np.array(A), ncross


def measures(F, pg, cfg, A_ps=None):
    Q = TM.block_coupling(F)[1:-1]
    out = dict(S_lambda=asym_measure(F, pg), Q=float(Q.max()))
    if cfg["action"] == "i":
        out["Delta_d"] = float(TM.slot_deviation(F, cfg)[1:-1].max())
    else:
        lam = np.linalg.eigvalsh(F)[1:-1]
        out["Delta_d"] = float(np.max(np.maximum.reduce([np.abs(lam[..., 3] - 8.0), np.abs(lam[..., 2] - 1.0),
                                                         np.abs(0.5 * (lam[..., 0] + lam[..., 1]) - cfg["delta"] / 2)
                                                         ])))
    A, nc = area_measure(F, pg, cfg["delta"])
    out["A_q"] = A.tolist()
    out["crossings_max"] = nc
    if A_ps is not None:
        out["D_A"] = float(np.max(np.abs(A / np.asarray(A_ps) - 1.0)))
    return out


# ============================================================================= ring layout and ring-local spans
def ring_perm(pg, stage):
    """the raw index of (free ring kk, angle j, component c), ring-major: (nfr, Np * nc)."""
    nc = TM.NCOMP[stage]
    nfr = pg.Nr - 2
    kk = np.arange(nfr)[:, None, None]
    j = np.arange(pg.Np)[None, :, None]
    c = np.arange(nc)[None, None, :]
    return (c * pg.nfree + kk * pg.Np + j).reshape(nfr, pg.Np * nc)


def ring_vectors(F, pg, stage, kinds):
    """per free ring, the vectors of the ring-local spans, in the ring's block order (j * nc + c): 'nyq' (one per
    periodic component, (-1)^j), 'tw' (sum_j e_(k,j) (x) [J, Mt]), 'td' (one per node, [G_td, Mt]). Returns a list
    of (m, p_k) arrays."""
    nc = TM.NCOMP[stage]
    nfr = pg.Nr - 2
    m = pg.Np * nc
    sgn = (-1.0) ** np.arange(pg.Np)
    Tp = comm(TM.J_PAIR, F)[1:-1]
    Tt = comm(TM.G_TD, F)[1:-1]
    out = []
    for kk in range(nfr):
        cols = []
        if "nyq" in kinds:
            for c in range(nc):
                if not COMP_ANTI[c]:
                    v = np.zeros((pg.Np, nc))
                    v[:, c] = sgn
                    cols.append(v.ravel())
        if "tw" in kinds:
            v = np.stack([Tp[kk][:, TM.EI[c], TM.EJ[c]] for c in range(nc)], axis=1)
            cols.append(v.ravel())
        if "td" in kinds and stage == "a3":
            for j in range(pg.Np):
                v = np.zeros((pg.Np, nc))
                v[j] = [Tt[kk][j, TM.EI[c], TM.EJ[c]] for c in range(nc)]
                cols.append(v.ravel())
        out.append(np.column_stack(cols) if cols else np.zeros((m, 0)))
    return out


class RingSpan:
    """a ring-local span with G-orthonormal bases Q_k per ring (Q_k^T G_k Q_k = 1): the G-orthogonal projector,
    block diagonal over the rings."""

    def __init__(self, vecs, g_blocks, rtol=1e-10):
        self.Q = []
        for V, g in zip(vecs, g_blocks):
            if V.shape[1] == 0:
                self.Q.append(V)
                continue
            W = np.sqrt(g)[:, None] * V
            Uu, sv, _ = np.linalg.svd(W, full_matrices=False)
            keep = sv > rtol * max(float(sv[0]), 1e-300)
            self.Q.append(Uu[:, keep] / np.sqrt(g)[:, None])
        self.g = g_blocks

    def project_blocks(self, vb):
        """P v on ring-blocked vectors vb (nfr, m)."""
        out = np.zeros_like(vb)
        for k, Q in enumerate(self.Q):
            if Q.shape[1]:
                out[k] = Q @ (Q.T @ (self.g[k] * vb[k]))
        return out

    def project(self, v, perm):
        vb = v[perm]
        out = np.zeros_like(v)
        out[perm] = self.project_blocks(vb)
        return out

    def dim(self):
        return int(sum(Q.shape[1] for Q in self.Q))


def held_projector(F, pg, stage, Gd):
    """P_perp: the G-orthogonal projector off the integer Nyquist directions and off T_tw (amendment 2 section VII),
    built at the given field; returns (fwd, adj) for x = x0 + P_perp y."""
    perm = ring_perm(pg, stage)
    rs = RingSpan(ring_vectors(F, pg, stage, ("nyq", "tw")), [Gd[p] for p in perm])

    def fwd(y):
        return y - rs.project(y, perm)

    def adj(g):
        # P_perp^T g = g - G Q Q^T g (ring-blocked)
        gb = g[perm]
        out = g.copy()
        for k, Q in enumerate(rs.Q):
            if Q.shape[1]:
                out[perm[k]] -= rs.g[k] * (Q @ (Q.T @ gb[k]))
        return out
    return fwd, adj, rs


# ============================================================================= the flat span on the polar grid
def sd_columns_fourier(F, pg, stage, rings=None):
    """the columns of (10) on the polar grid (amendment 2 section VII, amendment 3 section I): for each free ring k a
    real Fourier basis of stream functions without the Nyquist number (1, cos m phi, sin m phi, m < Np/2), the column
    (1/rho)(d_phi psi d_rho Mt - d_rho psi D_phi Mt), d_rho psi by centered differences (on rings k - 1, k + 1),
    d_phi psi exact. Returns a list over rings of (kk, offsets (-1, 0, 1), segments (m, q) per offset)."""
    nc = TM.NCOMP[stage]
    nfr = pg.Nr - 2
    Fr = np.gradient(F, pg.r, axis=0, edge_order=1)
    Fp = D_phi(F, pg)
    r = pg.r
    phi = pg.phi
    fs, dfs = [np.ones(pg.Np)], [np.zeros(pg.Np)]
    for mm in range(1, pg.Np // 2):
        fs += [np.cos(mm * phi), np.sin(mm * phi)]
        dfs += [-mm * np.sin(mm * phi), mm * np.cos(mm * phi)]
    fs, dfs = np.array(fs).T, np.array(dfs).T  # (Np, q)
    out = []
    for kk in (range(nfr) if rings is None else rings):
        k = kk + 1  # the grid ring
        segs = {}
        # ring k: the phi term (1/rho_k) d_phi psi d_rho Mt
        seg0 = np.einsum("jq,jc->jcq", dfs, np.stack([Fr[k][:, TM.EI[c], TM.EJ[c]] for c in range(nc)], 1)) / r[k]
        segs[0] = seg0.reshape(pg.Np * nc, -1)
        for off in (-1, 1):
            i = k + off
            if i < 1 or i > pg.Nr - 2:
                continue
            # at ring i the centered d_rho psi = (psi_{i+1} - psi_{i-1}) / (r_{i+1} - r_{i-1}): psi lives on ring k
            coef = (1.0 if off == -1 else -1.0) / (r[i + 1] - r[i - 1])
            seg = -np.einsum("jq,jc->jcq", fs * coef, np.stack([Fp[i][:, TM.EI[c], TM.EJ[c]] for c in range(nc)], 1)) / r[i]
            segs[off] = seg.reshape(pg.Np * nc, -1)
        out.append((kk, segs))
    return out


def polar_flat(F, pg, stage, K, mode=None):
    """(7) (T_td at a3 plus one twist per ring) at K != 0, (10) (T_td at a3 plus T_sd) at K = 0, on the co-rotating
    field; mode: 'tw' or 'sd' (one part only), 'nyq+' (the span plus the Nyquist directions and the twist, for the
    kicks). A FlatProjector on raw vectors."""
    Gd = metric_polar(pg, stage)
    perm = ring_perm(pg, stage)
    nvar = Gd.size
    rows_l, cols_l, vals_l = [], [], []
    ncol = [0]

    def add_ring_cols(blocks):
        for kk, V in enumerate(blocks):
            for q in range(V.shape[1]):
                nz = np.nonzero(V[:, q])[0]
                rows_l.append(perm[kk][nz])
                cols_l.append(np.full(nz.size, ncol[0]))
                vals_l.append(V[nz, q])
                ncol[0] += 1
    use = mode or ("sd" if K == 0 else "tw")
    kinds = []
    if stage == "a3" and mode in (None, "nyq+"):
        kinds.append("td")
    if use in ("tw", "nyq+") or (mode == "nyq+"):
        kinds.append("tw")
    if mode == "nyq+":
        kinds.append("nyq")
    if kinds:
        add_ring_cols(ring_vectors(F, pg, stage, tuple(kinds)))
    if use == "sd" or (mode == "nyq+" and K == 0):
        for kk, segs in sd_columns_fourier(F, pg, stage):
            q = next(iter(segs.values())).shape[1]
            for qq in range(q):
                for off, S in segs.items():
                    nz = np.nonzero(S[:, qq])[0]
                    rows_l.append(perm[kk + off][nz])
                    cols_l.append(np.full(nz.size, ncol[0]))
                    vals_l.append(S[nz, qq])
                ncol[0] += 1
    if ncol[0] == 0:
        B = sp.csc_matrix((nvar, 0))
    else:
        B = sp.csc_matrix((np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))),
                          shape=(nvar, ncol[0]))
    return TM.FlatProjector(B, Gd)


def LT_tangent_cols(T, pg, stage):
    return TM._tangent_columns_node(T, pg, stage)


# ============================================================================= the products of (13) and the assembly
def ring_steps(F, pg, c=1e-4):
    """(13): h_k = c max(min_j b_kj, 1e-3 mean_j b_kj) per free ring (c = 1e-4 is the step of (13))."""
    b = pair_b(F)[1:-1]
    return c * np.maximum(b.min(axis=1), 1e-3 * b.mean(axis=1))


def color_products(grad_fn, x, pg, stage, hk):
    """the product H v of a general raw vector: the sum over the three ring colors of a central gradient difference,
    each ring's part scaled so that its largest change is that ring's step, the response at each ring divided by the
    scale of its single perturbed neighbor in that color."""
    perm = ring_perm(pg, stage)
    nfr = perm.shape[0]

    def prod(v):
        vb = v[perm]
        out = np.zeros_like(v)
        for col in range(3):
            rings = np.arange(col, nfr, 3)
            mx = np.max(np.abs(vb[rings]), axis=1)
            sc = np.where(mx > 0, hk[rings] / np.where(mx > 0, mx, 1.0), 0.0)
            if not np.any(sc > 0):
                continue
            p = np.zeros_like(v)
            for r_, s_ in zip(rings, sc):
                p[perm[r_]] = vb[r_] * s_
            dg = 0.5 * (grad_fn(x + p) - grad_fn(x - p))
            scale_of = np.zeros(nfr)
            for r_, s_ in zip(rings, sc):
                for q in (r_ - 1, r_, r_ + 1):
                    if 0 <= q < nfr:
                        scale_of[q] = s_
            for q in range(nfr):
                if scale_of[q] > 0:
                    out[perm[q]] += dg[perm[q]] / scale_of[q]
        return out
    return prod


class Blocks:
    """the Hessian as its diagonal ring blocks D[k] and upper blocks C[k] = H[k, k+1] (ring-major order)."""

    def __init__(self, D, C, g, perm):
        self.D, self.C, self.g, self.perm = D, C, g, perm


def assemble_polar(grad_fn, x, pg, stage, Gd, hk, ctx=None, drop_couplings=False):
    """the ring blocks by central differences with the per-ring steps hk: three ring colors x Np x components
    products, the rings of one color perturbed at once, each by its own step; the response at rings k - 1, k, k + 1
    divided by the step of its perturbed neighbor. Returns the Blocks (D symmetrized, C the mean of its two reads), the
    products, and sigma_k of C9 (the largest asymmetry of each ring's reads over its diagonal scale, before the
    means)."""
    nc = TM.NCOMP[stage]
    nfr = pg.Nr - 2
    m = pg.Np * nc
    perm = ring_perm(pg, stage)
    D = np.zeros((nfr, m, m))
    C = np.zeros((nfr - 1, m, m))
    first = np.zeros(nfr - 1, int)  # which read filled C[k] first: 1 the column read (from ring k + 1), 2 the row read
    asym = np.zeros(nfr)
    nprod = 0
    g = Gd[perm]
    gs = np.sqrt(g)
    for col in range(3):
        rings = np.arange(col, nfr, 3)
        for jc in range(m):
            v = np.zeros(x.size)
            v[perm[rings, jc]] = hk[rings]
            hv = 0.5 * (grad_fn(x + v) - grad_fn(x - v))
            nprod += 1
            for kk in rings:
                h_ = hk[kk]
                D[kk][:, jc] = hv[perm[kk]] / h_
                if drop_couplings:
                    continue
                if kk > 0:  # the column jc of C[kk - 1] = H[kk - 1, kk]
                    newc = hv[perm[kk - 1]] / h_
                    if first[kk - 1] == 0 or first[kk - 1] == 1:
                        first[kk - 1] = 1
                        C[kk - 1][:, jc] = newc
                    else:
                        dif = newc - C[kk - 1][:, jc]
                        a_ = np.max(np.abs(dif / (gs[kk - 1] * gs[kk][jc])))
                        asym[kk - 1] = max(asym[kk - 1], a_)
                        asym[kk] = max(asym[kk], a_)
                        C[kk - 1][:, jc] = 0.5 * (newc + C[kk - 1][:, jc])
                if kk < nfr - 1:  # the row jc of C[kk] = H[kk + 1, kk]^T
                    newr = hv[perm[kk + 1]] / h_
                    if first[kk] == 0 or first[kk] == 2:
                        first[kk] = 2
                        C[kk][jc, :] = newr
                    else:
                        dif = newr - C[kk][jc, :]
                        a_ = np.max(np.abs(dif / (gs[kk][jc] * gs[kk + 1])))
                        asym[kk] = max(asym[kk], a_)
                        asym[kk + 1] = max(asym[kk + 1], a_)
                        C[kk][jc, :] = 0.5 * (newr + C[kk][jc, :])
            if ctx is not None and nprod % 64 == 0:
                why = ctx.check()
                if why:
                    raise LT.Cut(why)
    dk = np.zeros(nfr)
    for k in range(nfr):
        a_ = np.max(np.abs((D[k] - D[k].T) / np.outer(gs[k], gs[k])))
        asym[k] = max(asym[k], a_)
        D[k] = 0.5 * (D[k] + D[k].T)
        dk[k] = float(np.max(np.diag(D[k]) / g[k]))
    sigma_k = asym / np.where(dk > 0, dk, 1.0)
    return Blocks(D, C, g, perm), nprod, dict(sigma_k=sigma_k, d_k=dk)


def ring_levels(Bk):
    """the level of the span on each ring: the Gershgorin bound of the largest generalized value of ring k's diagonal
    block (G^-1/2 D_k G^-1/2). Every value read off the span (the lowest 32 at most, each ring holding more than 32
    directions off it) lies at or below the largest value of any ring's compressed block, so at or below every s_k:
    the span reads at s_k, above every value read (the property amendment 3 (15) asks of s)."""
    out = np.empty(len(Bk.D))
    for k in range(len(Bk.D)):
        gs_k = np.sqrt(Bk.g[k])
        Dn = Bk.D[k] / gs_k[:, None] / gs_k[None, :]
        out[k] = float(np.max(np.diag(Dn) + np.sum(np.abs(Dn), 1) - np.abs(np.diag(Dn))))
    return out


def deflate_blocks(Bk, rs, s):
    """(15) in place: D'_k = (1 - P_k)^T D_k (1 - P_k) + s_k G_k P_k, C'_k = (1 - P_k)^T C_k (1 - P_{k+1}), with
    P_k = Q_k Q_k^T G_k (the ring-local span rs); s a number or one per ring. A second call with a larger span is exact
    (the first term's s G P vanishes under the larger projection)."""
    nfr = Bk.D.shape[0]
    s_k = np.broadcast_to(np.asarray(s, float), (nfr,))
    Pm = []
    for k in range(nfr):
        Q = rs.Q[k]
        Pm.append(None if Q.shape[1] == 0 else Q @ (Q.T * Bk.g[k][None, :]))
    for k in range(nfr):
        if Pm[k] is not None:
            I_P = np.eye(Bk.D.shape[1]) - Pm[k]
            Gk = Bk.g[k]
            Bk.D[k] = I_P.T @ Bk.D[k] @ I_P + s_k[k] * (Gk[:, None] * Pm[k])
            Bk.D[k] = 0.5 * (Bk.D[k] + Bk.D[k].T)
    for k in range(nfr - 1):
        A = Bk.C[k]
        if Pm[k] is not None:
            A = (np.eye(A.shape[0]) - Pm[k]).T @ A
        if Pm[k + 1] is not None:
            A = A @ (np.eye(A.shape[1]) - Pm[k + 1])
        Bk.C[k] = A
    return Bk


def restricted_blocks(Bk, rs):
    """the restriction of H to a ring-local span (G-orthonormal coordinates): Q_k^T D_k Q_k, Q_k^T C_k Q_{k+1}."""
    D = [Q.T @ Dk @ Q for Q, Dk in zip(rs.Q, Bk.D)]
    C = [rs.Q[k].T @ Bk.C[k] @ rs.Q[k + 1] for k in range(len(Bk.C))]
    g = [np.ones(Q.shape[1]) for Q in rs.Q]
    return Blocks(D, C, g, None)


def schur_count(Bk, sigma, keep=False):
    """the number of generalized eigenvalues below sigma: the inertia of the standardized G^-1/2 H G^-1/2 - sigma
    by the block LDL^T over the blocks (Sylvester: the inertia of H - sigma G); returns (count, singular flag, factors
    if keep). A complement is singular when an eigenvalue is at most 4 machine epsilons of its largest. Blocks may have
    unequal sizes (zero sizes skipped)."""
    neg = 0
    singular = False
    prev = None
    facs = []
    eps4 = 4.0 * np.finfo(float).eps
    for k in range(len(Bk.D)):
        gs_k = np.sqrt(Bk.g[k])
        if gs_k.size == 0:
            prev = (np.zeros(0), np.zeros((0, 0)))
            if keep:
                facs.append(prev)
            continue
        Dk = Bk.D[k] / gs_k[:, None] / gs_k[None, :] - sigma * np.eye(gs_k.size)
        if k > 0 and prev is not None and prev[0].size:
            w, Qm = prev
            Ck = Bk.C[k - 1] / np.sqrt(Bk.g[k - 1])[:, None] / gs_k[None, :]
            Y = Qm.T @ Ck
            Dk = Dk - Y.T @ (Y / w[:, None])
        S = 0.5 * (Dk + Dk.T)
        w, Qm = np.linalg.eigh(S)
        neg += int(np.sum(w < 0))
        if np.min(np.abs(w)) <= eps4 * max(np.max(np.abs(w)), 1e-300):
            singular = True
        prev = (w, Qm)
        if keep:
            facs.append((w, Qm))
    return neg, singular, facs


def block_solve(Bk, facs, rhs):
    """solve (H - sigma G) x = rhs with the stored standardized Schur factors (rhs: a list of blocks)."""
    nb = len(Bk.D)
    gsl = [np.sqrt(g) for g in Bk.g]
    y = [None] * nb
    for k in range(nb):
        yk = np.array(rhs[k], dtype=float, copy=True) / gsl[k]
        if k > 0 and facs[k - 1][0].size:
            w, Qm = facs[k - 1]
            Ck = Bk.C[k - 1] / gsl[k - 1][:, None] / gsl[k][None, :]
            yk = yk - Ck.T @ (Qm @ ((Qm.T @ y[k - 1]) / w))
        y[k] = yk
    x = [None] * nb
    for k in range(nb - 1, -1, -1):
        w, Qm = facs[k]
        if k == nb - 1:
            z = y[k]
        else:
            Ck = Bk.C[k] / gsl[k][:, None] / gsl[k + 1][None, :]
            z = y[k] - Ck @ x[k + 1]
        x[k] = Qm @ ((Qm.T @ z) / w)
    return [xk / g_ for xk, g_ in zip(x, gsl)]


def gershgorin(Bk):
    lo, hi = np.inf, -np.inf
    nb = len(Bk.D)
    for k in range(nb):
        if Bk.D[k].size == 0:
            continue
        gs_k = np.sqrt(Bk.g[k])
        Dn = Bk.D[k] / gs_k[:, None] / gs_k[None, :]
        rad = np.sum(np.abs(Dn), 1) - np.abs(np.diag(Dn))
        if k > 0 and Bk.C[k - 1].size:
            rad += np.sum(np.abs(Bk.C[k - 1].T / gs_k[:, None] / np.sqrt(Bk.g[k - 1])[None, :]), 1)
        if k < nb - 1 and Bk.C[k].size:
            rad += np.sum(np.abs(Bk.C[k] / gs_k[:, None] / np.sqrt(Bk.g[k + 1])[None, :]), 1)
        lo = min(lo, float(np.min(np.diag(Dn) - rad)))
        hi = max(hi, float(np.max(np.diag(Dn) + rad)))
    return lo, hi


def bisect_values(Bk, nread, rec, cap_fact, rel_tol=1e-11, ctx=None, lo=None, hi=None):
    """the lowest nread generalized values by bisection on the count, every count serving all brackets, each to
    rel_tol of the Gershgorin scale."""
    if lo is None:
        lo, hi = gershgorin(Bk)
    scale = max(abs(lo), abs(hi))
    lo_k = np.full(nread, lo - 1e-12 * scale)
    hi_k = np.full(nread, hi + 1e-12 * scale)
    tol = rel_tol * scale
    while rec["factorizations"] < cap_fact - nread:
        widths = hi_k - lo_k
        k = int(np.argmax(widths))
        if widths[k] <= tol:
            break
        s = 0.5 * (lo_k[k] + hi_k[k])
        c, _, _ = schur_count(Bk, s)
        rec["factorizations"] += 1
        rec["counts"] += 1
        for kk in range(nread):
            if c >= kk + 1:
                hi_k[kk] = min(hi_k[kk], s)
            else:
                lo_k[kk] = max(lo_k[kk], s)
        if ctx is not None and rec["counts"] % 10 == 0:
            why = ctx.check()
            if why:
                raise LT.Cut(why)
    if np.any(hi_k - lo_k > tol):
        return None, tol, scale
    return 0.5 * (lo_k + hi_k), tol, scale


def inverse_vectors(Bk, vals, tol, nvar, seed=6813, rec=None):
    """one factorization per value for its inverse iteration; G-orthogonalized against the earlier vectors; raw
    vectors through the blocks' perm (or ring-blocked lists when perm is None)."""
    rng = np.random.default_rng(seed)
    vecs = []
    for v_ in vals:
        _, _, facs = schur_count(Bk, v_ - 1e-3 * tol, keep=True)
        if rec is not None:
            rec["factorizations"] += 1
        x = [rng.normal(size=len(g)) for g in Bk.g]
        for _ in range(4):
            x = block_solve(Bk, facs, [g * xi for g, xi in zip(Bk.g, x)])
            for u in vecs:
                ip = sum(float(np.sum(g * a * b)) for g, a, b in zip(Bk.g, u, x))
                x = [xi - ip * ui for xi, ui in zip(x, u)]
            nrm = np.sqrt(sum(float(np.sum(g * xi * xi)) for g, xi in zip(Bk.g, x)))
            x = [xi / nrm for xi in x]
        vecs.append(x)
        del facs
    if Bk.perm is None:
        return vecs
    out = []
    for x in vecs:
        u = np.zeros(nvar)
        for p, xi in zip(Bk.perm, x):
            u[p] = xi
        out.append(u)
    return out


# ============================================================================= the penalty read at K = 0 (amendment 3 (16))
PEN_W = 1e3


def penalty_segments(F, pg, stage, rs_nyq, Gd):
    """the columns of (10) in the Fourier basis of each ring, taken off the Nyquist directions, scaled to G-unit norm,
    as G b per ring offset: a list over rings of (kk, {offset: (m, q) array of G b segments})."""
    perm = ring_perm(pg, stage)
    out = []
    for kk, segs in sd_columns_fourier(F, pg, stage):
        S = {}
        for off, seg in segs.items():
            r_ = kk + off
            seg = seg.copy()
            Q = rs_nyq.Q[r_]
            if Q.shape[1]:
                g = rs_nyq.g[r_]
                seg = seg - Q @ (Q.T @ (g[:, None] * seg))
            S[off] = seg
        nrm2 = sum(np.sum(Gd[perm[kk + off]][:, None] * s_ * s_, axis=0) for off, s_ in S.items())
        nrm = np.sqrt(np.where(nrm2 > 0, nrm2, 1.0))
        out.append((kk, {off: Gd[perm[kk + off]][:, None] * s_ / nrm[None, :] for off, s_ in S.items()}))
    return out


def super_blocks(Bk):
    """the two-ring super-blocks of the ring blocks (rings 2p, 2p + 1): SD_p and SC_p (to p + 1)."""
    nfr = len(Bk.D)
    m = Bk.D[0].shape[0]
    P = nfr // 2
    SD = np.zeros((P, 2 * m, 2 * m))
    SC = np.zeros((max(P - 1, 0), 2 * m, 2 * m))
    for p in range(P):
        a, b = 2 * p, 2 * p + 1
        SD[p][:m, :m] = Bk.D[a]
        SD[p][m:, m:] = Bk.D[b]
        SD[p][:m, m:] = Bk.C[a]
        SD[p][m:, :m] = Bk.C[a].T
        if p < P - 1:
            SC[p][m:, :m] = Bk.C[b]
    g = [np.concatenate([Bk.g[2 * p], Bk.g[2 * p + 1]]) for p in range(P)]
    perm = [np.concatenate([Bk.perm[2 * p], Bk.perm[2 * p + 1]]) for p in range(P)]
    return Blocks(SD, SC, g, perm)


def add_penalty(SB, segs, dk, w, m):
    """add G B W B^T G (W = w d_k(c)) into the super-blocks: a column on ring k touches rings k - 1, k, k + 1, so the
    terms couple rings at most two apart (one super-block apart)."""
    for kk, S in segs:
        wk = w * dk[kk]
        offs = list(S.keys())
        for o1 in offs:
            for o2 in offs:
                X = wk * (S[o1] @ S[o2].T)
                r1, r2 = kk + o1, kk + o2
                p1, p2 = r1 // 2, r2 // 2
                a1, a2 = (r1 % 2) * m, (r2 % 2) * m
                if p1 == p2:
                    SB.D[p1][a1:a1 + m, a2:a2 + m] += X
                elif p2 == p1 + 1:
                    SB.C[p1][a1:a1 + m, a2:a2 + m] += X
    return SB


def dense_from_blocks(Bk):
    sizes = [d.shape[0] for d in Bk.D]
    off = np.concatenate([[0], np.cumsum(sizes)])
    n = off[-1]
    Hd = np.zeros((n, n))
    for k in range(len(Bk.D)):
        Hd[off[k]:off[k + 1], off[k]:off[k + 1]] = Bk.D[k]
        if k < len(Bk.C):
            Hd[off[k]:off[k + 1], off[k + 1]:off[k + 2]] = Bk.C[k]
            Hd[off[k + 1]:off[k + 2], off[k]:off[k + 1]] = Bk.C[k].T
    return Hd, np.concatenate(Bk.g)


# ============================================================================= the polar preconditioner
def polar_fe(pg):
    """linear-element stiffness S, angular W and mass Mm on the free rings (tridiagonal, banded form)."""
    r, L = pg.r, pg.L
    nfr = pg.Nr - 2
    diagS, diagW, diagM = np.zeros(pg.Nr), np.zeros(pg.Nr), np.zeros(pg.Nr)
    offS, offW, offM = np.zeros(pg.Nr - 1), np.zeros(pg.Nr - 1), np.zeros(pg.Nr - 1)
    for t, wt in zip(GX6, GW6):
        rho = r[:-1] + t * L
        w = wt * L
        diagS[:-1] += w * rho / L ** 2
        diagS[1:] += w * rho / L ** 2
        offS += -w * rho / L ** 2
        diagW[:-1] += w * (1 - t) ** 2 / rho
        diagW[1:] += w * t * t / rho
        offW += w * t * (1 - t) / rho
        diagM[:-1] += w * rho * (1 - t) ** 2
        diagM[1:] += w * rho * t * t
        offM += w * rho * t * (1 - t)
    sl = slice(1, pg.Nr - 1)
    out = {}
    for name, dg, of in (("S", diagS, offS), ("W", diagW, offW), ("M", diagM, offM)):
        ab = np.zeros((3, nfr))
        ab[1] = dg[sl]
        ab[0, 1:] = of[1:pg.Nr - 2]
        ab[2, :-1] = of[1:pg.Nr - 2]
        out[name] = ab
    return out


def polar_precond(pg, stage, c, H=TM.H_PIN):
    """A^-1 per component and Fourier mode: A = OFF dphi (2 c (S + k^2 W) + 2 H Mm), a banded solve."""
    fe = polar_fe(pg)
    nc = TM.NCOMP[stage]
    nfr = pg.Nr - 2
    k = np.fft.rfftfreq(pg.Np, 1.0 / pg.Np)
    if pg.Np % 2 == 0:
        k[-1] = 0.0
    mats = [[TM.OFF[cc] * pg.dphi * (2 * c * (fe["S"] + kk * kk * fe["W"]) + 2 * H * fe["M"]) for kk in k]
            for cc in range(nc)]

    def inv(rv):
        out = np.empty_like(rv)
        for cc in range(nc):
            X = rv[cc * pg.nfree:(cc + 1) * pg.nfree].reshape(nfr, pg.Np)
            Xh = np.fft.rfft(X, axis=1)
            for m in range(Xh.shape[1]):
                ab = mats[cc][m]
                Xh[:, m] = solve_banded((1, 1), ab, Xh[:, m].real) + 1j * solve_banded((1, 1), ab, Xh[:, m].imag)
            out[cc * pg.nfree:(cc + 1) * pg.nfree] = np.fft.irfft(Xh, n=pg.Np, axis=1).ravel()
        return out
    return inv


# ============================================================================= the read off the null spans (amendment 3 section I)
TEST_FLOOR = 10.0  # the floor -10 phi of section 4.4


def read_off_span(F, pg, cfg, stage, x, grad_fn, Gd, phi, ctx=None, cap_fact=500, seed=6813):
    """the direct reader on the complement of the null span S (amendment 3 (14) to (16)). K != 0 and action (ii):
    the ring-local deflation (15) of the Nyquist directions, T_tw (and T_td at a3); K = 0: the Nyquist directions (and
    T_td at a3) deflated, the family (10) by the penalty (16) over two-ring super-blocks, read at w and at 10 w (the
    guard). Returns a record: N_c(-10 phi), the lowest values off the span (8, or up to 32 when N_c > 8) and their
    vectors, the span's own values, the counts, and the failure if any."""
    K = cfg["K"] if cfg["action"] == "i" else TM.SQRT10
    hk = ring_steps(F, pg)
    rec = dict(factorizations=0, counts=0, reader="direct, amendments 2 and 3")
    Bk, nasm, c9a = assemble_polar(grad_fn, x, pg, stage, Gd, hk, ctx)
    rec["assembly_products"] = nasm
    s = ring_levels(Bk)
    rec["s_levels"] = dict(min=float(s.min()), max=float(s.max()), largest_diagonal=float(np.max(c9a["d_k"])))
    sig = -TEST_FLOOR * phi
    rec["floor"] = sig
    gblocks = list(Bk.g)
    rs_nyq = RingSpan(ring_vectors(F, pg, stage, ("nyq",)), gblocks)
    span_kinds = ("tw", "td") if K != 0 else ("td",)
    # the span's own values (the twist and T_td at K != 0; at K = 0 T_td's, (10)'s count by difference below)
    rs_tw = RingSpan(ring_vectors(F, pg, stage, ("tw", "td")), gblocks)
    RB = restricted_blocks(Bk, rs_tw)
    n_span, _, _ = schur_count(RB, sig)
    rec["factorizations"] += 1
    sv, _, _ = bisect_values(RB, min(8, sum(len(g) for g in RB.g)), dict(factorizations=0, counts=0), 10 ** 6)
    rec["span_values"] = None if sv is None else sv.tolist()
    rec["span_count_below_floor"] = int(n_span)
    deflate_blocks(Bk, rs_nyq, s)
    if K == 0:
        n_nyq, sing, _ = schur_count(Bk, sig)
        rec["factorizations"] += 1
        rec["count_nyquist_only"] = int(n_nyq)
        if stage == "a3":
            rs_all = RingSpan(ring_vectors(F, pg, stage, ("nyq", "td")), gblocks)
            deflate_blocks(Bk, rs_all, s)
        segs = penalty_segments(F, pg, stage, rs_nyq, Gd)
        m = Bk.D.shape[1]
        SB = super_blocks(Bk)
        del Bk
        add_penalty(SB, segs, c9a["d_k"], PEN_W, m)
        read_blocks = SB
    else:
        rs_all = RingSpan(ring_vectors(F, pg, stage, ("nyq",) + span_kinds), gblocks)
        deflate_blocks(Bk, rs_all, s)
        read_blocks = Bk
    n_c, sing, _ = schur_count(read_blocks, sig)
    rec["factorizations"] += 1
    if sing:
        sig2 = sig * (1 + 1e-3)
        n_c, sing, _ = schur_count(read_blocks, sig2)
        rec["factorizations"] += 1
        if sing:
            rec["failed"] = "a singular Schur complement at both shifts"
            return rec
    rec["N_c"] = int(n_c)
    nread = int(min(max(8, n_c), 32))
    vals, tol, scale = bisect_values(read_blocks, nread, rec, cap_fact, rel_tol=1e-11, ctx=ctx)
    if vals is None:
        rec["failed"] = "the cap of factorizations passed"
        return rec
    rec["values"] = vals.tolist()
    rec["gershgorin_scale"] = scale
    vecs = inverse_vectors(read_blocks, vals, tol, Gd.size, seed=seed, rec=rec)
    if rec["factorizations"] > cap_fact:
        rec["failed"] = "the cap of factorizations passed"
        return rec
    if K == 0:
        rec["values_note"] = "penalized value, biased low; not compared"
        rec["span_count_10"] = int(rec["count_nyquist_only"] - n_c)
        # the guard: the count at 10 w
        add_penalty(read_blocks, segs, c9a["d_k"], 9.0 * PEN_W, m)
        n_c10, _, _ = schur_count(read_blocks, sig)
        rec["factorizations"] += 1
        rec["N_c_10w"] = int(n_c10)
        if n_c10 != n_c:
            rec["failed"] = f"the counts at w and 10 w differ ({n_c} and {n_c10})"
    rec["_vectors"] = vecs
    rec["c9_assembly"] = dict(sigma_k_max=float(np.max(c9a["sigma_k"])), d_k_min=float(np.min(c9a["d_k"])),
                              d_k_max=float(np.max(c9a["d_k"])))
    rec["_sigma_k"] = c9a["sigma_k"]
    rec["_d_k"] = c9a["d_k"]
    rec["_hk"] = hk
    return rec


def c9_per_ring(grad_fn, x, F, pg, stage, Gd, d_k, sigma_k, vecs):
    """C9 on the polar grid (amendment 2 section IV): nu_k = max_u ||(H_c u - H_{c/10} u)_k||_{G_k^-1} /
    (||u_k||_{G_k} d_k) over three smoothed G-unit vectors, c = 1e-4; sigma_k from the assembly; met if both are at
    most 1e-5 on every ring."""
    perm = ring_perm(pg, stage)
    p1 = color_products(grad_fn, x, pg, stage, ring_steps(F, pg, 1e-4))
    p2 = color_products(grad_fn, x, pg, stage, ring_steps(F, pg, 1e-5))
    nu = np.zeros(perm.shape[0])
    for v in vecs:
        u = v / np.sqrt(np.sum(Gd * v * v))
        dv = (p1(u) - p2(u))[perm]
        ub = u[perm]
        g = Gd[perm]
        num = np.sqrt(np.sum(dv * dv / g, axis=1))
        den = np.sqrt(np.sum(g * ub * ub, axis=1)) * d_k
        nu = np.maximum(nu, np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0))
    met = bool(np.all(nu <= 1e-5) and np.all(sigma_k <= 1e-5))
    return dict(met=met, nu_k_max=float(nu.max()), sigma_k_max=float(np.max(sigma_k)),
                ring_nu_max=int(np.argmax(nu)), ring_sigma_max=int(np.argmax(sigma_k)))


def phi_nu_13(grad_fn, x, F, pg, stage, Gd, vecs):
    """the plan's phi and nu on three smoothed vectors with the products of (13) at c = 1e-3, 1e-4, 1e-5 in place of
    the largest changes 1e-5, 1e-6, 1e-7 (amendment 2 section III)."""
    prods = {c: color_products(grad_fn, x, pg, stage, ring_steps(F, pg, c)) for c in (1e-3, 1e-4, 1e-5)}
    us = [v / np.sqrt(np.sum(Gd * v * v)) for v in vecs]
    Hv = {c: [prods[c](u) for u in us] for c in prods}
    R = {c: [float(u @ hv) for u, hv in zip(us, Hv[c])] for c in Hv}
    phi = 0.0
    for i in range(len(us)):
        phi = max(phi, abs(R[1e-4][i] - R[1e-3][i]), abs(R[1e-4][i] - R[1e-5][i]))
        for j in range(i + 1, len(us)):
            phi = max(phi, abs(float(us[i] @ Hv[1e-4][j]) - float(us[j] @ Hv[1e-4][i])))
    nu = max(float(np.sqrt(np.sum((Hv[1e-3][i] - Hv[1e-4][i]) ** 2 / Gd))) for i in range(len(us)))
    return dict(phi=phi, nu=nu, products=9), prods[1e-4]


def angular_content(u, pg, stage, F=None):
    """the Fourier weight of each entry of a raw vector in the co-rotating frame (integer numbers for the periodic
    entries, half-integer for the antiperiodic ones); the dominant |n| (or |nu|) and the ring of largest weight."""
    nc = TM.NCOMP[stage]
    nfr = pg.Nr - 2
    area = pg.area[1:-1]
    w_int = np.zeros(pg.Np // 2 + 1)
    w_half = np.zeros(pg.Np // 2)
    ring_w = np.zeros(nfr)
    for c in range(nc):
        vals = u[c * pg.nfree:(c + 1) * pg.nfree].reshape(nfr, pg.Np)
        wt = TM.OFF[c]
        ring_w += wt * np.sum(area * vals * vals, axis=1)
        if COMP_ANTI[c]:
            f = np.fft.fft(vals * np.sqrt(area) * np.exp(-0.5j * pg.phi)[None, :], axis=1)
            pw = wt * np.sum(np.abs(f) ** 2, axis=0)
            for mm in range(pg.Np):
                nu = mm + 0.5 if mm < pg.Np // 2 else mm - pg.Np + 0.5
                w_half[min(int(abs(nu) - 0.5), pg.Np // 2 - 1)] += pw[mm]
        else:
            f = np.fft.fft(vals * np.sqrt(area), axis=1)
            pw = wt * np.sum(np.abs(f) ** 2, axis=0)
            for mm in range(pg.Np):
                w_int[min(mm, pg.Np - mm)] += pw[mm]
    tot = w_int.sum() + w_half.sum()
    tot = tot if tot > 0 else 1.0
    di, dh = int(np.argmax(w_int)), int(np.argmax(w_half))
    dominant = float(di) if w_int[di] >= w_half[dh] else dh + 0.5
    return dict(integer={str(mm): float(w_int[mm] / tot) for mm in range(len(w_int)) if w_int[mm] / tot > 1e-3},
                half={f"{mm + 0.5:g}": float(w_half[mm] / tot) for mm in range(len(w_half)) if w_half[mm] / tot > 1e-3},
                dominant=dominant, ring_of_largest_weight=int(np.argmax(ring_w)) + 1)


def label_off_span(rd, vec_classes, C9_met, K, started=True, cut=False):
    """the labels of amendment 3 section III on the read off the span."""
    if not started:
        return "NOT RUN"
    if cut:
        return "CUT"
    if "failed" in rd:
        return "READER FAILED"
    if not C9_met:
        return "PRODUCTS NOT CONTROLLED"
    floor = rd["floor"]
    n_c = rd["N_c"]
    below = [c for v, c in zip(rd["values"], vec_classes) if v < floor]
    if n_c >= 1:
        if any(c == "OTHER" for c in below):
            return "NEGATIVE DIRECTION"
        if n_c > 32 and not any(c == "OTHER" for c in below):
            return "no label"
        if below and all(c == "EXTERIOR ANGLE" for c in below) and len(below) >= min(n_c, 32):
            return "NEGATIVE ALONG SOFT DIRECTIONS ONLY"
        return "no label"
    span_neg = (rd.get("span_count_10", 0) >= 1) if K == 0 else (rd.get("span_count_below_floor", 0) >= 1)
    if span_neg:
        return "NEGATIVE ALONG AREA-PRESERVING DIRECTIONS ONLY" if K == 0 else "NEGATIVE ALONG THE TWIST ONLY"
    return "NO NEGATIVE DIRECTION, CONVERGED"


# ============================================================================= grids, keys and units of the polar instrument
GRIDS = {"G1": (400, 32), "G2": (600, 24), "G1r": (300, 32), "G2r": (450, 24)}


def grid_name(K0, stage, which):
    if K0 and stage == "a3":
        return "G1r" if which == "G1" else "G2r"
    return which


def polar_cfg(action, delta, K0, gname="G1"):
    Nr, Np = GRIDS[gname]
    if action == "ii":
        return cfg_of("ii", delta), Polar(Nr, Np, 1e-3, 24.0, gname)
    return cfg_of("i", delta, "0" if K0 else "f"), Polar(Nr, Np, 1e-5, 8.0, gname)


def polar_key(action, stage, delta, K0=False):
    return f"{'i' if action == 'i' else 'ii'}-{stage}-d{delta:g}"


def polar_set():
    out = []
    for delta in (0.03, 0.01):
        for st in ("a1", "a2", "a3"):
            out.append(("i", st, delta, False))
        for st in ("a1", "a2"):
            out.append(("ii", st, delta, False))
        for st in ("a1", "a2", "a3"):
            out.append(("i", st, delta, True))
    return out


def ps_src(action, stage, delta, K0):
    if action == "ii":
        return r1_id("R1ii", delta, 24, 1500, stage=stage)
    if K0:
        return r1_id("R1i0", delta, 8, 1500)
    return r1_id("R1i", delta, 8, 1500, norm="f")


def parse_polar(uid):
    p = uid.split("-")
    which = "G2" if p[-1] == "G2" else "G1"
    d = dict(kind=p[0], action=p[1], stage=p[2], delta=float(p[3][1:]), K0=p[0].endswith("0") or p[0] == "C19",
             which=which)
    d["grid"] = grid_name(d["K0"], d["stage"], which)
    return d


def polar_mem_gb(K0, stage, gname):
    """the declared size of a PH or PH0 unit: amendment 3 section II's complete count with the 25 percent allowance
    (8 bytes a number, m = N_phi n_c, F = N_rho - 2; 3 F m^2 at K != 0, 6 F m^2 + B at K = 0, plus 1e7)."""
    Nr, Np = GRIDS[gname]
    F_, m = Nr - 2, Np * TM.NCOMP[stage]
    if K0:
        total = 8 * 6 * F_ * m * m + 12 * (Np - 1) * F_ * 3 * m + 1e7
    else:
        total = 8 * 3 * F_ * m * m + 1e7
    return round(1.25 * total / 1e9, 3)


def polar_units(relax=False):
    """the polar units of amendments 2 and 3: PS, PR, PH at sqrt(10) and on action (ii), PS0, PR0, PH0 at K = 0, each on
    G1 and G2 (the key at K = 0, a3 on G1' and G2'), the C19 units on the PS0 ends on both grids; PHD retired.
    relax=True: the relaxation set only (no PH, PH0)."""
    U = []
    for action, st, delta, K0 in polar_set():
        z = "0" if K0 else ""
        key = polar_key(action, st, delta)
        trim = 0 if K0 else None
        nc = TM.NCOMP[st]
        for which in ("G1", "G2"):
            gname = grid_name(K0, st, which)
            Nr, Np = GRIDS[gname]
            nodes = Nr * Np
            sfx = "" if which == "G1" else "-G2"
            ps, pr, ph = f"PS{z}-{key}{sfx}", f"PR{z}-{key}{sfx}", f"PH{z}-{key}{sfx}"
            U.append(dict(id=ps, deps=[ps_src(action, st, delta, K0)], cls="pa_r1",
                          cap_evals=(20000 * 1.5 + 40 * 40) * Nr, trim_item=trim, mem_gb=0.3, grid=gname))
            U.append(dict(id=pr, deps=[ps], cls="pa_pr", cap_evals=(20000 + 1000) * 1.5 * nodes, trim_item=trim,
                          mem_gb=0.8, grid=gname))
            fac_unit = (1.0 if which == "G1" else (Nr - 2) / 398 * (Np / 32) ** 3) * (4.0 if K0 else 1.0)
            if K0 and st == "a3" and which == "G1":
                fac_unit = 4.0 * 298 / 398
            if not relax:
                U.append(dict(id=ph, deps=[pr], cls="pa_direct",
                              cap_evals=(3 * Np * nc * 2 + 41 * 6) * nodes, assembly_products=3 * Np * nc,
                              cap_factorizations=round(500 * fac_unit + (fac_unit if K0 else 0), 1),
                              factorization_units="one factorization at G1 of the same stage, ring blocks",
                              trim_item=trim, mem_gb=polar_mem_gb(K0, st, gname), grid=gname))
            if K0:
                U.append(dict(id=f"C19-{key}{sfx}", deps=[ps], cls="pa_pr", cap_evals=13.0 * nodes, trim_item=0,
                              mem_gb=0.4, grid=gname))
    return U


# ============================================================================= units
def r1_id(kind, delta, R, n, norm=None, stage=None):
    if kind == "R1i":
        return f"R1i-K{norm}-d{delta:g}-R{R:g}-n{n}"
    if kind == "R1i0":
        return f"R1i0-d{delta:g}-R{R:g}-n{n}"
    return f"R1ii-{stage}-d{delta:g}-R{R:g}-n{n}"


def units(polar_set="all"):
    U = []
    for delta in (0.03, 0.01):
        for norm in ("f", "h"):
            for R in R1I_WALLS:
                for n in (1500, 3000):
                    U.append(dict(id=r1_id("R1i", delta, R, n, norm), deps=[], cls="pa_r1", cap_evals=R1_PER_NODE * (n + 1),
                                  trim_item=None, mem_gb=0.2))
        for st in ("a1", "a2"):
            for R in R1II_WALLS:
                for n in (1500, 3000):
                    U.append(dict(id=r1_id("R1ii", delta, R, n, stage=st), deps=[], cls="pa_r1",
                                  cap_evals=R1_PER_NODE * (n + 1), trim_item=None, mem_gb=0.2))
        for R in R1I_WALLS:
            for n in (1500, 3000):
                U.append(dict(id=r1_id("R1i0", delta, R, n), deps=[], cls="pa_r1", cap_evals=R1_PER_NODE * (n + 1),
                              trim_item=0, mem_gb=0.2))
    U += polar_units(relax=(polar_set == "relax"))
    for u in U:
        u["part"] = "a"
        u["argv"] = ["--row", u["id"], "--out", f"../checkpoints/m5_68/rows/{u['id']}"]
    return U


def parse_r1(uid):
    p = uid.split("-")
    d = dict(kind=p[0])
    for x in p[1:]:
        if x.startswith("K"):
            d["norm"] = x[1:]
        elif x.startswith("d"):
            d["delta"] = float(x[1:])
        elif x.startswith("R"):
            d["R"] = float(x[1:])
        elif x.startswith("n"):
            d["n"] = int(x[1:])
        elif x in ("a1", "a2"):
            d["stage"] = x
    return d



# ============================================================================= rows
def run_r1(uid, out):
    p = parse_r1(uid)
    ctx = LT.RowCtx(uid, out)
    if time.time() >= ctx.deadline and not any(ctx.out.glob("*_state.json")):
        return ctx.end(dict(end="CUT", reason="not started before the wall cap"))
    ctx.start_guard()
    if p["kind"] == "R1i":
        cfg, stage, rmin, cap = cfg_of("i", p["delta"], p["norm"]), "a1", 1e-7, CAP_R1
    elif p["kind"] == "R1i0":
        cfg, stage, rmin, cap = cfg_of("i", p["delta"], "0"), "a1", 1e-7, CAP_R10
    else:
        cfg, stage, rmin, cap = cfg_of("ii", p["delta"]), p["stage"], 1e-5, CAP_R1
    g1 = grid_1d(p["R"], p["n"], rmin, stage)
    X0 = seed_1d(g1, cfg)
    rec = dict(id=uid, params=p, cfg={k: v for k, v in cfg.items()}, stage=stage, rmin=rmin, cap=cap,
               seed="the closed form of (4)" if cfg["action"] == "i" else "the BPS profile of R25-1")
    try:
        X, st = solve_1d(X0, g1, cfg, cap, ctx, "solve")
    except LT.Cut as e:
        return ctx.end(dict(rec, end="CUT", reason=f"{e.why}; state saved"))
    E, parts = energy_1d(X, g1, cfg, need_grad=False, parts=True)
    np.savez(ctx.out / "profile.npz", r=g1.r, X=X, b=np.sqrt(X[:, 1] ** 2 + X[:, 2] ** 2))
    rec.update(end=st["end"], T=E, parts=parts, iterations=st["done"], descent_message=st.get("descent_message"),
               E_descent_end=st.get("E_descent_end"), polish=st.get("polish"), u_min=st.get("u_min"),
               solver="amendment 2 section VI", **profile_reads(X, g1.r, p["delta"]))
    if cfg["action"] == "i":
        rec["bound"] = bound(p["delta"])
        rec["T_over_bound"] = E / rec["bound"]
    else:
        rec["T_bps"] = T_bps_ii(p["delta"], cfg["w"])
        rec["T_over_T_bps"] = E / rec["T_bps"]
    return ctx.end(rec)


def relax_polar_symmetric(X0, pg, cfg, stage, cap, ctx, tag="ps"):
    """PS (and PS0, and their G2 runs): the polar grid's own symmetric minimum, the one-dimensional functional on the
    polar radii (equal to the polar energy of the sector field, amendment 2 section II), inner and outer rings held,
    solved by amendment 2 section VI (its end word is the PS end word)."""
    g1 = Grid1D(pg.r, stage, axis=False)
    X, st = solve_1d(X0, g1, cfg, cap, ctx, tag)
    E = energy_1d(X, g1, cfg, need_grad=False)
    return X, dict(iterations=st["done"], end=st["end"], polish=st.get("polish"), E_after=E,
                   descent_message=st.get("descent_message"), word=st["end"])


def end_of_polar(kind, key, which, get=None):
    return (get or LT.end_of)(f"{kind}-{key}{'' if which == 'G1' else '-G2'}")


def run_ps(uid, out):
    p = parse_polar(uid)
    ctx = LT.RowCtx(uid, out)
    if time.time() >= ctx.deadline and not any(ctx.out.glob("*_state.json")):
        return ctx.end(dict(end="CUT", reason="not started before the wall cap"))
    src = ps_src(p["action"], p["stage"], p["delta"], p["K0"])
    e = LT.end_of(src)
    if e is None or e.get("end") not in ("CONVERGED", "CAPPED"):
        return LT.not_run(uid, out, f"its R1 row {src} ended {None if e is None else e.get('end')}")
    ctx.start_guard()
    cfg, pg = polar_cfg(p["action"], p["delta"], p["K0"], p["grid"])
    Z = np.load(ROWS_DIR / src / "profile.npz", allow_pickle=False)
    X0 = np.stack([np.interp(pg.r, Z["r"], Z["X"][:, k]) for k in range(NVAR)], axis=-1)
    X0[-1] = far_X(cfg, 1)[0]
    rec = dict(id=uid, params=p, source=src, grid=dict(name=p["grid"], Nr=pg.Nr, Nphi=pg.Np))
    try:
        X, cont = relax_polar_symmetric(X0, pg, cfg, p["stage"], CAP_PS, ctx)
    except LT.Cut as ex:
        return ctx.end(dict(rec, end="CUT", reason=f"{ex.why}; state saved"))
    F = sym_field(X, pg, cfg)
    E_pol, parts = energy_polar(F, pg, cfg, need_grad=False, parts=True)
    np.savez(ctx.out / "ps_end.npz", X=X, r=pg.r)
    np.save(ctx.out / "end_field.npy", F)
    m = measures(F, pg, cfg)
    rec.update(end=cont["word"], E=E_pol, E_1d=cont["E_after"], identity_rel=abs(E_pol - cont["E_after"]) / E_pol,
               parts=parts, solve=cont, R1_T=e.get("T"), measures=m, field_frame="co-rotating (amendment 2 (11))")
    if p["action"] == "i":
        rec["bound"] = bound(p["delta"])
        rec["E_over_bound"] = E_pol / rec["bound"]
    return ctx.end(rec)


KICK_SEED = 6801
KICK_NMAX = 11


def kick_field(pg, stage, seed=KICK_SEED, nmax=KICK_NMAX, nbump=12):
    """the one kick field of amendment 2 section V, defined off the grids: per free component a sum over angular
    numbers |n| <= 11 (half-integer |nu| <= 11.5 on the antiperiodic entries) and twelve radial bumps (Gaussians in
    ln rho, width one twelfth of the free span, centered evenly on it), normal coefficients from the generator in a
    fixed order; evaluated at the grid's free nodes as a raw vector."""
    rng = np.random.default_rng(seed)
    nc = TM.NCOMP[stage]
    l0, l1 = np.log(pg.r[0]), np.log(pg.r[-1])
    wdt = (l1 - l0) / nbump
    cen = l0 + (np.arange(nbump) + 0.5) * wdt
    lr = np.log(pg.r[1:-1])
    bumps = np.exp(-0.5 * ((lr[:, None] - cen[None, :]) / wdt) ** 2)  # (nfr, nbump)
    phi = pg.phi
    out = []
    for c in range(nc):
        coef_c = rng.normal(size=(nbump, nmax + 1, 2))  # drawn for every component in the same order on any grid
        if COMP_ANTI[c]:
            nus = np.arange(nmax + 1) + 0.5
        else:
            nus = np.arange(nmax + 1).astype(float)
        ang_c = np.cos(np.outer(nus, phi))  # (nmax + 1, Np)
        ang_s = np.sin(np.outer(nus, phi))
        if not COMP_ANTI[c]:
            ang_s[0] = 0.0
        val = np.einsum("rb,bn,nj->rj", bumps, coef_c[..., 0], ang_c) + np.einsum("rb,bn,nj->rj", bumps,
                                                                                  coef_c[..., 1], ang_s)
        out.append(val.ravel())
    return np.concatenate(out)


def kick_polar(F0, pg, cfg, stage, K, E0):
    """the kick: the one field, off (7) or (10), off the Nyquist directions and off the twist on this grid, sized to a
    2 percent excess here."""
    obj = PolarObj(pg, cfg, stage, F0)
    x0 = TM.pack(F0, pg, stage)
    fp = polar_flat(F0, pg, stage, K, mode="nyq+")
    v = kick_field(pg, stage)
    v = v - fp.project(v)
    a, exc, ne = LT.size_kick(obj.energy, x0, v, E0)
    return x0 + a * v, dict(amplitude=a, excess_rel=exc / E0, evals=ne, overlap_held=fp.max_cos(v))


def run_pr(uid, out):
    p = parse_polar(uid)
    ctx = LT.RowCtx(uid, out)
    if time.time() >= ctx.deadline and not any(ctx.out.glob("*_state.json")):
        return ctx.end(dict(end="CUT", reason="not started before the wall cap"))
    key = polar_key(p["action"], p["stage"], p["delta"])
    ps_id = f"PS{'0' if p['K0'] else ''}-{key}{'' if p['which'] == 'G1' else '-G2'}"
    e = LT.end_of(ps_id)
    if e is None or e.get("end") in (None, "CUT", "NOT RUN", "ABNORMAL"):
        return LT.not_run(uid, out, f"its PS row {ps_id} ended {None if e is None else e.get('end')}")
    ctx.start_guard()
    cfg, pg = polar_cfg(p["action"], p["delta"], p["K0"], p["grid"])
    K = cfg["K"] if p["action"] == "i" else TM.SQRT10
    F0 = np.load(ROWS_DIR / ps_id / "end_field.npy", allow_pickle=False)
    E_ps = e["E"]
    stage = p["stage"]
    obj = PolarObj(pg, cfg, stage, F0, scale=abs(E_ps))
    Gd = metric_polar(pg, stage)
    fwd, adj, rs = held_projector(F0, pg, stage, Gd)
    tr = (fwd, adj, Gd.size)
    rec = dict(id=uid, params=p, source=ps_id, E_PS=E_ps, PS_end=e.get("end"), held=dict(dim=rs.dim()))
    try:
        if not ctx.done("kick"):
            xk, kinfo = kick_polar(F0, pg, cfg, stage, K, E_ps)
            ctx.evals += kinfo["evals"] * pg.nodes
            kinfo["after_kick"] = measures(obj.F(xk), pg, cfg, e["measures"]["A_q"])
            kinfo["finished"] = True
            ctx.save_x("kick", xk, kinfo)
        xk, kinfo = ctx.load_x("kick")
        rec["kick"] = kinfo
        x1, st = LT.lbfgs_run(obj, xk, CAP_PR, ctx, "arm", pg.nodes, transform=tr)
        E1 = obj.energy(x1)
        x2, st2 = LT.lbfgs_run(obj, x1, LT.CONT_ITERS, ctx, "cont", pg.nodes, transform=tr)
        E2 = obj.energy(x2)
    except LT.Cut as ex:
        return ctx.end(dict(rec, end="CUT", reason=f"{ex.why}; state saved"))
    rel = abs(E2 - E1) / abs(E1)
    F2 = obj.F(x2)
    np.save(ctx.out / "end_field.npy", F2)
    rec.update(end="CONVERGED" if rel <= LT.CONT_TOL else "FALLING", E=E2, arm=dict(iterations=st["done"],
               verdict=st["verdict"]), continuation=dict(E_before=E1, E_after=E2, rel_change=rel),
               measures=measures(F2, pg, cfg, e["measures"]["A_q"]))
    return ctx.end(rec)


def polar_class_info(F, pg, cfg, stage, Gd):
    b = pair_b(F).mean(axis=1)
    k = int(np.argmax(b >= 0.9 * cfg["delta"] / 2))
    r9 = float(pg.r[k]) if b[k] >= 0.9 * cfg["delta"] / 2 else float("inf")
    tv = TM.tangent_vec(comm(TM.J_PAIR, F), pg, stage)
    nc = TM.NCOMP[stage]
    tn = np.sum(Gd.reshape(nc, -1) * tv.reshape(nc, -1) ** 2, axis=0)
    return dict(rho09=r9, tang_vec=tv, tang_norm2=tn, tp=None)


def class_off_span(u, info, Gd, stage, rho_mask, K):
    """off the span: EXTERIOR ANGLE (at least half the weight beyond rho_0.9 in the angle components) or OTHER; at
    K = 0 every vector off (10) is OTHER (amendment 3 section III)."""
    if K == 0:
        return "OTHER"
    nc = TM.NCOMP[stage]
    U_ = u.reshape(nc, -1)
    T = info["tang_vec"].reshape(nc, -1)
    w = Gd.reshape(nc, -1)
    proj = np.sum(w * U_ * T, axis=0)
    tn = info["tang_norm2"]
    ang_w = np.where(tn > 0, proj * proj / np.where(tn > 0, tn, 1.0), 0.0)
    tot = float(np.sum(Gd * u * u))
    return "EXTERIOR ANGLE" if float(np.sum(ang_w[rho_mask])) >= 0.5 * tot else "OTHER"


def polar_smooth_fn(pg, stage):
    from scipy.ndimage import gaussian_filter
    nc = TM.NCOMP[stage]
    nfr = pg.Nr - 2

    def f(w):
        out = np.empty_like(w)
        for c in range(nc):
            X = w[c * pg.nfree:(c + 1) * pg.nfree].reshape(nfr, pg.Np)
            out[c * pg.nfree:(c + 1) * pg.nfree] = gaussian_filter(X, 3.0, mode=("nearest", "wrap")).ravel()
        return out
    return f


def hess_polar(uid, out, direct=True, F_override=None, pg_override=None, cfg_override=None, stage_override=None,
               ctx=None, reuse_blocks=None):
    """PH and PH0 (on G1 and G2): the direct reader of amendments 2 and 3 on the end of PR (or PR0): the products of
    (13), the read off the null span, C9 per ring, phi and nu of (13), the labels of amendment 3 section III."""
    if F_override is None:
        p = parse_polar(uid)
        ctx = ctx or LT.RowCtx(uid, out)
        key = polar_key(p["action"], p["stage"], p["delta"])
        src = f"PR{'0' if p['K0'] else ''}-{key}{'' if p['which'] == 'G1' else '-G2'}"
        if time.time() >= ctx.deadline and not (ctx.out / "start.json").exists():
            return ctx.end(dict(end="CUT", label="CUT", reason="not started before the wall cap"))
        e = LT.end_of(src)
        if e is None or e.get("end") not in ("CONVERGED", "FALLING"):
            return LT.not_run(uid, out, f"{src} ended {None if e is None else e.get('end')}")
        LT.write_json(ctx.out / "start.json", dict(source=src))
        cfg, pg = polar_cfg(p["action"], p["delta"], p["K0"], p["grid"])
        F = np.load(ROWS_DIR / src / "end_field.npy", allow_pickle=False)
        stage = p["stage"]
    else:
        F, pg, cfg, stage, src = F_override, pg_override, cfg_override, stage_override, "synthetic"
    ctx.start_guard()
    K = cfg["K"] if cfg["action"] == "i" else TM.SQRT10
    obj = PolarObj(pg, cfg, stage, F)
    x = TM.pack(F, pg, stage)
    Gd = metric_polar(pg, stage)

    def gfn(xx):
        return obj.energy_grad(xx)[1]
    rec = dict(id=uid, source=src, stage=stage, nvar=x.size, grid=dict(Nr=pg.Nr, Nphi=pg.Np),
               reader="direct, amendments 2 and 3")
    try:
        g = gfn(x)
        rec["grad_G_inv_norm"] = float(np.sqrt(np.sum(g * g / Gd)))
        sm = LT.smoothed_vectors(polar_smooth_fn(pg, stage), x.size)
        pn, prod = phi_nu_13(gfn, x, F, pg, stage, Gd, sm)
        ctx.evals += 6 * pg.nodes * pn["products"]
        tau = 20.0 * pn["nu"]
        rec.update(phi=pn["phi"], nu=pn["nu"], tau=tau)
        rd = read_off_span(F, pg, cfg, stage, x, gfn, Gd, pn["phi"], ctx=ctx)
        ctx.evals += 2 * pg.nodes * rd.get("assembly_products", 0)
        c9 = c9_per_ring(gfn, x, F, pg, stage, Gd, rd["_d_k"], rd["_sigma_k"], sm) if "_d_k" in rd else dict(met=False)
        ctx.evals += 6 * pg.nodes * 6
        rec["C9"] = c9
        vecs = rd.pop("_vectors", [])
        for k_ in ("_sigma_k", "_d_k", "_hk"):
            rd.pop(k_, None)
        info = polar_class_info(F, pg, cfg, stage, Gd)
        rho_mask = (pg.rho[pg.free] > info["rho09"])
        classes, vrec = [], []
        for i_, u in enumerate(vecs):
            un = u / np.sqrt(np.sum(Gd * u * u))
            hv = prod(un)
            q = float(un @ hv)
            cls = class_off_span(un, info, Gd, stage, rho_mask, K)
            classes.append(cls)
            vrec.append(dict(value=rd["values"][i_], quotient_13=q,
                             residual=float(np.sqrt(np.sum((hv - q * Gd * un) ** 2 / Gd))), cls=cls,
                             angular=angular_content(un, pg, stage), g_dot_v=float(g @ un),
                             weight_beyond_rho09=float(np.sum((Gd * un * un)[np.tile(rho_mask, TM.NCOMP[stage])]))))
            ctx.evals += 6 * pg.nodes
        label = label_off_span(rd, classes, c9["met"], K)
        rec.update(end="READ", label=label, read=rd, vectors=vrec, rho09=info["rho09"],
                   dominant_below_floor=[v["angular"]["dominant"] for v in vrec if v["value"] < rd.get("floor", 0)],
                   not_blind="(not blind: amendment 2 section X)" if (K != 0 or stage in ("a2", "a3")) else None)
    except LT.Cut as ex:
        return ctx.end(dict(rec, end="CUT", label="CUT", reason=f"{ex.why}; state saved"))
    return ctx.end(rec)


# ============================================================================= C19 (amended: energies on the co-rotating field)
def g_ann(rho, r1=0.003, r2=0.6):
    t = np.clip((rho - r1) / (r2 - r1), 0, 1)
    return np.where((rho > r1) & (rho < r2), np.sin(np.pi * t) ** 2, 0.0)


def dg_ann(rho, r1=0.003, r2=0.6):
    t = np.clip((rho - r1) / (r2 - r1), 0, 1)
    return np.where((rho > r1) & (rho < r2), np.pi / (r2 - r1) * np.sin(2 * np.pi * t), 0.0)


def c19_velocity(kind):
    def v(x, y):
        rho = np.hypot(x, y)
        rs = np.where(rho > 0, rho, 1e-300)
        G, Gp = g_ann(rho), dg_ann(rho)
        gx, gy = Gp * x / rs, Gp * y / rs
        if kind == "shift":
            px, py = y * gx, G + y * gy
        elif kind == "strain":
            px, py = y * G + x * y * gx, x * G + x * y * gy
        elif kind == "m3":
            f = (x ** 3 - 3 * x * y * y) / 0.36
            fx, fy = (3 * x * x - 3 * y * y) / 0.36, -6 * x * y / 0.36
            px, py = fx * G + f * gx, fy * G + f * gy
        else:  # twist
            px, py = 0.1 * gx, 0.1 * gy
        return py, -px
    return v


def field_at(xy, Xrad, rgrid, cfg):
    """the sector field (lab frame) at arbitrary points from Mt per radius (linear in rho)."""
    x, y = xy
    rho = np.hypot(x, y)
    ph = np.arctan2(y, x)
    Xi = np.stack([np.interp(rho, rgrid, Xrad[:, k]) for k in range(NVAR)], axis=-1)
    Mt = build_M(Xi, cfg)
    a = ph / 2.0
    Uu = np.zeros(rho.shape + (4, 4))
    Uu[..., 0, 0] = Uu[..., 3, 3] = 1.0
    Uu[..., 1, 1] = Uu[..., 2, 2] = np.cos(a)
    Uu[..., 1, 2], Uu[..., 2, 1] = -np.sin(a), np.sin(a)
    return Uu @ Mt @ np.swapaxes(Uu, -1, -2)


def c19_maps(Xrad, pg, cfg, include_stretch=False):
    """the four maps at three amplitudes on the co-rotating field (the mapped lab field rotated by U(phi/2)^T at each
    node): the energy change and D_A of each, beta_- and beta_A."""
    F0 = from_lab(field_at((pg.X, pg.Y), Xrad, pg.r, cfg), pg)
    E0 = energy_polar(F0, pg, cfg, need_grad=False)
    A0, _ = area_measure(F0, pg, cfg["delta"])
    rows = []
    for kind in ("shift", "strain", "m3", "twist"):
        for a in (0.01, 0.03, 0.1):
            xb, yb = LT.flow_back(pg.X, pg.Y, c19_velocity(kind), a)
            F = from_lab(field_at((xb, yb), Xrad, pg.r, cfg), pg)
            F[0], F[-1] = F0[0], F0[-1]
            E = energy_polar(F, pg, cfg, need_grad=False)
            A, nc = area_measure(F, pg, cfg["delta"])
            rows.append(dict(map=kind, a=a, dE_rel=(E - E0) / E0, D_A=float(np.max(np.abs(A / A0 - 1))),
                             crossings=nc))
    beta_minus = max([0.0] + [-r["dE_rel"] for r in rows])
    beta_A = max(r["D_A"] for r in rows)
    out = dict(E0=E0, rows=rows, beta_minus=beta_minus, beta_A=beta_A,
               eps_E=max(1e-5, 10 * beta_minus), f_A=max(1e-3, 10 * beta_A),
               twist_D_A=max(r["D_A"] for r in rows if r["map"] == "twist"),
               maps_D_A=max(r["D_A"] for r in rows if r["map"] != "twist"))
    if include_stretch:
        st = []
        for a in (0.01, 0.03, 0.1):
            G = g_ann(np.hypot(pg.X, pg.Y))
            F = from_lab(field_at((pg.X / (1 + a * G), pg.Y), Xrad, pg.r, cfg), pg)
            F[0], F[-1] = F0[0], F0[-1]
            A, _ = area_measure(F, pg, cfg["delta"])
            st.append(float(np.max(np.abs(A / A0 - 1))))
        out["stretch_D_A"] = st
    return out


def run_c19_unit(uid, out):
    p = parse_polar(uid)
    key = polar_key(p["action"], p["stage"], p["delta"])
    ps = f"PS0-{key}{'' if p['which'] == 'G1' else '-G2'}"
    e = LT.end_of(ps)
    ctx = LT.RowCtx(uid, out)
    if e is None or e.get("end") in (None, "CUT", "NOT RUN", "ABNORMAL"):
        return LT.not_run(uid, out, f"{ps} ended {None if e is None else e.get('end')}")
    cfg, pg = polar_cfg("i", p["delta"], True, p["grid"])
    Z = np.load(ROWS_DIR / ps / "ps_end.npz", allow_pickle=False)
    m = c19_maps(Z["X"], pg, cfg)
    ctx.evals += 13 * pg.nodes
    m["known_answer_met"] = bool(m["twist_D_A"] < 1e-12 and m["maps_D_A"] < 1e-3)
    return ctx.end(dict(id=uid, end="READ", source=ps, **m))


# ============================================================================= the two-grid rule (amendment 2 section V, amendment 3 section III)
BREAKING = ("BREAKS SYMMETRY", "LOWER, REARRANGED")
STEADY = ("STAYS SYMMETRIC", "HELD ABOVE THE SYMMETRIC MINIMUM", "SOFT ASYMMETRY LEFT")
HESS_NC = ("READER FAILED", "PRODUCTS NOT CONTROLLED", "NOT CONVERGED AT CAP", "no label")


def _base_word(w):
    return (w or "").replace(" (level not star-shaped)", "")


def pr_pair(w1, w2, ps1, ps2, pr1, pr2):
    """the PR (or PR0) pair: w1, w2 the words on G1, G2 (dicts with 'word' and, for a break, 'E', 'E_PS')."""
    for ps in (ps1, ps2):
        if ps is not None and ps.get("end") in ("STATIONARY, NOT A MINIMUM", "CAPPED", "NOT CONVERGED"):
            return dict(word="NOT COMPARED", PR_word="NOT CONVERGED",
                        reason=f"a PS end {ps.get('end')} (amendment 2 section V)")
    for pr in (pr1, pr2):
        if pr is None or pr.get("end") in ("CUT", "NOT RUN", "FALLING", "ABNORMAL"):
            return dict(word="NOT COMPARED", reason=f"a PR end {None if pr is None else pr.get('end')}")
    a, b = _base_word(w1.get("word")), _base_word(w2.get("word"))
    for x in (a, b):
        if x in ("NOT CONVERGED", "no label", "CUT", "NOT RUN") or x.startswith("WITHHELD"):
            return dict(word="NOT COMPARED", reason=f"a PR word {x}", G1=w1, G2=w2)
    if a == b and a in STEADY:
        return dict(word=a, G1=w1, G2=w2)
    if a == b and a in BREAKING:
        d1 = (w1["E_PS"] - w1["E"]) / w1["E_PS"]
        d2 = (w2["E_PS"] - w2["E"]) / w2["E_PS"]
        if abs(d1 - d2) <= 0.05 * max(abs(d1), abs(d2)):
            return dict(word=a + " (the drop agrees on two grids)", drops=[d1, d2], G1=w1, G2=w2)
        return dict(word="NOT RESOLVED IN THE GRID", drops=[d1, d2], G1=w1, G2=w2)
    return dict(word="NOT RESOLVED IN THE GRID", G1=w1, G2=w2)


def _deciding(ph):
    rd = ph.get("read", {})
    fl = rd.get("floor", 0.0)
    return [v for v in ph.get("vectors", []) if v["value"] < fl]


def ph_pair(h1, h2, K, pr1=None, pr2=None, pr_given=False):
    """the PH (or PH0) pair on the read of amendment 3; row 1 of amendment 2 section V: a PR (or PR0) end CUT, NOT
    RUN, NOT CONVERGED or FALLING on either grid makes the pair NOT COMPARED."""
    if pr_given:
        for pr in (pr1, pr2):
            if pr is None or pr.get("end") != "CONVERGED":
                return dict(word="NOT COMPARED", reason=f"a PR end {None if pr is None else pr.get('end')}")
    for h in (h1, h2):
        if h is None or h.get("end") in ("CUT", "NOT RUN", "ABNORMAL") or h.get("label") in HESS_NC:
            return dict(word="NOT COMPARED", reason=f"a Hessian read {None if h is None else h.get('label')}")
    l1, l2 = h1["label"], h2["label"]
    if l1 != l2:
        return dict(word="NOT RESOLVED IN THE GRID", labels=[l1, l2])
    if l1 == "NO NEGATIVE DIRECTION, CONVERGED":
        return dict(word=l1)
    if l1.startswith("NEGATIVE ALONG THE TWIST") or l1.startswith("NEGATIVE ALONG AREA"):
        return dict(word=l1 + " (agrees on two grids)", span_values=[h1["read"].get("span_values"),
                                                                     h2["read"].get("span_values")])
    d1, d2 = _deciding(h1), _deciding(h2)
    dom1 = [v["angular"]["dominant"] for v in d1]
    dom2 = [v["angular"]["dominant"] for v in d2]
    if not d1 or not d2:
        return dict(word="NOT RESOLVED IN THE GRID", reason="no deciding vector read")
    if K != 0:
        v1, v2 = d1[0]["value"], d2[0]["value"]
        same = (abs(v1 - v2) <= 0.01 * max(abs(v1), abs(v2)) and dom1[0] == dom2[0] and dom1[0] <= 11.5)
        out = dict(lowest=[v1, v2], dominant=[dom1[0], dom2[0]], N_c=[h1["read"]["N_c"], h2["read"]["N_c"]])
    else:
        n1, n2 = h1["read"]["N_c"], h2["read"]["N_c"]
        same = (n1 == n2 and max(dom1) == max(dom2) if dom1 and dom2 else False)
        domn = sorted(set(dom1))
        same = same and sorted(set(dom2)) == domn and max(domn) <= 11
        out = dict(N_c=[n1, n2], dominant=[dom1, dom2], values_note="penalized value, biased low; not compared")
    return dict(out, word=(l1 + " (agrees on two grids)") if same else "NOT RESOLVED IN THE GRID")


def run_row(uid, out):
    kind = uid.split("-")[0]
    if kind in ("R1i", "R1ii", "R1i0"):
        return run_r1(uid, out)
    if kind in ("PS", "PS0"):
        return run_ps(uid, out)
    if kind in ("PR", "PR0"):
        return run_pr(uid, out)
    if kind == "PH":
        return hess_polar(uid, out, direct=False)
    if kind in ("PH0", "PHD"):
        return hess_polar(uid, out, direct=True)
    if kind == "C19":
        return run_c19_unit(uid, out)
    sys.exit(f"unknown unit {uid}")


# ============================================================================= timing
def closed_X(pg_or_r, delta, cfg):
    r = pg_or_r.r if hasattr(pg_or_r, "r") else pg_or_r
    X = far_X(cfg, len(r))
    X[:, 1] = TM.closed_form_b(r, delta)
    return X


def timing(cls, outfile):
    """the items of the timing unit: 200 iterations of one R1 row (pa_r1: R1-ii at a2, the costlier action per node),
    of one PR row (pa_pr: action (ii) at a2, delta 0.01, the costlier action per node), 10 products of a PH row
    (pa_ph, the same row), the assembly and one factorization of the direct reader at a3, delta 0.01, on the closed
    form (pa_direct). Wall time and counts only; the state is discarded."""
    from scipy.optimize import minimize
    import warnings
    t0 = time.time()
    if cls == "pa_r1":
        cfg = cfg_of("ii", 0.01)
        g1 = grid_1d(471.0, 1500, 1e-5, "a2")
        ob = Obj1D(g1, cfg, seed_1d(g1, cfg))
        t0 = time.time()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = minimize(ob, ob.pack(ob.X_base), jac=True, method="L-BFGS-B",
                           options=dict(maxcor=50, maxiter=200, maxfun=10000, ftol=0.0, gtol=0.0))
        its = int(res.nit)
        d = dict(cls=cls, nodes=1500, iterations=its, evals=1.5 * its * 1500, function_evaluations=int(res.nfev),
                 wall_s=time.time() - t0, item="R1-ii, stage a2, delta 0.01, R 471, 1500 nodes")
    elif cls in ("pa_pr", "pa_ph", "pa_direct"):
        if cls == "pa_direct":
            cfg = cfg_of("i", 0.01, "0")
            pg = Polar(NR_POLAR, NPHI, 1e-5, 8.0)
            F = sym_field(closed_X(pg, 0.01, cfg), pg, cfg)
            stage = "a3"
        else:
            cfg = cfg_of("ii", 0.01)
            pg = Polar(NR_POLAR, NPHI, 1e-3, 24.0)
            F = sym_field(seed_1d(Grid1D(pg.r, "a2", axis=False), cfg), pg, cfg)
            stage = "a2"
        obj = PolarObj(pg, cfg, stage, F)
        x0 = TM.pack(F, pg, stage)
        rng = np.random.default_rng(1)
        x0 = x0 + 1e-6 * rng.normal(size=x0.size)
        E0 = obj.energy(x0)
        obj.scale = abs(E0)
        t0 = time.time()
        if cls == "pa_pr":
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = minimize(obj, x0, jac=True, method="L-BFGS-B",
                               options=dict(maxcor=20, maxiter=200, maxfun=10000, ftol=0.0, gtol=0.0))
            its = int(res.nit)
            d = dict(cls=cls, nodes=pg.nodes, iterations=its, evals=1.5 * its * pg.nodes,
                     function_evaluations=int(res.nfev), wall_s=time.time() - t0)
        elif cls == "pa_ph":
            Fx = obj.F(x0)
            prod = color_products(lambda xx: obj.energy_grad(xx)[1], x0, pg, stage, ring_steps(Fx, pg))
            for _ in range(10):
                prod(rng.normal(size=x0.size))
            d = dict(cls=cls, nodes=pg.nodes, iterations=10, products=10, evals=6.0 * 10 * pg.nodes,
                     wall_s=time.time() - t0, note="products of (13): three gradient pairs each")
        else:
            Gd = metric_polar(pg, stage)
            ta = time.time()
            Fx = obj.F(x0)
            Bk, nasm, _ = assemble_polar(lambda xx: obj.energy_grad(xx)[1], x0, pg, stage, Gd, ring_steps(Fx, pg))
            t_asm = time.time() - ta
            tf = time.time()
            schur_count(Bk, -1e-6)
            t_fac = time.time() - tf
            d = dict(cls=cls, nodes=pg.nodes, iterations=1, products=nasm, evals=2.0 * nasm * pg.nodes,
                     wall_s=time.time() - t0, assembly_wall_s=t_asm, assembly_evals=2.0 * nasm * pg.nodes,
                     factorization_wall_s=t_fac)
    else:
        sys.exit(f"unknown timing class {cls}")
    LT.write_json(outfile, d)
    print(json.dumps(d))
    return d


# ============================================================================= controls
def _w(out, d):
    LT.write_json(Path(out) / "result.json", d)
    return d


def control_C6(out, try_n=1, K0=False):
    """the gradients of the three terms against central differences on random fields with distinct eigenvalues,
    1e-7 relative: the lattice (m5_68_terms), the one-dimensional functional (both actions) and the polar grid.
    Failing: the eigenvector of the wrong eigenvalue in v_a v_a^T (sqrt(10)); at K = 0 the coupling left at sqrt(10)
    in the gradient while the energy uses 0."""
    rng = np.random.default_rng(6806)
    norm = "0" if K0 else "f"
    res = {}
    g = TM.Grid(0.4, Rd=1.0, half=1.1)
    cfg = TM.cfg_i(0.03, norm)
    M = TM._rand_sym_field(rng, (g.n, g.n))[0]
    V = TM.sym(rng.normal(size=M.shape))
    V[~g.free] = 0.0
    e = 1e-6

    def fd(fun, M, V):
        E0, G = fun(M)
        gv = float(np.sum(G * V))
        f = (fun(M + e * V)[0] - fun(M - e * V)[0]) / (2 * e)
        return abs(f - gv) / abs(f)
    res["lattice"] = fd(lambda X: TM.energy_i(X, g, cfg), M, V)
    if not K0:
        def wrong(X):
            w, Vv = np.linalg.eigh(X)
            return w, Vv[..., [1, 0, 2, 3]]
        res_bad = fd(lambda X: TM.energy_i(X, g, cfg, eig_fn=wrong), M, V)
    else:
        res_bad = fd(lambda X: TM.energy_i(X, g, cfg, k_grad=TM.SQRT10), M, V)
    for act in ("i", "ii"):
        c1 = cfg_of(act, 0.03, norm)
        g1 = grid_1d(2.0, 40, 1e-3, "a3" if act == "i" else "a2")
        X = seed_1d(g1, c1) + 0.002 * rng.normal(size=(g1.N, NVAR)) * g1.free
        Vx = rng.normal(size=X.shape) * g1.free
        E0, G = energy_1d(X, g1, c1)
        f = (energy_1d(X + e * 1e-2 * Vx, g1, c1, False) - energy_1d(X - e * 1e-2 * Vx, g1, c1, False)) / (2e-2 * e)
        res[f"radial_{act}"] = abs(f - float(np.sum(G * Vx))) / abs(f)
        pg = Polar(12, 8, 1e-3, 2.0)
        F = sym_field(seed_1d(Grid1D(pg.r, "a1", axis=False), c1), pg, c1)
        F = F + 0.002 * TM.sym(rng.normal(size=F.shape)) * pg.free[..., None, None]
        if act == "ii":
            F[..., 0, 1:] = F[..., 1:, 0] = 0.0
            F[..., 0, 0] = 8.0 + 0.002 * rng.normal(size=F.shape[:2])
        Vf = TM.sym(rng.normal(size=F.shape)) * pg.free[..., None, None]
        if act == "ii":
            Vf[..., 0, 1:] = Vf[..., 1:, 0] = 0.0
        E0, G = energy_polar(F, pg, c1)
        f = (energy_polar(F + e * 1e-2 * Vf, pg, c1, False) - energy_polar(F - e * 1e-2 * Vf, pg, c1, False)) / (2e-2 * e)
        res[f"polar_{act}"] = abs(f - float(np.sum(G * Vf))) / abs(f)
        if act == "i":
            # the failing input on the polar part (amendment 3: "the plan's"), on the co-rotating form
            if K0:
                Gb = energy_polar(F, pg, dict(c1, K=TM.SQRT10))[1]
            else:
                Gb = energy_polar(F, pg, c1, eig_fn=lambda X: (np.linalg.eigh(X)[0],
                                                               np.linalg.eigh(X)[1][..., [1, 0, 2, 3]]))[1]
            res_bad_polar = abs(f - float(np.sum(Gb * Vf))) / abs(f)
    ok = all(v <= 1e-7 for v in res.values())
    parts_met = dict(lattice=bool(res["lattice"] <= 1e-7),
                     radial=bool(res["radial_i"] <= 1e-7 and res["radial_ii"] <= 1e-7),
                     polar=bool(res["polar_i"] <= 1e-7 and res["polar_ii"] <= 1e-7))
    d = dict(id="C6-0" if K0 else "C6", met=bool(ok), parts_met=parts_met, **{"try": try_n}, rel_errors=res,
             bar=1e-7, form=AMENDED_FORM, plan_time=dict(census_T2=2.6e-9),
             fail_input="the coupling left at sqrt(10) in the gradient" if K0 else
             "the eigenvector of the wrong eigenvalue", fail_rel_err=res_bad, fail_rel_err_polar=res_bad_polar,
             fail_input_fails=bool(res_bad > 1e-7 and res_bad_polar > 1e-7))
    return _w(out, d)


def control_C8(out, try_n=1):
    """IR at K = 0, both delta, R = 32, two inner radii (1e-7, 1e-6), from a Gaussian start: T = (4) within 1e-4,
    rho_1/2 = the closed form within 1e-3, quartic = pin within 1e-3. Failing: the axis value left free."""
    res = {}
    ok = True
    for delta in (0.03, 0.01):
        for rmin in (1e-7, 1e-6):
            cfg = cfg_of("i", delta, "0")
            g1 = grid_1d(32.0, 1500, rmin, "a1")
            X0 = far_X(cfg, g1.N)
            b0 = delta / 2
            rc = max(np.sqrt(0.77 * b0), 1e-3)
            X0[:, 1] = b0 * (1 - np.exp(-(g1.r / rc) ** 2))
            ctx = LT.RowCtx("c8", Path(out) / f"d{delta:g}_r{rmin:g}", deadline=float("inf"))
            X, st = solve_1d(X0, g1, cfg, CAP_R1, ctx, "s")
            E, parts = energy_1d(X, g1, cfg, False, parts=True)
            rh = profile_reads(X, g1.r, delta)["rho_0.5"]
            r = dict(T_over_bound=E / bound(delta), rho_half=rh, rho_half_closed=TM.rho_half_closed(delta),
                     quartic=parts["E4"], pin=parts["EP"], iterations=st["done"], end=st.get("end"))
            good = (abs(r["T_over_bound"] - 1) <= 1e-4 and abs(rh / r["rho_half_closed"] - 1) <= 1e-3
                    and abs(parts["E4"] / parts["EP"] - 1) <= 1e-3)
            r["met"] = good
            ok = ok and good
            res[f"d{delta:g}_rmin{rmin:g}"] = r
    # failing: the axis value left free
    delta = 0.03
    cfg = cfg_of("i", delta, "0")
    g1 = grid_1d(32.0, 1500, 1e-7, "a1")
    g1.free[0, 1] = True
    X0 = far_X(cfg, g1.N)
    b0 = delta / 2
    X0[:, 1] = b0 * (1 - np.exp(-(g1.r / max(np.sqrt(0.77 * b0), 1e-3)) ** 2))
    ctx = LT.RowCtx("c8f", Path(out) / "fail", deadline=float("inf"))
    X, st = solve_1d(X0, g1, cfg, CAP_R1, ctx, "s")
    Ef = energy_1d(X, g1, cfg, False)
    d = dict(id="C8", met=bool(ok), **{"try": try_n}, reads=res, plan_time=dict(T_over_bound=1.00001),
             fail_input="the axis value left free", fail_T_over_bound=Ef / bound(delta), fail_end=st.get("end"),
             fail_input_fails=bool(abs(Ef / bound(delta) - 1) > 1e-4),
             note=None if abs(Ef / bound(delta) - 1) > 1e-4 else "(the named failing input did not fail)")
    return _w(out, d)


def control_C12(out, try_n=1):
    """IR on action (ii) against the record, wall 48: stage a2 = T_slaved3 (R26-2) within 1e-4; stage a1 with the
    pair mean frozen = T_1d_min (R25-1) within 1e-4; failing: the pair mean left out of a2."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("m5_32_r26_2_ladder", HERE / "m5_32_r26_2_ladder.py")
    R26 = importlib.util.module_from_spec(spec)
    sys.modules["m5_32_r26_2_ladder"] = R26
    spec.loader.exec_module(R26)
    R25 = sys.modules["m5_32_r25_1_strand"]
    res = {}
    ok = True
    fails = {}
    ends = {}
    for delta in (0.03, 0.01):
        cfg = cfg_of("ii", delta)
        w = cfg["w"]
        Ts3 = R26.T_slaved3(delta, w)[0]
        T1d = R25.T_1d_min(delta, w)
        vals = {}
        for stg in ("a2", "a1m", "a2m"):
            g1 = grid_1d(48.0, 1500, 1e-5, "a2" if stg == "a2m" else stg)
            if stg == "a2m":
                g1.free[:, 0] = False
            ctx = LT.RowCtx("c12", Path(out) / f"d{delta:g}_{stg}", deadline=float("inf"))
            X, st = solve_1d(seed_1d(g1, cfg), g1, cfg, CAP_R1, ctx, "s")
            vals[stg] = energy_1d(X, g1, cfg, False)
            ends[f"d{delta:g}_{stg}"] = st.get("end")
        r = dict(T_a2=vals["a2"], T_slaved3=Ts3, rel_a2=abs(vals["a2"] / Ts3 - 1), T_a1_mean_frozen=vals["a1m"],
                 T_1d_min=T1d, rel_a1m=abs(vals["a1m"] / T1d - 1))
        good = r["rel_a2"] <= 1e-4 and r["rel_a1m"] <= 1e-4
        r["met"] = good
        ok = ok and good
        res[f"d{delta:g}"] = r
        fails[f"d{delta:g}"] = vals["a2m"] / Ts3 - 1
    d = dict(id="C12", met=bool(ok), **{"try": try_n}, reads=res, end_words=ends,
             fail_input="the pair mean left out of stage a2",
             fail_rel=fails, fail_input_fails=bool(all(v > 1e-4 for v in fails.values())))
    return _w(out, d)


def control_C13(out, try_n=1, K0=False):
    """the decoupling of section 2 on action (i): IR (a) with the stage-a3 mask returns the stage-a1 value within 1e-8
    relative at delta 0.03, R = 8 (at sqrt(10); amendment 1 reruns it at K = 0); failing: the pin on unsorted
    eigenvalues."""
    norm = "0" if K0 else "f"
    cfg = cfg_of("i", 0.03, norm)
    vals = {}
    endw = {}
    for unsorted in (False, True):
        for stg in ("a1", "a3"):
            g1 = grid_1d(8.0, 1500, 1e-7, stg)
            X0 = seed_1d(g1, cfg)
            ctx = LT.RowCtx("c13", Path(out) / f"{stg}_{'unsorted' if unsorted else 'sorted'}", deadline=float("inf"))
            X, st = solve_1d(X0, g1, cfg, CAP_R1 if not K0 else CAP_R10, ctx, "s", unsorted_pin=unsorted)
            vals[(stg, unsorted)] = energy_1d(X, g1, cfg, False, unsorted_pin=unsorted)
            endw[f"{stg}_{'unsorted' if unsorted else 'sorted'}"] = st.get("end")
    rel = abs(vals[("a3", False)] / vals[("a1", False)] - 1)
    relb = abs(vals[("a3", True)] / vals[("a1", True)] - 1)
    d = dict(id="C13-0" if K0 else "C13", met=bool(rel <= 1e-8), **{"try": try_n}, T_a1=vals[("a1", False)],
             T_a3=vals[("a3", False)], rel=rel, end_words=endw,
             note="(guard not shown able to fail on the stage mask)",
             fail_input="the pin on unsorted eigenvalues", fail_rel=relb,
             fail_input_fails=bool(relb > 1e-8))
    return _w(out, d)


# ============================================================================= controls of the polar instrument (amendments 2 and 3)
def toy_line(delta, K, radii, nphi, stage="a1", inner=None, rmin=1e-5, R=8.0, action="i", out=None, cap=20000):
    """a symmetric line converged in one dimension (amendment 2 section VI) on toy polar radii, the inner ring held at
    `inner` ('closed', 'R1' or an X row): returns (pg, cfg, X, the solve's end word)."""
    import tempfile
    pg = radii if isinstance(radii, Polar) else Polar(radii, nphi, rmin, R, "toy")
    cfg = cfg_of(action, delta, "0" if K == 0 else "f")
    if action == "i":
        cfg["K"] = K
    X0 = closed_X(pg, delta, cfg) if action == "i" else seed_1d(Grid1D(pg.r, stage, axis=False), cfg)
    if isinstance(inner, np.ndarray):
        X0[0] = inner
    tmp = Path(out) if out else Path(tempfile.mkdtemp())
    tmp.mkdir(parents=True, exist_ok=True)
    for f in tmp.glob("*"):
        if f.is_file():
            f.unlink()
    ctx = LT.RowCtx("toy", tmp, deadline=float("inf"))
    g1 = Grid1D(pg.r, stage, axis=False)
    X, st = solve_1d(X0, g1, cfg, cap, ctx, "s")
    return pg, cfg, X, st["end"]


def r1_inner(delta, K, rmin=1e-5):
    """the R1 profile's value at the inner ring (a 1D solve at R = 8, 1500 radii, the R1 rows' settings)."""
    X, g1, cfg, st = solve_profile(delta, K, 8.0, out=LT.KDIR / "pa" / f"seed_R8_d{delta:g}_K{K:.3f}")
    return np.array([np.interp(rmin, g1.r, X[:, k]) for k in range(NVAR)])


def dense_assembled(F, pg, cfg, stage, c=1e-4, drop=False, deflate=("nyq",), K=None):
    """the assembled blocks with the steps (13) at c, Nyquist (or other ring-local spans) deflated, as a dense matrix."""
    obj = PolarObj(pg, cfg, stage, F)
    x = TM.pack(F, pg, stage)
    Gd = metric_polar(pg, stage)
    Bk, nasm, c9a = assemble_polar(lambda xx: obj.energy_grad(xx)[1], x, pg, stage, Gd, ring_steps(F, pg, c),
                                   drop_couplings=drop)
    s = ring_levels(Bk)
    if deflate:
        deflate_blocks(Bk, RingSpan(ring_vectors(F, pg, stage, deflate), list(Bk.g)), s)
    return Bk, s, Gd, x, obj


def constrained_dense_count(F, pg, cfg, stage, sigmas, Bk_nyq):
    """the dense constrained count: the generalized values of H on the G-complement of (10), the Nyquist directions
    (and T_td at a3), from the Nyquist-deflated assembled matrix."""
    from scipy.linalg import eigh, null_space
    Hd, g = dense_from_blocks(Bk_nyq)
    perm = np.concatenate(list(Bk_nyq.perm))
    nvar = g.size
    gs = np.sqrt(g)
    cols = []
    for kk, segs in sd_columns_fourier(F, pg, stage):
        for qq in range(next(iter(segs.values())).shape[1]):
            v = np.zeros(nvar)
            for off, S in segs.items():
                v[(kk + off) * Bk_nyq.D[0].shape[0]:(kk + off + 1) * Bk_nyq.D[0].shape[0]] = S[:, qq]
            cols.append(v)
    for kk, V in enumerate(ring_vectors(F, pg, stage, ("nyq", "td"))):
        m = V.shape[0]
        for q in range(V.shape[1]):
            v = np.zeros(nvar)
            v[kk * m:(kk + 1) * m] = V[:, q]
            cols.append(v)
    B = np.column_stack(cols) * gs[:, None]
    Z = null_space(B.T, rcond=1e-10)
    Hs = Hd / gs[:, None] / gs[None, :]
    w = eigh(Z.T @ Hs @ Z, eigvals_only=True)
    del perm
    return {str(s_): int(np.sum(w < s_)) for s_ in sigmas}, w[:4].tolist(), Z.shape[1]


def penalty_counts(F, pg, cfg, stage, sigmas, w_pen, Bk_def, d_k, Gd):
    """the block counts of the penalty read (16) at weight w_pen on the deflated ring blocks (a copy)."""
    import copy
    B2 = copy.deepcopy(Bk_def)
    rs_nyq = RingSpan(ring_vectors(F, pg, stage, ("nyq",)), list(B2.g))
    segs = penalty_segments(F, pg, stage, rs_nyq, Gd)
    SB = super_blocks(B2)
    add_penalty(SB, segs, d_k, w_pen, B2.D.shape[1])
    return {str(s_): schur_count(SB, s_)[0] for s_ in sigmas}, SB


SIG_VAL = (-2e-3, 0.0, 0.005, 0.01, 0.02, 0.05, 0.1)


def control_C20(out, try_n=1):
    """the direct reader on its toys (40 x 8 at delta 0.03, 60 x 8 at delta 0.01, the closed form, K = 0, a1) in the
    co-rotating form with (13), the Nyquist directions deflated: the counts below -1e3 and +1e3 equal those of the
    dense generalized solve of the assembled matrix; the lowest 8 by bisection within 1e-10 of the largest value.
    Failing: the couplings between rings dropped."""
    from scipy.linalg import eigh
    res = {}
    ok = True
    fail = True
    for delta, Nr in ((0.03, 40), (0.01, 60)):
        cfg = cfg_of("i", delta, "0")
        pg = Polar(Nr, 8, 1e-5, 8.0, "toy")
        F = sym_field(closed_X(pg, delta, cfg), pg, cfg)
        Bk, s, Gd, x, obj = dense_assembled(F, pg, cfg, "a1")
        Hd, g = dense_from_blocks(Bk)
        w = eigh(Hd, np.diag(g), eigvals_only=True)
        scale = float(np.max(np.abs(w)))
        counts = {str(sg): (schur_count(Bk, sg)[0], int(np.sum(w < sg))) for sg in (-1e3, 1e3)}
        rec = dict(factorizations=0, counts=0)
        vals, tol, gsc = bisect_values(Bk, 8, rec, 500, rel_tol=1e-11)
        err = None if vals is None else float(np.max(np.abs(vals - w[:8])) / scale)
        Bd, _, _, _, _ = dense_assembled(F, pg, cfg, "a1", drop=True)
        cbad = {str(sg): schur_count(Bd, sg)[0] for sg in (-1e3, 1e3)}
        good = all(a == b for a, b in counts.values()) and err is not None and err <= 1e-10
        ok = ok and good
        fail = fail and any(cbad[k] != counts[k][1] for k in cbad)
        res[f"d{delta:g}_N{Nr}"] = dict(counts=counts, bisection_rel_err=err, fail_counts=cbad, met=good,
                                        factorizations=rec["factorizations"])
    d = dict(id="C20", form=AMENDED_FORM, met=bool(ok), **{"try": try_n}, reads=res, discretization="co-rotating (amendment 2 (11), (12)), (13)",
             plan_time=dict(counts_003=[8, 636], counts_001=[6, 992], errors=[2.6e-12, 3.4e-12]),
             fail_input="the couplings between neighboring rings dropped", fail_input_fails=bool(fail))
    return _w(out, d)


C21_TOYS = ((0.03, 40, (8, 16, 32)), (0.01, 60, (8, 16)))


def control_C21i(out, try_n=1):
    """C21 part (i), amendment 2 section IV (kept by amendment 3 section IV): the known sign at K = 0, stage a1
    (theorem (8)). On the line converged in one dimension (section VI) on 40 radii (delta 0.03; N_phi 8, 16, 32) and
    60 radii (delta 0.01; 8, 16), from 1e-5 to 8, a dense Hessian with (13): no generalized value below -1e-3 (2H) on
    a vector whose weight in (10) is below 0.5. Failing input: the plan's lab-frame form (`energy_polar_lab`) on the
    same toys. A dense solve on toy grids: no block reader. Guards every polar read; PR, PR0."""
    from scipy.linalg import eigh
    bar = -1e-3 * 2 * TM.H_PIN
    res = {}
    ok, fail = True, True
    for delta, Nr, nphis in C21_TOYS:
        for Np in nphis:
            pg, cfg, X, endw = toy_line(delta, 0.0, Nr, Np, out=Path(out) / f"line_{delta:g}_{Nr}_{Np}")
            fp = polar_flat(sym_field(X, pg, cfg), pg, "a1", 0.0)
            for form in ("new", "lab"):
                if form == "new":
                    F, efn = sym_field(X, pg, cfg), energy_polar
                else:
                    F, efn = sym_field_lab(X, pg, cfg), energy_polar_lab
                obj = PolarObj(pg, cfg, "a1", F, energy=efn)
                x = TM.pack(F, pg, "a1")
                Gd = metric_polar(pg, "a1")
                Bk, nasm, c9a = assemble_polar(lambda xx: obj.energy_grad(xx)[1], x, pg, "a1", Gd, ring_steps(F, pg))
                if form == "new":
                    # the integer Nyquist content is held in the new form (amendment 2 section II): deflated
                    deflate_blocks(Bk, RingSpan(ring_vectors(F, pg, "a1", ("nyq",)), list(Bk.g)), ring_levels(Bk))
                Hd, g = dense_from_blocks(Bk)
                perm = np.concatenate(list(Bk.perm))
                w, V = eigh(Hd, np.diag(g))
                below, lowest_off = [], None
                # every value below the bar, and upward until the first vector off (10) (the lowest such value)
                for i in range(len(w)):
                    if w[i] >= bar and lowest_off is not None:
                        break
                    u = np.zeros(x.size)
                    u[perm] = V[:, i]
                    if form == "lab":
                        u = TM.pack(from_lab(TM.unpack(u, np.zeros_like(F), pg, "a1"), pg), pg, "a1")
                    if fp.weight(u) < 0.5:
                        if lowest_off is None:
                            lowest_off = float(w[i])
                        if w[i] < bar:
                            below.append(float(w[i]))
                r = dict(line_end=endw, count_off_10_below_bar=len(below), lowest_off_10=lowest_off,
                         least_negative_below_bar=(max(below) if below else None), lowest_value=float(w[0]),
                         n_values=int(len(w)))
                res[f"{form}_d{delta:g}_N{Nr}_phi{Np}"] = r
                if form == "new":
                    ok = ok and len(below) == 0 and endw == "CONVERGED"
                else:
                    fail = fail and len(below) > 0
    d = dict(id="C21i", form=AMENDED_FORM, met=bool(ok), **{"try": try_n}, reads=res, bar=bar,
             plan_time=dict(new="none below the bar; the lowest value off (10) -8.0e-8",
                            lab="8, 12, 10 (delta 0.03; 8, 16, 32 angles) and 6, 8 (delta 0.01; 8, 16), the least "
                                "negative of them below -0.2, the lowest -163"),
             fail_input="the plan's lab-frame form", fail_input_fails=bool(fail),
             note="part (i) of C21 (amendment 3 section IV); part (ii) is C21ii, on the read (16)")
    return _w(out, d)


def control_C21ii(out, try_n=1):
    """C21 part (ii), amendment 3 section IV: on the read (16), N_c(-2e-3) = 0 on 40 and 60 radii; failing: the count
    with T_tw alone deflated. A control of the Hessian reader: guards PH0 at a1 and C17 (c)."""
    res = {}
    ok, fail = True, True
    for delta, Nr, nphis in C21_TOYS:
        pg, cfg, X, endw = toy_line(delta, 0.0, Nr, 8, out=Path(out) / f"line_{delta:g}_{Nr}_8")
        F = sym_field(X, pg, cfg)
        Bk, s_, Gd, x, obj = dense_assembled(F, pg, cfg, "a1")
        c9 = assemble_polar(lambda xx: obj.energy_grad(xx)[1], x, pg, "a1", Gd, ring_steps(F, pg))[2]
        pc, _ = penalty_counts(F, pg, cfg, "a1", (-2e-3,), PEN_W, Bk, c9["d_k"], Gd)
        Bt, _, _, _, _ = dense_assembled(F, pg, cfg, "a1", deflate=("nyq", "tw"))
        tw_only = schur_count(Bt, -2e-3)[0]
        res[f"d{delta:g}_N{Nr}"] = dict(line_end=endw, N_c=pc[str(-2e-3)], tw_only=tw_only)
        ok = ok and pc[str(-2e-3)] == 0
        fail = fail and tw_only > 0
    d = dict(id="C21ii", form=AMENDED_FORM, met=bool(ok), **{"try": try_n}, reads=res,
             plan_time=dict(ii="0 on 40 and 60 radii", fail="24 and 28"),
             fail_input="the count with T_tw alone deflated", fail_input_fails=bool(fail))
    return _w(out, d)


def polar_from_radii(r, Nphi, name="toy"):
    """a polar grid on given radii (the toy of amendment 2 section III)."""
    pg = Polar.__new__(Polar)
    Polar.__init__(pg, 4, Nphi, r[0], r[-1], name)
    pg.r = np.asarray(r, float)
    pg.Nr = len(r)
    pg.L = np.diff(pg.r)
    pg.free = np.zeros((pg.Nr, Nphi), bool)
    pg.free[1:-1] = True
    pg.nfree = int(pg.free.sum())
    dr = np.zeros(pg.Nr)
    dr[1:-1] = 0.5 * (pg.r[2:] - pg.r[:-2])
    dr[0] = 0.5 * (pg.r[1] - pg.r[0])
    dr[-1] = 0.5 * (pg.r[-1] - pg.r[-2])
    pg.area = (pg.r * dr)[:, None] * pg.dphi * np.ones((1, Nphi))
    pg.nodes = pg.Nr * Nphi
    R_, P_ = np.meshgrid(pg.r, pg.phi, indexing="ij")
    pg.X, pg.Y, pg.rho = R_ * np.cos(P_), R_ * np.sin(P_), R_
    return pg


def c22_grid(R=8.0, rmin=1e-5):
    """the toy grid of amendment 2 section III: the rows' first 24 radii, then 16 geometric radii to R; 8 angles."""
    rr = np.geomspace(rmin, R, NR_POLAR)[:24]
    tail = np.geomspace(rr[-1], R, 17)[1:]
    return polar_from_radii(np.concatenate([rr, tail]), 8)


def control_C22(out, try_n=1):
    """the products where the pair is nearly degenerate: the toy grid of section III, the line converged by section
    VI with the inner ring at the row's value (the R1 profile at sqrt(10), the closed form at 0), both couplings, both
    delta: the assembled blocks with (13) at 1e-4 against 1e-5 within 1e-6 of each ring's diagonal on every ring, the
    lowest 8 values within 1e-8 of the largest. Failing: the plan's step (the largest change 1e-6)."""
    from scipy.linalg import eigh
    res = {}
    ok = True
    fail = True
    for K in (TM.SQRT10, 0.0):
        for delta in (0.03, 0.01):
            pg = c22_grid()
            cfg = cfg_of("i", delta, "0" if K == 0 else "f")
            inner = None if K == 0 else r1_inner(delta, K)
            pg, cfg, X, endw = toy_line(delta, K, pg, 8, inner=inner, out=Path(out) / f"line_{K:.2f}_{delta:g}")
            F = sym_field(X, pg, cfg)
            obj = PolarObj(pg, cfg, "a1", F)
            x = TM.pack(F, pg, "a1")
            Gd = metric_polar(pg, "a1")

            def gf(xx):
                return obj.energy_grad(xx)[1]
            reads = {}
            for name, hk in (("c1e-4", ring_steps(F, pg, 1e-4)), ("c1e-5", ring_steps(F, pg, 1e-5)),
                             ("plan_step", np.full(pg.Nr - 2, 1e-6))):
                Bk, _, c9a = assemble_polar(gf, x, pg, "a1", Gd, hk)
                Hd, g = dense_from_blocks(Bk)
                reads[name] = (Bk, eigh(Hd, np.diag(g), eigvals_only=True), c9a["d_k"])

            def ringerr(a, b):
                e = 0.0
                for k in range(len(a[0].D)):
                    dk = a[2][k] * np.max(a[0].g[k])
                    e = max(e, float(np.max(np.abs(a[0].D[k] - b[0].D[k]))) / max(dk, 1e-300))
                    if k < len(a[0].C):
                        e = max(e, float(np.max(np.abs(a[0].C[k] - b[0].C[k]))) / max(dk, 1e-300))
                return e
            e13 = ringerr(reads["c1e-4"], reads["c1e-5"])
            l13 = float(np.max(np.abs(reads["c1e-4"][1][:8] - reads["c1e-5"][1][:8])) /
                        np.max(np.abs(reads["c1e-5"][1])))
            ep = ringerr(reads["plan_step"], reads["c1e-5"])
            good = e13 <= 1e-6 and l13 <= 1e-8
            ok = ok and good
            fail = fail and ep > 1e-6
            res[f"K{K:.2f}_d{delta:g}"] = dict(end=endw, ring_err=e13, lowest8_err=l13, plan_step_ring_err=ep,
                                               lowest=float(reads["c1e-4"][1][0]), met=good)
    d = dict(id="C22", form=AMENDED_FORM, met=bool(ok), **{"try": try_n}, reads=res,
             plan_time=dict(K0=[8.8e-8, 7.7e-8], lowest8=1.2e-10, fail=[1.7, 5.0]),
             fail_input="the plan's step (the largest change 1e-6)", fail_input_fails=bool(fail))
    return _w(out, d)


def control_C25(out, try_n=1):
    """a negative value off the span below many span values: the converged toy line at sqrt(10), delta 0.03, a1, 24
    and 48 radii by 8 angles: N_c(-2e-3) >= 1, the lowest value of (15) by the block reader within 1e-10 of the
    largest value of the dense deflated solve, at number 1. Failing: the undeflated lowest-8 read (all 8 in T_tw)."""
    from scipy.linalg import eigh
    res = {}
    ok = True
    fail = True
    for Nr in (24, 48):
        pg, cfg, X, endw = toy_line(0.03, TM.SQRT10, Nr, 8, inner=r1_inner(0.03, TM.SQRT10),
                                    out=Path(out) / f"line_{Nr}")
        F = sym_field(X, pg, cfg)
        Bk, s_, Gd, x, obj = dense_assembled(F, pg, cfg, "a1", deflate=("nyq", "tw"))
        n_c = schur_count(Bk, -2e-3)[0]
        Hd, g = dense_from_blocks(Bk)
        w, V = eigh(Hd, np.diag(g))
        rec = dict(factorizations=0, counts=0)
        vals, tol, scale = bisect_values(Bk, 1, rec, 500, rel_tol=1e-11)
        err = float(abs(vals[0] - w[0]) / np.max(np.abs(w)))
        perm = np.concatenate(list(Bk.perm))
        u = np.zeros(x.size)
        u[perm] = V[:, 0]
        dom = angular_content(u, pg, "a1")["dominant"]
        # the failing input: the undeflated (Nyquist only) lowest 8, their weight in T_tw
        Bu, _, _, _, _ = dense_assembled(F, pg, cfg, "a1", deflate=("nyq",))
        Hu, gu = dense_from_blocks(Bu)
        wu, Vu = eigh(Hu, np.diag(gu))
        rs = RingSpan(ring_vectors(F, pg, "a1", ("tw",)), list(Bu.g))
        wts = []
        for i in range(8):
            uu = np.zeros(x.size)
            uu[perm] = Vu[:, i]
            pu = rs.project(uu, Bu.perm)
            wts.append(float(np.sum(Gd * pu * pu) / np.sum(Gd * uu * uu)))
        good = n_c >= 1 and err <= 1e-10 and dom == 1.0
        ok = ok and good
        fail = fail and all(wt_ > 0.5 for wt_ in wts)
        res[f"N{Nr}"] = dict(end=endw, N_c=n_c, lowest=float(vals[0]), dense=float(w[0]), rel_err=err, dominant=dom,
                             undeflated_lowest8_tw_weight=wts, met=good)
    d = dict(id="C25", form=AMENDED_FORM, met=bool(ok), **{"try": try_n}, reads=res,
             plan_time=dict(N_c=[10, 20], lowest=[-2.53e3, -3.48e3], errors=[4.7e-12, 3.7e-12]),
             fail_input="the undeflated lowest-8 read (all 8 in T_tw)", fail_input_fails=bool(fail))
    return _w(out, d)


def control_C26(out, try_n=1):
    """the penalty read (16) against the dense constrained solve at K = 0, on counts: at a1 on 100 radii and at a2 on
    60 radii by 8 angles (delta 0.03, the line converged in one dimension), the count at every sigma of the validation,
    sigma <= 0 included, equal to the dense constrained count, at w and at 10 w; values not compared. Failing: w = 1e2;
    the count with T_tw alone deflated."""
    res = {}
    ok_all, ok_le0 = True, True
    fails = {}
    for stage, Nr in (("a1", 100), ("a2", 60)):
        pg, cfg, X, endw = toy_line(0.03, 0.0, Nr, 8, stage=stage, out=Path(out) / f"line_{stage}_{Nr}")
        F = sym_field(X, pg, cfg)
        Bk, s, Gd, x, obj = dense_assembled(F, pg, cfg, stage, deflate=("nyq", "td"))
        c9 = assemble_polar(lambda xx: obj.energy_grad(xx)[1], x, pg, stage, Gd, ring_steps(F, pg))[2]
        dense, low, dim = constrained_dense_count(F, pg, cfg, stage, SIG_VAL, Bk)
        pw, _ = penalty_counts(F, pg, cfg, stage, SIG_VAL, PEN_W, Bk, c9["d_k"], Gd)
        p10, _ = penalty_counts(F, pg, cfg, stage, SIG_VAL, 10 * PEN_W, Bk, c9["d_k"], Gd)
        p2, _ = penalty_counts(F, pg, cfg, stage, SIG_VAL, 1e2, Bk, c9["d_k"], Gd)
        Bt, _, _, _, _ = dense_assembled(F, pg, cfg, stage, deflate=("nyq", "tw"))
        tw = {str(s_): schur_count(Bt, s_)[0] for s_ in SIG_VAL}
        eq_all = all(pw[k] == dense[k] and p10[k] == dense[k] for k in dense)
        eq_le0 = all(pw[k] == dense[k] and p10[k] == dense[k] for k in dense if float(k) <= 0)
        ok_all, ok_le0 = ok_all and eq_all, ok_le0 and eq_le0
        fails[f"{stage}_{Nr}"] = dict(w1e2_differs=any(p2[k] != dense[k] for k in dense),
                                      tw_only_differs=any(tw[k] != dense[k] for k in dense))
        res[f"{stage}_N{Nr}"] = dict(end=endw, dense=dense, penalty_w=pw, penalty_10w=p10, penalty_w1e2=p2,
                                     tw_only=tw, constrained_dim=dim, constrained_lowest=low,
                                     equal_every_sigma=eq_all, equal_sigma_le_0=eq_le0)
    d = dict(id="C26", form=AMENDED_FORM, met=bool(ok_all), parts_met=dict(every_sigma=ok_all, sigma_le_0=ok_le0), **{"try": try_n},
             reads=res, plan_time=dict(a1_100="equal at every sigma at 1e3 and 1e4",
                                       a2_60="equal up to 0.05 at 1e3 (188 against 186 at 0.1), equal at 1e4"),
             fail_input="w = 1e2; T_tw alone deflated", fail_reads=fails,
             fail_input_fails=bool(any(v["w1e2_differs"] or v["tw_only_differs"] for v in fails.values())))
    return _w(out, d)


def control_C9p(out, try_n=1):
    """C9 on the polar grid (amendment 2 section IV) on a toy end (the closed form at K = 0 on 40 x 8): nu_k and
    sigma_k at most 1e-5 on every ring with (13); failing: the plan's step."""
    cfg = cfg_of("i", 0.03, "0")
    pg = Polar(40, 8, 1e-5, 8.0, "toy")
    F = sym_field(closed_X(pg, 0.03, cfg), pg, cfg)
    obj = PolarObj(pg, cfg, "a1", F)
    x = TM.pack(F, pg, "a1")
    Gd = metric_polar(pg, "a1")

    def gf(xx):
        return obj.energy_grad(xx)[1]
    sm = LT.smoothed_vectors(polar_smooth_fn(pg, "a1"), x.size)
    out_ = {}
    for name, hk in (("13", ring_steps(F, pg)), ("plan_step", np.full(pg.Nr - 2, 1e-6))):
        Bk, _, c9a = assemble_polar(gf, x, pg, "a1", Gd, hk)
        if name == "13":
            out_[name] = c9_per_ring(gf, x, F, pg, "a1", Gd, c9a["d_k"], c9a["sigma_k"], sm)
        else:
            # the plan's step in the products as well
            perm = ring_perm(pg, "a1")
            p1 = color_products(gf, x, pg, "a1", np.full(perm.shape[0], 1e-6))
            p2 = color_products(gf, x, pg, "a1", np.full(perm.shape[0], 1e-7))
            nu = 0.0
            for v in sm:
                u = v / np.sqrt(np.sum(Gd * v * v))
                dv = (p1(u) - p2(u))[perm]
                g = Gd[perm]
                num = np.sqrt(np.sum(dv * dv / g, axis=1))
                den = np.sqrt(np.sum(g * u[perm] ** 2, axis=1)) * c9a["d_k"]
                nu = max(nu, float(np.max(num / den)))
            out_[name] = dict(met=bool(nu <= 1e-5 and np.max(c9a["sigma_k"]) <= 1e-5), nu_k_max=nu,
                              sigma_k_max=float(np.max(c9a["sigma_k"])))
    d = dict(id="C9p", form=AMENDED_FORM, met=bool(out_["13"]["met"]), **{"try": try_n}, reads=out_,
             plan_time=dict(nu_k=1.7e-7, sigma_k=6.0e-9), fail_input="the plan's step",
             fail_input_fails=bool(not out_["plan_step"]["met"]))
    return _w(out, d)


# the labels C17 (c) counts as read and not failing: a label actually read, neither NEGATIVE DIRECTION nor READER
# FAILED; PRODUCTS NOT CONTROLLED, NOT CONVERGED AT CAP and "no label" are not reads
LABELS_READ_C17 = ("NO NEGATIVE DIRECTION, CONVERGED", "NEGATIVE ALONG AREA-PRESERVING DIRECTIONS ONLY",
                   "NEGATIVE ALONG THE TWIST ONLY", "NEGATIVE ALONG SOFT DIRECTIONS ONLY")


def control_C17(out, try_n=1, end_get=None, hess_run=None):
    """C17 at K = 0, stage a1 (reads the ends): (a) PS0 within 2e-4 of (4); (b) PR0 on G1 and G2 neither BREAKS
    SYMMETRY nor LOWER, REARRANGED; (c) PH0 on G1 and G2 neither NEGATIVE DIRECTION nor READER FAILED. The failing
    input of (a) is C8's (the named failing input did not fail)."""
    res = {}
    for delta in (0.03, 0.01):
        key = polar_key("i", "a1", delta)
        r = {}
        ps = end_of_polar("PS0", key, "G1", end_get)
        r["a"] = None if (ps is None or ps.get("end") in ("CUT", "NOT RUN", None)) else dict(
            E_over_bound=ps["E"] / bound(delta), met=bool(abs(ps["E"] / bound(delta) - 1) <= 2e-4))
        bs, cs = [], []
        for which in ("G1", "G2"):
            pr, psw = end_of_polar("PR0", key, which, end_get), end_of_polar("PS0", key, which, end_get)
            c19 = end_of_polar("C19", key, which, end_get)
            w = pr0_word(pr, psw, c19) if pr is not None else None
            bs.append(dict(word=None if w is None else w["word"], PR0_end=None if pr is None else pr.get("end")))
            ph = end_of_polar("PH0", key, which, end_get)
            cs.append(dict(label=None if ph is None else ph.get("label"), PR0_end=None if pr is None else pr.get("end")))
        # (b): met only on a PR0 end CONVERGED whose word is one that is neither BREAKS SYMMETRY nor LOWER,
        # REARRANGED; (c): met only on a label actually read on a CONVERGED PR0 end
        r["b"] = dict(words=bs, met=all(b["PR0_end"] == "CONVERGED" and _base_word(b["word"]) in STEADY for b in bs))
        r["c"] = dict(labels=cs, met=all(c["PR0_end"] == "CONVERGED" and c["label"] in LABELS_READ_C17 for c in cs))
        if not (POLAR_HESS_RUN if hess_run is None else hess_run):
            r["c"] = dict(labels=None, met=None, read=HESS_NOT_RUN)
        res[f"d{delta:g}"] = r
    parts_met = {k: all(res[d][k] is not None and res[d][k]["met"] for d in res) for k in ("a", "b", "c")}
    if any(res[d]["c"]["met"] is None for d in res):
        parts_met["c"] = None   # not read: the Hessian units did not run
    d = dict(id="C17", form=AMENDED_FORM, met=bool(all(parts_met.values())), parts_met=parts_met, **{"try": try_n}, reads=res,
             plan_time=dict(a=1 + 4.8e-5), fail_input="the innermost ring left free (the record of C8)",
             fail_input_fails=False, note="(a): its failing input is C8's (the named failing input did not fail); "
             "(b) and (c): guards not shown able to fail")
    return _w(out, d)


def control_C19(out, try_n=1):
    """the band of the area-preserving family on the closed form (both delta, G1), the energies on the co-rotating
    field: D_A of the twist below 1e-12, of every map below 1e-3; failing: the stretch x -> x/(1 + a g)."""
    res = {}
    ok = True
    fail = True
    for delta in (0.03, 0.01):
        cfg = cfg_of("i", delta, "0")
        pg = Polar(NR_POLAR, NPHI, 1e-5, 8.0)
        m = c19_maps(closed_X(pg, delta, cfg), pg, cfg, include_stretch=True)
        good = m["twist_D_A"] < 1e-12 and m["maps_D_A"] < 1e-3
        ok = ok and good
        fail = fail and all(x > 1e-3 for x in m["stretch_D_A"])
        res[f"d{delta:g}"] = dict(m, met=good)
    d = dict(id="C19", form=AMENDED_FORM, met=bool(ok), **{"try": try_n}, reads=res, discretization="co-rotating (amendment 2 section IV)",
             plan_time=dict(expectation="the go's old-form read: beta_- 4.3e-6 and 7.6e-7"),
             fail_input="the stretch x -> x/(1 + a g)", fail_input_fails=bool(fail))
    return _w(out, d)



def control_C24(out, try_n=1):
    """the solver against the plan's numbers (amendment 2 section VI): stage a1, K = sqrt(10) without the 1/2, wall 128,
    1500 radii from 1e-7, the seed the closed form: T = 1.21682e-3 (delta 0.03) and 1.15380e-4 (delta 0.01), as
    section 4.2 prints them, within 2e-5 relative, each end CONVERGED. Failing input: the library-default stop (the
    solver this amendment replaces, solve_1d_old), which must miss the bar."""
    plan = {0.03: 1.21682e-3, 0.01: 1.15380e-4}
    res, bad = {}, {}
    ok = True
    for delta, Tp in plan.items():
        cfg = cfg_of("i", delta, "f")
        for name, fn in (("amended", solve_1d), ("old", solve_1d_old)):
            g1 = grid_1d(128.0, 1500, 1e-7, "a1")
            ctx = LT.RowCtx("c24", Path(out) / f"d{delta:g}_{name}", deadline=float("inf"))
            X, st = fn(seed_1d(g1, cfg), g1, cfg, CAP_R1 if name == "amended" else 100000, ctx, "s")
            T = energy_1d(X, g1, cfg, False)
            r = dict(T=T, plan=Tp, rel=abs(T / Tp - 1), iterations=st.get("done"), end=st.get("end"),
                     polish=st.get("polish"))
            if name == "amended":
                good = r["rel"] <= 2e-5 and r["end"] == "CONVERGED"
                r["met"] = good
                ok = ok and good
                res[f"d{delta:g}"] = r
            else:
                bad[f"d{delta:g}"] = r
    d = dict(id="C24", met=bool(ok), **{"try": try_n}, reads=res, bar=2e-5,
             plan_time=dict(d003=1.2168226e-3, d001_auditor=1.153797e-4),
             fail_input="the library-default stop (the replaced solver)", fail_reads=bad,
             fail_input_fails=bool(all(v["rel"] > 2e-5 for v in bad.values())))
    return _w(out, d)


CONTROLS = {"C24": control_C24, "C6": control_C6, "C6-0": lambda o, t=1: control_C6(o, t, K0=True), "C8": control_C8, "C12": control_C12,
            "C13": control_C13, "C13-0": lambda o, t=1: control_C13(o, t, K0=True), "C17": control_C17,
            "C19": control_C19, "C20": control_C20, "C9p": control_C9p, "C21i": control_C21i, "C21ii": control_C21ii, "C22": control_C22,
            "C25": control_C25, "C26": control_C26}


def control_C9_polar():
    """the polar part of the plan's C9 is replaced by C9 per ring (amendment 2 section IV): this returns C9p's read
    on its toy (kept so that the lattice file's C9 runs)."""
    import tempfile
    d = control_C9p(tempfile.mkdtemp())
    return dict(met=d["met"], read=d["reads"]["13"], fail=d["reads"]["plan_step"],
                fail_input_fails=d["fail_input_fails"])


def control_C10_polar(out, try_n=1):
    """the polar part of C10 is void with the retired iterative polar reader (amendment 2 section IV)."""
    return dict(met=False, cases={}, fail_input_fails=False, void="amendment 2 section IV: read per instrument")


# ============================================================================= the words of the polar instrument (two grids)
GUARDS_PH_A23 = ["C9p:polar", "C20:polar", "C21i:polar", "C22:polar", "C24"]
AMENDED_FORM = "amended polar instrument (amendments 2 and 3)"
# the ruling for this go: the Hessian units of the polar instrument (PH, PH0, every grid and coupling) are not run;
# the reader controls (C9 per ring, C20, C21 (ii), C22, C25, C26) and C17 (c) are not read. Every pair and gate that
# needs a Hessian read prints HESS_NOT_RUN, and the gate stays closed.
POLAR_HESS_RUN = False
HESS_NOT_RUN = "not run: the Hessian units of the polar instrument were not run in this go"


def polar_words(res, tab, eg, ctl_get, hess_run=None):
    """the PR/PR0 and PH/PH0 pairs on G1 and G2 and the gate of amendment 2 section V (with amendment 3). hess_run:
    whether the Hessian units ran (default POLAR_HESS_RUN, the ruling of the go)."""
    W = LT.withhold
    hr = POLAR_HESS_RUN if hess_run is None else hess_run
    for action, st, delta, K0 in polar_set():
        key = polar_key(action, st, delta)
        z = "0" if K0 else ""
        kinds = [f"PS{z}", f"PR{z}"] + ([f"PH{z}"] if hr else []) + (["C19"] if K0 else [])
        ends = {w_: dict(ps=end_of_polar(f"PS{z}", key, w_, eg), pr=end_of_polar(f"PR{z}", key, w_, eg),
                         ph=end_of_polar(f"PH{z}", key, w_, eg)) for w_ in ("G1", "G2")}
        not_run = [f"{k_}-{key}{'' if w_ == 'G1' else '-G2'}" for k_ in kinds for w_ in ("G1", "G2")
                   if (end_of_polar(k_, key, w_, eg) or {}).get("end", "NOT RUN") == "NOT RUN"]
        words_g = {}
        for w_, e_ in ends.items():
            if K0:
                words_g[w_] = pr0_word(e_["pr"], e_["ps"], end_of_polar("C19", key, w_, eg))
            else:
                words_g[w_] = pr_word(e_["pr"], e_["ps"])
        prp = pr_pair(words_g["G1"], words_g["G2"], ends["G1"]["ps"], ends["G2"]["ps"], ends["G1"]["pr"],
                      ends["G2"]["pr"])
        php = ph_pair(ends["G1"]["ph"], ends["G2"]["ph"], 0.0 if K0 else TM.SQRT10, ends["G1"]["pr"],
                      ends["G2"]["pr"], pr_given=True)
        if prp["word"] == "NOT COMPARED" and php["word"] != "NOT COMPARED":
            # amendment 2 section V, rows 1 and 2: a PS or PR end, or a PR word "no label", that makes the PR pair
            # NOT COMPARED makes the Hessian pair read at that end NOT COMPARED too (the stricter reading)
            php = dict(word="NOT COMPARED", reason=f"the PR pair NOT COMPARED ({prp.get('reason')})", read=php)
        if K0:
            # C21 (i) guards every polar read and PR, PR0; C21 (ii) guards PH0 at a1 (amendment 3 section IV)
            gpr = ["C4", "C6-0:polar", "C7", "C8", "C15-0", "C16", "C19:polar", "C21i:polar", "C24",
                   ("C17:polar", "a")] + ([("C17:polar", "b")] if st in ("a2", "a3") else [])
            gph = (GUARDS_PH_A23 + ["C26:polar", "C15-0", "C16"] + ([("C17:polar", "c")] if st in ("a2", "a3") else [])
                   + (["C21ii:polar"] if st == "a1" else []))
        else:
            gpr = ["C6:polar", "C8", "C15", "C21i:polar", "C24"] + (["C4", "C5", "C7"] if action == "i" else [])
            gph = GUARDS_PH_A23 + ["C25:polar"]
        suffix = " (on 300 and 450 radii)" if (K0 and st == "a3") else ""
        prp = W(prp, gpr, ctl_get)
        if hr:
            php = W(php, gph, ctl_get)
        else:
            php = dict(word=HESS_NOT_RUN, guards=[g if isinstance(g, str) else f"{g[0]} ({g[1]})" for g in gph])
        prp["word"] += suffix
        if hr:
            php["word"] += suffix
        sect = "PR0" if K0 else "PR"
        res[sect][key] = prp
        res["PH0" if K0 else "PH"][key] = php
        if action == "i":
            pref = "i-K0" if K0 else "i-Kf"
            rows = [v for k, v in tab.items() if k.startswith(f"{pref}-d{delta:g}-")]
        else:
            rows = [v for k, v in tab.items() if k.startswith(f"ii-{st}-d{delta:g}-")]
        allres = bool(rows) and all(v["word"] == "RESOLVED" for v in rows)
        r1_open = [k for k, v in tab.items() if v in rows and v["word"] != "RESOLVED"]
        extra = GUARDS_R1_A23["i-K0" if K0 else "i-Kf"] if (action == "i" and st in ("a2", "a3")) else []
        combined = not any(prp["word"].startswith(x) or php["word"].startswith(x)
                           for x in ("NOT COMPARED", "NOT RESOLVED IN THE GRID", "WITHHELD"))
        if not hr:
            open_ = False
            why = None
        elif K0 and st == "a1":
            c17 = all(LT.control_met("C17:polar", p_, ctl_get) is True for p_ in ("a", "b", "c"))
            open_ = (allres and c17 and LT.control_met("C24", get=ctl_get) is True and combined and not not_run)
            why = ("C17 met with C24, R1-i0 RESOLVED and the PR0 and PH0 pairs combined" if open_ else
                   f"C17 or C24 not met, R1-i0 not RESOLVED, or the pairs not combined [{prp['word']}; "
                   f"{php['word']}]")
        else:
            open_ = (allres and prp["word"].startswith("STAYS SYMMETRIC") and combined and not not_run
                     and any(php["word"].startswith(gl) for gl in LT.GATE_HESS)
                     and not LT.withheld_by(extra + GUARDS_PH_A23, ctl_get))
            why = f"[{prp['word']}; {php['word']}]"
        if hr:
            if not_run:
                why += f"; not run: {', '.join(not_run)}"
            if not rows:
                why += "; no R1 row of this key in the table"
            elif r1_open:
                why += f"; R1 not RESOLVED: {', '.join(r1_open)}"
        at_s10 = (not K0) and action == "i"
        closed_note = "" if (not at_s10 or open_) else " (the gate was expected closed before any polar row: amendment 2 § X)"
        if not hr:
            # each gate's sentence by its own reason (the audit of part a, its m9): closed for want of a Hessian read,
            # the PR word on two grids printed beside it
            extra_why = [f"not run: {', '.join(not_run)}"] if not_run else []
            if not rows:
                extra_why.append("no R1 row of this key in the table")
            elif r1_open:
                extra_why.append(f"R1 not RESOLVED: {', '.join(r1_open)}")
            if K0 and st == "a1":
                extra_why.append("C17 not met as a whole: its part (c) not read")
            read = ("the energy of the symmetric continuous-core line; no tension is stated: the gate is closed for "
                    f"want of a Hessian read ({HESS_NOT_RUN})" + "".join(f"; {x}" for x in extra_why)
                    + f"; the PR{'0' if K0 else ''} word on two grids: {prp['word']}"
                    + (" (printed as the read that carries the question)" if at_s10 else "") + closed_note)
        else:
            read = ("TENSION READ" if open_ else
                    f"the energy of the symmetric continuous-core line, not a minimum by {why}{closed_note}")
        res["gate"][f"{'K0-' if K0 else ''}{key}"] = dict(
            read=read, PR_pair_word=prp["word"],
            R1_resolved=allres, guards_a23=extra, not_run=not_run, hessian_units_run=bool(hr),
            infimum_over_all_fields=0.0)
    return res


# ============================================================================= the words of IR
def pr_word(pr, ps):
    """the polar relaxation word at sqrt(10) (and on action (ii)), section 4.4."""
    if pr is None or ps is None or pr.get("end") in ("CUT", "NOT RUN") or ps.get("end") in ("CUT", "NOT RUN"):
        return dict(word="CUT" if (pr or {}).get("end") == "CUT" else "NOT RUN")
    if pr["end"] != "CONVERGED" or ps["end"] != "CONVERGED":
        return dict(word="NOT CONVERGED")
    E, Eps = pr["E"], ps["E"]
    delta = pr["params"]["delta"]
    S, S0 = pr["measures"]["S_lambda"], pr["kick"]["after_kick"]["S_lambda"]
    base = dict(E=E, E_PS=Eps, rel=(E - Eps) / Eps, S_lambda=S, S0=S0)
    if E < Eps * (1 - 1e-5) and S > 1e-3 * delta:
        return dict(base, word="BREAKS SYMMETRY")
    if abs(E - Eps) <= 1e-5 * Eps and S <= 0.2 * S0:
        return dict(base, word="STAYS SYMMETRIC")
    if E > Eps * (1 + 1e-5):
        return dict(base, word="HELD ABOVE THE SYMMETRIC MINIMUM")
    if abs(E - Eps) <= 1e-5 * Eps and S > 0.2 * S0:
        return dict(base, word="SOFT ASYMMETRY LEFT")
    return dict(base, word="no label")


def pr0_word(pr, ps, c19):
    """the polar relaxation word at K = 0 (amendment 1 section III), with eps_E and f_A from C19 on the PS0 end."""
    if pr is None or ps is None or pr.get("end") in ("CUT", "NOT RUN") or ps.get("end") in ("CUT", "NOT RUN"):
        return dict(word="CUT" if (pr or {}).get("end") == "CUT" else "NOT RUN")
    cross = (pr.get("measures") or {}).get("crossings_max")
    mark = " (level not star-shaped)" if (cross and max(cross) > 1) else ""
    c19_note = (None if (c19 is not None and c19.get("end") == "READ" and c19.get("known_answer_met", False)) else
                "C19 on the PS0 end not read" if (c19 is None or c19.get("end") != "READ") else
                "C19 on the PS0 end did not meet its known answer: its band is not used")
    # the plan's order: "Every End CONVERGED, Else NOT CONVERGED" first (the numbers check of part a, its minor 5);
    # the crossing counts and the mark printed with every word at 0 (amendment 1 section III)
    if pr["end"] != "CONVERGED" or ps["end"] != "CONVERGED":
        return dict(word="NOT CONVERGED" + mark, crossings_max=cross, C19_note=c19_note,
                    D_A_note=("D_A is a first-crossing read, not an area measure, on a level crossed more than once"
                              if mark else None))
    if c19_note is not None:
        return dict(word="no label", reason=c19_note, crossings_max=cross)
    E, Eps = pr["E"], ps["E"]
    delta = pr["params"]["delta"]
    eE, fA = c19["eps_E"], c19["f_A"]
    m, m0 = pr["measures"], pr["kick"]["after_kick"]
    DA, Q, Dd = m["D_A"], m["Q"], m["Delta_d"]
    DA0, Q0, Dd0 = m0["D_A"], m0["Q"], m0["Delta_d"]
    base = dict(E=E, E_PS=Eps, rel=(E - Eps) / Eps, D_A=DA, Q=Q, Delta_d=Dd, eps_E=eE, f_A=fA,
                level_not_star_shaped=bool(max(m["crossings_max"]) > 1), crossings_max=m["crossings_max"])
    sfx = " (level not star-shaped)" if base["level_not_star_shaped"] else ""
    lower = E < Eps * (1 - eE)
    if lower and (DA > fA or Q > 1e-3 * delta or Dd > 1e-3 * delta):
        return dict(base, word="BREAKS SYMMETRY" + sfx)
    if lower:
        return dict(base, word="LOWER, REARRANGED" + sfx)
    if abs(E - Eps) <= eE * Eps and DA <= max(fA, 0.2 * DA0) and Q <= 0.2 * Q0 and Dd <= 0.2 * Dd0:
        return dict(base, word="STAYS SYMMETRIC" + sfx)
    if abs(E - Eps) <= eE * Eps:
        return dict(base, word="SOFT ASYMMETRY LEFT" + sfx)
    if E > Eps * (1 + eE):
        return dict(base, word="HELD ABOVE THE SYMMETRIC MINIMUM" + sfx)
    return dict(base, word="no label")


def resolved(e1, e3):
    """RESOLVED (amendment 2 section VI): both ends CONVERGED and within 1e-4; otherwise not, with which end is not."""
    bad = [f"{nm} {('no end file' if e is None else e.get('end'))}" for nm, e in (("1500", e1), ("3000", e3))
           if e is None or e.get("end") != "CONVERGED"]
    if bad:
        return False, None, "; ".join(bad)
    d = abs(e3["T"] / e1["T"] - 1)
    return bool(d <= 1e-4), d, None if d <= 1e-4 else f"the reruns differ by {d:.2e}"


# the guard table: section 5's "Guards" column and section 8's consumers, as amended (amendment 1 sections III, VIII)
GUARDS_R1 = {"i-Kf": ["C4", "C5", "C6", "C7", "C8"], "i-Kh": ["C4", "C5", "C6", "C7", "C8"],
             "i-K0": ["C4", "C6-0", "C7", "C8", "C18"], "ii": ["C6", "C8", "C12"]}
GUARDS_R1_A23 = {"i-Kf": ["C13"], "i-K0": ["C13-0"]}
GUARDS_PR = {"i": ["C4", "C5", "C6", "C7", "C8", "C15"], "ii": ["C6", "C8", "C15"]}
GUARDS_PH = ["C10"]
GUARDS_PHD = ["C10", "C20"]
GUARDS_PR0 = ["C4", "C6-0", "C7", "C8", "C15-0", "C16", "C19", ("C17", "a")]
GUARDS_PH0 = ["C20", "C15-0", "C16"]
GUARD_NOTES = {"C8": "(the named failing input did not fail)",
               "C17 (a)": "(its failing input is C8's: the named failing input did not fail)",
               "C17 (b)": "(guard not shown able to fail)", "C17 (c)": "(guard not shown able to fail)",
               "C13": "(guard not shown able to fail on a broken stage mask)",
               "C13-0": "(guard not shown able to fail on a broken stage mask)",
               "C6": "(radial_ii read 9.2e-8 against 1e-7 at a step of 1e-8, round-off limited; Richardson "
                     "differences give 1e-12)",
               "C6-0": "(radial_ii read 9.2e-8 against 1e-7 at a step of 1e-8, round-off limited)"}


def words(outfile, end_get=None, ctl_get=None, hess_run=None):
    """the R1 table (RESOLVED), the PR, PR0 words, the PH, PH0 labels, the gate and the exponents; a guard unmet or
    without a result file withholds every word it guards ("WITHHELD (control <ID> not met)")."""
    eg = end_get or LT.end_of
    W = LT.withhold
    res = dict(R1={}, gate={}, PR={}, PH={}, PR0={}, PH0={}, regimes={}, guards={}, guard_notes=GUARD_NOTES)
    allg = set(sum(GUARDS_R1.values(), []) + sum(GUARDS_R1_A23.values(), []) + sum(GUARDS_PR.values(), [])
               + GUARDS_PHD + [g for g in GUARDS_PR0 if isinstance(g, str)] + GUARDS_PH0)
    for cid in sorted(allg):
        res["guards"][cid] = LT.control_met(cid, get=ctl_get)
    for part in ("a", "b", "c"):
        res["guards"][f"C17 ({part})"] = LT.control_met("C17", part, ctl_get)
    tab = {}

    def r1_row(key, a, b, guards):
        ok, d, why = resolved(a, b)
        rec = dict(T=None if b is None else b.get("T"), resolved=ok, diff=d, not_resolved_because=why,
                   T_over_bound=None if b is None else b.get("T_over_bound"),
                   word="RESOLVED" if ok else "NOT RESOLVED")
        tab[key] = W(rec, guards, ctl_get)
    for delta in (0.03, 0.01):
        for norm in ("f", "h"):
            for R in R1I_WALLS:
                r1_row(f"i-K{norm}-d{delta:g}-R{R:g}", eg(r1_id("R1i", delta, R, 1500, norm)),
                       eg(r1_id("R1i", delta, R, 3000, norm)), GUARDS_R1[f"i-K{norm}"])
        for R in R1I_WALLS:
            r1_row(f"i-K0-d{delta:g}-R{R:g}", eg(r1_id("R1i0", delta, R, 1500)), eg(r1_id("R1i0", delta, R, 3000)),
                   GUARDS_R1["i-K0"])
        for st in ("a1", "a2"):
            for R in R1II_WALLS:
                r1_row(f"ii-{st}-d{delta:g}-R{R:g}", eg(r1_id("R1ii", delta, R, 1500, stage=st)),
                       eg(r1_id("R1ii", delta, R, 3000, stage=st)), GUARDS_R1["ii"])
    res["R1"] = tab
    res = polar_words(res, tab, eg, ctl_get, hess_run)
    for norm in ("f", "h", "0"):
        pr_ = {}
        for R in R1I_WALLS:
            a = tab.get(f"i-K{norm}-d0.03-R{R:g}", {}).get("T")
            b = tab.get(f"i-K{norm}-d0.01-R{R:g}", {}).get("T")
            pr_[f"R{R:g}"] = None if (a is None or b is None) else float(np.log(a / b) / np.log(3.0))
        res["regimes"][f"K{norm}"] = pr_
    c17 = (ctl_get or LT.control_result)("C17")
    res["C17"] = c17
    if outfile:
        LT.write_json(outfile, res)
    return res


# ============================================================================= selftest
def selftest():
    rng = np.random.default_rng(5)
    res = {}
    e = 1e-8
    for act in ("i", "ii"):
        cfg = cfg_of(act, 0.03, "f")
        g1 = grid_1d(2.0, 30, 1e-3, "a3" if act == "i" else "a2")
        X = seed_1d(g1, cfg) + 0.001 * rng.normal(size=(g1.N, NVAR)) * g1.free
        V = rng.normal(size=X.shape) * g1.free
        E0, G = energy_1d(X, g1, cfg)
        f = (energy_1d(X + e * V, g1, cfg, False) - energy_1d(X - e * V, g1, cfg, False)) / (2 * e)
        res[f"grad_1d_{act}"] = abs(f - float(np.sum(G * V))) / abs(f)
        pg = Polar(10, 8, 1e-3, 2.0)
        X1 = seed_1d(Grid1D(pg.r, "a1", axis=False), cfg)
        F = sym_field(X1, pg, cfg)
        # the identity: the polar energy of a sector field equals the 1D functional on the same radii
        E1 = energy_1d(X1, Grid1D(pg.r, "a1", axis=False), cfg, False)
        Ep = energy_polar(F, pg, cfg, False)
        res[f"identity_{act}"] = abs(Ep - E1) / abs(E1)
        Fp = F + 0.001 * TM.sym(rng.normal(size=F.shape)) * pg.free[..., None, None]
        if act == "ii":
            Fp[..., 0, 1:] = Fp[..., 1:, 0] = 0.0
        Vf = TM.sym(rng.normal(size=F.shape)) * pg.free[..., None, None]
        if act == "ii":
            Vf[..., 0, 1:] = Vf[..., 1:, 0] = 0.0
        E0, G = energy_polar(Fp, pg, cfg)
        f = (energy_polar(Fp + e * Vf, pg, cfg, False) - energy_polar(Fp - e * Vf, pg, cfg, False)) / (2 * e)
        res[f"grad_polar_{act}"] = abs(f - float(np.sum(G * Vf))) / abs(f)
    # the block forms of action (ii) against the general forms (a field with no time-space entries)
    Mr = TM.sym(rng.normal(size=(50, 4, 4))) * 0.05 + np.diag([8.0, 0.03, 0.0, 1.0])
    Mr[..., 0, 1:] = Mr[..., 1:, 0] = 0.0
    Ar, Br = TM.sym(rng.normal(size=(50, 4, 4))), TM.sym(rng.normal(size=(50, 4, 4)))
    Ar[..., 0, 1:] = Ar[..., 1:, 0] = 0.0
    Br[..., 0, 1:] = Br[..., 1:, 0] = 0.0
    q1, q2 = quartic_ii(Ar, Br), quartic_ii_block(Ar, Br)
    v1, v2 = pot_ii(Mr, 0.03, W_II), pot_ii_block(Mr, 0.03, W_II)
    res["ii_block_forms"] = float(max(np.max(np.abs(q1[0] - q2[0])) / np.max(np.abs(q1[0])),
                                      np.max(np.abs(q1[1] - q2[1])) / np.max(np.abs(q1[1])),
                                      np.max(np.abs(v1[0] - v2[0])) / np.max(np.abs(v1[0])),
                                      np.max(np.abs(v1[1] - v2[1])) / np.max(np.abs(v1[1]))))
    # the frozen block 1D at K = 0: the closed form sits at the bound (toy grid, no solve)
    cfg = cfg_of("i", 0.03, "0")
    g1 = grid_1d(16.0, 1500, 1e-7, "a1")
    res["closed_form_over_bound_1500"] = energy_1d(seed_1d(g1, cfg), g1, cfg, False) / bound(0.03)
    # the decoupling on a field: e0, e3, m03 at the vacuum carry no gradient
    cfg = cfg_of("i", 0.03, "f")
    g1 = grid_1d(2.0, 50, 1e-5, "a3")
    E0, G = energy_1d(seed_1d(g1, cfg), g1, cfg)
    res["slot_gradient_at_vacuum"] = float(np.max(np.abs(G[:, 3:])))
    # the measures on a sector field: S_lambda, Q, Delta_d vanish; D_A reads 0 on itself
    pg = Polar(60, 32, 1e-5, 8.0)
    F = sym_field(closed_X(pg, 0.03, cfg), pg, cfg)
    m = measures(F, pg, cfg)
    m2 = measures(F, pg, cfg, m["A_q"])
    res["S_lambda_sym"] = m["S_lambda"]
    res["Q_sym"] = m["Q"]
    res["D_A_self"] = m2["D_A"]
    # the polar flat projector and the preconditioner on a toy
    pg = Polar(14, 8, 1e-3, 2.0)
    F = sym_field(closed_X(pg, 0.03, cfg), pg, cfg)
    for K, stg in ((TM.SQRT10, "a3"), (0.0, "a1"), (0.0, "a3")):
        fp = polar_flat(F, pg, stg, K)
        v = rng.normal(size=metric_polar(pg, stg).size)
        res[f"polar_proj_after_{stg}_K{K:.0f}"] = fp.max_cos(v - fp.project(v))
    # the derivative (12): integer numbers on a periodic entry, half-integer on an antiperiodic one
    pgd = Polar(4, 32, 1e-3, 2.0)
    Fd = np.zeros((4, 32, 4, 4))
    Fd[..., 1, 1] = np.cos(3 * pgd.phi)
    Fd[..., 1, 3] = Fd[..., 3, 1] = np.cos(2.5 * pgd.phi) + 0.3 * np.sin(11.5 * pgd.phi)
    Bd = phi_deriv(Fd, pgd)
    res["deriv_integer"] = float(np.max(np.abs(Bd[..., 1, 1] + 3 * np.sin(3 * pgd.phi))))
    res["deriv_half_integer"] = float(np.max(np.abs(Bd[..., 1, 3] - (-2.5 * np.sin(2.5 * pgd.phi)
                                                                       + 0.3 * 11.5 * np.cos(11.5 * pgd.phi)))))
    # the assembly with (13) against a dense central-difference Hessian, the deflation (15) against a dense projected
    # solve, the penalty (16) against a dense constrained count at two penalties (toys, not a control's input)
    from scipy.linalg import eigh, null_space
    pgt = Polar(14, 8, 1e-3, 2.0)
    cft = cfg_of("i", 0.02, "f")
    Ft = sym_field(closed_X(pgt, 0.02, cft), pgt, cft)
    obj = PolarObj(pgt, cft, "a1", Ft)
    xt = TM.pack(Ft, pgt, "a1")
    Gt = metric_polar(pgt, "a1")

    def gft(xx):
        return obj.energy_grad(xx)[1]
    Bk, nasm, c9a = assemble_polar(gft, xt, pgt, "a1", Gt, ring_steps(Ft, pgt))
    Hd, gd = dense_from_blocks(Bk)
    perm_all = np.concatenate(list(Bk.perm))
    hk_t = ring_steps(Ft, pgt)
    col_step = np.empty(xt.size)
    for kk in range(len(Bk.perm)):
        col_step[Bk.perm[kk]] = hk_t[kk]
    Hfd = np.empty((xt.size, xt.size))
    for i_ in range(xt.size):
        e_ = np.zeros(xt.size)
        e_[i_] = col_step[i_]
        Hfd[:, i_] = 0.5 * (gft(xt + e_) - gft(xt - e_)) / col_step[i_]
    Hfd = 0.5 * (Hfd + Hfd.T)[np.ix_(perm_all, perm_all)]
    res["assembly_vs_dense"] = float(np.max(np.abs(Hd - Hfd)) / np.max(np.abs(Hfd)))
    s_t = float(np.max(c9a["d_k"]))
    rs_t = RingSpan(ring_vectors(Ft, pgt, "a1", ("nyq", "tw")), list(Bk.g))
    cols = []
    for kk, V in enumerate(ring_vectors(Ft, pgt, "a1", ("nyq", "tw"))):
        mm = V.shape[0]
        for q in range(V.shape[1]):
            v = np.zeros(gd.size)
            v[kk * mm:(kk + 1) * mm] = V[:, q]
            cols.append(v)
    gs_t = np.sqrt(gd)
    Z = null_space((np.column_stack(cols) * gs_t[:, None]).T, rcond=1e-10)
    wz = eigh(Z.T @ (Hd / gs_t[:, None] / gs_t[None, :]) @ Z, eigvals_only=True)
    deflate_blocks(Bk, rs_t, s_t)
    Hdef, _ = dense_from_blocks(Bk)
    wdef = eigh(Hdef, np.diag(gd), eigvals_only=True)
    res["deflation_vs_projected"] = float(np.max(np.abs(wdef[:6] - wz[:6])) / np.max(np.abs(wz)))
    res["deflation_counts_equal"] = all(schur_count(Bk, sg)[0] == int(np.sum(wz < sg))
                                        for sg in (0.0, 0.5 * (wz[1] + wz[2]), 0.5 * (wz[3] + wz[4])))
    pg0, cf0, X0t, _ = toy_line(0.03, 0.0, 24, 8, out=LT.KDIR / "pa" / "selftest_radial_line")
    F0t = sym_field(X0t, pg0, cf0)
    Bn, s0, G0, x0t, ob0 = dense_assembled(F0t, pg0, cf0, "a1", deflate=("nyq",))
    c90 = assemble_polar(lambda xx: ob0.energy_grad(xx)[1], x0t, pg0, "a1", G0, ring_steps(F0t, pg0))[2]
    sig_t = (-2e-3, 0.0, 0.005)
    dense_c, _, _ = constrained_dense_count(F0t, pg0, cf0, "a1", sig_t, Bn)
    pw_c, _ = penalty_counts(F0t, pg0, cf0, "a1", sig_t, PEN_W, Bn, c90["d_k"], G0)
    p10_c, _ = penalty_counts(F0t, pg0, cf0, "a1", sig_t, 10 * PEN_W, Bn, c90["d_k"], G0)
    res["penalty_counts"] = dict(dense=dense_c, w=pw_c, w10=p10_c)
    res["penalty_counts_equal"] = all(pw_c[k] == dense_c[k] and p10_c[k] == dense_c[k] for k in dense_c)
    # the pair rules on synthetic records: every pair of ends has a word
    psC = dict(end="CONVERGED")
    prC = dict(end="CONVERGED")
    pr_words = [dict(word=w_, E=0.99, E_PS=1.0) for w_ in STEADY + BREAKING + ("NOT CONVERGED", "no label")]
    all_pr = all(pr_pair(a_, b_, psC, psC, prC, prC).get("word") for a_ in pr_words for b_ in pr_words)
    labels = ["NO NEGATIVE DIRECTION, CONVERGED", "NEGATIVE ALONG THE TWIST ONLY", "NEGATIVE DIRECTION",
              "NEGATIVE ALONG SOFT DIRECTIONS ONLY", "READER FAILED", "PRODUCTS NOT CONTROLLED", "no label"]

    def phrec(lab, val, dom):
        return dict(end="READ", label=lab, read=dict(floor=-1e-3, N_c=2, span_values=[-1.0]),
                    vectors=[dict(value=val, angular=dict(dominant=dom))])
    all_ph = all(ph_pair(phrec(a_, -1.0, 1.0), phrec(b_, -1.005, 1.0), K).get("word")
                 for a_ in labels for b_ in labels for K in (0.0, TM.SQRT10))
    res["pair_every_word"] = bool(all_pr and all_ph)
    res["pair_examples"] = [pr_pair(dict(word="BREAKS SYMMETRY", E=0.99, E_PS=1.0),
                                    dict(word="BREAKS SYMMETRY", E=0.9901, E_PS=1.0), psC, psC, prC, prC)["word"],
                            pr_pair(dict(word="STAYS SYMMETRIC"), dict(word="STAYS SYMMETRIC"),
                                    dict(end="CAPPED"), psC, prC, prC)["word"],
                            ph_pair(phrec("NEGATIVE DIRECTION", -1.0, 1.0), phrec("NEGATIVE DIRECTION", -1.2, 1.0),
                                    TM.SQRT10)["word"]]
    # the C19 machinery on a coarse closed form (synthetic): the twist leaves D_A at zero
    pg = Polar(80, 32, 1e-5, 8.0)
    Xc = closed_X(pg, 0.03, cfg_of("i", 0.03, "0"))
    cfg0 = cfg_of("i", 0.03, "0")
    F0 = field_at((pg.X, pg.Y), Xc, pg.r, cfg0)
    xb, yb = LT.flow_back(pg.X, pg.Y, c19_velocity("twist"), 0.03)
    F1 = field_at((xb, yb), Xc, pg.r, cfg0)
    A0, _ = area_measure(F0, pg, 0.03)
    A1, _ = area_measure(F1, pg, 0.03)
    res["c19_twist_DA_toy"] = float(np.max(np.abs(A1 / A0 - 1)))
    # the words on synthetic ends
    ps = dict(end="CONVERGED", E=1.0, measures=dict(S_lambda=0.0))
    pr = dict(end="CONVERGED", E=1.0 + 1e-7, params=dict(delta=0.03), measures=dict(S_lambda=1e-9),
              kick=dict(after_kick=dict(S_lambda=1e-3)))
    res["pr_word_sym"] = pr_word(pr, ps)["word"]
    pr["E"] = 1 - 1e-3
    pr["measures"]["S_lambda"] = 1e-3
    res["pr_word_break"] = pr_word(pr, ps)["word"]
    # the amended 1D solver on a toy (delta 0.02, R 2, 120 radii): CONVERGED, v held, u >= 0, two seeds agree
    import shutil
    tdir = LT.KDIR / "pa" / "selftest_radial"
    vals_s = []
    for seed_kind in ("closed", "gauss"):
        shutil.rmtree(tdir, ignore_errors=True)
        ctx = LT.RowCtx("st", tdir, deadline=float("inf"))
        c1 = cfg_of("i", 0.02, "f")
        g1 = grid_1d(2.0, 120, 1e-5, "a3")
        X0 = seed_1d(g1, c1)
        if seed_kind == "gauss":
            X0[1:-1, 1] = 0.01 * (1 - np.exp(-(g1.r[1:-1] / 0.088) ** 2))
        X, st1 = solve_1d(X0, g1, c1, 5000, ctx, "s")
        vals_s.append(energy_1d(X, g1, c1, False))
        res[f"solver_end_{seed_kind}"] = st1["end"]
        res[f"solver_v_held_{seed_kind}"] = float(np.max(np.abs(X[:, 2]))) == 0.0
        res[f"solver_u_nonneg_{seed_kind}"] = bool(np.min(X[:, 1]) >= 0.0)
    res["solver_two_seeds_rel"] = abs(vals_s[1] / vals_s[0] - 1)
    shutil.rmtree(tdir, ignore_errors=True)
    rs = resolved(dict(end="CONVERGED", T=1.0), dict(end="CAPPED", T=1.0))
    res["resolved_names_end"] = rs[2]
    # the words with the guard table (synthetic ends and control results)
    ends = {}
    for delta in (0.03, 0.01):
        for R in R1I_WALLS:
            for n, T in ((1500, 1.0), (3000, 1.00001)):
                ends[r1_id("R1i0", delta, R, n)] = dict(end="CONVERGED", T=T * delta ** 3, T_over_bound=T)
    ctl = {c: dict(met=True) for c in ("C4", "C7", "C8", "C18", "C13-0", "C24", "C15-0", "C16")}
    for c in ("C6-0", "C19", "C21i", "C21ii", "C9p", "C20", "C22", "C26"):
        ctl[c] = dict(met=True, form=AMENDED_FORM)
    ctl["C17"] = dict(met=True, form=AMENDED_FORM, parts_met=dict(a=True, b=True, c=True))

    # synthetic polar ends at K = 0, a1, both delta, G1 and G2: STAYS SYMMETRIC and label 5 on both grids
    def pr0_end(end="CONVERGED", delta=0.03):
        return dict(end=end, E=1.0, params=dict(delta=delta), measures=dict(D_A=0, Q=0, Delta_d=0,
                    crossings_max=[1, 1, 1]), kick=dict(after_kick=dict(D_A=1e-3, Q=1e-3, Delta_d=1e-3)))
    for delta in (0.03, 0.01):
        key = polar_key("i", "a1", delta)
        for sfx in ("", "-G2"):
            ends[f"PS0-{key}{sfx}"] = dict(end="CONVERGED", E=bound(delta) * (1 + 4.8e-5))
            ends[f"PR0-{key}{sfx}"] = dict(pr0_end(delta=delta), E=bound(delta) * (1 + 4.8e-5))
            ends[f"C19-{key}{sfx}"] = dict(end="READ", known_answer_met=True, eps_E=1e-5, f_A=1e-3)
            ends[f"PH0-{key}{sfx}"] = phrec("NO NEGATIVE DIRECTION, CONVERGED", 1.0, 1.0)
    wr = words(None, end_get=ends.get, ctl_get=ctl.get, hess_run=True)
    res["gate_K0_a1"] = wr["gate"]["K0-i-a1-d0.03"]["read"]
    kA = polar_key("i", "a1", 0.03)
    # the auditor's case: PR0 FALLING on G1 with PH0 PRODUCTS NOT CONTROLLED, C17 given as met: no TENSION READ
    ends_f = dict(ends)
    ends_f[f"PR0-{kA}"] = dict(ends[f"PR0-{kA}"], end="FALLING")
    ends_f[f"PH0-{kA}"] = phrec("PRODUCTS NOT CONTROLLED", -1.0, 1.0)
    wf = words(None, end_get=ends_f.get, ctl_get=ctl.get, hess_run=True)
    res["gate_auditor_case"] = wf["gate"]["K0-i-a1-d0.03"]["read"].startswith("the energy")
    res["auditor_case_pairs"] = [wf["PR0"][kA]["word"], wf["PH0"][kA]["word"]]
    # PR0 FALLING alone with PH0 read on both grids: the PH0 pair NOT COMPARED (amendment 2 section V row 1)
    ends_g = dict(ends)
    ends_g[f"PR0-{kA}-G2"] = dict(ends[f"PR0-{kA}-G2"], end="FALLING")
    res["ph_pair_PR_falling"] = ph_pair(ends_g[f"PH0-{kA}"], ends_g[f"PH0-{kA}-G2"], 0.0, ends_g[f"PR0-{kA}"],
                                        ends_g[f"PR0-{kA}-G2"], pr_given=True)["word"]
    wg = words(None, end_get=ends_g.get, ctl_get=ctl.get, hess_run=True)
    res["gate_PR_falling_G2"] = wg["gate"]["K0-i-a1-d0.03"]["read"].startswith("the energy")
    # a unit that did not run (no end file for PH0 on G2) closes the gate and is named
    ends_n = dict(ends)
    ends_n.pop(f"PH0-{kA}-G2")
    wn = words(None, end_get=ends_n.get, ctl_get=ctl.get, hess_run=True)
    rn = wn["gate"]["K0-i-a1-d0.03"]
    res["gate_not_run_named"] = (rn["read"].startswith("the energy") and rn["not_run"] == [f"PH0-{kA}-G2"]
                                 and f"not run: PH0-{kA}-G2" in rn["read"])
    ends_n2 = dict(ends)
    ends_n2[f"C19-{kA}"] = dict(end="NOT RUN")
    rn2 = words(None, end_get=ends_n2.get, ctl_get=ctl.get, hess_run=True)["gate"]["K0-i-a1-d0.03"]
    res["gate_not_run_C19"] = rn2["read"].startswith("the energy") and rn2["not_run"] == [f"C19-{kA}"]
    # an old-form result does not count for the amended instrument
    ctl_o = dict(ctl)
    ctl_o["C21i"] = dict(met=True)
    wo = words(None, end_get=ends.get, ctl_get=ctl_o.get, hess_run=True)
    res["old_form_withholds"] = (wo["PR0"][kA]["word"].startswith("WITHHELD (control C21i:polar")
                                 and wo["gate"]["K0-i-a1-d0.03"]["read"].startswith("the energy")
                                 and LT.control_met("C6:polar", get={"C6": dict(met=True)}.get) is False
                                 and LT.control_met("C6", get={"C6": dict(met=True)}.get) is True)
    # C17 (b) and (c) on the synthetic ends: met when read; not met on FALLING, NOT CONVERGED, PRODUCTS NOT
    # CONTROLLED, READER FAILED or no label
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        c17 = control_C17(td, end_get=ends.get, hess_run=True)["parts_met"]
        res["C17_synthetic_met"] = c17
        c17_cases = {}
        for name, k_, v_ in (("PR0 FALLING", f"PR0-{kA}", dict(ends[f"PR0-{kA}"], end="FALLING")),
                             ("PR0 NOT CONVERGED", f"PR0-{kA}-G2", dict(ends[f"PR0-{kA}"], end="NOT CONVERGED")),
                             ("PH0 PRODUCTS NOT CONTROLLED", f"PH0-{kA}", phrec("PRODUCTS NOT CONTROLLED", -1, 1)),
                             ("PH0 READER FAILED", f"PH0-{kA}-G2", phrec("READER FAILED", -1, 1)),
                             ("PH0 no label", f"PH0-{kA}", phrec("no label", -1, 1)),
                             ("C19 not met (PR0 no label)", f"C19-{kA}", dict(ends[f"C19-{kA}"],
                                                                              known_answer_met=False))):
            e2 = dict(ends)
            e2[k_] = v_
            c17_cases[name] = control_C17(td, end_get=e2.get, hess_run=True)["parts_met"]
        res["C17_cases"] = c17_cases
    res["C17_strict"] = (all(res["C17_synthetic_met"].values())
                         and not c17_cases["PR0 FALLING"]["b"] and not c17_cases["PR0 FALLING"]["c"]
                         and not c17_cases["PR0 NOT CONVERGED"]["b"]
                         and not c17_cases["PH0 PRODUCTS NOT CONTROLLED"]["c"]
                         and not c17_cases["PH0 READER FAILED"]["c"] and not c17_cases["PH0 no label"]["c"]
                         and not c17_cases["C19 not met (PR0 no label)"]["b"])
    # the ruling of the go (Hessian units not run): with C6, C6-0, C19, C21 (i), C24 met and stamped (and the
    # one-dimensional and lattice guards met), synthetic PR and PR0 ends give words, every PH pair prints the
    # sentence, every gate reads closed, and C17 (c) is not read
    ctl_r = {c: dict(met=True) for c in ("C4", "C5", "C7", "C8", "C15", "C15-0", "C16", "C18", "C13", "C13-0", "C24",
                                         "C14")}
    for c in ("C6", "C6-0", "C19", "C21i"):
        ctl_r[c] = dict(met=True, form=AMENDED_FORM)
    ctl_r["C17"] = dict(met=False, form=AMENDED_FORM, parts_met=dict(a=True, b=True, c=None))
    ends_r = dict(ends)
    for action, st, delta, K0 in polar_set():
        key = polar_key(action, st, delta)
        for sfx in ("", "-G2"):
            if K0:
                continue
            ends_r[f"PS-{key}{sfx}"] = dict(end="CONVERGED", E=1.0, measures=dict(S_lambda=0.0))
            ends_r[f"PR-{key}{sfx}"] = dict(end="CONVERGED", E=1.0 + 1e-7, params=dict(delta=delta),
                                            measures=dict(S_lambda=1e-9), kick=dict(after_kick=dict(S_lambda=1e-3)))
        if K0:
            for sfx in ("", "-G2"):
                ends_r[f"PS0-{key}{sfx}"] = dict(end="CONVERGED", E=1.0)
                ends_r[f"PR0-{key}{sfx}"] = pr0_end(delta=delta)
                ends_r[f"C19-{key}{sfx}"] = dict(end="READ", known_answer_met=True, eps_E=1e-5, f_A=1e-3)
                ends_r.pop(f"PH0-{key}{sfx}", None)
    wrr = words(None, end_get=ends_r.get, ctl_get=ctl_r.get)
    prw = [v["word"] for sec in ("PR", "PR0") for v in wrr[sec].values()]
    phw = [v["word"] for sec in ("PH", "PH0") for v in wrr[sec].values()]
    gts = [v["read"] for v in wrr["gate"].values()]
    res["ruling_PR_words"] = sorted(set(prw))
    res["ruling_PR_words_read"] = (len(prw) == 16 and all(w_.startswith("STAYS SYMMETRIC") for w_ in prw))
    res["ruling_PH_sentence"] = len(phw) == 16 and all(w_ == HESS_NOT_RUN for w_ in phw)
    res["ruling_gates_closed"] = (len(gts) == 16 and all(g_.startswith("the energy") and HESS_NOT_RUN in g_
                                                         for g_ in gts))
    with tempfile.TemporaryDirectory() as td:
        c17r = control_C17(td, end_get=ends.get)
    res["ruling_C17_c_not_read"] = (c17r["parts_met"]["c"] is None and c17r["met"] is False
                                    and c17r["parts_met"]["a"] and c17r["parts_met"]["b"])
    # the relax set: no PH, PH0; every dependency inside the set or an R1 unit
    Ur = units("relax")
    ids_r = {u["id"] for u in Ur}
    res["relax_no_PH"] = not any(u["id"].startswith("PH") for u in Ur)
    res["relax_deps_intact"] = all(d_ in ids_r for u in Ur for d_ in u.get("deps", []))
    res["r1_K0_word"] = wr["R1"]["i-K0-d0.03-R8"]["word"]
    ctl2 = dict(ctl)
    ctl2.pop("C8")
    wr2 = words(None, end_get=ends.get, ctl_get=ctl2.get, hess_run=True)
    res["r1_K0_withheld"] = wr2["R1"]["i-K0-d0.03-R8"]["word"]
    res["gate_K0_a1_withheld"] = wr2["gate"]["K0-i-a1-d0.03"]["read"].startswith("the energy")
    c19bad = dict(end="READ", known_answer_met=False, eps_E=1e-5, f_A=1e-3)
    pr0 = dict(end="CONVERGED", E=1.0, params=dict(delta=0.03), measures=dict(D_A=0, Q=0, Delta_d=0,
               crossings_max=[1, 1, 1]), kick=dict(after_kick=dict(D_A=1e-3, Q=1e-3, Delta_d=1e-3)))
    res["pr0_bad_c19"] = pr0_word(pr0, dict(end="CONVERGED", E=1.0), c19bad)["word"]
    U = units()
    ids = [u["id"] for u in U]
    res["units"] = len(U)
    res["units_unique"] = len(set(ids)) == len(ids)
    ok = (all(res[f"grad_1d_{a}"] < 1e-6 for a in ("i", "ii")) and all(res[f"grad_polar_{a}"] < 1e-6
                                                                     for a in ("i", "ii"))
          and all(res[f"identity_{a}"] < 1e-12 for a in ("i", "ii"))
          and abs(res["closed_form_over_bound_1500"] - 1) < 1e-4 and res["slot_gradient_at_vacuum"] < 1e-15
          and res["S_lambda_sym"] < 1e-12 and res["Q_sym"] < 1e-12 and res["D_A_self"] == 0
          and all(v < 1e-10 for k, v in res.items() if k.startswith("polar_proj_after"))
          and res["deriv_integer"] < 1e-12 and res["deriv_half_integer"] < 1e-11
          and res["assembly_vs_dense"] < 1e-6 and res["deflation_vs_projected"] < 1e-9
          and res["deflation_counts_equal"] and res["penalty_counts_equal"] and res["pair_every_word"]
          and res["pair_examples"] == ["BREAKS SYMMETRY (the drop agrees on two grids)", "NOT COMPARED",
                                       "NOT RESOLVED IN THE GRID"]
          and res["c19_twist_DA_toy"] < 1e-12
          and res["ii_block_forms"] < 1e-10 and res["pr_word_sym"] == "STAYS SYMMETRIC" and res["pr_word_break"] == "BREAKS SYMMETRY"
          and res["units_unique"] and res["gate_K0_a1"] == "TENSION READ" and res["r1_K0_word"] == "RESOLVED"
          and res["gate_auditor_case"] and res["ph_pair_PR_falling"] == "NOT COMPARED" and res["gate_PR_falling_G2"]
          and res["gate_not_run_named"] and res["gate_not_run_C19"] and res["old_form_withholds"]
          and res["C17_strict"] and res["relax_no_PH"] and res["relax_deps_intact"]
          and res["ruling_PR_words_read"] and res["ruling_PH_sentence"] and res["ruling_gates_closed"]
          and res["ruling_C17_c_not_read"]
          and res["r1_K0_withheld"] == "WITHHELD (control C8 not met)" and res["gate_K0_a1_withheld"]
          and res["pr0_bad_c19"] == "no label" and res["solver_end_closed"] == "CONVERGED"
          and res["solver_end_gauss"] == "CONVERGED" and res["solver_v_held_closed"] and res["solver_u_nonneg_closed"]
          and res["solver_two_seeds_rel"] < 1e-10 and res["resolved_names_end"] == "3000 CAPPED")
    res["pass"] = bool(ok)
    import shutil
    shutil.rmtree(LT.KDIR / "pa" / "selftest_radial", ignore_errors=True)
    print(json.dumps(LT.jsonable(res), indent=1))
    return ok



# ============================================================================= the part a report: tables, summary, plots
def _parta_controls(LT):
    """the controls of part a as their result files read: met, try, failing input, the deciding numbers."""
    ids = ["C4", "C5", "C6", "C6-0", "C7", "C8", "C9", "C10", "C10-0", "C11", "C12", "C13", "C13-0", "C14", "C15",
           "C15-0", "C16", "C18", "C19", "C21i", "C24", "C17", "C20", "C21ii", "C22", "C25", "C26", "C9p"]
    out = {}
    for cid in ids:
        r = LT.control_result(cid)
        if r is None:
            out[cid] = dict(read="no result file")
            continue
        keep = {k: v for k, v in r.items() if k in ("met", "try", "form", "fail_input", "fail_input_fails", "note",
                                                       "parts_met", "rel_errors", "rel_err", "fail_rel_err",
                                                       "fail_rel_err_polar", "bar", "bars", "coeff", "fail_inputs",
                                                       "T_a1", "T_a3", "rel", "fail_rel", "plan_time", "b_worst",
                                                       "a_rel_err", "fail_T_over_bound", "fail_end", "record",
                                                       "rel_err_linear", "zero_rotation", "fail_reads")}
        out[cid] = keep
    return out


def _r1_detail(RA, LT, words_r):
    """the R1 table per key with both ends: T, T over (4) (or over T_bps on (ii)), end words, iterations."""
    rows = {}
    for key, w in words_r["R1"].items():
        parts = key.split("-")
        if parts[0] == "i":
            norm = parts[1][1:]
            delta = float(parts[2][1:])
            R = float(parts[3][1:])
            ids = [RA.r1_id("R1i0", delta, R, n) if norm == "0" else RA.r1_id("R1i", delta, R, n, norm)
                   for n in (1500, 3000)]
        else:
            st, delta, R = parts[1], float(parts[2][1:]), float(parts[3][1:])
            ids = [RA.r1_id("R1ii", delta, R, n, stage=st) for n in (1500, 3000)]
        ends = [LT.end_of(i) or {} for i in ids]
        rows[key] = dict(word=w["word"], diff=w.get("diff"), not_resolved_because=w.get("not_resolved_because"),
                         ends={i: dict(end=e.get("end"), T=e.get("T"), T_over_bound=e.get("T_over_bound"),
                                       T_over_T_bps=e.get("T_over_T_bps"), iterations=e.get("iterations"),
                                       rho_half=e.get("rho_0.5"))
                               for i, e in zip(ids, ends)})
    return rows


def _lattice_detail(LT):
    """every lattice end of part a: C1 arms, CB, C23, the Hessian rows."""
    out = {}
    for f in sorted(LT.ROWS_DIR.glob("C*/end.json")):
        uid = f.parent.name
        if not (uid.startswith("C1") or uid.startswith("CB") or uid.startswith("C23") or uid.startswith("CH")):
            continue
        e = LT.read_json(f)
        if uid.startswith("CH"):
            vec = e.get("vectors", {})
            low = {s: (v[0] if v else None) for s, v in vec.items()}
            out[uid] = dict(end=e.get("end"), label=e.get("label"), reason=e.get("reason"),
                            source=e.get("source"), grad_G_inv_norm=e.get("grad_G_inv_norm"), phi=e.get("phi"),
                            nu=e.get("nu"), tau=e.get("tau"), converged=e.get("converged"),
                            C9_met=(e.get("products_control") or {}).get("C9_met"),
                            lowest_values={s: (st or {}).get("values", [None])[:4]
                                           for s, st in (e.get("starts") or {}).items()},
                            lowest_vector={s: (None if v is None else dict(value=v.get("value"), cls=v.get("cls"),
                                                                            residual=v.get("residual"),
                                                                            g_dot_v=v.get("g_dot_v")))
                                           for s, v in low.items()})
            continue
        c, ct, a = e.get("core", {}), e.get("continuation", {}), e.get("arm", {})
        out[uid] = dict(end=e.get("end"), E=e.get("E"), E_over_bound=e.get("E_over_bound"),
                        E_over_closed_form=(e["E"] / e["E_closed_form_same_grid"]
                                            if e.get("E_closed_form_same_grid") else None),
                        rel_change=ct.get("rel_change"), core_class=e.get("core_class"),
                        optimizer=e.get("optimizer") or a.get("optimizer"), iterations=a.get("iterations"),
                        arm_verdict=a.get("verdict"), v=c.get("v"), vS=e.get("vS"), walls=c.get("walls"),
                        centroid_r=c.get("centroid_r"), Q=e.get("Q", c.get("Q")),
                        Delta_d=e.get("Delta_d", c.get("Delta_d")), kick=e.get("kick"))
    return out


def _polar_detail(RA, LT, words_r):
    """the polar relaxation ends per key and grid: PS, PR (or PR0), the C19 band, the word per grid, the pair."""
    out = {}
    for action, st, delta, K0 in RA.polar_set():
        key = RA.polar_key(action, st, delta)
        z = "0" if K0 else ""
        rec = dict(pair=words_r["PR0" if K0 else "PR"][key], gate=words_r["gate"][f"{'K0-' if K0 else ''}{key}"])
        for w_ in ("G1", "G2"):
            ps = RA.end_of_polar(f"PS{z}", key, w_) or {}
            pr = RA.end_of_polar(f"PR{z}", key, w_) or {}
            c19 = RA.end_of_polar("C19", key, w_) if K0 else None
            word = (RA.pr0_word(pr, ps, c19) if K0 else RA.pr_word(pr, ps)) if pr else dict(word="NOT RUN")
            m, k = pr.get("measures", {}), (pr.get("kick") or {}).get("after_kick", {})
            rec[w_] = dict(grid=(ps.get("grid") or {}).get("name") or RA.grid_name(K0, st, w_), PS_end=ps.get("end"),
                           E_PS=ps.get("E"), R1_T=ps.get("R1_T"),
                           E_PS_minus_R1_rel=((ps["E"] - ps["R1_T"]) / ps["E"]) if ps.get("R1_T") else None,
                           PR_end=pr.get("end"), E=pr.get("E"),
                           rel=((pr["E"] - pr["E_PS"]) / pr["E_PS"]) if pr.get("E_PS") else None,
                           continuation_rel=(pr.get("continuation") or {}).get("rel_change"),
                           iterations=(pr.get("arm") or {}).get("iterations"),
                           kick_excess=(pr.get("kick") or {}).get("excess_rel"), measures=m, after_kick=k,
                           C19=None if c19 is None else dict(eps_E=c19.get("eps_E"), f_A=c19.get("f_A"),
                                                             maps_D_A=c19.get("maps_D_A"),
                                                             twist_D_A=c19.get("twist_D_A"),
                                                             known_answer_met=c19.get("known_answer_met")),
                           word=word.get("word"), word_reason=word.get("reason"),
                           crossings_max=m.get("crossings_max"), C19_note=word.get("C19_note"))
        out[f"{'K0-' if K0 else ''}{key}"] = rec
    return out


def _history(d, LT, E_end):
    """the energy every 500 iterations of an arm and its continuation: the optimizer records E over a constant scale
    per row (the same for both), recovered from the end energy and the last recorded value."""
    its, fs, base = [], [], 0
    for part in ("arm_state.json", "cont_state.json"):
        if (d / part).exists():
            st = LT.read_json(d / part)
            for ch in st.get("chunks", []):
                its.append(base + ch["done"])
                fs.append(ch["f"])
            base = its[-1] if its else 0
    scale = E_end / fs[-1] if fs else 1.0
    return its, [f * scale for f in fs]


def _formula(K, delta):
    import math
    return math.pi * K * delta ** 2 / math.log(K / delta)


def parta_report(RA, LT, TM, out_json, plots_dir):
    """the summary of part a (the tables of section 4.4 as amended, the comparison of amendment 1 section VI) and its
    plots, from the end files and the control results; the polar part is filled when its units have ended."""
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plots_dir = Path(plots_dir)
    words_r = RA.words(None)
    words_l = LT.words(None)
    r1 = _r1_detail(RA, LT, words_r)
    lat = _lattice_detail(LT)
    # amendment 1 section VI: the exponent per wall (from the words) and the formula at R = 128
    comp = {}
    for norm, K, Kf in (("f", TM.SQRT10, TM.SQRT10), ("h", TM.SQRT10 / 2, TM.SQRT10)):
        for delta in (0.03, 0.01):
            T = r1[f"i-K{norm}-d{delta:g}-R128"]["ends"][RA.r1_id("R1i", delta, 128, 3000, norm)]["T"]
            F = _formula(Kf, delta)
            comp[f"K{norm}-d{delta:g}"] = dict(T_R128=T, formula_at=Kf, formula=F, run_over_formula=T / F)
    comp["formula_exponent_0.03_0.01"] = float(np.log(_formula(TM.SQRT10, 0.03) / _formula(TM.SQRT10, 0.01))
                                               / np.log(3.0))
    summary = dict(
        task="M5.68 part a", note="numbers as the end files and control results read; a read that carries no word "
        "is marked as a print", controls=_parta_controls(LT), R1=r1, exponents=words_r["regimes"],
        comparison_amendment1_VI=comp, lattice_words=words_l["C1"], crossover=words_l["crossover"],
        C23=words_l["C23"], lattice_ends=lat, guards_radial=words_r["guards"], guards_lattice=words_l["guards"],
        polar=dict(per_key=_polar_detail(RA, LT, words_r), PH=words_r["PH"], PH0=words_r["PH0"],
                   C17=LT.control_result("C17"),
                   guard_notes={"C8": "(the named failing input did not fail)",
                                "C13": "(guard not shown able to fail on the stage mask)",
                                "C17 (b)": "(guard not shown able to fail)",
                                "C21 (i)": "(its failing input failed with other numbers than the amendment quotes)"}),
        lattice_guard_notes=dict(C11="not met: withholds every C1 word and every crossover read (section 8, "
                                 "Consumers, row C1 crossover; added by the audit of the record); the ordered tests' "
                                 "words are kept as prints"))
    LT.write_json(out_json, summary)
    plots_dir.mkdir(parents=True, exist_ok=True)
    cols = {"f": "C0", "h": "C1", "0": "C2"}
    lab = {"f": r"$K_\lambda = \sqrt{10}$", "h": r"$\sqrt{10}$ with $\frac{1}{2}$", "0": r"$K_\lambda = 0$"}
    # 1. R1: T over (4) against the wall, action (i); T over T_bps, action (ii)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    for j, delta in enumerate((0.03, 0.01)):
        a = ax[j]
        for norm in ("f", "h", "0"):
            Rs, ys = [], []
            for R in RA.R1I_WALLS:
                rec = r1[f"i-K{norm}-d{delta:g}-R{R:g}"]
                e = rec["ends"][RA.r1_id("R1i0", delta, R, 3000) if norm == "0" else
                                RA.r1_id("R1i", delta, R, 3000, norm)]
                Rs.append(R)
                ys.append(e["T_over_bound"])
            a.plot(Rs, ys, "o-", color=cols[norm], label=lab[norm] + " (RESOLVED at every wall)")
        a.axhline(_formula(TM.SQRT10, delta) / TM.bound4(delta), color="C0", ls=":", lw=1,
                  label="the volume's formula at sqrt(10) (a print)")
        a.axhline(1.0, color="k", lw=0.8, ls="--", label="(4), the bound")
        a.set_xscale("log")
        a.set_yscale("log")
        a.set_xlabel("wall radius R")
        a.set_ylabel("T / (4)")
        a.set_title(f"R1-i, stage a1, delta = {delta:g}", fontsize=9)
        a.legend(fontsize=7)
    a = ax[2]
    for st, mk in (("a1", "o"), ("a2", "s")):
        for delta, ls in ((0.03, "-"), (0.01, "--")):
            for R in RA.R1II_WALLS:
                rec = r1[f"ii-{st}-d{delta:g}-R{R:g}"]
                e = rec["ends"][RA.r1_id("R1ii", delta, R, 3000, stage=st)]
                ok = rec["word"] == "RESOLVED"
                a.plot([R], [e["T_over_T_bps"]], mk, color="C3" if st == "a1" else "C4",
                       mfc=("C3" if st == "a1" else "C4") if ok else "none", ms=7 if delta == 0.03 else 4)
    a.plot([], [], "o", color="C3", label="a1 (hollow: NOT RESOLVED, a 3000-node end NOT CONVERGED; a print)")
    a.plot([], [], "s", color="C4", label="a2 (all RESOLVED)")
    a.set_xscale("log")
    a.set_xlabel("wall radius R (lattice units of M5.32)")
    a.set_ylabel("T / T_bps")
    a.set_title("R1-ii, action (ii); large markers delta 0.03, small 0.01", fontsize=9)
    a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(plots_dir / "m5_68_r1_energy.png", dpi=100)
    plt.close(fig)
    # 2. the exponent p(R)
    fig, a = plt.subplots(figsize=(7, 4.2))
    for norm in ("f", "h", "0"):
        p = words_r["regimes"][f"K{norm}"]
        a.plot(list(RA.R1I_WALLS), [p[f"R{R:g}"] for R in RA.R1I_WALLS], "o-", color=cols[norm], label=lab[norm])
    a.axhline(comp["formula_exponent_0.03_0.01"], color="C0", ls=":", label="the volume's formula, 0.03 to 0.01 "
              "(a print)")
    a.set_xscale("log")
    a.set_xlabel("wall radius R")
    a.set_ylabel("p(R) = ln[T(0.03)/T(0.01)] / ln 3")
    a.set_title("Amendment 1 section VI: the exponent per wall (no word)")
    a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(plots_dir / "m5_68_r1_exponent.png", dpi=100)
    plt.close(fig)
    # 3. the R1 profiles b/b0 at R = 8 (the ends) against the closed form (the seed at K = 0)
    fig, a = plt.subplots(figsize=(7, 4.2))
    for norm in ("f", "h", "0"):
        for delta, ls in ((0.03, "-"), (0.01, "--")):
            uid = RA.r1_id("R1i0", delta, 8, 3000) if norm == "0" else RA.r1_id("R1i", delta, 8, 3000, norm)
            Z = np.load(LT.ROWS_DIR / uid / "profile.npz", allow_pickle=False)
            a.plot(Z["r"], Z["b"] / (delta / 2), ls, color=cols[norm], lw=1.2,
                   label=f"{lab[norm]}, delta {delta:g} (end)")
    for delta, ls in ((0.03, "-"), (0.01, "--")):
        rr = np.logspace(-7, np.log10(8), 400)
        a.plot(rr, TM.closed_form_b(rr, delta) / (delta / 2), ls, color="k", lw=0.6,
               label=f"closed form, delta {delta:g} (the seed)")
    a.set_xscale("log")
    a.set_xlabel("rho")
    a.set_ylabel("b / b0")
    a.set_title("R1-i at R = 8, 3000 nodes: profiles at their ends")
    a.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(plots_dir / "m5_68_r1_profiles.png", dpi=100)
    plt.close(fig)
    # 4. the lattice ladder: every arm's end over (4) against h
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    for j, (kt_, delta) in enumerate((("Kf", 0.03), ("Kf", 0.01), ("K0", 0.03), ("K0", 0.01))):
        a = ax.flat[j]
        pre = "C1-" if kt_ == "Kf" else "C1-0-"
        for arm, mk, col in (("Splain", "o", "C0"), ("Spre", "s", "C1"), ("Skick", "^", "C2"),
                             ("Uplain", "v", "C3"), ("Upre", "D", "C4")):
            for uid, e in lat.items():
                if uid.startswith(f"{pre}d{delta:g}-h") and uid.endswith("-" + arm):
                    h = float(uid.split("-h")[1].split("-")[0])
                    conv = e["end"] == "CONVERGED"
                    a.plot([h], [e["E_over_bound"]], mk, color=col, mfc=col if conv else "none", ms=7)
            a.plot([], [], mk, color=col, label=arm)
        if kt_ == "Kf":
            T2 = LT.end_of(RA.r1_id("R1i", delta, 2, 3000, "f"))["T_over_bound"]
            a.axhline(T2, color="C0", ls=":", label="R1-i at R = 2 over (4)")
        a.axhline(1.0, color="k", ls="--", lw=0.8, label="(4)")
        a.set_xscale("log")
        a.set_yscale("log")
        a.set_xlabel("h")
        a.set_ylabel("E / (4), R_d = 2")
        ws = {k.split("-h")[1]: (f"WITHHELD (C11); the ordered tests, a print: {v['word_unguarded']}"
                                 if v.get("withheld") else v["word"])
              for k, v in words_l["C1"].items() if k.startswith(f"{kt_}-d{delta:g}-")}
        txt = "\n".join(f"h {h}: {w}" for h, w in ws.items())
        a.text(0.02, 0.98, "words:\n" + txt, transform=a.transAxes, va="top", fontsize=6)
        a.set_title(f"{kt_}, delta {delta:g}", fontsize=9)
        a.legend(fontsize=6)
    fig.suptitle("Lattice ends (filled CONVERGED, hollow FALLING); energies against (4) are prints, not tensions")
    fig.tight_layout()
    fig.savefig(plots_dir / "m5_68_lattice_ladder.png", dpi=100)
    plt.close(fig)
    # 5. energy histories of the lowest end at each rung (the ends that decide the words)
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    for j, (kt_, delta) in enumerate((("Kf", 0.03), ("Kf", 0.01), ("K0", 0.03), ("K0", 0.01))):
        a = ax.flat[j]
        for k, w in words_l["C1"].items():
            if not k.startswith(f"{kt_}-d{delta:g}-") or "lowest" not in w:
                continue
            uid = w["lowest"]
            its, fs = _history(LT.ROWS_DIR / uid, LT, lat[uid]["E"])
            a.plot(its, [f / TM.bound4(delta) for f in fs], "-",
                   label=f"{uid} ({lat[uid]['end']}); print: {w.get('word_unguarded', w['word'])}")
        a.set_yscale("log")
        a.set_xlabel("iterations (arm, then the continuation's 1000), every 500")
        a.set_ylabel("E / (4)")
        a.set_title(f"{kt_} delta {delta:g}: the lowest end of each h", fontsize=9)
        a.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(plots_dir / "m5_68_lattice_histories.png", dpi=100)
    plt.close(fig)
    # 6. cross-sections: the seed and the lowest end at two rungs
    fig, ax = plt.subplots(2, 4, figsize=(15, 7.4))
    for j, (kt_, delta, h) in enumerate((("Kf", 0.03, 0.1), ("K0", 0.03, 0.15))):
        w = words_l["C1"][f"{kt_}-d{delta:g}-h{h:g}"]
        uid = w["lowest"]
        p = LT.parse_unit(uid)
        grid, cfg = LT.make_grid_cfg(p)
        MS, MU, _ = LT.seeds_for(p, grid)
        seed = MS if "-S" in uid else MU
        Mend = np.load(LT.ROWS_DIR / uid / "end_field.npy", allow_pickle=False)
        for i, (M, nm) in enumerate(((seed, "seed"), (Mend, "end"))):
            b = TM.half_gap(M) / (delta / 2)
            ang = np.arctan2(M[..., 1, 2], 0.5 * (M[..., 1, 1] - M[..., 2, 2]))
            ext = [grid.x[0], grid.x[-1], grid.x[0], grid.x[-1]]
            im = ax[j, 2 * i].imshow(b.T, origin="lower", extent=ext, cmap="viridis")
            fig.colorbar(im, ax=ax[j, 2 * i], fraction=0.046)
            ax[j, 2 * i].set_title(f"{uid}: b/b0, {nm}", fontsize=7)
            im = ax[j, 2 * i + 1].imshow(ang.T, origin="lower", extent=ext, cmap="twilight")
            fig.colorbar(im, ax=ax[j, 2 * i + 1], fraction=0.046)
            ax[j, 2 * i + 1].set_title(f"2 theta, {nm} ({lat[uid]['walls']} walls at the end)" if nm == "end"
                                       else f"2 theta, {nm}", fontsize=7)
    fig.suptitle("Cross-sections at two rungs (the lowest end of each and its seed); prints, no word")
    fig.tight_layout()
    fig.savefig(plots_dir / "m5_68_lattice_fields.png", dpi=100)
    plt.close(fig)

    # 7. the polar relaxations: energy histories (every 500 iterations) and the asymmetry at the kick and the end
    pk = summary["polar"]["per_key"]
    fig, ax = plt.subplots(2, 3, figsize=(16, 8.4))
    groups = (("sqrt(10), (i)", [k for k in pk if k.startswith("i-")]), ("(ii)", [k for k in pk if k.startswith("ii-")]),
              ("0, (i)", [k for k in pk if k.startswith("K0-")]))
    for j, (nm, keys) in enumerate(groups):
        a, b_ = ax[0, j], ax[1, j]
        for n_, key in enumerate(keys):
            for w_, ls in (("G1", "-"), ("G2", "--")):
                uid = ("PR0-" + key[3:] if key.startswith("K0-") else "PR-" + key) + ("" if w_ == "G1" else "-G2")
                rec = pk[key][w_]
                its, fs = _history(LT.ROWS_DIR / uid, LT, rec["E"])
                its, fs = [0] + its, [1.0 + rec["kick_excess"]] + [f / rec["E_PS"] for f in fs]
                col = f"C{n_ % 10}"
                a.plot(its, fs, ls, color=col, lw=1, label=f"{key} {w_}: {rec['PR_end']}, {rec['word']}")
                meas = "D_A" if key.startswith("K0-") else "S_lambda"
                y = [rec["after_kick"].get(meas), rec["measures"].get(meas)]
                b_.plot([0, 1], y, ls + "o", color=col, lw=1, label=f"{key} {w_}")
        a.set_xlabel("iterations (arm, then the continuation's 1000)")
        a.set_ylabel("E / E_PS (the kicked start at 0)")
        a.set_title(f"PR{'0' if nm.startswith('0') else ''} at {nm}: energy", fontsize=9)
        a.legend(fontsize=5)
        b_.set_yscale("log")
        b_.set_xticks([0, 1])
        b_.set_xticklabels(["after the kick", "at the end"])
        b_.set_ylabel("D_A" if nm.startswith("0") else "S_lambda")
        b_.set_title("the asymmetry measure of the word (not recorded between)", fontsize=9)
        b_.legend(fontsize=5)
    fig.suptitle("Polar relaxations on G1 (solid) and G2 (dashed)")
    fig.tight_layout()
    fig.savefig(plots_dir / "m5_68_polar_histories.png", dpi=100)
    plt.close(fig)
    # 8. cross-sections of polar ends: a symmetric end and ends that left the symmetric line
    sel = (("PR-i-a1-d0.03", "STAYS SYMMETRIC"), ("PR-i-a2-d0.01", "FALLING"), ("PR0-i-a3-d0.03", "FALLING"))
    fig, ax = plt.subplots(3, 3, figsize=(13, 12))
    for j, (uid, tag) in enumerate(sel):
        p = RA.parse_polar(uid)
        cfg, pg = RA.polar_cfg(p["action"], p["delta"], p["K0"], p["grid"])
        F = np.load(LT.ROWS_DIR / uid / "end_field.npy", allow_pickle=False)
        b = TM.half_gap(F) / (p["delta"] / 2)
        Qf = TM.block_coupling(F)
        dev = b - b.mean(axis=1, keepdims=True)
        rmax = 1.0
        nr = int(np.searchsorted(pg.r, rmax)) + 1
        th = np.concatenate([pg.phi, [2 * np.pi]])
        Rg, Tg = np.meshgrid(pg.r[:nr], th, indexing="ij")
        for i, (Z, nm, cm) in enumerate(((b, "b/b0", "viridis"), (dev, "b/b0 less its ring mean", "coolwarm"),
                                         (Qf, "Q (pair-to-time and director coupling)", "magma"))):
            Zc = np.concatenate([Z[:nr], Z[:nr, :1]], axis=1)
            im = ax[j, i].pcolormesh(Rg * np.cos(Tg), Rg * np.sin(Tg), Zc, cmap=cm, shading="auto")
            fig.colorbar(im, ax=ax[j, i], fraction=0.046)
            ax[j, i].set_aspect("equal")
            ax[j, i].set_title(f"{uid} ({tag}): {nm}", fontsize=7)
    fig.suptitle("Polar ends inside rho = 1 (co-rotating field); prints, the words are in the tables")
    fig.tight_layout()
    fig.savefig(plots_dir / "m5_68_polar_fields.png", dpi=100)
    plt.close(fig)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list-rows", action="store_true")
    ap.add_argument("--polar-set", default="all", choices=["all", "relax"])
    ap.add_argument("--row")
    ap.add_argument("--timing")
    ap.add_argument("--control")
    ap.add_argument("--try", dest="try_n", type=int, default=1)
    ap.add_argument("--words", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--report-parta", action="store_true")
    a = ap.parse_args()
    if a.out and not Path(a.out).is_absolute():
        a.out = str((HERE / a.out).resolve())
    if a.list_rows:
        print(json.dumps(units(a.polar_set)))
    elif a.row:
        out = a.out or str(ROWS_DIR / a.row)
        try:
            run_row(a.row, out)
        except Exception as e:  # noqa: BLE001
            import traceback
            LT.write_json(Path(out) / "end.json", dict(id=a.row, end="ABNORMAL", reason=repr(e),
                                                       traceback=traceback.format_exc()))
            raise
    elif a.timing:
        timing(a.timing, a.out)
    elif a.control:
        if a.control not in CONTROLS:
            sys.exit(f"control {a.control} is not in this file")
        t0 = time.time()
        d = CONTROLS[a.control](a.out, a.try_n)
        print(json.dumps(dict(id=d["id"], met=d["met"], fail_input_fails=d["fail_input_fails"],
                              wall_s=round(time.time() - t0, 1))))
    elif a.words:
        words(a.out)
    elif a.selftest:
        sys.exit(0 if selftest() else 1)
    elif a.report_parta:
        parta_report(sys.modules[__name__], LT, TM, a.out or str(HERE.parent / "data" / "m5_68_parta.json"),
                     HERE.parent / "plots")
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
