"""M5.70, the Hessian read IH2 (m5_70_amendment_2.md, sections I to XIII; m5_70_task_details.md, TASK PLANNING
sections 0, 1, 2, 4 and 5): the second variation of the discrete functional IE-G at the straight 1/2 line of action
(1') under the reading A2, per co-rotating number, counted by inertia on a fixed ladder on five radial grids.

EQUATIONS FIRST
---------------
Action (1'), kappa = H = 1, g = 3, d = (0, delta, 1, g):
    E = int d^2x [ kappa sum_{i<j} ||[d_i M, d_j M]||_F^2 + K F_A2 + H sum_a (lambda_(a)(M) - d_(a))^2 ].
Reading A2 (18), with w(Delta) = Delta^4 / (Delta^4 + eps^4) (17):
    F_A2 = sum_{P in {(1,2),(3,4)}} [ (1/2)|grad(lambda_P1 + lambda_P2)|^2 + Delta_P^2 |grad(Delta_P^2)|^2 / (8 (Delta_P^4 + eps^4)) ].
The sector (5): M(rho, phi) = U(phi/2) Mt(rho) U(phi/2)^T; a field uniform along the line is carried in the co-rotating
frame by its ten entries (s, u, v, e0, e3, m03; a13, a23, a01, a02): the pair block s I + u sz + v sx, the time slot
g + e0, the director slot 1 + e3, the (time, director) entry m03, the pair-to-director entries a13, a23 and the
pair-to-time entries a01, a02. The density depends on (Mt, d_rho Mt, D_phi Mt / rho), D_phi = d_phi + (1/2)[J, .].
IE-G (25): IE's functional with the pin at the six Gauss points of each segment,
    P_G = H sum_{k,q} w_kq sum_a ( lambda_(a)((1 - t_q) Mt_k + t_q Mt_{k+1}) - d_(a) )^2 ,
equal to IE's nodal pin P_IE on the sector (u >= 0, v = m03 = 0, no crossing inside an element).
The local Hessian h (30 x 30) of the density in (Mt, d_rho Mt, D_phi Mt / rho) at each Gauss point, exact, by
hyper-dual numbers in their multivariate form (value, gradient, Hessian: the e1 e2 part of every pair of directions at
once), in the weak cluster's own basis: the 4 x 4 is brought by one plane rotation exp(X) between the weak cluster
(the pair plane) and the strong pair (time, director) to block form, X = [[0, -Y^T], [Y, 0]], S0 Y - Y W0 = -B (B the
weak-strong block, zero at a sector background, so the rotation is exact to second order); no rotation inside the
weak cluster. In that basis W = c + q.sigma: the pin uses c -+ |q|, A2 uses Delta^2 = 4|q|^2 and
grad(Delta^2) = 8 q.p (p the traceless part of the projected derivative), so that
    (1/2) w |grad Delta|^2 = 32 |q|^2 (q.p)^2 / (16 |q|^4 + eps^4)   (no division by |q|).
The second variation (20): a perturbation of number n (nu for the four antiperiodic entries) dMt = Re[Z(rho) e^{i n phi}],
    Y = ( Z, Z', (i n Z + (1/2)[J, Z]) / rho ),   z^H H_n z = pi int rho d rho Y^H h Y   (2 pi and real Z at n = 0),
and G_n the lumped area weight times pi (2 pi at n = 0) times the Frobenius weight of each entry.
The count (26): N(sigma) = sum_k nu_-(Sigma_k), Sigma_0 = A_00, Sigma_k = A_kk - A_{k,k-1} Sigma_{k-1}^{-1} A_{k-1,k},
    A = S (H_n - sigma G_n) S, S = diag(|H_n|_ii + |sigma| (G_n)_ii)^{-1/2}   (counts printed in real directions).
The words (27): NEGATIVE: exists i >= 2, c >= 1, c0 >= 0 with (N_g(sigma_{i-1}), N_g(sigma_i)) = (c0, c0 + c) on every
grid g; NO VALUE BELOW sigma_j: N_g(sigma_j) = 0 on every g, j largest; NOT RESOLVED otherwise.
The band count (28): B_g(n) = N_g(1e-6) - N_g(-1e-6).
The numbering rule (29): mu = mu_C +- e, e = |mu_C - mu_B| + |mu_C - mu_C'|, numbered when e <= 0.1 |mu_C|;
    f_core = sum_{rho_k <= rho_0.9} sum_e G_ke |z_ke|^2 / sum_k sum_e G_ke |z_ke|^2, f_E alike over the entries E.

EQUATION-TO-CODE MAP
--------------------
    (18), (25), the density and its exact 30 x 30 Hessian         _dens_jet (the jets _jmul, _jfun, _jacc)
    the local Hessians of one background                          _hset, local_hessians
    the assembly (20) per block, the axis and the wall           _assemble, block_matrices, axis_basis
    the count (26), the Jacobi scaling, the singular flag        _count
    values by bisection, the inverse iteration, (29) contents    values_block, _solve, vector_content
    the continuation of section IV                               continue_end (generic driver: continuation)
    the words (27), the sentences, readouts 1 to 4, C-24         unit_word, sentence, words_from_ends
    the controls C-21 to C-28                                    control_C21 ... control_C28
    the second, independent evaluation of the local Hessian       HD, dens_projector (selftest only)

MODES
-----
    python3 -I m5_70_hessian.py --selftest
    python3 -I m5_70_hessian.py --list-items
    python3 -I m5_70_hessian.py --solve ID --out ../checkpoints/m5_70/run_h/solves/ID
    python3 -I m5_70_hessian.py --background ID --out ../checkpoints/m5_70/run_h/backgrounds/ID [--no-values]
    python3 -I m5_70_hessian.py --control C-21|C-22|C-23|C-25|C-27|C-28|S-25d --out ../checkpoints/m5_70/run_h/controls/ID [--try N]
    (S-25d: a supplementary check under its own name, not a control of the plan)
    python3 -I m5_70_hessian.py --words --out ../checkpoints/m5_70/run_h/words
    python3 -I m5_70_hessian.py --timing --out ../checkpoints/m5_70/run_h/timing   (the launcher runs it)
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

import sys  # noqa: E402
import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402

# caches, bytecode and temporary files under the run folder (never beside the tracked scripts or in the system temp)
_HERE0 = Path(__file__).resolve().parent
if _HERE0.parent.name == "scripts_frozen":
    _RUNDIR = _HERE0.parent.parent
elif _HERE0.name == "scripts_at_launch":
    _RUNDIR = _HERE0.parent
else:
    _RUNDIR = _HERE0.parent / "checkpoints" / "m5_70" / "run_h"
os.environ.setdefault("NUMBA_CACHE_DIR", str(_RUNDIR / "cache" / "numba"))
sys.pycache_prefix = str(_RUNDIR / "cache" / "pycache")
(_RUNDIR / "cache" / "tmp").mkdir(parents=True, exist_ok=True)
os.environ["TMPDIR"] = str(_RUNDIR / "cache" / "tmp")
tempfile.tempdir = str(_RUNDIR / "cache" / "tmp")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import signal  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402

import numpy as np  # noqa: E402
from numba import njit  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m5_68_terms as TM  # noqa: E402
import m5_68_lattice as LT  # noqa: E402
import m5_68_radial as RAD  # noqa: E402
import m5_70_radial as RD  # noqa: E402

KDIR = _RUNDIR


def _sha_self():
    h = hashlib.sha256()
    with open(Path(__file__).resolve(), "rb") as f:
        h.update(f.read())
    return h.hexdigest()


SCRIPT_SHA = _sha_self()


def frozen_identity(folder):
    """the identity of a frozen set: the sha256 of its manifest (every file of the folder with its own sha256), after
    every file is checked against the manifest; None when the folder is not a frozen set or a file differs"""
    folder = Path(folder)
    f = folder / "hashes.json"
    if not f.exists():
        return None
    hs = json.loads(f.read_text())["hashes"]
    for name, h in hs.items():
        g = folder / name
        if not g.exists() or hashlib.sha256(g.read_bytes()).hexdigest() != h:
            return None
    if any(x.name not in hs for x in folder.glob("*.py")):
        return None
    return hashlib.sha256(json.dumps(sorted(hs.items())).encode()).hexdigest()


RUN_IDENTITY = frozen_identity(HERE) if HERE.parent.name == "scripts_frozen" else None
VIA = os.environ.get("M570H_VIA")


def stamp(d):
    """the identity of the code that produced a record, and how it was started"""
    d["script_sha256"] = SCRIPT_SHA
    d["identity"] = RUN_IDENTITY
    d["via"] = VIA
    return d
ROWS = HERE.parent / "checkpoints" / "m5_70" / "run" / "rows"
GX6, GW6 = RAD.GX6.copy(), RAD.GW6.copy()

# the five grids (section IV): name -> (radii, inner cut); nodes = radii + 1 (the axis node)
GRIDS5 = {"A": (750, 1e-7), "B": (1500, 1e-7), "C": (3000, 1e-7), "Bp": (1121, 1e-5), "Cp": (2241, 1e-5)}
GRID_ORDER = ("A", "B", "C", "Bp", "Cp")
WALL = 8.0
WALLS_RO = (2.0, 32.0, 128.0, 471.0)          # the wall readout's stored ends (8 is the H units' own)
# the ladder (section IV): negative rungs -1e3 ... -1e-6 at 1 and 3 per decade (19), positive 1e-6 ... 1e-1 (6)
NEG = [-1e3, -3e2, -1e2, -3e1, -1e1, -3.0, -1.0, -3e-1, -1e-1, -3e-2, -1e-2, -3e-3, -1e-3, -3e-4, -1e-4, -3e-5,
       -1e-5, -3e-6, -1e-6]
POS = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
LADDER = NEG + POS
VAL_RTOL = 1e-9          # values to 1e-9 of the value (section IV)
VAL_MAXC = 61            # at most 61 counts per value
EPS4 = 4.0 * np.finfo(float).eps

# the ten entries: 0 s, 1 u, 2 v, 3 e0, 4 e3, 5 m03 (periodic); 6 a13, 7 a23, 8 a01, 9 a02 (antiperiodic)
ENT_NAMES = ("s", "u", "v", "e0", "e3", "m03", "a13", "a23", "a01", "a02")
FRO = np.array([2.0, 2.0, 2.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 2.0])   # ||dM||_F^2 per unit amplitude of each entry
PERIODIC = (0, 1, 2, 3, 4, 5)
ANTI = (6, 7, 8, 9)


def kc_matrix(winding=1.0, anti=1.0):
    """(1/2)[J, .] on the ten entries: (u, v) -> (-v, u); (a13, a23) -> (-a23, a13)/2; (a01, a02) -> (-a02, a01)/2.
    winding = 0 drops it (the vacuum with no winding, C-25 (c)); anti = 0 drops it on the antiperiodic entries only
    (C-25 (f)'s failing input)."""
    K = np.zeros((10, 10))
    K[1, 2], K[2, 1] = -1.0, 1.0
    K[6, 7], K[7, 6] = -0.5 * anti, 0.5 * anti
    K[8, 9], K[9, 8] = -0.5 * anti, 0.5 * anti
    return winding * K


# the 26 blocks per key: (id, entries, number, complex)
def block_list():
    out = [("n0v", (2,), 0.0, False), ("n0r", (0, 1, 3, 4, 5), 0.0, False)]
    out += [(f"n{n}", PERIODIC, float(n), True) for n in range(1, 13)]
    out += [(f"h{2 * k + 1}", ANTI, k + 0.5, True) for k in range(12)]
    return out


BLOCKS = block_list()
BLOCK_IDS = [b[0] for b in BLOCKS]


def block_label(bid):
    if bid == "n0v":
        return "number 0, the twist parity block"
    if bid == "n0r":
        return "number 0, the rest"
    if bid.startswith("n"):
        return f"number {bid[1:]}"
    return f"number {int(bid[1:])}/2"


def is_half(bid):
    return bid.startswith("h")


# ============================================================================= jets (multivariate hyper-dual numbers)
# A jet is one row of the work array J: J[o, 0] the value, J[o, 1:1+m] the gradient, J[o, 1+m:1+m+m*m] the Hessian
# (order 2 only). Every operation is exact arithmetic on the truncated Taylor polynomial: no step, no difference.
@njit(cache=True)
def _jzero(J, o):
    for i in range(J.shape[1]):
        J[o, i] = 0.0


@njit(cache=True)
def _jzrows(J, o, k):
    for r in range(o, o + k):
        for i in range(J.shape[1]):
            J[r, i] = 0.0


@njit(cache=True)
def _jcopy(J, o, a):
    for i in range(J.shape[1]):
        J[o, i] = J[a, i]


@njit(cache=True)
def _jaxpy(J, o, c, a):
    """o += c a"""
    for i in range(J.shape[1]):
        J[o, i] += c * J[a, i]


@njit(cache=True)
def _jmuladd(J, o, a, b, c, m, order):
    """o += c a b (full product; o distinct from a and b)"""
    va = J[a, 0]
    vb = J[b, 0]
    J[o, 0] += c * va * vb
    for i in range(m):
        J[o, 1 + i] += c * (va * J[b, 1 + i] + vb * J[a, 1 + i])
    if order == 2:
        base = 1 + m
        for i in range(m):
            gai = J[a, 1 + i]
            gbi = J[b, 1 + i]
            for j in range(m):
                J[o, base + i * m + j] += c * (va * J[b, base + i * m + j] + vb * J[a, base + i * m + j]
                                               + gai * J[b, 1 + j] + gbi * J[a, 1 + j])


@njit(cache=True)
def _jmul(J, o, a, b, m, order):
    _jzero(J, o)
    _jmuladd(J, o, a, b, 1.0, m, order)


@njit(cache=True)
def _jfun(J, o, a, f0, f1, f2, m, order):
    """o = f(a) with f(v) = f0, f'(v) = f1, f''(v) = f2 (o distinct from a)"""
    J[o, 0] = f0
    for i in range(m):
        J[o, 1 + i] = f1 * J[a, 1 + i]
    if order == 2:
        base = 1 + m
        for i in range(m):
            gi = J[a, 1 + i]
            for j in range(m):
                J[o, base + i * m + j] = f1 * J[a, base + i * m + j] + f2 * gi * J[a, 1 + j]


@njit(cache=True)
def _jacc(J, o, a, b, c, m, order, supp, ns):
    """o += c a b for a and b of value zero whose gradients live on the indices supp[:ns] (only the Hessian moves)"""
    if order != 2:
        return
    base = 1 + m
    for ii in range(ns):
        i = supp[ii]
        gai = J[a, 1 + i]
        gbi = J[b, 1 + i]
        for jj in range(ns):
            j = supp[jj]
            J[o, base + i * m + j] += c * (gai * J[b, 1 + j] + gbi * J[a, 1 + j])


@njit(cache=True)
def _jsqrt(J, o, a, m, order):
    v = J[a, 0]
    sv = np.sqrt(v)
    _jfun(J, o, a, sv, 0.5 / sv, -0.25 / (v * sv), m, order)


@njit(cache=True)
def _jinv(J, o, a, m, order):
    v = J[a, 0]
    _jfun(J, o, a, 1.0 / v, -1.0 / (v * v), 2.0 / (v * v * v), m, order)


# slots of the work array used by _dens_jet
_IN = 7              # 30 inputs: x (10), d_rho (10), D_phi / rho (10)
_NJ = 160            # work rows


@njit(cache=True)
def _dens_jet(J, vin, sel, m, order, prm, iv, supp, ns, Linv):
    """the density of (1') with the pin at the point (IE-G's density) and its exact derivatives in the inputs vin
    (x, d_rho x, D_phi x / rho; ten entries each) whose derivative index sel[i] >= 0. Writes J[0] = the quartic,
    J[1] = K F_A2, J[2] = H pin, J[3..6] = the ordered eigenvalues lambda_(1..4). prm = (kappa, H, K, eps^4, t0, d1,
    d2, d3, d4); iv[0]: the pair-difference term in the form (18) (0), unweighted (1, C-25 (c)'s failing input) or
    written through Delta = 2|q| with a division by |q| (2, C-25 (d)'s failing input). Returns 0, or -1 when the
    point is not a sector background (a weak-strong entry with a nonzero value), where the one rotation would not be
    exact."""
    kappa, Hp, K, eps4, t0 = prm[0], prm[1], prm[2], prm[3], prm[4]
    L = J.shape[1]
    for o in range(_IN + 30):
        for i in range(L):
            J[o, i] = 0.0
    for i in range(30):
        J[_IN + i, 0] = vin[i]
        if sel[i] >= 0:
            J[_IN + i, 1 + sel[i]] = 1.0
    # sector check: the weak-strong entries of x, d_rho x and D_phi x / rho at zero
    for blk in range(3):
        for e in range(6, 10):
            if vin[10 * blk + e] != 0.0:
                return -1
    X = _IN
    A = _IN + 10
    P = _IN + 20
    s = 40   # next free slot
    # ---- the blocks of x: W = c + q.sigma (pair plane), S = cS + r.sigma (time, director), B (strong x weak)
    cS = s
    rz = s + 1
    rx = s + 2
    _jzrows(J, s, 3)
    s += 3
    J[cS, 0] = 0.5 * (t0 + 1.0)
    _jaxpy(J, cS, 0.5, X + 3)
    _jaxpy(J, cS, 0.5, X + 4)
    J[rz, 0] = 0.5 * (t0 - 1.0)
    _jaxpy(J, rz, 0.5, X + 3)
    _jaxpy(J, rz, -0.5, X + 4)
    _jcopy(J, rx, X + 5)
    # B[k][l]: k = time (0), director (1); l = pair 1 (0), pair 2 (1): B00 = a01, B01 = a02, B10 = a13, B11 = a23
    Bx = np.empty(4, np.int64)
    Bx[0], Bx[1], Bx[2], Bx[3] = X + 8, X + 9, X + 6, X + 7
    # ---- Y from S0 Y - Y W0 = -B (values; Linv given by the caller, built from W0 and S0)
    Ys = s
    _jzrows(J, s, 4)
    s += 4
    for rr in range(4):
        for cc in range(4):
            _jaxpy(J, Ys + rr, -Linv[rr, cc], Bx[cc])
    # ---- the rotated weak block: W' = W + (B^T Y + Y^T B) / 2, kept as (c, qz, qx)
    cP = s
    zP = s + 1
    xP = s + 2
    _jzrows(J, s, 3)
    s += 3
    _jcopy(J, cP, X + 0)
    _jcopy(J, zP, X + 1)
    _jcopy(J, xP, X + 2)
    for k in range(2):
        b0_ = Bx[2 * k + 0]
        b1_ = Bx[2 * k + 1]
        y0_ = Ys + 2 * k + 0
        y1_ = Ys + 2 * k + 1
        # dW00 = sum_k B_k0 Y_k0, dW11 = sum_k B_k1 Y_k1, dW01 = (sum_k B_k0 Y_k1 + Y_k0 B_k1) / 2
        _jacc(J, cP, b0_, y0_, 0.5, m, order, supp, ns)
        _jacc(J, zP, b0_, y0_, 0.5, m, order, supp, ns)
        _jacc(J, cP, b1_, y1_, 0.5, m, order, supp, ns)
        _jacc(J, zP, b1_, y1_, -0.5, m, order, supp, ns)
        _jacc(J, xP, b0_, y1_, 0.5, m, order, supp, ns)
        _jacc(J, xP, y0_, b1_, 0.5, m, order, supp, ns)
    # ---- the rotated strong block: S' = S - (B Y^T + Y B^T) / 2
    cSP = s
    zSP = s + 1
    xSP = s + 2
    _jzrows(J, s, 3)
    s += 3
    _jcopy(J, cSP, cS)
    _jcopy(J, zSP, rz)
    _jcopy(J, xSP, rx)
    for ll in range(2):
        b0_ = Bx[0 + ll]
        b1_ = Bx[2 + ll]
        y0_ = Ys + 0 + ll
        y1_ = Ys + 2 + ll
        # dS00 = -sum_l B_0l Y_0l, dS11 = -sum_l B_1l Y_1l, dS01 = -(sum_l B_0l Y_1l + Y_0l B_1l) / 2
        _jacc(J, cSP, b0_, y0_, -0.5, m, order, supp, ns)
        _jacc(J, zSP, b0_, y0_, -0.5, m, order, supp, ns)
        _jacc(J, cSP, b1_, y1_, -0.5, m, order, supp, ns)
        _jacc(J, zSP, b1_, y1_, 0.5, m, order, supp, ns)
        _jacc(J, xSP, b0_, y1_, -0.5, m, order, supp, ns)
        _jacc(J, xSP, y0_, b1_, -0.5, m, order, supp, ns)
    # ---- the derivative matrices D in {d_rho Mt, D_phi Mt / rho} projected on the rotated blocks
    d0P = np.empty(2, np.int64)
    pzP = np.empty(2, np.int64)
    pxP = np.empty(2, np.int64)
    dcP = np.empty(2, np.int64)
    dzP = np.empty(2, np.int64)
    dxP = np.empty(2, np.int64)
    Dw0 = np.zeros((2, 2))
    Do0 = np.zeros((2, 2))
    Dx = np.empty(4, np.int64)
    for which in range(2):
        D = A if which == 0 else P
        Dx[0], Dx[1], Dx[2], Dx[3] = D + 8, D + 9, D + 6, D + 7      # D_ow[k][l] like B
        Dw0[0, 0] = J[D + 0, 0] + J[D + 1, 0]
        Dw0[1, 1] = J[D + 0, 0] - J[D + 1, 0]
        Dw0[0, 1] = J[D + 2, 0]
        Dw0[1, 0] = J[D + 2, 0]
        Do0[0, 0] = J[D + 3, 0]
        Do0[1, 1] = J[D + 4, 0]
        Do0[0, 1] = J[D + 5, 0]
        Do0[1, 0] = J[D + 5, 0]
        d0 = s
        pz = s + 1
        px = s + 2
        dc = s + 3
        dz = s + 4
        dx = s + 5
        _jzrows(J, s, 6)
        s += 6
        d0P[which], pzP[which], pxP[which] = d0, pz, px
        dcP[which], dzP[which], dxP[which] = dc, dz, dx
        _jcopy(J, d0, D + 0)
        _jcopy(J, pz, D + 1)
        _jcopy(J, px, D + 2)
        _jaxpy(J, dc, 0.5, D + 3)
        _jaxpy(J, dc, 0.5, D + 4)
        _jaxpy(J, dz, 0.5, D + 3)
        _jaxpy(J, dz, -0.5, D + 4)
        _jcopy(J, dx, D + 5)
        # entries (i, j) in {(0,0), (1,1), (0,1)} -> weights on (c, z, x): (1/2, 1/2, 0), (1/2, -1/2, 0), (0, 0, 1)
        for ent in range(3):
            if ent == 0:
                i, j, wc, wz, wx = 0, 0, 0.5, 0.5, 0.0
            elif ent == 1:
                i, j, wc, wz, wx = 1, 1, 0.5, -0.5, 0.0
            else:
                i, j, wc, wz, wx = 0, 1, 0.0, 0.0, 1.0
            # weak: dD_ww = D_ow^T Y + Y^T D_ow + Y^T Do0 Y - (Dw0 Y^T Y + Y^T Y Dw0) / 2
            for k in range(2):
                for (tgt, wt) in ((d0, wc), (pz, wz), (px, wx)):
                    if wt != 0.0:
                        _jacc(J, tgt, Dx[2 * k + i], Ys + 2 * k + j, wt, m, order, supp, ns)
                        _jacc(J, tgt, Ys + 2 * k + i, Dx[2 * k + j], wt, m, order, supp, ns)
            for k in range(2):
                for l2 in range(2):
                    for (tgt, wt) in ((d0, wc), (pz, wz), (px, wx)):
                        if wt != 0.0:
                            if Do0[k, l2] != 0.0:
                                _jacc(J, tgt, Ys + 2 * k + i, Ys + 2 * l2 + j, wt * Do0[k, l2], m, order, supp, ns)
                            if Dw0[i, l2] != 0.0:
                                _jacc(J, tgt, Ys + 2 * k + l2, Ys + 2 * k + j, -0.5 * wt * Dw0[i, l2], m, order,
                                      supp, ns)
                            if Dw0[l2, j] != 0.0:
                                _jacc(J, tgt, Ys + 2 * k + i, Ys + 2 * k + l2, -0.5 * wt * Dw0[l2, j], m, order,
                                      supp, ns)
            # strong: dD_oo = -D_ow Y^T - Y D_ow^T + Y Dw0 Y^T - (Do0 Y Y^T + Y Y^T Do0) / 2
            for k in range(2):
                for (tgt, wt) in ((dc, wc), (dz, wz), (dx, wx)):
                    if wt != 0.0:
                        _jacc(J, tgt, Dx[2 * i + k], Ys + 2 * j + k, -wt, m, order, supp, ns)
                        _jacc(J, tgt, Ys + 2 * i + k, Dx[2 * j + k], -wt, m, order, supp, ns)
            for k in range(2):
                for l2 in range(2):
                    for (tgt, wt) in ((dc, wc), (dz, wz), (dx, wx)):
                        if wt != 0.0:
                            if Dw0[k, l2] != 0.0:
                                _jacc(J, tgt, Ys + 2 * i + k, Ys + 2 * j + l2, wt * Dw0[k, l2], m, order, supp, ns)
                            if Do0[i, l2] != 0.0:
                                _jacc(J, tgt, Ys + 2 * l2 + k, Ys + 2 * j + k, -0.5 * wt * Do0[i, l2], m, order,
                                      supp, ns)
                            if Do0[l2, j] != 0.0:
                                _jacc(J, tgt, Ys + 2 * i + k, Ys + 2 * l2 + k, -0.5 * wt * Do0[l2, j], m, order,
                                      supp, ns)
    # ---- the invariants of the two clusters
    qq = s
    qn = s + 1
    rr2 = s + 2
    rn = s + 3
    _jzrows(J, s, 4)
    s += 4
    _jmul(J, qq, zP, zP, m, order)
    _jmuladd(J, qq, xP, xP, 1.0, m, order)
    _jsqrt(J, qn, qq, m, order)
    _jmul(J, rr2, zSP, zSP, m, order)
    _jmuladd(J, rr2, xSP, xSP, 1.0, m, order)
    _jsqrt(J, rn, rr2, m, order)
    # ---- the eigenvalues: c' -+ |q|, cS' -+ |r|
    _jcopy(J, 3, cP)
    _jaxpy(J, 3, -1.0, qn)
    _jcopy(J, 4, cP)
    _jaxpy(J, 4, 1.0, qn)
    _jcopy(J, 5, cSP)
    _jaxpy(J, 5, -1.0, rn)
    _jcopy(J, 6, cSP)
    _jaxpy(J, 6, 1.0, rn)
    # ---- the pin at the point
    t = s
    _jzrows(J, s, 1)
    s += 1
    for a in range(4):
        _jzero(J, t)
        _jcopy(J, t, 3 + a)
        J[t, 0] -= prm[5 + a]
        _jmuladd(J, 2, t, t, Hp, m, order)
    # ---- A2 (18)
    if K != 0.0:
        for clus in range(2):
            qq_ = qq if clus == 0 else rr2
            qn_ = qn if clus == 0 else rn
            zz = zP if clus == 0 else zSP
            xx = xP if clus == 0 else xSP
            ssum = s
            _jzrows(J, s, 1)
            s += 1
            _jzero(J, ssum)
            for which in range(2):
                tr = d0P[which] if clus == 0 else dcP[which]
                pzz = pzP[which] if clus == 0 else dzP[which]
                pxx = pxP[which] if clus == 0 else dxP[which]
                # (1/2)|grad(lambda_P1 + lambda_P2)|^2 = 2 (d0)^2
                _jmuladd(J, 1, tr, tr, 2.0 * K, m, order)
                qp = s
                _jzrows(J, s, 1)
                s += 1
                _jmul(J, qp, zz, pzz, m, order)
                _jmuladd(J, qp, xx, pxx, 1.0, m, order)
                if iv[0] == 2:
                    # C-25 (d)'s failing input: grad Delta = 2 q.p / |q|, a division by |q|
                    inv = s
                    gD = s + 1
                    _jzrows(J, s, 2)
                    s += 2
                    _jinv(J, inv, qn_, m, order)
                    _jmul(J, gD, qp, inv, m, order)
                    _jmuladd(J, ssum, gD, gD, 4.0, m, order)
                else:
                    _jmuladd(J, ssum, qp, qp, 1.0, m, order)
            if iv[0] == 0:
                # 32 |q|^2 S / (16 |q|^4 + eps^4)
                q4 = s
                den = s + 1
                iden = s + 2
                num = s + 3
                _jzrows(J, s, 4)
                s += 4
                _jmul(J, q4, qq_, qq_, m, order)
                _jzero(J, den)
                _jaxpy(J, den, 16.0, q4)
                J[den, 0] += eps4
                _jinv(J, iden, den, m, order)
                _jmul(J, num, qq_, ssum, m, order)
                _jmuladd(J, 1, num, iden, 32.0 * K, m, order)
            elif iv[0] == 1:
                # the unweighted term: (1/2)|grad Delta|^2 = 2 (q.p)^2 / |q|^2
                iq = s
                _jzrows(J, s, 1)
                s += 1
                _jinv(J, iq, qq_, m, order)
                _jmuladd(J, 1, ssum, iq, 2.0 * K, m, order)
            else:
                # (1/2) w(Delta) |grad Delta|^2 with w = 16|q|^4 / (16|q|^4 + eps^4), |grad Delta|^2 = ssum
                q4 = s
                den = s + 1
                iden = s + 2
                wv = s + 3
                _jzrows(J, s, 4)
                s += 4
                _jmul(J, q4, qq_, qq_, m, order)
                _jzero(J, den)
                _jaxpy(J, den, 16.0, q4)
                J[den, 0] += eps4
                _jinv(J, iden, den, m, order)
                _jmul(J, wv, q4, iden, m, order)
                _jmuladd(J, 1, wv, ssum, 0.5 * 16.0 * K, m, order)
    # ---- the quartic: kappa ||[d_rho Mt, D_phi Mt / rho]||_F^2 in the block basis (pair plane | time, director)
    # [A, P]_ww (0,1) = 2 (A_u P_v - A_v P_u) + sum_k (Aow_k0 Pow_k1 - Pow_k0 Aow_k1)
    # [A, P]_oo (0,1) = 2 (A_z P_x - A_x P_z) + sum_k (Aow_0k Pow_1k - Pow_0k Aow_1k)
    # [A, P]_ow = Aow Pww + Aoo Pow - Pow Aww - Poo Aow (zero value at a sector background: first order only)
    Ax = np.empty(4, np.int64)
    Px = np.empty(4, np.int64)
    Ax[0], Ax[1], Ax[2], Ax[3] = A + 8, A + 9, A + 6, A + 7
    Px[0], Px[1], Px[2], Px[3] = P + 8, P + 9, P + 6, P + 7
    cww = s
    coo = s + 1
    Az = s + 2
    Pz = s + 3
    _jzrows(J, s, 4)
    s += 4
    _jmul(J, cww, A + 1, P + 2, m, order)
    _jmuladd(J, cww, A + 2, P + 1, -1.0, m, order)
    for i in range(J.shape[1]):
        J[cww, i] *= 2.0
    for k in range(2):
        _jacc(J, cww, Ax[2 * k + 0], Px[2 * k + 1], 1.0, m, order, supp, ns)
        _jacc(J, cww, Px[2 * k + 0], Ax[2 * k + 1], -1.0, m, order, supp, ns)
    _jaxpy(J, Az, 0.5, A + 3)
    _jaxpy(J, Az, -0.5, A + 4)
    _jaxpy(J, Pz, 0.5, P + 3)
    _jaxpy(J, Pz, -0.5, P + 4)
    _jmul(J, coo, Az, P + 5, m, order)
    _jmuladd(J, coo, A + 5, Pz, -1.0, m, order)
    for i in range(J.shape[1]):
        J[coo, i] *= 2.0
    for k in range(2):
        _jacc(J, coo, Ax[0 + k], Px[2 + k], 1.0, m, order, supp, ns)
        _jacc(J, coo, Px[0 + k], Ax[2 + k], -1.0, m, order, supp, ns)
    _jmuladd(J, 0, cww, cww, 2.0 * kappa, m, order)
    _jmuladd(J, 0, coo, coo, 2.0 * kappa, m, order)
    # the first-order part of [A, P]_ow, with value coefficients
    Aw0 = np.zeros((2, 2))
    Pw0 = np.zeros((2, 2))
    Ao0 = np.zeros((2, 2))
    Po0 = np.zeros((2, 2))
    Aw0[0, 0] = J[A, 0] + J[A + 1, 0]
    Aw0[1, 1] = J[A, 0] - J[A + 1, 0]
    Aw0[0, 1] = J[A + 2, 0]
    Aw0[1, 0] = J[A + 2, 0]
    Pw0[0, 0] = J[P, 0] + J[P + 1, 0]
    Pw0[1, 1] = J[P, 0] - J[P + 1, 0]
    Pw0[0, 1] = J[P + 2, 0]
    Pw0[1, 0] = J[P + 2, 0]
    Ao0[0, 0] = J[A + 3, 0]
    Ao0[1, 1] = J[A + 4, 0]
    Ao0[0, 1] = J[A + 5, 0]
    Ao0[1, 0] = J[A + 5, 0]
    Po0[0, 0] = J[P + 3, 0]
    Po0[1, 1] = J[P + 4, 0]
    Po0[0, 1] = J[P + 5, 0]
    Po0[1, 0] = J[P + 5, 0]
    cow = s
    _jzrows(J, s, 1)
    s += 1
    for i in range(2):
        for j in range(2):
            _jzero(J, cow)
            for k in range(2):
                _jaxpy(J, cow, Pw0[k, j], Ax[2 * i + k])
                _jaxpy(J, cow, Ao0[i, k], Px[2 * k + j])
                _jaxpy(J, cow, -Aw0[k, j], Px[2 * i + k])
                _jaxpy(J, cow, -Po0[i, k], Ax[2 * k + j])
            J[cow, 0] = 0.0
            _jacc(J, 0, cow, cow, 2.0 * kappa, m, order, supp, ns)
    return 0


def sylvester_inv(xv, t0):
    """Linv for S0 Y - Y W0 = -B (vec row-major over Y[k][l], k strong (time, director), l weak (pair 1, pair 2))"""
    s_, u_, v_, e0, e3, m3 = xv[:6]
    W0 = np.array([[s_ + u_, v_], [v_, s_ - u_]])
    S0 = np.array([[t0 + e0, m3], [m3, 1.0 + e3]])
    Lm = np.zeros((4, 4))
    for i in range(2):
        for j in range(2):
            r = 2 * i + j
            for k in range(2):
                Lm[r, 2 * k + j] += S0[i, k]
                Lm[r, 2 * i + k] -= W0[k, j]
    return np.linalg.inv(Lm)


@njit(cache=True)
def _sylv_inv(xv, t0, out):
    W0 = np.zeros((2, 2))
    S0 = np.zeros((2, 2))
    W0[0, 0] = xv[0] + xv[1]
    W0[1, 1] = xv[0] - xv[1]
    W0[0, 1] = xv[2]
    W0[1, 0] = xv[2]
    S0[0, 0] = t0 + xv[3]
    S0[1, 1] = 1.0 + xv[4]
    S0[0, 1] = xv[5]
    S0[1, 0] = xv[5]
    Lm = np.zeros((4, 4))
    for i in range(2):
        for j in range(2):
            r = 2 * i + j
            for k in range(2):
                Lm[r, 2 * k + j] += S0[i, k]
                Lm[r, 2 * i + k] -= W0[k, j]
    inv = np.linalg.inv(Lm)
    for i in range(4):
        for j in range(4):
            out[i, j] = inv[i, j]


# ============================================================================= local Hessians on a grid
@njit(cache=True)
def _hset(X, r, prm, iv, sel, m, order, Kc, out_h, out_g, out_t, out_e, want_terms):
    """the density's jets at the six Gauss points of every segment of the background X (N, 10) on the radii r: out_h
    (ne, 6, m, m) the Hessian of the whole density (order 2), out_g (ne, 6, m) its gradient, out_e (ne, 6, 3) the
    three terms' values (quartic, K F_A2, H pin), out_t (ne, 6, 3, m) the three terms' gradients when want_terms.
    Returns 0, or -1 if a Gauss point is not a sector background."""
    N = X.shape[0]
    L = 1 + m + (m * m if order == 2 else 0)
    J = np.zeros((_NJ, L))
    vin = np.zeros(30)
    xt = np.zeros(10)
    Linv = np.zeros((4, 4))
    supp = np.zeros(12, np.int64)
    ns = 0
    for blk in range(3):
        for e in range(6, 10):
            if sel[10 * blk + e] >= 0:
                supp[ns] = sel[10 * blk + e]
                ns += 1
    for k in range(N - 1):
        Ls = r[k + 1] - r[k]
        for q in range(6):
            t = GX6[q]
            rho = r[k] + t * Ls
            for e in range(10):
                xt[e] = (1.0 - t) * X[k, e] + t * X[k + 1, e]
            for e in range(10):
                vin[e] = xt[e]
                vin[10 + e] = (X[k + 1, e] - X[k, e]) / Ls
                acc = 0.0
                for f in range(10):
                    acc += Kc[e, f] * xt[f]
                vin[20 + e] = acc / rho
            _sylv_inv(xt, prm[4], Linv)
            rc = _dens_jet(J, vin, sel, m, order, prm, iv, supp, ns, Linv)
            if rc != 0:
                return rc
            for a in range(3):
                out_e[k, q, a] = J[a, 0]
            for i in range(m):
                out_g[k, q, i] = J[0, 1 + i] + J[1, 1 + i] + J[2, 1 + i]
                if want_terms:
                    for a in range(3):
                        out_t[k, q, a, i] = J[a, 1 + i]
            if order == 2:
                base = 1 + m
                for i in range(m):
                    for j in range(m):
                        out_h[k, q, i, j] = J[0, base + i * m + j] + J[1, base + i * m + j] + J[2, base + i * m + j]
    return 0


def dens_prm(cfg):
    d = TM.d_target(cfg)
    eps = cfg.get("eps") or 0.0
    return np.array([cfg["kappa"], cfg["H"], cfg["K"], eps ** 4, cfg["t0"], d[0], d[1], d[2], d[3]], float)


SEL_FULL = np.arange(30, dtype=np.int64)
# the sector set of the continuation: x and d_rho x on (s, u, e0, e3); D_phi x / rho on v (where (1/2)[J, u] lands)
SEC_ENT = (0, 1, 3, 4)
SEL_SECTOR = -np.ones(30, dtype=np.int64)
for _i, _e in enumerate(SEC_ENT):
    SEL_SECTOR[_e] = _i
    SEL_SECTOR[10 + _e] = 4 + _i
SEL_SECTOR[20 + 2] = 8
SEL_NONE = -np.ones(30, dtype=np.int64)


def local_hessians(X10, r, cfg, sel=SEL_FULL, order=2, iv=0, Kc=None, terms=False):
    """the jets of the density at every Gauss point; returns dict(h, g, e, t, m, sel). A code fault (an exception)
    when a point is not a sector background or a value is not finite."""
    m = int(np.max(sel)) + 1 if np.max(sel) >= 0 else 0
    ne = len(r) - 1
    h = np.zeros((ne, 6, m, m)) if order == 2 else np.zeros((1, 1, 1, 1))
    g = np.zeros((ne, 6, max(m, 1)))
    e = np.zeros((ne, 6, 3))
    t = np.zeros((ne, 6, 3, max(m, 1))) if terms else np.zeros((1, 1, 1, 1))
    Kc = kc_matrix() if Kc is None else Kc
    rc = _hset(np.ascontiguousarray(X10, float), np.ascontiguousarray(r, float), dens_prm(cfg),
               np.array([iv], np.int64), np.ascontiguousarray(sel, np.int64), m, order, np.ascontiguousarray(Kc),
               h, g, t, e, bool(terms))
    if rc != 0:
        raise ValueError("a Gauss point is not a sector background (a weak-strong entry with a nonzero value)")
    if not (np.all(np.isfinite(e)) and np.all(np.isfinite(g)) and (order != 2 or np.all(np.isfinite(h)))):
        raise FloatingPointError("a local Hessian, gradient or value that is not finite")
    return dict(h=h, g=g, e=e, t=t, m=m, sel=np.asarray(sel))


def energy_G(r, e):
    """IE-G's energy per unit length from the three terms' values at the Gauss points: (total, quartic, K F_A2, H pin)."""
    L = np.diff(r)
    w = 2.0 * np.pi * GW6[None, :] * L[:, None] * (r[:-1, None] + GX6[None, :] * L[:, None])
    parts = np.sum(w[:, :, None] * e, axis=(0, 1))
    return float(np.sum(parts)), parts


def nodal_gradient(r, g, sel, Kc=None, ents=tuple(range(10))):
    """the gradient of IE-G (number 0, real) in the nodal entries ents from the Gauss-point gradients g (ne, 6, m)."""
    Kc = kc_matrix() if Kc is None else Kc
    N = len(r)
    L = np.diff(r)
    out = np.zeros((N, len(ents)))
    rho = r[:-1, None] + GX6[None, :] * L[:, None]
    w = 2.0 * np.pi * GW6[None, :] * L[:, None] * rho
    for jj, e in enumerate(ents):
        cx = np.zeros(g.shape[:2])
        ca = np.zeros(g.shape[:2])
        if sel[e] >= 0:
            cx = cx + g[:, :, sel[e]]
        if sel[10 + e] >= 0:
            ca = ca + g[:, :, sel[10 + e]]
        cb = np.zeros(g.shape[:2])
        for f in range(10):
            if Kc[f, e] != 0.0:
                if sel[20 + f] < 0:
                    raise ValueError("the selection lacks a D_phi entry the gradient needs")
                cb = cb + Kc[f, e] * g[:, :, sel[20 + f]]
        t = GX6[None, :]
        lo = w * ((1 - t) * cx - ca / L[:, None] + (1 - t) * cb / rho)
        hi = w * (t * cx + ca / L[:, None] + t * cb / rho)
        out[:-1, jj] += np.sum(lo, axis=1)
        out[1:, jj] += np.sum(hi, axis=1)
    return out


# ============================================================================= the assembly (20)
@njit(cache=True)
def _assemble(h, r, rowmap, ents, nu, cplx, Kc, D, C):
    """the element matrices of (20) summed into node blocks: D (N, mb, mb), C (N - 1, mb, mb) complex. h (ne, 6, m, m)
    the local Hessians; rowmap[i] the index in h of input i (x, d_rho x, D_phi x / rho), -1 when not differentiated
    (it must then carry no coefficient); ents the block's entries; nu its number; cplx: pi and complex amplitudes,
    else 2 pi and real amplitudes."""
    N = r.shape[0]
    mb = ents.shape[0]
    m = h.shape[2]
    fac = np.pi if cplx else 2.0 * np.pi
    T = np.zeros((m, 2 * mb), np.complex128)
    for k in range(N - 1):
        Ls = r[k + 1] - r[k]
        for q in range(6):
            t = GX6[q]
            rho = r[k] + t * Ls
            w = fac * GW6[q] * Ls * rho
            for i in range(m):
                for j in range(2 * mb):
                    T[i, j] = 0.0
            for side in range(2):
                ph = (1.0 - t) if side == 0 else t
                dph = (-1.0 / Ls) if side == 0 else (1.0 / Ls)
                for jj in range(mb):
                    e = ents[jj]
                    col = side * mb + jj
                    ix = rowmap[e]
                    if ix < 0:
                        return -1
                    T[ix, col] += ph
                    ia = rowmap[10 + e]
                    if ia < 0:
                        return -1
                    T[ia, col] += dph
                    for f in range(10):
                        cf = Kc[f, e] + 0j
                        if f == e:
                            cf += 1j * nu
                        if cf != 0:
                            ib = rowmap[20 + f]
                            if ib < 0:
                                return -1
                            T[ib, col] += cf * ph / rho
            hq = h[k, q]
            HT = np.zeros((m, 2 * mb), np.complex128)
            for i in range(m):
                for j in range(2 * mb):
                    acc = 0j
                    for l in range(m):
                        hv = hq[i, l]
                        if hv != 0.0:
                            acc += hv * T[l, j]
                    HT[i, j] = acc
            for a in range(2 * mb):
                for b in range(2 * mb):
                    acc = 0j
                    for i in range(m):
                        tv = T[i, a]
                        if tv != 0:
                            acc += np.conj(tv) * HT[i, b]
                    val = w * acc
                    sa = a // mb
                    sb = b // mb
                    ia = a % mb
                    ib = b % mb
                    if sa == 0 and sb == 0:
                        D[k, ia, ib] += val
                    elif sa == 1 and sb == 1:
                        D[k + 1, ia, ib] += val
                    elif sa == 0 and sb == 1:
                        C[k, ia, ib] += val
    return 0


def lumped_area(r):
    g = np.zeros(len(r))
    L = np.diff(r)
    g[:-1] += L * (r[:-1] / 3 + r[1:] / 6)
    g[1:] += L * (r[:-1] / 6 + r[1:] / 3)
    return g


def axis_basis(ents, nu, Kc):
    """the axis node's free combinations (section IV: lab number 0 only): the kernel of Z -> i nu Z + (1/2)[J, Z] over
    the ten entries, for Z on the block's entries; columns orthogonal in the Frobenius weights."""
    E = list(ents)
    Mx = np.array([[(1j * nu if a == b else 0.0) + Kc[a, b] for b in E] for a in range(10)], complex)
    u, sv, vh = np.linalg.svd(Mx)
    rank = int(np.sum(sv > 1e-12 * max(1.0, float(np.max(np.abs(Mx))))))
    Nn = np.conj(vh[rank:].T)
    if Nn.shape[1] == 0:
        return np.zeros((len(E), 0), complex)
    Gm = np.conj(Nn.T) @ np.diag(FRO[E]) @ Nn
    w, V = np.linalg.eigh(Gm)
    P = Nn @ V / np.sqrt(w)[None, :]
    # a clean basis: entries below 1e-14 set to zero
    P[np.abs(P) < 1e-14] = 0.0
    return P


# ============================================================================= the count (26)
@njit(cache=True)
def _count(D, C, G, sigma, scaling):
    """the number of values of (H, G) below sigma: the negative inertia of the Schur complements over the node blocks
    of A = S (H - sigma G) S, S the Jacobi scaling (scaling = 1) or the identity (0); returns (count, singular, ok):
    singular when a complement's eigenvalue is within 4 machine epsilons of its largest or exactly zero (the
    recursion stops there; the rung is missing); ok = False when a value is not finite."""
    nb = D.shape[0]
    mb = D.shape[1]
    neg = 0
    singular = False
    sp = np.ones(mb)
    sk = np.ones(mb)
    w = np.zeros(mb)
    Q = np.zeros((mb, mb), np.complex128)
    for k in range(nb):
        for i in range(mb):
            if scaling == 1:
                sk[i] = 1.0 / np.sqrt(abs(D[k, i, i].real) + abs(sigma) * G[k, i])
            else:
                sk[i] = 1.0
        Ak = np.empty((mb, mb), np.complex128)
        for i in range(mb):
            for j in range(mb):
                Ak[i, j] = sk[i] * D[k, i, j] * sk[j]
            Ak[i, i] -= sigma * G[k, i] * sk[i] * sk[i]
        if k > 0:
            # Y = Q^H (S_prev C_{k-1} S_k); A_k -= Y^H diag(1/w) Y
            Cs = np.empty((mb, mb), np.complex128)
            for i in range(mb):
                for j in range(mb):
                    Cs[i, j] = sp[i] * C[k - 1, i, j] * sk[j]
            Y = np.conj(Q.T) @ Cs
            for i in range(mb):
                for j in range(mb):
                    acc = 0j
                    for l in range(mb):
                        acc += np.conj(Y[l, i]) * Y[l, j] / w[l]
                    Ak[i, j] -= acc
        S = 0.5 * (Ak + np.conj(Ak.T))
        for i in range(mb):
            for j in range(mb):
                if not np.isfinite(S[i, j].real) or not np.isfinite(S[i, j].imag):
                    return neg, singular, False
        w2, Q2 = np.linalg.eigh(S)
        big = 0.0
        small = 1e308
        for i in range(mb):
            if w2[i] < 0:
                neg += 1
            a = abs(w2[i])
            if a > big:
                big = a
            if a < small:
                small = a
        if small <= 4.0 * 2.220446049250313e-16 * max(big, 1e-300):
            singular = True
        if small == 0.0:
            # an exactly zero pivot (or a block that cannot be inverted): the rung is missing; the recursion
            # cannot go on, and its count is not used
            return neg, True, True
        for i in range(mb):
            w[i] = w2[i]
            sp[i] = sk[i]
            for j in range(mb):
                Q[i, j] = Q2[i, j]
    return neg, singular, True


def count(bm, sigma, scaling=1):
    """N(sigma) of one block in real directions (twice the complex count at n >= 1 and at every nu), the singular
    flag. A value that is not finite is a code fault."""
    c, sing, ok = _count(bm["D"], bm["C"], bm["G"], float(sigma), int(scaling))
    if not ok:
        raise FloatingPointError("a count met a value that is not finite")
    return (2 * c if bm["cplx"] else c), bool(sing)


def ladder_counts(bm):
    cs, sg = [], []
    for s_ in LADDER:
        c, f = count(bm, s_)
        cs.append(c)
        sg.append(f)
    return cs, sg


@njit(cache=True)
def _solve(D, C, G, sigma, rhs):
    """(H - sigma G) x = rhs by the block LDL^T of the Schur recursion (unscaled); rhs, x (nb, mb) complex."""
    nb = D.shape[0]
    mb = D.shape[1]
    Ws = np.zeros((nb, mb))
    Qs = np.zeros((nb, mb, mb), np.complex128)
    y = np.zeros((nb, mb), np.complex128)
    for k in range(nb):
        Ak = np.empty((mb, mb), np.complex128)
        for i in range(mb):
            for j in range(mb):
                Ak[i, j] = D[k, i, j]
            Ak[i, i] -= sigma * G[k, i]
        yk = rhs[k].copy()
        if k > 0:
            Ck = C[k - 1]
            Qp = Qs[k - 1]
            wp = Ws[k - 1]
            # Sigma_k = A_k - C^H Sigma_{k-1}^{-1} C ; y_k = rhs_k - C^H Sigma_{k-1}^{-1} y_{k-1}
            Z = np.conj(Qp.T) @ Ck
            for i in range(mb):
                for j in range(mb):
                    acc = 0j
                    for l in range(mb):
                        acc += np.conj(Z[l, i]) * Z[l, j] / wp[l]
                    Ak[i, j] -= acc
            zy = np.conj(Qp.T) @ y[k - 1]
            for l in range(mb):
                zy[l] = zy[l] / wp[l]
            yk = yk - np.conj(Z.T) @ zy
        S = 0.5 * (Ak + np.conj(Ak.T))
        w2, Q2 = np.linalg.eigh(S)
        Ws[k] = w2
        Qs[k] = Q2
        y[k] = yk
    x = np.zeros((nb, mb), np.complex128)
    for k in range(nb - 1, -1, -1):
        z = y[k].copy()
        if k < nb - 1:
            z = z - C[k] @ x[k + 1]
        Qk = Qs[k]
        t = np.conj(Qk.T) @ z
        for l in range(mb):
            t[l] = t[l] / Ws[k, l]
        x[k] = Qk @ t
    return x


def bisect_value(bm, kk, lo, hi, c_lo, c_hi, rtol=VAL_RTOL, maxc=VAL_MAXC):
    """the kk-th value (complex pencil order, 1 the lowest) in (lo, hi] given the counts there (complex), by bisection
    on the count to rtol of the value, at most maxc counts. Returns (value or None, counts used, note)."""
    used = 0
    while used < maxc:
        if hi - lo <= rtol * min(abs(lo), abs(hi)):
            return 0.5 * (lo + hi), used, None
        mid = 0.5 * (lo + hi)
        c, sing, ok = _count(bm["D"], bm["C"], bm["G"], mid, 1)
        used += 1
        if not ok:
            raise FloatingPointError("a count met a value that is not finite")
        if sing:
            return None, used, "a singular pivot inside its bisection"
        if c >= kk:
            hi = mid
        else:
            lo = mid
    if hi - lo <= rtol * min(abs(lo), abs(hi)):
        return 0.5 * (lo + hi), used, None
    return None, used, "not settled within the counts allowed"


MISSING_END = "not computed (a rung missing at a bracket end)"


def band_count(cs, sg):
    """(28) B_g(n) = N_g(1e-6) - N_g(-1e-6), the rungs' flags first"""
    i_m6, i_p6 = len(NEG) - 1, len(NEG)
    if sg[i_m6] or sg[i_p6]:
        return "not computed (a rung missing)"
    return cs[i_p6] - cs[i_m6]


def values_block(bm, cs, sg, n_below=3, n_above=3, rtol=VAL_RTOL):
    """up to n_below values below -1e-6 and n_above above 1e-6 inside the ladder's range, from the ladder counts cs
    (real directions) and flags sg; each with its vector by one inverse iteration. Values outside the brackets are
    printed as 'outside the ladder'. Every count is taken with its rung's flag first: a flagged rung (its count
    partial) is never indexed; a value that would need it reads 'not computed (a rung missing at a bracket end)'."""
    fac = 2 if bm["cplx"] else 1
    cc = [c // fac for c in cs]
    neg_idx = list(range(len(NEG)))
    pos_idx = [len(NEG) + i for i in range(len(POS))]
    i_m6, i_p6, i_top, i_bot = len(NEG) - 1, len(NEG), len(LADDER) - 1, 0
    out = dict(below=[], above=[], counts_spent=0)

    def bracket(kk, idxs):
        good = [i for i in idxs if not sg[i]]
        lo = hi = None
        for i in good:
            if cc[i] < kk:
                lo = i
            elif hi is None:
                hi = i
        return lo, hi
    if n_below:
        if sg[i_m6]:
            out["below"].append(dict(k=1, value=None, note=MISSING_END))
        else:
            for kk in range(1, min(n_below, cc[i_m6]) + 1):
                if sg[i_bot]:
                    out["below"].append(dict(k=kk, value=None, note=MISSING_END))
                    continue
                if cc[i_bot] >= kk:
                    out["below"].append(dict(k=kk, value=None, note="outside the ladder"))
                    continue
                lo, hi = bracket(kk, neg_idx)
                if lo is None or hi is None:
                    out["below"].append(dict(k=kk, value=None, note="no bracket of rungs without a singular pivot"))
                    continue
                v, used, note = bisect_value(bm, kk, LADDER[lo], LADDER[hi], cc[lo], cc[hi], rtol)
                out["counts_spent"] += used
                out["below"].append(dict(k=kk, value=v, note=note, counts=used))
    if n_above:
        if sg[i_p6]:
            out["above"].append(dict(k=None, value=None, note=MISSING_END))
            return out
        base = cc[i_p6]
        for j in range(1, n_above + 1):
            kk = base + j
            if sg[i_top]:
                out["above"].append(dict(k=kk, value=None, note=MISSING_END))
                break
            if cc[i_top] < kk:
                out["above"].append(dict(k=kk, value=None, note="outside the ladder"))
                break
            lo, hi = bracket(kk, pos_idx)
            if hi is None:
                out["above"].append(dict(k=kk, value=None, note="no bracket of rungs without a singular pivot"))
                continue
            lo_v = LADDER[lo] if lo is not None else POS[0]
            v, used, note = bisect_value(bm, kk, lo_v, LADDER[hi], None, cc[hi], rtol)
            out["counts_spent"] += used
            out["above"].append(dict(k=kk, value=v, note=note, counts=used))
    return out


def inverse_vector(bm, mu, seed=7071):
    """one inverse iteration at the value mu (one factorization): (H - mu G) x = G x0, normalized in G; returns the
    nodal amplitudes z (N_free, mb) with the axis node mapped back to the block's entries."""
    rng = np.random.default_rng(seed)
    nb, mb = bm["G"].shape
    x0 = rng.normal(size=(nb, mb)) + (1j * rng.normal(size=(nb, mb)) if bm["cplx"] else 0.0)
    x0 = x0 * (bm["G"] > 0)
    x = _solve(bm["D"], bm["C"], bm["G"], float(mu) * (1.0 - 1e-12 * np.sign(mu)), (bm["G"] * x0).astype(complex))
    x = x * (bm["G"] > 0)
    nrm = np.sqrt(np.sum(bm["G"] * np.abs(x) ** 2))
    if not np.isfinite(nrm) or nrm == 0:
        raise FloatingPointError("an inverse iteration that is not finite")
    x = x / nrm
    z = x.copy()
    z0 = np.zeros(bm["mb"], complex)
    z0[:] = bm["P0"] @ x[0, :bm["k0"]] if bm["k0"] else 0.0
    z[0] = z0
    return z


ENT_GROUPS = {"u (gap, radial)": (1,), "v (twist)": (2,), "s (trace)": (0,), "slots (e0, e3)": (3, 4),
              "m03": (5,), "pair-director (a13, a23)": (6, 7), "pair-time (a01, a02)": (8, 9)}


def vector_content(bm, z, rho09):
    """the prints of (29): f_core, f_E per entry group, the mean radius, with G_ke the metric weight"""
    r = bm["r"][:z.shape[0]]
    ga = lumped_area(bm["r"])[:z.shape[0]]
    ents = np.array(bm["ents"])
    Gw = ga[:, None] * FRO[ents][None, :]
    p = Gw * np.abs(z) ** 2
    tot = float(np.sum(p))
    out = dict(f_core=float(np.sum(p[r <= rho09]) / tot), mean_radius=float(np.sum(r[:, None] * p) / tot))
    fE = {}
    for name, es in ENT_GROUPS.items():
        cols = [i for i, e in enumerate(ents) if e in es]
        if cols:
            fE[name] = float(np.sum(p[:, cols]) / tot)
    out["f_E"] = fE
    return out


# ============================================================================= the second, independent evaluation
class HD:
    """a hyper-dual number a + b e1 + c e2 + d e1 e2 (e1^2 = e2^2 = 0), components of any number type (float or a
    40-digit mpmath number): written apart from the jets above, for the selftest's comparison only."""
    __slots__ = ("a", "b", "c", "d")

    def __init__(self, a, b=0, c=0, d=0):
        self.a, self.b, self.c, self.d = a, b, c, d

    def __add__(self, o):
        if isinstance(o, HD):
            return HD(self.a + o.a, self.b + o.b, self.c + o.c, self.d + o.d)
        return HD(self.a + o, self.b, self.c, self.d)
    __radd__ = __add__

    def __neg__(self):
        return HD(-self.a, -self.b, -self.c, -self.d)

    def __sub__(self, o):
        return self + (-o)

    def __rsub__(self, o):
        return (-self) + o

    def __mul__(self, o):
        if isinstance(o, HD):
            return HD(self.a * o.a, self.a * o.b + self.b * o.a, self.a * o.c + self.c * o.a,
                      self.a * o.d + self.b * o.c + self.c * o.b + self.d * o.a)
        return HD(self.a * o, self.b * o, self.c * o, self.d * o)
    __rmul__ = __mul__

    def inv(self):
        a = self.a
        return HD(1 / a, -self.b / a ** 2, -self.c / a ** 2, -self.d / a ** 2 + 2 * self.b * self.c / a ** 3)

    def __truediv__(self, o):
        if isinstance(o, HD):
            return self * o.inv()
        return self * (1 / o)

    def __rtruediv__(self, o):
        return self.inv() * o

    def sqrt(self, sq):
        r = sq(self.a)
        return HD(r, self.b / (2 * r), self.c / (2 * r), self.d / (2 * r) - self.b * self.c / (4 * r ** 3))


def _hd_matmul(A, B):
    n = len(A)
    return [[sum((A[i][k] * B[k][j] for k in range(n)), HD(0 * A[0][0].a)) for j in range(n)] for i in range(n)]


def _hd_inv(A):
    """Gauss-Jordan with partial pivoting on the value parts"""
    n = len(A)
    M = [list(row) + [HD(A[0][0].a * 0 + (1 if i == j else 0)) for j in range(n)] for i, row in enumerate(A)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r_: abs(M[r_][col].a))
        M[col], M[piv] = M[piv], M[col]
        pv = M[col][col]
        M[col] = [v / pv for v in M[col]]
        for r_ in range(n):
            if r_ != col:
                f = M[r_][col]
                M[r_] = [v - f * w for v, w in zip(M[r_], M[col])]
    return [row[n:] for row in M]


def _hd_trace(A):
    return sum((A[i][i] for i in range(len(A))), HD(0 * A[0][0].a))


def dens_projector(vin, prm, num=float, sq=np.sqrt, iters=14):
    """the density of (1') with the pin at the point, from the 4 x 4 matrices in the lab index order (0 time, 1 and 2
    the pair plane, 3 director), by the spectral projector of the two lowest eigenvalues P = (I - sign(M - mu)) / 2,
    the sign by Newton's iteration X <- (X + X^-1) / 2 (basis-free; no block rotation), with hyper-dual entries.
    (18) through its definition: (1/2)|grad(lambda1 + lambda2)|^2 with grad = tr(P D), and Delta^2 = 2 tr((PM)^2) -
    (tr PM)^2 whose directional derivative along D is 4 tr(PMPD) - 2 tr(PM) tr(PD)."""
    kappa, Hp, K, eps4, t0 = (num(v) for v in prm[:5])
    dt = [num(v) for v in prm[5:9]]

    def mat(v, const):
        s_, u_, w_, e0, e3, m3, a13, a23, a01, a02 = v
        z = v[0] * 0
        c0 = t0 if const else z
        c3 = num(1) if const else z
        return [[c0 + e0, a01, a02, m3], [a01, s_ + u_, w_, a13], [a02, w_, s_ - u_, a23], [m3, a13, a23, c3 + e3]]
    M = mat(vin[0:10], True)
    Ad = mat(vin[10:20], False)
    Pd = mat(vin[20:30], False)
    lam = np.linalg.eigvalsh(np.array([[float(x.a) for x in row] for row in M]))
    mu = num(0.5 * (lam[1] + lam[2]))
    sc = num(max(abs(lam[0] - lam[1 + 1]), 1.0))
    Xs = [[(M[i][j] - (mu if i == j else 0)) / sc for j in range(4)] for i in range(4)]
    for _ in range(iters):
        Xi = _hd_inv(Xs)
        Xs = [[(Xs[i][j] + Xi[i][j]) * num(0.5) for j in range(4)] for i in range(4)]
    one = num(1)
    Pw = [[((one if i == j else 0 * one) - Xs[i][j]) * num(0.5) for j in range(4)] for i in range(4)]
    Ps = [[((one if i == j else 0 * one) + Xs[i][j]) * num(0.5) for j in range(4)] for i in range(4)]
    tot = HD(0 * one)
    Ksum = HD(0 * one)
    pin = HD(0 * one)
    for k_, Pc in enumerate((Pw, Ps)):
        PM = _hd_matmul(Pc, M)
        a_ = _hd_trace(PM)
        b2 = _hd_trace(_hd_matmul(PM, PM))
        D2 = b2 * 2 - a_ * a_          # Delta^2
        qn = (D2 * num(0.25)).sqrt(sq)
        lo = a_ * num(0.5) - qn
        hi = a_ * num(0.5) + qn
        pin = pin + (lo - dt[2 * k_]) * (lo - dt[2 * k_]) + (hi - dt[2 * k_ + 1]) * (hi - dt[2 * k_ + 1])
        for Dm in (Ad, Pd):
            tPD = _hd_trace(_hd_matmul(Pc, Dm))
            tPMPD = _hd_trace(_hd_matmul(PM, _hd_matmul(Pc, Dm)))
            gD2 = tPMPD * 4 - a_ * tPD * 2
            Ksum = Ksum + tPD * tPD * num(0.5) + D2 * gD2 * gD2 / ((D2 * D2 + eps4) * 8)
    Cm = [[sum((Ad[i][k] * Pd[k][j] - Pd[i][k] * Ad[k][j] for k in range(4)), HD(0 * one)) for j in range(4)]
          for i in range(4)]
    quart = sum((Cm[i][j] * Cm[i][j] for i in range(4) for j in range(4)), HD(0 * one))
    tot = quart * kappa + Ksum * K + pin * Hp
    return tot


def hessian_projector(vin, prm, idx, mp=None, digits=40):
    """the Hessian of dens_projector at vin in the inputs idx, one hyper-dual evaluation per pair (float, or mpmath
    numbers of `digits` digits when mp is given)."""
    if mp is not None:
        mp.mp.dps = digits
        num, sq = mp.mpf, mp.sqrt
    else:
        num, sq = float, np.sqrt
    n = len(idx)
    Hm = np.zeros((n, n))
    for a in range(n):
        for b in range(a, n):
            v = [HD(num(float(x))) for x in vin]
            v[idx[a]] = HD(num(float(vin[idx[a]])), num(1), v[idx[a]].c, 0)
            v[idx[b]] = HD(v[idx[b]].a, v[idx[b]].b, num(1), 0)
            f = dens_projector(v, prm, num=num, sq=sq)
            Hm[a, b] = Hm[b, a] = float(f.d)
    return Hm


# ============================================================================= the nodal pin (IE's form off the sector)
def nodal_pin_blocks(X10, r, cfg, ents, nu, cplx):
    """the second variation of IE's pin on the nodal eigenvalues interpolated linearly, P_IE of (25), as node blocks
    (D, C) to add to an assembly without the pin at the point (C-24's and C-25 (a)'s failing inputs)."""
    N = len(r)
    prm = dens_prm(cfg)
    Hp = prm[1]
    dt = prm[5:9]
    sel = -np.ones(30, np.int64)
    sel[:10] = np.arange(10)
    lam = np.zeros((N, 4))
    glam = np.zeros((N, 4, 10))
    hlam = np.zeros((N, 4, 10, 10))
    L = 1 + 10 + 100
    J = np.zeros((_NJ, L))
    supp = np.array([6, 7, 8, 9], np.int64)
    for k in range(N):
        if X10[k, 1] == 0.0 and X10[k, 2] == 0.0:
            # the axis node (|q| = 0, a cone): held in this form (as at plan time), its derivatives set to 0
            vin = np.zeros(30)
            lam[k] = [X10[k, 0], X10[k, 0], 1.0 + X10[k, 4], prm[4] + X10[k, 3]]
            continue
        vin = np.zeros(30)
        vin[:10] = X10[k]
        rc = _dens_jet(J, vin, sel, 10, 2, prm, np.array([0], np.int64), supp, 4, sylvester_inv(X10[k], prm[4]))
        if rc != 0:
            raise ValueError("a node is not a sector background")
        for a in range(4):
            lam[k, a] = J[3 + a, 0]
            glam[k, a] = J[3 + a, 1:11]
            hlam[k, a] = J[3 + a, 11:].reshape(10, 10)
    E = np.array(ents)
    mb = len(E)
    D = np.zeros((N, mb, mb), complex)
    C = np.zeros((N - 1, mb, mb), complex)
    fac = np.pi if cplx else 2.0 * np.pi
    for k in range(N - 1):
        Ls = r[k + 1] - r[k]
        for q in range(6):
            t = GX6[q]
            rho = r[k] + t * Ls
            w = fac * GW6[q] * Ls * rho
            he = np.zeros((2 * mb, 2 * mb))
            for a in range(4):
                res = (1 - t) * lam[k, a] + t * lam[k + 1, a] - dt[a]
                gv = np.concatenate([(1 - t) * glam[k, a][E], t * glam[k + 1, a][E]])
                he += 2.0 * Hp * np.outer(gv, gv)
                he[:mb, :mb] += 2.0 * Hp * res * (1 - t) * hlam[k, a][np.ix_(E, E)]
                he[mb:, mb:] += 2.0 * Hp * res * t * hlam[k + 1, a][np.ix_(E, E)]
            D[k] += w * he[:mb, :mb]
            D[k + 1] += w * he[mb:, mb:]
            C[k] += w * he[:mb, mb:]
    return D, C


def block_matrices_extra(hs, r, ents, nu, cplx, extra, Kc=None, hold_axis=False):
    """block_matrices with node blocks (D, C) added before the axis reduction (hold_axis: the axis node held)"""
    Kc = kc_matrix() if Kc is None else Kc
    ents_a = np.array(ents, np.int64)
    mb = len(ents)
    N = len(r)
    D = np.zeros((N, mb, mb), complex)
    C = np.zeros((N - 1, mb, mb), complex)
    rc = _assemble(hs["h"], np.ascontiguousarray(r, float), np.ascontiguousarray(hs["sel"], np.int64), ents_a,
                   float(nu), bool(cplx), np.ascontiguousarray(Kc), D, C)
    if rc != 0:
        raise ValueError("the local Hessians lack an input the block needs")
    D += extra[0]
    C += extra[1]
    return _reduce(D, C, r, ents, nu, cplx, Kc, hold_axis)


def _reduce(D, C, r, ents, nu, cplx, Kc, hold_axis=False):
    ents_a = np.array(ents, np.int64)
    mb = len(ents)
    N = len(r)
    fac = np.pi if cplx else 2.0 * np.pi
    ga = lumped_area(r) * fac
    Gd = ga[:, None] * FRO[ents_a][None, :]
    P0 = axis_basis(ents, nu, Kc) if not hold_axis else np.zeros((len(ents), 0), complex)
    k0 = P0.shape[1]
    D0 = np.conj(P0.T) @ D[0] @ P0
    C0 = np.conj(P0.T) @ C[0]
    G0 = np.conj(P0.T) @ np.diag(Gd[0]) @ P0
    if k0 and np.max(np.abs(G0 - np.diag(np.diag(G0)))) > 1e-14 * np.max(np.abs(G0)):
        raise ValueError("the axis combinations are not metric-orthogonal")
    Dr = D[:N - 1].copy()
    Cr = C[:N - 2].copy()
    Gr = Gd[:N - 1].copy()
    Dr[0] = 0.0
    Cr[0] = 0.0
    Gr[0] = 0.0
    Dr[0][:k0, :k0] = D0
    Cr[0][:k0, :] = C0
    Gr[0][:k0] = np.real(np.diag(G0))
    for i in range(k0, mb):
        Dr[0][i, i] = 1.0
    Dr = 0.5 * (Dr + np.conj(np.transpose(Dr, (0, 2, 1))))
    if not (np.all(np.isfinite(Dr)) and np.all(np.isfinite(Cr))):
        raise FloatingPointError("an assembled block that is not finite")
    return dict(D=np.ascontiguousarray(Dr), C=np.ascontiguousarray(Cr), G=np.ascontiguousarray(Gr), P0=P0, k0=k0,
                mb=mb, cplx=bool(cplx), ents=tuple(ents), nu=float(nu), r=np.asarray(r))


def block_matrices(hs, r, ents, nu, cplx, Kc=None, rowmap=None):
    """the reduced node blocks of one block: the axis node on its free combinations, the wall held, padded to the
    block size with inert unknowns (H = 1, G = 0)."""
    Kc = kc_matrix() if Kc is None else Kc
    rowmap = hs["sel"] if rowmap is None else rowmap
    ents_a = np.array(ents, np.int64)
    mb = len(ents)
    N = len(r)
    D = np.zeros((N, mb, mb), complex)
    C = np.zeros((N - 1, mb, mb), complex)
    rc = _assemble(hs["h"], np.ascontiguousarray(r, float), np.ascontiguousarray(rowmap, np.int64), ents_a, float(nu),
                   bool(cplx), np.ascontiguousarray(Kc), D, C)
    if rc != 0:
        raise ValueError("the local Hessians lack an input the block needs")
    return _reduce(D, C, r, ents, nu, cplx, Kc)


# ============================================================================= the continuation (section IV)
DAMP_CAP = 200
RAISE_CAP = 30
HALVE_CAP = 10
EXACT_CAP = 30
LAM0 = 1e-6
DEC_BAR = 1e-26
STEP_BAR = 1e-12
MOVE_BAR = 1e-3


def _chol(ab):
    from scipy.linalg import cholesky_banded
    try:
        c = cholesky_banded(ab, lower=False)
    except Exception:  # noqa: BLE001  (a failed factorization decides a path: caught by design)
        return None
    if not np.all(np.isfinite(c)):
        return None
    return c


def _cho_solve(c, rhs):
    from scipy.linalg import cho_solve_banded
    return cho_solve_banded((c, False), rhs)


def continuation(x0, ev, evh, ui, move_idx, b0, check=None, caps=None):
    """the continuation of section IV on unknowns x: ev(x) -> E; evh(x) -> (E, g, ab) with ab the upper banded exact
    Hessian; ui the indices of the half-gaps u (kept > 0); move_idx the unknowns whose change is held to the
    stay-near bar. Returns (x, record); record['word'] None (continued) or 'NOT CONTINUED' with its reason."""
    cp = dict(damp=DAMP_CAP, raises=RAISE_CAP, halve=HALVE_CAP, exact=EXACT_CAP, lam0=LAM0, dec=DEC_BAR,
              step=STEP_BAR, move=MOVE_BAR)
    if caps:
        cp.update(caps)
    rec = dict(damped_steps=0, exact_steps=0, sets=0, energy_evals=0, history=[], word=None, reason=None)
    x = np.array(x0, float, copy=True)
    lam = cp["lam0"]

    def u_ok(z):
        return bool(np.all(z[ui] > 0.0))

    def stop(word, reason):
        rec["word"], rec["reason"] = word, reason
        return x, rec
    # ---- the damped phase
    while True:
        if check is not None:
            why = check()
            if why:
                raise LT.Cut(why)
        E, g, ab = evh(x)
        rec["sets"] += 1
        c = _chol(ab)
        if c is not None:
            break
        if rec["damped_steps"] >= cp["damp"]:
            return stop("NOT CONTINUED", "no positive definite sector Hessian reached (the damped phase spent its "
                                         f"{cp['damp']} steps)")
        bw = ab.shape[0] - 1
        absdiag = np.abs(ab[bw])
        kept = False
        for _ in range(cp["raises"] + 1):
            abs_ = ab.copy()
            abs_[bw] = abs_[bw] + lam * absdiag
            cs = _chol(abs_)
            if cs is not None:
                d = -_cho_solve(cs, g)
                t = 1.0
                nh = 0
                while not u_ok(x + t * d) and nh < cp["halve"]:
                    t *= 0.5
                    nh += 1
                if u_ok(x + t * d):
                    En = ev(x + t * d)
                    rec["energy_evals"] += 1
                    if En < E:
                        x = x + t * d
                        rec["history"].append(dict(phase="damped", lam=lam, t=t, E=E, E_new=En))
                        rec["damped_steps"] += 1
                        lam = lam / 10.0
                        kept = True
                        break
            lam = lam * 10.0
        if not kept:
            return stop("NOT CONTINUED", "no positive definite sector Hessian reached (within one damped step the "
                                         f"{cp['raises']} raises of lambda were spent with no step that lowers the "
                                         "energy)")
    # ---- the exact phase
    while True:
        d = -_cho_solve(c, g)
        dec = -0.5 * float(g @ d)
        rel_u = float(np.max(np.abs(d[ui]) / np.abs(x[ui]))) if len(ui) else 0.0
        rec["last"] = dict(E=E, half_decrement=dec, half_decrement_over_E=(dec / abs(E)) if E != 0 else None,
                           max_du_over_u=rel_u)
        if dec >= 0.0 and dec <= cp["dec"] * abs(E) and rel_u <= cp["step"]:
            rec["end_test"] = dict(met=True, **rec["last"])
            break
        if dec < 0.0:
            return stop("NOT CONTINUED", "the exact phase did not end (a negative half decrement)")
        if rec["exact_steps"] >= cp["exact"]:
            return stop("NOT CONTINUED", f"the exact phase did not end (its {cp['exact']} steps spent)")
        t = 1.0
        nh = 0
        while not u_ok(x + t * d) and nh < cp["halve"]:
            t *= 0.5
            nh += 1
        if not u_ok(x + t * d):
            return stop("NOT CONTINUED", "the exact phase did not end (the half-gap could not be kept positive)")
        x = x + t * d
        rec["exact_steps"] += 1
        rec["history"].append(dict(phase="exact", t=t, E=E, half_decrement=dec, max_du_over_u=rel_u))
        if check is not None:
            why = check()
            if why:
                raise LT.Cut(why)
        E, g, ab = evh(x)
        rec["sets"] += 1
        c = _chol(ab)
        if c is None:
            return stop("NOT CONTINUED", "the exact phase did not end (a failed factorization)")
    move = float(np.max(np.abs(x[move_idx] - np.asarray(x0)[move_idx]))) / b0 if len(move_idx) else 0.0
    rec["max_move_over_b0"] = move
    if move > cp["move"]:
        return stop("NOT CONTINUED", "moved away from the end")
    return x, rec


class Sector:
    """the sector unknowns of the continuation: (s, u, e0, e3) at the free nodes (the axis: s, e0, e3; the wall
    held), twist and m03 held at zero (section IV)."""

    def __init__(self, r, cfg, X10):
        self.r = np.asarray(r, float)
        self.cfg = cfg
        self.base = np.array(X10, float, copy=True)
        N = len(r)
        free = np.zeros((N, 4), bool)
        free[1:N - 1, :] = True
        free[0, :] = True
        free[0, 1] = False        # the axis holds u
        self.free = free
        self.idx = np.argwhere(free)          # node-major
        self.ui = np.where(self.idx[:, 1] == 1)[0]
        self.n = len(self.idx)
        self.b0 = cfg["delta"] / 2.0
        self.evals = 0
        self.sets = 0

    def X(self, x):
        X = self.base.copy()
        X[self.idx[:, 0], np.array(SEC_ENT)[self.idx[:, 1]]] = x
        return X

    def pack(self, X):
        return X[self.idx[:, 0], np.array(SEC_ENT)[self.idx[:, 1]]].copy()

    def ev(self, x):
        hs = local_hessians(self.X(x), self.r, self.cfg, sel=SEL_NONE, order=1)
        self.evals += 1
        return energy_G(self.r, hs["e"])[0]

    def evh(self, x):
        X = self.X(x)
        hs = local_hessians(X, self.r, self.cfg, sel=SEL_SECTOR, order=2)
        self.sets += 1
        E = energy_G(self.r, hs["e"])[0]
        gn = nodal_gradient(self.r, hs["g"], hs["sel"], ents=SEC_ENT)
        g = gn[self.idx[:, 0], self.idx[:, 1]]
        D = np.zeros((len(self.r), 4, 4), complex)
        C = np.zeros((len(self.r) - 1, 4, 4), complex)
        rc = _assemble(hs["h"], self.r, hs["sel"], np.array(SEC_ENT, np.int64), 0.0, False, kc_matrix(), D, C)
        if rc != 0:
            raise ValueError("the sector assembly lacks an input")
        return E, g, self._band(np.real(D), np.real(C))

    def _band(self, D, C):
        pos = -np.ones((len(self.r), 4), np.int64)
        pos[self.idx[:, 0], self.idx[:, 1]] = np.arange(self.n)
        bw = 7
        ab = np.zeros((bw + 1, self.n))
        for i, (k, a) in enumerate(self.idx):
            for b in range(4):
                j = pos[k, b]
                if j >= i:
                    ab[bw + i - j, j] = D[k, a, b]
            if k + 1 < len(self.r):
                for b in range(4):
                    j = pos[k + 1, b]
                    if j >= 0:
                        if j - i > bw:
                            raise ValueError("bandwidth")
                        ab[bw + i - j, j] = C[k, a, b]
        if not np.all(np.isfinite(ab)):
            raise FloatingPointError("a sector Hessian that is not finite")
        return ab

    def move_idx(self):
        return np.arange(self.n)


# ============================================================================= keys, items (section IX)
KEYS = [  # (unit label, key, reading, eps_div, K, delta)
    ("H-1", "E-A2-e10-K0.0126-d0.03", "A2", 10, 0.0126, 0.03),
    ("H-2", "E-A2-e10-K0.051-d0.03", "A2", 10, 0.051, 0.03),
    ("H-3", "E-A2-e10-K0.0126-d0.01", "A2", 10, 0.0126, 0.01),
    ("H-4", "E-A2-e10-K0.051-d0.01", "A2", 10, 0.051, 0.01),
    ("H0-1", "EC-d0.03", None, None, 0.0, 0.03),
    ("H0-2", "EC-d0.01", None, None, 0.0, 0.01),
    ("H-5", "E-A2-e30-K0.0126-d0.03", "A2", 30, 0.0126, 0.03),
    ("H-6", "E-A2-e30-K0.051-d0.03", "A2", 30, 0.051, 0.03),
    ("H-7", "E-A2-e30-K0.0126-d0.01", "A2", 30, 0.0126, 0.01),
    ("H-8", "E-A2-e30-K0.051-d0.01", "A2", 30, 0.051, 0.01),
    ("H-9", "E-A2-e10-K0.0126-d0.003", "A2", 10, 0.0126, 0.003),
    ("H-10", "E-A2-e10-K0.051-d0.003", "A2", 10, 0.051, 0.003),
    ("H0-3", "EC-d0.003", None, None, 0.0, 0.003),
]
KEY_INFO = {k[1]: dict(label=k[0], key=k[1], reading=k[2], eps_div=k[3], K=k[4], delta=k[5]) for k in KEYS}
MAIN_KEYS = [k[1] for k in KEYS[:4]]                 # H-1 to H-4: the wall readout's keys
ZERO_KEYS = {0.03: "EC-d0.03", 0.01: "EC-d0.01", 0.003: "EC-d0.003"}
NEW_GRIDS = ("A", "Bp", "Cp")
STORED_N = {"B": 1500, "C": 3000}
PER_NODE_SOLVE = RD.PER_NODE                         # 31200 node-evaluations per node of one solve at its caps
SETS_PER_BG = DAMP_CAP + EXACT_CAP + 1 + 2           # 233 local-Hessian sets per background at caps
EVALS_PER_BG_NODE = DAMP_CAP * (RAISE_CAP + 1) + (EXACT_CAP + 1) * (HALVE_CAP + 1) + SETS_PER_BG
COUNTS_W8 = len(LADDER) + 6 * VAL_MAXC + 6 + len(LADDER)       # 25 rungs, 6 values at 61 counts, 6 vectors, C-26's 25
COUNTS_WR = len(LADDER) + 1 * VAL_MAXC + 1 + len(LADDER)       # one value per grid


def key_cfg(key):
    ki = KEY_INFO[key]
    if ki["reading"] is None:
        return RD.cfg70("EC", ki["delta"])
    return RD.cfg70("E", ki["delta"], ki["K"], ki["reading"], ki["eps_div"])


def grid_r(gname, R=WALL):
    n, rmin = GRIDS5[gname]
    return np.concatenate([[0.0], np.geomspace(rmin, R, n)])


def trim_of_key(key):
    ki = KEY_INFO[key]
    if ki["delta"] == 0.003:
        return 1
    if ki["eps_div"] == 30:
        return 2
    return None


def parse_item(iid):
    p = iid.split("_")
    d = dict(id=iid, kind={"S": "solve", "H": "background", "W": "background"}[p[0]], key=p[1])
    d["grid"] = p[-1][1:]
    d["wall"] = float(p[2][1:]) if p[0] == "W" else WALL
    d["readout"] = "wall" if p[0] == "W" else "main"
    return d


def item_source(it, K):
    """the background's end: a stored end of the energy rows (never written) or a new solve of this read"""
    key, g, R = it["key"], it["grid"], it["wall"]
    if g in STORED_N:
        rid = f"{key}-R{R:g}-n{STORED_N[g]}"
        return dict(kind="stored", row=rid, dir=Path(K).parent / "run" / "rows" / rid)
    sid = f"S_{key}_g{g}"
    return dict(kind="new", row=sid, dir=Path(K) / "solves" / sid)


def list_items():
    items = []
    for lab, key, rd, ed, Kc_, dl in KEYS:
        for g in NEW_GRIDS:
            n, rmin = GRIDS5[g]
            sid = f"S_{key}_g{g}"
            items.append(dict(id=sid, kind="solve", key=key, grid=g, wall=WALL,
                              cap=dict(node_evaluations=float(PER_NODE_SOLVE * (n + 1)), local_hessian_points=0.0,
                                       node_block_steps=0.0),
                              mem_gb=0.2, trim_step=trim_of_key(key), depends_on=[],
                              argv=["--solve", sid, "--out", f"../checkpoints/m5_70/run_h/solves/{sid}"]))
    for lab, key, rd, ed, Kc_, dl in KEYS:
        for g in GRID_ORDER:
            n, rmin = GRIDS5[g]
            N = n + 1
            bid = f"H_{key}_g{g}"
            items.append(dict(id=bid, kind="background", key=key, grid=g, wall=WALL,
                              cap=dict(node_evaluations=float(EVALS_PER_BG_NODE * N),
                                       local_hessian_points=float(SETS_PER_BG * 6 * (N - 1)),
                                       node_block_steps=float(len(BLOCKS) * COUNTS_W8 * N)),
                              mem_gb=round(0.15 + 0.12 * N / 1000.0, 2), trim_step=trim_of_key(key),
                              trim_values_step=3 if g in ("A", "Bp") else None,
                              depends_on=[f"S_{key}_g{g}"] if g in NEW_GRIDS else [],
                              argv=["--background", bid, "--out", f"../checkpoints/m5_70/run_h/backgrounds/{bid}"]))
    for key in MAIN_KEYS:
        for R in WALLS_RO:
            for g in ("B", "C"):
                n, rmin = GRIDS5[g]
                N = n + 1
                wid = f"W_{key}_R{R:g}_g{g}"
                items.append(dict(id=wid, kind="background", key=key, grid=g, wall=R,
                                  cap=dict(node_evaluations=float(EVALS_PER_BG_NODE * N),
                                           local_hessian_points=float(SETS_PER_BG * 6 * (N - 1)),
                                           node_block_steps=float(len(BLOCKS) * COUNTS_WR * N)),
                                  mem_gb=round(0.15 + 0.12 * N / 1000.0, 2), trim_step=4, trim_values_step=None,
                                  depends_on=[],
                                  argv=["--background", wid, "--out",
                                        f"../checkpoints/m5_70/run_h/backgrounds/{wid}"]))
    return items


# the table of section XI at its printed digits
XI_TABLE = dict(solves_evals="1.7e9", lh_points="2.6e8", nbs_wall8="1.2e9", nbs_wallro="2.1e8", cont_evals="1.2e9",
                all_evals="5.8e9", all_lh="5.1e8", all_nbs="2.9e9")


def _fmt_like(x, s):
    mant, ex = s.split("e")
    nd = len(mant.split(".")[1]) if "." in mant else 0
    return f"{x / 10 ** int(ex):.{nd}f}e{int(ex)}"


def list_check(items):
    sol = [i for i in items if i["kind"] == "solve"]
    h8 = [i for i in items if i["kind"] == "background" and i["id"].startswith("H_")]
    wr = [i for i in items if i["kind"] == "background" and i["id"].startswith("W_")]
    keys = sorted({i["key"] for i in items})
    got = dict(solves_evals=sum(i["cap"]["node_evaluations"] for i in sol),
               lh_points=sum(i["cap"]["local_hessian_points"] for i in h8 + wr),
               nbs_wall8=sum(i["cap"]["node_block_steps"] for i in h8),
               nbs_wallro=sum(i["cap"]["node_block_steps"] for i in wr),
               cont_evals=sum(i["cap"]["node_evaluations"] for i in h8 + wr))
    got["all_evals"] = 2 * (got["solves_evals"] + got["cont_evals"])
    got["all_lh"] = 2 * got["lh_points"]
    got["all_nbs"] = 2 * (got["nbs_wall8"] + got["nbs_wallro"])
    lines = []
    ok = True
    for k, want in XI_TABLE.items():
        pr = _fmt_like(got[k], want)
        lines.append(dict(line=k, value=got[k], printed=pr, table=want, match=pr == want))
        ok = ok and pr == want
    counts = dict(keys=len(keys), solves=len(sol), backgrounds_wall8=len(h8), backgrounds_wall_readout=len(wr),
                  units=len(keys) * len(BLOCKS))
    want_counts = dict(keys=13, solves=39, backgrounds_wall8=65, backgrounds_wall_readout=32, units=338)
    ok = ok and counts == want_counts
    trims = {}
    for st in (1, 2, 3, 4):
        trims[st] = dict(items=[i["id"] for i in items if i.get("trim_step") == st],
                         values_trimmed=[i["id"] for i in items if st == 3 and i.get("trim_values_step") == 3])
    return dict(all_match=ok, lines=lines, counts=counts, counts_plan=want_counts,
                trim_summary={st: dict(n_items=len(v["items"]), n_values=len(v["values_trimmed"]))
                              for st, v in trims.items()})


# ============================================================================= new solves (section IX): IE unchanged
def run_solve(iid, out):
    """one new background solve by IE, the code of m5_70_radial.py unchanged (solve70 from the closed form), on the
    grid A, B' or C' of this read; the end file as that script writes it (run_row's body, the grid line set to the
    read's grid: a deviation of form). It ALWAYS ends by writing out/end.json."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ef = out / "end.json"
    if ef.exists():
        old = LT.read_json(ef)
        if not old.get("resumable"):
            print(f"END already written: {old.get('end')}")
            return old
        os.replace(ef, out / f"end_cut_{int(time.time())}.json")
    signal.signal(signal.SIGTERM, RD._on_signal)
    signal.signal(signal.SIGINT, RD._on_signal)
    dl = RD.deadline_from(out.parent.parent)
    ctx = LT.RowCtx(iid, out, deadline=dl)
    rec = stamp(dict(id=iid))
    if os.environ.get("M570H_RELAUNCHED") == "1":
        rec["relaunched"] = "relaunched once"
    try:
        it = parse_item(iid)
        cfg = key_cfg(it["key"])
        n, rmin = GRIDS5[it["grid"]]
        rec.update(params=dict(key=it["key"], grid=it["grid"], radii=n, rmin=rmin, R=WALL), cfg=cfg, stage="a1",
                   rmin=rmin, cap=RD.CAP, seed="the closed form of (4)", started_epoch=time.time())
        if time.time() >= ctx.deadline and not any(out.glob("*_ckpt.npz")):
            return ctx.end(dict(rec, end="CUT", reason=CUT_NOT_STARTED))
        ctx.start_guard()
        g1 = RAD.grid_1d(WALL, n, rmin, "a1")
        X0 = RAD.seed_1d(g1, cfg)
        try:
            X, st = RD.solve70(X0, g1, cfg, RD.CAP, ctx, "solve")
        except LT.Cut as e:
            resumable = "wall cap" not in e.why
            return ctx.end(dict(rec, end="CUT", reason=cut_reason(e.why), stop=f"{e.why}; state saved",
                                resumable=resumable))
        E, parts, ekseg = RD.energy70(X, g1, cfg, need_grad=False, parts=True, seg=True)
        b = np.sqrt(X[:, 1] ** 2 + X[:, 2] ** 2)
        np.savez(out / "profile.tmp.npz", r=g1.r, X=X, b=b)
        os.replace(out / "profile.tmp.npz", out / "profile.npz")
        rec.update(end=st["end"], T=E, parts=parts, iterations=st["done"], descent_starts=st.get("starts"),
                   descent_message=st.get("descent_message"), E_descent_end=st.get("E_descent_end"),
                   polish=st.get("polish"), u_min=st.get("u_min"), solver="M5.68 amendment 2 section VI",
                   bound=RAD.bound(cfg["delta"]), T_over_bound=E / RAD.bound(cfg["delta"]),
                   nodes=g1.N, **RAD.profile_reads(X, g1.r, cfg["delta"]))
        if cfg["eps"]:
            rec["eps_rule"] = RD.eps_counts(X, g1, cfg["eps"])
        rec["ended_epoch"] = time.time()
        return ctx.end(rec)
    except BaseException as e:  # noqa: BLE001
        return ctx.end(dict(rec, end="ABNORMAL", code_fault=True, reason=f"{type(e).__name__}: {e}",
                            traceback=traceback.format_exc()[-3000:]))


CUT_TRIMMED = "trimmed at launch"
CUT_CAP = "past the wall cap"
CUT_NOT_STARTED = "past the wall cap (not started)"
CUT_POWER = "stopped by a power warning"
CUT_SIGNAL = "stopped by a signal"


def cut_reason(why):
    """the CUT reason strings, each distinct (the solver of record says 'the wall cap', 'power warning',
    'terminated by a signal')"""
    w = str(why)
    if "power" in w:
        return CUT_POWER
    if "signal" in w:
        return CUT_SIGNAL
    if "cap" in w:
        return CUT_CAP
    return w


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ============================================================================= C-26 (a), (c): pieces
SEL_TWIST = -np.ones(30, dtype=np.int64)
SEL_TWIST[2] = 0          # x_v
SEL_TWIST[12] = 1         # d_rho x_v
SEL_TWIST[21] = 2         # D_phi x / rho lands on u from v


def first_variation(r, gq, sel, e, nu, Kc=None):
    """the first variation of IE-G along entry e at number nu (complex amplitude per node; pi weight; 2 pi and real at
    nu = 0) from the Gauss-point gradients gq (ne, 6, m)."""
    Kc = kc_matrix() if Kc is None else Kc
    N = len(r)
    L = np.diff(r)
    rho = r[:-1, None] + GX6[None, :] * L[:, None]
    fac = 2.0 * np.pi if nu == 0 else np.pi
    w = fac * GW6[None, :] * L[:, None] * rho
    t = GX6[None, :]
    cx = gq[:, :, sel[e]] if sel[e] >= 0 else 0.0
    ca = gq[:, :, sel[10 + e]] if sel[10 + e] >= 0 else 0.0
    cb = np.zeros(gq.shape[:2], complex)
    for f in range(10):
        cf = Kc[f, e] + (1j * nu if f == e else 0.0)
        if cf != 0:
            if sel[20 + f] < 0:
                raise ValueError("the selection lacks a D_phi entry")
            cb = cb + cf * gq[:, :, sel[20 + f]]
    out = np.zeros(N, complex)
    out[:-1] += np.sum(w * ((1 - t) * cx - ca / L[:, None] + (1 - t) * cb / rho), axis=1)
    out[1:] += np.sum(w * (t * cx + ca / L[:, None] + t * cb / rho), axis=1)
    return out


def c26c_read(r, hs):
    """C-26 (c): the gradient of IE-G along the entries out of the sector (number 0 for v and m03, nu = 1/2 for the
    antiperiodic entries) against 1e-12 of the largest term-wise contribution to a gradient entry"""
    N = len(r)
    terms = hs["t"]
    scale = 0.0
    tot = {}
    for e in range(10):
        nu = 0.5 if e in ANTI else 0.0
        parts = [first_variation(r, terms[:, :, a, :], hs["sel"], e, nu) for a in range(3)]
        for p in parts:
            scale = max(scale, float(np.max(np.abs(p[:N - 1]))))
        tot[e] = parts[0] + parts[1] + parts[2]
    # free nodes: v interior (the axis holds it at number 0), m03 at every node but the wall, the antiperiodic
    # entries at every node but the wall (their axis combinations at nu = 1/2 are sums of these)
    vals = dict(v=float(np.max(np.abs(tot[2][1:N - 1]))), m03=float(np.max(np.abs(tot[5][:N - 1]))))
    for e in ANTI:
        vals[ENT_NAMES[e]] = float(np.max(np.abs(tot[e][:N - 1])))
    worst = max(vals.values())
    return dict(met=bool(worst <= 1e-12 * scale), worst=worst, scale=scale, ratio=worst / scale if scale else None,
                per_entry=vals, bar="1e-12 of the largest term-wise contribution to a gradient entry (all ten "
                                    "entries, every node but the wall)")


# ============================================================================= the background item
class _Stop:
    why = None


def _on_term(signum, frame):  # noqa: ARG001
    _Stop.why = CUT_SIGNAL


def _profile_reads(X10, r, delta):
    return RAD.profile_reads(X10[:, :6], r, delta)


def read_blocks(hs, r, mode, no_values, rho09, check, cost, extra_fn=None):
    """the read on one background: per block the ladder counts, flags, the band count (28), the values asked and
    their vectors' contents. mode 'main' (three values below and three above per block) or 'wall' (the lowest value
    outside the band)."""
    out = {}
    for bid, ents, nu, cplx in BLOCKS:
        if check is not None:
            why = check()
            if why:
                raise LT.Cut(why)
        bm = block_matrices(hs, r, ents, nu, cplx)
        cs, sg = ladder_counts(bm)
        cost["counts"] += len(LADDER)
        cost["node_block_steps"] += len(LADDER) * bm["D"].shape[0]
        b = dict(counts=cs, singular=sg, real_dirs_per_value=2 if cplx else 1, free_nodes=int(bm["D"].shape[0]),
                 axis_combinations=int(bm["k0"]), entries=[ENT_NAMES[e] for e in ents], number=nu,
                 band=band_count(cs, sg))
        vals = None
        if mode == "main" and not no_values:
            vals = values_block(bm, cs, sg, 3, 3)
        elif mode == "wall":
            fac = 2 if cplx else 1
            if sg[len(NEG) - 1]:
                vals = values_block(bm, cs, sg, 1, 0)        # reads MISSING_END: the lowest value cannot be told
            else:
                nb_ = cs[len(NEG) - 1] // fac
                vals = values_block(bm, cs, sg, 1 if nb_ >= 1 else 0, 0 if nb_ >= 1 else 1)
        if vals is not None:
            cost["counts"] += vals["counts_spent"]
            cost["node_block_steps"] += vals["counts_spent"] * bm["D"].shape[0]
            for lst in (vals["below"], vals["above"]):
                for v in lst:
                    if v.get("value") is not None:
                        cost["counts"] += 1
                        cost["node_block_steps"] += bm["D"].shape[0]
                        try:
                            z = inverse_vector(bm, v["value"])
                        except ZeroDivisionError:
                            v["content"] = None
                            v["content_note"] = "vector not computed (a zero pivot in its factorization)"
                            continue
                        v["content"] = vector_content(bm, z, rho09)
            b["values"] = vals
        out[bid] = b
    return out


def background_core(rec, cost, check, out, r, X6, cfg, readout, no_values, zero_key):
    """everything of a background after its end is loaded (also run by the selftest on toy ends)"""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    delta = cfg["delta"]
    N = len(r)
    X10 = np.zeros((N, 10))
    X10[:, :6] = X6
    if np.any(X6[:, 2] != 0.0) or np.any(X6[:, 5] != 0.0):
        raise ValueError("the end carries a twist or a (time, director) entry: not an end of IE")
    # BOUND ACTIVE, tested first
    if np.any(X6[1:N - 1, 1] <= 0.0):
        kk = int(np.argmax(X6[1:N - 1, 1] <= 0.0)) + 1
        rec.update(word="BOUND ACTIVE", reason=f"u = 0 at the free node {kk} (rho = {r[kk]:.3e})")
        return rec
    # the continuation, in memory
    sec = Sector(r, cfg, X10)
    x0 = sec.pack(X10)
    E0 = sec.ev(x0)
    x, crec = continuation(x0, sec.ev, sec.evh, sec.ui, sec.move_idx(), sec.b0, check=check)
    cost["local_hessian_points"] += crec["sets"] * 6 * (N - 1)
    cost["node_evaluations"] += (crec["sets"] + crec["energy_evals"] + 1) * N
    crec["E_end"] = E0
    if crec["word"]:
        rec.update(word=crec["word"], reason=crec["reason"], continuation=crec)
        return rec
    Xc = sec.X(x)
    E1 = sec.ev(x)
    crec.update(E_continued=E1, dE_rel=(E1 - E0) / abs(E0))
    np.savez(out / "profile_continued.tmp.npz", r=r, X=Xc)
    os.replace(out / "profile_continued.tmp.npz", out / "profile_continued.npz")
    crec["profile"] = "profile_continued.npz"
    crec["profile_sha256"] = sha256_file(out / "profile_continued.npz")
    rec["continuation"] = crec
    reads = _profile_reads(Xc, r, delta)
    rho09 = reads["rho_0.9"]
    rec["rho_0.9"] = rho09
    # C-26 (a): IE and IE-G on the continued background, and its failing input (v != 0 at one node)
    g1 = RAD.Grid1D(r, "a1")
    E_ie = RD.energy70(Xc[:, :6], g1, cfg, need_grad=False)
    hs1 = local_hessians(Xc, r, cfg, sel=SEL_NONE, order=1)
    E_g = energy_G(r, hs1["e"])[0]
    kf = int(np.argmin(np.abs(r - reads["rho_0.5"])))
    Xf = Xc.copy()
    Xf[kf, 2] = 0.5 * Xf[kf, 1]
    E_ie_f = RD.energy70(Xf[:, :6], g1, cfg, need_grad=False)
    E_g_f = energy_G(r, local_hessians(Xf, r, cfg, sel=SEL_NONE, order=1)["e"])[0]
    c26a = dict(met=bool(abs(E_ie / E_g - 1.0) <= 1e-13), E_IE=E_ie, E_IEG=E_g, rel=E_ie / E_g - 1.0,
                fail_input="v = u / 2 at the node nearest rho_0.5", fail_rel=E_ie_f / E_g_f - 1.0,
                fail_input_fails=bool(abs(E_ie_f / E_g_f - 1.0) > 1e-13))
    # the local Hessians of the read
    if check():
        raise LT.Cut(check())
    hs = local_hessians(Xc, r, cfg, sel=SEL_FULL, order=2, terms=True)
    cost["local_hessian_points"] += 6 * (N - 1)
    c26c = c26c_read(r, hs)
    Xt = Xc.copy()
    Xt[kf, 2] = 1e-3 * Xt[kf, 1]
    hst = local_hessians(Xt, r, cfg, sel=SEL_FULL, order=1, terms=True)
    ft = c26c_read(r, hst)
    c26c.update(fail_input="the twist at 1e-3 of u at the node nearest rho_0.5", fail_ratio=ft["ratio"],
                fail_input_fails=not ft["met"])
    # the read
    rec["blocks"] = read_blocks(hs, r, readout, no_values, rho09, check, cost)
    del hs
    # C-26 (b): one more exact Newton step, its counts against the read's
    E, g, ab = sec.evh(x)
    cost["local_hessian_points"] += 6 * (N - 1)
    c = _chol(ab)
    c26b = dict(met=False)
    if c is None:
        c26b.update(reason="the sector Hessian at the continued end did not factor")
    else:
        d = -_cho_solve(c, g)
        t = 1.0
        nh = 0
        while not np.all((x + t * d)[sec.ui] > 0) and nh < HALVE_CAP:
            t *= 0.5
            nh += 1
        if not np.all((x + t * d)[sec.ui] > 0):
            c26b.update(reason="the extra step could not keep the half-gap positive")
        else:
            X2 = sec.X(x + t * d)
            hs2 = local_hessians(X2, r, cfg, sel=SEL_FULL, order=2)
            cost["local_hessian_points"] += 6 * (N - 1)
            moved = {}
            for bid, ents, nu, cplx in BLOCKS:
                if check():
                    raise LT.Cut(check())
                bm2 = block_matrices(hs2, r, ents, nu, cplx)
                moved[bid] = ladder_counts(bm2)
                cost["counts"] += len(LADDER)
                cost["node_block_steps"] += len(LADDER) * bm2["D"].shape[0]
            diffs = c26b_differences(rec["blocks"], moved)
            del hs2
            c26b.update(met=not diffs, step_t=t, half_decrement=-0.5 * float(g @ d), differences=diffs)
    # C-26 (b)'s failing input: the twist block on the end before the continuation
    hsu = local_hessians(X10, r, cfg, sel=SEL_TWIST, order=2)
    bmu = block_matrices(hsu, r, (2,), 0.0, False)
    csu, sgu = ladder_counts(bmu)
    c26b.update(fail_input="the twist block on the end before the continuation", fail_counts=csu,
                fail_input_fails=bool(csu != rec["blocks"]["n0v"]["counts"]
                                      or sgu != rec["blocks"]["n0v"]["singular"]))
    rec["c26"] = dict(a=c26a, b=c26b, c=c26c, met=bool(c26a["met"] and c26b["met"] and c26c["met"]))
    if not c26b["met"]:
        rec.update(word="NOT STATIONARY FOR THE READ", reason=c26b.get("reason") or "the counts changed after "
                                                                                   "C-26's extra step")
    # C-24's failing input on the zero-coupling keys: IE's nodal pin at number 1
    if zero_key and readout == "main":
        cfg0 = dict(cfg, H=0.0)
        hq = local_hessians(Xc, r, cfg0, sel=SEL_FULL, order=2)
        Dn, Cn = nodal_pin_blocks(Xc, r, cfg, PERIODIC, 1.0, True)
        bmn = block_matrices_extra(hq, r, PERIODIC, 1.0, True, (Dn, Cn), hold_axis=True)
        csn, sgn = ladder_counts(bmn)
        rec["c24_fail_nodal_pin_n1"] = dict(counts=csn, singular=sgn, axis_combinations=int(bmn["k0"]))
    return rec


def run_background(iid, out, no_values=False):
    """one background of section IX: the hash of its end, BOUND ACTIVE, the continuation in memory, the continued
    profile saved with its hash, C-26 (a), (c), the local Hessians, the counts at every rung for the 26 blocks, the
    values a readout asks with their vectors' contents, C-26 (b); the failing inputs of C-26 and (zero-coupling
    keys) of C-24. It ALWAYS ends by writing out/end.json (atomic rename)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ef = out / "end.json"
    if ef.exists():
        print(f"END already written: {LT.read_json(ef).get('word')}")
        return LT.read_json(ef)
    Kd = out.parent.parent
    signal.signal(signal.SIGTERM, _on_term)
    signal.signal(signal.SIGINT, _on_term)
    log = LT.make_logger(out / "log.txt")
    deadline = RD.deadline_from(Kd)
    rec = stamp(dict(id=iid, kind="background", started_epoch=time.time(), word=None, reason=None, code_fault=False))
    if os.environ.get("M570H_RELAUNCHED") == "1":
        rec["relaunched"] = "relaunched once"
    cost = dict(counts=0, node_block_steps=0, local_hessian_points=0, node_evaluations=0)
    guard = None

    def check():
        if _Stop.why:
            return _Stop.why
        if time.time() >= deadline:
            return CUT_CAP
        if guard is not None:
            try:
                if guard.wrap_up():
                    return CUT_POWER
            except Exception:  # noqa: BLE001
                pass
        return None
    try:
        it = parse_item(iid)
        key = it["key"]
        cfg = key_cfg(key)
        delta = cfg["delta"]
        rec.update(key=key, label=KEY_INFO[key]["label"], grid=it["grid"], wall=it["wall"], readout=it["readout"],
                   cfg=cfg, no_values=bool(no_values))
        if time.time() >= deadline:
            rec.update(word="CUT", reason=CUT_NOT_STARTED)
            return rec
        guard = LT.power_guard(log)
        src = item_source(it, Kd)
        endf, prof = src["dir"] / "end.json", src["dir"] / "profile.npz"
        rec["source"] = dict(kind=src["kind"], row=src["row"])
        if not endf.exists():
            rec.update(word="NOT READ", reason="the background's end file is missing")
            return rec
        src_end = LT.read_json(endf)
        rec["source"].update(end_word=src_end.get("end"), sha256_end=sha256_file(endf),
                             half_decrement_over_T=(src_end.get("polish") or {}).get("half_decrement_over_T"))
        if src_end.get("end") == "CUT":
            rec.update(word="CUT", reason=f"its solve ended CUT ({src_end.get('reason')})")
            return rec
        if src_end.get("end") != "CONVERGED":
            rec.update(word="NOT READ", reason=f"the background's end word is {src_end.get('end')}")
            return rec
        rec["source"]["sha256_profile"] = sha256_file(prof)
        with np.load(prof, allow_pickle=False) as z:
            r = np.array(z["r"], float)
            X6 = np.array(z["X"], float)
        r_plan = grid_r(it["grid"], it["wall"])
        if r.shape != r_plan.shape or np.max(np.abs(r - r_plan) / np.maximum(r_plan, 1e-300)) > 1e-12:
            raise ValueError("the end's radii are not the read's grid")
        background_core(rec, cost, check, out, r, X6, cfg, it["readout"], no_values, KEY_INFO[key]["K"] == 0.0)
        rec["ended_epoch"] = time.time()
    except LT.Cut as e:
        rec.update(word="CUT", reason=cut_reason(e.why), stopped_at="a block boundary")
    except BaseException as e:  # noqa: BLE001
        rec.update(word="NOT READ", reason="code fault", code_fault=True, error=f"{type(e).__name__}: {e}",
                   traceback=traceback.format_exc()[-4000:])
    finally:
        rec["cost"] = cost
        rec["wall_s_this_process"] = round(time.time() - rec["started_epoch"], 1)
        LT.write_json(ef, rec)
        log(f"END {rec.get('word')} {rec.get('reason')}")
    return rec


# ============================================================================= words (27), sentences, readouts
LIMITS = ("on the second variation of the discrete functional IE-G, which equals the functional of the energy rows on "
          "the sector and not off it; among perturbations of the ten entries uniform along the line, at numbers 0 to "
          "12 and ½ to 23/2, on five radial grids at the wall 8 (750, 1500, 3000 radii from 1e-7; 1121, 2241 from "
          "1e-5), at the rungs of the ladder; not excluded: a negative value of the operator above the rung named by "
          "NO VALUE BELOW, a rung set by the coarsest grid's values of the null family at that number, nor one below "
          "it by less than the coarsest grid's error for its state (about 2e-6 to 4e-6 of the state's stiffness for "
          "core-sized states); a value at a higher number; a bending or helical mode; and a negative value whose "
          "state behaves as $`\\rho^\\nu`$ at the axis with small ν, up to a size that grows as ν falls and as the "
          "state shrinks (for a state of the core's size, 0.3, about 1 percent of its stiffness at ν = 0.1 and 3 "
          "percent at ν = 0.05)")
HALF_NOTE = ("no known answer for this word at zero coupling; the assembly at half-integer numbers has a control of "
             "the run, not run at plan time")
REST_NOTE = ("a consistency check: an instability of the line inside its own sector shows only as an end that is not "
             "continued")
BODIES = {
    "NOT READ": "the energy of the symmetric continuous-core line (findings); no Hessian statement at this number: "
                "{reason}",
    "NEGATIVE": "on each of the five discrete problems, {c} real directions at number {n} with values between {lo} and "
                "{hi} and {c0} below {lo}: the discretized line is not a minimum; the bracket is the discrete "
                "problems', and the operator's value can lie outside it (§ V)",
    "NO VALUE BELOW": "on each of the five discrete problems, no value of the second variation below {s} at number {n}",
    "NOT RESOLVED": "no statement at number {n}: {reason}",
    "CUT": "not computed at number {n}: {reason}",
    "BOUND ACTIVE": "IE's bound $`u \\ge 0`$ was active: the end is not an interior stationary point of the sector "
                    "solve, the gradient along $`u`$ need not vanish there; no Hessian statement",
    "NOT CONTINUED, no positive definite sector Hessian reached":
        "the end could not be brought to a point with a positive definite sector Hessian: an end that is not a "
        "minimum in its own sector, or one whose near-axis nodes the energy's round-off cannot move; no statement",
    "NOT CONTINUED, the exact phase did not end": "the end did not reach the end test; no statement",
    "NOT CONTINUED, moved away from the end": "the continuation left the end: this can mean an end that is not a "
                                              "minimum in its own sector; no statement",
    "NOT STATIONARY FOR THE READ": "the continued end is not stationary enough for the count; no statement",
}


def rung_str(x):
    return f"{x:g}"


def number_str(bid):
    if bid in ("n0v", "n0r"):
        return "0"
    if bid.startswith("n"):
        return bid[1:]
    return f"{int(bid[1:])}/2"


def sentence(word, bid=None, rest=False, half=False, **kw):
    """every sentence of the read from ONE template: the body of its word, the notes of its unit, the limits"""
    body = BODIES[word].format(n=number_str(bid) if bid else "", **kw)
    parts = [body]
    if rest:
        parts.append(REST_NOTE)
    parts.append(LIMITS)
    if half:
        parts.append(HALF_NOTE)
    return "; ".join(parts)


def background_word_key(rec):
    """the sentence key of a background's word"""
    w, why = rec.get("word"), rec.get("reason") or ""
    if w == "NOT CONTINUED":
        if why.startswith("no positive definite"):
            return "NOT CONTINUED, no positive definite sector Hessian reached"
        if why.startswith("moved away"):
            return "NOT CONTINUED, moved away from the end"
        return "NOT CONTINUED, the exact phase did not end"
    return w


def rule27(counts, singular):
    """(27) on the negative rungs: counts[g] and singular[g] lists over LADDER for the five grids. Returns a dict with
    the word and what decides it."""
    gs = list(counts)
    nn = len(NEG)
    # NEGATIVE: the most negative adjacent pair (i - 1, i), i >= 2 (1-based), with the same pair of counts on every
    # grid and no singular rung at either
    for i in range(1, nn):
        if any(singular[g][i - 1] or singular[g][i] for g in gs):
            continue
        lo = {counts[g][i - 1] for g in gs}
        hi = {counts[g][i] for g in gs}
        if len(lo) == 1 and len(hi) == 1:
            c0 = lo.pop()
            c1 = hi.pop()
            if c1 - c0 >= 1:
                return dict(word="NEGATIVE", lo=NEG[i - 1], hi=NEG[i], c0=c0, c=c1 - c0)
    for j in range(nn - 1, -1, -1):
        if all((not singular[g][j]) and counts[g][j] == 0 for g in gs):
            return dict(word="NO VALUE BELOW", rung=NEG[j])
    reasons = []
    if any((not singular[g][0]) and counts[g][0] > 0 for g in gs):
        reasons.append("a value below the ladder on some grid")
    if any(any(singular[g][:nn]) for g in gs):
        reasons.append("a rung missing on a grid")
    return dict(word="NOT RESOLVED", reason="; ".join(reasons) if reasons else "a value below the ladder on some grid")


def rule_one_rung(counts, singular):
    """the failing input of C-24 and C-28: NEGATIVE at the most negative rung where every grid has the same count
    of at least one (a rung alone)"""
    gs = list(counts)
    for i in range(len(NEG)):
        if any(singular[g][i] for g in gs):
            continue
        v = {counts[g][i] for g in gs}
        if len(v) == 1 and min(v) >= 1:
            return dict(word="NEGATIVE", rung=NEG[i], c=min(v))
    for j in range(len(NEG) - 1, -1, -1):
        if all((not singular[g][j]) and counts[g][j] == 0 for g in gs):
            return dict(word="NO VALUE BELOW", rung=NEG[j])
    return dict(word="NOT RESOLVED")


def unit_word_from(r27, bid, rest, half, guard_reason=None, cut_reason=None):
    if cut_reason:
        return dict(word="CUT", sentence=sentence("CUT", bid, rest, half, reason=cut_reason), reason=cut_reason)
    if guard_reason:
        return dict(word="NOT READ", sentence=sentence("NOT READ", bid, rest, half, reason=guard_reason),
                    reason=guard_reason)
    w = r27["word"]
    if w == "NEGATIVE":
        s = sentence(w, bid, rest, half, c=r27["c"], c0=r27["c0"], lo=rung_str(r27["lo"]), hi=rung_str(r27["hi"]))
        return dict(word="NEGATIVE", bracket=[r27["lo"], r27["hi"]], c=r27["c"], c0=r27["c0"], sentence=s)
    if w == "NO VALUE BELOW":
        return dict(word=f"NO VALUE BELOW {rung_str(r27['rung'])}", rung=r27["rung"],
                    sentence=sentence(w, bid, rest, half, s=rung_str(r27["rung"])))
    return dict(word="NOT RESOLVED", reason=r27["reason"], sentence=sentence(w, bid, rest, half, reason=r27["reason"]))


def wall_rule(mu_C, mu_B, walls=(8.0, 32.0, 128.0, 471.0)):
    """readout 3: mu_C[R], mu_B[R] numbers at the walls 8 to 471 (the caller handles walls not read and values
    outside the ladder)"""
    for R in walls:
        if abs(mu_C[R] - mu_B[R]) > 0.01 * abs(mu_C[R]):
            return dict(word="no label", reason=f"B and C disagree at the wall {R:g}")
    sg = {np.sign(mu_C[R]) for R in walls}
    if abs(mu_C[128.0]) <= abs(mu_C[8.0]) / 4 and len(sg) == 1:
        return dict(word="FOLLOWS THE WALL")
    if all(abs(mu_C[R] - mu_C[8.0]) <= 0.05 * abs(mu_C[8.0]) for R in (32.0, 128.0, 471.0)):
        return dict(word="DOES NOT FOLLOW THE WALL")
    return dict(word="no label")


def lowest_outside_band(b):
    """the lowest value outside the band (-1e-6, 1e-6) of a block's record: a number, 'outside the ladder', or None"""
    vals = b.get("values") or {}
    lst = (vals.get("below") or []) + (vals.get("above") or [])
    if not lst:
        return None, None
    v = lst[0]
    if v.get("value") is None:
        return "outside the ladder" if v.get("note") == "outside the ladder" else None, v
    return float(v["value"]), v


def numbering(vals_by_grid, side):
    """(29): per order k, mu = mu_C +- e with e = |mu_C - mu_B| + |mu_C - mu_C'|, numbered when e <= 0.1 |mu_C|"""
    out = []
    for k in range(3):
        row = {}
        for g in ("B", "C", "Cp"):
            lst = ((vals_by_grid.get(g) or {}).get(side) or [])
            row[g] = lst[k]["value"] if k < len(lst) and lst[k].get("value") is not None else None
        if any(row[g] is None for g in row):
            if any(row[g] is not None for g in row):
                out.append(dict(k=k + 1, numbered=False, reason="a value missing on B, C or C'", **row))
            continue
        e = abs(row["C"] - row["B"]) + abs(row["C"] - row["Cp"])
        out.append(dict(k=k + 1, mu=row["C"], e=e, numbered=bool(e <= 0.1 * abs(row["C"])), **row))
    return out


def load_ends(Kd):
    ends = {}
    for sub in ("backgrounds", "solves"):
        d = Path(Kd) / sub
        if d.exists():
            for f in d.glob("*/end.json"):
                try:
                    ends[f.parent.name] = LT.read_json(f)
                except Exception:  # noqa: BLE001
                    ends[f.parent.name] = dict(word="NOT READ", reason="an end file that cannot be read")
    return ends


VIA_CONTROL = "launcher.py control"


def load_controls(Kd, identity="run", rejected=None):
    """the control results of the current frozen set only: a result with another identity, with none, produced
    outside `launcher.py control`, or whose sha256 differs from the launcher's ledger counts as ABSENT (not met).
    identity 'run': the identity of the running code."""
    ident = RUN_IDENTITY if identity == "run" else identity
    res = {}
    d = Path(Kd) / "controls"
    lf = Path(Kd) / "ledger.json"
    led = LT.read_json(lf) if lf.exists() else {}
    if d.exists():
        for f in d.glob("*/result.json"):
            try:
                r = LT.read_json(f)
            except Exception:  # noqa: BLE001
                continue
            in_ledger = led.get(f"controls/{f.parent.name}/result.json") == sha256_file(f)
            if ident is not None and r.get("identity") == ident and r.get("via") == VIA_CONTROL and in_ledger:
                res[f.parent.name] = r
            elif rejected is not None:
                rejected.append(dict(control=f.parent.name, identity=r.get("identity"), via=r.get("via")))
    return res


def c24_from(ends, key0):
    """C-24 on one zero-coupling key: no unit at an integer number reads NEGATIVE, and at every negative rung the
    counts do not grow with the density (A >= B >= C, B' >= C'). Its failing inputs: IE's nodal pin at number 1
    (counts that grow with the node count) and the rule of one rung (NEGATIVE at numbers 2 to 12)."""
    bgs = {g: ends.get(f"H_{key0}_g{g}") for g in GRID_ORDER}
    if any(b is None or b.get("word") or b.get("code_fault") or "blocks" not in b for b in bgs.values()):
        miss = [g for g, b in bgs.items() if b is None or b.get("word") or "blocks" not in b]
        return dict(met=False, reason=f"its backgrounds not read on {miss}", evaluable=False)
    bad = []
    one = {}
    for bid in [b[0] for b in BLOCKS if not b[0].startswith("h")]:
        cs = {g: bgs[g]["blocks"][bid]["counts"] for g in GRID_ORDER}
        sg = {g: bgs[g]["blocks"][bid]["singular"] for g in GRID_ORDER}
        r = rule27(cs, sg)
        if r["word"] == "NEGATIVE":
            bad.append(dict(block=bid, why="NEGATIVE", rule=r))
        for i in range(len(NEG)):
            if any(sg[g][i] for g in GRID_ORDER):
                bad.append(dict(block=bid, why=f"a rung missing at {NEG[i]:g}"))
                continue
            if not (cs["A"][i] >= cs["B"][i] >= cs["C"][i] and cs["Bp"][i] >= cs["Cp"][i]):
                bad.append(dict(block=bid, why=f"counts grow with the density at {NEG[i]:g}",
                                counts={g: cs[g][i] for g in GRID_ORDER}))
        one[bid] = rule_one_rung(cs, sg)["word"]
    # the failing inputs
    nod = {g: (bgs[g].get("c24_fail_nodal_pin_n1") or {}) for g in GRID_ORDER}
    grows = None
    if all("counts" in nod[g] for g in ("A", "B", "C")):
        grows = any(not (nod["A"]["counts"][i] >= nod["B"]["counts"][i] >= nod["C"]["counts"][i])
                    for i in range(len(NEG)))
        i03 = NEG.index(-3e-2)
        nod_03 = {g: nod[g]["counts"][i03] for g in ("A", "B", "C")}
    else:
        nod_03 = None
    one_neg = [bid for bid, w in one.items() if w == "NEGATIVE"]
    as_plan_one = all(f"n{n}" in one_neg for n in range(2, 13))
    return dict(met=not bad, failures=bad, evaluable=True,
                fail_input_nodal_pin=dict(counts_below_minus_0p03=nod_03, grows_with_density=grows,
                                          plan_time=dict(A=28, B=56, C=110)),
                fail_input_one_rung=dict(negative_at=one_neg, plan="NEGATIVE at numbers 2 to 12"),
                fail_input_fails=bool(grows) and bool(one_neg),
                fail_input_as_plan_says=bool(grows) and as_plan_one)


GUARD_ALL = ("C-21", "C-25", "C-28")


_C21_NAMES = []


def c21_names():
    if not _C21_NAMES:
        _C21_NAMES.extend(o["name"] for o in c21_operators())
    return list(_C21_NAMES)


def c21_parts(c, names=None):
    """C-21's three parts from its result: the words, the scalings, the value accuracy (with the failing entries).
    A partial result is not accepted: its reads must cover exactly the operators of c21_operators() (the plan's
    list), each read on the five grids; otherwise None (C-21 not met in the supplementary read too)."""
    if not c or not c.get("reads"):
        return None
    rd = c["reads"]
    want = sorted(names if names is not None else c21_names())
    got = sorted(r_.get("name") for r_ in rd)
    if got != want or any(r_.get("word_ok") is None or r_.get("jacobi_equals_unscaled") is None
                          or r_.get("grids", list(GRID_ORDER)) != list(GRID_ORDER) for r_ in rd):
        return None
    bad = [f"{r_['name']} on {g} {v['rel']:.2e}" for r_ in rd for g, v in (r_.get("lowest") or {}).items()
           if not (v.get("rel", 0.0) <= 5e-10)]
    return dict(words=all(bool(r_.get("word_ok")) for r_ in rd),
                scalings=all(bool(r_.get("jacobi_equals_unscaled")) for r_ in rd),
                fail_input=bool(c.get("fail_input_fails")), values=not bad, value_failures=bad)


def sread_clause(controls):
    p = c21_parts(controls.get("C-21"))
    nums = "; ".join(p["value_failures"]) if p and p["value_failures"] else ("met" if p else "no result")
    return f"supplementary read, not the record: C-21's value-accuracy part not met ({nums}) and set aside"


def words_from_ends(ends, controls, mode="record"):
    """ONE function of the end files: every unit's word and sentence (section V), C-24's result, the readouts 1 to 4
    of section VI. Nothing about it changes after a background's end has been read. mode 'record' (the plan's
    controls) or 'sread' (the supplementary read: C-21 through its word and scaling parts only, readout 2 numbered
    under C-22-disk; every other gate as in the record)."""
    out = dict(units={}, c24={}, readout1={}, readout2={}, readout3={}, readout4={}, backgrounds={}, mode=mode)

    def met(cid):
        if mode == "sread" and cid == "C-21":
            p = c21_parts(controls.get("C-21"))
            return bool(p and p["words"] and p["scalings"] and p["fail_input"])
        if mode == "sread" and cid == "C-22":
            return met("C-22-disk")
        c = controls.get(cid)
        if c is None:
            return False
        if cid == "C-25":
            # the rule stated before any control ran: S-25d not met makes C-25 not met for IH2
            s25 = controls.get("S-25d")
            return (bool(c.get("met")) and all(bool(p.get("met")) for p in (c.get("parts") or {}).values())
                    and s25 is not None and bool(s25.get("met")))
        return bool(c.get("met"))
    for d_, k0 in ZERO_KEYS.items():
        out["c24"][k0] = c24_from(ends, k0)
    for iid, e in ends.items():
        if iid.startswith(("H_", "W_")) and e.get("word"):
            wk = background_word_key(e)
            out["backgrounds"][iid] = dict(word=e.get("word"), reason=e.get("reason"),
                                           sentence=sentence(wk) if wk in BODIES and wk not in ("NOT READ", "CUT")
                                           else None)
    for lab, key, rd, ed, Kv, dl in KEYS:
        ku = {}
        bgs = {g: ends.get(f"H_{key}_g{g}") for g in GRID_ORDER}
        cut = [g for g, b in bgs.items() if b is not None and b.get("word") == "CUT"]
        missing = [g for g, b in bgs.items() if b is None]
        notread = []
        for g, b in bgs.items():
            if b is None or b.get("word") == "CUT":
                continue
            if b.get("word"):
                notread.append(f"{g}: {b.get('word')}" + (f" ({b.get('reason')})" if b.get("reason") else ""))
            elif not (b.get("c26") or {}).get("met"):
                notread.append(f"{g}: C-26 not met")
        for bid, ents, nu, cplx in BLOCKS:
            rest = bid == "n0r"
            half = is_half(bid)
            guards = [c for c in GUARD_ALL if not met(c)]
            p21 = c21_parts(controls.get("C-21"))
            if "C-21" in guards and p21 and p21["words"] and p21["scalings"] and p21["fail_input"]:
                guards[guards.index("C-21")] = ("C-21 (the value-accuracy part, " + "; ".join(p21["value_failures"])
                                                + ")")
            if bid in ("n0v", "n0r") and not met("C-27"):
                guards.append("C-27")
            if Kv != 0.0:
                c24 = out["c24"][ZERO_KEYS[dl]]
                if not c24.get("met"):
                    guards.append(f"C-24 ({ZERO_KEYS[dl]})")
            cut_reason = None
            guard_reason = None
            if cut:
                cut_reason = "a background CUT on " + ", ".join(
                    f"{g} ({bgs[g].get('reason')})" for g in cut)
            elif missing:
                guard_reason = f"no end file on {missing}"
            elif notread:
                guard_reason = "the background: " + "; ".join(notread)
            elif guards:
                guard_reason = "a guarding control not met: " + ", ".join(guards)
            if cut_reason or guard_reason:
                uw = unit_word_from(None, bid, rest, half, guard_reason, cut_reason)
                r27 = None
                if all(b is not None and bid in (b.get("blocks") or {}) for b in bgs.values()):
                    # what every unit prints, whatever its word: the counts (raw; the unit was not read)
                    uw["counts_unit_not_read"] = {g: bgs[g]["blocks"][bid]["counts"] for g in GRID_ORDER}
            else:
                cs = {g: bgs[g]["blocks"][bid]["counts"] for g in GRID_ORDER}
                sg = {g: bgs[g]["blocks"][bid]["singular"] for g in GRID_ORDER}
                r27 = rule27(cs, sg)
                uw = unit_word_from(r27, bid, rest, half)
                uw["counts"] = cs
                uw["singular"] = sg
            if rest and uw["word"] not in ("NO VALUE BELOW -1e-06", "NOT RESOLVED", "NOT READ", "CUT"):
                uw["consistency_check"] = "the rest unit reads a word the plan states it cannot reach"
            if Kv == 0.0 and half:
                uw["printed_only"] = "zero coupling at a half-integer number: no known answer, printed only"
            # beside each A2 unit, the zero-coupling unit's rung at the same number and delta
            ku[bid] = uw
        out["units"][key] = ku
    # beside each A2 unit, the rung of the zero-coupling unit's NO VALUE BELOW at the same number and delta
    for lab, key, rd, ed, Kv, dl in KEYS:
        if Kv == 0.0:
            continue
        for bid in BLOCK_IDS:
            zu = out["units"][ZERO_KEYS[dl]][bid]
            out["units"][key][bid]["zero_coupling_word"] = zu["word"]
    def unit_not_read(key, bid):
        u = out["units"][key][bid]
        if u["word"] in ("NOT READ", "CUT"):
            return f"not read ({u.get('reason') or u['word']})"
        return None
    # readout 1: the band counts per unit and grid (the unit's word first)
    for lab, key, rd, ed, Kv, dl in KEYS:
        r1 = {}
        for bid in BLOCK_IDS:
            row = {}
            for g in GRID_ORDER:
                b = (ends.get(f"H_{key}_g{g}") or {}).get("blocks", {}).get(bid)
                if b:
                    rr = dict(band=b.get("band"), free_nodes=b.get("free_nodes"),
                              real_dirs_per_value=b.get("real_dirs_per_value"), entries=b.get("entries"))
                    if not unit_not_read(key, bid):
                        row[g] = rr
            nr = unit_not_read(key, bid)
            r1[bid] = dict(readout=nr) if nr else row
        out["readout1"][key] = r1
    # readout 2: values and their numbering (29), validated by C-22 (the unit's word first)
    c22 = met("C-22")
    for lab, key, rd, ed, Kv, dl in KEYS:
        r2 = {}
        for bid in BLOCK_IDS:
            vg = {}
            for g in GRID_ORDER:
                b = (ends.get(f"H_{key}_g{g}") or {}).get("blocks", {}).get(bid)
                if b and b.get("values"):
                    vg[g] = b["values"]
            nr = unit_not_read(key, bid)
            if nr:
                r2[bid] = dict(readout=nr, numbered_below=None, numbered_above=None, values=None)
            else:
                r2[bid] = dict(values=vg, numbered_below=numbering(vg, "below") if c22 else None,
                               numbered_above=numbering(vg, "above") if c22 else None,
                               note=None if c22 else (("C-22-disk" if mode == "sread" else "C-22")
                                                      + " not met: the values are prints without numbers"))
        out["readout2"][key] = r2
    # readout 3: the wall rule on H-1 to H-4. (i) a unit at the wall 8 that reads NOT READ or CUT (any reason):
    # "not read ([its reason])", nothing printed; (ii) C-23 unmet or absent: "not read (C-23 not met)", nothing
    # printed; (iii) a wall whose B or C background is not read (any reason) prints nothing there and reads in
    # "no label (walls not read: [...])"; the wall 2 follows the same rule for its print
    c23 = met("C-23")

    def wall_bg_read(e):
        return (e is not None and not e.get("word") and not e.get("code_fault")
                and bool((e.get("c26") or {}).get("met")) and "blocks" in e)
    for key in MAIN_KEYS:
        r3 = {}
        for bid in BLOCK_IDS:
            nr = unit_not_read(key, bid)
            if nr:
                r3[bid] = dict(word=nr, printed={})
                continue
            if not c23:
                r3[bid] = dict(word="not read (C-23 not met)", printed={})
                continue
            muC, muB, printed, notread, outside, notcomp = {}, {}, {}, [], [], []
            for R in (2.0, 8.0, 32.0, 128.0, 471.0):
                es = {g: ends.get(f"H_{key}_g{g}" if R == 8.0 else f"W_{key}_R{R:g}_g{g}") for g in ("C", "B")}
                if not all(wall_bg_read(e) for e in es.values()):
                    if R != 2.0:
                        notread.append(R)
                    continue
                for g, store in (("C", muC), ("B", muB)):
                    v, rec_ = lowest_outside_band(es[g]["blocks"][bid])
                    printed[f"{g}@{R:g}"] = v
                    if R == 2.0:
                        continue
                    if isinstance(v, str):
                        outside.append(R)
                    elif v is None:
                        notcomp.append((R, (rec_ or {}).get("note") or "no value"))
                    else:
                        store[R] = v
            if notread:
                w = dict(word=f"no label (walls not read: {sorted(set(notread))})")
            elif outside:
                w = dict(word=f"no label (a value outside the ladder at the wall {sorted(set(outside))[0]:g})")
            elif notcomp:
                R0, why = sorted(notcomp)[0]
                w = dict(word=f"no label (a value not computed at the wall {R0:g}: {why})")
            else:
                w = wall_rule(muC, muB)
            r3[bid] = dict(printed=printed, **w)
        out["readout3"][key] = r3
    # readout 4: the smallest positive value at each coupling, in the metric G_n, beside the slope; no word
    for lab, key, rd, ed, Kv, dl in KEYS:
        if Kv == 0.0:
            continue
        best = None
        per = {}
        any_read = False
        for bid in BLOCK_IDS:
            nr = unit_not_read(key, bid)
            if nr:
                per[bid] = nr
                continue
            any_read = True
            b = (ends.get(f"H_{key}_gC") or {}).get("blocks", {}).get(bid)
            ab = ((b or {}).get("values") or {}).get("above") or []
            v = ab[0]["value"] if ab and ab[0].get("value") is not None else None
            per[bid] = v
            if v is not None and (best is None or v < best[1]):
                best = (bid, v)
        out["readout4"][key] = dict(per_unit_on_C=per, smallest=best if any_read else "not read",
                                    slope="-0.074 points per unit of K_lambda / (delta sqrt(kappa H)) (part (c))",
                                    note="a print beside the slope, no word")
    return out


def words_both(ends, controls):
    """the record and the supplementary read side by side, by the one function words_from_ends with its switch:
    every unit carries word_record and word_sread with their sentences; every readout its _sread twin; every
    sentence of the supplementary read opens with its fixed clause"""
    rec = words_from_ends(ends, controls, "record")
    sr = words_from_ends(ends, controls, "sread")
    clause = sread_clause(controls)
    c22d = controls.get("C-22-disk")
    clause2 = clause + ("; for readout 2: numbered under C-22-disk" if (c22d and c22d.get("met"))
                        else "; for readout 2: not numbered, C-22-disk not met")
    for key, ku in rec["units"].items():
        for bid, u in ku.items():
            su = sr["units"][key][bid]
            u["word_record"], u["sentence_record"] = u["word"], u["sentence"]
            u["word_sread"], u["sentence_sread"] = su["word"], clause + "; " + su["sentence"]
            u["reason_sread"] = su.get("reason")
    for n in (1, 2, 3, 4):
        rec[f"readout{n}_sread"] = sr[f"readout{n}"]
    rec["sread_clause"] = clause
    rec["sread_clause_readout2"] = clause2
    return rec


def run_words(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    Kd = out.parent
    ends = load_ends(Kd)
    rejected = []
    controls = load_controls(Kd, rejected=rejected)
    w = words_both(ends, controls)
    stamp(w)
    w["controls_absent_other_identity"] = rejected
    w["inputs"] = dict(end_files=sorted(ends), controls={k: bool(v.get("met")) for k, v in controls.items()},
                       written_epoch=time.time())
    LT.write_json(out / "words.json", w)
    return w


# ============================================================================= scalar operators (C-21, C-22, C-23)
def scalar_blocks(r, n, V):
    """-Delta_n + V on the radial grid r (linear elements, six Gauss points, lumped area metric), the axis free at
    n = 0 only, the wall held: 1 x 1 node blocks in the count's form."""
    L = np.diff(r)
    T = GX6[None, :]
    rho = r[:-1, None] + T * L[:, None]
    w = GW6[None, :] * L[:, None] * rho
    pot = (n * n) / rho ** 2 + V(rho)
    k00 = np.sum(w * (1.0 / L[:, None] ** 2 + pot * (1 - T) ** 2), axis=1)
    k11 = np.sum(w * (1.0 / L[:, None] ** 2 + pot * T ** 2), axis=1)
    k01 = np.sum(w * (-1.0 / L[:, None] ** 2 + pot * (1 - T) * T), axis=1)
    N = len(r)
    d = np.zeros(N)
    d[:-1] += k00
    d[1:] += k11
    g = lumped_area(r)
    lo = 0 if n == 0 else 1
    hi = N - 1
    D = d[lo:hi].astype(complex)[:, None, None].copy()
    C = k01[lo:hi - 1].astype(complex)[:, None, None].copy()
    G = g[lo:hi][:, None].copy()
    return dict(D=np.ascontiguousarray(D), C=np.ascontiguousarray(C), G=np.ascontiguousarray(G), P0=np.eye(1),
                k0=1, mb=1, cplx=False, ents=(0,), nu=float(n), r=r[lo:])


def count_mp(bm, sigma, mp, scaling=False):
    """the same count in 40-digit arithmetic (scalar node blocks): the LDL^T pivots of (H - sigma G)"""
    neg = 0
    p = None
    sg = mp.mpf(sigma)
    for k in range(bm["D"].shape[0]):
        a = mp.mpf(float(bm["D"][k, 0, 0].real)) - sg * mp.mpf(float(bm["G"][k, 0]))
        if k > 0:
            c = mp.mpf(float(bm["C"][k - 1, 0, 0].real))
            a = a - c * c / p
        if a < 0:
            neg += 1
        p = a
    return neg


def value_wide(bm, kk=1, lo=-1e4, hi=10.0, rtol=VAL_RTOL, maxc=200):
    """the kk-th value by bisection on the count over a wide bracket (C-22, C-23: the rules' validation)"""
    for _ in range(maxc):
        if hi - lo <= rtol * max(min(abs(lo), abs(hi)), 1e-300):
            break
        mid = 0.5 * (lo + hi)
        c, sing = count(bm, mid)
        if c >= kk:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def _jzero_nu(nu):
    from scipy.special import jv
    from scipy.optimize import brentq
    xs = np.linspace(1e-6, 40, 40000)
    f = jv(nu, xs)
    for i in range(xs.size - 1):
        if f[i] == 0 or f[i] * f[i + 1] < 0:
            return brentq(lambda x: jv(nu, x), xs[i], xs[i + 1], xtol=1e-15)
    raise RuntimeError("no zero")


def c21_operators():
    """the operators of P1 and P1c with the words they read at plan time (the run's ladder and rule)"""
    j11 = _jzero_nu(1.0)
    R = WALL
    ops = []

    def bracket(lo, hi, c0=0):
        return dict(word="NEGATIVE", lo=lo, hi=hi, c=1, c0=c0)
    for m, w in ((1e-2, bracket(-1e-2, -3e-3)), (1e-3, bracket(-1e-3, -3e-4)), (1e-4, bracket(-1e-4, -3e-5)),
                 (1e-5, dict(word="NO VALUE BELOW", rung=-1e-5)), (5e-3, bracket(-1e-2, -3e-3)),
                 (2e-3, bracket(-3e-3, -1e-3)), (5e-4, bracket(-1e-3, -3e-4)),
                 (5e-5, dict(word="NO VALUE BELOW", rung=-1e-4))):
        ops.append(dict(name=f"-D1-(j11^2/R^2+{m:g})", n=1, V=(lambda m: lambda x: -(j11 ** 2 / R ** 2 + m) + 0 * x)(m),
                        known=-m, expect=w, disk=("bessel", 1.0, -(j11 ** 2 / R ** 2 + m))))
    ops.append(dict(name="-D1-(j11^2/R^2-1e-3)", n=1, V=lambda x: -(j11 ** 2 / R ** 2 - 1e-3) + 0 * x, known=1e-3,
                    expect=dict(word="NO VALUE BELOW", rung=-1e-6), disk=("bessel", 1.0, -(j11 ** 2 / R ** 2 - 1e-3))))
    ops.append(dict(name="-D0-1/rho", n=0, V=lambda x: -1.0 / x, known=-1.0, expect=bracket(-1.0, -0.3),
                    disk=("coulomb", 1.0)))
    ops.append(dict(name="-D0-10/rho", n=0, V=lambda x: -10.0 / x, known=-100.0, expect=bracket(-100.0, -30.0),
                    disk=("coulomb", 10.0)))
    ops.append(dict(name="-D0-0.5/rho", n=0, V=lambda x: -0.5 / x, known=-0.25, expect=bracket(-0.3, -0.1),
                    disk=("coulomb", 0.5)))
    f6 = {(0.5, 1e-2): bracket(-1e-2, -3e-3), (0.5, 1e-3): bracket(-1e-3, -3e-4), (0.25, 1e-2): bracket(-1e-2, -3e-3),
          (0.25, 1e-3): bracket(-1e-3, -3e-4), (0.1, 1e-2): bracket(-1e-2, -3e-3),
          (0.1, 1e-3): dict(word="NO VALUE BELOW", rung=-1e-3), (0.05, 1e-2): bracket(-1e-2, -3e-3),
          (0.05, 1e-3): dict(word="NO VALUE BELOW", rung=-1e-6), (0.5, 5e-3): bracket(-1e-2, -3e-3),
          (0.5, 5e-4): bracket(-1e-3, -3e-4), (0.25, 5e-3): bracket(-1e-2, -3e-3),
          (0.25, 5e-4): bracket(-1e-3, -3e-4)}
    for (nu, m), w in f6.items():
        jn = _jzero_nu(nu)
        c = 1 - nu * nu
        ops.append(dict(name=f"F6 nu={nu:g} m={m:g}", n=1,
                        V=(lambda c, jn, m: lambda x: -c / x ** 2 - (jn ** 2 / R ** 2 + m))(c, jn, m), known=-m,
                        expect=w, disk=("bessel", nu, -(jn ** 2 / R ** 2 + m))))
    ops.append(dict(name="-D1-4/rho^2", n=1, V=lambda x: -4.0 / x ** 2, known=None,
                    expect=dict(word="NOT RESOLVED")))
    return ops


def _grids5_r():
    return {g: grid_r(g) for g in GRID_ORDER}


def _word_matches(r27, exp):
    if r27["word"] != exp["word"]:
        return False
    if exp["word"] == "NEGATIVE":
        return r27["lo"] == exp["lo"] and r27["hi"] == exp["hi"] and r27["c"] == exp["c"] and r27["c0"] == exp["c0"]
    if exp["word"] == "NO VALUE BELOW":
        return r27["rung"] == exp["rung"]
    return True


def _write_ctl(out, d):
    """each try writes result_try<n>.json (nothing overwritten) and result.json, a copy of the last; both carry the
    hash of the script that produced them"""
    d = stamp(dict(d))
    t = int(d.get("try") or 1)
    label = os.environ.get("M570H_LABEL") or f"try{t}"
    d["label"] = label
    f = Path(out) / f"result_{label}.json"
    if f.exists():
        raise FileExistsError(f"{f.name} exists: a try is never overwritten")
    LT.write_json(f, d)
    LT.write_json(Path(out) / "result.json", d)
    return d


def control_C21(out, try_n=1, grids=None, ops=None, fail_grid="C"):
    """C-21: the count on the known-answer operators of P1 and P1c, on the five grids, in IH2's code: each reads
    its word; the lowest value bisected to 1e-13 of itself (at most 80 counts) against a 40-digit count within
    5e-10 relative; the Jacobi and the unscaled counts equal. Failing inputs: the count without the Schur update and
    the floor of section 4 (P5), both run."""
    import mpmath as mp
    mp.mp.dps = 40
    grids = grids or _grids5_r()
    rows = []
    met = True
    worst_rel = 0.0
    for op in (ops if ops is not None else c21_operators()):
        cs, sg, scal_eq = {}, {}, True
        bms = {}
        for g, r in grids.items():
            bm = scalar_blocks(r, op["n"], op["V"])
            bms[g] = bm
            c_, s_ = ladder_counts(bm)
            cs[g], sg[g] = c_, s_
            cu = [count(bm, s, scaling=0)[0] for s in LADDER]
            scal_eq = scal_eq and cu == c_
        r27 = rule27(cs, sg)
        ok_word = _word_matches(r27, op["expect"])
        vals = {}
        for g, bm in bms.items():
            c_lo, _ = count(bm, -1e3)
            c_hi, _ = count(bm, -1e-6)
            if c_lo == 0 and c_hi >= 1:
                lo, hi = -1e3, -1e-6
                for _ in range(80):
                    if hi - lo <= 1e-13 * abs(hi):
                        break
                    mid = 0.5 * (lo + hi)
                    if count(bm, mid)[0] >= 1:
                        hi = mid
                    else:
                        lo = mid
                vf = 0.5 * (lo + hi)
                lo, hi = -1e3, -1e-6
                for _ in range(80):
                    if hi - lo <= 1e-13 * abs(hi):
                        break
                    mid = 0.5 * (lo + hi)
                    if count_mp(bm, mid, mp) >= 1:
                        hi = mid
                    else:
                        lo = mid
                vm = 0.5 * (lo + hi)
                rel = abs(vf / vm - 1.0)
                worst_rel = max(worst_rel, rel)
                vals[g] = dict(float64=vf, digits40=vm, rel=rel)
        ok = ok_word and scal_eq and all(v["rel"] <= 5e-10 for v in vals.values())
        met = met and ok
        rows.append(dict(name=op["name"], grids=list(grids), known=op["known"], word=r27, expected=op["expect"],
                         word_ok=ok_word,
                         jacobi_equals_unscaled=scal_eq, lowest=vals, ok=ok))
    # the failing inputs (P5): -D1 - (j11^2/R^2 + 0.001) on 3000 radii from 1e-7, known count 1
    j11 = _jzero_nu(1.0)
    bm = scalar_blocks(grids[fail_grid], 1, lambda x: -(j11 ** 2 / WALL ** 2 + 1e-3) + 0 * x)
    gs = np.sqrt(bm["G"][:, 0])
    diagn = np.real(bm["D"][:, 0, 0]) / gs ** 2
    floor = 1e-12 + 1e-8 * float(np.max(diagn))
    c_floor = count(bm, -floor)[0]
    bm_ns = dict(bm, C=np.zeros_like(bm["C"]))
    c_noschur = count(bm_ns, -3e-4)[0]
    c_true = count(bm, -3e-4)[0]
    d = {"id": "C-21", "met": bool(met), "try": try_n, "reads": rows, "worst_rel_float64_vs_40_digits": worst_rel,
         "bar_rel": 5e-10, "plan_time": dict(rel="1.1e-12 to 3.5e-11 (P1r); 4.3e-11 independent"),
         "fail_input": "the floor of section 4 and the count without the Schur update (P5)",
         "fail_reads": dict(floor=floor, count_below_floor=c_floor, count_without_schur_at_m3e4=c_noschur,
                            count_true=c_true, plan=dict(floor=5.4e10, count_below_floor=0, count_without_schur=0)),
         "fail_input_fails": bool(c_floor != c_true and c_noschur != c_true),
         "fail_input_as_plan_says": bool(c_floor == 0 and c_noschur == 0 and c_true == 1)}
    return _write_ctl(out, d)


def control_C22(out, try_n=1, grids=None, ops=None):
    """C-22: the numbering rule (29) on the operators of C-21 and the free disk: every numbered value holds its known
    answer within e. Failing input: e without the cut term (at nu = 0.25 and 0.1, m = 0.01 the known answer falls
    outside; run)."""
    grids = grids or _grids5_r()
    ops = [o for o in (ops if ops is not None else c21_operators()) if o["known"] is not None]
    j11 = _jzero_nu(1.0)
    ops.append(dict(name="-D1 (the free disk)", n=1, V=lambda x: 0 * x, known=j11 ** 2 / WALL ** 2))
    rows = []
    met = True
    fails = []
    for op in ops:
        mu = {g: value_wide(scalar_blocks(grids[g], op["n"], op["V"])) for g in ("B", "C", "Cp")}
        e = abs(mu["C"] - mu["B"]) + abs(mu["C"] - mu["Cp"])
        numbered = e <= 0.1 * abs(mu["C"])
        inside = abs(mu["C"] - op["known"]) <= e
        ok = (not numbered) or inside
        met = met and ok
        e_fail = abs(mu["C"] - mu["B"])
        rows.append(dict(name=op["name"], known=op["known"], mu=mu, e=e, numbered=bool(numbered),
                         known_inside=bool(inside), ok=bool(ok), e_without_cut=e_fail,
                         known_inside_without_cut=bool(abs(mu["C"] - op["known"]) <= e_fail)))
        if op["name"] in ("F6 nu=0.25 m=0.01", "F6 nu=0.1 m=0.01"):
            fails.append(rows[-1])
    d = {"id": "C-22", "met": bool(met), "try": try_n, "reads": rows,
         "plan_time": dict(unnumbered="m = 1e-5, nu = 0.1 at 0.001, nu = 0.05"),
         "fail_input": "e without the cut term", "fail_reads": fails,
         "fail_input_fails": bool(any(not f["known_inside_without_cut"] for f in fails)),
         "fail_input_as_plan_says": bool(all(not f["known_inside_without_cut"] for f in fails))}
    return _write_ctl(out, d)


def disk_value(spec, R=WALL, digits=40):
    """the lowest eigenvalue of the operator on the disk of radius R with the wall held, independently of the grids,
    in `digits` digits: ("bessel", nu, c) for -Delta_n + V whose radial equation is Bessel's of order nu plus the
    constant c (j_{nu,1}^2 / R^2 + c); ("coulomb", Z) for -Delta_0 - Z / rho: the regular solution
    e^{-k rho} 1F1(1/2 - Z / (2 k); 1; 2 k rho) vanishing at R, the value -k^2 (the lowest root, k below Z)."""
    import mpmath as mp
    with mp.workdps(digits + 120):
        if spec[0] == "bessel":
            nu, c = spec[1], spec[2]
            j = mp.besseljzero(mp.mpf(nu), 1)
            v = j * j / mp.mpf(R) ** 2 + mp.mpf(c)
        else:
            Z = mp.mpf(spec[1])

            def f(k):
                return mp.hyp1f1(mp.mpf(0.5) - Z / (2 * k), 1, 2 * k * R)
            # the lowest root below Z by bisection on the sign (f(Z) = 1 > 0; f < 0 just below the root): robust
            # where f is huge; the working precision raised so that 1/2 - Z/(2k) is resolved near Z
            hi = Z
            lo = Z / 2
            while f(lo) > 0:
                lo = lo / 2
            for _ in range(400):
                mid = (lo + hi) / 2
                if f(mid) > 0:
                    hi = mid
                else:
                    lo = mid
                if hi - lo <= mp.mpf(10) ** (-(digits + 20)) * hi:
                    break
            k = (lo + hi) / 2
            v = -k * k
        return mp.nstr(v, digits), float(v)


def control_C22disk(out, try_n=1, grids=None, ops=None):
    """C-22-disk (named apart from C-22; it gates the supplementary read's numbering only): the numbering rule (29) on
    the operators of C-21 and the free disk, against each operator's eigenvalue on the disk of radius 8 with the wall
    held, computed independently of the grids in 40 digits (disk_value). Failing input: e without the cut term (it
    must fail: at nu = 0.25 and 0.1, m = 0.01, the disk value outside)."""
    grids = grids or _grids5_r()
    ops = [o for o in (ops if ops is not None else c21_operators()) if o["known"] is not None]
    j11 = _jzero_nu(1.0)
    ops.append(dict(name="-D1 (the free disk)", n=1, V=lambda x: 0 * x, known=j11 ** 2 / WALL ** 2,
                    disk=("bessel", 1.0, 0.0)))
    rows = []
    met = True
    fails = []
    for op in ops:
        dstr, dval = disk_value(op["disk"])
        mu = {g: value_wide(scalar_blocks(grids[g], op["n"], op["V"])) for g in ("B", "C", "Cp")}
        e = abs(mu["C"] - mu["B"]) + abs(mu["C"] - mu["Cp"])
        numbered = e <= 0.1 * abs(mu["C"])
        inside = abs(mu["C"] - dval) <= e
        ok = (not numbered) or inside
        met = met and ok
        e_fail = abs(mu["C"] - mu["B"])
        rows.append(dict(name=op["name"], plan_known=op["known"], disk_value=dstr, mu=mu, e=e, numbered=bool(numbered),
                         disk_inside=bool(inside), ok=bool(ok), e_without_cut=e_fail,
                         disk_inside_without_cut=bool(abs(mu["C"] - dval) <= e_fail)))
        if op["name"] in ("F6 nu=0.25 m=0.01", "F6 nu=0.1 m=0.01"):
            fails.append(rows[-1])
    d = {"id": "C-22-disk", "kind": "gates the supplementary read's numbering (readout 2) only", "met": bool(met),
         "try": try_n, "reads": rows, "digits": 40,
         "fail_input": "e without the cut term", "fail_reads": fails,
         "fail_input_fails": bool(any(not f["disk_inside_without_cut"] for f in fails)),
         "fail_input_as_plan_says": bool(all(not f["disk_inside_without_cut"] for f in fails))}
    return _write_ctl(out, d)


def control_C23(out, try_n=1, radii=(3000, 1500), walls=(2.0, 8.0, 32.0, 128.0, 471.0)):
    """C-23: the wall rule on the four operators of P4 at the walls 2, 8, 32, 128, 471 on 1500 and 3000 radii: their
    words of P4. Failing input: the wall-8 value given at every wall (the free disk reads DOES NOT FOLLOW THE WALL;
    run). The values by bisection over a wide bracket, as P4 computed them."""
    ops = (("-D1 (free disk)", 1, lambda x: 0 * x, "FOLLOWS THE WALL"),
           ("-D0 + rho^2", 0, lambda x: x * x, "DOES NOT FOLLOW THE WALL"),
           ("-D0 - 1/rho", 0, lambda x: -1.0 / x, "DOES NOT FOLLOW THE WALL"),
           ("-D0 + 100 [rho < 0.1]", 0, lambda x: 100.0 * (x < 0.1), "FOLLOWS THE WALL"))
    rows = []
    met = True
    fail_ok = True
    for name, n, V, known in ops:
        muC = {R: value_wide(scalar_blocks(np.concatenate([[0.0], np.geomspace(1e-7, R, radii[0])]), n, V), lo=-1e3,
                             hi=1e3) for R in walls}
        muB = {R: value_wide(scalar_blocks(np.concatenate([[0.0], np.geomspace(1e-7, R, radii[1])]), n, V), lo=-1e3,
                             hi=1e3) for R in walls}
        w = wall_rule(muC, muB)
        ok = w["word"] == known
        met = met and ok
        fk = wall_rule({R: muC[8.0] for R in muC}, {R: muB[8.0] for R in muB})
        rows.append(dict(name=name, muC=muC, muB=muB, word=w, known=known, ok=ok, fail_word=fk["word"]))
        if name.startswith("-D1"):
            fail_ok = fk["word"] == "DOES NOT FOLLOW THE WALL"
    d = {"id": "C-23", "met": bool(met), "try": try_n, "reads": rows,
         "fail_input": "the wall-8 value given at every wall",
         "fail_input_fails": bool(rows[0]["fail_word"] != rows[0]["known"]),
         "fail_input_as_plan_says": bool(fail_ok),
         "note": "the rule of readout 3 (walls 8 to 471; the wall 2 printed only), as the run applies it"}
    return _write_ctl(out, d)


# ============================================================================= C-25: IH2 against independent evaluations
def closed_X10(r, delta):
    """the closed form of (4) at zero coupling (IE's seed) as a ten-entry field"""
    cfg = RD.cfg70("EC", delta)
    X6 = RAD.seed_1d(RAD.Grid1D(np.asarray(r), "a1"), cfg)
    X10 = np.zeros((len(r), 10))
    X10[:, :6] = X6
    return X10


def twist_closed(r, X10, cfg, nodal=False):
    """the number-0 twist block at zero coupling by its closed formula: the quartic's form
    16 kappa beta (phi_i phi_j' + phi_i' phi_j) / rho^2 plus the pin's term 4 H (u~ - b0) phi_i phi_j / u~ at the Gauss
    points (nodal: IE's nodal pin in its place, C-25 (a)'s failing input). Returns D (N), C (N - 1) and the largest
    single term entering each entry."""
    kap, Hp, b0 = cfg["kappa"], cfg["H"], cfg["delta"] / 2.0
    N = len(r)
    u = X10[:, 1]
    D = np.zeros(N)
    C = np.zeros(N - 1)
    TD = np.zeros(N)
    TC = np.zeros(N - 1)
    for k in range(N - 1):
        L = r[k + 1] - r[k]
        up = (u[k + 1] - u[k]) / L
        for q in range(6):
            t = GX6[q]
            rho = r[k] + t * L
            w = 2.0 * np.pi * GW6[q] * L * rho
            ut = (1 - t) * u[k] + t * u[k + 1]
            beta = ut * up
            ph = (1 - t, t)
            dph = (-1.0 / L, 1.0 / L)
            for i in range(2):
                for j in range(2):
                    qt = w * 16.0 * kap * beta * (ph[i] * dph[j] + dph[i] * ph[j]) / rho ** 2
                    if nodal:
                        node = k + i
                        pt = (w * 4.0 * Hp * (ut - b0) * ph[i] / u[node]) if (i == j and u[node] > 0) else 0.0
                    else:
                        pt = w * 4.0 * Hp * (ut - b0) * ph[i] * ph[j] / ut
                    # the single terms that enter: the quartic's, and the two pieces of the pin's term,
                    # 4 H u~ phi phi / u~ and 4 H b0 phi phi / u~ (before their difference)
                    big = max(abs(qt), abs(w * 4.0 * Hp * ph[i] * ph[j]), abs(w * 4.0 * Hp * b0 * ph[i] * ph[j] / ut))
                    if i == j:
                        D[k + i] += qt + pt
                        TD[k + i] = max(TD[k + i], big)
                    elif i == 0:
                        C[k] += qt + pt
                        TC[k] = max(TC[k], big)
    return D, C, TD, TC


def c25a(grids=GRID_ORDER, deltas=(0.03, 0.01), rs=None):
    out = []
    met = True
    fail = True
    for dl in deltas:
        cfg = RD.cfg70("EC", dl)
        for g in grids:
            r = rs[g] if rs else grid_r(g)
            X10 = closed_X10(r, dl)
            hs = local_hessians(X10, r, cfg, sel=SEL_FULL, order=2)
            N = len(r)
            D = np.zeros((N, 1, 1), complex)
            C = np.zeros((N - 1, 1, 1), complex)
            _assemble(hs["h"], r, SEL_FULL, np.array([2], np.int64), 0.0, False, kc_matrix(), D, C)
            del hs
            Dc, Cc, TD, TC = twist_closed(r, X10, cfg)
            ih_d, ih_c = np.real(D[1:N - 1, 0, 0]), np.real(C[1:N - 2, 0, 0])
            okd = (np.abs(ih_d - Dc[1:N - 1]) <= 1e-10 * np.abs(Dc[1:N - 1])) | \
                  (np.abs(ih_d - Dc[1:N - 1]) <= 1e-12 * TD[1:N - 1])
            okc = (np.abs(ih_c - Cc[1:N - 2]) <= 1e-10 * np.abs(Cc[1:N - 2])) | \
                  (np.abs(ih_c - Cc[1:N - 2]) <= 1e-12 * TC[1:N - 2])
            Dn, Cn, _, _ = twist_closed(r, X10, cfg, nodal=True)
            fdn = (np.abs(ih_d - Dn[1:N - 1]) <= 1e-10 * np.abs(Dn[1:N - 1])) | \
                  (np.abs(ih_d - Dn[1:N - 1]) <= 1e-12 * TD[1:N - 1])
            ok = bool(np.all(okd) and np.all(okc))
            met = met and ok
            fail = fail and not bool(np.all(fdn))
            rel = np.abs(ih_d - Dc[1:N - 1]) / np.maximum(np.abs(Dc[1:N - 1]), 1e-300)
            out.append(dict(delta=dl, grid=g, met=ok, entries_outside=int(np.sum(~okd) + np.sum(~okc)),
                            exact_zero_diagonals=int(np.sum(Dc[1:N - 1] == 0.0)),
                            largest_rel_nonzero=float(np.max(rel[Dc[1:N - 1] != 0])) if np.any(Dc[1:N - 1] != 0)
                            else 0.0, fail_entries_outside=int(np.sum(~fdn))))
    return dict(met=bool(met), reads=out, bar="1e-10 relative per entry, or 1e-12 of the largest single term",
                fail_input="the nodal pin's term in the closed formula", fail_input_fails=bool(fail),
                fail_input_as_plan_says=bool(fail))


def frozen_p3(r, X10, n, b0, corot=True):
    """the frozen block (the pair's traceless part u, v) at zero coupling by angle sampling with hyper-dual numbers
    in the real cos / sin amplitudes (P3's assembly, written again): density 8 det^2 + 2 (|p| - b0)^2, det the
    Jacobian of p in (rho, phi / rho) with the co-rotation. Returns the element matrices (ne, 2 nd, 2 nd) with the
    local unknowns ordered (side, part u or v, cos or sin)."""
    nphi = 4 * abs(n) + 8
    phi = 2 * np.pi * np.arange(nphi) / nphi
    comps = [(0, np.cos(n * phi)), (1, np.cos(n * phi))] if n == 0 else \
        [(0, np.cos(n * phi)), (0, np.sin(n * phi)), (1, np.cos(n * phi)), (1, np.sin(n * phi))]
    nd = len(comps)
    u = X10[:, 1]
    L = np.diff(r)
    T = GX6[None, :, None]
    rho = r[:-1, None, None] + T * L[:, None, None]
    wq = (GW6[None, :, None] * L[:, None, None] * rho) * (2 * np.pi / nphi)
    bg = (1 - T) * u[:-1, None, None] + T * u[1:, None, None]
    bgp = ((u[1:] - u[:-1]) / L)[:, None, None] * np.ones_like(T)
    shape = (L.size, 6, nphi)
    one = np.ones(shape)
    z = np.zeros(shape)
    rot = 1.0 if corot else 0.0

    def field(dof):
        side, c = divmod(dof, nd)
        part, ang = comps[c]
        hat = (1 - T) if side == 0 else T
        dhat = (-1.0 if side == 0 else 1.0) / L[:, None, None]
        val = hat * ang[None, None, :] * one
        drv = dhat * ang[None, None, :] * one
        if n == 0:
            dang = np.zeros(nphi)
        else:
            dang = -n * np.sin(n * phi) if (c % 2 == 0) else n * np.cos(n * phi)
        dfv = hat * dang[None, None, :] * one
        return (val, z, drv, z, dfv, z) if part == 0 else (z, val, z, drv, z, dfv)
    F = [field(dd) for dd in range(2 * nd)]
    El = np.zeros((L.size, 2 * nd, 2 * nd))
    for i in range(2 * nd):
        for j in range(i, 2 * nd):
            fi, fj = F[i], F[j]
            pre = HD(bg * one, fi[0], fj[0])
            pim = HD(z, fi[1], fj[1])
            prr = HD(bgp * one, fi[2], fj[2])
            pri = HD(z, fi[3], fj[3])
            pfr = HD(z, fi[4], fj[4]) - pim * rot
            pfi = HD(z, fi[5], fj[5]) + pre * rot
            det = (prr * pfi - pri * pfr) / (rho * one)
            r2 = pre * pre + pim * pim
            ab = r2.sqrt(np.sqrt)
            dens = det * det * 8.0 + (ab - b0) * (ab - b0) * 2.0
            v = np.sum(wq * dens.d, axis=(1, 2))
            El[:, i, j] = v
            El[:, j, i] = v
    return El, nd


def c25b(grid="A", delta=0.03, numbers=(0, 1, 2, 3), r=None):
    """C-25 (b): the frozen block at numbers 0 to 3 on the closed form at zero coupling, IH2's assembly against P3's
    hyper-dual angle-sampled assembly, within 1e-10 of the largest entry. Failing input: the co-rotation term
    dropped from IH2's assembly."""
    r = grid_r(grid) if r is None else r
    X10 = closed_X10(r, delta)
    cfg = RD.cfg70("EC", delta)
    hs = local_hessians(X10, r, cfg, sel=SEL_FULL, order=2)
    b0 = delta / 2.0
    reads = []
    met = True
    fail = True
    N = len(r)
    for n in numbers:
        El, nd = frozen_p3(r, X10, n, b0)
        res = {}
        for corot in (True, False):
            Kc = kc_matrix(1.0 if corot else 0.0)
            ents = np.array([1, 2], np.int64)
            # one element at a time: IH2's element matrices on (u, v)
            diff = 0.0
            scale = float(np.max(np.abs(El)))
            for k in range(0, N - 1):
                rr = r[k:k + 2].copy()
                hk = dict(h=hs["h"][k:k + 1], sel=hs["sel"])
                D = np.zeros((2, 2, 2), complex)
                C = np.zeros((1, 2, 2), complex)
                _assemble(hk["h"], rr, SEL_FULL, ents, float(n), n != 0, Kc, D, C)
                Ez = np.zeros((4, 4), complex)
                Ez[:2, :2] = D[0]
                Ez[2:, 2:] = D[1]
                Ez[:2, 2:] = C[0]
                Ez[2:, :2] = np.conj(C[0].T)
                if n == 0:
                    Er = np.real(Ez)
                    Ep = El[k]
                else:
                    # the real form: Z = a - i b for the (cos, sin) amplitudes; local order (side, part, cos/sin)
                    Mm = np.zeros((4, 8), complex)
                    for side in range(2):
                        for part in range(2):
                            row = 2 * side + part
                            Mm[row, 4 * side + 2 * part + 0] = 1.0
                            Mm[row, 4 * side + 2 * part + 1] = -1j
                    Er = np.real(np.conj(Mm.T) @ Ez @ Mm)
                    Ep = El[k]
                diff = max(diff, float(np.max(np.abs(Er - Ep))))
            res[corot] = diff / scale
        ok = res[True] <= 1e-10
        met = met and ok
        fail = fail and res[False] > 1e-10
        reads.append(dict(number=n, rel_diff=res[True], fail_rel_diff=res[False], met=bool(ok)))
    return dict(met=bool(met), grid=grid, delta=delta, reads=reads, bar="1e-10 of the largest entry (every element)",
                fail_input="the co-rotation term dropped", fail_input_fails=bool(fail),
                fail_input_as_plan_says=bool(fail), plan_time=dict(fail_rel=2.6e3))


def c25c(n_list=(1, 3), K=0.5, delta=0.03, eps_div=10, radii=30):
    """C-25 (c): the vacuum diag(g, delta, 0, 1), no winding, per number, against the scalar radial problem: on
    eigenvalue directions the pencil (2 K c S_n + 2 H M_c, M_l), c = 1 for each pair's sum and c = w(Delta_P) for
    each pair's difference; on off-diagonal entries exactly zero (A2). Failing input: the unweighted term."""
    r = np.concatenate([[0.0], np.geomspace(1e-3, 8.0, radii)])
    cfg = RD.cfg70("E", delta, K, "A2", eps_div)
    eps = cfg["eps"]
    X10 = np.zeros((len(r), 10))
    X10[:, 0] = delta / 2
    X10[:, 1] = delta / 2
    Kc0 = kc_matrix(0.0)
    N = len(r)
    # the scalar pieces, written apart: S_n, M_c (consistent) and M_l (lumped), tridiagonal
    L = np.diff(r)

    def scal(n):
        S = np.zeros((N, N))
        Mc = np.zeros((N, N))
        for k in range(N - 1):
            for q in range(6):
                t = GX6[q]
                rho = r[k] + t * L[k]
                w = GW6[q] * L[k] * rho
                ph = np.array([1 - t, t])
                dph = np.array([-1.0, 1.0]) / L[k]
                idx = [k, k + 1]
                S[np.ix_(idx, idx)] += w * (np.outer(dph, dph) + n * n / rho ** 2 * np.outer(ph, ph))
                Mc[np.ix_(idx, idx)] += w * np.outer(ph, ph)
        return S, Mc, np.diag(lumped_area(r))

    def wf(D):
        return D ** 4 / (D ** 4 + eps ** 4)
    dirs = {"pair sum (s)": ({0: 1.0}, 1.0), "pair difference (u)": ({1: 1.0}, wf(delta)),
            "(time, director) sum": ({3: 1.0, 4: 1.0}, 1.0),
            "(time, director) difference": ({3: 1.0, 4: -1.0}, wf(TM.G_TIME - 1.0)),
            "v": ({2: 1.0}, 0.0), "m03": ({5: 1.0}, 0.0)}
    anti_dirs = {"a13": ({6: 1.0}, 0.0), "a23": ({7: 1.0}, 0.0), "a01": ({8: 1.0}, 0.0), "a02": ({9: 1.0}, 0.0)}
    out = []
    met = True
    fail_any = False
    for iv in (0, 1):
        hs = local_hessians(X10, r, cfg, sel=SEL_FULL, order=2, iv=iv, Kc=Kc0)
        for n in n_list:
            S, Mc, Ml = scal(n)
            for dset, ents_, nu in ((dirs, PERIODIC, float(n)), (anti_dirs, ANTI, n + 0.5)):
                Dm = np.zeros((N, len(ents_), len(ents_)), complex)
                Cm = np.zeros((N - 1, len(ents_), len(ents_)), complex)
                _assemble(hs["h"], r, SEL_FULL, np.array(ents_, np.int64), nu, True, Kc0, Dm, Cm)
                Hfull = np.zeros((N * len(ents_), N * len(ents_)), complex)
                m_ = len(ents_)
                for k in range(N):
                    Hfull[k * m_:(k + 1) * m_, k * m_:(k + 1) * m_] = Dm[k]
                    if k < N - 1:
                        Hfull[k * m_:(k + 1) * m_, (k + 1) * m_:(k + 2) * m_] = Cm[k]
                        Hfull[(k + 1) * m_:(k + 2) * m_, k * m_:(k + 1) * m_] = np.conj(Cm[k].T)
                for name, (vec, c) in dset.items():
                    v = np.zeros(m_)
                    for e, a in vec.items():
                        v[list(ents_).index(e)] = a
                    P = np.kron(np.eye(N), v[:, None])
                    Hd = np.real(P.T @ Hfull @ P)
                    nv = float(sum(FRO[e] * a * a for e, a in vec.items()))
                    S2, Mc2, _ = scal(nu)
                    # z^H H z = pi int Y^H h Y: the pencil per direction is pi nv (2 K c S + 2 H M_c), pi nv M_l
                    pin_scale = float(np.max(np.abs(np.pi * nv * 2.0 * cfg["H"] * Mc2)))
                    if c != 0.0:
                        want = np.pi * nv * (2.0 * K * c * S2 + 2.0 * cfg["H"] * Mc2)
                        scale = max(float(np.max(np.abs(want))), 1e-300)
                        dev = float(np.max(np.abs(Hd - want))) / scale
                    else:
                        dev = float(np.max(np.abs(Hd))) / pin_scale
                    ok = dev <= 1e-9
                    if iv == 0:
                        met = met and ok
                    else:
                        fail_any = fail_any or not ok
                    out.append(dict(form="(18)" if iv == 0 else "unweighted (the failing input)", number=nu,
                                    direction=name, c=c, rel_dev=dev, ok=bool(ok)))
    return dict(met=bool(met), reads=out, bar="1e-9 relative (zero directions: of the pin's mass scale)",
                fail_input="A2's weight on a pair's gap gradient replaced by 1 (the unweighted term)",
                fail_input_fails=bool(fail_any), fail_input_as_plan_says=bool(fail_any))


def c25d(delta=0.03, eps_div=10, bs=(1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-11, 1e-12)):
    """C-25 (d): A2's local Hessian alone (the quartic and the pin set to zero) at the line's near-axis point (s = b0,
    the slots at the vacuum, d_rho u = sqrt(b0 / 2), the closed form's slope at the axis, the other derivatives zero,
    rho = 1e-3) with the weak half-gap b from 1e-2 to 1e-12: every block (the nine 10 x 10 blocks of (x, d_rho x,
    D_phi x / rho)) settles between 1e-8 and 1e-12 within 1e-6 of the size (Frobenius norm) of the term's local
    Hessian at 1e-12. Failing input: the gap term written through Delta = 2|q| with a division by |q|."""
    cfg = RD.cfg70("E", delta, 1.0, "A2", eps_div)
    cfg = dict(cfg, kappa=0.0, H=0.0)
    prm = dens_prm(cfg)
    Kc = kc_matrix()
    rho = 1e-3
    res = {}
    for iv in (0, 2):
        Hs = {}
        for b in bs:
            x = np.zeros(10)
            x[:6] = [delta / 2, b, 0.0, 0.0, 0.0, 0.0]
            a = np.zeros(10)
            a[1] = np.sqrt(delta / 4.0)        # the closed form's slope at the axis, b ~ rho sqrt(b0 / 2)
            vin = np.concatenate([x, a, Kc @ x / rho])
            J = np.zeros((_NJ, 931))
            supp = np.array([6, 7, 8, 9, 16, 17, 18, 19, 26, 27, 28, 29], np.int64)
            _dens_jet(J, vin, SEL_FULL, 30, 2, prm, np.array([iv], np.int64), supp, 12, sylvester_inv(x, prm[4]))
            Hs[b] = (J[0, 31:] + J[1, 31:] + J[2, 31:]).reshape(30, 30)
        ref = Hs[bs[-1]]
        size = float(np.linalg.norm(ref))
        worst = 0.0
        for b in bs:
            if b <= 1e-8 and np.all(np.isfinite(Hs[b])):
                for i in range(3):
                    for j in range(3):
                        blk = Hs[b][10 * i:10 * i + 10, 10 * j:10 * j + 10] - ref[10 * i:10 * i + 10, 10 * j:10 * j + 10]
                        worst = max(worst, float(np.linalg.norm(blk)) / size)
            elif b <= 1e-8:
                worst = float("inf")
        res[iv] = dict(worst=worst, finite=bool(all(np.all(np.isfinite(h)) for h in Hs.values())))
    met = res[0]["worst"] <= 1e-6
    fails = not (res[2]["worst"] <= 1e-6)
    note = None if fails else ("the failing input the plan derived does not fail: in exact second-derivative "
                               "arithmetic the division form is the same function; C-25 (d) was not shown able to "
                               "fail.")
    return dict(met=bool(met), worst_move_over_size=res[0]["worst"], fail_worst=res[2]["worst"], fail_note=note,
                fail_finite=res[2]["finite"], bar="1e-6 of the Hessian's size, b from 1e-8 to 1e-12",
                fail_input="the gap term through Delta = 2|q| with a division by |q|", fail_input_fails=bool(fails),
                fail_input_as_plan_says=bool(fails))


def c25e(key="E-A2-e10-K0.051-d0.03", grid="B", r=None, cfg=None):
    """C-25 (e): for rho >= 1e-3, the number-0 rest block (s, u, e0, e3, m03) of IH2 against central differences of
    IE's gradient (m5_70_radial.energy70) on IE's seed (the closed form) of the key, at two steps h and h / 4 that
    agree within 1e-6 (of the row's largest entry). Failing input: the same check at the first node (P3h)."""
    cfg = key_cfg(key) if cfg is None else cfg
    r = grid_r(grid) if r is None else r
    X10 = closed_X10(r, cfg["delta"])
    N = len(r)
    g1 = RAD.Grid1D(r, "a3")
    ents = (0, 1, 3, 4, 5)
    hs = local_hessians(X10, r, cfg, sel=SEL_FULL, order=2)
    D = np.zeros((N, 5, 5), complex)
    C = np.zeros((N - 1, 5, 5), complex)
    _assemble(hs["h"], r, SEL_FULL, np.array(ents, np.int64), 0.0, False, kc_matrix(), D, C)
    del hs
    D, C = np.real(D), np.real(C)
    b0 = cfg["delta"] / 2.0
    b = np.abs(X10[:, 1])
    step = 1e-5 * np.maximum(b, 1e-3 * b0)

    def fd_cols(fac, nodes):
        out = {}
        for e_i, e in enumerate(ents):
            for col in range(3):
                sel_nodes = [k for k in nodes if k % 3 == col]
                if not sel_nodes:
                    continue
                P = np.zeros((N, 6))
                for k in sel_nodes:
                    P[k, e] = fac * step[k]
                _, Gp = RD.energy70(X10[:, :6] + P, g1, cfg)
                _, Gm = RD.energy70(X10[:, :6] - P, g1, cfg)
                for k in sel_nodes:
                    out[(k, e_i)] = (Gp - Gm) / (2 * fac * step[k])
        return out
    far = [k for k in range(1, N - 1) if r[k] >= 1e-3]
    worst_steps = 0.0
    worst_ih = 0.0
    for nodes, tag in ((far, "far"), ([1], "first")):
        A1 = fd_cols(1.0, nodes)
        A2 = fd_cols(0.25, nodes)
        ws = wi = 0.0
        for (k, e_i), col in A1.items():
            col2 = A2[(k, e_i)]
            # the column k of the Hessian restricted to the neighbors k - 1, k, k + 1 and the rest entries
            rows_ = []
            ih = []
            for kk in (k - 1, k, k + 1):
                if kk < 0 or kk >= N - 1:
                    continue
                for f_i, f in enumerate(ents):
                    rows_.append((col[kk, f], col2[kk, f]))
                    if kk == k:
                        ih.append(D[k, f_i, e_i])
                    elif kk == k - 1:
                        ih.append(C[k - 1, f_i, e_i])
                    else:
                        ih.append(C[k, e_i, f_i])
            v1 = np.array([a for a, _ in rows_])
            v2 = np.array([c for _, c in rows_])
            ihv = np.array(ih)
            sc = max(float(np.max(np.abs(v2))), float(np.max(np.abs(ihv))), float(np.max(np.abs(D[k]))), 1e-300)
            ws = max(ws, float(np.max(np.abs(v1 - v2))) / sc)
            wi = max(wi, float(np.max(np.abs(ihv - v2))) / sc)
        if tag == "far":
            worst_steps, worst_ih = ws, wi
        else:
            fail_steps, fail_ih = ws, wi
    met = worst_steps <= 1e-6 and worst_ih <= 1e-6
    fails = not (fail_steps <= 1e-6 and fail_ih <= 1e-6)
    return dict(met=bool(met), key=key, grid=grid, background="IE's seed (the closed form)", steps_agree=worst_steps,
                ih2_vs_differences=worst_ih, bar="1e-6 of the largest entry of the column or of the node's diagonal block",
                fail_input="the same check at the first node", fail_steps_agree=fail_steps, fail_ih2=fail_ih,
                fail_input_fails=bool(fails), fail_input_as_plan_says=bool(fails))


def _entry_mats():
    Es = []
    for e in range(10):
        M = np.zeros((4, 4))
        if e == 0:
            M[1, 1] = M[2, 2] = 1.0
        elif e == 1:
            M[1, 1], M[2, 2] = 1.0, -1.0
        else:
            i, j = {2: (1, 2), 3: (0, 0), 4: (3, 3), 5: (0, 3), 6: (1, 3), 7: (2, 3), 8: (0, 1), 9: (0, 2)}[e]
            M[i, j] = M[j, i] = 1.0
        Es.append(M)
    return np.array(Es)


def synthetic_wound(r):
    """C-25 (f)'s background: a smooth wound sector field with a half-gap of order one away from the axis"""
    X = np.zeros((len(r), 10))
    X[:, 0] = 0.1 + 0.02 * r
    X[:, 1] = 0.3 * np.tanh(r / 0.4)
    X[:, 3] = 0.05 * np.sin(r)
    X[:, 4] = -0.04 * np.cos(r)
    return X


def energy_lab(rr, X10, cfg, ents, nu, Z, nphi, base=None, samples=False):
    """an independent evaluation of the energy of one element: the field built in the lab frame,
    M = U(phi/2) (Mt + Re[Z e^{i nu phi}]) U(phi/2)^T, sampled in angle, the density by the eigen-decomposition
    path of m5_70_regular (A2), the quartic of the lab derivatives, the pin by eigvalsh."""
    import m5_70_regular as REG
    Es = _entry_mats()
    t0 = cfg["t0"]
    dt = TM.d_target(cfg)
    phi = 2 * np.pi * np.arange(nphi) / nphi
    L = rr[1] - rr[0]
    Mc = np.zeros((4, 4))
    Mc[0, 0], Mc[3, 3] = t0, 1.0
    Jm = TM.J_PAIR
    E = 0.0
    out_s = []
    for q in range(6):
        t = GX6[q]
        rho = rr[0] + t * L
        w = 2 * np.pi * GW6[q] * L * rho / nphi
        x = (1 - t) * X10[0] + t * X10[1]
        a = (X10[1] - X10[0]) / L
        Zt = (1 - t) * Z[0] + t * Z[1]
        Zp = (Z[1] - Z[0]) / L
        ph = np.exp(1j * nu * phi)
        pert = np.real(Zt[None, :] * ph[:, None])
        dpert = np.real(Zp[None, :] * ph[:, None])
        fpert = np.real(1j * nu * Zt[None, :] * ph[:, None])
        Mt = Mc + np.einsum("e,eij->ij", x, Es)
        Mt = Mt[None] + np.einsum("pk,kij->pij", pert, Es[list(ents)])
        Ar = np.einsum("e,eij->ij", a, Es)[None] + np.einsum("pk,kij->pij", dpert, Es[list(ents)])
        Af = np.einsum("pk,kij->pij", fpert, Es[list(ents)]) + 0.5 * (Jm @ Mt - Mt @ Jm)
        c, s = np.cos(phi / 2), np.sin(phi / 2)
        U = np.zeros((nphi, 4, 4))
        U[:, 0, 0] = U[:, 3, 3] = 1.0
        U[:, 1, 1], U[:, 1, 2], U[:, 2, 1], U[:, 2, 2] = c, -s, s, c
        Ut = np.transpose(U, (0, 2, 1))
        M = U @ Mt @ Ut
        Dr = U @ Ar @ Ut
        Df = U @ Af @ Ut / rho
        C = Dr @ Df - Df @ Dr
        quart = cfg["kappa"] * np.sum(C * C, axis=(1, 2))
        lam = np.linalg.eigvalsh(M)
        pin = cfg["H"] * np.sum((lam - dt[None, :]) ** 2, axis=1)
        Fk = REG.eig_dens(M, [Dr, Df], cfg["eps"], "A2", need_grad=False) if cfg["K"] else 0.0
        fq = quart + cfg["K"] * Fk + pin
        if samples:
            out_s.append(fq)
        elif base is not None:
            # the energy's change against the unperturbed samples, summed per sample (no whole-element subtraction)
            E += w * float(np.sum(fq - base[q]))
        else:
            E += w * float(np.sum(fq))
    return out_s if samples else E


def c25f(numbers=None, element_rho=1.0, h1=5e-5, cfg=None):
    """C-25 (f): the assembled blocks at half-integer numbers and at integer numbers 1 and above against second
    differences of the independent angle-sampled evaluation energy_lab, on one element of the synthetic wound
    background where the half-gap is of order one, at two steps h and h / 2 that agree within 1e-6, within 1e-6 per
    entry (of the element matrix's largest entry); the steps h = 5e-5 / max(1, nu) and h / 2. The energy differences
    are summed per angle sample against the unperturbed sample (try 2: the whole-element energies subtracted lost
    digits as nu grew). Failing input: the co-rotation term dropped on the antiperiodic entries (derived)."""
    cfg = dict(RD.cfg70("E", 0.2, 0.5, "A2", 4), kappa=1.0) if cfg is None else cfg
    rg = np.concatenate([[0.0], np.geomspace(1e-3, 3.0, 40)])
    k = int(np.argmin(np.abs(rg - element_rho)))
    rr = rg[k:k + 2].copy()
    X10 = synthetic_wound(rr)
    hs = local_hessians(X10, rr, cfg, sel=SEL_FULL, order=2)
    if numbers is None:
        numbers = [("n", float(n)) for n in range(1, 13)] + [("h", k_ + 0.5) for k_ in range(12)]
    reads = []
    met = True
    fail_any = False
    for kind, nu in numbers:
        ents = PERIODIC if kind == "n" else ANTI
        mb = len(ents)
        res = {}
        for anti in (1.0, 0.0):
            if kind == "n" and anti == 0.0:
                continue
            Kc = kc_matrix(1.0, anti)
            D = np.zeros((2, mb, mb), complex)
            C = np.zeros((1, mb, mb), complex)
            _assemble(hs["h"], rr, SEL_FULL, np.array(ents, np.int64), nu, True, Kc, D, C)
            Ez = np.zeros((2 * mb, 2 * mb), complex)
            Ez[:mb, :mb] = D[0]
            Ez[mb:, mb:] = D[1]
            Ez[:mb, mb:] = C[0]
            Ez[mb:, :mb] = np.conj(C[0].T)
            Mm = np.hstack([np.eye(2 * mb), 1j * np.eye(2 * mb)])
            res[anti] = np.real(np.conj(Mm.T) @ Ez @ Mm)
        nphi = 4 * int(np.ceil(nu)) + 24
        nd = 4 * mb
        hn = h1 / max(1.0, nu)       # the amplitude scaled by the number: its angular gradient held

        base = energy_lab(rr, X10, cfg, ents, nu, np.zeros((2, mb), complex), nphi, samples=True)

        def Efun(y):
            Z = (y[:2 * mb] + 1j * y[2 * mb:]).reshape(2, mb)
            return energy_lab(rr, X10, cfg, ents, nu, Z, nphi, base=base)
        FD = {}
        for h in (hn, hn / 2):
            F = np.zeros((nd, nd))
            e0 = Efun(np.zeros(nd))
            for i in range(nd):
                ei = np.zeros(nd)
                ei[i] = h
                F[i, i] = (Efun(2 * ei) - 2 * e0 + Efun(-2 * ei)) / (4 * h * h)
                for j in range(i + 1, nd):
                    ej = np.zeros(nd)
                    ej[j] = h
                    F[i, j] = F[j, i] = (Efun(ei + ej) - Efun(ei - ej) - Efun(-ei + ej) + Efun(-ei - ej)) / (4 * h * h)
            FD[h] = F
        sc = float(np.max(np.abs(res[1.0])))
        steps = float(np.max(np.abs(FD[hn] - FD[hn / 2]))) / sc
        dev = float(np.max(np.abs(res[1.0] - FD[hn / 2]))) / sc
        ok = steps <= 1e-6 and dev <= 1e-6
        met = met and ok
        row = dict(number=nu, kind=kind, steps_agree=steps, rel_dev=dev, ok=bool(ok))
        if 0.0 in res:
            fdev = float(np.max(np.abs(res[0.0] - FD[hn / 2]))) / sc
            row["fail_rel_dev"] = fdev
            fail_any = fail_any or fdev > 1e-6
        reads.append(row)
    return dict(met=bool(met), reads=reads, element=[float(rr[0]), float(rr[1])],
                background="synthetic wound sector field: s = 0.1 + 0.02 rho, u = 0.3 tanh(rho / 0.4), "
                           "e0 = 0.05 sin rho, e3 = -0.04 cos rho; A2, K = 0.5, delta = 0.2, eps = delta / 4",
                bar="1e-6 per entry of the element matrix's largest entry; the two steps likewise",
                fail_input="the co-rotation term dropped on the antiperiodic entries",
                fail_input_fails=bool(fail_any), fail_input_as_plan_says=bool(fail_any))


# ============================================================================= S-25d (a supplementary check, not a
# control of the plan): A2's local Hessian against a 60-digit independent evaluation at every (delta, eps) of the units
S25D_PAIRS = tuple((d, d / div) for d in (0.03, 0.01, 0.003) for div in (10, 30))
S25D_BS = tuple(10.0 ** -k for k in range(2, 13))
S25D_FD_STEP = 1e-6


def _s25d_point(delta, b):
    """the point family of C-25 (d) (reading R9): s = b0, u = b, slots at the vacuum, d_rho u = sqrt(b0 / 2), the other
    derivatives zero, rho = 1e-3"""
    x = np.zeros(10)
    x[:6] = [delta / 2, b, 0.0, 0.0, 0.0, 0.0]
    a = np.zeros(10)
    a[1] = np.sqrt(delta / 4.0)
    return np.concatenate([x, a, kc_matrix() @ x / 1e-3]), x


def _jet_hessian(vin, x, prm, order=2):
    supp = np.array([6, 7, 8, 9, 16, 17, 18, 19, 26, 27, 28, 29], np.int64)
    J = np.zeros((_NJ, 931 if order == 2 else 31))
    rc = _dens_jet(J, vin, SEL_FULL, 30, order, prm, np.array([0], np.int64), supp, 12, sylvester_inv(x, prm[4]))
    if rc != 0:
        raise ValueError("not a sector point")
    g = J[0, 1:31] + J[1, 1:31] + J[2, 1:31]
    if order == 1:
        return g
    return (J[0, 31:] + J[1, 31:] + J[2, 31:]).reshape(30, 30)


def _proj_grad(vin, prm):
    """the term's first derivatives in float64 at any point (on or off the sector), by the projector path with one
    hyper-dual direction per input (the failing input of S-25d differences them)"""
    g = np.zeros(30)
    with np.errstate(all="ignore"):
        for j in range(30):
            v = [HD(float(x_)) for x_ in vin]
            v[j] = HD(float(vin[j]), 1.0, 0.0, 0.0)
            g[j] = float(dens_projector(v, prm).b)
    return g


def s25d(pairs=S25D_PAIRS, bs=S25D_BS, digits=60):
    """S-25d: A2's term alone (the quartic and the pin set to zero) by IH2's jets against the projector path in
    `digits` digits (written apart from the jets), at the point family of C-25 (d), every (delta, eps) pair of the
    units and the half-gaps 1e-2 to 1e-12: the Frobenius norm of the difference within 1e-10 of the reference's.
    Failing input (fixed before any run): the same Hessian from float64 central differences of the term's first
    derivatives with the fixed step 1e-6 (the first derivatives by the float64 projector path, since the shifted
    points leave the sector where the jets refuse). Printed per pair: how much the reference moves between
    the half-gaps 1e-8 and 1e-12, as a fraction of its size (the quantity C-25 (d) reads)."""
    import mpmath as mp
    reads = []
    met = True
    fail_any = False
    for delta, eps in pairs:
        cfg = dict(RD.cfg70("E", delta, 1.0, "A2", 10), eps=eps, kappa=0.0, H=0.0)
        prm = dens_prm(cfg)
        refs = {}
        for b in bs:
            vin, x = _s25d_point(delta, b)
            Hj = _jet_hessian(vin, x, prm)
            Hr = hessian_projector(vin, prm, list(range(30)), mp=mp, digits=digits)
            nr = float(np.linalg.norm(Hr))
            dev = float(np.linalg.norm(Hj - Hr)) / nr
            Hf = np.zeros((30, 30))
            for j in range(30):
                vp = vin.copy()
                vm = vin.copy()
                vp[j] += S25D_FD_STEP
                vm[j] -= S25D_FD_STEP
                Hf[:, j] = (_proj_grad(vp, prm) - _proj_grad(vm, prm)) / (2 * S25D_FD_STEP)
            fdev = float(np.linalg.norm(0.5 * (Hf + Hf.T) - Hr)) / nr
            ok = dev <= 1e-10
            met = met and ok
            fail_any = fail_any or not (fdev <= 1e-10)      # a value that is not finite does not meet the bar
            refs[b] = Hr
            reads.append(dict(delta=delta, eps=eps, b=b, rel_dev=dev, ok=bool(ok), fail_rel_dev=fdev, ref_norm=nr))
        small = [b for b in bs if b <= 1e-8]
        r12 = refs[min(bs)]
        move = max(float(np.linalg.norm(refs[b] - r12)) for b in small) / float(np.linalg.norm(r12)) if small else None
        reads.append(dict(delta=delta, eps=eps, print_reference_move_1e8_to_1e12_over_size=move))
    return dict(met=bool(met), reads=reads, digits=digits,
                bar="the Frobenius norm of the difference within 1e-10 of the reference Hessian's at that half-gap",
                fail_input="float64 central differences of the term's first derivatives, fixed step 1e-6",
                fail_input_fails=bool(fail_any), fail_input_as_plan_says=bool(fail_any))


def control_S25d(out, try_n=1, **kw):
    """S-25d, a supplementary check under its own name (added before any control ran); the rule
    stated then: if S-25d is not met after three tries, C-25 is treated as not met for IH2."""
    d = dict(id="S-25d", kind="a supplementary check, not a control of the plan", try_=None, **s25d(**kw))
    d.pop("try_")
    d["try"] = try_n
    d["rule"] = "if S-25d is not met after three tries, C-25 is treated as not met for IH2"
    return _write_ctl(out, d)


C25_PARTS = {"a": c25a, "b": c25b, "c": c25c, "d": c25d, "e": c25e, "f": c25f}


def control_C25(out, try_n=1, parts="abcdef", kw=None):
    """C-25 (a) to (f), each with its own met flag (section VII)"""
    res = {}
    kw = kw or {}
    for p in parts:
        try:
            res[p] = C25_PARTS[p](**kw.get(p, {}))
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(f"C-25 ({p}) raised: {type(e).__name__}: {e}") from e
    d = {"id": "C-25", "met": bool(all(v["met"] for v in res.values())), "try": try_n, "parts": res,
         "fail_input_fails": bool(all(v.get("fail_input_fails") for v in res.values())),
         "fail_input_as_plan_says": bool(all(v.get("fail_input_as_plan_says") for v in res.values())),
         "guards": "IH2 (every unit)"}
    return _write_ctl(out, d)


# ============================================================================= C-27: the parity split at number 0
def control_C27(out, try_n=1, delta=0.03, grids=None):
    """C-27: N of the whole number-0 block equals the sum over its two parity blocks at every rung, on the closed
    form at zero coupling on the five grids. Failing input: a background with v != 0 at one node (derived)."""
    cfg = RD.cfg70("EC", delta)
    reads = []
    met = True
    fail_any = False
    for g in (grids or GRID_ORDER):
        r = grids[g] if grids else grid_r(g)
        X10 = closed_X10(r, delta)
        for tag, Xb in (("closed form", X10), ("v = u / 2 at one node", None)):
            if Xb is None:
                Xb = X10.copy()
                k = int(np.argmin(np.abs(X10[:, 1] - 0.5 * delta / 2)))
                Xb[k, 2] = 0.5 * Xb[k, 1]
            hs = local_hessians(Xb, r, cfg, sel=SEL_FULL, order=2)
            whole = ladder_counts(block_matrices(hs, r, PERIODIC, 0.0, False))
            tw = ladder_counts(block_matrices(hs, r, (2,), 0.0, False))
            rest = ladder_counts(block_matrices(hs, r, (0, 1, 3, 4, 5), 0.0, False))
            del hs
            eq = [whole[0][i] == tw[0][i] + rest[0][i] for i in range(len(LADDER))]
            ok = all(eq) and not any(whole[1] + tw[1] + rest[1])
            if tag == "closed form":
                met = met and ok
            else:
                fail_any = fail_any or not all(eq)
            reads.append(dict(grid=g, background=tag, whole=whole[0], twist=tw[0], rest=rest[0], equal=bool(all(eq)),
                              singular=bool(any(whole[1] + tw[1] + rest[1]))))
    d = {"id": "C-27", "met": bool(met), "try": try_n, "reads": reads, "delta": delta,
         "fail_input": "v = u / 2 at the node where u is nearest b0 / 2", "fail_input_fails": bool(fail_any),
         "fail_input_as_plan_says": bool(fail_any), "guards": "the two number-0 units"}
    return _write_ctl(out, d)


# ============================================================================= C-28: the reader on synthetic records
def counts_from_values(vals):
    """the ladder counts (real directions, one per value) of a list of values"""
    return [int(sum(1 for v in vals if v < s)) for s in LADDER]


def synth_grid_counts(per_grid_vals):
    cs = {g: counts_from_values(per_grid_vals[g]) for g in GRID_ORDER}
    sg = {g: [False] * len(LADDER) for g in GRID_ORDER}
    return cs, sg


def counts_differ(read, moved_counts, moved_singular):
    return moved_counts != read["counts"] or moved_singular != read["singular"]


def c26b_differences(read_blocks_, moved):
    """C-26 (b)'s decision, used by background_core and by C-28: the blocks whose counts or singular flags at any
    rung differ between the read and the background moved by one more exact step (moved: block -> (counts, flags))"""
    diffs = []
    for bid in BLOCK_IDS:
        b1 = read_blocks_[bid]
        cs2, sg2 = moved[bid]
        if counts_differ(b1, cs2, sg2):
            diffs.append(dict(block=bid, read=b1["counts"], moved=cs2, read_singular=b1["singular"],
                              moved_singular=sg2))
    return diffs


class _Toy:
    """toy functionals with banded Hessians for the continuation's paths (synthetic histories)"""

    def __init__(self, n=3, kind="ok", x_far=None):
        self.n = n
        self.kind = kind
        self.calls = 0
        self.x_far = x_far

    @staticmethod
    def band(Hd):
        n = Hd.shape[0]
        ab = np.zeros((2, n))
        ab[1] = np.diag(Hd)
        ab[0, 1:] = np.diag(Hd, 1)
        return ab

    def ev(self, x):
        if self.kind == "never_lower":
            return 1.0 + float(np.sum(x * x)) + 1.0          # never below the start value (1 + |x0|^2 at most)
        if self.kind == "damped_cap":
            return -float(np.sum(x * x))
        return 0.5 * float(np.sum((x - (self.x_far if self.x_far is not None else 0.3)) ** 2))

    def evh(self, x):
        self.calls += 1
        n = self.n
        if self.kind in ("never_lower", "damped_cap"):
            E = 1.0 + float(np.sum(x * x)) if self.kind == "never_lower" else -float(np.sum(x * x))
            Hd = -np.eye(n) if self.kind == "damped_cap" else np.diag([1.0] * (n - 1) + [-1.0])
            g = 2 * x if self.kind == "never_lower" else -2 * x
            return E, g, self.band(Hd)
        if self.kind == "exact_fact":
            Hd = np.eye(n) if self.calls == 1 else np.diag([1.0] * (n - 1) + [-1.0])
            g = np.ones(n)
            g[0] = 0.0
            return 1.0, g, self.band(Hd)
        if self.kind == "exact_cap":
            g = np.ones(n)
            g[0] = 0.0
            return 1.0, g, self.band(np.eye(n))
        if self.kind == "u_neg":
            Hd = np.eye(n)
            g = np.zeros(n)
            g[0] = 1e6 * x[0]
            return 1.0, g, self.band(Hd)
        c = self.x_far if self.x_far is not None else 0.3
        return 0.5 * float(np.sum((x - c) ** 2)), x - c, self.band(np.eye(n))


def continuation_paths(scale=1.0):
    """every outcome of the continuation's table on toy functionals; returns {path: (word, reason)}"""
    out = {}
    x0 = np.full(3, 0.3 * scale)
    ui = np.array([0])
    mv = np.arange(3)
    cases = {"met": _Toy(kind="ok", x_far=0.3 * scale), "raises spent": _Toy(kind="never_lower"),
             "damped cap": _Toy(kind="damped_cap"), "exact failed factorization": _Toy(kind="exact_fact"),
             "exact cap": _Toy(kind="exact_cap"), "half-gap not kept positive": _Toy(kind="u_neg"),
             "moved away": _Toy(kind="ok", x_far=0.3 * scale + 1.0)}
    for name, toy in cases.items():
        x, rec = continuation(x0, toy.ev, toy.evh, ui, mv, b0=0.015)
        out[name] = (rec["word"], rec["reason"], rec["damped_steps"], rec["exact_steps"])
    return out


def control_C28(out, try_n=1):
    """C-28: the reader, every word rule and the sentence template on synthetic records, before any row."""
    reads = {}
    ok_all = True

    def chk(name, cond, detail):
        nonlocal ok_all
        reads[name] = dict(ok=bool(cond), detail=detail)
        ok_all = ok_all and bool(cond)
    # (27) on synthetic five-grid records
    rec1 = synth_grid_counts({g: [-0.005] for g in GRID_ORDER})
    r = rule27(*rec1)
    chk("one bracket on five grids reads NEGATIVE", r["word"] == "NEGATIVE" and r["lo"] == -1e-2 and r["hi"] == -3e-3, r)
    rec2 = synth_grid_counts(dict(A=[-0.04], B=[-0.01], C=[-0.0025], Bp=[-0.01], Cp=[-0.0025]))
    r = rule27(*rec2)
    chk("a grid value falling fourfold per doubling does not read NEGATIVE", r["word"] != "NEGATIVE", r)
    rec3 = synth_grid_counts(dict(A=[-0.05], B=[-0.02], C=[-0.008], Bp=[-0.02], Cp=[-0.008]))
    r = rule27(*rec3)
    chk("the single-rung coincidence does not read NEGATIVE", r["word"] != "NEGATIVE", r)
    rec4 = synth_grid_counts({g: [] for g in GRID_ORDER})
    r = rule27(*rec4)
    chk("zeros read NO VALUE BELOW -1e-6", r["word"] == "NO VALUE BELOW" and r["rung"] == -1e-6, r)
    rec5 = synth_grid_counts(dict(A=[-2e3], B=[], C=[], Bp=[], Cp=[]))
    r = rule27(*rec5)
    chk("a value below the ladder on one grid reads NOT RESOLVED", r["word"] == "NOT RESOLVED", r)
    # BOUND ACTIVE on a synthetic background record (a toy end with u = 0 at a free node)
    rg = np.concatenate([[0.0], np.geomspace(1e-3, 2.0, 30)])
    cfg = RD.cfg70("EC", 0.07)
    X6 = RAD.seed_1d(RAD.Grid1D(rg, "a1"), cfg)
    X6[10, 1] = 0.0
    recb = dict(word=None)
    background_core(recb, dict(counts=0, node_block_steps=0, local_hessian_points=0, node_evaluations=0),
                    lambda: None, Path(out) / "c28_toy", rg, X6, cfg, "main", False, True)
    chk("u = 0 at a free node reads BOUND ACTIVE", recb["word"] == "BOUND ACTIVE", recb.get("reason"))
    # the continuation's paths
    paths = continuation_paths()
    want = {"met": None, "raises spent": "no positive definite", "damped cap": "no positive definite",
            "exact failed factorization": "the exact phase did not end (a failed",
            "exact cap": "the exact phase did not end (its", "half-gap not kept positive": "the exact phase did not "
                                                                                          "end (the half-gap",
            "moved away": "moved away"}
    for name, w in want.items():
        word, reason = paths[name][0], paths[name][1]
        good = (word is None) if w is None else (word == "NOT CONTINUED" and reason.startswith(w))
        chk(f"continuation path: {name}", good, paths[name])
    chk("the damped cap path is reached after 200 damped steps", paths["damped cap"][2] == DAMP_CAP, paths["damped cap"])
    # NOT STATIONARY FOR THE READ: counts that change after the extra step
    readb = {bid: dict(counts=counts_from_values([]), singular=[False] * len(LADDER)) for bid in BLOCK_IDS}
    readb["n4"] = dict(counts=counts_from_values([-0.002]), singular=[False] * len(LADDER))
    movedb = {bid: (list(v["counts"]), list(v["singular"])) for bid, v in readb.items()}
    movedb["n4"] = (counts_from_values([-0.0035]), [False] * len(LADDER))
    dfs = c26b_differences(readb, movedb)
    same = c26b_differences(readb, {bid: (list(v["counts"]), list(v["singular"])) for bid, v in readb.items()})
    chk("counts that change after the extra step read NOT STATIONARY FOR THE READ (the background's own function)",
        len(dfs) == 1 and dfs[0]["block"] == "n4" and not same, dfs)
    # the words function on synthetic end files: a key whose C background is NOT STATIONARY FOR THE READ
    ends = synthetic_ends({"E-A2-e10-K0.0126-d0.03": {}, "EC-d0.03": {}},
                          bg_words={("E-A2-e10-K0.0126-d0.03", "C"): ("NOT STATIONARY FOR THE READ", "counts changed")})
    ctl = {c: dict(met=True) for c in ("C-21", "C-22", "C-23", "C-27", "C-28")}
    ctl["C-25"] = dict(met=True, parts={p: dict(met=True) for p in "abcdef"})
    ctl["S-25d"] = dict(met=True)
    w = words_from_ends(ends, ctl)
    u = w["units"]["E-A2-e10-K0.0126-d0.03"]["n3"]
    chk("a background NOT STATIONARY FOR THE READ makes its key's units NOT READ",
        u["word"] == "NOT READ" and "NOT STATIONARY FOR THE READ" in u["sentence"], u["word"])
    # every sentence printed contains the limits string word for word
    sents = []

    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k == "sentence" and isinstance(v, str):
                    sents.append(v)
                else:
                    walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(w)
    for wk in BODIES:
        kw = dict(reason="x", c=1, c0=0, lo="-1", hi="-0.3", s="-1e-06")
        sents.append(sentence(wk, "n1", **kw))
    chk("every sentence printed contains the limits string", sents and all(LIMITS in s for s in sents), len(sents))
    # the failing inputs: the rule of one rung on the third record; a sentence built without the template
    f1 = rule_one_rung(*rec3)
    f2 = BODIES["NO VALUE BELOW"].format(n="1", s="-1e-06")
    d = {"id": "C-28", "met": bool(ok_all), "try": try_n, "reads": reads,
         "fail_input": "the rule of one rung on the third record; a sentence built without the template",
         "fail_reads": dict(one_rung=f1, sentence_without_template_has_limits=LIMITS in f2),
         "fail_input_fails": bool(f1["word"] == "NEGATIVE" and LIMITS not in f2),
         "fail_input_as_plan_says": bool(f1["word"] == "NEGATIVE" and LIMITS not in f2)}
    import shutil
    shutil.rmtree(Path(out) / "c28_toy", ignore_errors=True)
    return _write_ctl(out, d)


def synthetic_ends(keys, bg_words=None, values_by_block=None):
    """synthetic end files of the wall-8 backgrounds of some keys (all units with no value below the ladder unless
    values_by_block gives per grid values for a block)"""
    bg_words = bg_words or {}
    ends = {}
    for key, vb in keys.items():
        for g in GRID_ORDER:
            blocks = {}
            for bid, ents, nu, cplx in BLOCKS:
                vals = (vb.get(bid) or {}).get(g, [])
                cs = counts_from_values(vals)
                blocks[bid] = dict(counts=cs, singular=[False] * len(LADDER), band=0, free_nodes=10,
                                   real_dirs_per_value=2 if cplx else 1)
            e = dict(id=f"H_{key}_g{g}", word=None, blocks=blocks, c26=dict(met=True))
            if (key, g) in bg_words:
                e["word"], e["reason"] = bg_words[(key, g)]
            ends[e["id"]] = e
    return ends


# ============================================================================= the timing unit (section XI)
def _peak_gb():
    import resource
    m = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(m) / (1024 ** 3 if sys.platform == "darwin" else 1024 ** 2)


TIMING = dict(solve_key="E-A2-e10-K0.051-d0.01", solve_grid="Cp", its=200, hess_delta=0.03, hess_grid="C")
TOY_TIMING = dict(solve_key=None, its=20, radii=150, rmin=1e-4, R=3.0, delta=0.05)


def _timing_solve(toy=False, its=None):
    """iterations of the new solve (IE unchanged, its L-BFGS-B on the descended variables from the closed form)"""
    import warnings
    from scipy.optimize import minimize
    if toy:
        cfg = RD.cfg70("E", TOY_TIMING["delta"], 0.3, "A2", 10)
        g1 = RAD.grid_1d(TOY_TIMING["R"], TOY_TIMING["radii"], TOY_TIMING["rmin"], "a1")
        its = its or TOY_TIMING["its"]
    else:
        cfg = key_cfg(TIMING["solve_key"])
        n, rmin = GRIDS5[TIMING["solve_grid"]]
        g1 = RAD.grid_1d(WALL, n, rmin, "a1")
        its = its or TIMING["its"]
    X0 = RAD.seed_1d(g1, cfg)
    E0 = abs(RD.energy70(X0, g1, cfg, need_grad=False))
    ob = RD.Obj70(g1, cfg, X0, scale=E0)
    idx = np.argwhere(ob.mask)
    bounds = [(0.0, None) if v == 1 else (None, None) for v in idx[:, 1]]
    ob(ob.pack(X0))
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = minimize(ob, ob.pack(X0), jac=True, method="L-BFGS-B", bounds=bounds,
                       options=dict(maxcor=50, maxiter=its, maxfun=20 * its, ftol=0.0, gtol=0.0))
    wall = time.time() - t0
    n_it = int(res.nit)
    del res
    return dict(wall_s=wall, iterations=n_it, nodes=g1.N, node_evaluations=1.5 * n_it * g1.N)


def _timing_hessian(toy=False):
    """the local Hessians and one count per block on the zero-coupling closed form"""
    if toy:
        r = np.concatenate([[0.0], np.geomspace(TOY_TIMING["rmin"], TOY_TIMING["R"], TOY_TIMING["radii"])])
        cfg = RD.cfg70("EC", TOY_TIMING["delta"])
    else:
        r = grid_r(TIMING["hess_grid"])
        cfg = RD.cfg70("EC", TIMING["hess_delta"])
    X10 = closed_X10(r, cfg["delta"])
    local_hessians(X10[:3], r[:3], cfg)          # compile outside the clock
    t0 = time.time()
    hs = local_hessians(X10, r, cfg, sel=SEL_FULL, order=2)
    t_lh = time.time() - t0
    t_asm = t_cnt = 0.0
    steps = 0
    for bid, ents, nu, cplx in BLOCKS:
        t1 = time.time()
        bm = block_matrices(hs, r, ents, nu, cplx)
        t2 = time.time()
        count(bm, -1e-3)
        t3 = time.time()
        t_asm += t2 - t1
        t_cnt += t3 - t2
        steps += bm["D"].shape[0]
        del bm
    pts = 6 * (len(r) - 1)
    del hs
    return dict(local_hessian_points=pts, wall_local_hessians_s=t_lh, wall_assembly_s=t_asm, wall_counts_s=t_cnt,
                node_block_steps=steps, blocks=len(BLOCKS))


def timing_item(kind, out, toy=False):
    d = _timing_solve(toy) if kind == "solve" else _timing_hessian(toy)
    d.update(item=kind, toy=bool(toy), peak_rss_gb=_peak_gb())
    LT.write_json(Path(out) / f"item_{kind}.json", d)
    return d


PAD_LIMIT_S = 7200.0


def timing_pad(out, idx, toy=False, parent=None):
    """a pad of the held load; it ends by itself when STOP appears, when its parent is gone or after PAD_LIMIT_S"""
    kind = "solve" if idx % 2 == 0 else "hessian"
    t_start = time.time()
    (_timing_solve(toy, its=2) if kind == "solve" else _timing_hessian(True))
    (Path(out) / f"pad_{idx}.ready").write_text("1")
    stop = Path(out) / "STOP"
    while not stop.exists():
        if parent is not None and os.getppid() != parent:
            break
        if time.time() - t_start > PAD_LIMIT_S:
            break
        _timing_solve(toy) if kind == "solve" else _timing_hessian(toy)
    LT.write_json(Path(out) / f"pad_{idx}.json", dict(peak_rss_gb=_peak_gb(), kind=kind))


def timing(out, slots=12, toy=False):
    """the timing unit of section XI: the two measured items (200 iterations of the new solve on C' at A2, 0.051,
    delta 0.01; the local Hessians and one count per block on the zero-coupling closed form on C) while slots - 2 pads
    run the same kinds of work for the whole measurement. Wall and memory only."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("*"):
        if f.is_file():
            f.unlink()
    py = sys.executable
    me = str(Path(__file__).resolve())
    tf = ["--toy"] if toy else []
    pads = [subprocess.Popen([py, "-I", me, "--timing-pad", str(i), "--out", str(out), "--parent", str(os.getpid())] + tf,
                             stdout=subprocess.DEVNULL, stderr=open(out / f"pad_{i}.err", "w"))
            for i in range(slots - 2)]
    t_wait = time.time()
    while sum((out / f"pad_{i}.ready").exists() for i in range(slots - 2)) < slots - 2:
        if time.time() - t_wait > 900:
            break
        time.sleep(1.0)
    ready = sum((out / f"pad_{i}.ready").exists() for i in range(slots - 2))
    t_start = time.time()
    items = [subprocess.Popen([py, "-I", me, "--timing-item", k, "--out", str(out)] + tf,
                              stdout=subprocess.DEVNULL, stderr=open(out / f"item_{k}.err", "w"))
             for k in ("solve", "hessian")]
    rcs = [p.wait() for p in items]
    t_end = time.time()
    (out / "STOP").write_text("1")
    for p in pads:
        try:
            p.wait(timeout=900)
        except subprocess.TimeoutExpired:
            p.kill()
    res = {k: LT.read_json(out / f"item_{k}.json") for k in ("solve", "hessian") if (out / f"item_{k}.json").exists()}
    pad_mem = [LT.read_json(out / f"pad_{i}.json")["peak_rss_gb"] for i in range(slots - 2)
               if (out / f"pad_{i}.json").exists()]
    d = dict(unit="TOY (development check)" if toy else "the timing unit of section XI", slots=slots,
             pads=slots - 2, pads_ready_before_items=bool(ready == slots - 2),
             pads_ran_through=all((out / f"pad_{i}.json").exists() for i in range(slots - 2)),
             items_exit_codes=rcs, measured_window_s=t_end - t_start, items=res,
             note="wall and memory only; no energy, count or profile was read, printed or stored")
    if "solve" in res:
        d["wall_per_node_evaluation"] = res["solve"]["wall_s"] / res["solve"]["node_evaluations"]
    if "hessian" in res:
        h = res["hessian"]
        d["wall_per_local_hessian_point"] = h["wall_local_hessians_s"] / h["local_hessian_points"]
        d["wall_assembly_per_local_hessian_point_per_block"] = h["wall_assembly_s"] / h["local_hessian_points"] / h[
            "blocks"]
        d["wall_per_node_block_step"] = h["wall_counts_s"] / h["node_block_steps"]
    d["peak_rss_gb"] = max([v.get("peak_rss_gb", 0.0) for v in res.values()] + pad_mem, default=None)
    d["complete"] = bool(all(rc == 0 for rc in rcs) and set(res) == {"solve", "hessian"}
                         and all(np.isfinite(d.get(k, np.nan)) for k in TIMING_FIELDS))
    stamp(d)
    LT.write_json(out / "timing.json", d)
    return d


TIMING_FIELDS = ("wall_per_node_evaluation", "wall_per_local_hessian_point",
                 "wall_assembly_per_local_hessian_point_per_block", "wall_per_node_block_step")


# ============================================================================= selftest (toy inputs only)
def _toy_grids5(R=8.0):
    return {"A": np.concatenate([[0.0], np.geomspace(1e-7, R, 90)]),
            "B": np.concatenate([[0.0], np.geomspace(1e-7, R, 180)]),
            "C": np.concatenate([[0.0], np.geomspace(1e-7, R, 360)]),
            "Bp": np.concatenate([[0.0], np.geomspace(1e-5, R, 135)]),
            "Cp": np.concatenate([[0.0], np.geomspace(1e-5, R, 269)])}


def selftest(quick=False):
    import tempfile
    import shutil
    import mpmath as mp
    ok = True
    rep = {}
    tmp = Path(tempfile.mkdtemp(prefix="m570h_st_"))

    def chk(name, cond, val):
        nonlocal ok
        rep[name] = dict(ok=bool(cond), value=val)
        ok = ok and bool(cond)
        print(f"{'PASS' if cond else 'FAIL'} {name}: {val}", flush=True)
    rng = np.random.default_rng(70202)
    Kc = kc_matrix()
    supp = np.array([6, 7, 8, 9, 16, 17, 18, 19, 26, 27, 28, 29], np.int64)
    # (1) the local Hessian against the independent projector evaluation
    cfg = RD.cfg70("E", 0.05, 0.3, "A2", 10)
    prm = dens_prm(cfg)
    pts = []
    for trial in range(3):
        x = np.zeros(10)
        a = np.zeros(10)
        x[:6] = [0.025 + 0.005 * rng.normal(), 0.02 * rng.uniform(0.2, 1.0), 0.005 * rng.normal(),
                 0.02 * rng.normal(), 0.02 * rng.normal(), 0.01 * rng.normal()]
        a[:6] = 0.2 * rng.normal(size=6)
        pts.append((x, a, rng.uniform(0.01, 1.0)))
    for i, (x, a, rho) in enumerate(pts):
        vin = np.concatenate([x, a, Kc @ x / rho])
        J = np.zeros((_NJ, 931))
        rc = _dens_jet(J, vin, SEL_FULL, 30, 2, prm, np.array([0], np.int64), supp, 12, sylvester_inv(x, prm[4]))
        Hj = (J[0, 31:] + J[1, 31:] + J[2, 31:]).reshape(30, 30)
        Hp = hessian_projector(vin, prm, list(range(30)))
        d = float(np.max(np.abs(Hj - Hp)) / np.max(np.abs(Hj)))
        chk(f"local Hessian (jets) = projector path (float), point {i}", rc == 0 and d < 1e-10, d)
        gx, ga = np.zeros(6), np.zeros(6)
        e4, f = RD._point(x[:6].copy(), a[:6].copy(), rho, 1.0, 0.3, cfg["eps"] ** 4, 3.0, 1, 16, 0, gx, ga,
                          np.zeros(4), np.zeros(4), np.zeros(4), np.zeros(4), np.zeros((4, 12)), np.zeros((4, 12)),
                          np.zeros(12), np.zeros(4, np.int64))
        chk(f"density = IE's kernel (quartic, A2), point {i}",
            abs(J[0, 0] / e4 - 1) < 1e-12 and abs(J[1, 0] / (0.3 * f) - 1) < 1e-12, (J[0, 0] / e4 - 1, J[1, 0] / (0.3 * f) - 1))
    if not quick:
        x = np.zeros(10)
        a = np.zeros(10)
        x[:6] = [0.025, 1e-5, 2e-6, 0.004, -0.003, 0.002]
        a[:6] = [0.05, 0.2, 0.03, 0.01, -0.02, 0.01]
        rho = 3e-4
        vin = np.concatenate([x, a, Kc @ x / rho])
        J = np.zeros((_NJ, 931))
        _dens_jet(J, vin, SEL_FULL, 30, 2, prm, np.array([0], np.int64), supp, 12, sylvester_inv(x, prm[4]))
        Hj = (J[0, 31:] + J[1, 31:] + J[2, 31:]).reshape(30, 30)
        Hm = hessian_projector(vin, prm, list(range(30)), mp=mp, digits=40)
        d = float(np.max(np.abs(Hj - Hm)) / np.max(np.abs(Hj)))
        chk("local Hessian (jets) = projector path in 40 digits at a half-gap of 1e-5", d < 1e-9, d)
    vbad = np.concatenate([pts[0][0], pts[0][1], Kc @ pts[0][0]])
    vbad[6] = 1e-3
    J = np.zeros((_NJ, 931))
    rc = _dens_jet(J, vbad, SEL_FULL, 30, 2, prm, np.array([0], np.int64), supp, 12, sylvester_inv(pts[0][0], prm[4]))
    chk("a point off the sector background is refused (must not compute)", rc == -1, rc)
    # (2) the count against a dense inertia, real and complex, both scalings
    for cplx in (False, True):
        nb, mb = 40, 3
        D = rng.normal(size=(nb, mb, mb)) + (1j * rng.normal(size=(nb, mb, mb)) if cplx else 0)
        D = 0.5 * (D + np.conj(np.transpose(D, (0, 2, 1)))) + 2.0 * np.eye(mb)[None] * rng.normal(size=(nb, 1, 1))
        C = rng.normal(size=(nb - 1, mb, mb)) + (1j * rng.normal(size=(nb - 1, mb, mb)) if cplx else 0)
        G = rng.uniform(0.1, 3.0, size=(nb, mb))
        bm = dict(D=np.ascontiguousarray(D.astype(complex)), C=np.ascontiguousarray(C.astype(complex)), G=G, cplx=cplx)
        Hd = np.zeros((nb * mb, nb * mb), complex)
        for k in range(nb):
            Hd[k * mb:(k + 1) * mb, k * mb:(k + 1) * mb] = D[k]
            if k < nb - 1:
                Hd[k * mb:(k + 1) * mb, (k + 1) * mb:(k + 2) * mb] = C[k]
                Hd[(k + 1) * mb:(k + 2) * mb, k * mb:(k + 1) * mb] = np.conj(C[k].T)
        gs = 1 / np.sqrt(G.reshape(-1))
        ev = np.linalg.eigvalsh(gs[:, None] * Hd * gs[None, :])
        good = True
        bad_noschur = False
        for sg_ in rng.uniform(ev.min() - 1, ev.max() + 1, 25):
            want = int(np.sum(ev < sg_))
            c1, _, _ = _count(bm["D"], bm["C"], bm["G"], sg_, 1)
            c0, _, _ = _count(bm["D"], bm["C"], bm["G"], sg_, 0)
            cn, _, _ = _count(bm["D"], np.zeros_like(bm["C"]), bm["G"], sg_, 1)
            good = good and c1 == want and c0 == want
            bad_noschur = bad_noschur or cn != want
        chk(f"count = dense inertia ({'complex' if cplx else 'real'}), Jacobi and unscaled", good, None)
        chk(f"the count without the Schur update ({'complex' if cplx else 'real'}): must not equal", bad_noschur, None)
    # (3) values by bisection and the inverse iteration on a toy scalar operator
    rt = np.concatenate([[0.0], np.geomspace(1e-4, 3.0, 120)])
    bm = scalar_blocks(rt, 0, lambda x: -2.0 / x)
    Hd = np.diag(np.real(bm["D"][:, 0, 0])) + np.diag(np.real(bm["C"][:, 0, 0]), 1) + np.diag(np.real(bm["C"][:, 0, 0]), -1)
    from scipy.linalg import eigh as geigh
    ev = geigh(Hd, np.diag(bm["G"][:, 0]), eigvals_only=True)
    cs, sg = ladder_counts(bm)
    vals = values_block(bm, cs, sg)
    got = [v["value"] for v in vals["below"] if v.get("value") is not None]
    want = [e for e in ev if -1e3 <= e < -1e-6][:3]
    chk("values by bisection = dense values within 1e-9", len(got) == len(want) and
        all(abs(g / w - 1) < 2e-9 for g, w in zip(got, want)), (got, want))
    z = inverse_vector(bm, got[0])
    xx = z[:, 0]
    res = Hd @ xx - got[0] * bm["G"][:, 0] * xx
    chk("inverse iteration: residual small", float(np.linalg.norm(res)) < 1e-6 * float(np.linalg.norm(Hd @ xx)),
        float(np.linalg.norm(res)))
    # (4) the axis combinations
    dims = {b[0]: axis_basis(b[1], b[2], Kc).shape[1] for b in BLOCKS}
    chk("axis combinations (n0v 0, n0r 4, n1 1, n2 0, h1 2, h3 0)",
        (dims["n0v"], dims["n0r"], dims["n1"], dims["n2"], dims["h1"], dims["h3"]) == (0, 4, 1, 0, 2, 0), dims)
    # (5) the continuation's paths on toy functionals
    paths = continuation_paths(scale=2.0)
    chk("continuation: every path of the outcome table reached",
        paths["met"][0] is None and all(v[0] == "NOT CONTINUED" for k, v in paths.items() if k != "met"),
        {k: v[1] for k, v in paths.items()})
    # (6) a toy IE-G continuation, IE = IE-G on the sector
    for K in (0.0, 0.3):
        cfgt = RD.cfg70("E", 0.05, K, "A2", 10) if K else RD.cfg70("EC", 0.05)
        g1 = RAD.grid_1d(3.0, 120, 1e-4, "a1")
        ctx = LT.RowCtx("st", tmp / f"s{K}", deadline=float("inf"))
        X6, st = RD.solve70(RAD.seed_1d(g1, cfgt), g1, cfgt, 3000, ctx, "s")
        recb = dict(word=None)
        cost = dict(counts=0, node_block_steps=0, local_hessian_points=0, node_evaluations=0)
        background_core(recb, cost, lambda: None, tmp / f"b{K}", g1.r, X6, cfgt, "main", False, K == 0.0)
        c26 = recb.get("c26", {})
        chk(f"toy background (K = {K}): continued, read, C-26 met", recb["word"] is None and c26.get("met"),
            (recb["word"], recb.get("reason"), {k: v.get("met") for k, v in c26.items() if isinstance(v, dict)}))
        chk(f"toy background (K = {K}): C-26 failing inputs fail (a, c)",
            c26.get("a", {}).get("fail_input_fails") and c26.get("c", {}).get("fail_input_fails"), None)
        if K == 0.0:
            chk("toy background: the nodal pin at number 1 counted (C-24's failing input)",
                "c24_fail_nodal_pin_n1" in recb, recb.get("c24_fail_nodal_pin_n1", {}).get("counts"))
            chk("toy background: C-24's failing input holds the axis node (no axis combination)",
                recb.get("c24_fail_nodal_pin_n1", {}).get("axis_combinations") == 0,
                recb.get("c24_fail_nodal_pin_n1", {}).get("axis_combinations"))
    # (7) the assembly against independent evaluations on toy inputs
    rs = {"T1": np.concatenate([[0.0], np.geomspace(1e-6, 3.0, 80)]),
          "T2": np.concatenate([[0.0], np.geomspace(1e-4, 3.0, 60)])}
    a_ = c25a(grids=("T1", "T2"), deltas=(0.05,), rs=rs)
    chk("toy C-25 (a): the twist block = its closed formula; the nodal pin must not", a_["met"] and a_["fail_input_fails"],
        [(r_["grid"], r_["largest_rel_nonzero"]) for r_ in a_["reads"]])
    b_ = c25b(delta=0.05, numbers=(0, 1, 2), r=rs["T2"])
    chk("toy C-25 (b): frozen block = angle-sampled hyper-dual; without the co-rotation must not",
        b_["met"] and b_["fail_input_fails"], [(r_["number"], r_["rel_diff"], r_["fail_rel_diff"]) for r_ in b_["reads"]])
    c_ = c25c(n_list=(2,), K=0.7, delta=0.05, eps_div=10, radii=12)
    chk("toy C-25 (c): the vacuum = the scalar problem; the unweighted term must not", c_["met"] and c_["fail_input_fails"],
        max(r_["rel_dev"] for r_ in c_["reads"] if r_["form"] == "(18)"))
    d_ = c25d(delta=0.05, eps_div=10)
    chk("toy C-25 (d): A2's local Hessian settles (the division form printed beside: exact arithmetic of the same "
        "function, not expected to differ)", d_["met"], (d_["worst_move_over_size"], d_["fail_worst"]))
    e_ = c25e(r=np.concatenate([[0.0], np.geomspace(1e-7, 3.0, 150)]), cfg=RD.cfg70("E", 0.05, 0.3, "A2", 10))
    chk("toy C-25 (e): the rest block = differences of IE's gradient (rho >= 1e-3); at the first node must not",
        e_["met"] and e_["fail_input_fails"], (e_["steps_agree"], e_["ih2_vs_differences"], e_["fail_steps_agree"],
                                              e_["fail_ih2"]))
    if not quick:
        f_ = c25f(numbers=[("h", 0.5), ("n", 2.0), ("h", 3.5)], element_rho=0.7,
                  cfg=dict(RD.cfg70("E", 0.3, 0.8, "A2", 5), kappa=1.0))
        chk("toy C-25 (f): blocks = second differences of the lab-frame energy; without the co-rotation on the "
            "antiperiodic entries must not", f_["met"] and f_["fail_input_fails"],
            [(r_["number"], r_["steps_agree"], r_["rel_dev"], r_.get("fail_rel_dev")) for r_ in f_["reads"]])
    # (8) the word rules, each with an input that must not reach the word
    cs, sg = synth_grid_counts({g: [-0.02, -7.0] for g in GRID_ORDER})
    r = rule27(cs, sg)
    chk("(27) NEGATIVE: the most negative bracket (-10, -3)", r["word"] == "NEGATIVE" and (r["lo"], r["hi"]) == (-10.0, -3.0),
        r)
    cs, sg = synth_grid_counts(dict(A=[-0.02], B=[-0.02], C=[-0.02], Bp=[-0.02], Cp=[-0.008]))
    chk("(27) NEGATIVE must not be reached when one grid leaves the bracket", rule27(cs, sg)["word"] != "NEGATIVE",
        rule27(cs, sg))
    cs, sg = synth_grid_counts({g: [-0.02] for g in GRID_ORDER})
    sg["B"][NEG.index(-1e-2)] = True
    r = rule27(cs, sg)
    chk("(27) a bracket touching a missing rung gives no NEGATIVE", r["word"] != "NEGATIVE", r)
    cs, sg = synth_grid_counts({g: [] for g in GRID_ORDER})
    sg["C"][len(NEG) - 1] = True
    r = rule27(cs, sg)
    chk("(27) a missing rung is never the rung of NO VALUE BELOW", r["word"] == "NO VALUE BELOW" and r["rung"] == -3e-6, r)
    cs, sg = synth_grid_counts({g: [-5e3] for g in GRID_ORDER})
    r = rule27(cs, sg)
    chk("(27) values below the lowest rung never give NEGATIVE", r["word"] == "NOT RESOLVED", r)
    w = wall_rule({8.0: 1.0, 32.0: 0.06, 128.0: 0.004, 471.0: 0.0003}, {8.0: 1.0, 32.0: 0.06, 128.0: 0.004, 471.0: 0.0003})
    chk("wall rule: FOLLOWS THE WALL", w["word"] == "FOLLOWS THE WALL", w)
    w = wall_rule({8.0: 1.0, 32.0: 0.06, 128.0: -0.004, 471.0: 0.0003}, {8.0: 1.0, 32.0: 0.06, 128.0: -0.004, 471.0: 0.0003})
    chk("wall rule: a sign change must not read FOLLOWS THE WALL", w["word"] != "FOLLOWS THE WALL", w)
    w = wall_rule({8.0: -1.0, 32.0: -1.06, 128.0: -1.0, 471.0: -1.0}, {8.0: -1.0, 32.0: -1.06, 128.0: -1.0, 471.0: -1.0})
    chk("wall rule: a 6 percent change must not read DOES NOT FOLLOW THE WALL", w["word"] == "no label", w)
    w = wall_rule({8.0: -1.0, 32.0: -1.04, 128.0: -1.0, 471.0: -0.99}, {8.0: -1.0, 32.0: -1.04, 128.0: -1.0, 471.0: -0.99})
    chk("wall rule: DOES NOT FOLLOW THE WALL", w["word"] == "DOES NOT FOLLOW THE WALL", w)
    w = wall_rule({8.0: -1.0, 32.0: -1.0, 128.0: -1.0, 471.0: -1.0}, {8.0: -1.02, 32.0: -1.0, 128.0: -1.0, 471.0: -1.0})
    chk("wall rule: B and C disagreeing read no label", w["word"] == "no label", w)
    nb_ = numbering({"B": dict(below=[dict(value=-1.0)]), "C": dict(below=[dict(value=-1.05)]),
                     "Cp": dict(below=[dict(value=-1.02)])}, "below")
    chk("numbering (29): e = 0.08 numbered", nb_[0]["numbered"], nb_)
    nb_ = numbering({"B": dict(below=[dict(value=-1.0)]), "C": dict(below=[dict(value=-1.08)]),
                     "Cp": dict(below=[dict(value=-1.04)])}, "below")
    chk("numbering (29): e = 0.12 of mu must not be numbered", not nb_[0]["numbered"], nb_)
    # the words function on synthetic end files
    ctl = {c: dict(met=True) for c in ("C-21", "C-22", "C-23", "C-27", "C-28")}
    ctl["C-25"] = dict(met=True, parts={p: dict(met=True) for p in "abcdef"})
    ctl["S-25d"] = dict(met=True)
    keys = {k[1]: {} for k in KEYS}
    keys["E-A2-e10-K0.051-d0.01"] = {"n5": {g: [-0.02] for g in GRID_ORDER}}
    ends = synthetic_ends(keys, bg_words={("E-A2-e30-K0.0126-d0.03", "Bp"): ("CUT", "trimmed at launch")})
    for g in GRID_ORDER:
        for k0 in ZERO_KEYS.values():
            ends[f"H_{k0}_g{g}"]["c24_fail_nodal_pin_n1"] = dict(counts=[0] * 9 + [dict(A=3, B=6, C=12, Bp=0, Cp=0)[g]] * 16,
                                                                singular=[False] * 25)
    W = words_from_ends(ends, ctl)
    chk("words: a value in one bracket reads NEGATIVE", W["units"]["E-A2-e10-K0.051-d0.01"]["n5"]["word"] == "NEGATIVE",
        W["units"]["E-A2-e10-K0.051-d0.01"]["n5"]["word"])
    chk("words: zeros read NO VALUE BELOW -1e-06", W["units"]["E-A2-e10-K0.0126-d0.03"]["n2"]["word"] == "NO VALUE BELOW -1e-06",
        W["units"]["E-A2-e10-K0.0126-d0.03"]["n2"]["word"])
    chk("words: a CUT background makes its key's units CUT", W["units"]["E-A2-e30-K0.0126-d0.03"]["n1"]["word"] == "CUT",
        W["units"]["E-A2-e30-K0.0126-d0.03"]["n1"]["word"])
    chk("words: C-24 met on synthetic zero-coupling records; its failing inputs fail",
        W["c24"]["EC-d0.03"]["met"] and W["c24"]["EC-d0.03"]["fail_input_nodal_pin"]["grows_with_density"],
        W["c24"]["EC-d0.03"].get("failures"))
    ctl2 = dict(ctl)
    del ctl2["C-21"]
    W2 = words_from_ends(ends, ctl2)
    chk("words: a missing control (C-21) makes every unit NOT READ (must not read a word)",
        all(u["word"] == "NOT READ" for ku in W2["units"].values() for u in ku.values()
            if u["word"] != "CUT"), None)
    ends3 = synthetic_ends(keys)
    ends3["H_EC-d0.01_gC"]["blocks"]["n3"]["counts"] = counts_from_values([-0.02])
    for g in GRID_ORDER:
        for k0 in ZERO_KEYS.values():
            ends3[f"H_{k0}_g{g}"]["c24_fail_nodal_pin_n1"] = dict(counts=[0] * 25, singular=[False] * 25)
    W3 = words_from_ends(ends3, ctl)
    chk("words: C-24 failing at delta 0.01 voids only the A2 keys at 0.01",
        W3["units"]["E-A2-e10-K0.0126-d0.01"]["n1"]["word"] == "NOT READ"
        and W3["units"]["E-A2-e10-K0.0126-d0.03"]["n1"]["word"] != "NOT READ"
        and W3["units"]["EC-d0.01"]["n1"]["word"] != "NOT READ", None)
    allsent = [u["sentence"] for ku in W["units"].values() for u in ku.values()]
    chk("every unit sentence carries the limits string", all(LIMITS in s_ for s_ in allsent), len(allsent))
    chk("a sentence built without the template must not carry the limits",
        LIMITS not in BODIES["NEGATIVE"].format(n="1", c=1, c0=0, lo="-1", hi="-0.3"), None)
    chk("half-integer sentences carry the added limit", all(HALF_NOTE in W["units"][k][b]["sentence"] for k in W["units"]
                                                            for b in BLOCK_IDS if is_half(b)), None)
    # (8b) readouts 1, 2 and 4 take the unit's word first (four NOT READ cases give no number)
    ctlS = dict(ctl, **{"S-25d": dict(met=True)})
    KA = "E-A2-e10-K0.0126-d0.03"

    def ends_vals(bg_words=None, c26=True):
        e_ = synthetic_ends({k[1]: {} for k in KEYS}, bg_words=bg_words)
        for iid, rec_ in e_.items():
            rec_["c26"] = dict(met=c26 if KA in iid else True)
            for b_ in rec_["blocks"].values():
                b_["values"] = dict(below=[dict(k=1, value=-0.004 * (1 + 1e-4 * GRID_ORDER.index(iid.split("_g")[-1])),
                                                note=None)], above=[dict(k=1, value=0.02, note=None)])
        return e_
    import copy as _copy
    cases = {"a background NOT STATIONARY FOR THE READ": (ends_vals({(KA, "C"): ("NOT STATIONARY FOR THE READ", "x")}),
                                                          ctlS),
             "C-26 not met": (ends_vals(c26=False), ctlS)}
    c3 = _copy.deepcopy(ctlS)
    c3["C-21"] = dict(met=False)
    cases["C-21 not met"] = (ends_vals(), c3)
    c4 = _copy.deepcopy(ctlS)
    c4["C-25"]["parts"]["f"] = dict(met=False)
    cases["C-25 (f) not met"] = (ends_vals(), c4)
    c5 = _copy.deepcopy(ctlS)
    del c5["S-25d"]
    cases["S-25d absent (C-25 treated as not met)"] = (ends_vals(), c5)
    for name, (e_, c_) in cases.items():
        W_ = words_from_ends(e_, c_)
        u_ = W_["units"][KA]["n2"]
        r2 = W_["readout2"][KA]["n2"]
        r1 = W_["readout1"][KA]["n2"]
        r4 = W_["readout4"][KA]
        nothing = (u_["word"] == "NOT READ" and r2.get("numbered_below") is None and r2.get("values") is None
                   and str(r2.get("readout", "")).startswith("not read") and set(r1) == {"readout"}
                   and str(r4["per_unit_on_C"]["n2"]).startswith("not read")
                   and (r4["smallest"] == "not read" or r4["smallest"][0] != "n2"))
        chk(f"readouts on a NOT READ unit give no number ({name})", nothing, (u_["word"], r2.get("readout"), r4["smallest"]))
    W_ = words_from_ends(ends_vals(), ctlS)
    chk("readouts on a read unit: numbered, smallest positive value given",
        W_["readout2"][KA]["n2"]["numbered_below"][0]["numbered"] and W_["readout4"][KA]["smallest"] is not None
        and W_["readout4"][KA]["smallest"] != "not read", W_["readout4"][KA]["smallest"])
    # readout 3: a value not computed for another reason than the ladder
    e_ = ends_vals()
    for R in WALLS_RO:
        for g in ("B", "C"):
            rec_ = _copy.deepcopy(e_[f"H_{KA}_g{g}"])
            rec_["id"] = f"W_{KA}_R{R:g}_g{g}"
            e_[rec_["id"]] = rec_
    e_[f"W_{KA}_R32_gC"]["blocks"]["n2"]["values"]["below"][0] = dict(k=1, value=None,
                                                                         note="a singular pivot inside its bisection")
    w3 = words_from_ends(e_, ctlS)["readout3"][KA]["n2"]["word"]
    chk("readout 3: a value not computed reads 'not computed', not 'outside the ladder'",
        w3.startswith("no label (a value not computed at the wall 32"), w3)
    # exact zero pivots: a missing rung, no exception (1 x 1 and a larger block)
    for mb in (1, 3):
        nb = 6
        D = np.zeros((nb, mb, mb), complex)
        for k in range(nb):
            D[k] = np.diag(np.arange(1, mb + 1, dtype=float) + 2.0)
        D[2, 0, 0] = -1e-3
        Gz = np.ones((nb, mb))
        bmz = dict(D=D, C=np.zeros((nb - 1, mb, mb), complex), G=Gz, cplx=False)
        try:
            cz, sz = count(bmz, -1e-3)
            okz = sz
        except Exception as ex:  # noqa: BLE001
            okz, cz = False, repr(ex)
        chk(f"an exact zero pivot ({mb} x {mb} block) marks the rung missing, no exception", okz, cz)
    # C-26 (b)'s decision: one function for the background and for C-28
    readb = {bid: dict(counts=counts_from_values([]), singular=[False] * len(LADDER)) for bid in BLOCK_IDS}
    movedb = {bid: (list(v["counts"]), list(v["singular"])) for bid, v in readb.items()}
    chk("C-26 (b): unchanged counts give no difference", c26b_differences(readb, movedb) == [], None)
    movedb["h7"] = (counts_from_values([-0.5]), [False] * len(LADDER))
    chk("C-26 (b): a changed count is a difference (must not pass)", len(c26b_differences(readb, movedb)) == 1, None)
    movedb["h7"] = (list(readb["h7"]["counts"]), [True] + [False] * (len(LADDER) - 1))
    chk("C-26 (b): a changed singular flag is a difference", len(c26b_differences(readb, movedb)) == 1, None)
    chk("CUT reasons distinct", len({CUT_TRIMMED, CUT_CAP, CUT_NOT_STARTED, CUT_POWER, CUT_SIGNAL}) == 5
        and cut_reason("power warning") == CUT_POWER and cut_reason("terminated by a signal") == CUT_SIGNAL
        and cut_reason("the wall cap") == CUT_CAP, None)
    # S-25d on toy inputs (other delta and eps than the units')
    if not quick:
        sd = s25d(pairs=((0.05, 0.005), (0.02, 0.0007)), bs=(1e-2, 1e-6, 1e-12), digits=60)
        chk("toy S-25d: the jets equal the 60-digit reference; central differences with step 1e-6 must not",
            sd["met"] and sd["fail_input_fails"],
            [(r_["delta"], r_.get("b"), r_.get("rel_dev"), r_.get("fail_rel_dev"),
              r_.get("print_reference_move_1e8_to_1e12_over_size")) for r_ in sd["reads"]])
    # (8c) every route by which a unit that is not read could still print a number, readouts 1 to 4 together
    def ends_full(bg=None, c26=True):
        e_ = synthetic_ends({k[1]: {} for k in KEYS})
        for iid, rec_ in e_.items():
            rec_["c26"] = dict(met=True)
            for b_ in rec_["blocks"].values():
                b_["band"] = 7
                b_["values"] = dict(below=[dict(k=1, value=-0.004 * (1 + 1e-4 * GRID_ORDER.index(iid.split("_g")[-1])),
                                                note=None, content=dict(f_core=0.5))],
                                    above=[dict(k=1, value=0.02, note=None, content=dict(f_core=0.4))])
        for R in WALLS_RO:
            for g in ("B", "C"):
                rec_ = _copy.deepcopy(e_[f"H_{KA}_g{g}"])
                rec_["id"] = f"W_{KA}_R{R:g}_g{g}"
                e_[rec_["id"]] = rec_
        for iid, upd in (bg or {}).items():
            e_[iid].update(upd)
        if not c26:
            e_[f"H_{KA}_gC"]["c26"] = dict(met=False)
        return e_

    def carried(W_, bid):
        r4k = W_["readout4"][KA]
        sm = r4k["smallest"]
        r4u = dict(unit=r4k["per_unit_on_C"][bid], smallest=sm if (sm == "not read" or sm is None or sm[0] == bid) else
                   "another unit's")
        js = json.dumps(LT.jsonable(dict(r1=W_["readout1"][KA][bid], r2=W_["readout2"][KA][bid], r4=r4u,
                                         r3=W_["readout3"][KA][bid])))
        return [t_ for t_ in ("0.02", "-0.004", '"band": 7', "f_core", 'numbered": true') if t_ in js]
    routes = {"C background NOT CONTINUED": (ends_full({f"H_{KA}_gC": dict(word="NOT CONTINUED",
                                                                            reason="moved away from the end")}), ctlS),
              "C background NOT STATIONARY": (ends_full({f"H_{KA}_gC": dict(word="NOT STATIONARY FOR THE READ")}), ctlS),
              "C-26 not met on C": (ends_full(c26=False), ctlS),
              "code fault on C": (ends_full({f"H_{KA}_gC": dict(word="NOT READ", reason="code fault", code_fault=True)}),
                                  ctlS),
              "CUT on A (trimmed)": (ends_full({f"H_{KA}_gA": dict(word="CUT", reason="trimmed at launch")}), ctlS)}
    for c_ in ("C-21", "C-25", "C-28", "S-25d"):
        bad_ = _copy.deepcopy(ctlS)
        bad_[c_] = dict(met=False)
        routes[f"{c_} not met"] = (ends_full(), bad_)
        bad2_ = _copy.deepcopy(ctlS)
        del bad2_[c_]
        routes[f"{c_} absent"] = (ends_full(), bad2_)
    bad_ = _copy.deepcopy(ctlS)
    bad_["C-25"]["parts"]["d"] = dict(met=False)
    routes["C-25 (d) not met"] = (ends_full(), bad_)
    bad_ = _copy.deepcopy(ctlS)
    bad_["C-27"] = dict(met=False)
    routes["C-27 not met (number 0 units)"] = (ends_full(), bad_)
    e24 = ends_full()
    for g in GRID_ORDER:
        e24[f"H_EC-d0.03_g{g}"]["blocks"]["n3"]["counts"] = counts_from_values([-0.005])
    routes["C-24 (0.03) not met"] = (e24, ctlS)
    for name, (e_, c_) in routes.items():
        bid = "n0v" if "C-27" in name else "n2"
        W_ = words_from_ends(e_, c_)
        u_ = W_["units"][KA][bid]
        r3 = W_["readout3"][KA][bid]
        chk(f"route '{name}': the unit is not read and readouts 1 to 4 carry nothing",
            u_["word"] in ("NOT READ", "CUT") and not carried(W_, bid) and r3["printed"] == {}
            and r3["word"].startswith("not read ("), (u_["word"], carried(W_, bid), r3["word"]))
    W_ = words_from_ends(ends_full(), ctlS)
    chk("the read reference unit: readouts 1 to 4 carry its numbers", len(carried(W_, "n2")) == 5
        and W_["readout3"][KA]["n2"]["word"] == "DOES NOT FOLLOW THE WALL", carried(W_, "n2"))
    bad_ = _copy.deepcopy(ctlS)
    bad_["C-23"] = dict(met=False)
    r3 = words_from_ends(ends_full(), bad_)["readout3"][KA]["n2"]
    chk("readout 3 with C-23 not met: 'not read (C-23 not met)', nothing printed",
        r3["word"] == "not read (C-23 not met)" and r3["printed"] == {}, r3["word"])
    bad_ = _copy.deepcopy(ctlS)
    del bad_["C-23"]
    r3 = words_from_ends(ends_full(), bad_)["readout3"][KA]["n2"]
    chk("readout 3 with C-23 absent: not read, nothing printed", r3["word"] == "not read (C-23 not met)"
        and r3["printed"] == {}, r3["word"])
    r3 = words_from_ends(ends_full({f"W_{KA}_R32_gC": dict(word="NOT CONTINUED", reason="moved away from the end")}),
                         ctlS)["readout3"][KA]["n2"]
    chk("readout 3: a wall background not read prints nothing at that wall (B and C) and reads walls not read",
        r3["word"] == "no label (walls not read: [32.0])" and "C@32" not in r3["printed"] and "B@32" not in r3["printed"]
        and "C@128" in r3["printed"], (r3["word"], sorted(r3["printed"])))
    r3 = words_from_ends(ends_full({f"W_{KA}_R2_gB": dict(word="CUT", reason="trimmed at launch")}),
                         ctlS)["readout3"][KA]["n2"]
    chk("readout 3: the wall 2 not read prints nothing there; the word is not changed",
        "C@2" not in r3["printed"] and "B@2" not in r3["printed"] and r3["word"] == "DOES NOT FOLLOW THE WALL", r3["word"])
    # flags first at the bracket ends: values, band, C-24, C-26 (b)
    dummy = dict(cplx=False)
    base_vals = [-0.5, -0.002, 0.003, 0.5]
    cs0 = counts_from_values(base_vals)
    for idx, side, nm in ((len(NEG) - 1, "below", "-1e-6"), (0, "below", "-1e3"), (len(NEG), "above", "+1e-6"),
                          (len(LADDER) - 1, "above", "+0.1")):
        sgx = [False] * len(LADDER)
        sgx[idx] = True
        csx = list(cs0)
        csx[idx] = 0                           # a partial count at the flagged rung
        if idx == 0:
            csx[0] = 0
        vb = values_block(dummy, csx, sgx, 3 if side == "below" else 0, 3 if side == "above" else 0)
        lst = vb[side]
        chk(f"values: a flagged rung at {nm} gives 'not computed (a rung missing at a bracket end)'",
            lst and all(v_.get("value") is None for v_ in lst) and any(v_.get("note") == MISSING_END for v_ in lst), lst)
    for idx in (len(NEG) - 1, len(NEG)):
        sgx = [False] * len(LADDER)
        sgx[idx] = True
        chk(f"band count (28) with a flagged rung at {LADDER[idx]:g}: not computed",
            band_count(cs0, sgx) == "not computed (a rung missing)", band_count(cs0, sgx))
    chk("band count (28) without flags", band_count(cs0, [False] * len(LADDER)) == cs0[len(NEG)] - cs0[len(NEG) - 1], None)
    e24 = synthetic_ends({k_: {} for k_ in ZERO_KEYS.values()})
    e24["H_EC-d0.03_gB"]["blocks"]["n4"]["singular"][NEG.index(-1e-3)] = True
    c24r = c24_from(e24, "EC-d0.03")
    chk("C-24: a missing rung is a failure (not met)", not c24r["met"], c24r.get("failures"))
    # the identity: control results of another identity, of none, or made outside the launcher are absent
    tmpc = tmp / "ctl_identity"
    led = {}
    for cid_, upd in (("C-21", dict(identity="ID1", via=VIA_CONTROL)), ("C-22", dict(identity="ID2", via=VIA_CONTROL)),
                      ("C-23", dict(identity="ID1", via=None)), ("C-27", dict(identity=None, via=VIA_CONTROL)),
                      ("C-28", dict(identity="ID1", via=VIA_CONTROL))):
        LT.write_json(tmpc / "controls" / cid_ / "result.json", dict(met=True, **upd))
        led[f"controls/{cid_}/result.json"] = sha256_file(tmpc / "controls" / cid_ / "result.json")
    LT.write_json(tmpc / "controls" / "C-28" / "result.json", dict(met=True, identity="ID1", via=VIA_CONTROL, x=1))
    LT.write_json(tmpc / "ledger.json", led)
    rej = []
    lc = load_controls(tmpc, identity="ID1", rejected=rej)
    chk("load_controls keeps only the current identity made by the launcher, its content as in the ledger",
        sorted(lc) == ["C-21"] and sorted(r_["control"] for r_ in rej) == ["C-22", "C-23", "C-27", "C-28"],
        (sorted(lc), rej))
    chk("load_controls from unfrozen code: every result absent", load_controls(tmpc, identity=None) == {}, None)
    # (8d) the supplementary read (S-READ): one function with a switch; on every not-read route it gives a word or
    # a number only where the record's sole reason is C-21's value-accuracy part or C-22's known answer
    def c21_res(met_, word_ok=True, rel_bad=None, drop=0):
        names = c21_names()[drop:]
        rd = [dict(name=n_, grids=list(GRID_ORDER), word_ok=word_ok if i_ == 0 else True, jacobi_equals_unscaled=True,
                   lowest={"C": dict(rel=(rel_bad if (rel_bad and i_ == 0) else 1e-11))}) for i_, n_ in enumerate(names)]
        return dict(met=met_, fail_input_fails=True, reads=rd)
    C21_OK = c21_res(True)
    C21_VAL = c21_res(False, rel_bad=1.9e-9)
    C21_WORD = c21_res(False, word_ok=False)
    OKS = dict(_copy.deepcopy(ctlS), **{"C-21": C21_OK, "C-22-disk": dict(met=True)})

    def tokens(r1, r2, r3, r4, bid):
        js = json.dumps(LT.jsonable(dict(r1=r1[KA][bid], r2=r2[KA][bid], r3=r3.get(KA, {}).get(bid))))
        sm = r4[KA]["smallest"]
        js += json.dumps(LT.jsonable(dict(u=r4[KA]["per_unit_on_C"][bid],
                                          s=sm if (sm in ("not read", None) or sm[0] == bid) else "other")))
        return sorted(t_ for t_ in ("0.02", "-0.004", '"band": 7', "f_core", 'numbered": true') if t_ in js)
    sroutes = {}
    sroutes["reference"] = (ends_full(), OKS, None)
    for g in GRID_ORDER:
        sroutes[f"NOT CONTINUED on {g}"] = (ends_full({f"H_{KA}_g{g}": dict(word="NOT CONTINUED", reason="moved away "
                                                                                                         "from the end")}),
                                             OKS, None)
    sroutes["NOT STATIONARY on C"] = (ends_full({f"H_{KA}_gC": dict(word="NOT STATIONARY FOR THE READ")}), OKS, None)
    sroutes["C-26 not met on C"] = (ends_full(c26=False), OKS, None)
    sroutes["code fault on C"] = (ends_full({f"H_{KA}_gC": dict(word="NOT READ", reason="code fault",
                                                                 code_fault=True)}), OKS, None)
    sroutes["CUT on A (wall cap)"] = (ends_full({f"H_{KA}_gA": dict(word="CUT", reason="past the wall cap")}), OKS, None)
    sroutes["CUT on A (trimmed)"] = (ends_full({f"H_{KA}_gA": dict(word="CUT", reason="trimmed at launch")}), OKS, None)
    sroutes["BOUND ACTIVE on Cp"] = (ends_full({f"H_{KA}_gCp": dict(word="BOUND ACTIVE", reason="u = 0")}), OKS, None)
    for c_ in ("C-21", "C-25", "C-28", "S-25d", "C-23", "C-22", "C-22-disk"):
        b1 = _copy.deepcopy(OKS)
        b1[c_] = dict(met=False)
        b2 = _copy.deepcopy(OKS)
        del b2[c_]
        exc = "2" if c_ == "C-22" else None
        sroutes[f"{c_} not met"] = (ends_full(), b1, exc)
        sroutes[f"{c_} absent"] = (ends_full(), b2, exc)
    b_ = _copy.deepcopy(OKS)
    b_["C-25"]["parts"]["d"] = dict(met=False)
    sroutes["C-25 (d) not met"] = (ends_full(), b_, None)
    b_ = _copy.deepcopy(OKS)
    b_["C-27"] = dict(met=False)
    sroutes["C-27 not met (n0v)"] = (ends_full(), b_, None)
    e24 = ends_full()
    for g in GRID_ORDER:
        e24[f"H_EC-d0.03_g{g}"]["blocks"]["n3"]["counts"] = counts_from_values([-0.005])
    sroutes["C-24 (0.03) not met"] = (e24, OKS, None)
    sroutes["W wall 32 on C NOT CONTINUED"] = (ends_full({f"W_{KA}_R32_gC": dict(word="NOT CONTINUED",
                                                                                 reason="x")}), OKS, None)
    sroutes["W wall 2 on B NOT CONTINUED"] = (ends_full({f"W_{KA}_R2_gB": dict(word="NOT CONTINUED", reason="x")}),
                                              OKS, None)
    sroutes["C-21 value-accuracy part only"] = (ends_full(), dict(OKS, **{"C-21": C21_VAL}), "1")
    sroutes["C-21 word part not met"] = (ends_full(), dict(OKS, **{"C-21": C21_WORD}), None)
    sroutes["C-21 value part, a partial result (one operator missing)"] = (
        ends_full(), dict(OKS, **{"C-21": c21_res(False, rel_bad=1.9e-9, drop=1)}), None)
    sroutes["C-21 value part and C-25 not met"] = (ends_full(), dict(OKS, **{"C-21": C21_VAL, "C-25": dict(met=False)}),
                                                   None)
    sroutes["C-21 value part and NOT CONTINUED on C"] = (
        ends_full({f"H_{KA}_gC": dict(word="NOT CONTINUED", reason="moved away from the end")}),
        dict(OKS, **{"C-21": C21_VAL}), None)
    b_ = dict(OKS, **{"C-21": C21_VAL})
    b_["C-22"] = dict(met=False)
    sroutes["C-21 value part and C-22 not met"] = (ends_full(), b_, "12")
    b_ = dict(OKS, **{"C-22-disk": dict(met=False)})
    b_["C-22"] = dict(met=False)
    sroutes["C-22 and C-22-disk not met"] = (ends_full(), b_, None)
    n_routes = 0
    for name, (e_, c_, exc) in sroutes.items():
        bid = "n0v" if "C-27" in name else "n2"
        W_ = words_both(e_, c_)
        u_ = W_["units"][KA][bid]
        t_rec = tokens(W_["readout1"], W_["readout2"], W_["readout3"], W_["readout4"], bid)
        t_sr = tokens(W_["readout1_sread"], W_["readout2_sread"], W_["readout3_sread"], W_["readout4_sread"], bid)
        if exc is None:
            # nothing beyond the record (S-READ may give less: its numbering is gated by C-22-disk)
            good = u_["word_sread"] == u_["word_record"] and set(t_sr) <= set(t_rec)
            if name.startswith("C-22-disk"):
                good = good and 'numbered": true' not in t_sr
        elif exc == "1":
            good = (u_["word_record"] == "NOT READ" and u_["word_sread"] not in ("NOT READ", "CUT")
                    and "C-21 (the value-accuracy part" in u_["sentence_record"] and len(t_sr) == 5 and t_rec == []
                    and u_["sentence_sread"].startswith("supplementary read, not the record"))
        elif exc == "2":
            good = (u_["word_sread"] == u_["word_record"] and 'numbered": true' in t_sr
                    and 'numbered": true' not in t_rec)
        else:
            good = u_["word_record"] == "NOT READ" and u_["word_sread"] not in ("NOT READ", "CUT") and len(t_sr) == 5
        n_routes += 1
        chk(f"S-READ route '{name}'", good, (u_["word_record"][:30], u_["word_sread"][:30], t_rec, t_sr))
    b_ = dict(OKS, **{"C-22-disk": dict(met=False)})
    Wn = words_both(ends_full(), b_)
    chk("S-READ's readout-2 note names C-22-disk when it is C-22-disk that is unmet",
        Wn["readout2_sread"][KA]["n2"].get("note", "").startswith("C-22-disk not met")
        and Wn["sread_clause_readout2"].endswith("not numbered, C-22-disk not met")
        and Wn["readout2"][KA]["n2"].get("note") is None, (Wn["readout2_sread"][KA]["n2"].get("note"),
                                                           Wn["sread_clause_readout2"][-50:]))
    chk("S-READ: every S-READ sentence opens with the fixed clause and carries the limits",
        all(u["sentence_sread"].startswith("supplementary read, not the record") and LIMITS in u["sentence_sread"]
            for ku in words_both(ends_full(), dict(OKS, **{"C-21": C21_VAL}))["units"].values() for u in ku.values()),
        n_routes)
    # the disk values (C-22-disk) against fine toy grids (wall 3, other potentials than the control's)
    def rich(Vf, n):
        v1, v2 = (value_wide(scalar_blocks(np.concatenate([[0.0], np.geomspace(1e-6, 3.0, nr)]), n, Vf))
                  for nr in (1200, 2400))
        return v2, v2 + (v2 - v1) / 3.0           # the grid value and its second-order extrapolation
    v_c, x_c = rich(lambda x: -2.0 / x, 0)
    d_c = disk_value(("coulomb", 2.0), R=3.0)[1]
    v_b, x_b = rich(lambda x: -0.84 / x ** 2 - 0.3 + 0 * x, 1)
    d_b = disk_value(("bessel", 0.4, -0.3), R=3.0)[1]
    chk("disk values (Coulomb Z = 2, Bessel order 0.4, wall 3): the toy grids converge onto them",
        abs(x_c - d_c) < 0.1 * abs(v_c - d_c) and abs(x_b - d_b) < 0.2 * abs(v_b - d_b) + 1e-12,
        (v_c, x_c, d_c, v_b, x_b, d_b))
    # (9) the item list against section XI
    lc = list_check(list_items())
    chk("list-items: the sums of section XI at their printed digits", lc["all_match"], lc["counts"])
    # (10) the controls are runnable (toy inputs, not the controls' own)
    if not quick:
        tg = _toy_grids5()
        j11 = _jzero_nu(1.0)
        ops = [dict(name="toy -D1-(j11^2/R^2+0.02)", n=1, V=lambda x: -(j11 ** 2 / WALL ** 2 + 0.02) + 0 * x, known=-0.02,
                    expect=dict(word="NEGATIVE", lo=-3e-2, hi=-1e-2, c=1, c0=0)),
               dict(name="toy -D0-3/rho", n=0, V=lambda x: -3.0 / x, known=-9.0,
                    expect=dict(word="NEGATIVE", lo=-1e1, hi=-3.0, c=1, c0=0))]
        r21 = control_C21(tmp / "c21", grids=tg, ops=ops)
        chk("toy C-21 runs (two toy operators on toy grids)", "met" in r21 and r21["fail_input_fails"],
            [(x_["name"], x_["word"]["word"], x_["ok"]) for x_ in r21["reads"]])
        r22 = control_C22(tmp / "c22", grids=tg, ops=ops)
        chk("toy C-22 runs", "met" in r22, [(x_["name"], x_["numbered"], x_["known_inside"]) for x_ in r22["reads"]])
        r23 = control_C23(tmp / "c23", radii=(300, 150), walls=(2.0, 8.0, 32.0, 128.0, 471.0))
        chk("toy C-23 runs (300 and 150 radii)", "met" in r23, [(x_["name"], x_["word"]["word"]) for x_ in r23["reads"]])
        r22d = control_C22disk(tmp / "c22d", grids=tg, ops=[dict(o, disk=("bessel", 1.0, -(j11 ** 2 / WALL ** 2 + 0.02)))
                                                             if o["n"] == 1 else dict(o, disk=("coulomb", 3.0))
                                                             for o in ops])
        chk("toy C-22-disk runs", "met" in r22d, [(x_["name"], x_["disk_value"][:12], x_["numbered"], x_["disk_inside"])
                                                 for x_ in r22d["reads"]])
        r27 = control_C27(tmp / "c27", delta=0.05, grids={"T": np.concatenate([[0.0], np.geomspace(1e-6, 3.0, 80)])})
        chk("toy C-27 runs: the parity split exact on a toy closed form", r27["met"], r27["fail_input_fails"])
        td = timing(tmp / "timing", slots=2, toy=True)
        chk("toy timing unit runs (2 slots)", all(k in td for k in ("wall_per_node_evaluation",
                                                                    "wall_per_local_hessian_point",
                                                                    "wall_per_node_block_step")),
            {k: td.get(k) for k in ("pads_ready_before_items", "items_exit_codes")})
    shutil.rmtree(tmp, ignore_errors=True)
    print("SELFTEST", "PASS" if ok else "FAIL", flush=True)
    return ok


# ============================================================================= main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--list-items", action="store_true")
    ap.add_argument("--list-check", action="store_true")
    ap.add_argument("--solve")
    ap.add_argument("--background")
    ap.add_argument("--no-values", action="store_true")
    ap.add_argument("--control")
    ap.add_argument("--try", dest="try_n", type=int, default=1)
    ap.add_argument("--words", action="store_true")
    ap.add_argument("--timing", action="store_true")
    ap.add_argument("--timing-item")
    ap.add_argument("--timing-pad", type=int)
    ap.add_argument("--toy", action="store_true")
    ap.add_argument("--slots", type=int, default=12)
    ap.add_argument("--parent", type=int)
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest(quick=a.quick) else 1)
    elif a.list_items:
        print(json.dumps(LT.jsonable(list_items())))
    elif a.list_check:
        print(json.dumps(LT.jsonable(list_check(list_items())), indent=1))
    elif a.solve:
        e = run_solve(a.solve, a.out)
        sys.exit(3 if e.get("code_fault") else 0)
    elif a.background:
        e = run_background(a.background, a.out, no_values=a.no_values)
        sys.exit(3 if e.get("code_fault") else 0)
    elif a.control:
        fn = {"C-21": control_C21, "C-22": control_C22, "C-23": control_C23, "C-25": control_C25,
              "C-27": control_C27, "C-28": control_C28, "S-25d": control_S25d, "C-22-disk": control_C22disk}[a.control]
        d = fn(a.out, a.try_n)
        print(json.dumps(dict(id=d["id"], met=d["met"], fail_input_fails=d.get("fail_input_fails"),
                              fail_input_as_plan_says=d.get("fail_input_as_plan_says"))))
    elif a.words:
        run_words(a.out)
    elif a.timing:
        td = timing(a.out, a.slots if a.toy else 12, a.toy)
        print(json.dumps(LT.jsonable(td), indent=1))
        sys.exit(0 if td.get("complete") else 1)
    elif a.timing_item:
        timing_item(a.timing_item, a.out, a.toy)
    elif a.timing_pad is not None:
        timing_pad(a.out, a.timing_pad, a.toy, a.parent)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
