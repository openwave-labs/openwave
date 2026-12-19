"""M5.75, the energy sampled on more angles than carry the field (m5_75_task_details.md, TASK PLANNING section 1):
the interpolated energy (F1), its gradient and the projected Hessian (F2), the sampling checks (F4) and (F5), and
the banded linear algebra the routes share.

EQUATIONS FIRST
---------------
The unknowns x are M5.74's on N carrying angles (m5_74_kick.PG: the axis's ten lab numbers, each free ring's samples,
the Nyquist content of the periodic entries and the wall ring held); X(x) their samples (Nr, N, 10); I_n the exact
spectral interpolation to n angles (M5.74's interp_angles: periodic entries at integer numbers |m| < N/2, the Nyquist
number dropped; antiperiodic entries at half-integer numbers |nu| <= (N - 1)/2; none added), as two real matrices
P_p, P_a (n x N).
(F1) Delta^(n)[x] = E_PG^(n)[I_n X(x)] - E_PG^(n)[X_line], summed per sample against the line's sample (M5.74's
     form of (E4)), E_PG^(n) the functional (E1) of M5.74 on the same radial grid with n angles; n_E = 3N.
(F2) grad_x Delta = C^T I^T grad_Y E_PG^(n),  H = C^T I^T H_Y^(n) I C, C the linear part of x -> X.
     H_Y^(n) is M5.74's element assembly at n angles (its local Hessian at a general point, _elem_tilde): per element
     and angle j the 40 x 40 matrix h_j over (Mt_k, Mt_k+1, d_phi Mt_k, d_phi Mt_k+1). Its sample-space block is
     B = diag_j(h_MM) + diag_j(h_MZ) D_n + D_n^T diag_j(h_ZM) + D_n^T diag_j(h_ZZ) D_n (M5.74's _element_blocks), and
     the projected block is P^T B P. Since D_n P = P D_N on the numbers the grid carries (both act on each number by
     multiplication, the dropped Nyquist number by zero), P^T B P = sum_j [P_a^T h_MM P_b + P_a^T h_MZ (P D)_b +
     (P D)_a^T h_ZM P_b + (P D)_a^T h_ZZ (P D)_b] at angle j, (P D)_e = P_e D_N: the ring blocks are multiplied by the
     interpolation matrices before the band is formed, and the band keeps M5.74's size on N angles. The axis map, the Householder
     reduction of the Nyquist content and the band placement are M5.74's (_red_left, _red_right, _band_place).
(F3) the commutator term is exact on n >= 2N - 1 angles, the trace part of the pin on n >= N; the ordered eigenvalues
     and the term A2 on no finite n (not computed here; the reason for (F4)).
(F4) |Delta^(2 n_E) - Delta^(n_E)| / (1e-3 |Delta^(n_E)| + 1e-12 |E_line|) <= 1: SAMPLING held.
(F5) |Delta_12^(n_E) - Delta^(n_E)| / (1e-4 |Delta^(n_E)| + 1e-12 |E_line|) <= 1: RADIAL SAMPLING held, Delta_12 on
     12 Gauss-Legendre points per element (in place of the read's six).
O10  Delta on 3N, 6N, 12N angles and on 12 Gauss points, each per term (the commutator, A2, the pin).

EQUATION-TO-CODE MAP
--------------------
    I_n, I_n^T (the exact interpolation and its adjoint)          interp_mats, Sampled.to_n, Sampled.from_n
    (F1) and its gradient                                          F1.delta, F1.delta_grad, Sampled.energy
    the absolute energy on n angles (L1, L6)                       F1.energy_abs
    (F2): the projected element blocks, the band, the ring blocks  proj_blocks, assemble_f2
    (F4), (F5), O10                                                F1.check_f4, F1.check_f5, F1.o10
    12 Gauss points per element                                    gauss_points (a context on M5.74's GX6, GW6)
    the banded linear algebra (H + mu M, solves, products)         band_matvec, band_factor, band_solve, band_copy

MODES
-----
    This module is imported by m5_75_descent.py and m5_75_run.py and has no mode of its own; it runs only from the
    frozen copy under the run folder (m5_75_run.py --freeze copies it there), so that every cache, bytecode and
    temporary file lands under the run folder.
"""

import os
import sys

sys.dont_write_bytecode = True
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

from contextlib import contextmanager  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
if HERE.name != "scripts_frozen":
    raise SystemExit("m5_75_energy.py runs only from the frozen copy under the run folder (m5_75_run.py --freeze)")
sys.path.insert(0, str(HERE))

import m5_74_kick as KK  # noqa: E402

KK.own_dirs()

import numpy as np  # noqa: E402
from scipy.linalg import blas as _blas  # noqa: E402
from scipy.linalg import lapack as _lapack  # noqa: E402

HX, C73, LT, RAD = KK.HX, KK.C73, KK.LT, KK.RAD
MULT = 3                      # n_E = 3N
F4_REL, F4_FLOOR = 1e-3, 1e-12
F5_REL, F5_FLOOR = 1e-4, 1e-12
TERMS = ("quartic", "A2", "pin")


# ============================================================================= the interpolation
def interp_mats(N, n):
    """the real matrices of M5.74's exact interpolation from N to n angles: (P_p, P_a), each (n, N); column j is the
    interpolation of the unit sample at angle j"""
    o = type("o", (), {})()
    o.N = int(N)
    o.phi = 2.0 * np.pi * np.arange(N) / N
    X = np.zeros((N, N, 10))
    idx = np.arange(N)
    X[idx, idx, 0] = 1.0
    X[idx, idx, 6] = 1.0
    Y = KK.interp_angles(o, X, n)
    return np.ascontiguousarray(Y[:, :, 0].T), np.ascontiguousarray(Y[:, :, 6].T)


def term_prm(prm, term):
    """the parameters with one term kept (the others switched off)"""
    p = dict(prm)
    if term == "quartic":
        p.update(K=0.0, H=0.0)
    elif term == "A2":
        p.update(kappa=0.0, H=0.0)
    elif term == "pin":
        p.update(kappa=0.0, K=0.0)
    elif term != "all":
        raise ValueError(term)
    return p


@contextmanager
def gauss_points(ng):
    """M5.74's PG.energy with ng Gauss-Legendre points per element in place of six (the module's GX6, GW6 swapped for
    the duration, then restored)"""
    if ng == 6:
        yield
        return
    xg, wg = np.polynomial.legendre.leggauss(ng)
    keep = (KK.GX6, KK.GW6)
    KK.GX6, KK.GW6 = 0.5 * (xg + 1.0), 0.5 * wg
    try:
        yield
    finally:
        KK.GX6, KK.GW6 = keep


class Sampled:
    """one sampling n = mult N of the field carried by N angles: M5.74's PG on n angles (its own holds do not enter:
    only its energy of samples is used), the interpolation matrices, the line's samples on n angles"""

    def __init__(self, pg, X10_ref, mult):
        self.pg = pg
        self.N = pg.N
        self.n = int(mult * pg.N)
        self.ref_n = KK.line_samples(X10_ref, self.n)
        self.pgE = KK.PG(pg.r, self.n, pg.cfg, self.ref_n)
        self.pgE.prm = pg.prm
        self.Pp, self.Pa = interp_mats(self.N, self.n)
        self._pf = None

    def proj_factors(self):
        """the factors of the projection: P and P D_N per entry (n, 10, N), and the left factors [P ; P D_N]^T of the
        two kinds of entry (N, 2n)"""
        if self._pf is None:
            pg = self.pg
            PDp, PDa = self.Pp @ pg.Dp, self.Pa @ pg.Da
            Pf = np.empty((self.n, 10, self.N))
            Pf[:, :6, :] = self.Pp[:, None, :]
            Pf[:, 6:, :] = self.Pa[:, None, :]
            PDf = np.empty((self.n, 10, self.N))
            PDf[:, :6, :] = PDp[:, None, :]
            PDf[:, 6:, :] = PDa[:, None, :]
            LpT = np.ascontiguousarray(np.concatenate([self.Pp, PDp], axis=0).T)
            LaT = np.ascontiguousarray(np.concatenate([self.Pa, PDa], axis=0).T)
            self._pf = (Pf, PDf, LpT, LaT)
        return self._pf

    def to_n(self, X):
        Y = np.empty((X.shape[0], self.n, 10))
        Y[..., :6] = np.einsum("oj,kje->koe", self.Pp, X[..., :6])
        Y[..., 6:] = np.einsum("oj,kje->koe", self.Pa, X[..., 6:])
        return Y

    def from_n(self, GY):
        """I_n^T: the gradient in the N samples from the gradient in the n samples"""
        G = np.empty((GY.shape[0], self.N, 10))
        G[..., :6] = np.einsum("oj,koe->kje", self.Pp, GY[..., :6])
        G[..., 6:] = np.einsum("oj,koe->kje", self.Pa, GY[..., 6:])
        return G

    def energy(self, X, need_grad=False, terms=False, prm=None, absolute=False):
        """Delta^(n) of the N samples X (the change summed per sample against the line on n angles), or the absolute
        E_PG^(n)[I_n X]; with need_grad the gradient in the N samples"""
        Y = self.to_n(X)
        keep = self.pgE.prm
        if prm is not None:
            self.pgE.prm = prm
        try:
            ref = None if absolute else self.ref_n
            if not need_grad:
                return self.pgE.energy(Y, need_grad=False, X_ref=ref)
            if terms:
                E, gY, gts = self.pgE.energy(Y, need_grad=True, X_ref=ref, terms=True)
                return E, self.from_n(gY), [self.from_n(g_) for g_ in gts]
            E, gY = self.pgE.energy(Y, need_grad=True, X_ref=ref)
            return E, self.from_n(gY)
        finally:
            self.pgE.prm = keep


# ============================================================================= (F1), (F4), (F5), O10
class F1:
    """(F1) on the grid pg (N carrying angles, its holds the line's), sampled on mult N angles; X10_ref the reference
    (the line, independent of the angle). Also the checks (F4), (F5) and the readout O10."""

    def __init__(self, pg, X10_ref, mult=MULT, E_line_abs=None):
        self.pg = pg
        self.X10_ref = np.asarray(X10_ref, float)
        self.mult = int(mult)
        self._s = {}
        self.S = self.sampled(self.mult)
        self.line_N = KK.line_samples(self.X10_ref, pg.N)
        self.E_line = self.energy_abs(self.line_N) if E_line_abs is None else float(E_line_abs)
        self.counts = dict(ev=0, evg=0, hess=0, f4=0, f5=0)

    def sampled(self, mult):
        if mult not in self._s:
            self._s[mult] = Sampled(self.pg, self.X10_ref, mult)
        return self._s[mult]

    # ---- energies
    def energy_abs(self, X, mult=None):
        return self.sampled(mult or self.mult).energy(X, absolute=True)

    def delta_X(self, X, mult=None, prm=None, gauss=6):
        with gauss_points(gauss):
            return self.sampled(mult or self.mult).energy(X, prm=prm)

    def delta(self, x, mult=None):
        self.counts["ev"] += 1
        return self.delta_X(self.pg.unpack(x), mult)

    def delta_grad(self, x):
        self.counts["evg"] += 1
        E, gX = self.S.energy(self.pg.unpack(x), need_grad=True)
        return E, self.pg.adj(gX)

    def delta_grad_X(self, X, mult=None, prm=None):
        return self.sampled(mult or self.mult).energy(X, need_grad=True, prm=prm)

    # ---- the checks
    def check_f4(self, X, d0=None, mult2=None):
        """(F4): Delta on 2 n_E against n_E; returns the record (ratio, held, both values). mult2: C-12's failing
        input (the same sampling on both sides)"""
        self.counts["f4"] += 1
        d1 = self.delta_X(X) if d0 is None else d0
        d2 = self.delta_X(X, 2 * self.mult if mult2 is None else mult2)
        ratio = abs(d2 - d1) / (F4_REL * abs(d1) + F4_FLOOR * abs(self.E_line))
        return dict(ratio=float(ratio), held=bool(ratio <= 1.0), d_nE=float(d1), d_2nE=float(d2))

    def check_f5(self, X, d0=None, gauss2=12):
        """(F5): Delta on 12 Gauss points per element against six, on n_E angles. gauss2: C-14's failing input (six
        points on both sides)"""
        self.counts["f5"] += 1
        d1 = self.delta_X(X) if d0 is None else d0
        d12 = self.delta_X(X, gauss=gauss2)
        ratio = abs(d12 - d1) / (F5_REL * abs(d1) + F5_FLOOR * abs(self.E_line))
        return dict(ratio=float(ratio), held=bool(ratio <= 1.0), d_6=float(d1), d_12=float(d12))

    def o10(self, X, lab=True):
        """O10: the change on 3N, 6N, 12N angles and on 12 Gauss points, each per term; M5.74's lab-frame energy on 96
        lab angles beside (the line's own beside it, both absolute)"""
        out = {}
        for tag, mult, ng in (("3N", self.mult, 6), ("6N", 2 * self.mult, 6), ("12N", 4 * self.mult, 6),
                              ("3N_gauss12", self.mult, 12)):
            row = dict(all=self.delta_X(X, mult, gauss=ng))
            for t in TERMS:
                row[t] = self.delta_X(X, mult, prm=term_prm(self.pg.prm, t), gauss=ng)
            out[tag] = row
        if lab:
            out["lab96"] = dict(state=KK.lab_energy(self.pg, X, 96), line=KK.lab_energy(self.pg, self.line_N, 96))
        return out

    # ---- (F2)
    def hessian(self, X, sigma_g=0.0, out="band", mult=None):
        self.counts["hess"] += 1
        return assemble_f2(self, X, sigma_g=sigma_g, out=out, mult=mult)


# ============================================================================= (F2): the projected assembly
def proj_blocks(S, Ht):
    """the projected sample-space blocks of a chunk of elements from their per-angle matrices Ht (nel, n, 40, 40) on
    n angles: for each side pair (k k), (k k+1), (k+1 k+1) an array (nel, 10, N, 10, N) equal to P^T B P of M5.74's
    _element_blocks at n angles, formed as Q_MM + Q_MZ D_N + D_N^T Q_ZM + D_N^T Q_ZZ D_N"""
    N, n = S.N, S.n
    nel = Ht.shape[0]
    Pf, PDf, LpT, LaT = S.proj_factors()

    blocks = []
    for s1, s2 in ((0, 0), (0, 1), (1, 1)):
        M1, M2 = slice(10 * s1, 10 * s1 + 10), slice(10 * s2, 10 * s2 + 10)
        Z1, Z2 = slice(20 + 10 * s1, 30 + 10 * s1), slice(20 + 10 * s2, 30 + 10 * s2)
        # the right factors: Rm[k, j, a, b, l] = h_MM P_b + h_MZ (P D)_b, Rz = h_ZM P_b + h_ZZ (P D)_b
        R = np.empty((nel, 10, 2, n, 10, N))
        Rm = Ht[:, :, M1, M2, None] * Pf[None, :, None, :, :] + Ht[:, :, M1, Z2, None] * PDf[None, :, None, :, :]
        Rz = Ht[:, :, Z1, M2, None] * Pf[None, :, None, :, :] + Ht[:, :, Z1, Z2, None] * PDf[None, :, None, :, :]
        R[:, :, 0] = np.transpose(Rm, (0, 2, 1, 3, 4))
        R[:, :, 1] = np.transpose(Rz, (0, 2, 1, 3, 4))
        R = R.reshape(nel, 10, 2 * n, 10 * N)
        # the left factor [P_a ; (P D)_a]^T, one product per kind of entry
        B = np.empty((nel, 10, N, 10 * N))
        B[:, :6] = np.matmul(LpT, R[:, :6])
        B[:, 6:] = np.matmul(LaT, R[:, 6:])
        blocks.append(B.reshape(nel, 10, N, 10, N))
    return blocks


def proj_blocks_literal(S, Ht):
    """the same blocks the literal way: M5.74's _element_blocks on n angles, then P^T B P (the selftest's reference)"""
    Bs = KK._element_blocks(S.pgE, Ht)
    N, n = S.N, S.n
    Pfull = np.zeros((10, n, 10, N))
    for e in range(10):
        Pfull[e, :, e, :] = S.Pp if e < 6 else S.Pa
    Pm = Pfull.reshape(10 * n, 10 * N)
    out = []
    for B in Bs:
        nel = B.shape[0]
        Bm = B.reshape(nel, 10 * n, 10 * n)
        out.append(np.matmul(Pm.T, np.matmul(Bm, Pm)).reshape(nel, 10, N, 10, N))
    return out


def assemble_f2(F, X, sigma_g=0.0, out="band", mult=None, literal=False):
    """(F2) at the N samples X: out 'band' the upper band (kd + 1, n) of H + sigma_g G on N angles (M5.74's layout);
    'blocks' the ring blocks (D, C, G) for the read's _count (M5.74's layout: block 0 the axis padded with inert
    unknowns). The element blocks on n angles are held one chunk at a time."""
    S = F.sampled(mult or F.mult)
    pg = S.pg
    N, nb, kd = pg.N, pg.nb, pg.kd
    Y = S.to_n(np.asarray(X, float))
    pgE = S.pgE
    Zf = pgE.dphi(Y) + np.einsum("ef,kjf->kje", pgE.Kc, Y)
    prm = HX.dens_prm(pg.cfg)
    ne = pg.Nr - 1
    nfree = pg.nfree
    if out == "band":
        ab = np.zeros((kd + 1, pg.n), order="F")
    else:
        Db = np.zeros((nfree + 1, nb, nb))
        Cb = np.zeros((nfree, nb, nb))
        Gb = np.zeros((nfree + 1, nb))
        Gb[0, :10] = pg.Gx[:10]
        Gb[1:] = pg.Gx[10:].reshape(nfree, nb)
        for i in range(10, nb):
            Db[0, i, i] = 1.0
    pend = None
    ch = max(2, int(4096 // (S.n * 10)))
    Yc = np.ascontiguousarray(Y)
    Zc = np.ascontiguousarray(Zf)
    Kc = np.ascontiguousarray(pgE.Kc)
    for c0 in range(0, ne, ch):
        c1 = min(ne, c0 + ch)
        why = KK.stop_reason()
        if why:
            raise LT.Cut(why)
        Ht = np.zeros((c1 - c0, S.n, 40, 40))
        rc = KK._elem_tilde(Yc, Zc, pg.r, c0, c1, prm, Kc, 0, Ht, KK.GX6, KK.GW6)
        if rc != 0:
            raise FloatingPointError(f"the local Hessian failed at an element of the chunk {c0} (code {rc})")
        if not np.all(np.isfinite(Ht)):
            raise FloatingPointError("an element matrix that is not finite")
        Bkk, Bk1, B11 = (proj_blocks_literal if literal else proj_blocks)(S, Ht)
        for i, k in enumerate(range(c0, c1)):
            Dk = Bkk[i] if pend is None else Bkk[i] + pend
            pend = B11[i]
            axis = (k == 0)
            Dred = KK._red_right(pg, KK._red_left(pg, Dk.reshape(10, N, 10 * N), axis).reshape(-1, 10, N), axis)
            o_k = 0 if axis else 10 + (k - 1) * nb
            Cred = None
            if k + 1 <= ne - 1:
                Cred = KK._red_right(pg, KK._red_left(pg, Bk1[i].reshape(10, N, 10 * N), axis).reshape(-1, 10, N),
                                     False)
            if out == "band":
                KK._band_place(ab, kd, o_k, o_k, np.ascontiguousarray(Dred), True)
                if Cred is not None:
                    KK._band_place(ab, kd, o_k, 10 + k * nb, np.ascontiguousarray(Cred), False)
            else:
                if axis:
                    Db[0, :10, :10] = Dred
                    if Cred is not None:
                        Cb[0, :10, :] = Cred
                else:
                    Db[k] = Dred
                    if Cred is not None:
                        Cb[k] = Cred
    if out == "band":
        ab[kd] += sigma_g * pg.Gx
        if not np.isfinite(float(np.sum(ab))):
            raise FloatingPointError("a banded Hessian that is not finite")
        return ab
    Db = 0.5 * (Db + np.transpose(Db, (0, 2, 1)))
    return dict(D=Db, C=Cb, G=Gb)


def blocks_to_band(blk, kd, n):
    """the upper band of the matrix whose ring blocks are blk (the axis block's inert unknowns left out)"""
    D, C = blk["D"], blk["C"]
    nb = D.shape[1]
    ab = np.zeros((kd + 1, n))
    KK._band_place(ab, kd, 0, 0, np.ascontiguousarray(D[0][:10, :10]), True)
    KK._band_place(ab, kd, 0, 10, np.ascontiguousarray(C[0][:10, :]), False)
    for k in range(1, D.shape[0]):
        o = 10 + (k - 1) * nb
        KK._band_place(ab, kd, o, o, np.ascontiguousarray(D[k]), True)
        if k < C.shape[0]:
            KK._band_place(ab, kd, o, o + nb, np.ascontiguousarray(C[k]), False)
    return ab


# ============================================================================= the banded linear algebra
def band_matvec(ab, v):
    """y = A v, A symmetric in upper band storage ab (kd + 1, n) (BLAS dsbmv)"""
    kd = ab.shape[0] - 1
    return _blas.dsbmv(kd, 1.0, ab, np.ascontiguousarray(v, float))


def band_factor(ab, overwrite=False):
    """the banded Cholesky factor of ab (upper, LAPACK dpbtrf), or None when the matrix is not positive definite"""
    c, info = _lapack.dpbtrf(ab, lower=0, overwrite_ab=int(bool(overwrite)))
    if info != 0 or not np.all(np.isfinite(c[-1])):
        return None
    return c


def band_copy(ab):
    """a copy in Fortran order (factorized in place by band_factor with no further copy)"""
    return np.array(ab, order="F", copy=True)


def band_solve(c, b):
    if c is None:
        raise FloatingPointError("a banded solve with no factor")
    x, info = _lapack.dpbtrs(c, np.ascontiguousarray(b, float), lower=0)
    if info != 0:
        raise FloatingPointError("a banded solve failed")
    return x


def band_upper_matvec(c, v):
    """y = U v with U the upper triangular band factor (M = U^T U)"""
    kd = c.shape[0] - 1
    return _blas.dtbmv(kd, c, np.ascontiguousarray(v, float), lower=0, trans=0)


def band_upper_solve(c, b, trans=0):
    """U^{-1} b (trans 0) or U^{-T} b (trans 1)"""
    x, info = _lapack.dtbtrs(c, np.ascontiguousarray(b, float)[:, None], uplo="U", trans="T" if trans else "N")
    if info != 0:
        raise FloatingPointError("a triangular solve failed")
    return x[:, 0]


def dense_to_band(A, kd=None):
    """the upper band storage of a symmetric matrix"""
    n = A.shape[0]
    kd = n - 1 if kd is None else kd
    ab = np.zeros((kd + 1, n), order="F")
    for d in range(kd + 1):
        ab[kd - d, d:] = np.diagonal(A, d)
    return ab


def band_to_dense(ab):
    kd, n = ab.shape[0] - 1, ab.shape[1]
    A = np.zeros((n, n))
    for d in range(kd + 1):
        idx = np.arange(n - d)
        A[idx, idx + d] = ab[kd - d, d:]
        A[idx + d, idx] = ab[kd - d, d:]
    return A
