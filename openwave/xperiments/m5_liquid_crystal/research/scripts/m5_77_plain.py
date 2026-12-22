"""M5.77, the plain gradient term (m5_77_task_details.md, TASK PLANNING sections 8 to 10 and 12): the term (G6), its
gradient and its constant Hessian, the term's node blocks for the read's assembly, the sector solve with the term,
the core radius and the grid condition (G8), the slope fit (G9), the core energy (G10), the stationarity relation
(G5), and the minor-block form (G12) of the same term.

EQUATIONS FIRST
---------------
(G6) Q^(n) = sum_{k,q,j} W_q L_k rho_kq (2 pi / n) (1/2) ( ||A_kj||_F^2 + ||B_kqj / rho_kq||_F^2 ),
     A_kj = (Mt_k+1,j - Mt_kj) / L_k, B_kqj = (1 - t_q) (D_phi Mt)_kj + t_q (D_phi Mt)_k+1,j, D_phi Mt = d_phi Mt +
     (1/2) [J, Mt] (Kc on the entries); Mt the field of (1') whole (its trace part included).
     ||A||_F^2 = a^T GM a with GM_ef = tr(E_e^T E_f) on the ten entries (EMAT of the record).
     Delta_K[x] = (E_PG^(nE) + K Q^(nE))[I_nE X(x)] - (E_PG^(nE) + K Q^(nE))[X_line,K], summed per sample.
     The gradient K C^T I^T grad_Y Q (linear in x); the Hessian K L, L assembled on N angles (exact by the degree:
     the density holds numbers up to N - 1) and added into the band of (F2).
(G5) sigma = (E_pin - E_4 - pi K delta^2 w^2) / (E_pin + E_4), w = 1/2;
     sigma_W = sigma + pi R_w^2 k u_w'^2 / (E_pin + E_4), k = K + 2 K_lambda w4(delta, eps), w4 = delta^4 / (delta^4 +
     eps^4), u_w' the outer element's difference of the half-gap.
(G7) c_* = sqrt(3 a b), a = E_4[X_line], b = E_pin[X_line], K_j = (c_j / c_*) c_* / Q[X_line] (labeled 3D values).
(G8) u(r_c) = u(R_w) / 2 by linear interpolation between nodes; #{k >= 1 : rho_k < r_c} >= 3 at K1.
(G9) S_fit = d E_enc / d ln R fitted on 2 <= R <= 6 (E_enc: the energy of (E1) and of K Q over the elements inside R);
     S = (pi / 2) K delta^2; S_tail = the fit on the same nodes of the enclosed form whose slope is
     S (1 - K / (2 H R^2) + K (K + 4 k) / (4 H^2 R^4)), i.e. S (ln R + K / (4 H R^2) - K (K + 4 k) / (16 H^2 R^4)).
(G10) B = E_line,K - S ln(R_w / r_c).
(G12) Q_mb: (G6) with Pi A Pi and Pi B Pi, Pi = diag(0, 1, 1, 0) (the co-rotating pair plane): GM_Pi in place of GM.
The sector solve (section 9): M5.70's continuation (the read's damped Newton) on the line's own sector (s, u, e0, e3)
     for the sector energy of (E1) plus K Q; its end test with the half decrement at most 1e-24 of the energy and the
     read's other clauses (a positive definite sector Hessian, the last step's change of u at most 1e-12 of itself);
     the stay-near bar of the read is not applied (the solve is meant to move).

EQUATION-TO-CODE MAP
--------------------
    GM, GM_PI (the Frobenius Gram of the entries, full and on the pair plane)    gram, GM, GM_PI
    (G6) on n samples: the energy, the change per sample, the gradient         q_samples
    (G6) of N carried samples through I_n, its gradient in x                   q_change, q_change_grad
    K L added into an upper band on N angles (the read's ring layout)          add_band, band_of_term
    the term's node blocks for the read's block assembly (number nu)           node_blocks
    (G6) on the sector (one dimension), its gradient and its band              q1, q1_grad, q1_blocks, SectorPlain
    the sector solve with the term                                             solve_line
    (G8) the core radius, its second path, the grid condition                 core_radius, core_radius_bisect,
                                                                               grid_condition
    (G9), (G10) the enclosed energy, the slope fit, the tail, B               element_energies, slope_fit, s_closed,
                                                                               s_tail, core_energy
    (G5) sigma and sigma_W                                                     stiffness_k, sigma_of
    (G7) the coefficients                                                      coefficients

MODES
-----
    Imported by m5_77_run.py, m5_77_continue.py and m5_77_reads.py (no mode of its own); it runs only from a frozen
    copy (python3 -I -B m5_77_run.py --freeze copies it under the run folder).
"""

import os
import sys

sys.dont_write_bytecode = True
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
if HERE.name != "scripts_frozen":
    raise SystemExit("m5_77_plain.py runs only from a frozen copy under the run folder (m5_77_run.py --freeze)")
sys.path.insert(0, str(HERE))

import m5_75_energy as EN  # noqa: E402

KK, HX, LT = EN.KK, EN.HX, EN.LT
KK.own_dirs()

import numpy as np  # noqa: E402

EMAT = KK.EMAT
PI_MB = np.diag([0.0, 1.0, 1.0, 0.0])


def gram(proj=None):
    """GM_ef = tr(E_e^T E_f), or tr((Pi E_e Pi)^T (Pi E_f Pi)) with the projector Pi (G12)"""
    E = EMAT if proj is None else np.einsum("ab,ebc,cd->ead", proj, EMAT, proj)
    return np.einsum("eij,fij->ef", E, E)


GM = gram()
GM_PI = gram(PI_MB)


def gauss_rule(ng=6):
    if ng == 6:
        return KK.GX6, KK.GW6
    xg, wg = np.polynomial.legendre.leggauss(ng)
    return 0.5 * (xg + 1.0), 0.5 * wg


# ============================================================================= (G6) on samples
def q_samples(pgn, Y, gm=GM, Yref=None, ng=6, need_grad=False, elements=False, corot=True):
    """(G6) of the samples Y (Nr, n, 10) on the angles of pgn (its dphi and Kc, its radii); with Yref the change summed
    per sample against Yref's sample; need_grad: the gradient in the samples Y; elements: the per-element sums too.
    corot False: D_phi without (1/2)[J, .] (C-22's failing input)"""
    r = pgn.r
    L = np.diff(r)
    n = Y.shape[1]
    xg, wg = gauss_rule(ng)
    Kc = pgn.Kc if corot else 0.0 * pgn.Kc

    def parts(Y_):
        Z = pgn.dphi(Y_) + np.einsum("ef,kjf->kje", Kc, Y_)
        a = (Y_[1:] - Y_[:-1]) / L[:, None, None]
        return Z, a
    Z, a = parts(Y)
    if Yref is not None:
        Z0, a0 = parts(Yref)
    fa = 0.5 * np.einsum("kje,ef,kjf->kj", a, gm, a)
    if Yref is not None:
        fa = fa - 0.5 * np.einsum("kje,ef,kjf->kj", a0, gm, a0)
    E_el = np.zeros(len(L))
    gY = np.zeros_like(Y) if need_grad else None
    gZ = np.zeros_like(Y) if need_grad else None
    for t, wt in zip(xg, wg):
        rho = r[:-1] + t * L
        w = wt * L * rho * (2.0 * np.pi / n)
        b = ((1.0 - t) * Z[:-1] + t * Z[1:]) / rho[:, None, None]
        fb = 0.5 * np.einsum("kje,ef,kjf->kj", b, gm, b)
        if Yref is not None:
            b0 = ((1.0 - t) * Z0[:-1] + t * Z0[1:]) / rho[:, None, None]
            fb = fb - 0.5 * np.einsum("kje,ef,kjf->kj", b0, gm, b0)
        E_el += w * np.sum(fa + fb, axis=1)
        if need_grad:
            ga = (w / L)[:, None, None] * np.einsum("ef,kjf->kje", gm, a)
            gY[:-1] -= ga
            gY[1:] += ga
            gb = (w / rho)[:, None, None] * np.einsum("ef,kjf->kje", gm, b)
            gZ[:-1] += (1.0 - t) * gb
            gZ[1:] += t * gb
    E = float(np.sum(E_el))
    out = [E]
    if need_grad:
        gY = gY + pgn.dphi_adj(gZ) + np.einsum("ef,kje->kjf", Kc, gZ)
        out.append(gY)
    if elements:
        out.append(E_el)
    return out[0] if len(out) == 1 else tuple(out)


def q_change(F, X, X10_ref, mult=None, ng=6, gm=GM):
    """Q^(n)[I_n X] - Q^(n)[X_ref] summed per sample, n = mult N (F the record's (F1), its sampling)"""
    S = F.sampled(mult or F.mult)
    Y = S.to_n(np.asarray(X, float))
    Yr = KK.line_samples(np.asarray(X10_ref, float), S.n)
    return q_samples(S.pgE, Y, gm=gm, Yref=Yr, ng=ng)


def q_change_grad(F, X, X10_ref, gm=GM):
    """the change on n_E angles and its gradient in the N samples (I_n^T applied)"""
    S = F.sampled(F.mult)
    Y = S.to_n(np.asarray(X, float))
    Yr = KK.line_samples(np.asarray(X10_ref, float), S.n)
    E, gY = q_samples(S.pgE, Y, gm=gm, Yref=Yr, need_grad=True)
    return E, S.from_n(gY)


def q_abs(F, X, mult=None, gm=GM, ng=6, elements=False):
    S = F.sampled(mult or F.mult)
    return q_samples(S.pgE, S.to_n(np.asarray(X, float)), gm=gm, ng=ng, elements=elements)


# ============================================================================= K L into the band
def _local_T(L, t, rho, Kc):
    """the map from the element's local variables (Mt_k, Mt_k+1, d_phi Mt_k, d_phi Mt_k+1) (40) to the density's
    inputs (x, d_rho x, D_phi x / rho) (30) at one Gauss point, as in M5.74's element assembly"""
    T = np.zeros((30, 40))
    for side in range(2):
        ph = (1.0 - t) if side == 0 else t
        for c in range(10):
            col = 10 * side + c
            T[c, col] += ph
            T[10 + c, col] += (-1.0 / L) if side == 0 else (1.0 / L)
            for f in range(10):
                if Kc[f, c] != 0.0:
                    T[20 + f, col] += ph * Kc[f, c] / rho
            T[20 + c, 20 + 10 * side + c] += ph / rho
    return T


def element_mats(pg, k0, k1, gm=GM):
    """the element matrices of Q (independent of the angle) in M5.74's local variables, (k1 - k0, 40, 40), with the
    weights W_q L_k rho_kq 2 pi / N"""
    Hd = np.zeros((30, 30))
    Hd[10:20, 10:20] = gm
    Hd[20:30, 20:30] = gm
    out = np.zeros((k1 - k0, 40, 40))
    for i, k in enumerate(range(k0, k1)):
        L = pg.r[k + 1] - pg.r[k]
        for t, wt in zip(KK.GX6, KK.GW6):
            rho = pg.r[k] + t * L
            w = wt * L * rho * (2.0 * np.pi / pg.N)
            T = _local_T(L, t, rho, pg.Kc)
            out[i] += w * (T.T @ Hd @ T)
    return out


def add_band(pg, ab, K, gm=GM, chunk=None):
    """ab += K L in place (the upper band (kd + 1, n) of M5.74's layout), the element blocks formed one chunk at a
    time; no banded array of its own"""
    if K == 0.0:
        return ab
    N, nb, kd = pg.N, pg.nb, pg.kd
    ne = pg.Nr - 1
    ch = chunk or max(2, int(4096 // (N * 10)))
    pend = None
    for c0 in range(0, ne, ch):
        c1 = min(ne, c0 + ch)
        why = KK.stop_reason()
        if why:
            raise LT.Cut(why)
        h = element_mats(pg, c0, c1, gm)
        Ht = np.ascontiguousarray(np.broadcast_to(h[:, None], (c1 - c0, N, 40, 40)))
        Bkk, Bk1, B11 = KK._element_blocks(pg, Ht)
        for i, k in enumerate(range(c0, c1)):
            Dk = Bkk[i] if pend is None else Bkk[i] + pend
            pend = B11[i]
            axis = (k == 0)
            Dred = KK._red_right(pg, KK._red_left(pg, Dk.reshape(10, N, 10 * N), axis).reshape(-1, 10, N), axis)
            o_k = 0 if axis else 10 + (k - 1) * nb
            KK._band_place(ab, kd, o_k, o_k, np.ascontiguousarray(K * Dred), True)
            if k + 1 <= ne - 1:
                Cred = KK._red_right(pg, KK._red_left(pg, Bk1[i].reshape(10, N, 10 * N), axis).reshape(-1, 10, N),
                                     False)
                KK._band_place(ab, kd, o_k, 10 + k * nb, np.ascontiguousarray(K * Cred), False)
    if not np.isfinite(float(np.sum(ab))):
        raise FloatingPointError("a banded Hessian with the term that is not finite")
    return ab


def band_of_term(pg, K=1.0, gm=GM):
    """K L alone as an upper band (the selftest's and C-22's reference; a run adds the term into its own band)"""
    ab = np.zeros((pg.kd + 1, pg.n), order="F")
    return add_band(pg, ab, K, gm)


# ============================================================================= the term's node blocks (number nu)
def node_blocks(r, ents, nu, cplx, K, gm=GM):
    """the term's second variation as node blocks (D, C) of the read's assembly (20) at number nu, made by the read's
    own _assemble from the density's constant Hessian (GM on d_rho x and on D_phi x / rho); to be added by
    block_matrices_extra"""
    r = np.ascontiguousarray(r, float)
    ne = len(r) - 1
    h = np.zeros((ne, 6, 30, 30))
    h[:, :, 10:20, 10:20] = gm
    h[:, :, 20:30, 20:30] = gm
    ents_a = np.array(ents, np.int64)
    mb = len(ents)
    D = np.zeros((len(r), mb, mb), complex)
    C = np.zeros((len(r) - 1, mb, mb), complex)
    rc = HX._assemble(h, r, np.arange(30, dtype=np.int64), ents_a, float(nu), bool(cplx),
                      np.ascontiguousarray(HX.kc_matrix()), D, C)
    if rc != 0:
        raise ValueError("the term's assembly lacks an input")
    return K * D, K * C


# ============================================================================= (G6) on the sector
def q1(r, X10, gm=GM, ng=6, elements=False):
    """(G6) of a field independent of the angle, nodal X10 (Nr, 10): 2 pi sum W_q L_k rho (1/2)(a^T GM a + b^T GM b),
    a = (X_k+1 - X_k) / L, b = Kc ((1 - t) X_k + t X_k+1) / rho"""
    r = np.asarray(r, float)
    L = np.diff(r)
    Kc = HX.kc_matrix()
    a = (X10[1:] - X10[:-1]) / L[:, None]
    fa = 0.5 * np.einsum("ke,ef,kf->k", a, gm, a)
    xg, wg = gauss_rule(ng)
    E_el = np.zeros(len(L))
    for t, wt in zip(xg, wg):
        rho = r[:-1] + t * L
        w = 2.0 * np.pi * wt * L * rho
        b = ((1.0 - t) * X10[:-1] + t * X10[1:]) @ Kc.T / rho[:, None]
        E_el += w * (fa + 0.5 * np.einsum("ke,ef,kf->k", b, gm, b))
    return (float(np.sum(E_el)), E_el) if elements else float(np.sum(E_el))


def q1_blocks(r, gm=GM):
    """the constant Hessian of q1 in the nodal entries: D (Nr, 10, 10), C (Nr - 1, 10, 10) (C[k] couples node k with
    node k + 1)"""
    r = np.asarray(r, float)
    Nr = len(r)
    Kc = HX.kc_matrix()
    D = np.zeros((Nr, 10, 10))
    C = np.zeros((Nr - 1, 10, 10))
    for k in range(Nr - 1):
        L = r[k + 1] - r[k]
        for t, wt in zip(KK.GX6, KK.GW6):
            rho = r[k] + t * L
            w = 2.0 * np.pi * wt * L * rho
            # a = (X_k+1 - X_k) / L: d a / d X_k = -I / L, d a / d X_k+1 = I / L
            Ga = gm / (L * L)
            Pb0, Pb1 = (1.0 - t) * Kc / rho, t * Kc / rho
            D[k] += w * (Ga + Pb0.T @ gm @ Pb0)
            D[k + 1] += w * (Ga + Pb1.T @ gm @ Pb1)
            C[k] += w * (-Ga + Pb0.T @ gm @ Pb1)
    return D, C


def q1_grad(r, X10, gm=GM):
    """the nodal gradient of q1 (Nr, 10): D X and C couplings (q1 is quadratic in the entries)"""
    D, C = q1_blocks(r, gm)
    g = np.einsum("kef,kf->ke", D, X10)
    g[:-1] += np.einsum("kef,kf->ke", C, X10[1:])
    g[1:] += np.einsum("kfe,kf->ke", C, X10[:-1])
    return g


class SectorPlain(HX.Sector):
    """M5.70's sector (s, u, e0, e3) with K Q added to its energy, its gradient and its band"""

    def __init__(self, r, cfg, X10, K, gm=GM, grad_scale=1.0):
        super().__init__(r, cfg, X10)
        self.K = float(K)
        self.gm = gm
        self.grad_scale = float(grad_scale)          # C-23's failing input: the term's gradient scaled by 0.9
        D, C = q1_blocks(self.r, gm)
        sec = np.array(HX.SEC_ENT)
        self._Dq = D[:, sec][:, :, sec]
        self._Cq = C[:, sec][:, :, sec]
        self._D10, self._C10 = D, C
        self._abq = self._band(self._Dq, self._Cq) if self.K != 0.0 else None

    def q(self, x):
        return q1(self.r, self.X(x), self.gm)

    def ev(self, x):
        E = super().ev(x)
        return E + self.K * self.q(x) if self.K != 0.0 else E

    def evh(self, x):
        E, g, ab = super().evh(x)
        if self.K == 0.0:
            return E, g, ab
        X = self.X(x)
        gq = np.einsum("kef,kf->ke", self._D10, X)
        gq[:-1] += np.einsum("kef,kf->ke", self._C10, X[1:])
        gq[1:] += np.einsum("kfe,kf->ke", self._C10, X[:-1])
        sec = np.array(HX.SEC_ENT)
        gs = gq[:, sec][self.idx[:, 0], self.idx[:, 1]]
        return E + self.K * q1(self.r, X, self.gm), g + self.grad_scale * self.K * gs, ab + self.K * self._abq


def solve_line(r, X10_start, cfg, K, gm=GM, dec_bar=1e-24, stay_near=False, check=KK.stop_reason, grad_scale=1.0):
    """section 9: M5.70's continuation on the sector for (E1) plus K Q from X10_start; the end test with the half
    decrement at most dec_bar of the energy; returns dict(word ('SOLVED' or 'NOT SOLVED'), reason, X10, E, rec)"""
    sec = SectorPlain(r, cfg, X10_start, K, gm, grad_scale)
    x0 = sec.pack(np.asarray(X10_start, float))
    move = sec.move_idx() if stay_near else np.zeros(0, np.int64)
    x, rec = HX.continuation(x0, sec.ev, sec.evh, sec.ui, move, sec.b0, check=check, caps=dict(dec=float(dec_bar)))
    X10 = sec.X(x)
    word = "SOLVED" if rec["word"] is None else "NOT SOLVED"
    E = sec.ev(x)
    rec = {k_: v_ for k_, v_ in rec.items() if k_ != "history"} | dict(n_history=len(rec.get("history", [])))
    return dict(word=word, reason=rec.get("reason"), X10=X10, E=E, E_term=(K * sec.q(x)), K=float(K), rec=rec)


# ============================================================================= (G8), (G9), (G10), (G5), (G7)
def core_radius(r, u, u_w=None):
    """(G8): the first crossing of u(r_c) = u(R_w) / 2 from the axis, by linear interpolation between nodes; the nodes
    inside, the axis node not counted"""
    r, u = np.asarray(r, float), np.asarray(u, float)
    half = 0.5 * (u[-1] if u_w is None else u_w)
    idx = np.nonzero(u >= half)[0]
    idx = idx[idx >= 1]
    if len(idx) == 0:
        return dict(rc=None, nodes_inside=None, half=half)
    i = int(idx[0])
    rc = float(r[i - 1] + (half - u[i - 1]) * (r[i] - r[i - 1]) / (u[i] - u[i - 1]))
    return dict(rc=rc, nodes_inside=int(np.sum((np.arange(len(r)) >= 1) & (r < rc))), half=half, node=i)


def core_radius_bisect(r, u, u_w=None, its=200):
    """a second code path for (G8): bisection on the piecewise-linear interpolant (np.interp) between the axis and the
    first node at or above the half value"""
    r, u = np.asarray(r, float), np.asarray(u, float)
    half = 0.5 * (u[-1] if u_w is None else u_w)
    above = np.nonzero(u >= half)[0]
    above = above[above >= 1]
    if len(above) == 0:
        return None
    lo, hi = float(r[0]), float(r[above[0]])
    for _ in range(its):
        mid = 0.5 * (lo + hi)
        if np.interp(mid, r, u) >= half:
            hi = mid
        else:
            lo = mid
        if hi - lo <= 1e-17 * hi:
            break
    return 0.5 * (lo + hi)


def grid_condition(core, need=3):
    return bool(core.get("nodes_inside") is not None and core["nodes_inside"] >= need)


def element_energies(F, X, K, X10_term_ref=None, gm=GM):
    """the absolute energy per element of (E1) on n_E angles plus K Q (the enclosed energy's increments)"""
    S = F.sampled(F.mult)
    pgE = S.pgE
    Y = S.to_n(np.asarray(X, float))
    Zf = pgE.dphi(Y) + np.einsum("ef,kjf->kje", pgE.Kc, Y)
    ne = pgE.Nr - 1
    e_el = np.zeros(ne)
    for c0 in range(0, ne, pgE.chunk):
        ks = np.arange(c0, min(ne, c0 + pgE.chunk))
        L = pgE.L[ks]
        for t, wt in zip(KK.GX6, KK.GW6):
            rho = pgE.r[ks] + t * L
            w = (wt * L * rho * (2.0 * np.pi / pgE.N))[:, None]
            f, _ = pgE._dens(Y, Zf, ks, t, rho, L, False)
            e_el[ks] += np.sum(w * f, axis=1)
    if K != 0.0:
        _, qe = q_samples(pgE, Y, gm=gm, elements=True)
        e_el = e_el + K * qe
    return e_el


def slope_fit(r, e_el, lo=2.0, hi=6.0):
    """(G9) S_fit: the least-squares slope of E_enc(R) = the cumulative element energies at the elements' outer nodes
    R against ln R on lo <= R <= hi"""
    R = np.asarray(r, float)[1:]
    cum = np.cumsum(e_el)
    m = (R >= lo) & (R <= hi)
    return float(np.polyfit(np.log(R[m]), cum[m], 1)[0]), int(np.sum(m))


def s_closed(K, delta):
    return 0.5 * np.pi * K * delta ** 2


def s_tail(r, K, delta, H, k, lo=2.0, hi=6.0):
    """(G9) S_tail: the least-squares slope, on the same nodes as the fit, of the enclosed form
    S (ln R + K / (4 H R^2) - K (K + 4 k) / (16 H^2 R^4))"""
    R = np.asarray(r, float)[1:]
    m = (R >= lo) & (R <= hi)
    S = s_closed(K, delta)
    Ep = S * (np.log(R) + K / (4.0 * H * R ** 2) - K * (K + 4.0 * k) / (16.0 * H ** 2 * R ** 4))
    return float(np.polyfit(np.log(R[m]), Ep[m], 1)[0])


def core_energy(E_line_K, K, delta, R_w, rc):
    """(G10) B = E_line,K - S ln(R_w / r_c)"""
    if rc is None or not rc > 0:
        return None
    return float(E_line_K - s_closed(K, delta) * np.log(R_w / rc))


def w4(cfg):
    d, e = float(cfg["delta"]), float(cfg["eps"] or 0.0)
    return d ** 4 / (d ** 4 + e ** 4)


def stiffness_k(cfg, K):
    """k = K + 2 K_lambda w4(delta, eps): the whole radial stiffness on the half-gap"""
    return float(K + 2.0 * float(cfg["K"]) * w4(cfg))


def sigma_of(E_pin, E_4, K, delta, R_w=None, k=None, u_slope_w=None, norm=None):
    """(G5): sigma and sigma_W; norm: the denominator (E_pin + E_4 of the state, or of the line at an endpoint)"""
    den = (E_pin + E_4) if norm is None else norm
    sig = (E_pin - E_4 - 0.25 * np.pi * K * delta ** 2) / den
    sw = None
    if R_w is not None and k is not None and u_slope_w is not None:
        sw = sig + np.pi * R_w ** 2 * k * u_slope_w ** 2 / den
    return dict(sigma=float(sig), sigma_W=(None if sw is None else float(sw)), den=float(den))


def coefficients(a, b, Qline, ladder=(0.1, 0.3, 1.0)):
    """(G7): c_* = sqrt(3 a b), K_* = c_* / Q[X_line], K_j = (c_j / c_*) K_* (three-dimensional values)"""
    cs = float(np.sqrt(3.0 * a * b))
    Ks = cs / float(Qline)
    return dict(c_star=cs, K_star=Ks, K=[float(f * Ks) for f in ladder], ladder=list(ladder), a=a, b=b, Q=Qline)
