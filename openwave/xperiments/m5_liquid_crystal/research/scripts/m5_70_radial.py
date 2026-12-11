"""M5.70, the instrument IE: the energy per unit length of the symmetric continuous-core line of action (1') in the
sector of equation (5), with the regular forms of the eigenvalue-gradient term (m5_70_task_details.md, TASK PLANNING
sections 0, 2, 4, 6 and 10; m5_70_amendment_1.md sections II, IV and VI); the rows E, E0, EC; controls C-17 and C-19;
the timing unit.

EQUATIONS FIRST
---------------
Action (1'), kappa = H = 1, g = 3, d = (0, delta, 1, g), no 1/2, R in {A2, B}:
    E^(R) = int d^2x [ kappa sum_{i<j} ||[d_i M, d_j M]||_F^2 + K_lambda F_R + H sum_a (lambda_(a)(M) - d_(a))^2 ].
The weight (17): w(Delta) = Delta^4 / (Delta^4 + eps^4), Delta a gap of the ordered spectrum.
Reading A2 (18): F_A2 = sum_{P in {(1,2),(3,4)}} [ (1/2)|grad(lambda_P1 + lambda_P2)|^2 + (1/2) w(Delta_P)|grad Delta_P|^2 ],
    (1/2) w(Delta)|grad Delta|^2 = Delta^2 |grad(Delta^2)|^2 / (8 (Delta^4 + eps^4)).
Reading B: F_B = sum_a |grad lambda_(a)|^2 + sum_i sum_{a != b} (1 - w(Delta_ab)) (V^T d_i M V)_ab^2.
The unweighted term (the column E0, eps = 0): F_0 = sum_a |grad lambda_(a)|^2.
The sector (5): M = U(phi/2) Mt(rho) U(phi/2)^T, d_phi M = U (1/2)[J, Mt] U^T; Mt per radius carried by
(s, u, v, e0, e3, m03): the pair block s I + u sz + v sx (half-gap b = sqrt(u^2 + v^2)), the time slot g + e0, the
director slot 1 + e3, the (time, director) entry m03. With beta = u u' + v v', chi = u v' - v u' (the parallel and
perpendicular parts of the pair block's derivative), the (time, director) block written c I + dl sz + m sx with
gamma = dl dl' + m m', psi = dl m' - m dl', and r its half-gap:
    quartic   8 kappa beta^2 / rho^2,
    F_0       2 s'^2 + 2 beta^2 / b^2 + 2 c'^2 + 2 gamma^2 / r^2,
    F_A2      2 s'^2 + 32 b^2 beta^2 / (16 b^4 + eps^4) + 2 c'^2 + 32 r^2 gamma^2 / (16 r^4 + eps^4)
              (when the ordered pairs are the two blocks; otherwise (18) on the ordered eigenvalues),
    F_B       2 s'^2 + 2 (u'^2 + v'^2) - 32 b^2 chi^2 / (16 b^4 + eps^4) + 2 c'^2 + 2 (dl'^2 + m'^2)
              - 32 r^2 psi^2 / (16 r^4 + eps^4) + 2 b^2 eps^4 / ((16 b^4 + eps^4) rho^2),
so on the line (v = 0, the slots at the vacuum) the forms (4') of the plan. The tail (19) and the formula (23):
    T_B(R2) - T_B(R1) -> pi K delta^2 eps^4 / (delta^4 + eps^4) ln(R2 / R1).
IE (section 4): linear elements on [0] + geomspace(1e-7, R, n), n = 1500 and 3000, six Gauss points per segment; the
quartic and the regular term at the Gauss points on the linearly interpolated Mt; the pin on the ordered nodal
eigenvalues interpolated linearly (as M5.68). The solver of M5.68 amendment 2 section VI, its rules unchanged: the
twist entry v and the (time, director) entry held, u >= 0, L-BFGS-B memory 50, cap 20000 iterations, at most 40 damped
Newton steps, the end words CONVERGED, STATIONARY, NOT A MINIMUM, CAPPED, NOT CONVERGED.

EQUATION-TO-CODE MAP
--------------------
    (1') in the sector, with its gradient          energy70 (the compiled kernel _energy_kernel, _point)
    (17), (18), B, F_0 at one Gauss point            _point (reading 1, 2, 0)
    the pin on the ordered nodal eigenvalues         _node_eigs
    the solver of M5.68 amendment 2 section VI       solve70, polish70 (m5_68_radial.hess_1d_banded)
    the epsilon-resolution rule (amendment II)       eps_counts
    the annulus print beside (b) (amendment III)     annulus_print
    s_R of (22) on the closed form (C-19)            first_order_s

MODES
-----
    python3 m5_70_radial.py --list-rows
    python3 m5_70_radial.py --row ID --out ../checkpoints/m5_70/run/rows/ID
    python3 m5_70_radial.py --timing --out ../checkpoints/m5_70/run/timing
    python3 m5_70_radial.py --control C-17|C-19 --out ../checkpoints/m5_70/run/controls/ID [--try N]
    python3 m5_70_radial.py --warm
    python3 m5_70_radial.py --selftest
    (development checks of the launcher only: ids opening with TOY, and --timing --toy --slots N)
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import signal  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from numba import njit  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m5_68_terms as TM  # noqa: E402
import m5_68_lattice as LT  # noqa: E402
import m5_68_radial as RAD  # noqa: E402

KDIR = HERE.parent / "checkpoints" / "m5_70" / "run"
GX6, GW6 = RAD.GX6.copy(), RAD.GW6.copy()
SQRT10 = TM.SQRT10
DELTAS = (0.03, 0.01, 0.003)
KTAGS = {"K0.0126": 0.0126, "K0.051": 0.051, "Ksqrt10": SQRT10}
WALLS_E = (0.5, 1.0, 2.0, 4.0, 8.0, 15.0, 32.0, 100.0, 128.0, 471.0)
WALLS_C = (8.0, 100.0, 471.0)
GRIDS = (1500, 3000)
RMIN = 1e-7
CAP = 20000
PER_NODE = CAP * 1.5 + 40 * 30      # node-evaluations per node of one solve at its caps (amendment section VI)
READ_CODE = {"U": 0, "A2": 1, "B": 2}
CKPT_ITERS = 500                    # a descent checkpoint every 500 iterations (and at every stop)
CKPT_SECONDS = 120.0                # or every 120 s of wall, whichever comes first


# ============================================================================= the compiled kernel
@njit(cache=True)
def _sort4(v, idx):
    """indices of the four values in ascending order, written into idx (an insertion sort, no allocation)."""
    for i in range(4):
        idx[i] = i
    for i in range(1, 4):
        j = i
        while j > 0 and v[idx[j - 1]] > v[idx[j]]:
            t = idx[j - 1]
            idx[j - 1] = idx[j]
            idx[j] = t
            j -= 1


@njit(cache=True)
def _point(x, a, rho, kappa, K, eps4, t0, reading, cw, wrong, gx, ga, pu, pd, lam, dlm, Lg, Dg, gall, order):
    """one Gauss point: returns (quartic density, F_R) and fills gx, ga with the gradient of quartic + K F_R in the
    interpolated variables x and their radial derivatives a (both of order (s, u, v, e0, e3, m03)). cw = 16 (the
    weight on the gap 2b) or 1 (on the half-gap, C-19's failing input); wrong = 1 takes the derivative of the wrong
    eigenvector component in a weight (C-3's failing input on the sector)."""
    for i in range(6):
        gx[i] = 0.0
        ga[i] = 0.0
    s, u, v, e0, e3, m = x[0], x[1], x[2], x[3], x[4], x[5]
    S, U, V, E0, E3, Mp = a[0], a[1], a[2], a[3], a[4], a[5]
    ir2 = 1.0 / (rho * rho)
    beta = u * U + v * V
    e4 = 8.0 * kappa * beta * beta * ir2
    c4 = 16.0 * kappa * beta * ir2
    gx[1] += c4 * U
    gx[2] += c4 * V
    ga[1] += c4 * u
    ga[2] += c4 * v
    if K == 0.0:
        return e4, 0.0
    chi = u * V - v * U
    b2 = u * u + v * v
    dl = 0.5 * (t0 + e0 - 1.0 - e3)
    DL = 0.5 * (E0 - E3)
    C = 0.5 * (E0 + E3)
    cc = 0.5 * (t0 + e0 + 1.0 + e3)
    r2 = dl * dl + m * m
    gam = dl * DL + m * Mp
    psi = dl * Mp - m * DL
    # derivatives of (beta, chi) in (u, v, U, V) and of (gamma, psi) in (dl, m, DL, Mp)
    dbeta = (U, V, u, v)
    dchi = (V, -U, -v, u)
    dgam = (DL, Mp, dl, m)
    dpsi = (Mp, -DL, -m, dl)
    # accumulators (scratch passed in): d f / d(u, v, U, V) and d f / d(dl, m, DL, Mp), d f / dS, d f / dC
    for i in range(4):
        pu[i] = 0.0
        pd[i] = 0.0
    fS = 0.0
    fC = 0.0
    f = 0.0
    paired = True
    b = np.sqrt(b2)
    r = np.sqrt(r2)
    if reading == 1:
        paired = (s + b <= cc - r) or (cc + r <= s - b)
    if reading == 0 or (reading == 1 and paired):
        f += 2.0 * S * S + 2.0 * C * C
        fS += 4.0 * S
        fC += 4.0 * C
        for blk in range(2):
            q2 = b2 if blk == 0 else r2
            pq = beta if blk == 0 else gam
            dp = dbeta if blk == 0 else dgam
            dw = dchi if blk == 0 else dpsi
            dv = dw if wrong == 1 else dp
            if blk == 0:
                y0, y1 = u, v
            else:
                y0, y1 = dl, m
            if reading == 0:
                if q2 > 0.0:
                    f += 2.0 * pq * pq / q2
                    den = q2 * q2
                    if den > 0.0:
                        hq = -2.0 * pq * pq / den
                    else:
                        # q2 * q2 underflows for a positive q2 below about 1.5e-162: the same value in a form that
                        # cannot divide by zero (every evaluation with den > 0 is unchanged bit for bit)
                        r_ = pq / q2
                        hq = -2.0 * r_ * r_
                    hp = 4.0 * pq / q2
                else:
                    hq = 0.0
                    hp = 0.0
            else:
                D = cw * q2 * q2 + eps4
                f += 2.0 * cw * q2 * pq * pq / D
                hq = 2.0 * cw * pq * pq * (eps4 - cw * q2 * q2) / (D * D)
                hp = 4.0 * cw * q2 * pq / D
            acc = pu if blk == 0 else pd
            acc[0] += hq * 2.0 * y0 + hp * dv[0]
            acc[1] += hq * 2.0 * y1 + hp * dv[1]
            acc[2] += hp * dv[2]
            acc[3] += hp * dv[3]
    elif reading == 2:
        f += 2.0 * S * S + 2.0 * C * C + 2.0 * (U * U + V * V) + 2.0 * (DL * DL + Mp * Mp)
        fS += 4.0 * S
        fC += 4.0 * C
        pu[2] += 4.0 * U
        pu[3] += 4.0 * V
        pd[2] += 4.0 * DL
        pd[3] += 4.0 * Mp
        for blk in range(2):
            q2 = b2 if blk == 0 else r2
            pq = chi if blk == 0 else psi
            dp = dchi if blk == 0 else dpsi
            dw = dbeta if blk == 0 else dgam
            dv = dw if wrong == 1 else dp
            if blk == 0:
                y0, y1 = u, v
            else:
                y0, y1 = dl, m
            D = cw * q2 * q2 + eps4
            f -= 2.0 * cw * q2 * pq * pq / D
            hq = -2.0 * cw * pq * pq * (eps4 - cw * q2 * q2) / (D * D)
            hp = -4.0 * cw * q2 * pq / D
            acc = pu if blk == 0 else pd
            acc[0] += hq * 2.0 * y0 + hp * dv[0]
            acc[1] += hq * 2.0 * y1 + hp * dv[1]
            acc[2] += hp * dv[2]
            acc[3] += hp * dv[3]
        # the angular part: (1/2)[J, Mt] on the pair block, chi_phi = b^2
        D = cw * b2 * b2 + eps4
        f += 2.0 * eps4 * b2 / D * ir2
        ha = 2.0 * eps4 * (eps4 - cw * b2 * b2) / (D * D) * ir2
        pu[0] += ha * 2.0 * u
        pu[1] += ha * 2.0 * v
    else:
        # A2 when the ordered pairs are not the two blocks: (18) on the ordered eigenvalues, generic
        for i in range(4):
            for j in range(12):
                Lg[i, j] = 0.0
                Dg[i, j] = 0.0
        for j in range(12):
            gall[j] = 0.0
        bb = b if b > 0.0 else 1.0
        rr = r if r > 0.0 else 1.0
        p = beta / bb if b > 0.0 else 0.0
        q = gam / rr if r > 0.0 else 0.0
        lam[0], lam[1], lam[2], lam[3] = s - b, s + b, cc - r, cc + r
        dlm[0], dlm[1], dlm[2], dlm[3] = S - p, S + p, C - q, C + q
        if b > 0.0:
            db_u, db_v = u / bb, v / bb
            den = bb ** 3
            if den > 0.0:
                dp_u = U / bb - beta * u / den
                dp_v = V / bb - beta * v / den
            else:
                dp_u = U / bb - (beta / bb) * (u / bb) / bb
                dp_v = V / bb - (beta / bb) * (v / bb) / bb
            dp_U, dp_V = u / bb, v / bb
        else:
            db_u = db_v = dp_u = dp_v = dp_U = dp_V = 0.0
        if r > 0.0:
            dr_dl, dr_m = dl / rr, m / rr
            den = rr ** 3
            if den > 0.0:
                dq_dl = DL / rr - gam * dl / den
                dq_m = Mp / rr - gam * m / den
            else:
                dq_dl = DL / rr - (gam / rr) * (dl / rr) / rr
                dq_m = Mp / rr - (gam / rr) * (m / rr) / rr
            dq_DL, dq_Mp = dl / rr, m / rr
        else:
            dr_dl = dr_m = dq_dl = dq_m = dq_DL = dq_Mp = 0.0
        for sg, k in ((-1.0, 0), (1.0, 1)):
            Lg[k, 0] = 1.0
            Lg[k, 1] = sg * db_u
            Lg[k, 2] = sg * db_v
            Dg[k, 6] = 1.0
            Dg[k, 1] = sg * dp_u
            Dg[k, 2] = sg * dp_v
            Dg[k, 7] = sg * dp_U
            Dg[k, 8] = sg * dp_V
        for sg, k in ((-1.0, 2), (1.0, 3)):
            Lg[k, 3] = 0.5 + sg * 0.5 * dr_dl
            Lg[k, 4] = 0.5 - sg * 0.5 * dr_dl
            Lg[k, 5] = sg * dr_m
            Dg[k, 3] = sg * 0.5 * dq_dl
            Dg[k, 4] = -sg * 0.5 * dq_dl
            Dg[k, 5] = sg * dq_m
            Dg[k, 9] = 0.5 + sg * 0.5 * dq_DL
            Dg[k, 10] = 0.5 - sg * 0.5 * dq_DL
            Dg[k, 11] = sg * dq_Mp
        _sort4(lam, order)
        sc = 1.0 if cw == 16 else 1.0 / 16.0
        for pp in range(2):
            ia, ib = order[2 * pp], order[2 * pp + 1]
            Dl = lam[ib] - lam[ia]
            d4 = sc * Dl ** 4
            w = d4 / (d4 + eps4)
            wp = 4.0 * sc * Dl ** 3 * eps4 / ((d4 + eps4) ** 2)
            sm = dlm[ia] + dlm[ib]
            df = dlm[ib] - dlm[ia]
            f += 0.5 * sm * sm + 0.5 * w * df * df
            ga_ = sm - w * df
            gb_ = sm + w * df
            gD = 0.5 * wp * df * df
            for j in range(12):
                gall[j] += ga_ * Dg[ia, j] + gb_ * Dg[ib, j] + gD * (Lg[ib, j] - Lg[ia, j])
        for j in range(6):
            gx[j] += K * gall[j]
            ga[j] += K * gall[6 + j]
        return e4, f
    # map the accumulators to (x, a)
    gx[1] += K * pu[0]
    gx[2] += K * pu[1]
    ga[1] += K * pu[2]
    ga[2] += K * pu[3]
    ga[0] += K * fS
    gx[3] += K * 0.5 * pd[0]
    gx[4] += -K * 0.5 * pd[0]
    gx[5] += K * pd[1]
    ga[3] += K * (0.5 * pd[2] + 0.5 * fC)
    ga[4] += K * (-0.5 * pd[2] + 0.5 * fC)
    ga[5] += K * pd[3]
    return e4, f


@njit(cache=True)
def _node_eigs(X, t0, unsorted, lam, dl, tl, td, order):
    """the eigenvalues of Mt per node (the pair s -+ b, the (time, director) block c -+ r) and their gradients in
    (s, u, v, e0, e3, m03), sorted per node; unsorted = 1 keeps the fixed order (pair low, director, pair high, time)
    whatever the values (C-17's failing input)."""
    N = X.shape[0]
    for n in range(N):
        s, u, v, e0, e3, m = X[n, 0], X[n, 1], X[n, 2], X[n, 3], X[n, 4], X[n, 5]
        b = np.sqrt(u * u + v * v)
        m00 = t0 + e0
        m33 = 1.0 + e3
        c = 0.5 * (m00 + m33)
        d = 0.5 * (m00 - m33)
        r = np.sqrt(d * d + m * m)
        tl[0], tl[1], tl[2], tl[3] = s - b, s + b, c - r, c + r
        for i in range(4):
            for j in range(6):
                td[i, j] = 0.0
        gu = u / b if b > 0 else 0.0
        gv = v / b if b > 0 else 0.0
        td[0, 0], td[0, 1], td[0, 2] = 1.0, -gu, -gv
        td[1, 0], td[1, 1], td[1, 2] = 1.0, gu, gv
        dr0 = d / (2 * r) if r > 0 else 0.0
        drm = m / r if r > 0 else 0.0
        td[2, 3], td[2, 4], td[2, 5] = 0.5 - dr0, 0.5 + dr0, -drm
        td[3, 3], td[3, 4], td[3, 5] = 0.5 + dr0, 0.5 - dr0, drm
        if unsorted == 1:
            order[0], order[1], order[2], order[3] = 0, 2, 1, 3
        else:
            _sort4(tl, order)
        for i in range(4):
            lam[n, i] = tl[order[i]]
            for j in range(6):
                dl[n, i, j] = td[order[i], j]


@njit(cache=True)
def _energy_kernel(X, r, prm, ival, G, ekseg, need_grad):
    """(1') per unit length on the radial grid; returns (E4, EK, EP), fills G (N, 6) when need_grad, and ekseg (the
    regular term's energy per segment)."""
    kappa, H, K, eps, t0 = prm[0], prm[1], prm[2], prm[3], prm[4]
    dt = prm[5:9]
    reading, cw, wrong, unsorted = ival[0], ival[1], ival[2], ival[3]
    eps4 = eps ** 4
    N = X.shape[0]
    lam = np.zeros((N, 4))
    dlm = np.zeros((N, 4, 6))
    order = np.zeros(4, np.int64)
    _node_eigs(X, t0, unsorted, lam, dlm, np.zeros(4), np.zeros((4, 6)), order)
    pu = np.zeros(4)
    pd = np.zeros(4)
    lam4 = np.zeros(4)
    dl4 = np.zeros(4)
    Lg = np.zeros((4, 12))
    Dg = np.zeros((4, 12))
    gall = np.zeros(12)
    glam = np.zeros((N, 4))
    if need_grad:
        for n in range(N):
            for j in range(6):
                G[n, j] = 0.0
    E4 = 0.0
    EK = 0.0
    EP = 0.0
    x = np.zeros(6)
    a = np.zeros(6)
    gx = np.zeros(6)
    ga = np.zeros(6)
    two_pi = 2.0 * np.pi
    for k in range(N - 1):
        L = r[k + 1] - r[k]
        ek = 0.0
        for j in range(6):
            a[j] = (X[k + 1, j] - X[k, j]) / L
        for q in range(6):
            t = GX6[q]
            rho = r[k] + t * L
            wq = two_pi * GW6[q] * L * rho
            for j in range(6):
                x[j] = (1.0 - t) * X[k, j] + t * X[k + 1, j]
            e4, f = _point(x, a, rho, kappa, K, eps4, t0, reading, cw, wrong, gx, ga, pu, pd, lam4, dl4, Lg, Dg,
                           gall, order)
            E4 += wq * e4
            ek += wq * K * f
            pin = 0.0
            for i in range(4):
                dd = (1.0 - t) * lam[k, i] + t * lam[k + 1, i] - dt[i]
                pin += dd * dd
                if need_grad:
                    gl = 2.0 * H * wq * dd
                    glam[k, i] += (1.0 - t) * gl
                    glam[k + 1, i] += t * gl
            EP += H * wq * pin
            if need_grad:
                for j in range(6):
                    G[k, j] += wq * ((1.0 - t) * gx[j] - ga[j] / L)
                    G[k + 1, j] += wq * (t * gx[j] + ga[j] / L)
        EK += ek
        ekseg[k] = ek
    if need_grad:
        for n in range(N):
            for i in range(4):
                for j in range(6):
                    G[n, j] += glam[n, i] * dlm[n, i, j]
    out = np.zeros(3)
    out[0], out[1], out[2] = E4, EK, EP
    return out


def _prm(cfg):
    d = TM.d_target(cfg)
    prm = np.array([cfg["kappa"], cfg["H"], cfg["K"], cfg.get("eps", 0.0) or 0.0, cfg["t0"], d[0], d[1], d[2], d[3]])
    return prm


def energy70(X, g1, cfg, need_grad=True, parts=False, unsorted_pin=False, halfgap=False, wrong=False, seg=False):
    """(1') per unit length on the radial grid of g1; returns E (and the gradient in X (N, 6)); parts: dict E4, EK, EP;
    seg: also the regular term's energy per segment."""
    X = np.ascontiguousarray(X, float)
    prm = _prm(cfg)
    ival = np.array([READ_CODE[cfg["reading"]], 1 if halfgap else 16, 1 if wrong else 0, 1 if unsorted_pin else 0],
                    dtype=np.int64)
    G = np.zeros_like(X)
    ekseg = np.zeros(max(len(g1.r) - 1, 1))
    o = _energy_kernel(X, np.ascontiguousarray(g1.r, float), prm, ival, G, ekseg, need_grad)
    E = float(o[0] + o[1] + o[2])
    pr = dict(E4=float(o[0]), EK=float(o[1]), EP=float(o[2]))
    res = [E]
    if need_grad:
        res.append(G)
    if parts:
        res.append(pr)
    if seg:
        res.append(ekseg)
    return res[0] if len(res) == 1 else tuple(res)


# ============================================================================= configurations, ids
def cfg70(rows, delta, K=0.0, reading="U", eps_div=None):
    c = TM.cfg_i(delta, "0")
    c.update(action="i", t0=TM.G_TIME, K=float(K), reading=reading, eps=0.0, eps_div=None, rows=rows)
    if rows == "E":
        c.update(eps=float(delta) / float(eps_div), eps_div=float(eps_div))
    elif rows == "EC":
        c.update(K=0.0, reading="U")
    return c


def row_id(rows, delta, R, n, reading=None, eps_div=None, ktag=None):
    if rows == "E":
        return f"E-{reading}-e{int(eps_div)}-{ktag}-d{delta:g}-R{R:g}-n{n}"
    if rows == "E0":
        return f"E0-{ktag}-d{delta:g}-R{R:g}-n{n}"
    return f"EC-d{delta:g}-R{R:g}-n{n}"


def parse_id(uid):
    """the parameters of a solve id. An id opening with TOY (development checks of the launcher only) reads as an E
    row with its coupling written as a number; it is no row of the plan."""
    p = uid.split("-")
    d = dict(rows=p[0], reading=None, eps_div=None, ktag=None, K=0.0)
    if p[0] == "TOY":
        d["rows"] = "E"
        d["toy"] = True
    for x in p[1:]:
        if x in ("A2", "B"):
            d["reading"] = x
        elif x.startswith("e") and x[1:].isdigit():
            d["eps_div"] = float(x[1:])
        elif x.startswith("K"):
            d["ktag"] = x
            d["K"] = KTAGS[x] if x in KTAGS else float(x[1:])
        elif x.startswith("d"):
            d["delta"] = float(x[1:])
        elif x.startswith("R"):
            d["R"] = float(x[1:])
        elif x.startswith("n"):
            d["n"] = int(x[1:])
    d["key"] = uid.rsplit("-n", 1)[0]
    return d


def cfg_of_id(uid):
    p = parse_id(uid)
    return p, cfg70(p["rows"], p["delta"], p["K"], p["reading"] or "U", p["eps_div"])


def trim_step(p):
    """the step of amendment section VI that removes the solve (None: never trimmed)."""
    d, R, rows = p["delta"], p["R"], p["rows"]
    if rows == "E" and p["eps_div"] == 100:
        return 1
    if d == 0.003:
        if rows in ("E", "E0") and R in (0.5, 1.0, 2.0, 4.0, 15.0, 32.0, 128.0):
            return 2
        return 3
    if rows in ("E", "E0") and R in (0.5, 1.0, 15.0):
        return 4
    if rows == "E" and d == 0.01 and p["eps_div"] == 30 and R in (2.0, 4.0, 8.0, 32.0, 128.0):
        return 5
    return None


def all_ids():
    ids = []
    for d in DELTAS:
        for rd in ("A2", "B"):
            for ed in (10, 30):
                for kt in KTAGS:
                    for R in WALLS_E:
                        ids += [row_id("E", d, R, n, rd, ed, kt) for n in GRIDS]
            for kt in KTAGS:
                ids += [row_id("E", d, 8.0, n, rd, 100, kt) for n in GRIDS]
        for kt in KTAGS:
            for R in WALLS_E:
                ids += [row_id("E0", d, R, n, ktag=kt) for n in GRIDS]
        for R in WALLS_C:
            ids += [row_id("EC", d, R, n) for n in GRIDS]
    return ids


def list_rows():
    out = []
    for uid in all_ids():
        p = parse_id(uid)
        out.append(dict(id=uid, key=p["key"], rows=p["rows"], cap_evals=float(PER_NODE * (p["n"] + 1)), mem_gb=0.2,
                        trim_step=trim_step(p),
                        argv=["--row", uid, "--out", f"../checkpoints/m5_70/run/rows/{uid}"]))
    return out


# ============================================================================= the objective and the solver
class Obj70:
    """the objective in the descended variables (M5.68 amendment 2 section VI), divided by `scale`."""

    def __init__(self, g1, cfg, X_base, scale=1.0, unsorted_pin=False, wrong=False):
        self.g1, self.cfg, self.X_base = g1, cfg, X_base
        self.mask = RAD.descended_mask(g1)
        self.unsorted = unsorted_pin
        self.wrong = wrong
        self.scale = scale
        self.nodes = g1.N

    def X(self, x):
        X = self.X_base.copy()
        X[self.mask] = x
        return X

    def pack(self, X):
        return X[self.mask].copy()

    def energy(self, x):
        return energy70(self.X(x), self.g1, self.cfg, need_grad=False, unsorted_pin=self.unsorted)

    def __call__(self, x):
        E, G = energy70(self.X(x), self.g1, self.cfg, unsorted_pin=self.unsorted, wrong=self.wrong)
        return E / self.scale, G[self.mask] / self.scale


def polish70(ob, x, b0, ui, check=None, max_steps=RAD.NEWTON_MAX, dec_bar=RAD.NEWTON_DEC):
    """M5.68's newton_polish_1d (amendment 2 section VI), its rules unchanged, with `check` called before each step
    (the wall cap and the power warning): a stop raises LT.Cut and the polish restarts from the descent's end at a
    resume, so a resumed polish is the uninterrupted one."""
    from scipy.linalg import cholesky_banded, solve_banded
    f, g = ob(x)
    rec = dict(steps=[], evals=0)
    for it in range(max_steps + 1):
        if check is not None:
            why = check()
            if why:
                raise LT.Cut(why)
        ab, bw, ne = RAD.hess_1d_banded(ob, x, b0)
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


class Flags:
    stop = None


def _on_signal(signum, frame):  # noqa: ARG001
    Flags.stop = "terminated by a signal"


def save_ckpt(ctx, tag, x, st):
    """one atomic checkpoint file per tag: the iterate, its state (iteration count, phase) and the node-evaluation
    counters together, so that they can never disagree (counters.json is written after it, for the launcher's tally
    only)."""
    meta = dict(st=st, evals=ctx.evals, evals_plan=ctx.evals_plan)
    tmp = ctx.out / f"{tag}_ckpt.tmp.npz"
    np.savez(tmp, x=np.asarray(x, float), meta=np.array(json.dumps(LT.jsonable(meta))))
    os.replace(tmp, ctx.out / f"{tag}_ckpt.npz")
    ctx.save_counters()


def load_ckpt(ctx, tag):
    f = ctx.out / f"{tag}_ckpt.npz"
    if not f.exists():
        return None, None
    with np.load(f, allow_pickle=False) as z:
        x = np.array(z["x"], float)
        meta = json.loads(str(z["meta"]))
    ctx.evals, ctx.evals_plan = float(meta["evals"]), float(meta["evals_plan"])
    ctx.resumed = True
    return x, meta["st"]


def solve70(X0, g1, cfg, cap, ctx, tag, unsorted_pin=False, ckpt_iters=CKPT_ITERS, ckpt_s=CKPT_SECONDS, die_at=None):
    """the solver of M5.68 amendment 2 section VI (the body of m5_68_radial.solve_1d with the objective of (1')), its
    rules unchanged: L-BFGS-B in the descended variables, u >= 0, memory 50, cap `cap` iterations, ftol = gtol = 0;
    then the Newton polish and the end word. Checkpoints: the descent's iterate every `ckpt_iters` iterations or
    `ckpt_s` seconds and at every stop; a resume restarts the descent from its checkpoint (the L-BFGS memory is lost
    there) and the polish from the descent's end. die_at (selftests only) raises an error at that iteration."""
    from scipy.optimize import minimize
    E0 = abs(energy70(X0, g1, cfg, need_grad=False, unsorted_pin=unsorted_pin))
    ob = Obj70(g1, cfg, X0, scale=E0 if E0 > 0 else 1.0, unsorted_pin=unsorted_pin)
    idx = np.argwhere(ob.mask)
    ui = np.where(idx[:, 1] == 1)[0]
    bounds = [(0.0, None) if v == 1 else (None, None) for v in idx[:, 1]]
    x, st = load_ckpt(ctx, tag)
    if st is None:
        x = ob.pack(X0)
        st = dict(done=0, nfev=0, phase="descent", finished=False, starts=0)
    if st.get("finished"):
        return ob.X(x), st
    N = g1.N

    def check():
        if Flags.stop:
            return Flags.stop
        return ctx.check()
    if st["phase"] == "descent" and st["done"] < cap:
        st["starts"] = st.get("starts", 0) + 1
        base = dict(done=st["done"], nfev=st["nfev"], evals=ctx.evals, plan=ctx.evals_plan)
        box = dict(its=0, cut=None, x=None, t_save=time.time())
        nf = [0]

        def record(its, xx):
            st["done"] = base["done"] + its
            st["nfev"] = base["nfev"] + nf[0]
            ctx.evals = base["evals"] + nf[0] * N
            ctx.evals_plan = base["plan"] + 1.5 * its * N
            save_ckpt(ctx, tag, xx, st)

        def cb(intermediate_result):
            box["its"] += 1
            box["x"] = intermediate_result.x
            if die_at is not None and base["done"] + box["its"] >= die_at:
                raise RuntimeError("selftest: an error injected in the descent")
            if Flags.stop:
                box["cut"] = Flags.stop
                raise StopIteration
            if box["its"] % 25 == 0:
                why = ctx.check()
                if why:
                    box["cut"] = why
                    raise StopIteration
            if box["its"] % ckpt_iters == 0 or time.time() - box["t_save"] >= ckpt_s:
                record(box["its"], intermediate_result.x)
                box["t_save"] = time.time()

        def counted(z):
            nf[0] += 1
            return ob(z)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = minimize(counted, x, jac=True, method="L-BFGS-B", bounds=bounds, callback=cb,
                           options=dict(maxcor=50, maxiter=cap - st["done"], maxfun=20 * cap, ftol=0.0, gtol=0.0))
        x = np.asarray(res.x, float)
        its = max(1, int(res.nit))
        st["descent_message"] = str(res.message)
        record(its, x)
        if box["cut"]:
            raise LT.Cut(box["cut"])
    if st["phase"] == "descent":
        st["phase"] = "polish"
        st["E_descent_end"] = float(energy70(ob.X(x), g1, cfg, need_grad=False, unsorted_pin=unsorted_pin))
        save_ckpt(ctx, tag, x, st)
    x, pol = polish70(ob, x, cfg["delta"] / 2.0, ui, check=check)
    ctx.evals += pol["evals"] * N
    ctx.evals_plan += pol["evals"] * N
    st.update(polish=pol, end=pol["word"], verdict=pol["word"], finished=True,
              u_min=float(np.min(x[ui])) if ui.size else None)
    save_ckpt(ctx, tag + "_end", x, st)
    return ob.X(x), st


# ============================================================================= reads a row stores
def eps_counts(X, g1, eps):
    """amendment section II: free nodes (the half-gap free: the axis and the wall excluded) where 2b < eps, and nodes
    where 0.1 <= w(2b) <= 0.9."""
    b = np.sqrt(X[:, 1] ** 2 + X[:, 2] ** 2)
    free = g1.free[:, 1]
    under = int(np.sum(free & (2.0 * b < eps)))
    g4 = (2.0 * b) ** 4
    w = g4 / (g4 + eps ** 4)
    band = int(np.sum((w >= 0.1) & (w <= 0.9)))
    return dict(nodes_under_eps=under, nodes_in_band=band, eps_resolved=bool(under >= 40 and band >= 20))


def f19(K, delta, eps, R1, R2):
    """(19) and (23): pi K delta^2 eps^4 / (delta^4 + eps^4) ln(R2 / R1)."""
    return float(np.pi * K * delta ** 2 * eps ** 4 / (delta ** 4 + eps ** 4) * np.log(R2 / R1))


def annulus_print(g1, ekseg, cfg, R_from=100.0):
    """the print beside (b): the regular term's energy over the segments from the first node at or beyond R_from to the
    wall, against (23) at the same radii."""
    r = g1.r
    k0 = int(np.argmax(r >= R_from))
    if r[k0] < R_from:
        return None
    ek = float(np.sum(ekseg[k0:]))
    ref = f19(cfg["K"], cfg["delta"], cfg["eps"], r[k0], r[-1]) if cfg.get("eps") else None
    return dict(r_start=float(r[k0]), r_end=float(r[-1]), EK_annulus=ek, F23_same_radii=ref,
                rel=None if not ref else ek / ref - 1.0)


# ============================================================================= rows
def deadline_from(kdir=None):
    try:
        return float(((kdir or KDIR) / "cap_epoch.txt").read_text().strip())
    except Exception:  # noqa: BLE001
        return float("inf")


def run_row(uid, out, deadline=None, die_at=None, ckpt_iters=CKPT_ITERS):
    """one solve. It ALWAYS ends by writing out/end.json (atomic rename)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ef = out / "end.json"
    if ef.exists():
        old = LT.read_json(ef)
        if not old.get("resumable"):
            print(f"END already written: {old.get('end')}")
            return old
        os.replace(ef, out / f"end_cut_{int(time.time())}.json")
    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)
    dl = deadline_from(out.parent.parent) if deadline is None else deadline
    ctx = LT.RowCtx(uid, out, deadline=dl)
    rec = dict(id=uid)
    try:
        p, cfg = cfg_of_id(uid)
        rec.update(params={k: v for k, v in p.items()}, cfg=cfg, stage="a1", rmin=RMIN, cap=CAP,
                   seed="the closed form of (4)", started_epoch=time.time())
        if time.time() >= ctx.deadline and not any(out.glob("*_ckpt.npz")):
            return ctx.end(dict(rec, end="CUT", reason="not started before the wall cap"))
        ctx.start_guard()
        g1 = RAD.grid_1d(p["R"], p["n"], 1e-5 if p.get("toy") else RMIN, "a1")
        X0 = RAD.seed_1d(g1, cfg)
        try:
            X, st = solve70(X0, g1, cfg, CAP, ctx, "solve", die_at=die_at, ckpt_iters=ckpt_iters)
        except LT.Cut as e:
            resumable = "wall cap" not in e.why
            return ctx.end(dict(rec, end="CUT", reason=f"{e.why}; state saved", resumable=resumable))
        E, parts, ekseg = energy70(X, g1, cfg, need_grad=False, parts=True, seg=True)
        b = np.sqrt(X[:, 1] ** 2 + X[:, 2] ** 2)
        np.savez(out / "profile.tmp.npz", r=g1.r, X=X, b=b)
        os.replace(out / "profile.tmp.npz", out / "profile.npz")
        rec.update(end=st["end"], T=E, parts=parts, iterations=st["done"], descent_starts=st.get("starts"),
                   descent_message=st.get("descent_message"), E_descent_end=st.get("E_descent_end"),
                   polish=st.get("polish"), u_min=st.get("u_min"), solver="M5.68 amendment 2 section VI",
                   bound=RAD.bound(p["delta"]), T_over_bound=E / RAD.bound(p["delta"]),
                   nodes=g1.N, **RAD.profile_reads(X, g1.r, p["delta"]))
        if cfg["eps"]:
            rec["eps_rule"] = eps_counts(X, g1, cfg["eps"])
        if p["R"] >= 100.0:
            rec["annulus"] = annulus_print(g1, ekseg, cfg)
        rec["ended_epoch"] = time.time()
        return ctx.end(rec)
    except BaseException as e:  # noqa: BLE001
        return ctx.end(dict(rec, end="ABNORMAL", reason=f"{type(e).__name__}: {e}",
                            traceback=traceback.format_exc()[-3000:]))


def solve_free(cfg, R, n, out, cap=CAP, stage="a1", unsorted_pin=False):
    """a one-dimensional solve for a control (not a row): returns X, the grid and the record."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("*"):
        if f.is_file():
            f.unlink()
    g1 = RAD.grid_1d(R, n, RMIN, stage)
    ctx = LT.RowCtx("ctl", out, deadline=float("inf"))
    X, st = solve70(RAD.seed_1d(g1, cfg), g1, cfg, cap, ctx, "s", unsorted_pin=unsorted_pin)
    return X, g1, st


# ============================================================================= first order on the closed form
def closed_X(g1, delta):
    return RAD.seed_1d(g1, cfg70("EC", delta))


def first_order_s(reading, eps_div, K, delta, R, n, halfgap=False):
    """s_R of (22) evaluated with no solve on the closed form of zero coupling: 100 (T_R - T_0) / (T_0 - T_b)."""
    g1 = RAD.grid_1d(R, n, RMIN, "a1")
    X = closed_X(g1, delta)
    TR = energy70(X, g1, cfg70("E", delta, K, reading, eps_div), need_grad=False, halfgap=halfgap)
    T0 = energy70(X, g1, cfg70("E0", delta, K, "U"), need_grad=False)
    Tb = RAD.bound(delta)
    return float(100.0 * (TR - T0) / (T0 - Tb))


# the continuum first-order shifts of amendment section IV (wall 8, percent of the unweighted excess)
C19_TABLE = {("A2", 10): {0.03: -2.5570, 0.01: -2.5570, 0.003: -2.5570},
             ("A2", 30): {0.03: -0.2959, 0.01: -0.2959, 0.003: -0.2959},
             ("A2", 100): {0.03: -0.0270, 0.01: -0.0270, 0.003: -0.0270},
             ("B", 10): {0.03: 2.9568, 0.01: 2.9757, 0.003: 2.9965},
             ("B", 30): {0.03: 0.3074, 0.01: 0.3076, 0.003: 0.3079},
             ("B", 100): {0.03: 0.0272, 0.01: 0.0272, 0.003: 0.0272}}
C19_FAIL_PLAN = {("A2", 0.03): -9.490, ("A2", 0.01): -9.490, ("B", 0.03): 13.645, ("B", 0.01): 13.947}


def c19_read(R=8.0, grids=GRIDS, deltas=DELTAS, ks=tuple(KTAGS.values()), table=C19_TABLE, bar=1e-3):
    rows = []
    for d in deltas:
        for (rd, ed), tv in table.items():
            for K in ks:
                for n in grids:
                    s = first_order_s(rd, ed, K, d, R, n)
                    rows.append(dict(reading=rd, eps_div=ed, delta=d, K=K, n=n, s=s, table=tv[d], dev=s - tv[d],
                                     ok=bool(abs(s - tv[d]) <= bar)))
    return rows


def control_C19(out, try_n=1):
    """C-19 (amendment section IV): s_R of (22) on the closed form at the wall 8, both grids, the three couplings,
    delta 0.03, 0.01, 0.003, eps delta/10, /30, /100, against the continuum table within 1e-3 percentage points.
    Failing input: the weight on the half-gap in place of the gap (plan: -9.490 (A2), +13.645 and +13.947 (B) at
    delta/10)."""
    rows = c19_read()
    met = all(r["ok"] for r in rows)
    fails = []
    for d in (0.03, 0.01):
        for rd in ("A2", "B"):
            for K in KTAGS.values():
                for n in GRIDS:
                    s = first_order_s(rd, 10, K, d, 8.0, n, halfgap=True)
                    fails.append(dict(reading=rd, delta=d, K=K, n=n, s=s, plan=C19_FAIL_PLAN[(rd, d)],
                                      fails=bool(abs(s - C19_TABLE[(rd, 10)][d]) > 1e-3),
                                      as_plan=bool(abs(s - C19_FAIL_PLAN[(rd, d)]) <= 2e-3)))
    d = {"id": "C-19", "met": bool(met), "try": try_n, "bar_pp": 1e-3,
         "largest_deviation_pp": max(abs(r["dev"]) for r in rows), "reads": rows,
         "plan_time": dict(largest_deviation_pp=5.2e-5, at="B, delta/10, coupling 0.0126, delta 0.03, 1500 radii"),
         "fail_input": "the weight taken on the half-gap in place of the gap", "fail_reads": fails,
         "fail_input_fails": bool(all(f["fails"] for f in fails)),
         "fail_input_as_plan_says": bool(all(f["as_plan"] for f in fails)),
         "reading_of_as_plan": "each failing value within 2e-3 of the plan's three-decimal value"}
    return RAD._w(out, d)


def control_C17(out, try_n=1, n=1500, R=8.0, delta=0.03, K=SQRT10, eps_div=10):
    """C-17: the decoupling in the sector, each reading: IE with the a3 mask returns the a1 value within 1e-8 relative
    at delta 0.03, R = 8 (sqrt(10), eps = delta/10, 1500 radii: the reading of C13 of M5.68). Failing input: the pin
    on unsorted eigenvalues. A guard not shown able to fail on the stage mask."""
    res, fails, ends = {}, {}, {}
    met = True
    for rd in ("A2", "B"):
        cfg = cfg70("E", delta, K, rd, eps_div)
        vals = {}
        for unsorted in (False, True):
            for stg in ("a1", "a3"):
                tag = f"{rd}_{stg}_{'unsorted' if unsorted else 'sorted'}"
                X, g1, st = solve_free(cfg, R, n, Path(out) / tag, stage=stg, unsorted_pin=unsorted)
                vals[(stg, unsorted)] = energy70(X, g1, cfg, need_grad=False, unsorted_pin=unsorted)
                ends[tag] = st.get("end")
        rel = abs(vals[("a3", False)] / vals[("a1", False)] - 1)
        relb = abs(vals[("a3", True)] / vals[("a1", True)] - 1)
        ok = bool(rel <= 1e-8 and ends[f"{rd}_a1_sorted"] == "CONVERGED" and ends[f"{rd}_a3_sorted"] == "CONVERGED")
        met = met and ok
        res[rd] = dict(T_a1=vals[("a1", False)], T_a3=vals[("a3", False)], rel=rel, met=ok)
        fails[rd] = dict(rel=relb, fails=bool(relb > 1e-8))
    d = {"id": "C-17", "met": bool(met), "try": try_n, "bar": 1e-8, "reads": res, "end_words": ends,
         "input": dict(delta=delta, R=R, K=K, eps_div=eps_div, n=n),
         "note": "a guard not shown able to fail on the stage mask (plan section 11, blindspot pass)",
         "plan_time": dict(M5_68_C13=7.1e-14), "fail_input": "the pin on unsorted eigenvalues", "fail_reads": fails,
         "fail_input_fails": bool(all(f["fails"] for f in fails.values())),
         "fail_input_as_plan_says": bool(all(f["fails"] for f in fails.values())),
         "reading_of_as_plan": "derived: the failing input reads beyond the bar"}
    return RAD._w(out, d)


# ============================================================================= the timing unit
TIMING_KEY = dict(delta=0.01, K=SQRT10, eps_div=30, R=8.0, n=3000, its=200)
TOY_TIMING_KEY = dict(delta=0.05, K=0.3, eps_div=10, R=3.0, n=300, its=20)   # development checks only


def _peak_gb():
    import resource
    m = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(m) / (1024 ** 3 if sys.platform == "darwin" else 1024 ** 2)


def _timing_obj(reading, toy=False):
    k = TOY_TIMING_KEY if toy else TIMING_KEY
    cfg = cfg70("E", k["delta"], k["K"], reading, k["eps_div"])
    g1 = RAD.grid_1d(k["R"], k["n"], RMIN, "a1")
    X0 = RAD.seed_1d(g1, cfg)
    E0 = abs(energy70(X0, g1, cfg, need_grad=False))
    ob = Obj70(g1, cfg, X0, scale=E0)
    idx = np.argwhere(ob.mask)
    bounds = [(0.0, None) if v == 1 else (None, None) for v in idx[:, 1]]
    return ob, bounds, g1


def _timing_iterations(ob, bounds, its=200):
    from scipy.optimize import minimize
    nf = [0]

    def counted(z):
        nf[0] += 1
        return ob(z)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = minimize(counted, ob.pack(ob.X_base), jac=True, method="L-BFGS-B", bounds=bounds,
                       options=dict(maxcor=50, maxiter=its, maxfun=20 * its, ftol=0.0, gtol=0.0))
    n_it = int(res.nit)
    del res
    return n_it, nf[0]


def timing_item(reading, out, toy=False):
    """200 iterations of the E row (reading, eps delta/30, sqrt(10), delta 0.01, R 8, 3000 radii): wall per
    node-evaluation and peak memory only; nothing of the state is printed, stored or read."""
    ob, bounds, g1 = _timing_obj(reading, toy)
    ob(ob.pack(ob.X_base))       # compile outside the clock
    t0 = time.time()
    its, nfev = _timing_iterations(ob, bounds, (TOY_TIMING_KEY if toy else TIMING_KEY)["its"])
    wall = time.time() - t0
    evals = 1.5 * its * g1.N
    d = dict(item=("TOY (development check)" if toy else
                   f"E row {reading}, eps delta/30, sqrt(10), delta 0.01, R 8, 3000 radii"), iterations=its,
             function_evaluations=nfev, nodes=g1.N, node_evaluations=evals, wall_s=wall,
             wall_per_node_evaluation=wall / evals, peak_rss_gb=_peak_gb())
    LT.write_json(Path(out) / f"item_{reading}.json", d)
    return d


def timing_pad(out, idx, toy=False):
    ob, bounds, g1 = _timing_obj("B" if idx % 2 else "A2", toy)
    ob(ob.pack(ob.X_base))
    (Path(out) / f"pad_{idx}.ready").write_text("1")
    stop = Path(out) / "STOP"
    while not stop.exists():
        _timing_iterations(ob, bounds, (TOY_TIMING_KEY if toy else TIMING_KEY)["its"])
    LT.write_json(Path(out) / f"pad_{idx}.json", dict(peak_rss_gb=_peak_gb()))


def timing(out, slots=12, toy=False):
    """the E parts of the timing unit of section 10 under a held load of `slots` processes: the two measured items run
    while slots - 2 pads run the same kind of iteration for the whole measurement."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("*"):
        if f.is_file():
            f.unlink()
    py = sys.executable
    me = str(Path(__file__).resolve())
    env = dict(os.environ)
    tf = ["--toy"] if toy else []
    pads = [subprocess.Popen([py, "-I", me, "--timing-pad", str(i), "--out", str(out)] + tf, env=env,
                             stdout=subprocess.DEVNULL, stderr=open(out / f"pad_{i}.err", "w"))
            for i in range(slots - 2)]
    t_wait = time.time()
    while sum((out / f"pad_{i}.ready").exists() for i in range(slots - 2)) < slots - 2:
        if time.time() - t_wait > 900:
            break
        time.sleep(1.0)
    ready = sum((out / f"pad_{i}.ready").exists() for i in range(slots - 2))
    t_start = time.time()
    items = [subprocess.Popen([py, "-I", me, "--timing-item", rd, "--out", str(out)] + tf, env=env,
                              stdout=subprocess.DEVNULL, stderr=open(out / f"item_{rd}.err", "w"))
             for rd in ("B", "A2")]
    for p in items:
        p.wait()
    t_end = time.time()
    (out / "STOP").write_text("1")
    for p in pads:
        try:
            p.wait(timeout=600)
        except subprocess.TimeoutExpired:
            p.kill()
    pads_alive = all((out / f"pad_{i}.json").exists() for i in range(slots - 2))
    res = {rd: LT.read_json(out / f"item_{rd}.json") for rd in ("B", "A2") if (out / f"item_{rd}.json").exists()}
    pad_mem = [LT.read_json(out / f"pad_{i}.json")["peak_rss_gb"] for i in range(slots - 2)
               if (out / f"pad_{i}.json").exists()]
    d = dict(unit=("TOY (development check)" if toy else
                   "the E parts of the timing unit (plan section 10, amendment section VI)"), slots=slots,
             pads=slots - 2, pads_ready_before_items=bool(ready == slots - 2), pads_ran_through=pads_alive,
             measured_window_s=t_end - t_start, items=res,
             wall_per_node_evaluation=max((v["wall_per_node_evaluation"] for v in res.values()), default=None),
             peak_rss_gb=max([v["peak_rss_gb"] for v in res.values()] + pad_mem, default=None),
             note="wall and memory only; no energy, gradient or profile was read; every state discarded")
    LT.write_json(out / "timing.json", d)
    return d


# ============================================================================= selftest
def selftest():
    import m5_70_regular as REG
    rng = np.random.default_rng(70101)
    ok = True
    rep = {}

    def chk(name, cond, val):
        nonlocal ok
        rep[name] = dict(ok=bool(cond), value=val)
        ok = ok and bool(cond)
        print(f"{'PASS' if cond else 'FAIL'} {name}: {val}")
    # toy grid: wall 3, 60 radii from 1e-3 (not a row's grid)
    g1 = RAD.grid_1d(3.0, 60, 1e-3, "a3")
    X = RAD.seed_1d(g1, cfg70("EC", 0.05)) + 0.004 * rng.normal(size=(g1.N, 6)) * g1.free
    X[:, 2] += 0.003 * rng.normal(size=g1.N) * g1.free[:, 2]
    # (1) quartic and pin against m5_68_radial.energy_1d at K = 0
    c0 = cfg70("EC", 0.05)
    E, parts = energy70(X, g1, c0, need_grad=False, parts=True)
    Eo, po = RAD.energy_1d(X, g1, dict(c0, K=0.0), need_grad=False, parts=True)
    chk("quartic and pin = m5_68 energy_1d", abs(parts["E4"] / po["E4"] - 1) < 1e-12 and abs(parts["EP"] / po["EP"] - 1) < 1e-12,
        (parts["E4"] / po["E4"] - 1, parts["EP"] / po["EP"] - 1))
    _, G, _ = energy70(X, g1, c0, parts=True)
    _, Go = RAD.energy_1d(X, g1, dict(c0, K=0.0))
    chk("its gradient = m5_68 energy_1d", np.max(np.abs(G - Go)) < 1e-12 * np.max(np.abs(Go)), float(np.max(np.abs(G - Go))))
    # (2) the regular term at the Gauss points against the 4 x 4 path (m5_70_regular), each reading, generic sector
    for rd in ("U", "A2", "B"):
        cf = cfg70("E", 0.05, 0.3, "A2", 10)
        cf["reading"] = rd
        cf["eps"] = 0.004
        E1, p1 = energy70(X, g1, cf, need_grad=False, parts=True)
        ek = REG.sector_regular_4x4(X, g1.r, cf)
        chk(f"regular term {rd}: kernel = 4x4 path", abs(p1["EK"] / ek - 1) < 1e-11, p1["EK"] / ek - 1)
    # interleaved spectra (the generic A2 branch): the pair block straddling the director slot
    Xi = X.copy()
    Xi[:, 0] += 1.0
    Xi[:, 1] = 0.1 + 0.05 * rng.normal(size=g1.N)
    Xi[0, 1:3] = 0.0
    cf = cfg70("E", 0.05, 0.3, "A2", 10)
    E1, p1 = energy70(Xi, g1, cf, need_grad=False, parts=True)
    ek = REG.sector_regular_4x4(Xi, g1.r, cf)
    chk("A2 generic branch (interleaved) = 4x4 path", abs(p1["EK"] / ek - 1) < 1e-11, p1["EK"] / ek - 1)
    # (3) gradients against central differences, each reading, stage a3 (all six entries)
    for rd, Xt in (("U", X), ("A2", X), ("B", X), ("A2", Xi)):
        cf = cfg70("E", 0.05, 0.3, "A2", 10)
        cf["reading"] = rd
        V = rng.normal(size=Xt.shape) * g1.free
        _, Gt = energy70(Xt, g1, cf)
        h = 1e-6

        def ef(z):
            return energy70(Xt + z * V, g1, cf, need_grad=False)
        f1 = (ef(h) - ef(-h)) / (2 * h)
        fd = (4 * f1 - (ef(2 * h) - ef(-2 * h)) / (4 * h)) / 3.0
        er = abs(fd - float(np.sum(Gt * V))) / abs(fd)
        chk(f"gradient {rd}{' interleaved' if Xt is Xi else ''} vs central differences", er < 1e-7, er)
        if rd in ("A2", "B") and Xt is X:
            _, Gw = energy70(Xt, g1, cf, wrong=True)
            erw = abs(fd - float(np.sum(Gw * V))) / abs(fd)
            chk(f"gradient {rd}, wrong eigenvector component: must not reach 1e-7", erw > 1e-7, erw)
    # (4) the line forms (4') on a b-only profile
    gl = RAD.grid_1d(3.0, 400, 1e-4, "a1")
    d = 0.05
    Xl = RAD.seed_1d(gl, cfg70("EC", d))
    for rd, ed in (("A2", 10), ("B", 10)):
        cf = cfg70("E", d, 0.3, rd, ed)
        E1, p1 = energy70(Xl, gl, cf, need_grad=False, parts=True)
        r, b = gl.r, Xl[:, 1]
        L = np.diff(r)
        bp = np.diff(b) / L
        ref = 0.0
        for t, wt in zip(GX6, GW6):
            rho = r[:-1] + t * L
            bt = b[:-1] + t * np.diff(b)
            w = (2 * bt) ** 4 / ((2 * bt) ** 4 + cf["eps"] ** 4)
            dens = 2 * w * bp ** 2 if rd == "A2" else 2 * (bp ** 2 + (1 - w) * bt ** 2 / rho ** 2)
            ref += np.sum(2 * np.pi * wt * L * rho * 0.3 * dens)
        chk(f"(4') {rd} on a b-only profile", abs(p1["EK"] / ref - 1) < 1e-12, p1["EK"] / ref - 1)
    # (5) the tail (19) on a toy B line held at b0 beyond 1 (a profile, not a solve)
    gt = RAD.grid_1d(50.0, 600, 1e-4, "a1")
    Xt = RAD.seed_1d(gt, cfg70("EC", d))
    Xt[gt.r >= 1.0, 1] = d / 2
    cf = cfg70("E", d, 0.3, "B", 10)
    _, _, ekseg = energy70(Xt, gt, cf, need_grad=False, parts=True, seg=True)
    an = annulus_print(gt, ekseg, cf, R_from=5.0)
    chk("annulus print = (19) where b = b0", abs(an["rel"]) < 1e-6, an["rel"])
    cfa = cfg70("E", d, 0.3, "A2", 10)
    _, _, eka = energy70(Xt, gt, cfa, need_grad=False, parts=True, seg=True)
    ana = annulus_print(gt, eka, cfa, R_from=5.0)
    chk("annulus print under A2 (no tail): must not reach (19)", abs(ana["rel"]) > 0.5, ana["rel"])
    # (6) the epsilon rule on toy profiles
    ec = eps_counts(Xl, gl, 0.005)
    chk("eps rule counts on the closed form (toy grid)", ec["nodes_under_eps"] > 0 and ec["nodes_in_band"] > 0, ec)
    ec2 = eps_counts(Xl, gl, 1e-9)
    chk("eps rule at eps 1e-9 (toy grid): must not reach the word", not ec2["eps_resolved"], ec2)
    # (7) first order: s_R of (22) on a toy wall against a fine quadrature of the closed form (continuum stand-in)
    s1 = first_order_s("A2", 10, 0.3, 0.05, 3.0, 400)
    s2 = first_order_s("A2", 10, 0.3, 0.05, 3.0, 1600)
    chk("first-order s converges on toy grids (wall 3)", abs(s1 - s2) < 5e-3, (s1, s2))
    sh = first_order_s("A2", 10, 0.3, 0.05, 3.0, 400, halfgap=True)
    chk("half-gap weight moves s (must not reach the toy value)", abs(sh - s1) > 1.0, (sh, s1))
    # (8) the solver on a toy input, with a checkpoint and a resume, and an injected error that still ends
    import tempfile
    tmp = Path(tempfile.mkdtemp(prefix="m570st_"))
    cf = cfg70("E", 0.05, 0.3, "A2", 10)
    gs = RAD.grid_1d(3.0, 200, 1e-5, "a1")
    ctx = LT.RowCtx("st", tmp / "a", deadline=float("inf"))
    Xa, sta = solve70(RAD.seed_1d(gs, cf), gs, cf, 3000, ctx, "s")
    chk("toy solve ends CONVERGED", sta["end"] == "CONVERGED", (sta["end"], sta["done"]))
    ctx_b = LT.RowCtx("st", tmp / "b", deadline=time.time() - 1)
    try:
        solve70(RAD.seed_1d(gs, cf), gs, cf, 3000, ctx_b, "s")
        cut = False
    except LT.Cut:
        cut = True
    xb, stb = load_ckpt(LT.RowCtx("st", tmp / "b", deadline=float("inf")), "s")
    chk("a cut at the cap saves the state", cut and stb is not None and stb["phase"] == "descent", stb and stb["done"])
    ctx_b2 = LT.RowCtx("st", tmp / "b", deadline=float("inf"))
    Xb, stb2 = solve70(RAD.seed_1d(gs, cf), gs, cf, 3000, ctx_b2, "s")
    Ea = energy70(Xa, gs, cf, need_grad=False)
    Eb = energy70(Xb, gs, cf, need_grad=False)
    chk("the resumed solve ends CONVERGED at the same energy", stb2["end"] == "CONVERGED" and abs(Eb / Ea - 1) < 1e-8,
        (stb2["end"], Eb / Ea - 1, stb2.get("starts")))
    # periodic checkpoints inside the descent
    ctx_c = LT.RowCtx("st", tmp / "c", deadline=float("inf"))
    try:
        solve70(RAD.seed_1d(gs, cf), gs, cf, 3000, ctx_c, "s", ckpt_iters=20, die_at=60)
    except RuntimeError:
        pass
    cr = LT.RowCtx("st", tmp / "c", deadline=float("inf"))
    xc, stc = load_ckpt(cr, "s")
    chk("a periodic checkpoint exists before an injected error", stc is not None and stc["done"] >= 40, stc and stc["done"])
    names = sorted(f.name for f in (tmp / "c").iterdir())
    chk("the checkpoint is one atomic file (iterate, count and counters together; no separate iterate and state)",
        "s_ckpt.npz" in names and "s_x.npy" not in names and "s_state.json" not in names
        and abs(cr.evals_plan - 1.5 * stc["done"] * gs.N) < 1e-6 and xc.size == int(np.sum(RAD.descended_mask(gs))),
        (names, stc["done"], cr.evals_plan))
    # run_row on an injected error still writes end.json (toy id through a patched parser is not possible: use the
    # cfg path) -- an id that cannot be parsed ends ABNORMAL
    e = run_row("E-XX-not-an-id", tmp / "bad", deadline=float("inf"))
    chk("run_row on a bad id writes end.json ABNORMAL", e["end"] == "ABNORMAL" and (tmp / "bad" / "end.json").exists(), e["end"])
    # (8b) a half-gap whose square underflows (q2 below 1.5e-162): the unweighted branch and the generic A2 branch
    #      raised a division by zero before the guard of phase 3b; with it, finite values, and the guarded
    #      expressions are unchanged bit for bit wherever q2 * q2 > 0
    def _pt(u, reading, s0=0.025, eps=1e-8):
        xx = np.array([s0, u, 0.0, 0.0, 0.0, 0.0])
        aa = np.array([0.1, 0.5, 0.0, 0.0, 0.0, 0.0])
        gx, ga = np.zeros(6), np.zeros(6)
        e4, f = _point(xx, aa, 0.3, 1.0, 0.3, eps ** 4, 3.0, reading, 16, 0, gx, ga, np.zeros(4), np.zeros(4),
                       np.zeros(4), np.zeros(4), np.zeros((4, 12)), np.zeros((4, 12)), np.zeros(12),
                       np.zeros(4, np.int64))
        return f, gx.copy(), ga.copy()
    try:
        fz, gz, az = _pt(1e-82, 0)
        good = bool(np.isfinite(fz) and np.all(np.isfinite(gz)) and np.all(np.isfinite(az)))
    except ZeroDivisionError:
        good = False
    chk("unweighted branch at q2 = 1e-164: no division by zero, finite", good, None)
    try:
        fg, gg, ag = _pt(1e-120, 1, s0=1.5)
        goodg = bool(np.isfinite(fg))
    except ZeroDivisionError:
        goodg = False
    chk("generic A2 branch (interleaved) at b = 1e-120: no division by zero", goodg, None)
    # (9) the row list against amendment section VI
    rl = list_rows()
    chk("list-rows sums (keys, solves, node-evaluations)", _list_check(rl)["all_match"], _list_check(rl)["summary"])
    # (10) id round trip
    for uid in (rl[0]["id"], rl[-1]["id"], "E0-Ksqrt10-d0.003-R471-n3000", "E-B-e100-K0.051-d0.01-R8-n1500"):
        p = parse_id(uid)
        back = row_id(p["rows"], p["delta"], p["R"], p["n"], p["reading"], p["eps_div"], p["ktag"])
        chk(f"id round trip {uid}", back == uid, back)
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)
    print("SELFTEST", "PASS" if ok else "FAIL")
    return ok


# the table of amendment section VI (printed digits)
VI_TABLE = dict(E_10_30=(360, 720, "5.06e10"), E_100=(18, 36, "2.5e9"), E0=(90, 180, "1.26e10"), EC=(9, 18, "1.3e9"),
                all=(477, 954, "6.70e10"))
VI_TRIM = {1: (18, 459, "6.45e10"), 2: (105, 354, "4.97e10"), 3: (48, 306, "4.30e10"), 4: (90, 216, "3.03e10"),
           5: (30, 186, "2.61e10")}


def _fmt_like(x, s):
    mant, ex = s.split("e")
    nd = len(mant.split(".")[1]) if "." in mant else 0
    return f"{x / 10 ** int(ex):.{nd}f}e{int(ex)}"


def _list_check(rl):
    keys = {}
    for u in rl:
        keys.setdefault(u["key"], []).append(u)
    groups = dict(E_10_30=[], E_100=[], E0=[], EC=[])
    for k, us in keys.items():
        p = parse_id(us[0]["id"])
        g = "E_100" if (p["rows"] == "E" and p["eps_div"] == 100) else ("E_10_30" if p["rows"] == "E" else p["rows"])
        groups[g].append(us)
    lines = []
    match = True
    allk = []
    for g, ks in groups.items():
        ns = sum(len(us) for us in ks)
        ev = sum(u["cap_evals"] for us in ks for u in us)
        allk += ks
        want = VI_TABLE[g]
        got = (len(ks), ns, _fmt_like(ev, want[2]))
        m = got == want
        match = match and m
        lines.append(dict(group=g, keys=len(ks), solves=ns, evals=ev, printed=got[2], table=want, match=m))
    ev = sum(u["cap_evals"] for u in rl)
    got = (len(keys), len(rl), _fmt_like(ev, VI_TABLE["all"][2]))
    match = match and got == VI_TABLE["all"]
    lines.append(dict(group="all", keys=len(keys), solves=len(rl), evals=ev, printed=got[2], table=VI_TABLE["all"],
                      match=got == VI_TABLE["all"]))
    left = dict(keys)
    for step in range(1, 6):
        rem = [k for k, us in left.items() if us[0]["trim_step"] == step]
        for k in rem:
            del left[k]
        evl = sum(u["cap_evals"] for us in left.values() for u in us)
        want = VI_TRIM[step]
        got = (len(rem), len(left), _fmt_like(evl, want[2]))
        m = got == want
        match = match and m
        lines.append(dict(group=f"trim step {step}", removed=len(rem), left=len(left), evals_left=evl, printed=got[2],
                          table=want, match=m))
    summary = "; ".join(f"{ln['group']}: {ln.get('keys', ln.get('removed'))}/{ln.get('solves', ln.get('left'))} "
                        f"{ln['printed']} ({'=' if ln['match'] else 'DIFFERS FROM'} {ln['table']})" for ln in lines)
    return dict(all_match=match, lines=lines, summary=summary)


# ============================================================================= main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list-rows", action="store_true")
    ap.add_argument("--list-check", action="store_true")
    ap.add_argument("--row")
    ap.add_argument("--out")
    ap.add_argument("--timing", action="store_true")
    ap.add_argument("--timing-item")
    ap.add_argument("--timing-pad", type=int)
    ap.add_argument("--control")
    ap.add_argument("--try", dest="try_n", type=int, default=1)
    ap.add_argument("--warm", action="store_true")
    ap.add_argument("--toy", action="store_true")
    ap.add_argument("--slots", type=int, default=12)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.list_rows:
        print(json.dumps(list_rows()))
    elif a.list_check:
        print(json.dumps(_list_check(list_rows()), indent=1))
    elif a.row:
        run_row(a.row, a.out)
    elif a.timing:
        print(json.dumps(timing(a.out, a.slots if a.toy else 12, a.toy), indent=1))
    elif a.timing_item:
        timing_item(a.timing_item, a.out, a.toy)
    elif a.timing_pad is not None:
        timing_pad(a.out, a.timing_pad, a.toy)
    elif a.control:
        fn = {"C-17": control_C17, "C-19": control_C19}[a.control]
        print(json.dumps(LT.jsonable(fn(a.out, a.try_n)), indent=1))
    elif a.warm:
        g1 = RAD.grid_1d(3.0, 50, 1e-3, "a1")
        for rd in ("U", "A2", "B"):
            cf = cfg70("E", 0.05, 0.3, "A2", 10)
            cf["reading"] = rd
            energy70(RAD.seed_1d(g1, cf), g1, cf)
        print("warm")
    elif a.selftest:
        sys.exit(0 if selftest() else 1)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
