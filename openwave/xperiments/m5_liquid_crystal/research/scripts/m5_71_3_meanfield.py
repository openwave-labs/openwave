"""M5.71.3, member E-mf (m5_71_3_task_details.md, TASK PLANNING sections 2, 3, 4 and 14): one entity in the field of
its six neighbors, the weight (G8) with free and pinned long axes, its response to the rate read at zero rate, the
finite rates above the resolution bound, the curvature bound, the fixed-charge solver and the two branches at one
charge. Imports M5.71.1's frozen m5_71_1_maier_saupe.py unchanged (its sha256 checked, C-15): its orientation grid.

EQUATIONS FIRST
---------------
(G8)  w_W(R) ~ exp[(Phi : T(R) + (1/2) W^2 r(R)) / t], t = k_B T / U, U = 6 K = 1 (the units of the weight);
      r = e_L^T I(T) e_L = 2 (2 tr T^2 - 3 (T^2)_LL) under the raw term, r = I_c (c . e_L)^2 under the projected term;
      J = W <r>_w, Phi = <T>_w (self-consistent). Diagonal fields: Phi : T = h_u T_zz + h_q (T_xx - T_yy) with
      h = diag(3/2, 1/2) <(T_zz, T_xx - T_yy)> (M5.71.1's coordinates).
      The grand potential G(W) = (1/2) Phi : Phi - t ln <exp(...)>, dG/dW = -J; the potential at fixed charge
      A(J) = G(W) + W J at W(J) (the fixed-charge solver).
(E10) the minor curvature m_b^2 = 2 - (1/t) Var_w(T_xx - T_yy) (along Phi + p (e_x e_x - e_y e_y)), lam_c its zero
      at W = 0.
      Response at zero rate: dX/dW^2 = Cov(X, r) / 2t + Cov(X, t_vec) . dh/dW^2 / t,
      (1 - diag(3/2, 1/2) C / t) dh/dW^2 = diag(3/2, 1/2) Cov(t_vec, r) / 2t   (one linear solve).
      Finite rates only where W^2 max(r) / 2t >= 1e-6 (the resolution bound).
      The curvature bound (section 16, point 3, HELD H3): below the smallest rate W_min above the resolution bound,
      m_b^2(0) - |dm_b^2/dW^2| W_min^2 - |R(W_min)|, R the remainder read at W_min; from W_min to the rate of
      J = 1e-3, m_b^2 read directly on a ladder of at least 12 rates. As written: m_b^2(0) - |d| W_top^2 - |R(W_min)|.
      The two branches at one charge: A(J) - G(0) of each (ties within TIE_REL read as ties). The tilt curvature at
      fixed charge, to leading order in J: J^2 (-d^2 <r>_phi / d phi^2) / (2 <r>^2) under the static weight.
Pinned (C-18): T(theta) = (e_L e_L^T - 1/3) + lam (cos 2theta D1 + sin 2theta D2); the minor order m = <cos 2theta>
      under exp(2 lam^2 m cos 2theta / t); the curvature of m = 0: 1 - (2 lam^2 / t) Var_0(cos 2theta), its zero at
      lam = sqrt(t). r = 8 lam^2 at every phase (route (Hb)).

EQUATION-TO-CODE MAP
--------------------
    the frozen grid and the full frames        FullGrid (the frozen Grid's nodes, its Az and Ad checked bit for bit)
    (G8) free, raw and projected               Weight, Weight.solve, Weight.stats
    the potentials, the solver                 Weight.grand, fixed_charge
    (E10) at W = 0, lam_c (C-8)                mb2, lambda_c
    the derivatives at zero rate (C-19)        derivs_zero_rate, closed_form_c19
    finite rates and the bound                 rate_bound, finite_rates, ladder_bound
    the tilt's check (section 16, point 2)     tilt_check
    the grid half of C-8                       scored_numbers, grid_half
    the two branches and the tilt              branches, tilt_coefficient (leading order in J)
    the pinned mean field (C-18)               pinned_curvature, pinned_threshold, pinned_order
    the Gaussian step by sampling (C-9)        sample_full, config_values
    the routes (Ha), (Hb), (Hc), (Hd)          steps_Ha, steps_Hb, steps_Hc, steps_Hd
    the part                                   part_Emf (PLAN_MF)

MODES
-----
    python3 -I m5_71_3_meanfield.py --selftest     (constants of its own: t = 0.2, lam = 0.18, grids 24 and 32)
    python3 -I m5_71_3_meanfield.py --cost         (the cost at 56^3 and 80^3 on constants of its own)
    (the part runs only from the driver m5_71_3_run.py)
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.dont_write_bytecode = True  # before the first import of a sibling: no bytecode beside the tracked scripts
import m5_71_3_readers as RD  # noqa: E402
import m5_71_3_entities as ENT  # noqa: E402

import argparse  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import sympy as sp  # noqa: E402
from scipy.optimize import brentq  # noqa: E402

CodeFault = RD.CodeFault
_ok = RD._ok
KH = np.array([1.5, 0.5])

PLAN_MF = dict(t=0.12, lams=(0.25, 0.30), grids=(56, 80), res_bound=1e-6, J_top=1e-3, n_finite=12,
               lam_c_stored=0.3139421228027234, mb2_ratio_stored_025=None, lam_c_bar=1e-8, mb2_bar=1e-12,
               c18_bar=1e-8, c19_bar=1e-10, c9=dict(n=1_000_000, seed=71313, rates=(0.1, 0.3, 0.5), n_se=5.0),
               tilt_h=1e-3, Js_branch=(1e-6, 1e-4, 1e-3), law_Js=RD.LAW_JS, tilt_check_J=1e-2, family_q=(0.0, 0.03, 0.06, 0.1, 0.15, 0.2))


# ============================================================================ the grid, with full frames
class FullGrid:
    """the frozen Grid(n) (its weights, Az, Ad) and the full rows of each node's rotation, rebuilt from the same nodes
    by the frozen construction and checked: Az and Ad from these rows equal the frozen arrays bit for bit"""

    def __init__(self, MS, n):
        g = MS.Grid(n)
        self.n, self.w, self.Az, self.Ad = n, g.w, g.Az, g.Ad
        x, _ = np.polynomial.legendre.leggauss(n)
        ang = 2 * np.pi * np.arange(n) / n
        X, A, G = np.meshgrid(x, ang, ang, indexing="ij")
        cb, sb = X.ravel(), np.sqrt(np.clip(1 - X.ravel() ** 2, 0, None))
        ca, sa = np.cos(A.ravel()), np.sin(A.ravel())
        cg, sg = np.cos(G.ravel()), np.sin(G.ravel())
        Mx = np.stack([cb * cg, -cb * sg, sb], axis=1)
        My = np.stack([sg, cg, 0 * sg], axis=1)
        Mz = np.stack([-sb * cg, sb * sg, cb], axis=1)
        self.Rx = ca[:, None] * Mx - sa[:, None] * My
        self.Ry = sa[:, None] * Mx + ca[:, None] * My
        self.Rz = Mz
        self.same = bool(np.array_equal(self.Rz**2, self.Az) and np.array_equal(self.Rx**2 - self.Ry**2, self.Ad))
        if not self.same:
            raise CodeFault("FullGrid: the rebuilt rows do not reproduce the frozen grid")

    def components(self, lam, e=(0.0, 0.0, 1.0)):
        """per node: T_xx, T_yy, T_zz, (T^2)_ee and (c . e)^2 for a unit e in the x-z plane"""
        Tm = np.array([lam - 1 / 3, -lam - 1 / 3, 2 / 3])
        Rx, Ry, Rz = self.Rx, self.Ry, self.Rz
        e = np.asarray(e, float)
        Re = e[0] * Rx + e[1] * Ry + e[2] * Rz
        return dict(xx=Rx**2 @ Tm, yy=Ry**2 @ Tm, zz=Rz**2 @ Tm, T2ee=Re**2 @ (Tm**2), ce2=Re[:, 2] ** 2,
                    trT2=float(Tm @ Tm), w=self.w)


# ============================================================================ the guard of a stall at round-off
GUARD_EVENTS = []          # every place the guard acted, with the step reached (read into the part's result file)
GUARD_LEVEL = 1e-12        # a stall is accepted only when the smallest step is at most this times (1 + |h|) ...
GUARD_LAST = 10            # ... and the last GUARD_LAST steps stay at that level


def stall_guard(steps, iterates, where):
    """section 11's guard after a code fault: called only where a Newton loop would have raised (its loop and its
    tolerance unchanged). When the smallest step reached is at most GUARD_LEVEL (1 + |h|) and the last GUARD_LAST steps
    stay at that level, the iterate of the smallest step is returned and the event recorded (where, the step); otherwise
    it raises as before"""
    k = int(np.argmin(steps))
    hk = iterates[k]
    lev = GUARD_LEVEL * (1 + float(np.max(np.abs(hk))))
    last = steps[-GUARD_LAST:]
    if steps[k] <= lev and len(last) == GUARD_LAST and max(last) <= lev:
        GUARD_EVENTS.append(dict(where=where, step=float(steps[k]), level=lev, iterations=len(steps)))
        return hk
    raise CodeFault(f"{where.split(':')[0]}: no convergence")


# ============================================================================ (G8)
class Weight:
    """the free weight on a grid at (lam, t), raw or projected, rate axis e"""

    def __init__(self, grid, lam, t, term="raw", e=(0.0, 0.0, 1.0)):
        c = grid.components(lam, e)
        self.lam, self.t, self.term, self.w = lam, t, term, c["w"]
        self.tu = c["zz"]
        self.tq = c["xx"] - c["yy"]
        Ic = 8 * lam**2
        self.r = 2 * (2 * c["trT2"] - 3 * c["T2ee"]) if term == "raw" else Ic * c["ce2"]
        self.rmax = float(np.max(self.r))

    def probs(self, h, W):
        arg = (h[0] * self.tu + h[1] * self.tq + 0.5 * W * W * self.r) / self.t
        mx = float(arg.max())
        p = self.w * np.exp(arg - mx)
        Z = float(p.sum())
        return p / Z, math.log(Z) + mx

    def solve(self, h0, W, tol=1e-15, maxit=500):
        """Phi = <T>: Newton on h - KH <t_vec>_h. A start with h_q = 0 exactly is the branch whose field is uniaxial
        about the rate axis z: the weight is then invariant under turns about z (f6), h_q stays zero, and Newton runs
        on h_u alone (the q-equation holds by the invariance; its Jacobian is singular at lam_c)"""
        h = np.array(h0, float)
        uni = h[1] == 0.0
        steps, its = [], []
        for _ in range(maxit):
            p, _ = self.probs(h, W)
            m = np.array([p @ self.tu, p @ self.tq])
            du, dq = self.tu - m[0], self.tq - m[1]
            C = np.array([[p @ (du * du), p @ (du * dq)], [p @ (du * dq), p @ (dq * dq)]])
            F = h - KH * m
            if uni:
                st = np.array([F[0] / (1 - KH[0] * C[0, 0] / self.t), 0.0])
            else:
                Jm = np.eye(2) - (KH[:, None] * C) / self.t
                st = np.linalg.solve(Jm, F)
            h = h - st
            steps.append(float(np.max(np.abs(st))))
            its.append(h.copy())
            if np.max(np.abs(st)) <= tol * (1 + np.max(np.abs(h))):
                break
        else:
            h = stall_guard(steps, its, f"Weight.solve: lam {self.lam}, term {self.term}, W {W!r}, start {list(h0)}")
        RD.need_finite(h, "Weight.solve h")
        return h

    def stats(self, h, W):
        p, lnZ = self.probs(h, W)
        m = np.array([p @ self.tu, p @ self.tq])
        var_q = float(p @ (self.tq - m[1]) ** 2)
        return dict(h=h.tolist(), Tzz=m[0], split=m[1], s=1.5 * m[0], mb2=2 - var_q / self.t, J_over_W=float(p @ self.r),
                    lnZ=lnZ, p=p)



def phi_dot_phi(Tzz, Tq):
    """Phi : Phi for the diagonal Phi with Phi_zz = Tzz and Phi_xx - Phi_yy = Tq: (3/2) Tzz^2 + (1/2) Tq^2"""
    return 1.5 * Tzz**2 + 0.5 * Tq**2


def potential(wt, h, W):
    st = wt.stats(h, W)
    return 0.5 * phi_dot_phi(st["Tzz"], st["split"]) - wt.t * st["lnZ"], st


def fixed_charge(wt, J, h0):
    """the rate W at which J(W) = W <r> equals J (Brent on [J / max r, J / min r], where <r> lies), each trial's field
    solved from the branch's static field h0; returns W, h and the potential at fixed charge A = G + W J"""
    h0 = np.array(h0, float)

    def g(W):
        h = wt.solve(h0, W)
        return W * wt.stats(h, W)["J_over_W"] - J

    lo = J / wt.rmax * (1 - 1e-12)
    hi = J / wt.stats(h0, 0.0)["J_over_W"] * (1 + 1e-9)
    for _ in range(60):
        if g(hi) >= 0:
            break
        hi *= 2
    else:
        raise CodeFault("fixed_charge: no bracket")
    W = brentq(g, lo, hi, xtol=1e-300, rtol=1e-15, maxiter=300)
    h = wt.solve(h0, W)
    G, st = potential(wt, h, W)
    return dict(W=W, h=h.tolist(), A=G + W * J, G=G, J_check=W * st["J_over_W"],
                stats={k: v for k, v in st.items() if k != "p"})


# ============================================================================ (E10) at W = 0, lam_c (C-8)
def nematic_h(wt, start=(1.0, 0.0)):
    return wt.solve(np.array(start), 0.0)


def lambda_c(grid, t, lam_lo=0.2, lam_hi=1 / 3 - 1e-9, coupling=1.0):
    """the zero of m_b^2 at W = 0 on the uniaxial nematic solution (Brent); coupling: the failing input of C-8 (the
    other normalization multiplies the field and the curvature's covariance by 3/2)"""
    def mb(lam):
        wt = Weight(grid, lam, t)
        h = wt.solve(np.array([1.0, 0.0]), 0.0) if coupling == 1.0 else _solve_coupling(wt, coupling)
        p, _ = wt.probs(h, 0.0)
        return 2 - coupling * float(p @ wt.tq**2) / t
    return brentq(mb, lam_lo, lam_hi, xtol=1e-13, rtol=1e-15, maxiter=200)


def _solve_coupling(wt, coupling):
    h = np.array([1.0, 0.0])
    for _ in range(500):
        p, _ = wt.probs(h, 0.0)
        hn = coupling * KH * np.array([p @ wt.tu, p @ wt.tq])
        if np.max(np.abs(hn - h)) <= 1e-15:
            return hn
        h = hn
    return h


# ============================================================================ derivatives at zero rate (C-19)
def derivs_zero_rate(wt, h):
    """dX/dW^2 at W = 0 for X = split, m_b^2, s, (T^2)_LL proxy r: covariance with r / 2t plus the field's response"""
    p, _ = wt.probs(h, 0.0)
    tv = np.stack([wt.tu, wt.tq], axis=1)
    m = p @ tv
    D = tv - m
    C = np.einsum("n,ni,nj->ij", p, D, D)
    rbar = p @ wt.r
    Cr = np.einsum("n,ni,n->i", p, D, wt.r - rbar)
    dh = np.linalg.solve(np.eye(2) - (KH[:, None] * C) / wt.t, KH * Cr / (2 * wt.t))

    def d_of(X):
        Xb = p @ X
        cr = float(p @ ((X - Xb) * (wt.r - rbar)))
        ct = np.einsum("n,n,ni->i", p, X - Xb, D)
        return cr / (2 * wt.t) + float(ct @ dh) / wt.t

    d_split = d_of(wt.tq)
    d_q2 = d_of(wt.tq**2)
    d_var = d_q2 - 2 * m[1] * d_split
    return dict(dh=dh.tolist(), d_split=d_split, d_mb2=-d_var / wt.t, d_s=1.5 * d_of(wt.tu), d_r=d_of(wt.r),
                J_over_W_zero=float(rbar))


def closed_form_c19(lam):
    """one free entity in no field: d<(T^2)_LL>/dW^2 at 0 = Cov_iso((T^2)_LL, r) / 2t = -3 Var_iso((T^2)_LL) / t with
    Var_iso(n^T A n) = (2/45)(3 tr A^2 - (tr A)^2), A = T^2; J/W at 0 = tr I / 3 = (4 + 12 lam^2) / 3 (sympy)"""
    l = sp.nsimplify(lam)
    ev = [(l - sp.Rational(1, 3)) ** 2, (-l - sp.Rational(1, 3)) ** 2, sp.Rational(4, 9)]
    trA, trA2 = sum(ev), sum(e**2 for e in ev)
    var = sp.Rational(2, 45) * (3 * trA2 - trA**2)
    return dict(var_T2=var, coef=-3 * var, J_over_W=(4 + 12 * l**2) / 3)


def fd_derivative(wt, h, X, dW2=1e-20):
    """the failing input of C-19: a finite difference at W^2 = 1e-20, below the resolution bound"""
    p0, _ = wt.probs(h, 0.0)
    p1, _ = wt.probs(h, math.sqrt(dW2))
    return (float(p1 @ X) - float(p0 @ X)) / dW2


# ============================================================================ finite rates and the bound
def rate_bound(wt, res_bound):
    """the smallest rate whose term is at least res_bound relative: W^2 max(r) / 2t = res_bound"""
    return math.sqrt(2 * wt.t * res_bound / wt.rmax)


def finite_rates(wt, h0, Ws):
    out = []
    h = np.array(h0, float)
    for W in Ws:
        h = wt.solve(h, W)
        st = wt.stats(h, W)
        out.append(dict(W=W, J=W * st["J_over_W"], split=st["split"], mb2=st["mb2"], s=st["s"],
                        relative_rate_term=W * W * wt.rmax / (2 * wt.t)))
    return out


def held_family(wt, qs, W=1.0, h0=(1.0, 0.0)):
    """B2's family on E-mf: the mean-field states at each minor order q, held by an external field on T_xx - T_yy
    (h_q chosen so that <T_xx - T_yy> = q, h_u self-consistent), each turning rigidly about e_L at the rate W: the
    entities' kinetic energy (1/2) W^2 <r> against I(Q) W^2 = q^2 W^2 of (F5)"""
    fam = []
    h = np.array(h0, float)
    for q in qs:
        steps, its = [], []
        for _ in range(200):
            p, _ = wt.probs(h, 0.0)
            m = np.array([p @ wt.tu, p @ wt.tq])
            du, dq = wt.tu - m[0], wt.tq - m[1]
            C = np.array([[p @ (du * du), p @ (du * dq)], [p @ (du * dq), p @ (dq * dq)]])
            F = np.array([h[0] - KH[0] * m[0], m[1] - q])
            Jm = np.array([[1 - KH[0] * C[0, 0] / wt.t, -KH[0] * C[0, 1] / wt.t], [C[1, 0] / wt.t, C[1, 1] / wt.t]])
            st = np.linalg.solve(Jm, F)
            h = h - st
            steps.append(float(np.max(np.abs(st))))
            its.append(h.copy())
            if np.max(np.abs(st)) <= 1e-14 * (1 + np.max(np.abs(h))):
                break
        else:
            h = stall_guard(steps, its, f"held_family: lam {wt.lam}, term {wt.term}, q {q!r}")
        st_ = wt.stats(h, 0.0)
        fam.append(dict(split=float(st_["split"]), KE=0.5 * W * W * st_["J_over_W"], I=float(st_["split"]) ** 2,
                        Omega=W, h=h.tolist()))
    return dict(family=fam)


# ============================================================================ the two branches and the tilt
TIE_REL = 1e-9  # two potentials within this (relative to the charge part) are tied: no branch is read lower
FIXED_FIELD_BELOW = 1e-6  # where the charge part is below this fraction of the static potential, it is read at the
#                           static field without cancellation (fixed_field_charge_part); the field's response changes
#                           it at relative order (J / <r>)^2 only, the potential being stationary in the field


def fixed_field_charge_part(wt, J, h0):
    """A(J) - G(0) at the static field h0, free of cancellation: with p0 the static weight,
    -t log1p(<expm1(W^2 r / 2t)>_p0) + W J, W from J = W <r>_{h0, W} (Brent)"""
    p0, _ = wt.probs(np.array(h0, float), 0.0)

    def rbar(W):
        x = 0.5 * W * W * wt.r / wt.t
        e = np.exp(x - x.max())
        q = p0 * e
        return float(q @ wt.r / q.sum())

    lo, hi = J / wt.rmax * (1 - 1e-12), J / max(rbar(0.0), 1e-300) * (1 + 1e-9)
    while hi * rbar(hi) < J:
        hi *= 2
    W = brentq(lambda w: w * rbar(w) - J, lo, hi, xtol=1e-300, rtol=1e-15, maxiter=300)
    x = 0.5 * W * W * wt.r / wt.t
    return -wt.t * math.log1p(float(p0 @ np.expm1(x))) + W * J, W


DPHI = np.array([1 / 1.5, 1 / 0.5])   # Phi : Phi = h . DPHI h in the coordinates h = (h_u, h_q)


def changes_charge_part(wt, J, h0, tol=1e-15, maxit=500):
    """A(J) - G(0) written in the changes from the static state h0 (section 17): with h = h0 + dh and x = (dh . t_vec
    + W^2 r / 2) / t, the field term changes by h0 . D dh + dh . D dh / 2 and the free part by -t log1p(<expm1(x)>_0),
    the static average; dh solved directly (Newton on dh - KH (<t_vec> - <t_vec>_0) + (h0 - KH <t_vec>_0)), the rate
    from J = W <r>, the field's response kept; returns the charge part, W and dh"""
    h0 = np.array(h0, float)
    p0, _ = wt.probs(h0, 0.0)
    tv = np.stack([wt.tu, wt.tq], axis=1)
    m0 = p0 @ tv
    res0 = h0 - KH * m0
    uni = h0[1] == 0.0

    def state(W, dh):
        x = (tv @ dh + 0.5 * W * W * wt.r) / wt.t
        ex = np.expm1(x)
        Z = 1.0 + float(p0 @ ex)
        q = p0 * (1.0 + ex) / Z
        dmean = ((p0 * ex) @ (tv - m0)) / Z
        return x, ex, Z, q, dmean

    def solve_dh(W):
        dh = np.zeros(2)
        steps, its = [], []
        for _ in range(maxit):
            x, ex, Z, q, dmean = state(W, dh)
            F = dh - KH * dmean + res0
            mq = q @ tv
            D = tv - mq
            C = np.einsum("n,ni,nj->ij", q, D, D)
            if uni:
                st = np.array([F[0] / (1 - KH[0] * C[0, 0] / wt.t), 0.0])
            else:
                st = np.linalg.solve(np.eye(2) - (KH[:, None] * C) / wt.t, F)
            dh = dh - st
            steps.append(float(np.max(np.abs(st))))
            its.append(dh.copy())
            if np.max(np.abs(st)) <= tol * (1 + np.max(np.abs(h0 + dh))):
                return dh
        return stall_guard(steps, its, f"changes_charge_part: lam {wt.lam}, term {wt.term}, W {W!r}")

    def g(W):
        dh = solve_dh(W)
        q = state(W, dh)[3]
        return W * float(q @ wt.r) - J

    lo = J / wt.rmax * (1 - 1e-12)
    hi = J / float(p0 @ wt.r) * (1 + 1e-9)
    for _ in range(60):
        if g(hi) >= 0:
            break
        hi *= 2
    else:
        raise CodeFault("changes_charge_part: no bracket")
    W = brentq(g, lo, hi, xtol=1e-300, rtol=1e-15, maxiter=300)
    dh = solve_dh(W)
    x, ex, Z, q, dmean = state(W, dh)
    field = float(h0 @ (DPHI * dh)) + 0.5 * float(dh @ (DPHI * dh))
    return field - wt.t * math.log1p(float(p0 @ ex)) + W * J, W, dh


def branches(grid, lam, t, term, Js, h_along=(1.0, 0.0), h_orth=(-0.5, 1.5)):
    """at each charge the director along e_L (z) and orthogonal to it (x), each by the fixed-charge solver from its own
    static solution; compared on A(J) - G(0) of each branch (the charge part; the static potentials, equal by
    isotropy, are printed with their difference); a difference within TIE_REL is a tie"""
    wt = Weight(grid, lam, t, term)
    ha = wt.solve(np.array(h_along), 0.0)
    ho = wt.solve(np.array(h_orth), 0.0)
    Ga, Go = potential(wt, ha, 0.0)[0], potential(wt, ho, 0.0)[0]
    rows = []
    for J in Js:
        a = fixed_charge(wt, J, ha)
        o = fixed_charge(wt, J, ho)
        ca, co = a["A"] - Ga, o["A"] - Go
        how = "the changes of the field and of the rate from the static state (section 17)"
        solver_parts = (ca, co)
        if max(abs(ca), abs(co)) >= FIXED_FIELD_BELOW * max(abs(Ga), abs(Go)):
            ca = changes_charge_part(wt, J, ha)[0]
            co = changes_charge_part(wt, J, ho)[0]
        else:
            ca = fixed_field_charge_part(wt, J, ha)[0]
            co = fixed_field_charge_part(wt, J, ho)[0]
            how = "the static field, without cancellation (FIXED_FIELD_BELOW)"
        diff = co - ca
        tied = abs(diff) <= TIE_REL * max(abs(ca), abs(co))
        rows.append(dict(J=J, solver_charge_parts=solver_parts, along=dict(A=a["A"], charge_part=ca, W=a["W"], h=a["h"]),
                         orth=dict(A=o["A"], charge_part=co, W=o["W"], h=o["h"]),
                         orth_lower=bool(diff < 0 and not tied), tied=bool(tied), difference=diff, how=how,
                         leading=0.5 * J * J * (1 / wt.stats(ho, 0.0)["J_over_W"] - 1 / wt.stats(ha, 0.0)["J_over_W"])))
    return dict(rows=rows, static_along=ha.tolist(), static_orth=ho.tolist(), static_difference=Go - Ga)


MIXED_TOL = 1e-12   # the mixed entry M_xz of the static form must vanish (invariance about z) within this times |M|


def tilt_coefficient(grid, lam, t, term, h_along, dphi=None):
    """the tilt curvature at fixed charge to leading order in J (section 17): A = G(0) + J^2 / (2 <r>_e) + O(J^4) with
    <r>_e = e^T M e the static average of r about the unit axis e, a quadratic form in e (raw: M = <I(T)>, I(T) =
    2 (2 tr T^2 - 3 T^2); projected: M = I_c <c c^T>); for e = (sin phi, 0, cos phi) its second derivative at phi = 0 is
    2 (M_xx - M_zz), so c = -(M_xx - M_zz) / M_zz^2, no finite difference. The mixed entry M_xz vanishes by the
    invariance about z; it is checked and a nonzero one raises"""
    Tm = np.array([lam - 1 / 3, -lam - 1 / 3, 2 / 3])
    wt = Weight(grid, lam, t, term)
    p, _ = wt.probs(np.array(h_along, float), 0.0)
    Rx, Rz = grid.Rx, grid.Rz
    if term == "raw":
        trT2 = float(Tm @ Tm)
        Mxx = float(p @ (2 * (2 * trT2 - 3 * (Rx**2 @ Tm**2))))
        Mzz = float(p @ (2 * (2 * trT2 - 3 * (Rz**2 @ Tm**2))))
        Mxz = float(p @ (-6 * ((Rx * Rz) @ Tm**2)))
    else:
        Ic = 8 * lam**2
        Mxx, Mzz, Mxz = (float(p @ (Ic * a * b)) for a, b in ((Rx[:, 2], Rx[:, 2]), (Rz[:, 2], Rz[:, 2]),
                                                              (Rx[:, 2], Rz[:, 2])))
    if abs(Mxz) > MIXED_TOL * max(abs(Mxx), abs(Mzz)):
        raise CodeFault(f"tilt_coefficient: the mixed entry M_xz = {Mxz!r} does not vanish")
    return -(Mxx - Mzz) / Mzz**2, dict(r=Mzz, d2r=2 * (Mxx - Mzz), M_xx=Mxx, M_zz=Mzz, M_xz=Mxz)


def tilt_form_steps():
    """the identity behind tilt_coefficient: for a general symmetric M and e = (sin phi, 0, cos phi),
    d^2 (e^T M e) / d phi^2 at 0 = 2 (M_xx - M_zz); numerical side by a central difference of the form at random M"""
    m = sp.symbols("m0:6", real=True)
    ph = sp.Symbol("phi", real=True)
    M = sp.Matrix([[m[0], m[3], m[4]], [m[3], m[1], m[5]], [m[4], m[5], m[2]]])
    e = sp.Matrix([sp.sin(ph), 0, sp.cos(ph)])

    def sym():
        return sp.diff((e.T * M * e)[0], ph, 2).subs(ph, 0), 2 * (M[0, 0] - M[2, 2])

    def num(rng):
        import mpmath as mpm
        A = rng.normal(size=(3, 3))
        Mn = A + A.T
        with mpm.workdps(40):
            Mm = mpm.matrix(Mn.tolist())
            f = lambda x: (lambda e: (e.T * Mm * e)[0])(mpm.matrix([mpm.sin(x), 0, mpm.cos(x)]))  # noqa: E731
            d2 = float(mpm.diff(f, 0, 2))
        return d2, 2 * (Mn[0, 0] - Mn[2, 2])
    return dict(name="Hc.tilt_form", kind="identity", sym=sym, num=num,
                scope="a general symmetric 3 x 3 form; the numerical side by mpmath's derivative at 40 digits")


# ============================================================================ the pinned mean field (C-18)
def _theta(n=4096):
    return 2 * np.pi * np.arange(n) / n


def pinned_curvature(lam, t, factor=2.0):
    """1 - (factor lam^2 / t) Var_0(cos 2theta) by the trapezoid rule (exact for the trigonometric polynomial);
    factor 2 is the field on the phase; factor 1 the failing input"""
    th = _theta()
    c = np.cos(2 * th)
    return 1 - factor * lam**2 / t * float(np.mean(c * c))


def pinned_threshold(t, factor=2.0, lo=1e-3, hi=1.0, tol=1e-12):
    """the zero of the pinned curvature by bisection"""
    f = lambda l: pinned_curvature(l, t, factor)  # noqa: E731
    a, b = lo, hi
    if f(a) * f(b) > 0:
        raise CodeFault("pinned_threshold: no sign change")
    while b - a > tol:
        m = (a + b) / 2
        if f(a) * f(m) <= 0:
            b = m
        else:
            a = m
    return (a + b) / 2


def pinned_order(lam, t, m0=0.9, n_it=20000):
    th = _theta()
    m = m0
    for _ in range(n_it):
        x = 2 * lam**2 * m / t
        wgt = np.exp(x * np.cos(2 * th) - abs(x))
        m = float(np.sum(wgt * np.cos(2 * th)) / np.sum(wgt))
    return m


# ============================================================================ the Gaussian step by sampling (C-9)
def haar(rng, n):
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1)[:, None]
    w, x, y, z = q.T
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], 1)


def sample_full(lam, t, W, n, seed, term="raw", s2=None):
    """n states of one entity in no field from the full weight exp[(-E + W J_1) / t]: orientations by the Haar measure,
    angular velocities from an isotropic Gaussian proposal reweighted (importance sampling); the estimates of
    <(T^2)_LL> and J / W with their standard errors (the delta method). Under the projected term only the velocity
    about c is sampled"""
    rng = np.random.default_rng(seed)
    R = haar(rng, n)
    Tm = np.array([lam - 1 / 3, -lam - 1 / 3, 2 / 3])
    I = np.array([2 * (1 + lam) ** 2, 2 * (1 - lam) ** 2, 8 * lam**2])
    T2LL = np.einsum("ni,i->n", R[:, 2, :] ** 2, Tm**2)
    if term == "raw":
        s2 = s2 or 1.25 * t / I.min()
        wb = rng.normal(0.0, math.sqrt(s2), size=(n, 3))
        E = 0.5 * np.einsum("ni,i,ni->n", wb, I, wb)
        J1 = np.einsum("ni,ni->n", R[:, 2, :], I * wb)          # e_L . R (I w_b)
        logq = -np.sum(wb * wb, axis=1) / (2 * s2)
    else:
        s2 = s2 or 1.25 * t / I[2]
        wc = rng.normal(0.0, math.sqrt(s2), size=n)
        E = 0.5 * I[2] * wc * wc
        J1 = I[2] * wc * R[:, 2, 2]
        logq = -wc * wc / (2 * s2)
    lw = (-E + W * J1) / t - logq
    lw -= lw.max()
    wts = np.exp(lw)
    S = wts.sum()
    out = {}
    for k, f in (("T2LL", T2LL), ("J_over_W", J1 / W)):
        mu = float(wts @ f / S)
        se = float(math.sqrt(np.sum(wts**2 * (f - mu) ** 2)) / S)
        out[k] = (mu, se)
    out["ess"] = float(S**2 / np.sum(wts**2))
    return out


def config_values(grid, lam, t, W, term="raw", drop_rate=False):
    """the configurational form (G8) at Phi = 0 on the grid: <(T^2)_LL> and J / W = <r>; drop_rate: the failing input"""
    wt = Weight(grid, lam, t, term)
    c = grid.components(lam)
    p, _ = wt.probs(np.zeros(2), 0.0 if drop_rate else W)
    return dict(T2LL=float(p @ c["T2ee"]), J_over_W=float(p @ wt.r))


# ============================================================================ V of (E1) on E-mf: the Landau quartic
def _s3_moment(exps):
    """the mean of a monomial of the unit quaternion over the uniform sphere S^3 (the Haar measure on rotations)"""
    if any(e % 2 for e in exps):
        return sp.Integer(0)
    k = [e // 2 for e in exps]
    num = sp.Integer(1)
    for ki in k:
        num *= sp.Rational(math.factorial(2 * ki), 4**ki * math.factorial(ki))
    return num / math.factorial(sum(k) + 1)


def iso_cumulants(lam):
    """the isotropic cumulants of X = Lam : T for T = R T_b R^T, exact (the S^3 moments of the quaternion polynomial):
    <X^2> = c2 tr Lam^2, <X^3> = c3 tr Lam^3, <X^4> - 3 <X^2>^2 = k4 (tr Lam^2)^2 (tr Lam^4 = (tr Lam^2)^2 / 2 for a
    traceless 3 x 3 Lam), read at Lam = diag(1, -1, 0) and diag(2, -1, -1)"""
    q = sp.symbols("q0:4", real=True)
    w, a, b, c = q
    R = sp.Matrix([[w*w + a*a - b*b - c*c, 2*(a*b - w*c), 2*(a*c + w*b)],
                   [2*(a*b + w*c), w*w - a*a + b*b - c*c, 2*(b*c - w*a)],
                   [2*(a*c - w*b), 2*(b*c + w*a), w*w - a*a - b*b + c*c]])
    Tb = sp.diag(lam - sp.Rational(1, 3), -lam - sp.Rational(1, 3), sp.Rational(2, 3))
    T = R * Tb * R.T
    mom = {}
    for name, L, n in (("m2", (1, -1, 0), 2), ("m3", (2, -1, -1), 3), ("m4", (1, -1, 0), 4)):
        X = sp.expand(sum(L[i] * T[i, i] for i in range(3)))
        P = sp.Poly(sp.expand(X**n), *q)
        mom[name] = sp.expand(sum(cf * _s3_moment(m) for m, cf in zip(P.monoms(), P.coeffs())))
    c2, c3 = mom["m2"] / 2, mom["m3"] / 6
    k4 = mom["m4"] / 4 - 3 * c2**2
    return dict(c2=sp.simplify(c2), c3=sp.simplify(c3), k4=sp.simplify(k4), moments=mom)


def landau_expansion(lam, t, U):
    """E-mf's potential as a function of Q about Q = 0 to fourth order, BUILT: W(Lam) = (1/2) c2 tr Lam^2 + (c3/6)
    tr Lam^3 + (k4/24) (tr Lam^2)^2 from iso_cumulants, its Legendre transform G(Q) = ext over Lam of (Lam : Q - W) by
    series inversion order by order (diagonal Q = diag(x, y, -x - y) and Lam, the expansion being isotropic), F = U (-1/2
    tr Q^2 + t G); then matched against tr Q^2, tr Q^3, (tr Q^2)^2 (a term outside them at this order is reported)"""
    cu = iso_cumulants(lam)
    c2, c3, k4 = cu["c2"], cu["c3"], cu["k4"]
    x, y, e = sp.symbols("x y epsilon", real=True)
    A1, A2 = sp.symbols("Lam1 Lam2")
    Ld0 = (A1, A2, -A1 - A2)
    Qd = (e * x, e * y, -e * x - e * y)
    P2 = sum(v**2 for v in Ld0)
    P3 = sum(v**3 for v in Ld0)
    W = c2 / 2 * P2 + c3 / 6 * P3 + k4 / 24 * P2**2
    G0 = sum(a_ * b_ for a_, b_ in zip(Ld0, Qd)) - W
    dG = [sp.diff(G0, A1), sp.diff(G0, A2)]
    l1 = sp.symbols("l1_1:4")
    l2 = sp.symbols("l2_1:4")
    ser = {A1: sum(e**(k + 1) * l1[k] for k in range(3)), A2: sum(e**(k + 1) * l2[k] for k in range(3))}
    sol = {}
    for order in range(3):
        eqs = [sp.expand(d.subs(ser).subs(sol)).coeff(e, order + 1) for d in dG]
        s_ = sp.solve(eqs, [l1[order], l2[order]], dict=True)
        if not s_:
            raise CodeFault("landau_expansion: no order-by-order solution")
        sol.update({k: sp.simplify(v) for k, v in s_[0].items()})
    G = G0.subs(ser)
    Gs = sp.expand(G.subs(sol))
    F = sp.expand(U * (-(sum(v**2 for v in Qd)) / 2 + t * Gs))
    F4 = sum(F.coeff(e, n) for n in range(5))
    c2_, c3_, c4_ = sp.symbols("cA cB cC")
    t2 = x**2 + y**2 + (x + y) ** 2
    t3 = x**3 + y**3 - (x + y) ** 3
    resid = sp.expand(F4 - c2_ * t2 - c3_ * t3 - c4_ * t2**2)
    s2 = sp.solve(sp.Poly(resid, x, y).coeffs(), [c2_, c3_, c4_], dict=True)
    if not s2:
        return dict(rest="a term outside tr Q^2, tr Q^3, (tr Q^2)^2 at fourth order", cumulants=cu)
    cf = tuple(sp.simplify(s2[0][c]) for c in (c2_, c3_, c4_))
    return dict(coefficients=cf, cumulants=cu, rest=None)


def landau_claimed(c2, c3, k4, t, U):
    """the coefficients written in closed form (the extremum of Lam : Q - W with the cubic correction
    eta = -W3'(Lam1) / c2, |W3'|^2 = (c3^2 / 4)(tr Lam^4 - (tr Lam^2)^2 / 3) = c3^2 (tr Lam^2)^2 / 24): tr Q^2:
    U (-1/2 + t / 2 c2); tr Q^3: -U t c3 / (6 c2^3); (tr Q^2)^2: U t (c3^2 / (48 c2^5) - k4 / (24 c2^4)); so
    A = U (-1 + t / c2), B = U t c3 / (2 c2^3), C = U t (c3^2 / (12 c2^5) - k4 / (6 c2^4))"""
    return (U * (-sp.Rational(1, 2) + t / (2 * c2)), -U * t * c3 / (6 * c2**3),
            U * t * (c3**2 / (48 * c2**5) - k4 / (24 * c2**4)))


def landau_at_state(grid, lam, t, U, coeffs):
    """the ordered state of E-mf at t is not near Q = 0: the exact mean-field potential there (from the weight: F =
    U (-1/2 Q : Q + t (Lam : Q - ln Z)), Lam = Phi / t) against the Landau quartic at the same Q, the difference the size
    of the orders beyond the fourth"""
    wt = Weight(grid, lam, t)
    h = wt.solve(np.array([1.0, 0.0]), 0.0)
    st = wt.stats(h, 0.0)
    Qzz, Qq = st["Tzz"], st["split"]
    Q = np.diag([(-Qzz + Qq) / 2, (-Qzz - Qq) / 2, Qzz])
    QQ = float(np.trace(Q @ Q))
    p, lnZ = wt.probs(h, 0.0)
    LamQ = (h[0] * Qzz + h[1] * Qq) / t
    F_exact = U * (-0.5 * QQ + t * (LamQ - lnZ))
    a2, a3, a4 = (float(sp.N(cv)) for cv in coeffs)
    F_quartic = a2 * QQ + a3 * float(np.trace(Q @ Q @ Q)) + a4 * QQ**2
    return dict(Q_norm=math.sqrt(QQ), F_exact=F_exact, F_quartic=F_quartic, beyond_quartic=F_exact - F_quartic,
                quartic_term=a4 * QQ**2,
                note=("the ordered state of this member is not near Q = 0: the word for V of (E1) holds for the "
                      "expansion about Q = 0 at fourth order, not at the state; the orders beyond the fourth there are "
                      "of the size printed (beyond_quartic)"))


def landau_numeric(grid, lam):
    """the numerical side: the moments <X^2>, <X^3>, <X^4> by the frozen grid's quadrature (isotropic weight)"""
    c = grid.components(lam)
    out = {}
    for name, L, n in (("m2", (1, -1, 0), 2), ("m3", (2, -1, -1), 3), ("m4", (1, -1, 0), 4)):
        X = L[0] * c["xx"] + L[1] * c["yy"] + L[2] * c["zz"]
        out[name] = float(c["w"] @ X**n)
    return out


# ============================================================================ the routes
def landau_step(grid, lam=None, t=None, U=None, n=20):
    """(Ha.landau_quartic): the built quartic (landau_expansion) against the closed form (landau_claimed), on the
    member's symbols (lam, t, U general) or on given numbers; the numerical side the quadrature's moments against the
    exact ones at random lam"""
    lam = sp.Symbol("lambda", positive=True) if lam is None else lam
    t = sp.Symbol("t", positive=True) if t is None else t
    U = sp.Symbol("U", positive=True) if U is None else U

    def sym():
        le = landau_expansion(lam, t, U)
        if le.get("rest"):
            raise CodeFault(le["rest"])
        cu = le["cumulants"]
        return sp.Matrix(le["coefficients"]), sp.Matrix(landau_claimed(cu["c2"], cu["c3"], cu["k4"], t, U))

    def num(rng):
        lv = round(float(rng.uniform(0.01, 0.33)), 6)
        g = landau_numeric(grid, lv)
        ex = iso_cumulants(sp.nsimplify(lv))["moments"]
        return (np.array([g["m2"], g["m3"], g["m4"]]), np.array([float(ex[k]) for k in ("m2", "m3", "m4")]))

    return dict(name="Hl.landau_quartic", kind="identity", sym=sym, num=num if grid is not None else None, n=n,
                scope="the mean-field potential about Q = 0 to fourth order, general lam, t, U (or the numbers given)")


def steps_Ha(c8_link_ok, threshold_ok, landau=None):
    lam, tt = sp.symbols("lambda t", positive=True)

    def thr_sym():
        th = sp.Symbol("theta", real=True)
        var = sp.integrate(sp.cos(2 * th) ** 2, (th, 0, 2 * sp.pi)) / (2 * sp.pi)
        return sp.solve(sp.Eq(1 - 2 * lam**2 / tt * var, 0), lam)[0], sp.sqrt(tt)

    def thr_num(rng):
        tv = rng.uniform(0.05, 0.3)
        return pinned_threshold(tv), math.sqrt(tv), 1.0

    return RD.check_steps([dict(name="Ha.c8", kind="computed", fn=lambda: dict(ok=bool(c8_link_ok))),
                           dict(name="Ha.free_item5", kind="link", rests_on=["Ha.c8"]),
                           dict(name="Ha.pinned_threshold", kind="identity", sym=thr_sym, num=thr_num, n=20,
                                rel=1e-10, scope="the linear threshold of the pinned minor order")] +
                          ([landau] if landau is not None else []))


def steps_Hb():
    lam, th = sp.Symbol("lambda", positive=True), sp.Symbol("theta", real=True)

    def inert_sym():
        R = sp.Matrix([[sp.cos(th), -sp.sin(th), 0], [sp.sin(th), sp.cos(th), 0], [0, 0, 1]])
        T = R * sp.diag(lam - sp.Rational(1, 3), -lam - sp.Rational(1, 3), sp.Rational(2, 3)) * R.T
        I = 2 * (2 * (T * T).trace() * sp.eye(3) - 3 * T * T)
        return I[2, 2], 8 * lam**2

    def inert_num(rng):
        lv, a = rng.uniform(0.01, 0.33), rng.uniform(-4, 4)
        c, s = math.cos(a), math.sin(a)
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        T = R @ np.diag([lv - 1 / 3, -lv - 1 / 3, 2 / 3]) @ R.T
        return float((2 * (2 * np.trace(T @ T) * np.eye(3) - 3 * T @ T))[2, 2]), 8 * lv * lv

    return RD.check_steps([
        dict(name="Hb.G8", kind="fact", fact="f5", hypotheses=(
            "the weight is Gaussian in the angular velocity with the positive-definite form I(T) of (G3), the charge "
            "linear in it; the integral leaves exp[(Phi:T + W^2 e_L I e_L / 2)/t]")),
        dict(name="Hb.pinned_inertia", kind="identity", sym=inert_sym, num=inert_num),
        dict(name="Hb.static_weight", kind="link", rests_on=["Hb.G8", "Hb.pinned_inertia"])])


def steps_Hc(derivs_ok, finite_ok, bound_ok, branches_ok, tilt_ok=True, family_ok=True, root_ok=True):
    return RD.check_steps([
        dict(name="Hc.G8", kind="fact", fact="f5", hypotheses=(
            "raw: the Gaussian over the three components with I(T) of (G3) positive definite; projected: the Gaussian over "
            "the one velocity about c, the two others carrying neither energy nor charge (an assumption of the reading)")),
        dict(name="Hc.invariance", kind="fact", fact="f6", hypotheses=(
            "with the director along e_L and Phi uniaxial about e_L, the weight (G8) is invariant under turns about e_L "
            "(r depends on (T^2)_LL or (c . e_L)^2 only), so <T> is uniaxial about e_L: the split stays zero")),
        dict(name="Hc.nematic_root", kind="computed", fn=lambda: dict(ok=bool(root_ok))),
        dict(name="Hc.derivatives", kind="computed", fn=lambda: dict(ok=bool(derivs_ok))),
        dict(name="Hc.finite_rates", kind="computed", fn=lambda: dict(ok=bool(finite_ok))),
        dict(name="Hc.curvature_bound", kind="computed", fn=lambda: dict(ok=bool(bound_ok))),
        dict(name="Hc.branches", kind="computed", fn=lambda: dict(ok=bool(branches_ok))),
        dict(name="Hc.tilt_curvature", kind="computed", fn=lambda: dict(ok=bool(tilt_ok))),
        dict(name="Hc.held_family", kind="computed", fn=lambda: dict(ok=bool(family_ok))),
        tilt_form_steps()])


def steps_Hd(dc_closed):
    return RD.check_steps([dict(name="Hd.Dc", kind="computed", fn=lambda: dict(ok=bool(dc_closed))),
                           dict(name="Hd.G7_Q", kind="link", rests_on=["Hd.Dc"])])


# ============================================================================ the part
def tilt_check(grid, lam, t, term, h_along, c, J, phis=(0.05, 0.025)):
    """section 16 point 2: the leading-order tilt curvature c J^2 checked against potential differences from the
    fixed-charge solver at a finite tilt and a charge above its resolution: A(J, phi) - A(J, 0) against (1/2) c J^2
    phi^2, the relative deviation within 10 (phi^2 + (J / <r>)^2) (the order expected)"""
    wt0 = Weight(grid, lam, t, term)
    A0 = fixed_charge(wt0, J, h_along)["A"]
    r0 = wt0.stats(np.array(h_along, float), 0.0)["J_over_W"]
    rows, ok = [], True
    for ph in phis:
        wt = Weight(grid, lam, t, term, e=(math.sin(ph), 0.0, math.cos(ph)))
        dA = fixed_charge(wt, J, h_along)["A"] - A0
        lead = 0.5 * c * J * J * ph * ph
        dev = abs(dA / lead - 1) if lead != 0 else math.inf
        bar = 10 * (ph * ph + (J / r0) ** 2)
        ok = ok and dev <= bar
        rows.append(dict(phi=ph, J=J, dA=dA, leading=lead, deviation=dev, bar=bar))
    return dict(ok=bool(ok), rows=rows)


def ladder_bound(wt, h, st0, dz, Wmin, Wtop, n):
    """the curvature bound of section 4. Amended (HELD H3 = "ladder", section 16 point 3): below the smallest rate W_min
    above the resolution bound, the value at zero rate and the derivative there with the remainder bounded by the
    reading at W_min; from W_min up to the rate of J = 1e-3 the minor curvature read directly on a ladder of n >= 12
    rates. As written ("as_written"): m_b^2(0) - |d| W_top^2 - |R(W_min)|, the one reading taken as the bound"""
    Ws = list(np.geomspace(Wmin, Wtop, n)) if Wtop > Wmin else []
    fr = finite_rates(wt, h, Ws)
    if not fr:
        return dict(positive=False, why="no finite rate above the resolution bound below the rate of J = 1e-3"), fr
    rem = fr[0]["mb2"] - st0["mb2"] - dz["d_mb2"] * Wmin**2
    res = 1e-10 * max(abs(st0["mb2"]), 1e-300)
    if RD.HELD["H3"] == "ladder":
        below = st0["mb2"] - abs(dz["d_mb2"]) * Wmin**2 - abs(rem)
        ladder = [x["mb2"] for x in fr]
        pos = bool(below > res and min(ladder) > res and len(fr) >= 12)
        return dict(positive=pos, reading="ladder", below_W_min=below, ladder_min=min(ladder), n=len(fr),
                    remainder_at_W_min=rem, resolution=res, W_min=Wmin, W_top=Wtop), fr
    lower = st0["mb2"] - abs(dz["d_mb2"]) * Wtop**2 - abs(rem)
    return dict(positive=bool(lower > res), reading="as written", lower=lower, remainder_at_W_min=rem,
                resolution=res, W_min=Wmin, W_top=Wtop), fr


def emf_free(grid, lam, P, MS=None, log=print):
    """E-mf, free axes, raw and projected: the static solution (checked against M5.71.1's nematic root), the derivatives
    at zero rate, the ladder and the bound, the branches at every charge of the law, the tilt coefficient and its check,
    the held family"""
    t = P["t"]
    out = {}
    for term in ("raw", "projected"):
        wt = Weight(grid, lam, t, term)
        h = wt.solve(np.array([1.0, 0.0]), 0.0)
        st0 = wt.stats(h, 0.0)
        root = None
        if MS is not None:
            root = float(MS.s_root_grid(MS.Grid(grid.n).ensemble(lam), t))
        dz = derivs_zero_rate(wt, h)
        Wmin = rate_bound(wt, P["res_bound"])
        Wtop = P["J_top"] / st0["J_over_W"]
        cb, fr = ladder_bound(wt, h, st0, dz, Wmin, Wtop, P["n_finite"])
        br = branches(grid, lam, t, term, P["law_Js"])
        tc, tinfo = tilt_coefficient(grid, lam, t, term, h, P["tilt_h"])
        rr = tinfo["r"]
        chk = tilt_check(grid, lam, t, term, h, tc, P["tilt_check_J"])
        fam = held_family(wt, P["family_q"], 1.0, h)
        out[term] = dict(static=dict(h=h.tolist(), s=st0["s"], mb2=st0["mb2"], split=st0["split"],
                                     J_over_W=st0["J_over_W"], frozen_root_s=root,
                                     root_agrees=None if root is None else bool(abs(root - st0["s"]) <= 1e-10)),
                         family=fam, derivs=dz, W_min=Wmin, W_top=Wtop, finite=fr, bound=cb, branches=br,
                         tilt_curvatures=[tc * J * J for J in P["law_Js"]],
                         tilt_scales=[abs(rr) / (2 * rr * rr) * J * J for J in P["law_Js"]],
                         tilt_res=[1e-7 * abs(rr) / (2 * rr * rr) * J * J for J in P["law_Js"]],
                         tilt_coefficient=dict(c=tc, **tinfo), tilt_check=chk)
    return out


def scored_numbers(free):
    """the E-mf numbers the words rest on, by name (for the grid half of C-8)"""
    out = {}
    for term, f in free.items():
        out[f"{term}.mb2"] = f["static"]["mb2"]
        out[f"{term}.s"] = f["static"]["s"]
        out[f"{term}.J_over_W"] = f["static"]["J_over_W"]
        out[f"{term}.d_mb2"] = f["derivs"]["d_mb2"]
        out[f"{term}.d_s"] = f["derivs"]["d_s"]
        for k in ("below_W_min", "ladder_min", "lower"):
            if k in f["bound"]:
                out[f"{term}.bound.{k}"] = f["bound"][k]
        for r in f["branches"]["rows"]:
            out[f"{term}.branch_difference.{r['J']:.3e}"] = (r["difference"], abs(r["leading"]))
        out[f"{term}.tilt_c"] = f["tilt_coefficient"]["c"]
        for i, x in enumerate(f["family"]["family"]):
            out[f"{term}.family.KE.{i}"] = x["KE"]
    return out


def grid_half(n0_vals, n1_vals, guard_resolution=0.0):
    """section 10, C-8: every scored number changes from the first grid to the second by at most a tenth of its printed
    digit; the printed digit is the eighth significant digit of the number's scale (a choice of the code)"""
    rows, ok = [], True
    for k, v0 in n0_vals.items():
        v1 = n1_vals.get(k)
        if v1 is None:
            ok = False
            rows.append(dict(name=k, missing=True))
            continue
        # a number may come with its scale (a quantity of order J^2: its leading form); the printed digit is the
        # eighth significant digit of that scale (of the number itself otherwise); no absolute floor
        sc = abs(v0[1]) if isinstance(v0, tuple) else abs(v0)
        v0 = v0[0] if isinstance(v0, tuple) else v0
        v1 = v1[0] if isinstance(v1, tuple) else v1
        if sc == 0:
            ok = False
            rows.append(dict(name=k, why="no scale"))
            continue
        bar = 0.1 * 10.0 ** (math.floor(math.log10(sc)) - 7)
        if guard_resolution > bar:   # a number solved where the guard acted carries that resolution
            bar = guard_resolution
        good = abs(v1 - v0) <= bar
        ok = ok and good
        rows.append(dict(name=k, first=v0, second=v1, change=abs(v1 - v0), bar=bar, ok=bool(good),
                         guard_resolution=guard_resolution or None))
    return dict(met=bool(ok), rows=rows)


def emf_records(lam, free, P):
    recs = []
    Js = list(P["law_Js"])
    for term in ("raw", "projected"):
        f = free[term]
        b1 = [dict(J=J, split=0.0, rigid_residual=0.0, scale=1.0, by="the invariance about e_L (f6)") for J in Js]
        law = dict(Js=Js, splits=[0.0] * len(Js), rates=[J / f["static"]["J_over_W"] for J in Js],
                   zero_needs_steps=True, zero_steps_closed=bool(f["bound"].get("positive")),
                   zero_steps=dict(invariance="f6", curvature_bound=f["bound"]))
        fam = f["family"]["family"]
        b3 = dict(split_at_J0=f["static"]["split"], scale=1.0, curvature=f["static"]["mb2"],
                  curvature_scale=2.0, by="m_b^2 of (E10) at the static solution (the static weight's variance)")
        rows_b = f["branches"]["rows"]
        g_on = None if any(r["tied"] for r in rows_b) else (not any(r["orth_lower"] for r in rows_b))
        b5 = dict(pinned=False, global_on_branch=g_on, tilt_curvatures=f["tilt_curvatures"],
                  tilt_scales=f["tilt_scales"], tilt_res=f["tilt_res"], global_state=rows_b,
                  needs_step="Hc.tilt_curvature")
        recs.append(dict(key=f"E-mf free|{term}|lam={lam}", member="E-mf", variant="E-mf free", term=term,
                         B1=dict(rows=b1), B2=dict(family=fam, needs_step="Hc.held_family"), B3=b3,
                         B4=dict(noether=True, least_energy_fixed_charge_rate_free=True), B5=b5, law=law,
                         printed=dict(derivs=f["derivs"], finite=f["finite"], bound=f["bound"],
                                      tilt_check=f["tilt_check"])))
    curv = pinned_curvature(lam, P["t"])
    fam = [dict(split=q, KE=0.5 * 8 * lam**2, I=q * q, Omega=1.0) for q in np.linspace(0.0, 2 * lam * 0.8, 7)]
    recs.append(dict(key=f"E-mf pinned|raw|lam={lam}", member="E-mf", variant="E-mf pinned", term="raw",
                     B1=dict(rows=[dict(J=J, split=0.0, rigid_residual=0.0, scale=1.0) for J in Js]),
                     B2=dict(family=fam), B3=dict(split_at_J0=pinned_order(lam, P["t"]), scale=2 * lam, curvature=curv,
                                                  curvature_scale=1.0),
                     B4=dict(noether=True, least_energy_fixed_charge_rate_free=True),
                     B5=dict(pinned=True, constrained_least_on_branch=True),
                     law=dict(Js=Js, splits=[0.0] * len(Js), rates=[J / (8 * lam**2) for J in Js],
                              zero_needs_steps=True, zero_steps_closed=bool(curv > 0)),
                     printed=dict(curvature=curv, global_state=("within the pin r = 8 lam^2 at every phase, so the "
                                                                "weight at every rate is the static one: every state "
                                                                "within the pin is on the branch"))))
    return recs


def part_Emf(MS, P=PLAN_MF, log=print, dc_closed=True, c8_ok=True, member=None, reader_order=4):
    GUARD_EVENTS.clear()
    out = dict(conditions=[], routes={}, printed={})
    grids = {n: FullGrid(MS, n) for n in P["grids"]}
    g0 = grids[P["grids"][0]]
    oks = dict(d=True, f=True, b=True, br=True, tilt=True, fam=True, root=True)
    halves = []
    mb2_all = []
    for lam in P["lams"]:
        log(f"E-mf: lam = {lam}")
        free = emf_free(g0, lam, P, MS, log)
        for term in ("raw", "projected"):
            f = free[term]
            oks["d"] &= abs(f["derivs"]["d_split"]) <= 1e-12
            oks["f"] &= bool(f["finite"])
            oks["b"] &= bool(f["bound"].get("positive"))
            oks["br"] &= len(f["branches"]["rows"]) == len(P["law_Js"])
            oks["tilt"] &= bool(f["tilt_check"]["ok"])
            oks["fam"] &= all(abs(x["split"] - q) <= 1e-12 for x, q in zip(f["family"]["family"], P["family_q"]))
            oks["root"] &= f["static"]["root_agrees"] is not False
            mb2_all.append(f["static"]["mb2"])
        out["conditions"] += emf_records(lam, free, P)
        out["printed"][f"lam={lam}"] = dict(free=free, pinned_order=pinned_order(lam, P["t"]))
        if len(P["grids"]) > 1:
            free1 = emf_free(grids[P["grids"][1]], lam, P, None, log)
            gres = max([e["step"] for e in GUARD_EVENTS] or [0.0])
            gh = grid_half(scored_numbers(free), scored_numbers(free1), guard_resolution=gres)
            halves.append(gh)
            out["printed"][f"lam={lam}"]["grid_change"] = gh
    out["guard_events"] = dict(acted=bool(GUARD_EVENTS), events=list(GUARD_EVENTS),
                               rule=("section 11: where a Newton loop of the field would have raised, the iterate of "
                                     "the smallest step is returned when that step is at most 1e-12 (1 + |h|) and the "
                                     "last 10 steps stay at that level; the numbers then carry that resolution"))
    out["control_parts"] = {"C-8": dict(met=bool(halves) and all(h["met"] for h in halves),
                                        what="every scored number of E-mf from the first grid to the second, within a "
                                             "tenth of its printed digit")}
    land_nums = P.get("landau_numbers")   # the selftest's own numbers (lam, t, U); None: the member's symbols
    out["routes"]["Ha"] = steps_Ha(c8_ok, True)
    out["routes"]["Hl"] = RD.check_steps([landau_step(g0, *(land_nums or (None, None, None)),
                                                      n=P.get("landau_points", 20))])
    # the state is not near Q = 0: at each lam the exact potential at the static state against the quartic there
    at_state = {}
    for lam in P["lams"]:
        Un = 1.0
        le = landau_expansion(sp.nsimplify(lam), sp.nsimplify(P["t"]), sp.Integer(1))
        at_state[f"lam={lam}"] = dict(landau_at_state(g0, lam, P["t"], Un, le["coefficients"]),
                                      units="U = 1 (the potential per unit U)")
    out["routes"]["Hb"] = steps_Hb()
    out["routes"]["Hc"] = steps_Hc(oks["d"], oks["f"], oks["b"], oks["br"], oks["tilt"], oks["fam"], oks["root"])
    out["routes"]["Hd"] = steps_Hd(dc_closed)
    out["terms"] = terms_Emf(member=member, reader_order=reader_order, potential_varies=any(abs(m) > 0 for m in mb2_all),
                             landau_args=land_nums, at_state=at_state)
    out["tallies"] = tallies_Emf(P["lams"])
    return out


def terms_Emf(member=None, reader_order=4, potential_varies=True, landau_args=None, at_state=None, **alter):
    """E-mf's expansion BUILT from its energy: the pair coupling -K sum Q_k : Q_l of the mean field (the same bond as
    (G4), with Q = <T>), its gradient coefficient by the bond's series and summation by parts, the structural readers
    on it; no kinetic energy of the order (its charge is the entities' own); the mean-field potential (printed beside
    V(E1); R-pot reads another invariant when that potential varies)"""
    K, a = sp.symbols("K a", positive=True)
    if landau_args is None:
        landau_args = (sp.Symbol("lambda", positive=True), sp.Symbol("t", positive=True), 6 * K)
    gc = ENT.gradient_coefficient(K, twice=alter.get("twice", False), bond=alter.get("bond"))
    energy = (member or (lambda: ENT.member_bonds(K, with_kinetic=False)[0]))()
    sr = ENT.structural_read(energy, reader_order)
    gco = gc["coefficient"]
    kin = alter.get("kin", 0)
    expr = (gco * a**2 if gco is not None else 0) * RD.IGRAD + kin * RD.IKIN
    nm = "member E-mf, the mean field at k_B T / U of the pair coupling (G4), U = 6K"
    ns_g = None if (gco is not None and gc["a1_total_derivative"]) else "the bond's series does not reduce to I_grad"
    mixed, vg = bool(sr["mixed"]), bool(sr["velocity_gradient"])
    return [RD.term_record("E-mf", "R-can", expr, 0, claims=("E",), order="exact",
                           names=nm + "; the charge is the entities' own, no (1/2) tr Qdot^2 for the order"),
            RD.term_record("E-mf", "gradient", expr, K * a**2, claims=("E", "Hd"), order="a^2", not_shown=ns_g,
                           names=nm + "; (G7) with Q = <T> in place of T"),
            RD.term_record("E-mf", "R-curv", expr, 0, claims=("E", "Hd", "Dc", "R-curv on E"), order="every order",
                           names=nm + "; the structural step on the mean field's own pair energy",
                           structural_absent=not mixed,
                           not_shown="a product of derivatives along two directions found" if mixed else None),
            RD.term_record("E-mf", "R-kin", expr, 0, claims=("E", "R-kin on E"), order="every order", names=nm,
                           not_shown="a velocity with a gradient found" if vg else None),
            RD.term_record("E-mf", "R-pot", expr, 0, claims=("E",), order="exact", names=nm,
                           other_invariant=("the mean-field potential of (E10), (E11): zero static split, its "
                                            "coefficients functions of lam and k_B T / U") if potential_varies else None),
            _v_record(landau_args, at_state)]


def _v_record(landau_args, at_state):
    """V of (E1) on E-mf: the built quartic about Q = 0 against the three invariants of (E1), the claimed coefficients
    in closed form; the field's coefficients A, B, C carry no fixed sign (inputs), so only the identity is read"""
    lam, t, U = landau_args
    le = landau_expansion(lam, t, U)
    if le.get("rest"):
        rec = RD.term_record("E-mf", "V(E1)", 0, (0, 0, 0), claims=("E", "Hl"), order="fourth, about Q = 0",
                             not_shown=None)
        rec["parts"][0]["other_invariant"] = le["rest"]
        return rec
    a2, a3, a4 = le["coefficients"]
    expr = a2 * RD.TQ2 + a3 * RD.TQ3 + a4 * RD.TQ2SQ
    cu = le["cumulants"]
    cl = landau_claimed(cu["c2"], cu["c3"], cu["k4"], t, U)
    rec = RD.term_record("E-mf", "V(E1)", expr, cl, claims=("E", "Hl"), order="fourth order in Q, about Q = 0",
                         names=("member E-mf, the mean-field potential of (E11) expanded about Q = 0 from the isotropic "
                                "averages of the entity's tensor; A = U(-1 + t/c2), B = U t c3/(2 c2^3), C = U t "
                                "(c3^2/(12 c2^5) - k4/(6 c2^4)), U = 6K, t = k_B T / U"),
                         field_sign=(None, None, None))
    rec["at_state"] = at_state
    rec["beside"] = ("at fourth order about Q = 0 every rotation-invariant potential of a symmetric traceless tensor has "
                     "the three invariants of (E1) (tr Q^4 = (tr Q^2)^2 / 2), so the word certifies the coefficients A, B, "
                     "C as functions of lam, K and k_B T / U, not the form; M5.71.1's relaxed quartic is an expansion "
                     "about the ordered state, another expansion")
    return rec


def tallies_Emf(lams):
    out = []
    for variant in ("E-mf pinned", "E-mf free"):
        for lam in lams:
            base = dict(claims=("E",), printed_when_no_law=dict(split="0 at every charge", rate="J / <r>",
                                                                field="split sqrt(J / 2 W_c), rate W_c"))
            out.append(dict(base, key=f"{variant}|review|lam={lam}", law_from=f"{variant}|raw|lam={lam}",
                            inputs=dict(A=dict(term="E-mf|V(E1)"), B=dict(term="E-mf|V(E1)"), C=dict(term="E-mf|V(E1)"),
                                        kinetic_normalization=dict(term="E-mf|R-can"),
                                        gradient_stiffness=dict(term="E-mf|gradient")),
                            groups=[dict(inputs=["A", "B", "C"], member_numbers=["lam", "K", "k_B T / U"],
                                         relation="A, B, C as functions of lam, K and k_B T / U, three for three"),
                                    dict(inputs=["gradient_stiffness"], member_numbers=["K", "a"],
                                         relation="stiffness = K a^2")]))
            out.append(dict(base, key=f"{variant}|record|lam={lam}", law_from=f"{variant}|raw|lam={lam}",
                            inputs=dict(w=dict(term="E-mf|R-pot"), c2=dict(term="E-mf|R-curv"),
                                        delta=dict(term="E-mf|R-pot"), g=dict(term=None), g_sign=dict(term=None)),
                            groups=[], printed=dict(own_static_split="0")))
    return out


# ============================================================================ selftest (constants of its own)
def selftest():
    res = []
    MS = RD.load_frozen("m5_71_1_maier_saupe.py")
    t, lam = 0.2, 0.18
    g = FullGrid(MS, 24)
    res.append(_ok("the rebuilt frames reproduce the frozen grid's Az and Ad bit for bit", g.same))
    # the isotropic moment (M5.71.1's C-11 (a)) through this weight's arrays
    wt = Weight(g, lam, t)
    p, _ = wt.probs(np.zeros(2), 0.0)
    res.append(_ok("isotropic <(T_xx - T_yy)^2> = 0.4 T:T (1e-12)",
                   abs(float(p @ wt.tq**2) - 0.4 * (2 / 3 + 2 * lam**2)) <= 1e-12))
    # C-19 on its own constants: the derivative at zero rate against the closed form; J/W at zero rate; the failing inputs
    c = g.components(lam)
    dz = None
    pz, _ = wt.probs(np.zeros(2), 0.0)
    X = c["T2ee"]
    cov = float(pz @ ((X - pz @ X) * (wt.r - pz @ wt.r)))
    cf = closed_form_c19(lam)
    res.append(_ok("C-19 form: d<(T^2)_LL>/dW^2 at 0 equals -3 Var_iso / t (1e-10); J/W = (4 + 12 lam^2)/3",
                   abs(cov / (2 * t) - float(cf["coef"]) / t) <= 1e-10 * abs(float(cf["coef"]) / t)
                   and abs(float(pz @ wt.r) - float(cf["J_over_W"])) <= 1e-12,
                   f"{cov / (2 * t):.15f} {float(cf['coef']) / t:.15f}"))
    fd = fd_derivative(wt, np.zeros(2), X)
    res.append(_ok("C-19 failing: the finite difference at W^2 = 1e-20 has no digit of the derivative",
                   abs(fd - cov / (2 * t)) > 1e-2 * abs(cov / (2 * t)), f"{fd:.3e}"))
    # the derivatives at zero rate against a finite difference above the bound (nematic solution of its own)
    lam2, t2 = 0.15, 0.1
    wt2 = Weight(g, lam2, t2)
    h = wt2.solve(np.array([1.0, 0.0]), 0.0)
    dz = derivs_zero_rate(wt2, h)
    W = math.sqrt(2e-4 * 2 * t2 / wt2.rmax)
    h1 = wt2.solve(h, W)
    st0, st1 = wt2.stats(h, 0.0), wt2.stats(h1, W)
    fdm = (st1["mb2"] - st0["mb2"]) / W**2
    fds = (st1["s"] - st0["s"]) / W**2
    res.append(_ok("derivatives at zero rate (with the field's response) against a difference above the bound (1e-3)",
                   abs(fdm / dz["d_mb2"] - 1) <= 1e-3 and abs(fds / dz["d_s"] - 1) <= 1e-3 and abs(dz["d_split"]) <= 1e-13,
                   f"mb2 {dz['d_mb2']:.6e} {fdm:.6e}; s {dz['d_s']:.6e} {fds:.6e}"))
    # the fixed-charge solver returns the rates
    Ws = (0.1, 0.25)
    back = []
    for Wv in Ws:
        hh = wt2.solve(h, Wv)
        J = Wv * wt2.stats(hh, Wv)["J_over_W"]
        back.append(fixed_charge(wt2, J, h)["W"])
    res.append(_ok("fixed-charge solver: the charge at a rate returns that rate (1e-12)",
                   all(abs(b - a) <= 1e-12 * a for a, b in zip(Ws, back)), str(back)))
    # the potential's derivative in W is -J (the Legendre pair)
    Wv, dW = 0.2, 1e-5
    Gp = potential(wt2, wt2.solve(h, Wv + dW), Wv + dW)[0]
    Gm = potential(wt2, wt2.solve(h, Wv - dW), Wv - dW)[0]
    hh = wt2.solve(h, Wv)
    res.append(_ok("dG/dW = -J at the self-consistent field (1e-6)",
                   abs((Gp - Gm) / (2 * dW) + Wv * wt2.stats(hh, Wv)["J_over_W"]) <= 1e-6))
    # lam_c on its own constants, two grids; the coupling of the other normalization moves it
    lc1 = lambda_c(FullGrid(MS, 24), 0.11, 0.15)
    lc2 = lambda_c(FullGrid(MS, 32), 0.11, 0.15)
    lcf = lambda_c(FullGrid(MS, 24), 0.11, 0.05, coupling=1.5)
    res.append(_ok("lam_c at t = 0.11 stable between grids 24 and 32 (1e-9); the other coupling moves it",
                   abs(lc1 - lc2) <= 1e-9 and abs(lcf - lc1) > 1e-3, f"{lc1:.10f} {lc2:.10f} {lcf:.6f}"))
    # C-18 on its own t
    th = pinned_threshold(0.2)
    thf = pinned_threshold(0.2, factor=1.0)
    res.append(_ok("pinned threshold sqrt(t) at t = 0.2 (1e-10); factor 1 moves it to sqrt(2t)",
                   abs(th - math.sqrt(0.2)) <= 1e-10 and abs(thf - math.sqrt(0.4)) <= 1e-10))
    res.append(_ok("pinned order: zero below, nonzero above (t = 0.2)",
                   abs(pinned_order(0.40, 0.2)) <= 1e-8 and pinned_order(0.50, 0.2) > 0.05))
    # C-9 on its own constants: the sampled full weight against the configurational form; the dropped term fails
    gC = FullGrid(MS, 32)
    ok9, okf = True, False
    for Wv in (0.2, 0.6):
        s = sample_full(lam, t, Wv, 200_000, 4141)
        cv = config_values(gC, lam, t, Wv)
        cd = config_values(gC, lam, t, Wv, drop_rate=True)
        z1 = abs(s["T2LL"][0] - cv["T2LL"]) / s["T2LL"][1]
        z2 = abs(s["J_over_W"][0] - cv["J_over_W"]) / s["J_over_W"][1]
        ok9 = ok9 and z1 <= 5 and z2 <= 5
        okf = okf or abs(s["T2LL"][0] - cd["T2LL"]) / s["T2LL"][1] > 5
    sp_ = sample_full(lam, t, 0.6, 200_000, 4142, term="projected")
    cvp = config_values(gC, lam, t, 0.6, term="projected")
    zp = abs(sp_["J_over_W"][0] - cvp["J_over_W"]) / sp_["J_over_W"][1]
    res.append(_ok("C-9 form: sampled full weight within 5 SE of (G8), raw and projected; the dropped term fails",
                   ok9 and okf and zp <= 5, f"proj z {zp:.2f}"))
    # the branches and the tilt on its own constants (a quick read): raw favors the orthogonal director
    b = branches(g, 0.15, 0.1, "raw", (1e-2,))
    bp = branches(g, 0.15, 0.1, "projected", (1e-2,))
    res.append(_ok("branches on its own constants: raw orthogonal lower, projected along lower",
                   b["rows"][0]["orth_lower"] and not bp["rows"][0]["orth_lower"],
                   f"{b['rows'][0]['difference']:.3e} {bp['rows'][0]['difference']:.3e}"))
    # the free part on constants of its own (t = 0.11, lam = 0.15, grids 24 and 32), under both readings of H3
    Pown = dict(PLAN_MF, t=0.11, lams=(0.15,), grids=(24, 32), law_Js=(1e-6, 1e-4, 1e-3))
    keep = RD.HELD["H3"]
    try:
        out = {}
        for h3 in ("ladder", "as_written"):
            RD.HELD["H3"] = h3
            out[h3] = emf_free(FullGrid(MS, 24), 0.15, Pown, MS)
    finally:
        RD.HELD["H3"] = keep
    fl, fa = out["ladder"]["projected"], out["as_written"]["projected"]
    gh = grid_half(scored_numbers(emf_free(FullGrid(MS, 48), 0.15, Pown)), scored_numbers(emf_free(FullGrid(MS, 64), 0.15, Pown)))
    res.append(_ok("E-mf free on its own constants: a ladder of 12 rates, the bound positive under both readings, the "
                   "tilt checked against the solver's differences, M5.71.1's nematic root, the grid half met",
                   fl["bound"]["n"] == 12 and fl["bound"]["positive"] and fa["bound"]["positive"]
                   and fl["tilt_check"]["ok"] and out["ladder"]["raw"]["tilt_check"]["ok"]
                   and fl["static"]["root_agrees"] and gh["met"],
                   f"{fl['tilt_check']['rows'][0]['deviation']:.2e} {sum(not r['ok'] for r in gh['rows'])} grid misses"))
    bad = dict(fl, tilt_coefficient=dict(fl["tilt_coefficient"]))
    chk_bad = tilt_check(FullGrid(MS, 24), 0.15, 0.11, "projected", fl["static"]["h"], 3 * fl["tilt_coefficient"]["c"],
                         Pown["tilt_check_J"])
    res.append(_ok("the tilt check fails on a wrong coefficient (3 times)", not chk_bad["ok"]))
    # the guard: a stalled history returns the iterate of the smallest step; a history that does not converge raises;
    # a converging solve does not reach it
    GUARD_EVENTS.clear()
    its = [np.array([0.35 + 1e-15 * k, 0.0]) for k in range(500)]
    stall = [1e-3 / 4**k for k in range(8)] + [1.7e-15] * 492
    hk = stall_guard(stall, its, "toy stall")
    try:
        stall_guard([1e-3] * 500, its, "toy drift: no convergence")
        raised = False
    except CodeFault:
        raised = True
    n_ev = len(GUARD_EVENTS)
    GUARD_EVENTS.clear()
    Weight(g, 0.15, 0.1).solve(np.array([1.0, 0.0]), 0.0)
    res.append(_ok("guard: a stall at 1.7e-15 returns its smallest-step iterate (recorded); a drift raises; a converging "
                   "solve does not reach it", n_ev == 1 and np.allclose(hk, its[8]) and raised and not GUARD_EVENTS))
    # section 17 on its own constants (t = 0.11, lam = 0.15, grid 48): the charge part from the changes against the
    # solver's old difference (to the old value's resolution, 1e-15 |G(0)| times a few) and against the static-field
    # form at small charge (to relative order (J / <r>)^2)
    g48 = FullGrid(MS, 48)
    ok17, rows17 = True, []
    for term in ("raw", "projected"):
        wt = Weight(g48, 0.15, 0.11, term)
        for start in ((1.0, 0.0), (-0.5, 1.5)):
            h0 = wt.solve(np.array(start), 0.0)
            G0 = potential(wt, h0, 0.0)[0]
            r0 = wt.stats(h0, 0.0)["J_over_W"]
            for J in (1e-4, 1e-3, 1e-2):
                old_ = fixed_charge(wt, J, h0)["A"] - G0
                new_ = changes_charge_part(wt, J, h0)[0]
                stat = fixed_field_charge_part(wt, J, h0)[0]
                res_old = 1e-14 * abs(G0)
                a1 = abs(new_ - old_) <= max(res_old, 1e-12 * abs(new_))
                a2 = abs(new_ / stat - 1) <= 10 * (J / r0) ** 2
                ok17 = ok17 and a1 and a2
                rows17.append((term, start[1], J, abs(new_ - old_), abs(new_ / stat - 1)))
    res.append(_ok("section 17: the changes form agrees with the solver's difference to its resolution and with the "
                   "static-field form to (J / <r>)^2", ok17, str([("%.0e" % r[3], "%.0e" % r[4]) for r in rows17[:6]])))
    tc, ti = tilt_coefficient(g48, 0.15, 0.11, "raw", Weight(g48, 0.15, 0.11, "raw").solve(np.array([1.0, 0.0]), 0.0))
    st_tf = RD.check_steps([tilt_form_steps()])
    res.append(_ok("the tilt form identity checked; M_xz vanishes", st_tf["all_checked"] and abs(ti["M_xz"]) <= 1e-12,
                   f"M_xz {ti['M_xz']:.1e}, c {tc:.6f}"))
    for nm, st in (("Hb", steps_Hb()), ("Ha", steps_Ha(True, True))):
        res.append(_ok(f"route ({nm}) steps checked", st["all_checked"], str(st["not_closed"])))
    print(f"meanfield selftest: {sum(res)} of {len(res)} passed", flush=True)
    return all(res)


def measure_costs():
    MS = RD.load_frozen("m5_71_1_maier_saupe.py")
    out = {}
    for n in (56, 80):
        t0 = time.time()
        g = FullGrid(MS, n)
        out[f"grid{n}_build_s"] = time.time() - t0
        wt = Weight(g, 0.18, 0.2)
        t0 = time.time()
        h = wt.solve(np.array([1.0, 0.0]), 0.0)
        out[f"grid{n}_solve_s"] = time.time() - t0
        t0 = time.time()
        fixed_charge(wt, 1e-4, h)
        out[f"grid{n}_fixed_charge_s"] = time.time() - t0
    t0 = time.time()
    sample_full(0.18, 0.2, 0.3, 1_000_000, 5)
    out["sample_1e6_s"] = time.time() - t0
    RD.write_json(RD.KDIR / "timing" / "cost_meanfield.json", out)
    print(out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--cost", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if a.cost:
        measure_costs()
        return
    ap.print_help()


if __name__ == "__main__":
    main()
