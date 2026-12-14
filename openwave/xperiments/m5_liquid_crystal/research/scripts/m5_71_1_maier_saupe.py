"""M5.71.1, item 5 (m5_71_1_task_details.md, TASK PLANNING section 6): the shape of the entities sets the minor
stiffness and the sign of the relaxed quartic, in Maier-Saupe theory with biaxial entities. The orientation
quadrature (Euler angles ZYZ, Gauss-Legendre in cos(beta), uniform in alpha and gamma), its reduced second path, the
self-consistency, the curvature (E10), the Legendre transform (E11) on two paths, its Taylor coefficient (E12), the
anchor.

EQUATIONS FIRST
---------------
(E10) T(R) = R [ (e3 e3^T - I/3) + lam (e1 e1^T - e2 e2^T) ] R^T,  t = k_B T / U,
      f(Phi) = (1/2) Phi:Phi - t ln < exp(Phi:T / t) >,
      m_b^2 = 2 - (1/t) < (T_xx - T_yy)^2 >_{Phi0},  Phi0 = s diag(-1/3, -1/3, 2/3),  s = (3/2) < T_zz >_{Phi0};
      Phi0:T / t = (s/t) T_zz;  lam_c(t) the zero of m_b^2.
(E11) Q = < T >_Lam,  F(Q) = -(1/2) Q:Q + t (Lam:Q - ln < exp(Lam:T) >),  Q = diag(-u/2 + q/2, -u/2 - q/2, u),
      Q:Q = (3/2) u^2 + (1/2) q^2;  in the coordinates conjugate to (u, q): Lam:T = L_u T_zz + L_q (T_xx - T_yy);
      F_eff(q) = min over u of F = F0 + F2 q^2 + F4 q^4 + O(q^6).
(E12) F4 = F_qqqq / 24 - F_uqq^2 / (8 F_uu),  Gamma_ij = (W^-1)_ij,  Gamma_ijk = -Gamma_ia Gamma_jb Gamma_kc W_abc,
      Gamma_ijkl = Gamma_ia Gamma_jb Gamma_kc Gamma_ld (-W_abcd + W_abe Gamma_ef W_fcd + W_ace Gamma_ef W_fbd
                   + W_ade Gamma_ef W_fbc),  W = ln < exp(Lam:T) >,  F = -(1/2) Q:Q + t Gamma.
      The anchor: rods (lam = 0), t_NI where f(Phi0) = f(0) = 0, S_NI = s there; the P2 normalization: 3/2 t_NI.
      The reduced path: <.>_alpha of (T_xx - T_yy)^2 = (1/2)[(T'_xx - T'_yy)^2 + (2 T'_xy)^2] for T' rotated by beta,
      gamma only; Z = (1/2) int_{-1}^{1} exp(h (x^2 - 1/3)) I0(h lam (1 - x^2)) dx,  h = s/t.

EQUATION-TO-CODE MAP
--------------------
    (E10) the grid quadrature                          Grid, Grid.ensemble, avg_moments
    (E10) s, m_b^2, lam_c on the grid (path 1)        s_root_grid, mb2_grid, lambda_c_grid
    (E10) the reduced path (path 2)                    Z1d, N1d, M2d, s_root_red, mb2_red, lambda_c_red
    (E11) path A (inversion, u relaxed, fits)          Ensemble.stats, invert, F_of, relax_u, pathA
    (E12) path B (cumulants at the uniaxial point)     pathB (drop: the failing input of C-12)
    the anchor, two paths                              anchor_grid, anchor_red
    C-11 (a), (b), (d); C-12 (a), (b)                  c11a, c11b, c11d, p5_toy, c12a, c12b
    item 5                                             item5

MODES
-----
    python3 -I m5_71_1_maier_saupe.py --selftest all|quad|legendre|numbers|cost
    (the item and the controls run only from the driver m5_71_1_run.py)
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import sys  # noqa: E402
import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
KDIR = HERE.parent if HERE.name == "scripts_frozen" else HERE.parent / "checkpoints" / "m5_71_1" / "run"


def own_dirs():
    cache = KDIR / "cache"
    (cache / "tmp").mkdir(parents=True, exist_ok=True)
    sys.dont_write_bytecode = True
    sys.pycache_prefix = str(cache / "pycache")
    os.environ["TMPDIR"] = str(cache / "tmp")
    tempfile.tempdir = str(cache / "tmp")


own_dirs()

import argparse  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
from scipy import integrate, special  # noqa: E402
from scipy.optimize import brentq, minimize_scalar  # noqa: E402


class CodeFault(Exception):
    pass


def need_finite(x, name):
    if not np.all(np.isfinite(np.asarray(x, float))):
        raise CodeFault(f"{name}: not finite ({x!r})")
    return x


KU, KQ = 1.5, 0.5   # Q:Q = KU u^2 + KQ q^2 in the coordinates (u, q)


# ============================================================================ (E10) the grid
class Grid:
    """ZYZ Euler angles: Gauss-Legendre nodes in cos(beta), uniform nodes in alpha and gamma on [0, 2 pi), n each;
    the weights sum to one (the Haar average)"""

    def __init__(self, n):
        self.n = n
        x, w = np.polynomial.legendre.leggauss(n)
        ang = 2 * np.pi * np.arange(n) / n
        X, A, G = np.meshgrid(x, ang, ang, indexing="ij")
        W = np.broadcast_to(w[:, None, None], X.shape) / (2.0 * n * n)
        cb, sb = X.ravel(), np.sqrt(np.clip(1 - X.ravel() ** 2, 0, None))
        ca, sa = np.cos(A.ravel()), np.sin(A.ravel())
        cg, sg = np.cos(G.ravel()), np.sin(G.ravel())
        # M = Ry(beta) Rz(gamma); R = Rz(alpha) M
        Mx = np.stack([cb * cg, -cb * sg, sb], axis=1)
        My = np.stack([sg, cg, 0 * sg], axis=1)
        Mz = np.stack([-sb * cg, sb * sg, cb], axis=1)
        Rx = ca[:, None] * Mx - sa[:, None] * My
        Ry = sa[:, None] * Mx + ca[:, None] * My
        self.Az = Mz**2                 # T_zz = Az @ Tm
        self.Ad = Rx**2 - Ry**2         # T_xx - T_yy = Ad @ Tm
        self.w = W.ravel().copy()

    def ensemble(self, lam):
        Tm = np.array([lam - 1 / 3, -lam - 1 / 3, 2 / 3])
        return Ensemble(self.Az @ Tm, self.Ad @ Tm, self.w)


class Ensemble:
    """a weighted set of points (t_u, t_q) = (T_zz, T_xx - T_yy) (or a toy's points); averages under exp(L.t)"""

    def __init__(self, tu, tq, w):
        self.tu, self.tq, self.w = np.asarray(tu, float), np.asarray(tq, float), np.asarray(w, float)

    def _weights(self, L):
        arg = L[0] * self.tu + L[1] * self.tq
        mx = arg.max()
        e = self.w * np.exp(arg - mx)
        Z = e.sum()
        return e / Z, math.log(Z) + mx

    def mean_cov(self, L):
        p, W = self._weights(L)
        mu, mq = p @ self.tu, p @ self.tq
        du, dq = self.tu - mu, self.tq - mq
        C = np.array([[p @ (du * du), p @ (du * dq)], [p @ (du * dq), p @ (dq * dq)]])
        return W, np.array([mu, mq]), C

    def stats(self, L):
        """W, the means, and the cumulants of order 2, 3, 4"""
        p, W = self._weights(L)
        m = np.array([p @ self.tu, p @ self.tq])
        D = np.stack([self.tu - m[0], self.tq - m[1]], axis=1)
        C2 = np.einsum("n,ni,nj->ij", p, D, D)
        C3 = np.einsum("n,ni,nj,nk->ijk", p, D, D, D)
        M4 = np.einsum("n,ni,nj,nk,nl->ijkl", p, D, D, D, D)
        C4 = M4 - (np.einsum("ij,kl->ijkl", C2, C2) + np.einsum("ik,jl->ijkl", C2, C2)
                   + np.einsum("il,jk->ijkl", C2, C2))
        return W, m, C2, C3, C4

    def moment2_q(self, L):
        p, _ = self._weights(L)
        return p @ (self.tq * self.tq), p @ self.tq


def avg_moments(ens, h):
    """<T_zz>, <(T_xx - T_yy)^2>, <T_xx - T_yy> and ln Z under exp(h T_zz)"""
    p, W = ens._weights((h, 0.0))
    return p @ ens.tu, p @ (ens.tq * ens.tq), p @ ens.tq, W


# ============================================================================ (E10) path 1
def s_root_grid(ens, t):
    """the nematic root of s = (3/2) <T_zz>_{s/t}: the largest positive root (a scan from s = 1 down in steps of
    0.025 for the bracket, then Brent to 1e-15)"""
    g = lambda s: s - 1.5 * avg_moments(ens, s / t)[0]  # noqa: E731
    grid = np.linspace(1.0, 0.025, 40)
    prev = g(grid[0])
    for a, b in zip(grid[:-1], grid[1:]):
        cur = g(b)
        if prev * cur < 0:
            return brentq(g, b, a, xtol=1e-15, rtol=4 * np.finfo(float).eps, maxiter=200)
        prev = cur
    raise CodeFault(f"s_root_grid: no nematic root at t = {t}")


def mb2_grid(ens, t, s, coupling=1.0):
    """(E10) m_b^2 = 2 - (coupling / t) <(T_xx - T_yy)^2> under exp(coupling s T_zz / t); coupling 3/2 is the
    failing input of C-11 (d)"""
    m = avg_moments(ens, coupling * s / t)
    return 2 - coupling / t * m[1]


def lambda_c_grid(grid, t, lam_hi=1 / 3):
    """lam_c: the zero of m_b^2(lam) at t, Brent to 1e-10 from the first sign change on a step of 0.025"""
    def mb(lam):
        ens = grid.ensemble(lam)
        return mb2_grid(ens, t, s_root_grid(ens, t))
    lams = np.r_[np.arange(0.0, lam_hi, 0.025), lam_hi]
    prev = mb(lams[0])
    for a, b in zip(lams[:-1], lams[1:]):
        cur = mb(b)
        if prev > 0 >= cur:
            return brentq(mb, a, b, xtol=1e-10, rtol=4 * np.finfo(float).eps, maxiter=200)
        prev = cur
    raise CodeFault(f"lambda_c_grid: no zero of m_b^2 below 1/3 at t = {t}")


# ============================================================================ (E10) path 2 (the reduced path)
def Z1d(h, lam):
    f = lambda x: 0.5 * math.exp(h * (x * x - 1 / 3)) * special.i0(h * lam * (1 - x * x))  # noqa: E731
    return integrate.quad(f, -1, 1, epsabs=1e-15, epsrel=1e-13, limit=200)[0]


def N1d(h, lam):
    def f(x):
        k = h * lam * (1 - x * x)
        return 0.5 * math.exp(h * (x * x - 1 / 3)) * ((x * x - 1 / 3) * special.i0(k) + lam * (1 - x * x) * special.i1(k))
    return integrate.quad(f, -1, 1, epsabs=1e-15, epsrel=1e-13, limit=200)[0]


def _Tprime(beta, gamma, lam):
    cb, sb, cg, sg = math.cos(beta), math.sin(beta), math.cos(gamma), math.sin(gamma)
    Mx = (cb * cg, -cb * sg, sb)
    My = (sg, cg, 0.0)
    Mz = (-sb * cg, sb * sg, cb)
    Tm = (lam - 1 / 3, -lam - 1 / 3, 2 / 3)
    txx = sum(a * a * t for a, t in zip(Mx, Tm))
    tyy = sum(a * a * t for a, t in zip(My, Tm))
    txy = sum(a * b * t for a, b, t in zip(Mx, My, Tm))
    tzz = sum(a * a * t for a, t in zip(Mz, Tm))
    return txx, tyy, txy, tzz


def M2d(h, lam):
    """<(T_xx - T_yy)^2 exp(h T_zz)> with the alpha average in closed form, (beta, gamma) by adaptive quadrature"""
    def f(gamma, beta):
        txx, tyy, txy, tzz = _Tprime(beta, gamma, lam)
        return 0.5 * ((txx - tyy) ** 2 + 4 * txy * txy) * math.exp(h * tzz) * math.sin(beta) / (4 * math.pi)
    return integrate.dblquad(f, 0, math.pi, 0, 2 * math.pi, epsabs=1e-15, epsrel=1e-12)[0]


def Z2d(h, lam):
    def f(gamma, beta):
        return math.exp(h * _Tprime(beta, gamma, lam)[3]) * math.sin(beta) / (4 * math.pi)
    return integrate.dblquad(f, 0, math.pi, 0, 2 * math.pi, epsabs=1e-15, epsrel=1e-12)[0]


def s_root_red(lam, t, guess=None):
    """the nematic root on the one-dimensional forms: the largest positive root (a scan from s = 1 down in steps of
    0.025, then Brent to 1e-15); the guess is not used"""
    g = lambda s: s - 1.5 * N1d(s / t, lam) / Z1d(s / t, lam)  # noqa: E731
    grid = np.linspace(1.0, 0.025, 40)
    prev = g(grid[0])
    for a, b in zip(grid[:-1], grid[1:]):
        cur = g(b)
        if prev * cur < 0:
            return brentq(g, b, a, xtol=1e-15, rtol=4 * np.finfo(float).eps, maxiter=200)
        prev = cur
    raise CodeFault(f"s_root_red: no nematic root at t = {t}")


def mb2_red(lam, t, s):
    h = s / t
    return 2 - (1 / t) * M2d(h, lam) / Z1d(h, lam)


def lambda_c_red(t, lam_hi=1 / 3):
    """lam_c on the reduced path alone: its own nematic root, its own m_b^2, its own scan on a step of 0.025 for the
    bracket, Brent to 1e-10"""
    def mb(lam):
        return mb2_red(lam, t, s_root_red(lam, t))
    lams = np.r_[np.arange(0.0, lam_hi, 0.025), lam_hi]
    prev = mb(lams[0])
    for a, b in zip(lams[:-1], lams[1:]):
        cur = mb(b)
        if prev > 0 >= cur:
            return brentq(mb, a, b, xtol=1e-10, rtol=4 * np.finfo(float).eps, maxiter=200)
        prev = cur
    raise CodeFault(f"lambda_c_red: no zero of m_b^2 below 1/3 at t = {t}")


# ============================================================================ (E11), (E12)
def invert(ens, Q, L0):
    """Newton inversion of <(t_u, t_q)>_L = Q to 1e-14"""
    L = np.array(L0, float)
    for it in range(200):
        W, m, C = ens.mean_cov(L)
        st = np.linalg.solve(C, Q - m)
        L = L + st
        if np.max(np.abs(st)) <= 1e-14 * (1 + np.max(np.abs(L))):
            break
    else:
        raise CodeFault("invert: no convergence")
    W, m, C = ens.mean_cov(L)
    return L, W, C, float(np.max(np.abs(m - Q)))


def F_of(ens, t, u, q, L0, ku=KU, kq=KQ):
    """(E11) at (u, q): F = -(1/2) Q:Q + t (L.Q - W), with dF/du = -ku u + t L_u and d2F/du2 = -ku + t Gamma_uu"""
    Q = np.array([u, q])
    L, W, C, res = invert(ens, Q, L0)
    G = np.linalg.inv(C)
    F = -0.5 * (ku * u * u + kq * q * q) + t * (L @ Q - W)
    return F, -ku * u + t * L[0], -ku + t * G[0, 0], L, res


def relax_u(ens, t, q, u0, L0, ku=KU, kq=KQ):
    u, L = u0, np.array(L0, float)
    for it in range(100):
        F, Fu, Fuu, L, res = F_of(ens, t, u, q, L, ku, kq)
        st = Fu / Fuu
        u -= st
        if abs(st) <= 1e-15 * (1 + abs(u)):
            break
    F, Fu, Fuu, L, res = F_of(ens, t, u, q, L, ku, kq)
    return F, u, L, Fu, res


PATHA_WINDOWS = (0.003, 0.01, 0.03, 0.1)


def pathA(ens, t, u0, L0, ku=KU, kq=KQ, windows=PATHA_WINDOWS, npts=16):
    """path A: F_eff(q) on 16 points of (0, w] per window, u relaxed, F_eff - F_eff(0) fitted by q^2, q^4, q^6"""
    F0, uu, LL, _, _ = relax_u(ens, t, 0.0, u0, L0, ku, kq)
    out = {}
    worst_inv = 0.0
    for wdw in windows:
        qs = wdw * np.arange(1, npts + 1) / npts
        ys = []
        u, L = uu, LL
        for q in qs:
            F, u, L, Fu, res = relax_u(ens, t, q, u, L, ku, kq)
            worst_inv = max(worst_inv, res)
            ys.append(F - F0)
        A = np.stack([qs**2, qs**4, qs**6], axis=1)
        coef = np.linalg.lstsq(A, np.array(ys), rcond=None)[0]
        out[wdw] = dict(F2=float(coef[0]), F4=float(coef[1]), F6=float(coef[2]))
    return dict(windows=out, F0=float(F0), u0=float(uu), worst_inversion=worst_inv)


def pathB(ens, t, L0, ku=KU, kq=KQ, drop=False):
    """path B (E12) at the uniaxial point L0 = (L_u, 0); drop: the failing input, the three W Gamma W terms dropped"""
    W, m, C2, C3, C4 = ens.stats(np.array(L0, float))
    G2 = np.linalg.inv(C2)
    G3 = -np.einsum("ia,jb,kc,abc->ijk", G2, G2, G2, C3)
    X = np.einsum("abe,ef,fcd->abcd", C3, G2, C3)
    inner = -C4 if drop else -C4 + X + np.transpose(X, (0, 2, 1, 3)) + np.transpose(X, (0, 3, 2, 1))
    G4 = np.einsum("ia,jb,kc,ld,abcd->ijkl", G2, G2, G2, G2, inner)
    F_uu = -ku + t * G2[0, 0]
    F_qq = -kq + t * G2[1, 1]
    F_uqq = t * G3[0, 1, 1]
    F_qqqq = t * G4[1, 1, 1, 1]
    F4 = F_qqqq / 24 - F_uqq**2 / (8 * F_uu)
    return dict(F4=float(F4), F2=float(F_qq / 2), F_uu=float(F_uu), F_uqq=float(F_uqq), F_qqqq=float(F_qqqq),
                mean=m.tolist(), odd=float(abs(C2[0, 1]) + abs(C3[1, 1, 1]) + abs(C3[0, 0, 1])))


# ============================================================================ the anchor
def f_nematic_grid(ens, t):
    s = s_root_grid(ens, t)
    W = avg_moments(ens, s / t)[3]
    return s * s / 3 - t * W, s


ANCHOR_BRACKET = (0.140, 0.148)


def anchor_grid(grid, lam=0.0, bracket=ANCHOR_BRACKET):
    """rods: t_NI where f(Phi0) = 0 (Brent on t), S_NI = s there (the selftest alone passes another lam)"""
    ens = grid.ensemble(lam)
    tN = brentq(lambda t: f_nematic_grid(ens, t)[0], *bracket, xtol=1e-14, rtol=4 * np.finfo(float).eps)
    return dict(t_NI=tN, S_NI=f_nematic_grid(ens, tN)[1], t_NI_P2=1.5 * tN)


def anchor_red(lam=0.0, bracket=ANCHOR_BRACKET):
    """the anchor on the reduced path alone (its own root, the one-dimensional I0 form)"""
    def fn(t):
        s = s_root_red(lam, t)
        return s * s / 3 - t * math.log(Z1d(s / t, lam)), s
    tN = brentq(lambda t: fn(t)[0], *bracket, xtol=1e-14, rtol=4 * np.finfo(float).eps)
    return dict(t_NI=tN, S_NI=fn(tN)[1], t_NI_P2=1.5 * tN)


# ============================================================================ C-11, C-12 instruments
def c11a(n, lam):
    """the isotropic moment <(T_xx - T_yy)^2> = (2/5) T:T = 0.4 (2/3 + 2 lam^2)"""
    ens = Grid(n).ensemble(lam)
    v = avg_moments(ens, 0.0)[1]
    return dict(value=float(v), closed=0.4 * (2 / 3 + 2 * lam * lam), err=float(abs(v - 0.4 * (2 / 3 + 2 * lam * lam))))


def c11b(n, h, lam):
    """the grid and the reduced path on the weight exp(h T_zz): Z and <(T_xx - T_yy)^2>"""
    ens = Grid(n).ensemble(lam)
    tz, m2, md, W = avg_moments(ens, h)
    Zr, Z1 = Z2d(h, lam), Z1d(h, lam)
    Mr = M2d(h, lam)
    tz_r = N1d(h, lam) / Z1
    return dict(Z_grid=math.exp(W), Z_red=Zr, Z_1d=Z1, m2_grid=float(m2), m2_red=Mr / Z1, tzz_grid=float(tz),
                tzz_red=tz_r, err=max(abs(math.exp(W) - Z1), abs(Zr - Z1), abs(m2 - Mr / Z1), abs(tz - tz_r)))


def c11d(n, coupling=1.0, lam=0.0):
    """the isotropic spinodal from the curvature routine of m_b^2 at Phi = 0: t* = T:T / 5 (2/15 for rods)"""
    ens = Grid(n).ensemble(lam)
    tst = brentq(lambda t: mb2_grid(ens, t, 0.0, coupling), 0.05, 0.5, xtol=1e-15, rtol=4 * np.finfo(float).eps)
    closed = (2 * lam * lam + 2 / 3) / 5
    return dict(t_star=tst, closed=closed, err=abs(tst - closed))


def p5_toy(seed=3):
    """the toy ensemble of the plan's probe P5 (30 points in two dimensions, symmetric in q; F with U = 1, T = 0.25)"""
    rng = np.random.default_rng(seed)
    tu = rng.uniform(-1, 1, 15)
    tq = rng.uniform(0, 1, 15)
    ww = rng.uniform(0.5, 1.5, 15)
    return Ensemble(np.r_[tu, tu], np.r_[tq, -tq], np.r_[ww, ww] / (2 * ww.sum())), 1.0, 1.0, 0.25


def toy_uniaxial_point(ens, ku, kq, t, lo=-0.9, hi=0.9):
    """the toy's uniaxial point: the minimizer of F(u, 0) on [lo, hi], refined by Brent on dF/du within 0.05"""
    L0 = np.zeros(2)
    Fu = lambda u: F_of(ens, t, u, 0.0, L0, ku, kq)  # noqa: E731
    um = minimize_scalar(lambda u: Fu(u)[0], bounds=(lo, hi), method="bounded", options={"xatol": 1e-12}).x
    u0 = brentq(lambda u: Fu(u)[1], um - 0.05, um + 0.05, xtol=1e-15)
    L = F_of(ens, t, u0, 0.0, L0, ku, kq)[3]
    return u0, L


def c12a(ens, ku, kq, t, drop=False):
    """path A at the window 0.03 against path B (relative) on a toy ensemble"""
    u0, L = toy_uniaxial_point(ens, ku, kq, t)
    B = pathB(ens, t, L, ku, kq, drop=drop)
    A = pathA(ens, t, u0, L, ku, kq)
    rel = {w: abs(A["windows"][w]["F4"] / B["F4"] - 1) for w in PATHA_WINDOWS}
    return dict(F4_B=B["F4"], F4_A={w: A["windows"][w]["F4"] for w in PATHA_WINDOWS}, rel=rel, u0=u0)


def c12b(grid, lam, t):
    """near the isotropic point F = (-1/2 + 5t / (2 T:T)) Q:Q: path B's second derivatives at L = 0"""
    ens = grid.ensemble(lam)
    B = pathB(ens, t, (0.0, 0.0))
    TT = 2 * lam * lam + 2 / 3
    coef = -0.5 + 5 * t / (2 * TT)
    return dict(F_uu=B["F_uu"], F_uu_closed=2 * KU * coef, F_qq=2 * B["F2"], F_qq_closed=2 * KQ * coef,
                err=max(abs(B["F_uu"] - 2 * KU * coef), abs(2 * B["F2"] - 2 * KQ * coef)))


# ============================================================================ item 5
def c12d_bar(lam, F4B):
    """C-12 (d): 1e-3 relative or 1e-4 absolute, the larger; 2 percent for rods (the review's own stability)"""
    if lam == 0.0:
        return 0.02 * abs(F4B)
    return max(1e-3 * abs(F4B), 1e-4)


PLAN5 = dict(grids=(56, 80, 112), t5a=(0.10, 0.12, 0.13), refs5a=(0.297, 0.314, 0.320),
             lam5b=(0.0, 0.20, 0.25, 0.28, 0.30, 0.31), t5b=0.12, scored5b=((0.0, -45.9, -44.1, "-45"),
                                                                           (0.20, -0.195, -0.185, "-0.19")),
             four=(0.25, 0.28, 0.30, 0.31), anchor_lam=0.0, anchor_bracket=ANCHOR_BRACKET, extra_t=(0.14, 0.145),
             print_lam=0.31, lam_star_sides=(0.225, 0.235))


def item5_grid(n, P, log=print):
    """the deciding values on one grid: lam_c at the three t, path B's F4 at the scored lam, lam_*, the sign on the
    step-0.005 grid, the anchor"""
    grid = Grid(n)
    out = dict(n=n)
    lc = {}
    for t in P["t5a"]:
        lc[t] = lambda_c_grid(grid, t)
        need_finite(lc[t], f"lam_c at t = {t}")
        log(f"  n = {n}: lam_c(t = {t}) = {lc[t]:.10f}")
    out["lambda_c"] = {str(t): v for t, v in lc.items()}
    t5b = P["t5b"]

    def B_at(lam):
        ens = grid.ensemble(lam)
        s = s_root_grid(ens, t5b)
        return pathB(ens, t5b, (s / t5b, 0.0)), s
    out["F4"] = {}
    for lam in P["lam5b"]:
        b, s = B_at(lam)
        need_finite(b["F4"], f"F4 at lam = {lam}")
        out["F4"][str(lam)] = dict(F4=b["F4"], F2=b["F2"], s=s, odd=b["odd"])
    lcb = lc[t5b] if t5b in lc else lambda_c_grid(grid, t5b)
    curve = []
    lam = 0.0
    while lam < lcb:
        b, s = B_at(lam)
        curve.append(dict(lam=round(lam, 3), F4=b["F4"], F2=b["F2"], s=s))
        lam = round(lam + 0.005, 3)
    out["curve"] = curve
    sc = [i for i in range(1, len(curve)) if curve[i - 1]["F4"] < 0 <= curve[i]["F4"]]
    if sc:
        i = sc[0]
        lstar = brentq(lambda x: B_at(x)[0]["F4"], curve[i - 1]["lam"], curve[i]["lam"], xtol=1e-12)
    else:
        lstar = None
    out["lambda_star"] = lstar
    out["sign_changes"] = len(sc)
    out["sign_positive_between"] = bool(lstar is not None and all(c["F4"] > 0 for c in curve if lstar < c["lam"] < lcb))
    out["anchor"] = anchor_grid(grid, P["anchor_lam"], P["anchor_bracket"])
    out["lambda_c_t5b"] = lcb
    log(f"  n = {n}: lam_* = {lstar}, anchor {out['anchor']}")
    return out


def item5(log=print, P=None):
    """item 5 on the review's ensemble: the deciding values on 56^3, the convergence on 80^3 and 112^3 (C-11 (c)),
    the second path of 5a and of the anchor at the scored points, path A at the scored lam, C-12 (c), (d) (the
    selftest alone passes other temperatures, shapes and grids)"""
    P = PLAN5 if P is None else P
    r = {}
    for n in P["grids"]:
        log(f"item 5: grid {n}")
        r[n] = item5_grid(n, P, log=log)
    n0 = P["grids"][0]
    d = r[n0]
    t5b = P["t5b"]
    grid = Grid(n0)
    sec = {}
    for t in P["t5a"]:
        lam = d["lambda_c"][str(t)]
        ens = grid.ensemble(lam)
        s = s_root_grid(ens, t)
        tz, m2, md, W = avg_moments(ens, s / t)
        Z1 = Z1d(s / t, lam)
        tz_r = N1d(s / t, lam) / Z1
        m2_r = M2d(s / t, lam) / Z1
        lam_r = lambda_c_red(t)
        sec[str(t)] = dict(lambda_c_red=lam_r, diff_tz=abs(tz - tz_r), diff_m2=abs(m2 - m2_r),
                           diff_lnZ=abs(W - math.log(Z1)), mean_td=float(md))
        log(f"item 5: 5a second path t = {t}: lam_c {lam_r:.10f}, diffs {sec[str(t)]}")
    al = P["anchor_lam"]
    tN, sN = d["anchor"]["t_NI"], d["anchor"]["S_NI"]
    an_r = anchor_red(al, P["anchor_bracket"])
    ens0 = grid.ensemble(al)
    tz0, _, _, W0 = avg_moments(ens0, sN / tN)
    Z10 = Z1d(sN / tN, al)
    an_diff = dict(diff_tz=abs(tz0 - N1d(sN / tN, al) / Z10), diff_lnZ=abs(W0 - math.log(Z10)))
    pA = {}
    for lam in P["lam5b"]:
        ens = grid.ensemble(lam)
        s = d["F4"][str(lam)]["s"]
        A = pathA(ens, t5b, 2 * s / 3, (s / t5b, 0.0))
        B = d["F4"][str(lam)]["F4"]
        a03 = A["windows"][0.03]["F4"]
        gap = abs(a03 - B)
        bar = c12d_bar(lam, B)
        pA[str(lam)] = dict(windows={str(w): v["F4"] for w, v in A["windows"].items()}, gap_003=gap,
                            bar=bar, ok=bool(gap <= bar), worst_inversion=A["worst_inversion"])
        log(f"item 5: path A lam = {lam}: {pA[str(lam)]}")
    c12d = all(v["ok"] for v in pA.values())
    side = {}
    for lam in P["lam_star_sides"]:
        ens = grid.ensemble(lam)
        s_ = s_root_grid(ens, t5b)
        A = pathA(ens, t5b, 2 * s_ / 3, (s_ / t5b, 0.0))
        f4 = A["windows"][0.03]["F4"]
        side[str(lam)] = dict(F4_pathA_003=f4, sign="+" if f4 > 0 else "-")
    lcb = d["lambda_c_t5b"]
    ens = grid.ensemble(lcb)
    s = s_root_grid(ens, t5b)
    F2c = pathB(ens, t5b, (s / t5b, 0.0))["F2"]

    def F2_at(lam):
        e = grid.ensemble(lam)
        ss = s_root_grid(e, t5b)
        return pathB(e, t5b, (ss / t5b, 0.0))["F2"]
    z2 = brentq(F2_at, lcb - 0.01, lcb + 0.01, xtol=1e-12)
    c12c = dict(F2_at_lambda_c=F2c, zero_of_F2=z2, diff=abs(z2 - lcb),
                met=bool(abs(F2c) <= 1e-6 and abs(z2 - lcb) <= 1e-6))
    out = dict(item=5, params={k: v for k, v in P.items()}, grids={str(k): v for k, v in r.items()}, second_5a=sec,
               anchor_red=an_r, anchor_diff=an_diff, pathA=pA, c12c=c12c, c12d=dict(met=bool(c12d)),
               pathA_beside_lambda_star=side)
    conv = convergence_5(r, P)
    out["c11c"] = conv
    out["control_parts"] = {
        "C-11": [dict(part="item 5: (c) every scored number changes from 80^3 to 112^3 by at most a tenth of its bar",
                      met=bool(all(c["ok"] for c in conv)), detail=conv)],
        "C-12": [dict(part="item 5: (c) path B's F2 vanishes at 5a's lam_c within 1e-6 (t = 0.12)",
                      met=bool(c12c["met"]), detail=c12c)],
        "C-12d": [dict(part="item 5: (d) path A at the window 0.03 against path B at the six scored lam",
                       met=bool(c12d), detail={k: dict(gap=v["gap_003"], bar=v["bar"], ok=v["ok"])
                                                 for k, v in pA.items()})]}
    prints = {}
    for t in P["extra_t"]:
        try:
            prints[f"lambda_c_{t}"] = lambda_c_grid(grid, t)
        except CodeFault as exc:
            prints[f"lambda_c_{t}"] = str(exc)
    prints[f"16F4_at_{P['print_lam']}"] = 16 * d["F4"][str(P["print_lam"])]["F4"]
    curves = {}
    for t in P["t5a"]:
        e0 = grid.ensemble(0.0)
        m0 = mb2_grid(e0, t, s_root_grid(e0, t))
        row = []
        lam = 0.0
        while lam <= d["lambda_c"][str(t)]:
            e = grid.ensemble(lam)
            row.append((round(lam, 3), mb2_grid(e, t, s_root_grid(e, t)) / m0))
            lam = round(lam + 0.005, 3)
        curves[str(t)] = row
    prints["mb2_ratio"] = curves
    out["prints"] = prints
    out["numbers"] = item5_numbers(out, P)
    return out


BARS5 = {
    "5a.lambda_c": dict(kind="within", tol=0.0005),
    "5b.F4_smallest": dict(kind="interval", lo=0.045, hi=0.055, hi_open=True),
    "5b.F4_largest": dict(kind="interval", lo=0.0745, hi=0.0755, hi_open=True),
    "5b.lambda_star": dict(kind="interval", lo=0.225, hi=0.235, hi_open=True),
    "5b.sign": dict(kind="bool"),
    "5.t_NI": dict(kind="within", ref=0.146796, tol=0.0000005),
    "5.S_NI": dict(kind="within", ref=0.429, tol=0.0005),
}
AGREE5 = dict(averages=1e-11)  # C-11 (b)'s bar on the averages of the two paths at the grid's point


def _half(bar):
    if bar["kind"] == "within":
        return bar["tol"]
    if bar["kind"] == "interval":
        return (bar["hi"] - bar["lo"]) / 2
    return None


def convergence_5(r, P):
    """C-11 (c): every scored number of item 5 on the grids 80 and 112, the change against a tenth of its bar"""
    g80, g112 = r[P["grids"][1]], r[P["grids"][2]]
    rows = []

    def add(name, get, bar):
        try:
            a, b = get(g80), get(g112)
            ok = a is not None and b is not None and abs(a - b) <= _half(bar) / 10
            rows.append(dict(number=name, v80=a, v112=b, change=None if (a is None or b is None) else abs(a - b),
                             tenth_of_bar=_half(bar) / 10, ok=bool(ok)))
        except (TypeError, KeyError):
            rows.append(dict(number=name, ok=False, note="missing on a grid"))
    for t in P["t5a"]:
        add(f"5a.lambda_c_{t}", lambda g, t=t: g["lambda_c"][str(t)], BARS5["5a.lambda_c"])
    for lam, lo, hi, ref in P["scored5b"]:
        add(f"5b.F4_{lam}", lambda g, lam=lam: g["F4"][str(lam)]["F4"], dict(kind="interval", lo=lo, hi=hi))
    four = [str(x) for x in P["four"]]
    add("5b.F4_smallest", lambda g: min(g["F4"][k]["F4"] for k in four), BARS5["5b.F4_smallest"])
    add("5b.F4_largest", lambda g: max(g["F4"][k]["F4"] for k in four), BARS5["5b.F4_largest"])
    add("5b.lambda_star", lambda g: g["lambda_star"], BARS5["5b.lambda_star"])
    rows.append(dict(number="5b.sign", v80=g80["sign_positive_between"], v112=g112["sign_positive_between"],
                     ok=bool(g80["sign_positive_between"] == g112["sign_positive_between"])))
    add("5.t_NI", lambda g: g["anchor"]["t_NI"], BARS5["5.t_NI"])
    add("5.S_NI", lambda g: g["anchor"]["S_NI"], BARS5["5.S_NI"])
    return rows


def item5_numbers(o, P):
    g56 = o["grids"][str(P["grids"][0])]
    nums = []
    avg_rule = "C-11 (b)'s bar 1e-11 on the averages of the two paths at the grid's point; each path's own value " \
               "inside the bar; the two own values within a tenth of the bar (a choice of the code beyond the " \
               "plan's words, in the stricter direction, the rule of C-11 (c))"
    for t, ref in zip(P["t5a"], P["refs5a"]):
        k = str(t)
        sec = o["second_5a"][k]
        nums.append(dict(id=f"5a.lambda_c_{t}", item=5, what=f"lam_c at t = {t}", review=str(ref),
                         bar=dict(BARS5["5a.lambda_c"], ref=ref), deciding=g56["lambda_c"][k],
                         second=sec["lambda_c_red"], difference=g56["lambda_c"][k] - sec["lambda_c_red"],
                         agree=bool(sec["diff_tz"] <= AGREE5["averages"] and sec["diff_m2"] <= AGREE5["averages"]
                                    and abs(g56["lambda_c"][k] - sec["lambda_c_red"])
                                    <= BARS5["5a.lambda_c"]["tol"] / 10),
                         agree_rule=avg_rule, both_paths=True, guards=["C-11"], valid_deciding=True))
    pA = o["pathA"]
    c12d_rule = ("C-12 (d): path A at the window 0.03 within 1e-3 relative or 1e-4 absolute of path B, the larger "
                 "(2 percent for rods)")

    def rec5b(id_, what, review, bar, dec, sec, agree):
        return dict(id=id_, item=5, what=what, review=review, bar=bar, deciding=dec, second=sec, agree=agree,
                    agree_rule=c12d_rule, exception="5b", both_paths=False, guards=["C-11", "C-12"],
                    valid_deciding=True)
    for lam, lo, hi, ref in P["scored5b"]:
        k = str(lam)
        nums.append(rec5b(f"5b.F4_{lam}", f"F4 at lam = {lam}, t = {P['t5b']}", ref,
                          dict(kind="interval", lo=lo, hi=hi, hi_open=False), g56["F4"][k]["F4"],
                          pA[k]["windows"]["0.03"], pA[k]["ok"]))
    four = [str(x) for x in P["four"]]
    vals = [g56["F4"][k]["F4"] for k in four]
    valsA = [pA[k]["windows"]["0.03"] for k in four]
    okA = all(pA[k]["ok"] for k in four)
    nums.append(rec5b("5b.F4_smallest", f"the smallest F4 at {', '.join(four)}", "+0.05", BARS5["5b.F4_smallest"],
                      min(vals), min(valsA), okA))
    nums.append(rec5b("5b.F4_largest", f"the largest F4 at {', '.join(four)}", "+0.075", BARS5["5b.F4_largest"],
                      max(vals), max(valsA), okA))
    second_is_d = ("read on path B (section 6: Brent on path B's F4); its second path is C-12 (d) at the six scored "
                   "values of lam (section 8's 5b clause)")
    nums.append(dict(id="5b.lambda_star", item=5, what="lam_*", review="0.23", bar=BARS5["5b.lambda_star"],
                     deciding=g56["lambda_star"], second=None, single_path=second_is_d, exception="5b",
                     both_paths=False, guards=["C-11", "C-12"], valid_deciding=True))
    nums.append(dict(id="5b.sign", item=5, what="F4 positive on the step-0.005 grid between lam_* and lam_c",
                     review="positive", bar=BARS5["5b.sign"], deciding_ok=bool(g56["sign_positive_between"]),
                     second_ok=None, single_path=second_is_d, exception="5b", both_paths=False,
                     guards=["C-11", "C-12"], valid_deciding=True))
    an, ar, ad = g56["anchor"], o["anchor_red"], o["anchor_diff"]
    agree_an = bool(ad["diff_tz"] <= AGREE5["averages"] and ad["diff_lnZ"] <= AGREE5["averages"])
    for key, what, rev in (("t_NI", "t_NI in the review's own normalization", "0.146796"), ("S_NI", "S_NI", "0.429")):
        own = abs(an[key] - ar[key]) <= BARS5[f"5.{key}"]["tol"] / 10
        nums.append(dict(id=f"5.{key}", item=5, what=what, review=rev, bar=BARS5[f"5.{key}"], deciding=an[key],
                         second=ar[key], difference=an[key] - ar[key], agree=bool(agree_an and own),
                         agree_rule=avg_rule, both_paths=True, guards=["C-11"], valid_deciding=True))
    return nums


# ============================================================================ selftests (inputs of their own)
def _ok(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {detail}")
    return bool(cond)


def selftest_quad():
    res = []
    for n in (24, 40):
        a = c11a(n, 0.23)
        res.append(_ok(f"isotropic moment on {n}^3 within 1e-12", a["err"] <= 1e-12, f"{a['err']:.1e}"))
    b = c11b(40, 1.9, 0.07)
    res.append(_ok("grid against the reduced path on exp(1.9 T_zz), lam = 0.07, within 1e-11", b["err"] <= 1e-11,
                   f"{b['err']:.1e}"))
    d = c11d(40, lam=0.11)
    res.append(_ok("isotropic spinodal T:T/5 at lam = 0.11 within 1e-10", d["err"] <= 1e-10, f"{d['t_star']:.15f}"))
    df = c11d(40, coupling=1.5, lam=0.11)
    res.append(_ok("failing input: the P2 coupling returns 3/2 of it", abs(df["t_star"] - 1.5 * df["closed"]) < 1e-10
                   and df["err"] > 1e-10, f"{df['t_star']:.15f}"))
    # a temperature of the selftest's own: s, m_b^2 on both paths, lam_c on both paths
    g = Grid(40)
    t = 0.09
    ens = g.ensemble(0.07)
    s1 = s_root_grid(ens, t)
    s2 = s_root_red(0.07, t, s1)
    res.append(_ok("s on both paths within 1e-12", abs(s1 - s2) < 1e-12, f"{s1:.15f} {s2:.15f}"))
    m1, m2 = mb2_grid(ens, t, s1), mb2_red(0.07, t, s1)
    res.append(_ok("m_b^2 on both paths within 1e-10", abs(m1 - m2) < 1e-10, f"{m1:.13f} {m2:.13f}"))
    lc1 = lambda_c_grid(g, t)
    lc2 = lambda_c_red(t)
    res.append(_ok("lam_c on both paths within 1e-9", abs(lc1 - lc2) < 1e-9, f"{lc1:.12f} {lc2:.12f}"))
    # convergence between grids at this t
    lc3 = lambda_c_grid(Grid(56), t)
    res.append(_ok("lam_c changes by less than 1e-9 from 40^3 to 56^3", abs(lc3 - lc1) < 1e-9, f"{lc3 - lc1:.1e}"))
    return all(res)


def selftest_numbers():
    """the 5a and anchor agreement: the two paths' own values within a tenth of the bar, else the paths disagree"""
    res = []
    P = dict(PLAN5, t5a=(0.2,), refs5a=(0.5,), scored5b=(), four=(0.1,))
    F4 = {"0.1": 1.0}
    g = dict(lambda_c={"0.2": 0.5}, F4={k: dict(F4=v) for k, v in F4.items()}, lambda_star=0.3,
             sign_positive_between=True, anchor=dict(t_NI=0.2, S_NI=0.4))

    def nums(lred, tred):
        o = dict(grids={"56": g}, second_5a={"0.2": dict(lambda_c_red=lred, diff_tz=0.0, diff_m2=0.0)},
                 pathA={k: dict(windows={"0.03": v}, ok=True) for k, v in F4.items()},
                 anchor_red=dict(t_NI=tred, S_NI=0.4), anchor_diff=dict(diff_tz=0.0, diff_lnZ=0.0))
        return {n["id"]: n for n in item5_numbers(o, P)}
    a = nums(0.50004, 0.2 + 4e-8)
    b = nums(0.50008, 0.2 + 1e-7)
    res.append(_ok("5a own values 4e-5 apart (tenth of 5e-4 is 5e-5): agree", a["5a.lambda_c_0.2"]["agree"]))
    res.append(_ok("5a own values 8e-5 apart: the paths disagree", not b["5a.lambda_c_0.2"]["agree"]))
    res.append(_ok("t_NI own values 4e-8 apart agree, 1e-7 apart disagree", a["5.t_NI"]["agree"]
                   and not b["5.t_NI"]["agree"]))
    return all(res)


def selftest_legendre():
    res = []
    # a toy ensemble of the selftest's own (seed 17, 40 points), path A against path B and the failing input
    rng = np.random.default_rng(17)
    tu, tq, ww = rng.uniform(-1, 1, 20), rng.uniform(0, 1, 20), rng.uniform(0.5, 1.5, 20)
    ens = Ensemble(np.r_[tu, tu], np.r_[tq, -tq], np.r_[ww, ww] / (2 * ww.sum()))
    a = c12a(ens, 1.0, 1.0, 0.3)
    print(f"    toy: F4 path B {a['F4_B']:.10f}; path A {a['F4_A']}; rel {a['rel']}")
    res.append(_ok("toy: path A at the window 0.03 within 3e-6 of path B", a["rel"][0.03] <= 3e-6))
    af = c12a(ens, 1.0, 1.0, 0.3, drop=True)
    res.append(_ok("failing input: (E12) without the W Gamma W terms leaves path A", af["rel"][0.03] > 3e-6,
                   f"{af['rel'][0.03]:.1e}"))
    # the isotropic quadratic form at a temperature and shape of the selftest's own
    b = c12b(Grid(24), 0.07, 0.09)
    res.append(_ok("near the isotropic point: path B's second derivatives against the closed form within 1e-9",
                   b["err"] <= 1e-9, f"{b['err']:.1e}"))
    # F = f at the uniaxial point (t = 0.09, lam = 0.07, grid 24)
    g = Grid(24)
    e = g.ensemble(0.07)
    t = 0.09
    s = s_root_grid(e, t)
    W = avg_moments(e, s / t)[3]
    f = s * s / 3 - t * W
    F, Fu, Fuu, L, res_ = F_of(e, t, 2 * s / 3, 0.0, (s / t, 0.0))
    res.append(_ok("F = f at the uniaxial point, dF/du = 0 there", abs(F - f) < 1e-13 and abs(Fu) < 1e-12,
                   f"{F - f:.1e} {Fu:.1e}"))
    # path A against path B on the review's kind of ensemble at the selftest's own (t, lam)
    B = pathB(e, t, (s / t, 0.0))
    A = pathA(e, t, 2 * s / 3, (s / t, 0.0))
    rel = abs(A["windows"][0.03]["F4"] / B["F4"] - 1)
    print(f"    grid 24, t = 0.09, lam = 0.07: F4 path B {B['F4']:.8f}, path A {A['windows']}, rel 0.03 {rel:.1e}")
    res.append(_ok("grid ensemble: path A at 0.03 within 1e-3 of path B", rel <= 1e-3))
    return all(res)


def measure_costs():
    out = {}
    for n in (56, 80, 112):
        t0 = time.perf_counter()
        g = Grid(n)
        out[f"grid_{n}_build_s"] = time.perf_counter() - t0
        e = g.ensemble(0.07)
        t0 = time.perf_counter()
        for _ in range(10):
            avg_moments(e, 3.0)
        out[f"avg_{n}_s"] = (time.perf_counter() - t0) / 10
        t0 = time.perf_counter()
        for _ in range(3):
            e.stats(np.array([3.0, 0.0]))
        out[f"stats_{n}_s"] = (time.perf_counter() - t0) / 3
        t0 = time.perf_counter()
        s_root_grid(e, 0.09)
        out[f"s_root_{n}_s"] = time.perf_counter() - t0
        del g, e
    g = Grid(56)
    e = g.ensemble(0.07)
    s = s_root_grid(e, 0.09)
    t0 = time.perf_counter()
    pathA(e, 0.09, 2 * s / 3, (s / 0.09, 0.0))
    out["pathA_56_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    M2d(s / 0.09, 0.07)
    out["M2d_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    lambda_c_grid(g, 0.09)
    out["lambda_c_56_s"] = time.perf_counter() - t0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", choices=["all", "quad", "legendre", "numbers", "cost"])
    a = ap.parse_args()
    ok = True
    if a.selftest in ("all", "quad"):
        print("selftest quadrature")
        ok &= selftest_quad()
    if a.selftest in ("all", "legendre"):
        print("selftest Legendre")
        ok &= selftest_legendre()
    if a.selftest in ("all", "numbers"):
        print("selftest numbers")
        ok &= selftest_numbers()
    if a.selftest == "cost":
        print(measure_costs())
    print("SELFTEST", "GREEN" if ok else "RED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
