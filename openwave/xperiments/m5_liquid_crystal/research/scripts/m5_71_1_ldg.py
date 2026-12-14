"""M5.71.1, items 1 to 3 (m5_71_1_task_details.md, TASK PLANNING sections 2 to 4): the Landau-de Gennes chart of
the review, the fixed-charge energy, the relaxed profile and the relaxed quartic of the minor split, each number on two
paths written in separate functions that share no evaluation of the potential.

EQUATIONS FIRST
---------------
(E1) Q(S, d) = diag(S, -S/2 + d/2, -S/2 - d/2),  V = (A/2) tr Q^2 - (B/3) tr Q^3 + (C/4) (tr Q^2)^2,
     (A, B, C) = (-1, 1, 1); the static vacuum S = 1, d = 0.
(E2) Q(t) = R(W t) Q R(W t)^T about the first axis, L = (1/2) tr Qdot^2 - V = I W^2 - V, I = (1/2) tr([G, Q]^2) = d^2,
     J = 2 I W, E_J = V + J^2 / (4 I) = V + J^2 / (4 d^2), W = J / (2 d^2).
(E3) V_dd = d^2 V / d d^2 at (1, 0), W_c = sqrt(V_dd / 2), d_law(J) = sqrt(J / (2 W_c)).
     Second chart Q2 = diag(2S/3, -S/3 + d/2, -S/3 - d/2): V_dd = B S / 2 at the uniaxial stationary S.
(E4) E_J(S, d) = V(S, d) - V(1, 0) + J^2 / (4 d^2),  P_J(d) = min over real S of E_J(S, d),
     B(J) = max over [d_clock, d_rot] of P_J - P_J(d_clock); J_* where the continued clock minimum ceases.
(E5) V_eff(d) = min over S near 1 of V(S, d) = V(1, 0) + (1/2) V_dd d^2 + kappa d^4 + O(d^6),
     kappa_frozen = (1/24) d^4 V(1, d) / d d^4 at d = 0, lambda_4 = 16 kappa.

EQUATION-TO-CODE MAP
--------------------
    (E1) symbolic, the chart and the second chart        sym_V_chart, sym_V_chart2, vacuum_checks
    (E1) path 1 evaluation (exact polynomial dicts)       Poly2, poly_su, poly_Sd, poly_rotor
    (E1) path 2 evaluation (traces from the eigenvalues)  ChartTrace (e, e_S, e_SS, e_d, e_dd, e_Sd)
    (E2), (E3) item 1 path 1 (Newton, 50 and 80 digits)   p1_solve, p1_item1
    (E2), (E3) item 1 path 2 (S relaxed, golden section)  p2_solve, p2_item1
    the failing inputs of C-2, C-3                        p2_solve (float mode, defect), simplex_float
    the law (item 1 and C-2)                              law_verdict, fixed_charge_check
    (E3) V_dd two ways, the second chart's identity       vdd_symbolic, vdd_difference, chart2_identity
    (E4) path 1 profile (cubic roots, kink or smooth top) Tools1 (real_roots, profile, branch), top_refine, barrier
    (E4) path 2 profile (bounded minimization, 41 starts) Tools2 (min_S, profile, branch), top_refine, barrier
    (E4) clock and rotor points, J_* by continuation      newton_point, point_near, mp_point, _start_from,
                                                          clock_test, continue_clock
    (E4) reading (a) with S >= d/3                        Tools1.profile (bound=True), _BoundTools
    (E4) reading (b), stationary points, string           Grad1, find_stationary, descent_end, string_saddle,
                                                          saddle_reading, continue_clock_2d
    C-14's instruments (the kink toy, its failing inputs)  kink_check, bracket_minimizer_Jstar, top_newton
    (E5) item 3 path 1 (sympy series), path 2 (fits)      series_path1, fit_path2, item3
    items                                                 item1, item2 (item2_on, item2_numbers), item3 (item3_on)
    toys (the controls' inputs are passed by the caller)  sym_toyA, ToyA2, ToyB2, sym_kink_toy, KinkToy2,
                                                          sym_smooth_toy, SmoothToy2, toyA_closed

MODES
-----
    python3 -I m5_71_1_ldg.py --selftest all|item1|item2|item3|cost
    (the items run only from the driver m5_71_1_run.py)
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
    """caches, bytecode and temporary files under the run folder"""
    cache = KDIR / "cache"
    (cache / "tmp").mkdir(parents=True, exist_ok=True)
    (cache / "mpl").mkdir(parents=True, exist_ok=True)
    sys.dont_write_bytecode = True
    sys.pycache_prefix = str(cache / "pycache")
    os.environ["TMPDIR"] = str(cache / "tmp")
    os.environ["MPLCONFIGDIR"] = str(cache / "mpl")
    tempfile.tempdir = str(cache / "tmp")


own_dirs()

import argparse  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
from fractions import Fraction  # noqa: E402

import mpmath as mp  # noqa: E402
import numpy as np  # noqa: E402
import sympy as sp  # noqa: E402
from scipy.integrate import solve_ivp  # noqa: E402
from scipy.optimize import brentq, minimize, minimize_scalar  # noqa: E402


class CodeFault(Exception):
    """an exception of the run's own checks: a value not finite where a finite one is required"""


def need_finite(x, name):
    try:
        v = float(x)
    except (TypeError, ValueError) as exc:
        raise CodeFault(f"{name}: not a number ({x!r})") from exc
    if not math.isfinite(v):
        raise CodeFault(f"{name}: not finite ({x!r})")
    return x


def mstr(x, n=40):
    return mp.nstr(x, n) if isinstance(x, mp.mpf) else repr(x)


# ============================================================================ (E1) symbolic
SS, DD, AA, BB, CC = sp.symbols("S d A B C")
TEXTBOOK = (sp.Integer(-1), sp.Integer(1), sp.Integer(1))


def sym_V_chart(A, B, C, S=SS, d=DD):
    """(E1) as written: the chart's eigenvalues, the traces, the potential"""
    q = (S, -S / 2 + d / 2, -S / 2 - d / 2)
    t2 = sum(x**2 for x in q)
    t3 = sum(x**3 for x in q)
    return A / 2 * t2 - B / 3 * t3 + C / 4 * t2**2


def sym_V_chart2(A, B, C, S=SS, d=DD):
    """the second chart of Sec. 6, Q2 = diag(2S/3, -S/3 + d/2, -S/3 - d/2)"""
    q = (2 * S / 3, -S / 3 + d / 2, -S / 3 - d / 2)
    t2 = sum(x**2 for x in q)
    t3 = sum(x**3 for x in q)
    return A / 2 * t2 - B / 3 * t3 + C / 4 * t2**2


def vacuum_checks(A, B, C):
    """the static vacuum at (1, 0): gradient zero, Hessian positive definite, V even in d, the relaxed curvature at
    d = 0 equal to V_dd (symbols)"""
    V = sym_V_chart(A, B, C)
    at = {SS: 1, DD: 0}
    gS, gd = sp.diff(V, SS).subs(at), sp.diff(V, DD).subs(at)
    hSS, hSd, hdd = (sp.diff(V, SS, 2).subs(at), sp.diff(V, SS, DD).subs(at), sp.diff(V, DD, 2).subs(at))
    even = sp.simplify(sym_V_chart(A, B, C, SS, -DD) - V) == 0
    relaxed = sp.simplify(hdd - hSd**2 / hSS) if hSS != 0 else None
    return dict(grad_zero=bool(gS == 0 and gd == 0), hess_pd=bool(hSS > 0 and hSS * hdd - hSd**2 > 0),
                even_in_d=bool(even), relaxed_equals_Vdd=bool(relaxed is not None and sp.simplify(relaxed - hdd) == 0),
                V_vac=str(V.subs(at)), V_SS=str(hSS), V_dd=str(hdd))


# ============================================================================ path 1 evaluation: exact polynomials
class Poly2:
    """a polynomial in two variables with exact rational coefficients, evaluated term by term"""

    def __init__(self, terms):
        self.t = {k: sp.Rational(v) for k, v in terms.items() if v != 0}
        self._mp = {}
        self._fl = [(i, j, float(c)) for (i, j), c in self.t.items()]

    @classmethod
    def from_expr(cls, expr, x, y):
        p = sp.Poly(sp.expand(expr), x, y)
        return cls({m: c for m, c in zip(p.monoms(), p.coeffs())})

    def d(self, var):
        out = {}
        for (i, j), c in self.t.items():
            if var == 0 and i > 0:
                out[(i - 1, j)] = out.get((i - 1, j), 0) + c * i
            if var == 1 and j > 0:
                out[(i, j - 1)] = out.get((i, j - 1), 0) + c * j
        return Poly2(out)

    def coef(self, i, j):
        return self.t.get((i, j), sp.Integer(0))

    def has_var(self, var):
        return any((k[var] > 0) for k in self.t)

    def ev_mp(self, x, y):
        key = mp.mp.prec
        if key not in self._mp:
            self._mp[key] = [(i, j, mp.mpf(int(c.p)) / int(c.q)) for (i, j), c in self.t.items()]
        s = mp.mpf(0)
        for i, j, c in self._mp[key]:
            s += c * x**i * y**j
        return s

    def ev(self, x, y):
        """float or numpy evaluation"""
        s = 0.0
        for i, j, c in self._fl:
            s = s + c * x**i * y**j
        return s


def poly_su(Vexpr, S0=1):
    """item 1 path 1: P(s, u) = V(S0 + s, sqrt(u)) - V(S0, 0) expanded exactly; V must be even in d"""
    s, u = sp.symbols("s u")
    E = sp.expand(Vexpr.subs(SS, S0 + s) - Vexpr.subs({SS: S0, DD: 0}))
    p = sp.Poly(E, s, DD)
    terms = {}
    for (i, j), c in zip(p.monoms(), p.coeffs()):
        if j % 2:
            raise CodeFault("poly_su: the potential is not even in d")
        terms[(i, j // 2)] = c
    return Poly2(terms)


def poly_Sd(Vexpr, S0=1):
    """item 2 path 1: E0(S, d) = V(S, d) - V(S0, 0), exact, in the variables (S, d)"""
    return Poly2.from_expr(Vexpr - Vexpr.subs({SS: S0, DD: 0}), SS, DD)


def poly_rotor(Vexpr, Sr, dr, S0=1):
    """item 2 path 1 near the rotor: E0 expanded in (S - Sr, d - dr), exact (its constant term is printed)"""
    a, b = sp.symbols("a b")
    E = sp.expand(Vexpr.subs({SS: Sr + a, DD: dr + b}) - Vexpr.subs({SS: S0, DD: 0}))
    return Poly2.from_expr(E, a, b)


# ============================================================================ path 2 evaluation: traces
def _to_mp(v):
    """a constant at the working precision (int, float, str, Fraction or a sympy rational)"""
    if isinstance(v, mp.mpf):
        return v
    if isinstance(v, (Fraction, sp.Rational)):
        fr = Fraction(str(v))
        return mp.mpf(fr.numerator) / fr.denominator
    return mp.mpf(v)


class ChartTrace:
    """(E1) evaluated from the chart's three eigenvalues at each point; derivatives by the chain rule through the
    eigenvalues: dV/dq_i = A q_i - B q_i^2 + C t2 q_i, d2V/dq_i dq_j = (A - 2 B q_i + C t2) delta_ij + 2 C q_i q_j.
    Works with floats and with mpmath numbers (the constants are converted at each call)."""

    has_s = True
    dqS = (1.0, -0.5, -0.5)
    dqd = (0.0, 0.5, -0.5)

    def __init__(self, A, B, C):
        self.ABC = (A, B, C)

    def _c(self, x):
        A, B, C = self.ABC
        if isinstance(x, mp.mpf):
            return _to_mp(A), _to_mp(B), _to_mp(C), mp.mpf(1) / 2
        if isinstance(x, Fraction):
            return Fraction(str(A)), Fraction(str(B)), Fraction(str(C)), Fraction(1, 2)
        return float(A), float(B), float(C), 0.5

    def _kind(self, S, d):
        return S if isinstance(S, (mp.mpf, Fraction)) else d

    def _q(self, S, d):
        A, B, C, h = self._c(self._kind(S, d))
        return (S, -S * h + d * h, -S * h - d * h), A, B, C

    def e(self, S, d):
        q, A, B, C = self._q(S, d)
        t2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2]
        t3 = q[0] ** 3 + q[1] ** 3 + q[2] ** 3
        return A / 2 * t2 - B / 3 * t3 + C / 4 * t2 * t2

    def _g(self, S, d):
        q, A, B, C = self._q(S, d)
        t2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2]
        g = [A * x - B * x * x + C * t2 * x for x in q]
        return q, g, t2, A, B, C

    def _first(self, S, d, w):
        q, g, t2, A, B, C = self._g(S, d)
        return sum(gi * wi for gi, wi in zip(g, w))

    def _second(self, S, d, w1, w2):
        q, g, t2, A, B, C = self._g(S, d)
        diag = sum((A - 2 * B * x + C * t2) * a * b for x, a, b in zip(q, w1, w2))
        r1 = sum(x * a for x, a in zip(q, w1))
        r2 = sum(x * b for x, b in zip(q, w2))
        return diag + 2 * C * r1 * r2

    def e_S(self, S, d):
        return self._first(S, d, self.dqS)

    def e_d(self, S, d):
        return self._first(S, d, self.dqd)

    def e_SS(self, S, d):
        return self._second(S, d, self.dqS, self.dqS)

    def e_Sd(self, S, d):
        return self._second(S, d, self.dqS, self.dqd)

    def e_dd(self, S, d):
        return self._second(S, d, self.dqd, self.dqd)


class ChartTrace2(ChartTrace):
    """the second chart, eigenvalues (2S/3, -S/3 + d/2, -S/3 - d/2), path 2 of the identity V_dd = B S / 2"""

    def _q(self, S, d):
        A, B, C, h = self._c(self._kind(S, d))
        third = h * 2 / 3
        return (2 * S * third, -S * third + d * h, -S * third - d * h), A, B, C


# ============================================================================ toys (constants given by the caller)
def sym_toyA(V0, k, K, g, c):
    """toy A: V = V0 + (k/2) u + (K/2) s^2 + g s u + c u^2, s = S - 1, u = d^2"""
    s, u = SS - 1, DD**2
    return sp.nsimplify(V0) + sp.nsimplify(k) / 2 * u + sp.nsimplify(K) / 2 * s**2 + sp.nsimplify(g) * s * u \
        + sp.nsimplify(c) * u**2


class ToyA2:
    """toy A written directly for path 2 (the offset V0 evaluated and subtracted as on the review's potential)"""

    has_s = True

    def __init__(self, V0, k, K, g, c):
        self.p = (V0, k, K, g, c)

    def _c(self, x):
        if isinstance(x, mp.mpf):
            return [mp.mpf(str(v)) for v in self.p]
        return [float(v) for v in self.p]

    def e(self, S, d):
        V0, k, K, g, c = self._c(S)
        s, u = S - 1, d * d
        return V0 + k / 2 * u + K / 2 * s * s + g * s * u + c * u * u

    def e_S(self, S, d):
        V0, k, K, g, c = self._c(S)
        return K * (S - 1) + g * d * d

    def e_SS(self, S, d):
        V0, k, K, g, c = self._c(S)
        return K + 0 * S


class ToyB2:
    """toy B: V = c u^2, no mass term and no S"""

    has_s = False

    def __init__(self, c):
        self.c = c

    def e(self, S, d):
        c = mp.mpf(str(self.c)) if isinstance(d, mp.mpf) else float(self.c)
        return c * d**4

    def e_S(self, S, d):
        return 0 * d

    def e_SS(self, S, d):
        return 0 * d


def toyA_closed(J, k, K, g, c):
    """the closed form of toy A: the root of 2 c_e u^3 + (k/2) u^2 - J^2/4 = 0 near the law, s = -g u / K"""
    J = mp.mpf(J)
    k, K, g, c = (mp.mpf(str(v)) for v in (k, K, g, c))
    ce = c - g**2 / (2 * K)
    rr = mp.polyroots([2 * ce, k / 2, 0, -(J**2) / 4], maxsteps=400, extraprec=400)
    us = [r.real for r in rr if abs(r.imag) < mp.mpf(10) ** (-mp.mp.dps + 10) and r.real > 0]
    u = min(us, key=lambda x: abs(x - J / mp.sqrt(2 * k)))
    return mp.sqrt(u), -g * u / K


def sym_kink_toy(beta, kap, d0):
    """the profile toy with a kink: E = (S^2 - 1)^2 + beta S t + kap t^4, t = d - d0 (J term added apart)"""
    t = DD - sp.nsimplify(d0)
    return (SS**2 - 1) ** 2 + sp.nsimplify(beta) * SS * t + sp.nsimplify(kap) * t**4


class KinkToy2:
    """the kink toy written directly for path 2"""

    has_s = True

    def __init__(self, beta, kap, d0):
        self.p = (beta, kap, d0)

    def e(self, S, d):
        b, k, d0 = self.p
        t = d - d0
        return (S * S - 1) ** 2 + b * S * t + k * t**4

    def e_S(self, S, d):
        b, k, d0 = self.p
        return 4 * S**3 - 4 * S + b * (d - d0)

    def e_SS(self, S, d):
        return 12 * S * S - 4

    def e_d(self, S, d):
        b, k, d0 = self.p
        return b * S + 4 * k * (d - d0) ** 3

    def e_Sd(self, S, d):
        return self.p[0] + 0 * S

    def e_dd(self, S, d):
        b, k, d0 = self.p
        return 12 * k * (d - d0) ** 2


def sym_smooth_toy(eps, a):
    """a profile toy with a smooth top: E = (S^2 - 1)^2 + eps S + a d^2 (1 - d)^2"""
    return (SS**2 - 1) ** 2 + sp.nsimplify(eps) * SS + sp.nsimplify(a) * DD**2 * (1 - DD) ** 2


class SmoothToy2:
    has_s = True

    def __init__(self, eps, a):
        self.p = (eps, a)

    def e(self, S, d):
        eps, a = self.p
        return (S * S - 1) ** 2 + eps * S + a * d * d * (1 - d) ** 2

    def e_S(self, S, d):
        return 4 * S**3 - 4 * S + self.p[0]

    def e_SS(self, S, d):
        return 12 * S * S - 4

    def e_d(self, S, d):
        a = self.p[1]
        return a * (2 * d * (1 - d) ** 2 - 2 * d * d * (1 - d))

    def e_Sd(self, S, d):
        return 0.0 * S

    def e_dd(self, S, d):
        a = self.p[1]
        return a * (2 - 12 * d + 12 * d * d)


# ============================================================================ item 1, path 1
def J_of(e10):
    """the J values of item 1: J = 10^(e10 / 10), e10 = -120 to -30, at the working precision"""
    return mp.power(10, mp.mpf(e10) / 10)


def p1_solve(P, J, dps, start_u=None):
    """item 1 path 1: Newton on dE/ds = 0 and u dE/du = 0 (E = P(s, u) + J^2 / 4u), from (1, d_law^2); accepted when
    the residual (the gradient in (S, ln u)) is below 1e-40 J and the Hessian in (S, d) is positive definite"""
    with mp.workdps(dps):
        J = mp.mpf(J) if not callable(J) else J()
        has_s = P.has_var(0)
        Ps, Pu = P.d(0), P.d(1)
        Pss, Psu, Puu = Ps.d(0), Ps.d(1), Pu.d(1)
        Vdd = 2 * Pu.ev_mp(mp.mpf(0), mp.mpf(0))
        if start_u is not None:
            u = mp.mpf(start_u)
        elif Vdd > 0:
            Oc = mp.sqrt(Vdd / 2)
            u = J / (2 * Oc)
        else:
            u = J ** (mp.mpf(2) / 3)
        s = mp.mpf(0)
        tol = mp.mpf(10) ** (-dps + 6)
        it = 0
        for it in range(1, 201):
            F2 = u * Pu.ev_mp(s, u) - J**2 / (4 * u)
            j22 = Pu.ev_mp(s, u) + u * Puu.ev_mp(s, u) + J**2 / (4 * u * u)
            if has_s:
                F1 = Ps.ev_mp(s, u)
                j11, j12 = Pss.ev_mp(s, u), Psu.ev_mp(s, u)
                j21 = u * Psu.ev_mp(s, u)
                det = j11 * j22 - j12 * j21
                ds = (F1 * j22 - j12 * F2) / det
                du = (j11 * F2 - j21 * F1) / det
            else:
                ds, du = mp.mpf(0), F2 / j22
            s, u = s - ds, u - du
            if u <= 0:
                break
            if abs(ds) <= tol * (abs(s) + J) and abs(du) <= tol * u:
                break
        F1 = Ps.ev_mp(s, u) if has_s else mp.mpf(0)
        F2 = u * Pu.ev_mp(s, u) - J**2 / (4 * u)
        res = max(abs(F1), abs(F2))
        if u > 0:
            Ess = Pss.ev_mp(s, u)
            Esd = 2 * mp.sqrt(u) * Psu.ev_mp(s, u)
            Edd = 2 * Pu.ev_mp(s, u) + 4 * u * Puu.ev_mp(s, u) + 3 * J**2 / (2 * u * u)
            pd = (Ess > 0 and Ess * Edd - Esd**2 > 0) if has_s else Edd > 0
        else:
            pd = False
        ok = bool(u > 0 and res < mp.mpf(AGREE["item1.residual"]) * J and pd)
        d = mp.sqrt(u) if u > 0 else mp.mpf(0)
        return dict(ok=ok, iters=it, s=+s, u=+u, d=+d, W=J / (2 * u) if u > 0 else mp.mpf(0), res=res,
                    hess_pd=bool(pd), Vdd=Vdd, E=P.ev_mp(s, u) + J**2 / (4 * u) if u > 0 else None)


# ============================================================================ item 1, path 2
LND_GRID_LO = -9  # the scan: ten values of ln d from ln 1e-9 to 0


def p2_solve(model, J, dps=50, floatmode=False, defect=None):
    """item 1 path 2: the energy (E_J - V(1, 0)) / J from the model's own evaluation, S relaxed by a root of
    dE/dS = 0 from S = 1 at each trial d, the reduced energy minimized over ln d by golden section to 1e-20 from the
    bracket of a ten-point scan; no use of the law. floatmode: the same in double precision (the failing input)."""
    if floatmode:
        return _p2_core(model, J, True, defect=defect)
    with mp.workdps(dps):
        return _p2_core(model, J, False, dps, defect=defect)


def _p2_core(model, J, floatmode, dps=50, defect=None):
    if floatmode:
        one, two, four = 1.0, 2.0, 4.0
        Jv = float(J() if callable(J) else J)
        lnf, expf = math.log, math.exp
        V00 = model.e(1.0, 0.0)
        stol = 1e-15
    else:
        one, two, four = mp.mpf(1), mp.mpf(2), mp.mpf(4)
        Jv = J() if callable(J) else mp.mpf(J)
        lnf, expf = mp.log, mp.exp
        V00 = model.e(one, mp.mpf(0))
        stol = mp.mpf(10) ** (-dps + 2)

    def relax(d):
        S = one
        if not model.has_s:
            return S
        for _ in range(100):
            st = model.e_S(S, d) / model.e_SS(S, d)
            S = S - st
            if abs(st) <= stol:
                break
        return S

    def red(x):
        d = expf(x)
        S = relax(d)
        return (model.e(S, d) - V00 + Jv * Jv / (four * d * d)) / Jv

    lo = LND_GRID_LO * lnf(10.0 if floatmode else mp.mpf(10))
    grid = [lo * (1 - (k / 9.0 if floatmode else mp.mpf(k) / 9)) for k in range(10)]
    vals = [red(x) for x in grid]
    mins = [i for i in range(1, 9) if vals[i] < vals[i - 1] and vals[i] <= vals[i + 1]]
    if not mins:
        return dict(ok=False, reason="no interior local minimum in the scan", scan=[float(v) for v in vals])
    i = mins[0]
    lowest = min(mins, key=lambda j: vals[j])
    if defect == "returns_start":
        # the failing input of C-2: the minimizer replaced by one that returns its start (the scan's node, S = 1)
        d = expf(grid[i])
        return dict(ok=True, d=d, s=one - 1, W=Jv / (two * d * d), scan=[float(v) for v in vals], scan_minima=mins,
                    clock_index=i, clock_is_lowest=bool(i == lowest), steps=0, defect=defect)
    a, b = grid[i - 1], grid[i + 1]
    gr = (math.sqrt(5.0) - 1) / 2 if floatmode else (mp.sqrt(5) - 1) / 2
    x1, x2 = b - gr * (b - a), a + gr * (b - a)
    f1, f2 = red(x1), red(x2)
    nstep = 0
    while b - a > 1e-20 and nstep < 400:
        nstep += 1
        if f1 < f2:
            b, x2, f2 = x2, x1, f1
            x1 = b - gr * (b - a)
            f1 = red(x1)
        else:
            a, x1, f1 = x1, x2, f2
            x2 = a + gr * (b - a)
            f2 = red(x2)
        if floatmode and b - a <= 4 * 2.3e-16 * abs(a):
            break
    x = (a + b) / 2
    d = expf(x)
    S = relax(d)
    return dict(ok=True, d=d, s=S - 1, W=Jv / (two * d * d), scan=[float(v) for v in vals], scan_minima=mins,
                clock_index=i, clock_is_lowest=bool(i == lowest), steps=nstep)


def simplex_float(model, J):
    """the failing input of C-3: a two-variable simplex (ln d, sigma = (S - 1)/J) on the 50-digit energy cast to a
    double, best of the ten scan starts"""
    with mp.workdps(50):
        return _simplex_core(model, J)


def _simplex_core(model, J):
    Jm = J() if callable(J) else mp.mpf(J)
    V00 = model.e(mp.mpf(1), mp.mpf(0))

    def Ef(x):
        d = mp.exp(mp.mpf(x[0]))
        S = 1 + Jm * mp.mpf(x[1])
        return float((model.e(S, d) - V00 + Jm**2 / (4 * d * d)) / Jm)

    best = None
    for k in range(10):
        x0 = LND_GRID_LO * math.log(10.0) * (1 - k / 9.0)
        r = minimize(Ef, [x0, 0.0], method="Nelder-Mead",
                     options={"xatol": 1e-12, "fatol": 1e-15, "maxiter": 20000, "maxfev": 40000})
        if best is None or r.fun < best.fun:
            best = r
    return dict(d=math.exp(best.x[0]), s=float(best.x[1]) * float(Jm))


LAW_SLOPE_TOL = 0.01  # the fitted slope of ln d against ln J read as the law's 1/2 within this (a choice of the code)


def law_verdict(Js, ds, Ws, Vdd):
    """THE law function of item 1 and of C-2: per value the deviations d / d_law - 1 and W / W_c - 1 (W_c =
    sqrt(V_dd / 2), d_law = sqrt(J / (2 W_c))), their largest values, the fitted slope of ln d against ln J on the
    minimizer's own output, and the verdict: the law holds when V_dd > 0, the largest deviations are within the bars
    of item 1 (0.004, 0.007) and the slope is 1/2 within LAW_SLOPE_TOL; every failed condition is named"""
    x = np.array([math.log(float(j)) for j in Js])
    y = np.array([math.log(float(d)) for d in ds])
    slope = float(np.polyfit(x, y, 1)[0]) if len(Js) > 1 else None
    reasons = []
    if slope is None or abs(slope - 0.5) > LAW_SLOPE_TOL:
        reasons.append(f"slope {slope} is not 1/2")
    Vf = float(Vdd)
    if Vf <= 0:
        reasons.append("V_dd <= 0")
        return dict(holds=False, reasons=reasons, slope=slope, dev_d=None, dev_W=None, max_dev_d=None,
                    max_dev_W=None)
    with mp.workdps(50):
        Oc = mp.sqrt(mp.mpf(Vdd) / 2)
        dev_d = [float(mp.mpf(d) / mp.sqrt(mp.mpf(j) / (2 * Oc)) - 1) for j, d in zip(Js, ds)]
        dev_W = [float(mp.mpf(w) / Oc - 1) for w in Ws]
    md, mw = max(abs(v) for v in dev_d), max(abs(v) for v in dev_W)
    if md > BARS["1.dev_d"]["hi"]:
        reasons.append(f"the largest |d / d_law - 1| {md:.3e} passes {BARS['1.dev_d']['hi']}")
    if mw > BARS["1.dev_W"]["hi"]:
        reasons.append(f"the largest |W / W_c - 1| {mw:.3e} passes {BARS['1.dev_W']['hi']}")
    return dict(holds=not reasons, reasons=reasons, slope=slope, dev_d=dev_d, dev_W=dev_W, max_dev_d=md,
                max_dev_W=mw)


def fixed_charge_check(toyA, cB, e10s, big_e10s):
    """C-2 on a toy A and a toy B given by the caller: both paths of item 1 against toy A's closed cubic; the
    failing inputs read through the same comparison: path 2 with its minimizer replaced by one that returns its
    start, and toy B, on which the shared law function must read that the law fails through the fitted slope (1/3);
    added (not of the plan): toy A at charges where the leading-order law misses by more than the bar, on which the
    law function must read the bar as exceeded"""
    Vs = sym_toyA(**toyA)
    P = poly_su(Vs)
    m2 = ToyA2(**toyA)
    kk = {k: toyA[k] for k in ("k", "K", "g", "c")}
    w1 = w2d = w2s = wr = mp.mpf(0)
    all_ok = True
    for e in e10s:
        r = p1_solve(P, lambda: J_of(e), 50)
        q = p2_solve(m2, lambda: J_of(e), 50)
        qs = p2_solve(m2, lambda: J_of(e), 50, defect="returns_start")
        all_ok &= r["ok"] and q["ok"]
        with mp.workdps(50):
            dc, sc = toyA_closed(J_of(e), **kk)
            w1 = max(w1, abs(r["d"] / dc - 1), abs(r["s"] / sc - 1))
            w2d = max(w2d, abs(q["d"] / dc - 1))
            w2s = max(w2s, abs(q["s"] / sc - 1))
            wr = max(wr, abs(qs["d"] / dc - 1), abs(qs["s"] / sc - 1))
    known = bool(all_ok and w1 <= mp.mpf(C2_BARS["path1"]) and w2d <= C2_BARS["path2"] and w2s <= C2_BARS["path2"])
    returns_start_fails = bool(wr > C2_BARS["path2"])
    PB = Poly2({(0, 2): sp.nsimplify(cB)})
    mB = ToyB2(cB)
    Js, d1, w1s, d2, w2s_ = [], [], [], [], []
    okB = True
    for e in e10s:
        r = p1_solve(PB, lambda: J_of(e), 50)
        q = p2_solve(mB, lambda: J_of(e), 50)
        okB &= r["ok"] and q["ok"]
        Js.append(J_of(e))
        d1.append(r["d"])
        w1s.append(r["W"])
        d2.append(q["d"])
        w2s_.append(q["W"])
    lb1 = law_verdict(Js, d1, w1s, 2 * PB.d(1).ev_mp(mp.mpf(0), mp.mpf(0)))
    lb2 = law_verdict(Js, d2, w2s_, vdd_difference(mB))
    slope_reason = lambda lv: any(x.startswith("slope") for x in lv["reasons"])  # noqa: E731
    toyB_fails = bool(okB and not lb1["holds"] and not lb2["holds"] and slope_reason(lb1) and slope_reason(lb2)
                      and abs(lb1["slope"] - 1 / 3) < 1e-6 and abs(lb2["slope"] - 1 / 3) < 1e-6)
    # added check, not of the plan: toy A at large charges
    Jb, db, wb = [], [], []
    for e in big_e10s:
        r = p1_solve(P, lambda: J_of(e), 50)
        Jb.append(J_of(e))
        db.append(r["d"])
        wb.append(r["W"])
    lA = law_verdict(Jb, db, wb, 2 * P.d(1).ev_mp(mp.mpf(0), mp.mpf(0)))
    big_reads_exceeded = bool(any("passes" in x for x in lA["reasons"]))
    strip = lambda lv: {k: v for k, v in lv.items() if k not in ("dev_d", "dev_W")}  # noqa: E731
    return dict(met=bool(known and returns_start_fails and toyB_fails), known_met=known,
                path1_worst_rel=mstr(w1, 5), path2_worst_rel_d=float(w2d), path2_worst_rel_s=float(w2s),
                failing_input=dict(returns_start=dict(worst_rel=float(wr), fails=returns_start_fails),
                                   toyB=dict(path1=strip(lb1), path2=strip(lb2), fails=toyB_fails),
                                   fails=bool(returns_start_fails and toyB_fails)),
                added_check_not_of_the_plan=dict(what="toy A at large charges: the law function reads the bar "
                                                      "as exceeded", e10=list(big_e10s), law=strip(lA),
                                                 reads_exceeded=big_reads_exceeded))


# ============================================================================ (E3)
def vdd_symbolic(A, B, C):
    V = sym_V_chart(A, B, C)
    return sp.nsimplify(sp.diff(V, DD, 2).subs({SS: 1, DD: 0}))


def vdd_difference(model, dps=50, h="1e-6"):
    """V_dd by a fourth-order central difference at 50 digits on the model's own evaluation at S = 1"""
    with mp.workdps(dps):
        h = mp.mpf(h)
        one = mp.mpf(1)
        f = [model.e(one, k * h) for k in (-2, -1, 0, 1, 2)]
        return (-f[0] + 16 * f[1] - 30 * f[2] + 16 * f[3] - f[4]) / (12 * h * h)


def chart2_identity(seed, n=3):
    """V_dd = B S / 2 in the second chart at the uniaxial stationary S: symbolic for general (A, B, C), and numeric at
    n random (A, B, C) at 50 digits through the trace evaluation"""
    V = sym_V_chart2(AA, BB, CC)
    VS0 = sp.factor(sp.diff(V, SS).subs(DD, 0))
    Vdd = sp.diff(V, DD, 2).subs(DD, 0)
    Asol = sp.solve(sp.cancel(VS0 / SS), AA)
    sym_ok = len(Asol) == 1 and sp.simplify(Vdd.subs(AA, Asol[0]) - BB * SS / 2) == 0
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        A = -abs(rng.standard_normal()) - 0.1
        B = rng.standard_normal()
        C = abs(rng.standard_normal()) + 0.1
        with mp.workdps(50):
            Am, Bm, Cm = mp.mpf(A), mp.mpf(B), mp.mpf(C)
            # dV/dS at d = 0: (2A/3) S - (2B/9) S^2 + (4C/9) S^3; nonzero roots of the quadratic
            rr = mp.polyroots([4 * Cm / 9, -2 * Bm / 9, 2 * Am / 3], extraprec=100)
            model = ChartTrace2(Am, Bm, Cm)
            for r in rr:
                if abs(mp.im(r)) > mp.mpf(10) ** -40:
                    continue
                S = mp.re(r)
                h = mp.mpf("1e-8")
                f = [model.e(S, k * h) for k in (-2, -1, 0, 1, 2)]
                vdd = (-f[0] + 16 * f[1] - 30 * f[2] + 16 * f[3] - f[4]) / (12 * h * h)
                gS = model.e_S(S, mp.mpf(0))
                out.append(dict(A=A, B=B, C=C, S=mstr(S), grad=float(abs(gS)), err=float(abs(vdd - Bm * S / 2))))
    num_ok = len(out) >= n and all(o["err"] <= 1e-30 and o["grad"] <= 1e-40 for o in out)
    return dict(symbolic=bool(sym_ok), numeric_ok=bool(num_ok), numeric=out, VS0=str(VS0))


# ============================================================================ the bars (sections 2 to 4) and the agreement bars
BARS = {
    "1.dev_d": dict(kind="le", hi=0.004),
    "1.dev_W": dict(kind="le", hi=0.007),
    "1.max_s": dict(kind="interval", lo=2.15e-4, hi=2.25e-4, hi_open=True),
    "1.Vdd": dict(kind="exact_value", value="3/4", second_tol=1e-20),
    "1.Vdd_chart2": dict(kind="exact_bool", second_tol=1e-30),
    "2.V_rot": dict(kind="exact_value", value="0", second_tol=0.0),
    "2.E_rot": dict(kind="interval", lo=1.05e-7, hi=1.15e-7, hi_open=True),
    "2.E_clock": dict(kind="interval", lo=6.05e-4, hi=6.15e-4, hi_open=True),
    "2.rotor_below": dict(kind="bool"),
    "2.B_1e-6": dict(kind="within", ref=0.177, tol=0.0005),
    "2.dtop_1e-6": dict(kind="within", ref=0.71, tol=0.005),
    "2.B_0.1": dict(kind="within", ref=0.12, tol=0.005),
    "2.B_0.3": dict(kind="within", ref=0.043, tol=0.0005),
    "2.J_star": dict(kind="interval", lo=0.65, hi=0.75, hi_open=True),
    "3.kappa": dict(kind="exact_value", value="-17/240", second_tol=1e-8),
    "3.kappa_frozen": dict(kind="exact_value", value="1/16", second_tol=1e-8),
    "3.lambda4": dict(kind="within", ref=-1.13, tol=0.005),
}
AGREE = {
    "C-3": 1e-6,              # item 1: d and W relative, S - 1 relative to itself
    "item1.residual": 1e-40,  # path 1's residual, times J
    "item1.80": 1e-30,        # path 1 at 50 against 80 digits, relative
    "C-14.B": 1e-10,          # item 2 on (E1): the two paths' B
    "C-14.top": 1e-7,         # item 2 on (E1): the two paths' d_top
    "item2.E": 1e-10,         # item 2: the two paths' point energies (C-14's bar on energies, a reading)
    "item2.J_star": 1e-5,     # item 2: the two paths' J_* (C-14's J_* bar, a reading)
    "item2.mp_residual": 1e-40,  # item 2 path 1 point: the gradient at 50 digits
    "item3.fit": 1e-8,        # item 3: path 2 against path 1, and the windows among themselves
}
J_CAP = 5.0  # the continuation's cap in J (a choice of the code, not of the plan)
C2_BARS = dict(path1=1e-30, path2=1e-6)                             # C-2's known answer (section 9)
C14_BARS = dict(top=1e-12, value=1e-12, clock=1e-8, J_star=1e-5)     # C-14's known answer on the toy (section 9)


# ============================================================================ item 1
ITEM1_E10 = list(range(-120, -29))  # 91 values, ten per decade, 1e-12 to 1e-3


def p1_item1(P, e10s=ITEM1_E10):
    rows = []
    for e in e10s:
        r50 = p1_solve(P, lambda: J_of(e), 50)
        r80 = p1_solve(P, lambda: J_of(e), 80)
        with mp.workdps(80):
            agree = (abs(r50["d"] / r80["d"] - 1) <= mp.mpf(AGREE["item1.80"])
                     and abs(r50["s"] - r80["s"]) <= mp.mpf(AGREE["item1.80"]) * abs(r80["s"]))
        rows.append(dict(e10=e, ok50=r50["ok"], ok80=r80["ok"], agree_50_80=bool(agree), d=r50["d"], s=r50["s"],
                         W=r50["W"], E=r50["E"], res=r50["res"], Vdd=r50["Vdd"]))
    return rows


def p2_item1(model, e10s=ITEM1_E10):
    rows = []
    for e in e10s:
        r = p2_solve(model, lambda: J_of(e), 50)
        rows.append(dict(e10=e, **r))
    return rows


def item1(log=print, ABC=TEXTBOOK, e10s=ITEM1_E10):
    """item 1: the law of the turning vacuum on (E1) with the textbook constants, both paths (the selftest alone
    passes other constants and fewer values)"""
    A, B, C = ABC
    Vs = sym_V_chart(A, B, C)
    vac = vacuum_checks(A, B, C)
    P = poly_su(Vs)
    model = ChartTrace(A, B, C)
    vdd_sym = vdd_symbolic(A, B, C)
    with mp.workdps(50):
        vdd_fd = vdd_difference(model)
        vdd_fd_err = abs(vdd_fd - mp.mpf(3) / 4)
        vdd_paths = abs(vdd_fd - _to_mp(vdd_sym))
    c2 = chart2_identity(SEED_CHART2)
    log("item 1: path 1")
    r1 = p1_item1(P, e10s)
    log("item 1: path 2")
    r2 = p2_item1(model, e10s)
    with mp.workdps(50):
        Vdd1 = r1[0]["Vdd"]
        Vdd2 = vdd_fd
        rows = []
        for a, b in zip(r1, r2):
            J = J_of(a["e10"])
            need_finite(a["d"], "item 1 path 1 d")
            if not b.get("ok"):
                raise CodeFault(f"item 1 path 2 found no clock point at e10 = {a['e10']}: {b.get('reason')}")
            need_finite(b["d"], "item 1 path 2 d")
            rows.append(dict(
                e10=a["e10"], J=mstr(J, 20),
                p1=dict(ok=a["ok50"] and a["ok80"] and a["agree_50_80"], d=mstr(a["d"]), s=mstr(a["s"]),
                        W=mstr(a["W"]), E=mstr(a["E"]), res=mstr(a["res"], 5), abs_s=float(abs(a["s"]))),
                p2=dict(d=mstr(b["d"]), s=mstr(b["s"]), W=mstr(b["W"]), clock_is_lowest=b["clock_is_lowest"],
                        scan_minima=b["scan_minima"], abs_s=float(abs(b["s"]))),
                c3=dict(rel_d=float(abs(b["d"] / a["d"] - 1)), rel_W=float(abs(b["W"] / a["W"] - 1)),
                        rel_s=float(abs(b["s"] - a["s"]) / abs(a["s"])) if a["s"] != 0 else None)))
        Js = [J_of(r["e10"]) for r in r1]
        law1 = law_verdict(Js, [r["d"] for r in r1], [r["W"] for r in r1], Vdd1)
        law2 = law_verdict(Js, [r["d"] for r in r2], [r["W"] for r in r2], Vdd2)
    if law1["dev_d"] is None or law2["dev_d"] is None:
        raise CodeFault("item 1: V_dd <= 0 on a path, no law to compare with")
    for k, r in enumerate(rows):
        r["p1"].update(dev_d=law1["dev_d"][k], dev_W=law1["dev_W"][k])
        r["p2"].update(dev_d=law2["dev_d"][k], dev_W=law2["dev_W"][k])
    p1ok = all(r["p1"]["ok"] for r in rows)
    c3_rel = max(max(r["c3"]["rel_d"], r["c3"]["rel_W"], r["c3"]["rel_s"] if r["c3"]["rel_s"] is not None else 1.0)
                 for r in rows)
    c3_met = bool(c3_rel <= AGREE["C-3"])
    agree_note = "C-3: d and W within 1e-6 relative, S - 1 within 1e-6 of itself, at every J"
    g = ["C-1", "C-2", "C-3"]
    mx_s = lambda p: max(r[p]["abs_s"] for r in rows)  # noqa: E731
    numbers = [
        dict(id="1.dev_d", item=1, what="max |d / d_law - 1| over the 91 values", review="0.4 percent",
             bar=BARS["1.dev_d"], deciding=law1["max_dev_d"], second=law2["max_dev_d"], both_paths=True,
             agree=c3_met, agree_rule=agree_note, guards=g, valid_deciding=p1ok),
        dict(id="1.dev_W", item=1, what="max |W / W_c - 1|", review="0.7 percent",
             bar=BARS["1.dev_W"], deciding=law1["max_dev_W"], second=law2["max_dev_W"], both_paths=True,
             agree=c3_met, agree_rule=agree_note, guards=g, valid_deciding=p1ok),
        dict(id="1.max_s", item=1, what="max |S - 1|", review="2.2e-4", bar=BARS["1.max_s"], deciding=mx_s("p1"),
             second=mx_s("p2"), both_paths=True, agree=c3_met, agree_rule=agree_note, guards=g, valid_deciding=p1ok),
        dict(id="1.Vdd", item=1, what="V_dd", review="0.75", bar=BARS["1.Vdd"],
             deciding=str(vdd_sym), deciding_equal=bool(vdd_sym == sp.Rational(BARS["1.Vdd"]["value"])),
             second=float(vdd_fd), second_err=float(vdd_fd_err), second_tol=BARS["1.Vdd"]["second_tol"],
             both_paths=False, agree=bool(vdd_paths <= BARS["1.Vdd"]["second_tol"]),
             agree_rule="the difference path within 1e-20 of the symbolic value", guards=g, valid_deciding=True),
        dict(id="1.Vdd_chart2", item=1, what="V_dd = B S / 2 in the second chart", review="B S / 2",
             bar=BARS["1.Vdd_chart2"], deciding_equal=c2["symbolic"], second_ok=c2["numeric_ok"],
             agree=bool(c2["symbolic"] == c2["numeric_ok"]),
             agree_rule="three random numeric (A, B, C) within 1e-30 at 50 digits", both_paths=False,
             guards=g, valid_deciding=True),
    ]
    law_print = {k: {kk: vv for kk, vv in v.items() if kk not in ("dev_d", "dev_W")} for k, v in
                 (("path1", law1), ("path2", law2))}
    return dict(item=1, vacuum=vac, Vdd_symbolic=str(vdd_sym), Vdd_difference=mstr(vdd_fd),
                Vdd_path1=mstr(Vdd1), chart2=c2, rows=rows, law=law_print,
                c3=dict(met=c3_met, max_rel=c3_rel, bar=AGREE["C-3"]),
                control_parts={"C-3": [dict(part="item 1: the two paths within 1e-6 at every J", met=c3_met,
                                            value=c3_rel)]},
                path1_all_ok=p1ok, numbers=numbers)


SEED_CHART2 = 71110  # the three random (A, B, C) of the second chart's identity (no seed in the plan; fixed here)


# ============================================================================ item 2, path 1 tools
class Tools1:
    """path 1 of item 2: the polynomial E0(S, d) (energies from the static vacuum) with exact coefficients"""

    def __init__(self, E0):
        self.E0 = E0
        self.ES = E0.d(0)
        self.ESS, self.ESd = self.ES.d(0), self.ES.d(1)
        self.Ed = E0.d(1)
        self.Edd = self.Ed.d(1)
        self.deg = max(i for (i, j) in self.ES.t) if self.ES.t else 0
        if self.deg != 3:
            raise CodeFault("Tools1: dE/dS is not cubic in S")
        self.cub = [{j: float(c) for (i, j), c in self.ES.t.items() if i == k} for k in range(4)]

    def cubic_coeffs(self, d):
        d = np.asarray(d, float)
        return [sum(c * d**j for j, c in self.cub[k].items()) + 0 * d for k in range(4)]

    def real_roots(self, d):
        """the real roots of dE/dS = 0 at each d (companion eigenvalues, polished by Newton to 1e-14); nan if none"""
        d = np.atleast_1d(np.asarray(d, float))
        a0, a1, a2, a3 = self.cubic_coeffs(d)
        n = d.size
        M = np.zeros((n, 3, 3))
        M[:, 0, :] = -np.stack([a2 / a3, a1 / a3, a0 / a3], axis=1)
        M[:, 1, 0] = 1.0
        M[:, 2, 1] = 1.0
        ev = np.linalg.eigvals(M)
        re, im = ev.real.copy(), ev.imag
        real = np.abs(im) <= 1e-9 * (1 + np.abs(re))
        S = np.where(real, re, np.nan)
        for _ in range(60):
            f = ((a3[:, None] * S + a2[:, None]) * S + a1[:, None]) * S + a0[:, None]
            fp = (3 * a3[:, None] * S + 2 * a2[:, None]) * S + a1[:, None]
            with np.errstate(invalid="ignore", divide="ignore"):
                st = np.where(np.abs(fp) > 0, f / fp, 0.0)
            S = S - st
            if np.nanmax(np.abs(st) / (1 + np.abs(S)), initial=0.0) <= 1e-14:
                break
        return S

    def energy(self, S, d, J):
        return self.E0.ev(S, d) + J * J / (4 * d * d)

    def profile(self, d, J, bound=False):
        """P_J(d) = min over the real roots (reading (a): S >= d/3, with the bound itself a candidate)"""
        d = np.atleast_1d(np.asarray(d, float))
        R = self.real_roots(d)
        E = self.E0.ev(R, d[:, None])
        if bound:
            E = np.where(R >= d[:, None] / 3, E, np.nan)
            Eb = self.E0.ev(d / 3, d)
            E = np.concatenate([E, Eb[:, None]], axis=1)
            R = np.concatenate([R, (d / 3)[:, None]], axis=1)
        E = np.where(np.isnan(E), np.inf, E)
        k = np.argmin(E, axis=1)
        P = E[np.arange(d.size), k] + J * J / (4 * d * d)
        return P, R[np.arange(d.size), k]

    def branch(self, d, Sref, J):
        """energy on the root nearest Sref at d (the branch through Sref)"""
        R = self.real_roots(np.array([d]))[0]
        R = R[~np.isnan(R)]
        S = R[np.argmin(np.abs(R - Sref))]
        return float(self.energy(S, d, J)), float(S)

    def branch_bound(self, d, Sref, J):
        """reading (a): the branch through Sref, or the bound S = d/3 when Sref sits on it"""
        if abs(Sref - d / 3) < 1e-6:
            return float(self.energy(d / 3, d, J)), d / 3
        return self.branch(d, Sref, J)

    # scalar derivatives for the continued branches
    def relax_S(self, S, d, it=60):
        for _ in range(it):
            st = self.ES.ev(S, d) / self.ESS.ev(S, d)
            S -= st
            if abs(st) <= 1e-15 * (1 + abs(S)):
                break
        return S

    def fprime(self, S, d, J):
        return self.Ed.ev(S, d) - J * J / (2 * d**3)

    def fsecond(self, S, d, J):
        return self.Edd.ev(S, d) + 3 * J * J / (2 * d**4) - self.ESd.ev(S, d) ** 2 / self.ESS.ev(S, d)

    def P_at(self, d, J, bound=False):
        return float(self.profile(np.array([d]), J, bound)[0][0])


# ============================================================================ item 2, path 2 tools
N_STARTS = 41
S_LO, S_HI = -1.5, 1.5


class Tools2:
    """path 2 of item 2: the model's own evaluation in double, the minimum over S by bounded scalar minimization
    (scipy) from 41 starts in [-1.5, 1.5] (each start the center of a window of one spacing on each side), no
    polynomial roots"""

    def __init__(self, model):
        self.m = model
        self.V00 = model.e(1.0, 0.0) if isinstance(model, ChartTrace) else 0.0
        self.h = (S_HI - S_LO) / (N_STARTS - 1)

    def energy(self, S, d, J):
        return self.m.e(S, d) - self.V00 + J * J / (4 * d * d)

    def min_S(self, d):
        best, Sb = math.inf, None
        f = lambda S: self.m.e(S, d)  # noqa: E731
        for k in range(N_STARTS):
            Sk = S_LO + k * self.h
            r = minimize_scalar(f, bounds=(max(S_LO, Sk - self.h), min(S_HI, Sk + self.h)), method="bounded",
                                options={"xatol": 1e-12})
            if r.fun < best:
                best, Sb = float(r.fun), float(r.x)
        return best - self.V00, Sb

    def P_at(self, d, J):
        v, S = self.min_S(d)
        return v + J * J / (4 * d * d)

    def profile(self, d, J):
        P, Sx = np.empty(len(d)), np.empty(len(d))
        for i, x in enumerate(d):
            v, S = self.min_S(float(x))
            P[i], Sx[i] = v + J * J / (4 * x * x), S
        return P, Sx

    def branch(self, d, Sref, J):
        r = minimize_scalar(lambda S: self.m.e(S, d), bounds=(max(S_LO, Sref - self.h), min(S_HI, Sref + self.h)),
                            method="bounded", options={"xatol": 1e-12})
        return float(r.fun) - self.V00 + J * J / (4 * d * d), float(r.x)

    def relax_S(self, S, d, it=60):
        for _ in range(it):
            st = self.m.e_S(S, d) / self.m.e_SS(S, d)
            S -= st
            if abs(st) <= 1e-15 * (1 + abs(S)):
                break
        return S

    def fprime(self, S, d, J):
        return self.m.e_d(S, d) - J * J / (2 * d**3)

    def fsecond(self, S, d, J):
        return self.m.e_dd(S, d) + 3 * J * J / (2 * d**4) - self.m.e_Sd(S, d) ** 2 / self.m.e_SS(S, d)


# ============================================================================ item 2: the top on either path
STEP_D = 1e-4
JUMP_S = 0.1  # a change of the minimizing S larger than this between the two neighbors of the top is a branch change


def top_newton(tools, x, J, bound=False):
    """the failing input of C-14: the top sought as a zero of P'_J by Newton (central differences of the profile)"""
    Pf = (lambda y: tools.P_at(y, J, bound=True)) if bound else (lambda y: tools.P_at(y, J))
    h = 1e-7
    for _ in range(100):
        p1 = (Pf(x + h) - Pf(x - h)) / (2 * h)
        p2 = (Pf(x + h) - 2 * Pf(x) + Pf(x - h)) / (h * h)
        if p2 == 0 or not math.isfinite(p2):
            break
        x = x - p1 / p2
        if not (0 < x < 3):
            break
    return dict(kind="newton on P' (the failing input)", d_top=float(x),
                P_top=float(Pf(x)) if 0 < x < 3 else float("nan"))


def top_refine(tools, d, P, Sx, i, J, path, bound=False, defect=None):
    """the top at grid node i: a kink by Brent's method on the difference of the two branches' energies to 1e-13 in
    d, a smooth top by Brent's method on the branch to 1e-12; never a zero of a derivative (defect 'newton' is C-14's
    failing input)"""
    if defect == "newton":
        return top_newton(tools, float(d[i]), J, bound)
    lo, hi = float(d[i - 1]), float(d[i + 1])
    br = (lambda x, Sr: tools.branch_bound(x, Sr, J)) if bound else (lambda x, Sr: tools.branch(x, Sr, J))
    if abs(Sx[i + 1] - Sx[i - 1]) > JUMP_S:
        SL, SR = float(Sx[i - 1]), float(Sx[i + 1])

        def diff(x):
            return br(x, SL)[0] - br(x, SR)[0]

        fa, fb = diff(lo), diff(hi)
        if fa * fb > 0:
            raise CodeFault(f"top_refine ({path}): the two branches do not cross between the neighbors of the top")
        dt = brentq(diff, lo, hi, xtol=1e-13, rtol=4 * np.finfo(float).eps, maxiter=200)
        eL, sL = br(dt, SL)
        eR, sR = br(dt, SR)
        return dict(kind="kink", d_top=dt, P_top=min(eL, eR), S_left=sL, S_right=sR)
    Sc = float(Sx[i])
    f = lambda x: -br(x, Sc)[0]  # noqa: E731
    try:
        r = minimize_scalar(f, bracket=(lo, float(d[i]), hi), method="brent", tol=1e-12)
        how = "brent"
        if not lo <= r.x <= hi:
            raise ValueError("left the bracket")
    except ValueError:
        r = minimize_scalar(f, bounds=(lo, hi), method="bounded", options={"xatol": 1e-12})
        how = "bounded"
    e, s = br(float(r.x), Sc)
    return dict(kind="smooth", d_top=float(r.x), P_top=e, S_left=s, S_right=s, method=how)


def barrier(tools, J, d_clock, d_rot, path, P_clock=None, bound=False, step=STEP_D, defect=None, keep_curve=0):
    """B(J) on a grid of step 1e-4 from d_clock to d_rot, the top refined off the grid (the selftest alone passes a
    coarser step; defect 'newton' is C-14's failing input; keep_curve > 0 keeps every keep_curve-th node)"""
    n = int(math.floor((d_rot - d_clock) / step)) + 1
    d = d_clock + step * np.arange(n)
    if path == 1:
        P, Sx = tools.profile(d, J, bound=bound)
    else:
        P, Sx = tools.profile(d, J)
    curve = dict(d=d[::keep_curve].tolist(), P=P[::keep_curve].tolist(), S=Sx[::keep_curve].tolist()) \
        if keep_curve else None
    i = int(np.argmax(P))
    if i == 0 or i == n - 1:
        return dict(B=0.0, top=None, grid_n=n, note="no interior maximum", curve=curve)
    top = top_refine(tools, d, P, Sx, i, J, path, bound=bound, defect=defect)
    Pc = float(P[0]) if P_clock is None else P_clock
    if defect is None and top["P_top"] < P[i] - 1e-12:
        raise CodeFault(f"barrier ({path}): the refined top lies below the grid's largest value")
    return dict(B=top["P_top"] - Pc, P_clock=Pc, top=top, grid_n=n, grid_max_node=float(d[i]), curve=curve)


# ============================================================================ the continued points
NOISE_FLOOR_REL = 1e-9  # the guard of read 2 (section 10): the last 10 steps below this times d


def newton_point(tools, J, d, S, maxit=100, accept_noise_floor=False):
    """Newton on f'(d) = 0 along the branch S(d) continued from S (path-specific tools); ok when converged with
    f'' > 0. accept_noise_floor (the guard written after the code fault of read 1, used only for path 2's points of
    item 2): when the 100 steps end without convergence, the iterate is accepted if its last 10 steps are all below
    1e-9 d and f'' > 0, flagged noise_floor with its last step and residual; nothing that converged changes"""
    steps = []
    for it in range(maxit):
        S = tools.relax_S(S, d)
        f2 = tools.fsecond(S, d, J)
        if not (f2 > 0):
            return dict(ok=False, d=d, S=S, it=it, why="f'' <= 0")
        st = tools.fprime(S, d, J) / f2
        d = d - st
        if not (d > 0):
            return dict(ok=False, d=d, S=S, it=it, why="d <= 0")
        steps.append(abs(st))
        if abs(st) <= 1e-14 * d:
            S = tools.relax_S(S, d)
            return dict(ok=bool(tools.fsecond(S, d, J) > 0), d=d, S=S, it=it, why="")
    if accept_noise_floor and len(steps) >= 10 and max(steps[-10:]) <= NOISE_FLOOR_REL * d:
        S = tools.relax_S(S, d)
        if tools.fsecond(S, d, J) > 0:
            return dict(ok=True, d=d, S=S, it=maxit, why="", noise_floor=True, last_step=float(steps[-1]),
                        last_step_rel=float(steps[-1] / d), residual=float(tools.fprime(S, d, J)))
    return dict(ok=False, d=d, S=S, it=maxit, why="no convergence in 100 steps")


def clock_test(tools, J, d, S):
    """the clock minimum exists at J: Newton converges with f'' > 0, and it lies on the profile within 1e-12"""
    r = newton_point(tools, J, d, S)
    if not r["ok"]:
        return False, r
    fc = tools.energy(r["S"], r["d"], J)
    P = tools.P_at(r["d"], J)
    r["P_minus_fc"] = float(P - fc)
    return bool(abs(P - fc) <= 1e-12), r


def continue_clock(tools, J0, d0, S0, step=0.005, tolJ=1e-6, maxJ=J_CAP):
    """J_* by continuation in J with the step 0.005 from J0, then bisection to 1e-6 (section 3)"""
    ok, r = clock_test(tools, J0, d0, S0)
    if not ok:
        raise CodeFault(f"continue_clock: no clock point at the start J = {J0}: {r}")
    path = [(J0, r["d"], r["S"])]
    J, d, S = J0, r["d"], r["S"]
    ceased = False
    while J + step <= maxJ:
        ok, r = clock_test(tools, J + step, d, S)
        if not ok:
            ceased = True
            break
        J, d, S = J + step, r["d"], r["S"]
        path.append((J, d, S))
    if not ceased:
        return dict(J_star=None, J_star_hi=None, d_end=d, S_end=S, path=path, reached_the_cap=True, cap=maxJ)
    lo, hi, dl, Sl = J, J + step, d, S
    while hi - lo > tolJ:
        mid = (lo + hi) / 2
        ok, r = clock_test(tools, mid, dl, Sl)
        if ok:
            lo, dl, Sl = mid, r["d"], r["S"]
        else:
            hi = mid
    return dict(J_star=lo, J_star_hi=hi, d_end=dl, S_end=Sl, path=path, reached_the_cap=False, cap=maxJ)


def point_near(tools, J, d, S):
    r = newton_point(tools, J, d, S)
    if not r["ok"]:
        raise CodeFault(f"point_near: Newton failed at J = {J} from d = {d}: {r['why']}")
    return r


# ============================================================================ path 1 point energies at 50 digits
def mp_point(E0, J, d, S, dps=50):
    """the stationary point of E0(S, d) + J^2 / 4 d^2 by two-variable Newton at 50 digits from (S, d)"""
    with mp.workdps(dps):
        J = mp.mpf(J)
        S, d = mp.mpf(S), mp.mpf(d)
        ES, Ed = E0.d(0), E0.d(1)
        ESS, ESd, Edd = ES.d(0), ES.d(1), Ed.d(1)
        for _ in range(100):
            g1 = ES.ev_mp(S, d)
            g2 = Ed.ev_mp(S, d) - J**2 / (2 * d**3)
            h11, h12 = ESS.ev_mp(S, d), ESd.ev_mp(S, d)
            h22 = Edd.ev_mp(S, d) + 3 * J**2 / (2 * d**4)
            det = h11 * h22 - h12 * h12
            dS = (g1 * h22 - h12 * g2) / det
            dd = (h11 * g2 - h12 * g1) / det
            S, d = S - dS, d - dd
            if abs(dS) + abs(dd) <= mp.mpf(10) ** (-dps + 8):
                break
        E = E0.ev_mp(S, d) + J**2 / (4 * d * d)
        g1 = ES.ev_mp(S, d)
        g2 = Ed.ev_mp(S, d) - J**2 / (2 * d**3)
        h11, h12 = ESS.ev_mp(S, d), ESd.ev_mp(S, d)
        h22 = Edd.ev_mp(S, d) + 3 * J**2 / (2 * d**4)
        pd = bool(h11 > 0 and h11 * h22 - h12 * h12 > 0)
        res = max(abs(g1), abs(g2))
        ok = bool(pd and d > 0 and res <= mp.mpf(AGREE["item2.mp_residual"]))
        return dict(S=S, d=d, E=E, pd=pd, residual=res, ok=ok)


# ============================================================================ reading (b): saddles and the string
class Grad1:
    """E_J's gradient and Hessian from the path 1 polynomial"""

    def __init__(self, E0, J):
        self.E0, self.J = E0, J
        self.ES, self.Ed = E0.d(0), E0.d(1)
        self.ESS, self.ESd, self.Edd = self.ES.d(0), self.ES.d(1), self.Ed.d(1)

    def E(self, x):
        return self.E0.ev(x[0], x[1]) + (self.J**2 / (4 * x[1] ** 2) if self.J else 0.0)

    def g(self, x):
        S, d = x[0], x[1]
        jt = self.J**2 / (2 * d**3) if self.J else 0.0
        return np.array([self.ES.ev(S, d), self.Ed.ev(S, d) - jt])

    def H(self, x):
        S, d = x[0], x[1]
        jt = 3 * self.J**2 / (2 * d**4) if self.J else 0.0
        return np.array([[self.ESS.ev(S, d), self.ESd.ev(S, d)], [self.ESd.ev(S, d), self.Edd.ev(S, d) + jt]])


def find_stationary(fn, starts, flip=False, require_pos_d=True):
    """Newton with the analytic Jacobian from each start; the converged points with their index (the number of
    negative Hessian eigenvalues; flip: the failing input of C-4, the index of the Hessian with its sign flipped)"""
    found = []
    for x0 in starts:
        x = np.array(x0, float)
        ok = False
        for _ in range(100):
            try:
                st = np.linalg.solve(fn.H(x), fn.g(x))
            except np.linalg.LinAlgError:
                break
            x = x - st
            if not np.all(np.isfinite(x)) or (require_pos_d and x[1] <= 0):
                break
            if np.linalg.norm(st) <= 1e-14 * (1 + np.linalg.norm(x)):
                ok = np.linalg.norm(fn.g(x)) <= 1e-10
                break
        if not ok:
            continue
        if any(np.linalg.norm(x - y["x"]) <= 1e-7 for y in found):
            continue
        ev = np.linalg.eigvalsh(-fn.H(x) if flip else fn.H(x))
        found.append(dict(x=x, E=float(fn.E(x)), index=int((ev < 0).sum()), eig=ev.tolist()))
    return found


def descent_end(fn, x0, T=1e5):
    """steepest descent dx/dt = -grad E from x0, then Newton onto the minimum"""
    def rhs(t, x):
        if x[1] <= 0:
            return np.zeros(2)
        return -fn.g(x)

    def ev_small(t, x):
        return np.linalg.norm(fn.g(x)) - 1e-9 if x[1] > 0 else -1.0
    ev_small.terminal = True
    sol = solve_ivp(rhs, (0, T), x0, method="LSODA", rtol=1e-10, atol=1e-13, events=ev_small)
    x = sol.y[:, -1]
    for _ in range(50):
        try:
            st = np.linalg.solve(fn.H(x), fn.g(x))
        except np.linalg.LinAlgError:
            break
        x = x - st
        if np.linalg.norm(st) <= 1e-14:
            break
    return x


def string_saddle(fn, xa, xb, n=40, maxit=40000, h=1e-3):
    """the simplified string method: n images from xa to xb, gradient steps (each image's step capped at 1e-2 and at
    half its d), reparametrized by arc length each step; the top image polished by Newton"""
    t = np.linspace(0, 1, n)
    path = np.outer(1 - t, xa) + np.outer(t, xb)
    it = 0
    for it in range(1, maxit + 1):
        G = np.asarray(fn.g(path.T)).T
        step = h * G
        nrm = np.linalg.norm(step, axis=1)
        sc = np.minimum(1.0, 1e-2 / np.maximum(nrm, 1e-300))
        sc = np.minimum(sc, np.where(step[:, 1] > 0, 0.5 * path[:, 1] / np.maximum(step[:, 1], 1e-300), 1.0))
        new = path - step * sc[:, None]
        seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(new, axis=0), axis=1))]
        seg /= seg[-1]
        new = np.stack([np.interp(t, seg, new[:, 0]), np.interp(t, seg, new[:, 1])], axis=1)
        move = np.max(np.abs(new - path))
        path = new
        if move <= 1e-10:
            break
    Es = np.asarray(fn.E(path.T))
    k = int(np.argmax(Es))
    x = path[k].copy()
    for _ in range(100):
        try:
            st = np.linalg.solve(fn.H(x), fn.g(x))
        except np.linalg.LinAlgError:
            break
        x = x - st
        if np.linalg.norm(st) <= 1e-15 * (1 + np.linalg.norm(x)):
            break
    return dict(top_unpolished=path[k].tolist(), E_unpolished=float(Es[k]), top=x.tolist(), E_top=float(fn.E(x)),
                iters=it, grad_top=float(np.linalg.norm(fn.g(x))))


GRID_B = [(S, d) for S in np.linspace(-1.0, 1.5, 21) for d in np.linspace(0.02, 2.0, 21)]


def saddle_reading(E0, J, clock_x, rot_x, with_string=False):
    """reading (b) at J: every stationary point of E_J from the 21 x 21 grid, the index-one saddles with the minima
    their descent paths reach, the lowest joining the clock and the rotor; the string at selected J"""
    fn = Grad1(E0, J)
    pts = find_stationary(fn, GRID_B)
    clock_x, rot_x = np.asarray(clock_x, float), np.asarray(rot_x, float)
    Ec = float(fn.E(clock_x))
    sad = []
    for p in pts:
        if p["index"] != 1:
            continue
        H = fn.H(p["x"])
        w, v = np.linalg.eigh(H)
        u = v[:, 0]
        ends = []
        for sg in (1, -1):
            xe = descent_end(fn, p["x"] + sg * 1e-4 * u)
            lab = ("clock" if np.linalg.norm(xe - clock_x) <= 1e-6 * (1 + np.linalg.norm(clock_x)) else
                   "rotor" if np.linalg.norm(xe - rot_x) <= 1e-6 * (1 + np.linalg.norm(rot_x)) else "other")
            ends.append(lab)
        sad.append(dict(x=p["x"].tolist(), E=p["E"], ends=ends))
    joining = [s for s in sad if sorted(s["ends"]) == ["clock", "rotor"]]
    best = min(joining, key=lambda s: s["E"]) if joining else None
    out = dict(J=J, n_points=len(pts), points=[dict(x=p["x"].tolist(), E=p["E"], index=p["index"]) for p in pts],
               saddles=sad, barrier_b=(best["E"] - Ec) if best else None, saddle_b=best)
    if with_string:
        out["string"] = string_saddle(fn, clock_x, rot_x)
    return out


def continue_clock_2d(E0, J0, x0, step=0.005, tolJ=1e-6, maxJ=J_CAP):
    """reading (b)'s J_*: the two-variable clock minimum continued in J while its Hessian is positive definite"""
    def test(J, x):
        fn = Grad1(E0, J)
        x = np.array(x, float)
        for _ in range(100):
            try:
                st = np.linalg.solve(fn.H(x), fn.g(x))
            except np.linalg.LinAlgError:
                return False, x
            x = x - st
            if not np.all(np.isfinite(x)) or x[1] <= 0:
                return False, x
            if np.linalg.norm(st) <= 1e-14 * (1 + np.linalg.norm(x)):
                break
        else:
            return False, x
        ev = np.linalg.eigvalsh(fn.H(x))
        return bool(ev.min() > 0 and np.linalg.norm(fn.g(x)) <= 1e-10), x

    ok, x = test(J0, x0)
    if not ok:
        return dict(J_star=None, why="no clock minimum at the start")
    J = J0
    while J + step <= maxJ:
        ok2, x2 = test(J + step, x)
        if not ok2:
            break
        J, x = J + step, x2
    capped = not (J + step <= maxJ)
    lo, hi, xl = J, J + step, x
    while hi - lo > tolJ and not capped:
        mid = (lo + hi) / 2
        okm, xm = test(mid, xl)
        if okm:
            lo, xl = mid, xm
        else:
            hi = mid
    return dict(J_star=None if capped else lo, x_end=xl.tolist(), reached_the_cap=bool(capped), cap=maxJ)


# ============================================================================ item 2
J_STRING = [1e-8, 1e-6, 1e-4, 1e-3, 0.1, 0.3]


J_CURVES = (1e-6, 0.1, 0.3)  # the profiles kept for the plot of the branches (every 20th node)


def _start_from(cont, J, start, J0):
    if J <= J0:
        return start(J)
    best = max((p for p in cont["path"] if p[0] <= J), key=lambda p: p[0])
    return best[1], best[2]


def item2_on(E0, model, clock_start1, clock_start2, J_profile_fixed, rot_guess=(-0.5, 1.5), n_more=30, log=print,
             readings=True, step=STEP_D, e10_points=ITEM1_E10):
    """item 2 on a potential given by its path 1 polynomial E0 and its path 2 model; clock_start1(J) and
    clock_start2(J) give each path's own start for J <= 1e-3 (item 1's clock point on that path); above 1e-3 each
    path continues its own clock. Path 2 finds its own points, grid and brackets with its own evaluation."""
    t1, t2 = Tools1(E0), Tools2(model)
    J0 = 1e-3
    d01, S01 = clock_start1(J0)
    d02, S02 = clock_start2(J0)
    log("item 2: J_* by continuation, path 1")
    cont1 = continue_clock(t1, J0, d01, S01)
    log("item 2: J_* by continuation, path 2")
    cont2 = continue_clock(t2, J0, d02, S02)
    Jstar = cont1["J_star"] if cont1["J_star"] is not None else math.inf
    Jtop = Jstar if math.isfinite(Jstar) else cont1["cap"]
    more = list(np.logspace(math.log10(J0), math.log10(Jtop), n_more + 2)[1:-1])
    st1 = lambda J: _start_from(cont1, J, clock_start1, J0)  # noqa: E731
    st2 = lambda J: _start_from(cont2, J, clock_start2, J0)  # noqa: E731

    def points(J):
        """the clock and rotor points on each path: path 1 at 50 digits from its double Newton point, path 2 by
        Newton on its own derivatives, its energy its own profile there"""
        dc, Sc = st1(J)
        pc = point_near(t1, J, dc, Sc)
        pr = point_near(t1, J, rot_guess[1], rot_guess[0])
        mc = mp_point(E0, J, pc["d"], pc["S"])
        mr = mp_point(E0, J, pr["d"], pr["S"])
        dc2, Sc2 = st2(J)
        qc = newton_point(t2, J, dc2, Sc2, accept_noise_floor=True)
        qr = newton_point(t2, J, rot_guess[1], rot_guess[0], accept_noise_floor=True)
        if not (qc["ok"] and qr["ok"]):
            raise CodeFault(f"item 2 path 2: no point at J = {J}: {qc['why']} {qr['why']}")
        for which, q, m in (("clock", qc, mc), ("rotor", qr, mr)):
            if q.get("noise_floor") and (J, which) not in flagged:
                E2 = t2.P_at(q["d"], J)
                flagged[(J, which)] = dict(J=J, point=which, last_step=q["last_step"], last_step_rel=q["last_step_rel"],
                                           residual=q["residual"], rel_d_diff=float(abs(q["d"] / m["d"] - 1)),
                                           rel_E_diff=float(abs(E2 / m["E"] - 1)) if m["E"] != 0 else None,
                                           abs_E_diff=float(abs(E2 - m["E"])))
        return pc, pr, mc, mr, qc, qr

    flagged = {}
    log("item 2: the clock and rotor points")
    pts = []
    J_points = [float(J_of(e)) for e in e10_points] + more
    for J in J_points:
        pc, pr, mc, mr, qc, qr = points(J)
        Ec2, Er2 = t2.P_at(qc["d"], J), t2.P_at(qr["d"], J)
        pts.append(dict(J=J, clock1=dict(d=mstr(mc["d"], 20), S=mstr(mc["S"], 20), E=mstr(mc["E"], 25), ok=mc["ok"],
                                         residual=mstr(mc["residual"], 5)),
                        rotor1=dict(d=mstr(mr["d"], 20), S=mstr(mr["S"], 20), E=mstr(mr["E"], 25), ok=mr["ok"],
                                    residual=mstr(mr["residual"], 5)),
                        clock2=dict(d=qc["d"], S=qc["S"], E=Ec2, noise_floor=bool(qc.get("noise_floor"))),
                        rotor2=dict(d=qr["d"], S=qr["S"], E=Er2, noise_floor=bool(qr.get("noise_floor"))),
                        below1=bool(mr["E"] < mc["E"]), below2=bool(Er2 < Ec2),
                        rotor_over_J2_9=float(mr["E"] / (mp.mpf(J) ** 2 / 9)),
                        W_path1=float(mp.mpf(J) / (2 * mc["d"] ** 2))))
    J_prof = sorted(set([float(x) for x in J_profile_fixed] + more))
    log(f"item 2: profiles at {len(J_prof)} values of J")
    profiles = []
    for J in J_prof:
        if J >= Jstar:
            profiles.append(dict(J=J, B1=0.0, B2=0.0, top1=None, top2=None, past_J_star=True,
                                 note="at or past J_*: the clock has ceased"))
            continue
        pc, pr, mc, mr, qc, qr = points(J)
        keep = 20 if any(abs(J / x - 1) < 1e-9 for x in J_CURVES) else 0
        b1 = barrier(t1, J, pc["d"], pr["d"], 1, step=step, keep_curve=keep)
        b2 = barrier(t2, J, qc["d"], qr["d"], 2, step=step)
        rec = dict(J=J, d_clock1=pc["d"], d_rot1=pr["d"], d_clock2=qc["d"], d_rot2=qr["d"], B1=b1["B"],
                   top1=b1["top"], B2=b2["B"], top2=b2["top"], grid_n1=b1["grid_n"], grid_n2=b2["grid_n"],
                   curve1=b1["curve"], past_J_star=False)
        if readings:
            ba = barrier(t1, J, pc["d"], 1.5, 1, bound=True, step=step)
            rec["reading_a"] = dict(B=ba["B"], top=ba["top"])
        profiles.append(rec)
        if log:
            log(f"  J = {J:.3e}: B1 = {b1['B']:.12f}, B2 = {b2['B']:.12f}")
    parts = {"C-14": c14_parts(profiles)}
    out = dict(J_star_1=cont1["J_star"], J_star_2=cont2["J_star"], cap=cont1["cap"],
               J_star_1_capped=cont1["reached_the_cap"], J_star_2_capped=cont2["reached_the_cap"],
               cont_path1=cont1["path"], cont_path2=cont2["path"], points=pts, profiles=profiles, J_more=more,
               control_parts=parts,
               noise_floor=dict(rule="read 2's guard (section 10): path 2's points of item 2 accepted when 100 steps "
                                     "fail and the last 10 steps are below 1e-9 d with f'' > 0",
                                count=len(flagged), charges=sorted({k[0] for k in flagged}),
                                points=[flagged[k] for k in sorted(flagged)]))
    if readings:
        log("item 2: reading (a) J_*, reading (b)")
        ta = _BoundTools(t1)
        try:
            conta = continue_clock(ta, J0, d01, S01)
            out["reading_a_J_star"] = conta["J_star"]
            out["reading_a_capped"] = conta["reached_the_cap"]
        except CodeFault as exc:
            out["reading_a_J_star"] = None
            out["reading_a_J_star_note"] = str(exc)
        rb = []
        for J in J_prof:
            if J >= Jstar:
                continue
            dc, Sc = st1(J)
            pc = point_near(t1, J, dc, Sc)
            pr = point_near(t1, J, rot_guess[1], rot_guess[0])
            rb.append(saddle_reading(E0, J, (pc["S"], pc["d"]), (pr["S"], pr["d"]),
                                     with_string=any(abs(J / x - 1) < 1e-9 for x in J_STRING)))
        out["reading_b"] = rb
        out["reading_b_J_star"] = continue_clock_2d(E0, J0, (S01, d01))
    return out


def c14_parts(profiles):
    """C-14's part on (E1): the two paths' B within 1e-10 and d_top within 1e-7 at every profile below J_*; a part
    that compared nothing is not met"""
    c14 = []
    for p in profiles:
        if p["past_J_star"]:
            continue
        okB = abs(p["B1"] - p["B2"]) <= AGREE["C-14.B"]
        t1_, t2_ = p["top1"], p["top2"]
        okT = (t1_ is None and t2_ is None) or (t1_ is not None and t2_ is not None
                                                 and abs(t1_["d_top"] - t2_["d_top"]) <= AGREE["C-14.top"])
        c14.append(dict(J=p["J"], dB=abs(p["B1"] - p["B2"]),
                        d_top_diff=(abs(t1_["d_top"] - t2_["d_top"]) if (t1_ and t2_) else None),
                        okB=bool(okB), okT=bool(okT)))
    some = len(c14) > 0
    return [dict(part="item 2: (E1) B on the two paths within 1e-10 at every profile below J_*",
                 met=bool(some and all(c["okB"] for c in c14)), compared=len(c14), detail=c14),
            dict(part="item 2: (E1) d_top on the two paths within 1e-7 at every profile below J_*",
                 met=bool(some and all(c["okT"] for c in c14)), compared=len(c14))]


class _BoundTools:
    """reading (a)'s continuation: path 1 tools whose profile carries the bound S >= d/3"""

    def __init__(self, t1):
        self.t1 = t1

    def __getattr__(self, k):
        return getattr(self.t1, k)

    def P_at(self, d, J):
        return self.t1.P_at(d, J, bound=True)


def item2(item1_rows, log=print, ABC=TEXTBOOK, fixed=None, n_more=30, step=STEP_D):
    """item 2: the clock branch is metastable, on (E1) with the textbook constants (the selftest alone passes other
    constants, fewer values of J and a coarser step)"""
    A, B, C = ABC
    Vs = sym_V_chart(A, B, C)
    E0 = poly_Sd(Vs)
    model = ChartTrace(A, B, C)
    rot_exact = sp.simplify(Vs.subs({SS: sp.Rational(-1, 2), DD: sp.Rational(3, 2)}) - Vs.subs({SS: 1, DD: 0}))
    # path 2 of the vacuum-energy identity: the trace evaluation in exact rationals
    rot_trace = model.e(Fraction(-1, 2), Fraction(3, 2)) - model.e(Fraction(1), Fraction(0))
    rows = {r["e10"]: r for r in item1_rows}

    def start(J, pth):
        r = rows[int(round(10 * math.log10(J)))]
        return float(mp.mpf(r[pth]["d"])), 1.0 + float(mp.mpf(r[pth]["s"]))

    fixed = [10.0**e for e in range(-12, -2)] + [0.1, 0.3] if fixed is None else fixed
    out = item2_on(E0, model, lambda J: start(J, "p1"), lambda J: start(J, "p2"), fixed, log=log, n_more=n_more,
                   step=step, e10_points=sorted(rows))
    out["V_rot_minus_V_vac_symbolic"] = str(rot_exact)
    out["V_rot_minus_V_vac_trace"] = str(rot_trace)
    fn0 = Grad1(E0, 0.0)
    starts0 = [(S, d) for S in np.linspace(-1.0, 1.5, 21) for d in np.linspace(-2.0, 2.0, 41)]
    out["stationary_J0"] = [dict(x=p["x"].tolist(), E=p["E"], index=p["index"])
                            for p in find_stationary(fn0, starts0, require_pos_d=False)]
    out["numbers"] = item2_numbers(out)
    return out


def _prof(out, J):
    for p in out["profiles"]:
        if abs(p["J"] / J - 1) < 1e-9:
            return p
    raise CodeFault(f"no profile at J = {J}")


def _pt(out, J):
    for p in out["points"]:
        if abs(p["J"] / J - 1) < 1e-9:
            return p
    raise CodeFault(f"no point at J = {J}")


def item2_numbers(out):
    g = ["C-1", "C-2", "C-4", "C-14"]
    p3 = _pt(out, 1e-3)
    p6 = _prof(out, 1e-6)
    rot_ok = out["V_rot_minus_V_vac_symbolic"] == "0"
    Er1, Ec1 = float(mp.mpf(p3["rotor1"]["E"])), float(mp.mpf(p3["clock1"]["E"]))
    nums = [
        dict(id="2.V_rot", item=2, what="V(-1/2, 3/2) - V(1, 0)", review="exactly the vacuum energy",
             bar=BARS["2.V_rot"], deciding=out["V_rot_minus_V_vac_symbolic"],
             deciding_equal=bool(rot_ok), second=out["V_rot_minus_V_vac_trace"],
             second_err=abs(float(sp.Rational(out["V_rot_minus_V_vac_trace"]))), second_tol=BARS["2.V_rot"]["second_tol"],
             agree=bool(rot_ok == (out["V_rot_minus_V_vac_trace"] == "0")),
             agree_rule="the trace evaluation in exact rationals", both_paths=False, guards=g, valid_deciding=True),
        dict(id="2.E_rot", item=2, what="the rotor's energy at J = 1e-3", review="1.1e-7", bar=BARS["2.E_rot"],
             deciding=Er1, second=p3["rotor2"]["E"], agree=bool(abs(Er1 - p3["rotor2"]["E"]) <= AGREE["item2.E"]),
             agree_rule="1e-10 between the paths (C-14's energy bar, a reading)", both_paths=False, guards=g,
             valid_deciding=bool(p3["rotor1"]["ok"])),
        dict(id="2.E_clock", item=2, what="the clock's energy at J = 1e-3", review="6.1e-4", bar=BARS["2.E_clock"],
             deciding=Ec1, second=p3["clock2"]["E"], agree=bool(abs(Ec1 - p3["clock2"]["E"]) <= AGREE["item2.E"]),
             agree_rule="1e-10 between the paths (C-14's energy bar, a reading)", both_paths=False, guards=g,
             valid_deciding=bool(p3["clock1"]["ok"])),
        dict(id="2.rotor_below", item=2, what="the rotor below the clock at every J up to J_*", review="at every J",
             bar=BARS["2.rotor_below"], deciding_ok=all(p["below1"] for p in out["points"]),
             second_ok=all(p["below2"] for p in out["points"]),
             agree=bool(all(p["below1"] for p in out["points"]) == all(p["below2"] for p in out["points"])),
             agree_rule="both paths read the same", both_paths=False, guards=g,
             valid_deciding=bool(all(p["clock1"]["ok"] and p["rotor1"]["ok"] for p in out["points"]))),
        dict(id="2.B_1e-6", item=2, what="B at J = 1e-6", review="0.177", bar=BARS["2.B_1e-6"], deciding=p6["B1"],
             second=p6["B2"], agree=bool(abs(p6["B1"] - p6["B2"]) <= AGREE["C-14.B"]),
             agree_rule="C-14: the two paths' B within 1e-10", both_paths=False, guards=g, valid_deciding=True),
        dict(id="2.dtop_1e-6", item=2, what="d_top at J = 1e-6", review="0.71", bar=BARS["2.dtop_1e-6"],
             deciding=p6["top1"]["d_top"] if p6["top1"] else None,
             second=p6["top2"]["d_top"] if p6["top2"] else None,
             agree=bool(p6["top1"] and p6["top2"] and abs(p6["top1"]["d_top"] - p6["top2"]["d_top"])
                        <= AGREE["C-14.top"]),
             agree_rule="C-14: the two paths' d_top within 1e-7", both_paths=False, guards=g, valid_deciding=True),
    ]
    for J in (0.1, 0.3):
        p = _prof(out, J)
        key = f"2.B_{J}"
        nums.append(dict(id=key, item=2, what=f"B at J = {J}", review=str(BARS[key]["ref"]), bar=BARS[key],
                         deciding=p["B1"], second=p["B2"], agree=bool(abs(p["B1"] - p["B2"]) <= AGREE["C-14.B"]),
                         agree_rule="C-14: the two paths' B within 1e-10", both_paths=False, guards=g,
                         valid_deciding=True))
    j1, j2 = out["J_star_1"], out["J_star_2"]
    nums.append(dict(id="2.J_star", item=2, what="J_*", review="near 0.7", bar=BARS["2.J_star"],
                     deciding=j1, second=j2,
                     no_end=dict(path1=j1 is None, path2=j2 is None, cap=out["cap"],
                                 note="no end of the clock found up to J = cap (the cap is a choice of the code)"),
                     agree=bool(j1 is not None and j2 is not None and abs(j1 - j2) <= AGREE["item2.J_star"]),
                     agree_rule="the continuation on path 2's evaluation within 1e-5 (C-14's J_* bar, a reading)",
                     both_paths=False, guards=g, valid_deciding=True))
    return nums


# ============================================================================ item 3
def series_path1(Vexpr, S0=1, order_d=6):
    """(E5) path 1: S(d) = S0 + s1 d^2 + s2 d^4 from dV/dS = 0 order by order, substituted, the series to d^6 in exact
    rationals; kappa_frozen from the fourth derivative at S0"""
    x = sp.symbols("x")  # x = d^2
    s1, s2 = sp.symbols("s1 s2")
    V = sp.expand(Vexpr)
    Vx = V.subs(DD, sp.sqrt(x))
    gS = sp.expand(sp.diff(V, SS).subs(DD, sp.sqrt(x)).subs(SS, S0 + s1 * x + s2 * x**2))
    ser = sp.expand(sp.series(gS, x, 0, 3).removeO())
    c0 = ser.coeff(x, 0)
    sol1 = sp.solve(ser.coeff(x, 1), s1)
    if c0 != 0 or len(sol1) != 1:
        raise CodeFault("series_path1: the vacuum is not stationary or s1 is not unique")
    sol2 = sp.solve(ser.coeff(x, 2).subs(s1, sol1[0]), s2)
    Seff = S0 + sol1[0] * x + sol2[0] * x**2
    Veff = sp.expand(sp.series(Vx.subs(SS, Seff), x, 0, order_d // 2 + 1).removeO())
    v0 = Vexpr.subs({SS: S0, DD: 0})
    coeffs = [sp.nsimplify(Veff.coeff(x, k)) for k in range(order_d // 2 + 1)]
    if sp.simplify(coeffs[0] - v0) != 0:
        raise CodeFault("series_path1: the constant term is not V(S0, 0)")
    kfr = sp.nsimplify(sp.diff(Vexpr.subs(SS, S0), DD, 4).subs(DD, 0) / 24)
    return dict(s1=sol1[0], s2=sol2[0], c2=coeffs[1], kappa=coeffs[2], c6=coeffs[3], kappa_frozen=kfr)


FIT_WINDOWS = ("0.01", "0.03", "0.1")


def fit_path2(model, dps=40, frozen=False, windows=FIT_WINDOWS, npts=24):
    """(E5) path 2: at 24 values of d in (0, w], V minimized over S by Newton at 40 digits (S held at 1 when frozen),
    V_eff - V(1, 0) fitted by an even polynomial with the powers 2, 4, 6, 8 (least squares at 40 digits)"""
    out = {}
    with mp.workdps(dps):
        one = mp.mpf(1)
        V00 = model.e(one, mp.mpf(0))
        for w in windows:
            W = mp.mpf(w)
            ds = [W * k / npts for k in range(1, npts + 1)]
            ys = []
            S = one
            for d in ds:
                if not frozen:
                    for _ in range(200):
                        st = model.e_S(S, d) / model.e_SS(S, d)
                        S = S - st
                        if abs(st) <= mp.mpf(10) ** (-dps + 3):
                            break
                    Sx = S
                else:
                    Sx = one
                ys.append(model.e(Sx, d) - V00)
            Amat = mp.matrix([[d**2, d**4, d**6, d**8] for d in ds])
            sol, res = mp.qr_solve(Amat, mp.matrix(ys))
            out[w] = dict(c2=sol[0], kappa=sol[1], c6=sol[2], c8=sol[3], residual=res)
    return out


def item3_on(Vexpr, model, kappa_review, kfr_review, log=print):
    s1 = series_path1(Vexpr)
    f2 = fit_path2(model)
    f2f = fit_path2(model, frozen=True)
    with mp.workdps(40):
        k1 = mp.mpf(int(s1["kappa"].p)) / int(s1["kappa"].q)
        kf1 = mp.mpf(int(s1["kappa_frozen"].p)) / int(s1["kappa_frozen"].q)
        ks = [f2[w]["kappa"] for w in FIT_WINDOWS]
        kfs = [f2f[w]["kappa"] for w in FIT_WINDOWS]
        spread = max(abs(a - b) for a in ks for b in ks)
        spread_f = max(abs(a - b) for a in kfs for b in kfs)
        dk = max(abs(k - k1) for k in ks)
        dkf = max(abs(k - kf1) for k in kfs)
        kr = mp.mpf(int(kappa_review.p)) / int(kappa_review.q)
        kfr = mp.mpf(int(kfr_review.p)) / int(kfr_review.q)
        d_rev = max(abs(k - kr) for k in ks)
        d_rev_f = max(abs(k - kfr) for k in kfs)
    k2_rep = ks[FIT_WINDOWS.index("0.03")]
    return dict(series=dict(s1=str(s1["s1"]), s2=str(s1["s2"]), c2=str(s1["c2"]), kappa=str(s1["kappa"]),
                            c6=str(s1["c6"]), kappa_frozen=str(s1["kappa_frozen"])),
                fit={w: {k: mstr(v, 25) for k, v in f2[w].items()} for w in FIT_WINDOWS},
                fit_frozen={w: {k: mstr(v, 25) for k, v in f2f[w].items()} for w in FIT_WINDOWS},
                kappa_path1=s1["kappa"], kappa_frozen_path1=s1["kappa_frozen"],
                k_windows=[float(k) for k in ks], kf_windows=[float(k) for k in kfs],
                spread=float(spread), spread_frozen=float(spread_f), dk=float(dk), dkf=float(dkf),
                dev_review=float(d_rev), dev_review_frozen=float(d_rev_f), kappa2=float(k2_rep))


def item3(log=print, ABC=TEXTBOOK):
    """item 3: the relaxed quartic on (E1) with the textbook constants (the selftest alone passes others)"""
    A, B, C = ABC
    Vs = sym_V_chart(A, B, C)
    model = ChartTrace(A, B, C)
    kr, kfr = sp.Rational(BARS["3.kappa"]["value"]), sp.Rational(BARS["3.kappa_frozen"]["value"])
    r = item3_on(Vs, model, kr, kfr, log=log)
    k1, kf1 = r.pop("kappa_path1"), r.pop("kappa_frozen_path1")
    r["kappa_path1"], r["kappa_frozen_path1"] = str(k1), str(kf1)
    tol = AGREE["item3.fit"]
    agree_k = bool(r["dk"] <= tol and r["spread"] <= tol)
    agree_kf = bool(r["dkf"] <= tol and r["spread_frozen"] <= tol)
    lam1 = float(16 * k1)
    ref = BARS["3.lambda4"]["ref"]
    lam2s = [16 * k for k in r["k_windows"]]
    lam2 = max(lam2s, key=lambda v: abs(v - ref))
    g = ["C-6"]
    r["review_decimal"] = dict(review=-0.0709, openwave=float(k1), difference=float(-0.0709 - float(k1)))
    r["numbers"] = [
        dict(id="3.kappa", item=3, what="kappa", review="-17/240", bar=BARS["3.kappa"],
             deciding=str(k1), deciding_equal=bool(k1 == kr), second=r["kappa2"],
             second_err=r["dev_review"], second_tol=BARS["3.kappa"]["second_tol"], agree=agree_k,
             agree_rule="path 2 within 1e-8 of path 1 on every window, the windows within 1e-8",
             both_paths=False, guards=g, valid_deciding=True),
        dict(id="3.kappa_frozen", item=3, what="kappa_frozen", review="+1/16", bar=BARS["3.kappa_frozen"],
             deciding=str(kf1), deciding_equal=bool(kf1 == kfr), second=r["kf_windows"][1],
             second_err=r["dev_review_frozen"], second_tol=BARS["3.kappa_frozen"]["second_tol"], agree=agree_kf,
             agree_rule="the fit with S held at 1 within 1e-8 of path 1 on every window", both_paths=False,
             guards=g, valid_deciding=True),
        dict(id="3.lambda4", item=3, what="lambda_4 = 16 kappa", review="-1.13", bar=BARS["3.lambda4"],
             deciding=lam1, second=lam2, agree=agree_k, agree_rule="as kappa", both_paths=False, guards=g,
             valid_deciding=True),
    ]
    return r


# ============================================================================ selftests (toys of their own)
def _ok(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {detail}")
    return bool(cond)


SELF_A = dict(V0=-0.3, k=0.9, K=1.7, g=-0.3, c=0.08)   # a toy A of the selftest (not a control's input)
SELF_B = 0.11
SELF_KINK = (0.6, 0.35, 0.413579)
SELF_SMOOTH = (0.2, 1.3)


def selftest_item1():
    res = []
    VA = sym_toyA(**SELF_A)
    P = poly_su(VA)
    m2 = ToyA2(**SELF_A)
    kk = {k: SELF_A[k] for k in ("k", "K", "g", "c")}
    worst1 = worst2d = worst2s = mp.mpf(0)
    for e in (-120, -95, -60, -31):
        r = p1_solve(P, lambda: J_of(e), 50)
        with mp.workdps(50):
            dc, sc = toyA_closed(J_of(e), **kk)
            worst1 = max(worst1, abs(r["d"] / dc - 1))
        q = p2_solve(m2, lambda: J_of(e), 50)
        with mp.workdps(50):
            worst2d = max(worst2d, abs(q["d"] / dc - 1))
            worst2s = max(worst2s, abs(q["s"] / sc - 1))
        res.append(_ok(f"toy A path 1 accepted at e10 = {e}", r["ok"]))
    res.append(_ok("toy A path 1 within 1e-30 of the closed form", worst1 <= mp.mpf(10) ** -30, mstr(worst1, 3)))
    res.append(_ok("toy A path 2 d within 1e-6", worst2d <= 1e-6, mstr(worst2d, 3)))
    res.append(_ok("toy A path 2 S - 1 within 1e-6", worst2s <= 1e-6, mstr(worst2s, 3)))
    with mp.workdps(50):
        dc, sc = toyA_closed(J_of(-120), **kk)
    qf = p2_solve(m2, lambda: J_of(-120), floatmode=True)
    with mp.workdps(50):
        errf = abs(mp.mpf(qf["d"]) / dc - 1)
    res.append(_ok("failing input: path 2 in double misses d by more than 1e-6 at J = 1e-12", errf > 1e-6,
                   mstr(errf, 3)))
    sf = simplex_float(m2, lambda: J_of(-120))
    with mp.workdps(50):
        errs = abs(mp.mpf(sf["s"]) / sc - 1)
    res.append(_ok("failing input: the simplex on the double-cast energy misses S - 1 by more than 1e-6",
                   errs > 1e-6, mstr(errs, 3)))
    fc = fixed_charge_check(SELF_A, SELF_B, [-120, -100, -80, -60, -40], [-5, 0, 5])
    res.append(_ok("C-2's machinery on the selftest's toys: known answer, failing inputs",
                   fc["known_met"] and fc["failing_input"]["fails"], str(fc["failing_input"])))
    res.append(_ok("added check: toy A at large charges reads the bar exceeded",
                   fc["added_check_not_of_the_plan"]["reads_exceeded"],
                   str(fc["added_check_not_of_the_plan"]["law"]["reasons"])))
    # the law function must hold on toy A at small charges, and must not read 'holds' with V_dd <= 0
    Js, dA, wA = [], [], []
    for e in (-120, -110, -100):
        r = p1_solve(P, lambda: J_of(e), 50)
        Js.append(J_of(e))
        dA.append(r["d"])
        wA.append(r["W"])
    ltA = law_verdict(Js, dA, wA, 2 * P.d(1).ev_mp(mp.mpf(0), mp.mpf(0)))
    res.append(_ok("toy A: the law function reads that the law holds at small J", ltA["holds"],
                   f"{ltA['max_dev_d']:.2e}"))
    ltZ = law_verdict(Js, dA, wA, 0)
    res.append(_ok("the law function with V_dd = 0 does not read 'holds'", not ltZ["holds"], str(ltZ["reasons"])))
    # the two evaluations of a chart with non-textbook constants agree; V_dd two ways
    Ab, Bb, Cb = sp.Rational(-2), sp.Rational(3, 2), sp.Rational(7, 10)
    Vc = sym_V_chart(Ab, Bb, Cb)
    P2 = Poly2.from_expr(Vc, SS, DD)
    mc = ChartTrace(-2, 1.5, 0.7)
    rng = np.random.default_rng(5)
    with mp.workdps(50):
        Ab_, Bb_, Cb_ = mp.mpf(-2), mp.mpf("1.5"), mp.mpf("0.7")
        mcm = ChartTrace(Ab_, Bb_, Cb_)
        errs = []
        for _ in range(20):
            S, d = mp.mpf(rng.uniform(-1.5, 1.5)), mp.mpf(rng.uniform(-2, 2))
            errs.append(abs(P2.ev_mp(S, d) - mcm.e(S, d)))
            gS = P2.d(0).ev_mp(S, d) - mcm.e_S(S, d)
            gd = P2.d(1).ev_mp(S, d) - mcm.e_d(S, d)
            hh = [P2.d(0).d(0).ev_mp(S, d) - mcm.e_SS(S, d), P2.d(0).d(1).ev_mp(S, d) - mcm.e_Sd(S, d),
                  P2.d(1).d(1).ev_mp(S, d) - mcm.e_dd(S, d)]
            errs += [abs(gS), abs(gd)] + [abs(x) for x in hh]
        res.append(_ok("the polynomial and the trace evaluations agree (value, gradient, Hessian)",
                       max(errs) < mp.mpf(10) ** -40, mstr(max(errs), 3)))
    vs = vdd_symbolic(Ab, Bb, Cb)
    res.append(_ok("V_dd symbolic equals A/2 + B/2 + 3C/4 at S = 1", vs == sp.nsimplify(Ab / 2 + Bb / 2 + 3 * Cb / 4),
                   str(vs)))
    with mp.workdps(50):
        vf = vdd_difference(mcm)
        exact = mp.mpf(-1) + mp.mpf("1.5") / 2 + 3 * mp.mpf("0.7") / 4
        res.append(_ok("V_dd by the difference path within 1e-20", abs(vf - exact) < 1e-20, mstr(vf - exact, 3)))
    c2 = chart2_identity(seed=123)
    res.append(_ok("the second chart's identity (symbolic and numeric)", c2["symbolic"] and c2["numeric_ok"],
                   str([o["err"] for o in c2["numeric"]])))
    return all(res)


def mp_bracket_root(f, lo, hi):
    """a root of f in [lo, hi] at the working precision (Illinois on a sign change); a fault if none is bracketed"""
    if f(lo) * f(hi) > 0:
        raise CodeFault("mp_bracket_root: no sign change on the bracket")
    return mp.findroot(f, (lo, hi), solver="illinois")


def _kink_tools(beta, kap, d0):
    return Tools1(Poly2.from_expr(sym_kink_toy(beta, kap, d0), SS, DD)), Tools2(KinkToy2(beta, kap, d0))


def kink_check(beta, kap, d0, Js=(0.01, 0.1), step=STEP_D):
    """the C-14 instrument check on the kink toy (the constants given by the caller): the top, its value, the clock
    against a 50-digit root on its branch, J_* by the continuation against sqrt(2 beta d0^3); both paths"""
    t1, t2 = _kink_tools(beta, kap, d0)
    rows = []
    for J in Js:
        dc_guess = (J * J / (2 * beta)) ** (1 / 3)
        with mp.workdps(50):
            b, k, dz, Jm = mp.mpf(str(beta)), mp.mpf(str(kap)), mp.mpf(str(d0)), mp.mpf(str(J))

            def fp(x):
                S = mp.findroot(lambda s: 4 * s**3 - 4 * s + b * (x - dz), mp.mpf(1))
                return b * S + 4 * k * (x - dz) ** 3 - Jm**2 / (2 * x**3)
            dmp = mp_bracket_root(fp, mp.mpf(dc_guess) / 2, mp.mpf(dc_guess) * 2)
        pc = point_near(t1, J, dc_guess, 1.0)
        pr = point_near(t1, J, 1.0, -1.0)
        rec = dict(J=J, clock1=pc["d"], clock_mp=float(dmp), clock_err=abs(pc["d"] - float(dmp)))
        for name, t in (("p1", t1), ("p2", t2)):
            b_ = barrier(t, J, pc["d"], pr["d"], 1 if name == "p1" else 2, step=step)
            top = b_["top"]
            rec[name] = dict(kind=top["kind"] if top else None, top_err=abs(top["d_top"] - d0) if top else None,
                             value_err=abs(top["P_top"] - J * J / (4 * d0 * d0)) if top else None, B=b_["B"],
                             node_offset=((b_["grid_max_node"] - d0) / step) if top else None)
        rows.append(rec)
    c1 = continue_clock(t1, Js[0], rows[0]["clock1"], 1.0)
    c2 = continue_clock(t2, Js[0], rows[0]["clock1"], 1.0)
    Jc = math.sqrt(2 * beta * d0**3)

    def top_ok(r):
        return (r["kind"] == "kink" and r["top_err"] is not None and r["top_err"] <= C14_BARS["top"]
                and r["value_err"] <= C14_BARS["value"])
    known = (all(top_ok(r["p1"]) and top_ok(r["p2"]) and r["clock_err"] <= C14_BARS["clock"] for r in rows)
             and c1["J_star"] is not None and c2["J_star"] is not None
             and abs(c1["J_star"] - Jc) <= C14_BARS["J_star"] and abs(c2["J_star"] - Jc) <= C14_BARS["J_star"])
    # the failing inputs, through the instrument with the defect switched in, read by the same comparison
    J = Js[0]
    pc = point_near(t1, J, rows[0]["clock1"], 1.0)
    pr = point_near(t1, J, 1.0, -1.0)
    bn = barrier(t1, J, pc["d"], pr["d"], 1, step=step, defect="newton")
    tn = bn["top"]
    rn = dict(kind=tn["kind"], top_err=abs(tn["d_top"] - d0) if math.isfinite(tn["d_top"]) else math.inf,
              value_err=abs(tn["P_top"] - J * J / (4 * d0 * d0)) if math.isfinite(tn["P_top"]) else math.inf)
    newton_fails = not (rn["top_err"] <= C14_BARS["top"] and rn["value_err"] <= C14_BARS["value"])
    jb = bracket_minimizer_Jstar(beta, kap, d0, J0=Js[0])
    bracket_fails = not (abs(jb - Jc) <= C14_BARS["J_star"])
    fails = bool(newton_fails and bracket_fails)
    return dict(met=bool(known and fails), known_met=bool(known), rows=rows, J_star_1=c1["J_star"],
                J_star_2=c2["J_star"], J_star_closed=Jc,
                failing_input=dict(newton_on_P_prime=dict(read=rn, fails=bool(newton_fails)),
                                   bracket_minimizer=dict(J_star=jb, fails=bool(bracket_fails)), fails=fails))


def bracket_minimizer_Jstar(beta, kap, d0, J0=0.01):
    """the failing input of C-14: the clock's end found by a minimizer of the profile over [d/2, 2d], which can reach
    past the top"""
    t1, _ = _kink_tools(beta, kap, d0)

    def exists(J, dprev):
        lo, hi = 0.5 * dprev, min(2 * dprev, 1.5)
        r = minimize_scalar(lambda x: t1.P_at(x, J), bounds=(lo, hi), method="bounded", options={"xatol": 1e-13})
        x = r.x
        interior = lo + 1e-9 < x < hi - 1e-9
        h = 1e-6
        ismin = t1.P_at(x - h, J) > t1.P_at(x, J) < t1.P_at(x + h, J)
        onclock = t1.profile(np.array([x]), J)[1][0] > 0
        return interior and ismin and onclock, x
    J, dp = J0, (J0 * J0 / (2 * beta)) ** (1 / 3)
    while True:
        ok, x = exists(J + 0.005, dp)
        if not ok:
            break
        J, dp = J + 0.005, x
    lo, hi = J, J + 0.005
    while hi - lo > 1e-6:
        mid = (lo + hi) / 2
        ok, x = exists(mid, dp)
        if ok:
            lo, dp = mid, x
        else:
            hi = mid
    return lo


def selftest_item2():
    res = []
    beta, kap, d0 = SELF_KINK
    kc = kink_check(beta, kap, d0, step=5e-4)
    for r in kc["rows"]:
        print(f"    J = {r['J']}: p1 {r['p1']}  p2 {r['p2']}  clock err {r['clock_err']:.2e}")
    print(f"    J_* {kc['J_star_1']:.7f} {kc['J_star_2']:.7f} closed {kc['J_star_closed']:.7f}")
    res.append(_ok("kink toy: top, value, clock, J_* on both paths", kc["known_met"]))
    res.append(_ok("failing inputs (Newton on P', the bracket minimizer) read and fail", kc["failing_input"]["fails"],
                   str(kc["failing_input"])))
    # the smooth toy: the top and J_* by the fold
    eps, a = SELF_SMOOTH
    E0 = Poly2.from_expr(sym_smooth_toy(eps, a), SS, DD)
    t1, t2 = Tools1(E0), Tools2(SmoothToy2(eps, a))
    for J in (0.003, 0.05):
        with mp.workdps(50):
            Jm, am = mp.mpf(str(J)), mp.mpf(str(a))
            hp = lambda x: am * (2 * x * (1 - x) ** 2 - 2 * x * x * (1 - x)) - Jm**2 / (2 * x**3)  # noqa: E731
            top = mp_bracket_root(hp, mp.mpf("0.4"), mp.mpf("0.6"))
            g0 = mp.mpf((J * J / (4 * a)) ** 0.25)
            clk = mp_bracket_root(hp, g0 / 2, g0 * 2)
            hval = lambda x: am * x * x * (1 - x) ** 2 + Jm**2 / (4 * x * x)  # noqa: E731
            Bc = float(hval(top) - hval(clk))
        Smin = -1.0
        pc = point_near(t1, J, float(clk), Smin)
        pr = point_near(t1, J, 1.0, Smin)
        b1 = barrier(t1, J, pc["d"], pr["d"], 1, step=5e-4)
        b2 = barrier(t2, J, pc["d"], pr["d"], 2, step=5e-4)
        res.append(_ok(f"smooth toy J = {J}: path 1 top within 1e-8 and B within 1e-12",
                       b1["top"]["kind"] == "smooth" and abs(b1["top"]["d_top"] - float(top)) < 1e-8
                       and abs(b1["B"] - Bc) < 1e-12, f"{b1['top']['d_top'] - float(top):.1e} {b1['B'] - Bc:.1e}"))
        res.append(_ok(f"smooth toy J = {J}: path 2 top within 1e-7 of path 1, B within 1e-10",
                       abs(b2["top"]["d_top"] - b1["top"]["d_top"]) < 1e-7 and abs(b2["B"] - b1["B"]) < 1e-10,
                       f"{b2['top']['d_top'] - b1['top']['d_top']:.1e} {b2['B'] - b1['B']:.1e}"))
    # J_* by the fold: J^2 = max 2 d^3 h'(d) on (0, 1/2)
    with mp.workdps(50):
        am = mp.mpf(str(a))
        g = lambda x: 2 * x**3 * am * (2 * x * (1 - x) ** 2 - 2 * x * x * (1 - x))  # noqa: E731
        xm = mp.findroot(lambda x: mp.diff(g, x), mp.mpf("0.3"))
        Jf = float(mp.sqrt(g(xm)))
    dstart = math.sqrt(1e-3 / (2 * math.sqrt(a)))
    c1 = continue_clock(t1, 1e-3, dstart, -1.0)
    c2 = continue_clock(t2, 1e-3, dstart, -1.0)
    res.append(_ok("smooth toy: J_* at the fold on both paths within 1e-5",
                   abs(c1["J_star"] - Jf) < 1e-5 and abs(c2["J_star"] - Jf) < 1e-5,
                   f"{c1['J_star']:.7f} {c2['J_star']:.7f} closed {Jf:.7f}"))
    # C-14's part on (E1): one that compared nothing is not met; a pair of profiles apart reads not met
    e = c14_parts([dict(J=0.8, past_J_star=True, B1=0.0, B2=0.0, top1=None, top2=None)])
    res.append(_ok("C-14's part with no profile below J_* is not met", not e[0]["met"] and not e[1]["met"]))
    tp = dict(d_top=0.5)
    ok2 = c14_parts([dict(J=0.1, past_J_star=False, B1=0.1, B2=0.1, top1=tp, top2=tp)])
    bad2 = c14_parts([dict(J=0.1, past_J_star=False, B1=0.1, B2=0.1 + 2e-10, top1=tp, top2=tp)])
    res.append(_ok("C-14's part: agreeing profiles met, B apart by 2e-10 not met", ok2[0]["met"] and ok2[1]["met"]
                   and not bad2[0]["met"]))
    # the guard of read 2: path 2's Newton stalls at its noise floor at small d; accepted only with the flag
    t2c = Tools2(ChartTrace(-0.3, 1.5, 0.7))
    Js = 1e-12
    d0 = (Js / (2 * math.sqrt(0.3))) ** 0.5
    plain = newton_point(t2c, Js, d0, 1.0)
    guard = newton_point(t2c, Js, d0, 1.0, accept_noise_floor=True)
    res.append(_ok("guard: a stalled path-2 Newton reads not ok without the flag, ok and flagged with it",
                   not plain["ok"] and guard["ok"] and guard.get("noise_floor"), f"{guard.get('last_step_rel')}"))
    conv = newton_point(t2c, 10 ** (-11.9), (10 ** (-11.9) / (2 * math.sqrt(0.3))) ** 0.5, 1.0)
    convg = newton_point(t2c, 10 ** (-11.9), (10 ** (-11.9) / (2 * math.sqrt(0.3))) ** 0.5, 1.0,
                         accept_noise_floor=True)
    res.append(_ok("guard: a point that converges is identical with and without the flag",
                   conv["ok"] and conv["d"] == convg["d"] and not convg.get("noise_floor")))
    noisy = Tools2(ChartTrace(-0.3, 1.5, 0.7))
    noisy.fprime = lambda S, d, J: 1e-3 * d * (1 if int(d * 1e12) % 2 else -1)  # a loop that never settles
    bad = newton_point(noisy, Js, d0, 1.0, accept_noise_floor=True)
    res.append(_ok("guard: steps above 1e-9 d are not accepted", not bad["ok"]))
    # the acceptance test of path 1's 50-digit points: accepted at the clock, refused at the top (a saddle of E_J)
    J = 0.003
    E0s = Poly2.from_expr(sym_smooth_toy(eps, a), SS, DD)
    g0 = (J * J / (4 * a)) ** 0.25
    mc = mp_point(E0s, J, g0, -1.05)
    mt = mp_point(E0s, J, 0.5, -1.05)
    res.append(_ok("50-digit point accepted at the clock (positive definite, residual below 1e-40)", mc["ok"],
                   mstr(mc["residual"], 3)))
    res.append(_ok("50-digit point refused at the top (not positive definite)", not mt["ok"] and not mt["pd"]))
    # the stationary-point finder and the string on curved wells of the selftest's own constants
    res += selftest_wells()
    return all(res)


class Well:
    """(x^2 - 1)^2 + b (y - a x^2)^2 + e x"""

    def __init__(self, a, b, e):
        self.a, self.b, self.e = a, b, e

    def E(self, p):
        x, y = p
        return (x * x - 1) ** 2 + self.b * (y - self.a * x * x) ** 2 + self.e * x

    def g(self, p):
        x, y = p
        a, b = self.a, self.b
        return np.array([4 * x * (x * x - 1) - 4 * a * b * x * (y - a * x * x) + self.e, 2 * b * (y - a * x * x)])

    def H(self, p):
        x, y = p
        a, b = self.a, self.b
        return np.array([[12 * x * x - 4 - 4 * a * b * (y - a * x * x) + 8 * a * a * b * x * x, -4 * a * b * x],
                         [-4 * a * b * x, 2 * b]])


def well_saddle_closed(e):
    xs = sorted(float(r.real) for r in mp.polyroots([4, 0, -4, e]))
    return xs


def selftest_wells():
    res = []
    W = Well(0.6, 2.5, 0.0)
    starts = [(x, y) for x in np.linspace(-1.5, 1.5, 7) for y in np.linspace(-0.5, 1.5, 5)]
    pts = find_stationary(W, starts, require_pos_d=False)
    idx = sorted((round(p["x"][0], 6), p["index"]) for p in pts)
    res.append(_ok("symmetric well: two minima (index 0) and the saddle (index 1)",
                   idx == [(-1.0, 0), (0.0, 1), (1.0, 0)], str(idx)))
    pf = find_stationary(W, starts, flip=True, require_pos_d=False)
    idxf = sorted((round(p["x"][0], 6), p["index"]) for p in pf)
    res.append(_ok("failing input: the flipped Hessian reads the minima as maxima", idxf != idx, str(idxf)))
    Wa = Well(0.6, 2.5, 0.2)
    xs = well_saddle_closed(0.2)
    xa, xb = np.array([xs[0], 0.6 * xs[0] ** 2]), np.array([xs[2], 0.6 * xs[2] ** 2])
    st = string_saddle(Wa, xa, xb)
    Es = (xs[1] ** 2 - 1) ** 2 + 0.2 * xs[1]
    res.append(_ok("asymmetric well: the string's top polished onto the closed saddle within 1e-10",
                   abs(st["top"][0] - xs[1]) < 1e-10, f"{st['top'][0] - xs[1]:.1e}"))
    res.append(_ok("asymmetric well: the unpolished top within 3e-3 in energy", abs(st["E_unpolished"] - Es) < 3e-3,
                   f"{st['E_unpolished'] - Es:.1e}"))
    s0 = string_saddle(W, np.array([-1.0, 0.6]), np.array([1.0, 0.6]), n=40, maxit=0)
    res.append(_ok("failing input: the string code with zero steps tops far above the saddle's 1",
                   s0["E_unpolished"] - 1 > 3e-3, f"{s0['E_unpolished']:.3f}"))
    end = descent_end(Wa, np.array([xs[1], 0.6 * xs[1] ** 2]) + 1e-4 * np.array([1.0, 0.0]))
    res.append(_ok("descent from the saddle ends on a minimum", abs(abs(end[0]) - 1) < 0.2, str(end)))
    return res


def selftest_item3():
    res = []
    VA = sym_toyA(**SELF_A)
    s1 = series_path1(VA)
    kc = sp.nsimplify(SELF_A["c"]) - sp.nsimplify(SELF_A["g"]) ** 2 / (2 * sp.nsimplify(SELF_A["K"]))
    res.append(_ok("toy A: path 1 kappa = c - g^2/2K exactly", s1["kappa"] == kc, f"{s1['kappa']} vs {kc}"))
    f2 = fit_path2(ToyA2(**SELF_A))
    err = max(abs(f2[w]["kappa"] - mp.mpf(int(kc.p)) / int(kc.q)) for w in FIT_WINDOWS)
    res.append(_ok("toy A: path 2 within 1e-8 on every window", err < 1e-8, mstr(err, 3)))
    f2f = fit_path2(ToyA2(**SELF_A), frozen=True)
    errf = abs(f2f["0.03"]["kappa"] - mp.mpf(SELF_A["c"]))
    res.append(_ok("failing input: S held at 1 returns c, not kappa", abs(f2f["0.03"]["kappa"] - float(kc)) > 1e-8,
                   f"{float(f2f['0.03']['kappa']):.6f} vs {float(kc):.6f}; c err {float(errf):.1e}"))
    # a potential with higher terms: the chart with non-textbook constants, both paths
    Ab, Bb, Cb = sp.Rational(-2), sp.Rational(3, 2), sp.Rational(7, 10)
    Vc = sym_V_chart(Ab, Bb, Cb)
    # its static vacuum: the uniaxial root of dV/dS at d = 0
    roots = [r for r in sp.solve(sp.diff(Vc.subs(DD, 0), SS), SS) if r.is_real and r > 0]
    S0 = max(roots)
    sr = series_path1(Vc, S0=S0)
    print(f"    chart (-2, 3/2, 7/10): S0 = {S0}, kappa = {sp.nsimplify(sr['kappa'])} = {float(sr['kappa']):.12f}")

    class Shifted(ChartTrace):
        def e(self, S, d):
            return ChartTrace.e(self, S * self.s0, d)

        def e_S(self, S, d):
            return ChartTrace.e_S(self, S * self.s0, d) * self.s0

        def e_SS(self, S, d):
            return ChartTrace.e_SS(self, S * self.s0, d) * self.s0**2
    with mp.workdps(40):
        mm = Shifted(mp.mpf(-2), mp.mpf("1.5"), mp.mpf("0.7"))
        mm.s0 = mp.mpf(sp.N(S0, 50))
        f3 = fit_path2(mm)
    ks = [float(f3[w]["kappa"]) for w in FIT_WINDOWS]
    print(f"    path 2 windows: {[f'{k:.12f}' for k in ks]}")
    gaps = [abs(k - float(sr["kappa"])) for k in ks]
    res.append(_ok("chart (-2, 3/2, 7/10): windows 0.01 and 0.03 within 1e-8 of path 1", max(gaps[:2]) < 1e-8,
                   str([f"{x:.1e}" for x in gaps])))
    print(f"    the window 0.1 gap on this chart: {gaps[2]:.2e} (the truncation of d^10 in the fit)")
    return all(res)


def fit_truncation_factor():
    """the coefficient of d^4 that the 24-point least-squares fit (powers 2, 4, 6, 8 on (0, 1]) gives to the
    function d^10: the truncation error of the fit is c10 w^6 times this factor"""
    with mp.workdps(40):
        ds = [mp.mpf(k) / 24 for k in range(1, 25)]
        A = mp.matrix([[d**2, d**4, d**6, d**8] for d in ds])
        sol, _ = mp.qr_solve(A, mp.matrix([d**10 for d in ds]))
        sol12, _ = mp.qr_solve(A, mp.matrix([d**12 for d in ds]))
        return float(sol[1]), float(sol12[1])


def measure_costs():
    """the cost of item 2's profiles on both paths (toy of the selftest's own constants)"""
    eps, a = SELF_SMOOTH
    E0 = Poly2.from_expr(sym_smooth_toy(eps, a), SS, DD)
    t1, t2 = Tools1(E0), Tools2(ChartTrace(-2, 1.5, 0.7))
    d = np.linspace(0.001, 1.5, 15000)
    t = time.perf_counter()
    t1.profile(d, 1e-4)
    c1 = time.perf_counter() - t
    t = time.perf_counter()
    t2.profile(d[:300], 1e-4)
    c2 = (time.perf_counter() - t) / 300 * 15000
    t = time.perf_counter()
    m = ChartTrace(-0.3, 1.5, 0.7)  # a chart of the selftest whose uniaxial stationary point sits at S = 1
    for e in (-120, -60):
        r = p2_solve(m, lambda: J_of(e), 50)
        if not r["ok"]:
            raise CodeFault("cost chart: path 2 found no clock point")
    c3 = (time.perf_counter() - t) / 2
    P = poly_su(sym_V_chart(sp.Rational(-3, 10), sp.Rational(3, 2), sp.Rational(7, 10)))
    t = time.perf_counter()
    for e in (-120, -60):
        for dps in (50, 80):
            if not p1_solve(P, lambda: J_of(e), dps)["ok"]:
                raise CodeFault("cost chart: path 1 not accepted")
    c4 = (time.perf_counter() - t) / 2
    return dict(profile_path1_s=c1, profile_path2_s=c2, item1_path2_per_J_s=c3, item1_path1_per_J_s=c4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", choices=["all", "item1", "item2", "item3", "cost"])
    a = ap.parse_args()
    ok = True
    if a.selftest in ("all", "item1"):
        print("selftest item 1")
        ok &= selftest_item1()
    if a.selftest in ("all", "item2"):
        print("selftest item 2")
        ok &= selftest_item2()
    if a.selftest in ("all", "item3"):
        print("selftest item 3")
        ok &= selftest_item3()
        print("  fit truncation factors (d^10, d^12 onto d^4):", fit_truncation_factor())
    if a.selftest == "cost":
        print(measure_costs())
    print("SELFTEST", "GREEN" if ok else "RED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
