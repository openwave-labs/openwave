"""M5.71.2, Part A, the single orbit (m5_71_2_task_details.md, TASK PLANNING sections 1 and 2): the five identities of
the post, the period-averaged tensors, the laws of one orbit under the three fixings, the fourth identity at three
values of g, the count (e); and the tools every script of the task shares (the splits (F4), the bootstrap of the run
folder, the atomic result files).

EQUATIONS FIRST
---------------
(F1) x(t) = P cos(w t) + Q sin(w t),  A = (p p^T + m^2 w^2 x x^T) / 2m = (m w^2 / 2)(P P^T + Q Q^T),  E = tr A,
     L = x cross p = m w P cross Q.
(F2) ellipse P = a e_a, Q = b e_b: A = (m w^2 / 2)(a^2 e_a e_a^T + b^2 e_b e_b^T), L = m w a b n, A n = 0.
(F3) <x x^T> = A / m w^2, <v v^T> = A / m, sym <x v^T> = 0, <I> = (tr A 1 - A) / w^2,
     <I>_ellipse = (m/2) diag(b^2, a^2, a^2 + b^2) in (e_a, e_b, n); v(t) = w x(t + pi / 2w).
(F4) about a designated eigen-axis e_L: Delta = l+ - l-, d_M = Delta / |l_L - l-|, d_R = 3 Delta / (2 |l_L - (l+ + l-)/2|),
     d_rho = l+ / l_L.
a0   the five identities: (F1), (F2); R_u(pi) A R_u(pi)^T = A for u = n, e_a, e_b; <xdot xdot^T> = (w^2/2)(P P^T + Q Q^T)
     and <c xdot> = 0; the average of A over a uniform turn about e_a = (m w^2 / 2) diag(a^2, b^2/2, b^2/2).
a1   Fix-a: d_M(A) = (b/a)^2 = L^2 / (m^2 w^2 a^4), leading exponent 2.
a2   Fix-E: (b/a) / (1 + (b/a)^2) = L w / 2E, d_M = (L w / 2E)^2 (1 + O(L^2)), leading exponent 2.
a3   Fix-L: the least energy at fixed L is at a = b = sqrt(L / m w): d_M = d_rho = 1 at every L.
     Numerical path: for an orbit in the plane orthogonal to n, E = w (L . n) + (m/2) |v - w n cross x|^2 pointwise
     (a sympy identity, checked in the part); at the held L the energy is w L plus the second term, which the bounded
     minimization over a reads on the integrated orbit (no subtraction of two nearly equal energies).
a4   L . e_a = 0, L . n = m w a b.
a6   (F3), and det(P_p P_p^T + Q_p Q_p^T) = (P_p cross Q_p)^2 for the projections on any plane.
d1   g = 2 c^2 / (a w)^2, so a w / c = sqrt(2 / g), at g = 8, 1e10, 4.5e10, with (a w / c)^2.
d2, d3, a5, (e)   printed readings (no second path).

EQUATION-TO-CODE MAP
--------------------
    (F1), (F2) symbolic                       sym_orbit, sym_identities
    (F1) numeric (integrated orbits)          integrate_orbit, fradkin, ang_mom, energy
    (F3), a6                                  sym_identities (F3 part), averaged_tensors
    (F4)                                      splits, plane_basis
    a0 to a4, a6 (scored); a5 (printed)       part_single_orbit (a1_numeric, a2_numeric, a3_numeric, a4_numeric,
                                              a6_numeric), printed_readings
    d1 (scored); d2, d3 (printed)             part_d (d1_numbers, printed_readings)
    (e) (printed)                             count_e
    the exponent of a closed form (C-12's     leading_exponent (sympy), slope_mp (50 digits), exponent_rule
      deciding path and its second path)
    shared tools                              KDIR, own_dirs, jsonable, write_json, sha256_file, CodeFault, need_finite

MODES
-----
    python3 -I m5_71_2_orbit.py --selftest
    (the parts run only from the driver m5_71_2_run.py)
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import sys  # noqa: E402
import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
FROZEN = HERE.name == "scripts_frozen"
KDIR = HERE.parent if FROZEN else HERE.parent / "checkpoints" / "m5_71_2" / "run"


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
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from fractions import Fraction  # noqa: E402

import mpmath as mp  # noqa: E402
import numpy as np  # noqa: E402
import sympy as sp  # noqa: E402
from scipy.integrate import solve_ivp  # noqa: E402
from scipy.optimize import minimize_scalar  # noqa: E402


# ============================================================================ shared tools
class CodeFault(Exception):
    """a value not finite where a finite one is required, or a state the code does not handle"""


def need_finite(x, name):
    try:
        v = float(x)
    except (TypeError, ValueError) as exc:
        raise CodeFault(f"{name}: not a number ({x!r})") from exc
    if not math.isfinite(v):
        raise CodeFault(f"{name}: not finite ({x!r})")
    return x


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        v = float(x)
        return v if math.isfinite(v) else f"non-finite {v!r}"
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, mp.mpf):
        return mp.nstr(x, 40)
    if x is None or isinstance(x, str):
        return x
    if isinstance(x, Fraction):
        return str(x)
    return str(x)


def write_json(path, obj):
    """atomic: a temporary file, flushed, then renamed"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(jsonable(obj), f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def finite_or_none(rec):
    """a discarded start's record: every value not finite replaced by None (counted and logged by its part, never a
    code fault)"""
    if isinstance(rec, dict):
        return {k: finite_or_none(v) for k, v in rec.items()}
    if isinstance(rec, list):
        return [finite_or_none(v) for v in rec]
    if isinstance(rec, (float, np.floating)) and not math.isfinite(float(rec)):
        return None
    return rec


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


# ============================================================================ (F4) the splits
def plane_basis(eL):
    """an orthonormal pair (e1, e2) orthogonal to the unit vector eL, with e1 x e2 = eL"""
    eL = np.asarray(eL, float)
    eL = eL / np.linalg.norm(eL)
    t = np.array([1.0, 0.0, 0.0]) if abs(eL[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = t - eL * (t @ eL)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(eL, e1)
    return e1, e2


def splits(T, eL):
    """(F4) about eL: the eigenvector residual of eL, l_L, l+, l-, Delta, d_M, d_R, d_rho (None where a denominator
    is zero); Delta = sqrt((B11 - B22)^2 + 4 B12^2) of the in-plane block, with no subtraction of the eigenvalues"""
    T = np.asarray(T, float)
    eL = np.asarray(eL, float)
    eL = eL / np.linalg.norm(eL)
    e1, e2 = plane_basis(eL)
    lL = float(eL @ T @ eL)
    off = np.array([eL @ T @ e1, eL @ T @ e2])
    B11, B22, B12 = float(e1 @ T @ e1), float(e2 @ T @ e2), float(e1 @ T @ e2)
    D = math.hypot(B11 - B22, 2 * B12)
    sig = B11 + B22
    lp, lm = (sig + D) / 2, (sig - D) / 2
    scale = max(np.max(np.abs(T)), 1e-300)
    dM = D / abs(lL - lm) if abs(lL - lm) > 1e-14 * scale else None
    den = abs(lL - sig / 2)
    dR = 3 * D / (2 * den) if den > 1e-14 * scale else None
    drho = lp / lL if abs(lL) > 1e-14 * scale else None
    return dict(eig_residual=float(np.max(np.abs(off))) / scale, lL=lL, lp=lp, lm=lm, sigma=sig, Delta=D, dM=dM, dR=dR,
                drho=drho, largest_on_eL=bool(lL >= lp - 1e-12 * scale), off_diag=off.tolist())


def rot(u, ang):
    """the rotation by ang about the unit vector u (the axis-angle formula)"""
    u = np.asarray(u, float)
    u = u / np.linalg.norm(u)
    K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def sym_rot(u, ang):
    u = sp.Matrix(u)
    K = sp.Matrix([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    return sp.eye(3) + sp.sin(ang) * K + (1 - sp.cos(ang)) * K * K


# ============================================================================ C-12: the exponent of a closed form
def leading_exponent(expr, J):
    """the deciding path of C-12: the leading term of the series of expr at J -> 0+, its power and coefficient, and
    whether a logarithmic factor (or any other dependence on J) remains in the coefficient"""
    expr = sp.sympify(expr)
    lt = sp.simplify(expr.as_leading_term(J))
    coeff, p = lt.as_coeff_exponent(J)
    has_log = bool(coeff.has(J) or lt.has(sp.log))
    return dict(power=p, coeff=coeff, leading=str(lt), has_log=has_log)


def slope_mp(f, lo_e=-10, hi_e=-9, n=11, dps=50, Jref=1):
    """the second path of C-12: the least-squares slope of ln f against ln J over J / Jref in [10^lo_e, 10^hi_e],
    n points evenly spaced in ln J, at dps digits"""
    with mp.workdps(dps):
        Jref = mp.mpf(Jref)
        xs = [mp.mpf(lo_e) + (mp.mpf(hi_e) - lo_e) * i / (n - 1) for i in range(n)]
        X = [mp.log(10) * x + mp.log(Jref) for x in xs]
        Y = [mp.log(abs(f(mp.exp(x)))) for x in X]
        mx, my = sum(X) / n, sum(Y) / n
        return sum((a - mx) * (b - my) for a, b in zip(X, Y)) / sum((a - mx) ** 2 for a in X)


EXP_BAR = 0.005  # C-12's bar on the slope


def slope_float(Js, ys):
    """the slope of ln y against ln J for numbers in double precision (instrument outputs on toys)"""
    Js, ys = np.asarray(Js, float), np.asarray(ys, float)
    if np.any(ys <= 0) or not np.all(np.isfinite(ys)):
        return None
    return float(np.polyfit(np.log(Js), np.log(ys), 1)[0])


def exponent_rule(expr=None, J=None, f_mp=None, target=None, Jref=1, bar=EXP_BAR):
    """C-12 on a closed form: the deciding path (sympy leading power) and the second path (the slope over the lowest
    decade); reads the exponent `target` only when the power equals it exactly with no logarithmic factor AND the
    slope is within the bar; returns the power, the slope and the reading"""
    out = {}
    if expr is not None:
        le = leading_exponent(expr, J)
        out.update(power=str(le["power"]), power_value=float(le["power"]), coeff=str(le["coeff"]),
                   has_log=le["has_log"], leading=le["leading"])
        if f_mp is None:
            fl = sp.lambdify(J, expr, "mpmath")
            f_mp = lambda x: fl(x)  # noqa: E731
    if f_mp is not None:
        out["slope"] = float(slope_mp(f_mp, Jref=Jref))
    if target is not None:
        t = sp.nsimplify(target)
        exact = expr is not None and (sp.simplify(sp.sympify(out["power"]) - t) == 0) and not out["has_log"]
        near = "slope" in out and abs(out["slope"] - float(t)) <= bar
        out["reads_target"] = bool(exact and near)
        out["target"] = str(t)
    return out


# ============================================================================ (F1), (F2) symbolic
def sym_orbit():
    m, w, t, c = sp.symbols("m omega t c", positive=True)
    P = sp.Matrix(sp.symbols("P1:4", real=True))
    Q = sp.Matrix(sp.symbols("Q1:4", real=True))
    x = P * sp.cos(w * t) + Q * sp.sin(w * t)
    v = x.diff(t)
    return m, w, t, c, P, Q, x, v


def _zero(M):
    return all(sp.simplify(e) == 0 for e in sp.Matrix(M))


def _avg_period(expr, t, w):
    return sp.simplify(sp.integrate(expr, (t, 0, 2 * sp.pi / w)) * w / (2 * sp.pi))


def sym_identities(inst=None):
    """a0's identities on general P, Q and the ellipse, (F3) and a6, in sympy; each entry a bool. inst (the selftest
    only): numbers of the selftest's own substituted for the symbols before each identity is read"""
    m, w, t, c, P, Q, x, v = sym_orbit()
    a, b = sp.symbols("a b", positive=True)
    sub = {}
    if inst is not None:
        sub = {m: inst["m"], w: inst["w"], c: inst["c"], a: inst["a"], b: inst["b"]}
        sub.update({P[i]: inst["P"][i] for i in range(3)})
        sub.update({Q[i]: inst["Q"][i] for i in range(3)})
        P, Q = P.subs(sub), Q.subs(sub)
        x, v = x.subs(sub), v.subs(sub)
        m, w, c, a, b = (sp.sympify(sub[k]) for k in (m, w, c, a, b))
    p = m * v
    A_xp = (p * p.T + m**2 * w**2 * x * x.T) / (2 * m)
    A_F1 = m * w**2 / 2 * (P * P.T + Q * Q.T)
    out = {}
    out["F1_A_equals_post_formula"] = _zero(sp.expand(sp.simplify(A_xp - A_F1)).applyfunc(sp.trigsimp))
    out["F1_dA_dt_zero"] = _zero(sp.simplify(A_xp.diff(t)))
    E = (p.dot(p) / (2 * m) + m * w**2 * x.dot(x) / 2)
    out["trA_equals_E"] = sp.simplify(sp.trigsimp(A_F1.trace() - E)) == 0
    L = x.cross(p)
    out["L_equals_m_w_PxQ"] = _zero(sp.trigsimp(sp.simplify(L - m * w * P.cross(Q))))
    out["A_L_zero"] = _zero(sp.simplify(A_F1 * (m * w * P.cross(Q))))
    # the ellipse
    Ae = m * w**2 / 2 * sp.diag(a**2, b**2, 0)
    Pe, Qe = sp.Matrix([a, 0, 0]), sp.Matrix([0, b, 0])
    out["F2_ellipse_tensor"] = _zero(m * w**2 / 2 * (Pe * Pe.T + Qe * Qe.T) - Ae)
    Le = m * w * Pe.cross(Qe)
    out["F2_L_m_w_a_b_n"] = _zero(Le - sp.Matrix([0, 0, m * w * a * b]))
    out["F2_A_n_zero"] = _zero(Ae * sp.Matrix([0, 0, 1]))
    # the half turn about n, e_a, e_b
    for name, u in (("n", (0, 0, 1)), ("e_a", (1, 0, 0)), ("e_b", (0, 1, 0))):
        R = sym_rot(u, sp.pi)
        out[f"half_turn_{name}"] = _zero(R * Ae * R.T - Ae)
    # the fourth identity: <xdot xdot^T> and <c xdot>
    out["avg_vvT"] = _zero(sp.Matrix(3, 3, lambda i, j: _avg_period(v[i] * v[j], t, w)) - w**2 / 2 * (P * P.T + Q * Q.T))
    out["avg_c_v"] = _zero(sp.Matrix([_avg_period(c * v[i], t, w) for i in range(3)]))
    # the fifth identity: the uniform turn of the plane about e_a
    th = sp.symbols("theta", real=True)
    R = sym_rot((1, 0, 0), th)
    Avg = sp.Matrix(3, 3, lambda i, j: sp.integrate((R * Ae * R.T)[i, j], (th, 0, 2 * sp.pi)) / (2 * sp.pi))
    out["fifth_identity"] = _zero(Avg - m * w**2 / 2 * sp.diag(a**2, b**2 / 2, b**2 / 2))
    # (F3)
    X = sp.Matrix(3, 3, lambda i, j: _avg_period(x[i] * x[j], t, w))
    V = sp.Matrix(3, 3, lambda i, j: _avg_period(v[i] * v[j], t, w))
    XV = sp.Matrix(3, 3, lambda i, j: _avg_period(x[i] * v[j], t, w))
    out["F3_xx"] = _zero(X - A_F1 / (m * w**2))
    out["F3_vv"] = _zero(V - A_F1 / m)
    out["F3_sym_xv"] = _zero(XV + XV.T)
    Iavg = sp.Matrix(3, 3, lambda i, j: _avg_period(m * (x.dot(x) * (1 if i == j else 0) - x[i] * x[j]), t, w))
    out["F3_I"] = _zero(Iavg - (A_F1.trace() * sp.eye(3) - A_F1) / w**2)
    out["F3_I_ellipse"] = _zero((Ae.trace() * sp.eye(3) - Ae) / w**2 - m / 2 * sp.diag(b**2, a**2, a**2 + b**2))
    out["v_is_w_x_quarter"] = _zero(sp.simplify(v - w * x.subs(t, t + sp.pi / (2 * w))))
    # a6
    p1, p2, q1, q2 = sp.symbols("p1 p2 q1 q2", real=True)
    Pp, Qp = sp.Matrix([p1, p2]), sp.Matrix([q1, q2])
    out["a6_det_identity"] = sp.expand((Pp * Pp.T + Qp * Qp.T).det() - (p1 * q2 - p2 * q1) ** 2) == 0
    # the time entry of u u^T on the spatial first axis
    u4 = sp.Matrix([c, v[0], v[1], v[2]])
    out["time_entry_c_xdot1"] = sp.simplify((u4 * u4.T)[0, 1] - c * v[0]) == 0
    return out


# ============================================================================ (F1) numeric: integrated orbits
RTOL = 1e-12


def integrate_orbit(x0, v0, wvec, periods=3.0, nsamp=201, rtol=RTOL):
    """x'' = -w_i^2 x_i (DOP853); samples at nsamp evenly spaced times over `periods` periods of the first frequency"""
    wvec = np.asarray(wvec, float)
    T = periods * 2 * math.pi / wvec[0]
    ts = np.linspace(0.0, T, nsamp)
    y0 = np.r_[np.asarray(x0, float), np.asarray(v0, float)]
    scale = max(np.max(np.abs(y0)), 1e-300)

    def rhs(_, y):
        return np.r_[y[3:], -(wvec**2) * y[:3]]

    sol = solve_ivp(rhs, (0.0, T), y0, method="DOP853", rtol=rtol, atol=rtol * 1e-2 * scale, t_eval=ts)
    if not sol.success:
        raise CodeFault(f"integrate_orbit: {sol.message}")
    return ts, sol.y[:3].T, sol.y[3:].T


def fradkin(x, v, m, w, factor=0.5):
    """A = (p p^T + m^2 w^2 x x^T) / 2m at one state (factor 1/2 as written; the failing input of C-2 drops it)"""
    p = m * np.asarray(v, float)
    x = np.asarray(x, float)
    return factor * (np.outer(p, p) + m * m * w * w * np.outer(x, x)) / m


def ang_mom(x, v, m, swap=False):
    """m x cross xdot (swap: the failing input of C-16, xdot cross x)"""
    return m * (np.cross(v, x) if swap else np.cross(x, v))


def energy(x, v, m, w):
    return 0.5 * m * float(np.dot(v, v)) + 0.5 * m * w * w * float(np.dot(x, x))


def trapz_avg(ts, Y):
    """the trapezoid average over the sampled interval"""
    Y = np.asarray(Y, float)
    h = np.diff(ts)
    return np.tensordot(h, (Y[1:] + Y[:-1]) / 2, axes=(0, 0)) / (ts[-1] - ts[0])


def averaged_tensors(x0, v0, m, w, nsamp=201):
    """one period of the integrated orbit, trapezoid averages of x x^T, v v^T, sym(x v^T), I(t)"""
    ts, X, V = integrate_orbit(x0, v0, (w, w, w), periods=1.0, nsamp=nsamp)
    xx = np.einsum("ti,tj->tij", X, X)
    vv = np.einsum("ti,tj->tij", V, V)
    xv = np.einsum("ti,tj->tij", X, V)
    r2 = np.einsum("ti,ti->t", X, X)
    It = m * (r2[:, None, None] * np.eye(3)[None] - xx)
    return dict(xx=trapz_avg(ts, xx), vv=trapz_avg(ts, vv), xv_sym=trapz_avg(ts, xv + np.transpose(xv, (0, 2, 1))) / 2,
                I=trapz_avg(ts, It), I_t0=It[0], ts=ts, X=X, V=V)


def ellipse_state(a, b, w, e_a=(1, 0, 0), e_b=(0, 1, 0)):
    """the state at t = 0 of x = a e_a cos wt + b e_b sin wt"""
    return a * np.asarray(e_a, float), w * b * np.asarray(e_b, float)


def orbit_record(a, b, m, w, periods=3.0, nsamp=201):
    """an integrated ellipse: A (the largest deviation over the samples from (F2) relative), L and E from the
    samples, the splits of A about e_a"""
    x0, v0 = ellipse_state(a, b, w)
    ts, X, V = integrate_orbit(x0, v0, (w, w, w), periods, nsamp)
    As = np.array([fradkin(X[i], V[i], m, w) for i in range(len(ts))])
    A_F2 = m * w * w / 2 * np.diag([a * a, b * b, 0.0])
    Ls = np.array([ang_mom(X[i], V[i], m) for i in range(len(ts))])
    Es = np.array([energy(X[i], V[i], m, w) for i in range(len(ts))])
    A = As.mean(axis=0)
    return dict(A=A, A_dev=float(np.max(np.abs(As - A_F2)) / np.max(np.abs(A_F2))), L=Ls.mean(axis=0),
                L_dev=float(np.max(np.abs(Ls - Ls[0])) / np.linalg.norm(Ls[0])), E=float(Es.mean()),
                spl=splits(A, (1.0, 0.0, 0.0)))


# ============================================================================ Part A, the single orbit
SINGLE = dict(m=1.3, w=0.7, a=1.0, ratios=(0.1, 0.3, 0.6, 0.9), E=1.0, L_fixL=(0.01, 1.0), bar_a1=1e-9, bar_a2=1e-9,
              bar_a3=1e-8, bar_a4=1e-9, bar_a6=1e-10, a6_seed=71261, g_values=(8.0, 1e10, 4.5e10),
              d1_author=6.7e-6, d1_author_halfunit=0.05e-6)


def a1_numeric(P=SINGLE):
    m, w, a = P["m"], P["w"], P["a"]
    rows = []
    for r in P["ratios"]:
        rec = orbit_record(a, r * a, m, w)
        Lmag = float(np.linalg.norm(rec["L"]))
        pred = Lmag**2 / (m * m * w * w * a**4)
        rows.append(dict(ratio=r, dM=rec["spl"]["dM"], L=Lmag, pred=pred,
                         rel=abs(rec["spl"]["dM"] / pred - 1), A_dev=rec["A_dev"]))
    return dict(rows=rows, max_rel=max(x["rel"] for x in rows), bar=P["bar_a1"],
                ok=bool(max(x["rel"] for x in rows) <= P["bar_a1"]))


def a2_numeric(P=SINGLE):
    m, w, E = P["m"], P["w"], P["E"]
    rows = []
    for r in P["ratios"]:
        a = math.sqrt(2 * E / (m * w * w * (1 + r * r)))
        rec = orbit_record(a, r * a, m, w)
        Lmag = float(np.linalg.norm(rec["L"]))
        lhs, rhs = r / (1 + r * r), Lmag * w / (2 * rec["E"])
        rows.append(dict(ratio=r, lhs=lhs, rhs=rhs, rel=abs(rhs / lhs - 1), E=rec["E"], dM=rec["spl"]["dM"],
                         dM_over_s2=rec["spl"]["dM"] / (Lmag * w / (2 * rec["E"])) ** 2))
    return dict(rows=rows, max_rel=max(x["rel"] for x in rows), bar=P["bar_a2"],
                ok=bool(max(x["rel"] for x in rows) <= P["bar_a2"]))


def fixL_excess(a, L, m, w, nsamp=201):
    """the varying part of the integrated orbit's energy at fixed L: (m/2) <|v - w n x x|^2> over one period of the
    integrated orbit with b = L / (m w a) (the energy is w L plus this, for orbits in the plane orthogonal to n)"""
    b = L / (m * w * a)
    x0, v0 = ellipse_state(a, b, w)
    ts, X, V = integrate_orbit(x0, v0, (w, w, w), periods=1.0, nsamp=nsamp)
    n = np.array([0.0, 0.0, 1.0])
    D = V - w * np.cross(n, X)
    return 0.5 * m * float(trapz_avg(ts, np.einsum("ti,ti->t", D, D)))


def sym_fixL_identity():
    """E = w (L . n) + (m/2)|v - w n x x|^2 for a state in the plane orthogonal to n (sympy)"""
    m, w = sp.symbols("m omega", positive=True)
    x1, x2, v1, v2 = sp.symbols("x1 x2 v1 v2", real=True)
    x, v, n = sp.Matrix([x1, x2, 0]), sp.Matrix([v1, v2, 0]), sp.Matrix([0, 0, 1])
    E = m * v.dot(v) / 2 + m * w**2 * x.dot(x) / 2
    Ln = (m * x.cross(v)).dot(n)
    D = v - w * n.cross(x)
    return sp.expand(E - w * Ln - m * D.dot(D) / 2) == 0


def a3_numeric(P=SINGLE):
    m, w = P["m"], P["w"]
    rows = []
    for L in P["L_fixL"]:
        a0 = math.sqrt(L / (m * w))
        r = minimize_scalar(lambda a: fixL_excess(a, L, m, w), bounds=(0.3 * a0, 3.0 * a0), method="bounded",
                            options={"xatol": 1e-13 * a0})
        a = float(r.x)
        b = L / (m * w * a)
        rec = orbit_record(a, b, m, w)
        rows.append(dict(L=L, a_min=a, a_closed=a0, err=abs(a - a0), b_over_a=b / a, dM=rec["spl"]["dM"],
                         drho=rec["spl"]["drho"], excess_at_min=float(r.fun)))
    return dict(rows=rows, max_err=max(x["err"] for x in rows), bar=P["bar_a3"],
                ok=bool(max(x["err"] for x in rows) <= P["bar_a3"]), identity=sym_fixL_identity())


def a4_numeric(P=SINGLE):
    m, w, a = P["m"], P["w"], P["a"]
    rows = []
    for r in P["ratios"]:
        rec = orbit_record(a, r * a, m, w)
        L = rec["L"]
        rows.append(dict(ratio=r, L_ea=float(L[0]), L_n=float(L[2]), pred=m * w * a * r * a,
                         rel_ea=abs(L[0]) / np.linalg.norm(L), rel_n=abs(L[2] / (m * w * a * r * a) - 1)))
    worst = max(max(x["rel_ea"], x["rel_n"]) for x in rows)
    return dict(rows=rows, max_rel=worst, bar=P["bar_a4"], ok=bool(worst <= P["bar_a4"]))


def a6_numeric(P=SINGLE, n_orbits=3):
    """(F3) by the trapezoid rule on 201 samples of integrated orbits; a6 on random planes"""
    m, w = P["m"], P["w"]
    rng = np.random.default_rng(P["a6_seed"])
    worst, rows = 0.0, []
    for _ in range(n_orbits):
        Pv, Qv = rng.normal(size=3), rng.normal(size=3)
        at = averaged_tensors(Pv, w * Qv, m, w)
        A = m * w * w / 2 * (np.outer(Pv, Pv) + np.outer(Qv, Qv))
        sc = np.max(np.abs(A))
        d = dict(xx=np.max(np.abs(at["xx"] - A / (m * w * w))) / (sc / (m * w * w)),
                 vv=np.max(np.abs(at["vv"] - A / m)) / (sc / m),
                 xv=np.max(np.abs(at["xv_sym"])) / (sc / (m * w)),
                 I=np.max(np.abs(at["I"] - (np.trace(A) * np.eye(3) - A) / (w * w))) / (sc / (w * w)))
        e = rng.normal(size=3)
        e /= np.linalg.norm(e)
        e1, e2 = plane_basis(e)
        Pp, Qp = np.array([Pv @ e1, Pv @ e2]), np.array([Qv @ e1, Qv @ e2])
        det = np.linalg.det(np.outer(Pp, Pp) + np.outer(Qp, Qp))
        cr = (Pp[0] * Qp[1] - Pp[1] * Qp[0]) ** 2
        d["a6"] = abs(det - cr) / max(cr, 1e-300)
        rows.append({k: float(v) for k, v in d.items()})
        worst = max(worst, max(d["xx"], d["vv"], d["xv"], d["I"]))
    return dict(rows=rows, max_dev=worst, bar=P["bar_a6"], ok=bool(worst <= P["bar_a6"]),
                a6_max_rel=max(r["a6"] for r in rows))


def d1_numbers(P=SINGLE):
    g, aw, c = sp.symbols("g aw c", positive=True)
    sol = sp.solve(sp.Eq(g, 2 * c**2 / aw**2), aw)
    sym_ok = len(sol) == 1 and sp.simplify(sol[0] / c - sp.sqrt(2 / g)) == 0
    rows = []
    for gv in P["g_values"]:
        r = math.sqrt(2.0 / gv)
        rows.append(dict(g=gv, aw_over_c=r, aw_over_c_sq=r * r, slow_orbit=bool(r * r < 1e-3),
                         note=("outside the slow-orbit assumption (a w = c/2)" if gv == 8.0 else "")))
    last = rows[-1]["aw_over_c"]
    author_ok = abs(last - P["d1_author"]) <= P["d1_author_halfunit"]
    return dict(sym_ok=bool(sym_ok), rows=rows, author_value=P["d1_author"], author_ok=bool(author_ok),
                ok=bool(sym_ok and author_ok))


def sym_laws():
    """a1, a2, a3 in sympy, with the leading exponents of a1 and a2 by C-12's deciding path"""
    m, w, a, b, L, E = sp.symbols("m omega a b L E", positive=True)
    out = {}
    # a1: d_M of the ellipse about e_a with b = L / (m w a)
    dM = (b / a) ** 2
    out["a1_identity"] = bool(sp.simplify(dM.subs(b, L / (m * w * a)) - L**2 / (m**2 * w**2 * a**4)) == 0)
    out["a1_exponent"] = leading_exponent(L**2 / (m**2 * w**2 * a**4), L)
    # a2: r / (1 + r^2) = L w / 2E with E = (m w^2 / 2)(a^2 + b^2), L = m w a b
    r = sp.symbols("r", positive=True)
    Ex = m * w**2 / 2 * (a**2 + b**2)
    Lx = m * w * a * b
    out["a2_identity"] = bool(sp.simplify((b / a) / (1 + (b / a) ** 2) - Lx * w / (2 * Ex)) == 0)
    s = sp.symbols("s", positive=True)
    rsol = (1 - sp.sqrt(1 - 4 * s**2)) / (2 * s)
    out["a2_root_ok"] = bool(sp.simplify(rsol / (1 + rsol**2) - s) == 0)
    dM2 = sp.simplify((rsol**2).subs(s, L * w / (2 * E)))
    out["a2_series"] = str(sp.series(rsol**2, s, 0, 6).removeO())
    out["a2_exponent"] = leading_exponent(dM2, L)
    # a3: the least energy at fixed L
    aa = sp.symbols("aa", positive=True)
    EL = m * w**2 / 2 * (aa**2 + (L / (m * w * aa)) ** 2)
    crit = sp.solve(sp.diff(EL, aa), aa)
    out["a3_critical"] = [str(c) for c in crit]
    out["a3_identity"] = bool(len(crit) == 1 and sp.simplify(crit[0] - sp.sqrt(L / (m * w))) == 0
                              and sp.simplify(sp.diff(EL, aa, 2).subs(aa, crit[0])).is_positive)
    out["a3_ratio_one"] = bool(len(crit) == 1 and sp.simplify(L / (m * w * crit[0]) / crit[0] - 1) == 0)
    return out


def part_single_orbit(P=SINGLE, log=print, inst=None, laws_fn=None):
    """the scored statements a0 to a4, a6 (sympy and numeric paths) and the printed a5 (inst and laws_fn: the
    selftest only, an instance of its own and a stand-in for sym_laws)"""
    log("single orbit: sympy identities")
    ids = sym_identities(inst)
    laws = (laws_fn or sym_laws)()
    log("single orbit: integrated orbits")
    n1, n2 = a1_numeric(P), a2_numeric(P)
    n3, n4, n6 = a3_numeric(P), a4_numeric(P), a6_numeric(P)
    a0_keys = ["F1_A_equals_post_formula", "F1_dA_dt_zero", "trA_equals_E", "L_equals_m_w_PxQ", "A_L_zero",
               "F2_ellipse_tensor", "F2_L_m_w_a_b_n", "F2_A_n_zero", "half_turn_n", "half_turn_e_a", "half_turn_e_b",
               "avg_vvT", "avg_c_v", "fifth_identity"]
    st = {}
    st["a0"] = dict(sym_ok=all(ids[k] for k in a0_keys), sym=dict((k, ids[k]) for k in a0_keys),
                    numeric_from_checks=["C-1", "C-2", "C-3", "C-4", "C-5"], guards=["C-1", "C-2", "C-3", "C-4", "C-5"])
    st["a1"] = dict(sym_ok=bool(laws["a1_identity"] and laws["a1_exponent"]["power"] == 2
                                and not laws["a1_exponent"]["has_log"]),
                    exponent=str(laws["a1_exponent"]["power"]), numeric=n1, num_ok=n1["ok"], guards=["C-1", "C-12"])
    st["a2"] = dict(sym_ok=bool(laws["a2_identity"] and laws["a2_root_ok"] and laws["a2_exponent"]["power"] == 2
                                and not laws["a2_exponent"]["has_log"]),
                    exponent=str(laws["a2_exponent"]["power"]), series=laws["a2_series"], numeric=n2,
                    num_ok=n2["ok"], guards=["C-1", "C-12"])
    st["a3"] = dict(sym_ok=bool(laws["a3_identity"] and laws["a3_ratio_one"]), numeric=n3,
                    num_ok=bool(n3["ok"] and n3["identity"]), guards=["C-1"])
    st["a4"] = dict(sym_ok=bool(ids["L_equals_m_w_PxQ"] and ids["F2_L_m_w_a_b_n"]), numeric=n4, num_ok=n4["ok"],
                    guards=["C-2", "C-16"])
    st["a6"] = dict(sym_ok=bool(all(ids[k] for k in ("F3_xx", "F3_vv", "F3_sym_xv", "F3_I", "F3_I_ellipse",
                                                     "a6_det_identity"))), numeric=n6, num_ok=n6["ok"],
                    guards=["C-6"])
    for k, v in st.items():
        if "num_ok" not in v:
            v["num_ok"] = None
        if v["num_ok"] is False:  # the numeric path's worst row, printed as the counterexample
            rows = v["numeric"].get("rows", [])
            key = next((c for c in ("rel", "err", "max_rel") if rows and c in rows[0]), None)
            v["counterexample"] = (max(rows, key=lambda r_: r_[key]) if key else v["numeric"])
    printed = dict(a5=printed_readings(P, n1, n2, n3)["a5"])
    return dict(statements=st, sym_identities=ids, sym_laws={k: (v if isinstance(v, (bool, str, list)) else
                                                                 {kk: str(vv) for kk, vv in v.items()})
                                                             for k, v in laws.items()},
                printed=printed)


def printed_readings(P, n1, n2, n3):
    """a5, d2, d3: readings of a1 to a3 and of identities 1 and 4, printed with no second path"""
    a5 = dict(text=("under Fix-a and Fix-E the charge L is the knob, given; under Fix-L, L is given and the shape is set "
                    "by the least energy; the split tends to zero with L under Fix-a and Fix-E and does not under Fix-L"),
              fixa_splits=[(r["L"], r["dM"]) for r in n1["rows"]], fixE_splits=[(r["rhs"], r["dM"]) for r in n2["rows"]],
              fixL_splits=[(r["L"], r["dM"]) for r in n3["rows"]])
    d2 = dict(text="g fixes a w / c only; under none of Fix-a, Fix-E, Fix-L does it fix b/a")
    d3 = dict(text=("the locked era's g delta = 1 with delta = d_rho would need b/a = 1/sqrt(g) = a w / (sqrt(2) c); "
                    "b/a = sqrt(delta)"),
              rows=[dict(delta=0.3, b_over_a=math.sqrt(0.3)), dict(delta=1e-10, b_over_a=math.sqrt(1e-10))],
              b_over_a_from_g=[dict(g=g, b_over_a=1 / math.sqrt(g), aw_over_sqrt2c=math.sqrt(2 / g) / math.sqrt(2))
                               for g in P["g_values"]])
    return dict(a5=a5, d2=d2, d3=d3)


def part_d(P=SINGLE, log=print):
    """(d): d1 scored (sympy and the arithmetic), d2 and d3 printed"""
    log("(d): the fourth identity at three values of g")
    d1 = d1_numbers(P)
    pr = printed_readings(P, dict(rows=[]), dict(rows=[]), dict(rows=[]))
    st = dict(sym_ok=d1["sym_ok"], numeric=d1, num_ok=d1["ok"], guards=["C-4", "C-15"])
    if not d1["ok"]:
        st["counterexample"] = dict(rows=d1["rows"], author_value=d1["author_value"])
    return dict(statements=dict(d1=st),
                printed=dict(d2=pr["d2"], d3=pr["d3"]))


def count_e(claim_word=None, r_word=None):
    """(e): the inputs of the field level against the numbers the reading brings, per outcome of the claim; printed"""
    inputs = ["g", "the split", "the rate Omega_c", "the stiffnesses", "the potential's weight"]
    added = ["per entity: m, w, a, b", "per ensemble: the distribution of orientations, senses and phases",
             "per ensemble: the number density", "the constants of the map (d_R or the log chart)"]
    proved = {"g": "untouched (identity 4 maps g to a w / c, a number the reading adds)",
              "the split": "untouched (zero at every charge on the period average; set by the phases on T-inst)",
              "the rate Omega_c": "untouched (the least-energy rate is the well's w, a number the reading adds)",
              "the stiffnesses": "untouched", "the potential's weight": "untouched"}
    refuted = {k: "untouched until the counterexample is read in M5.71.3" for k in inputs}
    open_ = {k: "untouched (the step named stays open)" for k in inputs}
    return dict(inputs=inputs, numbers_added=added,
                by_outcome={"PROVED WITHIN C (expected)": proved, "REFUTED": refuted, "NOT CLOSED": open_},
                claim_word=claim_word, part_R_word=r_word,
                note="printed, no word; the tally the series' test of value reads")


# ============================================================================ selftest (inputs of its own)
def _ok(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""), flush=True)
    return bool(cond)


def selftest():
    res = []
    # (F4) on tensors of the selftest's own
    T = np.diag([1.0, 0.37, 0.0])
    s = splits(T, (1, 0, 0))
    res.append(_ok("F4 diag(1, d, 0): d_M = d, d_R = 3d/(2-d)", abs(s["dM"] - 0.37) < 1e-15
                   and abs(s["dR"] - 3 * 0.37 / (2 - 0.37)) < 1e-14))
    s = splits(np.diag([2.0, 0.5, 0.5]), (1, 0, 0))
    res.append(_ok("F4 uniaxial: Delta = d_M = d_R = 0", s["Delta"] == 0 and s["dM"] == 0 and s["dR"] == 0))
    Rr = rot((0.3, -0.2, 0.9), 0.77)
    s1, s2 = splits(T, (1, 0, 0)), splits(Rr @ T @ Rr.T, Rr @ np.array([1.0, 0, 0]))
    res.append(_ok("F4 invariant under a rotation of tensor and axis", abs(s1["dM"] - s2["dM"]) < 1e-13))
    s3 = splits(T + 0.4 * np.eye(3), (1, 0, 0))
    res.append(_ok("F4 shift leaves Delta, d_M, d_R", abs(s3["dM"] - s1["dM"]) < 1e-13 and abs(s3["Delta"] - s1["Delta"]) < 1e-15))
    s4 = splits(np.array([[1, 0.2, 0], [0.2, 0.5, 0], [0, 0, 0.1]]), (1, 0, 0))
    res.append(_ok("F4 flags an axis that is not an eigenvector", s4["eig_residual"] > 0.1))
    # C-12 rule on closed forms of the selftest's own
    J = sp.symbols("J", positive=True)
    r = exponent_rule(sp.sqrt(J / sp.Rational(7, 3)) * (1 + 5 * J), J, target=sp.Rational(1, 2))
    res.append(_ok("C-12 rule reads 1/2 on sqrt(3J/7)(1 + 5J)", r["reads_target"], f"slope {r['slope']:.6f}"))
    r = exponent_rule(J ** sp.Rational(48, 100), J, target=sp.Rational(1, 2))
    res.append(_ok("C-12 rule refuses J^0.48", not r["reads_target"], f"slope {r['slope']:.6f}"))
    r = exponent_rule(sp.sqrt(J) * sp.log(1 / J), J, target=sp.Rational(1, 2))
    res.append(_ok("C-12 rule refuses sqrt(J) ln(1/J)", not r["reads_target"] and r["has_log"],
                   f"slope {r['slope']:.6f}"))
    r = exponent_rule(J**3 + J**5, J, target=3)
    res.append(_ok("C-12 rule reads 3 on J^3 + J^5", r["reads_target"]))
    r = exponent_rule(sp.Rational(2, 7) + J, J, target=0)
    res.append(_ok("C-12 rule reads 0 on a constant plus J", r["reads_target"]))
    # the integrator and the tensor on an orbit of the selftest's own (m = 0.8, w = 1.9)
    m, w = 0.8, 1.9
    x0, v0 = np.array([0.3, -1.1, 0.5]), np.array([0.7, 0.2, -0.4])
    ts, X, V = integrate_orbit(x0, v0, (w, w, w), 2.0, 151)
    As = np.array([fradkin(X[i], V[i], m, w) for i in range(len(ts))])
    Pv, Qv = x0, v0 / w
    A1 = m * w * w / 2 * (np.outer(Pv, Pv) + np.outer(Qv, Qv))
    dev = np.max(np.abs(As - A1)) / np.max(np.abs(A1))
    res.append(_ok("integrated tensor equals (F1) on an orbit of its own", dev < 1e-10, f"{dev:.1e}"))
    ts2, X2, V2 = integrate_orbit(x0, v0, (w, 1.02 * w, w), 2.0, 151)
    As2 = np.array([fradkin(X2[i], V2[i], m, w) for i in range(len(ts2))])
    res.append(_ok("an anisotropic well makes the tensor drift", np.max(np.abs(As2 - As2[0])) > 1e-3))
    Ls = np.array([ang_mom(X[i], V[i], m) for i in range(len(ts))])
    res.append(_ok("m x cross xdot = m w P cross Q", np.max(np.abs(Ls - m * w * np.cross(Pv, Qv))) < 1e-10))
    Lsw = ang_mom(X[0], V[0], m, swap=True)
    res.append(_ok("the swapped cross product flips the sign", np.allclose(Lsw, -Ls[0])))
    at = averaged_tensors(x0, v0, m, w, nsamp=151)
    res.append(_ok("trapezoid averages: <x x^T> = A / m w^2", np.max(np.abs(at["xx"] - A1 / (m * w * w))) < 1e-10))
    ev = np.sort(np.linalg.eigvalsh(at["I_t0"]))
    res.append(_ok("I(t0) has eigenvalues 0 and m|x|^2 twice", abs(ev[0]) < 1e-12 and abs(ev[1] - ev[2]) < 1e-12))
    # the Fix-L excess on an orbit of its own: zero at the circle, positive off it
    e0 = fixL_excess(math.sqrt(0.37 / (m * w)), 0.37, m, w)
    e1 = fixL_excess(1.1 * math.sqrt(0.37 / (m * w)), 0.37, m, w)
    res.append(_ok("the Fix-L excess is zero at the circle, positive off it", e0 < 1e-20 and e1 > 1e-4, f"{e0:.1e} {e1:.2e}"))
    res.append(_ok("the Fix-L energy identity (sympy)", sym_fixL_identity()))
    # the single-orbit statements on numbers of the selftest's own
    Pst = dict(SINGLE, m=0.8, w=1.9, ratios=(0.2, 0.7), E=0.6, L_fixL=(0.05,), a6_seed=4401)
    res.append(_ok("a1 on its own numbers", a1_numeric(Pst)["ok"]))
    res.append(_ok("a2 on its own numbers", a2_numeric(Pst)["ok"]))
    n3 = a3_numeric(Pst)
    res.append(_ok("a3 on its own numbers", n3["ok"], f"err {n3['max_err']:.1e}"))
    res.append(_ok("a4 on its own numbers", a4_numeric(Pst)["ok"]))
    n6 = a6_numeric(Pst, n_orbits=2)
    res.append(_ok("a6 on its own numbers", n6["ok"], f"{n6['max_dev']:.1e}"))
    d = d1_numbers(dict(SINGLE, g_values=(50.0,), d1_author=0.2, d1_author_halfunit=0.005))
    res.append(_ok("d1 arithmetic on its own g", d["ok"] and abs(d["rows"][0]["aw_over_c"] - 0.2) < 1e-15))
    d = d1_numbers(dict(SINGLE, g_values=(50.0,), d1_author=0.21, d1_author_halfunit=0.005))
    res.append(_ok("d1 refuses a value off by more than half a unit", not d["ok"]))
    x = sp.symbols("x", positive=True)
    le = leading_exponent(((1 - sp.sqrt(1 - x**2 / 9)) / (x / 3)) ** 2, x)
    res.append(_ok("leading exponent of a root form of its own", le["power"] == 2 and not le["has_log"], le["leading"]))
    inst = dict(m=sp.Rational(5, 4), w=sp.Rational(3, 2), c=sp.Integer(2), a=sp.Rational(7, 5), b=sp.Rational(2, 3),
                P=(sp.Rational(1, 2), -1, sp.Rational(3, 4)), Q=(sp.Rational(-2, 3), sp.Rational(1, 5), 1))
    ids = sym_identities(inst)
    res.append(_ok("the identities' code on an instance of its own", all(ids.values()),
                   ", ".join(k for k, v in ids.items() if not v)))
    print(f"orbit selftest: {sum(res)} of {len(res)} passed", flush=True)
    return all(res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    ap.print_help()


if __name__ == "__main__":
    main()
