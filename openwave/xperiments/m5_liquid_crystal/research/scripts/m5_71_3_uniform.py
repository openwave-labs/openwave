"""M5.71.3, member U (m5_71_3_task_details.md, TASK PLANNING sections 1, 2, 4, 7, 9 and 14): the uniform tensor with
the raw kinetic term and the projected clock term, the pinned sector of the chart, the clock branch, the least energy at
fixed charge on the sector, the chart and five components, the five-component Hessian at the clock point, the family of
B2, the line of section 9. Imports M5.71.1's frozen m5_71_1_ldg.py unchanged (its sha256 checked, C-15).

EQUATIONS FIRST
---------------
(E1)  Q(S, d) = diag(S, -S/2 + d/2, -S/2 - d/2), V = (A/2) tr Q^2 - (B/3) tr Q^3 + (C/4) (tr Q^2)^2, (A, B, C) = (-1, 1, 1).
(E2)  Q(t) = R(W t) Q R(W t)^T about e_L = e_1; raw term (1/2) tr Qdot^2 = I W^2, I(Q) = (1/2) tr([G_L, Q]^2) (F5),
      J = 2 I W, E_J = V - V(vacuum) + J^2 / (4 I).
(G2)  the projected term K_proj = (1/2) tr (P Bdot P)^2, B = P Q P - (1/2) tr(P Q P) P; P = 1 - n n^T with n the long
      eigenvector of Q (the reading that carries the projected statuses: the moving plane) or P = 1 - e_L e_L^T (the
      fixed plane, printed); under a rigid turn the moving plane turns with Q, so Bdot = W [G_L, B].
      Identities of route (Ua): I_raw(Q) = e_L^T (2 tr Q^2 1 - 3 Q^2) e_L; I_proj(Q) = (e_L . n)^2 Delta^2, Delta the
      minor split about Q's own long axis, so I_proj <= Delta^2 (with Delta^2 - I_proj = |e_L x n|^2 Delta^2).
U5    the sector |d| <= 3 S (the long eigenvalue minus the larger minor one is 3S/2 - d/2); read on 0 < d <= 3 S.
      five components: Q = sum_i x_i X_i, X_1 = diag(2, -1, -1)/sqrt6, X_2 = diag(0, 1, -1)/sqrt2,
      X_3 = (E23 + E32)/sqrt2 (the phase about e_L), X_4 = (E12 + E21)/sqrt2, X_5 = (E13 + E31)/sqrt2 (the tilts);
      orthonormal for tr(dQ dQ); on the chart the metric is diag(3/2, 1/2).
(Ua)  the Hessian of E_J at the clock point in the coordinates x, to leading order in J (per entry):
      raw: diag(2 V_SS / 3, 8 V_dd, 0, -V_dd / 2, -V_dd / 2); projected (moving plane): the tilt entries
      2 W_c J / (9 S0^2), the others as raw; the diagonal computed in sympy from the definitions (hessian_leading).
Sec 9 the minor block about the static vacuum: L2 = (1/2)|qdot|^2 - (1/2) w^2 |q|^2, w^2 = A + B S0 + 3 C S0^2 / 2;
      A_ij = p_i p_j + w^2 q_i q_j commutes with H2 and not with H4 = (C/4)|q|^4; L = q1 p2 - q2 p1 commutes with both.

EQUATION-TO-CODE MAP
--------------------
    (E1), the chart, the vacuum               chart_Q, V_num, V_mp, vacuum_S0, PolyChart
    the basis of five components              BASIS5, Q_of_x
    (F5) raw, (G2) moving and fixed           I_raw, I_proj_moving, I_proj_fixed, I_mp (mpmath), ke_by_time
    E_J on the chart, on five components      ChartEJ, E5_mp, E5_float
    the branch (frozen path) and the least    clock_frozen, least_on_chart, global_five
    the Hessian, leading order and numeric    hessian_leading, hessian_numeric, tilt_dirs
    the family of B2                          b2_family
    section 9 (C-17)                          sec9_brackets
    the routes (Ua), (Ub), (Uc)               steps_Ua, steps_Ub, steps_Uc
    the part                                  part_U (PLAN_U)

MODES
-----
    python3 -I m5_71_3_uniform.py --selftest      (own constants (A, B, C) = (-2, 1, 1) and fewer charges)
    (the part runs only from the driver m5_71_3_run.py)
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.dont_write_bytecode = True  # before the first import of a sibling: no bytecode beside the tracked scripts
import m5_71_3_readers as RD  # noqa: E402  (own_dirs at its import)

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402

import mpmath as mp  # noqa: E402
import numpy as np  # noqa: E402
import sympy as sp  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

CodeFault = RD.CodeFault
_ok = RD._ok

PLAN_U = dict(ABC=(-1, 1, 1), Js=RD.LAW_JS, n_starts=20, seed_starts=71311, hess_Js=(1e-6, 1e-4, 1e-2),
              five_Js=(1e-6, 1e-4, 1e-2), dps=50, fd_h="1e-6", hess_bar=1e-10, hess_points=200, box_pin=((0.0, 1.6), (1e-4, 1.6)),
              box_chart=((-1.0, 1.6), (1e-4, 1.6)), b2_grid=12, branch_tol=1e-6, grad_tol=1e-7,
              five_scale=1.2, tilt_print=(0.0, 0.2, 0.5))
EL = np.array([1.0, 0.0, 0.0])


# ============================================================================ (E1), the chart, the basis
def chart_Q(S, d):
    return np.diag([S, -S / 2 + d / 2, -S / 2 - d / 2])


def V_num(Q, ABC):
    A, B, C = (float(v) for v in ABC)
    t2 = float(np.trace(Q @ Q))
    return A / 2 * t2 - B / 3 * float(np.trace(Q @ Q @ Q)) + C / 4 * t2 * t2


def vacuum_S0(ABC):
    """the uniaxial stationary S > 0 of (E1) on Q = diag(S, -S/2, -S/2): (9C/4) S^2 - (3B/4) S + 3A/2 = 0"""
    A, B, C = (sp.nsimplify(v) for v in ABC)
    s = sp.Symbol("s", positive=True)
    roots = [r for r in sp.solve(sp.Eq(9 * C / 4 * s**2 - 3 * B / 4 * s + 3 * A / 2, 0), s) if r.is_positive]
    if not roots:
        raise CodeFault(f"no nematic vacuum at {ABC}")
    return max(roots)


r6, r2 = math.sqrt(6.0), math.sqrt(2.0)
BASIS5 = [np.diag([2.0, -1.0, -1.0]) / r6, np.diag([0.0, 1.0, -1.0]) / r2,
          (np.eye(3)[:, [1]] @ np.eye(3)[[2], :] + np.eye(3)[:, [2]] @ np.eye(3)[[1], :]) / r2,
          (np.eye(3)[:, [0]] @ np.eye(3)[[1], :] + np.eye(3)[:, [1]] @ np.eye(3)[[0], :]) / r2,
          (np.eye(3)[:, [0]] @ np.eye(3)[[2], :] + np.eye(3)[:, [2]] @ np.eye(3)[[0], :]) / r2]


def Q_of_x(x, base=None):
    Q = sum(xi * Xi for xi, Xi in zip(x, BASIS5))
    return Q if base is None else base + Q


def gen(u):
    u = np.asarray(u, float)
    return np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])


# ============================================================================ (F5), (G2): the inertias about e_L
def I_raw(Q, e=EL):
    X = gen(e) @ Q - Q @ gen(e)
    return 0.5 * float(np.trace(X @ X))


def _minor(Q, P):
    PQP = P @ Q @ P
    return PQP - 0.5 * np.trace(PQP) * P


def I_proj_moving(Q, e=EL):
    w, v = np.linalg.eigh(Q)
    n = v[:, int(np.argmax(w))]
    P = np.eye(3) - np.outer(n, n)
    B = _minor(Q, P)
    X = P @ (gen(e) @ B - B @ gen(e)) @ P
    return 0.5 * float(np.trace(X @ X))


def I_proj_fixed(Q, e=EL):
    P = np.eye(3) - np.outer(e, e)
    Qd = gen(e) @ Q - Q @ gen(e)
    Bd = P @ Qd @ P - 0.5 * np.trace(P @ Qd @ P) * P
    X = P @ Bd @ P
    return 0.5 * float(np.trace(X @ X))


def _rot(u, a):
    u = np.asarray(u, float) / np.linalg.norm(u)
    K = gen(u)
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def ke_by_time(Q0, term, W=1.0, e=EL, h=1e-5):
    """the kinetic energy of the rigid turn Q(t) = R(W t) Q0 R(W t)^T from the kinetic term's definition with the time
    derivative by a fourth-order central difference in t (no use of the commutator formulas): raw (1/2) tr Qdot^2;
    projected, moving plane: (1/2) tr(P Bdot P)^2 with P = 1 - n n^T of Q(t) itself"""
    def B_at(t):
        Q = _rot(e, W * t) @ Q0 @ _rot(e, W * t).T
        if term == "raw":
            return Q, None
        w, v = np.linalg.eigh(Q)
        n = v[:, int(np.argmax(w))]
        P = np.eye(3) - np.outer(n, n)
        return _minor(Q, P), P
    def d(t):
        return (-B_at(t + 2 * h)[0] + 8 * B_at(t + h)[0] - 8 * B_at(t - h)[0] + B_at(t - 2 * h)[0]) / (12 * h)
    Xd = d(0.0)
    if term == "raw":
        return 0.5 * float(np.trace(Xd @ Xd))
    P0 = B_at(0.0)[1]
    X = P0 @ Xd @ P0
    return 0.5 * float(np.trace(X @ X))


I_TERMS = dict(raw=I_raw, projected=I_proj_moving, fixed=I_proj_fixed)


# ============================================================================ mpmath versions (E_J at 50 digits)
def _mpm(M):
    return mp.matrix([[mp.mpf(M[i][j]) for j in range(3)] for i in range(3)])


def _tr(M):
    return M[0, 0] + M[1, 1] + M[2, 2]


def V_mp(Q, ABC):
    A, B, C = (mp.mpf(sp.Rational(v).p) / sp.Rational(v).q for v in ABC)
    Q2 = Q * Q
    t2 = _tr(Q2)
    return A / 2 * t2 - B / 3 * _tr(Q2 * Q) + C / 4 * t2 * t2


def _gen_mp(e):
    return mp.matrix([[0, -e[2], e[1]], [e[2], 0, -e[0]], [-e[1], e[0], 0]])


def I_mp(Q, term, e=(1, 0, 0)):
    G = _gen_mp([mp.mpf(v) for v in e])
    if term == "raw":
        X = G * Q - Q * G
        return _tr(X * X) / 2
    w, v = mp.eigsy(Q)
    i = max(range(3), key=lambda k: w[k])
    n = v[:, i]
    P = mp.eye(3) - n * n.T
    PQP = P * Q * P
    B = PQP - _tr(PQP) / 2 * P
    X = P * (G * B - B * G) * P
    return _tr(X * X) / 2


def E5_mp(x, base, J, ABC, V0, term):
    """E_J on five components at 50 digits around the base tensor (mpmath matrices)"""
    Q = base + sum((mp.mpf(xi) * _mpm(Xi.tolist()) for xi, Xi in zip(x, BASIS5)), mp.zeros(3, 3))
    I = I_mp(Q, term)
    if I <= 0:
        return mp.inf
    return V_mp(Q, ABC) - V0 + mp.mpf(J) ** 2 / (4 * I)


def E5_float(x, J, ABC, V0, term):
    Q = Q_of_x(x)
    I = I_TERMS[term](Q)
    if not I > 0:
        return math.inf
    return V_num(Q, ABC) - V0 + J * J / (4 * I)


# ============================================================================ the chart's E_J, exact polynomial
class ChartEJ:
    """E_J(S, d) - with P(s, u) = V(S0 + s, sqrt(u)) - V(S0, 0) an exact polynomial (the frozen poly_su of M5.71.1's
    path 1, its coefficients converted to floats), so that small energies carry no cancellation; E_J = P + J^2 / 4 I
    with I = d^2 (raw; projected in the sector) or 0 (projected, d > 3 S)"""

    def __init__(self, L, ABC):
        self.ABC = ABC
        self.S0 = vacuum_S0(ABC)
        A, B, C = (sp.nsimplify(v) for v in ABC)
        self.Vexpr = L.sym_V_chart(A, B, C)
        s, u = sp.symbols("s u")
        E = sp.expand(self.Vexpr.subs(L.SS, self.S0 + s) - self.Vexpr.subs({L.SS: self.S0, L.DD: 0}))
        p = sp.Poly(E, s, L.DD)
        self.terms = [(i, j // 2, float(c)) for (i, j), c in zip(p.monoms(), p.coeffs())]
        if any(j % 2 for (i, j) in p.monoms()):
            raise CodeFault("ChartEJ: the potential is not even in d")
        self.P_frozen = L.poly_su(self.Vexpr, self.S0)
        self.L = L
        Ss, dd = sp.symbols("S d", real=True)
        Vc = self.Vexpr.subs({L.SS: Ss, L.DD: dd})
        self.Vdd = sp.diff(Vc, dd, 2).subs({Ss: self.S0, dd: 0})
        self.VSS = sp.diff(Vc, Ss, 2).subs({Ss: self.S0, dd: 0})

    def P(self, s, u):
        return sum(c * s**i * u**j for i, j, c in self.terms)

    def dP(self, s, u):
        ps = sum(i * c * s ** (i - 1) * u**j for i, j, c in self.terms if i)
        pu = sum(j * c * s**i * u ** (j - 1) for i, j, c in self.terms if j)
        return ps, pu

    def E(self, S, d, J, term):
        if term == "projected" and d > 3 * S:
            return math.inf
        return self.P(S - float(self.S0), d * d) + J * J / (4 * d * d)


def clock_frozen(ce, J, dps=50):
    """the clock point at J from M5.71.1's frozen path 1 (Newton at 50 digits from the law's start)"""
    r = ce.L.p1_solve(ce.P_frozen, J, dps)
    if not r["ok"]:
        raise CodeFault(f"clock_frozen: the frozen path did not converge at J = {J}")
    return dict(S=float(ce.S0 + sp.Float(str(r["s"]), 30)), d=float(r["d"]), W=float(r["W"]), E=float(r["E"]),
                s=r["s"], u=r["u"])


# ============================================================================ the least of E_J on the sector / chart
def least_on_chart(ce, J, term, variant, rng, n_starts, box, branch=None, grad_tol=1e-7):
    """least E_J at fixed J over (S, d) with d > 0, from n_starts starts: Nelder-Mead on (S, ln d) of E_J / J (scale
    free in the objective), the sector d <= 3 S held for U-pin and, under the projected term, on the chart (where
    d > 3 S carries no charge, I = 0, E_J infinite); then Newton on the analytic gradient for an interior end, or a
    bounded search along the line d = 3 S for an end on it. A start is discarded (counted) when it returns its start,
    leaves the sector, stops on the cap, or its gradient in the allowed directions is above grad_tol (relative)"""
    constrained = variant == "U-pin" or term == "projected"
    (Slo, Shi), (dlo, dhi) = box

    def f(z):
        S, d = z[0], math.exp(z[1])
        if constrained and d > 3 * S:
            return math.inf
        return ce.E(S, d, J, "raw") / J

    def g(z):
        S, d = z[0], math.exp(z[1])
        ps, pu = ce.dP(S - float(ce.S0), d * d)
        return np.array([ps / J, (pu * 2 * d * d - J * J / (2 * d * d)) / J])

    kept, disc = [], dict(returned_start=0, left_sector=0, cap=0, gradient=0, not_finite=0)
    for _ in range(n_starts):
        while True:
            S0 = rng.uniform(Slo, Shi)
            d0 = math.exp(rng.uniform(math.log(dlo), math.log(dhi)))
            if not constrained or d0 <= 3 * S0:
                break
        z0 = np.array([S0, math.log(d0)])
        res = minimize(f, z0, method="Nelder-Mead", options=dict(maxiter=40000, maxfev=80000, xatol=1e-13, fatol=1e-16,
                                                                 adaptive=True))
        z = res.x
        if not np.all(np.isfinite(z)) or not math.isfinite(res.fun):
            disc["not_finite"] += 1
            continue
        if res.nit >= 40000 or res.nfev >= 80000:
            disc["cap"] += 1
            continue
        if np.linalg.norm(z - z0) <= 1e-12 * (1 + np.linalg.norm(z0)):
            disc["returned_start"] += 1
            continue
        S, d = z[0], math.exp(z[1])
        on_bd = constrained and abs(3 * S - d) <= 1e-6 * d
        if on_bd:
            from scipy.optimize import minimize_scalar
            r1 = minimize_scalar(lambda w: f(np.array([math.exp(w) / 3 * (1 + 1e-15), w])),
                                 bounds=(z[1] - 0.5, z[1] + 0.5), method="bounded", options=dict(xatol=1e-14))
            z = np.array([math.exp(r1.x) / 3 * (1 + 1e-15), r1.x])
            S, d = z[0], math.exp(z[1])
        else:
            z = _newton_polish(g, z)
            S, d = z[0], math.exp(z[1])
        if constrained and d > 3 * S * (1 + 1e-12) + 1e-300:
            disc["left_sector"] += 1
            continue
        # convergence from the gradient in the allowed directions, measured as the Newton step it implies (scale free:
        # the S direction is stiff at order one while E_J / J is of order one only through the charge term)
        if on_bd:
            fl = lambda w: f(np.array([math.exp(w) / 3 * (1 + 1e-15), w]))  # noqa: E731
            hw = 1e-5
            d1 = (fl(z[1] + hw) - fl(z[1] - hw)) / (2 * hw)
            d2 = (fl(z[1] + hw) - 2 * fl(z[1]) + fl(z[1] - hw)) / hw**2
            allowed = abs(d1 / d2) if d2 > 0 else math.inf
        else:
            Jm = np.column_stack([(g(z + 1e-7 * e) - g(z - 1e-7 * e)) / 2e-7 for e in np.eye(2)])
            try:
                allowed = float(np.linalg.norm(np.linalg.solve(Jm, g(z))))
            except np.linalg.LinAlgError:
                allowed = math.inf
        fz = f(z)
        if not allowed <= grad_tol * (1 + float(np.linalg.norm(z))):
            disc["gradient"] += 1
            continue
        kept.append(dict(S=S, d=d, E=float(fz * J), on_boundary=bool(on_bd), grad=allowed))
    if not kept:
        return dict(n_kept=0, discarded=disc)
    best = min(kept, key=lambda r: r["E"])
    out = dict(n_kept=len(kept), discarded=disc, least=best, axis="e_L", eigenvalue_on_axis=best["S"],
               largest_eigenvalue=max(best["S"], -best["S"] / 2 + best["d"] / 2))
    if branch is not None:
        # the global reading of section 4 (read_global): every converged start and the clock state itself, energies
        # E_J - V_vac (the polynomial P carries no cancellation) compared within GLOBAL_RES_REL |E_clock|
        Ec = ce.E(branch["S"], branch["d"], J, "raw")
        for k in kept:
            k["is_clock"] = bool(abs(k["S"] - branch["S"]) <= 1e-6 * max(1, abs(branch["S"])) and
                                 abs(k["d"] - branch["d"]) <= 1e-6 * branch["d"])
        rg = read_global(kept, Ec, GLOBAL_RES_REL * abs(Ec), disc)
        out.update(on_branch=rg["on_branch"], global_why=rg["why"], least=rg["lowest"], resolution=rg["resolution"],
                   E_minus_branch=rg["lowest"]["E"] - Ec, clock_E=Ec)
    return out


def _newton_polish(g, z, steps=30, h=1e-7):
    """Newton on the analytic gradient with its Jacobian by central differences; kept only if the gradient falls"""
    z = np.array(z, float)
    g0 = np.linalg.norm(g(z))
    for _ in range(steps):
        Jm = np.column_stack([(g(z + h * e) - g(z - h * e)) / (2 * h) for e in np.eye(2)])
        try:
            st = np.linalg.solve(Jm, g(z))
        except np.linalg.LinAlgError:
            break
        zn = z - st
        if not np.all(np.isfinite(zn)) or np.linalg.norm(g(zn)) > np.linalg.norm(g(z)):
            break
        z = zn
        if np.linalg.norm(st) <= 1e-15 * (1 + np.linalg.norm(z)):
            break
    return z if np.linalg.norm(g(z)) <= g0 else z


# ============================================================================ five components
GLOBAL_RES_REL = 1e-12   # the resolution of a comparison of energies at fixed charge: this times |E_J - V_vac| of the clock
CONVERGE_STEP = 1e-10    # a start is converged when the Newton step its gradient implies is below this (1 + |x|)


MIN_KEPT = 3   # a global reading needs at least this many converged starts beside the clock state (the plan's "20
#                starts", read as: a reading on fewer converged starts says nothing; logged)


def read_global(cands, clock_E, res, discarded=None):
    """the global state at fixed charge from ALL candidates (converged starts and the clock state itself), energies
    E_J - V_vac compared within the stated resolution: another axis when a candidate that is not the clock (modulo the
    turn about e_L) lies below the clock by more than res; undecided (None) when one ties with it within res; on the
    branch otherwise. A state above the clock is never read as the global least"""
    if len(cands) < MIN_KEPT:
        allc = list(cands) + [dict(E=clock_E, is_clock=True, what="the clock state")]
        return dict(on_branch=None, why=f"{len(cands)} converged starts beside the clock state, {MIN_KEPT} needed",
                    lowest=min(allc, key=lambda c: c["E"]), resolution=res, discarded=discarded)
    others = [c for c in cands if not c.get("is_clock")]
    lower = [c for c in others if c["E"] < clock_E - res]
    ties = [c for c in others if abs(c["E"] - clock_E) <= res]
    allc = list(cands) + [dict(E=clock_E, is_clock=True, what="the clock state")]
    lowest = min(allc, key=lambda c: c["E"])
    if lower:
        return dict(on_branch=False, why="a converged state about another axis lies below the clock", lowest=lowest,
                    below_by=clock_E - min(c["E"] for c in lower), resolution=res)
    if ties:
        return dict(on_branch=None, why="a converged state that is not the clock ties with it within the resolution",
                    lowest=lowest, resolution=res, tie=ties[0])
    return dict(on_branch=True, why="no converged candidate below the clock", lowest=lowest, resolution=res)


def _invariants(Q):
    w = np.sort(np.linalg.eigvalsh(Q))
    return np.concatenate([w, [EL @ Q @ EL, EL @ Q @ Q @ EL]])


def same_state_mod_turn(Q1, Q2, tol=1e-7):
    """equal modulo a turn about e_L: the eigenvalues and e_L^T Q e_L, e_L^T Q^2 e_L agree (a turn about e_L keeps all
    five)"""
    return bool(np.max(np.abs(_invariants(Q1) - _invariants(Q2))) <= tol * max(1.0, float(np.max(np.abs(Q1)))))


def _reduced(ABC, term):
    """E_J - V_vac on the five components modulo the turn about e_L, in four coordinates free of that zero mode: the
    eigenvalues mu = (a, b, -a-b) of Q and the direction of e_L in Q's eigenframe, u = (1, p, q) / |(1, p, q)| (slot 1 is
    the eigenvector nearest e_L; under the projected term slot 1 is the long eigenvalue). raw: I = 2 sum mu^2 -
    3 sum u_k^2 mu_k^2 (Ua.inertia_general); projected: I = u_1^2 (mu_2 - mu_3)^2 (Ua.inertia_projected). The energy,
    its exact gradient and exact Hessian lambdified to mpmath"""
    key = ("red", tuple(ABC), term)
    if key in _SYM_CACHE:
        return _SYM_CACHE[key]
    A, B, C = (sp.nsimplify(v) for v in ABC)
    a, b, p, q, J, V0 = sp.symbols("a b p q J V0", real=True)
    mu = (a, b, -a - b)
    nrm = 1 + p**2 + q**2
    u2 = (1 / nrm, p**2 / nrm, q**2 / nrm)
    t2 = sum(m**2 for m in mu)
    V = A / 2 * t2 - B / 3 * sum(m**3 for m in mu) + C / 4 * t2**2 - V0
    I = 2 * t2 - 3 * sum(w * m**2 for w, m in zip(u2, mu)) if term == "raw" else u2[0] * (mu[1] - mu[2]) ** 2
    E = V + J**2 / (4 * I)
    zs = (a, b, p, q)
    out = dict(E=sp.lambdify((zs, J, V0), E, "mpmath"),
               g=sp.lambdify((zs, J, V0), [sp.diff(E, z) for z in zs], "mpmath"),
               H=sp.lambdify((zs, J, V0), sp.hessian(E, zs), "mpmath"),
               I=sp.lambdify((zs,), I, "mpmath"))
    _SYM_CACHE[key] = out
    return out


def _to_reduced(x, term):
    """the reduced coordinates of a five-component state"""
    Q = Q_of_x(x)
    w, v = np.linalg.eigh(Q)
    comp = v.T @ EL
    k1 = int(np.argmax(w)) if term == "projected" else int(np.argmax(np.abs(comp)))
    rest = [k for k in range(3) if k != k1]
    if abs(comp[k1]) < 1e-12:
        return None
    u = comp / comp[k1]
    return [float(w[k1]), float(w[rest[0]]), float(u[rest[0]]), float(u[rest[1]])]


def _from_reduced(z):
    """a five-component state with the reduced coordinates z (one representative of its turns about e_L)"""
    a, b, p, q = (float(v) for v in z)
    mu = np.array([a, b, -a - b])
    u = np.array([1.0, p, q]) / math.sqrt(1 + p * p + q * q)
    # a rotation V with V u = e_L: V = the rotation taking u to e_L (Rodrigues)
    ax = np.cross(u, EL)
    s, c = np.linalg.norm(ax), float(u @ EL)
    Vr = np.eye(3) if s < 1e-15 else _rot(ax / s, math.atan2(s, c))
    Q = Vr @ np.diag(mu) @ Vr.T
    return [float(np.trace(Q @ Xi)) for Xi in BASIS5]


def polish5(x, J, ABC, V0, term, maxit=100, dps=50):
    """Newton on the exact gradient and Hessian of the reduced energy (no zero mode left: the turn about e_L is not a
    coordinate), damped by halving, at 50 digits; converged when the Newton step implied by the gradient is below
    CONVERGE_STEP (1 + |z|); the step by least squares where a uniaxial tensor leaves a further zero mode"""
    R = _reduced(ABC, term)
    z0 = _to_reduced(x, term)
    if z0 is None:
        return dict(converged=False, why="e_L orthogonal to every eigenvector slot")
    with mp.workdps(dps):
        z = [mp.mpf(v) for v in z0]
        Jm, V0m = mp.mpf(J), mp.mpf(V0)
        step = mp.inf
        for _ in range(maxit):
            if not R["I"](z) > 0:
                return dict(converged=False, why="no inertia")
            g = np.array([float(v) for v in R["g"](z, Jm, V0m)])
            Hm = R["H"](z, Jm, V0m)
            H = np.array([[float(Hm[i, j]) for j in range(4)] for i in range(4)])
            dz = np.linalg.lstsq(H, g, rcond=1e-14)[0]
            step = float(np.linalg.norm(dz))
            E0 = R["E"](z, Jm, V0m)
            al = 1.0
            for _h in range(50):
                zn = [z[i] - mp.mpf(al * dz[i]) for i in range(4)]
                if R["I"](zn) > 0 and R["E"](zn, Jm, V0m) <= E0:
                    break
                al /= 2
            z = zn
            if step <= CONVERGE_STEP * 1e-3 * (1 + float(mp.sqrt(sum(v**2 for v in z)))):
                break
        g = np.array([float(v) for v in R["g"](z, Jm, V0m)])
        Hm = R["H"](z, Jm, V0m)
        H = np.array([[float(Hm[i, j]) for j in range(4)] for i in range(4)])
        step = float(np.linalg.norm(np.linalg.lstsq(H, g, rcond=1e-14)[0]))
        zf = [float(v) for v in z]
        conv = bool(step <= CONVERGE_STEP * (1 + float(np.linalg.norm(zf))))
        if term == "projected" and not (zf[0] > zf[1] and zf[0] > -zf[0] - zf[1]):
            return dict(converged=False, why="slot 1 is not the long eigenvalue")
        return dict(converged=conv, x=_from_reduced(zf), z=zf, E=float(R["E"](z, Jm, V0m)), step=step)


def global_five(J, ABC, V0, term, rng, n_starts, scale, bound_E=None, clock_x=None):
    """the global least of E_J over the five components at fixed J: n_starts Gaussian starts (Nelder-Mead then BFGS on
    E_J / J), each polished by polish5 and kept only when converged (others discarded and counted); the candidates are
    the kept starts and the clock state itself (clock_x, embedded in the five components); read by read_global on
    E_J - V_vac at 50 digits with the resolution GLOBAL_RES_REL. Under the projected term every kept start is also
    compared with the bound (the sector's least)"""
    kept, disc, below = [], dict(returned_start=0, cap=0, not_finite=0, not_converged=0), []

    V0f = float(V0)

    def f(x):
        e = E5_float(x, J, ABC, V0f, term)
        return e / J if math.isfinite(e) else 1e30

    Qc = Q_of_x(clock_x) if clock_x is not None else None
    with mp.workdps(50):
        Ec = float(E5_mp(list(clock_x), mp.zeros(3, 3), J, ABC, V0, term)) if clock_x is not None else None
    for _ in range(n_starts):
        x0 = rng.normal(0.0, scale, 5)
        r1 = minimize(f, x0, method="Nelder-Mead", options=dict(maxiter=20000, xatol=1e-12, fatol=1e-15))
        r = minimize(f, r1.x, method="BFGS", options=dict(gtol=1e-10, maxiter=5000))
        x = r.x if r.fun <= r1.fun else r1.x
        if not np.all(np.isfinite(x)) or min(r.fun, r1.fun) >= 1e29:
            disc["not_finite"] += 1
            continue
        if np.linalg.norm(x - x0) <= 1e-12:
            disc["returned_start"] += 1
            continue
        p = polish5(x, J, ABC, V0, term)
        if not p.get("converged"):
            disc["not_converged"] += 1
            continue
        x = np.array(p["x"])
        Q = Q_of_x(x)
        w = np.linalg.eigvalsh(Q)
        axis_eig = float(EL @ Q @ EL)
        rec = dict(x=x.tolist(), E=p["E"], newton_step=p["step"], eig=w.tolist(), eigenvalue_on_eL=axis_eig,
                   eL_carries_largest=bool(axis_eig >= w.max() - 1e-9), tilt=float(np.linalg.norm(x[3:5])),
                   is_clock=bool(Qc is not None and same_state_mod_turn(Q, Qc)))
        kept.append(rec)
        if bound_E is not None and rec["E"] < bound_E - 1e-9 * abs(bound_E):
            below.append(rec)
    out = dict(n_kept=len(kept), discarded=disc, below_bound=below, clock_E=Ec, starts=kept)
    if Ec is not None:
        res = GLOBAL_RES_REL * abs(Ec)
        out.update(read_global(kept, Ec, res, disc))
        out["least"] = out["lowest"]
    else:
        out["least"] = min(kept, key=lambda r: r["E"]) if kept else None
    return out


# ============================================================================ the Hessian at the clock point
def tilt_dirs(Qc):
    """the tilt directions as turns about the axes orthogonal to e_L: [G_e3, Qc] and [G_e2, Qc] in the basis"""
    out = []
    for u in (np.array([0.0, 0, 1]), np.array([0.0, 1, 0])):
        X = gen(u) @ Qc - Qc @ gen(u)
        out.append([float(np.trace(X @ Xi)) for Xi in BASIS5])
    return out


def fd_hessian(Ef, n, hh):
    """the Hessian of Ef at the origin of n coordinates by central differences (at the caller's working precision)"""
    H = mp.zeros(n, n)
    z = [mp.mpf(0)] * n
    E0 = Ef(z)
    for i in range(n):
        for j in range(i, n):
            if i == j:
                xp, xm = list(z), list(z)
                xp[i], xm[i] = hh, -hh
                H[i, i] = (Ef(xp) - 2 * E0 + Ef(xm)) / hh**2
            else:
                vals = []
                for si, sj in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                    x = list(z)
                    x[i], x[j] = si * hh, sj * hh
                    vals.append(si * sj * Ef(x))
                H[i, j] = H[j, i] = sum(vals) / (4 * hh**2)
    return np.array([[float(H[i, j]) for j in range(n)] for i in range(n)])


def hessian_numeric(ce, J, term, h="1e-6", dps=50):
    """the Hessian of E_J on five components at the frozen clock point at J, central differences of E_J at 50 digits"""
    c = clock_frozen(ce, J, dps)
    with mp.workdps(dps):
        S = mp.mpf(sp.Rational(ce.S0).p) / sp.Rational(ce.S0).q + mp.mpf(c["s"])
        d = mp.sqrt(mp.mpf(c["u"]))
        base = mp.matrix([[S, 0, 0], [0, -S / 2 + d / 2, 0], [0, 0, -S / 2 - d / 2]])
        Avac = mp.matrix([[mp.mpf(sp.Rational(ce.S0).p) / sp.Rational(ce.S0).q, 0, 0],
                          [0, -mp.mpf(sp.Rational(ce.S0).p) / sp.Rational(ce.S0).q / 2, 0],
                          [0, 0, -mp.mpf(sp.Rational(ce.S0).p) / sp.Rational(ce.S0).q / 2]])
        V0 = V_mp(Avac, ce.ABC)
        Ef = lambda x: E5_mp(x, base, J, ce.ABC, V0, term)  # noqa: E731
        Hn = fd_hessian(Ef, 5, mp.mpf(h) * d)
    ev = np.linalg.eigvalsh(Hn)
    tilt = np.linalg.eigvalsh(Hn[3:, 3:])
    with mp.workdps(dps):
        Sx = mp.nstr(mp.mpf(sp.Rational(ce.S0).p) / sp.Rational(ce.S0).q + mp.mpf(c["s"]), 40)
        dx = mp.nstr(mp.sqrt(mp.mpf(c["u"])), 40)
    return dict(J=J, clock=dict(S=c["S"], d=c["d"], W=c["W"], S_exact=Sx, d_exact=dx), H=Hn.tolist(), eig=ev.tolist(),
                tilt_eig=tilt.tolist(), phase_entry=float(Hn[2, 2]), scale=float(np.max(np.abs(Hn))))


_SYM_CACHE = {}


def basis_sym():
    r2, r6 = sp.sqrt(2), sp.sqrt(6)
    E = lambda i, j: sp.Matrix(3, 3, lambda a, b: 1 if (a, b) in ((i, j), (j, i)) else 0)  # noqa: E731
    return [sp.diag(2, -1, -1) / r6, sp.diag(0, 1, -1) / r2, E(1, 2) / r2, E(0, 1) / r2, E(0, 2) / r2]


HS, HD, HJ = sp.symbols("S delta J", positive=True)


def _V_sym(Q, ABC):
    A, B, C = (sp.nsimplify(v) for v in ABC)
    t2 = (Q * Q).trace()
    return A / 2 * t2 - B / 3 * (Q**3).trace() + C / 4 * t2**2


def hess_definition(ABC, term):
    """the Hessian of E_J = V + J^2 / 4 I in the five orthonormal coordinates at the chart point (S, d), d > 0, d < 3S, from
    the definitions: raw, I = (1/2) tr([G_L, Q]^2) differentiated; projected (moving plane), I = (P_n)_11 (mu_2 - mu_3)^2
    with the long eigenvalue mu_1 an implicit function of Q (its characteristic polynomial, implicit differentiation),
    (P_n)_11 = ((Q - mu_2)(Q - mu_3))_11 / ((mu_1 - mu_2)(mu_1 - mu_3)), mu_2 + mu_3 = -mu_1, mu_2 mu_3 = det Q / mu_1"""
    key = ("def", tuple(ABC), term)
    if key in _SYM_CACHE:
        return _SYM_CACHE[key]
    xs = sp.symbols("x1:6", real=True)
    X = basis_sym()
    Q = sp.diag(HS, -HS / 2 + HD / 2, -HS / 2 - HD / 2) + sum((xi * Xi for xi, Xi in zip(xs, X)), sp.zeros(3, 3))
    V = _V_sym(Q, ABC)
    G1 = sp.Matrix([[0, 0, 0], [0, 0, -1], [0, 1, 0]])
    z = {x: 0 for x in xs}
    if term == "raw":
        I = ((G1 * Q - Q * G1) ** 2).trace() / 2
        H = sp.hessian(V + HJ**2 / (4 * I), xs).subs(z).applyfunc(sp.simplify)
    else:
        m = sp.Function("m")(*xs)
        detQ = Q.det()
        num = (Q * Q + m * Q + (detQ / m) * sp.eye(3))[0, 0]
        den = 2 * m**2 + detQ / m
        I = num / den * (m**2 - 4 * detQ / m)
        E = V + HJ**2 / (4 * I)
        mu = sp.Symbol("mu")
        p = (Q - mu * sp.eye(3)).det()
        pm = sp.diff(p, mu)
        m1 = {x: -sp.diff(p, x) / pm for x in xs}
        H = sp.zeros(5, 5)
        for i, xi in enumerate(xs):
            for j, xj in enumerate(xs):
                if j < i:
                    continue
                e = sp.diff(E, xi, xj)
                mij = -(sp.diff(p, xi, xj) + sp.diff(p, xi, mu) * m1[xj] + sp.diff(p, xj, mu) * m1[xi]
                        + sp.diff(p, mu, 2) * m1[xi] * m1[xj]) / pm
                e = e.subs(sp.Derivative(m, xi, xj) if i != j else sp.Derivative(m, (xi, 2)), mij.subs(mu, m))
                for xk in xs:
                    e = e.subs(sp.Derivative(m, xk), m1[xk].subs(mu, m))
                H[i, j] = H[j, i] = sp.simplify(e.subs(m, mu).subs({**z, mu: HS}))
    _SYM_CACHE[key] = H
    return H


def hess_claimed(ABC, term, inertia_factor=1):
    """the same Hessian assembled in closed form: H_V from the traces, H_V_ij = A tr(X_i X_j) - B tr(D {X_i, X_j})
    + 2 C tr(D X_i) tr(D X_j) + C tr(D^2) tr(X_i X_j), and the charge term J^2/4 (2 g g^T / I^3 - H_I / I^2) with I, its
    gradient g and Hessian H_I from e_L^T (2 tr Q^2 - 3 Q^2) e_L (raw) or from second-order perturbation theory of the
    eigenvalues and of the long eigenvector (projected); inertia_factor: an altered member (the selftest)"""
    key = ("claim", tuple(ABC), term, inertia_factor)
    if key in _SYM_CACHE:
        return _SYM_CACHE[key]
    A, B, C = (sp.nsimplify(v) for v in ABC)
    X = basis_sym()
    q = [HS, -HS / 2 + HD / 2, -HS / 2 - HD / 2]
    D = sp.diag(*q)
    tr = lambda M: M.trace()  # noqa: E731
    t2 = tr(D * D)
    HV = sp.Matrix(5, 5, lambda i, j: A * tr(X[i] * X[j]) - B * (tr(D * X[i] * X[j]) + tr(D * X[j] * X[i]))
                   + 2 * C * tr(D * X[i]) * tr(D * X[j]) + C * t2 * tr(X[i] * X[j]))
    e = sp.Matrix([1, 0, 0])
    if term == "raw":
        I0 = (e.T * (2 * t2 * sp.eye(3) - 3 * D * D) * e)[0]
        gI = sp.Matrix([(e.T * (4 * tr(D * X[i]) * sp.eye(3) - 3 * (D * X[i] + X[i] * D)) * e)[0] for i in range(5)])
        HI = sp.Matrix(5, 5, lambda i, j: (e.T * (4 * tr(X[i] * X[j]) * sp.eye(3) - 3 * (X[i] * X[j] + X[j] * X[i]))
                                           * e)[0])
    else:
        ys = sp.symbols("y1:6", real=True)
        Xm = sum((yi * Xi for yi, Xi in zip(ys, X)), sp.zeros(3, 3))
        mu = [q[k] + Xm[k, k] + sum(Xm[k, j] ** 2 / (q[k] - q[j]) for j in range(3) if j != k) for k in range(3)]
        n2 = 1 - sum(Xm[0, j] ** 2 / (q[0] - q[j]) ** 2 for j in (1, 2))
        Ip = sp.expand(n2 * (mu[1] - mu[2]) ** 2)
        z = {y: 0 for y in ys}
        I0, gI, HI = Ip.subs(z), sp.Matrix([sp.diff(Ip, y).subs(z) for y in ys]), sp.hessian(Ip, ys).subs(z)
    I0, gI, HI = I0 * inertia_factor, gI * inertia_factor, HI * inertia_factor
    H = (HV + HJ**2 / 4 * (2 * gI * gI.T / I0**3 - HI / I0**2)).applyfunc(sp.simplify)
    _SYM_CACHE[key] = H
    return H


def clock_expansion(ABC):
    """the clock point to second order in J from the stationarity of P(s, u) + J^2 / 4u (P the chart's potential about
    the vacuum, u = d^2), solved order by order in sympy"""
    A, B, C = (sp.nsimplify(v) for v in ABC)
    S0 = vacuum_S0(ABC)
    s, u = sp.symbols("s u", positive=True)
    q = (S0 + s, -(S0 + s) / 2 + sp.sqrt(u) / 2, -(S0 + s) / 2 - sp.sqrt(u) / 2)
    t2 = sum(t**2 for t in q)
    P = sp.expand(A / 2 * t2 - B / 3 * sum(t**3 for t in q) + C / 4 * t2**2)
    s1, s2, u1, u2 = sp.symbols("s1 s2 u1 u2")
    sub = {s: s1 * HJ + s2 * HJ**2, u: u1 * HJ + u2 * HJ**2}
    eq1 = sp.expand(sp.diff(P, s).subs(sub))
    eq2 = sp.expand((sp.diff(P, u) * 4 * u**2 - HJ**2).subs(sub))
    r = [x for x in sp.solve([eq1.coeff(HJ, 1), eq2.coeff(HJ, 2)], [s1, u1], dict=True) if x[u1].is_positive][0]
    r.update(sp.solve([sp.expand(eq1.subs(r)).coeff(HJ, 2), sp.expand(eq2.subs(r)).coeff(HJ, 3)], [s2, u2], dict=True)[0])
    return dict(S=S0 + r[s1] * HJ + r[s2] * HJ**2, u=r[u1] * HJ + r[u2] * HJ**2)


def hessian_leading(ABC, term):
    """each diagonal entry of the exact Hessian (hess_claimed) along the clock's expansion, its leading term in J (sympy
    series); beside it the closed forms claimed: raw diag(2 V_SS / 3, 8 V_dd, 0, -V_dd / 2, -V_dd / 2); projected the
    same with the tilt entries 2 W_c J / (9 S0^2)"""
    H = hess_claimed(ABC, term)
    ce = clock_expansion(ABC)
    sub = {HS: ce["S"], HD: sp.sqrt(ce["u"])}
    diag = []
    for i in range(5):
        e = sp.series(H[i, i].subs(sub), HJ, 0, 2).removeO()
        diag.append(sp.simplify(e.as_leading_term(HJ)) if sp.simplify(e) != 0 else sp.Integer(0))
    A, B, C = (sp.nsimplify(v) for v in ABC)
    S0 = vacuum_S0(ABC)
    Sx, dx = sp.symbols("S_ d_", real=True)
    q = (Sx, -Sx / 2 + dx / 2, -Sx / 2 - dx / 2)
    V = A / 2 * sum(t**2 for t in q) - B / 3 * sum(t**3 for t in q) + C / 4 * sum(t**2 for t in q) ** 2
    Vdd, VSS = sp.diff(V, dx, 2).subs({Sx: S0, dx: 0}), sp.diff(V, Sx, 2).subs({Sx: S0, dx: 0})
    Wc = sp.sqrt(Vdd / 2)
    tilt = -Vdd / 2 if term == "raw" else 2 * Wc * HJ / (9 * S0**2)
    return dict(diag=diag, claimed=[2 * VSS / 3, 8 * Vdd, sp.Integer(0), tilt, tilt], Vdd=Vdd, VSS=VSS, Wc=Wc, J=HJ)


def hess_exact_at(ABC, term, S, d, J):
    key = ("lamb", tuple(ABC), term)
    if key not in _SYM_CACHE:
        _SYM_CACHE[key] = sp.lambdify((HS, HD, HJ), hess_claimed(ABC, term), "mpmath")
    f = _SYM_CACHE[key]
    with mp.workdps(50):
        S, d = mp.mpf(S), mp.mpf(d)
        M = f(mp.mpf(S), mp.mpf(d), mp.mpf(J))
        return np.array([[float(M[i, j]) for j in range(5)] for i in range(5)])


def hess_fd_at(ABC, term, S, d, J, h="1e-15", dps=60):
    """central differences of E_J in mpmath (the numerical side), at (S, d, J) given as strings or mpf"""
    with mp.workdps(dps):
        S, d = mp.mpf(S), mp.mpf(d)
        base = mp.matrix([[S, 0, 0], [0, -S / 2 + d / 2, 0], [0, 0, -S / 2 - d / 2]])
        return fd_hessian(lambda x: E5_mp(x, base, J, ABC, 0, term), 5, mp.mpf(h))


# ============================================================================ the family of B2
def b2_family(ce, variant, term, n, W=0.9):
    """the chart's points (S, d), each turning rigidly about e_L at the rate W: the kinetic energy from the term's
    definition (ke_by_time) against I(Q) W^2 of (F5) (raw commutator). U-pin: the sector's points; U-chart: the chart's"""
    pts = []
    for S in np.linspace(-0.9, 1.5, n):
        for d in np.linspace(0.05, 1.5, n):
            if variant == "U-pin" and (S <= 0 or d > 3 * S):
                continue
            pts.append((float(S), float(d)))
    fam = []
    for S, d in pts:
        Q = chart_Q(S, d)
        if term == "R-kin":
            ke = 0.0  # the kinetic term of record: tr of commutators of Qdot with spatial gradients, zero when uniform
        else:
            ke = ke_by_time(Q, term, W)
        fam.append(dict(S=S, split=d, KE=ke, I=I_raw(Q), Omega=W))
    return dict(family=fam)


# ============================================================================ section 9 (C-17)
def poisson(f, g, qs, ps):
    return sp.expand(sum(sp.diff(f, q) * sp.diff(g, p) - sp.diff(f, p) * sp.diff(g, q) for q, p in zip(qs, ps)))


def sec9_brackets(ABC, three_d=False):
    """the minor block about the static vacuum, coordinates orthonormal for tr(dQ dQ): V restricted to
    Q0 + q1 X_2 + q2 X_3 (and, for the failing input, + q3 X_1), its quadratic and quartic parts; the brackets of the
    oscillator's conserved tensor and of L with H2 and H4"""
    A, B, C = (sp.nsimplify(v) for v in ABC)
    S0 = vacuum_S0(ABC)
    q1, q2, q3, p1, p2, p3, eps = sp.symbols("q1 q2 q3 p1 p2 p3 epsilon", real=True)
    X = [sp.Matrix(Xi.tolist()).applyfunc(sp.nsimplify) for Xi in BASIS5]
    X = [sp.Matrix([[sp.nsimplify(e, [sp.sqrt(2), sp.sqrt(6)]) for e in row] for row in Xi.tolist()]) for Xi in BASIS5]
    Q0 = sp.diag(S0, -S0 / 2, -S0 / 2)
    qs, ps = ([q1, q2, q3], [p1, p2, p3]) if three_d else ([q1, q2], [p1, p2])
    M = Q0 + q1 * X[1] + q2 * X[2] + (q3 * X[0] if three_d else sp.zeros(3, 3))
    t2 = (M * M).trace()
    V = A / 2 * t2 - B / 3 * (M**3).trace() + C / 4 * t2**2
    Vs = sp.expand(V.subs({q: eps * q for q in qs}))
    V2 = Vs.coeff(eps, 2)
    V4 = Vs.coeff(eps, 4)
    V3 = Vs.coeff(eps, 3)
    H2 = sum(p**2 for p in ps) / 2 + V2
    w2 = sp.simplify(2 * V2.coeff(q1, 2))
    Aij = {(i, j): ps[i] * ps[j] + w2 * qs[i] * qs[j] for i in range(len(qs)) for j in range(i, len(qs))}
    Lz = q1 * p2 - q2 * p1
    with_H2 = {f"{k}": sp.simplify(poisson(a, H2, qs, ps)) for k, a in Aij.items()}
    with_H4 = {f"{k}": sp.simplify(poisson(a, V4, qs, ps)) for k, a in Aij.items()}
    return dict(w2=str(w2), V3_zero=bool(sp.simplify(V3) == 0) if not three_d else None,
                A_with_H2_zero=bool(all(v == 0 for v in with_H2.values())),
                A_with_H4_zero=bool(all(v == 0 for v in with_H4.values())),
                L_with_H2_zero=bool(sp.simplify(poisson(Lz, H2, qs, ps)) == 0),
                L_with_H4_zero=bool(sp.simplify(poisson(Lz, V4, qs, ps)) == 0),
                H4=str(sp.factor(V4)))


# ============================================================================ the routes (Ua), (Ub), (Uc)
def _sym_traceless():
    a = sp.symbols("a0:5", real=True)
    return sp.Matrix([[a[0], a[3], a[4]], [a[3], a[1], a[2]], [a[4], a[2], -a[0] - a[1]]]), a


def _rand_traceless(rng):
    M = rng.normal(size=(3, 3))
    M = (M + M.T) / 2
    return M - np.trace(M) / 3 * np.eye(3)


def _euler_sym():
    al, be, ga = sp.symbols("alpha beta gamma", real=True)
    Rz = lambda a: sp.Matrix([[sp.cos(a), -sp.sin(a), 0], [sp.sin(a), sp.cos(a), 0], [0, 0, 1]])  # noqa: E731
    Ry = lambda a: sp.Matrix([[sp.cos(a), 0, sp.sin(a)], [0, 1, 0], [-sp.sin(a), 0, sp.cos(a)]])  # noqa: E731
    return Rz(al) * Ry(be) * Rz(ga), (al, be, ga)


def _euler_num(a, b, g):
    Rz = lambda t: np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]])  # noqa: E731
    Ry = lambda t: np.array([[math.cos(t), 0, math.sin(t)], [0, 1, 0], [-math.sin(t), 0, math.cos(t)]])  # noqa: E731
    return Rz(a) @ Ry(b) @ Rz(g)


def _quat_R():
    a, b, c, w = sp.symbols("qa qb qc qw", real=True)
    N = a * a + b * b + c * c + w * w
    R = sp.Matrix([[w * w + a * a - b * b - c * c, 2 * (a * b - w * c), 2 * (a * c + w * b)],
                   [2 * (a * b + w * c), w * w - a * a + b * b - c * c, 2 * (b * c - w * a)],
                   [2 * (a * c - w * b), 2 * (b * c + w * a), w * w - a * a - b * b + c * c]])
    return R, N  # R = N times a rotation, for every nonzero (a, b, c, w): R R^T = N^2 1


def _proj_identity_sym():
    """I_proj = (e_L . n)^2 Delta^2 on Q = R D R^T for a general (unnormalized) quaternion: both sides scaled by N^24,
    with n = R e1 / N the long eigenvector (S the largest eigenvalue of D in the sector)"""
    if "proj_q" in _SYM_CACHE:
        return _SYM_CACHE["proj_q"]
    R, N = _quat_R()
    S, d = sp.symbols("S delta", positive=True)
    G1 = sp.Matrix([[0, 0, 0], [0, 0, -1], [0, 1, 0]])
    Qn = R * sp.diag(S, -S / 2 + d / 2, -S / 2 - d / 2) * R.T     # N^2 Q
    nn = R * sp.Matrix([1, 0, 0])                                  # N n
    Pn = N**2 * sp.eye(3) - nn * nn.T                              # N^2 P
    PQP = Pn * Qn * Pn                                             # N^6 P Q P
    B8 = N**2 * PQP - PQP.trace() / 2 * Pn                         # N^8 B
    X = Pn * (G1 * B8 - B8 * G1) * Pn                              # N^12 P [G, B] P
    out = ((X * X).trace() / 2, N**22 * nn[0] ** 2 * d**2)
    _SYM_CACHE["proj_q"] = out
    return out


def steps_Ua(ce, five, hess, lead, exact):
    G1 = sp.Matrix([[0, 0, 0], [0, 0, -1], [0, 1, 0]])
    e = sp.Matrix([1, 0, 0])

    def inertia_sym():
        Q, a = _sym_traceless()
        raw = ((G1 * Q - Q * G1) ** 2).trace() / 2
        P0 = sp.diag(0, 1, 1)
        B0 = P0 * Q * P0 - (P0 * Q * P0).trace() / 2 * P0
        fixed = ((G1 * B0 - B0 * G1) ** 2).trace() / 2
        return sp.Matrix([raw, fixed]), sp.Matrix([(e.T * (2 * (Q * Q).trace() * sp.eye(3) - 3 * Q * Q) * e)[0],
                                                    (Q[1, 1] - Q[2, 2]) ** 2 + 4 * Q[1, 2] ** 2])

    def inertia_num(rng):
        Q = _rand_traceless(rng)
        return np.array([I_raw(Q), I_proj_fixed(Q)]), np.array([EL @ (2 * np.trace(Q @ Q) * np.eye(3) - 3 * Q @ Q) @ EL,
                                                               (Q[1, 1] - Q[2, 2]) ** 2 + 4 * Q[1, 2] ** 2])

    def proj_num(rng):
        Sv, dv = rng.uniform(0.3, 1.5), rng.uniform(0.01, 0.9)
        dv = min(dv, 2.9 * Sv)
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        Rn = _euler_num(0, 0, 0)
        w, a, b, c = q
        Rn = np.array([[w*w+a*a-b*b-c*c, 2*(a*b-w*c), 2*(a*c+w*b)], [2*(a*b+w*c), w*w-a*a+b*b-c*c, 2*(b*c-w*a)],
                       [2*(a*c-w*b), 2*(b*c+w*a), w*w-a*a-b*b+c*c]])
        Q = Rn @ np.diag([Sv, -Sv / 2 + dv / 2, -Sv / 2 - dv / 2]) @ Rn.T
        return I_proj_moving(Q), (Rn[0, 0] ** 2) * dv * dv

    nv = sp.symbols("n1:4", real=True)
    dd = sp.Symbol("delta", positive=True)

    def bound_sym():
        n = sp.Matrix(nv)
        cr = e.cross(n)
        return ((e.T * e)[0] * (n.T * n)[0] - (e.T * n)[0] ** 2) * dd**2, (cr.T * cr)[0] * dd**2

    def bound_num(rng):
        n = rng.normal(size=3)
        n /= np.linalg.norm(n)
        dv = rng.uniform(0.01, 1)
        return (1 - n[0] ** 2) * dv * dv, float(np.linalg.norm(np.cross(EL, n)) ** 2) * dv * dv

    q = sp.symbols("q1:4", real=True)

    def tilt_sym():
        Qc = sp.diag(*q)
        G3 = sp.Matrix([[0, -1, 0], [1, 0, 0], [0, 0, 0]])
        G2 = sp.Matrix([[0, 0, 1], [0, 0, 0], [-1, 0, 0]])
        X4 = sp.Matrix([[0, 1, 0], [1, 0, 0], [0, 0, 0]]) / sp.sqrt(2)
        X5 = sp.Matrix([[0, 0, 1], [0, 0, 0], [1, 0, 0]]) / sp.sqrt(2)
        return (sp.Matrix.hstack(G3 * Qc - Qc * G3, G2 * Qc - Qc * G2),
                sp.Matrix.hstack(sp.sqrt(2) * (q[0] - q[1]) * X4, sp.sqrt(2) * (q[2] - q[0]) * X5))

    def tilt_num(rng):
        qq = rng.normal(size=3)
        Qc = np.diag(qq)
        X3 = gen([0, 0, 1]) @ Qc - Qc @ gen([0, 0, 1])
        X2 = gen([0, 1, 0]) @ Qc - Qc @ gen([0, 1, 0])
        return np.hstack([X3, X2]), np.hstack([math.sqrt(2) * (qq[0] - qq[1]) * BASIS5[3],
                                               math.sqrt(2) * (qq[2] - qq[0]) * BASIS5[4]])

    def exact_num(rng):
        Sv, dv = rng.uniform(0.4, 1.5), rng.uniform(0.05, 0.9)
        dv = min(dv, 2.5 * Sv)
        Jv = 10 ** rng.uniform(-4, 0)
        out = []
        for t in ("raw", "projected"):
            out.append((hess_fd_at(ce.ABC, t, repr(Sv), repr(dv), Jv), hess_exact_at(ce.ABC, t, Sv, dv, Jv)))
        l = np.concatenate([o[0].ravel() for o in out])
        r = np.concatenate([o[1].ravel() for o in out])
        return l, r, float(np.max(np.abs(r)))

    def exact_sym():
        return (sp.Matrix.hstack(hess_definition(ce.ABC, "raw"), hess_definition(ce.ABC, "projected")),
                sp.Matrix.hstack(hess_claimed(ce.ABC, "raw"), hess_claimed(ce.ABC, "projected")))

    steps = [
        dict(name="Ua.inertia_general", kind="identity", sym=inertia_sym, num=inertia_num,
             scope="general symmetric traceless Q: the raw term and the projected term with the fixed plane"),
        dict(name="Ua.inertia_projected", kind="identity", sym=_proj_identity_sym, num=proj_num, n=60,
             scope="Q = R D R^T for a general quaternion (R unnormalized, both sides scaled by its norm), D in the "
                   "sector; the moving plane"),
        dict(name="Ua.proj_bound", kind="identity", sym=bound_sym, num=bound_num,
             scope="Lagrange: |e_L|^2 |n|^2 - (e_L . n)^2 = |e_L x n|^2, times Delta^2; with |n| = 1 it gives "
                   "Delta^2 - I_proj = |e_L x n|^2 Delta^2 >= 0"),
        dict(name="Ua.global_five", kind="computed", fn=lambda: dict(ok=bool(five["ok"]), detail=five["detail"])),
        dict(name="Ua.EJ_five", kind="link", rests_on=["Ua.inertia_general", "Ua.inertia_projected"]),
        dict(name="Ua.clock_solve", kind="computed", fn=lambda: dict(ok=bool(hess["clock_ok"]))),
        dict(name="Ua.clock_frozen", kind="link", rests_on=["Ua.clock_solve"]),
        dict(name="Ua.hessian_exact", kind="identity", sym=exact_sym, num=exact_num, n=exact.get("n", 20),
             scope="the exact Hessian at a general chart point (S, d) and charge J, both terms; numerical side: central "
                   "differences of E_J at 60 digits"),
        dict(name="Ua.hessian_leading", kind="identity",
             sym=lambda: (sp.Matrix(lead["raw"]["diag"] + lead["projected"]["diag"]),
                          sp.Matrix(lead["raw"]["claimed"] + lead["projected"]["claimed"])), num=None,
             scope="each diagonal entry of the exact Hessian along the clock's expansion, its leading term in J"),
        dict(name="Ua.hessian_numeric", kind="computed", fn=lambda: dict(ok=bool(hess["fd_ok"]), deviation=hess["deviation"])),
        dict(name="Ua.tilt_directions", kind="identity", sym=tilt_sym, num=tilt_num,
             scope="both tilts: the turns about e3 and e2"),
    ]
    return RD.check_steps(steps)


def _perp(n):
    t = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    a = t - n * (t @ n)
    a /= np.linalg.norm(a)
    return a, np.cross(n, a)


def _record_links():
    """M5.71.1 item 1 (the law on the clock, REPRODUCED) and M5.71.2 Part B (B1 to B5 together give the law), read from
    their tracked summaries"""
    try:
        s1 = json.loads((RD.RDIR / "data" / "m5_71_1_summary.json").read_text())
        item1 = [r for r in s1["scored"] if r.get("item") == 1]
        ok1 = bool(item1) and all(r.get("word") == "REPRODUCED" for r in item1)
        s2 = json.loads((RD.RDIR / "data" / "m5_71_2_summary.json").read_text())
        ok2 = s2["words"].get("together_give_law") is True
    except (OSError, KeyError, ValueError) as exc:
        return dict(ok=False, why=str(exc))
    return dict(ok=bool(ok1 and ok2), item1_words=[r.get("word") for r in item1], together_give_law=ok2)


def steps_Ub(least_ok):
    S, d = sp.symbols("S delta", real=True)

    def sector_sym():
        q = (S, -S / 2 + d / 2, -S / 2 - d / 2)
        return q[0] - q[1], 3 * S / 2 - d / 2

    def sector_num(rng):
        # from the definition: the e_L eigenvalue minus the larger of the two others, eigenvalues by numpy
        Sv, dv = rng.uniform(-1, 2), rng.uniform(0, 2)
        Q = _rot([0.0, 0, 1], 0.0) @ chart_Q(Sv, dv)
        w = np.linalg.eigvalsh(Q[1:, 1:])
        return Q[0, 0] - float(np.max(w)), 1.5 * Sv - 0.5 * dv, max(abs(Q).max(), 1.0)

    steps = [dict(name="Ub.sector", kind="identity", sym=sector_sym, num=sector_num),
             dict(name="Ub.least_sector_chart", kind="computed", fn=lambda: dict(ok=bool(least_ok))),
             dict(name="Ub.record", kind="computed", fn=_record_links),
             dict(name="Ub.item1_partB", kind="link", rests_on=["Ub.record"]),
             dict(name="Ub.U3_U4", kind="link", rests_on=["Ub.sector"]),
             dict(name="Ub.rotor", kind="link", rests_on=["Ub.record"])]
    return RD.check_steps(steps)


def steps_Uc():
    return RD.check_steps([
        dict(name="Uc.registry", kind="computed", fn=lambda: dict(
            ok=("primary constraint" in (RD.RDIR / "m5_theory_canonical.md").read_text().lower()))),
        dict(name="Uc.primary_constraint", kind="link", rests_on=["Uc.registry"])])


# ============================================================================ the part
def part_U(L, P=PLAN_U, log=print):
    ce = ChartEJ(L, P["ABC"])
    rng = np.random.default_rng(P["seed_starts"])
    S0f = float(ce.S0)
    Vvac = V_num(chart_Q(S0f, 0.0), P["ABC"])
    with mp.workdps(50):
        S0m = mp.mpf(sp.Rational(ce.S0).p) / sp.Rational(ce.S0).q
        Vvac_mp = V_mp(mp.matrix([[S0m, 0, 0], [0, -S0m / 2, 0], [0, 0, -S0m / 2]]), P["ABC"])
    log("U: the clock branch (frozen path) at the charges of the law")
    clock = {J: clock_frozen(ce, J, P["dps"]) for J in P["Js"]}
    least, least_ok = {}, True
    for variant, box in (("U-pin", P["box_pin"]), ("U-chart", P["box_chart"])):
        for term in ("raw", "projected"):
            rows = []
            for J in P["Js"]:
                r = least_on_chart(ce, J, term, variant, rng, P["n_starts"], box, clock[J], P["grad_tol"])
                if r["n_kept"] == 0:
                    least_ok = False
                rows.append(dict(J=J, **r))
            least[f"{variant}|{term}"] = rows
    log("U: five components, the global least and the Hessian")
    five, hess = {}, {}
    for term in ("raw", "projected"):
        rows = []
        for J in P["five_Js"]:
            sec = least_on_chart(ce, J, "raw", "U-pin", rng, P["n_starts"], P["box_pin"], clock_frozen(ce, J, P["dps"]),
                                 P["grad_tol"])
            bound_E = sec["least"]["E"] if sec["n_kept"] else None
            ck = clock_frozen(ce, J, P["dps"])
            Qck = chart_Q(ck["S"], ck["d"])
            g = global_five(J, P["ABC"], Vvac_mp, term, rng, P["n_starts"], P["five_scale"],
                            bound_E if term == "projected" else None,
                            clock_x=[float(np.trace(Qck @ Xi)) for Xi in BASIS5])
            rows.append(dict(J=J, sector_least=sec.get("least"), **g))
        five[term] = rows
        hess[term] = [hessian_numeric(ce, J, term, P["fd_h"], P["dps"]) for J in P["hess_Js"]]
    lead = {t: hessian_leading(P["ABC"], t) for t in ("raw", "projected")}
    routes = {}
    dev = {}
    fd_ok = True
    for t in ("raw", "projected"):
        rows = []
        for h in hess[t]:
            He = hess_exact_at(P["ABC"], t, h["clock"]["S_exact"], h["clock"]["d_exact"], h["J"])
            rel = float(np.max(np.abs(np.array(h["H"]) - He)) / np.max(np.abs(He)))
            fd_ok = fd_ok and rel <= P["hess_bar"]
            rows.append(dict(J=h["J"], fd_against_exact=rel))
        dev[t] = rows
    five_ok = all(r["n_kept"] > 0 and not r["below_bound"] for r in five["projected"]) and \
        all(r["n_kept"] > 0 for r in five["raw"])
    routes["Ua"] = steps_Ua(ce, dict(ok=five_ok, detail="no start below the bound" if five_ok else "see five"),
                            dict(clock_ok=True, fd_ok=fd_ok, deviation=dev), lead, dict(n=P["hess_points"]))
    routes["Ub"] = steps_Ub(least_ok)
    routes["Uc"] = steps_Uc()
    # the conditions, on the branch, with the global state beside
    conds = []
    Js = list(P["Js"])
    for variant in ("U-pin", "U-chart"):
        for term in ("raw", "projected"):
            lr = least[f"{variant}|{term}"]
            b1rows = [dict(J=J, split=clock[J]["d"], rigid_residual=0.0, scale=1.0) for J in Js]
            law = dict(Js=Js, splits=[clock[J]["d"] for J in Js], rates=[clock[J]["W"] for J in Js])
            fam = b2_family(ce, variant, term, P["b2_grid"])
            b3 = dict(split_at_J0=0.0, scale=1.0, curvature=float(ce.Vdd), curvature_exact=True,
                      by="the chart's potential at the vacuum: its d-d second derivative in sympy (exact)")
            b4 = dict(noether=True, least_energy_fixed_charge_rate_free=True)
            if variant == "U-pin":
                ob = [r.get("on_branch") for r in lr]
                b5 = dict(pinned=True, constrained_least_on_branch=False if any(o is False for o in ob) else
                          (None if any(o is None for o in ob) else True))
            else:
                ob = [r.get("on_branch") for r in lr]
                b5 = dict(pinned=False, global_on_branch=False if any(o is False for o in ob) else
                          (None if any(o is None for o in ob) else True), tilt_curvatures=[],
                          global_state=[dict(J=r["J"], least=r.get("least")) for r in lr[:3]])
                if RD.HELD["H1"] == "from_U_five":
                    # the tilt clause from U-five's Hessian at the same clock point under the same kinetic term
                    b5.update(tilt_curvatures=[min(h["tilt_eig"]) for h in hess[term]],
                              tilt_scales=[h["scale"] for h in hess[term]], tilt_from="U-five's Hessian (HELD H1)",
                              tilt_charges=list(P["hess_Js"]),
                              tilt_note=("the tilt clause read at the three charges section 11 fixes for the Hessian; "
                                         "the leading-order form (Ua.hessian_leading) covers the limit of small charge"))
            conds.append(dict(key=f"{variant}|{term}", member="U", variant=variant, term=term, B1=dict(rows=b1rows),
                              B2=fam, B3=b3, B4=b4, B5=b5, law=law,
                              printed=dict(global_least=[dict(J=r["J"], least=r.get("least"),
                                                              E_minus_branch=r.get("E_minus_branch"),
                                                              discarded=r.get("discarded")) for r in lr])))
    for term in ("raw", "projected"):
        tc = [min(h["tilt_eig"]) for h in hess[term]]
        ob = [r.get("on_branch") for r in five[term]]
        g_on = False if any(o is False for o in ob) else (None if any(o is None for o in ob) else True)
        conds.append(dict(key=f"U-five|{term}", member="U", variant="U-five", term=term,
                          B5=dict(pinned=False, tilt_curvatures=tc, tilt_scales=[h["scale"] for h in hess[term]],
                                  global_on_branch=g_on,
                                  global_state=[r["least"] for r in five[term]]),
                          printed=dict(hessians=hess[term], leading=[str(v) for v in lead[term]["diag"]],
                                       fd_against_exact=dev[term])))
    conds.append(dict(key="U|R-kin", member="U", variant="U-chart", term="R-kin",
                      B2=b2_family(ce, "U-chart", "R-kin", 4)))
    printed = dict(tilt_inertia={str(p): dict(raw=I_raw(_rot([0, 0, 1], p) @ chart_Q(1, 0.1) @ _rot([0, 0, 1], p).T),
                                              moving=I_proj_moving(_rot([0, 0, 1], p) @ chart_Q(1, 0.1) @ _rot([0, 0, 1], p).T),
                                              fixed=I_proj_fixed(_rot([0, 0, 1], p) @ chart_Q(1, 0.1) @ _rot([0, 0, 1], p).T))
                                   for p in P["tilt_print"]},
                   sec9=sec9_brackets(P["ABC"]), Vdd=str(ce.Vdd), S0=str(ce.S0))
    return dict(conditions=conds, routes=routes, least=least, five=five, hessians=hess, deviation=dev, printed=printed,
                terms=terms_U(P["ABC"]), tallies=[tally_U()])


def lagrangian_U(ABC, kin_factor=1, extra_rkin=False, V_factor=1):
    """member U's Lagrangian on a general symmetric traceless Q and rate Qdot (U2): kin_factor (1/2) tr Qdot^2 - V(Q) of
    (E1); the altered members of the selftest: another kinetic factor, an added tr([Qdot, dQ]^2) with a spatial gradient
    dQ, another weight of the potential"""
    Q, a = _sym_traceless()
    qd = sp.symbols("qd0:5", real=True)
    Qd = sp.Matrix([[qd[0], qd[3], qd[4]], [qd[3], qd[1], qd[2]], [qd[4], qd[2], -qd[0] - qd[1]]])
    kin = kin_factor * (Qd * Qd).trace() / 2
    gq = sp.symbols("gq0:5", real=True)
    dQ = sp.Matrix([[gq[0], gq[3], gq[4]], [gq[3], gq[1], gq[2]], [gq[4], gq[2], -gq[0] - gq[1]]])
    if extra_rkin:
        C_ = Qd * dQ - dQ * Qd
        kin = kin + (C_ * C_).trace()
    return dict(kin=kin, V=V_factor * _V_sym(Q, ABC), Q=Q, Qd=Qd, dQ=dQ, syms=(a, qd, gq))


def terms_U(ABC, **alter):
    """member U's energy (its Lagrangian, U2) against the terms of section 1, the expansion built from it"""
    A, B, C = (sp.nsimplify(v) for v in ABC)
    Lg = lagrangian_U(ABC, **alter)
    ex = RD.expansion_from_energy(Lg["kin"], Lg["V"], Lg["Q"], Lg["Qd"], Lg["dQ"], Lg["syms"])
    expr = ex["expr"]
    nm = "member U, raw term, the uniform tensor, exact"
    ns = "; ".join(ex["rest"]) or None
    return [RD.term_record("U", "R-can", expr, 1, order="exact", names=nm, not_shown=ns),
            RD.term_record("U", "R-kin", expr, 0, order="exact", names=nm + "; R-kin is zero on uniform turning",
                           not_shown=ns),
            RD.term_record("U", "R-pot", expr, 0, order="exact", names=nm, not_shown=ns,
                           other_invariant=("the quartic of (E1) in tr Q^2, tr Q^3, (tr Q^2)^2, not four targets of "
                                            "degree eight") if ex["potential_nonconstant"] else None),
            RD.term_record("U", "R-curv", expr, printed_only="not reached (the member is uniform)"),
            RD.term_record("U", "gradient", expr, printed_only="not reached (the member is uniform)"),
            RD.term_record("U", "V(E1)", expr, (A / 2, -B / 3, C / 4), order="exact", names=nm, not_shown=ns,
                           field_sign=tuple(int(sp.sign(x)) for x in (A / 2, -B / 3, C / 4)))]


def tally_U():
    return dict(key="U", reference=True,
                inputs=dict(A="the field's own", B="the field's own", C="the field's own",
                            kinetic_normalization="the field's own", gradient_stiffness="the field's own"))


# ============================================================================ selftest (constants of its own)
def selftest():
    res = []
    L = RD.load_frozen("m5_71_1_ldg.py")
    ABC = (-2, 1, 1)
    ce = ChartEJ(L, ABC)
    res.append(_ok("own chart (-2, 1, 1): S0 = 4/3, V_dd = 3 B S0 / 4 = 1", ce.S0 == sp.Rational(4, 3) and ce.Vdd == 1,
                   f"S0 {ce.S0}, Vdd {ce.Vdd}"))
    # basis orthonormal; the chart's metric diag(3/2, 1/2)
    G = np.array([[np.trace(a @ b) for b in BASIS5] for a in BASIS5])
    dS = np.diag([1, -0.5, -0.5])
    dd = np.diag([0, 0.5, -0.5])
    m = [[np.trace(a @ b) for b in (dS, dd)] for a in (dS, dd)]
    res.append(_ok("basis orthonormal for tr(dQ dQ); chart metric diag(3/2, 1/2)",
                   np.allclose(G, np.eye(5), atol=1e-15) and np.allclose(m, [[1.5, 0], [0, 0.5]], atol=1e-15)))
    # inertias against the time-derivative definition, on tensors of its own
    Q = _rot([0.3, 0.2, 1.0], 0.4) @ chart_Q(0.8, 0.3) @ _rot([0.3, 0.2, 1.0], 0.4).T
    res.append(_ok("raw and projected inertias equal the kinetic term by time differences (1e-9)",
                   abs(I_raw(Q) - ke_by_time(Q, "raw")) <= 1e-9 and abs(I_proj_moving(Q) - ke_by_time(Q, "projected")) <= 1e-9,
                   f"{I_raw(Q):.6f} {ke_by_time(Q, 'raw'):.6f} {I_proj_moving(Q):.6f} {ke_by_time(Q, 'projected'):.6f}"))
    Qt = _rot([0, 0, 1], 0.3) @ chart_Q(0.8, 0.15) @ _rot([0, 0, 1], 0.3).T
    res.append(_ok("projected moving plane: d^2 cos^2 phi on a tilted chart tensor (0.8, 0.15, 0.3 rad)",
                   abs(I_proj_moving(Qt) - 0.15**2 * math.cos(0.3) ** 2) <= 1e-13))
    res.append(_ok("projected: zero where d > 3 S (S = 0.1, d = 0.5)", abs(I_proj_moving(chart_Q(0.1, 0.5))) <= 1e-15))
    # the frozen clock point and the least on the sector / chart, a few charges
    rng = np.random.default_rng(5150)
    Js = (1e-6, 1e-4)
    okb = True
    for J in Js:
        c = clock_frozen(ce, J)
        r = least_on_chart(ce, J, "raw", "U-pin", rng, 8, ((0.0, 2.4), (1e-4, 2.4)), c)
        rc = least_on_chart(ce, J, "raw", "U-chart", rng, 8, ((-1.2, 2.4), (1e-4, 2.4)), c)
        rp = least_on_chart(ce, J, "projected", "U-chart", rng, 8, ((-1.2, 2.4), (1e-4, 2.4)), c)
        okb = okb and r["on_branch"] and not rc["on_branch"] and rp["on_branch"] and rc["least"]["S"] < 0
    res.append(_ok("own chart: sector's least on the clock, chart's least the rotor (S < 0), projected chart's on the clock",
                   okb))
    # the five-component global least read by section 4's rules: candidates the converged starts and the clock itself;
    # the projected term on the own chart (on the branch), the raw term (a state about another axis truly lower)
    with mp.workdps(50):
        S0m = mp.mpf(4) / 3
        V0m = V_mp(mp.matrix([[S0m, 0, 0], [0, -S0m / 2, 0], [0, 0, -S0m / 2]]), ABC)
    reads = {}
    for term in ("projected", "raw"):
        for J in (1e-6, 1e-4, 1e-2):
            ck = clock_frozen(ce, J)
            Qk = chart_Q(ck["S"], ck["d"])
            g = global_five(J, ABC, V0m, term, rng, 6, 1.5, clock_x=[float(np.trace(Qk @ Xi)) for Xi in BASIS5])
            reads[(term, J)] = (g["on_branch"], g["n_kept"], g["discarded"]["not_converged"],
                                min([c["E"] for c in g["starts"]] or [math.inf]) / g["clock_E"])
    print("    five components:", reads)
    res.append(_ok("five components by section 4's rules: projected on the branch at 1e-6, 1e-4, 1e-2 (every kept start "
                   "the clock modulo the turn); raw another axis (LACKS) at each",
                   all(reads[("projected", J)][0] is True for J in (1e-6, 1e-4, 1e-2))
                   and all(reads[("raw", J)][0] is False for J in (1e-6, 1e-4, 1e-2))))
    up = [dict(E=1.2, is_clock=False), dict(E=1.0, is_clock=True), dict(E=1.3, is_clock=False)]
    rb = read_global(up + [dict(E=1.0 + 1e-14, is_clock=False)], 1.0, 1e-12)
    res.append(_ok("read_global: a tie with a non-clock state undecided; above on the branch; below another axis; fewer "
                   "than 3 converged starts undecided",
                   rb["on_branch"] is None and read_global(up, 1.0, 1e-12)["on_branch"] is True
                   and read_global(up + [dict(E=0.9, is_clock=False)], 1.0, 1e-12)["on_branch"] is False
                   and read_global(up[:2], 1.0, 1e-12)["on_branch"] is None))
    # the exact Hessian: definition against the closed form (sympy), its numerical side at a few random points, the
    # finite-difference Hessian at the frozen clock point against the exact one, the leading entries along the clock
    lead = {t: hessian_leading(ABC, t) for t in ("raw", "projected")}
    for term in ("raw", "projected"):
        h = hessian_numeric(ce, 1e-6, term)
        He = hess_exact_at(ABC, term, h["clock"]["S_exact"], h["clock"]["d_exact"], 1e-6)
        rel = float(np.max(np.abs(np.array(h["H"]) - He)) / np.max(np.abs(He)))
        res.append(_ok(f"Hessian {term}: finite differences at the clock (J = 1e-6) against the exact one (1e-10); phase "
                       "entry zero", rel <= 1e-10 and abs(h["phase_entry"]) <= 1e-10 * h["scale"], f"{rel:.1e}"))
    res.append(_ok("leading entries along the clock: raw tilt -V_dd / 2 = -1/2, projected tilt sqrt2 J / 16, phase 0",
                   sp.simplify(lead["raw"]["diag"][3] + sp.Rational(1, 2)) == 0
                   and sp.simplify(lead["projected"]["diag"][3] - sp.sqrt(2) * HJ / 16) == 0
                   and lead["raw"]["diag"][2] == 0, str(lead["projected"]["diag"])))
    st = steps_Ua(ce, dict(ok=True, detail=""), dict(clock_ok=True, fd_ok=True, deviation=[]), lead, dict(n=3))
    res.append(_ok("(Ua) steps on the own chart: all checked (the quaternion identity included)", st["all_checked"],
                   str(st["not_closed"])))
    bad = dict(raw=dict(lead["raw"]), projected=dict(lead["projected"]))
    bad["raw"]["claimed"] = list(bad["raw"]["claimed"])
    bad["raw"]["claimed"][3] = -lead["raw"]["Vdd"] / 3
    sb = steps_Ua(ce, dict(ok=True, detail=""), dict(clock_ok=True, fd_ok=True, deviation=[]), bad, dict(n=1))
    Hd, Hw = hess_definition(ABC, "raw"), hess_claimed(ABC, "raw", inertia_factor=2)
    res.append(_ok("(Ua) fails on a wrong leading claim and on an altered member (inertia doubled)",
                   "Ua.hessian_leading" in sb["not_closed"] and not RD.sym_zero(Hd - Hw)))
    # the terms built from the Lagrangian; a wrong factor in the member fails each word
    w0 = {t["term"]: RD.read_term(t)["word"] for t in terms_U(ABC) if not t.get("printed_only")}
    wk = {t["term"]: RD.read_term(t)["word"] for t in terms_U(ABC, kin_factor=2) if not t.get("printed_only")}
    wr = {t["term"]: RD.read_term(t)["word"] for t in terms_U(ABC, extra_rkin=True) if not t.get("printed_only")}
    wv = {t["term"]: RD.read_term(t)["word"] for t in terms_U(ABC, V_factor=2) if not t.get("printed_only")}
    res.append(_ok("terms of U built from its Lagrangian: R-can, V(E1) REPRODUCES, R-kin DIFFERS (zero); a doubled kinetic "
                   "term, an added velocity-gradient term, a doubled potential each make that word fail",
                   w0 == {"R-can": "REPRODUCES", "R-kin": "DIFFERS", "R-pot": "DIFFERS", "V(E1)": "REPRODUCES"}
                   and wk["R-can"] != "REPRODUCES" and wr["R-kin"] != "DIFFERS" and wv["V(E1)"] != "REPRODUCES",
                   f"{w0} {wk['R-can']} {wr['R-kin']} {wv['V(E1)']}"))
    # B2 family: raw MET on the chart; projected LACKS on the chart, MET on the sector; R-kin LACKS
    w = [RD.read_B2(b2_family(ce, v, t, 6))["word"] for v, t in (("U-chart", "raw"), ("U-chart", "projected"),
                                                                  ("U-pin", "projected"), ("U-chart", "R-kin"))]
    res.append(_ok("B2 family: chart raw MET, chart projected LACKS, sector projected MET, R-kin LACKS",
                   w == ["MET", "LACKS", "MET", "LACKS"], str(w)))
    # section 9 on the own chart, and the failing input
    s9 = sec9_brackets(ABC)
    s9f = sec9_brackets(ABC, three_d=True)
    res.append(_ok("sec 9: A with H2 zero, A with H4 not, L with both zero; the 3D tensor fails with H2",
                   s9["A_with_H2_zero"] and not s9["A_with_H4_zero"] and s9["L_with_H2_zero"] and s9["L_with_H4_zero"]
                   and s9["V3_zero"] and not s9f["A_with_H2_zero"], f"w2 = {s9['w2']}"))
    print(f"uniform selftest: {sum(res)} of {len(res)} passed", flush=True)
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
