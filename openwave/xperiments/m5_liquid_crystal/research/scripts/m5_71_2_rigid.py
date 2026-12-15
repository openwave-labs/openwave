"""M5.71.2, Part R, rigid biaxial entities (m5_71_2_task_details.md, TASK PLANNING section 12, with sections 5, 6 and 10):
the entity (F8), the rigid-body integrator, the symbolic steps of (Ra), (Rb), (Rc), the sampler, the instrument with
the long axes pinned (R-pin) and free (R-free), the toys of C-21 and C-22, the reader of a set (C-23), the remarks
(R3), (R4).

EQUATIONS FIRST
---------------
(F8) T_b = (c c^T - 1/3) + lam (a a^T - b b^T) = diag(lam - 1/3, -lam - 1/3, 2/3) in the body axes (a, b, c);
     I = diag(I_a, I_b, I_c); T_k = R_k T_b R_k^T, L_k = R_k I w_k, E_k = (1/2) w_k^T I w_k (w_k the body rates).
     One entity turned about c: raw minor split 2 lam, I(T) = 4 lam^2, (1/2) tr Tdot^2 = 4 lam^2 W^2, charge 8 lam^2 W;
     its own kinetic energy (1/2) I_c W^2, charge I_c W.
(F9) long axes along e_L at the angles theta_k: T_bar = diag(-1/3, -1/3, 2/3) + lam [[Re z, Im z, 0], [Im z, -Re z, 0],
     [0, 0, 0]], z = (1/N) sum exp(2 i theta_k), c_theta = |z|, Delta(T_bar) = 2 lam c_theta, I(T_bar) = 4 lam^2 c_theta^2.
(Ra) R-pin: least <E> = J^2 / 2 I_c on the states with every rate J / I_c, any phases; Delta = 2 lam c_theta in
     [0, 2 lam]. R-free: least <E> = J^2 / 2 I_max, every entity turning about a body axis of largest moment along e_L
     at J / I_max; the interval [0, 2 lam] (axis c), [0, 1 + lam] (axis a), [0, 1 - lam] (axis b).
     Steps (section 10): sum L_i^2 / 2 I_i - |L|^2 / 2 I_max = sum L_i^2 (I_max - I_i) / 2 I_i I_max;
     |L|^2 |e|^2 - (L . e)^2 = |L x e|^2 (unit e); N sum x_k^2 - (sum x_k)^2 = sum_{i<j} (x_i - x_j)^2 (N = 2 to 6,
     the general form by Lagrange's identity, named); a turn about a principal axis is steady (Euler's equations);
     the average is linear in exp(2 i theta_k) (F9); two entities at angles differing by phi give |cos phi|.
(Rb) on the least set of R-pin J_par = I_c W at every c_theta; J_kin = 2 I(T_bar) W = 8 lam^2 c_theta^2 W.
(Rc) the rate J / I_c (R-pin) or J / I_max (R-free), leading exponent 1 in J.
(R3) held c_theta: Delta = 2 lam c_theta (exponent 0); a fraction f at a held rate W0: J = f I_c W0, Delta = 2 lam f
     (exponent 1). (R4) J_kin at a held rate W0: Delta = sqrt(J_kin / 2 W0) (exponent 1/2 by the definition).

EQUATION-TO-CODE MAP
--------------------
    (F8), (F9)                            body_tensor, entity_tensor, Rz, sym_entity (C-18), sym_F9
    the rigid-body integrator             integrate_body, rigid_turn_dev (C-19)
    the steps of (Ra), (Rb), (Rc)         steps_Ra, steps_Rb, steps_Rc (checked by m5_71_2_class.check_steps)
    the sampler (C-20)                    single_state_bound, search_free, search_pin, equality_states
    the instrument                        PinProblem, FreeProblem, run_starts (SLSQP, constraint in logarithms)
    the toys of C-21 and C-22             toy_select (L, Q, Z), weighted_pin, weighted_free
    the reader of a set (C-23)            read_met_starts, interval_of, set_reader
    the turning frame (C-24)              pinned_turning_dev, coherent_phases
    the part                              part_R ((Ra), (Rb), (Rc), the remarks (R3), (R4))

MODES
-----
    python3 -I m5_71_2_rigid.py --selftest
    (the part runs only from the driver m5_71_2_run.py)
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.dont_write_bytecode = True

import m5_71_2_orbit as ORB  # noqa: E402
import m5_71_2_class as CLS  # noqa: E402

import argparse  # noqa: E402
import math  # noqa: E402

import mpmath as mp  # noqa: E402
import numpy as np  # noqa: E402
import sympy as sp  # noqa: E402
from scipy.integrate import solve_ivp  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

CodeFault = ORB.CodeFault
EL = np.array([0.0, 0.0, 1.0])

PLAN_R = dict(
    lam=0.25, inertias=((1.0, 1.7, 2.2), (2.2, 1.7, 1.0)), N=8, n_starts=20, J=1.0, seed_starts=71254,
    res_bar=1e-12, eta_bar=1e-12, maxiter=3000, n_times=64, spread_bar=1e-6, widen=1e-12,
    c19=dict(I=(1.0, 1.7, 2.2), lam=0.25, w0=(0.0, 0.0, 0.8), w_fail=(0.08, 0.0, 0.8), periods=3, nsamp=301,
             turn_bar=1e-10, cons_bar=1e-12),
    c20=dict(seed=71251, n_single=100000, n_ens=10000, n_max=50, bar=1e-12, eq_seed=71252, eq_n=1000000, n_se=5.0),
    c21=dict(seed=71253, N=8, n_starts=20, k=0.75, I0=0.8, lam=0.25, kap=0.4, res_bar=1e-10,
             Js=tuple(float(10.0 ** (-10 + i / 10)) for i in range(11)), split_bar=1e-6, rate_bar=1e-6),
    c22=dict(N=8, Js=(1e-6, 1e-3, 1.0), bar=1e-12, base=(1.0, 1.7, 2.2), n_starts=20, seed=71256),
    c24=dict(seed=71255, ct=(0.0, 0.25, 0.5, 0.75, 1.0), n_samp=1000000, bar=1e-10, fail_bar=1e-3),
    Ic_review=None,
)
PLAN_R["Ic_review"] = 8 * PLAN_R["lam"] ** 2


# ============================================================================ (F8), (F9)
def body_tensor(lam):
    return np.diag([lam - 1 / 3, -lam - 1 / 3, 2 / 3])


def Rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def entity_tensor(R, lam):
    return R @ body_tensor(lam) @ R.T


def G_gen(e=EL):
    e = np.asarray(e, float)
    return np.array([[0, -e[2], e[1]], [e[2], 0, -e[0]], [-e[1], e[0], 0]])


def I_of(T, e=EL):
    """(F5): I(T) = (1/2) tr([G, T]^2) for the turn about e ([G, T] is symmetric for a symmetric T)"""
    G = G_gen(e)
    C = G @ T - T @ G
    return float(0.5 * np.trace(C @ C))


def sym_entity(lam_value=None):
    """C-18 in sympy: the entity turned about c; returns each identity as a bool (lam_value, the selftest only: a
    number of its own in place of the symbol lambda)"""
    lam, th, W, t = sp.symbols("lambda theta Omega t", positive=True)
    if lam_value is not None:
        lam = sp.nsimplify(lam_value)
    Tb = sp.diag(lam - sp.Rational(1, 3), -lam - sp.Rational(1, 3), sp.Rational(2, 3))
    R = sp.Matrix([[sp.cos(th), -sp.sin(th), 0], [sp.sin(th), sp.cos(th), 0], [0, 0, 1]])
    T = R * Tb * R.T
    out = {}
    out["turning_frame_equals_Tb"] = all(sp.simplify(e) == 0 for e in (R.T * T * R - Tb))
    avg = T.applyfunc(lambda e: sp.integrate(e, (th, 0, 2 * sp.pi)) / (2 * sp.pi))
    out["average_uniaxial"] = all(sp.simplify(e) == 0 for e in (avg - sp.diag(-sp.Rational(1, 3), -sp.Rational(1, 3),
                                                                               sp.Rational(2, 3))))
    out["raw_split_2lam"] = bool(sp.simplify(Tb[0, 0] - Tb[1, 1] - 2 * lam) == 0)
    G = sp.Matrix([[0, -1, 0], [1, 0, 0], [0, 0, 0]])
    C = G * T - T * G
    IT = sp.simplify(sp.Rational(1, 2) * (C * C).trace())
    out["I_T_4lam2"] = sp.simplify(IT - 4 * lam**2) == 0
    Tt = T.subs(th, W * t)
    kin = sp.simplify(sp.Rational(1, 2) * (Tt.diff(t) ** 2).trace())
    out["kinetic_4lam2W2"] = sp.simplify(kin - 4 * lam**2 * W**2) == 0
    out["charge_8lam2W"] = sp.simplify(sp.diff(kin, W) - 8 * lam**2 * W) == 0
    return out


def sym_F9(N=3):
    lam = sp.symbols("lambda", positive=True)
    ths = sp.symbols(f"t1:{N + 1}", real=True)
    Tb = sp.diag(lam - sp.Rational(1, 3), -lam - sp.Rational(1, 3), sp.Rational(2, 3))

    def R(a):
        return sp.Matrix([[sp.cos(a), -sp.sin(a), 0], [sp.sin(a), sp.cos(a), 0], [0, 0, 1]])
    Tbar = sum((R(a) * Tb * R(a).T for a in ths), sp.zeros(3, 3)) / N
    zr = sum(sp.cos(2 * a) for a in ths) / N
    zi = sum(sp.sin(2 * a) for a in ths) / N
    lin = sp.diag(-sp.Rational(1, 3), -sp.Rational(1, 3), sp.Rational(2, 3)) + lam * sp.Matrix(
        [[zr, zi, 0], [zi, -zr, 0], [0, 0, 0]])
    return all(sp.simplify(sp.expand_trig(e)) == 0 for e in (Tbar - lin))


# ============================================================================ the rigid-body integrator
def hat(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])


def integrate_body(Ib, w0, R0=None, T_end=None, nsamp=301, rtol=1e-12, periods=3):
    """torque-free rigid body: Rdot = R hat(w), Euler's equations for the body rates (DOP853)"""
    Ib = np.asarray(Ib, float)
    w0 = np.asarray(w0, float)
    R0 = np.eye(3) if R0 is None else np.asarray(R0, float)
    if T_end is None:
        Om = np.linalg.norm(Ib * w0) / Ib[2]
        T_end = periods * 2 * math.pi / Om

    def rhs(_, y):
        R = y[:9].reshape(3, 3)
        w = y[9:]
        dw = np.array([(Ib[1] - Ib[2]) * w[1] * w[2] / Ib[0], (Ib[2] - Ib[0]) * w[2] * w[0] / Ib[1],
                       (Ib[0] - Ib[1]) * w[0] * w[1] / Ib[2]])
        return np.r_[(R @ hat(w)).ravel(), dw]

    ts = np.linspace(0.0, T_end, nsamp)
    sol = solve_ivp(rhs, (0.0, T_end), np.r_[R0.ravel(), w0], method="DOP853", rtol=rtol,
                    atol=rtol * 1e-2 * max(1.0, float(np.max(np.abs(w0)))), t_eval=ts)
    if not sol.success:
        raise CodeFault(f"integrate_body: {sol.message}")
    return ts, sol.y[:9].T.reshape(-1, 3, 3), sol.y[9:].T


def rigid_turn_dev(Ib, w0, lam, periods=3, nsamp=301, rtol=1e-12):
    """C-19: T(t) against the rigid turn about the conserved L at |L| / I_c; drifts of L and E"""
    Ib = np.asarray(Ib, float)
    ts, Rs, ws = integrate_body(Ib, w0, periods=periods, nsamp=nsamp, rtol=rtol)
    Tb = body_tensor(lam)
    L0 = Ib * np.asarray(w0, float)
    E0 = 0.5 * float(np.sum(Ib * np.asarray(w0) ** 2))
    Lh = L0 / np.linalg.norm(L0)
    dev = dL = dE = 0.0
    for k, t in enumerate(ts):
        T = Rs[k] @ Tb @ Rs[k].T
        Rg = ORB.rot(Lh, np.linalg.norm(L0) / Ib[2] * t)
        dev = max(dev, float(np.max(np.abs(T - Rg @ Tb @ Rg.T))))
        dL = max(dL, float(np.max(np.abs(Rs[k] @ (Ib * ws[k]) - L0)) / np.linalg.norm(L0)))
        dE = max(dE, abs(0.5 * float(np.sum(Ib * ws[k] ** 2)) - E0) / E0)
    return dict(turn_dev=dev, L_drift=dL, E_drift=dE)


# ============================================================================ the steps
FACTS_10 = CLS.FACTS_10


def _rz_np(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _rz_sym(a):
    return sp.Matrix([[sp.cos(a), -sp.sin(a), 0], [sp.sin(a), sp.cos(a), 0], [0, 0, 1]])


def steps_Ra():
    def one_sym():
        w = sp.Matrix(sp.symbols("w1:4", real=True))
        I = sp.symbols("I1:4", positive=True)
        L = sp.Matrix([I[i] * w[i] for i in range(3)])
        E = sum(I[i] * w[i] ** 2 for i in range(3)) / 2
        Imax = I[2]  # the identity holds for any I3; the bound reads it with I3 the largest
        return E - L.dot(L) / (2 * Imax), sum(L[i] ** 2 * (Imax - I[i]) / (2 * I[i] * Imax) for i in range(3))

    def one_num(rng):
        w = rng.normal(size=3)
        I = np.sort(np.abs(rng.normal(size=3)) + 0.1)
        L = I * w
        E = 0.5 * np.sum(I * w * w)
        return E - L @ L / (2 * I[2]), np.sum(L * L * (I[2] - I) / (2 * I * I[2])), E

    def proj_sym():
        L = sp.Matrix(sp.symbols("L1:4", real=True))
        e = sp.Matrix(sp.symbols("e1:4", real=True))
        return L.dot(L) * e.dot(e) - L.dot(e) ** 2, L.cross(e).dot(L.cross(e))

    def proj_num(rng):
        L, e = rng.normal(size=3), rng.normal(size=3)
        return (L @ L) * (e @ e) - (L @ e) ** 2, np.cross(L, e) @ np.cross(L, e), (L @ L) * (e @ e)

    def sum_sym(N):
        def f():
            xs = sp.symbols(f"x1:{N + 1}", real=True)
            return N * sum(x**2 for x in xs) - sum(xs) ** 2, sum((xs[i] - xs[j]) ** 2 for i in range(N) for j in range(i + 1, N))
        return f

    def sum_num(N):
        def f(rng):
            x = rng.normal(size=N)
            return N * np.sum(x * x) - np.sum(x) ** 2, sum(np.sum((x[i] - x[i + 1:]) ** 2) for i in range(N)), N * np.sum(x * x)
        return f

    def lagrange_fact(rng, alter):
        worst = 0.0
        for _ in range(2000):
            n = int(rng.integers(1, 60))
            x = rng.normal(size=n)
            lhs = n * np.sum(x * x) - np.sum(x) ** 2
            rhs = sum(np.sum((x[i] - x[i + 1:]) ** 2) for i in range(n)) + (1.0 if alter else 0.0)
            worst = max(worst, abs(lhs - rhs) / max(n * np.sum(x * x), 1e-300))
        return worst <= 1e-10, worst

    def euler_sym():
        W = sp.symbols("W", real=True)
        Ia, Ib_, Ic = sp.symbols("I_a I_b I_c", positive=True)
        wa, wb, wc = 0, 0, W
        rhs_e = sp.Matrix([(Ib_ - Ic) * wb * wc / Ia, (Ic - Ia) * wc * wa / Ib_, (Ia - Ib_) * wa * wb / Ic])
        return rhs_e, sp.zeros(3, 1)

    def euler_num(rng):
        W = rng.normal()
        I = np.abs(rng.normal(size=3)) + 0.1
        w = np.array([0.0, 0.0, W])
        dw = np.array([(I[1] - I[2]) * w[1] * w[2] / I[0], (I[2] - I[0]) * w[2] * w[0] / I[1],
                       (I[0] - I[1]) * w[0] * w[1] / I[2]])
        return dw, np.zeros(3), max(W * W * I.max() / I.min(), 1e-300)

    def two_sym():
        phi = sp.symbols("phi", real=True)
        z = sp.expand_complex((1 + sp.exp(2 * sp.I * phi)) / 2)
        return sp.re(z) ** 2 + sp.im(z) ** 2, sp.cos(phi) ** 2

    def two_num(rng):
        phi = rng.uniform(0, math.pi)
        return abs(np.mean(np.exp(2j * np.array([0.0, phi])))) ** 2, math.cos(phi) ** 2, 1.0

    def f9_sym():
        lam, th = sp.symbols("lambda theta", real=True)
        Tb = sp.diag(lam - sp.Rational(1, 3), -lam - sp.Rational(1, 3), sp.Rational(2, 3))
        R = _rz_sym(th)
        claimed = sp.diag(-sp.Rational(1, 3), -sp.Rational(1, 3), sp.Rational(2, 3)) + lam * sp.Matrix(
            [[sp.cos(2 * th), sp.sin(2 * th), 0], [sp.sin(2 * th), -sp.cos(2 * th), 0], [0, 0, 0]])
        return R * Tb * R.T, claimed

    def f9_num(rng):
        lam, th = rng.uniform(0.01, 0.33), rng.uniform(0, 2 * math.pi)
        Tb = np.diag([lam - 1 / 3, -lam - 1 / 3, 2 / 3])
        R = _rz_np(th)
        c, s = math.cos(2 * th), math.sin(2 * th)
        claimed = np.diag([-1 / 3, -1 / 3, 2 / 3]) + lam * np.array([[c, s, 0], [s, -c, 0], [0, 0, 0.0]])
        return R @ Tb @ R.T, claimed, 1.0

    def axis_sym(ax):
        def f():
            lam, th = sp.symbols("lambda theta", real=True)
            d = {"a": (-lam - sp.Rational(1, 3), sp.Rational(2, 3)), "b": (lam - sp.Rational(1, 3), sp.Rational(2, 3))}[ax]
            pred = 1 + lam if ax == "a" else 1 - lam
            Rr = sp.Matrix([[sp.cos(th), -sp.sin(th)], [sp.sin(th), sp.cos(th)]])
            B = Rr * sp.diag(*d) * Rr.T
            return (B[0, 0] - B[1, 1]) ** 2 + 4 * B[0, 1] ** 2, pred**2
        return f

    def axis_num(ax):
        def f(rng):
            lam, th = rng.uniform(0.01, 0.33), rng.uniform(0, 2 * math.pi)
            # the entity's tensor with its axis `ax` along e_L (z), turned about z; the in-plane eigenvalue gap
            perm = {"a": [1, 2, 0], "b": [0, 2, 1]}[ax]
            diag = np.array([lam - 1 / 3, -lam - 1 / 3, 2 / 3])[perm]
            T = _rz_np(th) @ np.diag(diag) @ _rz_np(th).T
            ev = np.linalg.eigvalsh(T[:2, :2])
            pred = 1 + lam if ax == "a" else 1 - lam
            return (ev[1] - ev[0]) ** 2, pred**2, 1.0
        return f

    steps = [dict(name="(Ra) one entity: E - |L|^2 / 2 I_max = sum L_i^2 (I_max - I_i) / 2 I_i I_max, with L = I w",
                  kind="identity", sym=one_sym, num=one_num),
             dict(name="(Ra) the projection: |L|^2 |e|^2 - (L . e)^2 = |L x e|^2", kind="identity", sym=proj_sym,
                  num=proj_num)]
    for N in range(2, 7):
        steps.append(dict(name=f"(Ra) the sum: N sum x^2 - (sum x)^2 = sum_(i<j) (x_i - x_j)^2 at N = {N}",
                          kind="identity", sym=sum_sym(N), num=sum_num(N)))
    steps += [dict(name="(Ra) the sum, any N: Lagrange's identity", kind="fact", fact=FACTS_10[3], num=lagrange_fact),
              dict(name="(Ra) the bound on the class: <E> >= <(L . e)^2> / 2 I_max >= J_par^2 / 2 I_max", kind="link",
                   rests_on=["(Ra) one entity: E - |L|^2 / 2 I_max = sum L_i^2 (I_max - I_i) / 2 I_i I_max, with L = I w",
                             "(Ra) the projection: |L|^2 |e|^2 - (L . e)^2 = |L x e|^2",
                             "(Ra) the sum, any N: Lagrange's identity"],
                   numerical_side="C-20's single states and ensembles (in Part R)"),
              dict(name="(Ra) a turn about a principal axis is steady: Euler's equations vanish at w = (0, 0, W)",
                   kind="identity", sym=euler_sym, num=euler_num),
              dict(name="(Ra) two entities at angles differing by phi: |z|^2 = cos^2 phi", kind="identity",
                   sym=two_sym, num=two_num),
              dict(name="(Ra) (F9) per entity: R(theta) T_b R(theta)^T = diag(-1/3, -1/3, 2/3) + lam [[cos 2t, sin 2t, 0], "
                        "[sin 2t, -cos 2t, 0], 0]", kind="identity", sym=f9_sym, num=f9_num),
              dict(name="(Ra) R-free with axis a along e_L: the squared in-plane gap of one entity is (1 + lam)^2",
                   kind="identity", sym=axis_sym("a"), num=axis_num("a")),
              dict(name="(Ra) R-free with axis b along e_L: the squared in-plane gap of one entity is (1 - lam)^2",
                   kind="identity", sym=axis_sym("b"), num=axis_num("b"))]
    return steps


def steps_Rb():
    def I_sym():
        lam, zr, zi = sp.symbols("lambda z_r z_i", real=True)
        T = sp.diag(-sp.Rational(1, 3), -sp.Rational(1, 3), sp.Rational(2, 3)) + lam * sp.Matrix(
            [[zr, zi, 0], [zi, -zr, 0], [0, 0, 0]])
        G = sp.Matrix([[0, -1, 0], [1, 0, 0], [0, 0, 0]])
        C = G * T - T * G
        return sp.Rational(1, 2) * (C * C).trace(), 4 * lam**2 * (zr**2 + zi**2)

    def I_num(rng):
        lam, zr, zi = rng.uniform(0.01, 0.33), rng.uniform(-1, 1), rng.uniform(-1, 1)
        T = np.diag([-1 / 3, -1 / 3, 2 / 3]) + lam * np.array([[zr, zi, 0], [zi, -zr, 0], [0, 0, 0.0]])
        G = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 0.0]])
        C = G @ T - T @ G
        return 0.5 * np.trace(C @ C), 4 * lam * lam * (zr * zr + zi * zi), lam * lam

    def J_sym():
        W, t = sp.symbols("Omega theta", real=True)
        I = sp.symbols("I_a I_b I_c", positive=True)
        return (_rz_sym(t) * sp.diag(*I) * sp.Matrix([0, 0, W]))[2], I[2] * W

    def J_num(rng):
        W, t = rng.normal(), rng.uniform(0, 2 * math.pi)
        I = np.abs(rng.normal(size=3)) + 0.1
        return (_rz_np(t) @ np.diag(I) @ np.array([0, 0, W]))[2], I[2] * W, abs(I[2] * W)

    def Jkin_sym():
        lam, zr, zi, W, t = sp.symbols("lambda z_r z_i Omega t", real=True)
        T = sp.diag(-sp.Rational(1, 3), -sp.Rational(1, 3), sp.Rational(2, 3)) + lam * sp.Matrix(
            [[zr, zi, 0], [zi, -zr, 0], [0, 0, 0]])
        Tt = _rz_sym(W * t) * T * _rz_sym(W * t).T
        kin = sp.Rational(1, 2) * (Tt.diff(t) ** 2).trace()
        return sp.diff(kin, W).subs(t, 0), 8 * lam**2 * (zr**2 + zi**2) * W

    def Jkin_num(rng):
        lam, zr, zi, W = rng.uniform(0.01, 0.33), rng.uniform(-1, 1), rng.uniform(-1, 1), rng.normal()
        T = np.diag([-1 / 3, -1 / 3, 2 / 3]) + lam * np.array([[zr, zi, 0], [zi, -zr, 0], [0, 0, 0.0]])

        G = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 0.0]])  # d/dt R_z(W t) = W G R_z(W t)

        def kin(Om):
            Td = Om * (G @ T - T @ G)
            return 0.5 * np.trace(Td @ Td)
        dW = 1e-3 * max(abs(W), 1.0)
        return (kin(W + dW) - kin(W - dW)) / (2 * dW), 8 * lam * lam * (zr * zr + zi * zi) * W, \
            8 * lam * lam * max(abs(W), 1e-3)

    return [dict(name="(Rb) I(T_bar) = (1/2) tr([G, T_bar]^2) = 4 lam^2 |z|^2 on (F9)", kind="identity", sym=I_sym,
                 num=I_num),
            dict(name="(Rb) R-pin least set, per entity: (R_k I w_k) . e_L = I_c W at the rate W, any phase",
                 kind="identity", sym=J_sym, num=J_num, scope="general symbols, one entity"),
            dict(name="(Rb) R-pin least set: J_par = <I_c W> = I_c W (the mean of equal terms)", kind="link",
                 rests_on=["(Rb) R-pin least set, per entity: (R_k I w_k) . e_L = I_c W at the rate W, any phase"],
                 numerical_side="the met R-pin starts' charge against the inertia times each rate (Part R)"),
            dict(name="(Rb) J_kin = d/dW (1/2) tr(Tdot_bar^2) = 8 lam^2 |z|^2 W for T_bar turning at W", kind="identity",
                 sym=Jkin_sym, num=Jkin_num)]


def rc_measure(Ib, w0, T_end=1.0):
    """one entity integrated free of torque (C-19's integrator) from body rates w0: its rate about e_L measured from
    the integrated orientation (the plan's section 15, Amendment 2: orientations sampled closely enough that
    consecutive ones differ by less than a quarter turn, |w| <= |L| / I_min giving at most an eighth of a turn per
    step, the angle accumulated over the samples), and its charge over I_c, (R I w) . e_L / I_c"""
    Ib = np.asarray(Ib, float)
    w0 = np.asarray(w0, float)
    w_bound = float(np.linalg.norm(Ib * w0)) / float(Ib.min())
    nsamp = max(3, int(math.ceil(T_end * w_bound / (math.pi / 4))) + 2)
    ts, Rs, ws = integrate_body(Ib, w0, T_end=T_end, nsamp=nsamp, rtol=1e-12)
    ang = 0.0
    for k in range(1, len(ts)):
        d = math.atan2(Rs[k][1, 0], Rs[k][0, 0]) - math.atan2(Rs[k - 1][1, 0], Rs[k - 1][0, 0])
        ang += (d + math.pi) % (2 * math.pi) - math.pi
    return ang / (ts[-1] - ts[0]), float((Rs[-1] @ (Ib * ws[-1])) @ EL) / Ib[2]


def steps_Rc():
    def rate_sym():
        J, Ic, W = sp.symbols("J I_c Omega", positive=True)
        sol = sp.solve(sp.Eq(J, Ic * W), W)[0]
        le = ORB.leading_exponent(sol, J)
        return sp.Matrix([sol * Ic / J, le["power"]]), sp.Matrix([1, 1])

    def rate_num(rng):
        """from the definitions: least-energy entities (body rates W e_c), integrated; the measured rate against the
        charge over I_c, and the slope of ln(rate) against ln(charge) over a decade of W"""
        Ib = np.sort(np.abs(rng.normal(size=3)) + 0.2)
        W0 = abs(rng.normal()) + 0.1
        pts = [rc_measure(Ib, (0.0, 0.0, W0 * f)) for f in (1.0, 10 ** 0.5, 10.0)]
        rates, JI = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
        slope = np.polyfit(np.log(JI * Ib[2]), np.log(rates), 1)[0]
        return np.array([rates[0] / JI[0], slope]), np.array([1.0, 1.0]), 1.0

    return [dict(name=("(Rc) the rate on the least set: J = I_c W gives W = J / I_c, leading exponent 1 in J (the "
                       "rate of integrated least-energy entities measured from their orientation)"),
                 kind="identity", sym=rate_sym, num=rate_num, n=20,
                 scope="general symbols (sympy); numerically on integrated least-energy entities")]


# ============================================================================ the sampler (C-20)
def haar_rotations(rng, n):
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1)[:, None]
    return Rotation.from_quat(q).as_matrix()


def energy_charge(Rs, Lb, Ib, e=EL):
    """the energy and the charge of rigid entities from their orientations R_k and body angular momenta Lb_k:
    E_k = sum_i Lb_ki^2 / 2 I_i, L_k = R_k Lb_k, J_k = L_k . e (the one function of the searches and of the
    equality states)"""
    Ib = np.asarray(Ib, float)
    Lb = np.atleast_2d(np.asarray(Lb, float))
    E = 0.5 * np.sum(Lb**2 / Ib, 1)
    L = np.einsum("nij,nj->ni", np.asarray(Rs, float).reshape(-1, 3, 3), Lb)
    return E, L @ np.asarray(e, float)


def single_state_bound(rng, n, Ib, e=EL, use="max"):
    """per entity E / ((L . e)^2 / 2 I_x) on n random states (Haar orientation, L standard normal); I_x the largest
    moment (use='min': the failing input of C-20, the smallest); the worst state kept"""
    Ib = np.asarray(Ib, float)
    Rs = haar_rotations(rng, n)
    L = rng.normal(size=(n, 3))
    Lb = np.einsum("nji,nj->ni", Rs, L)  # R^T L
    E, J = energy_charge(Rs, Lb, Ib, e)
    Ix = Ib.max() if use == "max" else Ib.min()
    ratio = E / (J * J / (2 * Ix))
    k = int(np.argmin(ratio))
    return dict(min_ratio=float(ratio[k]), worst=dict(R=Rs[k].tolist(), Lb=Lb[k].tolist()))


def search_free(rng, n_ens, n_max, Ib, e=EL):
    """random R-free ensembles: the largest ratio of J_par^2 / 2 I_max to the energy per entity; the worst kept"""
    Ib = np.asarray(Ib, float)
    worst, case = 0.0, None
    n_ent = 0
    for _ in range(n_ens):
        N = int(rng.integers(1, n_max + 1))
        n_ent += N
        Rs = haar_rotations(rng, N)
        L = rng.normal(size=(N, 3))
        Lb = np.einsum("nji,nj->ni", Rs, L)
        E, Jk = energy_charge(Rs, Lb, Ib, e)
        r = float(np.mean(Jk) ** 2 / (2 * Ib.max()) / np.mean(E))
        if r > worst:
            worst, case = r, dict(R=Rs.tolist(), Lb=Lb.tolist())
    return dict(max_ratio=worst, n_entities=n_ent, worst=case)


def search_pin(rng, n_ens, n_max, Ib, e=EL):
    """random R-pin ensembles (long axes along e_L, phases uniform, angular momenta about e_L standard normal)"""
    Ib = np.asarray(Ib, float)
    worst, case = 0.0, None
    for _ in range(n_ens):
        N = int(rng.integers(1, n_max + 1))
        th = rng.uniform(0, 2 * math.pi, N)
        Rs = np.array([Rz(t) for t in th])
        Lb = np.zeros((N, 3))
        Lb[:, 2] = rng.normal(size=N)
        E, Jk = energy_charge(Rs, Lb, Ib, e)
        r = float(np.mean(Jk) ** 2 / (2 * Ib[2]) / np.mean(E))
        if r > worst:
            worst, case = r, dict(R=Rs.tolist(), Lb=Lb.tolist())
    return dict(max_ratio=worst, worst=case)


AXIS_TO_Z = {0: np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float).T,
             1: np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float).T, 2: np.eye(3)}  # body axis k onto e_L


def equality_states(rng, n, Ib, lam, J=1.0, axis=None):
    """the states the proof names, built from their definition: each entity's body axis k of largest moment (or k =
    axis) turned onto e_L, then turned about e_L by a phase uniform on [0, 2 pi), its body rates W e_k with
    W = J / I_k; the energy and the charge from energy_charge; the ratio of J_par^2 / 2 I_max to <E> (1 on these
    states), the same with I_min (the failing input), the rates about e_L"""
    Ib = np.asarray(Ib, float)
    k = int(np.argmax(Ib)) if axis is None else axis
    Om = J / Ib[k]
    th = rng.uniform(0, 2 * math.pi, n)
    c, s = np.cos(th), np.sin(th)
    Rzs = np.zeros((n, 3, 3))
    Rzs[:, 0, 0], Rzs[:, 0, 1], Rzs[:, 1, 0], Rzs[:, 1, 1], Rzs[:, 2, 2] = c, -s, s, c, 1.0
    Rs = Rzs @ AXIS_TO_Z[k]
    wb = np.zeros((n, 3))
    wb[:, k] = Om
    Lb = Ib * wb
    E, Jk = energy_charge(Rs, Lb, Ib)
    rates = np.einsum("nij,nj->ni", Rs, wb) @ EL
    Jp = float(np.mean(Jk))
    Ix = Ib.max() if axis is None else Ib[k]
    ratio = Jp * Jp / (2 * Ix) / float(np.mean(E))
    ratio_min = Jp * Jp / (2 * Ib.min()) / float(np.mean(E))
    dev_c = np.abs(Jk / (Ib[k] * rates) - 1)
    dev_r = np.abs(rates / (Jp / Ib[k]) - 1)
    ic, ir = int(np.argmax(dev_c)), int(np.argmax(dev_r))
    return dict(ratio=ratio, ratio_with_I_min=ratio_min, J_sampled=Jp, ct=float(abs(np.mean(np.exp(2j * th)))),
                charge_vs_inertia_rate=float(dev_c[ic]), rate_vs_stated=float(dev_r[ir]), axis=k, Om=Om,
                worst_theta_charge=float(th[ic]), worst_theta_rate=float(th[ir]))


def recheck_equality_50(e, Ib, J=1.0, rel=1e-30):
    """a flag on a sampled state the proof names, at 50 digits: the flagged entity rebuilt (its phase, the axis of
    largest moment turned onto e_L, the body rates W e_k with W = J / I_k), its charge against the inertia times its
    rate about e_L ((Rb)), and its rate against J / I_k ((Rc)); every entity of the set has the charge I_k W, so the
    set's J_par is I_k W"""
    with mp.workdps(50):
        k = e["axis"]
        Ibm = [mp.mpf(float(v)) for v in Ib]
        Om = mp.mpf(J) / Ibm[k]
        A = mp.matrix(AXIS_TO_Z[k].tolist())
        out = {}
        for tag, th in (("charge", e["worst_theta_charge"]), ("rate", e["worst_theta_rate"])):
            t = mp.mpf(th)
            R = mp.matrix([[mp.cos(t), -mp.sin(t), 0], [mp.sin(t), mp.cos(t), 0], [0, 0, 1]]) * A
            wb = mp.matrix([Om if i == k else 0 for i in range(3)])
            Lb = mp.matrix([Ibm[i] * wb[i] for i in range(3)])
            Jk = (R * Lb)[2]
            rate = (R * wb)[2]
            out[tag] = dict(charge_dev=abs(Jk / (Ibm[k] * rate) - 1), rate_dev=abs(rate / (Jk / Ibm[k]) - 1))
        rb = bool(out["charge"]["charge_dev"] > rel)
        rc = bool(out["rate"]["rate_dev"] > rel)
        return dict(confirmed=bool(rb or rc), violates=dict(Ra=False, Rb=rb, Rc=rc),
                    refuted_step={k_: R_STEP_REFUTED[k_] for k_, f_ in (("Rb", rb), ("Rc", rc)) if f_},
                    charge_dev=mp.nstr(out["charge"]["charge_dev"], 10), rate_dev=mp.nstr(out["rate"]["rate_dev"], 10))


def recheck_search_50(case, Ib, I_least, kind, e=EL):
    """a worst case of C-20's searches at 50 digits: each orientation made exactly orthonormal (Gram-Schmidt at 50
    digits), the energy and the charge from the body angular momenta; violated when the bound J_par^2 / 2 I_least
    exceeds the energy per entity"""
    with mp.workdps(50):
        Rs = case["R"]
        Lbs = case["Lb"]
        if kind == "single":
            Rs, Lbs = [Rs], [Lbs]
        Ib_ = [mp.mpf(float(v)) for v in Ib]
        E, J = mp.mpf(0), mp.mpf(0)
        for R, Lb in zip(Rs, Lbs):
            c = [[mp.mpf(float(R[i][j])) for i in range(3)] for j in range(3)]  # the columns
            q = []
            for v in c:
                for u in q:
                    d = sum(a * b for a, b in zip(v, u))
                    v = [a - d * b for a, b in zip(v, u)]
                nv = mp.sqrt(sum(a * a for a in v))
                q.append([a / nv for a in v])
            Lbm = [mp.mpf(float(v)) for v in Lb]
            E += sum(Lbm[i] ** 2 / (2 * Ib_[i]) for i in range(3))
            em = [mp.mpf(float(v)) for v in e]
            J += sum(sum(q[j][i] * em[i] for i in range(3)) * Lbm[j] for j in range(3))
        n = len(Lbs)
        E, J = E / n, J / n
        bound = J * J / (2 * mp.mpf(float(I_least)))
        viol = bool(bound - E > mp.mpf(10) ** -30 * E)
        return dict(kind=kind, E=mp.nstr(E, 30), bound=mp.nstr(bound, 30), confirmed=viol,
                    violates=dict(Ra=viol, Rb=False, Rc=False),
                    refuted_step={"Ra": R_STEP_REFUTED["Ra"]} if viol else {})


R_STEP_REFUTED = dict(
    Ra="(Ra): <E> >= J_par^2 / 2 I (the entity's bound and Lagrange's identity), attained at one rate with the split "
       "in the interval of its variant",
    Rb="(Rb): J_par = I W on the least-energy set (and J_kin = 8 lam^2 c_theta^2 W)",
    Rc="(Rc): the rate J / I on the least-energy set")


# ============================================================================ the instrument on the class and its toys
class PinProblem:
    """R-pin: variables (theta_k, u_k). The class: the rates w_k = J u_k, the energy <(1/2) I_c w^2> (weights:
    per-entity inertias, the toy of C-22), the charge <I_c w> = J read in logarithms, the minimizer reads <E> / J^2
    with analytic gradients. A toy (C-21): its energy and charge functions of (theta, w) passed in, the phases
    theta = base + scale x, the rates w = rate_scale u, the minimizer reads <E> / J with SLSQP's own gradients"""

    def __init__(self, N, Ic, J, weights=None, toy=None):
        self.N, self.J, self.toy = N, J, toy
        if toy is None:
            self.I = np.full(N, float(Ic)) if weights is None else np.asarray(weights, float)

    def phases(self, x):
        x = np.asarray(x[:self.N], float)
        return x if self.toy is None else self.toy["base"] + self.toy["phase_scale"] * x

    def rates(self, x):
        u = np.asarray(x[self.N:], float)
        return (self.J if self.toy is None else self.toy["rate_scale"]) * u

    def energy(self, x):
        if self.toy is not None:
            return float(self.toy["energy"](self.phases(x), self.rates(x)))
        w = self.rates(x)
        return float(np.mean(0.5 * self.I * w * w))

    def obj(self, x):
        if self.toy is not None:
            return self.energy(x) / self.J
        u = np.asarray(x[self.N:], float)
        return float(np.mean(0.5 * self.I * u * u))

    def charge(self, x):
        if self.toy is not None:
            return float(self.toy["charge"](self.phases(x), self.rates(x)))
        return float(np.mean(self.I * self.rates(x)))

    @property
    def obj_jac(self):
        if self.toy is not None:
            return None

        def g_(x):
            g = np.zeros_like(np.asarray(x, float))
            g[self.N:] = self.I * np.asarray(x[self.N:], float) / self.N
            return g
        return g_

    def cons(self):
        f = lambda x: np.array([math.log(max(self.charge(x), 1e-300) / self.J)])  # noqa: E731
        if self.toy is not None:
            return [dict(type="eq", fun=f)]

        def jac(x):
            g = np.zeros((1, len(x)))
            g[0, self.N:] = self.J * self.I / self.N / max(self.charge(x), 1e-300)
            return g
        return [dict(type="eq", fun=f, jac=jac)]

    def residual(self, x):
        return abs(self.charge(x) / self.J - 1.0)


def rotvec_to_R(v):
    return Rotation.from_rotvec(v).as_matrix()


class FreeProblem:
    """R-free: variables (rotation vectors r_k, body rates w_k = J u_k), 48 for N = 8; energy <(1/2) w^T I w>, the
    charge <(R I w) . e_L> = J read in logarithms (weights: per-entity scale factors of the inertia, the toy of C-22);
    the minimizer reads <E> / J^2"""

    def __init__(self, N, Ib, J, weights=None):
        self.N, self.J = N, J
        self.Ib = np.asarray(Ib, float)
        self.s = np.ones(N) if weights is None else np.asarray(weights, float)

    def unpack(self, x):
        """rotation vectors and the body rates (w = J u)"""
        return x[:3 * self.N].reshape(self.N, 3), self.J * x[3 * self.N:].reshape(self.N, 3)

    def energy(self, x):
        r, w = self.unpack(x)
        return float(np.mean(0.5 * self.s * np.sum(self.Ib * w * w, 1)))

    def obj(self, x):
        u = x[3 * self.N:].reshape(self.N, 3)
        return float(np.mean(0.5 * self.s * np.sum(self.Ib * u * u, 1)))

    def charge(self, x):
        r, w = self.unpack(x)
        Rs = Rotation.from_rotvec(r).as_matrix()
        L = np.einsum("nij,nj->ni", Rs, self.s[:, None] * self.Ib * w)
        return float(np.mean(L @ EL))

    def obj_jac(self, x):
        g = np.zeros_like(np.asarray(x, float))
        u = np.asarray(x[3 * self.N:], float).reshape(self.N, 3)
        g[3 * self.N:] = (self.s[:, None] * self.Ib * u / self.N).ravel()
        return g

    def cons(self):
        def jac(x):
            x = np.asarray(x, float)
            c = max(self.charge(x), 1e-300)
            g = np.zeros((1, len(x)))
            r, w = self.unpack(x)
            Rs = Rotation.from_rotvec(r).as_matrix()
            # the rates: analytic; the rotation vectors: central differences
            g[0, 3 * self.N:] = (self.J * np.einsum("nij,i->nj", Rs, EL) * self.s[:, None] * self.Ib / self.N).ravel()
            for i in range(3 * self.N):
                h = 1e-7 * max(1.0, abs(x[i]))
                xp, xm = x.copy(), x.copy()
                xp[i] += h
                xm[i] -= h
                g[0, i] = (self.charge(xp) - self.charge(xm)) / (2 * h)
            return g / c
        return [dict(type="eq", fun=lambda x: np.array([math.log(max(self.charge(x), 1e-300) / self.J)]), jac=jac)]

    def residual(self, x):
        return abs(self.charge(x) / self.J - 1.0)


def run_starts(prob, starts, maxiter=3000):
    """SLSQP (ftol 1e-15) on the problem's objective and its constraint in logarithms; the class's problems give
    analytic gradients (central differences in the rotation vectors of R-free), the toys use SLSQP's own"""
    out = []
    for x0 in starts:
        res = minimize(prob.obj, x0, jac=prob.obj_jac, method="SLSQP", constraints=prob.cons(),
                       options=dict(ftol=1e-15, maxiter=maxiter))
        out.append(dict(x=res.x, E=prob.energy(res.x), residual=prob.residual(res.x), nit=int(res.nit)))
    return out


def pin_starts(rng, N, n, w_lo=0.2, w_hi=3.0):
    """the class's starts on R-pin: phases uniform on [0, pi), never scaled; rates uniform on [w_lo, w_hi] in units
    of the charge (w = J u)"""
    return [np.r_[rng.uniform(0, math.pi, N), rng.uniform(w_lo, w_hi, N)] for _ in range(n)]


def free_starts(rng, N, n, Ib):
    """R-free starts: orientations from the Haar measure (as rotation vectors), body rates standard normal in units of
    the charge, the sign of all rates flipped where the start's charge is negative (a symmetry of the energy)"""
    out = []
    for _ in range(n):
        Rs = haar_rotations(rng, N)
        r = Rotation.from_matrix(Rs).as_rotvec()
        w = rng.normal(size=(N, 3))
        J = np.mean(np.einsum("nij,nj->ni", Rs, np.asarray(Ib) * w) @ EL)
        if J < 0:
            w = -w
        out.append(np.r_[r.ravel(), w.ravel()])
    return out


# ============================================================================ the reader of a set (C-23)
def rates_within_bar(rates, rate_least, eta, bar=None):
    """the rates of a met start against the proof's rate: within 10 sqrt(2 max(eta, 1e-16)) relative (C-23), or
    within `bar` where one is given"""
    lim = 10 * math.sqrt(2 * max(eta, 1e-16)) if bar is None else bar
    return bool(np.max(np.abs(np.asarray(rates, float) / rate_least - 1)) <= lim)


def interval_of(variant_axis, lam):
    return {2: (0.0, 2 * lam), 0: (0.0, 1 + lam), 1: (0.0, 1 - lam)}[variant_axis]


def axis_along(R, e=EL):
    """the body axis of R closest to e (0 = a, 1 = b, 2 = c) and its alignment |R^T e|_k"""
    v = np.abs(R.T @ e)
    k = int(np.argmax(v))
    return k, float(v[k])


def read_met_start(prob, r, lam, I_least, kind, eta_bar=1e-12, res_bar=1e-12, widen=1e-12, n_times=64, Ib=None):
    """one start of the class: its excess against the least energy at ITS OWN charge, J_x^2 / 2 I; met when the
    residual and the excess are within their bars; its split of T_bar(0) about e_L, the interval of its variant (by
    the axis it puts along e_L), its rates against J_x / I, and for R-pin its charge against the inertia times each
    rate and I(T_bar) against 4 lam^2 c_theta^2. A candidate (the excess below -eta_bar, or a met start outside its
    interval, its rates beyond their bar, or (R-pin) its charge or I(T_bar) off) is recomputed at 50 digits
    (recheck_50); not confirmed, it is discarded and counted. A value not finite discards the start."""
    rec = dict(residual=r["residual"], E=r["E"], x=np.asarray(r["x"]).tolist())
    N = prob.N
    try:
        Jx = prob.charge(r["x"])
        E_least = Jx * Jx / (2 * I_least)
        eta = (r["E"] - E_least) / E_least
        rate_least = Jx / I_least
        if kind == "pin":
            th, w = r["x"][:N], prob.rates(r["x"])
            Rs = [Rz(t) for t in th]
            rates = np.asarray(w, float)
            axes = [2] * N
        else:
            rv, wb = prob.unpack(r["x"])
            Rs = [rotvec_to_R(v) for v in rv]
            rates = np.array([float((R @ wbk) @ EL) for R, wbk in zip(Rs, wb)])
            axes = [axis_along(R)[0] for R in Rs]
        T = np.mean([entity_tensor(R, lam) for R in Rs], axis=0)
        s = ORB.splits(T, EL)
        if not all(math.isfinite(float(v)) for v in (Jx, eta, s["Delta"], r["residual"], *rates)):
            raise FloatingPointError
    except (FloatingPointError, ZeroDivisionError, ValueError):
        rec.update(reads="discarded (a value not finite)", met=False, refutation_path=False)
        return ORB.finite_or_none(rec)
    rec.update(J_own=Jx, eta=eta, E_least_own=E_least)
    rec["met"] = bool(r["residual"] <= res_bar and abs(eta) <= eta_bar)
    rec["refutation_path"] = bool(r["residual"] <= res_bar and eta < -eta_bar)
    rec.update(split=s["Delta"], dM=s["dM"], dR=s["dR"], eig_residual=s["eig_residual"], axes=axes,
               rates=rates.tolist())
    ax = axes[0] if len(set(axes)) == 1 else None
    rec["axis"] = ax
    if ax is not None:
        lo, hi = interval_of(ax, lam)
        rec["interval"] = (lo, hi)
        rec["in_interval"] = bool(lo - widen <= s["Delta"] <= hi + widen)
    else:
        rec["interval"], rec["in_interval"] = None, False
    lim = 10 * math.sqrt(2 * max(eta, 1e-16))
    rec["rate_bar"] = lim
    rec["rate_rel_dev"] = float(np.max(np.abs(rates / rate_least - 1)))
    rec["rates_ok"] = rates_within_bar(rates, rate_least, eta)
    if kind == "pin":
        rec["charge_vs_inertia_rate"] = float(np.max(np.abs(Jx / (I_least * rates) - 1)))
        z = np.mean(np.exp(2j * np.asarray(th, float)))
        rec["c_theta"] = float(abs(z))
        rec["I_T_vs_4lam2ct2"] = abs(I_of(T) - 4 * lam * lam * abs(z) ** 2) / max(4 * lam * lam, 1e-300)
        rec["J_kin_over_J_par"] = 2 * I_of(T) * rate_least / Jx
        rb_off = rec["charge_vs_inertia_rate"] > lim or rec["I_T_vs_4lam2ct2"] > 1e-9
    else:
        rb_off = False
    if kind == "pin":
        dev = pinned_turning_dev(th, w, lam, rate_least, n_times)
    else:
        dev = free_turning_dev(Rs, wb, Ib, prob.s, lam, rate_least, n_times)
    rec["turning_dev"] = dev
    rec["period_average_uniaxial_dev"] = period_average_split(T, rate_least, n_times)
    rec["reads"] = "met" if rec["met"] else ("refutation path" if rec["refutation_path"] else
                                            ("discarded (residual)" if r["residual"] > res_bar else
                                             "not met (discarded, eta above the bar)"))
    candidate = rec["refutation_path"] or (rec["met"] and (not rec["in_interval"] or not rec["rates_ok"] or rb_off))
    if candidate:
        ev = recheck_50(dict(kind=kind, inertia=list(Ib) if Ib is not None else None, I_least=I_least), rec, lam,
                        prob.J)
        rec["check_50"] = ev
        rec["counterexample"] = bool(ev["confirmed"])
        if not ev["confirmed"]:
            rec["reads"] = "discarded (" + rec["reads"] + ", not confirmed at 50 digits)"
            rec["met"] = False
    return rec


def pinned_turning_dev(th, w, lam, Om, n_times=64):
    """T_bar(t) with theta_k + w_k t against R(Om t) T_bar(0) R(Om t)^T over one period of Om"""
    th, w = np.asarray(th, float), np.asarray(w, float)
    T0 = np.mean([entity_tensor(Rz(a), lam) for a in th], axis=0)
    dev = 0.0
    for i in range(n_times):
        t = 2 * math.pi * i / (n_times * Om)
        Tt = np.mean([entity_tensor(Rz(a + b * t), lam) for a, b in zip(th, w)], axis=0)
        R = Rz(Om * t)
        dev = max(dev, float(np.max(np.abs(Tt - R @ T0 @ R.T))))
    return dev


def free_turning_dev(Rs, wb, Ib, scales, lam, Om, n_times=64):
    """R-free: each entity integrated free of torque (C-19's integrator) over one period of Om, T_bar(t) against the
    rigid turn of T_bar(0) about e_L"""
    T_end = 2 * math.pi / Om
    tens = []
    for R0, w0, s in zip(Rs, wb, scales):
        ts, RR, _ = integrate_body(np.asarray(Ib) * s, w0, R0=R0, T_end=T_end, nsamp=n_times + 1)
        tens.append([RR[i] @ body_tensor(lam) @ RR[i].T for i in range(n_times)])
    tens = np.array(tens)
    Tbar = tens.mean(axis=0)
    dev = 0.0
    for i in range(n_times):
        t = T_end * i / n_times
        R = Rz(Om * t)
        dev = max(dev, float(np.max(np.abs(Tbar[i] - R @ Tbar[0] @ R.T))))
    return dev


def period_average_split(T0, Om, n_times=64):
    """the period average of the rigid turn of T0 about e_L: its split about e_L"""
    acc = np.zeros((3, 3))
    for i in range(n_times):
        R = Rz(2 * math.pi * i / n_times)
        acc += R @ T0 @ R.T
    return ORB.splits(acc / n_times, EL)["Delta"]


def set_reader(recs, spread_bar=1e-6):
    """C-23's reader at one charge: the met starts' splits are a sample of a set; 'not fixed by the selection' with
    the interval when they spread by more than spread_bar; never an exponent from a minimizer's output on the class"""
    met = [r for r in recs if r["met"]]
    if not met:
        return dict(reads="no met start", n_met=0)
    sp_ = [r["split"] for r in met]
    lo, hi = min(sp_), max(sp_)
    if hi - lo > spread_bar:
        return dict(reads="not fixed by the selection", interval=(lo, hi), n_met=len(met), exponent=None)
    return dict(reads="one split at this charge", value=float(np.mean(sp_)), n_met=len(met), exponent=None)


def lowest_start_reader(recs):
    """the failing input of C-23: the lowest start's split taken as the split"""
    best = min(recs, key=lambda r: r["E"])
    return best["split"]


# ============================================================================ the toys of C-21 and C-22
def toy_problem(J, toy, rng, P=PLAN_R["c21"]):
    """C-21's toys as PinProblem's (the instrument Part R uses): N pinned entities, the phases scaled by
    sqrt(J) / 2 lam about an evenly spaced base, the rates by a reference rate; toy L, Q, Z of the plan"""
    N, lam, k, I0, kap = P["N"], P["lam"], P["k"], P["I0"], P["kap"]
    wref = {"L": math.sqrt(k / (2 * I0)), "Q": (kap * J) ** (1 / 3), "Z": J / (2 * I0)}[toy]

    def split(th):
        return 2 * lam * abs(np.mean(np.exp(2j * th)))

    def energy(th, w):
        D = split(th)
        if toy == "L":
            return k * D * D / 2 + np.mean(I0 * D * D * w * w)
        if toy == "Q":
            return kap * D**4 + np.mean(I0 * D * D * w * w)
        return k * D * D / 2 + np.mean(I0 * w * w)

    def charge(th, w):
        D = split(th)
        return np.mean(2 * I0 * D * D * w) if toy in ("L", "Q") else np.mean(2 * I0 * w)

    base = math.pi * np.arange(N) / N + rng.uniform(0, math.pi)
    prob = PinProblem(N, None, J, toy=dict(energy=energy, charge=charge, base=base,
                                           phase_scale=math.sqrt(J) / (2 * lam), rate_scale=wref))
    return prob, split


def toy_select(J, toy, rng, P=PLAN_R["c21"]):
    """one charge of C-21: run_starts on the toy's PinProblem from n_starts starts (phases standard normal in the
    scaled variable, rates uniform on [0.2, 3]); a start kept when its residual is at most res_bar; the least kept"""
    prob, split = toy_problem(J, toy, rng, P)
    N = P["N"]
    starts = [np.r_[rng.normal(size=N), rng.uniform(0.2, 3.0, N)] for _ in range(P["n_starts"])]
    runs = run_starts(prob, starts)
    kept = [r for r in runs if r["residual"] <= P["res_bar"]]
    if not kept:
        return None, 0
    b = min(kept, key=lambda r: r["E"])
    th, w = prob.phases(b["x"]), prob.rates(b["x"])
    return (b["E"], split(th), float(np.mean(w)), float(np.std(w) / max(abs(np.mean(w)), 1e-300))), len(kept)


def toy_ladder(toy, P=PLAN_R["c21"]):
    rng = np.random.default_rng(P["seed"])
    rows = [toy_select(J, toy, rng, P) for J in P["Js"]]
    return rows


def weighted_pin(J, N, rng, n_starts, weights):
    prob = PinProblem(N, 1.0, J, weights=weights)
    runs = run_starts(prob, pin_starts(rng, N, n_starts))
    return prob, runs


def weighted_free(J, N, rng, n_starts, base, weights):
    prob = FreeProblem(N, base, J, weights=weights)
    runs = run_starts(prob, free_starts(rng, N, n_starts, base))
    return prob, runs


# ============================================================================ the part
def part_R(P=PLAN_R, log=print, steps=None, lam_value=None):
    """(Ra), (Rb), (Rc) (steps, lam_value and P["weights"]: the selftest only, step lists of its own, a number in
    place of the symbol lambda, weighted inertias outside the class). Every confirmed counterexample, whatever found it
    (a start of the selection, a worst case of C-20's searches, a sampled state the proof names), is listed with the
    parts it violates"""
    lam = P["lam"]
    steps = steps or dict(Ra=steps_Ra, Rb=steps_Rb, Rc=steps_Rc)
    wts = P.get("weights")
    out = dict(lam=lam, Ic_review_value=P["Ic_review"], inertias=P["inertias"])
    log("Part R: the steps of (Ra), (Rb), (Rc)")
    out["Ra_steps"] = CLS.check_steps(steps["Ra"]())
    out["Rb_steps"] = CLS.check_steps(steps["Rb"]())
    out["Rc_steps"] = CLS.check_steps(steps["Rc"]())
    out["entity_sym"] = sym_entity(lam_value)
    log("Part R: the selection, 4 variants x 20 starts at the charge 1")
    rng = np.random.default_rng(P["seed_starts"])
    variants, cx = [], []
    for Ib in P["inertias"]:
        Ib = np.asarray(Ib, float)
        for kind in ("pin", "free"):
            if kind == "pin":
                prob = PinProblem(P["N"], Ib[2], P["J"], weights=None if wts is None else Ib[2] * np.asarray(wts))
                starts = pin_starts(rng, P["N"], P["n_starts"])
                Ix = Ib[2]
            else:
                prob = FreeProblem(P["N"], Ib, P["J"], weights=wts)
                starts = free_starts(rng, P["N"], P["n_starts"], Ib)
                Ix = Ib.max()
            runs = run_starts(prob, starts, P["maxiter"])
            recs = [read_met_start(prob, r, lam, Ix, kind, P["eta_bar"], P["res_bar"], P["widen"], P["n_times"], Ib)
                    for r in runs]
            for rec in recs:
                if rec.get("counterexample"):
                    cx.append(dict(source=f"start, {kind}, inertia {Ib.tolist()}", violates=rec["check_50"]["violates"],
                                   refuted_step=rec["check_50"]["refuted_step"], check_50=rec["check_50"],
                                   case=rec["x"]))
            reader = set_reader(recs, P["spread_bar"])
            met = [r for r in recs if r["met"]]
            variants.append(dict(inertia=Ib.tolist(), kind=kind, I_least=Ix, E_least=P["J"] ** 2 / (2 * Ix),
                                 rate_least=P["J"] / Ix, starts=recs, reader=reader, n_met=len(met),
                                 n_discarded_unconfirmed=sum(1 for r in recs if "not confirmed" in r["reads"]),
                                 n_discarded_nonfinite=sum(1 for r in recs if "not finite" in r["reads"]),
                                 n_counterexamples=sum(1 for r in recs if r.get("counterexample")),
                                 met_turning_max=max((r["turning_dev"] for r in met), default=None),
                                 met_period_average_split_max=max((r["period_average_uniaxial_dev"] for r in met),
                                                                  default=None),
                                 met_rate_rel_dev_max=max((r["rate_rel_dev"] for r in met), default=None),
                                 J_kin_over_J_par=[r.get("J_kin_over_J_par") for r in met] if kind == "pin" else None,
                                 c_theta=[r.get("c_theta") for r in met] if kind == "pin" else None,
                                 Ic_vs_8lam2=dict(I_c=float(Ib[2]), eight_lam2=8 * lam**2,
                                                  ct2_for_agreement=float(Ib[2]) / (8 * lam**2))))
    out["variants"] = variants
    log("Part R: the searches (C-20): single states and ensembles, their worst cases at 50 digits")
    c20 = P["c20"]
    rng_s = np.random.default_rng(c20["seed"])
    I19 = np.asarray(P["c19"]["I"], float)
    single = single_state_bound(rng_s, c20["n_single"], I19)
    ens = search_free(rng_s, c20["n_ens"], c20["n_max"], I19)
    pins = {str(Ib[2]): search_pin(rng_s, c20["n_ens"], c20["n_max"], Ib) for Ib in P["inertias"]}
    srch = dict(single=dict(min_ratio=single["min_ratio"]), free=dict(max_ratio=ens["max_ratio"], n_entities=ens["n_entities"]),
                pin={k_: dict(max_ratio=v_["max_ratio"]) for k_, v_ in pins.items()}, inertia=I19.tolist(),
                note="the bound depends on the set of moments only; both run inertias share {1.0, 1.7, 2.2}")
    checks50 = []
    if single["min_ratio"] < 1 - c20["bar"]:
        checks50.append(("C-20 single state", recheck_search_50(single["worst"], I19, I19.max(), "single")))
    if ens["max_ratio"] > 1 + c20["bar"]:
        checks50.append(("C-20 ensemble, R-free", recheck_search_50(ens["worst"], I19, I19.max(), "ensemble")))
    for (k_, v_), Ib in zip(pins.items(), P["inertias"]):
        if v_["max_ratio"] > 1 + c20["bar"]:
            checks50.append((f"C-20 ensemble, R-pin, I_c {k_}", recheck_search_50(v_["worst"], Ib, Ib[2], "ensemble")))
    srch["flagged"] = [dict(source=src, check_50=ev) for src, ev in checks50]
    srch["n_discarded_unconfirmed"] = sum(1 for _, ev in checks50 if not ev["confirmed"])
    for src, ev in checks50:
        if ev["confirmed"]:
            cx.append(dict(source=src, violates=ev["violates"], refuted_step=ev["refuted_step"], check_50=ev))
    out["searches"] = srch
    log("Part R: the sampled states the proof names, read against (Rb) and (Rc)")
    rng_e = np.random.default_rng(c20["eq_seed"])
    eqs = []
    for Ib in P["inertias"]:
        for axis, kind in ((None, "free"), (2, "pin")):
            e = equality_states(rng_e, c20["eq_n"], Ib, lam, J=P["J"], axis=axis)
            off = e["charge_vs_inertia_rate"] > 1e-12 or e["rate_vs_stated"] > 1e-12
            e.update(inertia=list(Ib), kind=kind, flagged=bool(off))
            if off:
                ev = recheck_equality_50(e, Ib, P["J"])
                e["check_50"] = ev
                if ev["confirmed"]:
                    cx.append(dict(source=f"sampled states the proof names, {kind}, inertia {list(Ib)}",
                                   violates=ev["violates"], refuted_step=ev["refuted_step"], check_50=ev))
            eqs.append(e)
    out["equality_states"] = eqs
    out["equality_states_discarded_unconfirmed"] = sum(1 for e in eqs if e["flagged"] and not e["check_50"]["confirmed"])
    out["counterexamples"] = cx
    out["C23_in_part"] = dict(met=bool(all(v["n_met"] >= 1 for v in variants)),
                              variants_without_met_start=[(v["inertia"], v["kind"]) for v in variants if v["n_met"] < 1])
    out["remarks"] = remarks_R(lam)
    return out


def recheck_50(v, rec, lam, J):
    """the refutation path of Part R at 50 digits from the start's own variables: the energy against J_x^2 / 2 I at its
    own charge ((Ra)); a met start's split against the interval of its variant ((Ra)); its rates against J_x / I
    within 10 sqrt(2 max(eta, 1e-16)) ((Rc), and (Ra), which states the one rate); for R-pin, the charge against the
    inertia times each rate, and I(T_bar) against 4 lam^2 |z|^2 ((Rb))"""
    with mp.workdps(50):
        x = [mp.mpf(float(t)) for t in rec.get("x", [])]
        if not x:
            return dict(note="the start's variables were not kept", confirmed=False, violates={})
        I_least = mp.mpf(float(v["I_least"]))
        kind = v["kind"]
        N = len(x) // (2 if kind == "pin" else 6)
        Jm = mp.mpf(J)
        lamm = mp.mpf(lam)
        Tb = mp.diag([lamm - mp.mpf(1) / 3, -lamm - mp.mpf(1) / 3, mp.mpf(2) / 3])

        def Rzm(a):
            return mp.matrix([[mp.cos(a), -mp.sin(a), 0], [mp.sin(a), mp.cos(a), 0], [0, 0, 1]])
        Tsum = mp.zeros(3, 3)
        rates = []
        if kind == "pin":
            th, u = x[:N], x[N:]
            w = [Jm * t for t in u]
            E = sum(I_least * t * t for t in w) / (2 * N)
            Jx = sum(I_least * t for t in w) / N
            rates = w
            for t in th:
                Tsum += Rzm(t) * Tb * Rzm(t).T
            z = sum(mp.expj(2 * t) for t in th) / N
        else:
            Ib = [mp.mpf(float(t)) for t in v["inertia"]]
            rv, u = x[:3 * N], x[3 * N:]
            E, Jx = mp.mpf(0), mp.mpf(0)
            for k in range(N):
                r = mp.matrix(rv[3 * k:3 * k + 3])
                th_ = mp.sqrt(sum(t * t for t in r))
                K = mp.matrix([[0, -r[2], r[1]], [r[2], 0, -r[0]], [-r[1], r[0], 0]])
                R = mp.eye(3) + (mp.sin(th_) / th_) * K + ((1 - mp.cos(th_)) / th_**2) * K * K if th_ != 0 else mp.eye(3)
                wk = mp.matrix([Jm * t for t in u[3 * k:3 * k + 3]])
                E += sum(Ib[i] * wk[i] ** 2 for i in range(3)) / 2
                Jx += (R * mp.matrix([Ib[i] * wk[i] for i in range(3)]))[2]
                rates.append((R * wk)[2])
                Tsum += R * Tb * R.T
            E, Jx = E / N, Jx / N
            z = None
        T = Tsum / N
        split = mp.sqrt((T[0, 0] - T[1, 1]) ** 2 + 4 * T[0, 1] ** 2)
        least = Jx**2 / (2 * I_least)
        eta = (E - least) / least
        bar = 10 * mp.sqrt(2 * max(eta, mp.mpf(10) ** -16))
        rl = Jx / I_least
        rc_dev = max(abs(t / rl - 1) for t in rates)
        v_ = {}
        energy_cx = bool(eta < -mp.mpf(10) ** -30)
        lo, hi = rec["interval"] if rec.get("interval") else (None, None)
        interval_cx = bool(hi is not None and rec.get("met") and not (lo - 1e-12 <= float(split) <= hi + 1e-12))
        rates_cx = bool(rec.get("met") and rc_dev > bar)
        rb_cx = False
        out = dict(E=mp.nstr(E, 30), least=mp.nstr(least, 30), eta=mp.nstr(eta, 15), split=mp.nstr(split, 30),
                   rate_dev=mp.nstr(rc_dev, 15), rate_bar=mp.nstr(bar, 15))
        if kind == "pin" and rec.get("met"):
            ch_dev = max(abs(Jx / (I_least * t) - 1) for t in rates)
            G = mp.matrix([[0, -1, 0], [1, 0, 0], [0, 0, 0]])
            C = G * T - T * G
            IT = sum((C * C)[i, i] for i in range(3)) / 2
            it_dev = abs(IT - 4 * lamm**2 * abs(z) ** 2) / (4 * lamm**2)
            rb_cx = bool(ch_dev > bar or it_dev > mp.mpf(10) ** -30)
            out.update(charge_dev=mp.nstr(ch_dev, 15), I_T_dev=mp.nstr(it_dev, 15))
        v_["Ra"] = bool(energy_cx or interval_cx or rates_cx)
        v_["Rb"] = rb_cx
        v_["Rc"] = rates_cx
        out.update(violates=v_, energy_counterexample=energy_cx, interval_counterexample=interval_cx,
                   rates_counterexample=rates_cx, confirmed=bool(any(v_.values())),
                   refuted_step={k: R_STEP_REFUTED[k] for k, b in v_.items() if b})
        return out


def remarks_R(lam):
    J, W0, ct, Ic = sp.symbols("J Omega_0 c_theta I_c", positive=True)
    r3a = ORB.exponent_rule(2 * lam * ct + 0 * J, J, f_mp=lambda x: 2 * lam * 0.6, target=0)
    r3b = ORB.exponent_rule(2 * lam * J / (Ic * W0), J, f_mp=lambda x: 2 * lam * x / (1.3 * 0.9), target=1)
    r4 = ORB.exponent_rule(sp.sqrt(J / (2 * W0)), J, f_mp=lambda x: (x / (2 * 0.9)) ** 0.5, target=sp.Rational(1, 2))
    return dict(R3_held_coherence=dict(reading="Delta = 2 lam c_theta at every charge", rule=r3a),
                R3_fraction_held_rate=dict(reading="J = f I_c W0, Delta = 2 lam f = 2 lam J / (I_c W0)", rule=r3b),
                R4=dict(reading=("with J_kin at a held rate W0, Delta = sqrt(J_kin / 2 W0): the law's form read off a "
                                 "definition at a rate held by hand, not a derivation"), rule=r4))


# ============================================================================ C-24 tools
def coherent_phases(ct):
    return (0.0, math.acos(ct))


# ============================================================================ selftest (inputs of its own)
_ok = ORB._ok


def selftest():
    res = []
    lam = 0.19
    # the entity on numbers of its own
    T = entity_tensor(Rz(0.7), lam)
    s = ORB.splits(T, EL)
    res.append(_ok("one entity turned about c: raw split 2 lam, I(T) = 4 lam^2", abs(s["Delta"] - 2 * lam) < 1e-14
                   and abs(I_of(T) - 4 * lam**2) < 1e-14))
    Ta = Rotation.from_rotvec([0.9, 0, 0]).as_matrix() @ body_tensor(lam) @ Rotation.from_rotvec([0.9, 0, 0]).as_matrix().T
    avg = np.mean([ORB.rot((1, 0, 0), 2 * math.pi * i / 64) @ body_tensor(lam) @ ORB.rot((1, 0, 0), 2 * math.pi * i / 64).T
                   for i in range(64)], axis=0)
    res.append(_ok("failing input: turned about a, c carries (1/3 - lam)/2", abs(avg[2, 2] - (1 / 3 - lam) / 2) < 1e-14))
    # F9 numerically on phases of its own
    th = np.array([0.1, 1.4, 2.2, 2.9])
    Tb = np.mean([entity_tensor(Rz(a), lam) for a in th], axis=0)
    z = np.mean(np.exp(2j * th))
    res.append(_ok("(F9) numerically: split 2 lam |z|, I = 4 lam^2 |z|^2", abs(ORB.splits(Tb, EL)["Delta"] - 2 * lam * abs(z)) < 1e-14
                   and abs(I_of(Tb) - 4 * lam**2 * abs(z) ** 2) < 1e-14))
    # the integrator on a body of its own
    d = rigid_turn_dev((0.9, 1.3, 1.8), (0.0, 0.0, 1.1), lam, periods=2, nsamp=121)
    res.append(_ok("integrator: spin about the largest axis is a rigid turn", d["turn_dev"] < 1e-10 and d["L_drift"] < 1e-12
                   and d["E_drift"] < 1e-12, f"{d['turn_dev']:.1e}"))
    d = rigid_turn_dev((0.9, 1.3, 1.8), (0.1, 0.0, 1.1), lam, periods=2, nsamp=121)
    res.append(_ok("integrator: a non-principal spin is not a rigid turn", d["turn_dev"] > 1e-2, f"{d['turn_dev']:.3f}"))
    # the sampler on its own seed: the bound with I_max holds, with I_min it fails
    rng = np.random.default_rng(6601)
    b = single_state_bound(rng, 20000, (0.9, 1.3, 1.8))
    b2 = single_state_bound(rng, 20000, (0.9, 1.3, 1.8), use="min")
    res.append(_ok("single-state bound on its own inertia: holds with I_max, fails with I_min", b["min_ratio"] >= 1
                   and b2["min_ratio"] < 1, f"{b['min_ratio']:.4f} {b2['min_ratio']:.4f}"))
    eq = equality_states(rng, 1000, (0.9, 1.3, 1.8), lam, J=0.7)
    res.append(_ok("equality states of its own: ratio 1, charge = inertia x rate, the stated rate; I_min exceeds 1",
                   abs(eq["ratio"] - 1) < 1e-14 and eq["charge_vs_inertia_rate"] < 1e-14 and eq["rate_vs_stated"] < 1e-14
                   and eq["ratio_with_I_min"] > 1.5))
    eqp = equality_states(rng, 1000, (1.8, 1.3, 0.9), lam, J=0.7)
    res.append(_ok("equality states with the axis a of largest moment along e_L: ratio 1", abs(eqp["ratio"] - 1) < 1e-14
                   and eqp["axis"] == 0))
    saved = energy_charge
    globals()["energy_charge"] = lambda Rs, Lb, Ib, e=EL: saved(Rs, Lb, np.asarray(Ib)[::-1], e)
    eqw = equality_states(rng, 1000, (0.9, 1.3, 1.8), lam, J=0.7)
    globals()["energy_charge"] = saved
    res.append(_ok("equality states fail with a wrong energy function (moments reversed)", abs(eqw["ratio"] - 1) > 0.1))
    w1 = single_state_bound(np.random.default_rng(6611), 5000, (0.9, 1.3, 1.8))
    r50 = recheck_search_50(w1["worst"], (0.9, 1.3, 1.8), 1.8, "single")
    r50b = recheck_search_50(w1["worst"], (0.9, 1.3, 1.8), 0.9, "single")
    res.append(_ok("C-20's worst state at 50 digits: no violation with I_max, a violation with I_min (a bound of its own)",
                   (not r50["confirmed"]) and r50b["confirmed"]))
    # the toys of C-21 on constants of its own (k = 0.6, I0 = 1.1, lam = 0.21, kap = 0.3, seed 6602, 6 charges)
    P21 = dict(PLAN_R["c21"], k=0.6, I0=1.1, lam=0.21, kap=0.3, seed=6602, n_starts=10,
               Js=tuple(float(10.0 ** (-10 + i / 5)) for i in range(6)))
    rowsL = toy_ladder("L", P21)
    Js = np.array(P21["Js"])
    D = np.array([r[0][1] for r in rowsL])
    W = np.array([r[0][2] for r in rowsL])
    sl, sw = ORB.slope_float(Js, D), ORB.slope_float(Js, W)
    cl = (Js**2 / (2 * 0.6 * 1.1)) ** 0.25
    res.append(_ok("toy L of its own: split slope 1/2, rate slope 0, closed forms", abs(sl - 0.5) < 0.005 and abs(sw) < 0.005
                   and np.max(np.abs(D / cl - 1)) < 1e-6 and abs(W[0] - math.sqrt(0.6 / 2.2)) < 1e-6,
                   f"{sl:.6f} {sw:.6f} {np.max(np.abs(D / cl - 1)):.1e}"))
    rowsQ = toy_ladder("Q", P21)
    sq = ORB.slope_float(Js, [r[0][1] for r in rowsQ])
    res.append(_ok("toy Q of its own: split slope 1/3", abs(sq - 1 / 3) < 0.005, f"{sq:.6f}"))
    rowsZ = toy_ladder("Z", P21)
    res.append(_ok("toy Z of its own: zero split, rate J / 2 I0", max(r[0][1] for r in rowsZ) < 1e-9
                   and max(abs(r[0][2] / (J / 2.2) - 1) for r, J in zip(rowsZ, Js)) < 1e-9))
    # the weighted toy of C-22 on weights of its own (R-pin, N = 5, I_k = 0.8 + k/5)
    w5 = 0.8 + np.arange(5) / 5
    for J in (1e-4, 0.4):
        prob, runs = weighted_pin(J, 5, np.random.default_rng(6603), 8, w5)
        best = min((r for r in runs if r["residual"] <= 1e-12), key=lambda r: r["E"])
        rates = prob.rates(best["x"])
        res.append(_ok(f"weighted R-pin of its own at J = {J}: <E> = J^2/2<I>, rates J/<I>",
                       abs(best["E"] / (J * J / (2 * w5.mean())) - 1) < 1e-12
                       and np.max(np.abs(rates / (J / w5.mean()) - 1)) < 1e-6,
                       f"{best['E'] / (J * J / (2 * w5.mean())) - 1:.1e}"))
    prob, runs = weighted_pin(0.4, 5, np.random.default_rng(6603), 8, np.ones(5))
    best = min(runs, key=lambda r: r["E"])
    res.append(_ok("failing input: weights ignored misses the weighted value",
                   abs(best["E"] / (0.4 * 0.4 / (2 * w5.mean())) - 1) > 0.05))
    baseI = (0.9, 1.3, 1.8)
    prob, runs = weighted_free(0.4, 4, np.random.default_rng(6604), 6, baseI, 0.8 + np.arange(4) / 5)
    known = 0.4**2 / (2 * 1.8 * np.mean(0.8 + np.arange(4) / 5))
    best = min((r for r in runs if r["residual"] <= 1e-12), key=lambda r: r["E"])
    res.append(_ok("weighted R-free of its own (N = 4): <E> = J^2 / 2 <I_max>", abs(best["E"] / known - 1) < 1e-12,
                   f"{best['E'] / known - 1:.1e}"))
    # the reader of a set and its failing inputs on synthetic records
    rec = lambda sp_, E=1.0, met=True: dict(split=sp_, E=E, met=met)  # noqa: E731
    rd = set_reader([rec(0.1), rec(0.3), rec(0.05)])
    res.append(_ok("set reader: spread splits read 'not fixed by the selection' with the interval",
                   rd["reads"] == "not fixed by the selection" and rd["exponent"] is None))
    Jsyn = np.array([1e-10, 1e-9, 1e-8])
    lows = [lowest_start_reader([rec(0.37 * math.sqrt(J), E=0.5), rec(0.1, E=0.6)]) for J in Jsyn]
    res.append(_ok("failing input: the lowest-start reader on scaled starts reads the exponent 1/2",
                   abs(ORB.slope_float(Jsyn, lows) - 0.5) < 1e-9))
    lo, hi = interval_of(2, 0.25)
    res.append(_ok("failing input: the R-pin interval refuses a correct axis-a split 1 + lam", not (lo <= 1.25 <= hi)))
    lim = 10 * math.sqrt(2 * 1e-12)
    res.append(_ok("rate bar: 10 sqrt(2 eta) admits a spread 1e-6 at eta 1e-12; the bar 1e-12 refuses it",
                   1e-6 <= lim and not (1e-6 <= 1e-12)))
    # the class's starts: phases on [0, pi), never scaled (their law does not depend on the charge)
    st = pin_starts(np.random.default_rng(6605), 8, 3)
    res.append(_ok("R-pin starts: phases on [0, pi), not scaled", all(np.all((s_[:8] >= 0) & (s_[:8] < math.pi)) for s_ in st)))
    # the turning frame on phases of its own; unequal rates fail
    d0 = pinned_turning_dev(th, np.full(4, 0.9), lam, 0.9)
    d1 = pinned_turning_dev(th, np.array([0.9, 0.9, 1.0, 0.9]), lam, 0.9)
    res.append(_ok("turning frame: one rate turns rigidly, unequal rates do not", d0 < 1e-12 and d1 > 1e-3))
    # the steps' lists build (not run here); the remarks on closed forms
    built = steps_Ra() + steps_Rb() + steps_Rc()
    res.append(_ok("the step lists of (Ra), (Rb), (Rc) build", len(built) == 14 + 4 + 1, str(len(built))))
    rf, jf = rc_measure((0.9, 1.3, 1.8), (0.0, 0.0, 5.0))  # above half a turn per unit of time
    tsx, Rsx, _ = integrate_body((0.9, 1.3, 1.8), (0.0, 0.0, 5.0), T_end=1.0, nsamp=3, rtol=1e-12)
    old_ang = math.atan2(Rsx[-1][1, 0], Rsx[-1][0, 0]) - math.atan2(Rsx[0][1, 0], Rsx[0][0, 0])
    old_rate = ((old_ang + math.pi) % (2 * math.pi) - math.pi) / (tsx[-1] - tsx[0])
    res.append(_ok("(Rc)'s rate above half a turn per unit of time reads correctly; the first-and-last reading fails",
                   abs(rf / jf - 1) < 1e-10 and abs(old_rate / jf - 1) > 0.1, f"{rf / jf - 1:.1e} {old_rate / jf - 1:.2f}"))
    r0, j0 = rc_measure((0.9, 1.3, 1.8), (0.0, 0.0, 0.7))
    r1, j1 = rc_measure((0.9, 1.3, 1.8), (0.3, 0.0, 0.7))
    res.append(_ok("(Rc)'s numerical side: a least-energy spin reads rate = charge / I_c; the altered input (a spin off "
                   "the principal axis) fails it", abs(r0 / j0 - 1) < 1e-10 and abs(r1 / j1 - 1) > 1e-3,
                   f"{r0 / j0 - 1:.1e} {r1 / j1 - 1:.2e}"))
    rng_alt = np.random.default_rng(6610)
    bad = []
    for st_ in built:
        if st_["kind"] == "link":
            continue
        r_ = CLS.check_step(st_, rng_alt, n=20, alter=True)
        if not ((r_["ok"] is False) and (st_["kind"] == "fact" or (r_["sym_ok"] is False and r_["num_ok"] is False))):
            bad.append(st_["name"])
    res.append(_ok("each step of (Ra), (Rb), (Rc) with its claimed side altered fails on both paths", not bad, str(bad)))
    rm = remarks_R(lam)
    res.append(_ok("remarks (R3), (R4): exponents 0, 1, 1/2 read on closed forms", rm["R3_held_coherence"]["rule"]["reads_target"]
                   and rm["R3_fraction_held_rate"]["rule"]["reads_target"] and rm["R4"]["rule"]["reads_target"]))
    # the 50-digit path on a synthetic pinned start of its own: at the least energy, its split outside a wrong interval
    v = dict(inertia=[0.9, 1.3, 1.8], kind="pin", I_least=1.8)
    th = [0.1, 0.9, 2.0]
    J = 0.6
    x = th + [1 / 1.8] * 3
    rec_ = dict(x=x, met=True, interval=(0.0, 0.01))
    r50 = recheck_50(v, rec_, lam, J)
    res.append(_ok("50-digit path: no energy below the least; a split outside a (wrong) interval is confirmed",
                   (not r50["energy_counterexample"]) and r50["interval_counterexample"] and r50["violates"]["Ra"]))
    r50 = recheck_50(v, dict(x=x, met=True, interval=(0.0, 1.0)), lam, J)
    res.append(_ok("50-digit path at one rate: (Rb)'s charge and I(T_bar) and (Rc)'s rate hold (no violation)",
                   r50["violates"] == dict(Ra=False, Rb=False, Rc=False) and float(r50["I_T_dev"]) < 1e-40))
    x2 = th + [1 / 1.8, 1 / 1.8, 1.2 / 1.8]  # rates unequal: the excess is large, so its rate bar admits them
    r50 = recheck_50(v, dict(x=x2, met=True, interval=(0.0, 1.0)), lam, J)
    res.append(_ok("50-digit path: unequal rates sit above the least energy (their bar 10 sqrt(2 eta) admits them)",
                   float(r50["eta"]) > 1e-3 and not r50["violates"]["Rc"]))
    eqx = equality_states(np.random.default_rng(6612), 100, (0.9, 1.3, 1.8), lam, J=0.7)
    ev = recheck_equality_50(eqx, (0.9, 1.3, 1.8), 0.7)
    res.append(_ok("a flag on a sampled state recomputed at 50 digits: a correct state is not confirmed",
                   not ev["confirmed"]))
    ev = recheck_equality_50(dict(eqx, axis=0), (0.9, 1.3, 1.8), 0.7)
    res.append(_ok("50 digits on a state rebuilt about another axis: still consistent (charge I_k W, rate W)",
                   not ev["confirmed"]))
    print(f"rigid selftest: {sum(res)} of {len(res)} passed", flush=True)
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
