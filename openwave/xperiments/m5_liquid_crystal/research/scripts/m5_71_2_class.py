"""M5.71.2, Part A, the claim on ensembles of independent orbits (m5_71_2_task_details.md, TASK PLANNING sections 3, 5,
6 and 10): the class C, the symbolic steps of the proof of (A1), (A2a), (A2b), the sampler of ensembles, the
48-variable instrument, the remarks (R1), (R2), and both tensors of every printed member; the symbolic steps, the
sampler and the instrument sit in separate functions that share no evaluation.

EQUATIONS FIRST
---------------
    class C: N point entities of mass m in one isotropic well of frequency w, free orbits (P_k, Q_k) of (F1);
    A_bar = (1/N) sum_k A_k, X_bar(t) = (1/N) sum_k x_k(t) x_k(t)^T; J_par = (1/N) sum_k L_k . e_L (F5, H).
(F7) E_red(J, Delta) = l_L + sqrt(w^2 J^2 + Delta^2),  c_h = |sum r_k^2 exp(2 i theta_k)| / sum r_k^2.
(A1)  w |J_par| <= 2 sqrt(l+ l-) = sqrt(sigma^2 - Delta^2), sigma = l+ + l-, Delta = l+ - l-.
      Steps (section 10): per entity det(B_k) = (m w^2 / 2)^2 (P_p x Q_p)^2 (a6) and L_k . e_L = m w (P_p x Q_p);
      det(B1 + B2) = det B1 + det B2 + tr(adj(B1) B2); adj(B1) = tr(B1) 1 - B1 (2 x 2); det(adj(B1) B2) =
      det B1 det B2; tr(adj(B1) B2) = mu1 + mu2 >= 2 sqrt(mu1 mu2) by (mu1 + mu2)^2 - 4 mu1 mu2 = (mu1 - mu2)^2 on the
      eigenvalues of adj(B1) B2, which are nonnegative (fact: a product of two PSD matrices; adj(B1) is PSD since it
      has the eigenvalues of B1 in reverse order, fact); hence sqrt det is superadditive; sqrt det(B / N) =
      sqrt det(B) / N; (l+ + l-)^2 - (l+ - l-)^2 = 4 l+ l-.
(A2a) sqrt(w^2 J^2 + Delta^2) - w |J| = Delta^2 / (sqrt(w^2 J^2 + Delta^2) + w |J|): least energy l_L + w |J|
      at Delta = 0 only.
(A2b) per orbit E - w |L| = (m w^2 / 2)(a - b)^2; the sum by the triangle inequality (fact); circles of one sense in
      planes orthogonal to e_L: x x^T(t) = R(w t) x x^T(0) R(w t)^T; per circle r^2 (cos^2 - sin^2) = r^2 cos 2 theta,
      2 r^2 cos sin = r^2 sin 2 theta (so the in-plane gap is |z|, z = (1/N) sum r_k^2 exp(2 i theta_k));
      Delta(X_bar) = c_h |J_par| / m w; tr X_bar = |J_par| / m w.
    eta = (<E> - l_L - w |J_par|) / (w |J_par|), with l_L and J_par the member's own (its in-plane trace sigma
    against w |J_par|, computed from the in-plane components, no subtraction of l_L).

EQUATION-TO-CODE MAP
--------------------
    the class's tensors and charge                 ens_A, ens_J, ens_X, both_tensors
    the steps of (A1), (A2a), (A2b) (symbolic)     steps_A1, steps_A2a, steps_A2b; check_steps (sympy + an
                                                   independent numerical evaluation per step)
    the sampler (C-8's search, the attaining sets) bound_ratio, search_bound, attaining_ensemble, sample_attaining
    the 48-variable instrument (C-10)              Instrument (SLSQP, scaled variables, residual bar), class_problem,
                                                   target_toy, target_problem, run_selection, classify_start,
                                                   eval_parts_50 (every part at 50 digits)
    T-inst on the least-energy sets (C-11)         circles_closed, circles_sampled, turning_dev
    the remarks (R1), (R2) (C-17)                  remarks
    the parts                                      part_claim (A1, A2a, A2b, the whole), members printed

MODES
-----
    python3 -I m5_71_2_class.py --selftest
    (the parts run only from the driver m5_71_2_run.py)
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.dont_write_bytecode = True

import m5_71_2_orbit as ORB  # noqa: E402  (own_dirs runs at its import)

import argparse  # noqa: E402
import math  # noqa: E402

import mpmath as mp  # noqa: E402
import numpy as np  # noqa: E402
import sympy as sp  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

CodeFault = ORB.CodeFault
splits = ORB.splits
EL = np.array([0.0, 0.0, 1.0])  # the designated axis of the instrument (the class is invariant under rotations)

PLAN_A = dict(
    m=1.0, w=1.0,
    c8=dict(seed=71231, n_ens=10000, n_max=50, bar=1e-12),
    c8_eq=dict(seed=71232, ratios=(0.1, 0.3, 0.6, 0.9), n_samp=1000000, eq_bar=1e-12, n_se=5.0),
    c10=dict(seed=71241, N=8, n_starts=20, res_bar=1e-12, eta_bar=1e-12, maxiter=2000,
             J_toy=(1e-6, 1e-3, 1.0), toy_kappa0=1.5, toy_old_kappa0=1.0, toy_bar=1e-12, held_c=1.0,
             held_J=tuple(float(10.0 ** (-10 + 7 * i / 14)) for i in range(15)), J_free=1.0, refute_rel=1e-30),
    c11=dict(seed=71242, ch=(0.0, 0.25, 0.5, 0.75, 1.0), n_samp=1000000, n_times=64, bar=1e-10, fail_bar=1e-3),
    c17=dict(J=1e-6, seed=71243, n_samp=1000000, n_se=5.0, p=(0.5, 1, 2)),
    n_times=64,
)
LOG_CHART = math.log(4.5e10) / math.sqrt(4.5e10)  # the review's log chart (Sec. 6): d_M ~ ln(4.5e10) d_X / sqrt(4.5e10)
STEP_SEED = 71291  # the code's choice: the seed of the independent numerical evaluation of each symbolic step
STEP_POINTS = 200


# ============================================================================ the class's tensors and charge
def ens_A(P, Q, m=1.0, w=1.0):
    P, Q = np.asarray(P, float), np.asarray(Q, float)
    return m * w * w / 2 * (P.T @ P + Q.T @ Q) / len(P)


def ens_J(P, Q, eL=EL, m=1.0, w=1.0):
    return float(m * w * np.mean(np.cross(P, Q) @ np.asarray(eL, float)))


def ens_X(P, Q, t, w=1.0):
    x = np.asarray(P) * math.cos(w * t) + np.asarray(Q) * math.sin(w * t)
    return x.T @ x / len(x)


def in_plane_trace(P, Q, eL=EL, m=1.0, w=1.0):
    """sigma = tr A_bar - l_L from the in-plane components (no subtraction)"""
    e1, e2 = ORB.plane_basis(eL)
    Pp = np.stack([np.asarray(P) @ e1, np.asarray(P) @ e2], 1)
    Qp = np.stack([np.asarray(Q) @ e1, np.asarray(Q) @ e2], 1)
    return float(m * w * w / 2 * (np.sum(Pp**2) + np.sum(Qp**2)) / len(Pp))


def both_tensors(P, Q, eL=EL, m=1.0, w=1.0, n_times=64):
    """both tensors of a member: A_bar with its split about eL; X_bar(t) in the frame turning about eL at w,
    R(w t)^T X_bar(t) R(w t), at n_times times of a period, its split at t = 0 and its largest change"""
    A = ens_A(P, Q, m, w)
    sA = splits(A, eL)
    X0 = ens_X(P, Q, 0.0, w)
    dev = 0.0
    for i in range(n_times):
        t = 2 * math.pi * i / (n_times * w)
        R = ORB.rot(eL, w * t)
        Xt = R.T @ ens_X(P, Q, t, w) @ R
        dev = max(dev, float(np.max(np.abs(Xt - X0))))
    scale = max(float(np.max(np.abs(X0))), 1e-300)
    rigid = dev <= 1e-10 * scale
    sX = splits(X0, eL)
    Pa, Qa = np.asarray(P, float), np.asarray(Q, float)
    J_par = ens_J(Pa, Qa, eL, m, w)
    J_mag = float(m * w * np.mean(np.linalg.norm(np.cross(Pa, Qa), axis=1)))
    e = np.asarray(eL, float) / np.linalg.norm(eL)
    G = np.array([[0, -e[2], e[1]], [e[2], 0, -e[0]], [-e[1], e[0], 0]])
    C = G @ X0 - X0 @ G
    I_X = float(0.5 * np.trace(C @ C))  # (F5) on X_bar(0)
    return dict(J_par=J_par, J_mag=J_mag, I_F5_of_X0=I_X,
                J_kin_of_X_at_w=(2 * I_X * w if rigid else None),
                J_kin_note=("(E2)'s charge of X_bar turning rigidly at w (the review's term, an addition the review marks "
                            "(H))" if rigid else "X_bar does not turn rigidly: no J_kin"),
                A_bar=A, A_split=dict(Delta=sA["Delta"], dM=sA["dM"], dR=sA["dR"], drho=sA["drho"],
                                      eig_residual=sA["eig_residual"], largest_on_eL=sA["largest_on_eL"]),
                A_uniaxial=bool(sA["Delta"] <= 1e-12 * max(float(np.max(np.abs(A))), 1e-300)),
                X0=X0, X_split_t0=dict(Delta=sX["Delta"], dM=sX["dM"], dR=sX["dR"], drho=sX["drho"],
                                       eig_residual=sX["eig_residual"]),
                X_turning_frame_largest_change=dev, X_turns_rigidly=bool(rigid),
                note=("" if rigid else "no frame turns with X_bar"),
                A_not_uniaxial_so_X_not_rigid=bool(sA["Delta"] > 1e-12 * max(float(np.max(np.abs(A))), 1e-300)
                                                   and not rigid))


# ============================================================================ the symbolic steps
# The facts section 10 names (a step that rests on another fact reads NOT CLOSED)
FACTS_10 = ("a product of two positive semidefinite matrices has nonnegative eigenvalues",
            "for a 2 x 2 matrix, adj(B) has the eigenvalues of B in reverse order",
            "the triangle inequality",
            "Lagrange's identity")
ALT = (sp.Rational(8, 7), sp.Rational(1, 7))  # the altered claimed side of the selftest: rhs * 8/7 + 1/7


def _sym_zero(d):
    d = sp.simplify(sp.expand(d))
    if d != 0:
        d = sp.simplify(sp.trigsimp(sp.expand(sp.expand_trig(d))))
    return bool(d == 0)


def _alt_sym(rhs):
    if isinstance(rhs, sp.MatrixBase):
        return rhs.applyfunc(lambda e: e * ALT[0] + ALT[1])
    return rhs * ALT[0] + ALT[1]


def check_step(st, rng, n=None, rel=1e-12, alter=False):
    """one step. identity: sympy on general symbols (the definition's side against the claimed side) AND an
    independent numerical evaluation (both sides computed from numbers with numpy, from the definitions, sharing no
    expression or helper with the symbolic path), the largest difference relative to the scale of the terms.
    fact: one of the facts section 10 names, with a numerical evaluation. link: a step the written proof needs that
    rests on other steps (resolved by check_steps). alter (the selftest only): the claimed side altered, so that the
    check must fail"""
    kind = st["kind"]
    n = n if n is not None else st.get("n", STEP_POINTS)
    if kind == "identity":
        lhs, rhs = st["sym"]()
        if alter:
            rhs = _alt_sym(rhs)
        if isinstance(lhs, sp.MatrixBase) or isinstance(rhs, sp.MatrixBase):
            sym_ok = all(_sym_zero(e) for e in (sp.Matrix(lhs) - sp.Matrix(rhs)))
        else:
            sym_ok = _sym_zero(lhs - rhs)
        worst = 0.0
        for _ in range(n):
            out = st["num"](rng)
            l, r = np.asarray(out[0], complex), np.asarray(out[1], complex)
            if alter:
                r = r * float(ALT[0]) + float(ALT[1])
            scale = out[2] if len(out) > 2 else max(float(np.max(np.abs(l))), float(np.max(np.abs(r))))
            worst = max(worst, float(np.max(np.abs(l - r))) / max(scale, 1e-300))
        return dict(sym_ok=sym_ok, num_worst_rel=worst, num_ok=bool(worst <= rel), ok=bool(sym_ok and worst <= rel))
    if kind == "fact":
        named = st["fact"] in FACTS_10
        ok, worst = st["num"](rng, alter)
        return dict(sym_ok=None, fact=st["fact"], fact_named_in_section_10=named, num_worst=worst, num_ok=bool(ok),
                    ok=bool(ok and named))
    if kind == "link":
        return dict(rests_on=st["rests_on"], numerical_side=st.get("numerical_side"), ok=None)
    return dict(ok=False, why="a step neither an identity, a fact of section 10, nor a link")


def check_steps(steps, seed=STEP_SEED, alter=False):
    """every step; a link reads checked when every step it rests on is; a step not checked reads NOT CLOSED"""
    rng = np.random.default_rng(seed)
    out = []
    for st in steps:
        r = check_step(st, rng, alter=alter)
        scope = st.get("scope", {"identity": "general symbols", "fact": "a fact section 10 names",
                                 "link": "rests on the steps named"}.get(st["kind"], ""))
        out.append(dict(name=st["name"], kind=st["kind"], scope=scope, **r))
    byname = {s["name"]: s for s in out}
    for s in out:
        if s["kind"] == "link":
            s["ok"] = bool(all(byname.get(n, {}).get("ok") for n in s["rests_on"]))
    return dict(steps=out, all_checked=all(s["ok"] for s in out), not_closed=[s["name"] for s in out if not s["ok"]])


def _sym2(prefix):
    a, b, c = sp.symbols(f"{prefix}11 {prefix}22 {prefix}12", real=True)
    return sp.Matrix([[a, c], [c, b]]), (a, b, c)


def _psd2(rng):
    M = rng.normal(size=(2, 2))
    return M @ M.T


def _sym2n(rng):
    M = rng.normal(size=(2, 2))
    return (M + M.T) / 2


def _adj_num(B):
    """the adjugate from its definition, det(B) B^-1"""
    return np.linalg.det(B) * np.linalg.inv(B)


S_A1 = dict(one="(A1), one entity: a6, det(P_p P_p^T + Q_p Q_p^T) = (P_p x Q_p)^2",
            charge="(A1), one entity: det B_k = (w/2)^2 (L_k . e_L)^2, with L_k = x x p",
            detsum="(A1), the sum: det(B1 + B2) = det B1 + det B2 + tr(adj(B1) B2)",
            adj="(A1), the sum: adj(B1) = tr(B1) 1 - B1 (2 x 2)",
            psd="(A1), the sum: the eigenvalues of adj(B1) B2 are nonnegative",
            rev="(A1), the sum: adj(B1) has the eigenvalues of B1 in reverse order (so it is PSD)",
            trdet="(A1), the sum: tr M = mu1 + mu2 and det M = mu1 mu2 for the eigenvalues of a 2 x 2 matrix",
            detprod="(A1), the sum: det(adj(B1) B2) = det B1 det B2",
            mu="(A1), the sum: (mu1 + mu2)^2 - 4 mu1 mu2 = (mu1 - mu2)^2",
            assembled=("(A1), the sum assembled: (mu1 + mu2) - 2 sqrt(mu1 mu2) = (sqrt mu1 - sqrt mu2)^2, so "
                       "det(B1 + B2) - (sqrt det B1 + sqrt det B2)^2 >= 0"),
            homog="(A1), the passage to N: det(B / N) = det(B) / N^2",
            toN="(A1), the passage to N: the two-matrix step used N - 1 times",
            sign="(A1), the signs of the charges: sum |L_k . e_L| >= |sum L_k . e_L|",
            eig="(A1) in eigenvalues: (l+ + l-)^2 - (l+ - l-)^2 = 4 l+ l- = 4 det of the in-plane block")


def steps_A1():
    def one_sym():
        p1, p2, q1, q2 = sp.symbols("p1 p2 q1 q2", real=True)
        Pp, Qp = sp.Matrix([p1, p2]), sp.Matrix([q1, q2])
        return (Pp * Pp.T + Qp * Qp.T).det(), (p1 * q2 - p2 * q1) ** 2

    def one_num(rng):
        p, q = rng.normal(size=2), rng.normal(size=2)
        return np.linalg.det(np.outer(p, p) + np.outer(q, q)), (p[0] * q[1] - p[1] * q[0]) ** 2, (p @ p + q @ q) ** 2

    def charge_sym():
        m, w = sp.symbols("m omega", positive=True)
        P = sp.Matrix(sp.symbols("P1:4", real=True))
        Q = sp.Matrix(sp.symbols("Q1:4", real=True))
        A = m * w**2 / 2 * (P * P.T + Q * Q.T)
        L = P.cross(m * w * Q)  # x = P, p = m xdot = m w Q at t = 0
        return A[:2, :2].det(), (w / 2) ** 2 * L[2] ** 2

    def charge_num(rng):
        m, w = abs(rng.normal()) + 0.1, abs(rng.normal()) + 0.1
        P, Q = rng.normal(size=3), rng.normal(size=3)
        A = m * w * w / 2 * (np.outer(P, P) + np.outer(Q, Q))
        L = np.cross(P, m * w * Q)
        return np.linalg.det(A[:2, :2]), (w / 2) ** 2 * L[2] ** 2, (m * w * w / 2) ** 2 * (P @ P + Q @ Q) ** 2

    def detsum_sym():
        B1, _ = _sym2("a")
        B2, _ = _sym2("b")
        return (B1 + B2).det(), B1.det() + B2.det() + (B1.adjugate() * B2).trace()

    def detsum_num(rng):
        B1, B2 = _sym2n(rng), _sym2n(rng)
        return (np.linalg.det(B1 + B2), np.linalg.det(B1) + np.linalg.det(B2) + np.trace(_adj_num(B1) @ B2),
                (np.abs(B1).sum() + np.abs(B2).sum()) ** 2)

    def adj_sym():
        B1, _ = _sym2("a")
        return B1.adjugate(), B1.trace() * sp.eye(2) - B1

    def adj_num(rng):
        B = _sym2n(rng)
        return _adj_num(B), np.trace(B) * np.eye(2) - B, np.abs(B).sum()

    def psd_fact(rng, alter):
        worst = math.inf
        for _ in range(2000):
            X, Y = _psd2(rng), _psd2(rng)
            ev = np.linalg.eigvals(_adj_num(X) @ Y)
            sc = max(float(np.max(np.abs(ev))), 1e-300)
            worst = min(worst, float(np.min(ev.real)) / sc - (0.05 if alter else 0.0))
        return worst >= -1e-12, worst

    def rev_fact(rng, alter):
        worst = 0.0
        for _ in range(2000):
            B = _psd2(rng)
            lam, V = np.linalg.eigh(B)
            Ad = _adj_num(B)
            for i in range(2):
                want = lam[i] if alter else lam[1 - i]
                worst = max(worst, float(np.linalg.norm(Ad @ V[:, i] - want * V[:, i])) / max(abs(lam).max(), 1e-300))
        return worst <= 1e-12, worst

    def trdet_sym():
        a, b, c, d = sp.symbols("a b c d", real=True)
        M = sp.Matrix([[a, b], [c, d]])
        mus = [e for e, k in M.eigenvals().items() for _ in range(k)]
        return sp.Matrix([M.trace(), M.det()]), sp.Matrix([mus[0] + mus[1], mus[0] * mus[1]])

    def trdet_num(rng):
        M = _adj_num(_psd2(rng)) @ _psd2(rng)
        mu = np.linalg.eigvals(M)
        return np.array([np.trace(M), np.linalg.det(M)]), np.array([mu[0] + mu[1], mu[0] * mu[1]]), \
            max(np.abs(M).sum() ** 2, 1e-300)

    def detprod_sym():
        B1, _ = _sym2("a")
        B2, _ = _sym2("b")
        return (B1.adjugate() * B2).det(), B1.det() * B2.det()

    def detprod_num(rng):
        B1, B2 = _sym2n(rng), _sym2n(rng)
        return (np.linalg.det(_adj_num(B1) @ B2), np.linalg.det(B1) * np.linalg.det(B2),
                (np.abs(B1).sum() * np.abs(B2).sum()) ** 2)

    def mu_sym():
        m1, m2 = sp.symbols("mu1 mu2", real=True)
        return (m1 + m2) ** 2 - 4 * m1 * m2, (m1 - m2) ** 2

    def mu_num(rng):
        mu = np.linalg.eigvals(_adj_num(_psd2(rng)) @ _psd2(rng)).real
        return (mu[0] + mu[1]) ** 2 - 4 * mu[0] * mu[1], (mu[0] - mu[1]) ** 2, (abs(mu[0]) + abs(mu[1])) ** 2

    def assembled_sym():
        m1, m2 = sp.symbols("mu1 mu2", positive=True)
        return (m1 + m2) - 2 * sp.sqrt(m1 * m2), (sp.sqrt(m1) - sp.sqrt(m2)) ** 2

    def assembled_num(rng):
        B1, B2 = _psd2(rng), _psd2(rng)
        d1, d2 = np.linalg.det(B1), np.linalg.det(B2)
        lhs = np.linalg.det(B1 + B2) - (math.sqrt(max(d1, 0)) + math.sqrt(max(d2, 0))) ** 2
        mu = np.clip(np.linalg.eigvals(_adj_num(B1) @ B2).real, 0, None)
        return lhs, (math.sqrt(mu[0]) - math.sqrt(mu[1])) ** 2, np.linalg.det(B1 + B2)

    def homog_sym():
        B1, _ = _sym2("a")
        N = sp.symbols("N", positive=True)
        return (B1 / N).det(), B1.det() / N**2

    def homog_num(rng):
        B = _sym2n(rng)
        N = float(rng.integers(1, 51))
        return np.linalg.det(B / N), np.linalg.det(B) / N**2, np.abs(B).sum() ** 2 / N**2

    def sign_fact(rng, alter):
        worst = math.inf
        for _ in range(5000):
            x = rng.normal(size=int(rng.integers(1, 51)))
            s = np.sum(np.abs(x))
            worst = min(worst, (s - abs(np.sum(x)) - (0.1 * s if alter else 0.0)) / s)
        return worst >= -1e-12, worst

    def eig_sym():
        B, (a, b, c) = _sym2("s")
        gap2 = (a - b) ** 2 + 4 * c**2  # the squared gap from the characteristic equation
        return B.trace() ** 2 - gap2, 4 * B.det()

    def eig_num(rng):
        B = _sym2n(rng)
        lm, lp = np.linalg.eigvalsh(B)
        return (lp + lm) ** 2 - (lp - lm) ** 2, 4 * np.linalg.det(B), np.abs(B).sum() ** 2

    S = S_A1
    return [
        dict(name=S["one"], kind="identity", sym=one_sym, num=one_num),
        dict(name=S["charge"], kind="identity", sym=charge_sym, num=charge_num),
        dict(name=S["detsum"], kind="identity", sym=detsum_sym, num=detsum_num),
        dict(name=S["adj"], kind="identity", sym=adj_sym, num=adj_num),
        dict(name=S["rev"], kind="fact", fact=FACTS_10[1], num=rev_fact),
        dict(name=S["psd"], kind="fact", fact=FACTS_10[0], num=psd_fact),
        dict(name=S["trdet"], kind="identity", sym=trdet_sym, num=trdet_num),
        dict(name=S["detprod"], kind="identity", sym=detprod_sym, num=detprod_num),
        dict(name=S["mu"], kind="identity", sym=mu_sym, num=mu_num),
        dict(name=S["assembled"], kind="identity", sym=assembled_sym, num=assembled_num),
        dict(name=S["homog"], kind="identity", sym=homog_sym, num=homog_num),
        dict(name=S["toN"], kind="link",
             rests_on=[S["detsum"], S["adj"], S["rev"], S["psd"], S["trdet"], S["detprod"], S["mu"], S["assembled"],
                       S["homog"]],
             numerical_side="the search over random ensembles of N from 1 to 50 (C-8's, in the claim)"),
        dict(name=S["sign"], kind="fact", fact=FACTS_10[2], num=sign_fact),
        dict(name=S["eig"], kind="identity", sym=eig_sym, num=eig_num),
    ]


def steps_A2a():
    def s_sym():
        w, J, D = sp.symbols("omega J Delta", positive=True)
        s = sp.sqrt(w**2 * J**2 + D**2)
        return s - w * J, D**2 / (s + w * J)

    def s_num(rng):
        w, J, D = np.abs(rng.normal(size=3)) + 1e-3
        s = math.sqrt(w * w * J * J + D * D)
        return s - w * J, D * D / (s + w * J), s

    return [dict(name="(A2a) sqrt(w^2 J^2 + Delta^2) - w|J| = Delta^2 / (sqrt(w^2 J^2 + Delta^2) + w|J|)",
                 kind="identity", sym=s_sym, num=s_num),
            dict(name="(A2a) the energy above l_L is sigma >= sqrt(w^2 J^2 + Delta^2), by (A1)", kind="link",
                 rests_on=[], numerical_side="(A1)'s word: (A2a) reads NOT CLOSED unless (A1) reads PROVED")]


def steps_A2b():
    def orbit_sym():
        m, w, a, b = sp.symbols("m omega a b", positive=True)
        P, Q = sp.Matrix([a, 0, 0]), sp.Matrix([0, b, 0])
        E = m * w**2 / 2 * (P.dot(P) + Q.dot(Q))
        L = P.cross(m * w * Q)
        return E - w * sp.sqrt(L.dot(L)), m * w**2 / 2 * (a - b) ** 2

    def orbit_num(rng):
        m, w, a, b = np.abs(rng.normal(size=4)) + 0.05
        P, Q = np.array([a, 0, 0]), np.array([0, b, 0])
        E = m * w * w / 2 * (P @ P + Q @ Q)
        return E - w * np.linalg.norm(np.cross(P, m * w * Q)), m * w * w / 2 * (a - b) ** 2, E

    def tri_fact(rng, alter):
        worst = math.inf
        for _ in range(5000):
            Ls = rng.normal(size=(int(rng.integers(1, 30)), 3))
            s = np.sum(np.linalg.norm(Ls, axis=1))
            worst = min(worst, (s - abs(np.sum(Ls[:, 2])) - (0.1 * s if alter else 0.0)) / s)
        return worst >= -1e-12, worst

    def turn_sym():
        r, th, w, t = sp.symbols("r theta omega t", real=True)
        x = sp.Matrix([r * sp.cos(th + w * t), r * sp.sin(th + w * t), 0])
        x0 = sp.Matrix([r * sp.cos(th), r * sp.sin(th), 0])
        R = sp.Matrix([[sp.cos(w * t), -sp.sin(w * t), 0], [sp.sin(w * t), sp.cos(w * t), 0], [0, 0, 1]])
        return x * x.T, R * (x0 * x0.T) * R.T

    def turn_num(rng):
        r, th, w, t = rng.normal(size=4)
        x = np.array([r * math.cos(th + w * t), r * math.sin(th + w * t), 0.0])
        x0 = np.array([r * math.cos(th), r * math.sin(th), 0.0])
        c, s = math.cos(w * t), math.sin(w * t)
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        return np.outer(x, x), R @ np.outer(x0, x0) @ R.T, r * r

    def dbl_sym():
        r, th = sp.symbols("r theta", real=True)
        x1, x2 = r * sp.cos(th), r * sp.sin(th)
        return sp.Matrix([x1**2 - x2**2, 2 * x1 * x2]), sp.Matrix([r**2 * sp.cos(2 * th), r**2 * sp.sin(2 * th)])

    def dbl_num(rng):
        r, th = rng.normal(size=2)
        x = r * np.array([math.cos(th), math.sin(th)])
        return np.array([x[0] ** 2 - x[1] ** 2, 2 * x[0] * x[1]]), r * r * np.array([math.cos(2 * th), math.sin(2 * th)]), r * r

    def gap_sym():
        rs = sp.symbols("r1:4", positive=True)
        ts = sp.symbols("t1:4", real=True)
        X = sp.zeros(2, 2)
        for r, t in zip(rs, ts):
            x = sp.Matrix([r * sp.cos(t), r * sp.sin(t)])
            X += x * x.T / 3
        zr = sum(r**2 * sp.cos(2 * t) for r, t in zip(rs, ts)) / 3
        zi = sum(r**2 * sp.sin(2 * t) for r, t in zip(rs, ts)) / 3
        return (X[0, 0] - X[1, 1]) ** 2 + 4 * X[0, 1] ** 2, zr**2 + zi**2

    def gap_num(rng):
        n = int(rng.integers(1, 21))
        r, t = np.abs(rng.normal(size=n)) + 0.05, rng.uniform(0, 2 * math.pi, n)
        x = np.stack([r * np.cos(t), r * np.sin(t)], 1)
        X = x.T @ x / n
        lm, lp = np.linalg.eigvalsh(X)
        z = np.mean(r * r * np.exp(2j * t))
        return (lp - lm) ** 2, abs(z) ** 2, np.mean(r * r) ** 2

    def tr_sym():
        m, w, r = sp.symbols("m omega r", positive=True)
        t = sp.symbols("theta", real=True)
        x = sp.Matrix([r * sp.cos(t), r * sp.sin(t), 0])
        v = sp.Matrix([-w * r * sp.sin(t), w * r * sp.cos(t), 0])
        return x.dot(x), x.cross(m * v)[2] / (m * w)

    def tr_num(rng):
        m, w, r = np.abs(rng.normal(size=3)) + 0.1
        t = rng.uniform(0, 2 * math.pi)
        x = np.array([r * math.cos(t), r * math.sin(t), 0.0])
        v = np.array([-w * r * math.sin(t), w * r * math.cos(t), 0.0])
        return x @ x, np.cross(x, m * v)[2] / (m * w), r * r

    def dR_sym():
        c, sig = sp.symbols("c sigma", positive=True)
        lp, lm, lL = sig * (1 + c) / 2, sig * (1 - c) / 2, 0
        return 3 * (lp - lm) / (2 * sp.Abs(lL - (lp + lm) / 2)), 3 * c

    def dR_num(rng):
        c, sig = rng.uniform(0.01, 0.99), abs(rng.normal()) + 0.05
        lp, lm = sig * (1 + c) / 2, sig * (1 - c) / 2
        return 3 * (lp - lm) / (2 * abs(0 - (lp + lm) / 2)), 3 * c, 3.0

    def dM_sym():
        t, sig = sp.symbols("t sigma", positive=True)
        c = 1 / (1 + t)  # c_h in (0, 1)
        lp, lm, lL = sig * (1 + c) / 2, sig * (1 - c) / 2, 0
        return (lp - lm) / sp.Abs(lL - lm), 2 * c / (1 - c)

    def dM_num(rng):
        c, sig = rng.uniform(0.01, 0.9), abs(rng.normal()) + 0.05
        lp, lm = sig * (1 + c) / 2, sig * (1 - c) / 2
        v = 2 * c / (1 - c)
        return (lp - lm) / abs(0 - lm), v, v

    return [dict(name="(A2b) one orbit: E - w|L| = (m w^2 / 2)(a - b)^2", kind="identity", sym=orbit_sym, num=orbit_num,
                 scope="the identity verified on general symbols (one orbit)"),
            dict(name="(A2b) the sum: sum |L_k| >= |sum L_k . e_L|", kind="fact", fact=FACTS_10[2], num=tri_fact,
                 scope="rests on the triangle inequality, the fact section 10 names"),
            dict(name="(A2b) a circle turns rigidly: x x^T(t) = R(w t) x x^T(0) R(w t)^T", kind="identity",
                 sym=turn_sym, num=turn_num),
            dict(name="(A2b) per circle: (x1^2 - x2^2, 2 x1 x2) = r^2 (cos 2 theta, sin 2 theta)", kind="identity",
                 sym=dbl_sym, num=dbl_num),
            dict(name="(A2b) the in-plane gap of X_bar at N = 3: Delta^2 = |z|^2", kind="identity", sym=gap_sym,
                 num=gap_num, scope="a symbolic check at N = 3 (not the general statement); numerically at N from 1 to 20"),
            dict(name="(A2b) the in-plane gap of X_bar for any N: Delta^2 = |z|^2", kind="link",
                 rests_on=["(A2b) per circle: (x1^2 - x2^2, 2 x1 x2) = r^2 (cos 2 theta, sin 2 theta)"],
                 numerical_side="the N = 3 check above and the sampled sets of C-11 (1e6 circles)",
                 scope="the per-circle identity (general symbols) and the linearity of the average"),
            dict(name="(A2b) per circle of one sense: |x|^2 = L . e_L / m w, so tr X_bar = J_par / m w", kind="identity",
                 sym=tr_sym, num=tr_num, scope="general symbols, one circle; the average is linear"),
            dict(name="(A2b) d_R of X_bar about e_L from (F4) with l_L = 0: 3 c_h", kind="identity", sym=dR_sym,
                 num=dR_num),
            dict(name="(A2b) d_M of X_bar about e_L from (F4) with l_L = 0: 2 c_h / (1 - c_h)", kind="identity",
                 sym=dM_sym, num=dM_num)]


# ============================================================================ the sampler
def haar_axis(rng):
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)


def bound_ratio(P, Q, eL, m=1.0, w=1.0, charge="par", factor=1.0):
    """w |J| / (2 sqrt det) with det the determinant of the projection of A_bar on the plane orthogonal to eL;
    charge 'mag' (the failing input of C-8) reads J_mag; factor scales the tensor (a toy outside the class)"""
    A = factor * ens_A(P, Q, m, w)
    e1, e2 = ORB.plane_basis(eL)
    E = np.stack([e1, e2], 1)
    B = E.T @ A @ E
    det = max(float(np.linalg.det(B)), 0.0)
    if charge == "par":
        J = abs(ens_J(P, Q, eL, m, w))
    else:
        J = float(m * w * np.mean(np.linalg.norm(np.cross(P, Q), axis=1)))
    if det == 0.0:
        return math.inf if J > 0 else 0.0
    return w * J / (2 * math.sqrt(det))


def search_bound(seed, n_ens, n_max, m=1.0, w=1.0, charge="par", factor=1.0):
    """C-8's search: n_ens random ensembles, N uniform in 1..n_max, P, Q standard normal, eL from the Haar measure"""
    rng = np.random.default_rng(seed)
    worst, worst_case, n_orb = 0.0, None, 0
    for _ in range(n_ens):
        N = int(rng.integers(1, n_max + 1))
        P, Q = rng.normal(size=(N, 3)), rng.normal(size=(N, 3))
        eL = haar_axis(rng)
        n_orb += N
        r = bound_ratio(P, Q, eL, m, w, charge, factor)
        if r > worst:
            worst, worst_case = r, dict(N=N, P=P.tolist(), Q=Q.tolist(), eL=eL.tolist())
    return dict(max_ratio=worst, n_ens=n_ens, n_orbit_tensors=n_orb, worst_case=worst_case)


def attaining_ensemble(ratio, sizes, phases, m=1.0, w=1.0, eL=EL):
    """the ensemble the proof names: ellipses in planes orthogonal to eL, one shape (Delta/sigma = ratio of each
    projected tensor), one sense, sizes s_k and orbital phases phi_k"""
    a2, b2 = 1 + ratio, 1 - ratio  # (a^2 - b^2)/(a^2 + b^2) = ratio
    a, b = math.sqrt(a2), math.sqrt(b2)
    e1, e2 = ORB.plane_basis(eL)
    sizes, phases = np.asarray(sizes, float), np.asarray(phases, float)
    P = sizes[:, None] * (a * np.cos(phases)[:, None] * e1 + b * np.sin(phases)[:, None] * e2)
    Q = sizes[:, None] * (-a * np.sin(phases)[:, None] * e1 + b * np.cos(phases)[:, None] * e2)
    return P, Q


def sample_attaining(ratio, seed, n, m=1.0, w=1.0, n_se=5.0):
    """equality of (A1) by sampling: n entities with sizes s_k uniform on [0.5, 1.5] and phases uniform; the ratio
    w|J| / 2 sqrt(det) of the sample, and the sample's in-plane entries against the population means within n_se
    standard errors"""
    rng = np.random.default_rng(seed)
    s = rng.uniform(0.5, 1.5, n)
    ph = rng.uniform(0, 2 * math.pi, n)
    P, Q = attaining_ensemble(ratio, s, ph, m, w)
    r = bound_ratio(P, Q, EL, m, w)
    # population: E[s^2] = 13/12; A_11 = (m w^2/2) E[s^2] a^2, A_22 = ... b^2 (e1, e2 of plane_basis(EL))
    e1, e2 = ORB.plane_basis(EL)
    a2, b2 = 1 + ratio, 1 - ratio
    per = m * w * w / 2 * s**2
    x11, x22 = per * a2, per * b2
    mean_pop = (m * w * w / 2 * 13 / 12 * a2, m * w * w / 2 * 13 / 12 * b2)
    se = (np.std(x11) / math.sqrt(n), np.std(x22) / math.sqrt(n))
    A = ens_A(P, Q, m, w)
    got = (float(e1 @ A @ e1), float(e2 @ A @ e2))
    z = [abs(g - p) / s_ for g, p, s_ in zip(got, mean_pop, se)]
    return dict(ratio=ratio, bound_ratio=r, eq_dev=abs(r - 1), entries=got, population=mean_pop, z=z,
                within=bool(max(z) <= n_se))


# ============================================================================ the instrument
class Instrument:
    """SLSQP over scaled variables y (the orbits P = s * y), equality constraints given as relative residuals, a start
    kept only when its largest constraint residual is at most res_bar; the count discarded is returned"""

    def __init__(self, fun, jac, cons, n, res_bar=1e-12, maxiter=2000, analytic=False):
        """analytic=False (the run): SLSQP's own finite-difference gradients, as the plan-time instrument (P14, P15);
        the analytic gradients are kept for comparison only"""
        self.fun, self.n = fun, n
        self.jac = jac if analytic else None
        self.cons = cons if analytic else [dict(type=c["type"], fun=c["fun"]) for c in cons]
        self.res_bar, self.maxiter = res_bar, maxiter

    def residual(self, y):
        return max(float(np.max(np.abs(np.atleast_1d(c["fun"](y))))) for c in self.cons) if self.cons else 0.0

    def run(self, starts):
        out = []
        for y0 in starts:
            res = minimize(self.fun, y0, jac=self.jac, method="SLSQP", constraints=self.cons,
                           options=dict(ftol=1e-15, maxiter=self.maxiter))
            rr = self.residual(res.x)
            out.append(dict(y=res.x, f=float(self.fun(res.x)), residual=rr, kept=bool(rr <= self.res_bar),
                            nit=int(res.nit), success=bool(res.success)))
        return out


def _unpack(y, N):
    return y[:3 * N].reshape(N, 3), y[3 * N:].reshape(N, 3)


def class_problem(N, held=False, eigvec=True, weights=None, scaled=True, J=1.0, c=1.0):
    """the class's selection in the scaled variables (m = w = 1, eL = e3): the in-plane components scaled by sqrt(J),
    the components along eL by sqrt(c) when the order is held (by sqrt(J) otherwise). Objective: <E>/J with nothing
    held, sigma/J with l_L held (the same selection: <E> = c + sigma on the feasible set). weights (the toys only):
    per-entity weights on the energy. scaled=False (a failing input of C-10): the raw variables."""
    w8 = np.ones(N) if weights is None else np.asarray(weights, float)
    sJ = math.sqrt(J) if scaled else 1.0
    sL = (math.sqrt(c) if held else math.sqrt(J)) if scaled else 1.0
    sc = np.tile(np.array([sJ, sJ, sL]), 2 * N)
    ofs = 1.0 / J if scaled else 1.0

    def split_y(y):
        return _unpack(y * sc, N)

    def fun(y):
        P, Q = split_y(y)
        if held:
            e = np.sum(w8[:, None] * (P[:, :2] ** 2 + Q[:, :2] ** 2)) / (2 * N)
        else:
            e = np.sum(w8[:, None] * (P**2 + Q**2)) / (2 * N)
        return e * (1.0 / J if scaled else 1.0)

    def jac(y):
        P, Q = split_y(y)
        gP, gQ = w8[:, None] * P / N, w8[:, None] * Q / N
        if held:
            gP[:, 2] = 0.0
            gQ[:, 2] = 0.0
        g = np.r_[gP.ravel(), gQ.ravel()] * sc
        return g * (1.0 / J if scaled else 1.0)

    def charge(y):
        P, Q = split_y(y)
        return np.mean(P[:, 0] * Q[:, 1] - P[:, 1] * Q[:, 0])

    def c_charge(y):
        return np.array([charge(y) / J - 1.0])

    def j_charge(y):
        P, Q = split_y(y)
        gP = np.zeros((N, 3))
        gQ = np.zeros((N, 3))
        gP[:, 0], gP[:, 1] = Q[:, 1], -Q[:, 0]
        gQ[:, 0], gQ[:, 1] = -P[:, 1], P[:, 0]
        return (np.r_[gP.ravel(), gQ.ravel()] * sc / (N * J))[None, :]

    cons = [dict(type="eq", fun=c_charge, jac=j_charge)]
    if held:
        def c_lam(y):
            P, Q = split_y(y)
            return np.array([np.sum(P[:, 2] ** 2 + Q[:, 2] ** 2) / (2 * N) / c - 1.0])

        def j_lam(y):
            P, Q = split_y(y)
            gP = np.zeros((N, 3))
            gQ = np.zeros((N, 3))
            gP[:, 2], gQ[:, 2] = P[:, 2] / N, Q[:, 2] / N
            return (np.r_[gP.ravel(), gQ.ravel()] * sc / c)[None, :]

        cons.append(dict(type="eq", fun=c_lam, jac=j_lam))
        if eigvec:
            den = math.sqrt(c * J)

            def c_off(y):
                P, Q = split_y(y)
                return np.array([np.sum(P[:, 2] * P[:, 0] + Q[:, 2] * Q[:, 0]),
                                 np.sum(P[:, 2] * P[:, 1] + Q[:, 2] * Q[:, 1])]) / (2 * N) / den

            def j_off(y):
                P, Q = split_y(y)
                rows = []
                for i in (0, 1):
                    gP = np.zeros((N, 3))
                    gQ = np.zeros((N, 3))
                    gP[:, 2], gP[:, i] = P[:, i], P[:, 2]
                    gQ[:, 2], gQ[:, i] = Q[:, i], Q[:, 2]
                    rows.append(np.r_[gP.ravel(), gQ.ravel()] * sc / (2 * N) / den)
                return np.array(rows)

            cons.append(dict(type="eq", fun=c_off, jac=j_off))
    return dict(fun=fun, jac=jac, cons=cons, split_y=split_y, sc=sc, N=N, held=held, J=J, c=c, ofs=ofs)


def target_toy(N, J, c, phases=(0.0, math.pi / 4, math.pi / 2, 3 * math.pi / 4), miss=0.0):
    """C-10's held toy (outside the class): the energy is the squared distance of the orbits to a target ensemble,
    four lines along eL (h^2 = 4c) and four circles of one sense in the plane (r^2 = 2J(1 + miss)) at the phases given;
    its least value is 0 where the target meets the constraints"""
    if N != 2 * len(phases):
        raise CodeFault("target_toy: N must be twice the number of circles")
    k = len(phases)
    h = math.sqrt(4 * c * N / (2 * k)) if k else 0.0
    r = math.sqrt(2 * J * (1 + miss) * N / (2 * k))
    Pt, Qt = np.zeros((N, 3)), np.zeros((N, 3))
    Pt[:k, 2] = h
    for i, t in enumerate(phases):
        Pt[k + i] = r * np.array([math.cos(t), math.sin(t), 0.0])
        Qt[k + i] = r * np.array([-math.sin(t), math.cos(t), 0.0])
    return Pt, Qt


def target_problem(N, J, c, Pt, Qt):
    base = class_problem(N, held=True, eigvec=True, J=J, c=c)
    split_y = base["split_y"]
    sc = base["sc"]
    yt = np.r_[Pt.ravel(), Qt.ravel()] / sc

    def fun(y):
        """the squared distance to the target in the instrument's own (scaled) variables, per entity"""
        return float(np.sum((y - yt) ** 2) / N)

    def jac(y):
        return 2 * (y - yt) / N

    return dict(base, fun=fun, jac=jac, yt=yt, split_y=split_y)


def run_selection(prob, rng, n_starts, res_bar=1e-12, maxiter=2000):
    inst = Instrument(prob["fun"], prob["jac"], prob["cons"], 6 * prob["N"], res_bar, maxiter)
    starts = [rng.normal(size=6 * prob["N"]) for _ in range(n_starts)]
    return inst.run(starts)


def _finite_all(*xs):
    return all(math.isfinite(float(x)) for x in xs)


def classify_start(prob, r, eta_bar=1e-12, w=1.0, source="free", res_bar=1e-12):
    """C-10's three ranges of the energy excess, for a start of the class: eta, the split bar, the refutation path.
    A candidate (eta below -eta_bar, (A1)'s ratio above 1 + 1e-12, or a met start whose split exceeds its bar) is
    evaluated at 50 digits against every part (eval_parts_50); not confirmed, it is discarded and counted. A start
    with a value not finite is discarded and counted."""
    P, Q = prob["split_y"](r["y"])
    rec = dict(residual=r["residual"], kept=r["kept"], source=source)
    try:
        J = ens_J(P, Q)
        sig = in_plane_trace(P, Q)
        eta = (sig - w * abs(J)) / (w * abs(J))
        A = ens_A(P, Q)
        s = splits(A, EL)
        ratio = bound_ratio(P, Q, EL)
        if not _finite_all(J, sig, eta, s["Delta"], s["lL"], ratio, r["residual"]):
            raise FloatingPointError
    except (FloatingPointError, ZeroDivisionError, ValueError):
        rec["reads"] = "discarded (a value not finite)"
        return ORB.finite_or_none(rec)
    rec.update(eta=eta, Delta_over_sigma=s["Delta"] / sig, lL=s["lL"], lL_over_J=s["lL"] / abs(J), J=J,
               off_diag=s["off_diag"], eig_residual=s["eig_residual"], A1_ratio=ratio)
    if not r["kept"]:
        rec["reads"] = "discarded (residual)"
        return rec
    candidate = False
    if eta > eta_bar:
        rec["reads"] = "not met (discarded, eta above the bar)"
    elif eta >= -eta_bar:
        lim = 10 * math.sqrt(2 * max(eta, 1e-16))
        rec["split_bar"] = lim
        rec["split_ok"] = bool(s["Delta"] / sig <= lim)
        rec["reads"] = "met"
        candidate = not rec["split_ok"]
    else:
        rec["reads"] = "refutation path"
        candidate = True
    if ratio > 1 + 1e-12:
        candidate = True
    if candidate:
        ev = eval_parts_50(P, Q, EL, source, eigvec_ok=bool(source != "held_noeig"), eta_bar=eta_bar)
        rec["check_50"] = ev
        rec["counterexample"] = bool(ev["confirmed"])
        if ev["confirmed"]:
            rec["case"] = dict(P=np.asarray(P).tolist(), Q=np.asarray(Q).tolist())
        elif rec["reads"] == "refutation path":
            rec["reads"] = "discarded (refutation path not confirmed at 50 digits)"
        elif rec["reads"] == "met" and not rec["split_ok"]:
            rec["reads"] = "discarded (split above its bar, not confirmed at 50 digits)"
    return rec


A_STEP_REFUTED = dict(
    A1="(A1): w |J_par| <= 2 sqrt(det) of the in-plane block (the sum of the entities' bounds)",
    A2a="(A2a): the least energy l_L + w |J_par| at zero split, from (A1)",
    A2b="(A2b): E_k >= w |L_k| and the triangle inequality (the least energy w |J_par| with nothing held)")


def eval_parts_50(P, Q, eL, source, eigvec_ok=True, eta_bar=1e-12, rel=mp.mpf(10) ** -30, w=1):
    """a member of the class evaluated at 50 digits against the statement of every part as section 3 words it, each
    part within its own scope: (A1) every member; (A2a) every member (with nothing held: <E> >= w|J_par|; under the
    eigenvector constraint: <E> >= l_L + w|J_par|; at least energy: the split within its bar); (A2b) the members
    with nothing held (C-8's ensembles and the selection with nothing held): <E> >= w|J_par|"""
    with mp.workdps(50):
        Pm = [[mp.mpf(float(v)) for v in row] for row in np.asarray(P)]
        Qm = [[mp.mpf(float(v)) for v in row] for row in np.asarray(Q)]
        e = [mp.mpf(float(v)) for v in eL]
        nrm = mp.sqrt(sum(x * x for x in e))
        e = [x / nrm for x in e]
        t = [mp.mpf(1), mp.mpf(0), mp.mpf(0)] if abs(e[0]) < 0.9 else [mp.mpf(0), mp.mpf(1), mp.mpf(0)]
        d = sum(a * b for a, b in zip(t, e))
        e1 = [a - d * b for a, b in zip(t, e)]
        n1 = mp.sqrt(sum(x * x for x in e1))
        e1 = [x / n1 for x in e1]
        e2 = [e[1] * e1[2] - e[2] * e1[1], e[2] * e1[0] - e[0] * e1[2], e[0] * e1[1] - e[1] * e1[0]]
        N = len(Pm)

        def dot(a, b):
            return sum(x * y for x, y in zip(a, b))
        B = [[mp.mpf(0)] * 2 for _ in range(2)]
        E, lL, J = mp.mpf(0), mp.mpf(0), mp.mpf(0)
        for p, q in zip(Pm, Qm):
            pp, qq = [dot(p, u) for u in (e1, e2)], [dot(q, u) for u in (e1, e2)]
            for i in range(2):
                for j in range(2):
                    B[i][j] += (pp[i] * pp[j] + qq[i] * qq[j]) / (2 * N)
            E += (dot(p, p) + dot(q, q)) / (2 * N)
            lL += (dot(p, e) ** 2 + dot(q, e) ** 2) / (2 * N)
            cr = [p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0]]
            J += dot(cr, e) / N
        det = B[0][0] * B[1][1] - B[0][1] ** 2
        sig = B[0][0] + B[1][1]
        D = mp.sqrt((B[0][0] - B[1][1]) ** 2 + 4 * B[0][1] ** 2)
        wJ = w * abs(J)
        out = dict(source=source, E=mp.nstr(E, 30), lL=mp.nstr(lL, 30), J=mp.nstr(J, 30), sigma=mp.nstr(sig, 30),
                   det=mp.nstr(det, 30), Delta=mp.nstr(D, 30))
        v = {}
        bound = 2 * mp.sqrt(det) if det > 0 else mp.mpf(0)
        v["A1"] = bool(wJ - bound > rel * max(bound, wJ))
        # section 3 puts the held run without the eigenvector constraint outside (A2a)'s reading ("printed beside
        # the constrained one ... as outside the reading"): that run tests (A1) only
        a2a = bool(source != "held_noeig" and wJ - E > rel * wJ)
        if eigvec_ok and source != "held_noeig":
            a2a = a2a or bool(wJ - sig > rel * wJ)
        eta = (sig - wJ) / wJ if wJ > 0 else mp.mpf(0)
        if abs(eta) <= eta_bar and sig > 0 and source != "held_noeig":
            lim = 10 * mp.sqrt(2 * max(eta, mp.mpf(10) ** -16))
            out["split_check"] = dict(eta=mp.nstr(eta, 20), Delta_over_sigma=mp.nstr(D / sig, 20), bar=mp.nstr(lim, 20))
            a2a = a2a or bool(D / sig > lim)
        v["A2a"] = a2a
        v["A2b"] = bool(source in ("C-8", "free") and wJ - E > rel * wJ)
        out["violates"] = v
        out["refuted_step"] = {k: A_STEP_REFUTED[k] for k, x in v.items() if x}
        out["confirmed"] = bool(any(v.values()))
        return out


# ============================================================================ T-inst on the least-energy sets
def circles(radii, phases, sense=None, eL=EL):
    """circles in planes orthogonal to eL: x_k(t) = r_k (cos(theta_k + s_k w t) e1 + sin(...) e2)"""
    e1, e2 = ORB.plane_basis(eL)
    r, th = np.asarray(radii, float), np.asarray(phases, float)
    s = np.ones_like(r) if sense is None else np.asarray(sense, float)
    P = r[:, None] * (np.cos(th)[:, None] * e1 + np.sin(th)[:, None] * e2)
    Q = r[:, None] * s[:, None] * (-np.sin(th)[:, None] * e1 + np.cos(th)[:, None] * e2)
    return P, Q


def coherence(radii, phases):
    r2 = np.asarray(radii, float) ** 2
    return float(abs(np.sum(r2 * np.exp(2j * np.asarray(phases)))) / np.sum(r2))


def turning_dev(P, Q, w=1.0, n_times=64, eL=EL):
    """the largest |X_bar(t) - R(w t) X_bar(0) R(w t)^T| over n_times times of a period, relative to |X_bar(0)|"""
    X0 = ens_X(P, Q, 0.0, w)
    dev = 0.0
    for i in range(n_times):
        t = 2 * math.pi * i / (n_times * w)
        R = ORB.rot(eL, w * t)
        dev = max(dev, float(np.max(np.abs(ens_X(P, Q, t, w) - R @ X0 @ R.T))))
    return dev / max(float(np.max(np.abs(X0))), 1e-300)


def circles_closed(ch):
    """two circles of equal radius at the phases 0 and phi with |cos phi| = c_h"""
    phi = math.acos(ch)
    return circles((1.0, 1.0), (0.0, phi))


def circles_sampled(ch, rng, n):
    """n circles, radii uniform on [0.5, 1.5]; a fraction ch at the phase 0, the rest at uniform phases: the
    population coherence is ch"""
    r = rng.uniform(0.5, 1.5, n)
    th = np.where(rng.uniform(size=n) < ch, 0.0, rng.uniform(0, 2 * math.pi, n))
    return r, th


def ch_population_check(ch, r, th, n_se=5.0):
    """the sampled coherence against ch within n_se standard errors (the estimator's spread from the sample)"""
    r2 = r**2
    z = r2 * np.exp(2j * th)
    mz, mr = np.mean(z), np.mean(r2)
    est = abs(mz) / mr
    n = len(r)
    se = math.sqrt(np.var(z.real) / n + np.var(z.imag) / n + (ch**2) * np.var(r2) / n) / mr
    return dict(est=float(est), se=float(se), within=bool(abs(est - ch) <= n_se * se + 1e-15))


# ============================================================================ the remarks (C-17)
def exact_mean_std(x):
    """the mean and the standard deviation of a sample with exact (compensated) summation, so that the round-off of
    the sum, which grows with the sample's length, is not read as a sampling difference"""
    x = np.ascontiguousarray(np.asarray(x, float))
    n = len(x)
    m = math.fsum(x) / n
    d = x - m
    return m, math.sqrt(math.fsum(d * d) / n)


def sample_types(types, n, rng, spread=False):
    """n entities: each draws a type (P, Q, weight of the + sense) by the types' probabilities, a sense (+ with the
    type's probability), an orbital phase uniform (which leaves its A_k unchanged), and, where spread, a uniform turn
    of its orbit about e_L"""
    probs = np.array([t["prob"] for t in types], float)
    k = rng.choice(len(types), size=n, p=probs / probs.sum())
    P0 = np.array([t["P"] for t in types], float)[k]
    Q0 = np.array([t["Q"] for t in types], float)[k]
    pplus = np.array([t["pplus"] for t in types], float)[k]
    sg = np.where(rng.uniform(size=n) < pplus, 1.0, -1.0)
    ph = rng.uniform(0, 2 * math.pi, n)
    c, s_ = np.cos(ph)[:, None], np.sin(ph)[:, None]
    P = P0 * c + Q0 * s_
    Q = (-P0 * s_ + Q0 * c) * sg[:, None]
    if spread:
        al = rng.uniform(0, 2 * math.pi, n)
        ca, sa = np.cos(al), np.sin(al)
        P = np.stack([ca * P[:, 0] - sa * P[:, 1], sa * P[:, 0] + ca * P[:, 1], P[:, 2]], 1)
        Q = np.stack([ca * Q[:, 0] - sa * Q[:, 1], sa * Q[:, 0] + ca * Q[:, 1], Q[:, 2]], 1)
    return P, Q


def closed_types(types, spread=False):
    """the population A_bar and J_par of a type mixture (m = w = 1, eL = e3)"""
    probs = np.array([t["prob"] for t in types], float)
    probs = probs / probs.sum()
    A = np.zeros((3, 3))
    J = 0.0
    for t, p in zip(types, probs):
        Pv, Qv = np.array(t["P"], float), np.array(t["Q"], float)
        At = (np.outer(Pv, Pv) + np.outer(Qv, Qv)) / 2
        if spread:
            At = np.diag([(At[0, 0] + At[1, 1]) / 2, (At[0, 0] + At[1, 1]) / 2, At[2, 2]])
        A += p * At
        J += p * (2 * t["pplus"] - 1) * float(np.cross(Pv, Qv)[2])
    return A, J


def remarks(P=PLAN_A):
    """(R1): for each fixing (each entity's energy; each |L_k| at its least energy; each a_k, b_k), two ensembles at
    J_par = J with different splits, in closed form and by sampling within n_se standard errors, both tensors of the
    sampled members printed; (R2): free-knob families Delta = J^p read by C-12 on their closed forms"""
    J = P["c17"]["J"]
    rng = np.random.default_rng(P["c17"]["seed"])
    n = P["c17"]["n_samp"]
    nse = P["c17"]["n_se"]
    a_e, b_e = math.sqrt(1.6), math.sqrt(0.4)   # energy (a^2 + b^2)/2 = 1, as the circle of radius 1
    a3, b3 = 1.2, 0.5
    fixings = {
        "each entity's energy": [
            ("circles", [dict(P=(1, 0, 0), Q=(0, 1, 0), prob=1, pplus=(1 + J) / 2)], False),
            ("ellipses", [dict(P=(a_e, 0, 0), Q=(0, b_e, 0), prob=1, pplus=(1 + J / (a_e * b_e)) / 2)], False)],
        "each entity's |L_k| at its least energy": [
            ("planes orthogonal to e_L", [dict(P=(1, 0, 0), Q=(0, 1, 0), prob=1, pplus=(1 + J) / 2)], False),
            ("half in planes containing e_L", [dict(P=(1, 0, 0), Q=(0, 1, 0), prob=1, pplus=(1 + 2 * J) / 2),
                                               dict(P=(1, 0, 0), Q=(0, 0, 1), prob=1, pplus=0.5)], False)],
        "each entity's a_k, b_k": [
            ("long axes aligned", [dict(P=(a3, 0, 0), Q=(0, b3, 0), prob=1, pplus=(1 + J / (a3 * b3)) / 2)], False),
            ("long axes spread in the plane", [dict(P=(a3, 0, 0), Q=(0, b3, 0), prob=1, pplus=(1 + J / (a3 * b3)) / 2)],
             True)],
    }
    out = dict(R1={})
    met = True
    for fx, ens in fixings.items():
        rows = []
        for name, types, spread in ens:
            Ac, Jc = closed_types(types, spread)
            Ps, Qs = sample_types(types, n, rng, spread)
            perJ = np.cross(Ps, Qs)[:, 2]
            Js, sdJ = exact_mean_std(perJ)
            seJ = sdJ / math.sqrt(n)
            perA = (np.einsum("ni,nj->nij", Ps, Ps) + np.einsum("ni,nj->nij", Qs, Qs)) / 2
            # the sampled averages by exact summation: the round-off of an axis-0 sum grows with n and is no
            # sampling difference
            As, sdA = np.zeros((3, 3)), np.zeros((3, 3))
            for i in range(3):
                for j in range(3):
                    As[i, j], sdA[i, j] = exact_mean_std(perA[:, i, j])
            # an entry constant over the entities has no spread: its round-off sets the floor of the error
            se0 = sdA / math.sqrt(n)
            fl = 1e-12 * np.maximum(np.abs(Ac), 1.0)
            seA = np.maximum(se0, fl)
            zA = float(np.max(np.abs(As - Ac) / seA))
            floor_used = [dict(entry=[int(i), int(j)], floor=float(fl[i, j]), standard_error=float(se0[i, j]),
                               difference=float(abs(As - Ac)[i, j])) for i in range(3) for j in range(i, 3)
                          if se0[i, j] < fl[i, j]]
            sc = splits(Ac, EL)
            within = bool(abs(Js - Jc) <= nse * seJ and zA <= nse)
            met = met and within and abs(Jc - J) <= 1e-15
            rows.append(dict(ensemble=name, J_closed=Jc, Delta_closed=sc["Delta"], dM_closed=sc["dM"], J_sampled=Js,
                             z_J=abs(Js - Jc) / max(seJ, 1e-300), z_A_max=zA, within=within, floor_used=floor_used,
                             member=both_tensors(Ps, Qs, EL)))
        differ = bool(abs(rows[0]["Delta_closed"] - rows[1]["Delta_closed"]) > 1e-3)
        met = met and differ
        out["R1"][fx] = dict(ensembles=rows, same_charge=bool(abs(rows[0]["J_closed"] - rows[1]["J_closed"]) <= 1e-15),
                             splits_differ=differ)
    Js_ = sp.symbols("J", positive=True)
    fam = []
    for p in P["c17"]["p"]:
        er = ORB.exponent_rule(Js_ ** sp.nsimplify(p), Js_, target=sp.nsimplify(p))
        fam.append(dict(p=str(p), reads=er["reads_target"], power=er["power"], slope=er["slope"]))
        met = met and er["reads_target"]
    out["R2"] = fam
    out["R2_untied"] = dict(note="two parameters not tied: at one charge the split ranges over a set (no law)")
    out["met"] = bool(met)
    return out


# ============================================================================ the parts
def part_claim(P=PLAN_A, checks=None, log=print, steps=None):
    """(A1), (A2a), (A2b): the steps, the searches, the attaining sets, the members printed; the words come from the
    driver's word function (steps and P["weights"]: the selftest only, step lists of its own and a weighted energy
    outside the class)"""
    m, w = P["m"], P["w"]
    steps = steps or dict(A1=steps_A1, A2a=steps_A2a, A2b=steps_A2b)
    wts = P.get("weights")
    out = {}
    log("claim: the steps of (A1)")
    out["A1_steps"] = check_steps(steps["A1"]())
    log("claim: (A1) the search")
    srch = search_bound(P["c8"]["seed"], P["c8"]["n_ens"], P["c8"]["n_max"], m, w)
    flag = bool(srch["max_ratio"] > 1 + P["c8"]["bar"])
    out["A1_search"] = dict(max_ratio=srch["max_ratio"], bar=1 + P["c8"]["bar"], n_ens=srch["n_ens"],
                            n_orbit_tensors=srch["n_orbit_tensors"], flagged=flag)
    cx = []  # every confirmed counterexample, whatever found it
    discarded_unconfirmed = dict(search=0, free=0, held_eig=0, held_noeig=0)
    if flag:
        wc = srch["worst_case"]
        ev = eval_parts_50(np.array(wc["P"]), np.array(wc["Q"]), wc["eL"], "C-8")
        out["A1_search"]["check_50"] = ev
        if ev["confirmed"]:
            cx.append(dict(source="C-8", J=None, violates=ev["violates"], refuted_step=ev["refuted_step"], check_50=ev,
                           case=wc))
        else:
            discarded_unconfirmed["search"] += 1
    log("claim: (A1) equality")
    eq = []
    for ratio in P["c8_eq"]["ratios"]:
        Pc, Qc = attaining_ensemble(ratio, (1.0, 0.7, 1.3), (0.0, 1.1, 2.3), m, w)
        closed = bound_ratio(Pc, Qc, EL, m, w)
        eq.append(dict(ratio=ratio, closed_ratio=closed, closed_ok=bool(abs(closed - 1) <= P["c8_eq"]["eq_bar"]),
                       member=both_tensors(Pc, Qc, EL, m, w)))
    rng_eq = np.random.default_rng(P["c8_eq"]["seed"])
    for e in eq:
        sub = int(rng_eq.integers(0, 2**31 - 1))
        smp = sample_attaining(e["ratio"], sub, P["c8_eq"]["n_samp"], m, w, P["c8_eq"]["n_se"])
        e["sampled"] = smp
        e["sampled_ok"] = bool(smp["eq_dev"] <= P["c8_eq"]["eq_bar"] and smp["within"])
    out["A1_equality"] = eq
    out["A1_equality_ok"] = bool(all(e["closed_ok"] and e["sampled_ok"] for e in eq))
    # (A2a)
    log("claim: the steps of (A2a)")
    out["A2a_steps"] = check_steps(steps["A2a"]())
    c10 = P["c10"]
    rng = np.random.default_rng(c10["seed"])

    def summarize(recs, source, J):
        n_unconf = sum(1 for f in recs if "not confirmed" in f["reads"])
        discarded_unconfirmed[source] += n_unconf
        for f in recs:
            if f.get("counterexample"):
                cx.append(dict(source=source, J=J, violates=f["check_50"]["violates"],
                               refuted_step=f["check_50"]["refuted_step"], check_50=f["check_50"], case=f.get("case")))
        return dict(n_discarded=sum(1 for f in recs if f["reads"].startswith("discarded")),
                    n_discarded_unconfirmed=n_unconf,
                    n_discarded_nonfinite=sum(1 for f in recs if "not finite" in f["reads"]),
                    n_met=sum(1 for f in recs if f["reads"] == "met"),
                    n_not_met=sum(1 for f in recs if f["reads"].startswith("not met")),
                    n_refutation_path=sum(1 for f in recs if f["reads"] == "refutation path"),
                    n_counterexamples=sum(1 for f in recs if f.get("counterexample")))

    log("claim: the selection with nothing held (J = 1)")
    prob = class_problem(c10["N"], held=False, J=c10["J_free"], weights=wts)
    runs = run_selection(prob, rng, c10["n_starts"], c10["res_bar"], c10["maxiter"])
    free = []
    for r_ in runs:
        rec = ORB.finite_or_none(dict(classify_start(prob, r_, c10["eta_bar"], w, source="free"), E_over_J=r_["f"]))
        if "not finite" not in rec["reads"]:
            Pk, Qk = prob["split_y"](r_["y"])
            rec["member"] = both_tensors(Pk, Qk, EL, m, w)
            rec["turning_dev"] = turning_dev(Pk, Qk, w)
            r2 = np.sum(Pk[:, :2] ** 2, 1)
            rec["c_h"] = coherence(np.sqrt(r2), np.arctan2(Pk[:, 1], Pk[:, 0])) if np.all(r2 > 0) else None
            rec["orbits"] = dict(P=Pk.tolist(), Q=Qk.tolist())
        free.append(rec)
    out["A2_free"] = dict(J=c10["J_free"], starts=free, **summarize(free, "free", c10["J_free"]))
    log("claim: the selection with the long-axis order held")
    held = []
    for eig in (True, False):
        src = "held_eig" if eig else "held_noeig"
        for J in c10["held_J"]:
            prob = class_problem(c10["N"], held=True, eigvec=eig, J=J, c=c10["held_c"], weights=wts)
            runs = run_selection(prob, rng, c10["n_starts"], c10["res_bar"], c10["maxiter"])
            recs = []
            for r_ in runs:
                rec = classify_start(prob, r_, c10["eta_bar"], w, source=src)
                if "not finite" not in rec["reads"]:
                    rec["lL_held_dev"] = abs(rec["lL"] / c10["held_c"] - 1)
                    Pk, Qk = prob["split_y"](r_["y"])
                    rec["member"] = both_tensors(Pk, Qk, EL, m, w)
                recs.append(rec)
            offs = [max(abs(x) for x in f["off_diag"]) for f in recs if "off_diag" in f]
            held.append(dict(J=J, eigvec=eig, starts=recs, largest_off_diag=max(offs) if offs else None,
                             **summarize(recs, src, J)))
    out["A2_held"] = held
    out["counterexamples"] = cx
    out["discarded_unconfirmed"] = discarded_unconfirmed
    out["C10_in_part"] = dict(
        charges=[dict(J=c10["J_free"], held=False, n_met=out["A2_free"]["n_met"])]
        + [dict(J=h["J"], held=True, n_met=h["n_met"]) for h in held if h["eigvec"]],
        met=bool(out["A2_free"]["n_met"] >= 1 and all(h["n_met"] >= 1 for h in held if h["eigvec"])),
        note=("'if no start at a charge is met, C-10 fails at that charge' (the selection with nothing held and the "
              "held selection under the eigenvector constraint; the selection without it is outside the reading)"))
    # (A2a) closed form and sampled least-energy sets: circles of one sense orthogonal to eL (+ lines along eL)
    log("claim: (A2a) and (A2b) attained")
    att = []
    rng_s = np.random.default_rng(P["c11"]["seed"])
    for ch in P["c11"]["ch"]:
        Pc, Qc = circles_closed(ch)
        Jc = ens_J(Pc, Qc)
        Ec = float(np.trace(ens_A(Pc, Qc)))
        r_, th = circles_sampled(ch, rng_s, P["c11"]["n_samp"])
        Ps, Qs = circles(r_, th)
        Js = ens_J(Ps, Qs)
        Es = float(np.trace(ens_A(Ps, Qs)))
        sX = splits(ens_X(Ps, Qs, 0.0), EL)
        coh = coherence(r_, th)
        att.append(dict(c_h=ch, closed=dict(E_minus_wJ_rel=abs(Ec - w * Jc) / (w * Jc),
                                            Delta_A=splits(ens_A(Pc, Qc), EL)["Delta"],
                                            Delta_X=splits(ens_X(Pc, Qc, 0.0), EL)["Delta"],
                                            pred_Delta_X=ch * abs(Jc) / (m * w), turning=turning_dev(Pc, Qc, w)),
                        sampled=dict(E_minus_wJ_rel=abs(Es - w * Js) / (w * Js),
                                     Delta_A_rel=splits(ens_A(Ps, Qs), EL)["Delta"] / Es,
                                     ch=ch_population_check(ch, r_, th),
                                     Delta_X_over_pred=(sX["Delta"] / (coh * abs(Js) / (m * w))) if coh > 0 else None,
                                     turning=turning_dev(Ps[:20000], Qs[:20000], w)),
                        member=both_tensors(Pc, Qc, EL, m, w)))
    out["A2_attained"] = att
    out["A2a_equality_ok"] = bool(all(
        a["closed"]["E_minus_wJ_rel"] <= 1e-12 and a["closed"]["Delta_A"] <= 1e-12
        and a["sampled"]["E_minus_wJ_rel"] <= 1e-12 and a["sampled"]["Delta_A_rel"] <= 1e-12 for a in att))
    out["A2b_equality_ok"] = bool(all(
        a["closed"]["turning"] <= 1e-10 and abs(a["closed"]["Delta_X"] - a["closed"]["pred_Delta_X"]) <= 1e-12
        and a["sampled"]["turning"] <= 1e-10 and a["sampled"]["ch"]["within"]
        and (a["sampled"]["Delta_X_over_pred"] is None or abs(a["sampled"]["Delta_X_over_pred"] - 1) <= 1e-9)
        for a in att))
    log("claim: the steps of (A2b)")
    out["A2b_steps"] = check_steps(steps["A2b"]())
    log("claim: the remarks (R1), (R2)")
    out["remarks"] = remarks(P)
    out["log_chart_factor"] = LOG_CHART
    out["log_chart_note"] = "the review's log chart: d_M ~ ln(4.5e10) d_X / sqrt(4.5e10); its factor, printed beside the splits"
    return out


# ============================================================================ selftest (inputs of its own)
_ok = ORB._ok


def selftest():
    res = []
    rng = np.random.default_rng(5501)
    # the step engine on identities of its own, one false
    x, y = sp.symbols("x y", real=True)

    def ident(name, sym, num):
        return dict(name=name, kind="identity", sym=sym, num=num)

    cube = ident("t1", lambda: ((x + y) ** 3, x**3 + 3 * x**2 * y + 3 * x * y**2 + y**3),
                 lambda r: (lambda u, v: ((u + v) ** 3, u**3 + 3 * u * u * v + 3 * u * v * v + v**3, (abs(u) + abs(v)) ** 3))(*r.normal(size=2)))
    st = check_steps([cube, dict(name="t2", kind="fact", fact=FACTS_10[2],
                                 num=lambda r, alter: (not alter, 0.0)),
                      dict(name="t3", kind="link", rests_on=["t1", "t2"])], seed=5502)
    res.append(_ok("step engine: an identity, a fact of section 10 and a link resting on them read checked",
                   st["all_checked"]))
    st = check_steps([dict(name="t2", kind="fact", fact="a fact section 10 does not name", num=lambda r, alter: (True, 0.0))])
    res.append(_ok("step engine: a fact section 10 does not name reads NOT CLOSED", st["not_closed"] == ["t2"]))
    st = check_steps([ident("false", lambda: ((x + y) ** 2, x**2 + y**2),
                            lambda r: (lambda u, v: ((u + v) ** 2, u * u + v * v, (abs(u) + abs(v)) ** 2))(*r.normal(size=2))),
                      dict(name="link", kind="link", rests_on=["false"])], seed=5502)
    res.append(_ok("step engine: a false identity and the link resting on it read NOT CLOSED",
                   st["not_closed"] == ["false", "link"]))
    st = check_steps([ident("numeric only wrong", lambda: ((x + y) ** 2, x**2 + 2 * x * y + y**2),
                            lambda r: (lambda u, v: ((u + v) ** 2, u * u + v * v, (abs(u) + abs(v)) ** 2))(*r.normal(size=2)))],
                     seed=5502)
    res.append(_ok("step engine: a wrong numerical side fails the step on its own", not st["all_checked"]))
    st = check_steps([dict(name="odd", kind="other")], seed=5502)
    res.append(_ok("step engine: a step neither identity, fact nor link is not closed", st["not_closed"] == ["odd"]))
    # every step of the lists can fail: its claimed side altered, the check fails (each step's true side is not run)
    built = steps_A1() + steps_A2a() + steps_A2b()
    res.append(_ok("the step lists of (A1), (A2a), (A2b) build", len(built) == 14 + 2 + 9, str(len(built))))
    rng_alt = np.random.default_rng(5503)
    fails = []
    for st_ in built:
        if st_["kind"] == "link":
            continue
        r_ = check_step(st_, rng_alt, n=20, alter=True)
        both = (r_["ok"] is False) and (st_["kind"] == "fact" or (r_["sym_ok"] is False and r_["num_ok"] is False))
        fails.append((st_["name"], both))
    res.append(_ok("each step of (A1), (A2a), (A2b) with its claimed side altered fails on both paths",
                   all(f for _, f in fails), str([n for n, f in fails if not f])))
    # the bound reader on a toy outside the class: the tensor doubled reads 1/2 on attaining sets; J_mag fails
    Pc, Qc = attaining_ensemble(0.45, (1.0, 0.6, 1.4, 0.9), (0.3, 0.9, 2.0, 4.0))
    r = bound_ratio(Pc, Qc, EL, factor=2.0)
    res.append(_ok("bound reader: the doubled tensor reads 1/2 on an attaining set of its own", abs(r - 0.5) < 1e-13,
                   f"{r:.15f}"))
    Pp = np.array([[0.0, 0.0, 1.3]])
    Qp = np.array([[0.0, 0.7, 0.0]])
    res.append(_ok("bound reader: J_mag on an orbit in a plane containing eL exceeds the bound",
                   bound_ratio(Pp, Qp, EL, charge="mag") > 1 and bound_ratio(Pp, Qp, EL) == 0.0))
    s_toy = search_bound(5504, 50, 6, factor=2.0)
    res.append(_ok("search on the doubled tensor (a toy) stays at or below 1/2", s_toy["max_ratio"] <= 0.5 + 1e-12,
                   f"{s_toy['max_ratio']:.6f}"))
    sm = sample_attaining(0.45, 5505, 20000)
    res.append(_ok("sampled attaining set of its own: entries within 5 SE (toy ratio 0.45)", sm["within"],
                   f"z {max(sm['z']):.2f}"))
    # the instrument on toys of its own outside the class
    N = 6
    kap = 1.75 + np.arange(N) / 4
    for J in (1e-5, 0.3):
        prob = class_problem(N, held=False, weights=kap, J=J)
        runs = run_selection(prob, np.random.default_rng(5506), 8)
        kept = [r_ for r_ in runs if r_["kept"]]
        best = min(kept, key=lambda r_: r_["f"])
        Pk, Qk = prob["split_y"](best["y"])
        share = (Pk[0, 0] * Qk[0, 1] - Pk[0, 1] * Qk[0, 0]) / N / ens_J(Pk, Qk)
        res.append(_ok(f"weighted toy of its own (kappa_0 = 1.75) at J = {J}: least <E>/J = 1.75, share 1",
                       abs(best["f"] - 1.75) <= 1e-12 and abs(share - 1) <= 1e-12,
                       f"{best['f'] - 1.75:.1e}, share {share - 1:.1e}, kept {len(kept)}"))
    prob = class_problem(N, held=False, weights=np.full(N, 2.0), J=0.3)
    runs = run_selection(prob, np.random.default_rng(5506), 8)
    best = min((r_ for r_ in runs if r_["kept"]), key=lambda r_: r_["f"])
    res.append(_ok("failing input of its own (weights set to 2): misses 1.75", abs(best["f"] - 1.75) > 0.2))
    runs = run_selection(class_problem(N, held=False, weights=kap, J=0.3), np.random.default_rng(5506), 8, maxiter=3)
    res.append(_ok("failing input: stopped after 3 iterations, every start discarded",
                   all(not r_["kept"] for r_ in runs)))
    prob = class_problem(N, held=False, weights=1.0 + np.arange(N) / 4, J=1e-5, scaled=False)
    runs = Instrument(prob["fun"], prob["jac"], prob["cons"], 6 * N, res_bar=math.inf).run(
        [np.random.default_rng(5507).normal(size=6 * N) * 1e-3 for _ in range(8)])
    best = min(runs, key=lambda r_: r_["f"])
    res.append(_ok("failing input: unscaled, no residual bar, misses the known 1 by more than 1e-12",
                   abs(best["f"] / 1e-5 - 1.0) > 1e-12, f"{best['f'] / 1e-5 - 1:.1e}"))
    # the held toy of its own: c = 0.7, phases (0.2, 1.0, 1.9), N = 6
    ph = (0.2, 1.0, 1.9)
    for J in (1e-7, 0.05):
        Pt, Qt = target_toy(6, J, 0.7, ph)
        As = ens_A(Pt, Qt)
        s_ = splits(As, EL)
        cons_ok = abs(s_["lL"] / 0.7 - 1) < 1e-14 and abs(ens_J(Pt, Qt) / J - 1) < 1e-13 and s_["eig_residual"] < 1e-14
        prob = target_problem(6, J, 0.7, Pt, Qt)
        runs = run_selection(prob, np.random.default_rng(5508), 8)
        kept = [r_ for r_ in runs if r_["kept"]]
        best = min(kept, key=lambda r_: r_["f"]) if kept else None
        res.append(_ok(f"held toy of its own at J = {J}: the target meets the constraints, least value 0 within 1e-12",
                       cons_ok and best is not None and best["f"] <= 1e-12,
                       f"least {best['f'] if best else None}, kept {len(kept)}"))
    Pt, Qt = target_toy(6, 0.05, 0.7, ph, miss=1e-3)
    prob = target_problem(6, 0.05, 0.7, Pt, Qt)
    runs = run_selection(prob, np.random.default_rng(5508), 8)
    best = min((r_ for r_ in runs if r_["kept"]), key=lambda r_: r_["f"])
    res.append(_ok("failing input: a target that misses the charge by 1e-3 leaves a positive least value",
                   best["f"] > 1e-12, f"{best['f']:.2e}"))
    # classify_start reads the three ranges on synthetic starts (orbits of its own)
    probf = class_problem(4, held=False, J=1.0)
    Pz, Qz = circles((1.0, 1.0, 1.0, 1.0), (0.0, 0.5, 1.0, 1.5))
    yz = np.r_[Pz.ravel(), Qz.ravel()] / probf["sc"]
    rec = classify_start(probf, dict(y=yz, residual=0.0, kept=True))
    res.append(_ok("classify: circles of one sense read met with eta 0", rec["reads"] == "met" and abs(rec["eta"]) < 1e-15))
    Pe, Qe = attaining_ensemble(0.3, (1, 1, 1, 1), (0, 1, 2, 3))
    ye = np.r_[Pe.ravel(), Qe.ravel()] / probf["sc"]
    rec = classify_start(probf, dict(y=ye, residual=0.0, kept=True))
    res.append(_ok("classify: ellipses read not met (eta above the bar)", rec["reads"].startswith("not met")))
    rec = classify_start(probf, dict(y=ye, residual=1e-3, kept=False))
    res.append(_ok("classify: a start off its constraint reads discarded", rec["reads"].startswith("discarded")))
    # the 50-digit evaluator of every part, on states of its own
    ev = eval_parts_50(Pz, Qz, EL, "free")
    res.append(_ok("50 digits: circles sit on every bound (no counterexample)", not ev["confirmed"]))
    ev = eval_parts_50(Pz, Qz, EL, "free", w=1.5)
    res.append(_ok("50 digits: a bound raised by hand (w = 1.5) violates (A1), (A2a), (A2b), each step named",
                   ev["violates"] == dict(A1=True, A2a=True, A2b=True) and len(ev["refuted_step"]) == 3))
    ev = eval_parts_50(Pz, Qz, EL, "held_noeig", eigvec_ok=False, w=1.5)
    res.append(_ok("50 digits: the held run without the constraint tests (A1) only (outside (A2a), (A2b))",
                   ev["violates"] == dict(A1=True, A2a=False, A2b=False)))
    yn = yz.copy()
    yn[0] = float("nan")
    rec = classify_start(probf, dict(y=yn, residual=float("nan"), kept=False))
    res.append(_ok("classify: a start with a value not finite is discarded and counted, no code fault",
                   rec["reads"] == "discarded (a value not finite)"))
    # T-inst turning on circles of its own; both senses fail
    Pc, Qc = circles((0.8, 1.3, 0.5), (0.1, 2.0, 4.4))
    res.append(_ok("circles of one sense turn rigidly", turning_dev(Pc, Qc) < 1e-12))
    Pc, Qc = circles((0.8, 1.3, 0.5), (0.1, 2.0, 4.4), sense=(1, -1, 1))
    res.append(_ok("failing input: both senses do not turn rigidly", turning_dev(Pc, Qc) > 1e-3))
    Pc, Qc = circles_closed(0.37)
    res.append(_ok("closed circles: coherence as built", abs(coherence((1, 1), (0, math.acos(0.37))) - 0.37) < 1e-15))
    r_, th = circles_sampled(0.37, np.random.default_rng(5509), 200000)
    chk = ch_population_check(0.37, r_, th)
    res.append(_ok("sampled circles of its own: coherence within 5 SE", chk["within"], f"{chk['est']:.5f} se {chk['se']:.1e}"))
    bt = both_tensors(*circles((1.0, 1.0), (0.0, 0.8)), EL)
    res.append(_ok("both tensors: circles have a uniaxial A_bar and a rigid X_bar", bt["A_uniaxial"] and bt["X_turns_rigidly"]))
    bt = both_tensors(*attaining_ensemble(0.4, (1.0,), (0.0,)), EL)
    res.append(_ok("both tensors: one ellipse has a biaxial A_bar and no rigid frame", (not bt["A_uniaxial"])
                   and not bt["X_turns_rigidly"] and bt["A_not_uniaxial_so_X_not_rigid"]))
    Ps_, Qs_ = sample_types([dict(P=(math.sqrt(1.7), 0, 0), Q=(0, math.sqrt(0.3), 0), prob=1, pplus=0.5)], 1000000,
                            np.random.default_rng(5511))
    perA_ = (np.einsum("ni,nj->nij", Ps_, Ps_) + np.einsum("ni,nj->nij", Qs_, Qs_)) / 2
    naive = abs(float(perA_.mean(axis=0)[0, 0]) - 1.7 / 2)
    exact = abs(exact_mean_std(perA_[:, 0, 0])[0] - 1.7 / 2)
    res.append(_ok("an entry constant over 1e6 sampled entities: the exact sum meets the round-off floor, the axis-0 "
                   "mean does not", exact <= 1e-14 and naive > 5e-12, f"exact {exact:.1e}, axis-0 mean {naive:.1e}"))
    rm1 = remarks(dict(PLAN_A, c17=dict(PLAN_A["c17"], seed=5512, n_samp=1000000, J=3e-6)))
    res.append(_ok("remarks at 1e6 samples on a seed and charge of their own: met", rm1["met"]))
    rm = remarks(dict(PLAN_A, c17=dict(PLAN_A["c17"], seed=5510, n_samp=100000, J=2e-3, p=(0.25, 3))))
    res.append(_ok("remarks on inputs of their own (J = 2e-3, 1e5 samples, p = 1/4, 3): met", rm["met"]))
    print(f"class selftest: {sum(res)} of {len(res)} passed", flush=True)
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
