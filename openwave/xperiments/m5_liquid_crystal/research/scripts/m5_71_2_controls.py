"""M5.71.2, the checks of section 6 (m5_71_2_task_details.md, TASK PLANNING section 6), C-1 to C-29, each with its
known answer and its failing input, run before the parts; and the word rules of sections 5 and 13 as pure functions
of a record (the driver's one word function and C-14 both call them).

A check is met when its known answer is met within its bar AND its failing input fails. A search that can refute a
part (C-8's ensembles, C-10's class runs, C-20's states and ensembles, C-23's class starts) runs inside the part, so
that a counterexample goes through the refutation path and is never turned into a failed check; the check holds the
instrument's known answers and its failing inputs. C-29's guards at the string's images run inside section 13; its
pre-part (the same guards at the 21 x 21 grid at J = 0.3) runs here.

EQUATIONS FIRST
---------------
    C-1   (F1), dA/dt = 0 (sympy); three integrated orbits (seed 71211, DOP853 1e-12, 3 periods, 201 samples) within
          1e-9 relative of (F1); failing: w_y = 1.01 w_x drifts.
    C-2   tr A = E, L = m w P x Q, A L = 0, (F2) (sympy); m x cross xdot within 1e-9; failing: A without 1/2m reads 2mE.
    C-3   R(pi) A R(pi)^T = A about n, e_a, e_b, exact and within 1e-12; failing: a quarter turn about n.
    C-4   <xdot xdot^T>, <c xdot> (sympy; trapezoid, 201 samples, 1e-10); the ratios (2c^2/(aw)^2, 1, (b/a)^2, 0);
          failing: a quarter period.
    C-5   the fifth identity (sympy; 1e6 angles, seed 71212, 5 standard errors); failing: the turn about n.
    C-6   (F3), a6 (sympy; trapezoid on three orbits, 1e-10); failing: I(t) at one time.
    C-7   diag(1, 2, 3): the turn about e3, the mixtures f = 0.3, 0.8, the Haar average 2 * 1 (1e6; 2e5), 5 SE;
          failing: angles on [0, pi/2); Euler beta uniform.
    C-8   (A1)'s equality on the attaining sets at Delta/sigma = 0.1, 0.3, 0.6, 0.9 (closed form; 1e6 sampled,
          seed 71232); failing: J_mag on an orbit in a plane containing e_L.
    C-9   the one-variable instrument and the law rule: T-half (the law, closed forms within 1e-6), T-third (1/3),
          T-zero (zero at every charge, rate J/2I0 within 1e-12); failing: the cubic toy reads not the law.
    C-10  the 48-variable instrument: the weighted toy (kappa_k = 1.5 + k/8; 1.5 and the share 1 within 1e-12 at
          J = 1e-6, 1e-3, 1), the held toy (least 0 within 1e-12 at c = 1); failing: weights ignored, a target off
          the charge by 1e-3, 3 iterations, unscaled with no residual bar (the earlier toy, kappa_k = 1 + k/8).
    C-11  X_bar(t) = R(w t) X_bar(0) R(w t)^T within 1e-10 at c_h = 0, .25, .5, .75, 1 (closed; 1e6 sampled, seed
          71242); failing: both senses.
    C-12  the exponent rule on the synthetic laws; failing: J^0.49, sqrt(J) ln(1/J) may not read 1/2.
    C-13  (F4) on diag(1, d, 0); zero on uniaxial; scale and shift on 100 random tensors (1e-12); failing: d_R
          without the rescale fails the scale test.
    C-14  the word rules on synthetic records; failing: the whole claim taken from (A1) alone.
    C-15  a w / c = sqrt(2 / g): 0.5, 1.414e-5, 6.667e-6, the last against 6.7e-6; failing: no factor 2.
    C-16  J_par of a circle in the positive sense = +m w r^2 (F5 and m x cross xdot, 1e-9); failing: xdot x x.
    C-17  the remarks (R1), (R2) (class module).
    C-18  the rigid entity (sympy; 64 angles, 1e-12); failing: turned about a.
    C-19  the rigid-body integrator; failing: a non-principal spin.
    C-20  (Ra)'s equality states, R-free and R-pin (closed; 1e6 sampled, seed 71252); failing: I_min in place of I_max.
    C-21  toys L, Q, Z (seed 71253, 11 charges): the law on L only.
    C-22  the weighted toy (R-pin and R-free): J^2 / 2 <I> and every rate J / <I> within 1e-12; failing: weights
          ignored.
    C-23  the reader of a set on synthetic records, the class's starts; failing inputs: the lowest-start reader on
          scaled starts, the R-pin interval on axis a, a rate bar of 1e-12.
    C-24  T_bar(t) of pinned least-energy states at c_theta = 0, .25, .5, .75, 1 (closed; 1e6 sampled, seed 71255);
          failing: unequal rates.
    C-25  the sha256 of m5_71_1_ldg.py as imported; failing: one byte changed.
    C-26  the frozen functions return M5.71.1's stored reading (b); failing: the saddle above the static vacuum.
    C-27  G^-1 H with H = G = diag(3/2, 1/2): 1, 1 (sympy); failing: the eigenvalues of H.
    C-28  the toy of B5: g_t = 1.5 a minimum, g_t = 0 a saddle; failing: tau dropped reads flat.
    C-29  pre-part: Grad1's gradient against a central difference of its energy at the 21 x 21 grid at J = 0.3
          (1e-6), its energy against sympy at 50 digits (1e-12); failing: the J^2/4d^2 term dropped from the gradient.

EQUATION-TO-CODE MAP
--------------------
    the checks                 c_1 ... c_29 (each returns met, its known answer, failing_input.fails)
    the plan's inputs          PLAN (with the inputs of each module: ORB.SINGLE, CLS.PLAN_A, RIG.PLAN_R, CND.PLAN_B,
                               V2.PLAN_V2)
    the order                  CHECK_ORDER
    the word rules             word_single, word_part, word_whole_claim, word_part_R, word_condition, word_v2,
                               GUARDS

MODES
-----
    python3 -I m5_71_2_controls.py --selftest
    (the checks run only from the driver m5_71_2_run.py)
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
import m5_71_2_rigid as RIG  # noqa: E402
import m5_71_2_conditions as CND  # noqa: E402
import m5_71_2_v2_check as V2  # noqa: E402

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402

import mpmath as mp  # noqa: E402
import numpy as np  # noqa: E402
import sympy as sp  # noqa: E402

CodeFault = ORB.CodeFault
EL = np.array([0.0, 0.0, 1.0])

PLAN = dict(
    c1=dict(seed=71211, m=1.3, w=0.7, periods=3, nsamp=201, bar=1e-9, fail_wy=1.01),
    c3=dict(a=1.0, b=0.6, bar=1e-12),
    c4=dict(a=1.0, b=0.6, c=10.0, bar=1e-10),
    c5=dict(seed=71212, n=1000000, a=1.0, b=0.6, n_se=5.0),
    c6=dict(seed=71211),
    c7=dict(seed=71271, n=1000000, n_haar=200000, f=(0.3, 0.8), n_se=5.0),
    c12=dict(bar=ORB.EXP_BAR, run=dict(J2=2.0, half1=0.5, half2=0.5, mix=0.337590, const=0.0), first_plan=0.517555),
    c13=dict(seed=71281, n=100, bar=1e-12, delta=sp.Rational(3, 10)),
    c15=dict(g=(8.0, 1e10, 4.5e10), want=(0.5, 1.414e-5, 6.667e-6), halfunit=(0.05, 0.0005e-5, 0.0005e-6),
             author=6.7e-6, author_halfunit=0.05e-6),
    c16=dict(r=0.8, m=1.3, w=0.7, bar=1e-9),
    c18=dict(lam=0.25, n_angles=64, bar=1e-12),
)


def _fails(cond):
    return bool(cond)


# ============================================================================ C-1 to C-7, C-12, C-13, C-15, C-16
_SYM_CACHE = {}


def sym_ids(inst=None):
    key = None if inst is None else id(inst)
    if key not in _SYM_CACHE:
        _SYM_CACHE[key] = ORB.sym_identities(inst)
    return _SYM_CACHE[key]


def _three_orbits(seed, m, w, periods, nsamp, wvec=None):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(3):
        x0, v0 = rng.normal(size=3), rng.normal(size=3)
        ts, X, V = ORB.integrate_orbit(x0, v0, wvec if wvec is not None else (w, w, w), periods, nsamp)
        out.append((x0, v0, ts, X, V))
    return out


def c_1(P=PLAN["c1"], inst=None):
    ids = sym_ids(inst)
    sym_ok = bool(ids["F1_A_equals_post_formula"] and ids["F1_dA_dt_zero"])
    m, w = P["m"], P["w"]

    def worst(orbs):
        dev = 0.0
        for x0, v0, ts, X, V in orbs:
            A1 = m * w * w / 2 * (np.outer(x0, x0) + np.outer(v0 / w, v0 / w))
            As = np.array([ORB.fradkin(X[i], V[i], m, w) for i in range(len(ts))])
            dev = max(dev, float(np.max(np.abs(As - A1)) / np.max(np.abs(A1))))
        return dev

    d = worst(_three_orbits(P["seed"], m, w, P["periods"], P["nsamp"]))
    df = worst(_three_orbits(P["seed"], m, w, P["periods"], P["nsamp"], wvec=(w, P["fail_wy"] * w, w)))
    return dict(met=bool(sym_ok and d <= P["bar"] and df > P["bar"]), sym_ok=sym_ok, max_rel=d, bar=P["bar"],
                failing_input=dict(input="w_y = 1.01 w_x", drift=df, fails=_fails(df > P["bar"])))


def c_2(P=PLAN["c1"], inst=None):
    ids = sym_ids(inst)
    keys = ("trA_equals_E", "L_equals_m_w_PxQ", "A_L_zero", "F2_ellipse_tensor", "F2_L_m_w_a_b_n", "F2_A_n_zero")
    sym_ok = all(ids[k] for k in keys)
    m, w = P["m"], P["w"]
    dev = 0.0
    tr_wrong = 0.0
    for x0, v0, ts, X, V in _three_orbits(P["seed"], m, w, P["periods"], P["nsamp"]):
        Lp = m * w * np.cross(x0, v0 / w)
        for i in range(len(ts)):
            dev = max(dev, float(np.max(np.abs(ORB.ang_mom(X[i], V[i], m) - Lp)) / np.linalg.norm(Lp)))
        E = ORB.energy(x0, v0, m, w)
        tr_wrong = max(tr_wrong, abs(np.trace(ORB.fradkin(x0, v0, m, w, factor=1.0 * m)) / E - 1))
    return dict(met=bool(sym_ok and dev <= P["bar"] and tr_wrong > P["bar"]), sym_ok=sym_ok, sym=dict((k, ids[k]) for k in keys),
                L_max_rel=dev, failing_input=dict(input="A without the factor 1/2m (trace reads 2mE)",
                                                  trace_over_E_minus_1=tr_wrong, fails=_fails(tr_wrong > P["bar"])))


def c_3(P=PLAN["c3"], P1=PLAN["c1"], inst=None):
    ids = sym_ids(inst)
    sym_ok = all(ids[k] for k in ("half_turn_n", "half_turn_e_a", "half_turn_e_b"))
    m, w = P1["m"], P1["w"]
    rec = ORB.orbit_record(P["a"], P["b"], m, w)
    A = rec["A"]
    dev = 0.0
    for u in ((0, 0, 1), (1, 0, 0), (0, 1, 0)):
        R = ORB.rot(u, math.pi)
        dev = max(dev, float(np.max(np.abs(R @ A @ R.T - A))))
    Rq = ORB.rot((0, 0, 1), math.pi / 2)
    q = float(np.max(np.abs(Rq @ A @ Rq.T - A)))
    pred = m * w * w / 2 * (P["a"] ** 2 - P["b"] ** 2)
    return dict(met=bool(sym_ok and dev <= P["bar"] and q > P["bar"]), sym_ok=sym_ok, num_dev=dev,
                failing_input=dict(input="a quarter turn about n", off=q, predicted=pred, fails=_fails(q > P["bar"])))


def c_4(P=PLAN["c4"], P1=PLAN["c1"], inst=None):
    ids = sym_ids(inst)
    sym_ok = bool(ids["avg_vvT"] and ids["avg_c_v"])
    m, w, a, b, c = P1["m"], P1["w"], P["a"], P["b"], P["c"]
    x0, v0 = ORB.ellipse_state(a, b, w)
    ts, X, V = ORB.integrate_orbit(x0, v0, (w, w, w), 1.0, 201)
    U = np.concatenate([np.full((len(ts), 1), c), V], axis=1)
    UU = np.einsum("ti,tj->tij", U, U)
    avg = ORB.trapz_avg(ts, UU)
    want = np.diag([c * c, w * w * a * a / 2, w * w * b * b / 2, 0.0])
    dev = float(np.max(np.abs(avg - want)) / np.max(np.abs(want[1:, 1:])))
    ratios = np.diag(avg) / (w * w * a * a / 2)
    rat_want = np.array([2 * c * c / (a * w) ** 2, 1, (b / a) ** 2, 0])
    rat_dev = float(np.max(np.abs(ratios - rat_want) / np.maximum(np.abs(rat_want), 1)))
    n4 = len(ts) // 4 + 1
    avq = ORB.trapz_avg(ts[:n4], UU[:n4])
    off = float(np.max(np.abs(avq[0, 1:])))
    return dict(met=bool(sym_ok and dev <= P["bar"] and rat_dev <= P["bar"] and off > P["bar"]), sym_ok=sym_ok,
                num_dev=dev, ratios=ratios.tolist(), ratio_dev=rat_dev,
                failing_input=dict(input="the average over a quarter period", off_diagonal=off, fails=_fails(off > P["bar"])))


def c_5(P=PLAN["c5"], P1=PLAN["c1"], inst=None):
    ids = sym_ids(inst)
    sym_ok = bool(ids["fifth_identity"])
    m, w, a, b = P1["m"], P1["w"], P["a"], P["b"]
    rng = np.random.default_rng(P["seed"])
    th = rng.uniform(0, 2 * math.pi, P["n"])
    A = m * w * w / 2 * np.diag([a * a, b * b, 0.0])

    def turned(axis):
        c, s = np.cos(th), np.sin(th)
        if axis == "e_a":  # rotation about x: the (y, z) block
            yy, zz, yz = A[1, 1] * c * c, A[1, 1] * s * s, A[1, 1] * c * s
            comps = dict(xx=np.full_like(th, A[0, 0]), yy=yy, zz=zz, yz=yz, xy=np.zeros_like(th), xz=np.zeros_like(th))
        else:  # rotation about z: the (x, y) block
            xx = A[0, 0] * c * c + A[1, 1] * s * s
            yy = A[0, 0] * s * s + A[1, 1] * c * c
            xy = (A[0, 0] - A[1, 1]) * c * s
            comps = dict(xx=xx, yy=yy, zz=np.zeros_like(th), yz=np.zeros_like(th), xy=xy, xz=np.zeros_like(th))
        return comps

    want = dict(xx=m * w * w / 2 * a * a, yy=m * w * w / 2 * b * b / 2, zz=m * w * w / 2 * b * b / 2, yz=0.0, xy=0.0, xz=0.0)

    floor_used = []

    def zs(comps, record=False):
        out = {}
        for k, v in comps.items():
            # a component constant over the angles has no spread: its round-off sets the floor of the error
            se0 = float(np.std(v) / math.sqrt(len(v)))
            fl = 1e-14 * max(abs(want[k]), 1.0)
            se = max(se0, fl)
            diff = abs(float(np.mean(v)) - want[k])
            if record and se0 < fl:
                floor_used.append(dict(component=k, floor=fl, standard_error=se0, difference=diff))
            out[k] = diff / se
        return out

    z = zs(turned("e_a"), record=True)
    zf = zs(turned("n"))
    return dict(met=bool(sym_ok and max(z.values()) <= P["n_se"] and max(zf.values()) > P["n_se"]), sym_ok=sym_ok,
                z=z, **{"reading: a floor where the standard error is zero": dict(
                    floor="1e-14 max(|expected|, 1)", used_on=floor_used)},
                failing_input=dict(input="the turn about n in place of e_a", z_max=max(zf.values()),
                                        fails=_fails(max(zf.values()) > P["n_se"])))


def c_6(P=PLAN["c6"], P1=PLAN["c1"], inst=None):
    ids = sym_ids(inst)
    keys = ("F3_xx", "F3_vv", "F3_sym_xv", "F3_I", "F3_I_ellipse", "a6_det_identity", "v_is_w_x_quarter")
    sym_ok = all(ids[k] for k in keys)
    n = ORB.a6_numeric(dict(ORB.SINGLE, m=P1["m"], w=P1["w"], a6_seed=P["seed"]))
    # failing input: I(t) at one time in place of <I>
    x0, v0 = np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.6 * P1["w"], 0.0])
    at = ORB.averaged_tensors(x0, v0, P1["m"], P1["w"])
    ev_t, ev_avg = np.sort(np.linalg.eigvalsh(at["I_t0"])), np.sort(np.linalg.eigvalsh(at["I"]))
    off = float(np.max(np.abs(ev_t - ev_avg)))
    return dict(met=bool(sym_ok and n["ok"] and off > 1e-10), sym_ok=sym_ok, numeric=n,
                failing_input=dict(input="I(t) at one time", eig_t=ev_t.tolist(), eig_avg=ev_avg.tolist(), off=off,
                                   fails=_fails(off > 1e-10)))


def c_7(P=PLAN["c7"]):
    rng = np.random.default_rng(P["seed"])
    T = np.diag([1.0, 2.0, 3.0])

    def turn_samples(angles):
        c, s = np.cos(angles), np.sin(angles)
        xx = T[0, 0] * c * c + T[1, 1] * s * s
        yy = T[0, 0] * s * s + T[1, 1] * c * c
        xy = (T[0, 0] - T[1, 1]) * c * s
        return dict(xx=xx, yy=yy, xy=xy)

    def z(samples, want):
        out = {}
        for k, v in samples.items():
            se = float(np.std(v) / math.sqrt(len(v)))
            out[k] = abs(float(np.mean(v)) - want[k]) / se if se > 0 else 0.0
        return out

    res = {}
    res["uniform"] = z(turn_samples(rng.uniform(0, 2 * math.pi, P["n"])), dict(xx=1.5, yy=1.5, xy=0.0))
    for f in P["f"]:
        ang = np.where(rng.uniform(size=P["n"]) < f, 0.0, rng.uniform(0, 2 * math.pi, P["n"]))
        res[f"mix_{f}"] = z(turn_samples(ang), dict(xx=1.5 - f / 2, yy=1.5 + f / 2, xy=0.0))
    Rs = RIG.haar_rotations(rng, P["n_haar"])
    TT = np.einsum("nij,jk,nlk->nil", Rs, T, Rs)
    hz = {}
    for i in range(3):
        for j in range(i, 3):
            v = TT[:, i, j]
            se = float(np.std(v) / math.sqrt(len(v)))
            hz[f"{i}{j}"] = abs(float(np.mean(v)) - (2.0 if i == j else 0.0)) / se
    res["haar"] = hz
    ok = all(max(v.values()) <= P["n_se"] for v in res.values())
    zq = z(turn_samples(rng.uniform(0, math.pi / 2, P["n"])), dict(xx=1.5, yy=1.5, xy=0.0))
    # Euler angles with beta uniform in place of cos(beta) uniform
    n = P["n_haar"]
    al, be, ga = rng.uniform(0, 2 * math.pi, n), rng.uniform(0, math.pi, n), rng.uniform(0, 2 * math.pi, n)
    Re = np.einsum("nij,njk,nkl->nil", _rz(al), _ry(be), _rz(ga))
    TE = np.einsum("nij,jk,nlk->nil", Re, T, Re)
    off_e = float(np.max(np.abs(TE.mean(axis=0) - 2 * np.eye(3))))
    return dict(met=bool(ok and zq["xy"] > P["n_se"] and off_e > 0.05), z=res,
                failing_input=dict(quarter_angles_z_xy=zq["xy"], euler_beta_uniform_off=off_e,
                                   fails=_fails(zq["xy"] > P["n_se"] and off_e > 0.05)))


def _rz(a):
    c, s = np.cos(a), np.sin(a)
    z, o = np.zeros_like(a), np.ones_like(a)
    return np.stack([np.stack([c, -s, z], -1), np.stack([s, c, z], -1), np.stack([z, z, o], -1)], -2)


def _ry(b):
    c, s = np.cos(b), np.sin(b)
    z, o = np.zeros_like(b), np.ones_like(b)
    return np.stack([np.stack([c, z, s], -1), np.stack([z, o, z], -1), np.stack([-s, z, c], -1)], -2)


def c_12(P=PLAN["c12"], laws=None, fails=None):
    J = sp.symbols("J", positive=True)
    laws = laws or dict(J2=(J**2, 2), half1=(sp.sqrt(J / sp.Rational(122, 100)) * (1 + 10 * J), sp.Rational(1, 2)),
                        half2=(sp.sqrt(J) * (1 + 1000 * J), sp.Rational(1, 2)),
                        mix=(sp.sqrt(J) + J ** sp.Rational(1, 3), sp.Rational(1, 3)), const=(sp.Rational(3, 10) + 0 * J, 0))
    fails = fails or dict(p049=(J ** sp.Rational(49, 100), sp.Rational(1, 2)), log=(sp.sqrt(J) * sp.log(1 / J), sp.Rational(1, 2)))
    rows = {}
    ok = True
    for k, (e, p) in laws.items():
        r = ORB.exponent_rule(e, J, target=p)
        if k == "mix":
            # the deciding path gives 1/3; the slope over the lowest decade is printed (0.337590 at plan time)
            good = bool(sp.sympify(r["power"]) == p and abs(r["slope"] - P["run"]["mix"]) <= 5e-7)
            rows[k] = dict(r, ok=good, reads_half=bool(ORB.exponent_rule(e, J, target=sp.Rational(1, 2))["reads_target"]))
            good = good and not rows[k]["reads_half"]
        else:
            good = bool(r["reads_target"])
            rows[k] = dict(r, ok=good)
        ok = ok and good
    first = float(ORB.slope_mp(lambda x: mp.sqrt(x) * (1 + 1000 * x), -10, -3, 71))
    fl = {k: ORB.exponent_rule(e, J, target=p) for k, (e, p) in fails.items()}
    f_ok = all(not r["reads_target"] for r in fl.values())
    return dict(met=bool(ok and f_ok), rows=rows, first_plan_slope=first,
                failing_input=dict(rows=fl, fails=_fails(f_ok)))


def c_13(P=PLAN["c13"], sym_value=None):
    """sym_value (the selftest only): a number of its own in place of the symbol delta"""
    d = sp.symbols("delta", positive=True) if sym_value is None else sp.nsimplify(sym_value)
    lL, lp, lm = 1, d, 0
    dM = (lp - lm) / sp.Abs(lL - lm)
    dR = 3 * (lp - lm) / (2 * (lL - (lp + lm) / 2))
    sym_ok = bool(sp.simplify(dM - d) == 0 and sp.simplify(dR - 3 * d / (2 - d)) == 0)
    s = ORB.splits(np.diag([1.0, float(P["delta"]), 0.0]), (1, 0, 0))
    num_ok = abs(s["dM"] - float(P["delta"])) < 1e-15 and abs(s["dR"] - 3 * float(P["delta"]) / (2 - float(P["delta"]))) < 1e-14
    u = ORB.splits(np.diag([2.0, 0.7, 0.7]), (1, 0, 0))
    uni_ok = u["Delta"] == 0 and u["dM"] == 0 and u["dR"] == 0 and u["drho"] != 0
    rng = np.random.default_rng(P["seed"])
    worst = 0.0
    worst_bad = 0.0
    for _ in range(P["n"]):
        lam = np.sort(rng.normal(size=3))[::-1]
        Rr = RIG.haar_rotations(rng, 1)[0]
        T = Rr @ np.diag(lam) @ Rr.T
        e = Rr[:, 0]
        a, b = rng.uniform(0.5, 2.0), rng.normal()
        s0, s1, s2 = ORB.splits(T, e), ORB.splits(a * T, e), ORB.splits(T + b * np.eye(3), e)
        for k in ("dM", "dR"):
            worst = max(worst, abs(s1[k] - s0[k]) / abs(s0[k]), abs(s2[k] - s0[k]) / abs(s0[k]))
        worst = max(worst, abs(s1["drho"] - s0["drho"]) / abs(s0["drho"]), abs(s2["Delta"] - s0["Delta"]) / s0["Delta"])
        worst_bad = max(worst_bad, abs(s1["Delta"] - s0["Delta"]) / s0["Delta"])  # d_R without the rescale
    return dict(met=bool(sym_ok and num_ok and uni_ok and worst <= P["bar"] and worst_bad > P["bar"]), sym_ok=sym_ok,
                worst=worst, failing_input=dict(input="d_R without the rescale (the raw gap)", scale_dev=worst_bad,
                                                fails=_fails(worst_bad > P["bar"])))


def c_15(P=PLAN["c15"]):
    rows = []
    ok = True
    for g, want, hu in zip(P["g"], P["want"], P["halfunit"]):
        v = math.sqrt(2 / g)
        good = abs(v - want) <= hu
        ok = ok and good
        rows.append(dict(g=g, aw_over_c=v, want=want, ok=good))
    last = rows[-1]["aw_over_c"]
    auth = abs(last - P["author"]) <= P["author_halfunit"]
    wrong = math.sqrt(1 / P["g"][-1])
    return dict(met=bool(ok and auth and abs(wrong - P["author"]) > P["author_halfunit"]), rows=rows, author_ok=auth,
                failing_input=dict(input="g = c^2 / (a w)^2 without the factor 2", value=wrong,
                                   fails=_fails(abs(wrong - P["author"]) > P["author_halfunit"])))


def c_16(P=PLAN["c16"]):
    m, w, r = P["m"], P["w"], P["r"]
    P_, Q_ = CLS.circles((r,), (0.3,))
    J_f5 = CLS.ens_J(P_, Q_, EL, m, w)
    x0, v0 = P_[0], w * Q_[0]
    ts, X, V = ORB.integrate_orbit(x0, v0, (w, w, w), 1.0, 51)
    Ls = np.array([ORB.ang_mom(X[i], V[i], m) @ EL for i in range(len(ts))])
    Lsw = np.array([ORB.ang_mom(X[i], V[i], m, swap=True) @ EL for i in range(len(ts))])
    want = m * w * r * r
    dev = max(abs(J_f5 / want - 1), float(np.max(np.abs(Ls / want - 1))))
    return dict(met=bool(dev <= P["bar"] and np.all(Lsw < 0)), J_F5=J_f5, want=want, dev=dev,
                failing_input=dict(input="xdot cross x", value=float(Lsw[0]), fails=_fails(np.all(Lsw < 0))))


# ============================================================================ C-8, C-10, C-11, C-17 (class)
def c_8(P=CLS.PLAN_A):
    m, w = P["m"], P["w"]
    rows = []
    rng = np.random.default_rng(P["c8_eq"]["seed"])
    for ratio in P["c8_eq"]["ratios"]:
        Pc, Qc = CLS.attaining_ensemble(ratio, (1.0, 0.7, 1.3), (0.0, 1.1, 2.3), m, w)
        closed = CLS.bound_ratio(Pc, Qc, EL, m, w)
        smp = CLS.sample_attaining(ratio, int(rng.integers(0, 2**31 - 1)), P["c8_eq"]["n_samp"], m, w, P["c8_eq"]["n_se"])
        rows.append(dict(ratio=ratio, closed=closed, sampled=smp,
                         ok=bool(abs(closed - 1) <= P["c8_eq"]["eq_bar"] and smp["eq_dev"] <= P["c8_eq"]["eq_bar"]
                                 and smp["within"])))
    Pp, Qp = np.array([[0.0, 0.0, 1.3]]), np.array([[0.0, 0.7, 0.0]])
    bmag = CLS.bound_ratio(Pp, Qp, EL, m, w, charge="mag")
    return dict(met=bool(all(r["ok"] for r in rows) and bmag > 1 + P["c8"]["bar"]), rows=rows,
                note="the search over 1e4 ensembles (seed 71231) and the steps run inside the claim, so that a "
                     "violation reads through the refutation path",
                failing_input=dict(input="J_mag on an orbit in a plane containing e_L", ratio=bmag,
                                   bound_par=CLS.bound_ratio(Pp, Qp, EL, m, w), fails=_fails(bmag > 1 + P["c8"]["bar"])))


def c_10(P=CLS.PLAN_A):
    c10 = P["c10"]
    N = c10["N"]
    rng = np.random.default_rng(c10["seed"])
    kap = c10["toy_kappa0"] + np.arange(N) / 8
    rows = []
    for J in c10["J_toy"]:
        prob = CLS.class_problem(N, held=False, weights=kap, J=J)
        runs = CLS.run_selection(prob, rng, c10["n_starts"], c10["res_bar"], c10["maxiter"])
        kept = [r for r in runs if r["kept"]]
        if kept:
            best = min(kept, key=lambda r: r["f"])
            Pk, Qk = prob["split_y"](best["y"])
            share = (Pk[0, 0] * Qk[0, 1] - Pk[0, 1] * Qk[0, 0]) / N / CLS.ens_J(Pk, Qk)
            rows.append(dict(J=J, least=best["f"], miss=abs(best["f"] - kap.min()), share_dev=abs(share - 1),
                             discarded=len(runs) - len(kept),
                             ok=bool(abs(best["f"] - kap.min()) <= c10["toy_bar"] and abs(share - 1) <= c10["toy_bar"])))
        else:
            rows.append(dict(J=J, least=None, discarded=len(runs), ok=False))
    held = []
    for J in c10["J_toy"]:
        Pt, Qt = CLS.target_toy(N, J, c10["held_c"])
        prob = CLS.target_problem(N, J, c10["held_c"], Pt, Qt)
        runs = CLS.run_selection(prob, rng, c10["n_starts"], c10["res_bar"], c10["maxiter"])
        kept = [r for r in runs if r["kept"]]
        least = min((r["f"] for r in kept), default=None)
        held.append(dict(J=J, least=least, discarded=len(runs) - len(kept),
                         ok=bool(least is not None and least <= c10["toy_bar"])))
    # failing inputs
    J1 = 1.0
    prob = CLS.class_problem(N, held=False, weights=np.ones(N), J=J1)
    runs = CLS.run_selection(prob, rng, c10["n_starts"], c10["res_bar"], c10["maxiter"])
    kept = [r for r in runs if r["kept"]]
    wi = min((r["f"] for r in kept), default=None)
    f1 = bool(wi is not None and abs(wi - kap.min()) > c10["toy_bar"])
    Pt, Qt = CLS.target_toy(N, 1e-3, c10["held_c"], miss=1e-3)
    prob = CLS.target_problem(N, 1e-3, c10["held_c"], Pt, Qt)
    runs = CLS.run_selection(prob, rng, c10["n_starts"], c10["res_bar"], c10["maxiter"])
    kept = [r for r in runs if r["kept"]]
    tm = min((r["f"] for r in kept), default=None)
    f2 = bool(tm is None or tm > c10["toy_bar"])
    prob = CLS.class_problem(N, held=False, weights=kap, J=1e-3)
    runs = CLS.run_selection(prob, rng, c10["n_starts"], c10["res_bar"], maxiter=3)
    f3 = bool(all(not r["kept"] for r in runs))
    kold = c10["toy_old_kappa0"] + np.arange(N) / 8
    prob = CLS.class_problem(N, held=False, weights=kold, J=1e-6, scaled=False)
    inst = CLS.Instrument(prob["fun"], prob["jac"], prob["cons"], 6 * N, res_bar=math.inf, maxiter=c10["maxiter"])
    runs = inst.run([rng.normal(size=6 * N) for _ in range(c10["n_starts"])])
    low = min(r["f"] for r in runs) / 1e-6
    f4 = bool(abs(low - kold.min()) > c10["toy_bar"])
    return dict(met=bool(all(r["ok"] for r in rows) and all(h["ok"] for h in held) and f1 and f2 and f3 and f4),
                weighted=rows, held=held,
                failing_input=dict(weights_ignored=dict(least=wi, fails=f1), target_off_charge=dict(least=tm, fails=f2),
                                   three_iterations=dict(all_discarded=f3, fails=f3),
                                   unscaled_no_bar=dict(least_over_J=low, below_known=bool(low < kold.min()), fails=f4),
                                   fails=_fails(f1 and f2 and f3 and f4)))


def c_11(P=CLS.PLAN_A):
    c11 = P["c11"]
    rng = np.random.default_rng(c11["seed"])
    rows = []
    for ch in c11["ch"]:
        Pc, Qc = CLS.circles_closed(ch)
        dc = CLS.turning_dev(Pc, Qc, P["w"], c11["n_times"])
        r, th = CLS.circles_sampled(ch, rng, c11["n_samp"])
        Ps, Qs = CLS.circles(r, th)
        ds = CLS.turning_dev(Ps, Qs, P["w"], c11["n_times"])
        rows.append(dict(c_h=ch, closed_dev=dc, sampled_dev=ds, sampled_ch=CLS.ch_population_check(ch, r, th),
                         ok=bool(dc <= c11["bar"] and ds <= c11["bar"])))
    Pb, Qb = CLS.circles((1.0, 0.8, 1.2), (0.0, 1.0, 2.0), sense=(1, -1, 1))
    df = CLS.turning_dev(Pb, Qb, P["w"], c11["n_times"])
    return dict(met=bool(all(r["ok"] for r in rows) and df > c11["fail_bar"]), rows=rows,
                failing_input=dict(input="both senses", dev=df, fails=_fails(df > c11["fail_bar"])))


def c_17(P=CLS.PLAN_A):
    r = CLS.remarks(P)
    floor = [dict(fixing=fx, ensemble=e["ensemble"], **u) for fx, v in r["R1"].items() for e in v["ensembles"]
             for u in e.get("floor_used", [])]
    # the failing input, computed: Delta = a J^p with a not tied to J: at one charge, two values of a give two splits
    J = P["c17"]["J"]
    vals = sorted({float(a * J**0.5) for a in (1.0, 2.0)})
    f = bool(len(vals) > 1 and vals[1] - vals[0] > 1e-12)
    return dict(met=bool(r["met"] and f), remarks=r,
                **{"reading: a floor where the standard error is zero": dict(floor="1e-12 max(|expected|, 1)",
                                                                             used_on=floor)},
                failing_input=dict(input="a family whose two parameters are not tied (Delta = a J^(1/2), a free)",
                                   splits_at_one_charge=vals, reads="no law (a set of splits at one charge)" if f else
                                   "one split", fails=_fails(f)))


# ============================================================================ C-9, C-28 (conditions)
def c_9(P=CND.PLAN_B):
    rng = np.random.default_rng(P["seed"])
    out = {}
    for name in ("T-half", "T-third", "T-zero", "cubic"):
        t, rows = CND.ladder(name, P, rng)
        out[name] = dict(rule=CND.law_rule(P["Js"], rows, closed=t, P=P), rows=rows)
        if name == "T-half":
            cl = [float(t["split"].subs(CND.J_, J)) for J in P["Js"]]
            out[name]["split_rel_dev"] = max(abs(r["d"] / c - 1) for r, c in zip(rows, cl))
            out[name]["rate_dev"] = max(abs(r["W"] - float(t["rate"])) for r in rows)
        if name == "T-zero":
            out[name]["rate_rel_dev"] = max(abs(r["W"] / float(t["rate"].subs(CND.J_, J)) - 1) for r, J in zip(rows, P["Js"]))
    ok = (out["T-half"]["rule"]["reads"] == "the law" and out["T-half"]["split_rel_dev"] <= P["split_bar"]
          and out["T-half"]["rate_dev"] <= P["rate_bar"] and out["T-third"]["rule"]["reads"] == "not the law"
          and abs(out["T-third"]["rule"]["split_slope"] - 1 / 3) <= P["exp_bar"]
          and out["T-zero"]["rule"]["reads"] == "zero at every charge" and out["T-zero"]["rate_rel_dev"] <= P["zero_rate_bar"])
    cub = out["cubic"]["rule"]
    alone = cub.get("split_slope") is not None and abs(cub["split_slope"] - 0.5) <= P["exp_bar"]
    f = bool(cub["reads"] == "not the law" and alone)
    return dict(met=bool(ok and f), toys=out,
                failing_input=dict(input="V = k d^3, I = I0 d", reads=cub["reads"], exponent_alone_reads_half=alone,
                                   fails=_fails(f)))


def c_28(P=CND.PLAN_B):
    b = P["b5"]
    d5 = CND.derive_B5(P)
    h1 = CND.b5_hessian(b["k"], b["I0"], b["tau"], b["g_min"], b["J"])
    h2 = CND.b5_hessian(b["k"], b["I0"], b["tau"], b["g_saddle"], b["J"])
    h3 = CND.b5_hessian(b["k"], b["I0"], b["tau"], b["g_saddle"], b["J"], drop_tau=True)
    ok = d5["tilt_curvature_ok"] and h1["reads"] == "minimum" and h2["reads"] == "saddle"
    return dict(met=bool(ok and h3["reads"] != "saddle"), derivation=d5, gapped=h1, not_gapped=h2,
                failing_input=dict(input="the term in tau dropped", hessian=h3, reads=h3["reads"],
                                   fails=_fails(h3["reads"] != "saddle")))


# ============================================================================ C-18 to C-24 (rigid)
def c_18(P=PLAN["c18"], sym_value=None):
    """sym_value (the selftest only): a number of its own in place of the symbol lambda in the sympy part"""
    sym = RIG.sym_entity(sym_value)
    lam = P["lam"]
    Tb = RIG.body_tensor(lam)
    worst = 0.0
    for i in range(P["n_angles"]):
        a = 2 * math.pi * i / P["n_angles"]
        T = RIG.entity_tensor(RIG.Rz(a), lam)
        worst = max(worst, float(np.max(np.abs(RIG.Rz(a).T @ T @ RIG.Rz(a) - Tb))))
        s = ORB.splits(T, EL)
        worst = max(worst, abs(s["Delta"] - 2 * lam), abs(RIG.I_of(T) - 4 * lam**2))
    avg = np.mean([RIG.entity_tensor(RIG.Rz(2 * math.pi * i / P["n_angles"]), lam) for i in range(P["n_angles"])], axis=0)
    worst = max(worst, float(np.max(np.abs(avg - np.diag([-1 / 3, -1 / 3, 2 / 3])))))
    avg_a = np.mean([ORB.rot((1, 0, 0), 2 * math.pi * i / P["n_angles"]) @ Tb @ ORB.rot((1, 0, 0), 2 * math.pi * i / P["n_angles"]).T
                     for i in range(P["n_angles"])], axis=0)
    fa = abs(avg_a[2, 2] - (1 / 3 - lam) / 2)
    f = bool(fa < 1e-12 and abs(avg_a[2, 2] - 2 / 3) > P["bar"])
    return dict(met=bool(all(sym.values()) and worst <= P["bar"] and f), sym=sym, num_worst=worst,
                failing_input=dict(input="turned about a", c_carries=float(avg_a[2, 2]), fails=_fails(f)))


def c_19(P=RIG.PLAN_R):
    c = P["c19"]
    d = RIG.rigid_turn_dev(c["I"], c["w0"], c["lam"], c["periods"], c["nsamp"])
    f = RIG.rigid_turn_dev(c["I"], c["w_fail"], c["lam"], c["periods"], c["nsamp"])
    ok = d["turn_dev"] <= c["turn_bar"] and d["L_drift"] <= c["cons_bar"] and d["E_drift"] <= c["cons_bar"]
    return dict(met=bool(ok and f["turn_dev"] > c["turn_bar"]), spin_c=d,
                failing_input=dict(input="spun about a non-principal axis", turn_dev=f["turn_dev"],
                                   fails=_fails(f["turn_dev"] > c["turn_bar"])))


def c_20(P=RIG.PLAN_R):
    """the equality states built from their definition (orientations, phases, rates), their energy and charge from
    the one function the searches use (RIG.energy_charge); the failing input reads the same states with I_min"""
    c = P["c20"]
    rng = np.random.default_rng(c["eq_seed"])
    rows = []
    bad = []
    for Ib in P["inertias"]:
        for axis, variant in ((None, "free"), (2, "pin")):
            e = RIG.equality_states(rng, c["eq_n"], Ib, P["lam"], J=P["J"], axis=axis)
            rows.append(dict(inertia=list(Ib), variant=variant, ratio=e["ratio"], sampled_J=e["J_sampled"],
                             c_theta=e["ct"], ok=bool(abs(e["ratio"] - 1) <= c["bar"]
                                                      and abs(e["J_sampled"] / P["J"] - 1) <= c["bar"])))
            # the failing input names "a state that spins about the largest axis": the states whose axis along e_L
            # carries the largest moment (not the R-pin states whose pinned axis c carries a smaller one)
            if Ib[e["axis"]] == max(Ib):
                bad.append(e["ratio_with_I_min"])
    f = bool(bad and min(bad) > 1 + c["bar"])
    return dict(met=bool(all(r["ok"] for r in rows) and f), rows=rows,
                note="the 1e5 single states and the 1e4 ensembles (seed 71251) run inside Part R, worst cases at 50 digits",
                failing_input=dict(input="I_min in place of I_max, on the states that spin about the largest axis",
                                   ratios=bad, fails=_fails(f)))


def c_21(P=RIG.PLAN_R):
    """Part R's instrument (PinProblem and run_starts) on the toys L, Q, Z, read by C-9's law rule"""
    c = P["c21"]
    Js = np.array(c["Js"])
    rng = np.random.default_rng(c["seed"])
    out = {}
    for t in ("L", "Q", "Z"):
        rs = [RIG.toy_select(J, t, rng, c) for J in c["Js"]]
        if any(r[0] is None for r in rs):
            out[t] = dict(reads="no start kept at a charge", kept_min=min(r[1] for r in rs), rule=None)
            continue
        D = np.array([r[0][1] for r in rs])
        W = np.array([r[0][2] for r in rs])
        rows = [dict(d=float(d), W=float(w), zero_split=bool(d <= 1e-6 * math.sqrt(J))) for d, w, J in zip(D, W, Js)]
        rule = CND.law_rule(list(Js), rows, closed=None)
        out[t] = dict(reads=rule["reads"], rule=rule, kept_min=min(r[1] for r in rs), splits=D.tolist(), rates=W.tolist())
    L, I0, k = out["L"], c["I0"], c["k"]
    okL = L["reads"] == "the law" and max(abs(d / ((J * J / (2 * k * I0)) ** 0.25) - 1) for d, J in zip(L["splits"], Js)) <= c["split_bar"] \
        and max(abs(w - math.sqrt(k / (2 * I0))) for w in L["rates"]) <= c["rate_bar"]
    Q, Z = out["Q"], out["Z"]
    fq = Q["reads"] == "not the law" and Q["rule"] is not None and abs(Q["rule"]["split_slope"] - 1 / 3) <= ORB.EXP_BAR
    fz = Z["reads"] == "zero at every charge" and max(abs(w / (J / (2 * I0)) - 1) for w, J in zip(Z["rates"], Js)) <= 1e-12
    return dict(met=bool(okL and fq and fz), toys=out,
                failing_input=dict(Q=Q["reads"], Z=Z["reads"], fails=_fails(fq and fz)))


def c_22(P=RIG.PLAN_R):
    """the weighted toy, R-pin and R-free, at J = 1e-6, 1e-3, 1: the least energy per entity J^2 / 2<I> within 1e-12;
    every rate within 10 sqrt(2 max(eta, 1e-16)) relative of J / <I>, eta the start's relative energy excess over
    J^2 / 2<I> (the plan's section 14, Amendment 1, which decides); the rates are printed against the plan's bar
    before amendment 1 (1e-12) as well, with no effect on the check"""
    c = P["c22"]
    N = c["N"]
    wts = 1 + np.arange(N) / 8
    rng = np.random.default_rng(c["seed"])
    rows = []

    def row(variant, J, prob, runs, known, rate_known, rates_of):
        ok_runs = [r for r in runs if r["residual"] <= c["bar"]]
        if not ok_runs:
            return dict(variant=variant, J=J, ok=False, note="no start within the residual bar")
        best = min(ok_runs, key=lambda r: r["E"])
        rates = rates_of(best)
        eta = best["E"] / known - 1
        e_rel = abs(eta)
        r_rel = float(np.max(np.abs(rates / rate_known - 1)))
        bar_am = 10 * math.sqrt(2 * max(eta, 1e-16))
        ok_am = RIG.rates_within_bar(rates, rate_known, eta)
        return dict(variant=variant, J=J, E_rel=e_rel, eta=eta, rate_rel=r_rel,
                    rate_bar_amendment_1=bar_am, rates_ok_amendment_1=bool(ok_am),
                    rates_ok_the_plans_bar_before_amendment_1=bool(r_rel <= 1e-12),
                    ok=bool(e_rel <= c["bar"] and ok_am))

    for J in c["Js"]:
        prob, runs = RIG.weighted_pin(J, N, rng, c["n_starts"], wts)
        rows.append(row("pin", J, prob, runs, J * J / (2 * wts.mean()), J / wts.mean(), lambda b: prob.rates(b["x"])))
        prob2, runs2 = RIG.weighted_free(J, N, rng, c["n_starts"], c["base"], wts)
        Imax = max(c["base"]) * wts.mean()

        def free_rates(b, prob2=prob2):
            rv, wb = prob2.unpack(b["x"])
            return np.array([float((RIG.rotvec_to_R(v) @ w) @ EL) for v, w in zip(rv, wb)])
        rows.append(row("free", J, prob2, runs2, J * J / (2 * Imax), J / Imax, free_rates))
    prob, runs = RIG.weighted_pin(1.0, N, rng, c["n_starts"], np.ones(N))
    best = min(runs, key=lambda r: r["E"])
    off = abs(best["E"] / (1.0 / (2 * wts.mean())) - 1)
    return dict(met=bool(all(r["ok"] for r in rows) and off > c["bar"]), rows=rows,
                bars=dict(energy=c["bar"], rates="10 sqrt(2 max(eta, 1e-16)) relative (section 14, Amendment 1)",
                          rates_the_plans_bar_before_amendment_1=1e-12),
                met_with_the_plans_bar_before_amendment_1=bool(
                    all(r.get("rates_ok_the_plans_bar_before_amendment_1") and r.get("E_rel", 1) <= c["bar"]
                        for r in rows)),
                failing_input=dict(input="the weights ignored", least=best["E"], off=off, fails=_fails(off > c["bar"])))


def c_23(P=RIG.PLAN_R):
    lam = P["lam"]
    rec = lambda sp_, E=1.0, met=True: dict(split=sp_, E=E, met=met)  # noqa: E731
    known = []
    # the reader: spread splits read 'not fixed by the selection'; one split reads one value; no exponent ever
    r1 = RIG.set_reader([rec(0.1), rec(0.4), rec(0.25)], P["spread_bar"])
    r2 = RIG.set_reader([rec(0.3), rec(0.3 + 1e-9)], P["spread_bar"])
    known.append(r1["reads"] == "not fixed by the selection" and r1["exponent"] is None)
    known.append(r2["reads"] == "one split at this charge" and r2["exponent"] is None)
    # the intervals of the variants
    known.append(RIG.interval_of(2, lam) == (0.0, 2 * lam) and RIG.interval_of(0, lam) == (0.0, 1 + lam)
                 and RIG.interval_of(1, lam) == (0.0, 1 - lam))
    # the class's starts: phases uniform on [0, pi), never scaled
    st = RIG.pin_starts(np.random.default_rng(P["seed_starts"]), P["N"], 3)
    known.append(all(np.all((s_[:P["N"]] >= 0) & (s_[:P["N"]] < math.pi)) for s_ in st))
    # the rate bar: a met start at eta = 1e-12 with its rates spread by 1e-6 is admitted by 10 sqrt(2 eta)
    rates = np.array([1.0, 1.0 + 1e-6, 1.0 - 1e-6])
    known.append(RIG.rates_within_bar(rates, 1.0, 1e-12))
    # failing inputs, each computed
    Js = np.array([1e-10, 10**-9.5, 1e-9])
    lows = [RIG.lowest_start_reader([rec(math.sqrt(J) / (2 * lam) * 0.8, E=0.5), rec(0.2, E=0.7)]) for J in Js]
    f1 = abs(ORB.slope_float(Js, lows) - 0.5) < 1e-9
    lo, hi = RIG.interval_of(2, lam)
    f2 = not (lo - P["widen"] <= 1 + lam <= hi + P["widen"])
    f3 = not RIG.rates_within_bar(rates, 1.0, 1e-12, bar=1e-12)
    return dict(met=bool(all(known) and f1 and f2 and f3), known=known,
                failing_input=dict(lowest_start_scaled_reads_half=f1, pin_interval_on_axis_a_fails=f2,
                                   rate_bar_1e12_fails=f3, fails=_fails(f1 and f2 and f3)))


def c_24(P=RIG.PLAN_R):
    """T_bar(t) of pinned least-energy states, closed form and sampled (1e6 entities, their tensors R T_b R^T summed
    at each of 64 times); failing input: rates not all equal, on the closed form and on the sampled states"""
    c = P["c24"]
    lam = P["lam"]
    Om = P["J"] / P["inertias"][0][2]
    rng = np.random.default_rng(c["seed"])
    rows = []
    fails_s = []
    for ct in c["ct"]:
        th = np.array(RIG.coherent_phases(ct))
        dc = RIG.pinned_turning_dev(th, np.full(2, Om), lam, Om)
        n = c["n_samp"]
        ths = np.where(rng.uniform(size=n) < ct, 0.0, rng.uniform(0, math.pi, n))
        ds = _pinned_turning_dev_sampled(ths, np.full(n, Om), lam, Om)
        z = abs(np.mean(np.exp(2j * ths)))
        rows.append(dict(c_theta=ct, closed_dev=dc, sampled_dev=ds, sampled_ct=float(z),
                         ok=bool(dc <= c["bar"] and ds <= c["bar"])))
        if ct > 0:
            wbad = Om * (1 + 0.1 * rng.uniform(-1, 1, n))
            fails_s.append(_pinned_turning_dev_sampled(ths, wbad, lam, Om))
    df = RIG.pinned_turning_dev(np.array([0.0, 0.7, 1.9]), np.array([Om, 1.1 * Om, Om]), lam, Om)
    f = bool(df > c["fail_bar"] and fails_s and min(fails_s) > c["fail_bar"])
    return dict(met=bool(all(r["ok"] for r in rows) and f), rows=rows,
                failing_input=dict(input="rates not all equal (closed form, and each sampled set with c_theta > 0)",
                                   dev=df, sampled_devs=fails_s, fails=_fails(f)))


def _pinned_turning_dev_sampled(th, w, lam, Om, n_times=64, chunk=250000):
    """many pinned entities: T_bar(t) = <R(theta_k + w_k t) T_b R(...)^T> from the entities' own tensors, against
    R(Om t) T_bar(0) R(Om t)^T"""
    Tb = RIG.body_tensor(lam)

    def tbar(t):
        acc = np.zeros((3, 3))
        for i in range(0, len(th), chunk):
            a = th[i:i + chunk] + w[i:i + chunk] * t
            cs, sn = np.cos(a), np.sin(a)
            R = np.zeros((len(a), 3, 3))
            R[:, 0, 0], R[:, 0, 1], R[:, 1, 0], R[:, 1, 1], R[:, 2, 2] = cs, -sn, sn, cs, 1.0
            acc += np.einsum("nij,jk,nlk->il", R, Tb, R)
        return acc / len(th)

    T0 = tbar(0.0)
    dev = 0.0
    for i in range(n_times):
        t = 2 * math.pi * i / (n_times * Om)
        R = RIG.Rz(Om * t)
        dev = max(dev, float(np.max(np.abs(tbar(t) - R @ T0 @ R.T))))
    return dev


# ============================================================================ C-25 to C-27, C-29 (section 13)
def c_25(frozen_path, pin=V2.PIN_SHA256, bad_dir=None):
    L, info = V2.load_frozen(frozen_path, pin)
    bad_dir = Path(bad_dir) if bad_dir else ORB.KDIR / "c25_failing_input" / "scripts_frozen"
    bad_dir.mkdir(parents=True, exist_ok=True)
    b = bytearray(Path(frozen_path).read_bytes())
    b[len(b) // 2] = (b[len(b) // 2] + 1) % 256
    (bad_dir / Path(frozen_path).name).write_bytes(bytes(b))
    L2, info2 = V2.load_frozen(bad_dir / Path(frozen_path).name, pin)
    return dict(met=bool(L is not None and info["ok"] and L2 is None), info=info,
                failing_input=dict(input="one byte changed", sha256=info2["sha256"], fails=_fails(L2 is None))), L


def c_26(L, stored=V2.STORED):
    Vs = V2.chart_V(L, (-1, 1, 1))
    E0 = L.poly_Sd(Vs, 1)
    rows, end, info = V2.stored_reading_b(L, E0, Vs, tuple(stored["barrier"]))
    out = []
    for J, want in stored["barrier"].items():
        got = rows[J]["barrier"]
        out.append(dict(J=J, got=got, stored=want, dev=(abs(got - want) if got is not None else None),
                        ok=bool(got is not None and abs(got - want) <= stored["bar_barrier"])))
    endv = end.get("J_star")
    end_ok = endv is not None and abs(endv - stored["end"]) <= stored["bar_end"]
    above = rows[0.1]["saddle_E_above_vacuum"]
    f = above is not None and abs(above - stored["barrier"][0.1]) > stored["bar_barrier"]
    return dict(met=bool(all(r["ok"] for r in out) and end_ok and f), rows=out, end=endv, end_x=end.get("x_end"),
                end_ok=bool(end_ok),
                failing_input=dict(input="the saddle's energy above the static vacuum at J = 0.1", value=above,
                                   fails=_fails(f)))


def c_27(H=None, G=None):
    G = sp.diag(sp.Rational(3, 2), sp.Rational(1, 2)) if G is None else G
    H = G if H is None else H
    ev = V2.metric_eigs(H, G)
    evH = sorted([e for e, k in sp.Matrix(H).eigenvals().items() for _ in range(k)], key=float)
    ok = len(ev) == 2 and all(sp.simplify(e - 1) == 0 for e in ev)
    f = not all(sp.simplify(e - 1) == 0 for e in evH)
    return dict(met=bool(ok and f), eig=[str(e) for e in ev],
                failing_input=dict(input="the eigenvalues of H itself", eig=[str(e) for e in evH], fails=_fails(f)))


def c_29(L, J=V2.PLAN_V2["c29_fail_J"], P=V2.PLAN_V2, ABC=(-1, 1, 1), S0=1, rot_guess=(-0.5, 1.5)):
    """the guards where the plan names them: the gradient of Grad1 against a central difference of its energy at
    every image of the string and at the saddle (1e-6), at each string charge of section 13; the saddle's energy
    against (E1) and (E2) in sympy at 50 digits (1e-12); failing input: the derivative of J^2 / 4 d^2 dropped, at
    J = 0.3 on the same points"""
    Vs = V2.chart_V(L, ABC)
    E0 = L.poly_Sd(Vs, S0)
    Js = tuple(P["J_string"])
    pts, _ = V2.build_points(L, E0, Vs, Js, P["J0"], rot_guess, S0)
    rows, fail_worst = [], None
    for Jx in Js:
        r = V2.read_at(L, E0, Jx, pts[Jx], with_string=True)
        sad = [r["saddle"]["x"]] if r["saddle"] else []
        where = (r["images"] or []) + sad
        gw = V2.grad_guard(L, E0, Jx, where, P["fd_h"])
        en = V2.energy_guard(L, E0, Jx, sad[0], ABC, S0)["diff"] if sad else None
        rows.append(dict(J=Jx, n_points=len(where), grad_worst=gw, energy_diff=en,
                         ok=bool(where and sad and gw <= P["grad_bar"] and en <= P["energy_bar"])))
        if abs(Jx - J) < 1e-12:
            fail_worst = V2.grad_guard(L, E0, Jx, where, P["fd_h"], drop=True)
    f = bool(fail_worst is not None and fail_worst > P["c29_fail_bar"])
    return dict(met=bool(all(r_["ok"] for r_ in rows) and f), rows=rows,
                note="the same guards run again inside section 13 at its own readings (C29_in_part)",
                failing_input=dict(input="the derivative of J^2 / 4 d^2 dropped, at J = 0.3", worst=fail_worst,
                                   fails=_fails(f)))


# ============================================================================ the order of the checks
def check_order(frozen_path):
    """(id, callable) in the plan's order; C-14 is given by the driver (it reads the word rules); C-25 loads the
    frozen script that C-26, C-29 use"""
    state = {}

    def run25():
        r, L = c_25(frozen_path)
        state["L"] = L
        return r

    def needL(f):
        def g():
            if state.get("L") is None:
                return dict(met=False, note="C-25 not met: the frozen script was not loaded",
                            failing_input=dict(fails=False))
            return f(state["L"])
        return g

    return [("C-1", c_1), ("C-2", c_2), ("C-3", c_3), ("C-4", c_4), ("C-5", c_5), ("C-6", c_6), ("C-7", c_7),
            ("C-8", c_8), ("C-9", c_9), ("C-10", c_10), ("C-11", c_11), ("C-12", c_12), ("C-13", c_13),
            ("C-14", None), ("C-15", c_15), ("C-16", c_16), ("C-17", c_17), ("C-18", c_18), ("C-19", c_19),
            ("C-20", c_20), ("C-21", c_21), ("C-22", c_22), ("C-23", c_23), ("C-24", c_24), ("C-25", run25),
            ("C-26", needL(c_26)), ("C-27", c_27), ("C-28", c_28), ("C-29", needL(c_29))], state


# ============================================================================ the word rules (sections 5 and 13)
# The guards of each word, from section 6's Guards column: C-1 "a0 to a3, every part" (read as every part of both
# claims, the stricter reading); C-2 a0, a4; C-3 a0; C-4 a0, d1; C-5 a0; C-6 a6 and the class's C2 (every part of
# Part A); C-7 every sampled ensemble; C-8 (A1); C-9 every condition of Part B; C-10 (A2a), (A2b); C-11 (A2b);
# C-12 every exponent; C-13 every split; C-14 every word; C-15 d1; C-16 (F5), (A1), (A2a), (A2b); C-17 (R1), (R2);
# C-18 (F8), (F9), (Ra), (Rb); C-19 (Ra), C-22; C-20 (Ra), (Rc); C-21 (Ra), (Rb), (Rc), Part B on R; C-22 (Ra), (Rc);
# C-23 (Ra); C-24 (Ra), (Rb); C-25 to C-27, C-29 section 13; C-28 B5.
GUARDS = {
    "a0": ["C-1", "C-2", "C-3", "C-4", "C-5", "C-14"],
    "a1": ["C-1", "C-12", "C-13", "C-14"], "a2": ["C-1", "C-12", "C-13", "C-14"], "a3": ["C-1", "C-13", "C-14"],
    "a4": ["C-2", "C-14"], "a6": ["C-6", "C-14"], "d1": ["C-4", "C-14", "C-15"],
    "A1": ["C-1", "C-6", "C-7", "C-8", "C-13", "C-14", "C-16"],
    "A2a": ["C-1", "C-6", "C-7", "C-10", "C-13", "C-14", "C-16"],
    "A2b": ["C-1", "C-6", "C-7", "C-10", "C-11", "C-13", "C-14", "C-16"],
    "Ra": ["C-1", "C-7", "C-13", "C-14", "C-18", "C-19", "C-20", "C-21", "C-22", "C-23", "C-24"],
    "Rb": ["C-1", "C-7", "C-13", "C-14", "C-18", "C-21", "C-24"],
    "Rc": ["C-1", "C-12", "C-14", "C-20", "C-21", "C-22"],
    "B2": ["C-9", "C-12", "C-14", "C-21"], "B3": ["C-9", "C-12", "C-14", "C-21"], "B5": ["C-9", "C-14", "C-28"],
    "v2": ["C-14", "C-25", "C-26", "C-27", "C-29", "71-1:C-4", "71-1:C-5"],
    "R1R2": ["C-7", "C-12", "C-17"],
}


def _unmet(guards, checks):
    return [g for g in guards if not checks.get(g, False)]


def word_single(rec, guards, checks):
    """single-orbit statements: CONFIRMED (sympy and the numeric path within the bar); REFUTED only when the
    equation fails on the numeric path with a counterexample printed and the symbolic path fails too (the paths
    agreeing); otherwise no word, with the reason (a symbolic path that does not close is not a counterexample)"""
    un = _unmet(guards, checks)
    if un:
        return dict(word="no word", why=f"check(s) not met: {un}")
    s, n = rec.get("sym_ok"), rec.get("num_ok")
    if n is None:  # a0: the numeric path is the guarding checks' own
        n = True
    if s and n:
        return dict(word="CONFIRMED")
    if s is False and n is False and rec.get("counterexample") is not None:
        return dict(word="REFUTED", counterexample=rec["counterexample"])
    if s is False and n:
        return dict(word="no word", why="the symbolic path did not close and the numeric path holds: no counterexample")
    return dict(word="no word", why="the paths disagree, or no counterexample is printed")


SEARCH_GUARDS = dict(A=("C-8", "C-10"), R=("C-20", "C-22", "C-23"))  # the checks that hold the searches (section 5)


def word_part(rec, guards, checks, search_guards=()):
    """a part of a claim. A confirmed counterexample is read before the checks that hold the searches and their
    instruments (C-8, C-10 for Part A; C-20, C-22, C-23 for Part R): REFUTED, the failing step named. With any other
    guard of the part not met, no word, the counterexample still written with the unmet check named. Then: a guard
    not met, no word; a step not checked, NOT CLOSED; equality not attained, NOT CLOSED; otherwise PROVED WITHIN"""
    if rec.get("counterexample"):
        other = _unmet([g for g in guards if g not in search_guards], checks)
        if other:
            return dict(word="no word", why=f"check(s) not met: {other}", counterexample_on_file=rec.get("counterexample_case"),
                        refuted_step=rec.get("refuted_step"))
        return dict(word="REFUTED", step=rec.get("refuted_step"), counterexample=rec.get("counterexample_case"))
    un = _unmet(guards, checks)
    if un:
        return dict(word="no word", why=f"check(s) not met: {un}")
    if rec.get("not_closed"):
        return dict(word="NOT CLOSED", step=rec["not_closed"])
    if not rec.get("equality_ok", False):
        return dict(word="NOT CLOSED", step="equality where the part says it is attained")
    if not rec.get("search_ran", False):
        return dict(word="NOT CLOSED", step="the part's numerical search did not run")
    return dict(word="PROVED WITHIN")


def word_whole_claim(words):
    """the whole claim of Part A takes the word of (A2a) alone"""
    return dict(word=words["A2a"]["word"], from_part="A2a")


def word_part_R(words):
    ws = [words[k]["word"] for k in ("Ra", "Rb", "Rc")]
    if all(w == "PROVED WITHIN" for w in ws):
        return dict(word="PROVED WITHIN", parts=dict(zip(("Ra", "Rb", "Rc"), ws)))
    return dict(word="by part", parts=dict(zip(("Ra", "Rb", "Rc"), ws)))


def word_condition(cid, rec, guards, checks):
    if cid in ("B1", "B4"):
        return dict(word="STATED, NOT SCORED")
    un = _unmet(guards, checks)
    if un:
        return dict(word="no word", why=f"check(s) not met: {un}")
    if rec.get("derivation_lost") and rec.get("toy_agrees"):
        return dict(word="NEEDED GIVEN THE OTHERS", step=rec.get("step"))
    return dict(word="NOT SHOWN", gap=rec.get("gap", "the derivation or the toy did not show the law lost"))


def word_v2(rec, guards, checks):
    """section 13: REPRODUCED inside the bar on the deciding path with the second path agreeing; DIFFERS outside the
    bar on both paths, the paths agreeing; no word otherwise (a guard not met, the paths apart, a path missing)"""
    un = _unmet(guards, checks)
    if un:
        return dict(word="no word", why=f"check(s) not met: {un}")
    d_in, s_in, agree = rec.get("deciding_in"), rec.get("second_in"), rec.get("paths_agree")
    if agree is False:
        return dict(word="no word", why=rec.get("why", "the two paths disagree"))
    if d_in is None or s_in is None or agree is None:
        return dict(word="no word", why="a path missing")
    if d_in and s_in:
        return dict(word="REPRODUCED")
    if (not d_in) and (not s_in):
        return dict(word="DIFFERS", units_of_bar=rec.get("units_of_bar"))
    return dict(word="no word", why="one path inside the bar, the other outside")


# ============================================================================ the reader of the result files
def _load(items, name):
    f = Path(items) / name
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    return d if d.get("status") == "done" else None


def _f(x):
    """a number read back from JSON (a string written for a non-finite value reads as None)"""
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def checks_from_files(items):
    out, recs = {}, {}
    for f in sorted(Path(items).glob("check_C-*.json")):
        d = json.loads(f.read_text())
        recs[d["id"]] = d
        out[d["id"]] = bool(d.get("status") == "done" and d.get("met"))
    return out, recs


def claim_records(cl):
    """the records of (A1), (A2a), (A2b): every confirmed counterexample on file (C-8's search, the selection with
    nothing held, the held selection with and without the eigenvector constraint) read against each part it
    violates (each part's scope applied when it was evaluated at 50 digits)"""
    cx = cl.get("counterexamples", [])
    recs = {}
    for part, eq in (("A1", "A1_equality_ok"), ("A2a", "A2a_equality_ok"), ("A2b", "A2b_equality_ok")):
        hits = [c for c in cx if c["violates"].get(part)]
        recs[part] = dict(not_closed=list(cl[f"{part}_steps"]["not_closed"]), search_ran=True,
                          counterexample=bool(hits), equality_ok=bool(cl.get(eq)),
                          counterexample_case=(dict(source=hits[0]["source"], J=hits[0].get("J"),
                                                    check_50=hits[0].get("check_50")) if hits else None),
                          refuted_step=(hits[0]["refuted_step"].get(part) if hits else None),
                          sources=sorted({c["source"] for c in hits}))
    return recs, cl.get("C10_in_part", dict(met=False))


def r_records(pr, c20_met):
    """the records of (Ra), (Rb), (Rc): every confirmed counterexample on file (a start of the selection, a worst case
    of C-20's searches, a sampled state the proof names) read against each part it violates"""
    cx = pr.get("counterexamples", [])
    inpart = pr.get("C23_in_part", dict(met=False))
    recs = {}
    for part in ("Ra", "Rb", "Rc"):
        hits = [c for c in cx if c["violates"].get(part)]
        eq = bool(inpart.get("met")) and (bool(c20_met) if part == "Ra" else True)
        recs[part] = dict(not_closed=list(pr[f"{part}_steps"]["not_closed"]), search_ran=True,
                          counterexample=bool(hits), equality_ok=eq,
                          counterexample_case=(dict(source=hits[0]["source"], check_50=hits[0].get("check_50"))
                                               if hits else None),
                          refuted_step=(hits[0]["refuted_step"].get(part) if hits else None),
                          sources=sorted({c["source"] for c in hits}))
    return recs, inpart


def v2_records(v, bars=V2.PLAN_V2["bars"], review=V2.PLAN_V2["review"]):
    out = {}
    sc = v["sym_checks"]
    fd = v["finder_J0"]
    out["saddle_J0"] = dict(deciding_in=bool(sc["stationary_index_one"]),
                            second_in=bool(fd["found"] and fd["dev"] is not None and fd["dev"] <= bars["finder"]
                                           and fd["index"] == 1))
    out["saddle_J0"]["paths_agree"] = bool(out["saddle_J0"]["deciding_in"] == out["saddle_J0"]["second_in"])
    rd = {r["J"]: r for r in v["readings"]}
    r12 = rd.get(1e-12)
    b0 = _f(r12["barrier_b"]) if r12 else None
    sec_in = b0 is not None and abs(b0 - 125 / 432) <= bars["J0_reading"]
    out["barrier_J0"] = dict(deciding_in=bool(sc["barrier_125_432"]), second_in=bool(sec_in),
                             paths_agree=bool(sc["barrier_125_432"] == sec_in), value_second=b0)
    for J, want in review["barrier"].items():
        r = rd.get(J)
        if r is None or r.get("barrier_b") is None or "string" not in r:
            out[f"barrier_{J}"] = dict(deciding_in=None, second_in=None, paths_agree=None)
            continue
        d, s2 = _f(r["barrier_b"]), _f(r["string"]["barrier"])
        out[f"barrier_{J}"] = dict(deciding=d, second=s2, review=want,
                                   deciding_in=bool(abs(d - want) <= bars["barrier"]),
                                   second_in=bool(abs(s2 - want) <= bars["barrier"]),
                                   paths_agree=bool(abs(d - s2) <= bars["paths"]),
                                   units_of_bar=(d - want) / bars["barrier"])
    e = v["end"]
    if e.get("J_star") is None:
        out["end"] = dict(deciding_in=None, second_in=None, paths_agree=None)
    else:
        lo = _f(e["J_star"])
        din = bool(bars["end_lo"] <= lo < bars["end_hi"])
        sec = e["second"]
        agree = bool(sec["agree"])
        out["end"] = dict(deciding=lo, deciding_in=din, second_in=(din if agree else None), paths_agree=agree,
                          second=sec, printed=e.get("printed"))
        if not agree:
            out["end"]["why"] = (f"the clock's own continuation does not place the end in the frozen bracket: the clock "
                                 f"exists at lo = {sec['lo']}: {sec['exists_at_lo']}, at the upper end {sec['hi']}: "
                                 f"{sec['exists_at_hi']} (smallest eigenvalues {sec['eig_at_lo']}, {sec['eig_at_hi']})")
    ev = sc["eig_chart_pm_sqrt5_over_2"]
    me = sc["eig_metric_m1_5_3"]
    num = v.get("hessian_numeric", {})
    out["hessian_chart"] = dict(deciding_in=bool(ev), second_in=num.get("chart_ok"),
                                paths_agree=(None if num.get("chart_ok") is None else bool(ev == num.get("chart_ok"))))
    out["hessian_metric"] = dict(deciding_in=bool(me), second_in=num.get("metric_ok"),
                                 paths_agree=(None if num.get("metric_ok") is None else bool(me == num.get("metric_ok"))))
    return out


def words_from_files(items):
    """the words of sections 5 and 13, from the result files only (the one function the driver and C-14 use)"""
    checks, crec = checks_from_files(items)
    parts = {k: _load(items, f"part_{k}.json") for k in ("orbit", "claim", "R", "B", "d", "e", "v2")}
    W = dict(checks=checks)
    G = GUARDS
    eff = dict(checks)
    so = {}
    if parts["orbit"]:
        for k, st in parts["orbit"]["result"]["statements"].items():
            so[k] = word_single(st, G[k], eff)
    else:
        so = {k: dict(word="no word", why="the part did not end") for k in ("a0", "a1", "a2", "a3", "a4", "a6")}
    so["d1"] = (word_single(parts["d"]["result"]["statements"]["d1"], G["d1"], eff) if parts["d"]
                else dict(word="no word", why="the part did not end"))
    W["single_orbit"] = so
    if parts["claim"]:
        recs_c, inpart = claim_records(parts["claim"]["result"])
        eff["C-10"] = bool(checks.get("C-10") and inpart.get("met"))
        W["C-10_in_part"] = inpart
        wc = {k: word_part(recs_c[k], G[k], eff, SEARCH_GUARDS["A"]) for k in ("A1", "A2a", "A2b")}
        if wc["A2a"]["word"] == "PROVED WITHIN" and wc["A1"]["word"] != "PROVED WITHIN":
            wc["A2a"] = dict(word="NOT CLOSED", step="(A1), the step (A2a) rests on")
        for k in wc:
            wc[k]["sources_of_counterexamples"] = recs_c[k]["sources"]
        W["claim_parts"] = wc
        W["claim"] = word_whole_claim(wc)
    else:
        W["claim_parts"] = {k: dict(word="no word", why="the part did not end") for k in ("A1", "A2a", "A2b")}
        W["claim"] = dict(word="no word", why="the part did not end")
    if parts["R"]:
        recs_r, inpart = r_records(parts["R"]["result"], checks.get("C-20", False))
        eff["C-23"] = bool(checks.get("C-23") and inpart.get("met"))
        W["C-23_in_part"] = inpart

        def r_words(e_):
            wr = {k: word_part(recs_r[k], G[k], e_, SEARCH_GUARDS["R"]) for k in ("Ra", "Rb", "Rc")}
            for k in ("Rb", "Rc"):
                if wr[k]["word"] == "PROVED WITHIN" and wr["Ra"]["word"] != "PROVED WITHIN":
                    wr[k] = dict(word="NOT CLOSED",
                                 step=(f"({k[1:]}) rests on the least-energy set of (Ra); with (Ra) not PROVED the "
                                       "step is not closed"),
                                 reading="the stricter reading: the statement is read on (Ra)'s least-energy set")
            return wr
        wr = r_words(eff)
        W["R_parts"] = wr
        W["R"] = word_part_R(wr)
    else:
        W["R_parts"] = {k: dict(word="no word", why="the part did not end") for k in ("Ra", "Rb", "Rc")}
        W["R"] = dict(word="no word", why="the part did not end")
    if parts["B"]:
        b = parts["B"]["result"]
        t = b["toys"]
        recB = dict(
            B2=dict(derivation_lost=bool(b["B2_derivation"]["law_lost"]),
                    toy_agrees=bool(t["B2-q1"]["rule"]["reads"] == "not the law" and t["B2-q3"]["rule"]["reads"] == "not the law"
                                    and t["T-zero"]["rule"]["reads"] == "zero at every charge"
                                    and t["T-half"]["rule"]["reads"] == "the law"),
                    step=b["B2_derivation"]["step"]),
            B3=dict(derivation_lost=bool(b["B3_derivation"]["law_lost"] and b["B3_derivation"]["review_form_ok"]),
                    toy_agrees=bool(t["T-third"]["rule"]["reads"] == "not the law" and t["T-half"]["rule"]["reads"] == "the law"),
                    step=b["B3_derivation"]["step"]),
            B5=dict(derivation_lost=bool(b["B5_derivation"]["law_lost"]),
                    toy_agrees=bool(b["B5_toy"]["not_gapped"]["reads"] == "saddle" and b["B5_toy"]["gapped"]["reads"] == "minimum"),
                    step=b["B5_derivation"]["step"]))
        W["conditions"] = {c: word_condition(c, recB.get(c, {}), G.get(c, []), eff) for c in ("B1", "B2", "B3", "B4", "B5")}
        W["conditions"]["B4"]["reason"] = b["B4"]["reason"]
        W["conditions_statuses"] = b["statuses"]
        W["together_give_law"] = b["together"]["ok"]
    else:
        W["conditions"] = {c: dict(word="no word", why="the part did not end") for c in ("B1", "B2", "B3", "B4", "B5")}
    if parts["v2"]:
        v = parts["v2"]["result"]
        rec71 = v["record_71_1"]["controls"]
        eff["71-1:C-4"] = bool(rec71.get("C-4"))
        eff["71-1:C-5"] = bool(rec71.get("C-5"))
        eff["C-29"] = bool(checks.get("C-29") and v["C29_in_part"]["grad_ok"] and v["C29_in_part"]["energy_ok"])
        W["C-29_in_part"] = v["C29_in_part"]
        W["v2"] = {k: dict(word_v2(r, G["v2"], eff), record=r) for k, r in v2_records(v).items()}
        W["law_cited_as"] = dict(item1_of_M5_71_1=v["record_71_1"].get("item1_verdict"))
    else:
        W["v2"] = dict(note="the part did not end: no word")
    W["remarks_R1_R2"] = dict(printed=True, guards_met=not _unmet(G["R1R2"], eff))
    W["checks_effective"] = eff
    W["count_e"] = parts["e"]["result"] if parts["e"] else None
    W["note_H"] = ("every word that uses J_kin or (E2) reads the law on the review's projected clock term, an addition "
                   "the review marks as a hypothesis (H)")
    return W


# ============================================================================ C-14: the reader on synthetic result files
def _syn_write(d, checks_unmet=(), orbit=None, claim=None, R=None, B=None, v2=None):
    import shutil as _sh
    if d.exists():
        _sh.rmtree(d)
    d.mkdir(parents=True)
    for i in range(1, 30):
        cid = f"C-{i}"
        rec = dict(id=cid, status="done", met=cid not in checks_unmet)
        ORB.write_json(d / f"check_{cid}.json", rec)
    for k, r in (("orbit", orbit), ("claim", claim), ("R", R), ("B", B), ("v2", v2)):
        if r is not None:
            ORB.write_json(d / f"part_{k}.json", dict(status="done", result=r))
    ORB.write_json(d / "part_d.json", dict(status="done", result=dict(statements=dict(
        d1=dict(sym_ok=True, num_ok=True)))))
    ORB.write_json(d / "part_e.json", dict(status="done", result=dict(note="synthetic")))


def _syn_claim(cx=(), not_closed=None, c10_met=True):
    st = lambda nc=(): dict(not_closed=list(nc), all_checked=not nc)  # noqa: E731
    nc = not_closed or {}
    return dict(A1_steps=st(nc.get("A1", ())), A2a_steps=st(nc.get("A2a", ())), A2b_steps=st(nc.get("A2b", ())),
                A1_equality_ok=True, A2a_equality_ok=True, A2b_equality_ok=True, counterexamples=list(cx),
                C10_in_part=dict(met=c10_met))


def _syn_cx(source, A1=False, A2a=False, A2b=False, Ra=False, Rb=False, Rc=False):
    v = dict(A1=A1, A2a=A2a, A2b=A2b) if source in ("C-8", "free", "held_eig", "held_noeig") else dict(Ra=Ra, Rb=Rb, Rc=Rc)
    return dict(source=source, J=1.0, violates=v, refuted_step={k: f"the step of {k}" for k, b in v.items() if b})


def _syn_R(cx=(), c23_met=True):
    st = dict(not_closed=[], all_checked=True)
    return dict(Ra_steps=st, Rb_steps=st, Rc_steps=st, counterexamples=list(cx), C23_in_part=dict(met=c23_met),
                variants=[])


def _syn_B():
    rr = lambda w: dict(rule=dict(reads=w))  # noqa: E731
    return dict(B2_derivation=dict(law_lost=True, step="s2"), B3_derivation=dict(law_lost=True, review_form_ok=True, step="s3"),
                B5_derivation=dict(law_lost=True, step="s5"), B4=dict(reason="the degenerate set"),
                toys={"T-half": rr("the law"), "B2-q1": rr("not the law"), "B2-q3": rr("not the law"),
                      "T-zero": rr("zero at every charge"), "T-third": rr("not the law")},
                B5_toy=dict(gapped=dict(reads="minimum"), not_gapped=dict(reads="saddle")), statuses={}, together=dict(ok=True))


def _syn_v2(end_agree=True, barrier_01=0.2311, string_03=0.1322):
    return dict(sym_checks=dict(stationary_index_one=True, barrier_125_432=True, eig_chart_pm_sqrt5_over_2=True,
                                eig_metric_m1_5_3=True),
                finder_J0=dict(found=True, dev=1e-14, index=1),
                readings=[dict(J=1e-12, barrier_b=125 / 432), dict(J=0.02, barrier_b=0.2771, string=dict(barrier=0.2771)),
                          dict(J=0.1, barrier_b=barrier_01, string=dict(barrier=barrier_01)),
                          dict(J=0.3, barrier_b=0.1321, string=dict(barrier=string_03))],
                end=dict(J_star=0.7885, x_end=[0.5, 0.8],
                         second=dict(agree=end_agree, lo=0.7885, hi=0.7885006, exists_at_lo=True,
                                     exists_at_hi=not end_agree, eig_at_lo=1e-3, eig_at_hi=1e-3), printed={}),
                hessian_numeric=dict(chart_ok=True, metric_ok=True), C29_in_part=dict(grad_ok=True, energy_ok=True),
                record_71_1=dict(controls={"C-4": True, "C-5": True}, item1_verdict="REPRODUCED"))


def c_14_rules(kdir=None):
    """C-14: synthetic RESULT FILES, read through words_from_files (the reader the run uses): every record the
    clause lists, a counterexample from each source, a counterexample with a guard not met, every start discarded at
    one charge, section 13's rule; failing input: a reader that takes the whole claim from (A1) alone"""
    base = Path(kdir) if kdir is not None else ORB.KDIR / "c14_records"
    orbit = dict(statements=dict(a0=dict(sym_ok=True, num_ok=None), a1=dict(sym_ok=True, num_ok=True),
                                 a2=dict(sym_ok=False, num_ok=False, counterexample=dict(row="synthetic")),
                                 a3=dict(sym_ok=False, num_ok=True), a4=dict(sym_ok=False, num_ok=False),
                                 a6=dict(sym_ok=True, num_ok=False)))
    rows = []

    def case(name, want, **kw):
        d = base / name
        _syn_write(d, **kw)
        w = words_from_files(d)
        got = want(w)
        rows.append(dict(case=name, ok=bool(got[0]), got=got[1]))
        return w

    def cw(w):
        return {k: v["word"] for k, v in w["claim_parts"].items()}, w["claim"]["word"]

    def rw(w):
        return {k: v["word"] for k, v in w["R_parts"].items()}

    case("baseline", lambda w: (cw(w) == ({"A1": "PROVED WITHIN", "A2a": "PROVED WITHIN", "A2b": "PROVED WITHIN"},
                                          "PROVED WITHIN") and w["R"]["word"] == "PROVED WITHIN"
                                and all(v["word"] in ("NEEDED GIVEN THE OTHERS", "STATED, NOT SCORED")
                                        for v in w["conditions"].values())
                                and w["v2"]["barrier_0.02"]["word"] == "REPRODUCED", cw(w)),
         orbit=orbit, claim=_syn_claim(), R=_syn_R(), B=_syn_B(), v2=_syn_v2())
    case("single orbit statements", lambda w: ({k: v["word"] for k, v in w["single_orbit"].items()} ==
                                               dict(a0="CONFIRMED", a1="CONFIRMED", a2="REFUTED", a3="no word",
                                                    a4="no word", a6="no word", d1="CONFIRMED"),
                                               {k: v["word"] for k, v in w["single_orbit"].items()}), orbit=orbit)
    case("counterexample from C-8", lambda w: (cw(w)[0] == {"A1": "REFUTED", "A2a": "NOT CLOSED", "A2b": "PROVED WITHIN"}
                                               and w["claim_parts"]["A1"]["step"] == "the step of A1", cw(w)),
         claim=_syn_claim([_syn_cx("C-8", A1=True)]))
    case("counterexample from a free start", lambda w: (cw(w) == ({"A1": "REFUTED", "A2a": "REFUTED", "A2b": "REFUTED"},
                                                                  "REFUTED"), cw(w)),
         claim=_syn_claim([_syn_cx("free", A1=True, A2a=True, A2b=True)]))
    case("counterexample from a held start", lambda w: (cw(w)[0] == {"A1": "REFUTED", "A2a": "REFUTED",
                                                                     "A2b": "PROVED WITHIN"}, cw(w)),
         claim=_syn_claim([_syn_cx("held_eig", A1=True, A2a=True)]))
    case("counterexample from a held start without the constraint",
         lambda w: (cw(w)[0] == {"A1": "REFUTED", "A2a": "NOT CLOSED", "A2b": "PROVED WITHIN"}, cw(w)),
         claim=_syn_claim([_syn_cx("held_noeig", A1=True)]))
    case("counterexample with a guard not met", lambda w: (cw(w)[0]["A2a"] == "REFUTED" and cw(w)[0]["A2b"] == "no word",
                                                           cw(w)),
         checks_unmet=("C-10",), claim=_syn_claim([_syn_cx("held_eig", A1=True, A2a=True)]))
    case("counterexample with a guard outside the searches not met",
         lambda w: (cw(w)[0]["A1"] == "no word" and w["claim_parts"]["A1"].get("counterexample_on_file") is not None
                    and "C-16" in w["claim_parts"]["A1"]["why"], cw(w)),
         checks_unmet=("C-16",), claim=_syn_claim([_syn_cx("held_eig", A1=True, A2a=True)]))
    case("Part R: a counterexample with C-23 not met reads REFUTED",
         lambda w: (rw(w)["Ra"] == "REFUTED", rw(w)), checks_unmet=("C-23",), R=_syn_R([_syn_cx("start", Ra=True)]))
    case("every start discarded at one charge", lambda w: (cw(w)[0] == {"A1": "PROVED WITHIN", "A2a": "no word",
                                                                        "A2b": "no word"}, cw(w)),
         claim=_syn_claim(c10_met=False))
    case("(A2b) refuted alone", lambda w: (cw(w) == ({"A1": "PROVED WITHIN", "A2a": "PROVED WITHIN", "A2b": "REFUTED"},
                                                     "PROVED WITHIN"), cw(w)),
         claim=_syn_claim([_syn_cx("free", A2b=True)]))
    case("a step open", lambda w: (cw(w)[0]["A1"] == "NOT CLOSED" and cw(w)[0]["A2a"] == "NOT CLOSED", cw(w)),
         claim=_syn_claim(not_closed=dict(A1=["s3"])))
    case("Part R: a C-20 worst case", lambda w: (rw(w) == {"Ra": "REFUTED", "Rb": "NOT CLOSED", "Rc": "NOT CLOSED"}
                                                 and w["R"]["word"] == "by part", rw(w)),
         R=_syn_R([_syn_cx("C-20 single state", Ra=True)]))
    case("Part R: a start against (Rb)", lambda w: (rw(w) == {"Ra": "PROVED WITHIN", "Rb": "REFUTED", "Rc": "PROVED WITHIN"},
                                                    rw(w)), R=_syn_R([_syn_cx("start", Rb=True)]))
    case("Part R: a start against (Rc) and (Ra)", lambda w: (rw(w) == {"Ra": "REFUTED", "Rb": "NOT CLOSED", "Rc": "REFUTED"},
                                                             rw(w)), R=_syn_R([_syn_cx("start", Ra=True, Rc=True)]))
    case("Part R: a variant with no met start", lambda w: (rw(w)["Ra"] == "no word", rw(w)), R=_syn_R(c23_met=False))
    case("Part R: C-22 not met", lambda w: (rw(w)["Ra"] == "no word" and rw(w)["Rc"] == "no word"
                                            and rw(w)["Rb"] == "NOT CLOSED", rw(w)),
         checks_unmet=("C-22",), R=_syn_R())
    case("conditions", lambda w: (w["conditions"]["B5"]["word"] == "no word" and w["conditions"]["B2"]["word"]
                                  == "NEEDED GIVEN THE OTHERS" and w["conditions"]["B1"]["word"] == "STATED, NOT SCORED",
                                  {k: v["word"] for k, v in w["conditions"].items()}),
         checks_unmet=("C-28",), B=_syn_B())
    vw = lambda w: {k: v["word"] for k, v in w["v2"].items()}  # noqa: E731
    case("section 13", lambda w: (vw(w)["barrier_0.1"] == "DIFFERS" and vw(w)["barrier_0.3"] == "no word"
                                  and vw(w)["barrier_0.5"] == "no word" and vw(w)["end"] == "no word"
                                  and vw(w)["barrier_J0"] == "REPRODUCED", vw(w)),
         v2=_syn_v2(end_agree=False, barrier_01=0.2400))
    case("section 13 with a guard not met", lambda w: (set(vw(w).values()) == {"no word"}, vw(w)),
         checks_unmet=("C-26",), v2=_syn_v2())
    z = CND.law_rule([1e-10, 1e-9], [dict(zero_split=True, d=1e-11, W=1.0)] * 2)
    nf = RIG.set_reader([dict(split=0.1, E=1, met=True), dict(split=0.3, E=1, met=True)])
    rows.append(dict(case="no exponent for 'zero at every charge' or 'not fixed by the selection'",
                     ok=bool(z["exponent"] is None and nf["exponent"] is None)))
    # the failing input: a reader that takes the whole claim from (A1) alone, on a record with (A2a) refuted
    w = case("(A2a) refuted, (A1) proved", lambda w: (w["claim"]["word"] == "REFUTED", cw(w)),
             claim=_syn_claim([_syn_cx("held_eig", A2a=True)]))
    wrong = w["claim_parts"]["A1"]["word"]
    return dict(met=bool(all(r["ok"] for r in rows) and wrong != w["claim"]["word"]), rows=rows,
                failing_input=dict(input="the whole claim taken from (A1) alone", reads=wrong,
                                   fails=_fails(wrong != w["claim"]["word"])))


# ============================================================================ selftest (inputs of its own)
_ok = ORB._ok


def selftest():
    res = []
    inst = dict(m=sp.Rational(5, 4), w=sp.Rational(3, 2), c=sp.Integer(2), a=sp.Rational(7, 5), b=sp.Rational(2, 3),
                P=(sp.Rational(1, 2), -1, sp.Rational(3, 4)), Q=(sp.Rational(-2, 3), sp.Rational(1, 5), 1))
    c1p = dict(PLAN["c1"], seed=8801, m=0.9, w=1.6)
    for name, f in (("C-1", lambda: c_1(c1p, inst)), ("C-2", lambda: c_2(c1p, inst)),
                    ("C-3", lambda: c_3(dict(PLAN["c3"], a=1.3, b=0.4), c1p, inst)),
                    ("C-4", lambda: c_4(dict(PLAN["c4"], a=1.3, b=0.4, c=7.0), c1p, inst)),
                    ("C-5", lambda: c_5(dict(PLAN["c5"], seed=8802, n=200000, a=1.3, b=0.4), c1p, inst)),
                    ("C-6", lambda: c_6(dict(seed=8803), c1p, inst)),
                    ("C-7", lambda: c_7(dict(PLAN["c7"], seed=8804, n=200000, n_haar=50000, f=(0.45,)))),
                    ("C-13", lambda: c_13(dict(PLAN["c13"], seed=8805, n=30, delta=sp.Rational(2, 7)), sym_value=sp.Rational(2, 7))),
                    ("C-15", lambda: c_15(dict(g=(50.0, 2e8), want=(0.2, 1e-4), halfunit=(0.005, 0.005e-4),
                                               author=1e-4, author_halfunit=0.05e-4))),
                    ("C-16", lambda: c_16(dict(r=1.7, m=0.6, w=2.1, bar=1e-9))),
                    ("C-18", lambda: c_18(dict(lam=0.17, n_angles=32, bar=1e-12), sym_value=sp.Rational(17, 100))),
                    ("C-27", lambda: c_27(G=sp.diag(2, 5)))):
        r = f()
        res.append(_ok(f"{name} on inputs of its own: met with its failing input failing", r["met"]
                       and r["failing_input"]["fails"], str({k: v for k, v in r.items() if k in ("max_rel", "num_dev", "worst")})))
    # C-12 on laws of its own
    J = sp.symbols("J", positive=True)
    r = c_12(dict(PLAN["c12"], run=dict(PLAN["c12"]["run"], mix=float(ORB.slope_mp(lambda x: mp.sqrt(x) + x ** (mp.mpf(1) / 4))))),
             laws=dict(J2=(J**3, 3), half1=(sp.sqrt(J / 3) * (1 + 7 * J), sp.Rational(1, 2)),
                       half2=(sp.sqrt(J) * (1 + 50 * J), sp.Rational(1, 2)),
                       mix=(sp.sqrt(J) + J ** sp.Rational(1, 4), sp.Rational(1, 4)), const=(sp.Rational(1, 7) + 0 * J, 0)),
             fails=dict(p=(J ** sp.Rational(47, 100), sp.Rational(1, 2)), log=(sp.sqrt(J) * sp.log(1 / J) ** 2, sp.Rational(1, 2))))
    res.append(_ok("C-12 on laws of its own", r["met"]))
    # the word rules on records of the selftest's own (C-14's own records run only with the checks)
    okc = {c: True for c in sum(GUARDS.values(), [])}
    w_ = dict(A1=dict(word="REFUTED"), A2a=dict(word="NOT CLOSED"), A2b=dict(word="PROVED WITHIN"))
    res.append(_ok("word rules of its own: the whole claim follows (A2a)", word_whole_claim(w_)["word"] == "NOT CLOSED"))
    res.append(_ok("word rules of its own: one path in, one out is no word",
                   word_v2(dict(deciding_in=False, second_in=True, paths_agree=True), ["C-25"], okc)["word"] == "no word"))
    res.append(_ok("word rules of its own: a missing equality is NOT CLOSED",
                   word_part(dict(not_closed=[], equality_ok=False, search_ran=True), ["C-7"], okc)["word"] == "NOT CLOSED"))
    res.append(_ok("word rules of its own: a condition with the toy disagreeing is NOT SHOWN",
                   word_condition("B3", dict(derivation_lost=False, toy_agrees=True), ["C-9"], okc)["word"] == "NOT SHOWN"))
    res.append(_ok("word rules of its own: a confirmed counterexample reads REFUTED before an unmet search check, "
                   "no word with another check unmet",
                   word_part(dict(counterexample=True, refuted_step="s"), ["C-10", "C-7"], {"C-10": False, "C-7": True},
                             SEARCH_GUARDS["A"])["word"] == "REFUTED"
                   and word_part(dict(counterexample=True, refuted_step="s"), ["C-10", "C-7"], {"C-10": True, "C-7": False},
                                 SEARCH_GUARDS["A"])["word"] == "no word"))
    res.append(_ok("word rules of its own: a symbolic path that does not close is not REFUTED without a counterexample",
                   word_single(dict(sym_ok=False, num_ok=False), ["C-1"], okc)["word"] == "no word"))
    # the reader, on synthetic result files of its own (C-14's own cases run only with the checks)
    d = ORB.KDIR / "selftest" / "reader"
    _syn_write(d, claim=_syn_claim([_syn_cx("free", A1=True)]), R=_syn_R([_syn_cx("start", Rc=True)]), v2=_syn_v2())
    w = words_from_files(d)
    res.append(_ok("reader of its own files: (A1) REFUTED with its source, (A2a) NOT CLOSED, (Rc) REFUTED, (Rb) PROVED",
                   w["claim_parts"]["A1"]["word"] == "REFUTED" and w["claim_parts"]["A1"]["sources_of_counterexamples"] == ["free"]
                   and w["claim_parts"]["A2a"]["word"] == "NOT CLOSED" and w["R_parts"]["Rc"]["word"] == "REFUTED"
                   and w["R_parts"]["Rb"]["word"] == "PROVED WITHIN",
                   str({k: v["word"] for k, v in w["claim_parts"].items()})))
    res.append(_ok("C-22's amended rate bar can fail: a rate off by 1e-3 at round-off energy does not pass",
                   (not RIG.rates_within_bar(np.array([1.0, 1.0 + 1e-3]), 1.0, 1e-16))
                   and (not RIG.rates_within_bar(np.array([1.0, 1.0 + 1e-3]), 1.0, 0.0))
                   and RIG.rates_within_bar(np.array([1.0, 1.0 + 1e-8]), 1.0, 1e-16)))
    r20 = c_20(dict(RIG.PLAN_R, inertias=((0.9, 1.3, 1.8), (1.8, 1.3, 0.9)), lam=0.19,
                    c20=dict(RIG.PLAN_R["c20"], eq_seed=8808, eq_n=5000)))
    res.append(_ok("C-20 on inertias of its own, one with the pinned axis the smallest: met, its failing input fails "
                   "on the states that spin about the largest axis", r20["met"] and r20["failing_input"]["fails"]
                   and len(r20["failing_input"]["ratios"]) == 3, str(r20["failing_input"]["ratios"])))
    th = np.random.default_rng(8806).uniform(0, math.pi, 20000)
    d0 = _pinned_turning_dev_sampled(th, np.full(20000, 0.7), 0.2, 0.7, n_times=16)
    d1 = _pinned_turning_dev_sampled(th, 0.7 * (1 + 0.1 * np.random.default_rng(8807).uniform(-1, 1, 20000)), 0.2, 0.7,
                                     n_times=16)
    res.append(_ok("C-24's sampled path on its own phases: one rate turns rigidly, rates spread do not", d0 < 1e-12
                   and d1 > 1e-3, f"{d0:.1e} {d1:.1e}"))
    # the order and the word rules' guards
    order, _ = check_order(Path("/nonexistent"))
    res.append(_ok("the check order lists C-1 to C-29", [c for c, _ in order] == [f"C-{i}" for i in range(1, 30)]))
    # a check that cannot fail: the 'met' rule refuses a check whose failing input does not fail
    r = c_15(dict(g=(50.0,), want=(0.2,), halfunit=(0.005,), author=0.2, author_halfunit=0.5))
    res.append(_ok("a check whose failing input does not fail is not met", not r["met"]))
    print(f"controls selftest: {sum(res)} of {len(res)} passed", flush=True)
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
