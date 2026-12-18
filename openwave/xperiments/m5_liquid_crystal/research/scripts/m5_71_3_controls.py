"""M5.71.3, the checks C-1 to C-21 (m5_71_3_task_details.md, TASK PLANNING section 10), run first by the driver. Each
check calls the same functions the parts use, reads its known answer at the plan's inputs (PLAN_C, the constants of
section 10), and computes its failing input and shows that it fails; a check is met when its known answer is met AND
its failing input fails. Every check takes its constants as an argument, so that the selftest runs it on constants of
its own.

EQUATIONS FIRST
---------------
    C-1  (1/2) tr([G_w, T]^2) = (1/2) w^T I(T) w, I(T) = 2 (2 tr T^2 - 3 T^2); moments (2(1+l)^2, 2(1-l)^2, 8 l^2)
         raw and (0, 0, 8 l^2) projected; failing: the factor 3 as 1, the moment about c 8/9 + 4 l^2 (F5 convention).
    C-2  (G5) T_k : T_l = 2/3 + 2 l^2 cos 2(th_k - th_l) for c_k = c_l = e_L.
    C-3  the mean over one turn of T : S equals (c c^T - 1/3) : S.
    C-4, C-5  torque-free and coupled rigid bodies: the energy and the charge conserved; Euler's middle-axis instability.
    C-6  -sum_mu cos(k_mu a) = -3 + (a^2 / 2) |k|^2 + O(a^4); its extraction from one-wavelength sums.
    C-7, C-20  the structural readers: products of derivatives along two directions; a velocity with a gradient.
    C-8  (E10) m_b^2 = 2 - (1/t) <(T_xx - T_yy)^2>, lam_c its zero; F2 of (E11), (E12) path B.
    C-9  (G8) against the full weight exp[(-E + W J_1) / t] sampled; C-19 d<X>/dW^2 = Cov(X, r) / 2t at W = 0,
         J / W = tr I / 3 free, 8 l^2 pinned.
    C-10 to C-13  the rules of sections 4, 5, 6 on records; C-14 the Hessian by central differences; C-15 the pins and
    the quoted words; C-16 the slope of |n_full - n_slow| in eps; C-17 Poisson brackets of A_ij = p_i p_j + w^2 q_i q_j;
    C-18 1 - (2 l^2 / t) Var(cos 2 th) = 0 at l = sqrt t; C-21 (F9) split 2 l |z|, angle arg(z) / 2.

EQUATION-TO-CODE MAP
--------------------
    C-1 (G3), (G2)               c_1        C-12 the comparison reader      c_12 (through words_from_files)
    C-2 (G5)                     c_2        C-13 the count reader           c_13 (through words_from_files)
    C-3 the averaging instrument c_3        C-14 the five-component Hessian c_14
    C-4 the rigid-body integrator c_4       C-15 the frozen files, the review c_15
    C-5 the coupled integrator   c_5        C-16 the order of the average   c_16
    C-6 the gradient expansion   c_6        C-17 the line of section 9      c_17
    C-7 the structural reader    c_7        C-18 the pinned mean field      c_18
    C-8 the free mean field      c_8        C-19 the rate response, solver  c_19
    C-9 the Gaussian step        c_9        C-20 the kinetic reader         c_20
    C-10 the condition reader    c_10       C-21 the block-average reader   c_21
    C-11 the law rule            c_11       the order of the checks         check_order

MODES
-----
    python3 -I m5_71_3_controls.py --selftest      (every check on constants of its own; nothing at the plan's inputs)
    (the checks run at the plan's inputs only from the driver m5_71_3_run.py)
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.dont_write_bytecode = True  # before the first import of a sibling: no bytecode beside the tracked scripts
import m5_71_3_readers as RD  # noqa: E402
import m5_71_3_uniform as UNI  # noqa: E402
import m5_71_3_entities as ENT  # noqa: E402
import m5_71_3_meanfield as MF  # noqa: E402

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import shutil  # noqa: E402
import tempfile  # noqa: E402

import numpy as np  # noqa: E402
import sympy as sp  # noqa: E402
from scipy.optimize import minimize_scalar  # noqa: E402

CodeFault = RD.CodeFault
_ok = RD._ok

# ============================================================================ the plan's inputs (section 10)
PLAN_C = {
    "C-1": dict(lams=(0.25, 0.30), n=100, bar=1e-12, seed=71311),
    "C-2": dict(n=100, bar=1e-12, lam=0.25, tilt=0.1, seed=71311),
    "C-3": dict(lam=0.25, bar=1e-12, n_turn=4096, seed=71311, fail_min=0.1),
    "C-4": dict(lam=0.25, W=1.0, turns=50, rtol=1e-12, atol=1e-14, steady=1e-10, drift=1e-12, perturb=1e-6, depart=1e-2),
    "C-5": dict(sides=(3, 4), lams=(0.25, 0.30), K=1.0, eps=1e-2, turns=200, bar=1e-10, tilt=0.3, seed=71312,
                Kp=0.3, rtol=1e-12, atol=1e-14),
    "C-6": dict(Ls=(16, 32, 64, 128, 256, 512, 1024), bar=1e-8, slope=2.0, slope_bar=0.05,
                directions=((1.0, 0.0, 0.0), (1.0, 1.0, 0.0))),
    "C-7": dict(order=4),
    "C-8": dict(t=0.12, lam=0.25, grids=(56, 80), lam_c=0.3139421228027234, lam_c_bar=1e-8, mb2_ratio=0.36434464078408235,
                F2=0.11007448248371354,
                mb2_bar=1e-12, decimals=dict(lam_c=8, mb2_ratio=8), coupling_fail=1.5),
    "C-9": dict(n=1_000_000, seed=71313, rates=(0.1, 0.3, 0.5), t=0.12, lams=(0.25, 0.30), n_se=5.0, grid=56),
    "C-10": dict(k=0.75, I0=0.8, kap=0.4, family=np.linspace(0.05, 0.9, 12).tolist(), W=0.7),
    "C-11": dict(k=0.75, I0=0.8, kap=0.4, ks=sp.Symbol("k_s", positive=True)),
    "C-12": dict(),
    "C-13": dict(),
    "C-14": dict(k=0.75, I0=0.8, tau=1.0, g_min=1.5, g_saddle=0.0, J=1e-6, h="1e-4"),
    "C-15": dict(),
    "C-16": dict(sides=(3, 4), lams=(0.25, 0.30), eps=(1e-4, 3e-4, 1e-3), K=1.0, seed=71312, slope=1.0, bar=0.15,
                 rtol=1e-12, atol=1e-14),
    "C-17": dict(ABC=(-1, 1, 1)),
    "C-18": dict(t=0.12, bar=1e-8, lams_print=(0.25, 0.30, 0.34, 0.35, 0.40)),
    "C-19": dict(t=0.12, lams=(0.25, 0.30), bar=1e-10, rates=(0.1, 0.3, 0.5), grid=56, solver_bar=1e-10),
    "C-20": dict(order=2),
    "C-21": dict(n=27, lam=0.25, bar=1e-14, seed=71311),
}
# the review's words quoted by the plan, with where they stand (read again on the PDF pages: K/c15_pdf_pages.json);
# a passage of a table is matched as ordered tokens in the table's first column, never elsewhere
PASSAGES = [
    dict(text="projected clock kinetic term", place="prose"),
    dict(text="the derivative projected onto the minor plane", place="prose"),
    dict(text="replacing the raw rotational term", place="prose"),
    dict(text="the common tilts are neutral", place="prose"),
    dict(text="geometric-mean form of the coupling", place="prose"),
    dict(text="A pair kernel bilinear in the tensor gives a gradient expansion quadratic at every order", place="prose"),
    dict(text="which this model does not compute", place="prose"),
    dict(text="condenses once its chemical potential reaches the pion mass", place="prose"),
    dict(text="This is the clock law of Sec. 6", place="prose"),
    dict(text="the two tilt generators close on the clock's own rotation", place="prose"),
    dict(text="The clock in a gauged chiral sector (S)", place="prose"),
    dict(text="G3, charged tilts (S)", place="prose"),
    dict(text="static δ = 0, a clock opens it", place="Table 1"),
    dict(text="own phases at one frequency", place="Table 1"),
    dict(text="light minor block", place="Table 1"),
    dict(text="superfluid, gapped minor block", place="Table 1"),
    dict(text="charged tilts gapped (no escape)", place="Table 1"),
    dict(text="ln g ≈ 24.5, no large number", place="Table 1"),
    dict(text="clock branch protected: tilts gapped, rotor barred", place="Table 4"),
    dict(text="clock: one frequency, own phases", place="Table 4"),
]
TABLES = {"Table 1": dict(start="what the parent needs", end="Table 1:", col=27),
          "Table 4": dict(start="level, and what it needs", end="Table 4:", col=28)}


def match_passage(p, lines):
    """prose: the whitespace-normalized passage inside the whitespace-normalized text; table: the passage's tokens in
    order and contiguous in the token stream of the table's first column (the block from its header to its caption);
    returns the line numbers of the match (1-based) or None"""
    norm = lambda x: " ".join(x.replace("\u2019", "'").split())  # noqa: E731
    if p["place"] == "prose":
        want = norm(p["text"])
        for k in (1, 2, 3):
            for i in range(len(lines)):
                if want in norm(" ".join(lines[i:i + k])):
                    return list(range(i + 1, i + k + 1))
        return None
    t = TABLES[p["place"]]
    i0 = next((i for i, ln in enumerate(lines) if t["start"] in ln), None)
    i1 = next((i for i, ln in enumerate(lines) if i0 is not None and i > i0 and ln.strip().startswith(t["end"])), None)
    if i0 is None or i1 is None:
        return None
    stream = []
    for i in range(i0 + 1, i1):
        for tok in lines[i][:t["col"]].replace("\u2019", "'").split():
            stream.append((tok, i + 1))
    want = p["text"].split()
    toks = [s for s, _ in stream]
    for j in range(len(toks) - len(want) + 1):
        if toks[j:j + len(want)] == want:
            return sorted({stream[j + k][1] for k in range(len(want))})
    return None


def _fail(fails, **kw):
    return dict(fails=bool(fails), **kw)


# ============================================================================ C-1 (G3), (G2)
def c_1(P=PLAN_C["C-1"]):
    s = sp.symbols("s0:5", real=True)
    T = sp.Matrix([[s[0], s[3], s[4]], [s[3], s[1], s[2]], [s[4], s[2], -s[0] - s[1]]])
    w = sp.Matrix(sp.symbols("w0:3", real=True))
    G = sp.Matrix([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    lhs = ((G * T - T * G) ** 2).trace() / 2
    I = 2 * (2 * (T * T).trace() * sp.eye(3) - 3 * T * T)
    sym_ok = RD.sym_zero(lhs - (w.T * I * w)[0] / 2)
    I1 = 2 * (2 * (T * T).trace() * sp.eye(3) - 1 * T * T)
    lam = sp.Symbol("lambda", positive=True)
    Tb = sp.diag(lam - sp.Rational(1, 3), -lam - sp.Rational(1, 3), sp.Rational(2, 3))
    mom = [sp.factor((2 * (2 * (Tb * Tb).trace() * sp.eye(3) - 3 * Tb * Tb))[i, i]) for i in range(3)]
    mom_ok = all(RD.sym_zero(a - b) for a, b in zip(mom, (2 * (1 + lam) ** 2, 2 * (1 - lam) ** 2, 8 * lam**2)))
    # the projected moments in sympy: the moving plane's minor block of T_b turned about each body axis
    Wr, tt = sp.symbols("W t", real=True)
    proj = []
    for u in (sp.Matrix([1, 0, 0]), sp.Matrix([0, 1, 0]), sp.Matrix([0, 0, 1])):
        Ku = sp.Matrix([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
        Rt = sp.eye(3) + sp.sin(Wr * tt) * Ku + (1 - sp.cos(Wr * tt)) * Ku * Ku
        T_t = Rt * Tb * Rt.T
        n = Rt * sp.Matrix([0, 0, 1])
        Pp = sp.eye(3) - n * n.T
        Bt = Pp * T_t * Pp - (Pp * T_t * Pp).trace() / 2 * Pp
        X = (Pp * Bt.diff(tt) * Pp).subs(tt, 0)
        proj.append(sp.simplify(sp.expand_trig((X * X).trace()) / Wr**2))
    proj_sym_ok = all(RD.sym_zero(a - b) for a, b in zip(proj, (0, 0, 8 * lam**2)))
    # the failing input: the instrument itself with the factor 3 replaced by 1
    lv = P["lams"][0]
    mom_f = float(ENT.inertia_G3(ENT.body_T(lv), factor=1)[2, 2]) / 2
    kc_f = ENT.kinetic_coefficient(factor=1)
    fails = abs(mom_f - 4 * lv * lv) > 1e-3 and abs(mom_f - (8 / 9 + 4 * lv * lv)) <= 1e-12 and kc_f is None
    rng = np.random.default_rng(P["seed"])
    worst_raw = worst_proj = 0.0
    proj_rows = []
    for lv in P["lams"]:
        pm = ENT.moments_proj(lv)
        proj_rows.append(dict(lam=lv, projected=pm.tolist()))
        for R in ENT.haar(rng, P["n"]):
            Tn = ENT.entity_T(R, lv)
            wv = rng.normal(size=3)
            X = ENT.gen(wv) @ Tn - Tn @ ENT.gen(wv)
            worst_raw = max(worst_raw, abs(0.5 * np.trace(X @ X) - 0.5 * wv @ ENT.inertia_G3(Tn) @ wv) /
                            max(abs(0.5 * np.trace(X @ X)), 1e-300))
            wl, vl = np.linalg.eigh(Tn)
            n = vl[:, int(np.argmax(wl))]
            Pp = np.eye(3) - np.outer(n, n)
            B = Pp @ Tn @ Pp - 0.5 * np.trace(Pp @ Tn @ Pp) * Pp
            Y = Pp @ (ENT.gen(wv) @ B - B @ ENT.gen(wv)) @ Pp
            Iproj = R @ np.diag([0, 0, 8 * lv * lv]) @ R.T
            worst_proj = max(worst_proj, abs(0.5 * np.trace(Y @ Y) - 0.5 * wv @ Iproj @ wv) /
                             max(abs(0.5 * np.trace(Y @ Y)), 1e-300))
    proj_ok = all(np.allclose(r["projected"], [0, 0, 8 * r["lam"] ** 2], atol=1e-8) for r in proj_rows)
    known = bool(sym_ok and mom_ok and proj_ok and proj_sym_ok and worst_raw <= P["bar"] and worst_proj <= P["bar"])
    return dict(met=bool(known and fails), known=known, sym_identity=sym_ok, moments_sym=[str(m) for m in mom],
                projected=proj_rows, worst_raw=worst_raw, worst_projected=worst_proj,
                projected_sym=[str(x) for x in proj],
                failing_input=_fail(fails, moment_c_F5=mom_f, note="the factor 3 replaced by 1 in the instrument"))


# ============================================================================ C-2 (G5)
def c_2(P=PLAN_C["C-2"]):
    st = ENT.steps_Da(P["lam"], None)
    g5 = [s for s in st["steps"] if s["name"] == "Da.G5"][0]
    rng = np.random.default_rng(P["seed"])
    worst = 0.0
    for _ in range(P["n"]):
        a, b = rng.uniform(-4, 4, 2)
        Tk, Tl = ENT.entity_T(ENT.rot([0, 0, 1], a), P["lam"]), ENT.entity_T(ENT.rot([0, 0, 1], b), P["lam"])
        worst = max(worst, abs(float(np.tensordot(Tk, Tl)) - (2 / 3 + 2 * P["lam"] ** 2 * math.cos(2 * (a - b)))))
    # the failing input: one long axis tilted by 0.1 rad: T_k : T_l is not of the form (G5) at any phase offset
    off = []
    for a in np.linspace(0, np.pi, 7):
        Tk = ENT.entity_T(ENT.rot([0, 0, 1], a), P["lam"])
        Tl = ENT.entity_T(ENT.rot([1, 0, 0], P["tilt"]) @ ENT.rot([0, 0, 1], 0.0), P["lam"])
        off.append(abs(float(np.tensordot(Tk, Tl)) - (2 / 3 + 2 * P["lam"] ** 2 * math.cos(2 * a))))
    fails = max(off) > 1e-3
    known = bool(g5["sym_ok"] and worst <= P["bar"])
    return dict(met=bool(known and fails), known=known, sympy=g5["sym_ok"], worst=worst,
                failing_input=_fail(fails, largest_departure=max(off)))


# ============================================================================ C-3 the averaging instrument
def c_3(P=PLAN_C["C-3"]):
    rng = np.random.default_rng(P["seed"])
    A = rng.normal(size=(3, 3))
    S = A + A.T
    S -= np.trace(S) / 3 * np.eye(3)
    U = np.diag([-1 / 3, -1 / 3, 2 / 3])
    f = lambda t: float(np.tensordot(ENT.entity_T(ENT.rot([0, 0, 1], t), P["lam"]), S))  # noqa: E731
    full = ENT.turn_average(f, P["n_turn"])
    quarter = ENT.turn_average(f, P["n_turn"], frac=0.25)
    err = abs(full - float(np.tensordot(U, S)))
    qerr = abs(quarter - float(np.tensordot(U, S)))
    # the failing input is read against the check's own bar (it must depart by more than 1e-12); P["fail_min"] is no
    # longer read (a constant of the code that the plan does not give: the defect of C-3's first try)
    fails = qerr > P["bar"]
    return dict(met=bool(err <= P["bar"] and fails), known=bool(err <= P["bar"]), error=err,
                failing_input=_fail(fails, quarter_turn_departure=qerr, bar=P["bar"],
                                    plan_time=("0.32, the probe P2's departure for another fixed tensor S "
                                               "(seed 71301)")))


# ============================================================================ C-4 the rigid-body integrator
def c_4(P=PLAN_C["C-4"]):
    I = ENT.moments_raw(P["lam"])
    T_end = P["turns"] * 2 * np.pi / P["W"]
    sol, _ = ENT.integrate_body(np.eye(3), [0, 0, P["W"]], I, T_end, P["rtol"], P["atol"])
    d = ENT.steady_dev(sol, I, [0, 0, P["W"]])
    known = bool(d["steady"] <= P["steady"] and d["energy_drift"] <= P["drift"] and d["L_drift"] <= P["drift"])
    w0 = [P["perturb"], P["W"], 0.0]
    sol2, _ = ENT.integrate_body(np.eye(3), w0, I, T_end, P["rtol"], P["atol"])
    d2 = ENT.steady_dev(sol2, I, w0)
    fails = d2["rate_dev"] > P["depart"]
    return dict(met=bool(known and fails), known=known, steady=d, failing_input=_fail(fails, departure=d2["rate_dev"]))


# ============================================================================ C-5 the coupled integrator
def c_5(P=PLAN_C["C-5"]):
    rng = np.random.default_rng(P["seed"])
    rows, known, fails_all = [], True, True
    for n in P["sides"]:
        pairs = ENT.cubic_pairs(n)
        N = n**3
        for lam in P["lams"]:
            Ic = ENT.moments_raw(lam)[2]
            W = math.sqrt(6 * P["K"] / (Ic * P["eps"]))
            T_end = P["turns"] * 2 * np.pi / W
            ph = rng.uniform(0, np.pi, N)
            ax = rng.normal(size=(N, 3))
            free_R = np.array([ENT.rot(a, P["tilt"]) @ ENT.rot([0, 0, 1], p) for a, p in zip(ax, ph)])
            pin_R = np.array([ENT.rot([0, 0, 1], p) for p in ph])
            S = rng.normal(size=(3, 3))
            S = S + S.T
            for pinned, R0 in ((False, free_R), (True, pin_R)):
                m = ENT.Coupled(pairs, N, lam, P["K"], pinned=pinned)
                r = ENT.coupled_run(m, m.start(R0, W), T_end, P["rtol"], P["atol"])
                mf = ENT.Coupled(pairs, N, lam, P["K"], pinned=pinned, extra=(P["Kp"], S))
                rf = ENT.coupled_run(mf, mf.start(R0, W), T_end, P["rtol"], P["atol"])
                ok = r["energy_drift"] <= P["bar"] and r["charge_drift"] <= P["bar"]
                fl = rf["charge_drift"] > 1e3 * P["bar"]
                known, fails_all = known and ok, fails_all and fl
                rows.append(dict(N=N, lam=lam, pinned=pinned, energy_drift=r["energy_drift"],
                                 charge_drift=r["charge_drift"], failing_charge_drift=rf["charge_drift"], nfev=r["nfev"]))
    return dict(met=bool(known and fails_all), known=bool(known), rows=rows, failing_input=_fail(fails_all))


# ============================================================================ C-6 the gradient-expansion instrument
def c_6(P=PLAN_C["C-6"]):
    a = sp.Symbol("a", positive=True)
    k = sp.symbols("k0:3", real=True)
    closed = -sum(sp.cos(kk * a) for kk in k)
    c2 = sp.series(closed, a, 0, 3).removeO().coeff(a, 2)
    exact = RD.sym_zero(c2 - sum(kk**2 for kk in k) / 2)
    rows, known, fails = [], bool(exact), True
    for d in P["directions"]:
        E = [ENT.scalar_wave_energy(L, d) for L in P["Ls"]]
        ex = ENT.extract_a2(P["Ls"], [e[0] for e in E], [e[1] for e in E], -3.0, rel=[e[2] for e in E])
        E2 = [ENT.scalar_wave_energy(L, d, count_twice=True) for L in P["Ls"]]
        ex2 = ENT.extract_a2(P["Ls"], [e[0] for e in E2], [e[1] for e in E2], -3.0, rel=[e[2] for e in E2])
        rel = abs(ex["coefficient"] / 0.5 - 1)
        sl = ex["remainder_slope"]
        ok = rel <= P["bar"] and sl is not None and abs(sl - P["slope"]) <= P["slope_bar"]
        fl = abs(ex2["coefficient"] / 0.5 - 1) > P["bar"]
        known, fails = known and ok, fails and fl
        rows.append(dict(direction=d, coefficient=ex["coefficient"], relative=rel, remainder_slope=sl,
                         twice=ex2["coefficient"]))
    return dict(met=bool(known and fails), known=bool(known), sympy_a2=str(c2), rows=rows, failing_input=_fail(fails))


# ============================================================================ C-7 the structural reader, static
def c_7(P=PLAN_C["C-7"], g4=None):
    o = P["order"]
    t3, dg = ENT.structural_read(ENT.toy_three_site(), o), ENT.structural_read(ENT.toy_diagonal_pair(), o)
    ct = ENT.commutator_test(ENT.toy_commutator, o)
    g4 = g4 if g4 is not None else (lambda: ENT.member_bonds(1)[0])
    gr = ENT.structural_read(g4(), o)
    known = bool(t3["mixed"] and dg["mixed"] and ct["commutator"] and not gr["mixed"])
    f3 = ENT.structural_read(ENT.toy_three_site(), o, one_direction_only=True)
    fd = ENT.structural_read(ENT.toy_diagonal_pair(), o, one_direction_only=True)
    fails = not f3["mixed"] and not fd["mixed"]
    return dict(met=bool(known and fails), known=known, three_site=len(t3["mixed"]), diagonal=len(dg["mixed"]),
                commutator=ct, g4_mixed=len(gr["mixed"]), failing_input=_fail(fails))


# ============================================================================ C-8 the free mean field
def c_8(MS, P=PLAN_C["C-8"]):
    out = {}
    for n in P["grids"]:
        g = MF.FullGrid(MS, n)
        lc = MF.lambda_c(g, P["t"], 0.2)
        mb = {}
        for lam in (0.0, P["lam"]):
            wt = MF.Weight(g, lam, P["t"])
            h = wt.solve(np.array([1.0, 0.0]), 0.0)
            mb[lam] = wt.stats(h, 0.0)["mb2"]
        out[n] = dict(lam_c=lc, mb2_ratio=mb[P["lam"]] / mb[0.0], mb2=mb[P["lam"]])
    n0, n1 = P["grids"]
    # F2 of the Legendre form at lam: the stored number came from M5.71.1's frozen path B (its nematic root and pathB);
    # read here with those frozen functions, on the first grid
    ens = MS.Grid(n0).ensemble(P["lam"])
    s_root = MS.s_root_grid(ens, P["t"])
    F2 = MS.pathB(ens, P["t"], (s_root / P["t"], 0.0))["F2"]
    known = abs(out[n0]["lam_c"] - P["lam_c"]) <= P["lam_c_bar"] and \
        abs(out[n0]["mb2_ratio"] - P["mb2_ratio"]) <= P["mb2_bar"] and abs(F2 - P["F2"]) <= P["mb2_bar"]
    change = {k: abs(out[n1][k] - out[n0][k]) for k in ("lam_c", "mb2_ratio")}
    grid_ok = all(change[k] <= 0.1 * 10.0 ** (-P["decimals"][k]) for k in change)
    lf = MF.lambda_c(MF.FullGrid(MS, n0), P["t"], 0.05, coupling=P["coupling_fail"])
    fails = abs(lf - P["lam_c"]) > P["lam_c_bar"]
    return dict(met=bool(known and grid_ok and fails), known=bool(known), grids=out, change=change, grid_ok=bool(grid_ok),
                F2=F2, F2_stored=P["F2"], paths=dict(lam_c="this task's weight (G8) at W = 0",
                                                     mb2_ratio="this task's weight (G8) at W = 0",
                                                     F2="M5.71.1's frozen s_root_grid and pathB"),
                grid_half_of_E_mf="evaluated in the part E-mf (control_parts), met only with this file",
                failing_input=_fail(fails, lam_c_other_coupling=lf))


# ============================================================================ C-9 the Gaussian step
def c_9(MS, P=PLAN_C["C-9"]):
    g = MF.FullGrid(MS, P["grid"])
    rows, known, fails = [], True, False
    for lam in P["lams"]:
        for i, W in enumerate(P["rates"]):
            for term in ("raw", "projected"):
                s = MF.sample_full(lam, P["t"], W, P["n"], P["seed"] + 0 * i, term)
                cv = MF.config_values(g, lam, P["t"], W, term)
                cd = MF.config_values(g, lam, P["t"], W, term, drop_rate=True)
                keys = ("T2LL", "J_over_W") if term == "raw" else ("J_over_W",)
                z = {k: abs(s[k][0] - cv[k]) / s[k][1] for k in keys}
                zf = {k: abs(s[k][0] - cd[k]) / s[k][1] for k in keys}
                ok = all(v <= P["n_se"] for v in z.values())
                known = known and ok
                if W == max(P["rates"]) and term == "raw":
                    fails = fails or any(v > P["n_se"] for v in zf.values())
                rows.append(dict(lam=lam, rate=W, term=term, z=z, z_dropped=zf, ess=s["ess"]))
    return dict(met=bool(known and fails), known=bool(known), rows=rows, failing_input=_fail(fails))


# ============================================================================ C-10 the condition reader
def _items_with(parts, folder):
    """a temporary items folder with every check met (the reader is under test, not the guards) and the given parts"""
    folder = Path(folder)
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    for i in range(1, 22):
        RD.write_json(folder / f"check_C-{i}.json", dict(id=f"C-{i}", status="done", met=True))
    for k, res in parts.items():
        RD.write_json(folder / f"part_{k}.json", dict(part=k, status="done", result=res))
    return folder


def b2_first_plan(fam):
    """the failing input of C-10: the first plan's rule of B2 ("a term that does not vanish with the split"): MET when
    the kinetic energy is quadratic in the split or vanishes; LACKS when it does not vanish with the split; no word
    otherwise"""
    s = np.array([f["split"] for f in fam["family"]])
    ke = np.array([f["KE"] for f in fam["family"]])
    if np.all(np.abs(ke) <= 1e-300):
        return "MET"
    q = np.polyfit(np.log(s), np.log(np.abs(ke)), 1)[0]
    if abs(q - 2) <= 1e-6:
        return "MET"
    if abs(q) <= 1e-6:
        return "LACKS"
    return "no word"


def c_10(L, P=PLAN_C["C-10"], U_part=None, folder=None):
    """the condition reader on member U (U-pin raw and U-five raw, computed by member U's own part functions), M5.71.2's
    toys rebuilt for B2 and B3, synthetic records for NOT READ and NOT SHOWN, all read through words_from_files"""
    Up = U_part if U_part is not None else UNI.part_U(L, log=lambda m: None)
    folder = folder or (RD.KDIR / "cache" / "c10_items")
    w = RD.words_from_files(_items_with(dict(U=Up), folder))["conditions"]
    wp = {b: v["word"] for b, v in w["U-pin|raw"]["words"].items()}
    w5 = w["U-five|raw"]["words"]["B5"]["word"]
    u_ok = wp == dict(B1="MET", B2="MET", B3="MET", B4="MET", B5="MET BY A STATED PIN", law="THE LAW") and w5 == "LACKS"
    I0, W = P["I0"], P["W"]
    toys = {"d^2": lambda d: d * d, "I0": lambda d: I0 + 0 * d, "I0 d": lambda d: I0 * d, "I0 d^3": lambda d: I0 * d**3,
            "0": lambda d: 0 * d}
    fams = {k: dict(family=[dict(split=d, KE=f(d) * W * W, I=d * d, Omega=W) for d in P["family"]]) for k, f in toys.items()}
    tw = {k: RD.read_B2(f)["word"] for k, f in fams.items()}
    toy_ok = tw == {"d^2": "MET", "I0": "LACKS", "I0 d": "LACKS", "I0 d^3": "LACKS", "0": "LACKS"}
    b3 = RD.read_B3(dict(split_at_J0=0.0, scale=1.0, curvature_exact=True,
                         curvature=float(sp.diff(P["kap"] * sp.Symbol("d") ** 4, "d", 2).subs("d", 0))))
    syn = dict(conditions=[dict(key="syn|one", member="U", variant="U-pin", term="raw",
                                B2=dict(family=[dict(split=0.3, KE=1.0, I=0.09, Omega=1.0)] * 3))],
               routes=dict(Ub=dict(steps=[dict(name=n, kind=k, ok=(n != "Ub.sector")) for n, k in RD.ROUTES["Ub"]])))
    ws = RD.words_from_files(_items_with(dict(U=syn), Path(folder).parent / "c10_syn"))["conditions"]["syn|one"]["words"]
    syn_ok = ws["B2"]["word"] == "NOT SHOWN"
    syn2 = dict(syn, routes=dict(Ub=dict(steps=[dict(name=n, kind=k, ok=True) for n, k in RD.ROUTES["Ub"]])))
    ws2 = RD.words_from_files(_items_with(dict(U=syn2), Path(folder).parent / "c10_syn2"))["conditions"]["syn|one"]["words"]
    syn_ok = syn_ok and ws2["B2"]["word"] == "NOT READ"
    known = bool(u_ok and toy_ok and b3["word"] == "LACKS" and syn_ok)
    fw = {k: b2_first_plan(f) for k, f in fams.items()}
    fails = fw != {"d^2": "MET", "I0": "LACKS", "I0 d": "LACKS", "I0 d^3": "LACKS", "0": "LACKS"}
    return dict(met=bool(known and fails), known=known, U_pin=wp, U_five_B5=w5, toys=tw, B3_quartic=b3["word"],
                note=("U-pin's B5 (MET BY A STATED PIN) rests on a computed state, the least of E_J in the sector at "
                      "fixed charge from 20 starts; U-five's B5 (LACKS) on a computed state, the Hessian at finite "
                      "charge. A miss of either would mean that state reads otherwise than the record expects: C-10 "
                      "then fails, and every word of section 4 reads no word"),
                synthetic=dict(not_shown=ws["B2"]["word"], not_read=ws2["B2"]["word"]),
                failing_input=_fail(fails, first_plan_rule=fw))


# ============================================================================ C-11 the law rule, rebuilt
def toy_select(V, I, J):
    """least V + J^2 / 4I at fixed J over ln d (bounded scalar minimization), the rate J / 2I"""
    f = lambda x: (V(math.exp(x)) + J * J / (4 * I(math.exp(x)))) / J  # noqa: E731
    r = minimize_scalar(f, bounds=(-30, 3), method="bounded", options=dict(xatol=1e-13, maxiter=2000))
    d = math.exp(r.x)
    return d, J / (2 * I(d))


def c_11(P=PLAN_C["C-11"]):
    k, I0, kap = P["k"], P["I0"], P["kap"]
    Js = np.array(RD.LAW_JS)
    rows = {}
    for name, V, I in (("T-half", lambda d: k * d * d / 2, lambda d: I0 * d * d),
                       ("T-third", lambda d: kap * d**4, lambda d: I0 * d * d),
                       ("cubic", lambda d: k * d**3, lambda d: I0 * d)):
        sel = [toy_select(V, I, J) for J in Js]
        rows[name] = dict(rule=RD.law_rule(Js, [s[0] for s in sel], [s[1] for s in sel]),
                          alone=RD.law_rule(Js, [s[0] for s in sel], [s[1] for s in sel], exponent_alone=True))
    syn = RD.law_rule(Js, Js**0.49, 0.6 + 0 * Js)
    ks, J, lam = P["ks"], sp.Symbol("J", positive=True), sp.Symbol("lambda", positive=True)
    E = ks * lam**2 / 2 + J**2 / (16 * lam**2)
    sol = [s for s in sp.solve(sp.diff(E, lam), lam) if s.is_positive][0]
    rate = sp.simplify(J / (8 * sol**2))
    r5 = bool(RD.leading_exponent(sol, J)["power"] == sp.Rational(1, 2) and RD.sym_zero(rate - sp.sqrt(ks / 8)))
    known = bool(rows["T-half"]["rule"]["word"] == "THE LAW" and rows["T-third"]["rule"]["word"] == "NOT THE LAW"
                 and rows["cubic"]["rule"]["word"] == "NOT THE LAW" and syn["word"] == "NOT THE LAW" and r5)
    fails = rows["cubic"]["alone"]["word"] == "THE LAW"
    return dict(met=bool(known and fails), known=known, toys={k_: v["rule"] for k_, v in rows.items()}, J049=syn,
                R5=dict(split=str(sol), rate=str(rate), ok=r5), failing_input=_fail(fails, cubic_alone=rows["cubic"]["alone"]))


# ============================================================================ C-12 the comparison reader
def c_12(P=PLAN_C["C-12"], folder=None):
    kk, aa = sp.symbols("k a", positive=True)
    expr = RD.IKIN + 3 * kk * aa**2 / 4 * RD.IGRAD
    neg = RD.IKIN - 3 * kk * aa**2 / 4 * RD.IGRAD
    t_rep = RD.term_record("S", "gradient", expr, 3 * kk * aa**2 / 4, order="a^2", numeric_ok=True)
    t_abs = RD.term_record("S", "R-curv", expr, 0, order="a^4")
    t_und = RD.term_record("S2", "gradient", expr, 3 * kk * aa**2 / 4, order="a^2", numeric_ok=True)
    t_und["open_choices"] = dict(first=RD.reduce_term(expr, RD.IGRAD, 0), second=RD.reduce_term(RD.IKIN, RD.IGRAD, 0))
    t_neg = RD.term_record("S3", "gradient", neg, 3 * kk * aa**2 / 4, order="a^2", numeric_ok=True)
    folder = folder or (RD.KDIR / "cache" / "c12_items")
    w = RD.words_from_files(_items_with(dict(compare=dict(terms=[t_rep, t_abs, t_und, t_neg])), folder))["comparison"]
    got = {k: v["word"] for k, v in w.items()}
    known = got == {"S|gradient": "REPRODUCES", "S|R-curv": "DIFFERS", "S2|gradient": "UNDERDETERMINED",
                    "S3|gradient": "DIFFERS"}
    fails = RD.read_term_no_coeff(t_neg)["word"] == "REPRODUCES"
    return dict(met=bool(known and fails), known=bool(known), words=got, failing_input=_fail(fails))


# ============================================================================ C-13 the count reader
def c_13(P=PLAN_C["C-13"], folder=None):
    """the count reader through words_from_files on synthetic records: terms p, q present with their coefficients, s
    absent, x not shown; a tally for each outcome, one where two apply, and one NOT DECIDED from a term not shown"""
    kk = sp.Symbol("k", positive=True)
    expr = 2 * kk * RD.IGRAD + 3 * RD.IKIN
    terms = [dict(RD.term_record("S", "gradient", expr, 2 * kk, numeric_ok=True), key="S|p"),
             dict(RD.term_record("S", "R-can", expr, 3), key="S|q"),
             dict(RD.term_record("S", "R-curv", expr, 0), key="S|s"),
             dict(RD.term_record("S", "R-can", expr, 5), key="S|x")]
    base = dict(inputs=dict(p=dict(term="S|p"), q=dict(term="S|q"), r=dict(term=None), s=dict(term="S|s")))
    g1 = [dict(inputs=["p", "q"], member_numbers=["m"], relation="p = q^2")]
    g2 = [dict(inputs=["p"], member_numbers=["m"]), dict(inputs=["q"], member_numbers=["n"])]
    Js = list(RD.LAW_JS)
    kq, I0 = 0.7, 1.1
    dl = [(J * J / (2 * kq * I0)) ** 0.25 for J in Js]
    conds = [dict(key="L", member="E-mech", variant="E-mech pinned", term="raw",
                  law=dict(Js=Js, splits=dl, rates=[J / (2 * I0 * d * d) for J, d in zip(Js, dl)])),
             dict(key="N", member="E-mech", variant="E-mech pinned", term="raw",
                  law=dict(Js=Js, splits=[0.4] * len(Js), rates=Js))]
    tallies = [dict(base, key="fix", groups=g1, law_from="N"), dict(base, key="pred", groups=g2, law_from="L",
                                                                    differences=["x"]),
               dict(base, key="reb", groups=g2, law_from="L"), dict(base, key="no", groups=g2, law_from="N"),
               dict(base, key="two", groups=g1, law_from="L", differences=["x"]),
               dict(base, key="nd", groups=g2, law_from="N", inputs=dict(base["inputs"], q=dict(term="S|x")))]
    folder = folder or (RD.KDIR / "cache" / "c13_items")
    routes = {c: dict(steps=[dict(name=n, kind=k, ok=True) for n, k in RD.routes_table()[c]]) for c in ("Da",)}
    w = RD.words_from_files(_items_with(dict(Emech=dict(conditions=conds, routes=routes), compare=dict(terms=terms),
                                             count=dict(tallies=tallies)), folder))["count"]
    got = {k: v.get("outcomes") for k, v in w.items()}
    known = got == {"fix": ["FIXES AN INPUT"], "pred": ["PREDICTS A DIFFERENCE"], "reb": ["REBUILDS WITH MORE FREEDOM"],
                    "no": ["DOES NOT GIVE THE LAW"], "two": ["FIXES AN INPUT", "PREDICTS A DIFFERENCE"],
                    "nd": ["NOT DECIDED"]}
    t2 = dict(tallies[4], inputs=dict(p=dict(term="S|p", state="REPRODUCES"), q=dict(term="S|q", state="REPRODUCES"),
                                      r=dict(term=None, state="no counterpart"), s=dict(term="S|s", state="DIFFERS")),
              law_word="THE LAW")
    fails = len(RD.read_count_single(t2)["outcomes"]) == 1
    return dict(met=bool(known and fails), known=bool(known), outcomes=got, failing_input=_fail(fails))


# ============================================================================ C-14 the five-component Hessian
def c_14(P=PLAN_C["C-14"]):
    import mpmath as mp
    k, I0, tau, J = (mp.mpf(str(v)) for v in (P["k"], P["I0"], P["tau"], P["J"]))
    dc = (J**2 / (2 * k * I0)) ** mp.mpf(0.25)

    def toy(g, tau_):
        return lambda x: k * (dc + x[0]) ** 2 / 2 + J**2 / (4 * I0 * ((dc + x[0]) ** 2 + tau_ * x[1] ** 2)) + g * x[1] ** 2 / 2

    with mp.workdps(50):
        hh = mp.mpf(P["h"]) * dc
        Hmin = UNI.fd_hessian(toy(mp.mpf(str(P["g_min"])), tau), 2, hh)
        Hsad = UNI.fd_hessian(toy(mp.mpf(str(P["g_saddle"])), tau), 2, hh)
        Hflat = UNI.fd_hessian(toy(mp.mpf(str(P["g_saddle"])), mp.mpf(0)), 2, hh)
        A = mp.matrix([[2, 1, 0], [1, 2, 0], [0, 0, 0]])
        Q = UNI.fd_hessian(lambda x: sum(A[i, j] * x[i] * x[j] for i in range(3) for j in range(3)) / 2, 3, mp.mpf("1e-3"))
    e_min, e_sad, e_flat, e_q = (np.linalg.eigvalsh(H) for H in (Hmin, Hsad, Hflat, Q))
    dS, dd = np.diag([1, -0.5, -0.5]), np.diag([0, 0.5, -0.5])
    coords = [[float(np.trace(X @ B)) for B in UNI.BASIS5] for X in (dS, dd)]
    metric = np.array(coords) @ np.array(coords).T
    known = bool(e_min.min() > 0 and e_sad.min() < 0 < e_sad.max() and abs(e_q.min()) <= 1e-12 and e_q.max() > 0
                 and np.allclose(metric, [[1.5, 0], [0, 0.5]], atol=1e-14))
    fails = not (e_flat.min() < -1e-12 * abs(e_flat.max()))
    return dict(met=bool(known and fails), known=known, minimum=e_min.tolist(), saddle=e_sad.tolist(),
                zero_direction=e_q.tolist(), chart_metric=metric.tolist(),
                failing_input=_fail(fails, tau_dropped=e_flat.tolist()))


# ============================================================================ C-15 the frozen files and the review
def c_15(P=PLAN_C["C-15"], folder=None, review=None, review_text=None, pdf_record=None):
    """the sha256 of the two imported scripts against the pins, the review's md5 against its pin, every quoted passage
    in the text where it stands (prose, or the first column of its table) with the place of the match, and the record
    of the PDF's pages (each passage: its page, the words as they stand there, reads_the_same)"""
    folder = Path(folder) if folder else RD.HERE
    got = {n: RD.sha256_file(folder / n) for n in RD.PINS}
    sha_ok = all(got[n] == RD.PINS[n] for n in RD.PINS)
    review = Path(review) if review else RD.REVIEW_PATH
    md5 = RD.md5_file(review) if review.exists() else None
    md5_ok = md5 == RD.REVIEW_MD5
    txt_path = Path(review_text) if review_text else RD.REVIEW_TEXT
    lines = txt_path.read_text(errors="replace").split("\n") if txt_path.exists() else []
    found = {p["text"]: dict(place=p["place"], lines=match_passage(p, lines)) for p in PASSAGES}
    rec_path = Path(pdf_record) if pdf_record else (RD.KDIR / "c15_pdf_pages.json")
    pdf = json.loads(rec_path.read_text()) if rec_path.exists() else None
    pdf_ok = bool(pdf) and all((pdf.get(p["text"]) or {}).get("reads_the_same") for p in PASSAGES)
    known = bool(sha_ok and md5_ok and all(v["lines"] for v in found.values()) and pdf_ok)
    tmp = Path(tempfile.mkdtemp(dir=RD.KDIR / "cache" / "tmp"))
    b = bytearray((folder / "m5_71_1_ldg.py").read_bytes())
    b[300] = (b[300] + 1) % 256
    (tmp / "m5_71_1_ldg.py").write_bytes(bytes(b))
    fails = RD.sha256_file(tmp / "m5_71_1_ldg.py") != RD.PINS["m5_71_1_ldg.py"]
    shutil.rmtree(tmp)
    return dict(met=bool(known and fails), known=known, sha256=got, md5=md5, passages=found,
                pdf_record=str(rec_path.name), pdf_ok=pdf_ok, failing_input=_fail(fails))


# ============================================================================ C-16 the order of the average
def c_16(P=PLAN_C["C-16"]):
    rng = np.random.default_rng(P["seed"])
    rows, known, fails = [], True, True
    for n in P["sides"]:
        pairs = ENT.cubic_pairs(n)
        N = n**3
        Rs = ENT.haar(rng, N)
        for lam in P["lams"]:
            d, dz = [], []
            for e in P["eps"]:
                d.append(ENT.compare_slow(pairs, N, lam, P["K"], e, Rs, P["rtol"], P["atol"]))
                dz.append(ENT.compare_slow(pairs, N, lam, P["K"], e, Rs, P["rtol"], P["atol"], frozen=True))
            sl = ENT.slope_of(P["eps"], [x["diff"] for x in d])
            slz = ENT.slope_of(P["eps"], [x["diff"] for x in dz])
            ok = abs(sl - P["slope"]) <= P["bar"]
            fl = abs(slz - P["slope"]) > P["bar"]
            known, fails = known and ok, fails and fl
            rows.append(dict(N=N, lam=lam, slope=sl, diffs=[x["diff"] for x in d], moved=[x["moved"] for x in d],
                             frozen_slope=slz, frozen_diffs=[x["diff"] for x in dz]))
    return dict(met=bool(known and fails), known=bool(known), rows=rows, failing_input=_fail(fails))


# ============================================================================ C-17, C-18, C-19, C-20, C-21
def c_17(P=PLAN_C["C-17"]):
    s2, s3 = UNI.sec9_brackets(P["ABC"]), UNI.sec9_brackets(P["ABC"], three_d=True)
    known = bool(s2["A_with_H2_zero"] and not s2["A_with_H4_zero"] and s2["L_with_H2_zero"] and s2["L_with_H4_zero"])
    fails = not s3["A_with_H2_zero"]
    return dict(met=bool(known and fails), known=known, two_d=s2, failing_input=_fail(fails, three_d=s3))


def c_18(P=PLAN_C["C-18"]):
    th = MF.pinned_threshold(P["t"])
    thf = MF.pinned_threshold(P["t"], factor=1.0)
    known = abs(th - math.sqrt(P["t"])) <= P["bar"]
    fails = abs(thf - math.sqrt(P["t"])) > P["bar"]
    return dict(met=bool(known and fails), known=bool(known), threshold=th,
                orders={str(l): MF.pinned_order(l, P["t"]) for l in P["lams_print"]},
                failing_input=_fail(fails, threshold_factor_dropped=thf))


def c_19(MS, P=PLAN_C["C-19"]):
    g = MF.FullGrid(MS, P["grid"])
    rows, known, fails = [], True, True
    for lam in P["lams"]:
        wt = MF.Weight(g, lam, P["t"])
        c = g.components(lam)
        h0 = np.zeros(2)
        p, _ = wt.probs(h0, 0.0)
        X = c["T2ee"]
        d_num = float(p @ ((X - p @ X) * (wt.r - p @ wt.r))) / (2 * P["t"])
        cf = MF.closed_form_c19(lam)
        d_sym = float(cf["coef"]) / P["t"]
        JW = float(p @ wt.r)
        ok = abs(d_num - d_sym) <= P["bar"] * abs(d_sym) and abs(JW - float(cf["J_over_W"])) <= P["bar"]
        back = []
        for W in P["rates"]:
            J = W * wt.stats(h0, W)["J_over_W"]
            back.append(MF.fixed_charge(_NoField(wt), J, h0)["W"])
        ok = ok and all(abs(b - W) <= P["solver_bar"] * W for b, W in zip(back, P["rates"]))
        # the pinned entity: J / W = <e_L^T I(T) e_L> over its phase (the averaging instrument, (G3) itself)
        pin = ENT.turn_average(lambda th: float(ENT.inertia_G3(ENT.entity_T(ENT.rot([0, 0, 1], th), lam))[2, 2]), 64)
        ok = ok and abs(pin - 8 * lam**2) <= P["bar"]
        known = known and ok
        fd = MF.fd_derivative(wt, h0, X)
        # the failing inputs: the finite difference below the resolution bound; the solver with the charge read as
        # I_c W for free axes (r replaced by I_c), at the charge of the rate 0.3
        W3 = P["rates"][1]
        J3 = W3 * wt.stats(h0, W3)["J_over_W"]
        Wbad = MF.fixed_charge(_NoField(wt, r_const=8 * lam**2), J3, h0)["W"]
        fl = abs(fd - d_num) > 1e-3 * abs(d_num) and abs(Wbad - W3) > 1e-3 * W3
        fails = fails and fl
        rows.append(dict(lam=lam, d_numeric=d_num, d_closed=d_sym, J_over_W=JW, closed_J_over_W=str(cf["J_over_W"]),
                         pinned=pin, solver=back, fd_1e20=fd, solver_with_I_c=Wbad))
    return dict(met=bool(known and fails), known=bool(known), rows=rows, failing_input=_fail(fails))


class _NoField:
    """one entity in no field: the weight with the field held at zero (no self-consistency)"""

    def __init__(self, wt, r_const=None):
        self.wt, self.t = wt, wt.t
        self.r = wt.r if r_const is None else np.full_like(wt.r, r_const)
        self.rmax = float(np.max(self.r))
        self.r_const = r_const

    def solve(self, h0, W):
        return np.zeros(2)

    def stats(self, h, W):
        st = self.wt.stats(np.zeros(2), W)
        if self.r_const is not None:
            st = dict(st, J_over_W=self.r_const)
        return st

    def probs(self, h, W):
        return self.wt.probs(np.zeros(2), W)


def c_20(P=PLAN_C["C-20"], g4=None):
    o = P["order"]
    ct = ENT.commutator_test(ENT.toy_velocity_bond, o, kind="velocity")
    g4 = g4 if g4 is not None else (lambda: ENT.member_bonds(1)[0])
    gr = ENT.structural_read(g4(), o)
    known = bool(ct["commutator"] and not gr["velocity_gradient"])
    fs = ENT.structural_read(ENT.toy_velocity_bond(), o, static_only=True)
    fails = not fs["velocity_gradient"]
    return dict(met=bool(known and fails), known=known, toy=ct, g4_velocity_gradient=len(gr["velocity_gradient"]),
                failing_input=_fail(fails))


def c_21(P=PLAN_C["C-21"]):
    rng = np.random.default_rng(P["seed"])
    th = rng.uniform(0, np.pi, P["n"])
    import mpmath as mp
    with mp.workdps(40):
        zr = mp.fsum(mp.cos(2 * mp.mpf(float(t))) for t in th) / len(th)
        zi = mp.fsum(mp.sin(2 * mp.mpf(float(t))) for t in th) / len(th)
        z = complex(float(zr), float(zi))
        ang_ref = float(mp.atan2(zi, zr) / 2)
        mod_ref = float(mp.sqrt(zr**2 + zi**2))
    Ts = [ENT.entity_T(ENT.rot([0, 0, 1], t), P["lam"]) for t in th]
    b = RD.block_average(Ts)
    e1 = abs(b["split"] - 2 * P["lam"] * mod_ref)
    e2 = abs(b["angle"] - ang_ref)
    known = e1 <= P["bar"] and e2 <= P["bar"]
    bb = RD.block_average_angles(th, P["lam"])
    fails = abs(bb["split"] - 2 * P["lam"] * abs(z)) > 1e3 * P["bar"] or abs(bb["angle"] - np.angle(z) / 2) > 1e3 * P["bar"]
    return dict(met=bool(known and fails), known=bool(known), split_error=e1, angle_error=e2, failing_input=_fail(fails))


# ============================================================================ the order of the checks
def check_order(L, MS):
    """C-1 to C-21 in the plan's numbering, each a closure over the plan's inputs"""
    return [("C-1", c_1), ("C-2", c_2), ("C-3", c_3), ("C-4", c_4), ("C-5", c_5), ("C-6", c_6), ("C-7", c_7),
            ("C-8", lambda: c_8(MS)), ("C-9", lambda: c_9(MS)), ("C-10", lambda: c_10(L)), ("C-11", c_11),
            ("C-12", c_12), ("C-13", c_13), ("C-14", c_14), ("C-15", c_15), ("C-16", c_16), ("C-17", c_17),
            ("C-18", c_18), ("C-19", lambda: c_19(MS)), ("C-20", c_20), ("C-21", c_21)]


# ============================================================================ selftest (constants of its own)
def selftest():
    res = []
    L = RD.load_frozen("m5_71_1_ldg.py")
    MS = RD.load_frozen("m5_71_1_maier_saupe.py")
    base = RD.KDIR / "selftest" / "controls"
    base.mkdir(parents=True, exist_ok=True)
    ph = sp.Function("phi")
    g4_small = lambda: ph(ENT.X_, ENT.Y_) * ph(ENT.X_ + ENT.A_, ENT.Y_) + ph(ENT.X_, ENT.Y_) * ph(ENT.X_, ENT.Y_ + ENT.A_)  # noqa: E731
    own = {
        "C-1": lambda: c_1(dict(lams=(0.17,), n=20, bar=1e-12, seed=11)),
        "C-2": lambda: c_2(dict(n=20, bar=1e-12, lam=0.19, tilt=0.15, seed=12)),
        "C-3": lambda: c_3(dict(lam=0.21, bar=1e-12, n_turn=512, seed=13, fail_min=0.01)),
        "C-4": lambda: c_4(dict(lam=0.2, W=1.3, turns=10, rtol=1e-12, atol=1e-14, steady=1e-10, drift=1e-12,
                                perturb=1e-6, depart=1e-2)),
        "C-5": lambda: c_5(dict(sides=(3,), lams=(0.2,), K=0.7, eps=2e-2, turns=10, bar=1e-10, tilt=0.2, seed=14, Kp=0.2,
                                rtol=1e-12, atol=1e-14)),
        "C-6": lambda: c_6(dict(Ls=(16, 32, 64, 128, 256), bar=1e-8, slope=2.0, slope_bar=0.05,
                                directions=((0.0, 1.0, 0.0), (1.0, 0.0, 1.0)))),
        "C-7": lambda: c_7(dict(order=4), g4=g4_small),
        "C-8": lambda: _c8_own(MS),
        "C-9": lambda: c_9(MS, dict(n=200_000, seed=15, rates=(0.2, 0.6), t=0.2, lams=(0.18,), n_se=5.0, grid=32)),
        "C-10": lambda: c_10(L, U_part=_u_part_own(L), folder=base / "c10"),
        "C-11": lambda: c_11(dict(k=0.6, I0=1.3, kap=0.27, ks=sp.Symbol("k_s", positive=True))),
        "C-12": lambda: c_12(folder=base / "c12"),
        "C-13": lambda: c_13(folder=base / "c13"),
        "C-14": lambda: c_14(dict(k=0.6, I0=1.3, tau=0.5, g_min=0.9, g_saddle=0.0, J=1e-5, h="1e-4")),
        "C-15": lambda: _c15_own(base),
        "C-16": lambda: c_16(dict(sides=(3,), lams=(0.2,), eps=(1e-2, 3e-3, 1e-3), K=0.7, seed=16, slope=1.0, bar=0.15,
                                  rtol=1e-12, atol=1e-14)),
        "C-17": lambda: c_17(dict(ABC=(-2, 1, 1))),
        "C-18": lambda: c_18(dict(t=0.2, bar=1e-8, lams_print=(0.4, 0.5))),
        "C-19": lambda: c_19(MS, dict(t=0.2, lams=(0.18,), bar=1e-10, rates=(0.2, 0.6), grid=32, solver_bar=1e-10)),
        "C-20": lambda: c_20(dict(order=2), g4=lambda: sp.Function("phi")(ENT.T_, ENT.X_).diff(ENT.T_) ** 2 / 2 +
                             sp.Function("phi")(ENT.T_, ENT.X_) * sp.Function("phi")(ENT.T_, ENT.X_ + ENT.A_)),
        "C-21": lambda: c_21(dict(n=19, lam=0.22, bar=1e-14, seed=17)),
    }
    for cid, fn in own.items():
        r = fn()
        res.append(_ok(f"{cid} on its own constants: met (known answer and failing input)", r["met"],
                       json.dumps({k: v for k, v in r.items() if k in ("known", "failing_input")}, default=str)[:300]))
    print(f"controls selftest: {sum(res)} of {len(res)} passed", flush=True)
    return all(res)


def _c8_own(MS):
    """C-8's machinery on constants of its own: t = 0.11, the stored values replaced by this run's own grid 24 values
    (a self-consistency of the two grids), the failing coupling"""
    g = MF.FullGrid(MS, 24)
    lc = MF.lambda_c(g, 0.11, 0.2)
    w0, w1 = MF.Weight(g, 0.0, 0.11), MF.Weight(g, 0.22, 0.11)
    r = w1.stats(w1.solve(np.array([1.0, 0.0]), 0.0), 0.0)["mb2"] / w0.stats(w0.solve(np.array([1.0, 0.0]), 0.0), 0.0)["mb2"]
    ens = MS.Grid(24).ensemble(0.22)
    F2 = MS.pathB(ens, 0.11, (MS.s_root_grid(ens, 0.11) / 0.11, 0.0))["F2"]
    return c_8(MS, dict(t=0.11, lam=0.22, grids=(24, 32), lam_c=lc, lam_c_bar=1e-8, mb2_ratio=r, mb2_bar=1e-12, F2=F2,
                        decimals=dict(lam_c=6, mb2_ratio=6), coupling_fail=1.5))


def _u_part_own(L):
    P = dict(UNI.PLAN_U, ABC=(-2, 1, 1), n_starts=6, box_pin=((0.0, 2.4), (1e-4, 2.4)), box_chart=((-1.2, 2.4), (1e-4, 2.4)),
             five_Js=(1e-4,), hess_Js=(1e-6, 1e-4), b2_grid=6, seed_starts=31)
    return UNI.part_U(L, P, log=lambda m: None)


def _table_lines(header, cap, col, texts, skip=None):
    out = [header]
    for t in texts:
        if t == skip:
            continue
        words, line = t.split(), ""
        rows = []
        for w in words:
            if len(line) + len(w) + 1 > col - 2:
                rows.append(line)
                line = w
            else:
                line = (line + " " + w).strip()
        rows.append(line)
        out += [" " + r.ljust(col - 1) + "  other column cell" for r in rows]
    return out + ["", cap + " a caption of its own"]


def _c15_own(base):
    """C-15's machinery on files of its own: the frozen scripts (their pins hold), a review stand-in with its own md5,
    a text holding the prose passages and two tables of its own, a record of the pages; then the same text with one
    table passage moved out of its table into prose (it must not match there)"""
    rv = base / "review_standin.bin"
    rv.write_bytes(b"a stand-in of its own\n")
    prose = [p["text"] for p in PASSAGES if p["place"] == "prose"]
    t1 = [p["text"] for p in PASSAGES if p["place"] == "Table 1"]
    t4 = [p["text"] for p in PASSAGES if p["place"] == "Table 4"]

    def text(skip=None):
        lines = ["lead " + x + " tail" for x in prose]
        lines += _table_lines(" what the parent needs  laboratory", "Table 1:", 27, t1, skip)
        lines += ["lead " + x + " tail" for x in ([skip] if skip else [])]
        lines += _table_lines(" level, and what it needs  G1", "Table 4:", 28, t4)
        return "\n".join(lines)
    tx = base / "text_standin.txt"
    tx.write_text(text())
    pr = base / "pdf_standin.json"
    pr.write_text(json.dumps({p["text"]: dict(page=1, words_on_page=p["text"], reads_the_same=True) for p in PASSAGES}))
    old = RD.REVIEW_MD5
    try:
        RD.REVIEW_MD5 = RD.md5_file(rv)
        r = c_15(review=rv, review_text=tx, pdf_record=pr)
        tx.write_text(text(skip="own phases at one frequency"))
        r2 = c_15(review=rv, review_text=tx, pdf_record=pr)
    finally:
        RD.REVIEW_MD5 = old
    r["met"] = bool(r["met"] and not r2["known"] and r2["passages"]["own phases at one frequency"]["lines"] is None)
    # the matcher on the review's own text (reading only): every passage at its place
    lines = RD.REVIEW_TEXT.read_text(errors="replace").split("\n")
    real = {p["text"]: match_passage(p, lines) for p in PASSAGES}
    print("    C-15 matcher on the review's text:", real)
    r["met"] = bool(r["met"] and all(real.values()))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    ap.print_help()


if __name__ == "__main__":
    main()
