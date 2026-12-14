"""M5.71.1, the controls C-1 to C-14 (m5_71_1_task_details.md, TASK PLANNING section 9), each with its known answer
and its failing input; run before the items. A control is met when its known answer is met within its bar AND its
failing input fails. The parts that need an item's own numbers (C-3's comparison, C-11 (c), C-12 (c) and (d), C-14
on (E1)) are read inside the items; their pre-item parts run here.

EQUATIONS FIRST
---------------
    C-1   I(Q) = (1/2) tr([G, Q]^2) on the chart (E1) about the first axis: I = d^2, J = 2 d^2 W (sympy).
          Failing input: the second axis, I = ((3S + d)/2)^2.
    C-2   toy A, V = V0 + (k/2) u + (K/2) s^2 + g s u + c u^2, V0 = -0.5, (k, K, g, c) = (0.6, 2.3, 0.4, 0.05):
          the closed cubic 2 c_e u^3 + (k/2) u^2 - J^2/4 = 0, c_e = c - g^2/(2K), s = -g u / K; path 1 within 1e-30
          relative, path 2 within 1e-6 in d and S - 1, 1e-12 <= J <= 1e-3. Failing inputs: a minimizer returning its
          start; toy B, V = c u^2 (c = 0.05): the law test reads "the law fails" (slope 1/3).
    C-3   pre-item: toy A at J = 1e-12, path 2 in double and the simplex on the double-cast energy miss by more than
          1e-6; in item 1: the two paths within 1e-6 at every J.
    C-4   (E1) at J = 0: the seven stationary points (1, 0), (-1/2, +-3/2) at -7/16, (-2/3, 0), (1/3, +-1) at -4/27,
          (0, 0) at 0, each within 1e-12; the curved well (x^2 - 1)^2 + 3 (y - 0.8 x^2)^2: indices 0, 1, 0.
          Failing input: the index with the Hessian's sign flipped.
    C-5   the asymmetric well (a, b, e) = (0.8, 3, 0.3), 40 images: the saddle at the middle root of
          4x^3 - 4x + e = 0, polished within 1e-10, unpolished within 3e-3 in energy; failing input: the straight
          segment on the symmetric well (top 2.92 against 1).
    C-6   toy A: kappa = c - g^2/(2K) = 7/460 (sympy), path 2 within 1e-8; failing input: s held at zero gives c.
    C-7   the reduction of the eleven-term basis to (E6); p4/p2^2 in [1/4, 7/12] on 1e5 vectors, both ends exact;
          failing input: a p5 term breaks the cubic identity.
    C-8   the counter on the samples (seeds 71101, 71102, starts 71103) with 16 plants (seed 71106): every ordered
          minimum has two distinct values, each plant found and classified; failing input: grouping at 1e-3 merges a
          split of 1e-4.
    C-9   (E9) recovers 100 constructed points within 1e-12; the inertia indefinite at every candidate on 1e6
          bounded quartics (seed 71105); failing input: (E9) without the trace condition.
    C-10  the symbolic routes of 4a equal their rational instances at 1,000 instances; failing input: the sign of c
          flipped in one route only.
    C-11  (a) <(T_xx - T_yy)^2>_iso = 0.4 (2/3 + 2 lam^2) within 1e-12; (b) grid and reduced path on exp(2.7 T_zz),
          lam = 0.17, within 1e-11; (d) the isotropic spinodal for rods t* = 2/15 within 1e-10; failing input: the
          coupling of the P2 normalization gives 1/5.
    C-12  (a) on the toy ensemble of P5, path A at the window 0.03 within 3e-6 of path B; (b) near the isotropic
          point F = (-1/2 + 5t/(2 T:T)) Q:Q within 1e-9; failing input: (E12) without the W Gamma W terms.
    C-13  the word reader on synthetic records; failing input: a reader that scores on one path only.
    C-14  the kink toy E = (S^2 - 1)^2 + beta S t + kap t^4 + J^2/(4 d^2), t = d - d0, beta = kap = 0.5,
          d0 = 0.371373: the top at d0 within 1e-12, its value J^2/(4 d0^2) within 1e-12, the clock within 1e-8 of a
          50-digit root, at J = 0.01 and 0.1, J_* = sqrt(2 beta d0^3) within 1e-5; failing inputs: Newton on P'_J
          (no zero at a kink), the bracket minimizer of the clock's end.

EQUATION-TO-CODE MAP
--------------------
    C-1 c1    C-2 c2    C-3 c3_pre    C-4 c4    C-5 c5    C-6 c6    C-7 c7    C-8 c8    C-9 c9    C-10 c10
    C-11 c11_pre    C-12 c12_pre    C-13 c13 (synthetic records: C13_RECORDS)    C-14 c14_pre
    the order of the run: CONTROL_ORDER

MODES
-----
    python3 -I m5_71_1_controls.py --selftest all|c1|c2|c4|c5|c6|c8|c9|c10|c11|c12|c13|c14
    (the selftest runs each control's code on inputs of its own, never the plan's; the controls at their own input
    run only from the driver m5_71_1_run.py)
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
_K = HERE.parent if HERE.name == "scripts_frozen" else HERE.parent / "checkpoints" / "m5_71_1" / "run"
sys.dont_write_bytecode = True  # before any import of the sibling scripts: no bytecode beside them
sys.pycache_prefix = str(_K / "cache" / "pycache")

import m5_71_1_ldg as LDG  # noqa: E402  (sets the caches under the run folder)
import m5_71_1_maier_saupe as MS  # noqa: E402
import m5_71_1_spectral as SPC  # noqa: E402

import argparse  # noqa: E402
import math  # noqa: E402

import mpmath as mp  # noqa: E402
import numpy as np  # noqa: E402
import sympy as sp  # noqa: E402

PLAN_TOYA = dict(V0=-0.5, k=0.6, K=2.3, g=0.4, c=0.05)
PLAN_TOYB = 0.05
PLAN_BIG_E10 = (-3, 0, 3)  # C-2's added check (not of the plan): toy A at J = 0.5, 1, 2
PLAN_KINK = (0.5, 0.5, 0.371373)
PLAN_WELL = (0.8, 3.0, 0.3)
PLAN_SYM_WELL = (0.8, 3.0)
PLAN_C11 = dict(lam_a=0.17, h_b=2.7, lam_b=0.17, grids=(56, 80, 112), lam_d=0.0)
PLAN_C12_ISO = ((0.0, 0.12), (0.2, 0.12))
C8_SPLIT_SPECTRUM = (-1.0, -5e-5, 5e-5, 1.0)  # C-8's failing input: a planted split of 1e-4
CONTROL_BARS = {
    "C-2.path1": 1e-30, "C-2.path2": 1e-6, "C-3": 1e-6, "C-4.points": 1e-12, "C-5.polished": 1e-10,
    "C-5.unpolished_E": 3e-3, "C-6.path2": 1e-8, "C-9.recover": 1e-12, "C-11a": 1e-12, "C-11b": 1e-11,
    "C-11d": 1e-10, "C-12a": 3e-6, "C-12b": 1e-9, "C-14.top": 1e-12, "C-14.value": 1e-12, "C-14.clock": 1e-8,
    "C-14.J_star": 1e-5,
}


# ============================================================================ C-1
def c1(chart="E1"):
    """I = (1/2) tr([G, Q]^2) for the rotation about the first axis; the failing input: the second axis"""
    S, d, W = sp.symbols("S d W", real=True)
    if chart == "E1":
        Q = sp.diag(S, -S / 2 + d / 2, -S / 2 - d / 2)
        fail_expected = ((3 * S + d) / 2) ** 2
    else:  # the second chart (the selftest's input)
        Q = sp.diag(2 * S / 3, -S / 3 + d / 2, -S / 3 - d / 2)
        fail_expected = (S + d / 2) ** 2
    G1 = sp.Matrix([[0, 0, 0], [0, 0, -1], [0, 1, 0]])
    G2 = sp.Matrix([[0, 0, 1], [0, 0, 0], [-1, 0, 0]])

    def inertia(G):
        Cm = G * Q - Q * G
        return sp.simplify((Cm * Cm).trace() / 2)
    I1 = inertia(G1)
    # J from the Lagrangian L = I W^2 - V: dL/dW = 2 I W
    L = I1 * W**2
    J = sp.diff(L, W)
    ok = sp.simplify(I1 - d**2) == 0 and sp.simplify(J - 2 * d**2 * W) == 0
    I2 = inertia(G2)
    fail_reads_ok = sp.simplify(I2 - d**2) == 0
    return dict(id="C-1", met=bool(ok and not fail_reads_ok), I=str(I1), J=str(J),
                failing_input=dict(what="the rotation about the second axis", I=str(I2),
                                   equals_derived=bool(sp.simplify(I2 - fail_expected) == 0),
                                   fails=bool(not fail_reads_ok)))


# ============================================================================ C-2, C-3
def c2(toyA=PLAN_TOYA, cB=PLAN_TOYB, e10s=LDG.ITEM1_E10, big_e10s=PLAN_BIG_E10):
    """C-2 by the instrument check of ldg (fixed_charge_check): both paths on toy A, the failing inputs read
    through the same comparison (a minimizer that returns its start; toy B through the shared law function), and
    the added check (not of the plan) of toy A at large charges"""
    r = LDG.fixed_charge_check(toyA, cB, e10s, big_e10s)
    return dict(id="C-2", **r)


def c3_pre(toyA=PLAN_TOYA, e10=-120):
    """the failing inputs of C-3 on toy A at J = 1e-12: path 2 in double, and the simplex on the double-cast energy"""
    m2 = LDG.ToyA2(**toyA)
    kk = {k: toyA[k] for k in ("k", "K", "g", "c")}
    with mp.workdps(50):
        dc, sc = LDG.toyA_closed(LDG.J_of(e10), **kk)
    qf = LDG.p2_solve(m2, lambda: LDG.J_of(e10), floatmode=True)
    sf = LDG.simplex_float(m2, lambda: LDG.J_of(e10))
    with mp.workdps(50):
        e_float = float(abs(mp.mpf(qf["d"]) / dc - 1))
        e_simplex_s = float(abs(mp.mpf(sf["s"]) / sc - 1))
        e_simplex_d = float(abs(mp.mpf(sf["d"]) / dc - 1))
    fails = bool(e_float > CONTROL_BARS["C-3"] and e_simplex_s > CONTROL_BARS["C-3"])
    return dict(id="C-3", part="pre-item", met=fails,
                failing_input=dict(path2_double_miss_d=e_float, simplex_miss_s=e_simplex_s, simplex_miss_d=e_simplex_d,
                                   fails=fails),
                note="the known answer of C-3 (the two paths within 1e-6 at every J) is read in item 1")


# ============================================================================ C-4, C-5
def chart_points_closed(A, B, C):
    """the closed-form stationary points of the chart: the isotropic point, each uniaxial root S of
    (3A/2) - (3B/4) S + (9C/4) S^2 = 0 at (S, 0), and its rotations (-S/2, +-3S/2)"""
    S = sp.symbols("S")
    roots = [r for r in sp.solve(sp.Rational(3, 2) * A - sp.Rational(3, 4) * B * S + sp.Rational(9, 4) * C * S**2, S)
             if r.is_real]
    V = LDG.sym_V_chart(A, B, C)
    pts = [(sp.Integer(0), sp.Integer(0))]
    for r in roots:
        pts += [(r, sp.Integer(0)), (-r / 2, 3 * r / 2), (-r / 2, -3 * r / 2)]
    return [(float(a), float(b), float(V.subs({LDG.SS: a, LDG.DD: b}))) for a, b in pts]


def c4(ABC=LDG.TEXTBOOK, well=(0.8, 3.0)):
    A, B, C = ABC
    E0 = LDG.Poly2.from_expr(LDG.sym_V_chart(A, B, C), LDG.SS, LDG.DD)
    fn = LDG.Grad1(E0, 0.0)
    starts = [(S, d) for S in np.linspace(-1.0, 1.5, 21) for d in np.linspace(-2.0, 2.0, 41)]
    found = LDG.find_stationary(fn, starts, require_pos_d=False)
    closed = chart_points_closed(A, B, C)
    matched = []
    for p in found:
        dist = [max(abs(p["x"][0] - a), abs(p["x"][1] - b), abs(p["E"] - e)) for a, b, e in closed]
        k = int(np.argmin(dist))
        matched.append(dict(x=p["x"].tolist(), E=p["E"], index=p["index"], closest=k, err=float(dist[k])))
    tol = CONTROL_BARS["C-4.points"]
    every_known = all(m["err"] <= tol for m in matched)
    all_found = sorted(set(m["closest"] for m in matched if m["err"] <= tol)) == list(range(len(closed)))
    W = LDG.Well(well[0], well[1], 0.0)
    ws = [(x, y) for x in np.linspace(-1.5, 1.5, 7) for y in np.linspace(-0.5, 1.5, 5)]
    pw = LDG.find_stationary(W, ws, require_pos_d=False)
    idx = sorted((round(float(p["x"][0]), 6), p["index"]) for p in pw)
    idx_ok = idx == [(-1.0, 0), (0.0, 1), (1.0, 0)]
    pf = LDG.find_stationary(W, ws, flip=True, require_pos_d=False)
    idxf = sorted((round(float(p["x"][0]), 6), p["index"]) for p in pf)
    fails = idxf != [(-1.0, 0), (0.0, 1), (1.0, 0)]
    return dict(id="C-4", met=bool(every_known and all_found and len(closed) == 7 and idx_ok and fails),
                points=matched, closed=closed, every_found_is_known=bool(every_known), all_seven_found=bool(all_found),
                well_indices=idx, failing_input=dict(what="the index with the Hessian's sign flipped", indices=idxf,
                                                     fails=bool(fails)))


def c5(well=PLAN_WELL, sym_well=PLAN_SYM_WELL):
    a, b, e = well
    W = LDG.Well(a, b, e)
    xs = LDG.well_saddle_closed(e)
    Es = (xs[1] ** 2 - 1) ** 2 + e * xs[1]
    xa, xb = np.array([xs[0], a * xs[0] ** 2]), np.array([xs[2], a * xs[2] ** 2])
    st = LDG.string_saddle(W, xa, xb, n=40)
    pol_err = abs(st["top"][0] - xs[1])
    unpol_err = abs(st["E_unpolished"] - Es)
    ws = [(x, y) for x in np.linspace(-1.5, 1.5, 7) for y in np.linspace(-0.5, 1.5, 5)]
    sad = [p for p in LDG.find_stationary(W, ws, require_pos_d=False) if p["index"] == 1]
    p1_err = min((abs(p["x"][0] - xs[1]) for p in sad), default=math.inf)
    known = (pol_err <= CONTROL_BARS["C-5.polished"] and unpol_err <= CONTROL_BARS["C-5.unpolished_E"]
             and p1_err <= CONTROL_BARS["C-5.polished"])
    # the failing input: the same string code with zero relaxation steps on the symmetric well (saddle energy 1)
    Wsym = LDG.Well(sym_well[0], sym_well[1], 0.0)
    sf = LDG.string_saddle(Wsym, np.array([-1.0, sym_well[0]]), np.array([1.0, sym_well[0]]), n=40, maxit=0)
    fails = not (abs(sf["E_unpolished"] - 1.0) <= CONTROL_BARS["C-5.unpolished_E"])
    return dict(id="C-5", met=bool(known and fails), saddle_closed=xs[1], E_closed=Es, string=st,
                polished_err=pol_err, unpolished_E_err=unpol_err, newton_grid_err=p1_err,
                guards_note="C-5 guards reading (b)'s prints only",
                failing_input=dict(what="the string code with zero relaxation steps on the symmetric well",
                                   read_E_unpolished=sf["E_unpolished"], fails=bool(fails)))


# ============================================================================ C-6
def c6(toyA=PLAN_TOYA):
    Vs = LDG.sym_toyA(**toyA)
    s1 = LDG.series_path1(Vs)
    c, g, K = (sp.nsimplify(toyA[x]) for x in ("c", "g", "K"))
    closed = c - g**2 / (2 * K)
    f2 = LDG.fit_path2(LDG.ToyA2(**toyA))
    with mp.workdps(40):
        cm = mp.mpf(int(closed.p)) / int(closed.q)
        err2 = max(abs(f2[w]["kappa"] - cm) for w in LDG.FIT_WINDOWS)
    ff = LDG.fit_path2(LDG.ToyA2(**toyA), frozen=True)
    with mp.workdps(40):
        fz = ff["0.03"]["kappa"]
        fails = abs(fz - cm) > CONTROL_BARS["C-6.path2"]
    return dict(id="C-6", met=bool(s1["kappa"] == closed and err2 <= CONTROL_BARS["C-6.path2"] and fails),
                kappa_path1=str(s1["kappa"]),
                closed=str(closed), path2_worst=float(err2),
                failing_input=dict(what="s held at zero", kappa=float(fz), fails=bool(fails)))


# ============================================================================ C-7 to C-10
def c7(seed=SPC.SEED_C7, n=100000):
    rd = SPC.reduce_to_E6()
    bc = SPC.bound_check(seed, n)
    b5 = [(0, 1, 0, 0, 0), (0, 0, 1, 0, 0), (0, 0, 0, 1, 0), (0, 0, 0, 0, 1)]
    r5 = SPC.route_i(b5, maxj=4)
    return dict(id="C-7", met=bool(rd["ok"] and bc["ok"] and not r5["ok"]), reduction=rd, bound=bc,
                failing_input=dict(what="a p5 term added", route_i_ok=r5["ok"], degree_F=r5["degree_F"],
                                   fails=bool(not r5["ok"])))


def c8(seed1500=SPC.SEED_1500, seed400=SPC.SEED_400, seed_starts=SPC.SEED_STARTS, seed_plants=SPC.SEED_PLANTS,
       n1500=1500, n400=400, seed_split=SPC.SEED_C8_SPLIT, split_spectrum=C8_SPLIT_SPECTRUM, log=None):
    q1 = SPC.draw_bounded(seed1500, n1500)
    q2 = SPC.draw_bounded(seed400, n400)
    places, plants = SPC.make_plants(seed_plants, n_total=n1500 + 16)
    rs = np.random.default_rng(seed_starts)
    a = SPC.count_samples(q1, 6, rs, plants=plants, places=places, log=log)
    b = SPC.count_samples(q2, 12, rs, log=log)
    plants_ok = all(p["ok"] for p in a["plants"]) and len(a["plants"]) == 16
    two = not a["ordered_not_two"] and not b["ordered_not_two"]
    # the failing input through the counter: a four-distinct plant with a split of 1e-4, minimized from starts near
    # it, classified with the grouping bar 1e-5 (the known answer 1+1+1+1) and with the defect bar 1e-3
    tp = SPC.TargetPlant(np.array(split_spectrum))
    rng = np.random.default_rng(seed_split)
    reads = []
    for _ in range(3):
        x0 = SPC.HELMERT.T @ tp.spectrum + 0.05 * rng.standard_normal(3)
        good = SPC.local_min(tp, x0)
        bad = SPC.local_min(tp, x0, group_rel=1e-3)
        reads.append(dict(split_found=float(good["lam"][2] - good["lam"][1]), pattern=good["pattern"],
                          pattern_defect=bad["pattern"]))
    resolves = all(r["pattern"] == "1+1+1+1" for r in reads)
    fails = resolves and all(r["pattern_defect"] != "1+1+1+1" for r in reads)
    return dict(id="C-8", met=bool(plants_ok and two and fails), counts_1500=a["counts"], counts_400=b["counts"],
                plants=a["plants"], ordered_not_two=a["ordered_not_two"] + b["ordered_not_two"],
                guards_note="C-8 guards item 4's printing only",
                failing_input=dict(what="the counter with the grouping bar 1e-3 on a split of 1e-4", reads=reads,
                                   fails=bool(fails)))


def c9(seed_build=SPC.SEED_C9_BUILD, seed=SPC.SEED_C9, n=1_000_000, n_build=100):
    cb = SPC.c9_constructed(n_build, seed_build)
    ci = SPC.c9_inertia(n, seed)
    cf = SPC.c9_inertia(n, seed, trace=False)
    fails = cf["n_gradient_above_1e_6"] > 0.5 * max(cf["n_candidates"], 1)
    return dict(id="C-9", met=bool(cb["ok"] and ci["ok"] and fails), constructed=cb, inertia=ci,
                failing_input=dict(what="(E9) without the trace condition", **cf, fails=bool(fails)))


def c10(fam=None, n=SPC.N_INST, seed=SPC.SEED_C10, basis=None):
    fam = SPC.Family() if fam is None else fam
    basis = SPC.BASIS11 if basis is None else basis
    r23 = SPC.route_ii_iii(fam)
    ri = SPC.route_i(basis)
    r4 = SPC.route_iv(fam)
    cmp_ = SPC.c10_compare(r23, ri, r4, fam, basis, n, seed)
    cf = SPC.c10_compare(r23, ri, r4, fam, basis, n, seed, flip_c=True)
    fails = all(v > 0 for v in cf["mismatches"].values())
    return dict(id="C-10", met=bool(cmp_["all_equal"] and fails), compare=cmp_,
                failing_input=dict(what="the sign of c flipped in the symbolic routes only",
                                   mismatches=cf["mismatches"], fails=bool(fails)))


# ============================================================================ C-11, C-12
def c11_pre(lam_a=PLAN_C11["lam_a"], h_b=PLAN_C11["h_b"], lam_b=PLAN_C11["lam_b"], grids=PLAN_C11["grids"],
            lam_d=PLAN_C11["lam_d"]):
    a = {n: MS.c11a(n, lam_a) for n in grids}
    b = {n: MS.c11b(n, h_b, lam_b) for n in grids}
    d = MS.c11d(grids[0], lam=lam_d)
    df = MS.c11d(grids[0], coupling=1.5, lam=lam_d)
    fails = df["err"] > CONTROL_BARS["C-11d"]
    ok = (all(v["err"] <= CONTROL_BARS["C-11a"] for v in a.values())
          and all(v["err"] <= CONTROL_BARS["C-11b"] for v in b.values()) and d["err"] <= CONTROL_BARS["C-11d"])
    return dict(id="C-11", part="pre-item (a), (b), (d)", met=bool(ok and fails), a={str(k): v for k, v in a.items()},
                b={str(k): v for k, v in b.items()}, d=d,
                failing_input=dict(what="the coupling of the P2 normalization", t_star=df["t_star"],
                                   fails=bool(fails)),
                note="C-11 (c) is read per scored number in item 5")


def c12_pre(toy=None, iso=PLAN_C12_ISO, grid_n=56):
    ens, ku, kq, t = MS.p5_toy() if toy is None else toy
    a = MS.c12a(ens, ku, kq, t)
    af = MS.c12a(ens, ku, kq, t, drop=True)
    g = MS.Grid(grid_n)
    b = [dict(lam=lam, t=tt, **MS.c12b(g, lam, tt)) for lam, tt in iso]
    ok_a = a["rel"][0.03] <= CONTROL_BARS["C-12a"]
    ok_b = all(x["err"] <= CONTROL_BARS["C-12b"] for x in b)
    fails = af["rel"][0.03] > CONTROL_BARS["C-12a"]
    return dict(id="C-12", part="pre-item (a), (b)", met=bool(ok_a and ok_b and fails),
                a=dict(F4_B=a["F4_B"], F4_A={str(k): v for k, v in a["F4_A"].items()},
                       rel={str(k): v for k, v in a["rel"].items()}, u0=a["u0"]), b=b,
                failing_input=dict(what="(E12) with the three W Gamma W terms dropped", F4_B=af["F4_B"],
                                   rel_003=af["rel"][0.03], fails=bool(fails)),
                note="C-12 (c) and (d) are read in item 5")


# ============================================================================ C-13
def _rec(**kw):
    base = dict(id="x", item=0, what="synthetic", review="1.0", both_paths=False, guards=["C-A"],
                agree_rule="synthetic", valid_deciding=True)
    base.update(kw)
    return base


W_ = dict(kind="within", ref=1.0, tol=0.01)
IV_ = dict(kind="interval", lo=0.65, hi=0.75, hi_open=True)
C13_CONTROLS = {"C-A": True, "C-B": False, "C-13": True, "C-12d": True}
NO_GUARDS = dict(id="no_guards", item=0, bar=W_, deciding=1.004, second=1.004, agree=True)
C13_RECORDS = [
    (_rec(id="in", bar=W_, deciding=1.004, second=1.0041, agree=True), {}, "REPRODUCED"),
    (_rec(id="out_both", bar=W_, deciding=1.05, second=1.0501, agree=True), {}, "DIFFERS"),
    (_rec(id="missing", bar=W_, deciding=None, second=None, agree=False, missing="a definition left open"), {},
     "NOT REPRODUCIBLE FROM THE TEXT"),
    (_rec(id="control_failed", bar=W_, deciding=1.004, second=1.004, agree=True, guards=["C-B"]), {}, "no word"),
    (_rec(id="paths_apart", bar=W_, deciding=1.004, second=1.3, agree=False), {}, "no word"),
    (_rec(id="both_paths_straddle", bar=W_, deciding=1.009, second=1.011, agree=True, both_paths=True), {},
     "no word"),
    (_rec(id="interval_open_edge", bar=dict(kind="interval", lo=2.15e-4, hi=2.25e-4, hi_open=True),
          deciding=2.25e-4, second=2.25e-4, agree=True), {}, "DIFFERS"),
    (_rec(id="le_in", bar=dict(kind="le", hi=0.004), deciding=0.0039, second=0.0039, agree=True, both_paths=True),
     {}, "REPRODUCED"),
    (_rec(id="exact_rule_ok", bar=dict(kind="exact_rule"), sym_ok=True, inst_all_agree=True,
          inst_counterexample=False), {}, "REPRODUCED"),
    (_rec(id="exact_rule_differs", bar=dict(kind="exact_rule"), sym_ok=False, inst_all_agree=False,
          inst_counterexample=True), {}, "DIFFERS"),
    (_rec(id="exact_rule_split", bar=dict(kind="exact_rule"), sym_ok=True, inst_all_agree=False,
          inst_counterexample=True), {}, "no word"),
    (_rec(id="exact_value_ok", bar=dict(kind="exact_value", value="3/4"), deciding_equal=True, second_err=1e-25,
          second_tol=1e-20, agree=True), {}, "REPRODUCED"),
    (_rec(id="exact_value_paths_apart", bar=dict(kind="exact_value", value="3/4"), deciding_equal=False,
          second_err=1.0, second_tol=1e-20, agree=False), {}, "no word"),
    (_rec(id="bool_ok", bar=dict(kind="bool"), deciding_ok=True, second_ok=True, agree=True), {}, "REPRODUCED"),
    (_rec(id="bool_differs", bar=dict(kind="bool"), deciding_ok=False, second_ok=False, agree=True), {}, "DIFFERS"),
    (_rec(id="5b_d_met_apart", bar=W_, deciding=1.004, second=1.3, agree=False, exception="5b"), {}, "no word"),
    (_rec(id="5b_d_not_met", bar=W_, deciding=1.004, second=1.3, agree=False, exception="5b"), {"C-12d": False},
     "REPRODUCED"),
    (_rec(id="5b.lambda_star", bar=W_, deciding=1.004, second=None, single_path="path B", exception="5b"), {},
     "REPRODUCED"),
    (_rec(id="5b_d_not_evaluated", bar=W_, deciding=1.004, second=1.004, agree=True, exception="5b"),
     {"C-12d": None}, "no word"),
    (_rec(id="single_not_in_table", bar=W_, deciding=1.004, second=None, agree=True), {}, "no word"),
    (_rec(id="invalid_deciding", bar=W_, deciding=1.004, second=1.004, agree=True, valid_deciding=False), {},
     "no word"),
    (_rec(id="no_end_both", bar=IV_, deciding=None, second=None, agree=False,
          no_end=dict(path1=True, path2=True, cap=5.0)), {}, "DIFFERS"),
    (_rec(id="no_end_one", bar=IV_, deciding=0.7, second=None, agree=False,
          no_end=dict(path1=False, path2=True, cap=5.0)), {}, "no word"),
    (NO_GUARDS, {}, "code fault"),
]


def c13(records=None, controls=None):
    import m5_71_1_run as RUN
    records = C13_RECORDS if records is None else records
    controls = C13_CONTROLS if controls is None else controls
    rows = []
    for rec, over, expected in records:
        ctl = dict(controls)
        for k, v in over.items():
            if v is None:
                ctl.pop(k, None)
            else:
                ctl[k] = v
        try:
            got = RUN.word_of(rec, ctl)["word"]
        except RUN.WordFault:
            got = "code fault"
        rows.append(dict(id=rec["id"], expected=expected, got=got, ok=got == expected))
    apart = [r for r, o, e in records if r["id"] == "paths_apart"][0]
    misread = RUN.word_of(apart, controls, defect="one_path")["word"]
    fails = misread == "REPRODUCED"
    return dict(id="C-13", met=bool(all(r["ok"] for r in rows) and fails), rows=rows,
                failing_input=dict(what="the word function with the one-path defect switched in",
                                   paths_apart_reads=misread, fails=bool(fails)))


# ============================================================================ C-14
def c14_pre(kink=PLAN_KINK, step=LDG.STEP_D):
    beta, kap, d0 = kink
    kc = LDG.kink_check(beta, kap, d0, step=step)
    return dict(id="C-14", part="before the items (the toy)", met=bool(kc["met"]), known_met=kc["known_met"],
                toy={k: v for k, v in kc.items() if k not in ("failing_input",)},
                failing_input=kc["failing_input"],
                note="on (E1) the two paths' B within 1e-10 and d_top within 1e-7 are read in item 2 and fold into C-14")


CONTROL_ORDER = [("C-13", c13), ("C-1", c1), ("C-2", c2), ("C-3", c3_pre), ("C-4", c4), ("C-5", c5), ("C-6", c6),
                 ("C-7", c7), ("C-8", c8), ("C-9", c9), ("C-10", c10), ("C-11", c11_pre), ("C-12", c12_pre),
                 ("C-14", c14_pre)]


def plan_inputs():
    """the controls' inputs and bars, for the freeze's comparison of the plan's constants"""
    return dict(PLAN_TOYA=PLAN_TOYA, PLAN_TOYB=PLAN_TOYB, PLAN_BIG_E10=PLAN_BIG_E10, PLAN_KINK=PLAN_KINK,
                PLAN_WELL=PLAN_WELL, PLAN_SYM_WELL=PLAN_SYM_WELL, PLAN_C11=PLAN_C11, PLAN_C12_ISO=PLAN_C12_ISO,
                C8_SPLIT_SPECTRUM=C8_SPLIT_SPECTRUM, CONTROL_BARS=CONTROL_BARS,
                C13_RECORDS=[(r, o, e) for r, o, e in C13_RECORDS], C13_CONTROLS=C13_CONTROLS)


# ============================================================================ selftests (inputs of their own)
def _ok(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {detail}")
    return bool(cond)


SELF_A = LDG.SELF_A


def selftest(which):
    res = []
    if which in ("all", "c1"):
        r = c1(chart="chart2")
        res.append(_ok("C-1 on the second chart: I = d^2, the second axis fails", r["met"]
                       and r["failing_input"]["equals_derived"], str(r)))
    if which in ("all", "c2"):
        r = c2(toyA=SELF_A, cB=0.11, e10s=list(range(-120, -29, 15)), big_e10s=(-5, 0, 5))
        res.append(_ok("C-2 on the selftest's toy A and toy B", r["met"], str({k: r[k] for k in r if k != 'failing_input'})))
        r = c3_pre(toyA=SELF_A)
        res.append(_ok("C-3 failing inputs on the selftest's toy A", r["met"], str(r["failing_input"])))
    if which in ("all", "c4"):
        r = c4(ABC=(sp.Rational(-3, 10), sp.Rational(3, 2), sp.Rational(7, 10)), well=(0.6, 2.5))
        res.append(_ok("C-4 on the chart (-0.3, 3/2, 7/10) and the well (0.6, 2.5)", r["met"],
                       f"{len(r['points'])} points, {r['all_seven_found']}, {r['well_indices']}"))
    if which in ("all", "c5"):
        r = c5(well=(0.6, 2.5, 0.2), sym_well=(0.6, 2.5))
        res.append(_ok("C-5 on the well (0.6, 2.5, 0.2)", r["met"], f"{r['polished_err']:.1e} {r['unpolished_E_err']:.1e}"))
    if which in ("all", "c6"):
        r = c6(toyA=SELF_A)
        res.append(_ok("C-6 on the selftest's toy A", r["met"], str(r)))
    if which in ("all", "c8"):
        r = c8(seed1500=11, seed400=12, seed_starts=13, seed_plants=14, n1500=60, n400=20, seed_split=15,
               split_spectrum=(-0.9, -0.1 - 5e-5, -0.1 + 5e-5, 1.1))
        res.append(_ok("C-8 machinery on 60 + 20 quartics with 16 plants (seeds 11 to 14)", r["met"],
                       str([(p["kind"], p["n_found"], p["ok"]) for p in r["plants"]]) + str(r["failing_input"])))
    if which in ("all", "c9"):
        r = c9(seed_build=21, seed=22, n=50000, n_build=30)
        res.append(_ok("C-9 machinery on 5e4 quartics (seeds 21, 22)", r["met"], str(r["inertia"])))
    if which in ("all", "c10"):
        r = c10(fam=SPC.Family(e=sp.Rational(1, 3)), n=40, seed=23, basis=SPC.BASIS_DEG3)
        res.append(_ok("C-10 machinery on the p5 toy family", r["met"], str(r["compare"])))
    if which in ("all", "c11"):
        r = c11_pre(lam_a=0.23, h_b=1.9, lam_b=0.07, grids=(24, 40), lam_d=0.11)
        res.append(_ok("C-11 (a), (b), (d) on the selftest's inputs", r["met"], str(r["d"])))
    if which in ("all", "c12"):
        rng = np.random.default_rng(17)
        tu, tq, ww = rng.uniform(-1, 1, 20), rng.uniform(0, 1, 20), rng.uniform(0.5, 1.5, 20)
        ens = MS.Ensemble(np.r_[tu, tu], np.r_[tq, -tq], np.r_[ww, ww] / (2 * ww.sum()))
        r = c12_pre(toy=(ens, 1.0, 1.0, 0.3), iso=((0.07, 0.09),), grid_n=24)
        res.append(_ok("C-12 (a), (b) on the selftest's toy and (lam, t)", r["met"], str(r["a"]["rel"])))
    if which in ("all", "c13"):
        recs = [((dict(r, deciding=r["deciding"] + 0.001, second=r["second"] + 0.001)
                  if r["id"] in ("in", "out_both") else r), o, e) for r, o, e in C13_RECORDS]
        r = c13(records=recs)
        res.append(_ok("C-13 on shifted synthetic records", r["met"], str([x for x in r["rows"] if not x["ok"]])))
        bad = [(dict(C13_RECORDS[0][0], deciding=1.02), {}, "REPRODUCED")]
        rb = c13(records=bad + C13_RECORDS[4:5])
        res.append(_ok("C-13 reads a record outside its bar as not REPRODUCED (the check can fail)", not rb["met"]))
    if which in ("all", "c14"):
        r = c14_pre(kink=LDG.SELF_KINK, step=5e-4)
        res.append(_ok("C-14 on the selftest's kink toy", r["met"], str(r["failing_input"])))
    return all(res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", choices=["all", "c1", "c2", "c4", "c5", "c6", "c8", "c9", "c10", "c11", "c12",
                                           "c13", "c14"])
    a = ap.parse_args()
    ok = selftest(a.selftest)
    print("SELFTEST", "GREEN" if ok else "RED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
