"""M5.71.2, section 13: version 2.0's corrected Sec. 6, checked (m5_71_2_task_details.md, TASK PLANNING section 13).
Imports M5.71.1's frozen script m5_71_1_ldg.py unchanged, checks its sha256 (C-25), reads the saddle of the chart, the
barrier and its end, and the Hessians, with the second path at every scored charge and the guards of C-29.

EQUATIONS FIRST
---------------
(E1) Q(S, d) = diag(S, -S/2 + d/2, -S/2 - d/2), V = (A/2) tr Q^2 - (B/3) tr Q^3 + (C/4)(tr Q^2)^2, (A, B, C) = (-1, 1, 1).
(E2) E_J(S, d) = V(S, d) - V(1, 0) + J^2 / (4 d^2) (energies from the static vacuum).
     The saddle at J = 0: (1/3, 1) on d = 3S, index one; barrier V(1/3, 1) - V(1, 0) = -4/27 + 7/16 = 125/432.
     The Hessian of V at (1/3, 1): eigenvalues of H in the (S, d) chart; eigenvalues of G^-1 H with G = diag(3/2, 1/2),
     the metric of tr(dQ dQ) on the chart (the reading taken of "orthonormal for |dQ|^2"); printed beside: G/2, the
     metric of (1/2) tr(dQ dQ), whose eigenvalues are twice the taken reading's.
     Reading (b) at J: the lowest index-one saddle of E_J joining the clock and the rotor (saddle_reading, frozen),
     its energy minus the clock's; second path: the string of 40 images polished by Newton (string_saddle, frozen).
     The end J_*: the clock's two-variable minimum continued in J (continue_clock_2d, frozen) while its Hessian is
     positive definite; second path: the smallest Hessian eigenvalue of the clock's own continuation (E_J written
     here in sympy, Newton in steps accepted only when the point moves continuously) at the two ends of the frozen
     bisection's last bracket (lo, and lo + 0.005 / 2^13).
C-29 the gradient of Grad1 against a central finite difference of Grad1's energy (1e-6), the saddle's energy against
     (E1) and (E2) evaluated in sympy at 50 digits (1e-12).

EQUATION-TO-CODE MAP
--------------------
    the frozen script and its hash (C-25)       load_frozen, PIN_SHA256
    the clock and rotor points of reading (b)   build_points (p1_solve, poly_su, continue_clock, _start_from,
                                                point_near: all frozen)
    the saddle reading and the string           read_at (saddle_reading, string_saddle via Recorder)
    the end                                     read_end (continue_clock_2d; second path: OwnChart,
                                                own_clock_continuation at the frozen bracket's ends)
    the symbolic saddle and its Hessians         sym_saddle, metric_eigs (C-27); hessian_numeric (the second path)
    C-29                                        grad_guard, energy_guard
    C-26                                        stored_reading_b, STORED
    the part                                    part_v2

MODES
-----
    python3 -I m5_71_2_v2_check.py --selftest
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

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import shutil  # noqa: E402

import mpmath as mp  # noqa: E402
import numpy as np  # noqa: E402
import sympy as sp  # noqa: E402

CodeFault = ORB.CodeFault
HERE = Path(__file__).resolve().parent
RDIR = ORB.KDIR.parents[2]
SCRIPTS_DIR = RDIR / "scripts"
LDG_NAME = "m5_71_1_ldg.py"
PIN_SHA256 = "be22fcd38c6dfd88636153242fff4cbf1da7657b0cc678d1c48478a1ed58effd"
SUMMARY_71_1 = RDIR / "data" / "m5_71_1_summary.json"

STORED = dict(barrier={1e-6: 0.2893512394797135, 0.1: 0.2310960714562969, 0.3: 0.1324775108925288},
              barrier_1e12=0.2893518518512394, end=0.7884993896484381, bar_barrier=1e-12, bar_end=1e-8,
              failing_above_vacuum_0p1=0.29185)

PLAN_V2 = dict(J_read=(1e-12, 1e-6, 0.02, 0.1, 0.3, 0.5), J_string=(0.02, 0.1, 0.3, 0.5),
               review=dict(barrier={0.02: 0.277, 0.1: 0.231, 0.3: 0.132, 0.5: 0.058}, end=0.79, J0="125/432"),
               bars=dict(barrier=0.0005, paths=1e-10, J0_reading=1e-9, finder=1e-12, end_lo=0.785, end_hi=0.795),
               J0=1e-3, rot_guess=(-0.5, 1.5), ABC=(-1, 1, 1), S0=1, fd_h=1e-6, grad_bar=1e-6, energy_bar=1e-12,
               c29_fail_J=0.3, c29_fail_bar=1e-3,
               envelope_v2=dict(top=(0.173, 0.72), at_0p1=0.117, at_0p3=0.038, end=0.56))


# ============================================================================ the frozen script
def load_frozen(path, pin=PIN_SHA256):
    """C-25: the sha256 of the file as imported; the module loaded from that file (it is loaded only when the
    hash equals the pin)"""
    path = Path(path)
    sha = ORB.sha256_file(path)
    if sha != pin:
        return None, dict(sha256=sha, pin=pin, ok=False)
    spec = importlib.util.spec_from_file_location("m5_71_1_ldg_frozen", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sha2 = ORB.sha256_file(path)
    return mod, dict(sha256=sha, pin=pin, ok=bool(sha == pin and sha2 == pin), path_name=path.name)


def frozen_path_for_selftest():
    """a copy of the tracked script in a folder named scripts_frozen under the run folder (so that its own cache
    and temporary files go under the run folder)"""
    dst = ORB.KDIR / "selftest" / "ldg" / "scripts_frozen"
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(SCRIPTS_DIR / LDG_NAME, dst / LDG_NAME)
    return dst / LDG_NAME


class Recorder:
    """a pass-through of Grad1 that keeps the last array of images handed to E (the string's final images)"""

    def __init__(self, fn):
        self.fn, self.last = fn, None

    def E(self, x):
        x_ = np.asarray(x)
        if x_.ndim == 2:
            self.last = x_.copy()
        return self.fn.E(x)

    def g(self, x):
        return self.fn.g(x)

    def H(self, x):
        return self.fn.H(x)


# ============================================================================ the chart, symbolic
def chart_V(L, ABC):
    A, B, C = (sp.nsimplify(v) for v in ABC)
    return L.sym_V_chart(A, B, C)


def sym_saddle(L, ABC=(-1, 1, 1), S0=1, point=(sp.Rational(1, 3), 1)):
    """the saddle at J = 0 in sympy: stationarity, the Hessian's eigenvalues in the chart and in the two metric
    readings, the barrier above the static vacuum"""
    V = chart_V(L, ABC)
    S, d = L.SS, L.DD
    at = {S: point[0], d: point[1]}
    g = [sp.simplify(sp.diff(V, v).subs(at)) for v in (S, d)]
    H = sp.Matrix([[sp.diff(V, a, b).subs(at) for b in (S, d)] for a in (S, d)]).applyfunc(sp.simplify)
    ev = sorted([e for e, k in H.eigenvals().items() for _ in range(k)], key=lambda e: float(e))
    me = metric_eigs(H, sp.diag(sp.Rational(3, 2), sp.Rational(1, 2)))
    me_half = metric_eigs(H, sp.diag(sp.Rational(3, 4), sp.Rational(1, 4)))
    barrier = sp.nsimplify(sp.simplify(V.subs(at) - V.subs({S: S0, d: 0})))
    return dict(stationary=bool(all(x == 0 for x in g)), on_line=bool(sp.simplify(point[1] - 3 * point[0]) == 0),
                hessian=[[str(x) for x in row] for row in H.tolist()], eig_chart=[str(e) for e in ev],
                index=sum(1 for e in ev if float(e) < 0), eig_metric=[str(e) for e in me],
                eig_metric_half=[str(e) for e in me_half], barrier=str(barrier), barrier_float=float(barrier),
                _ev=ev, _me=me, _barrier=barrier)


def metric_eigs(H, G):
    """C-27: the eigenvalues of G^-1 H (exact)"""
    M = (G.inv() * sp.Matrix(H)).applyfunc(sp.simplify)
    return sorted([e for e, k in M.eigenvals().items() for _ in range(k)], key=lambda e: float(e))


# ============================================================================ the readings
def build_points(L, E0, Vs, J_list, J0=1e-3, rot_guess=(-0.5, 1.5), S0=1):
    """the inputs of saddle_reading at each charge, as M5.71.1 built them for its reading (b): for J <= J0 the clock
    from item 1's path 1 (p1_solve at 50 digits), above J0 from the clock continued on path 1's tools; each clock and
    rotor point by point_near on path 1's tools"""
    t1 = L.Tools1(E0)
    P = L.poly_su(Vs, S0)

    def item1_start(J):
        r = L.p1_solve(P, J, 50)
        if not r["ok"]:
            raise CodeFault(f"p1_solve did not converge at J = {J}")
        return float(r["d"]), float(S0) + float(r["s"])

    d01, S01 = item1_start(J0)
    cont = L.continue_clock(t1, J0, d01, S01)
    out = {}
    for J in J_list:
        dc, Sc = L._start_from(cont, J, item1_start, J0)
        pc = L.point_near(t1, J, dc, Sc)
        pr = L.point_near(t1, J, rot_guess[1], rot_guess[0])
        out[J] = dict(clock=(pc["S"], pc["d"]), rotor=(pr["S"], pr["d"]))
    return out, dict(d01=d01, S01=S01, J_star_profile=cont["J_star"])


def read_at(L, E0, J, pts, with_string):
    """reading (b) (deciding path) and, where asked, the string's polished top (second path) with its images"""
    r = L.saddle_reading(E0, J, pts["clock"], pts["rotor"], with_string=False)
    out = dict(J=J, barrier_b=r["barrier_b"], saddle=r["saddle_b"], n_points=r["n_points"],
               saddles=r["saddles"])
    if with_string:
        fn = L.Grad1(E0, J)
        rec = Recorder(fn)
        s = L.string_saddle(rec, np.asarray(pts["clock"], float), np.asarray(pts["rotor"], float))
        Ec = float(fn.E(np.asarray(pts["clock"], float)))
        out["string"] = dict(top=s["top"], E_top=s["E_top"], barrier=s["E_top"] - Ec, iters=s["iters"],
                             grad_top=s["grad_top"], E_unpolished=s["E_unpolished"])
        out["images"] = rec.last.T.tolist() if rec.last is not None else None
    return out


class OwnChart:
    """the chart (E1) and E_J of (E2) written here from their definitions, in sympy and lambdified (no function of the
    frozen script): the energy from the static vacuum (S0, 0), its gradient and Hessian in (S, d)"""

    def __init__(self, ABC=(-1, 1, 1), S0=1):
        S, d, J = sp.symbols("S d J", real=True)
        A, B, C = (sp.nsimplify(v) for v in ABC)
        q = (S, -S / 2 + d / 2, -S / 2 - d / 2)
        t2, t3 = sum(x**2 for x in q), sum(x**3 for x in q)
        V = A / 2 * t2 - B / 3 * t3 + C / 4 * t2**2
        E = V - V.subs({S: sp.nsimplify(S0), d: 0}) + J**2 / (4 * d**2)
        self.g = sp.lambdify((S, d, J), [sp.diff(E, S), sp.diff(E, d)], "numpy")
        self.H = sp.lambdify((S, d, J), [[sp.diff(E, S, 2), sp.diff(E, S, d)], [sp.diff(E, S, d), sp.diff(E, d, 2)]],
                             "numpy")
        self.Vdd = float(sp.diff(V, d, 2).subs({S: sp.nsimplify(S0), d: 0}))
        self.S0 = float(S0)

    def newton(self, x, J, it=60):
        x = np.array(x, float)
        for _ in range(it):
            g = np.array(self.g(x[0], x[1], J), float)
            H = np.array(self.H(x[0], x[1], J), float)
            try:
                st = np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                return x, False
            x = x - st
            if not np.all(np.isfinite(x)) or x[1] <= 0:
                return x, False
            if np.linalg.norm(st) <= 1e-14 * (1 + np.linalg.norm(x)):
                return x, bool(np.linalg.norm(np.array(self.g(x[0], x[1], J), float)) <= 1e-10)
        return x, False

    def smallest_eig(self, x, J):
        return float(np.linalg.eigvalsh(np.array(self.H(x[0], x[1], J), float)).min())


def own_clock_continuation(ch, J0=1e-3, J_target=None, step=0.005, h_min=1e-7, jump=0.05):
    """the clock's minimum continued from J0 by Newton in steps; a step is accepted only when Newton converges, the
    Hessian is positive definite and the point moved by at most `jump` (so that it cannot land on another minimum);
    a refused step is halved; returns the largest accepted charge and the first refused one (the fold's bracket when
    the step falls below h_min), or stops on reaching J_target"""
    dl = (J0**2 / (2 * ch.Vdd)) ** 0.25
    x, ok = ch.newton((ch.S0, dl), J0)
    if not ok or ch.smallest_eig(x, J0) <= 0:
        return dict(ok=False, why="no clock minimum at the start")
    J, h = J0, step
    n_acc = 1
    refused = None
    while h >= h_min:
        Jn = J + h
        if J_target is not None and Jn > J_target:
            Jn = J_target
        xn, ok = ch.newton(x, Jn)
        if ok and ch.smallest_eig(xn, Jn) > 0 and np.linalg.norm(xn - x) <= jump:
            J, x = Jn, xn
            n_acc += 1
            if J_target is not None and J >= J_target:
                return dict(ok=True, reached=True, J=J, x=x.tolist(), eig=ch.smallest_eig(x, J), n_steps=n_acc)
            continue
        refused = dict(J=Jn, converged=bool(ok), x=xn.tolist() if np.all(np.isfinite(xn)) else None,
                       eig=(ch.smallest_eig(xn, Jn) if np.all(np.isfinite(xn)) else None))
        h /= 2
    return dict(ok=True, reached=False, J_last=J, x_last=x.tolist(), eig_last=ch.smallest_eig(x, J),
                J_refused=refused["J"] if refused else None, refused=refused, n_steps=n_acc)


def frozen_bracket_width(step=0.005, tolJ=1e-6):
    """the width of continue_clock_2d's last bracket: the step halved until it is at most tolJ"""
    w = step
    while w > tolJ:
        w /= 2
    return w


def read_end(L, E0, x0, J0=1e-3, tolJ=1e-6, rot_guess=(-0.5, 1.5), ABC=(-1, 1, 1), S0=1):
    """J_* (deciding: the frozen continue_clock_2d, against the bar) and the second path as the plan words it, 'the
    smallest Hessian eigenvalue of the continued clock read at the two ends of the bisection's last bracket': the
    clock's own continuation (OwnChart, own_clock_continuation) evaluated at lo (the frozen J_*) and at lo + the
    bracket's width; the paths agree when the clock's minimum exists with a positive smallest eigenvalue at lo and
    does not at the upper end. Printed, no word (added, named in the record): the fold's bracket of the clock's own
    continuation, the smallest eigenvalue at each end, where the frozen end point x_end lies"""
    r = L.continue_clock_2d(E0, J0, x0)
    lo = r["J_star"]
    if lo is None:
        return dict(J_star=None, why=r.get("why"), capped=r.get("reached_the_cap"))
    ch = OwnChart(ABC, S0)
    width = frozen_bracket_width(0.005, tolJ)
    hi = lo + width
    at_lo = own_clock_continuation(ch, J0, J_target=lo)
    at_hi = own_clock_continuation(ch, J0, J_target=hi)
    exists_lo = bool(at_lo.get("ok") and at_lo.get("reached") and at_lo["eig"] > 0)
    exists_hi = bool(at_hi.get("ok") and at_hi.get("reached") and at_hi["eig"] > 0)
    fold = own_clock_continuation(ch, J0, h_min=tolJ / 2)
    sec = dict(lo=lo, hi=hi, width=width, exists_at_lo=exists_lo, exists_at_hi=exists_hi,
               eig_at_lo=at_lo.get("eig", at_lo.get("eig_last")), eig_at_hi=at_hi.get("eig", at_hi.get("eig_last")),
               clock_at_lo=at_lo.get("x", at_lo.get("x_last")), agree=bool(exists_lo and not exists_hi))
    printed = dict(added=("the clock's own fold and where the frozen end point lies (printed, no word; added in the "
                          "record under section 7's rule for a part found necessary afterwards)"),
                   fold_bracket=(fold.get("J_last"), fold.get("J_refused")), eig_at_last=fold.get("eig_last"),
                   refused=fold.get("refused"), x_end=r["x_end"])
    xe = np.array(r["x_end"], float)
    if sec["clock_at_lo"] is not None:
        printed["dist_x_end_to_own_clock_at_lo"] = float(np.linalg.norm(xe - np.array(sec["clock_at_lo"])))
    try:
        pr = L.point_near(L.Tools1(E0), lo, rot_guess[1], rot_guess[0])
        printed["rotor_at_lo"] = (float(pr["S"]), float(pr["d"]))
        printed["dist_x_end_to_rotor_at_lo"] = float(np.linalg.norm(xe - np.array(printed["rotor_at_lo"])))
    except Exception as exc:  # the frozen module's own CodeFault class
        if type(exc).__name__ != "CodeFault":
            raise
        printed["rotor_at_lo"] = None
    return dict(J_star=lo, x_end=r["x_end"], second=sec, printed=printed)


def hessian_numeric(L, E0, x, bar=1e-12):
    """the Hessian of E_0 from the frozen Grad1 at x: its eigenvalues against +-sqrt(5)/2, and those of G^-1 H
    (G = diag(3/2, 1/2)) against -1 and 5/3"""
    H = np.asarray(L.Grad1(E0, 0.0).H(np.asarray(x, float)), float)
    ev = np.sort(np.linalg.eigvalsh(H))
    G = np.diag([1.5, 0.5])
    em = np.sort(np.linalg.eigvals(np.linalg.solve(G, H)).real)
    dc = float(np.max(np.abs(ev - np.array([-math.sqrt(5) / 2, math.sqrt(5) / 2]))))
    dm = float(np.max(np.abs(em - np.array([-1.0, 5 / 3]))))
    return dict(eig_chart=ev.tolist(), eig_metric=em.tolist(), chart_dev=dc, metric_dev=dm, chart_ok=bool(dc <= bar),
                metric_ok=bool(dm <= bar))


# ============================================================================ C-29
def grad_guard(L, E0, J, points, h=1e-6, drop=False):
    """the gradient of Grad1 against a central difference of Grad1's energy at each point; drop (the failing
    input): the derivative of J^2 / 4 d^2 dropped from the gradient"""
    fn = L.Grad1(E0, J)
    worst = 0.0
    for x in points:
        x = np.asarray(x, float)
        g = np.asarray(fn.g(x), float)
        if drop:
            g = g + np.array([0.0, J * J / (2 * x[1] ** 3)])
        fd = np.array([(fn.E(x + h * e) - fn.E(x - h * e)) / (2 * h) for e in (np.array([1.0, 0]), np.array([0, 1.0]))])
        worst = max(worst, float(np.max(np.abs(g - fd))))
    return worst


def energy_guard(L, E0, J, x, ABC=(-1, 1, 1), S0=1):
    """the saddle's energy from Grad1 against (E1) and (E2) in sympy at 50 digits"""
    V = chart_V(L, ABC)
    S_, d_ = sp.Rational(float(x[0])), sp.Rational(float(x[1]))
    Jr = sp.Rational(float(J))
    Es = V.subs({L.SS: S_, L.DD: d_}) - V.subs({L.SS: S0, L.DD: 0}) + Jr**2 / (4 * d_**2)
    e50 = sp.N(Es, 50)
    e = float(L.Grad1(E0, J).E(np.asarray(x, float)))
    return dict(grad1=e, sympy50=str(e50), diff=abs(e - float(e50)))


# ============================================================================ C-26: the stored reading
def stored_reading_b(L, E0, Vs, J_list=(1e-6, 0.1, 0.3), x0=None):
    pts, info = build_points(L, E0, Vs, J_list)
    rows = {}
    for J in J_list:
        r = L.saddle_reading(E0, J, pts[J]["clock"], pts[J]["rotor"], with_string=False)
        rows[J] = dict(barrier=r["barrier_b"], saddle_E_above_vacuum=(r["saddle_b"]["E"] if r["saddle_b"] else None))
    end = L.continue_clock_2d(E0, 1e-3, (info["S01"], info["d01"]))
    return rows, end, info


def read_71_1_controls(path=SUMMARY_71_1):
    """C-4 and C-5 of M5.71.1 as its record holds them"""
    d = json.loads(Path(path).read_text())
    out = {}
    for c in d.get("controls", []):
        cid = c.get("id") if isinstance(c, dict) else None
        if cid in ("C-4", "C-5"):
            out[cid] = bool(c.get("met"))
    item1 = d.get("items", {}).get("1", {}).get("verdict")
    return dict(controls=out, item1_verdict=item1,
                reading_b=[dict(J=r.get("J"), barrier_b=r.get("barrier_b")) for r in
                           d.get("printed", {}).get("item2", {}).get("reading_b", [])],
                envelope=dict(profiles=[dict(J=p.get("J"), B1=p.get("B1"), top=(p.get("top1") or {}).get("d_top"))
                                        for p in d.get("printed", {}).get("item2", {}).get("profiles", [])],
                              J_star_1=d.get("printed", {}).get("item2", {}).get("J_star_1")))


# ============================================================================ the part
def part_v2(L, sha_info, P=PLAN_V2, log=print):
    ABC = P["ABC"]
    Vs = chart_V(L, ABC)
    E0 = L.poly_Sd(Vs, P["S0"])
    out = dict(frozen=sha_info)
    log("section 13: the symbolic saddle and its Hessians")
    sy = sym_saddle(L, ABC, P["S0"], P.get("saddle_point", (sp.Rational(1, 3), 1)))
    out["sym"] = {k: v for k, v in sy.items() if not k.startswith("_")}
    out["sym_checks"] = dict(
        stationary_index_one=bool(sy["stationary"] and sy["index"] == 1 and sy["on_line"]),
        barrier_125_432=bool(sy["_barrier"] == sp.Rational(125, 432)),
        eig_chart_pm_sqrt5_over_2=bool(len(sy["_ev"]) == 2 and all(sp.simplify(a - b) == 0 for a, b in
                                                                   zip(sy["_ev"], [-sp.sqrt(5) / 2, sp.sqrt(5) / 2]))),
        eig_metric_m1_5_3=bool(len(sy["_me"]) == 2 and all(sp.simplify(a - b) == 0 for a, b in
                                                           zip(sy["_me"], [sp.Integer(-1), sp.Rational(5, 3)]))))
    log("section 13: the Hessian at (1/3, 1) from the frozen Grad1 (the second path of the Hessian rows)")
    sp_x = tuple(float(v) for v in P.get("saddle_point", (sp.Rational(1, 3), 1)))
    out["hessian_numeric"] = hessian_numeric(L, E0, sp_x)
    log("section 13: the frozen finder at J = 0")
    fn0 = L.Grad1(E0, 0.0)
    pts0 = L.find_stationary(fn0, L.GRID_B)
    near = [p for p in pts0 if np.linalg.norm(p["x"] - np.array(sp_x)) < 1e-3]
    out["finder_J0"] = dict(found=bool(near), x=(near[0]["x"].tolist() if near else None),
                            dev=(float(np.max(np.abs(near[0]["x"] - np.array(sp_x)))) if near else None),
                            index=(near[0]["index"] if near else None))
    log("section 13: the clock and rotor points")
    pts, info = build_points(L, E0, Vs, P["J_read"], P["J0"], P["rot_guess"], P["S0"])
    out["build"] = info
    rows = []
    for J in P["J_read"]:
        log(f"section 13: reading (b) at J = {J}")
        r = read_at(L, E0, J, pts[J], with_string=J in P["J_string"])
        if "string" in r:
            imgs = r.pop("images")
            sad = [r["saddle"]["x"]] if r["saddle"] else []
            r["C29_grad_worst"] = grad_guard(L, E0, J, (imgs or []) + sad, P["fd_h"])
            r["C29_n_points"] = len(imgs or []) + len(sad)
            r["paths_diff"] = (abs(r["barrier_b"] - r["string"]["barrier"]) if r["barrier_b"] is not None else None)
        if r["saddle"]:
            r["C29_energy"] = energy_guard(L, E0, J, r["saddle"]["x"], ABC, P["S0"])
        rows.append(r)
    out["readings"] = rows
    log("section 13: the end")
    out["end"] = read_end(L, E0, (info["S01"], info["d01"]), P["J0"], rot_guess=P["rot_guess"], ABC=ABC, S0=P["S0"])
    out["C29_in_part"] = dict(
        grad_ok=bool(all(r.get("C29_grad_worst", 0.0) <= P["grad_bar"] for r in rows)
                     and all("C29_grad_worst" in r for r in rows if r["J"] in P["J_string"])),
        energy_ok=bool(all(r["C29_energy"]["diff"] <= P["energy_bar"] for r in rows if "C29_energy" in r)
                       and all("C29_energy" in r for r in rows)),
        grad_worst=max((r.get("C29_grad_worst", 0.0) for r in rows), default=None),
        energy_worst=max((r["C29_energy"]["diff"] for r in rows if "C29_energy" in r), default=None))
    out["record_71_1"] = read_71_1_controls()
    out["printed"] = dict(envelope_v2=P["envelope_v2"], stored_71_1=out["record_71_1"]["envelope"],
                          stored_reading_b=out["record_71_1"]["reading_b"],
                          note="the envelope values of version 2.0 quote M5.71.1's (E4) numbers; printed with no word")
    out["record_71_1"].pop("envelope")
    return out


# ============================================================================ selftest (a toy potential of its own)
_ok = ORB._ok


def selftest():
    res = []
    src = SCRIPTS_DIR / LDG_NAME
    path = frozen_path_for_selftest()
    L, info = load_frozen(path)
    res.append(_ok("C-25: the tracked frozen script has the pin's sha256 and loads", L is not None and info["ok"]))
    bad = ORB.KDIR / "selftest" / "ldg_bad" / "scripts_frozen"
    bad.mkdir(parents=True, exist_ok=True)
    b = bytearray(src.read_bytes())
    b[100] = (b[100] + 1) % 256
    (bad / LDG_NAME).write_bytes(bytes(b))
    L2, info2 = load_frozen(bad / LDG_NAME)
    res.append(_ok("C-25 failing input: one byte changed is refused", L2 is None and not info2["ok"]))
    # C-27 on a Hessian of its own
    G = sp.diag(2, 5)
    res.append(_ok("C-27 on its own metric: G^-1 G has eigenvalues 1, 1", metric_eigs(G, G) == [1, 1]))
    res.append(_ok("C-27 failing input: the eigenvalues of H itself are G's", sorted(G.eigenvals().keys()) == [2, 5]))
    # the toy potential (A, B, C) = (-2, 1, 1): vacuum S0 = 4/3, oblate saddle (1/2, 3/2), rotor (-2/3, 2)
    ABC, S0, sad = (-2, 1, 1), sp.Rational(4, 3), (sp.Rational(1, 2), sp.Rational(3, 2))
    sy = sym_saddle(L, ABC, S0, sad)
    Vt = chart_V(L, ABC)
    want = sp.nsimplify(Vt.subs({L.SS: sad[0], L.DD: sad[1]}) - Vt.subs({L.SS: S0, L.DD: 0}))
    res.append(_ok("toy chart: the oblate point is stationary with index one, on d = 3S", sy["stationary"]
                   and sy["index"] == 1 and sy["on_line"], f"{sy['eig_chart']}, barrier {sy['barrier']}"))
    E0 = L.poly_Sd(Vt, S0)
    Jt = (1e-12, 0.05, 0.2)
    pts, binfo = build_points(L, E0, Vt, Jt, 1e-3, (-2 / 3, 2.0), S0)
    rows = [read_at(L, E0, J, pts[J], with_string=J > 0.01) for J in Jt]
    r0 = rows[0]
    res.append(_ok("toy: the saddle reading at J = 1e-12 equals the exact barrier within 1e-9",
                   r0["barrier_b"] is not None and abs(r0["barrier_b"] - float(want)) < 1e-9,
                   f"{r0['barrier_b']} vs {float(want)}"))
    for r in rows[1:]:
        d = abs(r["barrier_b"] - r["string"]["barrier"]) if r["barrier_b"] is not None else None
        res.append(_ok(f"toy: the two paths agree within 1e-10 at J = {r['J']}", d is not None and d <= 1e-10,
                       f"{r['barrier_b']} {d}"))
        imgs = r["images"]
        gw = grad_guard(L, E0, r["J"], imgs + [r["saddle"]["x"]])
        gf = grad_guard(L, E0, r["J"], imgs + [r["saddle"]["x"]], drop=True)
        res.append(_ok(f"toy C-29 at J = {r['J']}: gradient within 1e-6 of the finite difference; dropped term fails",
                       gw <= 1e-6 and gf > 1e-3, f"{gw:.1e} {gf:.1e}"))
        eg = energy_guard(L, E0, r["J"], r["saddle"]["x"], ABC, S0)
        res.append(_ok(f"toy C-29 at J = {r['J']}: the saddle's energy against sympy at 50 digits within 1e-12",
                       eg["diff"] <= 1e-12, f"{eg['diff']:.1e}"))
    end = read_end(L, E0, (binfo["S01"], binfo["d01"]), rot_guess=(-2 / 3, 2.0), ABC=ABC, S0=S0)
    sec = end["second"]
    res.append(_ok("toy chart: the frozen end, the clock's own continuation at the bracket's ends, the prints",
                   end["J_star"] is not None and "fold_bracket" in end["printed"] and "eig_at_lo" in sec,
                   f"J* {end['J_star']:.6f}, own fold {end['printed']['fold_bracket']}, agree {sec['agree']}, "
                   f"x_end to rotor {end['printed'].get('dist_x_end_to_rotor_at_lo')}"))
    ch = OwnChart(ABC, S0)
    fold = own_clock_continuation(ch, 1e-3, h_min=5e-7)
    lo_ = fold["J_last"]
    a_lo = own_clock_continuation(ch, 1e-3, J_target=lo_)
    a_hi = own_clock_continuation(ch, 1e-3, J_target=fold["J_refused"])
    res.append(_ok("toy chart: the clock's own continuation exists at its fold's lower end, not at the upper end",
                   a_lo.get("reached") and a_lo["eig"] > 0 and not a_hi.get("reached"),
                   f"fold [{lo_:.7f}, {fold['J_refused']:.7f}], eig {a_lo.get('eig'):.2e}"))
    res.append(_ok("the frozen bracket's width: 0.005 / 2^13", abs(frozen_bracket_width() - 0.005 / 8192) < 1e-18))
    print(f"v2 selftest: {sum(res)} of {len(res)} passed", flush=True)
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
