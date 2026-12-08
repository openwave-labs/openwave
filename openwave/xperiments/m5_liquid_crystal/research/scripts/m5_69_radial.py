"""M5.69: the radial hedgehog of calibration D at a frozen gap (h = 1), section 2 of m5_69_task_details.md, and the
controls R1 and R2 of section 7.

The energy and its reads (numbering of the task document, section 2):

    E[f] = 4 pi A int dr [ f'^2 G(f, r) + W(f, r) ]                                                              (3)
    G = r^2 + 4 kappa s^2 + 4 kappa^2 s^4 / r^2 ,   W = 2 s^2 + 2 kappa s^4 / r^2 + mbar^2 r^2 s^2 ,   s = sin f
    f(0) = pi , f(infinity) = 0 (or f(R) = 0 for the held ball)                                                  (4)
    <r^2>_B = - (2 / pi) int r^2 sin^2 f f' dr                                                                   (5)
    I = (16 pi / 3) A int r^2 sin^2 f (1 + 2 kappa f'^2) (1 + 2 kappa sin^2 f / r^2) dr                         (6)
    M_J = E + (hbar c)^2 J (J + 1) / 2 I ,   Delta - N = 3 (hbar c)^2 / 2 I ,   M_N = E + (Delta - N) / 4           (7)
    Derrick: (E2 - E4 - 3 E6 + 3 E0) / E, the four terms of (1) in order

with A = f_pi^2 / (2 hbar c), mbar = m_pi / hbar c, D_pi = A mbar^2, f_pi = 92.3 MeV, m_pi = 138 MeV, kappa = 0.0731 fm^2,
hbar c = 197.3269804 MeV fm. The density is written for a general strain D = d dq . dq (the plan's d = 2), unit
weights of sigma_2 and sigma_3, and the even mass term D_pi (1 - q0^2) or the linear one 2 D_pi (1 - q0): the other
choices are the failing inputs of R1.

The method (section 3): r = a t / (1 - t), a = 0.6 fm, t uniform on [0, 1]; f linear in t on each cell, the integrand
at the cell midpoints; L-BFGS-B from pi exp(-r / 0.4), then Newton's method on the tridiagonal Hessian (central
differences of the analytic gradient, three colors) to a step of 1e-13. The held ball of radius R: r = R t^2, the
start the infinite-space solution times (1 - (r / R)^4). Newton's method carries a halving line search, and a shift of
the Hessian where it is not positive definite or no shortened step lowers the energy; the end is a pure Newton step
(no shift, full length) below 1e-13, and the shifted and shortened steps are counted in each record.

Equation-to-code map:

    term or read                                   function
    (3) and its parts, the gradient                 energy_grad, parts
    the tridiagonal Hessian, Newton's method        tri_hess, newton
    the infinite-space solve, the held ball         solve_inf, solve_ball
    (5), (6), (7), Derrick, the baryon number       reads
    the continuum r_E of the energy density         r_energy
    controls R1, R2                                 control_R1, control_R2
    the results of the controls, the gates          control_states, launch_decision, words_allowed, hessian_allowed

Commands (from this folder, with the interpreter's -I flag):

    --selftest [--out FILE]          toy-size checks of this script (not controls of the plan)
    --control R1|R2 --out DIR        one try of the control; DIR/result.json, DIR/result_try<n>.json and the profile
                                     (R1: prof_inf.npz, R2: prof_ball5.npz) for the controls that place it
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.linalg import cho_solve_banded, cholesky_banded  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
KDIR = RESEARCH / "checkpoints" / "m5_69" / "run"

HBARC = 197.3269804
FPI = 92.3
MPI = 138.0
KAP = 0.0731
A = FPI ** 2 / (2.0 * HBARC)
MB = MPI / HBARC
DPI = A * MB ** 2
A_INF = 0.6
TRY_LIMIT = 3


def consts(dfac=2.0, pot="even"):
    return dict(dfac=float(dfac), pot=pot)


C_PLAN = consts()


# ----------------------------------------------------------------------------- maps of the radius

def map_inf(t, a=A_INF):
    """r = a t / (1 - t) and dr/dt."""
    return a * t / (1.0 - t), a / (1.0 - t) ** 2


def map_ball(R):
    def m(t, a=None):
        return R * t ** 2, 2.0 * R * t
    return m


# ----------------------------------------------------------------------------- the energy (3)

def parts(fm, fp, r, c):
    """The four integrands per unit r (without 4 pi): r^2 times the densities of (A/2) s1, (A k/2) s2, (A k^2/2) s3 and
    the mass term."""
    s = np.sin(fm)
    d = c["dfac"]
    lr = d * fp ** 2
    la = d * s ** 2 / r ** 2
    s1 = lr + 2.0 * la
    s2 = 2.0 * lr * la + la ** 2
    s3 = lr * la ** 2
    r2 = r ** 2
    e2 = 0.5 * A * s1 * r2
    e4 = 0.5 * A * KAP * s2 * r2
    e6 = 0.5 * A * KAP ** 2 * s3 * r2
    if c["pot"] == "even":
        e0 = DPI * s ** 2 * r2
    else:
        e0 = 2.0 * DPI * (1.0 - np.cos(fm)) * r2
    return e2, e4, e6, e0


def _cells(fint, t, rmap):
    f = np.concatenate([[np.pi], fint, [0.0]])
    dt = np.diff(t)
    tm = 0.5 * (t[1:] + t[:-1])
    rm, rt = rmap(tm)
    fm = 0.5 * (f[1:] + f[:-1])
    ft = np.diff(f) / dt
    return f, dt, rm, rt, fm, ft


def energy_grad(fint, t, rmap, c=C_PLAN, want_grad=True):
    """E of (3) (MeV) on the cells of t, f(0) = pi and f(1) = 0; fint the interior node values. Returns (E, grad) or,
    without the gradient, (E, E2, E4, E6, E0)."""
    f, dt, rm, rt, fm, ft = _cells(fint, t, rmap)
    fp = ft / rt
    e2, e4, e6, e0 = parts(fm, fp, rm, c)
    w = 4.0 * np.pi * rt * dt
    if not want_grad:
        return tuple(float(v) for v in ((e2 + e4 + e6 + e0) @ w, e2 @ w, e4 @ w, e6 @ w, e0 @ w))
    E = float((e2 + e4 + e6 + e0) @ w)
    s = np.sin(fm)
    co = np.cos(fm)
    d = c["dfac"]
    r = rm
    # integrand per dr: fp^2 Gd + Wd with
    #   Gd = (A/2) d r^2 + A k d^2 s^2 + (A k^2 / 2) d^3 s^4 / r^2
    #   Wd = A d s^2 + (A k / 2) d^2 s^4 / r^2 + mass
    Gd = 0.5 * A * d * r ** 2 + A * KAP * d ** 2 * s ** 2 + 0.5 * A * KAP ** 2 * d ** 3 * s ** 4 / r ** 2
    Gf = (2.0 * A * KAP * d ** 2 * s + 2.0 * A * KAP ** 2 * d ** 3 * s ** 3 / r ** 2) * co
    Wf = (2.0 * A * d * s + 2.0 * A * KAP * d ** 2 * s ** 3 / r ** 2) * co
    if c["pot"] == "even":
        Wf = Wf + 2.0 * DPI * r ** 2 * s * co
    else:
        Wf = Wf + 2.0 * DPI * r ** 2 * s
    dE_dfm = 4.0 * np.pi * (fp ** 2 * Gf + Wf) * rt * dt
    dE_dft = 4.0 * np.pi * 2.0 * fp * Gd * dt
    g = np.zeros_like(f)
    g[:-1] += 0.5 * dE_dfm - dE_dft / dt
    g[1:] += 0.5 * dE_dfm + dE_dft / dt
    return E, g[1:-1]


def tri_hess(x, t, rmap, c=C_PLAN, eps=1e-6):
    """The tridiagonal Hessian in banded form (upper, diagonal, lower) by central differences of the gradient, three
    interleaved colors."""
    n = len(x)
    H = np.zeros((3, n))
    for col in range(3):
        v = np.zeros(n)
        v[col::3] = 1.0
        gp = energy_grad(x + eps * v, t, rmap, c)[1]
        gm = energy_grad(x - eps * v, t, rmap, c)[1]
        dg = (gp - gm) / (2.0 * eps)
        for j in range(col, n, 3):
            H[1, j] = dg[j]
            if j >= 1:
                H[0, j] = dg[j - 1]
            if j + 1 < n:
                H[2, j] = dg[j + 1]
    return H


def newton(x, t, rmap, c=C_PLAN, it=200, step=1e-13):
    """Newton's method on the tridiagonal Hessian to a step of `step`, with a halving line search; where the Hessian
    is not positive definite, or no step of the line search lowers the energy, the step is taken with the Hessian plus
    mu times its largest diagonal entry (mu raised tenfold from 1e-12 until it does). The end is reached only by a
    pure Newton step (mu = 0, full step) below `step`; the shifted and shortened steps are counted in the record."""
    k = 0
    last = None
    shifted = 0
    shortened = 0
    pure_end = False
    for k in range(it):
        E, g = energy_grad(x, t, rmap, c)
        H = tri_hess(x, t, rmap, c)
        hmax = float(np.abs(H[1]).max())
        mu = 0.0
        while True:
            Hs = H.copy()
            Hs[1] += mu * hmax
            up = np.zeros((2, len(x)))
            up[0, 1:] = Hs[0, 1:]
            up[1] = Hs[1]
            try:
                cb = cholesky_banded(up, lower=False)
                dx = cho_solve_banded((cb, False), -g)
            except np.linalg.LinAlgError:
                mu = 1e-12 if mu == 0.0 else 10.0 * mu
                continue
            lam = 1.0
            while energy_grad(x + lam * dx, t, rmap, c, False)[0] > E + 1e-14 * abs(E) and lam > 1e-6:
                lam *= 0.5
            if energy_grad(x + lam * dx, t, rmap, c, False)[0] <= E + 1e-14 * abs(E):
                break
            mu = 1e-12 if mu == 0.0 else 10.0 * mu
            if mu > 1e6:
                break
        shifted += int(mu > 0.0)
        shortened += int(lam < 1.0)
        x = x + lam * dx
        last = float(np.abs(lam * dx).max())
        if last < step and mu == 0.0 and lam == 1.0:
            pure_end = True
            break
    E, g = energy_grad(x, t, rmap, c)
    return x, dict(newton_iterations=k + 1, last_step=last, gmax=float(np.abs(g).max()), shifted_steps=shifted,
                   shortened_steps=shortened, ended_by_pure_newton_step=pure_end)


def solve_inf(cells, c=C_PLAN, a=A_INF):
    """The infinite-space hedgehog on `cells` cells: L-BFGS-B from pi exp(-r / 0.4), then Newton's method."""
    t = np.linspace(0.0, 1.0, cells + 1)
    rmap = lambda tt, aa=a: map_inf(tt, aa)  # noqa: E731
    r = rmap(t[1:-1])[0]
    x0 = np.pi * np.exp(-r / 0.4)
    res = minimize(lambda z: energy_grad(z, t, rmap, c), x0, jac=True, method="L-BFGS-B",
                   options=dict(maxiter=200000, maxcor=50, ftol=1e-16, gtol=1e-13))
    x, info = newton(res.x, t, rmap, c)
    info.update(lbfgs_iterations=int(res.nit), lbfgs_message=str(res.message))
    return dict(x=x, t=t, rmap=rmap, c=c, info=info, kind="inf", a=a)


def solve_ball(R, cells, sol_inf, c=C_PLAN):
    """The ball of radius R with f(R) = 0 on r = R t^2, from the infinite-space solution times (1 - (r / R)^4)."""
    t = np.linspace(0.0, 1.0, cells + 1)
    rmap = map_ball(R)
    rb = rmap(t[1:-1])[0]
    r_inf, f_inf = profile_arrays(sol_inf)
    x0 = np.interp(rb, r_inf, f_inf, right=0.0) * (1.0 - (rb / R) ** 4)
    x, info = newton(x0, t, rmap, c)
    return dict(x=x, t=t, rmap=rmap, c=c, info=info, kind="ball", R=R)


def profile_arrays(sol):
    """The nodes (r, f) of a solution, the infinite end dropped."""
    t, x = sol["t"], sol["x"]
    r = sol["rmap"](t[:-1])[0] if sol["kind"] == "inf" else sol["rmap"](t)[0]
    f = np.concatenate([[np.pi], x]) if sol["kind"] == "inf" else np.concatenate([[np.pi], x, [0.0]])
    return r, f


def save_profile(sol, path):
    r, f = profile_arrays(sol)
    path = Path(path)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, r=r, f=f, kind=sol["kind"], R=float(sol.get("R", np.inf)), cells=len(sol["t"]) - 1)
    os.replace(tmp, path)


def load_profile(path):
    with np.load(path, allow_pickle=False) as d:
        return np.array(d["r"]), np.array(d["f"])


# ----------------------------------------------------------------------------- the reads (5) to (7)

def reads(sol):
    x, t, rmap, c = sol["x"], sol["t"], sol["rmap"], sol["c"]
    E, E2, E4, E6, E0 = energy_grad(x, t, rmap, c, want_grad=False)
    f, dt, rm, rt, fm, ft = _cells(x, t, rmap)
    fp = ft / rt
    dr = rt * dt
    s = np.sin(fm)
    d = c["dfac"]
    lr = d * fp ** 2
    la = d * s ** 2 / rm ** 2
    I = (8.0 * np.pi / 3.0) * A * d * float((rm ** 2 * s ** 2 * (1.0 + KAP * lr) * (1.0 + KAP * la) * dr).sum())
    bdens = -(2.0 / np.pi) * s ** 2 * fp * dr
    Btot = float(bdens.sum())
    rms = float(np.sqrt((rm ** 2 * bdens).sum()))
    dn = 3.0 * HBARC ** 2 / (2.0 * I)
    return dict(E=E, E2=E2, E4=E4, E6=E6, E0=E0, derrick=(E2 - E4 - 3.0 * E6 + 3.0 * E0) / E, I=I, B=Btot, rms=rms,
                DeltaN=dn, MN=E + dn / 4.0, M_Delta=E + 15.0 * HBARC ** 2 / (8.0 * I))


def r_energy(sol, w6=1.0):
    """The continuum rms radius of the energy density of (3) (w6 the weight of the sextic term)."""
    x, t, rmap, c = sol["x"], sol["t"], sol["rmap"], sol["c"]
    f, dt, rm, rt, fm, ft = _cells(x, t, rmap)
    fp = ft / rt
    e2, e4, e6, e0 = parts(fm, fp, rm, c)
    dens = (e2 + e4 + w6 * e6 + e0) * rt * dt
    return float(np.sqrt((rm ** 2 * dens).sum() / dens.sum()))


# ----------------------------------------------------------------------------- controls

def write_json(path, d):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(jsonable(d), indent=1) + "\n")
    os.replace(tmp, path)


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, float) and not np.isfinite(o):
        return str(o)
    return o


def next_try(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    n = 1 + len(list(out.glob("result_try*.json")))
    if n > TRY_LIMIT:
        raise SystemExit(f"three tries used in {out}")
    return n


def finish_control(out, n, res):
    res["try"] = n
    res["finished"] = time.time()
    write_json(Path(out) / f"result_try{n}.json", res)
    write_json(Path(out) / "result.json", res)
    print(json.dumps(jsonable(dict(id=res["id"], met=res["met"], fail_input_fails=res.get("fail_input_fails"),
                                   fail_input_as_plan_says=res.get("fail_input_as_plan_says")))), flush=True)
    return res


R1_BAR = dict(E=(1450.9029, 0.005), rms=(0.52522, 1e-5), I=(199.3733, 0.005), DeltaN=(292.9525, 0.01))
R2_BAR = dict(E=(1450.995, 0.005), I=(198.798, 0.005), rms=(0.52512, 1e-5))
R1_PLAN_TIME = dict(E=1450.902912, rms=0.525221, I=199.373298, DeltaN=292.952498, MN=1524.141037, derrick="below 1e-6",
                    fail_no_factor_2=dict(E=512.97, DeltaN=1657.2), fail_linear_mass=dict(E=1464.77, rms=0.51792, DeltaN=299.73))
R2_PLAN_TIME = dict(E=1450.995, rms=0.52512, I=198.798, DeltaN=293.80, MN=1524.45, fail_diagonal_4sqrt3=1450.909)


def bar_check(rd, bar):
    return {k: dict(value=rd[k], target=v, tol=tol, met=bool(abs(rd[k] - v) <= tol)) for k, (v, tol) in bar.items()}


def control_R1(out, cells=3200):
    """R1: equations (3) to (7) at 3200 cells by Newton's method against the bars of section 3. The failing inputs:
    D without the factor 2 (512.97) and the linear mass term 2 D_pi (1 - q0) (1464.77)."""
    n = next_try(out)
    res = dict(id="R1", started=time.time(), cells=cells, plan_time=R1_PLAN_TIME)
    sol = solve_inf(cells)
    rd = reads(sol)
    chk = bar_check(rd, R1_BAR)
    der_ok = abs(rd["derrick"]) < 1e-6
    res.update(reads=rd, solver=sol["info"], checks=chk, derrick_met=bool(der_ok))
    res["met"] = bool(all(v["met"] for v in chk.values()) and der_ok)
    save_profile(sol, Path(out) / "prof_inf.npz")
    res["profile"] = "prof_inf.npz"
    fails = {}
    for tag, c in (("no_factor_2", consts(dfac=1.0)), ("linear_mass", consts(pot="linear"))):
        sf = solve_inf(cells, c=c)
        rf = reads(sf)
        cf = bar_check(rf, R1_BAR)
        fails[tag] = dict(reads=rf, solver=sf["info"], checks=cf, passes=bool(all(v["met"] for v in cf.values()) and abs(rf["derrick"]) < 1e-6))
    res["fail_input"] = fails
    res["fail_input_fails"] = bool(not any(v["passes"] for v in fails.values()))
    res["fail_input_as_plan_says"] = bool(abs(fails["no_factor_2"]["reads"]["E"] - 512.97) <= 0.01
                                          and abs(fails["linear_mass"]["reads"]["E"] - 1464.77) <= 0.01)
    print(f"R1: E {rd['E']:.6f} rms {rd['rms']:.6f} I {rd['I']:.6f} DN {rd['DeltaN']:.6f} MN {rd['MN']:.6f} Derrick {rd['derrick']:.2e}"
          f" | without the factor 2 E {fails['no_factor_2']['reads']['E']:.3f}, linear mass E {fails['linear_mass']['reads']['E']:.3f}", flush=True)
    return finish_control(out, n, res)


def control_R2(out, cells=3200, R=5.0):
    """R2: the held ball of radius 5 at 3200 cells (the start: the infinite-space solve at 3200 cells) against
    1450.995, 198.798, 0.52512. The failing input: the ball radius taken as the box diagonal; the box's half-diagonal
    5 sqrt 3 and the row 4 sqrt 3 of the table of section 3 (1450.909) are both read."""
    n = next_try(out)
    res = dict(id="R2", started=time.time(), cells=cells, R=R, plan_time=R2_PLAN_TIME)
    s_inf = solve_inf(cells)
    sol = solve_ball(R, cells, s_inf)
    rd = reads(sol)
    chk = bar_check(rd, R2_BAR)
    res.update(reads=rd, solver=sol["info"], checks=chk, met=bool(all(v["met"] for v in chk.values())))
    coarse = reads(solve_ball(R, cells // 2, s_inf))
    res["change_from_half_cells_E"] = rd["E"] - coarse["E"]
    res["r_E_continuum"] = r_energy(sol)
    res["r_E_continuum_without_sextic"] = r_energy(sol, w6=0.0)
    save_profile(sol, Path(out) / "prof_ball5.npz")
    res["profile"] = "prof_ball5.npz"
    fails = {}
    for tag, Rf in (("half_diagonal_5sqrt3", 5.0 * np.sqrt(3.0)), ("table_row_4sqrt3", 4.0 * np.sqrt(3.0))):
        rf = reads(solve_ball(Rf, cells, s_inf))
        cf = bar_check(rf, R2_BAR)
        fails[tag] = dict(R=Rf, reads=rf, checks=cf, passes=bool(all(v["met"] for v in cf.values())))
    res["fail_input"] = fails
    res["fail_input_fails"] = bool(not any(v["passes"] for v in fails.values()))
    res["fail_input_as_plan_says"] = bool(abs(fails["table_row_4sqrt3"]["reads"]["E"] - 1450.909) <= 0.0005)
    print(f"R2: E {rd['E']:.6f} I {rd['I']:.6f} rms {rd['rms']:.6f} DN {rd['DeltaN']:.4f} | 5 sqrt 3 E {fails['half_diagonal_5sqrt3']['reads']['E']:.4f},"
          f" 4 sqrt 3 E {fails['table_row_4sqrt3']['reads']['E']:.4f}", flush=True)
    return finish_control(out, n, res)


CONTROLS = dict(R1=control_R1, R2=control_R2)


# ----------------------------------------------------------------------------- the results of the controls (one reader)

CONTROL_IDS = ("R1", "R2", "R3", "C1", "C2", "C3", "C4", "C5", "C6", "C7", "W1", "H1", "H2", "H5", "H6")
ROW_GUARDS = ("R3", "C1", "C2", "C3", "C4", "C5", "C6", "C7")  # section 7: no row starts without them
WORD_GUARDS = ("R1", "R2", "R3", "W1")  # the comparison words of section 8
HESSIAN_GUARDS = ("H1", "H2", "H5")  # test 1 of section 6; H6 through test 4n
LAUNCH_REQUIRED = tuple(c for c in CONTROL_IDS if c != "H1")  # H1 runs beside the relaxations


def control_states(kdir=None):
    """The result file of every control: exists, met, try. The one reader used by the launcher, the Hessian units and
    the words."""
    kdir = KDIR if kdir is None else Path(kdir)
    out = {}
    for cid in CONTROL_IDS:
        f = kdir / "controls" / cid / "result.json"
        if f.exists():
            d = json.loads(f.read_text())
            out[cid] = dict(exists=True, met=bool(d.get("met")), tries=d.get("try"))
        else:
            out[cid] = dict(exists=False, met=None, tries=None)
    return out


def launch_decision(states):
    """(a) every control but H1 has a result file, else the launch is refused; (b) a row guard not met: no row starts."""
    missing = [c for c in LAUNCH_REQUIRED if not states[c]["exists"]]
    unmet = [c for c in ROW_GUARDS if states[c]["exists"] and not states[c]["met"]]
    return dict(refuse=bool(missing), missing=missing, rows_start=bool(not missing and not unmet), unmet_row_guards=unmet)


def words_allowed(states):
    """(c) the comparison words are withheld when R1, R2, R3 or W1 is not met."""
    unmet = [c for c in WORD_GUARDS if not states[c]["met"]]
    return dict(allowed=not unmet, reason=("control " + ", ".join(unmet) + " not met") if unmet else None)


def hessian_allowed(states):
    """A Hessian unit runs only with every row guard met and H1, H2, H5 met (test 1)."""
    for c in ROW_GUARDS + HESSIAN_GUARDS:
        if not states[c]["exists"]:
            return False, f"{c} has no result file"
        if not states[c]["met"]:
            return False, f"{c} not met"
    return True, None


def selftest_gates(tmp):
    """The four branches on synthetic result files."""
    ok = True
    out = {}

    def write_all(met, skip=()):
        for cid in CONTROL_IDS:
            f = Path(tmp) / "controls" / cid / "result.json"
            if cid in skip:
                if f.exists():
                    f.unlink()
                continue
            write_json(f, dict(id=cid, met=met.get(cid, True), **{"try": 1}))

    write_all({}, skip=("H1",))
    st = control_states(tmp)
    d = launch_decision(st)
    out["all_met"] = d
    ok &= not d["refuse"] and d["rows_start"] and words_allowed(st)["allowed"]
    write_all({}, skip=("H1", "H6"))
    d = launch_decision(control_states(tmp))
    out["missing_H6"] = d
    ok &= d["refuse"] and d["missing"] == ["H6"]
    write_all({"C4": False}, skip=("H1",))
    st = control_states(tmp)
    d = launch_decision(st)
    out["C4_unmet"] = d
    ok &= not d["refuse"] and not d["rows_start"] and d["unmet_row_guards"] == ["C4"] and hessian_allowed(st)[0] is False
    write_all({"W1": False}, skip=("H1",))
    st = control_states(tmp)
    out["W1_unmet"] = dict(launch=launch_decision(st), words=words_allowed(st))
    ok &= launch_decision(st)["rows_start"] and not words_allowed(st)["allowed"] and words_allowed(st)["reason"] == "control W1 not met"
    write_all({"H2": False})
    st = control_states(tmp)
    out["H2_unmet"] = hessian_allowed(st)
    ok &= hessian_allowed(st) == (False, "H2 not met") and launch_decision(st)["rows_start"]
    write_all({})
    ok &= hessian_allowed(control_states(tmp)) == (True, None)
    out["ok"] = bool(ok)
    return out


# ----------------------------------------------------------------------------- the script's own checks

def selftest():
    """Toy sizes only (not the controls' 3200 cells): the gradient against central differences, Newton's convergence,
    the baryon number, the identity of the parts, the ball's continuity in R, the failing-input switches."""
    out = {}
    ok = True
    rng = np.random.default_rng(11)
    n = 160
    t = np.linspace(0.0, 1.0, n + 1)
    rmap = lambda tt, aa=0.7: map_inf(tt, aa)  # noqa: E731
    r = rmap(t[1:-1])[0]
    for tag, c in (("plan", C_PLAN), ("no_factor_2", consts(dfac=1.0)), ("linear", consts(pot="linear"))):
        x = np.pi * np.exp(-r / 0.5) + 0.01 * rng.standard_normal(n - 1)
        E, g = energy_grad(x, t, rmap, c)
        errs = []
        for j in rng.choice(n - 1, 20, replace=False):
            e = np.zeros(n - 1)
            e[j] = 1e-6
            fd = (energy_grad(x + e, t, rmap, c, False)[0] - energy_grad(x - e, t, rmap, c, False)[0]) / 2e-6
            errs.append(abs(fd - g[j]) / max(np.abs(g).max(), 1e-300))
        parts_sum = energy_grad(x, t, rmap, c, False)
        ident = abs(parts_sum[0] - sum(parts_sum[1:])) / abs(parts_sum[0])
        out[f"gradient_{tag}"] = dict(max_rel=max(errs), parts_identity=ident)
        ok &= max(errs) < 1e-7 and ident < 1e-13
    s = solve_inf(400)
    rd = reads(s)
    out["inf_400"] = dict(reads=rd, info=s["info"])
    ok &= s["info"]["last_step"] < 1e-12 and abs(rd["B"] - 1.0) < 1e-4 and abs(rd["derrick"]) < 1e-5
    ok &= 1400 < rd["E"] < 1500
    b4 = reads(solve_ball(4.0, 400, s))
    b45 = reads(solve_ball(4.5, 400, s))
    out["ball_400"] = dict(R4=b4, R45=b45)
    ok &= b4["E"] > b45["E"] > rd["E"] - 0.05 and abs(b4["B"] - 1.0) < 1e-3
    out["r_E_inf_400"] = r_energy(s)
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        out["gates"] = selftest_gates(tmp)
    ok &= out["gates"]["ok"]
    out["ok"] = bool(ok)
    print("radial selftest", "PASSED" if ok else "FAILED", json.dumps(jsonable({k: v for k, v in out.items() if k.startswith("gradient")})),
          f"E400 {rd['E']:.5f} I {rd['I']:.4f} rms {rd['rms']:.6f} B {rd['B']:.6f} Derrick {rd['derrick']:.1e} | ball 4 {b4['E']:.4f}, 4.5 {b45['E']:.4f}",
          flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--control")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.selftest:
        r = selftest()
        if a.out:
            write_json(Path(a.out), r)
        sys.exit(0 if r["ok"] else 1)
    if a.control:
        if a.control not in CONTROLS:
            raise SystemExit(f"unknown control {a.control}")
        CONTROLS[a.control](Path(a.out) if a.out else KDIR / "controls" / a.control)
        return
    ap.print_help()


if __name__ == "__main__":
    main()
