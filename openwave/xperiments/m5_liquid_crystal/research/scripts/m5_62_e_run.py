"""M5.62 part E: the rows of the line crossing (plan sections E.7 and E.8 of m5_62_task_details.md), one row or one
control per process, single thread.

The time evolution is the stepper of M5.47 (m5_47_evolve.Field, RK4, stage), unchanged: the action of M5.42 at J = 0
(m5_42_eq42.py) on the mirror-averaged stencil with the time part of M5.47 section 1, L1 = 0.03, kappa = v = 1,
c_k = 1 + delta^k, the outer shell held, classical fourth-order Runge-Kutta on (M, p).

    --k DELTA      K0 to K5 of M5.47 section 4 on the J/K seed (half-width 8, N = 33), with its thresholds
    --v DELTA      the vacuum job V1 of M5.47 at this delta (noise 1e-5, length 24, step 0.01) and its K6 read
    --row NAME     a row of E.8: R (relaxation, L-BFGS-B on m5_42_eq42.Model), P, P0, M, or a crossing row
    --read NAME    the reads of a finished crossing row from its snapshots (E.4, E.9), at g* and 0.7 g*
    --list         the rows

The flag of P0 (new code): the commutator term of the time part removed. It is made without touching the stepper:
the rate and the time forces come from the stage with kappa = 0, and the force of the quartic static term is added
from two static passes (kappa = 1 minus kappa = 0).

Snapshots of the causal ball every 0.25 in float32; at the quarter-times that fall between two steps of 0.02, the
state is the cubic Hermite interpolant of the two neighboring steps (M and its rate at both). Each row checkpoints
every 50 steps, reads the stop flag of the launcher (M5_62_STOP_FLAG) every 10 steps, and writes an end file.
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
from numba import njit  # noqa: E402
from scipy.ndimage import map_coordinates  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m5_42_eq42 as Q  # noqa: E402
import m5_47_evolve as E  # noqa: E402
import m5_47_waves as WV  # noqa: E402
import m5_62_e_reads as RD  # noqa: E402
import m5_62_e_seeds as SD  # noqa: E402

L1, KAPPA, V = 0.03, 1.0, 1.0
RS = 0.6
D0 = 3.0
WORK = Path(os.environ.get("M562E_WORK", str(HERE.parent / "checkpoints" / "m5_62" / "e")))
ROWS_DIR = WORK / "rows"
CKPT_EVERY = 50
FLAG_EVERY = 10


def hh(h):
    return "050" if abs(h - 0.5) < 1e-9 else "0375"


def dd(delta):
    return "32" if abs(delta - 0.32) < 1e-9 else "50"


# ----------------------------------------------------------------------------- the rows of E.8

def build_rows():
    R = {}
    for h in (0.5, 0.375):
        for delta in (0.32, 0.5):
            for c in "IJK":
                R[f"R-{c}{dd(delta)}-{hh(h)}"] = dict(kind="R", cls=c, delta=delta, h=h, H=12.0)
        for delta in (0.32, 0.5):
            R[f"P-K{dd(delta)}-{hh(h)}"] = dict(kind="P", cls="K", delta=delta, h=h, H=12.0, dt=0.02, t_end=8.0, p0=False)
        R[f"P0-K32-{hh(h)}"] = dict(kind="P", cls="K", delta=0.32, h=h, H=12.0, dt=0.02, t_end=8.0, p0=True)
        for c, delta, u in (("J", 0.32, 0.3), ("J", 0.32, 0.6), ("K", 0.32, 0.3), ("K", 0.32, 0.6), ("J", 0.5, 0.6), ("K", 0.5, 0.6)):
            R[f"M-{c}{dd(delta)}-{int(u * 10)}-{hh(h)}"] = dict(kind="M", cls=c, delta=delta, u=u, h=h, H=18.0, dt=0.02, t_end=10.0)
        for name, delta, ca, cb, u in (("X1", 0.32, "J", "K", 0.3), ("X2", 0.32, "J", "K", 0.6), ("X0", 0.32, "J", "K", 0.0),
                                       ("Q1", 0.5, "J", "K", 0.3), ("Q2", 0.5, "J", "K", 0.6), ("S1", 0.32, "K", "K", 0.3),
                                       ("S2", 0.32, "K", "K", 0.6)):
            R[f"{name}-{hh(h)}"] = dict(kind="X", base=name, delta=delta, ca=ca, cb=cb, u=u, h=h, H=27.0, dt=0.02, t_end=19.0)
    R["M-K32-6-050-H22"] = dict(kind="M", cls="K", delta=0.32, u=0.6, h=0.5, H=22.0, dt=0.02, t_end=10.0)
    R["X1h-050"] = dict(kind="X", base="X1", delta=0.32, ca="J", cb="K", u=0.3, h=0.5, H=27.0, dt=0.01, t_end=19.0)
    R["X2h-050"] = dict(kind="X", base="X2", delta=0.32, ca="J", cb="K", u=0.6, h=0.5, H=27.0, dt=0.01, t_end=19.0)
    R["X2b-050"] = dict(kind="X", base="X2", delta=0.32, ca="J", cb="K", u=0.6, h=0.5, H=21.0, dt=0.02, t_end=13.0)
    return R


ROWS = build_rows()


def stop_raised():
    flag = os.environ.get("M5_62_STOP_FLAG")
    return bool(flag and os.path.exists(flag))


def power_guard(log):
    try:
        sys.path.insert(0, os.path.expanduser("~/Library/Application Support/UPSSentinel"))
        import ups_guard
        ups_guard.register()
        return ups_guard
    except Exception as e:  # noqa: BLE001
        log(f"no power guard: {e}")
        return None


def make_logger(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    f = open(path, "a")

    def log(msg):
        line = f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        f.write(line + "\n")
        f.flush()
    return log


def write_end(name, d):
    ROWS_DIR.mkdir(parents=True, exist_ok=True)
    (ROWS_DIR / f"{name}.end.json").write_text(json.dumps(RD.jsonable(d), indent=1) + "\n")


def read_end(name):
    f = ROWS_DIR / f"{name}.end.json"
    return json.loads(f.read_text()) if f.exists() else None


# ----------------------------------------------------------------------------- the energy density per node

@njit(cache=True)
def udens(m6, wts, h, L1, kap, v, c1, c2, c3, IDX, out):
    """The density of U per node (U = h^3 sum out): the static part of m5_47_evolve.stage, node by node."""
    N = m6.shape[0]
    D = np.zeros((3, 2, 3, 3))
    val = np.zeros((3, 2), dtype=np.bool_)
    Mn = np.zeros((3, 3))
    M2 = np.zeros((3, 3))
    C = np.zeros((3, 3))
    Tm = np.zeros((3, 3))
    for i in range(N):
        for j in range(N):
            for k in range(N):
                val[0, 0] = i > 0
                val[0, 1] = i < N - 1
                val[1, 0] = j > 0
                val[1, 1] = j < N - 1
                val[2, 0] = k > 0
                val[2, 1] = k < N - 1
                wn = 0.0
                for a in range(2):
                    if val[0, a]:
                        for b in range(2):
                            if val[1, b]:
                                for c in range(2):
                                    if val[2, c]:
                                        wn += wts[a, b, c]
                for a in range(3):
                    for b in range(3):
                        Mn[a, b] = m6[i, j, k, IDX[a, b]]
                for ax in range(3):
                    for s in range(2):
                        if val[ax, s]:
                            ii, jj, kk = i, j, k
                            st = 2 * s - 1
                            if ax == 0:
                                ii += st
                            elif ax == 1:
                                jj += st
                            else:
                                kk += st
                            for a in range(3):
                                for b in range(3):
                                    D[ax, s, a, b] = (m6[ii, jj, kk, IDX[a, b]] - Mn[a, b]) / h
                dens = 0.0
                if wn > 0.0:
                    for a in range(3):
                        for b in range(3):
                            s2 = 0.0
                            for c in range(3):
                                s2 += Mn[a, c] * Mn[c, b]
                            M2[a, b] = s2
                    t1 = Mn[0, 0] + Mn[1, 1] + Mn[2, 2] - c1
                    t2 = M2[0, 0] + M2[1, 1] + M2[2, 2] - c2
                    t3 = -c3
                    for a in range(3):
                        for b in range(3):
                            t3 += M2[a, b] * Mn[b, a]
                    dens += v * wn * (t1 * t1 + t2 * t2 + t3 * t3)
                for ax in range(3):
                    o1 = (ax + 1) % 3
                    o2 = (ax + 2) % 3
                    for s in range(2):
                        if not val[ax, s]:
                            continue
                        wd = 0.0
                        for p in range(2):
                            if val[o1, p]:
                                for q in range(2):
                                    if val[o2, q]:
                                        if ax == 0:
                                            wd += wts[s, p, q]
                                        elif ax == 1:
                                            wd += wts[q, s, p]
                                        else:
                                            wd += wts[p, q, s]
                        s2 = 0.0
                        for a in range(3):
                            for b in range(3):
                                s2 += D[ax, s, a, b] * D[ax, s, a, b]
                        dens += L1 * wd * s2
                for ax in range(3):
                    bx = (ax + 1) % 3
                    cx = (ax + 2) % 3
                    for s in range(2):
                        if not val[ax, s]:
                            continue
                        for t in range(2):
                            if not val[bx, t]:
                                continue
                            wc = 0.0
                            for q in range(2):
                                if val[cx, q]:
                                    if ax == 0:
                                        wc += wts[s, t, q]
                                    elif ax == 1:
                                        wc += wts[q, s, t]
                                    else:
                                        wc += wts[t, q, s]
                            if wc <= 0.0:
                                continue
                            for a in range(3):
                                for b in range(3):
                                    s1 = 0.0
                                    for c in range(3):
                                        s1 += D[ax, s, a, c] * D[bx, t, c, b] - D[bx, t, a, c] * D[ax, s, c, b]
                                    C[a, b] = s1
                            s2 = 0.0
                            for a in range(3):
                                for b in range(3):
                                    s2 += C[a, b] * C[a, b]
                            dens += kap * wc * s2
                out[i, j, k] = dens


def energy_density(F, m6, p6=None):
    """Per-node E = U + T (with p, T from the rate A^-1 p)."""
    u = np.zeros(m6.shape[:3])
    udens(m6, F.wts, F.h, F.L1, F.kappa, F.v, F.ck[0], F.ck[1], F.ck[2], Q.IDX, u)
    e = u * F.h ** 3
    if p6 is not None:
        r, f = np.zeros(F.shape6), np.zeros(F.shape6)
        F.rhs(m6, p6, r, f)
        e = e + 0.5 * (r * p6).sum(-1)
    return e


# ----------------------------------------------------------------------------- the flag of P0

class FieldP0(E.Field):
    """The field of M5.47 with the commutator term of the time part removed (row P0)."""

    def rhs(self, m6, p6, r6, f6):
        e = E.stage(m6, p6, r6, f6, self.wts, self.h, self.L1, 0.0, self.v, self.ck[0], self.ck[1], self.ck[2], E.SOLVE, True, Q.IDX, E.PA, E.PB)
        g1, g0 = np.zeros(self.shape6), np.zeros(self.shape6)
        s1 = E.stage(m6, p6, r6, g1, self.wts, self.h, self.L1, self.kappa, self.v, self.ck[0], self.ck[1], self.ck[2], E.STATIC, True, Q.IDX, E.PA, E.PB)
        E.stage(m6, p6, r6, g0, self.wts, self.h, self.L1, 0.0, self.v, self.ck[0], self.ck[1], self.ck[2], E.STATIC, True, Q.IDX, E.PA, E.PB)
        d = g1 - g0
        d[~self.interior] = 0.0
        f6 += d
        U = e[0] + s1[1] + e[2]
        return dict(U2=e[0], U4=s1[1], UV=e[2], U=U, T=e[3], E=U + e[3], bad=int(e[4]))

    def momentum(self, m6, r6, p6, f6=None, with_U=False):
        e = E.stage(m6, p6, r6, self._scratch if f6 is None else f6, self.wts, self.h, self.L1, 0.0, self.v, self.ck[0], self.ck[1],
                    self.ck[2], E.RATE, with_U, Q.IDX, E.PA, E.PB)
        return dict(U2=e[0], U4=e[1], UV=e[2], U=e[0] + e[1] + e[2], T=e[3], E=e[0] + e[1] + e[2] + e[3], bad=int(e[4]))


# ----------------------------------------------------------------------------- K0 to K5 and V

def controls_k(delta, out_dir, log):
    rng = np.random.default_rng(4700)
    hb, N = 8.0, 33
    F = E.Field(N, hb, delta=delta, L1=L1)
    model = Q.Model(N, hb, delta=delta, L1=L1)
    seed, _ = SD.pair_state(F.x, delta, "J", "K", D0, RS, 0.0)
    res = {}
    res["K0"] = [E.control_k0(F, model, seed, "J/K seed")]
    res["K1"] = [E.control_k1(F, model, seed, "J/K seed")]
    res["K2"] = E.control_k2(F, seed.copy(), rng)
    res["K3"] = [E.control_k3(F, seed, rng, "J/K seed")]
    for k in ("K0", "K1", "K2", "K3"):
        log(f"{k} {json.dumps(res[k])}")
    e1 = {}
    for dt in (0.03, 0.015):
        e1[dt] = run_e1(F, model, seed, dt)
        log(f"E1 step {dt}: drift/T0 {e1[dt]['drift_over_T0']:.3e} return/turn {e1[dt]['return_over_turn']:.3e} bad {e1[dt]['not_positive']}")
    c, f = e1[0.03], e1[0.015]
    ratio = c["drift"] / f["drift"] if f["drift"] > 0 else float("inf")
    res["K4"] = dict(drift_over_T0_at_0015=f["drift_over_T0"], drift_over_T0_at_003=c["drift_over_T0"], ratio=ratio,
                     passed=bool(f["drift_over_T0"] < 1e-4 and 12 <= ratio <= 48))
    gain = c["error_after_the_return"] / f["error_after_the_return"]
    res["K5"] = dict(turn_at_0015=f["displacement_at_the_turn"], return_at_0015=f["error_after_the_return"],
                     return_over_turn_at_0015=f["return_over_turn"], return_at_003=c["error_after_the_return"], gain=gain,
                     passed=bool(f["return_over_turn"] <= 0.01 and gain >= 8))
    res["E1"] = {str(k): v for k, v in e1.items()}

    def ok(v):
        return all(x["passed"] for x in v) if isinstance(v, list) else v["passed"]
    res["passed"] = {k: ok(res[k]) for k in ("K0", "K1", "K2", "K3", "K4", "K5")}
    res["all_passed"] = all(res["passed"].values())
    res["delta"] = delta
    log(f"K4 {json.dumps(res['K4'])}")
    log(f"K5 {json.dumps(res['K5'])}")
    log(f"passed {res['passed']}")
    return res


def run_e1(F, model, m0, dt, length=10.0, share=0.01):
    """The E1 job of M5.47 on the seed: at rest with the rate Omega [G, M] (zero on the shell), T = share of U; forward,
    then back with p reversed."""
    K = E.twist_rate(model, m0) * F.interior[..., None]
    p = np.zeros(F.shape6)
    f = np.zeros(F.shape6)
    T1 = F.momentum(m0, K, p)["T"]
    U0 = F.static(m0, f)["U"]
    om = np.sqrt(share * U0 / T1)
    p *= om
    m = m0.copy()
    rk = E.RK4(F)
    n = int(round(length / dt))
    series = []
    bad = 0
    for s in range(n):
        e = rk.step(m, p, dt)
        bad += e["bad"]
        series.append((s * dt, e["E"], e["T"], e["U"]))
    e = F.rhs(m, p, rk.r, rk.f)
    series.append((n * dt, e["E"], e["T"], e["U"]))
    turn = float(np.abs(m - m0).max())
    p *= -1.0
    for s in range(n):
        bad += rk.step(m, p, dt)["bad"]
    back = float(np.abs(m - m0).max())
    S = np.array(series)
    return dict(step=dt, steps=n, length=length, Omega=float(om), U0=U0, T0=float(S[0, 2]), E0=float(S[0, 1]),
                drift=float(np.abs(S[:, 1] - S[0, 1]).max()), drift_over_T0=float(np.abs(S[:, 1] - S[0, 1]).max() / S[0, 2]),
                displacement_at_the_turn=turn, error_after_the_return=back, return_over_turn=back / turn, not_positive=bad)


def k45_from(c, f):
    """K4 and K5 of M5.47 section 4 from the E1 runs at the steps 0.03 (c) and 0.015 (f), as in controls_k."""
    ratio = c["drift"] / f["drift"] if f["drift"] > 0 else float("inf")
    gain = c["error_after_the_return"] / f["error_after_the_return"]
    return dict(K4=dict(drift_over_T0_at_0015=f["drift_over_T0"], drift_over_T0_at_003=c["drift_over_T0"], ratio=ratio,
                        passed=bool(f["drift_over_T0"] < 1e-4 and 12 <= ratio <= 48)),
                K5=dict(return_at_0015=f["error_after_the_return"], return_over_turn_at_0015=f["return_over_turn"],
                        return_at_003=c["error_after_the_return"], gain=gain, passed=bool(f["return_over_turn"] <= 0.01 and gain >= 8)))


def e1_of_record(log):
    """A defect search of the control (outside the plan): the control path of --k (run_e1, k45_from) on the input of
    record of M5.47, the job E1 on B0a (delta 0.05, half-width 8, N = 33), as m5_47_evolve.py --controls builds it."""
    m0, hb, N = E.load_base("B0a", HERE.parent / "data")
    F = E.Field(N, hb, delta=0.05, L1=L1)
    model = Q.Model(N, hb, delta=0.05, L1=L1)
    e1 = {dt: run_e1(F, model, m0, dt) for dt in (0.03, 0.015)}
    out = k45_from(e1[0.03], e1[0.015])
    out["E1"] = {str(k): v for k, v in e1.items()}
    out["of_record"] = dict(K4_drift_over_T0_at_0015=8.02e-08, K4_drift_over_T0_at_003=2.42e-06, K4_ratio=30.1,
                            K5_return_over_turn_at_0015=4.18e-06, K5_gain=29.6)
    log(f"E1 of record: {json.dumps(out['K4'])} {json.dumps(out['K5'])}")
    return out


def e1_diag(delta, log, length=10.0, share=0.01):
    """Prints beside the failed control (outside the plan): the E1 of --k on the J/K seed, rerun with counts of the
    bad events forward and back, the energies at the turn, and where the largest return error sits."""
    hb, N = 8.0, 33
    F = E.Field(N, hb, delta=delta, L1=L1)
    model = Q.Model(N, hb, delta=delta, L1=L1)
    m0, _ = SD.pair_state(F.x, delta, "J", "K", D0, RS, 0.0)
    out = dict(delta=delta)
    g, _ = RD.gaps_of(m0)
    out["seed_least_gap_all_nodes"] = float(g.min())
    out["seed_least_gap_interior"] = float(g[F.interior].min())
    out["seed_nodes_below_gstar"] = int((g < RD.gstar(delta)).sum())
    for dt in (0.03, 0.015):
        K = E.twist_rate(model, m0) * F.interior[..., None]
        p = np.zeros(F.shape6)
        f = np.zeros(F.shape6)
        T1 = F.momentum(m0, K, p)["T"]
        U0 = F.static(m0, f)["U"]
        om = np.sqrt(share * U0 / T1)
        p *= om
        m = m0.copy()
        rk = E.RK4(F)
        n = int(round(length / dt))
        S, badf, nonfin_f = [], 0, 0
        for s_ in range(n):
            e = rk.step(m, p, dt)
            badf += e["bad"]
            nonfin_f += int(not np.isfinite(e["E"]))
            S.append((s_ * dt, e["E"], e["T"], e["U"]))
        e = F.rhs(m, p, rk.r, rk.f)
        S.append((n * dt, e["E"], e["T"], e["U"]))
        S = np.array(S)
        p *= -1.0
        badb, nonfin_b = 0, 0
        for s_ in range(n):
            e = rk.step(m, p, dt)
            badb += e["bad"]
            nonfin_b += int(not np.isfinite(e["E"]))
        err = np.abs(m - m0).max(-1)
        k = np.unravel_index(int(np.argmax(err)), err.shape)
        X, Y, Z = (F.x[k[0]], F.x[k[1]], F.x[k[2]])
        T0, U0s = float(S[0, 2]), float(S[0, 3])
        r = dict(step=dt, bad_forward=badf, bad_back=badb, nonfinite_forward=nonfin_f, nonfinite_back=nonfin_b,
                 T0=T0, U0=U0s, T0_over_U0=T0 / U0s, U_at_turn=float(S[-1, 3]), T_at_turn=float(S[-1, 2]),
                 fall_of_U=U0s - float(S[-1, 3]), rise_of_T=float(S[-1, 2]) - T0, largest_T=float(S[:, 2].max()),
                 drift=float(np.abs(S[:, 1] - S[0, 1]).max()),
                 largest_return_error=float(err.max()), at=[float(X), float(Y), float(Z)],
                 distance_to_A_axis=float(np.hypot(Y, Z - D0)), distance_to_B_axis=float(np.hypot(X, Z + D0)),
                 distance_to_held_shell=float(min(hb - abs(X), hb - abs(Y), hb - abs(Z))), least_gap_of_seed_there=float(g[k]))
        out[str(dt)] = r
        log(f"diag delta {delta} step {dt}: {json.dumps(r)}")
    return out


def vacuum_v1(delta, out_dir, log, length=24.0, dt=0.01, amp=1e-5, seed=4721):
    from scipy.spatial.transform import Rotation

    N, hb = 33, 8.0
    F = E.Field(N, hb, delta=delta, L1=L1)
    h = F.h
    Rm = Rotation.from_rotvec(WV.ROTVEC).as_matrix()
    M0 = Rm @ np.diag([1.0, delta, 0.0]) @ Rm.T
    m0 = np.ascontiguousarray(np.broadcast_to(Q.to6(M0), (N, N, N, 6)))
    rng = np.random.default_rng(seed)
    noise = np.stack([E.smooth_noise(rng, (N, N, N), WV.SIGMA / h, F.interior) for _ in range(6)], -1)
    m = m0 + amp * noise
    p = np.zeros(F.shape6)
    rk = E.RK4(F)
    n = int(round(length / dt))
    S = WV.sine_table(N)
    series = np.zeros((n + 1, len(WV.MODES), 6))
    en = []
    bad = 0
    for j in range(n):
        series[j] = WV.mode_projections(S, m - m0)
        e = rk.step(m, p, dt)
        bad += e["bad"]
        if j % 20 == 0:
            en.append((j * dt, e["E"], e["T"], e["U"]))
    series[n] = WV.mode_projections(S, m - m0)
    Hs, lam, vec = E.vacuum_hessian(M0, delta)
    masses = V * lam / (2 * L1)
    x = series @ (np.diag(E.METRIC) @ vec)
    rows, worst = [], np.zeros(6)
    for mi, mode in enumerate(WV.MODES):
        k2 = float((4 / h ** 2) * sum(np.sin(q * np.pi / (2 * (N - 1))) ** 2 for q in mode))
        rec = dict(mode=list(mode), khat2=k2, w2=[], expected=[], rel=[])
        for l in range(6):
            tau = max(1, int(round((0.01 if l == 5 else 0.2) / dt)))
            y = x[:, mi, l]
            c = float((y[tau:-tau] * (y[2 * tau:] + y[:-2 * tau])).sum() / (y[tau:-tau] ** 2).sum())
            w = np.arccos(np.clip(c / 2, -1, 1)) / (tau * dt)
            ex = k2 + masses[l]
            rec["w2"].append(float(w * w))
            rec["expected"].append(float(ex))
            rec["rel"].append(float(abs(w * w - ex) / ex))
            worst[l] = max(worst[l], rec["rel"][-1])
        rows.append(rec)
    E_ = np.array(en)
    out = dict(delta=delta, masses=masses.tolist(), worst_rel_per_direction=worst.tolist(), worst_rel=float(worst.max()),
               passed=bool(worst.max() <= 0.01), not_positive=bad, drift_over_E0_change=float(np.abs(E_[:, 1] - E_[0, 1]).max()),
               read_masses=[float(np.median([r["w2"][l] - r["khat2"] for r in rows])) for l in range(6)], modes=rows,
               spec=dict(N=N, half_box=hb, step=dt, length=length, amplitude=amp, seed=seed))
    log(f"V delta {delta}: worst {out['worst_rel']:.4e} per direction {np.round(worst, 5).tolist()} masses {np.round(masses, 4).tolist()} passed {out['passed']}")
    return out


# ----------------------------------------------------------------------------- rows R

def u_slab(F, m6, slab=6.0):
    u = np.zeros(m6.shape[:3])
    udens(m6, F.wts, F.h, F.L1, F.kappa, F.v, F.ck[0], F.ck[1], F.ck[2], Q.IDX, u)
    sel = np.abs(F.x) <= slab + 1e-9
    return float(u[sel].sum() * F.h ** 3), float(u.sum() * F.h ** 3)


def core_radius(m6, x, delta, plane_x=0.0):
    """r_c: the radius at which the azimuthal mean of the least gap, in the plane x = plane_x about the axis, reaches g*."""
    gs = RD.gstar(delta)
    rs = np.arange(0.0, 6.0 + 1e-9, 0.02)
    ph = 2 * np.pi * np.arange(72) / 72
    means = []
    for r in rs:
        P = np.stack([np.full(72, plane_x), r * np.cos(ph), r * np.sin(ph)], -1)
        v = RD.interp(m6, x, P)
        g, _ = RD.gaps_of(v)
        means.append(float(g.mean()))
    means = np.array(means)
    k = np.argmax(means >= gs)
    if means[k] < gs:
        return None, means.tolist()
    if k == 0:
        return 0.0, means.tolist()
    r = rs[k - 1] + (gs - means[k - 1]) / (means[k] - means[k - 1]) * (rs[k] - rs[k - 1])
    return float(r), means.tolist()


def calib_word(m6, x, delta, cls, h):
    """INTACT, SPLIT or no label (E.9) on the slab |x| <= 6 of a line along x, with the (f) classes and print (j)."""
    sn = RD.Snap(x, 0.0, 1e9, delta, m6=m6)
    sl = np.abs(x) <= 6.0 + 1e-9
    core = sn.core.copy()
    core[~sl] = False
    import scipy.ndimage as ndi
    lab, ncomp = ndi.label(core, structure=RD.TR.STRUCT26)
    # tracks and clusters in every grid plane of the slab
    planes = [float(c) for c in x[sl]]
    per_plane = []
    for c in planes:
        u, v, G = sn.plane(0, c)
        cl = RD.plane_clusters(u, v, G, sn.gc)
        near = [q for q in cl if np.min(np.linalg.norm(q["uv"], axis=1)) <= 1.5]
        within5 = [q for q in cl if np.linalg.norm(q["centroid"]) <= 5.0]
        per_plane.append(dict(c=c, near_track=len(near), within5=len(within5),
                              separation=(float(np.linalg.norm(within5[0]["centroid"] - within5[1]["centroid"])) if len(within5) == 2 else None)))
    track = {c: RD.track_point(*sn.plane(0, c), np.array([0.0, 0.0]), sn.gc) for c in RD.CLASS_PLANES}
    track = {c: (p if p is not None else np.array([0.0, 0.0])) for c, p in track.items()}
    cf = RD.classes_f(sn, "A", track)
    pj = RD.pieces_j(sn, "A", track)
    intact = ncomp == 1 and all(q["near_track"] == 1 for q in per_plane) and all(v["cls"] == cls for v in cf.values())
    split = all(q["within5"] == 2 and q["separation"] is not None and q["separation"] > 2 * h for q in per_plane)
    prods = []
    if split:
        for c in RD.CLASS_PLANES:
            cl = pj[c]["clusters"] if pj[c].get("tracked") else []
            hs = [q["holonomy"] for q in cl]
            if len(hs) != 2 or any(not isinstance(q, dict) for q in hs):
                split = False
                prods.append(None)
                continue
            pc = RD.class_product(hs[0]["element"], hs[1]["element"])
            prods.append(pc)
            split &= pc == cls
    word = "INTACT" if intact else ("SPLIT" if split else None)
    # a print added at the build, not in the plan, entering no word: the class on circles of radius 1 to 5 in the plane
    # x = 0 about the axis
    profile = []
    for rr in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0):
        q = sn.hol((0.0, 0.0, 0.0), (1, 0, 0), rr)
        profile.append(dict(radius=rr, cls=q["cls"], raw=q.get("raw_class"), least_gap=q.get("least_gap"), step=q.get("max_step_deg")))
    return dict(circle_profile=profile, word=word, components_in_slab=int(ncomp), planes=per_plane, classes_f=cf, pieces_j=pj, split_products=prods)


def run_R(name, spec, log):
    delta, cls, h, H = spec["delta"], spec["cls"], spec["h"], spec["H"]
    N = int(round(2 * H / h)) + 1
    mod = Q.Model(N, H, delta=delta, L1=L1)
    x = mod.x
    seed = SD.grid_m6(x, lambda X, Y, Z: SD.calib_line_M(X, Y, Z, delta, cls, RS))
    work = ROWS_DIR / name
    work.mkdir(parents=True, exist_ok=True)
    st_f = work / "state.json"
    st = json.loads(st_f.read_text()) if st_f.exists() else dict(iteration=0, resumes=[], nfev=0)
    x0 = seed.reshape(-1).copy()
    if st["iteration"] > 0 and (work / "ckpt.npz").exists():
        x0 = np.load(work / "ckpt.npz", allow_pickle=False)["m6"].reshape(-1)
        st["resumes"].append(st["iteration"])
        log(f"resumes at it {st['iteration']} with a fresh optimizer memory")
    CAP = 10000
    box = dict(it=st["iteration"], nfev=0, cut=None, last=time.time())
    guard = power_guard(log)

    def fun(z):
        p = mod.evaluate(z, 0.0, need_grad=True, need_I=False)
        box["nfev"] += 1
        return p["U"], p["grad"].ravel()

    def save(z):
        np.savez(work / "ckpt.npz", m6=np.asarray(z).reshape(mod.shape6))
        st_f.write_text(json.dumps(dict(st, iteration=box["it"], nfev=st["nfev"] + box["nfev"])))

    def cb(z, *args):
        box["it"] += 1
        it = box["it"]
        if it % 25 == 0:
            if time.time() - box["last"] > 600 or it % 500 == 0:
                save(z)
                box["last"] = time.time()
            if stop_raised():
                save(z)
                box["cut"] = "stop"
                raise StopIteration
            if guard is not None:
                try:
                    if guard.wrap_up():
                        save(z)
                        box["cut"] = "power"
                        raise StopIteration
                except StopIteration:
                    raise
                except Exception:  # noqa: BLE001
                    pass
        if it >= CAP:
            box["x"] = np.asarray(z).copy()
            box["cut"] = "cap"
            raise StopIteration

    left = CAP - box["it"]
    res = minimize(fun, x0, jac=True, method="L-BFGS-B", callback=cb,
                   options=dict(maxiter=max(left, 1), maxfun=20 * CAP, ftol=1e-15, gtol=0.0, maxcor=20))
    if box["cut"] == "power":
        log("power warning: state saved, exit 75")
        sys.exit(75)
    if box["cut"] == "stop":
        write_end(name, dict(row=name, end="CUT", iteration=box["it"], reason="the stop flag of the wall cap"))
        log("CUT at the stop flag")
        return
    xe = box.get("x", res.x) if box["cut"] == "cap" else res.x
    m6 = np.asarray(xe).reshape(mod.shape6)
    p = mod.evaluate(m6, 0.0, need_grad=True, need_I=False)
    gate = float(np.abs(p["grad"]).max() / h ** 3)
    it = box["it"]
    if box["cut"] == "cap" or it >= CAP:
        end = "CAPPED"
    elif gate <= 1e-3:
        end = "CONVERGED"
    else:
        end = "ABNORMAL"
    np.savez(work / "end.npz", m6=m6, x=x)
    F = E.Field(N, H, delta=delta, L1=L1)
    Us, Uall = u_slab(F, m6)
    rc, prof = core_radius(m6, x, delta)
    cw = calib_word(m6, x, delta, cls, h) if end != "ABNORMAL" else None
    d = dict(row=name, spec=spec, N=N, end=end, iteration=it, evaluations=st["nfev"] + box["nfev"], message=str(res.message), gate=gate,
             resumes=st["resumes"], U=p["U"], U_check=Uall, U_slab=Us, tension=Us / 12.0, r_c=rc, gap_profile=prof[::5],
             calibration=cw, end_file=str(work / "end.npz"))
    write_end(name, d)
    log(f"END {end} it {it} gate {gate:.3e} U {p['U']:.8f} tension {Us / 12:.6f} r_c {rc} word {cw['word'] if cw else None}")


# ----------------------------------------------------------------------------- the dynamics rows

class Snapper:
    """Snapshots every 0.25 of the ball (float32), the quarter-times between two steps by the cubic Hermite interpolant."""

    def __init__(self, work, x, H, dt, t_end, crop=True):
        self.work, self.x, self.H, self.dt, self.t_end, self.do_crop = work, x, H, dt, t_end, crop
        self.times = np.arange(0.0, t_end + 1e-9, 0.25)
        self.h = x[1] - x[0]

    def rho(self, t):
        return self.H - 3.0 - t

    def crop(self, t):
        if not self.do_crop:
            return slice(0, len(self.x))
        r = self.rho(t) + 2 * self.h
        sel = np.where(np.abs(self.x) <= r + 1e-9)[0]
        return slice(sel[0], sel[-1] + 1)

    def file(self, k):
        return self.work / f"snap_{k:03d}.npz"

    def save(self, k, t, m6c, sl):
        np.savez(self.file(k), m6=m6c.astype(np.float32), x=self.x[sl], t=t, rho=self.rho(t), h=self.h)


def run_dynamics(name, spec, log):
    """Rows P, P0, M and the crossing rows."""
    kind = spec["kind"]
    delta, h, H, dt, t_end = spec["delta"], spec["h"], spec["H"], spec["dt"], spec["t_end"]
    N = int(round(2 * H / h)) + 1
    work = ROWS_DIR / name
    work.mkdir(parents=True, exist_ok=True)
    F = (FieldP0 if spec.get("p0") else E.Field)(N, H, delta=delta, L1=L1)
    x = F.x
    assert abs(F.h - h) < 1e-12
    ck = work / "ckpt.npz"
    meta_f = work / "meta.json"
    if ck.exists():
        z = np.load(ck, allow_pickle=False)
        m, p, j0 = z["m"].copy(), z["p"].copy(), int(z["j"])
        series = z["series"].tolist()
        meta = json.loads(meta_f.read_text())
        meta.setdefault("resumes", []).append(j0)
        log(f"resumes at step {j0}")
    else:
        m, r0, meta = start_state(name, spec, F, log)
        p = np.zeros(F.shape6)
        F.momentum(m, r0, p)
        j0 = 0
        series = []
        if kind in ("M", "P"):
            np.savez(work / "start.npz", m6=m, p=p, x=x)
        else:
            np.savez(work / "start.npz", m6=m.astype(np.float32), x=x)
        meta_f.write_text(json.dumps(RD.jsonable(meta)))
    rk = E.RK4(F)
    n = int(round(t_end / dt))
    snp = Snapper(work, x, H, dt, t_end, crop=kind != "P")
    full_times = (0.0, 9.0, 19.0) if kind == "X" else ()
    guard = power_guard(log)
    rt, ft = np.zeros(F.shape6), np.zeros(F.shape6)
    bad_total = int(meta.get("bad_total", 0))
    t0 = time.time()

    def snapshot_due(j):
        """Snapshots whose time lies in [t_j, t_{j+1}): (k, s) with s the fraction of the step."""
        out = []
        for k, ts in enumerate(snp.times):
            s = ts / dt - j
            if -1e-9 <= s < 1 - 1e-9:
                out.append((k, max(s, 0.0)))
        return out

    def save_ckpt(j):
        meta["bad_total"] = bad_total
        meta_f.write_text(json.dumps(RD.jsonable(meta)))
        np.savez(work / "ckpt_tmp.npz", m=m, p=p, j=j, series=np.array(series))
        (work / "ckpt_tmp.npz").replace(ck)

    end_word = None
    j = j0
    while j < n:
        due = snapshot_due(j)
        mid = [(k, s) for k, s in due if s > 1e-9]
        for k, s in due:
            if s <= 1e-9 and not snp.file(k).exists():
                sl = snp.crop(snp.times[k])
                snp.save(k, snp.times[k], m[sl, sl, sl], sl)
        if any(abs(snp.times[k] - ft) < 1e-9 for k, s in due if s <= 1e-9 for ft in full_times):
            tt = j * dt
            np.savez(work / f"full_t{int(round(tt)):02d}.npz", m6=m.astype(np.float32), x=x, t=tt)
        if mid:
            F.rhs(m, p, rt, ft)
            sl = snp.crop(snp.times[mid[0][0]])
            m_a, r_a = m[sl, sl, sl].copy(), rt[sl, sl, sl].copy()
        e = rk.step(m, p, dt)
        bad_total += e["bad"]
        series.append((j * dt, e["E"], e["T"], e["U"], e["bad"]))
        if mid:
            F.rhs(m, p, rt, ft)
            for k, s in mid:
                if snp.file(k).exists():
                    continue
                m_b, r_b = m[sl, sl, sl], rt[sl, sl, sl]
                h00, h10, h01, h11 = 2 * s ** 3 - 3 * s ** 2 + 1, s ** 3 - 2 * s ** 2 + s, -2 * s ** 3 + 3 * s ** 2, s ** 3 - s ** 2
                mi = h00 * m_a + h10 * dt * r_a + h01 * m_b + h11 * dt * r_b
                snp.save(k, snp.times[k], mi, sl)
        j += 1
        if not np.isfinite(e["E"]) or e["bad"] > 0 or not np.isfinite(m).all():
            end_word = "NON-FINITE"
            log(f"NON-FINITE at step {j}: E {e['E']} bad {e['bad']}")
            break
        if j % FLAG_EVERY == 0 and stop_raised():
            save_ckpt(j)
            end_word = "CUT"
            log(f"CUT at the stop flag, step {j}")
            break
        if j % CKPT_EVERY == 0 and j < n:
            save_ckpt(j)
            (work / "progress.json").write_text(json.dumps(dict(row=name, step=j, of=n, E=e["E"], T=e["T"], U=e["U"],
                                                                 minutes=(time.time() - t0) / 60)) + "\n")
            if guard is not None:
                try:
                    if guard.wrap_up():
                        log(f"power warning: checkpoint at step {j}, exit 75")
                        sys.exit(75)
                except SystemExit:
                    raise
                except Exception:  # noqa: BLE001
                    pass
    if end_word is None:
        e = F.rhs(m, p, rk.r, rk.f)
        series.append((n * dt, e["E"], e["T"], e["U"], e["bad"]))
        k = len(snp.times) - 1
        if not snp.file(k).exists():
            sl = snp.crop(snp.times[k])
            snp.save(k, snp.times[k], m[sl, sl, sl], sl)
        for ft in full_times:
            if abs(ft - t_end) < 1e-9:
                np.savez(work / f"full_t{int(round(ft)):02d}.npz", m6=m.astype(np.float32), x=x, t=ft)
    S = np.array(series)
    T0, U0 = float(S[0, 2]), float(S[0, 3])
    drift = float(np.abs(S[:, 1] - S[0, 1]).max())
    if end_word is None:
        bound = 5e-3 * T0 if spec.get("u", 1.0) > 0 or kind == "P" else 1e-4 * U0
        end_word = "COMPLETE" if drift <= bound else "DRIFT"
        meta["drift_bound"] = bound
    np.savez(work / "end_state.npz", m6=m, p=p, x=x)
    d = dict(row=name, spec=spec, N=N, end=end_word, steps_done=len(series), steps=n, T0=T0, U0=U0, E0=float(S[0, 1]), drift=drift,
             drift_over_T0=drift / T0 if T0 > 0 else None, drift_over_U0=drift / U0, not_positive=bad_total,
             energy=dict(t=S[::5, 0].tolist(), E=S[::5, 1].tolist(), T=S[::5, 2].tolist(), U=S[::5, 3].tolist()), meta=meta)
    np.save(work / "energy_series.npy", S)
    write_end(name, d)
    log(f"END {end_word} drift {drift:.3e} T0 {T0:.4e} U0 {U0:.4e} bad {bad_total}")


def start_state(name, spec, F, log):
    kind = spec["kind"]
    x = F.x
    delta = spec["delta"]
    if kind == "X":
        m, r = SD.pair_state(x, delta, spec["ca"], spec["cb"], D0, RS, spec["u"])
        return m, r, dict(seed="pair", d0=D0, rs=RS)
    if kind == "M":
        A_on = spec["cls"] == "J"
        m, r = SD.pair_state(x, delta, "J", "K", D0, RS, spec["u"], A_on=A_on, B_on=not A_on)
        return m, r, dict(seed="pair, one line", line="A" if A_on else "B", d0=D0, rs=RS)
    if kind == "P":
        src = f"R-K{dd(delta)}-{hh(spec['h'])}"
        e = read_end(src)
        if e is None or e.get("calibration") is None or e["calibration"]["word"] != "INTACT":
            raise RuntimeError(f"not run: the line of {src} did not read INTACT")
        z = np.load(ROWS_DIR / src / "end.npz", allow_pickle=False)
        mR = np.asarray(z["m6"], float)
        assert np.allclose(z["x"], x)
        m, r = pulse_state(mR, x, F)
        return m, r, dict(seed="pulse on the end of " + src, pulse="exp(-(x + 4)^2 / 4.5)")
    raise ValueError(kind)


def pulse_state(mR, x, F):
    """M = M_s(y - f(x), z), dM/dt = f'(x) d_y M_s(y - f(x), z), M_s the slice x = 0 of the end of R; the
    displacement and the rate times the taper of E.5 (held shell)."""
    N = len(x)
    h = x[1] - x[0]
    i0 = N // 2
    S = mR[i0]
    tp = SD.taper(x, x[-1])
    m = mR.copy()
    r = np.zeros_like(mR)
    jj, kk = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    eps = 1e-3
    for i, xi in enumerate(x):
        f = float(RD.pulse_f(xi))
        fp = float(-2 * (xi + 4.0) / 4.5 * RD.pulse_f(xi))
        if abs(f) < 1e-14 and abs(fp) < 1e-14:
            continue
        sh = np.zeros_like(S)
        dy = np.zeros_like(S)
        for c in range(6):
            sh[..., c] = map_coordinates(S[..., c], [jj - f / h, kk], order=3, mode="nearest")
            dy[..., c] = (map_coordinates(S[..., c], [jj - f / h + eps, kk], order=3, mode="nearest")
                          - map_coordinates(S[..., c], [jj - f / h - eps, kk], order=3, mode="nearest")) / (2 * eps * h)
        m[i] = mR[i] + tp[i][..., None] * (sh - S)
        r[i] = tp[i][..., None] * fp * dy
    return m, r


def tube_energy(F, m, p, spec, work):
    """The energy outside a tube of radius 3 about the line's axis, at the start and at the end (row M)."""
    x = F.x
    z = np.load(work / "start.npz", allow_pickle=False)
    m_start = np.asarray(z["m6"], float)
    A = spec["cls"] == "J"
    out = {}
    for tag, mm, pp in (("start", m_start, None), ("end", m, p)):
        e = energy_density(F, mm, pp)
        sn = RD.Snap(x, 0.0, 1e9, F.delta, m6=mm)
        line = "A" if A else "B"
        prev = {c: np.array([0.0, D0 if A else -D0]) for c in RD.TRACK_PLANES}
        if tag == "end":
            prev = {c: np.array([0.0, D0 - spec["u"] * spec["t_end"] if A else -D0 + spec["u"] * spec["t_end"]]) for c in RD.TRACK_PLANES}
        tr = RD.track_line(sn, line, prev, planes=(0.0, 1.0, -1.0, 2.0, -2.0))
        pts = [q for q in tr.values() if q is not None]
        ax = np.mean(pts, axis=0) if pts else prev[0.0]
        X, Y, Zg = np.meshgrid(x, x, x, indexing="ij")
        dist = np.sqrt((Y - ax[0]) ** 2 + (Zg - ax[1]) ** 2) if A else np.sqrt((X - ax[0]) ** 2 + (Zg - ax[1]) ** 2)
        out[tag] = dict(axis=[float(q) for q in ax], outside=float(e[dist > 3.0].sum()), total=float(e.sum()))
    return out


# ----------------------------------------------------------------------------- the reads of the rows

READS_DIR = WORK / "reads"


def snaps_of(name):
    work = ROWS_DIR / name
    return sorted(work.glob("snap_*.npz"))


def load_snap(f, delta, gc=None):
    z = np.load(f, allow_pickle=False)
    rho = float(z["rho"]) if "rho" in z.files else 1e9
    return RD.Snap(np.asarray(z["x"], float), float(z["t"]), rho, delta, m6=np.asarray(z["m6"], float), gc=gc)


def read_P(name, spec):
    delta = spec["delta"]
    src = f"R-K{dd(delta)}-{hh(spec['h'])}"
    zr = np.load(ROWS_DIR / src / "end.npz", allow_pickle=False)
    base_tr = RD.pulse_tracks([RD.Snap(np.asarray(zr["x"], float), 0.0, 1e9, delta, m6=np.asarray(zr["m6"], float))])
    base = base_tr[0][2]
    files = snaps_of(name)
    snaps = []
    for f in files:
        z = np.load(f, allow_pickle=False)
        snaps.append(RD.Snap(np.asarray(z["x"], float), float(z["t"]), 1e9, delta, m6=np.asarray(z["m6"], float)))
    tr = RD.pulse_tracks(snaps)
    v, vn, ser = RD.pulse_speed(tr, base=base)
    peaks = [dict(t=t, peak=float(np.max(np.abs(ys - base))), at=float(cs[np.argmax(np.abs(ys - base))])) for t, cs, ys, yn in tr]
    return dict(row=name, speed=v, node_two_point=vn, series=ser, peaks=peaks, base_largest=float(np.abs(base).max()),
                displacement=[dict(t=t, x=cs.tolist(), y=(ys - base).tolist()) for t, cs, ys, yn in tr[::4]])


def read_M(name, spec):
    delta, u = spec["delta"], spec["u"]
    line = "A" if spec["cls"] == "J" else "B"
    files = snaps_of(name)
    snaps = [load_snap(f, delta) for f in files]
    ts, zs, zn = RD.moving_heights(snaps, line, D0)
    v = RD.line_speed(ts, zs, u)
    # (f) and (j) at t = 0 and every whole time
    prev = {c: np.array([0.0, D0 if line == "A" else -D0]) for c in RD.TRACK_PLANES}
    prints = []
    last_axis = None
    for sn in snaps:
        tr = RD.track_line(sn, line, prev)
        for c, q in tr.items():
            if q is not None:
                prev[c] = q
        pts = [tr[c] for c in (0.0, 1.0, -1.0, 2.0, -2.0) if tr.get(c) is not None]
        if pts:
            last_axis = np.mean(pts, axis=0)
        if abs(sn.t - round(sn.t)) < 1e-9:
            trk = {c: prev[c] for c in RD.CLASS_PLANES}
            prints.append(dict(t=sn.t, classes_f=RD.classes_f(sn, line, trk), pieces_j=RD.pieces_j(sn, line, trk)))
    F = E.Field(int(round(2 * spec["H"] / spec["h"])) + 1, spec["H"], delta=delta, L1=L1)
    zs0 = np.load(ROWS_DIR / name / "start.npz", allow_pickle=False)
    ze = np.load(ROWS_DIR / name / "end_state.npz", allow_pickle=False)
    tube = {}
    X, Y, Zg = np.meshgrid(F.x, F.x, F.x, indexing="ij")
    for tag, mm, pp, axv in (("start", zs0["m6"], zs0["p"], np.array([0.0, D0 if line == "A" else -D0])), ("end", ze["m6"], ze["p"], last_axis)):
        e = energy_density(F, np.asarray(mm, float), np.asarray(pp, float))
        dist = np.sqrt((Y - axv[0]) ** 2 + (Zg - axv[1]) ** 2) if line == "A" else np.sqrt((X - axv[0]) ** 2 + (Zg - axv[1]) ** 2)
        tube[tag] = dict(axis=[float(q) for q in axv], outside=float(e[dist > 3.0].sum()), total=float(e.sum()))
    end = read_end(name)
    T0 = end["T0"]
    tube["share_end_over_T0"] = tube["end"]["outside"] / T0
    tube["moved_out_over_T0"] = (tube["end"]["outside"] - tube["start"]["outside"]) / T0
    return dict(row=name, line=line, speed=v, error=abs(v - u) / u, met=bool(abs(v - u) / u <= 0.03), heights=dict(t=ts.tolist(), z=zs.tolist()),
                node_heights=zn.tolist(), prints=prints, tube=tube, flag_tube=bool(tube["moved_out_over_T0"] > 0.2))


def read_X(name, spec):
    delta = spec["delta"]
    gs = RD.gstar(delta)
    files = snaps_of(name)
    out = dict(row=name, spec=spec, thresholds={})
    for tag, gc in (("gstar", gs), ("0.7gstar", 0.7 * gs)):
        snaps = (load_snap(f, delta, gc=gc) for f in files)
        rec = RD.read_history(snaps, delta, None, d0=D0, t_end=spec["t_end"])
        times = [r["t"] for r in rec]
        labels = [set(r["labels"]) for r in rec]
        touch = [r["touch"] for r in rec]
        d = [r["d"] for r in rec]
        word = RD.history_word(times, labels, touch, d, spec["t_end"], same_class=spec["ca"] == spec["cb"])
        it = word.get("touch_index")
        if it is None:
            dv = [(i, x) for i, x in enumerate(d) if x is not None]
            iref = min(dv, key=lambda q: q[1])[0] if dv else 0
        else:
            iref = it
        pre0 = dict(A=RD.classes_kept(rec[0]["classes_f"]["A"], spec["ca"]), B=RD.classes_kept(rec[0]["classes_f"]["B"], spec["cb"]))
        preR = dict(A=RD.classes_kept(rec[iref]["classes_f"]["A"], spec["ca"]), B=RD.classes_kept(rec[iref]["classes_f"]["B"], spec["cb"]))
        kept = bool(all(pre0.values()) and all(preR.values()))
        final = word["word"] if kept else None
        why = word["why"] if kept else ("no label: CLASS LOST BEFORE CONTACT" if it is not None else "no label: CLASS LOST BEFORE THE CLOSEST APPROACH")
        leave = None
        if word.get("window_start") is not None:
            for r in rec:
                if r["t"] >= word["window_start"] and set(r["labels"]) & {"BRIDGE, CONTINUED", "RECONNECT, CONTINUED"} and not set(r["labels"]) & {"BRIDGE", "RECONNECT"}:
                    leave = r["t"]
                    break
        th = dict(word_read=word, classes_kept=kept, precondition_t0=pre0, precondition_ref=preR, reference_index=iref, reference_time=times[iref],
                  word=final, why=why, leave_time=leave, classes_f_t0=rec[0]["classes_f"], classes_f_ref=rec[iref]["classes_f"],
                  series=[dict(t=r["t"], rho=r["rho"], d=r["d"], zA=r["zA"], zB=r["zB"], touch=r["touch"], labels=r["labels"]) for r in rec],
                  info=[r["info"] for r in rec], labels_h=[r.get("labels_h") for r in rec])
        if tag == "gstar":
            # print (j) at t = 0, at every whole time up to the reference (every whole time for X0) and at the reference
            pj = []
            fl = list(files)
            for i, r in enumerate(rec):
                whole = abs(r["t"] - round(r["t"])) < 1e-9
                if i == iref or (whole and (spec["u"] == 0.0 or i <= iref)):
                    sn = load_snap(fl[i], delta, gc=gc)
                    trk = r["_tracks_raw"]
                    pj.append(dict(t=r["t"], reference=bool(i == iref),
                                   A=RD.pieces_j(sn, "A", {c: trk["A"].get(c) for c in RD.CLASS_PLANES}),
                                   B=RD.pieces_j(sn, "B", {c: trk["B"].get(c) for c in RD.CLASS_PLANES})))
            th["pieces_j"] = pj
        out["thresholds"][tag] = th
    return out


def read_row(name):
    spec = ROWS[name]
    t0 = time.time()
    if spec["kind"] == "P":
        r = read_P(name, spec)
    elif spec["kind"] == "M":
        r = read_M(name, spec)
    else:
        r = read_X(name, spec)
    r["read_seconds"] = time.time() - t0
    READS_DIR.mkdir(parents=True, exist_ok=True)
    (READS_DIR / f"{name}.json").write_text(json.dumps(RD.jsonable(r)) + "\n")
    return r


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--k", type=float)
    ap.add_argument("--v", type=float)
    ap.add_argument("--row")
    ap.add_argument("--read")
    ap.add_argument("--e1-record", action="store_true", help="the control path of --k on the E1 of record of M5.47 (defect search)")
    ap.add_argument("--e1-diag", type=float, help="the E1 of --k on the J/K seed with the prints of the failed control")
    ap.add_argument("--reread-R", dest="reread_r", help="recompute the calibration reads of a row R from its end field")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--try-tag", default="try1")
    a = ap.parse_args()
    if a.list:
        for k, v in ROWS.items():
            N = int(round(2 * v["H"] / v["h"])) + 1
            steps = int(round(v["t_end"] / v["dt"])) if "dt" in v else 0
            print(k, v, "N", N, "node-steps %.3g" % (N ** 3 * steps))
        return
    cdir = WORK / "controls"
    cdir.mkdir(parents=True, exist_ok=True)
    if a.k is not None:
        log = make_logger(cdir / f"k_{dd(a.k)}_{a.try_tag}.log")
        res = controls_k(a.k, cdir, log)
        (cdir / f"k_{dd(a.k)}_{a.try_tag}.json").write_text(json.dumps(RD.jsonable(res), indent=1) + "\n")
        return
    if a.v is not None:
        log = make_logger(cdir / f"v_{dd(a.v)}_{a.try_tag}.log")
        res = vacuum_v1(a.v, cdir, log)
        (cdir / f"v_{dd(a.v)}_{a.try_tag}.json").write_text(json.dumps(RD.jsonable(res), indent=1) + "\n")
        return
    if a.e1_record:
        log = make_logger(cdir / "k_e1_of_record.log")
        (cdir / "k_e1_of_record.json").write_text(json.dumps(RD.jsonable(e1_of_record(log)), indent=1) + "\n")
        return
    if a.e1_diag is not None:
        log = make_logger(cdir / f"k_diag_{dd(a.e1_diag)}.log")
        (cdir / f"k_diag_{dd(a.e1_diag)}.json").write_text(json.dumps(RD.jsonable(e1_diag(a.e1_diag, log)), indent=1) + "\n")
        return
    if a.reread_r:
        e = read_end(a.reread_r)
        spec = ROWS[a.reread_r]
        z = np.load(ROWS_DIR / a.reread_r / "end.npz", allow_pickle=False)
        e["calibration_first_read"] = dict(word=(e.get("calibration") or {}).get("word"))
        e["calibration"] = calib_word(np.asarray(z["m6"], float), np.asarray(z["x"], float), spec["delta"], spec["cls"], spec["h"])
        e["reread"] = "calibration recomputed after the fix of the nearest-cluster distance of print (j)"
        write_end(a.reread_r, e)
        print(a.reread_r, e["calibration"]["word"], [(q["radius"], q["cls"]) for q in e["calibration"]["circle_profile"]])
        return
    if a.read:
        e = read_end(a.read)
        if e is None or e.get("end") in ("NOT RUN",):
            print("no read: the row has not ended or was not run")
            return
        r = read_row(a.read)
        print("read", a.read, "%.1f s" % r["read_seconds"])
        return
    if a.row:
        name = a.row
        spec = ROWS[name]
        e = read_end(name)
        if e is not None and e.get("end") in ("COMPLETE", "DRIFT", "NON-FINITE", "CONVERGED", "CAPPED", "ABNORMAL", "NOT RUN"):
            print("already ended:", e["end"])
            return
        log = make_logger(ROWS_DIR / name / "log.txt")
        log(f"starts {name} {json.dumps(spec)}")
        try:
            if spec["kind"] == "R":
                run_R(name, spec, log)
            else:
                run_dynamics(name, spec, log)
        except RuntimeError as err:
            if str(err).startswith("not run"):
                write_end(name, dict(row=name, end="NOT RUN", reason=str(err)))
                log(str(err))
                return
            raise
        return
    ap.print_help()


if __name__ == "__main__":
    main()
