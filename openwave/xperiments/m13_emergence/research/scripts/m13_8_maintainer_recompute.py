#!/usr/bin/env python3
"""M13.8 maintainer recompute: the gates of the frozen plan, read from its wording, on the raw records.

Written for the review of the M13.8 results by an AI agent working for the maintainers.
It does not import, call or copy the author's verifier. It reads three JSON records
(first pass, second runs, radial producer record) and prints, for each of the four row
groups, every clause of section 3 of tasks/m13_8_task_details.md with its value, its limit
and whether it holds, then the verdict of section 4.

What is recomputed and what is read:
  * Rows 13 and 14: every radial observable is integrated here from the stored profiles
    (F, F', w0, w0', psi, psi') with two rules (trapezoid in r, Simpson in ln r), and the
    profiles are put into the Euler-Lagrange equations derived here from the plan's action.
    The 3D values and the five probe responses are numbers the records store.
  * Rows 16, 17 and 1: energies, gradients, degrees and matrices are stored state summaries
    (no 3D field is archived); gaps, inertia reductions, quadrupoles, events, windows and
    ledgers are computed here from them and from the snapshot series.

Usage:
  python3 -I m13_8_maintainer_recompute.py --pass1 P1.json --final FIN.json --radial RAD.json
          [--receipt receipt.json] [--json-out out.json] [--selftest]
"""

import argparse
import hashlib
import json
import math
import sys

import numpy as np
from scipy.integrate import simpson, trapezoid, cumulative_trapezoid

F_PI = 92.4
HBARC = 197.3269804
FM = HBARC / F_PI
M_PI = 139.57 / F_PI
M_V = 775.26 / F_PI
K4 = 0.0189270
G_W = 8.68840
ALPHA = 1.0 / 137.035999084
PDG_MU = -1.4599
PDG_R2N = -0.1161
R_B = {1: 0.228, 2: 0.319, 4: 0.400}
L_DYN = {"R1_dyn": 4.8, "R2_dyn": 4.8, "R3_dyn": 6.0}


# ----------------------------------------------------------------------------- radial
def _int(y, r, rule):
    if rule == "trap":
        return float(trapezoid(y, r))
    return float(simpson(y * r, x=np.log(r)))


def radial_obs(prof, g_w=G_W, k4=K4, rule="simp", m_pi=M_PI, m_v=M_V):
    r, F, Fp, w0, w0p, psi, psip = (
        np.asarray(prof[k], float) for k in ("r", "F", "Fp", "w0", "w0p", "psi", "psip")
    )
    s = np.sin(F)
    s2 = s * s
    s2f = np.sin(2 * F)
    c = g_w / (2 * math.pi**2)
    b0 = -(s2 / r**2) * Fp / (2 * math.pi**2)
    o = {}
    o["B"] = 4 * math.pi * _int(r**2 * b0, r, rule)
    w_src = -(4 * g_w / (3 * math.pi)) * psi * Fp * s2
    w_eng = (8 * math.pi / 3) * (psip**2 + (2 / r**2 + m_v**2) * psi**2)
    o["Lam_tor_src"] = _int(w_src, r, rule)
    o["Lam_tor_eng"] = _int(w_eng, r, rule)
    lam_pi_r = (2 / 3) * s2 * (1 + k4 * (Fp**2 + s2 / r**2))
    o["Lam_pi"] = 4 * math.pi * _int(r**2 * lam_pi_r, r, rule)
    o["Lam_tot"] = o["Lam_pi"] + o["Lam_tor_src"]
    if g_w > 0:
        o["tor_src_eng_err"] = abs(o["Lam_tor_src"] - o["Lam_tor_eng"]) / abs(o["Lam_tor_src"])
        # integrating the energy form by parts leaves (8 pi / 3) [psi psi'] at the two ends of the grid
        ends = (8 * math.pi / 3) * (psi[0] * psip[0] - psi[-1] * psip[-1])
        o["tor_src_eng_err_with_ends"] = abs(o["Lam_tor_src"] - o["Lam_tor_eng"] - ends) / abs(
            o["Lam_tor_src"]
        )
        ex = (8 * math.pi / 3) * _int(psi**2, r, rule)
        o["wrong_rad_err"] = abs(_int(r**2 * (w_eng - w_src), r, rule) - ex) / abs(ex)
    rho1 = (lam_pi_r + w_src / (4 * math.pi * r**2)) / o["Lam_tot"]
    rho1_tr = lam_pi_r / o["Lam_pi"]
    rho_p, rho_n = 0.5 * (b0 + rho1), 0.5 * (b0 - rho1)
    o["Q_p"] = 4 * math.pi * _int(r**2 * rho_p, r, rule)
    o["Q_n"] = 4 * math.pi * _int(r**2 * rho_n, r, rule)
    r2_0 = 4 * math.pi * _int(r**4 * b0, r, rule)
    r2_1 = 4 * math.pi * _int(r**4 * rho1, r, rule)
    r2_1t = 4 * math.pi * _int(r**4 * rho1_tr, r, rule)
    o["r2_I0"], o["r2_I1_fm2"] = r2_0, r2_1 * FM**2
    o["r_p_fm"] = math.sqrt(0.5 * (r2_0 + r2_1)) * FM
    o["r2_n_fm2"] = 0.5 * (r2_0 - r2_1) * FM**2
    o["r2_n_trunc_fm2"] = 0.5 * (r2_0 - r2_1t) * FM**2
    # neutron core and shell: first sign change of rho_n, located by linear interpolation
    sg = np.where((rho_n[:-1] > 0) & (rho_n[1:] <= 0))[0]
    if len(sg):
        k = int(sg[0])
        rf = r[k] + (r[k + 1] - r[k]) * rho_n[k] / (rho_n[k] - rho_n[k + 1])
        qenc_n = 4 * math.pi * cumulative_trapezoid(r**2 * rho_n, r, initial=0.0)
        qc = float(np.interp(rf, r, qenc_n))
        o["r_flip_fm"], o["Q_core"], o["Q_shell"] = rf * FM, qc, float(qenc_n[-1]) - qc
        o["n_sign_changes"] = int(np.sum(np.sign(rho_n[:-1]) != np.sign(rho_n[1:])))

    def coul(rho):
        q = 4 * math.pi * cumulative_trapezoid(r**2 * rho, r, initial=0.0)
        return 0.5 * ALPHA * (_int(q**2 / r**2, r, "trap") + q[-1] ** 2 / r[-1]) * F_PI

    o["dE_em_MeV"] = coul(rho_p) - coul(rho_n)
    kr = m_pi * r[-1]
    c_tail = F[-1] * r[-1] ** 2 / (1 + kr)
    pre = 8 * math.pi / 9
    g_box = pre * m_pi**2 * _int(r**3 * s, r, rule)
    o["g_A_full"] = g_box + pre * c_tail * (3 + 3 * kr + kr**2)
    mb = r <= 1.80
    o["g_A_ball"] = pre * m_pi**2 * _int(r[mb] ** 3 * s[mb], r[mb], "trap")
    cur = -pre * (
        _int(r**2 * Fp + r * s2f, r, rule)
        + _int(k4 * (2 * s2 * Fp + r * s2f * (Fp**2 + s2 / r**2)), r, rule)
        + _int(c * r * w0p * s2, r, rule)
    )
    bdy = lambda i: r[i] * (r[i] ** 2 + 2 * k4 * s2[i]) * Fp[i]
    o["gA_id_upper"] = abs(g_box - (cur + pre * bdy(-1))) / abs(g_box)
    o["gA_id_both"] = abs(g_box - (cur + pre * (bdy(-1) - bdy(0)))) / abs(g_box)
    lhs = (8 * math.pi / 3) * _int(g_w * r**4 * b0 * w0, r, rule)
    if g_w > 0:
        o["id_801_err"] = abs(
            lhs - (o["Lam_tor_src"] - (16 * math.pi / 3) * _int(r * psi * w0p, r, rule))
        ) / abs(lhs)
    o["Lam_muV_min"] = o["Lam_pi"] + lhs
    msv = r2_0 / (2 * o["Lam_tot"] * o["Lam_muV_min"])
    o["mu_ratio_min"] = (msv + 1) / (msv - 1)
    msc = r2_0 / (2 * o["Lam_tot"] ** 2)
    o["mu_ratio_conv"] = (msc + 1) / (msc - 1)
    o["Delta_N_MeV"] = 1.5 / o["Lam_tot"] * F_PI
    # probe targets (definitions of the probes: Gaussians of the producer; targets integrated here)
    o["t_f1"] = 4 * math.pi * _int(r**2 * rho1, r, rule)
    o["t_core"] = 4 * math.pi * _int(r**2 * rho1 * np.exp(-((r / 0.25) ** 2)), r, rule)
    o["t_shell"] = 4 * math.pi * _int(r**2 * rho1 * np.exp(-(((r - 0.50) / 0.18) ** 2)), r, rule)
    # classical mass from the plan's action (hedgehog), for orientation
    e = (
        r**2 * Fp**2 / 2
        + s2
        + m_pi**2 * r**2 * (1 - np.cos(F))
        + k4 * (Fp**2 * s2 + s2**2 / (2 * r**2))
        - r**2 * w0p**2 / 2
        - m_v**2 * r**2 * w0**2 / 2
        - c * w0 * Fp * s2
    )
    o["E_cl"] = 4 * math.pi * _int(e, r, rule)
    return o


def el_residuals(prof, g_w=G_W, k4=K4, m_pi=M_PI, m_v=M_V):
    """Residuals of the Euler-Lagrange equations of the plan's action on the stored profile.

    F'':  (r^2 + 2 k4 s^2) F'' = -2 r F' - k4 sin2F F'^2 + sin2F (1 + k4 s^2/r^2) + m_pi^2 r^2 sinF + c w0' s^2
    w0 :  (r^2 w0')' = m_V^2 r^2 w0 + c F' s^2          psi: psi'' = (2/r^2 + m_V^2) psi + c F' s^2
    Derivatives of the stored first derivatives are taken by second-order differences in r.
    Each residual is scaled by the largest term of its equation; the interior 2..-3 nodes are read.
    """
    r, F, Fp, w0, w0p, psi, psip = (
        np.asarray(prof[k], float) for k in ("r", "F", "Fp", "w0", "w0p", "psi", "psip")
    )
    s = np.sin(F)
    s2 = s * s
    s2f = np.sin(2 * F)
    c = g_w / (2 * math.pi**2)
    sl = slice(2, -2)
    Fpp = np.gradient(Fp, r, edge_order=2)
    lhs = (r**2 + 2 * k4 * s2) * Fpp
    rhs = (
        -2 * r * Fp
        - k4 * s2f * Fp**2
        + s2f * (1 + k4 * s2 / r**2)
        + m_pi**2 * r**2 * s
        + c * w0p * s2
    )
    out = {"F": float(np.max(np.abs(lhs - rhs)[sl]) / np.max(np.abs(rhs)[sl]))}
    out["Fp_vs_dF"] = float(
        np.max(np.abs(np.gradient(F, r, edge_order=2) - Fp)[sl]) / np.max(np.abs(Fp))
    )
    if g_w > 0:
        l2 = np.gradient(r**2 * w0p, r, edge_order=2)
        r2 = m_v**2 * r**2 * w0 + c * Fp * s2
        out["w0"] = float(np.max(np.abs(l2 - r2)[sl]) / np.max(np.abs(r2)[sl]))
        l3 = np.gradient(psip, r, edge_order=2)
        r3 = (2 / r**2 + m_v**2) * psi + c * Fp * s2
        out["psi"] = float(np.max(np.abs(l3 - r3)[sl]) / np.max(np.abs(r3)[sl]))
    return out


# ----------------------------------------------------------------------------- helpers
class Group:
    def __init__(self, name):
        self.name, self.rows = name, []

    def add(self, kind, clause, value, limit, ok):
        self.rows.append(
            {"kind": kind, "clause": clause, "value": value, "limit": limit, "ok": bool(ok)}
        )

    def verdict(self):
        bad = lambda k: [x for x in self.rows if x["kind"] == k and not x["ok"]]
        if bad("P1"):
            return 1
        if bad("G6"):
            return 2
        return 4 if bad("P4") else 3

    def show(self, only_fail=False):
        for x in self.rows:
            if only_fail and x["ok"]:
                continue
            v = x["value"]
            vs = f"{v:.6g}" if isinstance(v, float) else str(v)
            print(
                f"   {'ok ' if x['ok'] else 'MISS'} [{x['kind']}] {x['clause']}: {vs}  ({x['limit']})"
            )


def finite(x):
    if isinstance(x, (list, tuple)):
        return all(finite(v) for v in x)
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x)


def E_tot(st):
    return st["E2"] + st["E0"] + st["E4"] + st["Ew"]


def quad_body(Q):
    w = np.sort(np.linalg.eigvalsh(np.asarray(Q, float)))
    # the separated eigenvalue: the one farther from the middle one
    if abs(w[2] - w[1]) > abs(w[1] - w[0]):
        body, pair = w[2], (w[0], w[1])
    else:
        body, pair = w[0], (w[1], w[2])
    return float(body), float(abs(pair[0] - pair[1]) / abs(body)), w


def inertia(st):
    L = np.asarray(st["L_pi"], float) + np.asarray(st["L_omega"], float)
    asym = float(np.max(np.abs(L - L.T)) / np.max(np.abs(L)))
    U, C, V = L[:3, :3], L[:3, 3:], L[3:, 3:]
    return L, asym, U, C, V


def b2_reduce(b1, b2):
    """Delta_cl, Delta_rot, Q_d and the locking ratios of one B = 2 state against its B = 1 state."""
    _, a1, U1, _, _ = inertia(b1)
    lam1 = float(np.trace(U1) / 3)
    E1, E2 = E_tot(b1), E_tot(b2)
    EN = E1 + 3 / (8 * lam1)
    _, a2, U, C, V = inertia(b2)
    th = np.sort(np.linalg.eigvalsh(V - C.T @ np.linalg.solve(U, C)))
    th_par, th_perp = float(th[0]), float(0.5 * (th[1] + th[2]))
    body, deg, _ = quad_body(b2["Q_ij_fm2"])
    return {
        "E1": E1,
        "E2": E2,
        "Lam1": lam1,
        "asym1": a1,
        "asym2": a2,
        "theta_par_over_perp": th_par / th_perp,
        "theta_perp": th_perp,
        "theta_perp_spread": float(abs(th[2] - th[1]) / th_perp),
        "Delta_cl": 2 * E1 - E2,
        "Delta_rot": 2 * EN - (E2 + 1 / th_perp),
        "Q_d": -body / 5,
        "q_deg": deg,
    }


def static_checks(g, tag, st, B, with_b=True, btol=None, kind="P1"):
    g.add(
        kind,
        f"{tag} ambiguous degree count",
        st["deg_ambiguous_count"],
        "== 0",
        st["deg_ambiguous_count"] == 0,
    )
    g.add(kind, f"{tag} unit norm", st["unit_norm_err"], "< 1e-10", st["unit_norm_err"] < 1e-10)
    g.add(kind, f"{tag} stationarity", st["grad_norm_rel"], "< 1e-4", st["grad_norm_rel"] < 1e-4)
    if with_b:
        lim = btol if btol is not None else 0.02 * B
        g.add(
            kind,
            f"{tag} |int b - B|",
            abs(st["B_int"] - B),
            f"< {lim}",
            abs(st["B_int"] - B) < lim,
        )


# ----------------------------------------------------------------------------- dynamics
def series_ok(run, T, dt_rec, upto=None):
    """Finite values and uniform cadence; upto = index of the last gated sample (inclusive)."""
    ser = run["series"]
    n = round(T / dt_rec) + 1
    msgs = []
    last = len(ser) - 1 if upto is None else upto
    if upto is None and len(ser) != n:
        msgs.append(f"samples {len(ser)} != {n}")
    for j, smp in enumerate(ser[: last + 1]):
        if not finite(smp.get("t")) or abs(smp["t"] - j * dt_rec) > 1e-9:
            msgs.append(f"time gap at {j}")
            break
        for k, v in smp.items():
            if not finite(v):
                msgs.append(f"non-finite {k} at t={smp['t']}")
                break
    return msgs


def any_nonfinite(run):
    for smp in run["series"]:
        for k, v in smp.items():
            if not finite(v):
                return f"{k} at index {run['series'].index(smp)}"
    for k, v in run.get("step_extrema", {}).items():
        if not finite(v):
            return f"step_extrema.{k}"
    return None


def primary_event(run, B0, row1):
    """First section 2.6 event on a primary arm: (index, class) or (None, None)."""
    ser = run["series"]
    rB = R_B[B0]
    b0 = ser[0]["B"]
    for j, s in enumerate(ser):
        if j == 0:
            continue
        a = (s["deg"] != [B0] * 3 and s["deg_ambiguous_count"] == 0) or abs(
            s["B"] - b0
        ) / b0 >= 0.05
        if row1:
            b = (6.0 - 1e-9 <= s["t"] <= 12.0 + 1e-9) and s["f_core"] < 0.85
        else:
            b = s["f_core"] < 0.85 or not (0.70 * rB <= s["r_rms_Bplus"] <= 1.40 * rB)
        if a:
            return j, "A"
        if b:
            return j, "B"
    return None, None


def window_mean(ser, key, t0, t1):
    v = [s[key] for s in ser if t0 - 1e-9 <= s["t"] <= t1 + 1e-9]
    return float(np.mean(v))


def qd_series(ser):
    return [(s["t"], -quad_body(s["Q_ij_fm2"])[0] / 5) for s in ser]


def primary_integrity(g, tag, run, B0, rung, row1, T, kind="P1", eta0=None):
    nf = any_nonfinite(run)
    g.add(kind, f"{tag} all values finite", "finite" if nf is None else nf, "finite", nf is None)
    if nf is not None:
        return None, None
    ev, cls = primary_event(run, B0, row1)
    ser = run["series"]
    last = len(ser) - 1 if ev is None else ev - 1
    msgs = series_ok(run, T, 0.25)
    g.add(
        kind,
        f"{tag} complete uniform trajectory",
        "ok" if not msgs else msgs[0],
        f"T = {T}, 0.25 cadence",
        not msgs,
    )
    win = ser[: last + 1]
    x = run["step_extrema"]
    if ev is None:
        eta = x["eta_max_step"]
        led = max(
            x["ledger_max_step"],
            max(abs(s["H"] + s["E_abs"] - ser[0]["H"]) / ser[0]["H"] for s in win),
        )
        g.add(kind, f"{tag} per-step max eta", eta, "<= 0.999", eta <= 0.999)
        g.add(kind, f"{tag} ledger drift (stored extremum and series)", led, "< 1e-2", led < 1e-2)
        g.add(
            kind,
            f"{tag} Gauss core / full",
            max(x["gauss_core_max_step"], x["gauss_full_max_step"]),
            "< 0.05",
            max(x["gauss_core_max_step"], x["gauss_full_max_step"]) < 0.05,
        )
        pp = max(x["pre_norm_max_step"], x["pre_tang_max_step"])
        g.add(kind, f"{tag} pre-projection defects (norm, tangency)", pp, "< 1e-5", pp < 1e-5)
    else:
        g.add(
            kind,
            f"{tag} EVENT class {cls} at t = {ser[ev]['t']}: pre-event limits need per-window extrema",
            "event",
            "read by hand",
            False,
        )
    amb = max(s["deg_ambiguous_count"] for s in win)
    g.add(kind, f"{tag} ambiguous degree count", amb, "== 0", amb == 0)
    clr = max(s["x_c_norm"] for s in win) + 2 * R_B[B0]
    g.add(
        kind,
        f"{tag} clearance |x_c| + 2 r_B",
        clr,
        f"< {0.75 * L_DYN[rung] / 2}",
        clr < 0.75 * L_DYN[rung] / 2,
    )
    if eta0 is not None:
        e0 = ser[0]["eta_max_sample"]
        g.add(kind, f"{tag} launch max eta(0)", e0, f"<= {eta0}", e0 <= eta0)
    return ev, cls


def c0_control(run, B0, T):
    """Section 2.6 finite collapse rule: (t_col or None, branch, message)."""
    ser = run["series"]
    rr = R_B[B0]
    for j, s in enumerate(ser):
        vals_ok = all(finite(v) for v in s.values())
        if not vals_ok:
            return None, None, f"non-finite before the event at t={s.get('t')}"
        if abs(s["t"] - j * 0.05) > 1e-9:
            return None, None, f"time gap at {j}"
        if j == 0:
            continue
        br = None
        if s["deg_ambiguous_count"] == 0 and all(d < B0 for d in s["deg"]):
            br = "a (degree drops)"
        elif s["deg"] == [B0] * 3 and s["r_rms_Bplus"] < 0.70 * rr and s["r_rms_E"] < 0.70 * rr:
            br = "b (contraction)"
        elif s["B"] < 0.85 * ser[0]["B"]:
            br = "c (charge loss)"
        if br:
            return s["t"], br, "ok"
    return None, None, "no event"


def c1_control(run):
    ser = run["series"]
    r2 = R_B[2]
    H0 = ser[0]["H"]
    worst = {"ledger": 0.0, "eta_sample": 0.0, "dB": 0.0}
    for j, s in enumerate(ser):
        if not all(finite(v) for v in s.values()):
            return None, f"non-finite at t={s.get('t')}", worst
        if abs(s["t"] - j * 0.05) > 1e-9:
            return None, f"time gap at {j}", worst
        worst["ledger"] = max(worst["ledger"], abs(s["H"] + s["E_abs"] - H0) / H0)
        worst["eta_sample"] = max(worst["eta_sample"], s["eta_max_sample"])
        worst["dB"] = max(worst["dB"], abs(s["B"] - ser[0]["B"]) / ser[0]["B"])
        okk = (
            s["deg"] == [2, 2, 2]
            and s["deg_ambiguous_count"] == 0
            and worst["ledger"] < 0.05
            and worst["eta_sample"] <= 0.999
            and worst["dB"] < 0.05
        )
        if not okk:
            return None, f"a limit of [0, t_con] broken at t={s['t']}", worst
        if j > 0 and s["r_rms_Bplus"] < 0.78 * r2:
            return s["t"], "ok", worst
    return None, "no contraction", worst


# ----------------------------------------------------------------------------- the four groups
def rows13_14(rec, rad=None):
    g = Group("Rows 13 and 14")
    R = rec["rows13_14"]
    A = rec["g6_audit"]["rows13_14"]
    obs = {k: radial_obs(R[k]) for k in ("radial_rmax7", "radial_rmax9")}
    obs_t = {k: radial_obs(R[k], rule="trap") for k in ("radial_rmax7", "radial_rmax9")}
    for k, o in obs.items():
        t = k[-5:]
        for q, v in (
            ("|B - 1|", abs(o["B"] - 1)),
            ("|Q_p - 1|", abs(o["Q_p"] - 1)),
            ("|Q_n|", abs(o["Q_n"])),
        ):
            g.add("P1", f"{t} {q}", v, "< 1e-5", v < 1e-5)
        g.add(
            "P1",
            f"{t} wrong-radius identity",
            o["wrong_rad_err"],
            "< 1e-8",
            o["wrong_rad_err"] < 1e-8,
        )
        g.add("P1", f"{t} entry_801 identity", o["id_801_err"], "< 1e-8", o["id_801_err"] < 1e-8)
        g.add(
            "P1",
            f"{t} PCAC-Noether identity (both boundary terms)",
            o["gA_id_both"],
            "< 1e-6",
            o["gA_id_both"] < 1e-6,
        )
        g.add(
            "NOTE",
            f"{t} PCAC-Noether identity, upper boundary term only",
            o["gA_id_upper"],
            "< 1e-6",
            o["gA_id_upper"] < 1e-6,
        )
        g.add(
            "NOTE",
            f"{t} toroidal source = energy equality as the author codes it (Simpson / trapezoid)",
            f"{o['tor_src_eng_err']:.3e} / {obs_t[k]['tor_src_eng_err']:.3e}",
            "no limit in the gate cell; the verifier pinned before the runs reads 1e-5",
            o["tor_src_eng_err"] < 1e-5,
        )
        g.add(
            "NOTE",
            f"{t} the same equality with the boundary terms at the two ends of the grid",
            o["tor_src_eng_err_with_ends"],
            "< 1e-8 would hold",
            o["tor_src_eng_err_with_ends"] < 1e-8,
        )
    o7, o9 = obs["radial_rmax7"], obs["radial_rmax9"]
    sh = abs(o7["r2_n_fm2"] - o9["r2_n_fm2"])
    g.add("P1", "r_max shift of the neutron radius squared (fm2)", sh, "< 1e-3", sh < 1e-3)
    ef = R["external_field_variations"]
    probes = {
        "f = 1": abs(ef["f1_Q_I1"] - o7["t_f1"]) / abs(o7["t_f1"]),
        "f = r2": abs(ef["fr2_r2_I1_fm2"] - o7["r2_I1_fm2"]) / abs(o7["r2_I1_fm2"]),
        "core (stored error)": ef["core_probe_rel_err"],
        "shell (stored error)": ef["shell_probe_rel_err"],
        "magnetic (stored error)": ef["mag_A3_rel_err"],
    }
    if rad is not None:
        d = rad["diagnostics"]["external_field_variations_detail"]
        probes["core, stored response vs our target"] = abs(
            d["core_probe_num"] - o7["t_core"]
        ) / abs(o7["t_core"])
        probes["shell, stored response vs our target"] = abs(
            d["shell_probe_num"] - o7["t_shell"]
        ) / abs(o7["t_shell"])
        probes["magnetic, stored response vs our Lambda"] = abs(
            d["mag_A3_Lam_muV_num"] - o7["Lam_muV_min"]
        ) / abs(o7["Lam_muV_min"])
    for k, v in probes.items():
        g.add("P1", f"external-field probe {k}", v, "< 1e-6", v < 1e-6)
    # 3D cross-check
    X = R["crosscheck_3d"]
    pairs = (
        ("Lam_tot", "Lam_tot"),
        ("Delta_N_MeV", "Delta_N_MeV"),
        ("r_p_fm", "r_p_fm"),
        ("r2_n_full_fm2", "r2_n_fm2"),
        ("g_A_pcac_ball", "g_A_ball"),
        ("mu_ratio_min", "mu_ratio_min"),
    )
    for k3, kr in pairs:
        e1 = abs(X["R1"][k3] - o9[kr]) / abs(o9[kr])
        e2 = abs(X["R2"][k3] - o9[kr]) / abs(o9[kr])
        ok = e2 < 0.05 and (e2 < e1 or (e1 < 0.01 and e2 < 0.01))
        g.add(
            "P1",
            f"3D vs radial {k3}: R1 {100*e1:.3f} %, R2 {100*e2:.3f} %",
            e2,
            "R2 < 5 %, shrinking or both < 1 %",
            ok,
        )
    # mutations
    om = radial_obs(R["mut_no_omega_profile"], g_w=0.0)
    drop = 1 - om["g_A_full"] / o9["g_A_full"]
    g.add("P1", "mut_no_omega: drop of g_A", drop, ">= 0.15", drop >= 0.15)
    mx = max(
        max(abs(v) for v in R["mut_no_omega_profile"][k]) for k in ("w0", "w0p", "psi", "psip")
    )
    g.add(
        "P1",
        "mut_no_omega: vector fields of the stored profile",
        mx,
        "== 0 (Lambda_tor = 0)",
        mx == 0.0,
    )
    g.add("NOTE", "mut_no_omega: |B - 1| of the mutated profile", abs(om["B"] - 1), "report", True)
    e_min = abs(o9["mu_ratio_min"] - PDG_MU) / abs(PDG_MU)
    e_conv = abs(o9["mu_ratio_conv"] - PDG_MU) / abs(PDG_MU)
    g.add(
        "P1",
        "mut_no_mingauge: error ratio on the moment ratio",
        e_conv / e_min,
        ">= 2.5",
        e_conv / e_min >= 2.5,
    )
    e_f = abs(o9["r2_n_fm2"] - PDG_R2N)
    e_t = abs(o9["r2_n_trunc_fm2"] - PDG_R2N)
    g.add(
        "P1",
        "mut_trunc_rho: error ratio on the neutron radius squared",
        e_t / e_f,
        ">= 1.20",
        e_t / e_f >= 1.20,
    )
    # physical predicates, on both boxes
    for k, o in obs.items():
        t = k[-5:]
        g.add("P4", f"{t} neutron core charge", o["Q_core"], "> 0.05", o["Q_core"] > 0.05)
        g.add("P4", f"{t} neutron shell charge", o["Q_shell"], "< -0.05", o["Q_shell"] < -0.05)
        g.add(
            "P4",
            f"{t} flip radius (fm)",
            o["r_flip_fm"],
            "in (0.20, 1.00)",
            0.20 < o["r_flip_fm"] < 1.00,
        )
        g.add(
            "P4",
            f"{t} neutron radius squared (fm2)",
            o["r2_n_fm2"],
            "< -0.05",
            o["r2_n_fm2"] < -0.05,
        )
        g.add(
            "P4",
            f"{t} proton radius (fm)",
            o["r_p_fm"],
            "in [0.50, 1.00]",
            0.50 <= o["r_p_fm"] <= 1.00,
        )
        g.add("P4", f"{t} E_EM(p) - E_EM(n) (MeV)", o["dE_em_MeV"], "> 0.3", o["dE_em_MeV"] > 0.3)
        g.add(
            "P4",
            f"{t} moment ratio, relative distance from -1.4599",
            abs(o["mu_ratio_min"] - PDG_MU) / abs(PDG_MU),
            "< 0.025",
            abs(o["mu_ratio_min"] - PDG_MU) / abs(PDG_MU) < 0.025,
        )
        g.add("P4", f"{t} g_A", o["g_A_full"], "in [0.75, 1.35]", 0.75 <= o["g_A_full"] <= 1.35)
        g.add(
            "P4",
            f"{t} Delta - N (MeV)",
            o["Delta_N_MeV"],
            "in [250, 450]",
            250 <= o["Delta_N_MeV"] <= 450,
        )
    # G6
    keys = (
        "B",
        "Lam_pi",
        "Lam_tor_src",
        "Lam_tot",
        "r_p_fm",
        "r2_n_fm2",
        "r_flip_fm",
        "Q_core",
        "Q_shell",
        "dE_em_MeV",
        "g_A_full",
        "g_A_ball",
        "mu_ratio_min",
        "mu_ratio_conv",
        "Delta_N_MeV",
        "Lam_muV_min",
        "r2_n_trunc_fm2",
    )
    for k in ("radial_rmax7", "radial_rmax9"):
        oa = radial_obs(A[k])
        worst = max(abs(oa[q] - obs[k][q]) / abs(obs[k][q]) for q in keys)
        g.add(
            "G6",
            f"audit radial {k[-5:]}: worst relative difference over {len(keys)} observables",
            worst,
            "< 1e-4",
            worst < 1e-4,
        )
        dprof = max(
            float(np.max(np.abs(np.asarray(A[k][q]) - np.asarray(R[k][q]))))
            for q in ("F", "w0", "psi")
        )
        g.add(
            "NOTE",
            f"audit radial {k[-5:]}: largest difference of the stored profiles (0 would be one record)",
            dprof,
            "> 0",
            dprof > 0,
        )
        for q, lim, name in (
            ("wrong_rad_err", 1e-8, "wrong-radius"),
            ("id_801_err", 1e-8, "entry_801"),
            ("gA_id_both", 1e-6, "PCAC-Noether"),
        ):
            g.add(
                "G6", f"audit radial {k[-5:]}: {name} identity", oa[q], f"< {lim:g}", oa[q] < lim
            )
    oam = radial_obs(A["mut_no_omega_profile"], g_w=0.0)
    oa9 = radial_obs(A["radial_rmax9"])
    da = 1 - oam["g_A_full"] / oa9["g_A_full"]
    g.add("G6", "audit mut_no_omega: drop of g_A", da, ">= 0.15", da >= 0.15)
    ea = abs(oa9["mu_ratio_conv"] - PDG_MU) / abs(oa9["mu_ratio_min"] - PDG_MU)
    g.add("G6", "audit mut_no_mingauge ratio", ea, ">= 2.5", ea >= 2.5)
    et = abs(oa9["r2_n_trunc_fm2"] - PDG_R2N) / abs(oa9["r2_n_fm2"] - PDG_R2N)
    g.add("G6", "audit mut_trunc_rho ratio", et, ">= 1.20", et >= 1.20)
    Y = A["crosscheck_3d_R1"]
    for k3, kr in pairs:
        if k3 in Y:
            d3 = abs(Y[k3] - X["R1"][k3]) / abs(X["R1"][k3])
            g.add("G6", f"audit 3D R1 {k3} vs primary R1", d3, "< 0.15", d3 < 0.15)
    g.add(
        "G6",
        "equation_to_code_fidelity (a stored flag)",
        rec["g6_audit"]["equation_to_code_fidelity"],
        "== true",
        rec["g6_audit"]["equation_to_code_fidelity"] is True,
    )
    return g, obs, obs_t, om


def row16(rec):
    g = Group("Row 16")
    S = rec["row16"]["static"]
    A = rec["g6_audit"]["row16"]
    red = {}
    for rung in ("R1", "R2", "R3"):
        b1 = S[rung]["B1"]
        static_checks(
            g, f"{rung} B1 (not named in the gate cell)", b1, 1, with_b=False, kind="NOTE"
        )
        for seed in ("B2_seed_torus", "B2_seed_sep11"):
            st = S[rung][seed]
            static_checks(g, f"{rung} {seed}", st, 2, btol=0.04)
            r_ = b2_reduce(b1, st)
            red[(rung, seed)] = r_
            g.add(
                "P1",
                f"{rung} {seed} inertia symmetry",
                max(r_["asym1"], r_["asym2"]),
                "< 1e-8",
                max(r_["asym1"], r_["asym2"]) < 1e-8,
            )
            g.add(
                "P1",
                f"{rung} {seed} transverse degeneracy of Q",
                r_["q_deg"],
                "< 0.02",
                r_["q_deg"] < 0.02,
            )
            g.add(
                "P1",
                f"{rung} {seed} transverse spread of Theta",
                r_["theta_perp_spread"],
                "< 0.02",
                r_["theta_perp_spread"] < 0.02,
            )
            g.add(
                "P4", f"{rung} {seed} degree", str(st["deg"]), "[2, 2, 2]", st["deg"] == [2, 2, 2]
            )
            g.add(
                "P4",
                f"{rung} {seed} axial locking",
                r_["theta_par_over_perp"],
                "< 0.05",
                r_["theta_par_over_perp"] < 0.05,
            )
            g.add(
                "P4",
                f"{rung} {seed} Delta_cl ({r_['Delta_cl']*F_PI:.3f} MeV)",
                r_["Delta_cl"],
                "> 0",
                r_["Delta_cl"] > 0,
            )
            g.add(
                "P4",
                f"{rung} {seed} Delta_rot ({r_['Delta_rot']*F_PI:.3f} MeV)",
                r_["Delta_rot"],
                "> 0",
                r_["Delta_rot"] > 0,
            )
            g.add("P4", f"{rung} {seed} Q_d (fm2)", r_["Q_d"], "> 0", r_["Q_d"] > 0)
        for q in ("Delta_cl", "Delta_rot", "Q_d"):
            a, b = red[(rung, "B2_seed_torus")][q], red[(rung, "B2_seed_sep11")][q]
            g.add(
                "P1",
                f"{rung} seed spread of {q}",
                abs(a - b) / abs(a),
                "< 0.02",
                abs(a - b) / abs(a) < 0.02,
            )
    for q in ("Delta_cl", "Delta_rot", "Q_d"):
        x1, x2, x3 = (red[(r_, "B2_seed_torus")][q] for r_ in ("R1", "R2", "R3"))
        g.add(
            "P1",
            f"grid spread D_h of {q}",
            abs(x1 - x2) / abs(x2),
            "< 0.20",
            abs(x1 - x2) / abs(x2) < 0.20,
        )
        g.add(
            "P1",
            f"box spread D_L of {q}",
            abs(x1 - x3) / abs(x2),
            "< 0.20",
            abs(x1 - x3) / abs(x2) < 0.20,
        )
    sa = S["setA_unbound_ctrl"]
    dsa = 2 * sa["E1"] - sa["E2"]
    g.add(
        "P1",
        f"Set A control Delta_cl (E1 = {sa['E1']:.4g}, E2 = {sa['E2']:.4g})",
        dsa,
        "< 0 on a soliton",
        dsa < 0 and sa["E1"] > 1.0,
    )
    esep = S["R3"]["B2_sep_ref_E"]
    g.add(
        "P4",
        "R3 separated reference energy minus E_2",
        esep - red[("R3", "B2_seed_torus")]["E2"],
        "> 0",
        esep > red[("R3", "B2_seed_torus")]["E2"],
    )
    # dynamics
    D = rec["row16"]["dynamical"]
    ev = {}
    for arm, rungs in (("D2_A0", ("R1_dyn", "R2_dyn")), ("D2_A3", ("R1_dyn", "R2_dyn", "R3_dyn"))):
        for rung in rungs:
            ev[(arm, rung)] = primary_integrity(
                g,
                f"{rung} {arm}",
                D[f"{rung}_{arm}"],
                2,
                rung,
                False,
                12.0,
                eta0=0.25 if arm == "D2_A3" else None,
            )
        st = {ev[(arm, r_)] for r_ in rungs}
        g.add(
            "P1",
            f"{arm}: rungs agree on event status and class",
            str(st),
            "one status",
            len(st) == 1,
        )
    if all(ev[("D2_A3", r_)] == (None, None) for r_ in ("R1_dyn", "R2_dyn", "R3_dyn")):
        rl = {
            r_: window_mean(D[f"{r_}_D2_A3"]["series"], "r_rms_Bplus", 6, 12)
            for r_ in ("R1_dyn", "R2_dyn", "R3_dyn")
        }
        ql = {
            r_: float(
                np.mean(
                    [
                        q
                        for t, q in qd_series(D[f"{r_}_D2_A3"]["series"])
                        if 6 - 1e-9 <= t <= 12 + 1e-9
                    ]
                )
            )
            for r_ in rl
        }
        for a, b in (("R1_dyn", "R2_dyn"), ("R1_dyn", "R3_dyn")):
            g.add(
                "P1",
                f"D2_A3 late radius shift {a} to {b}",
                abs(rl[a] - rl[b]) / rl[a],
                "< 0.05",
                abs(rl[a] - rl[b]) / rl[a] < 0.05,
            )
            g.add(
                "P1",
                f"D2_A3 late Q_d shift {a} to {b}",
                abs(ql[a] - ql[b]) / abs(ql[a]),
                "< 0.10",
                abs(ql[a] - ql[b]) / abs(ql[a]) < 0.10,
            )
    # halving
    h = D["R2_dyn_D2_A3_dt2"]
    s1, s2 = h["series_dt"], h["series_dt2"]
    dr = [max(abs(s["H"] - ser[0]["H"]) / ser[0]["H"] for s in ser) for ser in (s1, s2)]
    lg = math.log2(dr[0] / dr[1]) if dr[1] > 0 else float("inf")
    okh = max(dr) < 1e-4 and (lg >= 1.8 or max(dr) < 1e-7)
    g.add(
        "P1",
        f"halving: ledger drifts {dr[0]:.3e}, {dr[1]:.3e}, log2 ratio {lg:.2f}",
        max(dr),
        "< 1e-4 with log2 >= 1.8, or both < 1e-7",
        okh,
    )
    tt = sorted({round(s["t"], 9) for s in s1} & {round(s["t"], 9) for s in s2})
    m1 = {round(s["t"], 9): s["r_rms_Bplus"] for s in s1}
    m2 = {round(s["t"], 9): s["r_rms_Bplus"] for s in s2}
    rd = max(abs(m1[t] - m2[t]) for t in tt)
    g.add(
        "P1",
        f"halving: matched-time radius difference over {len(tt)} times, last t = {tt[-1]}",
        rd,
        f"< {1e-4*R_B[2]:.3e}",
        rd < 1e-4 * R_B[2],
    )
    g.add(
        "NOTE",
        "halving: cadence of the two series",
        f"{len(s1)} and {len(s2)} samples to t = {s1[-1]['t']}, {s2[-1]['t']}",
        "window [0, 2.0]",
        s1[-1]["t"] >= 2.0 - 1e-9,
    )
    for rung in ("R1_dyn", "R2_dyn"):
        t, br, msg = c0_control(D[f"{rung}_D2_C0"], 2, 6.0)
        g.add(
            "P1",
            f"{rung} D2_C0 collapse: {br}",
            t if t is not None else msg,
            "event before t = 5.0",
            t is not None and t < 5.0,
        )
        t, msg, w = c1_control(D[f"{rung}_D2_C1"])
        g.add(
            "P1",
            f"{rung} D2_C1 contraction (ledger {w['ledger']:.3e}, eta at samples {w['eta_sample']:.3f}, dB {w['dB']:.3e})",
            t if t is not None else msg,
            "t_con < 6.0, limits on [0, t_con]",
            t is not None and t < 6.0,
        )
        pce = D[f"{rung}_D2_C1"].get("pre_con_extrema")
        if pce is not None:
            e = pce.get("eta_max_step", pce) if isinstance(pce, dict) else pce
            g.add(
                "P1",
                f"{rung} D2_C1 stored per-step eta up to t_con",
                e if not isinstance(e, dict) else str(e),
                "<= 0.999",
                isinstance(e, (int, float)) and e <= 0.999,
            )
    for arm in ("D2_A0", "D2_A3"):
        run = D[f"R2_dyn_{arm}"]
        ser = run["series"]
        if ev[(arm, "R2_dyn")][0] is not None:
            g.add("P4", f"R2_dyn {arm} persistence", "event", "no event", False)
            continue
        b0 = ser[0]["B"]
        g.add(
            "P4",
            f"R2_dyn {arm} degree at every sample",
            "ok",
            "[2, 2, 2]",
            all(s["deg"] == [2, 2, 2] for s in ser),
        )
        v = max(abs(s["B"] - b0) / b0 for s in ser)
        g.add("P4", f"R2_dyn {arm} charge drift", v, "< 0.05", v < 0.05)
        v = max(abs(s["B_minus"]) / s["B_plus"] for s in ser)
        g.add("P4", f"R2_dyn {arm} anti-density share", v, "< 0.02", v < 0.02)
        v = ser[-1]["E_abs"] / ser[0]["H"]
        g.add("P4", f"R2_dyn {arm} absorbed share of H(0)", v, "< 0.10", v < 0.10)
        qd = qd_series(ser)
        g.add(
            "P4",
            f"R2_dyn {arm} smallest Q_d(t) (fm2)",
            min(q for _, q in qd),
            "> 0",
            min(q for _, q in qd) > 0,
        )
        ql = float(np.mean([q for t, q in qd if 6 - 1e-9 <= t <= 12 + 1e-9]))
        g.add(
            "P4",
            f"R2_dyn {arm} late mean Q_d against Q_d(0) = {qd[0][1]:.5f}",
            abs(ql - qd[0][1]) / abs(qd[0][1]),
            "< 0.15",
            abs(ql - qd[0][1]) / abs(qd[0][1]) < 0.15,
        )
        rr = [s["r_rms_Bplus"] for s in ser]
        g.add(
            "P4",
            f"R2_dyn {arm} radius band [{min(rr):.4f}, {max(rr):.4f}]",
            max(rr) / R_B[2],
            "in [0.70, 1.40] r_2",
            0.70 * R_B[2] <= min(rr) and max(rr) <= 1.40 * R_B[2],
        )
        rl = window_mean(ser, "r_rms_Bplus", 6, 12)
        g.add(
            "P4",
            f"R2_dyn {arm} late mean radius against r_2",
            abs(rl - R_B[2]) / R_B[2],
            "< 0.10",
            abs(rl - R_B[2]) / R_B[2] < 0.10,
        )
        g.add(
            "P4",
            f"R2_dyn {arm} smallest core fraction",
            min(s["f_core"] for s in ser),
            ">= 0.85",
            min(s["f_core"] for s in ser) >= 0.85,
        )
    # G6
    ra = b2_reduce(A["B1"], A["B2_seed_torus"])
    static_checks(g_ := Group("tmp"), "audit B2", A["B2_seed_torus"], 2, btol=0.04)
    for x in g_.rows:
        g.add("G6", x["clause"], x["value"], x["limit"], x["ok"])
    p1 = red[("R1", "B2_seed_torus")]
    for q in ("Delta_cl", "Delta_rot", "Q_d"):
        d = abs(ra[q] - p1[q]) / abs(p1[q])
        g.add(
            "G6",
            f"audit static {q} = {ra[q]:.6f} against primary R1 {p1[q]:.6f}",
            d,
            "< 0.15, same sign",
            d < 0.15 and ra[q] * p1[q] > 0,
        )
    g.add(
        "G6",
        "audit axial locking",
        ra["theta_par_over_perp"],
        "< 0.05",
        ra["theta_par_over_perp"] < 0.05,
    )
    g.add(
        "G6",
        "audit inertia symmetry and transverse degeneracy",
        max(ra["asym1"], ra["asym2"], ra["q_deg"]),
        "< 1e-8 and < 0.02",
        max(ra["asym1"], ra["asym2"]) < 1e-8 and ra["q_deg"] < 0.02,
    )
    sg = A["setA_unbound_ctrl"]
    dg = 2 * sg["E1"] - sg["E2"]
    g.add(
        "G6",
        f"audit Set A control Delta_cl (E1 = {sg['E1']:.4g}, E2 = {sg['E2']:.4g})",
        dg,
        "< 0 on a soliton, within 15 % of the primary",
        dg < 0 and sg["E1"] > 1.0 and abs(dg - dsa) / abs(dsa) < 0.15,
    )
    eg = primary_integrity(
        g, "audit D2_A3", A["D2_A3"], 2, "R1_dyn", False, 12.0, kind="G6", eta0=0.25
    )
    g.add(
        "G6",
        "audit D2_A3 event status against primary R1_dyn",
        str(eg),
        str(ev[("D2_A3", "R1_dyn")]),
        eg == ev[("D2_A3", "R1_dyn")],
    )
    if eg == (None, None) and ev[("D2_A3", "R1_dyn")] == (None, None):
        pa, aa = D["R1_dyn_D2_A3"]["series"], A["D2_A3"]["series"]
        d = abs(
            window_mean(aa, "r_rms_Bplus", 6, 12) - window_mean(pa, "r_rms_Bplus", 6, 12)
        ) / window_mean(pa, "r_rms_Bplus", 6, 12)
        g.add("G6", "audit D2_A3 late radius against primary R1_dyn", d, "< 0.05", d < 0.05)
        qa = float(np.mean([q for t, q in qd_series(aa) if 6 - 1e-9 <= t <= 12 + 1e-9]))
        qp = float(np.mean([q for t, q in qd_series(pa) if 6 - 1e-9 <= t <= 12 + 1e-9]))
        g.add(
            "G6",
            f"audit D2_A3 late Q_d {qa:.5f} against primary R1_dyn {qp:.5f}",
            abs(qa - qp) / abs(qp),
            "< 0.10",
            abs(qa - qp) / abs(qp) < 0.10,
        )
        g.add(
            "G6",
            "audit D2_A3 degree at every sample",
            "ok",
            "[2, 2, 2]",
            all(s["deg"] == [2, 2, 2] for s in aa),
        )
    t, br, msg = c0_control(A["D2_C0"], 2, 6.0)
    g.add(
        "G6",
        f"audit D2_C0 collapse: {br}",
        t if t is not None else msg,
        "event before t = 5.0",
        t is not None and t < 5.0,
    )
    t, msg, w = c1_control(A["D2_C1"])
    g.add(
        "G6",
        "audit D2_C1 contraction",
        t if t is not None else msg,
        "t_con < 6.0",
        t is not None and t < 6.0,
    )
    g.add(
        "G6",
        "equation_to_code_fidelity (a stored flag)",
        rec["g6_audit"]["equation_to_code_fidelity"],
        "== true",
        rec["g6_audit"]["equation_to_code_fidelity"] is True,
    )
    return g, red, ra


def row17(rec):
    g = Group("Row 17")
    S = rec["row17"]["static"]
    S16 = rec["row16"]["static"]
    A = rec["g6_audit"]["row17"]
    gaps = {}
    for rung in ("R1", "R2", "R3"):
        E1 = E_tot(S16[rung]["B1"])
        E2 = E_tot(S16[rung]["B2_seed_torus"])
        E = {}
        for B in (3, 4):
            for seed in (f"B{B}", f"B{B}_seed_asym"):
                st = S[rung][seed]
                static_checks(g, f"{rung} {seed}", st, B)
                E[seed] = E_tot(st)
                g.add(
                    "P4", f"{rung} {seed} degree", str(st["deg"]), f"[{B}]*3", st["deg"] == [B] * 3
                )
                w = np.linalg.eigvalsh(np.asarray(st["Q_ij_fm2"], float))
                an = float(np.max(np.abs(w)) / (st["r_rms"] * FM) ** 2)
                g.add("P4", f"{rung} {seed} shape anisotropy", an, "< 0.05", an < 0.05)
        for sfx in ("", "_seed_asym"):
            d3 = E2 + E1 - E["B3" + sfx]
            d4 = min(2 * E2, E["B3" + sfx] + E1) - E["B4" + sfx]
            gaps[(rung, sfx)] = (d3, d4, E1, E2, E["B3" + sfx], E["B4" + sfx])
            g.add("P4", f"{rung}{sfx} Delta_3 ({d3*F_PI:.3f} MeV)", d3, "> 0", d3 > 0)
            g.add("P4", f"{rung}{sfx} Delta_4 ({d4*F_PI:.3f} MeV)", d4, "> 0", d4 > 0)
            mono = E["B4" + sfx] / 4 < E["B3" + sfx] / 3 < E2 / 2 < E1
            g.add(
                "P4",
                f"{rung}{sfx} E4/4 < E3/3 < E2/2 < E1",
                f"{E['B4'+sfx]/4:.6f} {E['B3'+sfx]/3:.6f} {E2/2:.6f} {E1:.6f}",
                "monotonic",
                mono,
            )
        for i, q in enumerate(("Delta_3", "Delta_4")):
            a, b = gaps[(rung, "")][i], gaps[(rung, "_seed_asym")][i]
            g.add(
                "P1",
                f"{rung} seed spread of {q}",
                abs(a - b) / abs(a),
                "< 0.02",
                abs(a - b) / abs(a) < 0.02,
            )
    for i, q in enumerate(("Delta_3", "Delta_4")):
        x1, x2, x3 = (gaps[(r_, "")][i] for r_ in ("R1", "R2", "R3"))
        g.add(
            "P1",
            f"grid spread D_h of {q}",
            abs(x1 - x2) / abs(x2),
            "< 0.20",
            abs(x1 - x2) / abs(x2) < 0.20,
        )
        g.add(
            "P1",
            f"box spread D_L of {q}",
            abs(x1 - x3) / abs(x2),
            "< 0.20",
            abs(x1 - x3) / abs(x2) < 0.20,
        )
    D = rec["row17"]["dynamical"]
    ev = {
        r_: primary_integrity(g, f"{r_} D4_A3", D[f"{r_}_D4_A3"], 4, r_, False, 8.0, eta0=0.25)
        for r_ in ("R1_dyn", "R2_dyn")
    }
    g.add(
        "P1",
        "D4_A3: rungs agree on event status and class",
        str(set(ev.values())),
        "one status",
        len(set(ev.values())) == 1,
    )
    if all(v == (None, None) for v in ev.values()):
        rl = {r_: window_mean(D[f"{r_}_D4_A3"]["series"], "r_rms_Bplus", 4, 8) for r_ in ev}
        d = abs(rl["R1_dyn"] - rl["R2_dyn"]) / rl["R1_dyn"]
        g.add(
            "P1",
            f"D4_A3 late radius shift R1_dyn {rl['R1_dyn']:.6f} to R2_dyn {rl['R2_dyn']:.6f}",
            d,
            "< 0.05",
            d < 0.05,
        )
    for rung in ("R1_dyn", "R2_dyn"):
        t, br, msg = c0_control(D[f"{rung}_D4_C0"], 4, 5.0)
        g.add(
            "P1",
            f"{rung} D4_C0 collapse: {br}",
            t if t is not None else msg,
            "event before t = 5.0",
            t is not None and t < 5.0,
        )
    ser = D["R2_dyn_D4_A3"]["series"]
    if ev["R2_dyn"][0] is None:
        b0 = ser[0]["B"]
        g.add(
            "P4",
            "R2_dyn D4_A3 degree at every sample",
            "ok",
            "[4, 4, 4]",
            all(s["deg"] == [4, 4, 4] for s in ser),
        )
        v = max(abs(s["B"] - b0) / b0 for s in ser)
        g.add("P4", "R2_dyn D4_A3 charge drift", v, "< 0.05", v < 0.05)
        v = max(abs(s["B_minus"]) / s["B_plus"] for s in ser)
        g.add("P4", "R2_dyn D4_A3 anti-density share", v, "< 0.02", v < 0.02)
        v = ser[-1]["E_abs"] / ser[0]["H"]
        g.add("P4", "R2_dyn D4_A3 absorbed share of H(0)", v, "< 0.10", v < 0.10)
        rr = [s["r_rms_Bplus"] for s in ser]
        g.add(
            "P4",
            f"R2_dyn D4_A3 radius band [{min(rr):.4f}, {max(rr):.4f}]",
            max(rr) / R_B[4],
            "in [0.70, 1.40] r_4",
            0.70 * R_B[4] <= min(rr) and max(rr) <= 1.40 * R_B[4],
        )
        rl4 = window_mean(ser, "r_rms_Bplus", 4, 8)
        g.add(
            "P4",
            f"R2_dyn D4_A3 late mean radius {rl4:.6f} against r_4",
            abs(rl4 - R_B[4]) / R_B[4],
            "< 0.10",
            abs(rl4 - R_B[4]) / R_B[4] < 0.10,
        )
        g.add(
            "P4",
            "R2_dyn D4_A3 smallest core fraction",
            min(s["f_core"] for s in ser),
            ">= 0.85",
            min(s["f_core"] for s in ser) >= 0.85,
        )
    else:
        g.add("P4", "R2_dyn D4_A3 persistence", "event", "no event", False)
    # G6
    A16 = rec["g6_audit"]["row16"]
    Ea1, Ea2, Ea3, Ea4 = (
        E_tot(A16["B1"]),
        E_tot(A16["B2_seed_torus"]),
        E_tot(A["B3"]),
        E_tot(A["B4"]),
    )
    for B in (3, 4):
        static_checks(g_ := Group("tmp"), f"audit B{B}", A[f"B{B}"], B)
        for x in g_.rows:
            g.add("G6", x["clause"], x["value"], x["limit"], x["ok"])
    ga3, ga4 = Ea2 + Ea1 - Ea3, min(2 * Ea2, Ea3 + Ea1) - Ea4
    for q, a, p in (("Delta_3", ga3, gaps[("R1", "")][0]), ("Delta_4", ga4, gaps[("R1", "")][1])):
        g.add(
            "G6",
            f"audit {q} = {a:.6f} ({a*F_PI:.3f} MeV) against primary R1 {p:.6f}",
            abs(a - p) / abs(p),
            "< 0.15, same sign",
            abs(a - p) / abs(p) < 0.15 and a * p > 0,
        )
    g.add(
        "G6",
        "audit E4/4 < E3/3 < E2/2 < E1",
        f"{Ea4/4:.6f} {Ea3/3:.6f} {Ea2/2:.6f} {Ea1:.6f}",
        "monotonic",
        Ea4 / 4 < Ea3 / 3 < Ea2 / 2 < Ea1,
    )
    eg = primary_integrity(
        g, "audit D4_A3", A["D4_A3"], 4, "R1_dyn", False, 8.0, kind="G6", eta0=0.25
    )
    g.add(
        "G6",
        "audit D4_A3 event status against primary R1_dyn",
        str(eg),
        str(ev["R1_dyn"]),
        eg == ev["R1_dyn"],
    )
    if eg == (None, None) and ev["R1_dyn"] == (None, None):
        pa, aa = D["R1_dyn_D4_A3"]["series"], A["D4_A3"]["series"]
        ra_, rp_ = window_mean(aa, "r_rms_Bplus", 4, 8), window_mean(pa, "r_rms_Bplus", 4, 8)
        g.add(
            "G6",
            f"audit D4_A3 late radius {ra_:.8f} against primary R1_dyn {rp_:.8f}",
            abs(ra_ - rp_) / rp_,
            "< 0.05",
            abs(ra_ - rp_) / rp_ < 0.05,
        )
        g.add(
            "G6",
            "audit D4_A3 degree at every sample",
            "ok",
            "[4, 4, 4]",
            all(s["deg"] == [4, 4, 4] for s in aa),
        )
    t, br, msg = c0_control(A["D4_C0"], 4, 5.0)
    g.add(
        "G6",
        f"audit D4_C0 collapse: {br}",
        t if t is not None else msg,
        "event before t = 5.0",
        t is not None and t < 5.0,
    )
    g.add(
        "G6",
        "equation_to_code_fidelity (a stored flag)",
        rec["g6_audit"]["equation_to_code_fidelity"],
        "== true",
        rec["g6_audit"]["equation_to_code_fidelity"] is True,
    )
    return g, gaps, (ga3, ga4)


def row1(rec):
    g = Group("Row 1")
    R = rec["row1"]
    A = rec["g6_audit"]["row1"]
    fd = R["fd_grad_rel_err"]
    g.add("P1", "finite-difference check of the static gradient", fd, "< 1e-8", fd < 1e-8)
    info = {}
    for rung in ("R1", "R2"):
        S = R["static"][rung]
        b1 = S["B1_ref"]
        E1 = E_tot(b1)
        static_checks(g, f"{rung} B1_ref", b1, 1)
        for path in ("split_z", "split_diag"):
            emax = -1e30
            for pt in S[path]:
                tag = f"{rung} {path} d = {pt['d']}"
                im = abs(pt["m_plus"] - pt["m_minus"])
                g.add("P1", f"{tag} half-charge imbalance", im, "<= 0.02", im <= 0.02)
                g.add(
                    "P1",
                    f"{tag} centroid",
                    pt["centroid_err"],
                    "<= 0.03",
                    pt["centroid_err"] <= 0.03,
                )
                g.add(
                    "P1",
                    f"{tag} two-lobe occupancy",
                    pt["lobe_occupancy"],
                    ">= 0.60",
                    pt["lobe_occupancy"] >= 0.60,
                )
                hy = abs(pt["E_fwd"] - pt["E_bwd"]) / E1
                g.add("P1", f"{tag} hysteresis", hy, "<= 0.02", hy <= 0.02)
                br = pt["min_phi0_cut"] <= 0 and pt["cap_status"] == "undefined"
                g.add(
                    "P1",
                    f"{tag} bridge check (cut {pt['min_phi0_cut']:.4f}, cap {pt['cap_status']})",
                    pt["cap_status"],
                    "cut <= 0 and cap undefined",
                    br,
                )
                g.add(
                    "NOTE",
                    f"{tag} degree {pt['deg']}, ambiguous {pt['deg_ambiguous_count']}",
                    str(pt["deg"]),
                    "report",
                    pt["deg"] == [1, 1, 1],
                )
                # the lower of the two branches at each separation, the more cautious reading
                emax = max(emax, min(pt["E_fwd"], pt["E_bwd"]))
            info[(rung, path)] = (emax - E1) / E1
            g.add(
                "P4",
                f"{rung} {path} barrier max(E - E_1)/E_1, lower branch",
                (emax - E1) / E1,
                "> 0.15",
                (emax - E1) / E1 > 0.15,
            )
        sn = S["snapback_d1"]
        Es = E_tot(sn)
        g.add(
            "P1",
            f"{rung} snap-back unit norm and stationarity",
            max(sn["unit_norm_err"], sn["grad_norm_rel"]),
            "< 1e-10 and < 1e-4",
            sn["unit_norm_err"] < 1e-10 and sn["grad_norm_rel"] < 1e-4,
        )
        g.add(
            "P4",
            f"{rung} snap-back degree {sn['deg']}, ambiguous {sn['deg_ambiguous_count']}",
            str(sn["deg"]),
            "[1, 1, 1], 0",
            sn["deg"] == [1, 1, 1] and sn["deg_ambiguous_count"] == 0,
        )
        g.add(
            "P4",
            f"{rung} snap-back energy against E_1",
            abs(Es - E1) / E1,
            "< 0.01",
            abs(Es - E1) / E1 < 0.01,
        )
        g.add(
            "P4",
            f"{rung} snap-back radius against r_1",
            abs(sn["r_rms"] - R_B[1]) / R_B[1],
            "< 0.10",
            abs(sn["r_rms"] - R_B[1]) / R_B[1] < 0.10,
        )
        c = S["B2_split_ctrl"]
        okc = (
            c["cap_status"] == "admissible"
            and c["min_phi0_cut"] > 0.15
            and c["half_deg_L"] == [1, 1, 1]
            and c["half_deg_R"] == [1, 1, 1]
        )
        g.add(
            "P1",
            f"{rung} B2_split_ctrl caps and half degrees (cut {c['min_phi0_cut']:.4f})",
            c["cap_status"],
            "admissible, cut > 0.15, [1,1,1] twice",
            okc,
        )
        v = abs(c["E_sep"] - 2 * E1) / (2 * E1)
        g.add("P1", f"{rung} B2_split_ctrl |E_sep - 2 E_1| / 2 E_1", v, "< 0.08", v < 0.08)
        info[(rung, "E1")] = E1
    D = R["dynamical"]
    ev = {}
    for arm, rungs in (
        ("S1_sub_z", ("R1_dyn", "R2_dyn")),
        ("S1_sub_diag", ("R1_dyn",)),
        ("S1_sup_z", ("R1_dyn", "R2_dyn", "R3_dyn")),
    ):
        for rung in rungs:
            ev[(arm, rung)] = primary_integrity(
                g, f"{rung} {arm}", D[f"{rung}_{arm}"], 1, rung, True, 12.0, eta0=0.45
            )
        st = {ev[(arm, r_)] for r_ in rungs}
        g.add(
            "P1",
            f"{arm}: rungs agree on event status and class",
            str(st),
            "one status",
            len(st) == 1,
        )
    lr = lambda k: window_mean(D[k]["series"], "r_rms_Bplus", 6, 12)
    if ev[("S1_sub_z", "R1_dyn")] == ev[("S1_sub_z", "R2_dyn")] == (None, None):
        d = abs(lr("R1_dyn_S1_sub_z") - lr("R2_dyn_S1_sub_z")) / lr("R1_dyn_S1_sub_z")
        g.add("P1", "S1_sub_z late radius shift R1_dyn to R2_dyn", d, "< 0.05", d < 0.05)
    if all(ev[("S1_sup_z", r_)] == (None, None) for r_ in ("R1_dyn", "R2_dyn", "R3_dyn")):
        d = abs(lr("R1_dyn_S1_sup_z") - lr("R3_dyn_S1_sup_z")) / lr("R1_dyn_S1_sup_z")
        g.add("P1", "S1_sup_z late radius shift R1_dyn to R3_dyn", d, "< 0.05", d < 0.05)
        sh = lambda k: D[k]["series"][-1]["E_abs"] / D[k]["E_kick"]
        d = abs(sh("R1_dyn_S1_sup_z") - sh("R3_dyn_S1_sup_z")) / sh("R1_dyn_S1_sup_z")
        g.add(
            "P1",
            f"S1_sup_z shedding shift R1_dyn {sh('R1_dyn_S1_sup_z'):.4f} to R3_dyn {sh('R3_dyn_S1_sup_z'):.4f}",
            d,
            "< 0.15",
            d < 0.15,
        )
    for rung in ("R1_dyn", "R2_dyn"):
        t, br, msg = c0_control(D[f"{rung}_S1_C0"], 1, 6.0)
        g.add(
            "P1",
            f"{rung} S1_C0 collapse: {br}",
            t if t is not None else msg,
            "event before t = 5.0",
            t is not None and t < 5.0,
        )
    for arm, rungs in (
        ("S1_sub_z", ("R1_dyn", "R2_dyn")),
        ("S1_sub_diag", ("R1_dyn",)),
        ("S1_sup_z", ("R1_dyn", "R2_dyn", "R3_dyn")),
    ):
        for rung in rungs:
            run = D[f"{rung}_{arm}"]
            ser = run["series"]
            tag = f"{rung} {arm}"
            if ev[(arm, rung)][0] is not None or any_nonfinite(run):
                g.add("P4", f"{tag} persistence", "event or non-finite", "no event", False)
                continue
            b0 = ser[0]["B"]
            g.add(
                "P4",
                f"{tag} degree at every sample",
                "ok",
                "[1, 1, 1]",
                all(s["deg"] == [1, 1, 1] for s in ser),
            )
            v = max(abs(s["B"] - b0) / b0 for s in ser)
            g.add("P4", f"{tag} charge drift", v, "< 0.05", v < 0.05)
            v = max(abs(s["B_minus"]) / s["B_plus"] for s in ser)
            g.add("P4", f"{tag} anti-density share", v, "< 0.02", v < 0.02)
            fl = min(s["f_core"] for s in ser if 6 - 1e-9 <= s["t"] <= 12 + 1e-9)
            g.add("P4", f"{tag} late core fraction", fl, ">= 0.85", fl >= 0.85)
            if arm == "S1_sup_z":
                v = ser[-1]["E_abs"] / run["E_kick"]
                g.add("P4", f"{tag} shed share of the kick", v, ">= 0.10", v >= 0.10)
            else:
                v = ser[-1]["E_abs"] / ser[0]["H"]
                g.add("P4", f"{tag} absorbed share of H(0)", v, "< 0.10", v < 0.10)
                rmx = max(s["r_rms_Bplus"] for s in ser)
                g.add(
                    "P4",
                    f"{tag} transient stretch max r / r(0)",
                    rmx / ser[0]["r_rms_Bplus"],
                    "> 1",
                    rmx > ser[0]["r_rms_Bplus"],
                )
                rl = window_mean(ser, "r_rms_Bplus", 6, 12)
                g.add(
                    "P4",
                    f"{tag} late mean radius against r_1",
                    abs(rl - R_B[1]) / R_B[1],
                    "< 0.10",
                    abs(rl - R_B[1]) / R_B[1] < 0.10,
                )
    # G6 (static R1: B1, barrier at d = 1.00 along z, snap-back, B2_split_ctrl; dynamic R1_dyn: S1_sub_z, S1_sup_z, S1_C0)
    Ea = E_tot(A["B1_ref"])
    static_checks(g_ := Group("tmp"), "audit B1_ref", A["B1_ref"], 1)
    for x in g_.rows:
        g.add("G6", x["clause"], x["value"], x["limit"], x["ok"])
    pz = [p for p in R["static"]["R1"]["split_z"] if abs(p["d"] - 1.0) < 1e-9][0]
    E1p = info[("R1", "E1")]
    fa, fp_ = (A["split_z_d1"]["E_fwd"] - Ea) / Ea, (pz["E_fwd"] - E1p) / E1p
    g.add(
        "G6",
        f"audit barrier at d = 1.00: {fa:.5f} against primary R1 {fp_:.5f}",
        abs(fa - fp_) / abs(fp_) if fp_ else float("inf"),
        "< 0.15, same side of 0.15",
        fp_ != 0 and abs(fa - fp_) / abs(fp_) < 0.15 and (fa > 0.15) == (fp_ > 0.15),
    )
    g.add(
        "G6",
        "audit bridge check at d = 1.00",
        A["split_z_d1"]["cap_status"],
        "cut <= 0 and cap undefined, as primary",
        A["split_z_d1"]["min_phi0_cut"] <= 0
        and A["split_z_d1"]["cap_status"] == "undefined"
        and pz["cap_status"] == "undefined",
    )
    sa, sp = A["snapback_d1"], R["static"]["R1"]["snapback_d1"]
    oka = (
        sa["deg"] == [1, 1, 1]
        and abs(E_tot(sa) - Ea) / Ea < 0.01
        and abs(sa["r_rms"] - R_B[1]) / R_B[1] < 0.10
        and sa["grad_norm_rel"] < 1e-4
    )
    okp = sp["deg"] == [1, 1, 1] and abs(E_tot(sp) - E1p) / E1p < 0.01
    g.add(
        "G6",
        f"audit snap-back (degree {sa['deg']}, stationarity {sa['grad_norm_rel']:.3e}) on the side of the primary",
        str(oka),
        f"primary: {okp}",
        oka and oka == okp,
    )
    ca = A["B2_split_ctrl"]
    okc = (
        ca["cap_status"] == "admissible"
        and ca["min_phi0_cut"] > 0.15
        and ca["half_deg_L"] == [1, 1, 1]
        and ca["half_deg_R"] == [1, 1, 1]
        and abs(ca["E_sep"] - 2 * Ea) / (2 * Ea) < 0.08
    )
    g.add(
        "G6",
        f"audit B2_split_ctrl (cut {ca['min_phi0_cut']:.4f}, energy {abs(ca['E_sep'] - 2*Ea)/(2*Ea):.4f})",
        ca["cap_status"],
        "as the primary control",
        okc,
    )
    for arm in ("S1_sub_z", "S1_sup_z"):
        eg = primary_integrity(
            g, f"audit {arm}", A[arm], 1, "R1_dyn", True, 12.0, kind="G6", eta0=0.45
        )
        g.add(
            "G6",
            f"audit {arm} event status against primary R1_dyn",
            str(eg),
            str(ev[(arm, "R1_dyn")]),
            eg == ev[(arm, "R1_dyn")],
        )
        if eg == (None, None) and ev[(arm, "R1_dyn")] == (None, None):
            ra_, rp_ = window_mean(A[arm]["series"], "r_rms_Bplus", 6, 12), lr(f"R1_dyn_{arm}")
            g.add(
                "G6",
                f"audit {arm} late radius against primary R1_dyn",
                abs(ra_ - rp_) / rp_,
                "< 0.05",
                abs(ra_ - rp_) / rp_ < 0.05,
            )
            fl = min(s["f_core"] for s in A[arm]["series"] if 6 - 1e-9 <= s["t"] <= 12 + 1e-9)
            g.add("G6", f"audit {arm} late core fraction", fl, ">= 0.85", fl >= 0.85)
    t, br, msg = c0_control(A["S1_C0"], 1, 6.0)
    g.add(
        "G6",
        f"audit S1_C0 collapse: {br}",
        t if t is not None else msg,
        "event before t = 5.0",
        t is not None and t < 5.0,
    )
    g.add(
        "G6",
        "equation_to_code_fidelity (a stored flag)",
        rec["g6_audit"]["equation_to_code_fidelity"],
        "== true",
        rec["g6_audit"]["equation_to_code_fidelity"] is True,
    )
    return g, info


VERDICT = {
    1: "Priority 1, INCONCLUSIVE - NUMERICS",
    2: "Priority 2, AUDIT CONFLICT - UNRESOLVED",
    3: "Priority 3, PASSES ON P282 BENCHMARK",
    4: "Priority 4, HONEST NEGATIVE / GATE MISS",
}


def selftest():
    """Arms the instrument: quantities that must hold, and mutations that must be seen."""
    r = np.geomspace(1e-3, 7.0, 5000)
    r[0], r[-1] = 1e-3, 7.0
    ok = True
    # 1. both quadratures on a known integral
    for rule in ("trap", "simp"):
        v = _int(np.exp(-r) * r**2, r, rule)
        ex = (2 - math.exp(-7) * (49 + 14 + 2)) - (2 - math.exp(-1e-3) * (1e-6 + 2e-3 + 2))
        ok &= abs(v - ex) / ex < (1e-5 if rule == "trap" else 1e-9)
        print(f"selftest quadrature {rule}: relative error {abs(v-ex)/ex:.2e}")
    # 2. a hedgehog F = 2 atan((a/r)^2) has baryon number 1 up to the cut at r_min and r_max
    F = 2 * np.arctan((0.4 / r) ** 2)
    Fp = np.gradient(F, r, edge_order=2)
    z = np.zeros_like(r)
    o = radial_obs({"r": r, "F": F, "Fp": Fp, "w0": z, "w0p": z, "psi": z, "psip": z}, g_w=0.0)
    print(f"selftest trial hedgehog: B = {o['B']:.8f}")
    ok &= abs(o["B"] - 1) < 1e-4
    # 3. an event detector must see events
    base = {
        "t": 0.0,
        "B": 1.0,
        "deg": [1, 1, 1],
        "deg_ambiguous_count": 0,
        "f_core": 0.99,
        "r_rms_Bplus": 0.23,
    }
    ser = [dict(base, t=0.25 * j) for j in range(49)]
    assert primary_event({"series": ser}, 1, True) == (None, None)
    s2 = [dict(x) for x in ser]
    s2[30]["deg"] = [0, 0, 0]
    assert primary_event({"series": s2}, 1, True) == (30, "A")
    s3 = [dict(x) for x in ser]
    s3[10]["f_core"] = 0.5
    assert primary_event({"series": s3}, 1, True) == (
        None,
        None,
    ), "Row 1 core clause is a late-window clause"
    s3[30]["f_core"] = 0.5
    assert primary_event({"series": s3}, 1, True) == (30, "B")
    s4 = [dict(x, r_rms_Bplus=0.319, deg=[2, 2, 2], B=2.0) for x in ser]
    s4[5]["r_rms_Bplus"] = 0.5
    assert primary_event({"series": s4}, 2, False) == (5, "B")
    print("selftest event detector: 5 cases ok")
    # 4. quadrupole reduction on an exact axial tensor
    b, d, _ = quad_body(np.diag([0.1, 0.1, -0.2]))
    ok &= abs(b + 0.2) < 1e-15 and d < 1e-12
    print("selftest:", "PASS" if ok else "FAIL")
    return ok


def main():
    ap = argparse.ArgumentParser()
    for opt in ("--pass1", "--final", "--radial", "--receipt", "--json-out"):
        ap.add_argument(opt)
    ap.add_argument("--selftest", action="store_true", help="arm the instrument, then exit")
    ap.add_argument(
        "--all", action="store_true", help="print every clause, not only the missed ones"
    )
    a = ap.parse_args()
    if a.selftest:
        ok = selftest()
        if not (a.pass1 and a.final):
            sys.exit(0 if ok else 1)
        if not ok:
            sys.exit(1)
    out = {}
    if a.receipt:
        rc = json.load(open(a.receipt))["files"]
        for name, path in (
            ("m13_8_pass1_raw.json", a.pass1),
            ("m13_8_final_raw.json", a.final),
            ("m13_8_p283_radial.json", a.radial),
        ):
            h = hashlib.sha256(open(path, "rb").read()).hexdigest()
            print(f"receipt {name}: {'match' if h == rc[name]['sha256'] else 'MISMATCH'}")
            out.setdefault("receipt", {})[name] = h == rc[name]["sha256"]
    rad = json.load(open(a.radial)) if a.radial else None
    for label, path in (("pass1", a.pass1), ("final", a.final)):
        rec = json.load(open(path))
        print(f"\n================ {label}: {path.split('/')[-1]}")
        res = {}
        g13, obs, obs_t, om = rows13_14(rec, rad)
        g16, red, ra = row16(rec)
        g17, gaps, ga = row17(rec)
        g1, info = row1(rec)
        for g in (g1, g13, g16, g17):
            n = {k: sum(1 for x in g.rows if x["kind"] == k) for k in ("P1", "G6", "P4")}
            f = {
                k: sum(1 for x in g.rows if x["kind"] == k and not x["ok"])
                for k in ("P1", "G6", "P4")
            }
            print(
                f"\n--- {g.name}: {VERDICT[g.verdict()]}   clauses P1 {n['P1']} ({f['P1']} missed), G6 {n['G6']} ({f['G6']}), P4 {n['P4']} ({f['P4']})"
            )
            g.show(only_fail=not a.all)
            res[g.name] = {"priority": g.verdict(), "rows": g.rows}
        res["radial"] = {"simpson": obs, "trapezoid": obs_t, "mut_no_omega": om}
        res["el_residuals"] = {
            k: el_residuals(rec["rows13_14"][k]) for k in ("radial_rmax7", "radial_rmax9")
        }
        res["el_residuals"]["mut_no_omega"] = el_residuals(
            rec["rows13_14"]["mut_no_omega_profile"], g_w=0.0
        )
        res["el_residuals"]["armed_g_w_plus_5pc"] = el_residuals(
            rec["rows13_14"]["radial_rmax7"], g_w=1.05 * G_W
        )
        res["el_residuals"]["armed_k4_plus_5pc"] = el_residuals(
            rec["rows13_14"]["radial_rmax7"], k4=1.05 * K4
        )
        res["el_residuals"]["armed_m_pi_plus_5pc"] = el_residuals(
            rec["rows13_14"]["radial_rmax7"], m_pi=1.05 * M_PI
        )
        res["row16"] = {f"{k[0]} {k[1]}": v for k, v in red.items()}
        res["row16"]["audit"] = ra
        res["row17"] = {f"{k[0]}{k[1]}": v for k, v in gaps.items()}
        res["row17"]["audit"] = ga
        res["row1"] = {f"{k[0]} {k[1]}": v for k, v in info.items()}
        out[label] = res
    if a.json_out:
        with open(a.json_out, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1, default=str)
            fh.write("\n")
        print("\nwrote", a.json_out)


if __name__ == "__main__":
    main()
