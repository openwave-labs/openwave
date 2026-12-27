#!/usr/bin/env python3
"""M13.4.1 maintainer recompute: the gate quantities and the verified share, from the raw records.

Written by an AI agent for the maintainers, from the wording of the task page
(tasks/m13_4_1_task_details.md, sections 3 and 4), not from the author's replay script.
It reads the raw run records of vantasnerdan/emergence (folder results/m13_4_1) as data and
runs none of the author's code.

What it does:
  1. checks the SHA-256 of every file listed in data/m13_4_1_receipt.json;
  2. recomputes from the sampled series the quantities that gates G1, G2, G4, G5 and G6 read
     (charges, ledgers, crossing and unwinding times, refinement differences, the rebound);
  3. recomputes gate G3 (c), the share of positive windowed flux in verified outgoing bins,
     from the stored modal traces, with its own implementation of the page's rules;
  4. compares its values with data/m13_4_1_summary.json;
  5. with --pilot, reads the four records of the first pass the same way.

Not recomputed (taken as stored): the per-step Gauss residual, the projection work, the
per-step windowed flux, the largest high-wavenumber fraction, the least core width (the sampled
widths are read beside it), the outward work on the page's own flux at the last sample (the
rebuild from the sampled shell power agrees with it to 2e-4 of H0), the per-step maxima of the balance on the page's own flux (shell 2
is rebuilt from the sampled shell power, a coarse check), and the projection of the fields onto
the modes. Not read at all, beyond their hash: the pre-execution checks and the audit record.

Usage:
  python3 m13_4_1_maintainer_recompute.py --selftest
  python3 m13_4_1_maintainer_recompute.py --data <results/m13_4_1> \
      --receipt ../data/m13_4_1_receipt.json --summary ../data/m13_4_1_summary.json \
      --out ../data/m13_4_1_maintainer_recompute.json [--pilot]
"""
import argparse
import gzip
import hashlib
import json
import math
import os
import sys

import numpy as np

R1_SHELL, R2_SHELL = 1.50, 1.90  # shell radii, in 1/f_pi
CIGAR_PER_FPI = 4.47237  # the page's conversion: 1/f_pi = 4.47237 cigar units
RUNS = [
    "R1_A_close", "R1_A_far", "R1_C_rebound", "R1_S_single", "R2_A_close", "R2_A_far",
    "R2_C_rebound", "R2_y_A_close", "dt2_A_close", "R3_A_close", "G6_A_close", "G6_C_rebound",
]  # fmt: skip


def read_bytes(path):
    """The uncompressed bytes of a record stored plain or as .gz."""
    if os.path.exists(path):
        return open(path, "rb").read()
    return gzip.open(path + ".gz", "rb").read()


def arr(series, key):
    v = series.get(key)
    return None if v is None else np.array([np.nan if x is None else x for x in v], float)


# ---------------------------------------------------------------------------------------------
# Series-level quantities
# ---------------------------------------------------------------------------------------------
def unwinding_time(t, h1, h0):
    """First sample from which H_chi1/H0 <= 0.25 holds for 11 consecutive samples (page, sec. 3)."""
    ok = h1 / h0 <= 0.25
    for i in range(len(t) - 10):
        if ok[i : i + 11].all():
            return float(t[i])
    return None


def crossing_time(t, d, level=0.70):
    """First inward crossing of the separation, by linear interpolation between samples."""
    for i in range(len(t) - 1):
        if np.isfinite(d[i]) and np.isfinite(d[i + 1]) and d[i] > level >= d[i + 1]:
            return float(t[i] + (d[i] - level) / (d[i] - d[i + 1]) * (t[i + 1] - t[i]))
    return None


def series_quantities(rec):
    s, ex, h0, g = rec["series"], rec["per_step_extrema"], rec["H0"], rec["grid"]
    t = arr(s, "t")
    qd, qf, bu = arr(s, "Q_dP"), arr(s, "Q_FF"), arr(s, "B_U")
    o = {
        "grid": [g["Nr"], g["Nz"], g["Ny"]], "h": g["h_rz_cigar"], "dt": g["dt_solver_fpi"],
        "box": g["R_cigar"], "samples": len(t), "max_dt_rec_dev": float(np.max(np.abs(np.diff(t) - 0.05))),
        "triple_charge_max": float(max(np.max(np.abs(qd - qf)), np.max(np.abs(qd - bu)))),
        "post_gauss_stored": ex["max_post_gauss_resid"], "W_proj_over_H0_stored": ex["W_proj_evol"] / h0,
        "high_k_stored": ex["max_high_k_frac"], "width_min_stored": ex["min_core_rms_width_cigar"],
        "width_min_samples": float(np.nanmin(arr(s, "core_rms_width_cigar"))), "four_h": 4 * g["h_rz_cigar"],
    }  # fmt: skip
    if s.get("H_com") is not None:  # the single translating core
        hc, wc, z = arr(s, "H_com"), arr(s, "W_com"), arr(s, "z_core_1")
        o.update(
            enclosure=float(hc[0] / h0), balance_com=float(np.max(np.abs(hc + wc - hc[0])) / h0),
            balance_com_stored=ex["max_balance_com"], W_com_T=float(wc[-1] / h0),
            retention_err=float(abs(hc[-1] / hc[0] - 1)), track_err=float(np.nanmax(np.abs(z - 0.25 * t))),
            Q_dev=float(np.max(np.abs(qd - 1))),
        )  # fmt: skip
        return o
    h1, h2, w1, w2 = arr(s, "H_chi1"), arr(s, "H_chi2"), arr(s, "W_chi1"), arr(s, "W_chi2")
    z1, z2 = arr(s, "z_core_1"), arr(s, "z_core_2")
    d = np.abs(z2 - z1)
    qm, qo, ql = arr(s, "Q_mid_cum"), arr(s, "Q_outer_cum"), arr(s, "Q_dP_omega_L")
    p2 = arr(s, "P2_out") - arr(s, "P2_in")
    w_band = np.concatenate([[0.0], np.cumsum(0.5 * (p2[1:] + p2[:-1]) * np.diff(t))]) * CIGAR_PER_FPI
    peak = arr(s, "max_e_chi1")
    o.update(
        enclosure=float(h2[0] / h0), seeds=[float(arr(s, "Q_dP_left")[0]), float(arr(s, "Q_dP_right")[0])],
        balance_r1=float(np.max(np.abs(h1 + w1 - h1[0])) / h0), balance_r2=float(np.max(np.abs(h2 + w2 - h2[0])) / h0),
        balance_stored=[ex["max_balance_r1"], ex["max_balance_r2"]],
        balance_band_stored=[ex.get("max_balance_r1_band"), ex.get("max_balance_r2_band")],
        balance_band_r2_rebuilt=float(np.max(np.abs(h2 + w_band - h2[0])) / h0),
        W2_band_rebuilt=float(w_band[-1] / h0),
        W2_band_stored=None if ex.get("W2_band_T") is None else ex["W2_band_T"] / h0,
        H1_T=float(h1[-1] / h0), W2_T=float(w2[-1] / h0), W2_in_T=float(arr(s, "W2_in")[-1] / h0),
        t_ann=unwinding_time(t, h1, h0), d0=float(d[0]), t_070=crossing_time(t, d),
        dQ_mid=float(qm[-1]), dQ_outer=float(qo[-1]),
        half_ball_err=float(abs((ql[0] - ql[-1]) - (qm[-1] + qo[-1]))),
        Q_T=[float(qd[-1]), float(qf[-1]), float(bu[-1])], peak_ratio=float(peak[-1] / peak[0]),
        z0_margin_T=float(arr(s, "min_z0_antipode")[-1]), half_degrees_T=[s["half_deg_L"][-1], s["half_deg_R"][-1]],
    )  # fmt: skip
    if len(t) > 100:
        o.update(H1_t5=float(h1[100] / h0), W2_t5=float(w2[100] / h0), W_proj_t5=float(arr(s, "W_proj_evol_cum")[100] / h0))
    if rec["arm"] == "C_rebound":
        o.update(
            d_min=float(np.nanmin(d)), d_late=float(d[-1]), out_of_core=float((h0 - arr(s, "H_U_cores")[-1]) / h0),
            half_charges_T=[float(arr(s, "Q_dP_left")[-1]), float(arr(s, "Q_dP_right")[-1])],
            Q2_dev=float(np.max(np.abs(qd - 2))),
        )  # fmt: skip
    return o


# ---------------------------------------------------------------------------------------------
# Gate G3 (c): the verified share, from the modal traces
# ---------------------------------------------------------------------------------------------
def hankel_poly(ell, x):
    """S_l(x) with h_l^(1)(x) = (-i)^(l+1) e^{ix} S_l(x) / x, so that d(arg h_l)/dx = 1/|S_l|^2."""
    s = np.zeros_like(x, dtype=complex)
    for m in range(ell + 1):
        c = math.factorial(ell + m) / (math.factorial(m) * math.factorial(ell - m))
        s += c * (1j / (2.0 * x)) ** m
    return s


_X = np.concatenate([np.linspace(1e-9, 60.0, 600001)[:-1], np.linspace(60.0, 1700.0, 820001)])
_K = np.concatenate([np.linspace(1e-6, 40.0, 400001)[:-1], np.linspace(40.0, 880.0, 420001)])
_THETA, _PHI = {}, {}


def phase_advance(ell, k):
    """Phi_l(k): the phase of the outgoing wave at r2 minus its phase at r1."""
    if ell not in _THETA:
        f = 1.0 / np.abs(hankel_poly(ell, _X)) ** 2
        _THETA[ell] = np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(_X))])
    return np.interp(k * R2_SHELL, _X, _THETA[ell]) - np.interp(k * R1_SHELL, _X, _THETA[ell])


def k_effective(ell, dphi):
    if ell not in _PHI:
        _PHI[ell] = phase_advance(ell, _K)
        assert np.all(np.diff(_PHI[ell]) > 0)
    return np.interp(dphi, _PHI[ell], _K)


def verified_share(kk, tol=0.15, use_lag=True, use_dispersion=True):
    n, dt = kk["N_w"], kk["dt_fpi"]
    w = np.sin(np.pi * np.arange(n) / (n - 1)) ** 2
    dw = 2 * np.pi / (n * dt)
    nb = n // 2 + 1
    om = np.arange(nb) * dw
    g = np.full(nb, 2.0)
    g[0] = 1.0
    num = den = t_res = s_res = singlet = 0.0
    levels = {}
    for c in kk["channels"]:
        e1, f1 = np.asarray(c["E_r1"], float), np.asarray(c["F_r1"], float)
        e2, f2 = np.asarray(c["E_r2"], float), np.asarray(c["F_r2"], float)
        p = (dt / n) * g * np.real(np.fft.rfft(w * e2) * np.conj(np.fft.rfft(w * f2)))
        t_res += dt * np.sum(w * w * e2 * f2)
        s_res += p.sum()
        pos = p > 0
        den += p[pos].sum()
        if c["species"] == "singlet":
            singlet += p[pos].sum()
            continue
        counted = (c["species"] == "pion" and c["n"] == 0) or (c["species"] == "vector" and 1 <= c["n"] <= 5)
        if not counted or c["ell"] > 8:
            continue
        # the phase is read on F for the theta-polarized (TM) transverse vectors and on E otherwise
        on_f = "_th_" in c["id"] or "TM" in c["id"]
        x1, x2 = (f1, f2) if on_f else (e1, e2)
        ph0 = np.angle(np.fft.rfft(w * x1) * np.conj(np.fft.rfft(w * x2)))
        kmin = int(np.nonzero(om > c["mass_fpi"])[0][0])
        dphi = np.full(nb, np.nan)
        amb = np.ones(nb, bool)
        dphi[kmin] = ph0[kmin]
        amb[kmin] = not (dphi[kmin] > 0)
        dead = False
        for k in range(kmin + 1, nb):
            step = (ph0[k] - ph0[k - 1] + np.pi) % (2 * np.pi) - np.pi
            if step == -np.pi:
                step = np.pi
            dphi[k] = dphi[k - 1] + step
            dead = dead or abs(step) >= 0.75 * np.pi
            amb[k] = dead or not (dphi[k] > 0)
        ks = np.arange(kmin + 1, nb - 1)
        ok = (~amb[ks]) & (~amb[ks - 1]) & (~amb[ks + 1]) & pos[ks]
        if use_lag:
            tau = (dphi[ks + 1] - dphi[ks - 1]) / (2 * dw)
            sig = 0.5 * np.abs((dphi[ks + 1] - dphi[ks]) / dw - (dphi[ks] - dphi[ks - 1]) / dw)
            ok &= tau - sig > 0
        if use_dispersion:
            ke = k_effective(c["ell"], np.where(dphi[ks] > 0, dphi[ks], 1e-12))
            ok &= np.abs(om[ks] ** 2 - ke**2 - c["mass_fpi"] ** 2) / om[ks] ** 2 <= tol
        num += p[ks][ok].sum()
        level = "%s_n%d" % (c["species"], c["n"])
        levels[level] = levels.get(level, 0.0) + p[ks][ok].sum()
    rem = dt * w * w * np.asarray(kk.get("remainder_flux_r2") or np.zeros(n), float)
    rem_pos = rem[rem > 0].sum()
    return {
        "share": num / (den + rem_pos), "share_of_resolved": num / den, "verified": num,
        "positive_resolved": den, "remainder_positive": rem_pos, "remainder_net": rem.sum(),
        "singlet_positive": singlet, "levels": levels, "time_resolved": t_res, "spectral_resolved": s_res, "channels": len(kk["channels"]),
    }  # fmt: skip


def share_block(rec, h0, w2_win):
    kk = rec["kk_traces"]
    r = verified_share(kk)
    out = {
        "share": r["share"], "share_of_resolved_flux": r["share_of_resolved"],
        "verified_over_H0": r["verified"] / h0, "remainder_over_H0": r["remainder_positive"] / h0,
        "remainder_share_of_denominator": r["remainder_positive"] / (r["positive_resolved"] + r["remainder_positive"]),
        "singlet_share": r["singlet_positive"] / (r["positive_resolved"] + r["remainder_positive"]),
        "W2_win_over_H0_stored": w2_win / h0, "channels": r["channels"],
        "parseval_i": abs(r["spectral_resolved"] - r["time_resolved"]) / h0,
        "closure_ii": abs(r["time_resolved"] + r["remainder_net"] - w2_win) / h0,
    }  # fmt: skip
    den = r["positive_resolved"] + r["remainder_positive"]
    out["verified_by_level_share_of_denominator"] = {k: v / den for k, v in sorted(r["levels"].items())}
    out["share_tolerance_0p10"] = verified_share(kk, tol=0.10)["verified"] / den
    out["share_tolerance_0p25"] = verified_share(kk, tol=0.25)["verified"] / den
    out["share_without_lag_rule"] = verified_share(kk, use_lag=False)["verified"] / den
    out["share_without_dispersion_rule"] = verified_share(kk, use_dispersion=False)["verified"] / den
    return out


# ---------------------------------------------------------------------------------------------
# Self-test: the spectral route must count a clean outgoing wave and must not count an inward one
# ---------------------------------------------------------------------------------------------
def selftest():
    n, dt = 1601, 0.005
    t = 1.5 + dt * np.arange(n)
    ok = True
    for ell in (0, 1, 3):
        for mass in (1.5105, 8.378):
            shares = {}
            for direction in (+1, -1):
                x1, x2 = np.zeros(n), np.zeros(n)
                for o in np.linspace(mass + 0.6, mass + 6.0, 240):
                    k = math.sqrt(o * o - mass * mass)
                    a = math.exp(-0.5 * ((o - mass - 2.5) / 0.9) ** 2)
                    h = [(-1j) ** (ell + 1) * np.exp(1j * k * r) * hankel_poly(ell, np.array([k * r]))[0] / (k * r) for r in (R1_SHELL, R2_SHELL)]
                    if direction < 0:
                        h = [np.conj(v) for v in h]
                    env = np.exp(-1j * o * (t - 4.5))
                    x1 += a * np.real(h[0] * env)
                    x2 += a * np.real(h[1] * env)
                ch = {
                    "id": "pion_a0_l%d" % ell, "species": "pion" if mass < 2 else "vector", "n": 0 if mass < 2 else 1,
                    "ell": ell, "mass_fpi": mass, "E_r1": x1.tolist(), "F_r1": x1.tolist(), "E_r2": x2.tolist(), "F_r2": x2.tolist(),
                }  # fmt: skip
                shares[direction] = verified_share({"N_w": n, "dt_fpi": dt, "channels": [ch], "remainder_flux_r2": [0.0] * n})["share"]
            good = shares[+1] > 0.80 and shares[-1] < 0.01
            ok &= good
            print("selftest l=%d M=%.4f: outgoing %.4f, inward %.4f %s" % (ell, mass, shares[+1], shares[-1], "ok" if good else "FAIL"))
    exact = abs(float(phase_advance(0, np.array([5.0]))[0]) - 5.0 * (R2_SHELL - R1_SHELL)) < 1e-9
    ok &= exact
    print("selftest phase advance for l=0 equals k (r2 - r1):", "ok" if exact else "FAIL")
    return ok


# ---------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data")
    ap.add_argument("--receipt")
    ap.add_argument("--summary")
    ap.add_argument("--out")
    ap.add_argument("--pilot", action="store_true", help="also read the first pass in <data>/pilot_c8af6ce")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest and not selftest():
        return 1
    if not a.data:
        return 0
    result = {"task": "M13.4.1", "receipt": {}, "runs": {}, "shares": {}, "pairs": {}, "summary_check": {}}
    if a.receipt:
        listed = json.load(open(a.receipt))["files"]
        bad = [k for k, e in listed.items() if hashlib.sha256(read_bytes(os.path.join(a.data, k))).hexdigest() != e["sha256"]]
        result["receipt"] = {"files": len(listed), "mismatches": bad}
        if bad:
            print("receipt mismatch:", bad)
            return 2

    def read_suite(folder):
        runs, shares = {}, {}
        for name in RUNS:
            path = os.path.join(folder, "raw", name + ".json")
            if not (os.path.exists(path) or os.path.exists(path + ".gz")):
                continue
            rec = json.loads(read_bytes(path))
            runs[name] = series_quantities(rec)
            if rec.get("kk_traces"):
                shares[name] = share_block(rec, rec["H0"], rec["per_step_extrema"]["W2_win_step"])
        return runs, shares

    result["runs"], result["shares"] = read_suite(a.data)
    diag = os.path.join(a.data, "raw", "R2_A_close_delta012_diag.json")
    if os.path.exists(diag) or os.path.exists(diag + ".gz"):
        rec = json.loads(read_bytes(diag))
        result["shares"]["R2_A_close_at_taper_0p12"] = share_block(rec, rec["H0"], rec["W2_win_step"])
    r = result["runs"]
    if "R2_A_far" in r:
        sc = math.hypot(0.05, r["R2_A_close"]["t_070"] - r["R1_A_close"]["t_070"])
        sf = math.hypot(0.05, r["R2_A_far"]["t_070"] - r["R1_A_far"]["t_070"])
        result["pairs"]["signed_clock_separation"] = r["R2_A_far"]["t_070"] - r["R2_A_close"]["t_070"] - sc - sf
        for x, y in (("R1_A_close", "R2_A_close"), ("R1_A_close", "R2_y_A_close"), ("R1_A_close", "R3_A_close"),
                     ("R1_A_close", "G6_A_close"), ("R1_A_far", "R2_A_far"), ("R1_C_rebound", "G6_C_rebound")):  # fmt: skip
            result["pairs"][x + " vs " + y] = {"dW2": abs(r[x]["W2_T"] - r[y]["W2_T"]), "dH1": abs(r[x]["H1_T"] - r[y]["H1_T"]), "t_ann": [r[x]["t_ann"], r[y]["t_ann"]]}
        result["pairs"]["R2 at t=5 vs dt2"] = {"dH1": abs(r["R2_A_close"]["H1_t5"] - r["dt2_A_close"]["H1_T"]), "dW2": abs(r["R2_A_close"]["W2_t5"] - r["dt2_A_close"]["W2_T"])}
    if a.summary and "R2_A_far" in r:
        sm = json.load(open(a.summary))["scalars"]
        sh = result["shares"]
        ours = {
            "R2_A_close_W2_over_H0": r["R2_A_close"]["W2_T"], "R2_A_close_H_chi1_over_H0": r["R2_A_close"]["H1_T"],
            "R2_A_close_W2_win_over_H0": sh["R2_A_close"]["W2_win_over_H0_stored"],
            "R2_A_close_kk_verified_pos_share": sh["R2_A_close"]["share"], "R2_A_close_singlet_pos_share": sh["R2_A_close"]["singlet_share"],
            "R2_A_close_t_ann": r["R2_A_close"]["t_ann"], "R2_A_far_W2_over_H0": r["R2_A_far"]["W2_T"],
            "R2_A_far_H_chi1_over_H0": r["R2_A_far"]["H1_T"], "R2_A_far_W2_win_over_H0": sh["R2_A_far"]["W2_win_over_H0_stored"],
            "R2_A_far_kk_verified_pos_share": sh["R2_A_far"]["share"], "R2_A_far_singlet_pos_share": sh["R2_A_far"]["singlet_share"],
            "R2_A_far_t_ann": r["R2_A_far"]["t_ann"], "t_ann_diff": r["R2_A_far"]["t_ann"] - r["R2_A_close"]["t_ann"],
            "signed_clock_sep": result["pairs"]["signed_clock_separation"], "R2_C_rebound_d0": r["R2_C_rebound"]["d0"],
            "R2_C_rebound_d_late": r["R2_C_rebound"]["d_late"],
            "R2_C_rebound_d_rebound": r["R2_C_rebound"]["d_late"] - r["R2_C_rebound"]["d_min"],
            "R2_C_rebound_out_of_core_frac": r["R2_C_rebound"]["out_of_core"],
        }  # fmt: skip
        diff = {k: abs(ours[k] - sm[k]) for k in sm if k in ours}
        result["summary_check"] = {"compared": len(diff), "of": len(sm), "largest_difference": max(diff.values()), "agree_to_1e-9": sum(v < 1e-9 for v in diff.values())}
    if a.pilot:
        pr, ps = read_suite(os.path.join(a.data, "pilot_c8af6ce"))
        result["first_pass"] = {"runs": pr, "shares": ps}
    text = json.dumps(result, indent=1, sort_keys=True, default=lambda v: v.item())
    if a.out:
        open(a.out, "w").write(text + "\n")
    print("receipt:", result["receipt"], "| summary:", result["summary_check"], "| runs:", len(result["runs"]), "| shares:", {k: round(v["share"], 4) for k, v in result["shares"].items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
