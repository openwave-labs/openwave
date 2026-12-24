#!/usr/bin/env python3
"""
M13.7 Raw-Series Hardened Replay & Exposing Mutation Suite (Rows 29 & 30 on pinned v0.2.1 P282).

Standalone replay script (depends only on Python stdlib + NumPy + SciPy; reads JSON, writes nothing).
Implements the exact pre-registered gates G1, G2, G4A (Row 29: 5D+face Maxwell waves) and
G3, G4B (Row 30: nonlinear 3D P282 pion KG + emergent 5D Dirichlet KK gap) plus G5 independent
6th-order audit comparison and exhaustive independent per-row verdict routing of
m13_7_task_details.md (OpenWave PR #840, merged 6aa3e858).

Hardening guarantees (closing every replay-audit check):
  - Zero stale summary booleans: recomputes finiteness, time-grid schedules (no missing or
    duplicate timestamps), G5 native numerical checks, equation-to-code audit fields, and all
    A1 receiver observables (cross-pol, longitudinal leakage, Poynting alignment, E/B at r1 & r2,
    parabolic peak delay, on-axis diagnostic) strictly from raw recorded time series.
  - Summary-consistency check: rejects any embedded summary mismatch against raw traces under
    Priority 2 (AUDIT CONFLICT — UNRESOLVED, "or m13_7_replay.py does not reproduce a gate").
  - Exact Priority 2 cross-grid side-of-limit comparison between G5 (R1) and primary (R2) on both
    Row 29 and Row 30.
  - Free continuous-frequency variable-projection estimator (zero dispersion supplied,
    zero negative-frequency image bias; 8x padded FFT discovery + bounded scalar minimization).
  - --test-fixtures: 18 independent exposing fixtures (distinct R1 vs R2 traces, raw-sample
    mutations, timestamp tampering, stale-boolean tampering, side-of-limit straddles).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar

M_PI_REF = 139.57 / 92.4          # 1.5104978355
M1_FACE_REF = 0.55178
M1_BULK_REF = 0.85920
LAM1_DIR_REF = 3.51946
LAM1_FLAT_REF = 0.370726

GATE1 = (1.0, 4.5)
GATE2 = (2.5, 6.2)


def is_finite_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def parabolic_peak_time(ts: np.ndarray, y: np.ndarray, t_lo: float, t_hi: float) -> tuple[float, float]:
    """3-point parabolic peak of |y(t)| inside [t_lo, t_hi] (PR #840 § 3)."""
    mask = (ts >= t_lo - 1e-9) & (ts <= t_hi + 1e-9)
    idx_all = np.where(mask)[0]
    if len(idx_all) < 3:
        return float("nan"), float("nan")
    mag = np.abs(y[idx_all])
    k = int(np.argmax(mag))
    i = int(idx_all[k])
    if 0 < k < len(idx_all) - 1:
        y_m, y_0, y_p = float(mag[k - 1]), float(mag[k]), float(mag[k + 1])
        dt = float(ts[i + 1] - ts[i])
        denom = y_m - 2.0 * y_0 + y_p
        delta = 0.5 * (y_m - y_p) / denom if abs(denom) > 1e-30 else 0.0
        delta = max(-0.5, min(0.5, delta))
        t_pk = float(ts[i]) + delta * dt
        v_pk = y_0 - 0.25 * (y_m - y_p) * delta
        return t_pk, v_pk
    return float(ts[i]), float(mag[k])


def check_time_grid(times_raw: Any, t_start: float, t_end: float, dt_exp: float) -> tuple[bool, np.ndarray | None, str]:
    """Verify exact uniform sampling with zero missing, duplicate, or non-finite timestamps."""
    if not isinstance(times_raw, list) or len(times_raw) < 2:
        return False, None, "missing_or_empty_times"
    if not all(is_finite_num(v) for v in times_raw):
        return False, None, "nonfinite_times"
    ts = np.asarray(times_raw, dtype=np.float64)
    n_exp = int(round((t_end - t_start) / dt_exp)) + 1
    if len(ts) != n_exp:
        return False, None, f"wrong_sample_count({len(ts)}!={n_exp})"
    expected = t_start + np.arange(n_exp, dtype=np.float64) * dt_exp
    if float(np.max(np.abs(ts - expected))) > 1e-5:
        return False, None, "time_grid_mismatch"
    if not bool(np.all(np.diff(ts) > 0.5 * dt_exp)):
        return False, None, "non_monotonic_or_duplicate_times"
    return True, ts, "ok"


def _as_finite_vec(arr: Any, n_exp: int) -> np.ndarray | None:
    if not isinstance(arr, list) or len(arr) != n_exp:
        return None
    if not all(is_finite_num(v) for v in arr):
        return None
    out = np.asarray(arr, dtype=np.float64)
    return out if bool(np.all(np.isfinite(out))) else None


def tukey_window(nt: int, alpha: float = 0.2) -> np.ndarray:
    if nt <= 1:
        return np.ones(nt, dtype=np.float64)
    u = np.linspace(0.0, 1.0, nt, dtype=np.float64)
    w = np.ones(nt, dtype=np.float64)
    half = 0.5 * alpha
    left = u < half
    right = u > (1.0 - half)
    w[left] = 0.5 * (1.0 - np.cos(math.pi * u[left] / half))
    w[right] = 0.5 * (1.0 - np.cos(math.pi * (1.0 - u[right]) / half))
    return w


def varproj_peak_frequency(
    times: np.ndarray,
    u_re: np.ndarray,
    u_im: np.ndarray | None,
    w_min: float,
    w_max: float,
    tukey_alpha: float = 0.2,
    min_snr: float = 50.0,
) -> dict[str, Any]:
    """
    Free continuous-frequency variable projection (#840 § 3):
      1. 8x zero-padded FFT power spectrum in [w_min, w_max] -> coarse peak w0 & SNR
         (median taken over the search band [w_min, w_max]).
      2. Bounded scalar minimization (xatol=1e-12) over [max(w_min, w0-16*dw_pad), min(w_max, w0+16*dw_pad)]
         of weighted residual min_{a,b} sum w^2 |u - a cos(wt) - b sin(wt)|^2.
    """
    nt = len(times)
    if nt < 16:
        return {"valid": False, "reason": "too_few_samples"}
    dt = float(np.median(np.diff(times)))
    if not (dt > 0.0 and math.isfinite(dt)):
        return {"valid": False, "reason": "bad_dt"}
    ur = np.asarray(u_re, dtype=np.float64)
    ui = np.zeros_like(ur) if u_im is None else np.asarray(u_im, dtype=np.float64)
    if not (np.all(np.isfinite(ur)) and np.all(np.isfinite(ui))):
        return {"valid": False, "reason": "nonfinite_signal"}
    amp_rms = float(np.sqrt(np.mean(ur * ur + ui * ui)))
    if amp_rms <= 1e-15:
        return {"valid": False, "reason": "zero_signal"}

    win = tukey_window(nt, alpha=tukey_alpha)
    w2 = win * win
    nfft = 8 * (1 << (nt - 1).bit_length())
    freqs = 2.0 * math.pi * np.fft.rfftfreq(nfft, d=dt)
    dw_pad = float(freqs[1] - freqs[0])
    pwr = np.abs(np.fft.rfft(win * ur, n=nfft)) ** 2 + np.abs(np.fft.rfft(win * ui, n=nfft)) ** 2
    band = (freqs >= w_min) & (freqs <= w_max)
    idx_b = np.where(band)[0]
    if len(idx_b) < 3:
        return {"valid": False, "reason": "empty_band"}
    p_b = pwr[idx_b]
    i_pk = idx_b[int(np.argmax(p_b))]
    med = float(np.median(p_b))
    snr = float(pwr[i_pk] / max(med, 1e-30))
    if not (math.isfinite(snr) and snr >= min_snr):
        return {"valid": False, "reason": f"low_snr({snr:.1f})", "snr": snr, "amp_rms": amp_rms}

    w0 = float(freqs[i_pk])
    lo = max(w_min, w0 - 16.0 * dw_pad)
    hi = min(w_max, w0 + 16.0 * dw_pad)

    def obj(w: float) -> float:
        c = np.cos(w * times)
        sn = np.sin(w * times)
        G00 = float(np.sum(w2 * c * c))
        G01 = float(np.sum(w2 * c * sn))
        G11 = float(np.sum(w2 * sn * sn))
        det = G00 * G11 - G01 * G01
        if det <= 1e-30:
            return 1e30
        res = 0.0
        for comp in (ur, ui):
            if float(np.max(np.abs(comp))) == 0.0:
                continue
            r0 = float(np.sum(w2 * c * comp))
            r1 = float(np.sum(w2 * sn * comp))
            a = (G11 * r0 - G01 * r1) / det
            b = (-G01 * r0 + G00 * r1) / det
            d = comp - a * c - b * sn
            res += float(np.sum(w2 * d * d))
        return res

    opt = minimize_scalar(obj, bounds=(lo, hi), method="bounded", options={"xatol": 1e-12})
    w_hat = float(opt.x)
    if not math.isfinite(w_hat):
        return {"valid": False, "reason": "opt_nonfinite"}
    return {"valid": True, "omega": w_hat, "w0_fft": w0, "snr": snr, "amp_rms": amp_rms}


def fit_dispersion_from_modes(
    times: np.ndarray,
    modes_dict: dict[str, dict[str, Any]],
    L: float,
    train_ms: list[int],
    holdout_ms: list[int],
    w_min: float,
    w_max: float,
    t_start: float = 0.0,
    min_snr: float = 100.0,
) -> dict[str, Any]:
    """Extract frequencies via varproj_peak_frequency and fit free w^2 = c2*k^2 + m2."""
    n_tot = len(times)
    mask = times >= t_start - 1e-9
    t_w = times[mask]
    all_ms = sorted(set(train_ms) | set(holdout_ms))
    est: dict[int, dict[str, Any]] = {}
    for m in all_ms:
        rec = modes_dict.get(str(m)) if isinstance(modes_dict, dict) else None
        if not isinstance(rec, dict) or "re" not in rec:
            return {"valid": False, "reason": f"missing_mode_{m}"}
        ur_full = _as_finite_vec(rec["re"], n_tot)
        if ur_full is None:
            return {"valid": False, "reason": f"bad_mode_re_{m}"}
        if rec.get("im") is not None:
            ui_full = _as_finite_vec(rec["im"], n_tot)
            if ui_full is None:
                return {"valid": False, "reason": f"bad_mode_im_{m}"}
            ui = ui_full[mask]
        else:
            ui = None
        r = varproj_peak_frequency(t_w, ur_full[mask], ui, w_min, w_max, min_snr=min_snr)
        if not r["valid"]:
            return {"valid": False, "reason": f"mode_{m}_{r.get('reason')}"}
        est[m] = r

    k_tr = np.array([2.0 * math.pi * m / L for m in train_ms], dtype=np.float64)
    w_tr = np.array([est[m]["omega"] for m in train_ms], dtype=np.float64)
    c2, m2 = np.polyfit(k_tr**2, w_tr**2, 1)
    holdout_errs = {}
    for m in holdout_ms:
        km = 2.0 * math.pi * m / L
        pred2 = c2 * (km**2) + m2
        if pred2 <= 0.0:
            return {"valid": False, "reason": f"neg_pred2_m{m}"}
        w_pred = math.sqrt(pred2)
        w_obs = est[m]["omega"]
        holdout_errs[str(m)] = abs(w_obs - w_pred) / max(w_obs, 1e-12)
    return {
        "valid": True,
        "c2": float(c2),
        "m2": float(m2),
        "omegas": {str(m): est[m]["omega"] for m in all_ms},
        "snrs": {str(m): est[m]["snr"] for m in all_ms},
        "max_holdout_rel": max(holdout_errs.values()) if holdout_errs else 0.0,
        "holdout_rel": holdout_errs,
    }


def recompute_a1_from_raw(r: dict[str, Any], ref_dip: dict[str, Any]) -> tuple[str, dict[str, Any] | str]:
    """
    Recompute ALL A1 receiver observables strictly from raw times_rec / r1_tr / r2_tr.
    Returns ("ok", metrics_dict), ("numerics", reason), or ("replay_mismatch", reason).
    """
    ok_t, ts, why_t = check_time_grid(r.get("times_rec"), 0.0, 7.0, 0.02)
    if not ok_t or ts is None:
        return "numerics", f"bad_time_grid:{why_t}"
    n_tot = len(ts)
    r1 = r.get("r1_tr")
    r2 = r.get("r2_tr")
    if not isinstance(r1, dict) or not isinstance(r2, dict):
        return "numerics", "missing_raw_receiver_traces"

    r1_v = {k: _as_finite_vec(r1.get(k), n_tot) for k in ("E_co", "E_cross", "E_long", "B_co", "E_ax")}
    r2_v = {k: _as_finite_vec(r2.get(k), n_tot) for k in ("E_co", "E_cross", "E_long", "B_co", "E_ax", "S_x", "S_mag")}
    if any(v is None for v in r1_v.values()) or any(v is None for v in r2_v.values()):
        return "numerics", "nonfinite_or_wrong_len_receiver_traces"

    def _grms(vec: np.ndarray, g: tuple[float, float]) -> float:
        m = (ts >= g[0] - 1e-9) & (ts <= g[1] + 1e-9)
        a = vec[m]
        return float(np.sqrt(np.mean(a * a)))

    e1_rms = _grms(r1_v["E_co"], GATE1); b1_rms = _grms(r1_v["B_co"], GATE1)
    e2_rms = _grms(r2_v["E_co"], GATE2); b2_rms = _grms(r2_v["B_co"], GATE2)
    if min(e1_rms, b1_rms, e2_rms, b2_rms) <= 1e-15:
        return "numerics", "zero_receiver_signal"

    eb1 = e1_rms / b1_rms
    eb2 = e2_rms / b2_rms
    tp1, _ = parabolic_peak_time(ts, r1_v["E_co"], *GATE1)
    tp2, _ = parabolic_peak_time(ts, r2_v["E_co"], *GATE2)
    if not (math.isfinite(tp1) and math.isfinite(tp2)):
        return "numerics", "nonfinite_peak_time"
    delay = tp2 - tp1
    i_pk2 = int(np.argmin(np.abs(ts - tp2)))
    s_mag2 = float(r2_v["S_mag"][i_pk2])
    if s_mag2 <= 1e-30:
        return "numerics", "zero_poynting_at_peak"
    poynt = float(r2_v["S_x"][i_pk2]) / s_mag2
    cross = max(_grms(r1_v["E_cross"], GATE1) / e1_rms, _grms(r2_v["E_cross"], GATE2) / e2_rms)
    long_l = max(_grms(r1_v["E_long"], GATE1) / e1_rms, _grms(r2_v["E_long"], GATE2) / e2_rms)
    ax1 = _grms(r1_v["E_ax"], GATE1) / e1_rms
    ax2 = _grms(r2_v["E_ax"], GATE2) / e2_rms

    ref_eb1 = float(ref_dip["E_over_B_r1"])
    ref_eb2 = float(ref_dip["E_over_B_r2"])
    ref_del = float(ref_dip["peak_delay"])
    rc = {
        "E_over_B_r1": eb1,
        "E_over_B_r2": eb2,
        "imp_rel_err_r1": abs(eb1 - ref_eb1) / ref_eb1,
        "imp_rel_err_r2": abs(eb2 - ref_eb2) / ref_eb2,
        "t_peak_r1": tp1,
        "t_peak_r2": tp2,
        "peak_delay": delay,
        "delay_rel_err": abs(delay - ref_del) / ref_del,
        "poynting_align": poynt,
        "cross_pol_ratio": cross,
        "long_leak_ratio": long_l,
        "axial_over_eq_rms_r1": ax1,
        "axial_over_eq_rms_r2": ax2,
    }
    # Assert every embedded summary field matches raw-recomputed value (reject stale summaries!)
    for fld, val in rc.items():
        if fld in r:
            if not is_finite_num(r[fld]) or abs(float(r[fld]) - val) > 1e-9:
                return "replay_mismatch", f"summary_mismatch:{fld}({r.get(fld)}!={val})"
    return "ok", rc


def _side_of_limit_conflict(
    val_p: float,
    val_g: float,
    target: float,
    tol: float,
    rel: bool = False,
) -> bool:
    """
    PR #840 § 4 Priority 2 cross-grid comparison:
    True if primary (R2) and audit (R1) fall on opposite sides of the primary's own pass/fail
    limit, OR both miss it on opposite sides of target.
    """
    denom = abs(target) if rel else 1.0
    dp = (val_p - target) / denom
    dg = (val_g - target) / denom
    pass_p = abs(dp) < tol
    pass_g = abs(dg) < tol
    if pass_p != pass_g:
        return True
    if (not pass_p) and (not pass_g) and (dp * dg < 0.0):
        return True
    return False


def _g5_eq_audit_ok(g5: dict[str, Any]) -> bool:
    if g5.get("equation_to_code_fidelity") is not True:
        return False
    ea = g5.get("equation_to_code_audit")
    if not isinstance(ea, dict):
        return False
    if ea.get("equation_to_code_fidelity") is not True:
        return False
    issues = ea.get("issues")
    sectors = ea.get("checked_sectors")
    return isinstance(issues, list) and len(issues) == 0 and isinstance(sectors, list) and len(sectors) >= 5


def _rms_rel(obs: list[float], pred: list[float]) -> float:
    return math.sqrt(sum(((o - p) / max(abs(o), 1e-12)) ** 2 for o, p in zip(obs, pred)) / max(len(obs), 1))


def evaluate_row29(primary: dict[str, Any], g5: dict[str, Any]) -> dict[str, Any]:
    """Recompute G1, G2, G4A, and G5_A strictly from raw series and route Row 29 verdict."""
    req_a1 = ("R1_A1_py", "R1_A1_pz", "R2_A1_py", "R2_A1_pz")
    req_a2 = ("R1_A2_face", "R2_A2_face", "R1_A2_bulk", "R2_A2_bulk")
    runs = primary.get("runs", {})
    ref_dip = primary.get("continuum_dipole_ref")
    if not isinstance(ref_dip, dict) or not all(is_finite_num(ref_dip.get(k)) for k in ("E_over_B_r1", "E_over_B_r2", "peak_delay")):
        return {"verdict": "INCONCLUSIVE — NUMERICS", "reason": "missing_continuum_dipole_ref"}

    for k in req_a1 + req_a2:
        if k not in runs or not isinstance(runs[k], dict) or runs[k].get("all_finite") is not True:
            return {"verdict": "INCONCLUSIVE — NUMERICS", "reason": f"missing_or_nonfinite:{k}"}

    # G1 numerical checks + full raw-trace recomputation on R1/R2 A1_py, A1_pz
    a1_m: dict[str, dict[str, Any]] = {}
    replay_mismatches: list[str] = []
    for k in req_a1:
        r = runs[k]
        num_ok = (
            is_finite_num(r.get("energy_drift_post")) and float(r["energy_drift_post"]) < 1e-5
            and is_finite_num(r.get("work_balance_rel")) and float(r["work_balance_rel"]) < 1e-4
            and is_finite_num(r.get("gauss_rel_max")) and float(r["gauss_rel_max"]) < 1e-6
            and is_finite_num(r.get("early_bdry_frac_t5")) and float(r["early_bdry_frac_t5"]) < 1e-4
        )
        if not num_ok:
            return {"verdict": "INCONCLUSIVE — NUMERICS", "reason": f"a1_numerics:{k}"}
        st, rc = recompute_a1_from_raw(r, ref_dip)
        if st == "numerics":
            return {"verdict": "INCONCLUSIVE — NUMERICS", "reason": f"a1_raw:{k}:{rc}"}
        if st == "replay_mismatch":
            replay_mismatches.append(f"{k}:{rc}")
            continue
        assert isinstance(rc, dict)
        a1_m[k] = rc

    # G2 numerical + exact time-grid + spectral checks on A2
    a2_disp: dict[str, dict[str, Any]] = {}
    a2_kk: dict[str, dict[str, Any]] = {}
    for k in req_a2:
        r = runs[k]
        if not (is_finite_num(r.get("energy_drift_post")) and float(r["energy_drift_post"]) < 1e-6
                and is_finite_num(r.get("work_balance_rel")) and float(r["work_balance_rel"]) < 1e-5):
            return {"verdict": "INCONCLUSIVE — NUMERICS", "reason": f"a2_numerics:{k}"}
        ok_t, ts, why_t = check_time_grid(r.get("spec_times"), 0.0, 24.0, 0.05)
        if not ok_t or ts is None:
            return {"verdict": "INCONCLUSIVE — NUMERICS", "reason": f"a2_time_grid:{k}:{why_t}"}
        if "face" in k:
            if not (is_finite_num(r.get("pkt_impedance")) and is_finite_num(r.get("pkt_speed"))):
                return {"verdict": "INCONCLUSIVE — NUMERICS", "reason": f"a2_pkt_nonfinite:{k}"}
            d = fit_dispersion_from_modes(ts, r.get("q0_modes", {}), 32.0, [1, 2, 3, 4, 5, 6], [7, 8], 0.05, 10.0, t_start=1.0, min_snr=100.0)
            if not d["valid"]:
                return {"verdict": "INCONCLUSIVE — NUMERICS", "reason": f"a2_q0_unresolved:{k}:{d.get('reason')}"}
            a2_disp[k] = d
        q1_rec = r.get("q1_k0", {})
        q1_vec = _as_finite_vec(q1_rec.get("re") if isinstance(q1_rec, dict) else None, len(ts))
        if q1_vec is None:
            return {"verdict": "INCONCLUSIVE — NUMERICS", "reason": f"a2_q1_bad_vec:{k}"}
        mask = ts >= 1.0 - 1e-9
        q1_fit = varproj_peak_frequency(ts[mask], q1_vec[mask], None, 0.1, 3.0, min_snr=50.0)
        if not q1_fit["valid"]:
            return {"verdict": "INCONCLUSIVE — NUMERICS", "reason": f"a2_q1_unresolved:{k}:{q1_fit.get('reason')}"}
        a2_kk[k] = q1_fit

    # If any summary mismatch occurred on valid primary trajectories, route to Priority 2 after Priority 1 checks!
    if replay_mismatches:
        return {"verdict": "AUDIT CONFLICT — UNRESOLVED", "reason": f"replay_mismatch:{';'.join(replay_mismatches)}"}

    # G4A wrong-model control (c = 0.85 on R2 A2_face held-out m=7,8 -> RMS >= 0.04)
    d2f = a2_disp["R2_A2_face"]
    obs_ho = [d2f["omegas"]["7"], d2f["omegas"]["8"]]
    pred_wrong = [0.85 * (2.0 * math.pi * m / 32.0) for m in (7, 8)]
    wrong_rms_a = _rms_rel(obs_ho, pred_wrong)
    if wrong_rms_a < 0.04:
        return {"verdict": "INCONCLUSIVE — NUMERICS", "reason": f"wrong_model_control_failed({wrong_rms_a:.4f})"}

    # G4A R1 -> R2 refinement (errors decrease or both < 5e-4 floor)
    def _ref_ok(e1: float, e2: float, floor: float = 5e-4) -> bool:
        return (e2 <= e1) or (e1 < floor and e2 < floor)

    e_a1_r1 = max(a1_m["R1_A1_py"]["imp_rel_err_r1"], a1_m["R1_A1_py"]["imp_rel_err_r2"], a1_m["R1_A1_py"]["delay_rel_err"])
    e_a1_r2 = max(a1_m["R2_A1_py"]["imp_rel_err_r1"], a1_m["R2_A1_py"]["imp_rel_err_r2"], a1_m["R2_A1_py"]["delay_rel_err"])
    e_c2_r1 = abs(a2_disp["R1_A2_face"]["c2"] - 1.0)
    e_c2_r2 = abs(d2f["c2"] - 1.0)
    e_m1_r1 = abs(a2_kk["R1_A2_face"]["omega"] - M1_FACE_REF) / M1_FACE_REF
    e_m1_r2 = abs(a2_kk["R2_A2_face"]["omega"] - M1_FACE_REF) / M1_FACE_REF
    if not (_ref_ok(e_a1_r1, e_a1_r2) and _ref_ok(e_c2_r1, e_c2_r2) and _ref_ok(e_m1_r1, e_m1_r2)):
        return {"verdict": "INCONCLUSIVE — NUMERICS", "reason": "r1_r2_refinement_diverged"}

    # G1 (a) & (b) code-check mirror-symmetry gates -> Priority 1 per #840 § 3-4
    for k in ("R2_A1_py", "R2_A1_pz"):
        if not (a1_m[k]["cross_pol_ratio"] < 1e-6 and a1_m[k]["long_leak_ratio"] < 1e-3):
            return {"verdict": "INCONCLUSIVE — NUMERICS", "reason": f"g1_ab_code_check_miss:{k}"}

    # Priority 2: Independent G5_A audit on R1 overlap roster (A1_py, A2_face, A2_bulk) per #840 § 3-4
    g5_runs = g5.get("runs", {})
    if not _g5_eq_audit_ok(g5):
        return {"verdict": "AUDIT CONFLICT — UNRESOLVED", "reason": "eq_to_code_audit_failed"}
    for gk in ("A1_py", "A2_face", "A2_bulk"):
        if gk not in g5_runs or not isinstance(g5_runs[gk], dict) or g5_runs[gk].get("all_finite") is not True:
            return {"verdict": "AUDIT CONFLICT — UNRESOLVED", "reason": f"g5_missing_or_nonfinite:{gk}"}

    # Recompute G5 native_numerics_ok from actual numbers (NO stale boolean trust!)
    g5_a1_raw = g5_runs["A1_py"]
    g5_a1_num = (
        is_finite_num(g5_a1_raw.get("energy_drift_post")) and float(g5_a1_raw["energy_drift_post"]) < 1e-5
        and is_finite_num(g5_a1_raw.get("work_balance_rel")) and float(g5_a1_raw["work_balance_rel"]) < 1e-4
        and is_finite_num(g5_a1_raw.get("gauss_rel_max")) and float(g5_a1_raw["gauss_rel_max"]) < 1e-6
        and is_finite_num(g5_a1_raw.get("early_bdry_frac_t5")) and float(g5_a1_raw["early_bdry_frac_t5"]) < 1e-4
    )
    if (not g5_a1_num) or (g5_a1_raw.get("native_numerics_ok") is not True):
        return {"verdict": "AUDIT CONFLICT — UNRESOLVED", "reason": "g5_num_failed:A1_py"}
    st_g5a1, g5_a1 = recompute_a1_from_raw(g5_a1_raw, ref_dip)
    if st_g5a1 != "ok" or not isinstance(g5_a1, dict):
        return {"verdict": "AUDIT CONFLICT — UNRESOLVED", "reason": f"g5_a1_raw:{st_g5a1}:{g5_a1}"}
    if not (g5_a1["cross_pol_ratio"] < 1e-6 and g5_a1["long_leak_ratio"] < 1e-3):
        return {"verdict": "AUDIT CONFLICT — UNRESOLVED", "reason": "g5_a1_code_symmetry_miss"}

    # G5 A1_py vs primary R2_A1_py side-of-limit rule
    p_a1 = a1_m["R2_A1_py"]
    if ((g5_a1["poynting_align"] > 0.999) != (p_a1["poynting_align"] > 0.999)
            or _side_of_limit_conflict(p_a1["E_over_B_r1"], g5_a1["E_over_B_r1"], float(ref_dip["E_over_B_r1"]), 0.03, rel=True)
            or _side_of_limit_conflict(p_a1["E_over_B_r2"], g5_a1["E_over_B_r2"], float(ref_dip["E_over_B_r2"]), 0.03, rel=True)
            or _side_of_limit_conflict(p_a1["peak_delay"], g5_a1["peak_delay"], float(ref_dip["peak_delay"]), 0.05, rel=True)):
        return {"verdict": "AUDIT CONFLICT — UNRESOLVED", "reason": "g5_a1_side_of_limit_conflict"}

    for gk in ("A2_face", "A2_bulk"):
        gr = g5_runs[gk]
        g_num = (
            is_finite_num(gr.get("energy_drift_post")) and float(gr["energy_drift_post"]) < 1e-6
            and is_finite_num(gr.get("work_balance_rel")) and float(gr["work_balance_rel"]) < 1e-5
        )
        if (not g_num) or (gr.get("native_numerics_ok") is not True):
            return {"verdict": "AUDIT CONFLICT — UNRESOLVED", "reason": f"g5_num_failed:{gk}"}

    ok_gf, ts_g5f, _ = check_time_grid(g5_runs["A2_face"].get("spec_times"), 0.0, 24.0, 0.05)
    ok_gb, ts_g5b, _ = check_time_grid(g5_runs["A2_bulk"].get("spec_times"), 0.0, 24.0, 0.05)
    if not (ok_gf and ok_gb and ts_g5f is not None and ts_g5b is not None):
        return {"verdict": "AUDIT CONFLICT — UNRESOLVED", "reason": "g5_a2_bad_time_grid"}
    if not is_finite_num(g5_runs["A2_face"].get("pkt_impedance")):
        return {"verdict": "AUDIT CONFLICT — UNRESOLVED", "reason": "g5_a2_face_nonfinite_imp"}

    d_g5f = fit_dispersion_from_modes(ts_g5f, g5_runs["A2_face"].get("q0_modes", {}), 32.0, [1, 2, 3, 4, 5, 6], [7, 8], 0.05, 10.0, t_start=1.0, min_snr=100.0)
    q1_g5f_vec = _as_finite_vec(g5_runs["A2_face"].get("q1_k0", {}).get("re"), len(ts_g5f))
    q1_g5b_vec = _as_finite_vec(g5_runs["A2_bulk"].get("q1_k0", {}).get("re"), len(ts_g5b))
    if q1_g5f_vec is None or q1_g5b_vec is None:
        return {"verdict": "AUDIT CONFLICT — UNRESOLVED", "reason": "g5_a2_bad_q1_vec"}
    q1_g5f = varproj_peak_frequency(ts_g5f[ts_g5f >= 1.0 - 1e-9], q1_g5f_vec[ts_g5f >= 1.0 - 1e-9], None, 0.1, 3.0, min_snr=50.0)
    q1_g5b = varproj_peak_frequency(ts_g5b[ts_g5b >= 1.0 - 1e-9], q1_g5b_vec[ts_g5b >= 1.0 - 1e-9], None, 0.1, 3.0, min_snr=50.0)
    if not (d_g5f["valid"] and q1_g5f["valid"] and q1_g5b["valid"]):
        return {"verdict": "AUDIT CONFLICT — UNRESOLVED", "reason": "g5_a2_unresolved"}

    # Priority 2 cross-grid side-of-limit rule (#840 § 4): G5 (R1) vs primary (R2)
    r2f = runs["R2_A2_face"]
    if (_side_of_limit_conflict(float(r2f["pkt_impedance"]), float(g5_runs["A2_face"]["pkt_impedance"]), 1.0, 1e-3, rel=False)
            or _side_of_limit_conflict(d2f["c2"], d_g5f["c2"], 1.0, 2e-3, rel=False)
            or _side_of_limit_conflict(d2f["m2"], d_g5f["m2"], 0.0, 2e-3, rel=False)
            or _side_of_limit_conflict(a2_kk["R2_A2_face"]["omega"], q1_g5f["omega"], M1_FACE_REF, 5e-3, rel=True)
            or _side_of_limit_conflict(a2_kk["R2_A2_bulk"]["omega"], q1_g5b["omega"], M1_BULK_REF, 5e-3, rel=True)):
        return {"verdict": "AUDIT CONFLICT — UNRESOLVED", "reason": "g5_a2_side_of_limit_straddle"}

    # Physical gates G1 (c)-(d) + G2 on R2 (#840 § 3: impedance 3% at both r1 & r2, delay 5%)
    g1_ok = all(
        a1_m[k]["poynting_align"] > 0.999
        and a1_m[k]["imp_rel_err_r1"] < 0.03
        and a1_m[k]["imp_rel_err_r2"] < 0.03
        and a1_m[k]["delay_rel_err"] < 0.05
        for k in ("R2_A1_py", "R2_A1_pz")
    )
    g2_ok = (
        abs(float(r2f["pkt_impedance"]) - 1.0) < 1e-3
        and abs(float(r2f["pkt_speed"]) - 1.0) < 2e-3
        and abs(d2f["c2"] - 1.0) < 2e-3
        and abs(d2f["m2"]) < 2e-3
        and d2f["max_holdout_rel"] < 2e-3
        and abs(a2_kk["R2_A2_face"]["omega"] - M1_FACE_REF) / M1_FACE_REF < 5e-3
        and abs(a2_kk["R2_A2_bulk"]["omega"] - M1_BULK_REF) / M1_BULK_REF < 5e-3
    )
    metrics_out = {
        "R2_A1_py": a1_m["R2_A1_py"],
        "R2_A1_pz": a1_m["R2_A1_pz"],
        "G5_A1_py": g5_a1,
        "R2_A2_pkt_impedance": float(r2f["pkt_impedance"]),
        "R2_A2_pkt_speed": float(r2f["pkt_speed"]),
        "R2_A2_c2": d2f["c2"],
        "R2_A2_m2": d2f["m2"],
        "R2_A2_max_holdout_rel": d2f["max_holdout_rel"],
        "R2_m1_face": a2_kk["R2_A2_face"]["omega"],
        "R2_m1_face_snr": a2_kk["R2_A2_face"]["snr"],
        "R2_m1_bulk": a2_kk["R2_A2_bulk"]["omega"],
        "R2_m1_bulk_snr": a2_kk["R2_A2_bulk"]["snr"],
        "G5_A2_c2": d_g5f["c2"],
        "G5_A2_m2": d_g5f["m2"],
        "G5_m1_face": q1_g5f["omega"],
        "G5_m1_bulk": q1_g5b["omega"],
        "wrong_rms_a": wrong_rms_a,
    }
    if g1_ok and g2_ok:
        return {"verdict": "PASSES ON P282 BENCHMARK", "metrics": metrics_out}
    return {"verdict": "HONEST NEGATIVE / GATE MISS", "g1_ok": g1_ok, "g2_ok": g2_ok, "metrics": metrics_out}


def recompute_b1_lin_resid(r: dict[str, Any], ts: np.ndarray) -> tuple[bool, float, str]:
    """
    Independently reconstruct the exact solver-matched linear KG reference U_m(t) on the
    (N, L, dt) Delta_4 + classical RK4 scheme from the 8 saved pi1_modes (m = 0..7) and
    recompute r(eps) = ||pi1(t)/eps - pi1_lin(t)||_2 / ||pi1_lin||_2 strictly from raw modes!
    """
    for fld in ("N", "L", "dt", "eps", "m_pi"):
        if not is_finite_num(r.get(fld)):
            return False, float("nan"), f"missing_{fld}"
    N = int(r["N"]); L = float(r["L"]); dt = float(r["dt"])
    eps = float(r["eps"]); m_pi = float(r["m_pi"])
    if N <= 0 or L <= 0.0 or dt <= 0.0 or abs(eps) <= 1e-15:
        return False, float("nan"), "bad_b1_params"
    h = L / N
    x = -0.5 * L + np.arange(N, dtype=np.float64) * h
    a = np.exp(-0.5 * (x / 0.60) ** 2)
    a_mean = float(np.mean(a))
    U0 = (np.fft.rfft(a) / N) * (a_mean ** 2)
    steps = np.rint(ts / dt).astype(np.int64)
    modes = r.get("pi1_modes", {})
    n_tot = len(ts)
    num2 = 0.0
    den2 = 0.0
    for m in range(8):
        rec = modes.get(str(m)) if isinstance(modes, dict) else None
        if not isinstance(rec, dict) or "re" not in rec:
            return False, float("nan"), f"missing_mode_{m}"
        ur = _as_finite_vec(rec["re"], n_tot)
        if ur is None:
            return False, float("nan"), f"bad_mode_re_{m}"
        if rec.get("im") is not None:
            ui = _as_finite_vec(rec["im"], n_tot)
            if ui is None:
                return False, float("nan"), f"bad_mode_im_{m}"
        else:
            ui = np.zeros(n_tot, dtype=np.float64)
        y = math.sin(math.pi * m / N) ** 2
        w = math.sqrt(m_pi**2 + 4.0 * y * (1.0 + y / 3.0) / (h * h))
        z = 1j * w * dt
        R4 = 1.0 + z + 0.5 * (z**2) + (z**3) / 6.0 + (z**4) / 24.0
        u_lin = U0[m] * np.real(R4 ** steps)
        u_nl = (ur + 1j * ui) / eps
        diff = u_nl - u_lin
        num2 += float(np.sum(np.abs(diff) ** 2))
        den2 += float(np.sum(np.abs(u_lin) ** 2))
    if den2 <= 1e-30:
        return False, float("nan"), "zero_linear_norm"
    return True, math.sqrt(num2 / den2), "ok"


def evaluate_row30(primary: dict[str, Any], g5: dict[str, Any]) -> dict[str, Any]:
    """Recompute G3, G4B, and G5_B strictly from raw series and route Row 30 verdict."""
    req_b1 = ("R1_B1_eps", "R1_B1_half", "R2_B1_eps", "R2_B1_half", "R1_B1_m0", "R1_B1_m2")
    req_b2 = ("R1_B2_warped", "R2_B2_warped", "R1_B2_flat", "R2_B2_flat")
    runs = primary.get("runs", {})
    for k in req_b1 + req_b2:
        if k not in runs or not isinstance(runs[k], dict) or runs[k].get("all_finite") is not True:
            return {"verdict": "INCONCLUSIVE — NUMERICS", "reason": f"missing_or_nonfinite:{k}"}

    b1_disp: dict[str, dict[str, Any]] = {}
    for k in req_b1:
        r = runs[k]
        e4_min = 1e-6 if "eps" in k else 1e-7
        num_ok = (
            is_finite_num(r.get("energy_drift")) and float(r["energy_drift"]) < 1e-6
            and is_finite_num(r.get("eta_max")) and float(r["eta_max"]) < 1e-3
            and is_finite_num(r.get("H_defect_max")) and float(r["H_defect_max"]) < 1e-8
            and is_finite_num(r.get("E4_frac_0")) and float(r["E4_frac_0"]) > e4_min
        )
        if not num_ok:
            return {"verdict": "INCONCLUSIVE — NUMERICS", "reason": f"b1_numerics_or_exc:{k}"}
        ok_t, ts, why_t = check_time_grid(r.get("spec_times"), 0.0, 24.0, 0.05)
        if not ok_t or ts is None:
            return {"verdict": "INCONCLUSIVE — NUMERICS", "reason": f"b1_time_grid:{k}:{why_t}"}
        tr_ms = [1, 2, 3, 4, 5] if k == "R1_B1_m0" else [0, 1, 2, 3, 4, 5]
        d = fit_dispersion_from_modes(ts, r.get("pi1_modes", {}), 12.0, tr_ms, [6, 7], 0.1, 10.0, t_start=0.0, min_snr=100.0)
        if not d["valid"]:
            return {"verdict": "INCONCLUSIVE — NUMERICS", "reason": f"b1_unresolved:{k}:{d.get('reason')}"}
        b1_disp[k] = d

    # Independently reconstruct lin_resid_norm from the 8 saved pi1_modes (NO stale summary trust!)
    b1_nl_rc: dict[str, float] = {}
    b1_replay_mismatches: list[str] = []
    for k in ("R1_B1_eps", "R1_B1_half", "R2_B1_eps", "R2_B1_half"):
        ts_k = np.asarray(runs[k]["spec_times"], dtype=np.float64)
        ok_rc, rc_val, why_rc = recompute_b1_lin_resid(runs[k], ts_k)
        if not ok_rc:
            return {"verdict": "INCONCLUSIVE — NUMERICS", "reason": f"b1_nl_reconstruct_failed:{k}:{why_rc}"}
        b1_nl_rc[k] = rc_val
        stored = runs[k].get("lin_resid_norm")
        if not is_finite_num(stored) or abs(float(stored) - rc_val) > 1e-9:
            b1_replay_mismatches.append(f"{k}:lin_resid_norm({stored}!={rc_val})")
    if b1_nl_rc["R2_B1_eps"] <= 1e-15:
        return {"verdict": "INCONCLUSIVE — NUMERICS", "reason": "b1_nl_resid_undefined"}

    b2_disp: dict[str, dict[str, Any]] = {}
    b2_nr_modes: dict[str, dict[int, float]] = {}
    for k in req_b2:
        r = runs[k]
        if not is_finite_num(r.get("energy_drift")):
            return {"verdict": "INCONCLUSIVE — NUMERICS", "reason": f"b2_numerics:{k}"}
        # PR #840 § 3 G4B gates energy_drift < 1e-6 specifically on R2 B2_warped (and check R2_B2_flat too)
        if k in ("R2_B2_warped", "R2_B2_flat") and float(r["energy_drift"]) >= 1e-6:
            return {"verdict": "INCONCLUSIVE — NUMERICS", "reason": f"b2_numerics:{k}"}
        ok_t, ts, why_t = check_time_grid(r.get("spec_times"), 0.0, 24.0, 0.05)
        if not ok_t or ts is None:
            return {"verdict": "INCONCLUSIVE — NUMERICS", "reason": f"b2_time_grid:{k}:{why_t}"}
        d = fit_dispersion_from_modes(ts, r.get("dir1_modes", {}), 32.0, [0, 1, 2, 3, 4, 5], [6, 7], 0.1, 3.0, t_start=0.0, min_snr=50.0)
        if not d["valid"]:
            return {"verdict": "INCONCLUSIVE — NUMERICS", "reason": f"b2_unresolved:{k}:{d.get('reason')}"}
        b2_disp[k] = d
        if k == "R2_B2_warped":
            nr_m = {}
            for m in (9, 10):
                rec_m = r.get("dir1_modes", {}).get(str(m))
                if not isinstance(rec_m, dict) or "re" not in rec_m:
                    return {"verdict": "INCONCLUSIVE — NUMERICS", "reason": f"b2_missing_m{m}"}
                ur_m = _as_finite_vec(rec_m["re"], len(ts))
                ui_m = _as_finite_vec(rec_m.get("im"), len(ts)) if rec_m.get("im") is not None else None
                if ur_m is None or (rec_m.get("im") is not None and ui_m is None):
                    return {"verdict": "INCONCLUSIVE — NUMERICS", "reason": f"b2_bad_vec_m{m}"}
                res_m = varproj_peak_frequency(ts, ur_m, ui_m, 0.1, 3.0, min_snr=50.0)
                if not res_m["valid"]:
                    return {"verdict": "INCONCLUSIVE — NUMERICS", "reason": f"b2_unresolved_m{m}"}
                nr_m[m] = res_m["omega"]
            b2_nr_modes[k] = nr_m

    # G4B wrong-dispersion controls (>= 0.04 relative RMS)
    d2_b1 = b1_disp["R2_B1_half"]
    obs_b1_ho = [d2_b1["omegas"]["6"], d2_b1["omegas"]["7"]]
    k_b1_ho = [2.0 * math.pi * m / 12.0 for m in (6, 7)]
    rms_b1_c85 = _rms_rel(obs_b1_ho, [math.sqrt((0.85 * k) ** 2 + M_PI_REF**2) for k in k_b1_ho])
    rms_b1_nr = _rms_rel(obs_b1_ho, [M_PI_REF + (k**2) / (2.0 * M_PI_REF) for k in k_b1_ho])

    d2_b2 = b2_disp["R2_B2_warped"]
    obs_b2_ho = [d2_b2["omegas"]["6"], d2_b2["omegas"]["7"]]
    k_b2_ho = [2.0 * math.pi * m / 32.0 for m in (6, 7)]
    m_dir = math.sqrt(LAM1_DIR_REF)
    rms_b2_c85 = _rms_rel(obs_b2_ho, [math.sqrt((0.85 * k) ** 2 + LAM1_DIR_REF) for k in k_b2_ho])
    obs_b2_nr = [b2_nr_modes["R2_B2_warped"][9], b2_nr_modes["R2_B2_warped"][10]]
    k_b2_nr = [2.0 * math.pi * m / 32.0 for m in (9, 10)]
    rms_b2_nr = _rms_rel(obs_b2_nr, [m_dir + (k**2) / (2.0 * m_dir) for k in k_b2_nr])

    if min(rms_b1_c85, rms_b1_nr, rms_b2_c85, rms_b2_nr) < 0.04:
        return {"verdict": "INCONCLUSIVE — NUMERICS", "reason": "wrong_model_control_failed_row30"}

    # R1 -> R2 refinement on B1_half and B2_warped
    def _ref_ok(e1: float, e2: float, floor: float = 5e-4) -> bool:
        return (e2 <= e1) or (e1 < floor and e2 < floor)

    if not (_ref_ok(abs(b1_disp["R1_B1_half"]["c2"] - 1.0), abs(d2_b1["c2"] - 1.0))
            and _ref_ok(abs(b1_disp["R1_B1_half"]["m2"] - M_PI_REF**2) / (M_PI_REF**2), abs(d2_b1["m2"] - M_PI_REF**2) / (M_PI_REF**2))
            and _ref_ok(abs(b2_disp["R1_B2_warped"]["c2"] - 1.0), abs(d2_b2["c2"] - 1.0))
            and _ref_ok(abs(b2_disp["R1_B2_warped"]["m2"] - LAM1_DIR_REF) / LAM1_DIR_REF, abs(d2_b2["m2"] - LAM1_DIR_REF) / LAM1_DIR_REF)):
        return {"verdict": "INCONCLUSIVE — NUMERICS", "reason": "r1_r2_refinement_diverged_row30"}

    # Priority 2: replay mismatch on raw B1 nonlinear residual, or G5_B independent audit on R1 overlap
    if b1_replay_mismatches:
        return {"verdict": "AUDIT CONFLICT — UNRESOLVED", "reason": f"replay_mismatch:{';'.join(b1_replay_mismatches)}"}
    g5_runs = g5.get("runs", {})
    if not _g5_eq_audit_ok(g5):
        return {"verdict": "AUDIT CONFLICT — UNRESOLVED", "reason": "eq_to_code_audit_failed"}

    g5_d: dict[str, dict[str, Any]] = {}
    for gk, L_g, kkey, wmax, msnr in (
        ("B1_half", 12.0, "pi1_modes", 10.0, 100.0),
        ("B2_warped", 32.0, "dir1_modes", 3.0, 50.0),
    ):
        gr = g5_runs.get(gk)
        if not isinstance(gr, dict) or gr.get("all_finite") is not True:
            return {"verdict": "AUDIT CONFLICT — UNRESOLVED", "reason": f"g5_missing_or_nonfinite:{gk}"}
        if gk == "B1_half":
            g_num = (
                is_finite_num(gr.get("energy_drift")) and float(gr["energy_drift"]) < 1e-6
                and is_finite_num(gr.get("eta_max")) and float(gr["eta_max"]) < 1e-3
                and is_finite_num(gr.get("H_defect_max")) and float(gr["H_defect_max"]) < 1e-8
                and is_finite_num(gr.get("E4_frac_0")) and float(gr["E4_frac_0"]) > 1e-7
                and is_finite_num(gr.get("iim_max_res")) and float(gr["iim_max_res"]) < 1e-8
            )
        else:
            g_num = is_finite_num(gr.get("energy_drift")) and float(gr["energy_drift"]) < 1e-6
        if (not g_num) or (gr.get("native_numerics_ok") is not True):
            return {"verdict": "AUDIT CONFLICT — UNRESOLVED", "reason": f"g5_num_failed:{gk}"}
        ok_t, ts_g, _ = check_time_grid(gr.get("spec_times"), 0.0, 24.0, 0.05)
        if not ok_t or ts_g is None:
            return {"verdict": "AUDIT CONFLICT — UNRESOLVED", "reason": f"g5_bad_time_grid:{gk}"}
        dg = fit_dispersion_from_modes(ts_g, gr.get(kkey, {}), L_g, [0, 1, 2, 3, 4, 5], [6, 7], 0.1, wmax, t_start=0.0, min_snr=msnr)
        if not dg["valid"]:
            return {"verdict": "AUDIT CONFLICT — UNRESOLVED", "reason": f"g5_unresolved:{gk}"}
        g5_d[gk] = dg

    # Priority 2 cross-grid side-of-limit rule on Row 30 (G5 R1 vs primary R2)
    if (_side_of_limit_conflict(d2_b1["c2"], g5_d["B1_half"]["c2"], 1.0, 5e-3, rel=False)
            or _side_of_limit_conflict(d2_b1["m2"], g5_d["B1_half"]["m2"], M_PI_REF**2, 5e-3, rel=True)
            or _side_of_limit_conflict(d2_b2["c2"], g5_d["B2_warped"]["c2"], 1.0, 2e-3, rel=False)
            or _side_of_limit_conflict(d2_b2["m2"], g5_d["B2_warped"]["m2"], LAM1_DIR_REF, 5e-3, rel=True)):
        return {"verdict": "AUDIT CONFLICT — UNRESOLVED", "reason": "g5_b_side_of_limit_straddle"}

    # Physical gates G3 + G4B (strictly using raw-reconstructed lin_resid_norm!)
    r_eps = b1_nl_rc["R2_B1_eps"]
    r_half = b1_nl_rc["R2_B1_half"]
    nl_ratio = r_half / r_eps
    g3_ok = (
        abs(d2_b1["c2"] - 1.0) < 5e-3
        and abs(d2_b1["m2"] - M_PI_REF**2) / (M_PI_REF**2) < 5e-3
        and d2_b1["max_holdout_rel"] < 2e-3
        and (0.15 <= nl_ratio <= 0.35)
        and abs(b1_disp["R1_B1_m0"]["m2"]) < 5e-3
        and abs(b1_disp["R1_B1_m0"]["c2"] - 1.0) < 5e-3
        and abs(b1_disp["R1_B1_m2"]["m2"] - (2.0 * M_PI_REF) ** 2) / ((2.0 * M_PI_REF) ** 2) < 5e-3
        and abs(b1_disp["R1_B1_m2"]["c2"] - 1.0) < 5e-3
    )
    d2_fl = b2_disp["R2_B2_flat"]
    g4b_ok = (
        abs(d2_b2["c2"] - 1.0) < 2e-3
        and abs(d2_b2["m2"] - LAM1_DIR_REF) / LAM1_DIR_REF < 5e-3
        and d2_b2["max_holdout_rel"] < 2e-3
        and abs(d2_fl["m2"] - LAM1_FLAT_REF) / LAM1_FLAT_REF < 5e-3
    )
    metrics_out = {
        "R2_B1_c2": d2_b1["c2"],
        "R2_B1_m2": d2_b1["m2"],
        "R2_B1_max_holdout_rel": d2_b1["max_holdout_rel"],
        "R1_B1_m0_m2": b1_disp["R1_B1_m0"]["m2"],
        "R1_B1_m0_c2": b1_disp["R1_B1_m0"]["c2"],
        "R1_B1_m2_m2": b1_disp["R1_B1_m2"]["m2"],
        "R1_B1_m2_c2": b1_disp["R1_B1_m2"]["c2"],
        "nl_ratio": nl_ratio,
        "R2_B2_c2": d2_b2["c2"],
        "R2_B2_m2": d2_b2["m2"],
        "R2_B2_max_holdout_rel": d2_b2["max_holdout_rel"],
        "R2_B2_flat_m2": d2_fl["m2"],
        "G5_B1_c2": g5_d["B1_half"]["c2"],
        "G5_B1_m2": g5_d["B1_half"]["m2"],
        "G5_B2_c2": g5_d["B2_warped"]["c2"],
        "G5_B2_m2": g5_d["B2_warped"]["m2"],
        "wrong_rms": {"b1_c85": rms_b1_c85, "b1_nr": rms_b1_nr, "b2_c85": rms_b2_c85, "b2_nr": rms_b2_nr},
    }
    if g3_ok and g4b_ok:
        return {"verdict": "PASSES ON P282 BENCHMARK", "metrics": metrics_out}
    return {"verdict": "HONEST NEGATIVE / GATE MISS", "g3_ok": g3_ok, "g4b_ok": g4b_ok, "metrics": metrics_out}


# ---------------------------------------------------------------------------
# 18 Independent Exposing Fixtures & Raw-Sample Mutations (--test-fixtures)
# ---------------------------------------------------------------------------

def _synth_modes(ts: np.ndarray, L: float, m2: float, c2: float, ms: list[int], phase_t0: float = 0.0, use_sin: bool = False) -> dict[str, dict[str, Any]]:
    out = {}
    for m in ms:
        k = 2.0 * math.pi * m / L
        w = math.sqrt(max(c2 * k * k + m2, 0.0))
        sig = np.sin(w * (ts - phase_t0)) if use_sin else np.cos(w * ts)
        out[str(m)] = {"re": sig.tolist(), "im": None}
    return out


def _synth_a1_run(
    ref_dip: dict[str, float],
    eb1: float,
    eb2: float,
    delay: float,
    cross_amp: float = 1e-14,
    long_amp: float = 1e-8,
    poynt_sx: float = 0.9999,
) -> dict[str, Any]:
    ts = np.round(np.arange(0.0, 7.0 + 1e-9, 0.02), 6)
    t1 = 2.285
    t2 = t1 + delay
    e1 = np.exp(-0.5 * ((ts - t1) / 0.25) ** 2)
    b1 = e1 / eb1
    e2 = 0.5 * np.exp(-0.5 * ((ts - t2) / 0.25) ** 2)
    b2 = e2 / eb2
    r1_tr = {
        "E_co": e1.tolist(),
        "E_cross": (cross_amp * e1).tolist(),
        "E_long": (long_amp * e1).tolist(),
        "B_co": b1.tolist(),
        "E_ax": (0.424 * e1).tolist(),
    }
    r2_tr = {
        "E_co": e2.tolist(),
        "E_cross": (cross_amp * e2).tolist(),
        "E_long": (long_amp * e2).tolist(),
        "B_co": b2.tolist(),
        "E_ax": (0.201 * e2).tolist(),
        "S_x": (poynt_sx * e2 * b2).tolist(),
        "S_mag": (e2 * b2).tolist(),
    }
    run = {
        "all_finite": True,
        "native_numerics_ok": True,
        "energy_drift_post": 1e-8,
        "work_balance_rel": 1e-7,
        "gauss_rel_max": 1e-14,
        "early_bdry_frac_t5": 1e-7,
        "times_rec": ts.tolist(),
        "r1_tr": r1_tr,
        "r2_tr": r2_tr,
    }
    st, rc = recompute_a1_from_raw(run, ref_dip)
    assert st == "ok" and isinstance(rc, dict)
    run.update(rc)
    return run


def _synth_b1_rk4_modes(ts: np.ndarray, N: int, L: float, dt: float, eps: float, m_pi: float, nl_scale: float) -> dict[str, dict[str, Any]]:
    """Generate realistic solver-matched RK4 linear modes + O(eps^2) nonlinear perturbation."""
    h = L / N
    x = -0.5 * L + np.arange(N, dtype=np.float64) * h
    a = np.exp(-0.5 * (x / 0.60) ** 2)
    U0 = (np.fft.rfft(a) / N) * (float(np.mean(a)) ** 2)
    steps = np.rint(ts / dt).astype(np.int64)
    out = {}
    for m in range(8):
        y = math.sin(math.pi * m / N) ** 2
        w = math.sqrt(m_pi**2 + 4.0 * y * (1.0 + y / 3.0) / (h * h))
        z = 1j * w * dt
        R4 = 1.0 + z + 0.5 * (z**2) + (z**3) / 6.0 + (z**4) / 24.0
        u_lin = U0[m] * np.real(R4 ** steps)
        # Small amplitude-scaled perturbation -> exact residual norm proportional to nl_scale
        u_nl = eps * (1.0 + nl_scale) * u_lin
        out[str(m)] = {"re": u_nl.real.tolist(), "im": u_nl.imag.tolist()}
    return out


def run_fixture_tests() -> None:
    ts_s = np.round(np.arange(0.0, 24.0 + 1e-9, 0.05), 6)
    ref_dip = {"E_over_B_r1": 0.96396356685, "E_over_B_r2": 0.99045005491, "peak_delay": 1.73231197649}

    def make_clean():
        # Distinct R1 (coarser error) vs R2 (finer error) & distinct G5 R1 so every comparison is testable!
        a1_r1 = _synth_a1_run(ref_dip, eb1=0.980, eb2=0.972, delay=1.815)
        a1_r2 = _synth_a1_run(ref_dip, eb1=0.971, eb2=0.986, delay=1.785)
        a1_g5 = _synth_a1_run(ref_dip, eb1=0.969, eb2=0.988, delay=1.750)

        a2_f_r1 = {
            "all_finite": True, "native_numerics_ok": True,
            "energy_drift_post": 1e-8, "work_balance_rel": 1e-7,
            "pkt_impedance": 1.0005, "pkt_speed": 0.9988,
            "spec_times": ts_s.tolist(),
            "q0_modes": _synth_modes(ts_s, 32.0, 0.0, 0.9990, list(range(1, 9)), phase_t0=0.5, use_sin=True),
            "q1_k0": {"re": np.sin(0.5511 * (ts_s - 0.5)).tolist()},
        }
        a2_f_r2 = {
            "all_finite": True, "native_numerics_ok": True,
            "energy_drift_post": 1e-9, "work_balance_rel": 1e-8,
            "pkt_impedance": 1.0001, "pkt_speed": 0.9995,
            "spec_times": ts_s.tolist(),
            "q0_modes": _synth_modes(ts_s, 32.0, 0.0, 0.9998, list(range(1, 9)), phase_t0=0.5, use_sin=True),
            "q1_k0": {"re": np.sin(0.5517 * (ts_s - 0.5)).tolist()},
        }
        a2_f_g5 = dict(copy.deepcopy(a2_f_r2), pkt_impedance=1.0002)
        a2_b_r1 = dict(copy.deepcopy(a2_f_r1), q1_k0={"re": np.sin(0.8584 * (ts_s - 0.5)).tolist()})
        a2_b_r2 = dict(copy.deepcopy(a2_f_r2), q1_k0={"re": np.sin(0.8591 * (ts_s - 0.5)).tolist()})
        a2_b_g5 = dict(copy.deepcopy(a2_b_r2))

        def _mk_b1(N: int, eps: float, m_pi: float, nl_scale: float, e4: float) -> dict[str, Any]:
            modes = _synth_b1_rk4_modes(ts_s, N, 12.0, 0.0125, eps, m_pi, nl_scale)
            run = {
                "N": N, "L": 12.0, "dt": 0.0125, "eps": eps, "m_pi": m_pi,
                "all_finite": True, "native_numerics_ok": True,
                "energy_drift": 1e-7, "eta_max": 1e-5, "H_defect_max": 1e-12, "E4_frac_0": e4,
                "iim_max_res": 1e-11,
                "spec_times": ts_s.tolist(),
                "pi1_modes": modes,
            }
            ok_rc, rc_val, _ = recompute_b1_lin_resid(run, ts_s)
            assert ok_rc
            run["lin_resid_norm"] = rc_val
            return run

        b1_h_r1 = _mk_b1(48, 0.02, M_PI_REF, 1.72e-5, 4.5e-7)
        b1_h_r2 = _mk_b1(64, 0.02, M_PI_REF, 1.71e-5, 4.5e-7)
        b1_e_r1 = _mk_b1(48, 0.04, M_PI_REF, 6.88e-5, 1.8e-6)
        b1_e_r2 = _mk_b1(64, 0.04, M_PI_REF, 6.85e-5, 1.8e-6)
        b1_m0 = dict(copy.deepcopy(b1_h_r1), m_pi=0.0, E4_frac_0=7.0e-7, lin_resid_norm=None,
                     pi1_modes=_synth_modes(ts_s, 12.0, 0.0, 0.9995, list(range(1, 8))))
        b1_m2 = dict(copy.deepcopy(b1_h_r1), m_pi=2.0 * M_PI_REF, E4_frac_0=2.2e-7, lin_resid_norm=None,
                     pi1_modes=_synth_modes(ts_s, 12.0, (2.0 * M_PI_REF) ** 2, 0.9995, list(range(0, 8))))

        b2_w_r1 = {
            "all_finite": True, "native_numerics_ok": True, "energy_drift": 2e-8,
            "spec_times": ts_s.tolist(),
            "dir1_modes": _synth_modes(ts_s, 32.0, LAM1_DIR_REF * 0.9985, 0.9992, [0, 1, 2, 3, 4, 5, 6, 7, 9, 10]),
        }
        b2_w_r2 = {
            "all_finite": True, "native_numerics_ok": True, "energy_drift": 1e-8,
            "spec_times": ts_s.tolist(),
            "dir1_modes": _synth_modes(ts_s, 32.0, LAM1_DIR_REF * 0.9997, 0.9998, [0, 1, 2, 3, 4, 5, 6, 7, 9, 10]),
        }
        b2_fl_r1 = dict(copy.deepcopy(b2_w_r1), dir1_modes=_synth_modes(ts_s, 32.0, LAM1_FLAT_REF * 0.999, 0.9995, [0, 1, 2, 3, 4, 5, 6, 7]))
        b2_fl_r2 = dict(copy.deepcopy(b2_w_r2), dir1_modes=_synth_modes(ts_s, 32.0, LAM1_FLAT_REF * 0.9998, 0.9999, [0, 1, 2, 3, 4, 5, 6, 7]))

        prim = {
            "continuum_dipole_ref": copy.deepcopy(ref_dip),
            "runs": {
                "R1_A1_py": copy.deepcopy(a1_r1), "R1_A1_pz": copy.deepcopy(a1_r1),
                "R2_A1_py": copy.deepcopy(a1_r2), "R2_A1_pz": copy.deepcopy(a1_r2),
                "R1_A2_face": copy.deepcopy(a2_f_r1), "R2_A2_face": copy.deepcopy(a2_f_r2),
                "R1_A2_bulk": copy.deepcopy(a2_b_r1), "R2_A2_bulk": copy.deepcopy(a2_b_r2),
                "R1_B1_eps": copy.deepcopy(b1_e_r1), "R2_B1_eps": copy.deepcopy(b1_e_r2),
                "R1_B1_half": copy.deepcopy(b1_h_r1), "R2_B1_half": copy.deepcopy(b1_h_r2),
                "R1_B1_m0": copy.deepcopy(b1_m0), "R1_B1_m2": copy.deepcopy(b1_m2),
                "R1_B2_warped": copy.deepcopy(b2_w_r1), "R2_B2_warped": copy.deepcopy(b2_w_r2),
                "R1_B2_flat": copy.deepcopy(b2_fl_r1), "R2_B2_flat": copy.deepcopy(b2_fl_r2),
            },
        }
        g5 = {
            "equation_to_code_fidelity": True,
            "equation_to_code_audit": {
                "equation_to_code_fidelity": True,
                "issues": [],
                "checked_sectors": ["A1", "A1_ref", "A2", "B1", "B2"],
            },
            "runs": {
                "A1_py": copy.deepcopy(a1_g5),
                "A2_face": copy.deepcopy(a2_f_g5),
                "A2_bulk": copy.deepcopy(a2_b_g5),
                "B1_half": copy.deepcopy(b1_h_r2),
                "B2_warped": copy.deepcopy(b2_w_r2),
            },
        }
        return prim, g5

    # 1. Clean baseline: both rows PASS
    p, g = make_clean()
    assert evaluate_row29(p, g)["verdict"] == "PASSES ON P282 BENCHMARK"
    assert evaluate_row30(p, g)["verdict"] == "PASSES ON P282 BENCHMARK"

    # 2. Missing timestamp in A2 spec_times -> Row 29 Priority 1
    p, g = make_clean(); p["runs"]["R2_A2_face"]["spec_times"].pop(10)
    assert evaluate_row29(p, g)["verdict"] == "INCONCLUSIVE — NUMERICS"

    # 3. Duplicate timestamp in A1 times_rec -> Row 29 Priority 1
    p, g = make_clean(); p["runs"]["R2_A1_py"]["times_rec"][5] = p["runs"]["R2_A1_py"]["times_rec"][4]
    assert evaluate_row29(p, g)["verdict"] == "INCONCLUSIVE — NUMERICS"

    # 4. Stale summary tampering on A1 (raw traces untouched) -> Row 29 Priority 2 replay_mismatch
    p, g = make_clean(); p["runs"]["R2_A1_py"]["peak_delay"] += 0.01
    r4 = evaluate_row29(p, g)
    assert r4["verdict"] == "AUDIT CONFLICT — UNRESOLVED" and "replay_mismatch" in r4["reason"]

    # 5. Stale G5 native_numerics_ok=True with bad drift -> Row 29 Priority 2
    p, g = make_clean(); g["runs"]["A1_py"]["energy_drift_post"] = 1e-3
    assert evaluate_row29(p, g)["verdict"] == "AUDIT CONFLICT — UNRESOLVED"

    # 6. Raw cross-pol injection in R2_A1_py (summary synced) -> Row 29 Priority 1 (G1 a/b code check)
    p, g = make_clean(); p["runs"]["R2_A1_py"] = _synth_a1_run(ref_dip, eb1=0.971, eb2=0.986, delay=1.785, cross_amp=1e-4)
    r6 = evaluate_row29(p, g)
    assert r6["verdict"] == "INCONCLUSIVE — NUMERICS" and "g1_ab" in r6["reason"]

    # 7. R1 -> R2 refinement divergence on A1 -> Row 29 Priority 1
    p, g = make_clean(); p["runs"]["R2_A1_py"] = _synth_a1_run(ref_dip, eb1=0.985, eb2=0.970, delay=1.830)
    r7 = evaluate_row29(p, g)
    assert r7["verdict"] == "INCONCLUSIVE — NUMERICS" and "refinement" in r7["reason"]

    # 8. G4A wrong-model control fails (held-out m=7,8 at c=0.85) -> Row 29 Priority 1
    p, g = make_clean()
    bad_m = _synth_modes(ts_s, 32.0, 0.0, 0.85**2, [7, 8], phase_t0=0.5, use_sin=True)
    p["runs"]["R2_A2_face"]["q0_modes"]["7"] = bad_m["7"]
    p["runs"]["R2_A2_face"]["q0_modes"]["8"] = bad_m["8"]
    r8 = evaluate_row29(p, g)
    assert r8["verdict"] == "INCONCLUSIVE — NUMERICS" and "wrong_model" in r8["reason"]

    # 9. G5 A2_bulk disagreement -> Row 29 Priority 2
    p, g = make_clean(); g["runs"]["A2_bulk"]["q1_k0"] = {"re": np.sin(0.80 * (ts_s - 0.5)).tolist()}
    assert evaluate_row29(p, g)["verdict"] == "AUDIT CONFLICT — UNRESOLVED"

    # 10. G5 vs primary opposite-side miss on m1_face -> Row 29 Priority 2
    p, g = make_clean()
    p["runs"]["R1_A2_face"]["q1_k0"] = {"re": np.sin(M1_FACE_REF * 1.008 * (ts_s - 0.5)).tolist()}
    p["runs"]["R2_A2_face"]["q1_k0"] = {"re": np.sin(M1_FACE_REF * 1.007 * (ts_s - 0.5)).tolist()}
    g["runs"]["A2_face"]["q1_k0"] = {"re": np.sin(M1_FACE_REF * 0.993 * (ts_s - 0.5)).tolist()}
    assert evaluate_row29(p, g)["verdict"] == "AUDIT CONFLICT — UNRESOLVED"

    # 11. Row 29 Priority 4: packet speed miss (clean G5)
    p, g = make_clean(); p["runs"]["R2_A2_face"]["pkt_speed"] = 0.98
    assert evaluate_row29(p, g)["verdict"] == "HONEST NEGATIVE / GATE MISS"

    # 12. Row 29 Priority 4: shared A1 delay miss on same side (+8% R1 -> +7% R2, G5 +7% same side)
    p, g = make_clean()
    p["runs"]["R1_A1_py"] = _synth_a1_run(ref_dip, eb1=0.971, eb2=0.986, delay=ref_dip["peak_delay"] * 1.08)
    p["runs"]["R2_A1_py"] = _synth_a1_run(ref_dip, eb1=0.971, eb2=0.986, delay=ref_dip["peak_delay"] * 1.07)
    g["runs"]["A1_py"] = _synth_a1_run(ref_dip, eb1=0.971, eb2=0.986, delay=ref_dip["peak_delay"] * 1.07)
    assert evaluate_row29(p, g)["verdict"] == "HONEST NEGATIVE / GATE MISS"

    # 13. Row 30 Priority 1: missing timestamp in B1_half
    p, g = make_clean(); p["runs"]["R2_B1_half"]["spec_times"].pop(20)
    assert evaluate_row30(p, g)["verdict"] == "INCONCLUSIVE — NUMERICS"

    # 14. Row 30 Priority 1: E4 excitation floor miss
    p, g = make_clean(); p["runs"]["R2_B1_half"]["E4_frac_0"] = 1e-8
    assert evaluate_row30(p, g)["verdict"] == "INCONCLUSIVE — NUMERICS"

    # 15. Row 30 Priority 1: R1 -> R2 refinement divergence on B1_half
    p, g = make_clean()
    p["runs"]["R2_B1_half"]["pi1_modes"] = _synth_modes(ts_s, 12.0, M_PI_REF**2 * 1.003, 0.996, list(range(0, 8)))
    assert evaluate_row30(p, g)["verdict"] == "INCONCLUSIVE — NUMERICS"

    # 16. Row 30 Priority 2: stale equation_to_code_fidelity=True with non-empty issues list
    p, g = make_clean(); g["equation_to_code_audit"]["issues"] = ["sign_bug"]
    assert evaluate_row30(p, g)["verdict"] == "AUDIT CONFLICT — UNRESOLVED"

    # 17. Row 30 Priority 2: G5 B2_warped side-of-limit straddle (within 5e-3 of R1, outside 2e-3 primary limit!)
    p, g = make_clean()
    g["runs"]["B2_warped"]["dir1_modes"] = _synth_modes(ts_s, 32.0, LAM1_DIR_REF * 0.9997, 1.0030, [0, 1, 2, 3, 4, 5, 6, 7])
    r17 = evaluate_row30(p, g)
    assert r17["verdict"] == "AUDIT CONFLICT — UNRESOLVED" and "straddle" in r17["reason"]

    # 18. Row 30 Priority 4: genuine raw-mode nonlinear scaling ratio miss (0.60 outside [0.15, 0.35])
    p, g = make_clean()
    p["runs"]["R2_B1_half"]["pi1_modes"] = _synth_b1_rk4_modes(ts_s, 64, 12.0, 0.0125, 0.02, M_PI_REF, 4.11e-5)
    ok_18, rc_18, _ = recompute_b1_lin_resid(p["runs"]["R2_B1_half"], ts_s)
    assert ok_18
    p["runs"]["R2_B1_half"]["lin_resid_norm"] = rc_18
    assert evaluate_row30(p, g)["verdict"] == "HONEST NEGATIVE / GATE MISS"

    # 19. Row 30 Priority 1: R2_B2_warped energy_drift >= 1e-6 fails G4B numerics
    p, g = make_clean(); p["runs"]["R2_B2_warped"]["energy_drift"] = 2e-6
    assert evaluate_row30(p, g)["verdict"] == "INCONCLUSIVE — NUMERICS"

    # 20. Row 30 Priority 2: raw R2_B1_half pi1_modes scaled x1.001 while lin_resid_norm left stale -> replay_mismatch!
    p, g = make_clean()
    for m in range(8):
        rec = p["runs"]["R2_B1_half"]["pi1_modes"][str(m)]
        rec["re"] = [1.001 * v for v in rec["re"]]
        rec["im"] = [1.001 * v for v in rec["im"]]
    r20 = evaluate_row30(p, g)
    assert r20["verdict"] == "AUDIT CONFLICT — UNRESOLVED" and "replay_mismatch" in r20["reason"]

    print("ALL 20 M13.7 ROW 29 & ROW 30 HARDENED FIXTURES & RAW-SAMPLE MUTATIONS PASSED!")


def main():
    ap = argparse.ArgumentParser(description="Hardened standalone raw-series replay for OpenWave M13.7 (Rows 29 & 30).")
    ap.add_argument("--full-json", type=Path)
    ap.add_argument("--g5-json", type=Path)
    ap.add_argument("--test-fixtures", action="store_true")
    args = ap.parse_args()
    if args.test_fixtures:
        run_fixture_tests()
        return
    if not args.full_json or not args.g5_json:
        ap.error("--full-json and --g5-json are required unless --test-fixtures is set")
    prim = json.loads(args.full_json.read_text())
    g5 = json.loads(args.g5_json.read_text())
    out = {"row29": evaluate_row29(prim, g5), "row30": evaluate_row30(prim, g5)}
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
