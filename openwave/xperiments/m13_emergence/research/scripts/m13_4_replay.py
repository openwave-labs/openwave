#!/usr/bin/env python3
"""
M13.4 Raw-Series Hardened Replay & Exposing Mutation Suite (Row 8 on pinned v0.2.1 P282).

Implements the exact pre-registered gates G1-G6, R_gentle, per-run classification, and
5-priority verdict precedence table of m13_4_task_details.md INCLUDING all #835 review
wording updates (§§ 2-4):
  - Tukey window (alpha=0.2) on [1.5, 10.0]
  - Pre-contact Gauss before d_meas first falls below 0.80 (3.5 r_0)
  - Linearly interpolated t_ann (later of last downward crossings of 0.5 by B_+ and |B_-|)
  - Explicit C_rebound seed limits and clearance at first sample where d_meas > d_meas(0) + 0.10
  - d_meas(t) from |B^0| half-space centroids; |B^0| lump finder on seed and [4.5, 6.0] on every arm
  - Charge balance |(B_left(0) - B_left(T)) - (F_mid + F_seam)| <= 0.25 (miss -> INVALID_NUMERICS)
  - Conditional G3/G4/G6 event comparisons; adaptive dt-halving horizon; G6(b) 60% agreement;
    A_gentle non-blocking & struck from G6/Priority 2; Priority 3 covers any G5 miss on valid C_rebound
  - t_pulse = peak outward commutator flux after d_meas < 0.80; unsigned E_4 divided by W2_pos;
    ledger unit test limit 1e-8.

Includes --test-fixtures verifying all 12 synthetic verdict fixtures & exposing raw-sample mutations.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
from typing import Any

R0_REF = 0.22790543003659547


def is_finite_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def check_series_timestamps(series: list[dict[str, Any]], T_exp: float) -> tuple[bool, str]:
    if not series or len(series) < 2:
        return False, "empty_series"
    ts = [s.get("t") for s in series]
    if not all(is_finite_num(t) for t in ts):
        return False, "nonfinite_time"
    if abs(float(ts[0]) - 0.0) > 1e-6:
        return False, "t0_mismatch"
    if abs(float(ts[-1]) - T_exp) > 1e-3:
        return False, f"T_mismatch({ts[-1]} vs {T_exp})"
    for i in range(1, len(ts)):
        if float(ts[i]) <= float(ts[i - 1]) + 1e-9:
            return False, "duplicate_or_nonmonotone_time"
    return True, "ok"


def _last_downward_crossing_linear(ts: list[float], vals: list[float], thresh: float = 0.5) -> float | None:
    """Linearly interpolated last downward crossing of thresh (vals[-1] must be < thresh)."""
    if not vals or vals[-1] >= thresh:
        return None
    # Walk backward from end to find last index i with vals[i] >= thresh
    for i in range(len(vals) - 2, -1, -1):
        if vals[i] >= thresh:
            v0, v1 = vals[i], vals[i + 1]
            t0, t1 = ts[i], ts[i + 1]
            if abs(v1 - v0) < 1e-15:
                return t1
            frac = (thresh - v0) / (v1 - v0)
            return t0 + frac * (t1 - t0)
    return None  # already < thresh at t = 0


def find_sustained_t_ann_linear(series: list[dict[str, Any]], thresh: float = 0.5) -> float | None:
    """Later of the linearly interpolated last downward crossings of 0.5 by B_+ and |B_-| (#835 § 2)."""
    ts = [float(s["t"]) for s in series]
    bps = [float(s["B_plus"]) for s in series]
    bms = [abs(float(s["B_minus"])) for s in series]
    tp = _last_downward_crossing_linear(ts, bps, thresh)
    tm = _last_downward_crossing_linear(ts, bms, thresh)
    if tp is None or tm is None:
        return None
    return max(tp, tm)


def first_time_below(series: list[dict[str, Any]], key: str, thresh: float) -> float | None:
    for s in series:
        v = s.get(key)
        if is_finite_num(v) and float(v) < thresh:
            return float(s["t"])
    return None


def pulse_peak_time_after_contact(series: list[dict[str, Any]], key: str, t_contact: float | None) -> float | None:
    """Time of largest outward commutator flux rate after d_meas first falls below 0.80 (#835 § 4.3)."""
    if t_contact is None:
        return None
    best_rate = -1.0
    best_t = None
    for i in range(1, len(series)):
        t0, t1 = float(series[i - 1]["t"]), float(series[i]["t"])
        if t1 < t_contact - 1e-9:
            continue
        v0, v1 = series[i - 1].get(key), series[i].get(key)
        if not (is_finite_num(v0) and is_finite_num(v1)):
            continue
        rate = (float(v1) - float(v0)) / (t1 - t0)
        if rate > best_rate:
            best_rate = rate
            best_t = 0.5 * (t0 + t1)
    return best_t if best_rate > 0.0 else None


def classify_single_run(rec: dict[str, Any], role: str) -> dict[str, Any]:
    """Deterministically classify one raw run record into one of the 5 pre-registered states (#835 §§ 2-4)."""
    T_exp = 6.0 if role == "control" else 10.0
    series = rec.get("series", [])
    ts_ok, ts_msg = check_series_timestamps(series, T_exp)
    if not ts_ok or not rec.get("all_finite", False):
        return {"classification": "INVALID_NUMERICS", "reason": f"timestamps_or_finite:{ts_msg}"}

    req_keys = ("H", "E_abs", "ledger_rel", "E_chi1", "E_chi2", "W1_comm", "W2_comm", "W2_pos", "W2_e4abs",
                "s1_mismatch", "s2_mismatch", "B_tot", "B_plus", "B_minus", "B_left", "F_mid", "F_seam",
                "min_phi0", "min_phi0_r_ge_1", "eta_max", "pre_norm_max", "pre_tang_max",
                "gauss_core_rel_0", "gauss_full_rel_0", "H_defect_frac", "hi_k_frac")
    for s in series:
        for k in req_keys:
            if not is_finite_num(s.get(k)):
                return {"classification": "INVALID_NUMERICS", "reason": f"missing_or_nonfinite:{k}"}
        if not isinstance(s.get("deg"), list) or len(s["deg"]) != 3:
            return {"classification": "INVALID_NUMERICS", "reason": "malformed_deg"}

    H0 = float(series[0]["H"])
    if H0 <= 0.0:
        return {"classification": "INVALID_NUMERICS", "reason": "nonpositive_H0"}

    s0, sT = series[0], series[-1]
    max_amb = max(int(s["deg_ambiguous_count"]) for s in series)
    max_eta = max(float(s["eta_max"]) for s in series)
    max_pnorm = max(float(s["pre_norm_max"]) for s in series)
    max_ptang = max(float(s["pre_tang_max"]) for s in series)
    max_ledger = max(float(s["ledger_rel"]) for s in series)
    max_s2_mis = max(float(s["s2_mismatch"]) for s in series)
    max_hdef = max(float(s["H_defect_frac"]) for s in series)
    max_hik = max(float(s["hi_k_frac"]) for s in series)

    # Charge balance on ANY run (#835 § 3): |(B_left(0) - B_left(T)) - (F_mid + F_seam)| <= 0.25
    charge_bal_err = abs((float(s0["B_left"]) - float(sT["B_left"])) - (float(sT["F_mid"]) + float(sT["F_seam"])))
    if charge_bal_err > 0.25:
        return {"classification": "INVALID_NUMERICS", "reason": f"charge_balance_miss({charge_bal_err:.4f})"}

    if max_amb > 0 or max_eta > 0.999 or max_pnorm >= 1e-3 or max_ptang >= 1e-3:
        return {
            "classification": "INVALID_NUMERICS",
            "reason": f"admissibility(amb={max_amb},eta={max_eta:.4f},pn={max_pnorm:.2e},pt={max_ptang:.2e})",
            "metrics": {"max_amb": max_amb, "max_eta": max_eta, "max_ledger": max_ledger},
        }

    # Pre-contact samples: every sample before d_meas first falls below 0.80 (3.5 r_0) (#835 § 2)
    t_contact = first_time_below(series, "d_meas", 0.80)
    pre_samples = [s for s in series if (t_contact is None or float(s["t"]) < t_contact - 1e-9)]
    if not pre_samples:
        pre_samples = [s0]
    pre_gauss_core = max(float(s["gauss_core_rel_0"]) for s in pre_samples)
    pre_gauss_full = max(float(s["gauss_full_rel_0"]) for s in pre_samples)
    max_gauss_core = max(float(s["gauss_core_rel_0"]) for s in series)

    hb0 = s0.get("half_box", {})
    d0_meas = float(s0["d_meas"]) if is_finite_num(s0.get("d_meas")) else None
    d_vals = [float(s["d_meas"]) for s in series if is_finite_num(s.get("d_meas"))]
    d_min = min(d_vals) if d_vals else None
    win45 = [s for s in series if 4.5 - 1e-9 <= float(s["t"]) <= 6.0 + 1e-9]
    d_late_vals = [float(s["d_meas"]) for s in win45 if is_finite_num(s.get("d_meas"))]
    d_late_mean = (sum(d_late_vals) / len(d_late_vals)) if d_late_vals else None

    if role == "control":
        if max_ledger >= 1e-3 or max_gauss_core >= 0.05:
            return {"classification": "INVALID_NUMERICS", "reason": f"ctrl_numerics(ledg={max_ledger:.2e},g={max_gauss_core:.3f})"}
        if not all(s["deg"] == [2, 2, 2] for s in series):
            return {"classification": "INVALID_NUMERICS", "reason": "ctrl_global_deg_not_2"}
        seed_ok = (
            1.94 <= float(s0["B_plus"]) <= 2.04
            and abs(float(s0["B_minus"])) < 0.03
            and s0["deg"] == [2, 2, 2]
            and hb0.get("cut_admissible") is True
            and float(hb0.get("min_phi0_mid", -1.0)) >= 0.70
            and float(hb0.get("min_phi0_seam", -1.0)) >= 0.70
            and hb0.get("deg_L") == [1, 1, 1] and hb0.get("deg_R") == [1, 1, 1]
            and d0_meas is not None and d0_meas >= 4.0 * R0_REF
            and float(s0["E_chi2"]) / H0 >= 0.98
            and bool(s0["lumps"]["two_resolved_lumps"])
        )
        if not seed_ok:
            return {"classification": "INVALID_NUMERICS", "reason": "ctrl_seed_invalid"}

        B0_p = float(s0["B_plus"])
        b_cons = all(abs(float(s["B_plus"]) - B0_p) / B0_p < 0.02 and abs(float(s["B_minus"])) / B0_p < 0.02 for s in series)
        e_abs_ok = float(sT["E_abs"]) / H0 < 0.05
        seps = [(float(s["t"]), float(s["d_meas"])) for s in series if is_finite_num(s.get("d_meas"))]
        t_min_idx = min(range(len(seps)), key=lambda i: seps[i][1])
        best_out_dur = 0.0
        cur_start = None
        for i in range(t_min_idx + 1, len(seps)):
            if seps[i][1] > seps[i - 1][1] - 1e-6:
                if cur_start is None:
                    cur_start = seps[i - 1][0]
                best_out_dur = max(best_out_dur, seps[i][0] - cur_start)
            else:
                cur_start = None
        late_lumps_ok = bool(win45) and all(bool(s["lumps"]["two_resolved_lumps"]) for s in win45)
        late_hb_ok = bool(win45) and all(
            s["half_box"].get("cut_admissible") is True
            and s["half_box"].get("deg_L") == [1, 1, 1]
            and s["half_box"].get("deg_R") == [1, 1, 1]
            for s in win45
        )
        # Clearance evaluated at FIRST sample after turnaround where d_meas > d0_meas + 0.10 (#835 § 4.5)
        r_sp = 0.375 * float(rec["L"])
        first_exceed = None
        for s in series[t_min_idx:]:
            if is_finite_num(s.get("d_meas")) and float(s["d_meas"]) > d0_meas + 0.10:
                first_exceed = s
                break
        clearance_ok = (
            first_exceed is not None
            and 0.5 * float(first_exceed["d_meas"]) + 2.0 * R0_REF < r_sp
        )
        resep_ok = (
            late_lumps_ok and (d_min is not None and d_min < d0_meas - 0.10)
            and (best_out_dur >= 1.0 - 1e-6)
            and (d_late_mean is not None and d_late_mean > d0_meas + 0.10)
        )
        g5_pass = b_cons and e_abs_ok and late_hb_ok and resep_ok and clearance_ok
        return {
            "classification": "RETAINED_OR_RESEPARATED" if resep_ok else "BOUND_OVERLAP_OR_ESCAPE",
            "g5_pass": g5_pass,
            "metrics": {
                "max_ledger": max_ledger, "max_gauss_core": max_gauss_core, "max_eta": max_eta,
                "charge_bal_err": charge_bal_err,
                "d0_meas": d0_meas, "d_min": d_min, "d_late_mean": d_late_mean,
                "outward_dur": best_out_dur, "E_abs_frac": float(sT["E_abs"]) / H0,
                "clearance_ok": clearance_ok, "g5_pass": g5_pass,
            },
        }

    # Annihilation arm (A_headon or A_gentle)
    if max_ledger >= 0.10 or max_s2_mis >= 0.10 or max_hdef >= 0.05 or pre_gauss_core >= 0.05 or pre_gauss_full >= 0.05:
        return {
            "classification": "INVALID_NUMERICS",
            "reason": f"ann_numerics(ledg={max_ledger:.3f},s2m={max_s2_mis:.3f},hdef={max_hdef:.3f},pg={pre_gauss_full:.3f})",
        }
    if abs(float(sT["F_seam"])) >= 0.05:
        return {"classification": "INVALID_NUMERICS", "reason": f"seam_flux_excess({sT['F_seam']:.4f})"}

    seed_ok = (
        0.97 <= float(s0["B_plus"]) <= 1.02
        and 0.97 <= abs(float(s0["B_minus"])) <= 1.02
        and abs(float(s0["B_tot"])) < 1e-3
        and hb0.get("cut_admissible") is True
        and float(hb0.get("min_phi0_mid", -1.0)) >= 0.70
        and float(hb0.get("min_phi0_seam", -1.0)) >= 0.70
        and hb0.get("deg_L") == [1, 1, 1] and hb0.get("deg_R") == [-1, -1, -1]
        and d0_meas is not None and d0_meas >= 4.0 * R0_REF
        and float(s0["E_chi2"]) / H0 >= 0.98
        and bool(s0["lumps"]["two_resolved_lumps"])
    )
    if not seed_ok:
        return {"classification": "INVALID_NUMERICS", "reason": "ann_seed_invalid"}

    t_ann = find_sustained_t_ann_linear(series, 0.5)
    approached = (t_contact is not None) and (t_ann is None or t_contact < t_ann)
    no_escape = all(float(s["min_phi0_r_ge_1"]) > 0.0 for s in series)

    # Re-separation requires NO t_ann and two resolved |B^0| lumps in [4.5, 6.0] (#835 § 3)
    win45_lumps = bool(win45) and all(bool(s["lumps"]["two_resolved_lumps"]) for s in win45)
    if t_ann is None and win45_lumps:
        return {
            "classification": "RETAINED_OR_RESEPARATED",
            "metrics": {
                "t_ann": None, "d_min": d_min, "d_late_mean": d_late_mean,
                "W2_frac": float(sT["W2_comm"]) / H0, "W2_early_frac": float(win45[-1]["W2_comm"]) / H0,
                "max_ledger": max_ledger, "max_s2_mismatch": max_s2_mis, "max_hdefect": max_hdef, "max_hi_k": max_hik, "max_eta": max_eta,
            },
        }

    late = [s for s in series if float(s["t"]) >= 8.0 - 1e-9]
    late_core_lost = (
        t_ann is not None and t_ann < 7.0
        and approached and no_escape
        and all(
            float(s["B_plus"]) < 0.05
            and abs(float(s["B_minus"])) < 0.05
            and float(s["min_phi0"]) > 0.50
            and float(s["E_chi2"]) / H0 < 0.15
            and s["deg"] == [0, 0, 0]
            and s["half_box"].get("cut_admissible") is True
            and s["half_box"].get("deg_L") == [0, 0, 0]
            and s["half_box"].get("deg_R") == [0, 0, 0]
            for s in late
        )
    )

    W2_frac = float(sT["W2_comm"]) / H0
    W2_e4_frac = float(sT["W2_e4abs"]) / max(float(sT["W2_pos"]), 1e-12)  # divided by outward-only total flux (#835 § 4.3)
    t_p1 = pulse_peak_time_after_contact(series, "W1_comm", t_contact)
    t_p2 = pulse_peak_time_after_contact(series, "W2_comm", t_contact)
    lag_ok = (t_p1 is not None and t_p2 is not None and t_p2 > t_p1)
    p2 = rec.get("parseval", {}).get("R2", {})
    prop_band_frac = float(p2.get("prop_band_frac", 0.0)) if is_finite_num(p2.get("prop_band_frac")) else 0.0
    pars_ok = (
        bool(p2.get("valid", False))
        and is_finite_num(p2.get("parseval_rel_err")) and float(p2["parseval_rel_err"]) < 1e-10
        and is_finite_num(p2.get("W_pars_tot")) and float(p2["W_pars_tot"]) >= 0.25 * H0
        and prop_band_frac >= 0.60
    )
    rad_ok = (W2_frac >= 0.65) and (W2_e4_frac < 0.15) and lag_ok and pars_ok

    s6 = min(series, key=lambda s: abs(float(s["t"]) - 6.0))
    W2_early_frac = float(s6["W2_comm"]) / H0

    if not late_core_lost:
        cls = "BOUND_OVERLAP_OR_ESCAPE"
    elif rad_ok:
        cls = "ANNIHILATION_TO_RADIATION"
    else:
        cls = "LOSS_WITHOUT_RADIATION"

    return {
        "classification": cls,
        "metrics": {
            "t_ann": t_ann, "t_contact": t_contact, "charge_bal_err": charge_bal_err,
            "F_mid_T": float(sT["F_mid"]), "F_seam_T": float(sT["F_seam"]),
            "d_min": d_min, "d_late_mean": d_late_mean,
            "W2_frac": W2_frac, "W2_early_frac": W2_early_frac, "W2_e4_frac": W2_e4_frac,
            "t_p1": t_p1, "t_p2": t_p2, "lag_ok": lag_ok,
            "prop_band_frac": prop_band_frac, "band_reaches_60": prop_band_frac >= 0.60,
            "max_ledger": max_ledger, "max_s2_mismatch": max_s2_mis,
            "max_hdefect": max_hdef, "max_hi_k": max_hik, "max_eta": max_eta,
        },
    }


def _compare_pair_events(cA: dict[str, Any], cB: dict[str, Any], tol_t: float, tol_d: float, tol_w: float, check_early_w: bool = False) -> bool:
    """Conditional G3/G4/G6 comparison (#835 § 3): t_ann if both have one; d_min/d_late if both re-separate; flux always."""
    if cA["classification"] != cB["classification"]:
        return False
    mA, mB = cA["metrics"], cB["metrics"]
    if "W2_frac" in mA and "W2_frac" in mB:
        if abs(mA["W2_frac"] - mB["W2_frac"]) >= tol_w:
            return False
        if check_early_w and abs(mA["W2_early_frac"] - mB["W2_early_frac"]) >= tol_w:
            return False
    tA, tB = mA.get("t_ann"), mB.get("t_ann")
    if (tA is None) != (tB is None):
        return False
    if tA is not None and tB is not None:
        if abs(tA - tB) / max(tB, 1e-6) >= tol_t:
            return False
    if cA["classification"] == "RETAINED_OR_RESEPARATED":
        if abs(mA["d_min"] - mB["d_min"]) / max(mB["d_min"], 1e-6) >= tol_d:
            return False
        if abs(mA["d_late_mean"] - mB["d_late_mean"]) / max(mB["d_late_mean"], 1e-6) >= tol_d:
            return False
    return True


def evaluate_full_suite(
    primary_data: dict[str, Any],
    g6_data: dict[str, Any],
    dt_data: dict[str, Any],
    unit_data: dict[str, Any],
) -> dict[str, Any]:
    """Recompute all M13.4 gates (G1-G6, R_gentle) and exact 5-priority verdict from raw JSONs (#835 §§ 2-4)."""
    runs = primary_data.get("runs", {})
    req_prim = [
        ("R1_A_headon", "ann"), ("R2_A_headon", "ann"), ("R3_A_headon", "ann"),
        ("R1_C_rebound", "control"), ("R2_C_rebound", "control"), ("R3_C_rebound", "control"),
    ]
    cls: dict[str, dict[str, Any]] = {}
    for key, role in req_prim:
        if key not in runs:
            return {"verdict": "INCONCLUSIVE — NUMERICS", "reason": f"missing_run:{key}"}
        cls[key] = classify_single_run(runs[key], role)

    # A_gentle is non-blocking and reported beside the verdict (#835 § 3)
    gentle_report = {}
    for key in ("R1_A_gentle", "R2_A_gentle"):
        if key in runs:
            gentle_report[key] = classify_single_run(runs[key], "ann")
    if "A_gentle" in g6_data.get("runs", {}):
        gentle_report["G6_A_gentle"] = classify_single_run(g6_data["runs"]["A_gentle"], "ann")

    # Unit tests (ledger limit 1e-8 per #835 § 4.4)
    unit_ok = bool(
        unit_data.get("all_passed", False)
        and is_finite_num(unit_data.get("shell_ledger_rel_err")) and float(unit_data["shell_ledger_rel_err"]) < 1e-8
        and is_finite_num(unit_data.get("fb_order")) and float(unit_data["fb_order"]) > 3.7
        and is_finite_num(unit_data.get("fb_drop_err")) and float(unit_data["fb_drop_err"]) > 0.95
        and is_finite_num(unit_data.get("fb_flip_err")) and float(unit_data["fb_flip_err"]) > 1.95
    )

    # Adaptive dt-halving check on identical physical support (#835 § 3 & Marvin entry_929/entry_935)
    dt1_rec = dt_data.get("dt1", {})
    dt2_rec = dt_data.get("dt2", {})
    dt1_s = dt1_rec.get("series", [])
    dt2_s = dt2_rec.get("series", [])
    dt_ok = False
    t_ann_r2 = cls["R2_A_headon"].get("metrics", {}).get("t_ann")
    H_dt_req = min(10.0, max(4.0, float(t_ann_r2) + 1.0)) if is_finite_num(t_ann_r2) else 4.0
    if dt1_s and dt2_s and dt1_rec.get("all_finite") and dt2_rec.get("all_finite"):
        T1 = float(dt1_s[-1]["t"])
        T2 = float(dt2_s[-1]["t"])
        support_ok = (
            abs(float(dt1_s[0]["t"])) < 1e-6 and abs(float(dt2_s[0]["t"])) < 1e-6
            and abs(T1 - T2) < 1e-3
            and T1 >= H_dt_req - 1e-6  # unrounded required horizon: never accept a rounded-down prefix!
        )
        # Verify dt2 really is half of dt1 when dt metadata is present
        dt_ratio_ok = True
        if is_finite_num(dt1_rec.get("dt")) and is_finite_num(dt2_rec.get("dt")):
            dt_ratio_ok = abs(float(dt2_rec["dt"]) / float(dt1_rec["dt"]) - 0.5) < 0.02
        t1 = find_sustained_t_ann_linear(dt1_s, 0.5)
        t2 = find_sustained_t_ann_linear(dt2_s, 0.5)
        if support_ok and dt_ratio_ok and ((t1 is None) == (t2 is None)):
            t_agree = True if t1 is None else (abs(t1 - t2) <= 0.10 + 1e-6)
            H0_dt = float(dt2_s[0]["H"])
            w_diff = abs(float(dt1_s[-1]["W2_comm"]) - float(dt2_s[-1]["W2_comm"])) / H0_dt
            bl_diff = abs(float(dt1_s[-1]["B_left"]) - float(dt2_s[-1]["B_left"]))
            fdiffs = dt_data.get("matched_time_field_rel_diffs", {})
            f_ok = bool(fdiffs) and all(is_finite_num(v) and float(v) < 5e-2 for v in fdiffs.values())
            dt_ok = t_agree and (w_diff < 1e-2) and (bl_diff < 1e-2) and f_ok

    if any(cls[k]["classification"] == "INVALID_NUMERICS" for k, _ in req_prim) or not unit_ok or not dt_ok:
        g6_runs_diag = g6_data.get("runs", {})
        g6_cls_diag = {
            arm: classify_single_run(g6_runs_diag[arm], role)
            for arm, role in (("A_headon", "ann"), ("C_rebound", "control"))
            if arm in g6_runs_diag
        }
        return {
            "verdict": "INCONCLUSIVE — NUMERICS",
            "classifications": cls,
            "g6_classifications": g6_cls_diag,
            "g6_equation_to_code_fidelity": bool(g6_data.get("equation_to_code_fidelity", False)),
            "gentle": gentle_report,
            "unit_ok": unit_ok,
            "dt_ok": dt_ok,
        }

    # G3 (grid refinement R1 vs R2)
    r1a, r2a = cls["R1_A_headon"], cls["R2_A_headon"]
    r1c, r2c = cls["R1_C_rebound"], cls["R2_C_rebound"]
    m1, m2 = r1a["metrics"], r2a["metrics"]
    defects_ok = (
        ((m2["max_ledger"] <= m1["max_ledger"]) or (m1["max_ledger"] < 0.02 and m2["max_ledger"] < 0.02))
        and ((m2["max_s2_mismatch"] <= m1["max_s2_mismatch"]) or (m1["max_s2_mismatch"] < 0.02 and m2["max_s2_mismatch"] < 0.02))
        and ((m2["max_hdefect"] <= m1["max_hdefect"]) or (m1["max_hdefect"] < 1e-3 and m2["max_hdefect"] < 1e-3))
        and (m2["max_hi_k"] <= m1["max_hi_k"])
    )
    g3_ok = (
        _compare_pair_events(r1a, r2a, tol_t=0.10, tol_d=0.05, tol_w=0.10)
        and _compare_pair_events(r1c, r2c, tol_t=0.10, tol_d=0.05, tol_w=0.10)
        and defects_ok
    )

    # G4 (box isolation R1 vs R3, scoped to A_headon and C_rebound)
    r3a, r3c = cls["R3_A_headon"], cls["R3_C_rebound"]
    g4_ok = (
        _compare_pair_events(r1a, r3a, tol_t=0.05, tol_d=0.02, tol_w=0.05, check_early_w=True)
        and _compare_pair_events(r1c, r3c, tol_t=0.05, tol_d=0.02, tol_w=0.05)
    )

    if not (g3_ok and g4_ok):
        return {"verdict": "INCONCLUSIVE — NUMERICS", "classifications": cls, "gentle": gentle_report, "g3_ok": g3_ok, "g4_ok": g4_ok}

    # Priority 2: Independent 6th-order 3D G6 audit on R1 (A_headon & C_rebound ONLY; A_gentle non-blocking!)
    g6_runs = g6_data.get("runs", {})
    g6_ok = bool(g6_data.get("equation_to_code_fidelity", False))
    g6_cls = {}
    for arm, role in (("A_headon", "ann"), ("C_rebound", "control")):
        if arm not in g6_runs:
            g6_ok = False
            continue
        c6 = classify_single_run(g6_runs[arm], role)
        g6_cls[arm] = c6
        p_ref = cls[f"R1_{arm}"]
        if c6["classification"] == "INVALID_NUMERICS":
            g6_ok = False
        elif not _compare_pair_events(p_ref, c6, tol_t=0.10, tol_d=0.05, tol_w=0.10):
            g6_ok = False
        elif arm == "A_headon":
            # G6(b) band clause (#835 § 3): agrees with primary R1 on whether band fraction reaches 60%
            if p_ref["metrics"].get("band_reaches_60") != c6["metrics"].get("band_reaches_60"):
                g6_ok = False

    if not g6_ok:
        return {"verdict": "AUDIT CONFLICT — UNRESOLVED", "classifications": cls, "g6_classifications": g6_cls, "gentle": gentle_report}

    # Priority 3: C_rebound has valid numerics and fails G5 for ANY reason (#835 § 3)
    if not (cls["R1_C_rebound"]["g5_pass"] and cls["R2_C_rebound"]["g5_pass"] and cls["R3_C_rebound"]["g5_pass"] and g6_cls["C_rebound"]["g5_pass"]):
        return {"verdict": "CONTROL CONTRAST NOT ESTABLISHED", "classifications": cls, "g6_classifications": g6_cls, "gentle": gentle_report}

    # Priority 4: Primary annihilation to identified radiation
    if r2a["classification"] == "ANNIHILATION_TO_RADIATION":
        return {"verdict": "ANNIHILATES TO IDENTIFIED RADIATION ON P282", "classifications": cls, "g6_classifications": g6_cls, "gentle": gentle_report}

    # Priority 5: Clean physical alternative or insufficient radiation evidence
    return {
        "verdict": f"PHYSICAL ALTERNATIVE OR INSUFFICIENT RADIATION EVIDENCE ({r2a['classification']})",
        "classifications": cls, "g6_classifications": g6_cls, "gentle": gentle_report,
    }


# ---------------------------------------------------------------------------
# 12 Synthetic Verdict Fixtures & Raw-Sample Mutations (covering every #835 § 3 row!)
# ---------------------------------------------------------------------------

def _make_synth_ann_run(rung: str, L: float = 5.0, mut: str | None = None) -> dict[str, Any]:
    H0 = 30.0
    ts = [round(0.1 * i, 2) for i in range(61)] + [round(6.2 + 0.2 * i, 2) for i in range(20)]
    series = []
    for t in ts:
        t_c = 7.4 if mut == "late_t_ann" else 2.2
        if mut == "rebound_ann":
            bp = 0.995; bm = -0.995; frac_ann = 0.0
            sep = 0.70 + 0.50 * ((t - 2.0) / 2.0) ** 2 if t <= 2.0 else 0.70 + 0.80 * min(1.0, (t - 2.0) / 4.0)
            w1 = w2 = 0.02 * H0
            e_chi2 = H0 - w2
            f_mid = 0.0
            cut_ok = True; deg_L = [1, 1, 1]; deg_R = [-1, -1, -1]; min_p0 = -0.95
            two_lumps = True
        else:
            frac_ann = 1.0 / (1.0 + math.exp(-4.5 * (t - t_c)))
            bp = 0.995 * (1.0 - frac_ann)
            bm = -bp
            sep = max(0.05, 1.20 * (1.0 - t / t_c)) if t < t_c else 0.05
            w1 = 0.88 * H0 / (1.0 + math.exp(-3.0 * (t - (t_c + 1.0))))
            w2 = 0.88 * H0 / (1.0 + math.exp(-3.0 * (t - (t_c + 1.4))))
            e_chi2 = H0 - w2
            f_mid = 0.05 if mut == "no_midplane_transfer" else (0.995 * frac_ann)
            cut_ok = (t < 1.2) or (t > t_c + 1.2)
            deg_L = [1, 1, 1] if t < 1.2 else ([0, 0, 0] if t > t_c + 1.2 else None)
            deg_R = [-1, -1, -1] if t < 1.2 else ([0, 0, 0] if t > t_c + 1.2 else None)
            min_p0 = -0.95 if t < t_c else (0.92 if t > t_c + 2.0 else 0.1)
            two_lumps = (t == 0.0)
            if mut == "bound_dipion" and t >= t_c:
                bp = 0.25; bm = -0.25; e_chi2 = 0.60 * H0; w2 = 0.35 * H0; min_p0 = -0.3; f_mid = 0.745
        series.append({
            "t": t, "H": H0 - 0.8 * w2, "E_abs": 0.8 * w2,
            "ledger_rel": 0.005 if rung == "R2" else 0.008,
            "E_chi1": H0 - w1, "E_chi2": e_chi2,
            "W1_comm": w1, "W2_comm": w2, "W2_pos": max(w2, 1e-3), "W2_e4abs": 0.01 * w2,
            "s1_mismatch": 0.004, "s2_mismatch": 0.004 if rung == "R2" else 0.007,
            "B_tot": 0.0, "B_plus": bp, "B_minus": bm, "B_left": bp,
            "F_mid": f_mid, "F_seam": 0.001,
            "z_pos": -0.5 * sep, "z_neg": +0.5 * sep, "d_meas": sep,
            "deg": [0, 0, 0], "deg_ambiguous_count": 0,
            "half_box": {
                "cut_admissible": cut_ok, "min_phi0_mid": 0.92 if cut_ok else -0.4, "min_phi0_seam": 0.99,
                "deg_L": deg_L, "deg_R": deg_R,
            },
            "lumps": {"two_resolved_lumps": two_lumps, "z_peak_L": -0.5 * sep, "z_peak_R": +0.5 * sep, "sep_lumps": sep},
            "min_phi0": min_p0, "min_phi0_r_ge_1": 0.75,
            "eta_max": 1.05 if (mut == "eta_loss" and abs(t - t_c) < 0.15) else 0.42,
            "pre_norm_max": 1e-6, "pre_tang_max": 1e-6,
            "gauss_core_rel_0": 0.004, "gauss_full_rel_0": 0.005,
            "H_defect_frac": 0.0004 if rung == "R2" else 0.0006,
            "hi_k_frac": 0.005 if rung == "R2" else 0.01,
        })
    if mut == "late_single_spike":
        series[-2]["B_plus"] = 0.08
    return {
        "rung": rung, "arm": "A_headon", "L": L, "all_finite": True,
        "parseval": {
            "R2": {
                "valid": True, "parseval_rel_err": 1e-15, "W_pars_tot": 0.60 * H0,
                "prop_band_frac": 0.25 if mut == "unidentifiable_rad" else 0.85,
            }
        },
        "series": series,
    }


def _make_synth_ctrl_run(rung: str, L: float = 5.0, mut: str | None = None) -> dict[str, Any]:
    H0 = 30.0
    ts = [round(0.1 * i, 2) for i in range(61)]
    series = []
    for t in ts:
        sep = 0.70 + 0.50 * ((t - 2.0) / 2.0) ** 2 if t <= 2.0 else 0.70 + 1.30 * ((t - 2.0) / 4.0)
        if mut == "b2_merger":
            sep = max(0.25, 1.20 - 0.5 * t)
        elif mut == "ctrl_clearance_miss" and sep > 1.30:
            sep = 3.20
        two_lumps = (t == 0.0) or ((mut != "b2_merger") and (sep > 0.60))
        z_pk = 0.5 * sep
        series.append({
            "t": t, "H": H0, "E_abs": 0.001 * H0, "ledger_rel": 1e-6,
            "E_chi1": H0, "E_chi2": H0, "W1_comm": 0.0, "W2_comm": 0.0, "W2_pos": 0.0, "W2_e4abs": 0.0,
            "s1_mismatch": 1e-6, "s2_mismatch": 1e-6,
            "B_tot": 1.99, "B_plus": 1.99, "B_minus": -0.0001, "B_left": 0.995,
            "F_mid": 0.0, "F_seam": 0.0, "z_pos": 0.0, "z_neg": None, "d_meas": sep,
            "deg": [2, 2, 2], "deg_ambiguous_count": 0,
            "half_box": {"cut_admissible": True, "min_phi0_mid": 0.90, "min_phi0_seam": 0.99, "deg_L": [1, 1, 1], "deg_R": [1, 1, 1]},
            "lumps": {"two_resolved_lumps": two_lumps, "z_peak_L": -z_pk, "z_peak_R": +z_pk, "sep_lumps": sep},
            "min_phi0": -0.95, "min_phi0_r_ge_1": 0.80,
            "eta_max": 0.08, "pre_norm_max": 1e-7, "pre_tang_max": 1e-7,
            "gauss_core_rel_0": 0.003, "gauss_full_rel_0": 0.003, "H_defect_frac": 1e-5, "hi_k_frac": 0.005,
        })
    return {"rung": rung, "arm": "C_rebound", "L": L, "all_finite": True, "parseval": {}, "series": series}


def run_fixture_and_mutation_tests() -> None:
    def make_all(ann_mut=None, ctrl_mut=None, g6_mut=None, gentle_mut=None):
        prim = {
            "runs": {
                "R1_A_headon": _make_synth_ann_run("R1", 5.0, ann_mut),
                "R2_A_headon": _make_synth_ann_run("R2", 5.0, ann_mut),
                "R3_A_headon": _make_synth_ann_run("R3", 7.0, ann_mut),
                "R1_A_gentle": _make_synth_ann_run("R1", 5.0, gentle_mut if gentle_mut is not None else ann_mut),
                "R2_A_gentle": _make_synth_ann_run("R2", 5.0, gentle_mut if gentle_mut is not None else ann_mut),
                "R1_C_rebound": _make_synth_ctrl_run("R1", 5.0, ctrl_mut),
                "R2_C_rebound": _make_synth_ctrl_run("R2", 5.0, ctrl_mut),
                "R3_C_rebound": _make_synth_ctrl_run("R3", 7.0, ctrl_mut),
            }
        }
        g6m = ann_mut if g6_mut is None else g6_mut
        g6 = {
            "equation_to_code_fidelity": True,
            "runs": {
                "A_headon": _make_synth_ann_run("R1", 5.0, g6m),
                "A_gentle": _make_synth_ann_run("R1", 5.0, "eta_loss" if gentle_mut == "eta_loss" else g6m),
                "C_rebound": _make_synth_ctrl_run("R1", 5.0, ctrl_mut),
            },
        }
        dt_base = _make_synth_ann_run("R2", 5.0, ann_mut)
        t_ann_dt = find_sustained_t_ann_linear(dt_base["series"], 0.5)
        H_dt_f = min(10.0, max(4.0, t_ann_dt + 1.0)) if t_ann_dt is not None else 4.0
        T_dt_f = min(10.0, math.ceil(H_dt_f * 10.0 - 1e-12) / 10.0)
        dt_s = [s for s in dt_base["series"] if s["t"] <= T_dt_f + 1e-9]
        dt = {
            "H_target": H_dt_f, "T_actual": T_dt_f,
            "dt1": {"all_finite": True, "dt": 0.01, "series": copy.deepcopy(dt_s)},
            "dt2": {"all_finite": True, "dt": 0.005, "series": copy.deepcopy(dt_s)},
            "matched_time_field_rel_diffs": {"1.0": 1e-4, "2.0": 2e-4, "3.0": 1e-3, str(T_dt_f): 2e-3},
        }
        unit = {"all_passed": True, "shell_ledger_rel_err": 3e-12, "fb_order": 3.85, "fb_drop_err": 0.998, "fb_flip_err": 1.998}
        return prim, g6, dt, unit

    # Fixture 13 per Marvin entry_941: t_ann = 3.249 -> H_req = 4.249; stopping at 4.2 must REJECT, 4.3 must ACCEPT!
    def _make_tann_3249_case(T_cut: float):
        prim, g6, dt, unit = make_all()
        for rname in ("R1_A_headon", "R2_A_headon", "R3_A_headon"):
            for s in prim["runs"][rname]["series"]:
                t = s["t"]
                if t == 0.0:
                    continue
                if t <= 3.2 + 1e-9:
                    s["B_plus"] = 0.549; s["B_minus"] = -0.549
                elif t <= 3.3 + 1e-9:
                    s["B_plus"] = 0.449; s["B_minus"] = -0.449
                else:
                    s["B_plus"] = 0.01; s["B_minus"] = -0.01
        for s in g6["runs"]["A_headon"]["series"]:
            t = s["t"]
            if t == 0.0:
                continue
            if t <= 3.2 + 1e-9:
                s["B_plus"] = 0.549; s["B_minus"] = -0.549
            elif t <= 3.3 + 1e-9:
                s["B_plus"] = 0.449; s["B_minus"] = -0.449
            else:
                s["B_plus"] = 0.01; s["B_minus"] = -0.01
        dt_s_cut = [copy.deepcopy(s) for s in prim["runs"]["R2_A_headon"]["series"] if s["t"] <= T_cut + 1e-9]
        dt = {
            "H_target": 4.249, "T_actual": T_cut,
            "dt1": {"all_finite": True, "dt": 0.01, "series": copy.deepcopy(dt_s_cut)},
            "dt2": {"all_finite": True, "dt": 0.005, "series": copy.deepcopy(dt_s_cut)},
            "matched_time_field_rel_diffs": {"1.0": 1e-4, str(T_cut): 2e-3},
        }
        return prim, g6, dt, unit

    cases = [
        ("01_clean_pass_with_midplane_cut_na_at_overlap", make_all(), "ANNIHILATES TO IDENTIFIED RADIATION ON P282"),
        ("02_bound_dipion_null_t_ann", make_all(ann_mut="bound_dipion"), "PHYSICAL ALTERNATIVE OR INSUFFICIENT RADIATION EVIDENCE (BOUND_OVERLAP_OR_ESCAPE)"),
        ("03_a_headon_rebounds_cleanly", make_all(ann_mut="rebound_ann"), "PHYSICAL ALTERNATIVE OR INSUFFICIENT RADIATION EVIDENCE (RETAINED_OR_RESEPARATED)"),
        ("04_under_60pct_band_audit_agrees", make_all(ann_mut="unidentifiable_rad"), "PHYSICAL ALTERNATIVE OR INSUFFICIENT RADIATION EVIDENCE (LOSS_WITHOUT_RADIATION)"),
        ("05_no_midplane_transfer_grid_loss", make_all(ann_mut="no_midplane_transfer"), "INCONCLUSIVE — NUMERICS"),
        ("06_late_t_ann_ge_7", make_all(ann_mut="late_t_ann"), "PHYSICAL ALTERNATIVE OR INSUFFICIENT RADIATION EVIDENCE (BOUND_OVERLAP_OR_ESCAPE)"),
        ("07_late_window_single_spike", make_all(ann_mut="late_single_spike"), "PHYSICAL ALTERNATIVE OR INSUFFICIENT RADIATION EVIDENCE (BOUND_OVERLAP_OR_ESCAPE)"),
        ("08_g6_only_disagreement", make_all(g6_mut="unidentifiable_rad"), "AUDIT CONFLICT — UNRESOLVED"),
        ("09_a_gentle_failure_nonblocking", make_all(gentle_mut="no_midplane_transfer"), "ANNIHILATES TO IDENTIFIED RADIATION ON P282"),
        ("10_control_b2_merger", make_all(ctrl_mut="b2_merger"), "CONTROL CONTRAST NOT ESTABLISHED"),
        ("11_control_resep_misses_clearance", make_all(ctrl_mut="ctrl_clearance_miss"), "CONTROL CONTRAST NOT ESTABLISHED"),
        ("12_hyperbolicity_eta_crossing", make_all(ann_mut="eta_loss"), "INCONCLUSIVE — NUMERICS"),
        ("13a_dt_horizon_tann3249_cut42_reject", _make_tann_3249_case(4.2), "INCONCLUSIVE — NUMERICS"),
        ("13b_dt_horizon_tann3249_cut43_accept", _make_tann_3249_case(4.3), "ANNIHILATES TO IDENTIFIED RADIATION ON P282"),
    ]
    for name, args, expected in cases:
        res = evaluate_full_suite(*args)
        assert res["verdict"] == expected, f"Fixture {name}: got {res['verdict']!r}, expected {expected!r}"
        print(f"  [PASS] {name:46s} -> {res['verdict']}")
    print(f"ALL {len(cases)} #835-ALIGNED VERDICT FIXTURES & MUTATIONS PASSED!")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full-json", type=Path)
    ap.add_argument("--g6-json", type=Path)
    ap.add_argument("--dt-json", type=Path)
    ap.add_argument("--unit-json", type=Path)
    ap.add_argument("--test-fixtures", action="store_true")
    args = ap.parse_args()
    if args.test_fixtures:
        run_fixture_and_mutation_tests()
        return
    if not (args.full_json and args.g6_json and args.dt_json and args.unit_json):
        ap.error("Provide --full-json, --g6-json, --dt-json, and --unit-json (or --test-fixtures)")
    res = evaluate_full_suite(
        json.loads(args.full_json.read_text()),
        json.loads(args.g6_json.read_text()),
        json.loads(args.dt_json.read_text()),
        json.loads(args.unit_json.read_text()),
    )
    print(json.dumps(res, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
