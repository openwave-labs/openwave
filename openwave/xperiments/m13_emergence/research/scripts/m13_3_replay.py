#!/usr/bin/env python3
"""
M13.3 lightweight replay, raw-series gate verifier, and mutation-control script (Apache 2.0).

Re-verifies:
  1. Equatorial P282 magnetic-force & current identity (and drop/flip mutations).
  2. Strict RFC-8259 JSON parsing (rejects NaN / Infinity) on m13_3_summary.json
     (or full m13_3_primary_results.json passed via --full-json).
  3. Independent recomputation of pre-registered Row 4 gates G1-G6 (scoring BOTH 3D and
     radial C0 branches independently and checking full-window finite coverage / no-event
     on audit arms per #830 § 3.1) and standalone ablation A_C1, mapping strictly to the
     pre-registered § 5 Priority 1-5 verdict vocabulary.
     - On the archived M13.3 dataset, primary G1-G5, 3D G6 (A0, A2, A3, C0), radial G6
       (A0, A1), and standalone A_C1 all PASS, while radial_C0_T9 does not trigger the
       literal 3D G5 rule (c0_first_collapse_t is null; spherical symmetry pins B=1 and
       the outgoing radiation shell keeps full-volume r_rms_E >= 1.347 r_0). Thus literal
       G6 is False and the pre-registered § 5 Priority 2 verdict is:
         AUDIT CONFLICT — UNRESOLVED
     - Replay exits 0 iff the verified gates and literal verdict match the shipped summary
       with zero internal inconsistency, primary G1-G5 pass, 3D G6 passes, radial G6 A0/A1
       pass, and A_C1 passes.
  4. Nine exposing mutation controls (--mutate mag_drop | mag_flip | gauss_blowup |
     c0_pinned | g6_3d_c0_pinned | hyperbolicity_cross | sample_gauss_blowup |
     sample_drop_interior | sample_deg_drop) that MUST fail closed (exit 1).

Usage:
  python3 openwave/xperiments/m13_emergence/research/scripts/m13_3_replay.py
  python3 openwave/xperiments/m13_emergence/research/scripts/m13_3_replay.py --mutate mag_flip
  python3 openwave/xperiments/m13_emergence/research/scripts/m13_3_replay.py --full-json m13_3_primary_results.json --mutate sample_deg_drop
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

R0_REF = 0.22790543003659547
M0_REF = 14.559515179297085
GW_P282 = 8.68840
TWO_PI2 = 2.0 * math.pi**2


def _reject_nonstandard(const: str):
    raise ValueError(f"Nonstandard JSON constant rejected: {const}")


def _cross4(u: np.ndarray, v: np.ndarray, w: np.ndarray) -> np.ndarray:
    c0 = u[1] * (v[2] * w[3] - v[3] * w[2]) - u[2] * (v[1] * w[3] - v[3] * w[1]) + u[3] * (v[1] * w[2] - v[2] * w[1])
    c1 = -(u[0] * (v[2] * w[3] - v[3] * w[2]) - u[2] * (v[0] * w[3] - v[3] * w[0]) + u[3] * (v[0] * w[2] - v[2] * w[0]))
    c2 = u[0] * (v[1] * w[3] - v[3] * w[1]) - u[1] * (v[0] * w[3] - v[3] * w[0]) + u[3] * (v[0] * w[1] - v[1] * w[0])
    c3 = -(u[0] * (v[1] * w[2] - v[2] * w[1]) - u[1] * (v[0] * w[2] - v[2] * w[0]) + u[2] * (v[0] * w[1] - v[1] * w[0]))
    return np.stack((c0, c1, c2, c3), axis=0)


def check_equatorial_magnetic_force(mag_sign: float = 1.0) -> tuple[bool, dict]:
    """Exact pointwise P268/P282 rotating toroidal magnetic-force & current identity."""
    r, F, Fp, wp, psip, Om = 0.25, 1.3, -4.5, -1.2, 0.08, 0.4
    Phi = np.array([math.cos(F), math.sin(F), 0.0, 0.0])
    dPhi = np.array([0.0, 0.0, -Om * math.sin(F), 0.0])
    dxPhi = np.array([-math.sin(F) * Fp, math.cos(F) * Fp, 0.0, 0.0])
    dyPhi = np.array([0.0, 0.0, math.sin(F) / r, 0.0])
    dzPhi = np.array([0.0, 0.0, 0.0, math.sin(F) / r])
    E_vec = np.array([-wp, 0.0, 0.0])
    B_vec = np.array([0.0, 0.0, Om * psip / r])
    eF = np.array([-math.sin(F), math.cos(F), 0.0, 0.0])

    inv_2pi2 = 1.0 / TWO_PI2
    c_yz = _cross4(Phi, dyPhi, dzPhi)
    c_zx = _cross4(Phi, dzPhi, dxPhi)
    c_xy = _cross4(Phi, dxPhi, dyPhi)
    c_tx = _cross4(Phi, dPhi, dxPhi)
    c_ty = _cross4(Phi, dPhi, dyPhi)
    c_tz = _cross4(Phi, dPhi, dzPhi)

    By_cur = -float(np.dot(dPhi, c_zx)) * inv_2pi2
    F_int = (-GW_P282 * inv_2pi2) * (
        E_vec[0] * c_yz + E_vec[1] * c_zx + E_vec[2] * c_xy
        - mag_sign * (B_vec[0] * c_tx + B_vec[1] * c_ty + B_vec[2] * c_tz)
    )
    expected_F = (GW_P282 * inv_2pi2) * (Om**2 * psip - wp) * (math.sin(F) ** 2) / (r**2)
    expected_By = -Om * (Fp * (math.sin(F) ** 2)) / (TWO_PI2 * r)
    err_F = abs(float(np.dot(F_int, eF)) - expected_F)
    err_By = abs(By_cur - expected_By)
    return (err_F < 1e-12 and err_By < 1e-12), {"err_F": err_F, "err_By": err_By, "mag_sign": mag_sign}


def check_g1_arm(r: dict, r0: float = R0_REF) -> bool:
    if not r.get("finite_complete"):
        return False
    return (
        0.98 <= r["B0"] <= 1.02
        and r["deg_all_one"]
        and r["max_deg_ambiguous"] == 0
        and r["max_B_rel_drift"] < 0.05
        and r["max_abs_Bminus_over_Bplus"] < 0.02
        and r["r_rms_min"] >= 0.65 * r0
        and r["r_rms_max"] <= 1.50 * r0
        and r["min_f_core"] >= 0.85
        and r["max_k4_v2"] < 1.0
        and r["E_abs_frac"] < 0.10
        and r["max_core_to_sponge"] < r["sponge_onset"]
        and abs(r["r_rms_late_mean"] - r0) / r0 < 0.10
    )


def recompute_case_from_series(case_obj: dict, r0: float = R0_REF) -> dict:
    """Independently recompute all metrics directly from raw `series` samples."""
    s = case_obj["series"]
    sm = case_obj["summary"]
    if not isinstance(s, list) or len(s) < 2:
        raise ValueError(f"{sm.get('case_id')}: empty or truncated series")
    T = float(sm["T"])
    L = float(sm["L"])
    expected_dt = 0.30 if sm["arm"].startswith("A") else 0.15
    if sm["case_id"].endswith("_unsponged"):
        expected_dt = 0.50
    for i in range(len(s)):
        if i > 0:
            gap = float(s[i]["t"]) - float(s[i - 1]["t"])
            if gap <= 0.0 or gap > 1.35 * expected_dt + 1e-6:
                raise ValueError(f"{sm['case_id']}: timestamp coverage gap {gap:.4f} at idx {i}")
        for k in ("t", "H", "E_abs", "B", "B_plus", "B_minus", "f_core", "x_c_norm", "k4_v2_max_sample", "pre_norm_max", "pre_tang_max"):
            if not math.isfinite(float(s[i][k])):
                raise ValueError(f"{sm['case_id']}: non-finite {k} at t={s[i]['t']}")

    fin_complete = abs(float(s[-1]["t"]) - T) < 1e-9
    H0 = float(s[0]["H"])
    B0 = float(s[0]["B"])
    max_led = max(abs(float(r["H"]) + float(r["E_abs"]) - H0) / H0 for r in s)
    max_dB = max(abs(float(r["B"]) - B0) / abs(B0) for r in s)
    bneg = [abs(float(r["B_minus"])) / float(r["B_plus"]) for r in s if float(r["B_plus"]) > 1e-12]
    max_bneg = max(bneg) if bneg else None
    deg_all_one = all(r["deg"] == [1, 1, 1] for r in s)
    max_amb = max(int(r["deg_ambiguous_count"]) for r in s)
    min_fc = min(float(r["f_core"]) for r in s)
    max_xc = max(float(r["x_c_norm"]) for r in s)
    max_k4v2 = max(float(r["k4_v2_max_sample"]) for r in s)
    max_pn = max(float(r["pre_norm_max"]) for r in s)
    max_pt = max(float(r["pre_tang_max"]) for r in s)
    r_all = [float(r["r_rms_Bplus"]) for r in s if r["r_rms_Bplus"] is not None]
    late_r = [float(r["r_rms_Bplus"]) for r in s if float(r["t"]) >= 0.5 * T - 1e-9 and r["r_rms_Bplus"] is not None]
    r_late_mean = sum(late_r) / len(late_r)
    gc = [float(r["gauss_core_rel"]) for r in s if r["gauss_core_rel"] is not None]
    gf = [float(r["gauss_full_rel"]) for r in s if r["gauss_full_rel"] is not None]
    max_gc = max(gc) if gc else None
    max_gf = max(gf) if gf else None

    if abs(max_led - float(sm["max_ledger_rel"])) > 1e-11 + 1e-9 * max_led:
        raise ValueError(f"{sm['case_id']}: ledger mismatch series={max_led} vs summary={sm['max_ledger_rel']}")
    if abs(r_late_mean - float(sm["r_rms_late_mean"])) > 1e-11:
        raise ValueError(f"{sm['case_id']}: late r_rms mismatch series={r_late_mean} vs summary={sm['r_rms_late_mean']}")
    if deg_all_one != bool(sm["deg_all_one"]):
        raise ValueError(f"{sm['case_id']}: deg_all_one mismatch series={deg_all_one} vs summary={sm['deg_all_one']}")
    if max_gc is not None and abs(max_gc - float(sm["max_gauss_core_rel"])) > 1e-11 + 1e-9 * max_gc:
        raise ValueError(f"{sm['case_id']}: gauss_core mismatch series={max_gc} vs summary={sm['max_gauss_core_rel']}")

    g5_t, g5_branches = None, []
    for r in s:
        if float(r["t"]) >= 5.0:
            break
        fired = []
        if r["deg"] == [0, 0, 0]:
            fired.append("degree_zero")
        if (r["deg"] == [1, 1, 1] and r["r_rms_Bplus"] is not None and r["r_rms_E"] is not None
                and float(r["r_rms_Bplus"]) < 0.70 * r0 and float(r["r_rms_E"]) < 0.70 * r0):
            fired.append("contraction_0.70_prior_to_unwind")
        if float(r["B"]) < 0.85 * B0:
            fired.append("B_loss_0.85")
        if fired:
            g5_t, g5_branches = float(r["t"]), fired
            break

    return {
        "n_samples": len(s),
        "finite_complete": fin_complete,
        "H0": H0,
        "H_final": float(s[-1]["H"]),
        "E_abs_frac": float(s[-1]["E_abs"]) / H0,
        "max_ledger_rel": max_led,
        "B0": B0,
        "max_B_rel_drift": max_dB,
        "max_abs_Bminus_over_Bplus": max_bneg,
        "deg_all_one": deg_all_one,
        "max_deg_ambiguous": max_amb,
        "r_rms_min": min(r_all),
        "r_rms_max": max(r_all),
        "r_rms_late_mean": r_late_mean,
        "r_rms_late_over_r0": r_late_mean / r0,
        "min_f_core": min_fc,
        "max_core_to_sponge": max_xc + 2.0 * r0,
        "sponge_onset": 0.375 * L,
        "max_k4_v2": max_k4v2,
        "max_pre_norm_err": max_pn,
        "max_pre_tang_err": max_pt,
        "max_gauss_core_rel": max_gc,
        "max_gauss_full_rel": max_gf,
        "g5_fired": g5_t is not None,
        "g5_first_t": g5_t,
        "g5_branches_at_first": g5_branches,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="M13.3 lightweight replay and raw-series gate verifier")
    default_sum = Path(__file__).resolve().parent.parent / "data" / "m13_3_summary.json"
    ap.add_argument("--summary", type=Path, default=default_sum)
    ap.add_argument("--full-json", type=Path, default=None, help="Optional full m13_3_primary_results.json for raw-series recomputation")
    ap.add_argument(
        "--mutate",
        choices=[
            "none", "mag_drop", "mag_flip", "gauss_blowup", "c0_pinned", "g6_3d_c0_pinned",
            "hyperbolicity_cross", "sample_gauss_blowup", "sample_drop_interior", "sample_deg_drop",
        ],
        default="none",
    )
    args = ap.parse_args()

    mag_sign = 1.0
    if args.mutate == "mag_drop":
        mag_sign = 0.0
    elif args.mutate == "mag_flip":
        mag_sign = -1.0
    mag_ok, mag_info = check_equatorial_magnetic_force(mag_sign=mag_sign)

    summary = json.loads(args.summary.read_text(encoding="utf-8"), parse_constant=_reject_nonstandard)
    arms = {k: dict(v) for k, v in summary["primary_arms"].items()}
    g6_3d = {k: dict(v) for k, v in summary["g6_3d_summaries"].items()}
    g6_rad = {k: dict(v) for k, v in summary["g6_radial_summaries"].items()}
    total_samples = int(summary["total_primary_samples"])

    if args.full_json is not None:
        raw = json.loads(args.full_json.read_text(encoding="utf-8"), parse_constant=_reject_nonstandard)
        if args.mutate == "sample_gauss_blowup":
            raw["cases"]["R2_A3"]["series"][10]["gauss_core_rel"] = 0.12
        elif args.mutate == "sample_drop_interior":
            del raw["cases"]["R2_A0"]["series"][15]
        elif args.mutate == "sample_deg_drop":
            raw["cases"]["R2_A2"]["series"][20]["deg"] = [0, 0, 0]
        arms = {cid: recompute_case_from_series(obj) for cid, obj in raw["cases"].items()}
        total_samples = sum(v["n_samples"] for v in arms.values())
    elif args.mutate in ("sample_gauss_blowup", "sample_drop_interior", "sample_deg_drop"):
        print(f"[FAIL-CLOSED] Sample mutation {args.mutate} requires --full-json", file=sys.stderr)
        return 1

    if args.mutate == "gauss_blowup":
        arms["R2_A3"]["max_gauss_core_rel"] = 0.08
    elif args.mutate == "c0_pinned":
        arms["R2_C0"]["g5_fired"] = False
        arms["R2_C0"]["g5_first_t"] = None
    elif args.mutate == "g6_3d_c0_pinned":
        g6_3d["G6_R1_C0"]["c0_first_collapse_t"] = None
    elif args.mutate == "hyperbolicity_cross":
        arms["R2_A3"]["max_k4_v2"] = 1.05

    g1_arms = ("R2_A0", "R2_A1", "R2_A2", "R2_A3")
    g1_ok = all(check_g1_arm(arms[c]) for c in g1_arms)

    dt_h = summary["g2_dt_halving"]
    g2_ok = (
        mag_ok
        and bool(summary["unit_tests"]["passed"])
        and bool(summary["direct_compute_rhs_fb_test"]["passed"])
        and all(
            arms[c]["max_ledger_rel"] < 1e-2
            and arms[c]["max_pre_norm_err"] < 1e-5
            and arms[c]["max_pre_tang_err"] < 1e-5
            and arms[c]["max_gauss_core_rel"] < 0.05
            and arms[c]["max_gauss_full_rel"] < 0.05
            for c in g1_arms
        )
        and dt_h["max_ledger_dt1"] < 1e-4
        and dt_h["log2_ledger_ratio"] >= 1.8
        and dt_h["max_r_rms_diff_over_r0"] < 1e-4
        and dt_h["max_phi_diff_over_phi_minus_vac"] < 1e-4
    )

    g3_ok = (
        abs(arms["R2_A0"]["H0"] - M0_REF) < abs(arms["R1_A0"]["H0"] - M0_REF)
        and all(check_g1_arm(arms[f"R1_{a}"]) and check_g1_arm(arms[f"R2_{a}"]) for a in ("A0", "A2", "A3"))
        and all(
            abs(arms[f"R1_{a}"]["r_rms_late_mean"] - arms[f"R2_{a}"]["r_rms_late_mean"]) / arms[f"R2_{a}"]["r_rms_late_mean"] < 0.05
            for a in ("A0", "A2", "A3")
        )
    )

    g4_ok = (
        all(check_g1_arm(arms[f"R1_{a}"]) and check_g1_arm(arms[f"R3_{a}"]) for a in ("A0", "A3"))
        and all(
            abs(arms[f"R1_{a}"]["r_rms_late_mean"] - arms[f"R3_{a}"]["r_rms_late_mean"]) / arms[f"R3_{a}"]["r_rms_late_mean"] < 0.05
            for a in ("A0", "A3")
        )
    )

    g5_ok = (
        arms["R1_C0"]["finite_complete"] and arms["R1_C0"]["g5_fired"] and arms["R1_C0"]["g5_first_t"] < 5.0
        and arms["R2_C0"]["finite_complete"] and arms["R2_C0"]["g5_fired"] and arms["R2_C0"]["g5_first_t"] < 5.0
    )

    # G6(a) full-window no-event & finite coverage on 3D (A0, A2, A3) and radial (A0, A1) per #830 § 3.1
    g6_3d_a_ok = all(
        g6_3d[f"G6_R1_{a}"]["finite_complete"]
        and g6_3d[f"G6_R1_{a}"]["deg_all_one"]
        and g6_3d[f"G6_R1_{a}"]["max_deg_ambiguous"] == 0
        and g6_3d[f"G6_R1_{a}"]["max_B_rel_drift"] < 0.05
        and g6_3d[f"G6_R1_{a}"]["min_f_core"] >= 0.85
        and g6_3d[f"G6_R1_{a}"]["r_rms_min"] >= 0.65 * R0_REF
        and g6_3d[f"G6_R1_{a}"]["r_rms_max"] <= 1.50 * R0_REF
        and abs(g6_3d[f"G6_R1_{a}"]["r_rms_late_mean"] - arms[f"R1_{a}"]["r_rms_late_mean"]) / arms[f"R1_{a}"]["r_rms_late_mean"] < 0.05
        for a in ("A0", "A2", "A3")
    )
    g6_3d_c0_ok = (
        g6_3d["G6_R1_C0"]["finite_complete"]
        and g6_3d["G6_R1_C0"]["c0_first_collapse_t"] is not None
        and g6_3d["G6_R1_C0"]["c0_first_collapse_t"] < 5.0
    )
    g6_rad_a_ok = (
        all(
            g6_rad[c]["finite_complete"]
            and g6_rad[c]["max_B_rel_drift"] < 0.05
            and g6_rad[c]["min_f_core"] >= 0.85
            and g6_rad[c]["r_rms_min"] >= 0.65 * R0_REF
            and g6_rad[c]["r_rms_max"] <= 1.50 * R0_REF
            for c in ("radial_A0_T60", "radial_A1_T60")
        )
        and summary["g6_radial_A0_diff_vs_R1"] < 0.05
        and summary["g6_radial_A1_diff_vs_R2"] < 0.05
    )
    # Score G6(b) radial C0 branch strictly against the literal merged G5 event rule:
    g6_rad_c0_literal_g5_ok = (
        g6_rad["radial_C0_T9"]["finite_complete"]
        and g6_rad["radial_C0_T9"]["c0_first_collapse_t"] is not None
        and g6_rad["radial_C0_T9"]["c0_first_collapse_t"] < 5.0
    )
    g6_literal_ok = g6_3d_a_ok and g6_3d_c0_ok and g6_rad_a_ok and g6_rad_c0_literal_g5_ok

    rc1 = arms["R_C1_C1"]
    ac1_ok = (
        rc1["finite_complete"]
        and rc1["deg_all_one"]
        and rc1["max_deg_ambiguous"] == 0
        and rc1["max_k4_v2"] < 1.0
        and rc1["max_ledger_rel"] < 1e-2
        and (0.50 <= rc1["r_rms_late_over_r0"] <= 0.80)
        and (not rc1["g5_fired"])
        and g6_rad["radial_C1_T9"]["finite_complete"]
        and (g6_rad["radial_C1_T9"]["c0_first_collapse_t"] is None)
    )

    # Exact § 5 Priority 1-5 verdict precedence:
    if not (g2_ok and g3_ok and g4_ok and g5_ok):
        verdict = "INCONCLUSIVE — NUMERICS"
    elif not g6_literal_ok:
        verdict = "AUDIT CONFLICT — UNRESOLVED"
    elif g1_ok:
        verdict = "PERSISTS ON P282 BENCHMARK"
    else:
        verdict = "G1 GATE MISS OR COLLAPSE"

    # Replay succeeds (exit 0) only if all primary G1-G5, 3D G6, radial G6 A0/A1, and A_C1 pass
    # AND the recomputed literal § 5 verdict matches the shipped summary honestly:
    verified_clean = (
        g1_ok and g2_ok and g3_ok and g4_ok and g5_ok
        and g6_3d_a_ok and g6_3d_c0_ok and g6_rad_a_ok and ac1_ok
        and verdict == summary["verdict"]
    )
    out = {
        "mutate": args.mutate,
        "mode": "full_raw_series" if args.full_json else "summary",
        "samples_checked": total_samples,
        "equatorial_mag_force": mag_info,
        "gates": {
            "G1": g1_ok,
            "G2": g2_ok,
            "G3": g3_ok,
            "G4": g4_ok,
            "G5": g5_ok,
            "G6_literal": g6_literal_ok,
            "G6_3d_A": g6_3d_a_ok,
            "G6_3d_C0": g6_3d_c0_ok,
            "G6_radial_A": g6_rad_a_ok,
            "G6_radial_C0_literal_g5": g6_rad_c0_literal_g5_ok,
            "A_C1": ac1_ok,
        },
        "verdict": verdict,
        "matches_shipped_summary": verdict == summary["verdict"],
    }
    print(json.dumps(out, indent=2, allow_nan=False))
    return 0 if verified_clean else 1


if __name__ == "__main__":
    raise SystemExit(main())
