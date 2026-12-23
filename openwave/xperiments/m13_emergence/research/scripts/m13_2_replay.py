#!/usr/bin/env python3
"""
M13.2 lightweight replay and gate-verification script (Apache 2.0).

Re-verifies:
  1. Standalone P268 nonzero magnetic-force unit test (and drop/flip mutations).
  2. Strict RFC-8259 JSON parsing (rejects NaN / Infinity) on m13_2_summary.json
     (or full m13_2_results_v2.json passed via --full-json).
  3. Independent recomputation of pre-registered primary gates G1-G5 from the
     shipped summaries, or—when --full-json is given—full sample-level
     recomputation of all 9 arms' coverage, ledger, G1/G2 extrema, late means,
     and finite G5 crossings directly from `series` samples (rejecting any
     mismatch against embedded summaries; short dt remains summary-only).
  4. Exposing mutation controls (--mutate mag_drop | mag_flip | gauss_blowup |
     c0_pinned | sample_gauss_blowup | sample_drop_interior | sample_empty)
     that MUST exit 1.

Usage:
  python3 openwave/xperiments/m13_emergence/research/scripts/m13_2_replay.py
  python3 openwave/xperiments/m13_emergence/research/scripts/m13_2_replay.py --mutate mag_flip
  python3 openwave/xperiments/m13_emergence/research/scripts/m13_2_replay.py --full-json m13_2_results_v2.json --mutate sample_drop_interior
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np


def _reject_nonstandard(const: str):
    raise ValueError(f"Nonstandard JSON constant rejected: {const}")


def _cross4(u: np.ndarray, v: np.ndarray, w: np.ndarray) -> np.ndarray:
    u0, u1, u2, u3 = u
    v0, v1, v2, v3 = v
    w0, w1, w2, w3 = w
    m01 = v0 * w1 - v1 * w0
    m02 = v0 * w2 - v2 * w0
    m03 = v0 * w3 - v3 * w0
    m12 = v1 * w2 - v2 * w1
    m13 = v1 * w3 - v3 * w1
    m23 = v2 * w3 - v3 * w2
    return np.array(
        [
            u1 * m23 - u2 * m13 + u3 * m12,
            -(u0 * m23 - u2 * m03 + u3 * m02),
            u0 * m13 - u1 * m03 + u3 * m01,
            -(u0 * m12 - u1 * m02 + u2 * m01),
        ],
        dtype=np.float64,
    )


def check_p268_magnetic_force(mag_sign: float = 1.0) -> tuple[bool, dict]:
    """Recompute the equatorial P268 rotating toroidal backreaction check."""
    r, F, Fp, wp, psip, Om, g_w = 0.7, 1.3, -1.9, -0.8, 0.45, 0.4, 15.0
    Phi = np.array([math.cos(F), math.sin(F), 0.0, 0.0])
    dPhi = np.array([0.0, 0.0, -Om * math.sin(F), 0.0])
    dxPhi = np.array([-math.sin(F) * Fp, math.cos(F) * Fp, 0.0, 0.0])
    dyPhi = np.array([0.0, 0.0, math.sin(F) / r, 0.0])
    dzPhi = np.array([0.0, 0.0, 0.0, math.sin(F) / r])
    E_vec = np.array([-wp, 0.0, 0.0])
    B_vec = np.array([0.0, 0.0, Om * psip / r])
    eF = np.array([-math.sin(F), math.cos(F), 0.0, 0.0])

    inv_2pi2 = 1.0 / (2.0 * math.pi**2)
    c_yz = _cross4(Phi, dyPhi, dzPhi)
    c_zx = _cross4(Phi, dzPhi, dxPhi)
    c_xy = _cross4(Phi, dxPhi, dyPhi)
    c_tx = _cross4(Phi, dPhi, dxPhi)
    c_ty = _cross4(Phi, dPhi, dyPhi)
    c_tz = _cross4(Phi, dPhi, dzPhi)

    By_cur = -float(np.dot(dPhi, c_zx)) * inv_2pi2
    F_int = (-g_w * inv_2pi2) * (
        E_vec[0] * c_yz
        + E_vec[1] * c_zx
        + E_vec[2] * c_xy
        - mag_sign * (B_vec[0] * c_tx + B_vec[1] * c_ty + B_vec[2] * c_tz)
    )
    expected_F = (g_w * inv_2pi2) * (Om**2 * psip - wp) * (math.sin(F) ** 2) / (r**2)
    expected_By = -Om * (Fp * (math.sin(F) ** 2)) / (2.0 * math.pi**2 * r)
    err_F = abs(float(np.dot(F_int, eF)) - expected_F)
    err_By = abs(By_cur - expected_By)
    ok = (err_F < 1e-12) and (err_By < 1e-12)
    return ok, {"err_F": err_F, "err_By": err_By, "mag_sign": mag_sign}


def check_g1_arm(s: dict) -> bool:
    if not s.get("complete") or s.get("nonfinite_at") is not None:
        return False
    req = (
        "B0",
        "max_B_rel",
        "max_B_neg_over_pos",
        "min_r_ratio",
        "max_r_ratio",
        "min_f_core",
        "late_r_mean",
        "r0_B",
        "max_phi0_min",
        "abs_frac",
    )
    if any(s.get(k) is None for k in req):
        return False
    return (
        0.98 <= s["B0"] <= 1.02
        and s["max_B_rel"] < 0.05
        and s["max_B_neg_over_pos"] < 0.02
        and 0.65 <= s["min_r_ratio"]
        and s["max_r_ratio"] <= 1.50
        and s["min_f_core"] >= 0.85
        and abs(s["late_r_mean"] - s["r0_B"]) / s["r0_B"] < 0.10
        and s["max_phi0_min"] < -0.90
        and s["abs_frac"] < 0.10
    )


def check_g2_arm(s: dict) -> bool:
    if not s.get("complete") or s.get("nonfinite_at") is not None:
        return False
    if s.get("max_gauss_rel_core") is None or s.get("max_gauss_rel_global") is None:
        return False
    return (
        s["max_ledger_rel"] < 1e-2
        and s["max_pre_norm_err"] < 1e-5
        and s["max_pre_tang_err"] < 1e-5
        and s["max_gauss_rel_core"] < 0.05
        and s["max_gauss_rel_global"] < 0.05
    )


REGISTERED_CFL = 0.22
# (N, L, arm, T, sample_dt) for each of the 9 pre-registered primary runs
EXPECTED_RUNS: dict[str, tuple[int, float, str, float, float]] = {
    "R1_A0": (64, 8.0, "A0", 30.0, 0.5),
    "R1_A2": (64, 8.0, "A2", 30.0, 0.5),
    "R1_C0": (64, 8.0, "C0", 15.0, 0.25),
    "R2_A0": (96, 8.0, "A0", 30.0, 0.5),
    "R2_A1": (96, 8.0, "A1", 30.0, 0.5),
    "R2_A2": (96, 8.0, "A2", 30.0, 0.5),
    "R2_C0": (96, 8.0, "C0", 15.0, 0.25),
    "R3_A0": (96, 12.0, "A0", 30.0, 0.5),
    "R3_A2": (96, 12.0, "A2", 30.0, 0.5),
}


def _is_finite_num(v: object) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _all_finite_sample(obs: dict, is_coupled: bool) -> bool:
    req = (
        "t",
        "H_tot",
        "H_pos_tot",
        "B_tot",
        "B_pos",
        "B_neg",
        "r_rms_B",
        "r_rms_E",
        "f_core",
        "r_peak",
        "phi0_min",
        "E_abs",
        "ledger_rel",
        "max_pre_norm_err_interval",
        "max_pre_tang_err_interval",
    )
    if any(not _is_finite_num(obs.get(k)) for k in req):
        return False
    for k in ("gauss_rel_core", "gauss_rel_global"):
        v = obs.get(k)
        if is_coupled:
            if not _is_finite_num(v):
                return False
        elif v is not None and not _is_finite_num(v):
            return False
    return True


def _values_match(a: object, b: object, rtol: float = 1e-12) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if _is_finite_num(a) and _is_finite_num(b):
        return abs(float(a) - float(b)) <= rtol * max(1.0, abs(float(a)), abs(float(b)))
    return a == b


def recompute_arm_from_series(
    run_id: str,
    run_obj: dict,
    expected_N: int,
    expected_L: float,
    expected_arm: str,
    expected_T: float,
    expected_sample_dt: float,
) -> tuple[dict, list[str]]:
    """Recompute all summary metrics directly from `series` and verify exact schedule + embedded summary."""
    errors: list[str] = []
    embedded = run_obj.get("summary")
    series = run_obj.get("series")
    is_coupled = expected_arm != "C0"

    if not isinstance(embedded, dict):
        return {"complete": False, "nonfinite_at": None}, [f"{run_id}: missing summary dict"]
    if not isinstance(series, list) or len(series) < 2:
        return {"complete": False, "nonfinite_at": None}, [f"{run_id}: empty or truncated series"]

    h = expected_L / expected_N
    n_steps = int(round(expected_T / (REGISTERED_CFL * h)))
    dt = expected_T / n_steps
    sample_every = max(1, int(round(expected_sample_dt / dt)))
    expected_steps = list(range(0, n_steps, sample_every)) + [n_steps]
    expected_times = [step * dt for step in expected_steps]

    nonfinite_at = None
    prev_t = None
    for idx, obs in enumerate(series):
        if not isinstance(obs, dict) or not _all_finite_sample(obs, is_coupled=is_coupled):
            t_bad = obs.get("t") if isinstance(obs, dict) else None
            nonfinite_at = t_bad if _is_finite_num(t_bad) else -1.0
            errors.append(f"{run_id}: non-finite or missing sample fields at index {idx}")
            break
        t_cur = float(obs["t"])
        if idx == 0:
            if abs(t_cur) > 1e-12:
                errors.append(f"{run_id}: series[0].t={t_cur} != 0.0")
        elif t_cur <= prev_t:
            errors.append(f"{run_id}: non-increasing t at index {idx} ({t_cur} <= {prev_t})")
        prev_t = t_cur

    if nonfinite_at is not None:
        return {"complete": False, "nonfinite_at": nonfinite_at}, errors

    schedule_ok = len(series) == len(expected_times)
    if not schedule_ok:
        errors.append(
            f"{run_id}: series length {len(series)} != expected schedule length {len(expected_times)} "
            f"(N={expected_N}, L={expected_L}, n_steps={n_steps}, sample_every={sample_every})"
        )
    else:
        for idx, (obs, t_exp) in enumerate(zip(series, expected_times)):
            if not _values_match(float(obs["t"]), t_exp, rtol=1e-11):
                schedule_ok = False
                errors.append(
                    f"{run_id}: schedule mismatch at index {idx} (t={obs['t']!r}, expected={t_exp!r})"
                )
                break

    t_end = float(series[-1]["t"])
    complete = schedule_ok and abs(t_end - expected_T) <= 1e-9
    if abs(t_end - expected_T) > 1e-9:
        errors.append(f"{run_id}: final sample t={t_end} does not match expected T={expected_T}")

    s0 = series[0]
    H0 = float(s0["H_tot"])
    H0_pos = float(s0["H_pos_tot"])
    B0 = float(s0["B_tot"])
    r0_B = float(s0["r_rms_B"])
    r0_E = float(s0["r_rms_E"])

    rec_ledgers: list[float] = []
    for idx, obs in enumerate(series):
        rec_l = abs(float(obs["H_tot"]) + float(obs["E_abs"]) - H0) / max(abs(H0), 1e-30)
        if not _values_match(rec_l, obs["ledger_rel"], rtol=1e-11):
            errors.append(
                f"{run_id}: sample[{idx}] ledger_rel mismatch (recomputed={rec_l:.6e}, stored={obs['ledger_rel']:.6e})"
            )
        rec_ledgers.append(rec_l)

    r_vals = [float(s["r_rms_B"]) for s in series]
    f_vals = [float(s["f_core"]) for s in series]
    neg_ratios = [abs(float(s["B_neg"])) / float(s["B_pos"]) for s in series if float(s["B_pos"]) > 1e-12]
    late_vals = [float(s["r_rms_B"]) for s in series if float(s["t"]) >= 0.5 * expected_T]
    if not late_vals:
        errors.append(f"{run_id}: no late-time samples with t >= {0.5 * expected_T}")

    c0_inward_at = None
    c0_charge_loss_at = None
    c0_first_collapse_at = None
    if not is_coupled:
        for obs in series[1:]:
            t_cur = float(obs["t"])
            inward = (float(obs["r_rms_B"]) < 0.70 * r0_B) and (float(obs["r_rms_E"]) < 0.70 * r0_E)
            charge_loss = float(obs["B_tot"]) < 0.85 * B0
            if inward and c0_inward_at is None:
                c0_inward_at = t_cur
            if charge_loss and c0_charge_loss_at is None:
                c0_charge_loss_at = t_cur
            if (inward or charge_loss) and c0_first_collapse_at is None:
                c0_first_collapse_at = t_cur

    rec = {
        "N": expected_N,
        "L": expected_L,
        "h": h,
        "dt": dt,
        "n_steps": n_steps,
        "sample_every": sample_every,
        "arm": expected_arm,
        "T": expected_T,
        "complete": complete,
        "nonfinite_at": nonfinite_at,
        "H0": H0,
        "H0_pos": H0_pos,
        "B0": B0,
        "r0_B": r0_B,
        "r0_E": r0_E,
        "max_B_rel": max(abs(float(s["B_tot"]) - B0) / abs(B0) for s in series),
        "max_B_neg_over_pos": max(neg_ratios) if neg_ratios else None,
        "min_r_ratio": min(r_vals) / r0_B,
        "max_r_ratio": max(r_vals) / r0_B,
        "min_f_core": min(f_vals),
        "late_r_mean": float(np.mean(late_vals)) if late_vals else None,
        "max_phi0_min": max(float(s["phi0_min"]) for s in series),
        "abs_frac": float(series[-1]["E_abs"]) / H0 if (complete and H0 > 0.0) else None,
        "max_ledger_rel": max(rec_ledgers),
        "max_pre_norm_err": max(float(s["max_pre_norm_err_interval"]) for s in series),
        "max_pre_tang_err": max(float(s["max_pre_tang_err_interval"]) for s in series),
        "max_gauss_rel_core": max(float(s["gauss_rel_core"]) for s in series) if is_coupled else None,
        "max_gauss_rel_global": max(float(s["gauss_rel_global"]) for s in series) if is_coupled else None,
        "c0_inward_at": c0_inward_at,
        "c0_charge_loss_at": c0_charge_loss_at,
        "c0_first_collapse_at": c0_first_collapse_at,
    }

    for k, v_rec in rec.items():
        if k not in embedded or not _values_match(v_rec, embedded.get(k), rtol=1e-12):
            errors.append(f"{run_id}: summary mismatch for '{k}' (from_series={v_rec!r}, summary={embedded.get(k)!r})")

    return rec, errors


def main() -> int:
    default_summary = Path(__file__).resolve().parent.parent / "data" / "m13_2_summary.json"
    ap = argparse.ArgumentParser(description="Replay and gate-verify M13.2 primary summary/data.")
    ap.add_argument("--summary", type=Path, default=default_summary)
    ap.add_argument("--full-json", type=Path, default=None, help="Optional full m13_2_results_v2.json")
    ap.add_argument(
        "--mutate",
        choices=(
            "none",
            "mag_drop",
            "mag_flip",
            "gauss_blowup",
            "c0_pinned",
            "sample_gauss_blowup",
            "sample_drop_interior",
            "sample_empty",
        ),
        default="none",
        help="Exposing mutation control (non-'none' must exit 1).",
    )
    args = ap.parse_args()

    mag_sign = 0.0 if args.mutate == "mag_drop" else (-1.0 if args.mutate == "mag_flip" else 1.0)
    mag_ok, mag_info = check_p268_magnetic_force(mag_sign=mag_sign)

    sample_errors: list[str] = []
    if args.mutate in ("sample_gauss_blowup", "sample_drop_interior", "sample_empty") and args.full_json is None:
        print(f"FAIL  --mutate {args.mutate} requires --full-json (fail closed)")
        return 1

    if args.full_json is not None:
        doc = json.loads(args.full_json.read_text(), parse_constant=_reject_nonstandard)
        runs = doc.get("runs", {})
        if args.mutate == "sample_gauss_blowup":
            # Corrupt a single R2_A2 sample while leaving embedded summaries completely untouched.
            runs["R2_A2"]["series"][-1] = dict(runs["R2_A2"]["series"][-1], gauss_rel_core=0.12)
        elif args.mutate == "sample_drop_interior":
            # Delete a single strictly-interior R2_A0 sample (index 4, t=1.98044) keeping summaries untouched.
            runs["R2_A0"]["series"] = [s for idx, s in enumerate(runs["R2_A0"]["series"]) if idx != 4]
        elif args.mutate == "sample_empty":
            # Empty an arm's series while leaving embedded summaries completely untouched.
            runs["R2_A0"]["series"] = []

        summaries: dict[str, dict] = {}
        n_samples = 0
        for run_id, (exp_N, exp_L, exp_arm, exp_T, exp_sdt) in EXPECTED_RUNS.items():
            if run_id not in runs:
                sample_errors.append(f"missing required run '{run_id}'")
                summaries[run_id] = {"complete": False, "nonfinite_at": None}
                continue
            ser = runs[run_id].get("series")
            if isinstance(ser, list):
                n_samples += len(ser)
            rec, errs = recompute_arm_from_series(run_id, runs[run_id], exp_N, exp_L, exp_arm, exp_T, exp_sdt)
            summaries[run_id] = rec
            sample_errors.extend(errs)
        dt_check = doc["dt_check"]
        print(
            f"Loaded full raw JSON ({n_samples} samples recomputed across {len(EXPECTED_RUNS)} arms, "
            "short dt summary-only, strict RFC-8259 OK)"
        )
    else:
        doc = json.loads(args.summary.read_text(), parse_constant=_reject_nonstandard)
        summaries = doc["primary_run_summaries"]
        dt_check = doc["dt_check"]
        print(f"Loaded distilled summary JSON ({args.summary.name}, strict RFC-8259 OK)")

    if args.mutate == "gauss_blowup":
        summaries["R2_A2"] = dict(summaries["R2_A2"], max_gauss_rel_core=0.12)
    if args.mutate == "c0_pinned":
        summaries["R2_C0"] = dict(summaries["R2_C0"], c0_first_collapse_at=None)

    g1_map = {k: check_g1_arm(summaries[k]) for k in ("R1_A0", "R1_A2", "R2_A0", "R2_A1", "R2_A2", "R3_A0", "R3_A2")}
    g1_ok = all(g1_map[k] for k in ("R2_A0", "R2_A1", "R2_A2"))

    d1 = dt_check["dt"]["max_ledger_rel"]
    d2 = dt_check["dt_half"]["max_ledger_rel"]
    dt_order = math.log2(d1 / max(d2, 1e-30))
    g2_ok = (
        all(check_g2_arm(summaries[k]) for k in ("R2_A0", "R2_A1", "R2_A2"))
        and dt_check["dt"]["complete"]
        and dt_check["dt_half"]["complete"]
        and dt_order >= 1.8
        and mag_ok
    )

    M_cont_A0 = 26.75167515
    g3_have = all(
        summaries[k].get("complete") and summaries[k].get("H0") is not None and summaries[k].get("late_r_mean") is not None
        for k in ("R1_A0", "R1_A2", "R2_A0", "R2_A2")
    )
    if g3_have:
        e_r1 = abs(summaries["R1_A0"]["H0"] - M_cont_A0)
        e_r2 = abs(summaries["R2_A0"]["H0"] - M_cont_A0)
        r_shift_a0 = abs(summaries["R2_A0"]["late_r_mean"] - summaries["R1_A0"]["late_r_mean"]) / summaries["R2_A0"]["late_r_mean"]
        r_shift_a2 = abs(summaries["R2_A2"]["late_r_mean"] - summaries["R1_A2"]["late_r_mean"]) / summaries["R2_A2"]["late_r_mean"]
        g3_ok = (
            (e_r2 < e_r1)
            and (summaries["R2_A2"]["H0"] > summaries["R2_A0"]["H0"])
            and (g1_map["R1_A0"] == g1_map["R2_A0"])
            and (g1_map["R1_A2"] == g1_map["R2_A2"])
            and (r_shift_a0 < 0.05)
            and (r_shift_a2 < 0.05)
        )
    else:
        r_shift_a0 = r_shift_a2 = float("nan")
        g3_ok = False

    g4_have = all(
        summaries[k].get("complete") and summaries[k].get("late_r_mean") is not None
        for k in ("R1_A0", "R1_A2", "R3_A0", "R3_A2")
    )
    if g4_have:
        box_shift_a0 = abs(summaries["R3_A0"]["late_r_mean"] - summaries["R1_A0"]["late_r_mean"]) / summaries["R3_A0"]["late_r_mean"]
        box_shift_a2 = abs(summaries["R3_A2"]["late_r_mean"] - summaries["R1_A2"]["late_r_mean"]) / summaries["R3_A2"]["late_r_mean"]
        g4_ok = (
            (g1_map["R1_A0"] == g1_map["R3_A0"])
            and (g1_map["R1_A2"] == g1_map["R3_A2"])
            and (box_shift_a0 < 0.05)
            and (box_shift_a2 < 0.05)
        )
    else:
        box_shift_a0 = box_shift_a2 = float("nan")
        g4_ok = False

    def _c0_ok(s: dict) -> bool:
        return (
            bool(s.get("complete"))
            and s.get("nonfinite_at") is None
            and s.get("c0_first_collapse_at") is not None
            and s["c0_first_collapse_at"] < 10.0
        )

    g5_ok = _c0_ok(summaries["R1_C0"]) and _c0_ok(summaries["R2_C0"])
    max_gg_vals = [summaries[k].get("max_gauss_rel_global") for k in ("R2_A0", "R2_A1", "R2_A2")]
    max_gg_str = f"{max(max_gg_vals):.5f}" if all(_is_finite_num(v) for v in max_gg_vals) else "MISSING"

    checks = [
        ("P268 magnetic-force unit test", mag_ok, f"err_F={mag_info['err_F']:.2e}, err_By={mag_info['err_By']:.2e}"),
        ("G1 free persistence (R2 A0/A1/A2)", g1_ok, f"R2_A0/A1/A2={g1_map['R2_A0']}/{g1_map['R2_A1']}/{g1_map['R2_A2']}"),
        ("G2 conservation, constraints & magnetic", g2_ok, f"dt_order={dt_order:.2f}, max_Gg={max_gg_str}"),
        ("G3 grid refinement (R1 -> R2)", g3_ok, f"r_shift={r_shift_a0*100:.3f}% / {r_shift_a2*100:.3f}%"),
        ("G4 box isolation (R1 L=8 vs R3 L=12)", g4_ok, f"box_shift={box_shift_a0*100:.4f}% / {box_shift_a2*100:.4f}%"),
        ("G5 exposing Derrick collapse (C0)", g5_ok, f"first_crossing_t={summaries['R1_C0'].get('c0_first_collapse_at')} / {summaries['R2_C0'].get('c0_first_collapse_at')}"),
    ]
    if args.full_json is not None:
        checks.insert(
            0,
            (
                "Full-JSON sample recomputation & summary match",
                len(sample_errors) == 0,
                "0 mismatches" if not sample_errors else f"{len(sample_errors)} errors (first: {sample_errors[0]})",
            ),
        )
    all_ok = True
    for label, ok, detail in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {label} ({detail})")
        all_ok = all_ok and ok

    print("INFO  G6 independent audit: QUALITATIVE_CORROBORATION (logged Verlet deviation + D2 B(0) readout bias; not a literal §5 pass)")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
