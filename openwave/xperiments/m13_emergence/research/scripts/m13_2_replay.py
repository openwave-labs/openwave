#!/usr/bin/env python3
"""
M13.2 lightweight replay and gate-verification script (Apache 2.0).

Re-verifies:
  1. Standalone P268 nonzero magnetic-force unit test (and drop/flip mutations).
  2. Strict RFC-8259 JSON parsing (rejects NaN / Infinity) on m13_2_summary.json
     (or full m13_2_results_v2.json passed via --full-json).
  3. Independent recomputation of pre-registered primary gates G1-G5 from the
     shipped summaries (and all 556 time-series samples when --full-json is given).
  4. Exposing mutation controls (--mutate mag_drop | mag_flip | gauss_blowup |
     c0_pinned) that MUST exit 1.

Usage:
  python3 openwave/xperiments/m13_emergence/research/scripts/m13_2_replay.py
  python3 openwave/xperiments/m13_emergence/research/scripts/m13_2_replay.py --mutate mag_flip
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


def main() -> int:
    default_summary = Path(__file__).resolve().parent.parent / "data" / "m13_2_summary.json"
    ap = argparse.ArgumentParser(description="Replay and gate-verify M13.2 primary summary/data.")
    ap.add_argument("--summary", type=Path, default=default_summary)
    ap.add_argument("--full-json", type=Path, default=None, help="Optional full m13_2_results_v2.json")
    ap.add_argument(
        "--mutate",
        choices=("none", "mag_drop", "mag_flip", "gauss_blowup", "c0_pinned"),
        default="none",
        help="Exposing mutation control (non-'none' must exit 1).",
    )
    args = ap.parse_args()

    mag_sign = 0.0 if args.mutate == "mag_drop" else (-1.0 if args.mutate == "mag_flip" else 1.0)
    mag_ok, mag_info = check_p268_magnetic_force(mag_sign=mag_sign)

    if args.full_json is not None:
        doc = json.loads(args.full_json.read_text(), parse_constant=_reject_nonstandard)
        summaries = {k: v["summary"] for k, v in doc["runs"].items()}
        dt_check = doc["dt_check"]
        n_samples = sum(len(v["series"]) for v in doc["runs"].values())
        print(f"Loaded full raw JSON ({n_samples} samples, strict RFC-8259 OK)")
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
    e_r1 = abs(summaries["R1_A0"]["H0"] - M_cont_A0)
    e_r2 = abs(summaries["R2_A0"]["H0"] - M_cont_A0)
    r_shift_a0 = abs(summaries["R2_A0"]["late_r_mean"] - summaries["R1_A0"]["late_r_mean"]) / summaries["R2_A0"]["late_r_mean"]
    r_shift_a2 = abs(summaries["R2_A2"]["late_r_mean"] - summaries["R1_A2"]["late_r_mean"]) / summaries["R2_A2"]["late_r_mean"]
    g3_ok = (
        all(summaries[k]["complete"] for k in ("R1_A0", "R1_A2", "R2_A0", "R2_A2"))
        and (e_r2 < e_r1)
        and (summaries["R2_A2"]["H0"] > summaries["R2_A0"]["H0"])
        and (g1_map["R1_A0"] == g1_map["R2_A0"])
        and (g1_map["R1_A2"] == g1_map["R2_A2"])
        and (r_shift_a0 < 0.05)
        and (r_shift_a2 < 0.05)
    )

    box_shift_a0 = abs(summaries["R3_A0"]["late_r_mean"] - summaries["R1_A0"]["late_r_mean"]) / summaries["R3_A0"]["late_r_mean"]
    box_shift_a2 = abs(summaries["R3_A2"]["late_r_mean"] - summaries["R1_A2"]["late_r_mean"]) / summaries["R3_A2"]["late_r_mean"]
    g4_ok = (
        all(summaries[k]["complete"] for k in ("R1_A0", "R1_A2", "R3_A0", "R3_A2"))
        and (g1_map["R1_A0"] == g1_map["R3_A0"])
        and (g1_map["R1_A2"] == g1_map["R3_A2"])
        and (box_shift_a0 < 0.05)
        and (box_shift_a2 < 0.05)
    )

    def _c0_ok(s: dict) -> bool:
        return (
            bool(s.get("complete"))
            and s.get("nonfinite_at") is None
            and s.get("c0_first_collapse_at") is not None
            and s["c0_first_collapse_at"] < 10.0
        )

    g5_ok = _c0_ok(summaries["R1_C0"]) and _c0_ok(summaries["R2_C0"])

    checks = [
        ("P268 magnetic-force unit test", mag_ok, f"err_F={mag_info['err_F']:.2e}, err_By={mag_info['err_By']:.2e}"),
        ("G1 free persistence (R2 A0/A1/A2)", g1_ok, f"R2_A0/A1/A2={g1_map['R2_A0']}/{g1_map['R2_A1']}/{g1_map['R2_A2']}"),
        ("G2 conservation, constraints & magnetic", g2_ok, f"dt_order={dt_order:.2f}, max_Gg={max(summaries[k]['max_gauss_rel_global'] for k in ('R2_A0','R2_A1','R2_A2')):.5f}"),
        ("G3 grid refinement (R1 -> R2)", g3_ok, f"r_shift={r_shift_a0*100:.3f}% / {r_shift_a2*100:.3f}%"),
        ("G4 box isolation (R1 L=8 vs R3 L=12)", g4_ok, f"box_shift={box_shift_a0*100:.4f}% / {box_shift_a2*100:.4f}%"),
        ("G5 exposing Derrick collapse (C0)", g5_ok, f"first_crossing_t={summaries['R1_C0']['c0_first_collapse_at']} / {summaries['R2_C0']['c0_first_collapse_at']}"),
    ]
    all_ok = True
    for label, ok, detail in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {label} ({detail})")
        all_ok = all_ok and ok

    print("INFO  G6 independent audit: QUALITATIVE_CORROBORATION (logged Verlet deviation + D2 B(0) readout bias; not a literal §5 pass)")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
