#!/usr/bin/env python3
"""
M13.8 Raw-Series Hardened Replay & Exposing Mutation Suite (Apache 2.0).

Targets OpenWave M13.8 on pinned v0.2.1 P282/P283 (5f409928a37a2bb99b100a798d293ae198895e66):
  - Row 1      (Charge quantization: static split barrier + B=2->1+1 control + 3D dynamical split-attempt)
  - Rows 13-14 (Baryon structure & gauged currents: 1D radial P283 BVP + external-field probes + 3D cross-check + 3 mutations)
  - Row 16     (Deuteron B=2: multi-seed static binding + 6-gen inertia + Q_d > 0 + 3D dynamical stability + C0/C1 controls)
  - Row 17     (Light nuclei B=3,4: monotonic binding + multi-channel breakup + B=4 3D dynamical persistence + C0 control)

Hardening guarantees (zero trusted precomputed booleans):
  - Strict RFC-8259 JSON parser (rejects NaN, Infinity, -Infinity) with clean error handling on malformed inputs.
  - Binds actual decompressed --input bytes to the required SHA-256 + byte-length receipt entry and verifies
    both pass1 and final archive entries plus exact 40-hex candidate & solver commit pins.
  - Validates full summary fields (priority, verdict, num_ok, audit_ok, phys_ok, all reason lists, and all scalars).
  - Uses frozen #851 § 2.6 reference radii (r_1 = 0.228, r_2 = 0.319, r_4 = 0.400) for dynamical gates,
    Row 1's own B1_ref for Row 1 R2 split fractions, exact d = 1.00 G6-vs-R1 barrier comparison, and per-clause
    side-by-side G6 vs R1_dyn comparisons.
  - Enforces #851 readings 6-7 event-before-post-event-null ordering (rejecting pre-event null including r_rms_E,
    allowing post-event null on C0/C1 controls, G6 runs, and D2_A3_dt2 strictly after own earliest event).
  - Enforces both radial domains (r_max = 7.0 and 9.0), native G6 identities & controls, topology & zero vector
    fields on mut_no_omega, non-negative residuals, and reports both the original one-sided and corrected
    two-sided (r_min + r_max) Noether boundary diagnostics.
  - Strict 4-branch zero-fall-through verdict precedence per row group:
      Priority 1 (IF):      INCONCLUSIVE — NUMERICS
      Priority 2 (ELSE IF): AUDIT CONFLICT — UNRESOLVED
      Priority 3 (ELSE IF): PASSES ON P282 BENCHMARK
      Priority 4 (ELSE):    HONEST NEGATIVE / GATE MISS

Note on CLI exit code: exits 0 iff all four row groups score Priority 3 with zero receipt/summary mismatches;
exits 1 by design whenever any row group is non-P3 (e.g. Row 1 is Priority 1 on both pass1 and final archives).

Usage:
  python3 m13_8_replay.py --run-fixtures
  python3 m13_8_replay.py --input path/to/m13_8_pass1_raw.json.gz --receipt-json ... --data-dir ... --summary-json ...
"""
from __future__ import annotations

import os

for _blas_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ.setdefault(_blas_var, "1")

import argparse
import copy
import gzip
import hashlib
import json
import math
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

# Pinned v0.2.1 P282/P283 constants (f_pi = 1 units; zero fitted baryon parameters)
F_PI_MEV = 92.4
HBAR_C_MEV_FM = 197.3269804
FM_PER_UNIT = HBAR_C_MEV_FM / F_PI_MEV
M_PI_P282 = 139.57 / F_PI_MEV
M_V_P282 = 775.26 / F_PI_MEV
KAPPA4_P282 = 0.0189270
G_OMEGA_P282 = 8.68840
ALPHA_EM = 1.0 / 137.0350228963814
PDG_MU_RATIO = -1.4599
PDG_R2_N_FM2 = -0.1161

# Frozen #851 § 2.6 dynamical reference radii (explicitly used instead of fitted static radii)
R1_FROZEN_REF = 0.228
R2_FROZEN_REF = 0.319
R4_FROZEN_REF = 0.400
# Legacy alias retained for fixture construction clarity
R0_P282 = R1_FROZEN_REF

# Pinned exact 40-hex commit SHAs verified against git rev-parse and #851
EXPECTED_CANDIDATE_PIN = "5f409928a37a2bb99b100a798d293ae198895e66"
EXPECTED_SOLVER_PINS = {
    "pass1_prerun_pin": "f2913704f44babef07cb35a208d270bf7d5662ea",
    "pass1_vram_offload_pin": "c986f27ab96b3476ff556f3531e6390f3605b71a",
    "supplemental_fix_pin": "e5007432e2d1786f3e3666eee9b5cdc4062be661",
}
LEGAL_INPUT_ARCHIVES = ("m13_8_pass1_raw.json", "m13_8_final_raw.json")
RADIAL_ARCHIVE_NAME = "m13_8_p283_radial.json"
REQUIRED_RECEIPT_ARCHIVES = ("m13_8_pass1_raw.json", "m13_8_final_raw.json", RADIAL_ARCHIVE_NAME)
EXPECTED_REGISTERED_PASS1_PRIORITIES = {"row1": 1, "rows13_14": 3, "row16": 1, "row17": 2}
EXPECTED_FRAMING_AUTHORITY = "PR #851 maintainer comment 8121616198 §§ 1-2"

P1_VERDICT = "INCONCLUSIVE — NUMERICS"
P2_VERDICT = "AUDIT CONFLICT — UNRESOLVED"
P3_VERDICT = "PASSES ON P282 BENCHMARK"
P4_VERDICT = "HONEST NEGATIVE / GATE MISS"

EXPECTED_RECEIPT_REGISTERED_VERDICTS = {
    "row1": f"Priority 1: {P1_VERDICT}",
    "rows13_14": f"Priority 3: {P3_VERDICT}",
    "row16": f"Priority 1: {P1_VERDICT}",
    "row17": f"Priority 2: {P2_VERDICT}",
}

_EXT_KEYS = (
    "eta_max_step",
    "ledger_max_step",
    "gauss_core_max_step",
    "gauss_full_max_step",
    "pre_norm_max_step",
    "pre_tang_max_step",
)
_REQ_SNAP_BASE = ("H", "E_abs", "B", "B_plus", "B_minus", "r_rms_Bplus", "r_rms_E", "f_core", "x_c_norm", "eta_max_sample")


def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    return float(np.trapz(y, x))


def _reject_nonstandard(const: str) -> None:
    raise ValueError(f"Nonstandard RFC-8259 JSON constant rejected: {const}")


def _read_raw_or_gz_bytes(path: Path) -> bytes:
    if path.suffix == ".gz" and path.is_file():
        with gzip.open(path, "rb") as fh:
            return fh.read()
    if path.is_file():
        return path.read_bytes()
    gz = path.with_suffix(path.suffix + ".gz")
    if gz.is_file():
        with gzip.open(gz, "rb") as fh:
            return fh.read()
    raise FileNotFoundError(f"JSON file not found: {path} (or {gz})")


def load_strict_json_with_bytes(path: Path) -> tuple[Any, bytes]:
    raw = _read_raw_or_gz_bytes(path)
    obj = json.loads(raw.decode("utf-8"), parse_constant=_reject_nonstandard)
    return obj, raw


def load_strict_json(path: Path) -> Any:
    obj, _ = load_strict_json_with_bytes(path)
    return obj


def loads_strict_json(text: str) -> Any:
    return json.loads(text, parse_constant=_reject_nonstandard)


def is_finite_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def is_nonneg_finite(x: Any) -> bool:
    return is_finite_num(x) and float(x) >= 0.0


def is_int_exact(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _canonical_json_name(path: Path) -> str:
    name = path.name
    if name.endswith(".gz"):
        name = name[:-3]
    return name


def build_archive_framing(input_path: Path | None) -> dict[str, Any]:
    """Bind canonical #851 8121616198 archive_framing metadata to the selected input archive."""
    canon = _canonical_json_name(input_path) if input_path is not None else ""
    if canon == "m13_8_pass1_raw.json":
        return {
            "archive_role": "registered_pass1",
            "authority": EXPECTED_FRAMING_AUTHORITY,
            "registered_pass1_verdicts": dict(EXPECTED_REGISTERED_PASS1_PRIORITIES),
            "note": "Official registered Pass 1 verdicts: Row 1 P1, Rows 13-14 P3, Row 16 P1, Row 17 P2 (1/3/1/2).",
        }
    if canon == "m13_8_final_raw.json":
        return {
            "archive_role": "supplemental_reruns_plus_row1_refinement",
            "authority": EXPECTED_FRAMING_AUTHORITY,
            "registered_pass1_verdicts": dict(EXPECTED_REGISTERED_PASS1_PRIORITIES),
            "note": "Supplemental evidence archive (Row 1 refined grids still P1; Rows 13-14 unchanged Pass 1 P3; Rows 16-17 reruns are SUPPLEMENTAL EVIDENCE ONLY, NOT § 5 Pass 2 and NOT registered P3).",
        }
    return {
        "archive_role": "custom_input",
        "authority": EXPECTED_FRAMING_AUTHORITY,
        "registered_pass1_verdicts": dict(EXPECTED_REGISTERED_PASS1_PRIORITIES),
        "note": "Ad-hoc replay input; registered Pass 1 verdicts are 1/3/1/2 per PR #851 comment 8121616198.",
    }


def verify_receipt(
    data_dir: Path,
    receipt: Any,
    input_bytes: bytes | None = None,
    input_path: Path | None = None,
) -> tuple[bool, list[str]]:
    """Verify receipt structure, exact 40-hex pins, registered framing, all 3 required archives, and --input byte binding."""
    errs: list[str] = []
    if not isinstance(receipt, dict) or not isinstance(receipt.get("files"), dict) or not receipt["files"]:
        return False, ["invalid_receipt_structure"]

    # Exact candidate and solver 40-hex commit pins
    if receipt.get("candidate_pin") != EXPECTED_CANDIDATE_PIN:
        errs.append("receipt_candidate_pin_mismatch")
    spins = receipt.get("solver_pins")
    if not isinstance(spins, dict):
        errs.append("receipt_missing_solver_pins")
    else:
        for pk, expected_sha in EXPECTED_SOLVER_PINS.items():
            if spins.get(pk) != expected_sha:
                errs.append(f"receipt_solver_pin_mismatch:{pk}")

    # Verify registered Pass 1 framing in receipt
    rf = receipt.get("registered_verdict_framing")
    if not isinstance(rf, dict) or rf.get("authority") != EXPECTED_FRAMING_AUTHORITY or rf.get("registered_pass1_verdicts") != EXPECTED_RECEIPT_REGISTERED_VERDICTS:
        errs.append("receipt_registered_framing_mismatch")

    files_map = receipt["files"]
    for req_name in REQUIRED_RECEIPT_ARCHIVES:
        if req_name not in files_map:
            errs.append(f"receipt_missing_required_archive:{req_name}")

    for rel, meta in files_map.items():
        if not isinstance(meta, dict):
            errs.append(f"receipt_bad_entry:{rel}")
            continue
        p_plain = data_dir / rel
        p_gz = p_plain.with_suffix(p_plain.suffix + ".gz") if not rel.endswith(".gz") else p_plain
        try:
            raw = _read_raw_or_gz_bytes(p_plain)
        except (OSError, EOFError, gzip.BadGzipFile) as exc:
            errs.append(f"receipt_read_error:{rel}:{type(exc).__name__}")
            continue
        if meta.get("sha256") != hashlib.sha256(raw).hexdigest():
            errs.append(f"receipt_sha256_mismatch:{rel}")
        if not is_int_exact(meta.get("bytes")) or meta["bytes"] != len(raw):
            errs.append(f"receipt_bytes_mismatch:{rel}")
        if "gz_sha256" in meta or "gz_bytes" in meta:
            if p_gz.is_file():
                try:
                    gz_raw = p_gz.read_bytes()
                    if meta.get("gz_sha256") != hashlib.sha256(gz_raw).hexdigest():
                        errs.append(f"receipt_gz_sha256_mismatch:{rel}")
                    if not is_int_exact(meta.get("gz_bytes")) or meta["gz_bytes"] != len(gz_raw):
                        errs.append(f"receipt_gz_bytes_mismatch:{rel}")
                except OSError as exc:
                    errs.append(f"receipt_gz_read_error:{rel}:{type(exc).__name__}")

    # Bind the actual decompressed --input bytes strictly to one of the two legal scored archives (pass1 / final)
    if input_bytes is not None:
        in_sha = hashlib.sha256(input_bytes).hexdigest()
        in_len = len(input_bytes)
        if input_path is not None:
            canon = _canonical_json_name(input_path)
            if canon not in LEGAL_INPUT_ARCHIVES:
                errs.append(f"receipt_input_not_legal_scored_archive:{canon}")
            elif canon in files_map and isinstance(files_map[canon], dict):
                meta = files_map[canon]
                if meta.get("sha256") != in_sha or meta.get("bytes") != in_len:
                    errs.append(f"receipt_input_bytes_mismatch:{canon}")
            else:
                errs.append(f"receipt_input_entry_missing:{canon}")
        else:
            matched = any(
                isinstance(files_map.get(req), dict)
                and files_map[req].get("sha256") == in_sha
                and files_map[req].get("bytes") == in_len
                for req in LEGAL_INPUT_ARCHIVES
            )
            if not matched:
                errs.append("receipt_input_bytes_unmatched")

    return len(errs) == 0, errs


def verify_summary_payload(
    s_obj: Any,
    verdicts: dict[str, Any],
    scalars: dict[str, Any],
    expected_framing: dict[str, Any] | None = None,
) -> list[str]:
    """Cross-check EVERY field of a committed summary JSON (archive_framing, verdicts, flags, reasons, and scalars)."""
    errs: list[str] = []
    if not isinstance(s_obj, dict) or not isinstance(s_obj.get("verdicts"), dict) or not isinstance(s_obj.get("scalars"), dict):
        return ["summary_invalid_structure"]

    af = s_obj.get("archive_framing")
    if not isinstance(af, dict):
        errs.append("summary_missing_archive_framing")
    else:
        if af.get("authority") != EXPECTED_FRAMING_AUTHORITY:
            errs.append("summary_framing_authority_mismatch")
        if af.get("registered_pass1_verdicts") != EXPECTED_REGISTERED_PASS1_PRIORITIES:
            errs.append("summary_framing_registered_verdicts_mismatch")
        if expected_framing is not None and af.get("archive_role") != expected_framing.get("archive_role"):
            errs.append(f"summary_framing_role_mismatch({af.get('archive_role')}!={expected_framing.get('archive_role')})")

    for rg in ("row1", "rows13_14", "row16", "row17"):
        sv = s_obj["verdicts"].get(rg)
        ov = verdicts[rg]
        if not isinstance(sv, dict):
            errs.append(f"summary_verdict_missing:{rg}")
            continue
        for fld in ("priority", "verdict", "num_ok", "audit_ok", "phys_ok", "num_reasons", "audit_reasons", "phys_reasons"):
            if sv.get(fld) != ov[fld]:
                errs.append(f"summary_field_mismatch:{rg}:{fld}")

    s_sc = s_obj["scalars"]
    if set(s_sc.keys()) != set(scalars.keys()):
        errs.append("summary_scalar_keys_mismatch")
    for k, v in scalars.items():
        vs = s_sc.get(k)
        if not (is_finite_num(vs) and abs(float(vs) - float(v)) <= 1e-10 * max(1.0, abs(float(v)))):
            errs.append(f"summary_scalar_mismatch:{k}")
    return errs


def extract_headline_scalars(data: dict[str, Any]) -> dict[str, Any]:
    """Recompute key headline scalars directly from raw payload for summary cross-checking."""
    sc: dict[str, Any] = {}
    try:
        r13_9 = eval_radial_p283_profile(data["rows13_14"]["radial_rmax9"])
        for k in (
            "mu_ratio_min",
            "mu_ratio_conv",
            "g_A_pcac_full",
            "r2_n_full_fm2",
            "r_p_fm",
            "Delta_N_MeV",
            "delta_E_em_MeV",
            "r_flip_fm",
            "Lam_tot",
            "g_A_rel_diff",
            "g_A_rel_diff_twosided",
        ):
            if k in r13_9 and is_finite_num(r13_9[k]):
                sc[f"rows13_14_{k}"] = float(r13_9[k])
    except Exception:
        pass
    try:
        r2_b1 = data["row16"]["static"]["R2"]["B1"]
        r2_b2t = data["row16"]["static"]["R2"]["B2_seed_torus"]
        r2_b2s = data["row16"]["static"]["R2"]["B2_seed_sep11"]
        e1 = sum(float(r2_b1[c]) for c in ("E2", "E0", "E4", "Ew"))
        e2t = sum(float(r2_b2t[c]) for c in ("E2", "E0", "E4", "Ew"))
        e2s = sum(float(r2_b2s[c]) for c in ("E2", "E0", "E4", "Ew"))
        sc["row16_R2_E1"] = e1
        sc["row16_R2_E2_torus"] = e2t
        sc["row16_R2_E2_sep11"] = e2s
        sc["row16_R2_Delta_cl_MeV"] = (2.0 * e1 - e2t) * F_PI_MEV
        l1 = analyze_inertia_6x6(r2_b1["L_pi"], r2_b1["L_omega"], 1)
        l2 = analyze_inertia_6x6(r2_b2t["L_pi"], r2_b2t["L_omega"], 2)
        if l1["ok"] and l2["ok"]:
            e_n = e1 + 3.0 / (8.0 * l1["Lambda_1"])
            e2_rot = e2t + 1.0 / l2["Theta_perp"]
            sc["row16_R2_Delta_rot_MeV"] = (2.0 * e_n - e2_rot) * F_PI_MEV
        qt = analyze_quadrupole(r2_b2t["Q_ij_fm2"])
        sc["row16_R2_Qd_fm2"] = float(qt["Q_d_lab"])
        sa = data["row16"]["static"]["setA_unbound_ctrl"]
        sc["row16_setA_Delta_cl"] = 2.0 * float(sa["E1"]) - float(sa["E2"])
    except Exception:
        pass
    try:
        r2_b1 = data["row16"]["static"]["R2"]["B1"]
        r2_b2 = data["row16"]["static"]["R2"]["B2_seed_torus"]
        r2_b3 = data["row17"]["static"]["R2"]["B3"]
        r2_b4 = data["row17"]["static"]["R2"]["B4"]
        e1 = sum(float(r2_b1[c]) for c in ("E2", "E0", "E4", "Ew"))
        e2 = sum(float(r2_b2[c]) for c in ("E2", "E0", "E4", "Ew"))
        e3 = sum(float(r2_b3[c]) for c in ("E2", "E0", "E4", "Ew"))
        e4 = sum(float(r2_b4[c]) for c in ("E2", "E0", "E4", "Ew"))
        sc["row17_R2_E3_per_B"] = e3 / 3.0
        sc["row17_R2_E4_per_B"] = e4 / 4.0
        sc["row17_R2_gap3_MeV"] = (e2 + e1 - e3) * F_PI_MEV
        sc["row17_R2_gap4_MeV"] = (min(2.0 * e2, e3 + e1) - e4) * F_PI_MEV
    except Exception:
        pass
    try:
        # Use Row 1's OWN B1_ref (128^3 in supplemental final archive, 120^3 in pass1), NOT Row 16's 120^3 B1!
        r1_r2_b1 = data["row1"]["static"]["R2"]["B1_ref"]
        e1_own = sum(float(r1_r2_b1[c]) for c in ("E2", "E0", "E4", "Ew"))
        pts_z = data["row1"]["static"]["R2"]["split_z"]
        pts_d = data["row1"]["static"]["R2"]["split_diag"]
        sc["row1_R2_B1_ref_E"] = e1_own
        sc["row1_R2_split_z_d12_frac"] = (float(pts_z[-1]["E_fwd"]) - e1_own) / e1_own
        sc["row1_R2_split_diag_d12_frac"] = (float(pts_d[-1]["E_fwd"]) - e1_own) / e1_own
        sc["row1_R2_split_z_d12_hyst_frac"] = abs(float(pts_z[-1]["E_fwd"]) - float(pts_z[-1]["E_bwd"])) / e1_own
        r1_r1_b1 = data["row1"]["static"]["R1"]["B1_ref"]
        e1_r1 = sum(float(r1_r1_b1[c]) for c in ("E2", "E0", "E4", "Ew"))
        pts_z1 = data["row1"]["static"]["R1"]["split_z"]
        sc["row1_R1_split_z_d12_hyst_frac"] = abs(float(pts_z1[-1]["E_fwd"]) - float(pts_z1[-1]["E_bwd"])) / e1_r1
        sc["row1_fd_grad_rel_err"] = float(data["row1"]["fd_grad_rel_err"])
    except Exception:
        pass
    return sc


def _as_matrix(raw: Any, n: int) -> np.ndarray | None:
    if not isinstance(raw, list) or len(raw) != n:
        return None
    rows: list[list[float]] = []
    for row in raw:
        if not isinstance(row, list) or len(row) != n or not all(is_finite_num(v) for v in row):
            return None
        rows.append([float(v) for v in row])
    arr = np.asarray(rows, dtype=np.float64)
    return arr if bool(np.all(np.isfinite(arr))) else None


def _as_vec(raw: Any, min_len: int = 2) -> np.ndarray | None:
    if not isinstance(raw, list) or len(raw) < min_len:
        return None
    if not all(is_finite_num(v) for v in raw):
        return None
    arr = np.asarray(raw, dtype=np.float64)
    return arr if bool(np.all(np.isfinite(arr))) else None


def _deg_equals(raw: Any, target: int) -> bool:
    return (
        isinstance(raw, list)
        and len(raw) == 3
        and all(is_int_exact(v) and v == target for v in raw)
    )


def _deg_all_valid(raw: Any) -> bool:
    return isinstance(raw, list) and len(raw) == 3 and all(is_int_exact(v) for v in raw)


def _valid_extrema_dict(ext: Any, keys: tuple[str, ...] = _EXT_KEYS) -> bool:
    return isinstance(ext, dict) and all(is_nonneg_finite(ext.get(k)) for k in keys)


def analyze_quadrupole(q_raw: Any) -> dict[str, Any]:
    """Recompute axial body eigenvalue Q_body, transverse degeneracy, and Q_d = -(1/5) Q_body from raw 3x3 Q_ij."""
    q = _as_matrix(q_raw, 3)
    if q is None:
        return {"ok": False, "reason": "invalid_Q_ij"}
    sym_err = float(np.max(np.abs(q - q.T)))
    scale = max(float(np.max(np.abs(q))), 1.0)
    if sym_err > 1e-8 * scale:
        return {"ok": False, "reason": f"Q_ij_asymmetric({sym_err:.2e})"}
    eigs = np.sort(np.linalg.eigvalsh(0.5 * (q + q.T)))
    d01 = abs(float(eigs[1] - eigs[0]))
    d12 = abs(float(eigs[2] - eigs[1]))
    if d01 <= d12:
        q_pair = (float(eigs[0]), float(eigs[1]))
        q_body = float(eigs[2])
    else:
        q_pair = (float(eigs[1]), float(eigs[2]))
        q_body = float(eigs[0])
    trans_degen = abs(q_pair[1] - q_pair[0]) / max(abs(q_body), 1e-30)
    q_d_lab = -0.2 * q_body
    max_abs_eig = float(np.max(np.abs(eigs)))
    return {
        "ok": True,
        "eigs": [float(v) for v in eigs],
        "Q_body": q_body,
        "Q_d_lab": q_d_lab,
        "trans_degen": trans_degen,
        "max_abs_eig": max_abs_eig,
    }


def analyze_inertia_6x6(l_pi_raw: Any, l_om_raw: Any, baryon_b: int) -> dict[str, Any]:
    """Recompute L = L_pi + L_omega, symmetry, Lambda_1 (B=1) or Schur complement Theta (B=2)."""
    l_pi = _as_matrix(l_pi_raw, 6)
    l_om = _as_matrix(l_om_raw, 6)
    if l_pi is None or l_om is None:
        return {"ok": False, "reason": "invalid_L_matrices"}
    l_tot = l_pi + l_om
    l_scale = max(float(np.max(np.abs(l_tot))), 1e-12)
    sym_err = float(np.max(np.abs(l_tot - l_tot.T))) / l_scale
    if sym_err >= 1e-8:
        return {"ok": False, "reason": f"L_asymmetric({sym_err:.2e})"}
    l_sym = 0.5 * (l_tot + l_tot.T)
    u_blk = l_sym[:3, :3]
    c_blk = l_sym[:3, 3:]
    v_blk = l_sym[3:, 3:]
    u_eigs = np.sort(np.linalg.eigvalsh(u_blk))
    if float(u_eigs[0]) <= 1e-12:
        return {"ok": False, "reason": "U_not_positive_definite"}

    out: dict[str, Any] = {
        "ok": True,
        "sym_err": sym_err,
        "U_eigs": [float(v) for v in u_eigs],
        "Lambda_1": float(np.trace(u_blk) / 3.0),
    }
    if baryon_b == 2:
        try:
            theta = v_blk - c_blk.T @ np.linalg.solve(u_blk, c_blk)
        except np.linalg.LinAlgError:
            return {"ok": False, "reason": "U_singular_schur"}
        theta = 0.5 * (theta + theta.T)
        t_eigs = np.sort(np.linalg.eigvalsh(theta))
        t_par = float(t_eigs[0])
        t_p1, t_p2 = float(t_eigs[1]), float(t_eigs[2])
        t_perp = 0.5 * (t_p1 + t_p2)
        if t_par < -1e-6 or t_perp <= 1e-12:
            return {"ok": False, "reason": f"Theta_nonphysical({t_par:.3e},{t_perp:.3e})"}
        out.update(
            {
                "Theta_eigs": [float(v) for v in t_eigs],
                "Theta_par": t_par,
                "Theta_perp": t_perp,
                "axial_lock_ratio": abs(t_par) / t_perp,
                "trans_spread": abs(t_p2 - t_p1) / t_perp,
            }
        )
    return out


def eval_static_state(
    state: Any,
    expected_b: int,
    need_inertia: bool = False,
    deg_mismatch_is_phys: bool = False,
) -> dict[str, Any]:
    """Recompute static 3D soliton metrics strictly from raw energy components & tensors.

    When deg_mismatch_is_phys=True, a clean non-ambiguous integer degree != [B,B,B] is reported via
    deg_ok=False (for Priority 4 physical routing per § 3 G16_static/G17_static/G1_static snap-back)
    while ambiguous/non-integer degree always routes to Priority 1 (num_ok=False).
    """
    if not isinstance(state, dict):
        return {"num_ok": False, "deg_ok": False, "reasons": ["missing_static_state"], "phys_reasons": []}
    reasons: list[str] = []
    phys_reasons: list[str] = []
    req_floats = ("E2", "E0", "E4", "Ew", "B_int", "r_rms", "unit_norm_err", "grad_norm_rel")
    for k in req_floats:
        if not is_finite_num(state.get(k)):
            return {"num_ok": False, "deg_ok": False, "reasons": [f"invalid_{k}"], "phys_reasons": []}
    e2, e0, e4, ew = float(state["E2"]), float(state["E0"]), float(state["E4"]), float(state["Ew"])
    e_tot = e2 + e0 + e4 + ew
    b_int = float(state["B_int"])
    r_rms = float(state["r_rms"])
    u_err = float(state["unit_norm_err"])
    g_rel = float(state["grad_norm_rel"])
    amb = state.get("deg_ambiguous_count")
    deg_raw = state.get("deg")

    if not is_int_exact(amb) or amb != 0:
        reasons.append(f"deg_ambiguous({amb})")
    if not _deg_all_valid(deg_raw):
        reasons.append(f"invalid_deg({deg_raw})")
        deg_ok = False
    else:
        deg_ok = _deg_equals(deg_raw, expected_b)
        if not deg_ok:
            if deg_mismatch_is_phys:
                phys_reasons.append(f"wrong_deg({deg_raw}!=B{expected_b})")
            else:
                reasons.append(f"wrong_deg({deg_raw}!=B{expected_b})")
    if u_err < 0.0 or u_err >= 1e-10:
        reasons.append(f"unit_norm({u_err:.2e})")
    if g_rel < 0.0 or g_rel >= 1e-4:
        reasons.append(f"stationarity({g_rel:.2e})")
    if abs(b_int - expected_b) >= 0.02 * max(expected_b, 1):
        reasons.append(f"B_int_drift({b_int:.5f})")
    if r_rms <= 0.0 or e_tot <= 0.0:
        reasons.append("nonpositive_energy_or_radius")

    q_info = analyze_quadrupole(state.get("Q_ij_fm2"))
    if not q_info["ok"]:
        reasons.append(q_info["reason"])

    l_info = None
    if need_inertia:
        l_info = analyze_inertia_6x6(state.get("L_pi"), state.get("L_omega"), expected_b)
        if not l_info["ok"]:
            reasons.append(l_info["reason"])

    return {
        "num_ok": len(reasons) == 0,
        "deg_ok": deg_ok,
        "reasons": reasons,
        "phys_reasons": phys_reasons,
        "E_tot": e_tot,
        "B_int": b_int,
        "r_rms": r_rms,
        "r_rms_fm": r_rms * FM_PER_UNIT,
        "Q": q_info,
        "L": l_info,
    }


def _validate_snap_row(
    row: Any,
    idx: int,
    dt_rec: float,
    check_quadrupole: bool = False,
    expected_extra_keys: tuple[str, ...] = (),
) -> tuple[bool, str]:
    """Validate EVERY recorded field in a dynamical snapshot row inside its gated window."""
    if not isinstance(row, dict) or not is_finite_num(row.get("t")):
        return False, f"nonfinite_t_at_{idx}"
    t_val = float(row["t"])
    if abs(t_val - idx * dt_rec) > 1e-5:
        return False, f"time_grid_mismatch_at_{idx}({t_val}!={idx * dt_rec:.4f})"
    for k in _REQ_SNAP_BASE:
        if not is_finite_num(row.get(k)):
            return False, f"nonfinite_{k}_at_{idx}"
    if float(row["eta_max_sample"]) < 0.0 or float(row["x_c_norm"]) < 0.0 or float(row["r_rms_Bplus"]) < 0.0 or float(row["r_rms_E"]) < 0.0:
        return False, f"negative_diagnostic_at_{idx}"
    if not _deg_all_valid(row.get("deg")):
        return False, f"invalid_deg_at_{idx}"
    if not is_int_exact(row.get("deg_ambiguous_count")) or int(row["deg_ambiguous_count"]) < 0:
        return False, f"invalid_amb_at_{idx}"
    if check_quadrupole or "Q_ij_fm2" in row:
        qi = analyze_quadrupole(row.get("Q_ij_fm2"))
        if not qi["ok"]:
            return False, f"bad_Q_ij_at_{idx}"
    known = {"t", "deg", "deg_ambiguous_count", "Q_ij_fm2"} | set(_REQ_SNAP_BASE)
    extra_keys = (set(expected_extra_keys) | set(row.keys())) - known
    for ek in sorted(extra_keys):
        if not is_finite_num(row.get(ek)):
            return False, f"nonfinite_{ek}_at_{idx}"
    return True, "ok"


def eval_dyn_trajectory(
    run: Any,
    expected_b: int,
    t_end: float,
    dt_rec: float,
    r_ref: float,
    l_box: float,
    h_grid: float | None = None,
    require_dt: bool = False,
    launch_eta_max: float | None = None,
    core_radius_mult: float = 2.0,
    check_quadrupole: bool = False,
    late_only_fcore: bool = False,
    check_radius_band: bool = False,
    is_collapse_ctrl: bool = False,
    is_zero_omega_ctrl: bool = False,
    allow_post_event_nonfinite: bool = False,
) -> dict[str, Any]:
    """Recompute all 3D dynamical metrics strictly from raw snapshot series + per-step extrema.

    Implements #851 § 2.6 and readings 6-7:
      - C0 / D2_C1 controls validate finiteness (including r_rms_E on C0) strictly up to their event;
        post-event null/non-finite fields are allowed.
      - Primary arms detect § 2.6 Class A/B events before rejecting post-event null when
        allow_post_event_nonfinite=True (G6 runs per #851 reading 7), while primary rungs require
        all fields finite throughout per § 2.6.
      - Rejects negative step extrema, invalid dt (> 0.20*h_grid), empty/malformed pre_event_extrema,
        and launch eta0 violations.
    """
    if not isinstance(run, dict):
        return {"num_ok": False, "phys_ok": False, "num_reasons": ["missing_dyn_run"], "phys_reasons": [], "event_t": None, "event_class": None, "sides": {}}

    series = run.get("series")
    step_ext = run.get("step_extrema")
    if not isinstance(series, list) or len(series) < 2:
        return {"num_ok": False, "phys_ok": False, "num_reasons": ["empty_series"], "phys_reasons": [], "event_t": None, "event_class": None, "sides": {}}
    n_exp = int(round(t_end / dt_rec)) + 1
    if len(series) != n_exp:
        return {"num_ok": False, "phys_ok": False, "num_reasons": [f"wrong_sample_count({len(series)}!={n_exp})"], "phys_reasons": [], "event_t": None, "event_class": None, "sides": {}}
    if not isinstance(step_ext, dict):
        return {"num_ok": False, "phys_ok": False, "num_reasons": ["missing_step_extrema"], "phys_reasons": [], "event_t": None, "event_class": None, "sides": {}}

    # Validate dt / n_sub when present (or required on primary runs)
    dt_reasons: list[str] = []
    if require_dt or "dt" in run:
        dt_val = run.get("dt")
        if not is_finite_num(dt_val) or float(dt_val) <= 0.0:
            dt_reasons.append(f"invalid_dt({dt_val})")
        else:
            dt_f = float(dt_val)
            if h_grid is not None and dt_f > 0.20 * h_grid + 1e-12:
                dt_reasons.append(f"dt_exceeds_cfl({dt_f:.5f}>{0.20 * h_grid:.5f})")
            if "n_sub" in run:
                nsub = run.get("n_sub")
                if not is_int_exact(nsub) or nsub < 1 or abs(nsub * dt_f - dt_rec) > 1e-7:
                    dt_reasons.append(f"dt_nsub_mismatch({nsub}*{dt_f}!={dt_rec})")

    extra_keys_0: tuple[str, ...] = tuple(sorted(series[0].keys())) if isinstance(series[0], dict) else ()

    # ------------------------------------------------------------------
    # 1. Collapse control (C0): validate ALL recorded fields strictly up to first_collapse_t < 5.0
    # ------------------------------------------------------------------
    if is_collapse_ctrl:
        c0_reasons: list[str] = list(dt_reasons)
        gc = step_ext.get("gauss_core_max_step")
        gf = step_ext.get("gauss_full_max_step")
        if not is_nonneg_finite(gc) or not is_nonneg_finite(gf) or abs(float(gc)) > 1e-15 or abs(float(gf)) > 1e-15:
            c0_reasons.append("c0_nonzero_gauss_at_gw0")

        ok0, msg0 = _validate_snap_row(series[0], 0, dt_rec, expected_extra_keys=extra_keys_0)
        if not ok0:
            c0_reasons.append(f"c0_pre_collapse_{msg0}")
            return {"num_ok": False, "phys_ok": False, "num_reasons": c0_reasons, "phys_reasons": [], "first_collapse_t": None, "event_t": None, "event_class": None, "sides": {}}

        h0 = float(series[0]["H"])
        b0 = float(series[0]["B"])
        if h0 <= 0.0 or abs(b0) <= 1e-6:
            c0_reasons.append("bad_initial_H_or_B")
            return {"num_ok": False, "phys_ok": False, "num_reasons": c0_reasons, "phys_reasons": [], "first_collapse_t": None, "event_t": None, "event_class": None, "sides": {}}

        first_collapse_t = None
        for idx, row in enumerate(series):
            if idx > 0:
                okr, msgr = _validate_snap_row(row, idx, dt_rec, expected_extra_keys=extra_keys_0)
                if not okr:
                    c0_reasons.append(f"c0_pre_collapse_{msgr}")
                    break
            t_cur = float(row["t"])
            if t_cur < 5.0 - 1e-9:
                deg_dropped = (not _deg_equals(row["deg"], expected_b)) and all(int(v) < expected_b for v in row["deg"])
                b_dropped = float(row["B"]) < 0.85 * b0
                r_shrunk = float(row["r_rms_Bplus"]) < 0.70 * r_ref and float(row["r_rms_E"]) < 0.70 * r_ref
                if deg_dropped or b_dropped or r_shrunk:
                    first_collapse_t = t_cur
                    break  # Post-collapse samples are descriptive and not gated per § 2.6
        if first_collapse_t is None and not any(r.startswith("c0_pre_collapse_") for r in c0_reasons):
            c0_reasons.append("collapse_ctrl_failed_before_5")
        ok = len(c0_reasons) == 0
        return {
            "num_ok": ok,
            "phys_ok": ok,
            "num_reasons": c0_reasons,
            "phys_reasons": [],
            "first_collapse_t": first_collapse_t,
            "event_t": None,
            "event_class": None,
            "sides": {},
        }

    # ------------------------------------------------------------------
    # 2. Zero-omega support control (D2_C1): validate ALL recorded fields strictly over closed [0, t_con]
    # ------------------------------------------------------------------
    if is_zero_omega_ctrl:
        c1_reasons: list[str] = list(dt_reasons)
        gc = step_ext.get("gauss_core_max_step")
        gf = step_ext.get("gauss_full_max_step")
        if not is_nonneg_finite(gc) or not is_nonneg_finite(gf) or abs(float(gc)) > 1e-15 or abs(float(gf)) > 1e-15:
            c1_reasons.append("c1_nonzero_gauss_at_gw0")

        ok0, msg0 = _validate_snap_row(series[0], 0, dt_rec, expected_extra_keys=extra_keys_0)
        if not ok0:
            c1_reasons.append(f"c1_pre_con_{msg0}")
            return {"num_ok": False, "phys_ok": False, "num_reasons": c1_reasons, "phys_reasons": [], "t_con": None, "event_t": None, "event_class": None, "sides": {}}

        h0 = float(series[0]["H"])
        b0 = float(series[0]["B"])
        if h0 <= 0.0 or abs(b0) <= 1e-6:
            c1_reasons.append("bad_initial_H_or_B")
            return {"num_ok": False, "phys_ok": False, "num_reasons": c1_reasons, "phys_reasons": [], "t_con": None, "event_t": None, "event_class": None, "sides": {}}

        con_idx = None
        for idx, row in enumerate(series):
            if idx > 0:
                okr, msgr = _validate_snap_row(row, idx, dt_rec, expected_extra_keys=extra_keys_0)
                if not okr:
                    c1_reasons.append(f"c1_pre_con_{msgr}")
                    break
            if float(row["t"]) < 6.0 - 1e-9 and float(row["r_rms_Bplus"]) < 0.78 * r_ref:
                con_idx = idx
                break  # Post-t_con samples are descriptive and not gated per § 2.6

        if con_idx is None:
            if not any(r.startswith("c1_pre_con_") for r in c1_reasons):
                r_min_all = min(float(r["r_rms_Bplus"]) for r in series)
                c1_reasons.append(f"c1_no_contraction(r_min={r_min_all:.4f})")
        else:
            pre_rows = series[: con_idx + 1]
            if "pre_con_extrema" in run:
                pre_ext = run.get("pre_con_extrema")
                if not _valid_extrema_dict(pre_ext, ("eta_max_step", "ledger_max_step")):
                    c1_reasons.append("c1_invalid_pre_con_extrema")
                    pre_ext = None
            else:
                pre_ext = step_ext if _valid_extrema_dict(step_ext, ("eta_max_step", "ledger_max_step")) else None
                if pre_ext is None:
                    c1_reasons.append("c1_invalid_step_extrema")

            if pre_ext is not None:
                max_eta_con = max(float(pre_ext["eta_max_step"]), max(float(r["eta_max_sample"]) for r in pre_rows))
                max_led_con = max(float(pre_ext["ledger_max_step"]), max(abs(float(r["H"]) + float(r["E_abs"]) - h0) / h0 for r in pre_rows))
                if max_eta_con > 0.999:
                    c1_reasons.append(f"c1_pre_con_eta({max_eta_con:.4f})")
                if max_led_con >= 0.05:
                    c1_reasons.append(f"c1_pre_con_ledger({max_led_con:.4f})")
            if any(int(r["deg_ambiguous_count"]) != 0 for r in pre_rows):
                c1_reasons.append("c1_pre_con_ambiguous")
            if any(not _deg_equals(r["deg"], expected_b) for r in pre_rows):
                c1_reasons.append("c1_pre_con_deg_changed")
            if any(abs(float(r["B"]) - b0) / abs(b0) >= 0.05 for r in pre_rows):
                c1_reasons.append("c1_pre_con_charge_drift")
        ok = len(c1_reasons) == 0
        return {
            "num_ok": ok,
            "phys_ok": ok,
            "num_reasons": c1_reasons,
            "phys_reasons": [],
            "t_con": float(series[con_idx]["t"]) if con_idx is not None else None,
            "event_t": None,
            "event_class": None,
            "sides": {},
        }

    # ------------------------------------------------------------------
    # 3. Primary dynamical arm (detect § 2.6 event BEFORE rejecting post-event null on G6)
    # ------------------------------------------------------------------
    ok0, msg0 = _validate_snap_row(series[0], 0, dt_rec, check_quadrupole=check_quadrupole, expected_extra_keys=extra_keys_0)
    if not ok0:
        return {"num_ok": False, "phys_ok": False, "num_reasons": dt_reasons + [msg0], "phys_reasons": [], "event_t": None, "event_class": None, "sides": {}}

    h0 = float(series[0]["H"])
    b0 = float(series[0]["B"])
    if h0 <= 0.0 or abs(b0) <= 1e-6:
        return {"num_ok": False, "phys_ok": False, "num_reasons": dt_reasons + ["bad_initial_H_or_B"], "phys_reasons": [], "event_t": None, "event_class": None, "sides": {}}

    event_idx: int | None = None
    event_class: str | None = None
    for idx in range(1, len(series)):
        row = series[idx]
        okr, msgr = _validate_snap_row(row, idx, dt_rec, check_quadrupole=check_quadrupole, expected_extra_keys=extra_keys_0)
        if not okr:
            return {"num_ok": False, "phys_ok": False, "num_reasons": dt_reasons + [msgr], "phys_reasons": [], "event_t": None, "event_class": None, "sides": {}}
        t_cur = float(row["t"])
        ev_deg = (not _deg_equals(row["deg"], expected_b)) and (int(row["deg_ambiguous_count"]) == 0)
        ev_b = abs(float(row["B"]) - b0) / abs(b0) >= 0.05
        ev_fc = float(row["f_core"]) < 0.85 and ((not late_only_fcore) or (t_cur >= 0.5 * t_end - 1e-9))
        ev_rad = check_radius_band and (float(row["r_rms_Bplus"]) < 0.70 * r_ref or float(row["r_rms_Bplus"]) > 1.40 * r_ref)
        if ev_deg or ev_b:
            event_idx = idx
            event_class = "A"
            break
        if ev_fc or ev_rad:
            event_idx = idx
            event_class = "B"
            break

    # Validate post-event rows on primary runs (required finite throughout per § 2.6);
    # on G6 runs (allow_post_event_nonfinite=True per #851 reading 7), post-event null is allowed.
    all_rows_finite = True
    if event_idx is not None:
        for idx in range(event_idx + 1, len(series)):
            okr, msgr = _validate_snap_row(series[idx], idx, dt_rec, check_quadrupole=check_quadrupole, expected_extra_keys=extra_keys_0)
            if not okr:
                all_rows_finite = False
                if not allow_post_event_nonfinite:
                    return {
                        "num_ok": False,
                        "phys_ok": False,
                        "num_reasons": dt_reasons + [msgr],
                        "phys_reasons": [],
                        "event_t": float(series[event_idx]["t"]),
                        "event_class": event_class,
                        "sides": {},
                    }
                break

    num_reasons: list[str] = list(dt_reasons)
    phys_reasons: list[str] = []
    sponge_onset = 0.75 * (0.5 * l_box)

    # Pre-event integrity window: strictly before event_idx if event occurred, else full series
    int_rows = series[:event_idx] if event_idx is not None else series
    if event_idx is not None and "pre_event_extrema" in run:
        pre_ext = run.get("pre_event_extrema")
        if not _valid_extrema_dict(pre_ext):
            num_reasons.append("invalid_pre_event_extrema")
            pre_ext = None
    else:
        pre_ext = step_ext if _valid_extrema_dict(step_ext) else None
        if pre_ext is None:
            num_reasons.append("invalid_step_extrema")

    eta0 = float(series[0]["eta_max_sample"])
    if launch_eta_max is not None and eta0 > launch_eta_max:
        num_reasons.append(f"eta0_exceeded({eta0:.4f}>{launch_eta_max:.2f})")

    max_eta = max(float(r["eta_max_sample"]) for r in int_rows)
    max_ledger = max(abs(float(r["H"]) + float(r["E_abs"]) - h0) / h0 for r in int_rows)
    if pre_ext is not None:
        max_eta = max(max_eta, float(pre_ext["eta_max_step"]))
        max_ledger = max(max_ledger, float(pre_ext["ledger_max_step"]))
        max_gc = float(pre_ext["gauss_core_max_step"])
        max_gf = float(pre_ext["gauss_full_max_step"])
        max_pn = float(pre_ext["pre_norm_max_step"])
        max_pt = float(pre_ext["pre_tang_max_step"])
        if max_gc >= 0.05 or max_gf >= 0.05:
            num_reasons.append(f"gauss_residual({max_gc:.3e},{max_gf:.3e})")
        if max_pn >= 1e-5 or max_pt >= 1e-5:
            num_reasons.append(f"pre_proj_defect({max_pn:.2e},{max_pt:.2e})")

    max_amb = max(int(r["deg_ambiguous_count"]) for r in int_rows)
    max_clearance = max(float(r["x_c_norm"]) + core_radius_mult * r_ref for r in int_rows)

    if max_eta > 0.999:
        num_reasons.append(f"eta_exceeded({max_eta:.4f})")
    if max_ledger >= 1e-2:
        num_reasons.append(f"ledger_drift({max_ledger:.2e})")
    if max_amb > 0:
        num_reasons.append(f"deg_ambiguous({max_amb})")
    if abs(b0 - expected_b) >= 0.02 * expected_b:
        num_reasons.append(f"B0_mismatch({b0:.5f})")
    if max_clearance >= sponge_onset:
        num_reasons.append(f"sponge_encroachment({max_clearance:.3f}>={sponge_onset:.3f})")

    # Compute full-trajectory physical metrics when all rows are finite (always true when event_idx is None)
    sides: dict[str, bool] = {}
    e_abs_t = None
    e_abs_frac = None
    r_vals_0 = float(series[0]["r_rms_Bplus"])
    r_min = r_max = r_late_mean = min_fc = min_fc_late = f_core_t = None
    qd_min = qd_late_mean = None

    if all_rows_finite:
        max_db = max(abs(float(r["B"]) - b0) / abs(b0) for r in series)
        max_bneg = max(abs(float(r["B_minus"])) / max(float(r["B_plus"]), 1e-30) for r in series)
        deg_all_ok = all(_deg_equals(r["deg"], expected_b) for r in series)
        e_abs_t = float(series[-1]["E_abs"])
        e_abs_frac = e_abs_t / h0
        min_fc = min(float(r["f_core"]) for r in series)
        late_rows = [r for r in series if float(r["t"]) >= 0.5 * t_end - 1e-9]
        min_fc_late = min(float(r["f_core"]) for r in late_rows)
        f_core_t = float(series[-1]["f_core"])
        r_vals = [float(r["r_rms_Bplus"]) for r in series]
        r_min, r_max = min(r_vals), max(r_vals)
        r_late_mean = float(np.mean([float(r["r_rms_Bplus"]) for r in late_rows]))

        sides["deg_ok"] = deg_all_ok
        sides["b_drift_ok"] = max_db < 0.05
        sides["b_neg_ok"] = max_bneg < 0.02
        sides["e_abs_ok"] = e_abs_frac < 0.10
        sides["stretch_ok"] = r_max > r_vals_0
        sides["f_core_all_ok"] = min_fc >= 0.85
        sides["f_core_late_ok"] = min_fc_late >= 0.85
        sides["r_band_ok"] = (r_min >= 0.70 * r_ref) and (r_max <= 1.40 * r_ref)
        sides["r_late_ok"] = abs(r_late_mean - r_ref) / r_ref < 0.10

        if not deg_all_ok:
            phys_reasons.append("degree_not_preserved")
        if max_db >= 0.05:
            phys_reasons.append(f"B_drift({max_db:.4f})")
        if max_bneg >= 0.02:
            phys_reasons.append(f"B_neg_ratio({max_bneg:.4f})")

        if check_quadrupole:
            qd_series = [analyze_quadrupole(row["Q_ij_fm2"])["Q_d_lab"] for row in series]
            qd_min = min(qd_series)
            qd_0 = qd_series[0]
            late_idx = [i for i, r in enumerate(series) if float(r["t"]) >= 0.5 * t_end - 1e-9]
            qd_late_mean = float(np.mean([qd_series[i] for i in late_idx]))
            sides["qd_pos_ok"] = qd_min > 0.0
            sides["qd_late_ok"] = (qd_0 > 0.0) and (abs(qd_late_mean - qd_0) / max(abs(qd_0), 1e-30) < 0.15)
            if not sides["qd_pos_ok"]:
                phys_reasons.append(f"Qd_nonpositive({qd_min:.5f})")
            if not sides["qd_late_ok"]:
                phys_reasons.append(f"Qd_late_shift({qd_late_mean:.5f}_vs_{qd_0:.5f})")
    else:
        # An event occurred on an allow_post_event_nonfinite run (G6): physical predicate is failed by the event itself
        phys_reasons.append(f"event_class_{event_class}")

    return {
        "num_ok": len(num_reasons) == 0,
        "phys_ok": len(phys_reasons) == 0,
        "num_reasons": num_reasons,
        "phys_reasons": phys_reasons,
        "event_t": float(series[event_idx]["t"]) if event_idx is not None else None,
        "event_class": event_class,
        "H0": h0,
        "B0": b0,
        "eta0": eta0,
        "max_eta": max_eta,
        "max_ledger": max_ledger,
        "E_abs_T": e_abs_t,
        "E_abs_frac": e_abs_frac,
        "r_rms_0": r_vals_0,
        "r_rms_min": r_min,
        "r_rms_max": r_max,
        "r_late_mean": r_late_mean,
        "min_f_core": min_fc,
        "min_f_core_late": min_fc_late,
        "f_core_T": f_core_t,
        "Qd_min": qd_min,
        "Qd_late_mean": qd_late_mean,
        "sides": sides,
    }


def eval_radial_p283_profile(
    prof: Any,
    g_w: float = G_OMEGA_P282,
    k4: float = KAPPA4_P282,
    m_pi: float = M_PI_P282,
    m_v: float = M_V_P282,
) -> dict[str, Any]:
    """Independently integrate ALL P283 baryon observables directly from raw radial profile arrays."""
    if not isinstance(prof, dict):
        return {"ok": False, "reasons": ["missing_radial_profile"]}
    r = _as_vec(prof.get("r"), min_len=200)
    f_arr = _as_vec(prof.get("F"), min_len=200)
    fp = _as_vec(prof.get("Fp"), min_len=200)
    w0 = _as_vec(prof.get("w0"), min_len=200)
    w0p = _as_vec(prof.get("w0p"), min_len=200)
    psi = _as_vec(prof.get("psi"), min_len=200)
    psip = _as_vec(prof.get("psip"), min_len=200)
    if any(x is None for x in (r, f_arr, fp, w0, w0p, psi, psip)):
        return {"ok": False, "reasons": ["invalid_radial_arrays"]}
    assert r is not None and f_arr is not None and fp is not None and w0 is not None and w0p is not None and psi is not None and psip is not None
    n = len(r)
    if any(len(x) != n for x in (f_arr, fp, w0, w0p, psi, psip)) or not bool(np.all(np.diff(r) > 0.0)) or float(r[0]) <= 0.0:
        return {"ok": False, "reasons": ["mismatched_or_nonmonotonic_r"]}

    sf = np.sin(f_arr)
    s2 = sf * sf
    s2f = np.sin(2.0 * f_arr)
    b0 = -(1.0 / (2.0 * math.pi**2)) * (s2 / (r * r)) * fp
    b_tot = 4.0 * math.pi * _trapz(r * r * b0, r)

    w_src = -(4.0 * g_w / (3.0 * math.pi)) * psi * fp * s2
    w_eng = (8.0 * math.pi / 3.0) * (psip * psip + (2.0 / (r * r) + m_v * m_v) * psi * psi)
    lam_tor_src = _trapz(w_src, r)
    lam_tor_eng = _trapz(w_eng, r)
    r2_diff_meas = _trapz((r * r) * (w_eng - w_src), r)
    r2_diff_exact = (8.0 * math.pi / 3.0) * _trapz(psi * psi, r)

    lam_pi_r = (2.0 / 3.0) * s2 * (1.0 + k4 * (fp * fp + s2 / (r * r)))
    lam_pi = 4.0 * math.pi * _trapz(r * r * lam_pi_r, r)
    lam_tor_r = w_src / (4.0 * math.pi * r * r)
    lam_tot = lam_pi + lam_tor_src
    if lam_tot <= 1e-12 or lam_pi <= 1e-12:
        return {"ok": False, "reasons": ["nonpositive_inertia"]}

    rho_i1_full = (lam_pi_r + lam_tor_r) / lam_tot
    rho_i1_trunc = lam_pi_r / lam_pi
    rho_p = 0.5 * (b0 + rho_i1_full)
    rho_n = 0.5 * (b0 - rho_i1_full)
    q_p = 4.0 * math.pi * _trapz(r * r * rho_p, r)
    q_n = 4.0 * math.pi * _trapz(r * r * rho_n, r)

    r2_i0 = 4.0 * math.pi * _trapz((r**4) * b0, r)
    r2_i1_full = 4.0 * math.pi * _trapz((r**4) * rho_i1_full, r)
    r2_i1_trunc = 4.0 * math.pi * _trapz((r**4) * rho_i1_trunc, r)
    r_p_fm = math.sqrt(max(0.5 * (r2_i0 + r2_i1_full), 0.0)) * FM_PER_UNIT
    r2_n_full_fm2 = 0.5 * (r2_i0 - r2_i1_full) * (FM_PER_UNIT**2)
    r2_n_trunc_fm2 = 0.5 * (r2_i0 - r2_i1_trunc) * (FM_PER_UNIT**2)

    sign_idx = np.where((rho_n[:-1] > 0.0) & (rho_n[1:] <= 0.0))[0]
    if len(sign_idx) >= 1:
        k_flip = int(sign_idx[0])
        r_flip_fm = float(r[k_flip]) * FM_PER_UNIT
        q_core = 4.0 * math.pi * _trapz((r[: k_flip + 1] ** 2) * rho_n[: k_flip + 1], r[: k_flip + 1])
        q_shell = 4.0 * math.pi * _trapz((r[k_flip:] ** 2) * rho_n[k_flip:], r[k_flip:])
    else:
        r_flip_fm = float("nan")
        q_core = 0.0
        q_shell = 0.0

    # Electrostatic Coulomb self-energy difference E_EM^p - E_EM^n
    dr = np.diff(r)
    r_min = float(r[0])
    r_max = float(r[-1])

    def _coulomb_mev(rho_arr: np.ndarray) -> float:
        integ = 4.0 * math.pi * (r * r) * rho_arr
        q_enc = np.concatenate(([0.0], np.cumsum(0.5 * (integ[:-1] + integ[1:]) * dr)))
        e_in = _trapz((q_enc * q_enc) / (r * r), r)
        e_tail = float((q_enc[-1] ** 2) / r_max)
        return 0.5 * ALPHA_EM * (e_in + e_tail) * F_PI_MEV

    e_em_p = _coulomb_mev(rho_p)
    e_em_n = _coulomb_mev(rho_n)
    delta_e_em = e_em_p - e_em_n

    # PCAC vs direct Noether axial coupling g_A
    # Preserves original frozen one-sided upper boundary (g_A_rel_diff) AND reports the
    # corrected two-sided (r_min + r_max) boundary diagnostic (g_A_rel_diff_twosided).
    kr_end = m_pi * r_max
    c_tail = float(f_arr[-1]) * (r_max**2) / (1.0 + kr_end)
    int_r3_sf_box = _trapz((r**3) * sf, r)
    g_a_pcac_box = (8.0 * math.pi / 9.0) * (m_pi**2) * int_r3_sf_box
    m_ball = r <= 1.80
    g_a_pcac_ball = (8.0 * math.pi / 9.0) * (m_pi**2) * _trapz((r[m_ball] ** 3) * sf[m_ball], r[m_ball])
    g_a_pcac_full = g_a_pcac_box + (8.0 * math.pi / 9.0) * c_tail * (3.0 + 3.0 * kr_end + kr_end**2)
    g_a_e2 = -(8.0 * math.pi / 9.0) * _trapz(r * r * fp + r * s2f, r)
    g_a_e4 = -(8.0 * math.pi / 9.0) * _trapz(k4 * (2.0 * s2 * fp + r * s2f * (fp * fp + s2 / (r * r))), r)
    g_a_om = -(8.0 * math.pi / 9.0) * _trapz((g_w / (2.0 * math.pi**2)) * r * w0p * s2, r)
    bdy_hi = r_max * (r_max**2 + 2.0 * k4 * float(s2[-1])) * float(fp[-1])
    bdy_lo = r_min * (r_min**2 + 2.0 * k4 * float(s2[0])) * float(fp[0])
    g_a_noether_box = g_a_e2 + g_a_e4 + g_a_om + (8.0 * math.pi / 9.0) * bdy_hi
    g_a_noether_box_twosided = g_a_e2 + g_a_e4 + g_a_om + (8.0 * math.pi / 9.0) * (bdy_hi - bdy_lo)
    g_a_rel_diff = abs(g_a_pcac_box - g_a_noether_box) / max(abs(g_a_pcac_box), 1e-30)
    g_a_rel_diff_twosided = abs(g_a_pcac_box - g_a_noether_box_twosided) / max(abs(g_a_pcac_box), 1e-30)

    # Minimally gauged isovector magnetic-moment identity (entry_801)
    lhs_801 = (8.0 * math.pi / 3.0) * _trapz(g_w * (r**4) * b0 * w0, r)
    rhs_801 = lam_tor_src - (16.0 * math.pi / 3.0) * _trapz(r * psi * w0p, r)
    id_801_err = abs(lhs_801 - rhs_801) / max(abs(lhs_801), 1e-30) if g_w > 0.0 else 0.0
    lam_muv_min = lam_pi + lhs_801
    mu_s_over_v_conv = r2_i0 / (2.0 * lam_tot * lam_tot)
    mu_ratio_conv = (mu_s_over_v_conv + 1.0) / (mu_s_over_v_conv - 1.0)
    mu_s_over_v_min = r2_i0 / (2.0 * lam_tot * lam_muv_min)
    mu_ratio_min = (mu_s_over_v_min + 1.0) / (mu_s_over_v_min - 1.0)
    delta_n_mev = (3.0 / (2.0 * lam_tot)) * F_PI_MEV

    wrong_rad_err = abs(r2_diff_meas - r2_diff_exact) / max(abs(r2_diff_exact), 1e-30) if g_w > 0.0 else 0.0
    tor_src_eng_err = abs(lam_tor_src - lam_tor_eng) / max(abs(lam_tor_src), 1e-30) if g_w > 0.0 else 0.0

    max_vec_field = float(max(np.max(np.abs(w0)), np.max(np.abs(w0p)), np.max(np.abs(psi)), np.max(np.abs(psip))))

    # Independently integrated targets for ALL FIVE uneliminated external-field probes (r_max=7)
    w_tot = (8.0 * math.pi / 3.0) * s2 * (r * r * (1.0 + k4 * (fp * fp)) + k4 * s2) + w_src
    w_norm = w_tot / lam_tot
    probe_f1_target = _trapz(w_norm, r)
    probe_fr2_fm2_target = _trapz(w_norm * (r * r) * (FM_PER_UNIT**2), r)
    probe_core_target = _trapz(w_norm * np.exp(-((r / 0.25) ** 2)), r)
    probe_shell_target = _trapz(w_norm * np.exp(-(((r - 0.50) / 0.18) ** 2)), r)
    probe_mag_target = lam_muv_min

    return {
        "ok": True,
        "r_min": r_min,
        "r_max": r_max,
        "max_vec_field": max_vec_field,
        "B_tot": b_tot,
        "Q_p": q_p,
        "Q_n": q_n,
        "Lam_pi": lam_pi,
        "Lam_tor_src": lam_tor_src,
        "Lam_tor_eng": lam_tor_eng,
        "Lam_tot": lam_tot,
        "tor_src_eng_err": tor_src_eng_err,
        "wrong_rad_err": wrong_rad_err,
        "r_p_fm": r_p_fm,
        "r2_n_full_fm2": r2_n_full_fm2,
        "r2_n_trunc_fm2": r2_n_trunc_fm2,
        "r_flip_fm": r_flip_fm,
        "Q_core": q_core,
        "Q_shell": q_shell,
        "delta_E_em_MeV": delta_e_em,
        "g_A_pcac_full": g_a_pcac_full,
        "g_A_pcac_ball": g_a_pcac_ball,
        "g_A_pcac_box": g_a_pcac_box,
        "g_A_noether_box": g_a_noether_box,
        "g_A_noether_box_twosided": g_a_noether_box_twosided,
        "g_A_rel_diff": g_a_rel_diff,
        "g_A_rel_diff_twosided": g_a_rel_diff_twosided,
        "id_801_err": id_801_err,
        "mu_ratio_min": mu_ratio_min,
        "mu_ratio_conv": mu_ratio_conv,
        "Delta_N_MeV": delta_n_mev,
        "probe_targets": {
            "f1_Q_I1": probe_f1_target,
            "fr2_r2_I1_fm2": probe_fr2_fm2_target,
            "core_probe_num": probe_core_target,
            "shell_probe_num": probe_shell_target,
            "mag_A3_Lam_muV_num": probe_mag_target,
        },
    }


def verify_radial_archive_probes(radial_obj: Any, scored_data: Any) -> tuple[list[str], list[str]]:
    """Tie archived m13_8_p283_radial.json to scored rows13_14 and verify ALL 5 numerical probe responses
    directly against independently integrated targets using true relative error (< 1e-6).

    Returns (num_reasons_for_rows13_14, audit_reasons_for_rows13_14).
    """
    num_errs: list[str] = []
    aud_errs: list[str] = []
    if not isinstance(radial_obj, dict) or not isinstance(scored_data, dict):
        return ["radial_archive_invalid_structure"], []
    r13 = scored_data.get("rows13_14")
    if not isinstance(r13, dict):
        return ["radial_archive_missing_scored_rows13_14"], []

    # Tie profiles & top-level external_field_variations directly to the scored archive
    for k in ("radial_rmax7", "radial_rmax9", "mut_no_omega_profile", "external_field_variations"):
        if radial_obj.get(k) != r13.get(k):
            aud_errs.append(f"radial_archive_mismatch:{k}")

    p7 = eval_radial_p283_profile(radial_obj.get("radial_rmax7"))
    if not p7["ok"]:
        return ["radial_archive_invalid_rmax7"], aud_errs

    diag = radial_obj.get("diagnostics")
    det = diag.get("external_field_variations_detail") if isinstance(diag, dict) else None
    if not isinstance(det, dict):
        return ["radial_archive_missing_ext_var_detail"], aud_errs

    # Cross-check detail f1/fr2 against scored external_field_variations
    scored_ext = r13.get("external_field_variations")
    if isinstance(scored_ext, dict):
        for k in ("f1_Q_I1", "fr2_r2_I1_fm2"):
            if det.get(k) != scored_ext.get(k):
                aud_errs.append(f"radial_archive_detail_mismatch:{k}")

    # Compare ALL FIVE numerical probe responses directly against independently integrated targets (TRUE relative error)
    targets = p7["probe_targets"]
    for key, tgt in targets.items():
        val = det.get(key)
        if not is_finite_num(val):
            num_errs.append(f"radial_probe_{key}_nonfinite")
            continue
        rel_err = abs(float(val) - float(tgt)) / max(abs(float(tgt)), 1e-30)
        if rel_err >= 1e-6:
            num_errs.append(f"radial_probe_{key}_rel_err({rel_err:.3e})")
    return num_errs, aud_errs


def _route_verdict(
    num_ok: bool,
    audit_ok: bool,
    phys_ok: bool,
    num_reasons: list[str],
    audit_reasons: list[str],
    phys_reasons: list[str],
) -> dict[str, Any]:
    """Strict 4-branch zero-fall-through verdict precedence (if / elif / elif / else)."""
    if not num_ok:
        verdict = P1_VERDICT
        priority = 1
    elif not audit_ok:
        verdict = P2_VERDICT
        priority = 2
    elif phys_ok:
        verdict = P3_VERDICT
        priority = 3
    else:
        verdict = P4_VERDICT
        priority = 4
    return {
        "priority": priority,
        "verdict": verdict,
        "num_ok": num_ok,
        "audit_ok": audit_ok,
        "phys_ok": phys_ok,
        "num_reasons": num_reasons,
        "audit_reasons": audit_reasons,
        "phys_reasons": phys_reasons,
    }


def _check_embedded_summary(embedded: Any, recomputed: dict[str, float], tol: float = 1e-5) -> list[str]:
    if embedded is None:
        return []
    if not isinstance(embedded, dict):
        return ["invalid_embedded_summary_type"]
    errs: list[str] = []
    for key, val in recomputed.items():
        if key in embedded:
            if not is_finite_num(embedded[key]):
                errs.append(f"embedded_{key}_nonfinite")
            else:
                ev = float(embedded[key])
                if abs(ev - val) > tol * max(1.0, abs(val)):
                    errs.append(f"embedded_{key}_mismatch({ev:.6g}!={val:.6g})")
    return errs


def _radial_phys_sides(p: dict[str, Any]) -> dict[str, bool]:
    mu_rel_err = abs(p["mu_ratio_min"] - PDG_MU_RATIO) / abs(PDG_MU_RATIO)
    return {
        "r_flip_ok": math.isfinite(p["r_flip_fm"]) and 0.20 < p["r_flip_fm"] < 1.00,
        "core_shell_ok": p["Q_core"] > 0.05 and p["Q_shell"] < -0.05,
        "r2_n_ok": p["r2_n_full_fm2"] < -0.05,
        "r_p_ok": 0.50 <= p["r_p_fm"] <= 1.00,
        "delta_E_em_ok": p["delta_E_em_MeV"] > 0.3,
        "mu_ratio_ok": mu_rel_err < 0.025,
        "g_A_ok": 0.75 <= p["g_A_pcac_full"] <= 1.35,
        "Delta_N_ok": 250.0 <= p["Delta_N_MeV"] <= 450.0,
    }


def evaluate_row1(data: dict[str, Any]) -> dict[str, Any]:
    """Evaluate Row 1: G1_static + G1_dyn + G6_R1."""
    num_reasons: list[str] = []
    audit_reasons: list[str] = []
    phys_reasons: list[str] = []

    r1_blk = data.get("row1")
    if not isinstance(r1_blk, dict):
        return _route_verdict(False, False, False, ["missing_row1_block"], [], [])

    fd_err = r1_blk.get("fd_grad_rel_err")
    if not is_nonneg_finite(fd_err) or float(fd_err) >= 1e-8:
        num_reasons.append(f"fd_grad_err({fd_err})")

    # Static R1 & R2 split barriers, snap-back, and B=2->1+1 positive control
    static_blk = r1_blk.get("static")
    if not isinstance(static_blk, dict):
        static_blk = {}
    r1_barrier_peak: dict[str, float] = {}
    r1_barrier_d1: dict[str, float] = {}
    r1_snap_sides: dict[str, dict[str, bool]] = {}

    for rung in ("R1", "R2"):
        rb = static_blk.get(rung)
        if not isinstance(rb, dict):
            num_reasons.append(f"missing_row1_static_{rung}")
            continue
        b1_ref = eval_static_state(rb.get("B1_ref"), expected_b=1)
        if not b1_ref["num_ok"]:
            num_reasons.extend([f"{rung}_B1_{x}" for x in b1_ref["reasons"]])
            continue
        e1, r1 = b1_ref["E_tot"], b1_ref["r_rms"]

        for axis in ("z", "diag"):
            ladder = rb.get(f"split_{axis}")
            if not isinstance(ladder, list) or len(ladder) != 4:
                num_reasons.append(f"{rung}_split_{axis}_bad_ladder")
                continue
            d_exp = [0.60, 0.80, 1.00, 1.20]
            max_exc = -1e30
            d1_exc = None
            for idx, pt in enumerate(ladder):
                if not isinstance(pt, dict):
                    num_reasons.append(f"{rung}_{axis}_pt{idx}_invalid")
                    continue
                req = ("d", "E_fwd", "E_bwd", "m_plus", "m_minus", "centroid_err", "lobe_occupancy", "min_phi0_cut")
                if not all(is_finite_num(pt.get(k)) for k in req):
                    num_reasons.append(f"{rung}_{axis}_pt{idx}_nonfinite")
                    continue
                if abs(float(pt["d"]) - d_exp[idx]) > 1e-6:
                    num_reasons.append(f"{rung}_{axis}_pt{idx}_wrong_d")
                if not _deg_equals(pt.get("deg"), 1) or pt.get("deg_ambiguous_count") != 0:
                    num_reasons.append(f"{rung}_{axis}_pt{idx}_bad_deg")
                if abs(float(pt["m_plus"]) - float(pt["m_minus"])) > 0.02:
                    num_reasons.append(f"{rung}_{axis}_pt{idx}_imbalance")
                if float(pt["centroid_err"]) < 0.0 or float(pt["centroid_err"]) > 0.03:
                    num_reasons.append(f"{rung}_{axis}_pt{idx}_centroid")
                if float(pt["lobe_occupancy"]) < 0.60:
                    num_reasons.append(f"{rung}_{axis}_pt{idx}_occupancy")
                e_fwd, e_bwd = float(pt["E_fwd"]), float(pt["E_bwd"])
                if abs(e_fwd - e_bwd) > 0.02 * e1:
                    num_reasons.append(f"{rung}_{axis}_pt{idx}_hysteresis")
                exc_pt = min(e_fwd, e_bwd) - e1
                max_exc = max(max_exc, exc_pt)
                if idx == 2:
                    d1_exc = (e_fwd - e1) / e1
                # Symmetric-path bridge code check (Integrity/controls P1 per #851)
                if float(pt["min_phi0_cut"]) > 0.0 or pt.get("cap_status") != "undefined":
                    num_reasons.append(f"{rung}_{axis}_pt{idx}_bridge_code_check({pt.get('cap_status')})")
            if max_exc <= 0.15 * e1:
                phys_reasons.append(f"{rung}_{axis}_barrier_too_low({max_exc / e1:.3f})")
            if axis == "z":
                r1_barrier_peak[rung] = max_exc / e1
                if d1_exc is not None:
                    r1_barrier_d1[rung] = d1_exc

        # Unbiased release snap-back at d = 1.00
        snap = eval_static_state(rb.get("snapback_d1"), expected_b=1)
        if not snap["num_ok"]:
            num_reasons.extend([f"{rung}_snap_{x}" for x in snap["reasons"]])
        else:
            e_ok = abs(snap["E_tot"] - e1) / e1 < 0.01
            r_ok = abs(snap["r_rms"] - r1) / r1 < 0.10
            r1_snap_sides[rung] = {"snap_E_ok": e_ok, "snap_r_ok": r_ok}
            if not e_ok:
                phys_reasons.append(f"{rung}_snap_E_miss")
            if not r_ok:
                phys_reasons.append(f"{rung}_snap_r_miss")

        # Positive B = 2 -> 1 + 1 control (MUST be vacuum-cappable integer +1, +1)
        ctrl = rb.get("B2_split_ctrl")
        if not isinstance(ctrl, dict) or not all(is_finite_num(ctrl.get(k)) for k in ("E_sep", "min_phi0_cut")):
            num_reasons.append(f"{rung}_B2_split_ctrl_missing")
        else:
            ctrl_ok = (
                ctrl.get("cap_status") == "admissible"
                and float(ctrl["min_phi0_cut"]) > 0.15
                and _deg_equals(ctrl.get("half_deg_L"), 1)
                and _deg_equals(ctrl.get("half_deg_R"), 1)
                and ctrl.get("deg_ambiguous_count") == 0
                and abs(float(ctrl["E_sep"]) - 2.0 * e1) / (2.0 * e1) < 0.08
            )
            if not ctrl_ok:
                num_reasons.append(f"{rung}_B2_split_ctrl_failed")

    # Dynamical split-attempt runs on R1_dyn, R2_dyn, and R3_dyn (S1_sup_z)
    dyn_blk = r1_blk.get("dynamical")
    if not isinstance(dyn_blk, dict):
        dyn_blk = {}
    dyn_res: dict[str, dict[str, Any]] = {}
    dyn_specs = [
        ("R1_dyn_S1_sub_z", 4.8, 4.8 / 80.0, 12.0, 0.25, "sub"),
        ("R1_dyn_S1_sub_diag", 4.8, 4.8 / 80.0, 12.0, 0.25, "sub"),
        ("R1_dyn_S1_sup_z", 4.8, 4.8 / 80.0, 12.0, 0.25, "sup"),
        ("R1_dyn_S1_C0", 4.8, 4.8 / 80.0, 6.0, 0.05, "c0"),
        ("R2_dyn_S1_sub_z", 4.8, 4.8 / 112.0, 12.0, 0.25, "sub"),
        ("R2_dyn_S1_sup_z", 4.8, 4.8 / 112.0, 12.0, 0.25, "sup"),
        ("R2_dyn_S1_C0", 4.8, 4.8 / 112.0, 6.0, 0.05, "c0"),
        ("R3_dyn_S1_sup_z", 6.0, 6.0 / 100.0, 12.0, 0.25, "sup"),
    ]
    for name, l_box, h_g, t_end, dt_rec, kind in dyn_specs:
        run = dyn_blk.get(name)
        res = eval_dyn_trajectory(
            run,
            expected_b=1,
            t_end=t_end,
            dt_rec=dt_rec,
            r_ref=R1_FROZEN_REF,
            l_box=l_box,
            h_grid=h_g,
            require_dt=True,
            launch_eta_max=(0.45 if kind in ("sub", "sup") else None),
            core_radius_mult=2.0,
            late_only_fcore=(kind in ("sub", "sup")),
            is_collapse_ctrl=(kind == "c0"),
            allow_post_event_nonfinite=False,
        )
        dyn_res[name] = res
        if not res["num_ok"]:
            num_reasons.extend([f"{name}:{x}" for x in res["num_reasons"]])
        if not res["phys_ok"]:
            phys_reasons.extend([f"{name}:{x}" for x in res["phys_reasons"]])
        if kind in ("sub", "sup") and res["num_ok"]:
            if kind == "sub":
                if not res["sides"].get("e_abs_ok", False):
                    phys_reasons.append(f"{name}:E_abs_high")
                if not res["sides"].get("stretch_ok", False):
                    phys_reasons.append(f"{name}:no_transient_stretch")
                if not res["sides"].get("f_core_late_ok", False):
                    phys_reasons.append(f"{name}:rebound_f_core_low")
                if not res["sides"].get("r_late_ok", False):
                    phys_reasons.append(f"{name}:late_radius_off")
            elif kind == "sup":
                e_kick = run.get("E_kick") if isinstance(run, dict) else None
                if not is_finite_num(e_kick) or float(e_kick) <= 0.0:
                    num_reasons.append(f"{name}:missing_E_kick")
                else:
                    shed_frac = res["E_abs_T"] / float(e_kick)
                    res["shed_frac"] = shed_frac
                    res["sides"]["shedding_ok"] = shed_frac >= 0.10
                    if not res["sides"]["shedding_ok"]:
                        phys_reasons.append(f"{name}:low_radiative_shedding")
                if not res["sides"].get("f_core_late_ok", False):
                    phys_reasons.append(f"{name}:late_core_delocalized")

    # Single-grid S1_sub_diag event allowed only if S1_sub_z reproduces same class on R1_dyn & R2_dyn
    if dyn_res["R1_dyn_S1_sub_diag"]["num_ok"] and dyn_res["R1_dyn_S1_sub_diag"]["event_class"] is not None:
        cd = dyn_res["R1_dyn_S1_sub_diag"]["event_class"]
        if not (
            dyn_res["R1_dyn_S1_sub_z"]["num_ok"]
            and dyn_res["R2_dyn_S1_sub_z"]["num_ok"]
            and dyn_res["R1_dyn_S1_sub_z"]["event_class"] == cd
            and dyn_res["R2_dyn_S1_sub_z"]["event_class"] == cd
        ):
            num_reasons.append("R1_dyn_S1_sub_diag:single_grid_event_unverified")

    # Multi-rung event class agreement & persistent-only quantitative shifts
    if dyn_res["R1_dyn_S1_sub_z"]["num_ok"] and dyn_res["R2_dyn_S1_sub_z"]["num_ok"]:
        c1, c2 = dyn_res["R1_dyn_S1_sub_z"]["event_class"], dyn_res["R2_dyn_S1_sub_z"]["event_class"]
        if c1 != c2:
            num_reasons.append(f"S1_sub_z_event_class_disagree({c1}!={c2})")
        elif c1 is None:
            r_r1 = dyn_res["R1_dyn_S1_sub_z"]["r_late_mean"]
            r_r2 = dyn_res["R2_dyn_S1_sub_z"]["r_late_mean"]
            if abs(r_r2 - r_r1) / r_r2 >= 0.05:
                num_reasons.append(f"S1_sub_z_refinement_shift({abs(r_r2 - r_r1) / r_r2:.4f})")
    if dyn_res["R1_dyn_S1_sup_z"]["num_ok"] and dyn_res["R2_dyn_S1_sup_z"]["num_ok"] and dyn_res["R3_dyn_S1_sup_z"]["num_ok"]:
        c1 = dyn_res["R1_dyn_S1_sup_z"]["event_class"]
        c2 = dyn_res["R2_dyn_S1_sup_z"]["event_class"]
        c3 = dyn_res["R3_dyn_S1_sup_z"]["event_class"]
        if not (c1 == c2 == c3):
            num_reasons.append(f"S1_sup_z_event_class_disagree({c1},{c2},{c3})")
        elif c1 is None:
            r_r1 = dyn_res["R1_dyn_S1_sup_z"]["r_late_mean"]
            r_r3 = dyn_res["R3_dyn_S1_sup_z"]["r_late_mean"]
            if abs(r_r3 - r_r1) / r_r3 >= 0.05:
                num_reasons.append(f"S1_sup_z_box_radius_shift({abs(r_r3 - r_r1) / r_r3:.4f})")
            e_r1 = dyn_res["R1_dyn_S1_sup_z"]["E_abs_T"]
            e_r3 = dyn_res["R3_dyn_S1_sup_z"]["E_abs_T"]
            if abs(e_r3 - e_r1) / max(abs(e_r1), 1e-12) >= 0.15:
                num_reasons.append(f"S1_sup_z_box_shedding_shift({abs(e_r3 - e_r1) / max(abs(e_r1), 1e-12):.4f})")

    # Independent G6 audit for Row 1
    g6_all = data.get("g6_audit")
    if not isinstance(g6_all, dict) or g6_all.get("equation_to_code_fidelity") is not True:
        audit_reasons.append("g6_equation_to_code_fidelity_failed")
    g6_r1 = g6_all.get("row1") if isinstance(g6_all, dict) else None
    if not isinstance(g6_r1, dict):
        audit_reasons.append("missing_g6_row1")
    else:
        g6_b1 = eval_static_state(g6_r1.get("B1_ref"), expected_b=1)
        g6_snap = eval_static_state(g6_r1.get("snapback_d1"), expected_b=1)
        g6_pt = g6_r1.get("split_z_d1")
        g6_b2c = g6_r1.get("B2_split_ctrl")
        if not g6_b1["num_ok"] or not g6_snap["num_ok"] or not isinstance(g6_pt, dict) or not isinstance(g6_b2c, dict):
            audit_reasons.append("g6_row1_static_native_fail")
        else:
            # G6 split_z_d1: enforce exact d = 1.00 and compare against primary R1 d = 1.00 (NOT peak d = 1.20!)
            if not all(is_finite_num(g6_pt.get(k)) for k in ("d", "E_fwd", "min_phi0_cut")):
                audit_reasons.append("g6_row1_split_d1_nonfinite")
            else:
                if abs(float(g6_pt["d"]) - 1.00) > 1e-6:
                    audit_reasons.append(f"g6_row1_split_d1_wrong_d({g6_pt['d']})")
                g6_exc = (float(g6_pt["E_fwd"]) - g6_b1["E_tot"]) / g6_b1["E_tot"]
                if "R1" in r1_barrier_d1:
                    p_exc_d1 = r1_barrier_d1["R1"]
                    if abs(g6_exc - p_exc_d1) > 0.15 * max(abs(p_exc_d1), 1e-6):
                        audit_reasons.append("g6_row1_barrier_disagree")
                    if (g6_exc > 0.15) != (p_exc_d1 > 0.15):
                        audit_reasons.append("g6_row1_barrier_side_flip")
                if g6_pt.get("cap_status") != "undefined" or float(g6_pt["min_phi0_cut"]) > 0.0:
                    audit_reasons.append("g6_row1_cap_disagree")

            # G6 snapback_d1 physical side checks vs primary R1
            g6_snap_e_ok = abs(g6_snap["E_tot"] - g6_b1["E_tot"]) / g6_b1["E_tot"] < 0.01
            g6_snap_r_ok = abs(g6_snap["r_rms"] - g6_b1["r_rms"]) / g6_b1["r_rms"] < 0.10
            if "R1" in r1_snap_sides:
                if g6_snap_e_ok != r1_snap_sides["R1"]["snap_E_ok"]:
                    audit_reasons.append("g6_row1_snap_E_side_flip")
                if g6_snap_r_ok != r1_snap_sides["R1"]["snap_r_ok"]:
                    audit_reasons.append("g6_row1_snap_r_side_flip")
            elif not (g6_snap_e_ok and g6_snap_r_ok):
                audit_reasons.append("g6_row1_snap_fail")

            # G6 B2_split_ctrl full native check (including min_phi0_cut, amb, and E_sep)
            g6_b2_ok = (
                all(is_finite_num(g6_b2c.get(k)) for k in ("E_sep", "min_phi0_cut"))
                and g6_b2c.get("cap_status") == "admissible"
                and float(g6_b2c["min_phi0_cut"]) > 0.15
                and _deg_equals(g6_b2c.get("half_deg_L"), 1)
                and _deg_equals(g6_b2c.get("half_deg_R"), 1)
                and g6_b2c.get("deg_ambiguous_count") == 0
                and abs(float(g6_b2c["E_sep"]) - 2.0 * g6_b1["E_tot"]) / (2.0 * g6_b1["E_tot"]) < 0.08
            )
            if not g6_b2_ok:
                audit_reasons.append("g6_row1_B2_ctrl_fail")

        for g6_name, p_name, t_end, dt_rec, kind in [
            ("S1_sub_z", "R1_dyn_S1_sub_z", 12.0, 0.25, "sub"),
            ("S1_sup_z", "R1_dyn_S1_sup_z", 12.0, 0.25, "sup"),
            ("S1_C0", "R1_dyn_S1_C0", 6.0, 0.05, "c0"),
        ]:
            g_run = g6_r1.get(g6_name)
            gres = eval_dyn_trajectory(
                g_run,
                expected_b=1,
                t_end=t_end,
                dt_rec=dt_rec,
                r_ref=R1_FROZEN_REF,
                l_box=4.8,
                h_grid=4.8 / 80.0,
                require_dt=False,
                launch_eta_max=(0.45 if kind in ("sub", "sup") else None),
                core_radius_mult=2.0,
                late_only_fcore=(kind in ("sub", "sup")),
                is_collapse_ctrl=(kind == "c0"),
                allow_post_event_nonfinite=(kind != "c0"),
            )
            if not gres["num_ok"]:
                audit_reasons.append(f"g6_{g6_name}_native_fail")
            elif kind != "c0" and dyn_res[p_name]["num_ok"]:
                pres = dyn_res[p_name]
                if gres["event_class"] != pres["event_class"]:
                    audit_reasons.append(f"g6_{g6_name}_event_class_disagree")
                elif gres["event_class"] is None:
                    # Compare EVERY audited predicate individually against R1_dyn
                    if kind == "sub":
                        check_keys = ("deg_ok", "b_drift_ok", "b_neg_ok", "e_abs_ok", "stretch_ok", "f_core_late_ok", "r_late_ok")
                    else:
                        e_kick_g = g_run.get("E_kick") if isinstance(g_run, dict) else None
                        if not is_finite_num(e_kick_g) or float(e_kick_g) <= 0.0:
                            audit_reasons.append(f"g6_{g6_name}_missing_E_kick")
                        else:
                            g_shed = gres["E_abs_T"] / float(e_kick_g)
                            gres["sides"]["shedding_ok"] = g_shed >= 0.10
                            if "shed_frac" in pres and abs(g_shed - pres["shed_frac"]) / max(abs(pres["shed_frac"]), 1e-12) > 0.15:
                                audit_reasons.append(f"g6_{g6_name}_shedding_disagree")
                        check_keys = ("deg_ok", "b_drift_ok", "b_neg_ok", "f_core_late_ok", "shedding_ok")
                    for sk in check_keys:
                        if sk in pres["sides"] and sk in gres["sides"] and gres["sides"][sk] != pres["sides"][sk]:
                            audit_reasons.append(f"g6_{g6_name}_side_flip_{sk}")
                    if abs(gres["r_late_mean"] - pres["r_late_mean"]) / pres["r_late_mean"] > 0.05:
                        audit_reasons.append(f"g6_{g6_name}_radius_disagree")

    recomp_summary = {}
    if "R2" in r1_barrier_peak:
        recomp_summary["R2_barrier_over_E1"] = r1_barrier_peak["R2"]
    if dyn_res["R2_dyn_S1_sub_z"]["num_ok"] and dyn_res["R2_dyn_S1_sub_z"]["r_late_mean"] is not None:
        recomp_summary["R2_S1_sub_r_late"] = dyn_res["R2_dyn_S1_sub_z"]["r_late_mean"]
    audit_reasons.extend(_check_embedded_summary(r1_blk.get("embedded_summary"), recomp_summary))

    return _route_verdict(len(num_reasons) == 0, len(audit_reasons) == 0, len(phys_reasons) == 0, num_reasons, audit_reasons, phys_reasons)


def evaluate_rows13_14(data: dict[str, Any]) -> dict[str, Any]:
    """Evaluate Rows 13 & 14: radial P283 raw quadrature + external-field probes + 3D cross-check + 3 mutations + G6."""
    num_reasons: list[str] = []
    audit_reasons: list[str] = []
    phys_reasons: list[str] = []

    blk = data.get("rows13_14")
    if not isinstance(blk, dict):
        return _route_verdict(False, False, False, ["missing_rows13_14_block"], [], [])

    p7 = eval_radial_p283_profile(blk.get("radial_rmax7"))
    p9 = eval_radial_p283_profile(blk.get("radial_rmax9"))
    if not p7["ok"] or not p9["ok"]:
        return _route_verdict(False, False, False, ["invalid_radial_profiles"], [], [])

    # Enforce BOTH distinct radial domains r_max = 7.0 and r_max = 9.0
    if abs(p7["r_max"] - 7.0) > 1e-3 or p7["r_min"] > 2e-3:
        num_reasons.append(f"rmax7_wrong_domain({p7['r_min']:.4g},{p7['r_max']:.4g})")
    if abs(p9["r_max"] - 9.0) > 1e-3 or p9["r_min"] > 2e-3:
        num_reasons.append(f"rmax9_wrong_domain({p9['r_min']:.4g},{p9['r_max']:.4g})")

    # Exact integral & identity code checks (Priority 1 if failed)
    for tag, p in (("rmax7", p7), ("rmax9", p9)):
        if abs(p["B_tot"] - 1.0) >= 1e-5:
            num_reasons.append(f"{tag}_B_tot({p['B_tot']:.6f})")
        if abs(p["Q_p"] - 1.0) >= 1e-5 or abs(p["Q_n"]) >= 1e-5:
            num_reasons.append(f"{tag}_Qp_Qn({p['Q_p']:.6f},{p['Q_n']:.6f})")
        if p["tor_src_eng_err"] >= 1e-5:
            num_reasons.append(f"{tag}_tor_src_eng({p['tor_src_eng_err']:.2e})")
        if p["wrong_rad_err"] >= 1e-8:
            num_reasons.append(f"{tag}_wrong_radius_id({p['wrong_rad_err']:.2e})")
        if p["g_A_rel_diff"] >= 1e-6:
            num_reasons.append(f"{tag}_pcac_noether({p['g_A_rel_diff']:.2e})")
        if p["id_801_err"] >= 1e-8:
            num_reasons.append(f"{tag}_entry801_id({p['id_801_err']:.2e})")

    if abs(p9["r2_n_full_fm2"] - p7["r2_n_full_fm2"]) >= 1e-3:
        num_reasons.append("r2_n_rmax_nonconverged")

    # External-field source variation checks on uneliminated action (TRUE relative error; reject negative residuals!)
    ext = blk.get("external_field_variations")
    if not isinstance(ext, dict):
        num_reasons.append("missing_external_field_variations")
    else:
        probe_tgts = p7["probe_targets"]
        for key in ("f1_Q_I1", "fr2_r2_I1_fm2"):
            target = probe_tgts[key]
            val = ext.get(key)
            if not is_finite_num(val) or abs(float(val) - target) / max(abs(target), 1e-30) >= 1e-6:
                num_reasons.append(f"ext_var_{key}_mismatch")
        for key in ("core_probe_rel_err", "shell_probe_rel_err", "mag_A3_rel_err"):
            val = ext.get(key)
            if not is_nonneg_finite(val) or float(val) >= 1e-6:
                num_reasons.append(f"ext_var_{key}_fail({val})")

    # Physical baryon predicates (Priority 4 if clean numerics & audit fail them)
    p7_sides = _radial_phys_sides(p7)
    if not p7_sides["r_flip_ok"]:
        phys_reasons.append(f"r_flip_out_of_range({p7['r_flip_fm']})")
    if not p7_sides["core_shell_ok"]:
        phys_reasons.append(f"neutron_core_shell_fail({p7['Q_core']:.4f},{p7['Q_shell']:.4f})")
    if not p7_sides["r2_n_ok"]:
        phys_reasons.append(f"r2_n_not_negative({p7['r2_n_full_fm2']:.4f})")
    if not p7_sides["r_p_ok"]:
        phys_reasons.append(f"r_p_out_of_range({p7['r_p_fm']:.4f})")
    if not p7_sides["delta_E_em_ok"]:
        phys_reasons.append(f"delta_E_em_low({p7['delta_E_em_MeV']:.4f})")
    mu_rel_err = abs(p7["mu_ratio_min"] - PDG_MU_RATIO) / abs(PDG_MU_RATIO)
    if not p7_sides["mu_ratio_ok"]:
        phys_reasons.append(f"mu_ratio_miss({p7['mu_ratio_min']:.4f},err={mu_rel_err:.4f})")
    if not p7_sides["g_A_ok"]:
        phys_reasons.append(f"g_A_out_of_range({p7['g_A_pcac_full']:.4f})")
    if not p7_sides["Delta_N_ok"]:
        phys_reasons.append(f"Delta_N_out_of_range({p7['Delta_N_MeV']:.2f})")

    # 3D R1 & R2 gauged baryon current cross-check
    c3d = blk.get("crosscheck_3d")
    if not isinstance(c3d, dict) or not isinstance(c3d.get("R1"), dict) or not isinstance(c3d.get("R2"), dict):
        num_reasons.append("missing_3d_current_crosscheck")
        c3d = {}
    else:
        obs_map = {
            "Lam_tot": p7["Lam_tot"],
            "Delta_N_MeV": p7["Delta_N_MeV"],
            "r_p_fm": p7["r_p_fm"],
            "r2_n_full_fm2": p7["r2_n_full_fm2"],
            "g_A_pcac_ball": p7["g_A_pcac_ball"],
            "mu_ratio_min": p7["mu_ratio_min"],
        }
        for k, ref in obs_map.items():
            v1, v2 = c3d["R1"].get(k), c3d["R2"].get(k)
            if not is_finite_num(v1) or not is_finite_num(v2):
                num_reasons.append(f"3d_{k}_nonfinite")
                continue
            e1 = abs(float(v1) - ref) / max(abs(ref), 1e-12)
            e2 = abs(float(v2) - ref) / max(abs(ref), 1e-12)
            if e2 >= 0.05:
                num_reasons.append(f"3d_R2_{k}_err({e2:.4f})")
            if e2 > e1 and not (e1 < 0.01 and e2 < 0.01):
                num_reasons.append(f"3d_{k}_nonconvergent({e1:.4f}->{e2:.4f})")

    # Three exposing mutation controls (recomputed from raw profiles)
    # Harden mut_no_omega: check domain, actual topology B~1/Qp~1/Qn~0, AND actual zero vector fields!
    mut_no_om = eval_radial_p283_profile(blk.get("mut_no_omega_profile"), g_w=0.0)
    if not mut_no_om["ok"]:
        num_reasons.append("mut_no_omega_profile_invalid")
    else:
        if abs(mut_no_om["r_max"] - 7.0) > 1e-3 or mut_no_om["r_min"] > 2e-3:
            num_reasons.append(f"mut_no_omega_wrong_domain({mut_no_om['r_max']:.4g})")
        if abs(mut_no_om["B_tot"] - 1.0) >= 1e-4 or abs(mut_no_om["Q_p"] - 1.0) >= 1e-4 or abs(mut_no_om["Q_n"]) >= 1e-4:
            num_reasons.append(f"mut_no_omega_bad_topology(B={mut_no_om['B_tot']:.5f})")
        if mut_no_om["max_vec_field"] > 1e-12:
            num_reasons.append(f"mut_no_omega_nonzero_vector_fields({mut_no_om['max_vec_field']:.2e})")
        ga_drop = (p7["g_A_pcac_full"] - mut_no_om["g_A_pcac_full"]) / p7["g_A_pcac_full"]
        if ga_drop < 0.15 or abs(mut_no_om["Lam_tor_src"]) > 1e-12:
            num_reasons.append(f"mut_no_omega_failed(drop={ga_drop:.4f})")

    conv_err = abs(p7["mu_ratio_conv"] - PDG_MU_RATIO) / abs(PDG_MU_RATIO)
    if conv_err < 2.5 * mu_rel_err:
        num_reasons.append(f"mut_no_mingauge_failed(conv={conv_err:.4f},min={mu_rel_err:.4f})")

    trunc_err = abs(p7["r2_n_trunc_fm2"] - PDG_R2_N_FM2)
    full_err = abs(p7["r2_n_full_fm2"] - PDG_R2_N_FM2)
    if trunc_err < 1.20 * full_err:
        num_reasons.append(f"mut_trunc_rho_failed(trunc={trunc_err:.4f},full={full_err:.4f})")

    # Independent G6 audit: enforce BOTH rmax7 & rmax9, ALL native identities, ALL 3 controls, and ALL 3D observables
    g6_all = data.get("g6_audit")
    if not isinstance(g6_all, dict) or g6_all.get("equation_to_code_fidelity") is not True:
        audit_reasons.append("g6_equation_to_code_fidelity_failed")
    g6_b = g6_all.get("rows13_14") if isinstance(g6_all, dict) else None
    if not isinstance(g6_b, dict):
        audit_reasons.append("missing_g6_rows13_14")
    else:
        g6_p7 = eval_radial_p283_profile(g6_b.get("radial_rmax7"))
        g6_p9 = eval_radial_p283_profile(g6_b.get("radial_rmax9"))
        shared_rad_keys = (
            "Lam_tot",
            "mu_ratio_min",
            "mu_ratio_conv",
            "g_A_pcac_full",
            "g_A_pcac_ball",
            "r2_n_full_fm2",
            "r2_n_trunc_fm2",
            "r_p_fm",
            "r_flip_fm",
            "Q_core",
            "Q_shell",
            "delta_E_em_MeV",
            "Delta_N_MeV",
        )
        for tag, g6_p, prim_p, exp_rmax in (("rmax7", g6_p7, p7, 7.0), ("rmax9", g6_p9, p9, 9.0)):
            if not g6_p["ok"]:
                audit_reasons.append(f"g6_radial_{tag}_invalid")
                continue
            if abs(g6_p["r_max"] - exp_rmax) > 1e-3 or g6_p["r_min"] > 2e-3:
                audit_reasons.append(f"g6_radial_{tag}_wrong_domain({g6_p['r_max']:.4g})")
            if (
                abs(g6_p["B_tot"] - 1.0) >= 1e-5
                or abs(g6_p["Q_p"] - 1.0) >= 1e-5
                or abs(g6_p["Q_n"]) >= 1e-5
                or g6_p["tor_src_eng_err"] >= 1e-5
                or g6_p["wrong_rad_err"] >= 1e-8
                or g6_p["g_A_rel_diff"] >= 1e-6
                or g6_p["id_801_err"] >= 1e-8
            ):
                audit_reasons.append(f"g6_radial_{tag}_native_fail")
            for k in shared_rad_keys:
                if abs(g6_p[k] - prim_p[k]) / max(abs(prim_p[k]), 1e-12) > 1e-4:
                    audit_reasons.append(f"g6_radial_{tag}_{k}_disagree")

        if g6_p7["ok"] and g6_p9["ok"]:
            if abs(g6_p9["r2_n_full_fm2"] - g6_p7["r2_n_full_fm2"]) >= 1e-3:
                audit_reasons.append("g6_r2_n_rmax_nonconverged")

        if g6_p7["ok"]:
            g6_sides = _radial_phys_sides(g6_p7)
            for sk, sv in p7_sides.items():
                if g6_sides[sk] != sv:
                    audit_reasons.append(f"g6_radial_side_flip_{sk}")
            # G6 mut_no_mingauge and mut_trunc_rho controls
            g6_mu_err = abs(g6_p7["mu_ratio_min"] - PDG_MU_RATIO) / abs(PDG_MU_RATIO)
            g6_conv_err = abs(g6_p7["mu_ratio_conv"] - PDG_MU_RATIO) / abs(PDG_MU_RATIO)
            if g6_conv_err < 2.5 * g6_mu_err:
                audit_reasons.append("g6_mut_no_mingauge_failed")
            g6_trunc_err = abs(g6_p7["r2_n_trunc_fm2"] - PDG_R2_N_FM2)
            g6_full_err = abs(g6_p7["r2_n_full_fm2"] - PDG_R2_N_FM2)
            if g6_trunc_err < 1.20 * g6_full_err:
                audit_reasons.append("g6_mut_trunc_rho_failed")

        # G6 mut_no_omega_profile
        g6_no_om = eval_radial_p283_profile(g6_b.get("mut_no_omega_profile"), g_w=0.0)
        if not g6_no_om["ok"]:
            audit_reasons.append("g6_mut_no_omega_missing_or_invalid")
        else:
            if abs(g6_no_om["r_max"] - 7.0) > 1e-3 or g6_no_om["r_min"] > 2e-3:
                audit_reasons.append("g6_mut_no_omega_wrong_domain")
            if abs(g6_no_om["B_tot"] - 1.0) >= 1e-4 or g6_no_om["max_vec_field"] > 1e-12:
                audit_reasons.append("g6_mut_no_omega_invalid_state")
            if g6_p7["ok"]:
                g6_drop = (g6_p7["g_A_pcac_full"] - g6_no_om["g_A_pcac_full"]) / g6_p7["g_A_pcac_full"]
                if g6_drop < 0.15 or abs(g6_no_om["Lam_tor_src"]) > 1e-12:
                    audit_reasons.append("g6_mut_no_omega_failed")
            if mut_no_om["ok"] and abs(g6_no_om["g_A_pcac_full"] - mut_no_om["g_A_pcac_full"]) / max(abs(mut_no_om["g_A_pcac_full"]), 1e-12) > 1e-4:
                audit_reasons.append("g6_mut_no_omega_disagree")

        # G6 3D R1 cross-check (INCLUDING Delta_N_MeV!)
        g6_3d = g6_b.get("crosscheck_3d_R1")
        if not isinstance(g6_3d, dict) or not isinstance(c3d.get("R1"), dict):
            audit_reasons.append("g6_3d_R1_missing")
        else:
            for k in ("Lam_tot", "Delta_N_MeV", "r_p_fm", "r2_n_full_fm2", "g_A_pcac_ball", "mu_ratio_min"):
                gv, pv = g6_3d.get(k), c3d["R1"].get(k)
                if not is_finite_num(gv) or not is_finite_num(pv) or abs(float(gv) - float(pv)) / max(abs(float(pv)), 1e-12) > 0.05:
                    audit_reasons.append(f"g6_3d_R1_{k}_disagree")

    recomp_summary = {
        "mu_ratio_min": p7["mu_ratio_min"],
        "g_A_pcac_full": p7["g_A_pcac_full"],
        "r2_n_full_fm2": p7["r2_n_full_fm2"],
        "r_p_fm": p7["r_p_fm"],
        "Delta_N_MeV": p7["Delta_N_MeV"],
    }
    audit_reasons.extend(_check_embedded_summary(blk.get("embedded_summary"), recomp_summary))

    return _route_verdict(len(num_reasons) == 0, len(audit_reasons) == 0, len(phys_reasons) == 0, num_reasons, audit_reasons, phys_reasons)


def _validate_and_scan_dt2(
    s_dt: Any,
    s_half: Any,
    r_ref: float,
) -> list[str]:
    """Validate synchronized cadence/time bounds [0, 2.0] and ALL recorded finite event inputs
    BEFORE/WHILE scanning for the first actual in-window § 2.6 event; score drift strictly before it."""
    if not isinstance(s_dt, list) or not isinstance(s_half, list) or len(s_dt) < 2 or len(s_dt) != len(s_half):
        return ["bad_D2_dt2_series"]
    if not isinstance(s_dt[0], dict) or not isinstance(s_half[0], dict):
        return ["nonfinite_D2_dt2"]

    # Track all keys present in initial rows so every recorded field is gated strictly through first in-window event
    all_keys_0 = set(s_dt[0].keys()) | set(s_half[0].keys())
    has_b = "B" in all_keys_0
    has_fc = "f_core" in all_keys_0
    has_deg = ("deg" in all_keys_0) or ("deg_ambiguous_count" in all_keys_0)
    num_extra = sorted(all_keys_0 - {"t", "H", "r_rms_Bplus", "B", "f_core", "deg", "deg_ambiguous_count", "Q_ij_fm2"})

    def _validate_pair_row(a: Any, b: Any, idx: int) -> tuple[bool, str]:
        if not isinstance(a, dict) or not isinstance(b, dict):
            return False, f"nonfinite_D2_dt2_row_{idx}"
        for k in ("t", "H", "r_rms_Bplus"):
            if not is_finite_num(a.get(k)) or not is_finite_num(b.get(k)):
                return False, f"nonfinite_D2_dt2_{k}_at_{idx}"
        ta, tb = float(a["t"]), float(b["t"])
        if abs(ta - tb) > 1e-9:
            return False, f"D2_dt2_desync_t_at_{idx}({ta}!={tb})"
        if ta < -1e-9 or ta > 2.0 + 1e-5:
            return False, f"D2_dt2_t_out_of_window_at_{idx}({ta})"
        if float(a["r_rms_Bplus"]) < 0.0 or float(b["r_rms_Bplus"]) < 0.0:
            return False, f"D2_dt2_negative_r_at_{idx}"
        if has_b or ("B" in a) or ("B" in b):
            if not is_finite_num(a.get("B")) or not is_finite_num(b.get("B")):
                return False, f"nonfinite_D2_dt2_B_at_{idx}"
        if has_fc or ("f_core" in a) or ("f_core" in b):
            if not is_finite_num(a.get("f_core")) or not is_finite_num(b.get("f_core")):
                return False, f"nonfinite_D2_dt2_f_core_at_{idx}"
        if has_deg or ("deg" in a) or ("deg" in b) or ("deg_ambiguous_count" in a) or ("deg_ambiguous_count" in b):
            if not (_deg_all_valid(a.get("deg")) and _deg_all_valid(b.get("deg"))):
                return False, f"invalid_D2_dt2_deg_at_{idx}"
            if not (
                is_int_exact(a.get("deg_ambiguous_count"))
                and int(a["deg_ambiguous_count"]) >= 0
                and is_int_exact(b.get("deg_ambiguous_count"))
                and int(b["deg_ambiguous_count"]) >= 0
            ):
                return False, f"invalid_D2_dt2_amb_at_{idx}"
        extra_here = (set(num_extra) | set(a.keys()) | set(b.keys())) - {"t", "H", "r_rms_Bplus", "B", "f_core", "deg", "deg_ambiguous_count", "Q_ij_fm2"}
        for ek in sorted(extra_here):
            if not is_finite_num(a.get(ek)) or not is_finite_num(b.get(ek)):
                return False, f"nonfinite_D2_dt2_{ek}_at_{idx}"
        return True, "ok"

    ok0, msg0 = _validate_pair_row(s_dt[0], s_half[0], 0)
    if not ok0:
        return [msg0]
    if abs(float(s_dt[0]["t"])) > 1e-9:
        return ["D2_dt2_nonzero_t0"]
    h0_a, h0_b = float(s_dt[0]["H"]), float(s_half[0]["H"])
    if h0_a <= 0.0 or h0_b <= 0.0:
        return ["D2_dt2_nonpositive_H0"]
    b0_a = float(s_dt[0]["B"]) if has_b else None
    b0_b = float(s_half[0]["B"]) if has_b else None

    dt_step: float | None = None
    ev_min: int | None = None

    for idx in range(1, len(s_dt)):
        a, b = s_dt[idx], s_half[idx]
        ok_i, msg_i = _validate_pair_row(a, b, idx)
        if not ok_i:
            return [msg_i]
        t_cur = float(a["t"])
        t_prev = float(s_dt[idx - 1]["t"])
        if dt_step is None:
            dt_step = t_cur - t_prev
            if dt_step <= 0.0:
                return ["D2_dt2_nonpositive_cadence"]
        elif abs((t_cur - t_prev) - dt_step) > 1e-5:
            return [f"D2_dt2_nonuniform_time_at_{idx}"]

        # Detect first actual in-window § 2.6 event AFTER synchronized cadence/bounds & complete finite validation
        def _row_is_event(row: dict[str, Any], b0: float | None) -> bool:
            ev_deg = has_deg and (not _deg_equals(row["deg"], 2)) and (int(row["deg_ambiguous_count"]) == 0)
            ev_b = (b0 is not None) and abs(b0) > 1e-6 and (abs(float(row["B"]) - b0) / abs(b0) >= 0.05)
            ev_fc = has_fc and (float(row["f_core"]) < 0.85)
            ev_rad = float(row["r_rms_Bplus"]) < 0.70 * r_ref or float(row["r_rms_Bplus"]) > 1.40 * r_ref
            return ev_deg or ev_b or ev_fc or ev_rad

        if _row_is_event(a, b0_a) or _row_is_event(b, b0_b):
            ev_min = idx
            break  # Post-event rows strictly after ev_min are legitimately exempt per #851 readings 6-7

    if ev_min is None and abs(float(s_dt[-1]["t"]) - 2.0) > 1e-5:
        return [f"D2_dt2_incomplete_window(t_end={s_dt[-1]['t']})"]

    score_n = ev_min if ev_min is not None else len(s_dt)
    if score_n < 2:
        return ["D2_dt2_too_few_pre_event_samples"]

    sl_a, sl_b = s_dt[:score_n], s_half[:score_n]
    dr_a = max(abs(float(x["H"]) - h0_a) / h0_a for x in sl_a)
    dr_b = max(abs(float(x["H"]) - h0_b) / h0_b for x in sl_b)
    r_diff = max(abs(float(a["r_rms_Bplus"]) - float(b["r_rms_Bplus"])) / r_ref for a, b in zip(sl_a, sl_b))
    if dr_a >= 1e-4 or dr_b >= 1e-4 or r_diff >= 1e-4:
        return [f"D2_dt2_tol_fail({dr_a:.2e},{dr_b:.2e},{r_diff:.2e})"]
    if not (dr_a < 1e-7 and dr_b < 1e-7):
        ratio = math.log2(max(dr_a, 1e-30) / max(dr_b, 1e-30))
        if ratio < 1.8:
            return [f"D2_dt2_order_low({ratio:.2f})"]
    return []


def evaluate_row16(data: dict[str, Any]) -> dict[str, Any]:
    """Evaluate Row 16: G16_static (multi-seed, 6-gen inertia, Q_d > 0) + G16_dyn (3D deuteron) + G6_R16."""
    num_reasons: list[str] = []
    audit_reasons: list[str] = []
    phys_reasons: list[str] = []

    blk = data.get("row16")
    if not isinstance(blk, dict):
        return _route_verdict(False, False, False, ["missing_row16_block"], [], [])

    static_blk = blk.get("static")
    if not isinstance(static_blk, dict):
        static_blk = {}
    st_metrics: dict[str, dict[str, Any]] = {}
    for rung in ("R1", "R2", "R3"):
        rb = static_blk.get(rung)
        if not isinstance(rb, dict):
            num_reasons.append(f"missing_row16_static_{rung}")
            continue
        b1 = eval_static_state(rb.get("B1"), expected_b=1, need_inertia=True, deg_mismatch_is_phys=True)
        b2_tor = eval_static_state(rb.get("B2_seed_torus"), expected_b=2, need_inertia=True, deg_mismatch_is_phys=True)
        b2_sep = eval_static_state(rb.get("B2_seed_sep11"), expected_b=2, need_inertia=True, deg_mismatch_is_phys=True)
        for tag, st in (("B1", b1), ("B2_torus", b2_tor), ("B2_sep11", b2_sep)):
            if not st["num_ok"]:
                num_reasons.extend([f"{rung}_{tag}:{x}" for x in st["reasons"]])
            if st["phys_reasons"]:
                phys_reasons.extend([f"{rung}_{tag}:{x}" for x in st["phys_reasons"]])
        if not (b1["num_ok"] and b2_tor["num_ok"] and b2_sep["num_ok"]):
            continue

        # Multi-seed convergence check (P1)
        for mname, v_a, v_b in [
            ("E2", b2_tor["E_tot"], b2_sep["E_tot"]),
            ("r2", b2_tor["r_rms"], b2_sep["r_rms"]),
            ("Qd", b2_tor["Q"]["Q_d_lab"], b2_sep["Q"]["Q_d_lab"]),
        ]:
            if abs(v_a - v_b) >= 0.02 * max(abs(v_a), 1e-12):
                num_reasons.append(f"{rung}_seed_spread_{mname}")

        # Transverse degeneracy is P1 per § 3 G16_static (checked on BOTH seeds!)
        for stag, sb2 in (("B2_torus", b2_tor), ("B2_sep11", b2_sep)):
            if sb2["L"]["trans_spread"] >= 0.02:
                num_reasons.append(f"{rung}_{stag}_L_trans_degen_fail({sb2['L']['trans_spread']:.4f})")
            if sb2["Q"]["trans_degen"] >= 0.02:
                num_reasons.append(f"{rung}_{stag}_Q_trans_degen_fail({sb2['Q']['trans_degen']:.4f})")
            # Axial locking is P4 (checked on BOTH seeds!)
            if sb2["L"]["axial_lock_ratio"] >= 0.05:
                phys_reasons.append(f"{rung}_{stag}_axial_lock_fail({sb2['L']['axial_lock_ratio']:.4f})")

        e1 = b1["E_tot"]
        e2 = b2_tor["E_tot"]
        lam1 = b1["L"]["Lambda_1"]
        t_perp = b2_tor["L"]["Theta_perp"]
        e_n = e1 + 3.0 / (8.0 * lam1)
        e2_rot = e2 + 1.0 / t_perp
        delta_cl = 2.0 * e1 - e2
        delta_rot = 2.0 * e_n - e2_rot
        q_d = b2_tor["Q"]["Q_d_lab"]

        if delta_cl <= 0.0:
            phys_reasons.append(f"{rung}_Delta_cl_nonpositive({delta_cl:.4f})")
        if delta_rot <= 0.0:
            phys_reasons.append(f"{rung}_Delta_rot_nonpositive({delta_rot:.4f})")
        if q_d <= 0.0:
            phys_reasons.append(f"{rung}_Qd_nonpositive({q_d:.5f})")

        st_metrics[rung] = {
            "E1": e1,
            "E2": e2,
            "r2": b2_tor["r_rms"],
            "Delta_cl": delta_cl,
            "Delta_rot": delta_rot,
            "Qd": q_d,
            "axial_ok": b2_tor["L"]["axial_lock_ratio"] < 0.05,
            "deg_ok": b2_tor["deg_ok"],
        }

    # Separated 1+1 reference on R3
    r3_blk = static_blk.get("R3")
    sep_ref = r3_blk.get("B2_sep_ref_E") if isinstance(r3_blk, dict) else None
    if not is_finite_num(sep_ref):
        num_reasons.append("missing_R3_B2_sep_ref_E")
    elif "R3" in st_metrics and float(sep_ref) <= st_metrics["R3"]["E2"]:
        phys_reasons.append("R3_sep_ref_not_above_E2")

    # Discretization & box spreads D_h, D_L < 0.20 |X_R2|
    if all(k in st_metrics for k in ("R1", "R2", "R3")):
        for key in ("Delta_cl", "Delta_rot", "Qd"):
            x1, x2, x3 = st_metrics["R1"][key], st_metrics["R2"][key], st_metrics["R3"][key]
            if abs(x2 - x1) >= 0.20 * max(abs(x2), 1e-12):
                num_reasons.append(f"static_Dh_{key}_large")
            if abs(x3 - x1) >= 0.20 * max(abs(x2), 1e-12):
                num_reasons.append(f"static_DL_{key}_large")

    # Exposing static Set A unbound control (must have positive non-vacuum energies E1, E2 > 1.0 and Delta_cl < 0)
    set_a = static_blk.get("setA_unbound_ctrl")
    prim_set_a_dcl: float | None = None
    if not isinstance(set_a, dict) or not is_finite_num(set_a.get("E1")) or not is_finite_num(set_a.get("E2")):
        num_reasons.append("missing_setA_unbound_ctrl")
    else:
        sa_e1, sa_e2 = float(set_a["E1"]), float(set_a["E2"])
        if sa_e1 <= 1.0 or sa_e2 <= 1.0:
            num_reasons.append(f"setA_ctrl_invalid_vacuum_energy({sa_e1:.3e},{sa_e2:.3e})")
        else:
            prim_set_a_dcl = 2.0 * sa_e1 - sa_e2
            if prim_set_a_dcl >= 0.0:
                num_reasons.append("setA_ctrl_unexpectedly_bound")

    # Dynamical 3D deuteron runs (using frozen § 2.6 reference radius R2_FROZEN_REF = 0.319)
    dyn_blk = blk.get("dynamical")
    if not isinstance(dyn_blk, dict):
        dyn_blk = {}
    dyn_res: dict[str, dict[str, Any]] = {}
    for name, l_box, h_g, t_end, dt_rec, kind in [
        ("R1_dyn_D2_A0", 4.8, 4.8 / 80.0, 12.0, 0.25, "prim"),
        ("R1_dyn_D2_A3", 4.8, 4.8 / 80.0, 12.0, 0.25, "prim"),
        ("R1_dyn_D2_C0", 4.8, 4.8 / 80.0, 6.0, 0.05, "c0"),
        ("R1_dyn_D2_C1", 4.8, 4.8 / 80.0, 6.0, 0.05, "c1"),
        ("R2_dyn_D2_A0", 4.8, 4.8 / 112.0, 12.0, 0.25, "prim"),
        ("R2_dyn_D2_A3", 4.8, 4.8 / 112.0, 12.0, 0.25, "prim"),
        ("R2_dyn_D2_C0", 4.8, 4.8 / 112.0, 6.0, 0.05, "c0"),
        ("R2_dyn_D2_C1", 4.8, 4.8 / 112.0, 6.0, 0.05, "c1"),
        ("R3_dyn_D2_A3", 6.0, 6.0 / 100.0, 12.0, 0.25, "prim"),
    ]:
        is_a3 = name.endswith("_A3")
        res = eval_dyn_trajectory(
            dyn_blk.get(name),
            expected_b=2,
            t_end=t_end,
            dt_rec=dt_rec,
            r_ref=R2_FROZEN_REF,
            l_box=l_box,
            h_grid=h_g,
            require_dt=True,
            launch_eta_max=(0.25 if is_a3 else None),
            core_radius_mult=2.0,
            check_quadrupole=(kind == "prim"),
            check_radius_band=(kind == "prim"),
            is_collapse_ctrl=(kind == "c0"),
            is_zero_omega_ctrl=(kind == "c1"),
            allow_post_event_nonfinite=False,
        )
        dyn_res[name] = res
        if not res["num_ok"]:
            num_reasons.extend([f"{name}:{x}" for x in res["num_reasons"]])
        # Per #851 § 3 G16_dyn: Physical predicates (P4) are evaluated strictly on R2_dyn D2_A0 & D2_A3
        if kind == "prim" and name.startswith("R2_dyn_"):
            if not res["phys_ok"]:
                phys_reasons.extend([f"{name}:{x}" for x in res["phys_reasons"]])
            if res["num_ok"]:
                if not res["sides"].get("e_abs_ok", False):
                    phys_reasons.append(f"{name}:E_abs_high")
                if not res["sides"].get("f_core_all_ok", False):
                    phys_reasons.append(f"{name}:f_core_low")
                if not res["sides"].get("r_band_ok", False):
                    phys_reasons.append(f"{name}:r_rms_out_of_bounds")
                if not res["sides"].get("r_late_ok", False):
                    phys_reasons.append(f"{name}:late_r_off")

    # Unsponged dt-halving check on R2_dyn D2_A3 over [0, 2.0] (or strictly before own earliest in-window § 2.6 event)
    dt2 = dyn_blk.get("R2_dyn_D2_A3_dt2")
    if not isinstance(dt2, dict):
        num_reasons.append("missing_D2_dt2")
    else:
        num_reasons.extend(_validate_and_scan_dt2(dt2.get("series_dt"), dt2.get("series_dt2"), R2_FROZEN_REF))

    # Multi-rung event class agreement & persistent-only refinement/box shifts on D2
    if dyn_res["R1_dyn_D2_A0"]["num_ok"] and dyn_res["R2_dyn_D2_A0"]["num_ok"]:
        if dyn_res["R1_dyn_D2_A0"]["event_class"] != dyn_res["R2_dyn_D2_A0"]["event_class"]:
            num_reasons.append("D2_A0_event_class_disagree")
    if dyn_res["R1_dyn_D2_A3"]["num_ok"] and dyn_res["R2_dyn_D2_A3"]["num_ok"] and dyn_res["R3_dyn_D2_A3"]["num_ok"]:
        c1, c2, c3 = dyn_res["R1_dyn_D2_A3"]["event_class"], dyn_res["R2_dyn_D2_A3"]["event_class"], dyn_res["R3_dyn_D2_A3"]["event_class"]
        if not (c1 == c2 == c3):
            num_reasons.append(f"D2_A3_event_class_disagree({c1},{c2},{c3})")
        elif c1 is None:
            r1m, r2m, r3m = dyn_res["R1_dyn_D2_A3"]["r_late_mean"], dyn_res["R2_dyn_D2_A3"]["r_late_mean"], dyn_res["R3_dyn_D2_A3"]["r_late_mean"]
            q1m, q2m, q3m = dyn_res["R1_dyn_D2_A3"]["Qd_late_mean"], dyn_res["R2_dyn_D2_A3"]["Qd_late_mean"], dyn_res["R3_dyn_D2_A3"]["Qd_late_mean"]
            if abs(r2m - r1m) / r2m >= 0.05:
                num_reasons.append("D2_A3_refinement_r_shift")
            if q1m is not None and q2m is not None and abs(q2m - q1m) / max(abs(q2m), 1e-12) >= 0.10:
                num_reasons.append("D2_A3_refinement_Qd_shift")
            if abs(r3m - r1m) / r3m >= 0.05:
                num_reasons.append("D2_A3_box_r_shift")
            if q1m is not None and q3m is not None and abs(q3m - q1m) / max(abs(q3m), 1e-12) >= 0.10:
                num_reasons.append("D2_A3_box_Qd_shift")

    # Independent G6 audit for Row 16
    g6_all = data.get("g6_audit")
    if not isinstance(g6_all, dict) or g6_all.get("equation_to_code_fidelity") is not True:
        audit_reasons.append("g6_equation_to_code_fidelity_failed")
    g6_16 = g6_all.get("row16") if isinstance(g6_all, dict) else None
    if not isinstance(g6_16, dict):
        audit_reasons.append("missing_g6_row16")
    else:
        g6_b1 = eval_static_state(g6_16.get("B1"), expected_b=1, need_inertia=True, deg_mismatch_is_phys=True)
        g6_b2 = eval_static_state(g6_16.get("B2_seed_torus"), expected_b=2, need_inertia=True, deg_mismatch_is_phys=True)
        if not (g6_b1["num_ok"] and g6_b2["num_ok"]):
            audit_reasons.append("g6_row16_static_native_fail")
        else:
            if g6_b2["L"]["trans_spread"] >= 0.02 or g6_b2["Q"]["trans_degen"] >= 0.02:
                audit_reasons.append("g6_row16_trans_degen_fail")
            if "R1" in st_metrics:
                if (g6_b2["L"]["axial_lock_ratio"] < 0.05) != st_metrics["R1"]["axial_ok"]:
                    audit_reasons.append("g6_row16_axial_lock_side_flip")
                if g6_b2["deg_ok"] != st_metrics["R1"]["deg_ok"]:
                    audit_reasons.append("g6_row16_deg_side_flip")
                g6_dcl = 2.0 * g6_b1["E_tot"] - g6_b2["E_tot"]
                g6_drot = 2.0 * (g6_b1["E_tot"] + 3.0 / (8.0 * g6_b1["L"]["Lambda_1"])) - (g6_b2["E_tot"] + 1.0 / g6_b2["L"]["Theta_perp"])
                g6_qd = g6_b2["Q"]["Q_d_lab"]
                for name_k, gv, pv in [
                    ("Delta_cl", g6_dcl, st_metrics["R1"]["Delta_cl"]),
                    ("Delta_rot", g6_drot, st_metrics["R1"]["Delta_rot"]),
                    ("Qd", g6_qd, st_metrics["R1"]["Qd"]),
                ]:
                    if (gv > 0.0) != (pv > 0.0):
                        audit_reasons.append(f"g6_row16_{name_k}_side_flip")
                    if abs(gv - pv) > 0.15 * max(abs(pv), 1e-12):
                        audit_reasons.append(f"g6_row16_{name_k}_disagree")

        # Require G6 Set A unbound control & validate sign, non-vacuum energy, and agreement with primary
        g6_sa = g6_16.get("setA_unbound_ctrl")
        if not isinstance(g6_sa, dict) or not is_finite_num(g6_sa.get("E1")) or not is_finite_num(g6_sa.get("E2")):
            audit_reasons.append("missing_g6_setA_unbound_ctrl")
        else:
            ge1, ge2 = float(g6_sa["E1"]), float(g6_sa["E2"])
            if ge1 <= 1.0 or ge2 <= 1.0:
                audit_reasons.append(f"g6_setA_invalid_vacuum_energy({ge1:.3e},{ge2:.3e})")
            else:
                g6_sa_dcl = 2.0 * ge1 - ge2
                if g6_sa_dcl >= 0.0:
                    audit_reasons.append("g6_setA_unexpectedly_bound")
                if prim_set_a_dcl is not None and prim_set_a_dcl < 0.0:
                    if abs(g6_sa_dcl - prim_set_a_dcl) > 0.15 * max(abs(prim_set_a_dcl), 1e-12):
                        audit_reasons.append("g6_setA_Delta_cl_disagree")

        for g6_name, p_name, t_end, dt_rec, kind in [
            ("D2_A3", "R1_dyn_D2_A3", 12.0, 0.25, "prim"),
            ("D2_C0", "R1_dyn_D2_C0", 6.0, 0.05, "c0"),
            ("D2_C1", "R1_dyn_D2_C1", 6.0, 0.05, "c1"),
        ]:
            gres = eval_dyn_trajectory(
                g6_16.get(g6_name),
                expected_b=2,
                t_end=t_end,
                dt_rec=dt_rec,
                r_ref=R2_FROZEN_REF,
                l_box=4.8,
                h_grid=4.8 / 80.0,
                require_dt=False,
                launch_eta_max=(0.25 if kind == "prim" else None),
                core_radius_mult=2.0,
                check_quadrupole=(kind == "prim"),
                check_radius_band=(kind == "prim"),
                is_collapse_ctrl=(kind == "c0"),
                is_zero_omega_ctrl=(kind == "c1"),
                allow_post_event_nonfinite=(kind == "prim"),
            )
            if not gres["num_ok"]:
                audit_reasons.append(f"g6_{g6_name}_native_fail")
            elif kind == "prim" and dyn_res[p_name]["num_ok"]:
                pres = dyn_res[p_name]
                if gres["event_class"] != pres["event_class"]:
                    audit_reasons.append("g6_D2_A3_event_class_disagree")
                elif gres["event_class"] is None:
                    # Compare EVERY shared predicate individually vs R1_dyn_D2_A3 (catches G6-only 11% absorption etc.)
                    for sk in ("deg_ok", "b_drift_ok", "b_neg_ok", "e_abs_ok", "f_core_all_ok", "r_band_ok", "r_late_ok", "qd_pos_ok", "qd_late_ok"):
                        if sk in pres["sides"] and sk in gres["sides"] and gres["sides"][sk] != pres["sides"][sk]:
                            audit_reasons.append(f"g6_D2_A3_side_flip_{sk}")
                    if abs(gres["r_late_mean"] - pres["r_late_mean"]) / pres["r_late_mean"] > 0.05:
                        audit_reasons.append("g6_D2_A3_radius_disagree")
                    if gres["Qd_late_mean"] is not None and pres["Qd_late_mean"] is not None:
                        if abs(gres["Qd_late_mean"] - pres["Qd_late_mean"]) / max(abs(pres["Qd_late_mean"]), 1e-12) > 0.10:
                            audit_reasons.append("g6_D2_A3_Qd_disagree")

    recomp_summary = {}
    if "R2" in st_metrics:
        recomp_summary.update({"R2_Delta_cl": st_metrics["R2"]["Delta_cl"], "R2_Delta_rot": st_metrics["R2"]["Delta_rot"], "R2_Qd_fm2": st_metrics["R2"]["Qd"]})
    audit_reasons.extend(_check_embedded_summary(blk.get("embedded_summary"), recomp_summary))

    return _route_verdict(len(num_reasons) == 0, len(audit_reasons) == 0, len(phys_reasons) == 0, num_reasons, audit_reasons, phys_reasons)


def evaluate_row17(data: dict[str, Any]) -> dict[str, Any]:
    """Evaluate Row 17: G17_static (B=3,4 binding curve + multi-channel breakup) + G17_dyn (B=4 persistence) + G6_R17."""
    num_reasons: list[str] = []
    audit_reasons: list[str] = []
    phys_reasons: list[str] = []

    blk = data.get("row17")
    if not isinstance(blk, dict):
        return _route_verdict(False, False, False, ["missing_row17_block"], [], [])

    static_blk = blk.get("static")
    if not isinstance(static_blk, dict):
        static_blk = {}
    r16_blk = data.get("row16")
    r16_static = r16_blk.get("static") if isinstance(r16_blk, dict) else None
    if not isinstance(r16_static, dict):
        r16_static = {}
    st_metrics: dict[str, dict[str, Any]] = {}

    for rung in ("R1", "R2", "R3"):
        rb = static_blk.get(rung)
        rb16 = r16_static.get(rung)
        if not isinstance(rb, dict) or not isinstance(rb16, dict):
            num_reasons.append(f"missing_row17_static_{rung}")
            continue
        b1 = eval_static_state(rb16.get("B1"), expected_b=1, deg_mismatch_is_phys=True)
        b2 = eval_static_state(rb16.get("B2_seed_torus"), expected_b=2, deg_mismatch_is_phys=True)
        b3 = eval_static_state(rb.get("B3"), expected_b=3, deg_mismatch_is_phys=True)
        b3_a = eval_static_state(rb.get("B3_seed_asym"), expected_b=3, deg_mismatch_is_phys=True)
        b4 = eval_static_state(rb.get("B4"), expected_b=4, deg_mismatch_is_phys=True)
        b4_a = eval_static_state(rb.get("B4_seed_asym"), expected_b=4, deg_mismatch_is_phys=True)
        for tag, st in (("B1", b1), ("B2", b2), ("B3", b3), ("B3_asym", b3_a), ("B4", b4), ("B4_asym", b4_a)):
            if not st["num_ok"]:
                num_reasons.extend([f"{rung}_{tag}:{x}" for x in st["reasons"]])
            if st["phys_reasons"]:
                phys_reasons.extend([f"{rung}_{tag}:{x}" for x in st["phys_reasons"]])
        if not (b1["num_ok"] and b2["num_ok"] and b3["num_ok"] and b3_a["num_ok"] and b4["num_ok"] and b4_a["num_ok"]):
            continue
        for tag, s_sym, s_asy in (("B3", b3, b3_a), ("B4", b4, b4_a)):
            for mname, va, vb in [("E", s_sym["E_tot"], s_asy["E_tot"]), ("r", s_sym["r_rms"], s_asy["r_rms"])]:
                if abs(va - vb) >= 0.02 * max(abs(va), 1e-12):
                    num_reasons.append(f"{rung}_{tag}_seed_spread_{mname}")

        e1, e2, e3, e4 = b1["E_tot"], b2["E_tot"], b3["E_tot"], b4["E_tot"]
        mono_ok = e4 / 4.0 < e3 / 3.0 < e2 / 2.0 < e1
        if not mono_ok:
            phys_reasons.append(f"{rung}_nonmonotonic_E_per_A")
        gap3 = (e2 + e1) - e3
        gap4 = min(2.0 * e2, e3 + e1) - e4
        if gap3 <= 0.0:
            phys_reasons.append(f"{rung}_B3_breakup_unstable({gap3:.4f})")
        if gap4 <= 0.0:
            phys_reasons.append(f"{rung}_B4_breakup_unstable({gap4:.4f})")

        # Near-isotropic shape check on BOTH symmetric AND asymmetric seeds for B=3 and B=4!
        aniso_b3 = b3["Q"]["max_abs_eig"] / max(b3["r_rms_fm"] ** 2, 1e-12)
        aniso_b3a = b3_a["Q"]["max_abs_eig"] / max(b3_a["r_rms_fm"] ** 2, 1e-12)
        aniso_b4 = b4["Q"]["max_abs_eig"] / max(b4["r_rms_fm"] ** 2, 1e-12)
        aniso_b4a = b4_a["Q"]["max_abs_eig"] / max(b4_a["r_rms_fm"] ** 2, 1e-12)
        for tag, aval in (("B3", aniso_b3), ("B3_asym", aniso_b3a), ("B4", aniso_b4), ("B4_asym", aniso_b4a)):
            if aval >= 0.05:
                phys_reasons.append(f"{rung}_{tag}_anisotropic({aval:.4f})")

        st_metrics[rung] = {
            "gap3": gap3,
            "gap4": gap4,
            "r4": b4["r_rms"],
            "E3": e3,
            "E4": e4,
            "mono_ok": mono_ok,
            "b3_iso_ok": aniso_b3 < 0.05,
            "b4_iso_ok": aniso_b4 < 0.05,
            "b3_deg_ok": b3["deg_ok"],
            "b4_deg_ok": b4["deg_ok"],
        }

    if all(k in st_metrics for k in ("R1", "R2", "R3")):
        for key in ("gap3", "gap4"):
            x1, x2, x3 = st_metrics["R1"][key], st_metrics["R2"][key], st_metrics["R3"][key]
            if abs(x2 - x1) >= 0.20 * max(abs(x2), 1e-12):
                num_reasons.append(f"static_Dh_{key}_large")
            if abs(x3 - x1) >= 0.20 * max(abs(x2), 1e-12):
                num_reasons.append(f"static_DL_{key}_large")

    # Short-window 3D dynamical persistence of B = 4 alpha-cluster (using frozen § 2.6 R4_FROZEN_REF = 0.400)
    dyn_blk = blk.get("dynamical")
    if not isinstance(dyn_blk, dict):
        dyn_blk = {}
    dyn_res: dict[str, dict[str, Any]] = {}
    for name, h_g, t_end, dt_rec, kind in [
        ("R1_dyn_D4_A3", 4.8 / 80.0, 8.0, 0.25, "prim"),
        ("R1_dyn_D4_C0", 4.8 / 80.0, 5.0, 0.05, "c0"),
        ("R2_dyn_D4_A3", 4.8 / 112.0, 8.0, 0.25, "prim"),
        ("R2_dyn_D4_C0", 4.8 / 112.0, 5.0, 0.05, "c0"),
    ]:
        res = eval_dyn_trajectory(
            dyn_blk.get(name),
            expected_b=4,
            t_end=t_end,
            dt_rec=dt_rec,
            r_ref=R4_FROZEN_REF,
            l_box=4.8,
            h_grid=h_g,
            require_dt=True,
            launch_eta_max=(0.25 if kind == "prim" else None),
            core_radius_mult=2.0,
            check_radius_band=(kind == "prim"),
            is_collapse_ctrl=(kind == "c0"),
            allow_post_event_nonfinite=False,
        )
        dyn_res[name] = res
        if not res["num_ok"]:
            num_reasons.extend([f"{name}:{x}" for x in res["num_reasons"]])
        # Per #851 § 3 G17_dyn: Physical predicates (P4) are evaluated strictly on R2_dyn D4_A3
        if kind == "prim" and name.startswith("R2_dyn_"):
            if not res["phys_ok"]:
                phys_reasons.extend([f"{name}:{x}" for x in res["phys_reasons"]])
            if res["num_ok"]:
                if not res["sides"].get("e_abs_ok", False):
                    phys_reasons.append(f"{name}:E_abs_high")
                if not res["sides"].get("f_core_all_ok", False):
                    phys_reasons.append(f"{name}:f_core_low")
                if not res["sides"].get("r_band_ok", False):
                    phys_reasons.append(f"{name}:r_rms_out_of_bounds")
                if not res["sides"].get("r_late_ok", False):
                    phys_reasons.append(f"{name}:late_r_off")

    if dyn_res["R1_dyn_D4_A3"]["num_ok"] and dyn_res["R2_dyn_D4_A3"]["num_ok"]:
        c1, c2 = dyn_res["R1_dyn_D4_A3"]["event_class"], dyn_res["R2_dyn_D4_A3"]["event_class"]
        if c1 != c2:
            num_reasons.append(f"D4_A3_event_class_disagree({c1}!={c2})")
        elif c1 is None:
            r1m, r2m = dyn_res["R1_dyn_D4_A3"]["r_late_mean"], dyn_res["R2_dyn_D4_A3"]["r_late_mean"]
            if abs(r2m - r1m) / r2m >= 0.05:
                num_reasons.append("D4_A3_refinement_r_shift")

    # Independent G6 audit for Row 17
    g6_all = data.get("g6_audit")
    if not isinstance(g6_all, dict) or g6_all.get("equation_to_code_fidelity") is not True:
        audit_reasons.append("g6_equation_to_code_fidelity_failed")
    g6_17 = g6_all.get("row17") if isinstance(g6_all, dict) else None
    g6_16 = g6_all.get("row16") if isinstance(g6_all, dict) else None
    if not isinstance(g6_17, dict) or not isinstance(g6_16, dict):
        audit_reasons.append("missing_g6_row17")
    else:
        g6_b1 = eval_static_state(g6_16.get("B1"), expected_b=1, deg_mismatch_is_phys=True)
        g6_b2 = eval_static_state(g6_16.get("B2_seed_torus"), expected_b=2, deg_mismatch_is_phys=True)
        g6_b3 = eval_static_state(g6_17.get("B3"), expected_b=3, deg_mismatch_is_phys=True)
        g6_b4 = eval_static_state(g6_17.get("B4"), expected_b=4, deg_mismatch_is_phys=True)
        if not (g6_b1["num_ok"] and g6_b2["num_ok"] and g6_b3["num_ok"] and g6_b4["num_ok"]):
            audit_reasons.append("g6_row17_static_native_fail")
        elif "R1" in st_metrics:
            g6_mono = g6_b4["E_tot"] / 4.0 < g6_b3["E_tot"] / 3.0 < g6_b2["E_tot"] / 2.0 < g6_b1["E_tot"]
            if g6_mono != st_metrics["R1"]["mono_ok"]:
                audit_reasons.append("g6_row17_monotonicity_side_flip")
            g6_b3_iso = (g6_b3["Q"]["max_abs_eig"] / max(g6_b3["r_rms_fm"] ** 2, 1e-12)) < 0.05
            g6_b4_iso = (g6_b4["Q"]["max_abs_eig"] / max(g6_b4["r_rms_fm"] ** 2, 1e-12)) < 0.05
            if g6_b3_iso != st_metrics["R1"]["b3_iso_ok"]:
                audit_reasons.append("g6_row17_B3_anisotropy_side_flip")
            if g6_b4_iso != st_metrics["R1"]["b4_iso_ok"]:
                audit_reasons.append("g6_row17_B4_anisotropy_side_flip")
            if g6_b3["deg_ok"] != st_metrics["R1"]["b3_deg_ok"]:
                audit_reasons.append("g6_row17_B3_deg_side_flip")
            if g6_b4["deg_ok"] != st_metrics["R1"]["b4_deg_ok"]:
                audit_reasons.append("g6_row17_B4_deg_side_flip")
            g6_gap3 = (g6_b2["E_tot"] + g6_b1["E_tot"]) - g6_b3["E_tot"]
            g6_gap4 = min(2.0 * g6_b2["E_tot"], g6_b3["E_tot"] + g6_b1["E_tot"]) - g6_b4["E_tot"]
            for name_k, gv, pv in [("gap3", g6_gap3, st_metrics["R1"]["gap3"]), ("gap4", g6_gap4, st_metrics["R1"]["gap4"])]:
                if (gv > 0.0) != (pv > 0.0):
                    audit_reasons.append(f"g6_row17_{name_k}_side_flip")
                if abs(gv - pv) > 0.15 * max(abs(pv), 1e-12):
                    audit_reasons.append(f"g6_row17_{name_k}_disagree")

        for g6_name, p_name, t_end, dt_rec, kind in [
            ("D4_A3", "R1_dyn_D4_A3", 8.0, 0.25, "prim"),
            ("D4_C0", "R1_dyn_D4_C0", 5.0, 0.05, "c0"),
        ]:
            gres = eval_dyn_trajectory(
                g6_17.get(g6_name),
                expected_b=4,
                t_end=t_end,
                dt_rec=dt_rec,
                r_ref=R4_FROZEN_REF,
                l_box=4.8,
                h_grid=4.8 / 80.0,
                require_dt=False,
                launch_eta_max=(0.25 if kind == "prim" else None),
                core_radius_mult=2.0,
                check_radius_band=(kind == "prim"),
                is_collapse_ctrl=(kind == "c0"),
                allow_post_event_nonfinite=(kind == "prim"),
            )
            if not gres["num_ok"]:
                audit_reasons.append(f"g6_{g6_name}_native_fail")
            elif kind == "prim" and dyn_res[p_name]["num_ok"]:
                pres = dyn_res[p_name]
                if gres["event_class"] != pres["event_class"]:
                    audit_reasons.append("g6_D4_A3_event_class_disagree")
                elif gres["event_class"] is None:
                    for sk in ("deg_ok", "b_drift_ok", "b_neg_ok", "e_abs_ok", "f_core_all_ok", "r_band_ok", "r_late_ok"):
                        if sk in pres["sides"] and sk in gres["sides"] and gres["sides"][sk] != pres["sides"][sk]:
                            audit_reasons.append(f"g6_D4_A3_side_flip_{sk}")
                    if abs(gres["r_late_mean"] - pres["r_late_mean"]) / pres["r_late_mean"] > 0.05:
                        audit_reasons.append("g6_D4_A3_radius_disagree")

    recomp_summary = {}
    if "R2" in st_metrics:
        recomp_summary.update({"R2_gap3": st_metrics["R2"]["gap3"], "R2_gap4": st_metrics["R2"]["gap4"]})
    audit_reasons.extend(_check_embedded_summary(blk.get("embedded_summary"), recomp_summary))

    return _route_verdict(len(num_reasons) == 0, len(audit_reasons) == 0, len(phys_reasons) == 0, num_reasons, audit_reasons, phys_reasons)


def evaluate_all(data: Any) -> dict[str, Any]:
    if not isinstance(data, dict):
        return {
            k: _route_verdict(False, False, False, ["invalid_root_json_type"], [], [])
            for k in ("row1", "rows13_14", "row16", "row17")
        }
    return {
        "row1": evaluate_row1(data),
        "rows13_14": evaluate_rows13_14(data),
        "row16": evaluate_row16(data),
        "row17": evaluate_row17(data),
    }


# =============================================================================
# Synthetic Fixture Generator & Comprehensive Exposing Mutation Suite (--run-fixtures)
# =============================================================================


def _solve_exact_radial_fixture(
    r_max: float = 7.0,
    g_w: float = G_OMEGA_P282,
    m_pi: float = M_PI_P282,
    k4: float = KAPPA4_P282,
    m_v: float = M_V_P282,
) -> dict[str, list[float]]:
    """Solve the exact 1D static P283 radial BVP so synthetic fixtures satisfy every Euler-Lagrange identity."""
    from scipy.integrate import solve_bvp

    rb_min = 1e-3
    rbm = np.geomspace(rb_min, r_max, 320)
    rbm[0], rbm[-1] = rb_min, r_max

    def make_ode_bc(mv_c: float, k4_c: float, gw_c: float):
        cc = gw_c / (2.0 * math.pi**2)

        def ode(r, y):
            f_, fp_, u_, up_ = y
            sf_, s2f_ = np.sin(f_), np.sin(2.0 * f_)
            w0p_ = (r * up_ - u_) / (r * r)
            denom = r * r + 2.0 * k4_c * (sf_ * sf_)
            fpp_ = (
                -2.0 * r * fp_
                - k4_c * s2f_ * (fp_ * fp_)
                + s2f_ * (1.0 + k4_c * sf_ * sf_ / (r * r))
                + r * r * (m_pi * m_pi) * sf_
                + cc * w0p_ * sf_ * sf_
            ) / denom
            upp_ = (mv_c * mv_c) * u_ + cc * fp_ * (sf_ * sf_) / r
            return np.vstack([fp_, fpp_, up_, upp_])

        def bc(ya, yb):
            fa, fpa, ua, upa = ya
            fb, fpb, ub, upb = yb
            bc_f0 = (fa - math.pi) - fpa * rb_min
            bc_u0 = (rb_min * upa - ua) - (1.0 / 3.0) * (mv_c * mv_c * ua + cc * (fpa**3) * rb_min) * (rb_min**2)
            kr = m_pi * r_max
            slope_f = (kr * kr + 2.0 * kr + 2.0) / (r_max * (1.0 + kr))
            return np.array([bc_f0, bc_u0, fpb + slope_f * fb, upb + mv_c * ub])

        return ode, bc

    if g_w == 0.0:
        def make_ode_bc_sk(k4_c: float):
            def ode(r, y):
                f_, fp_ = y
                sf_, s2f_ = np.sin(f_), np.sin(2.0 * f_)
                denom = r * r + 2.0 * k4_c * (sf_ * sf_)
                fpp_ = (
                    -2.0 * r * fp_
                    - k4_c * s2f_ * (fp_ * fp_)
                    + s2f_ * (1.0 + k4_c * sf_ * sf_ / (r * r))
                    + r * r * (m_pi * m_pi) * sf_
                ) / denom
                return np.vstack([fp_, fpp_])

            def bc(ya, yb):
                kr = m_pi * r_max
                slope_f = (kr * kr + 2.0 * kr + 2.0) / (r_max * (1.0 + kr))
                return np.array([(ya[0] - math.pi) - ya[1] * rb_min, yb[1] + slope_f * yb[0]])

            return ode, bc

        f_init = 2.0 * np.arctan((0.35 / rbm) ** 2) * np.exp(-0.5 * m_pi * rbm)
        y_c = np.vstack([f_init, np.gradient(f_init, rbm)])
        x_c = rbm
        for k4_s in (0.10, 0.04, k4):
            sol = solve_bvp(*make_ode_bc_sk(k4_s), x_c, y_c, tol=1e-7, bc_tol=1e-9, max_nodes=30000)
            assert sol.success, f"pure-Skyrme BVP failed at k4={k4_s}: {sol.message}"
            x_c, y_c = sol.x, sol.y
        sol = solve_bvp(*make_ode_bc_sk(k4), x_c, y_c, tol=1e-9, bc_tol=1e-11, max_nodes=40000)
        assert sol.success, f"pure-Skyrme BVP polish failed: {sol.message}"
        rq = np.geomspace(rb_min, r_max, 2500)
        f_, fp_ = sol.sol(rq)
        z = np.zeros_like(rq)
        return {
            "r": [float(v) for v in rq],
            "F": [float(v) for v in f_],
            "Fp": [float(v) for v in fp_],
            "w0": [float(v) for v in z],
            "w0p": [float(v) for v in z],
            "psi": [float(v) for v in z],
            "psip": [float(v) for v in z],
        }

    f_init = 2.0 * np.arctan((0.7 / rbm) ** 2) * np.exp(-0.5 * m_pi * rbm)
    u_init = rbm * 0.5 * np.exp(-1.5 * rbm)
    y_c = np.vstack([f_init, np.gradient(f_init, rbm), u_init, np.gradient(u_init, rbm)])
    x_c = rbm
    for mv_s in (2.5, 4.5, 6.5, m_v):
        k4_s = k4 if mv_s == m_v else max(k4, 0.03)
        sol = solve_bvp(*make_ode_bc(mv_s, k4_s, g_w), x_c, y_c, tol=1e-7, bc_tol=1e-9, max_nodes=30000)
        assert sol.success
        x_c, y_c = sol.x, sol.y
    sol = solve_bvp(*make_ode_bc(m_v, k4, g_w), x_c, y_c, tol=1e-9, bc_tol=1e-11, max_nodes=40000)
    assert sol.success

    rq = np.geomspace(rb_min, r_max, 2500)
    f_, fp_, u_, up_ = sol.sol(rq)
    w0_ = u_ / rq
    w0p_ = (rq * up_ - u_) / (rq * rq)

    def ode_tor(r, y):
        psi_, psip_ = y
        fv, fpv, _, _ = sol.sol(r)
        return np.vstack([psip_, (2.0 / (r * r) + m_v * m_v) * psi_ + (g_w / (2.0 * math.pi**2)) * fpv * (np.sin(fv) ** 2)])

    def bc_tor(ya, yb):
        return np.array([rb_min * ya[1] - 2.0 * ya[0], yb[1] + m_v * yb[0]])

    psi_init = (rbm**2) * np.exp(-2.0 * rbm)
    sol_tor = solve_bvp(ode_tor, bc_tor, rbm, np.vstack([psi_init, np.gradient(psi_init, rbm)]), tol=1e-9, bc_tol=1e-11, max_nodes=40000)
    assert sol_tor.success
    psi_, psip_ = sol_tor.sol(rq)

    return {
        "r": [float(v) for v in rq],
        "F": [float(v) for v in f_],
        "Fp": [float(v) for v in fp_],
        "w0": [float(v) for v in w0_],
        "w0p": [float(v) for v in w0p_],
        "psi": [float(v) for v in psi_],
        "psip": [float(v) for v in psip_],
    }


def _make_q_axial(q_body: float) -> list[list[float]]:
    q_t = -0.5 * q_body
    return [[q_t, 0.0, 0.0], [0.0, q_t, 0.0], [0.0, 0.0, q_body]]


def _make_static_state(
    b_val: int,
    e_tot: float,
    r_rms: float,
    q_body: float = 0.0,
    lam1: float | None = None,
    t_perp: float | None = None,
) -> dict[str, Any]:
    st: dict[str, Any] = {
        "E2": 0.55 * e_tot,
        "E0": 0.03 * e_tot,
        "E4": 0.22 * e_tot,
        "Ew": 0.20 * e_tot,
        "B_int": float(b_val) * 0.997,
        "r_rms": r_rms,
        "deg": [b_val, b_val, b_val],
        "deg_ambiguous_count": 0,
        "unit_norm_err": 1.0e-14,
        "grad_norm_rel": 2.0e-5,
        "Q_ij_fm2": _make_q_axial(q_body),
    }
    if lam1 is not None:
        l_pi = np.zeros((6, 6), dtype=np.float64)
        l_om = np.zeros((6, 6), dtype=np.float64)
        for i in range(3):
            l_pi[i, i] = 0.80 * lam1
            l_om[i, i] = 0.20 * lam1
            l_pi[i + 3, i + 3] = 0.80 * lam1
            l_om[i + 3, i + 3] = 0.20 * lam1
            l_pi[i, i + 3] = l_pi[i + 3, i] = 0.80 * lam1
            l_om[i, i + 3] = l_om[i + 3, i] = 0.20 * lam1
        st["L_pi"] = l_pi.tolist()
        st["L_omega"] = l_om.tolist()
    elif t_perp is not None:
        u_d = [0.65, 0.65, 0.55]
        l_tot = np.zeros((6, 6), dtype=np.float64)
        for i in range(3):
            l_tot[i, i] = u_d[i]
        l_tot[2, 5] = l_tot[5, 2] = -2.0 * u_d[2]
        l_tot[3, 3] = t_perp
        l_tot[4, 4] = t_perp * 1.001
        l_tot[5, 5] = 4.0 * u_d[2] + 0.002
        st["L_pi"] = (0.80 * l_tot).tolist()
        st["L_omega"] = (0.20 * l_tot).tolist()
    return st


def _make_dyn_run(
    b_val: int,
    h0: float,
    r_ref: float,
    t_end: float,
    dt_rec: float,
    h_grid: float = 0.06,
    e_abs_end: float = 0.015,
    q_body: float | None = None,
    e_kick: float | None = None,
    stretch_amp: float = 0.04,
    with_split_cuts: bool = False,
    collapse_at: float | None = None,
    shrink_to: float | None = None,
) -> dict[str, Any]:
    n = int(round(t_end / dt_rec)) + 1
    n_sub = max(1, int(math.ceil(dt_rec / (0.20 * h_grid))))
    dt_val = dt_rec / n_sub
    series = []
    for i in range(n):
        t = i * dt_rec
        frac = t / t_end if t_end > 0 else 0.0
        e_abs = e_abs_end * h0 * (1.0 - math.exp(-0.5 * t)) / (1.0 - math.exp(-0.5 * t_end)) if t_end > 0 else 0.0
        h_t = h0 - e_abs
        if collapse_at is not None and t >= collapse_at - 1e-9:
            deg = [0, 0, 0]
            b_cur = 0.40 * b_val
            r_cur = 0.30 * r_ref
        elif shrink_to is not None:
            deg = [b_val, b_val, b_val]
            b_cur = float(b_val) * 0.996
            r_cur = r_ref - (r_ref - shrink_to) * min(1.0, t / 2.5)
        else:
            deg = [b_val, b_val, b_val]
            b_cur = float(b_val) * 0.996
            r_cur = r_ref * (1.0 + stretch_amp * math.sin(1.8 * t) * math.exp(-0.35 * t))
        row: dict[str, Any] = {
            "t": t,
            "H": h_t,
            "E_abs": e_abs,
            "B": b_cur,
            "B_plus": b_cur + 0.001,
            "B_minus": -0.001,
            "deg": deg,
            "deg_ambiguous_count": 0,
            "r_rms_Bplus": r_cur,
            "r_rms_E": r_cur * 1.15,
            "f_core": 0.96 - 0.02 * math.sin(t) ** 2,
            "x_c_norm": 0.015 * frac,
            "eta_max_sample": 0.14 * math.exp(-0.2 * t) + 0.01,
        }
        if q_body is not None:
            qb_t = q_body * (1.0 + 0.03 * math.cos(1.5 * t) * math.exp(-0.3 * t))
            row["Q_ij_fm2"] = _make_q_axial(qb_t)
        if with_split_cuts:
            row["min_phi0_midplane"] = -0.35 if t < 3.0 else -0.45
            row["B_half_L"] = 0.498
            row["B_half_R"] = 0.498
        series.append(row)

    out: dict[str, Any] = {
        "series": series,
        "dt": dt_val,
        "n_sub": n_sub,
        "step_extrema": {
            "eta_max_step": 0.18,
            "ledger_max_step": 3.0e-6,
            "gauss_core_max_step": 0.0 if (collapse_at is not None or shrink_to is not None) else 4.0e-3,
            "gauss_full_max_step": 0.0 if (collapse_at is not None or shrink_to is not None) else 6.0e-3,
            "pre_norm_max_step": 1.5e-7,
            "pre_tang_max_step": 2.0e-7,
        },
    }
    if e_kick is not None:
        out["E_kick"] = e_kick
    return out


def build_passing_fixture() -> dict[str, Any]:
    """Construct a complete, physically calibrated synthetic passing dataset for all 4 row groups."""
    prof7 = _solve_exact_radial_fixture(r_max=7.0)
    prof9 = _solve_exact_radial_fixture(r_max=9.0)
    prof_no_om = _solve_exact_radial_fixture(r_max=7.0, g_w=0.0)
    p7_eval = eval_radial_p283_profile(prof7)

    e1_map = {"R1": 14.518, "R2": 14.552, "R3": 14.520}
    e2_map = {"R1": 27.795, "R2": 27.852, "R3": 27.798}
    e3_map = {"R1": 40.510, "R2": 40.595, "R3": 40.515}
    e4_map = {"R1": 52.710, "R2": 52.810, "R3": 52.718}
    r1_val, r2_val, r3_val, r4_val = 0.2279, 0.3194, 0.3580, 0.4005
    qb2_map = {"R1": -0.2285, "R2": -0.2310, "R3": -0.2288}

    def _ladder(e1: float) -> list[dict[str, Any]]:
        return [
            {
                "d": d,
                "E_fwd": e1 * mult,
                "E_bwd": e1 * (mult + 0.002),
                "m_plus": 0.498,
                "m_minus": 0.497,
                "centroid_err": 0.008,
                "lobe_occupancy": 0.84,
                "min_phi0_cut": -0.60 + 0.15 * idx,
                "cap_status": "undefined",
                "deg": [1, 1, 1],
                "deg_ambiguous_count": 0,
            }
            for idx, (d, mult) in enumerate([(0.60, 1.35), (0.80, 1.75), (1.00, 2.25), (1.20, 2.85)])
        ]

    row1_static = {}
    for rung in ("R1", "R2"):
        e1 = e1_map[rung]
        row1_static[rung] = {
            "B1_ref": _make_static_state(1, e1, r1_val),
            "split_z": _ladder(e1),
            "split_diag": _ladder(e1),
            "snapback_d1": _make_static_state(1, e1 * 1.001, r1_val * 1.004),
            "B2_split_ctrl": {
                "E_sep": 2.0 * e1 * 1.015,
                "min_phi0_cut": 0.85,
                "cap_status": "admissible",
                "half_deg_L": [1, 1, 1],
                "half_deg_R": [1, 1, 1],
                "deg_ambiguous_count": 0,
            },
        }

    h_r1d = 4.8 / 80.0
    h_r2d = 4.8 / 112.0
    h_r3d = 6.0 / 100.0
    row1_dyn = {
        "R1_dyn_S1_sub_z": _make_dyn_run(1, 15.10, R1_FROZEN_REF, 12.0, 0.25, h_r1d, e_abs_end=0.02, e_kick=0.58),
        "R1_dyn_S1_sub_diag": _make_dyn_run(1, 15.10, R1_FROZEN_REF, 12.0, 0.25, h_r1d, e_abs_end=0.02, e_kick=0.58),
        "R1_dyn_S1_sup_z": _make_dyn_run(1, 16.20, R1_FROZEN_REF, 12.0, 0.25, h_r1d, e_abs_end=0.04, e_kick=1.67, with_split_cuts=True),
        "R1_dyn_S1_C0": _make_dyn_run(1, 14.52, R1_FROZEN_REF, 6.0, 0.05, h_r1d, collapse_at=0.60),
        "R2_dyn_S1_sub_z": _make_dyn_run(1, 15.14, R1_FROZEN_REF * 1.002, 12.0, 0.25, h_r2d, e_abs_end=0.02, e_kick=0.58),
        "R2_dyn_S1_sup_z": _make_dyn_run(1, 16.24, R1_FROZEN_REF * 1.002, 12.0, 0.25, h_r2d, e_abs_end=0.04, e_kick=1.67, with_split_cuts=True),
        "R2_dyn_S1_C0": _make_dyn_run(1, 14.55, R1_FROZEN_REF, 6.0, 0.05, h_r2d, collapse_at=0.60),
        "R3_dyn_S1_sup_z": _make_dyn_run(1, 16.20, R1_FROZEN_REF * 1.001, 12.0, 0.25, h_r3d, e_abs_end=0.038, e_kick=1.67, with_split_cuts=True),
    }

    row16_static: dict[str, Any] = {
        "setA_unbound_ctrl": {"E1": 26.427, "E2": 54.655},
    }
    for rung in ("R1", "R2", "R3"):
        row16_static[rung] = {
            "B1": _make_static_state(1, e1_map[rung], r1_val, lam1=0.353),
            "B2_seed_torus": _make_static_state(2, e2_map[rung], r2_val, q_body=qb2_map[rung], t_perp=1.28),
            "B2_seed_sep11": _make_static_state(2, e2_map[rung] * 1.0004, r2_val * 1.0005, q_body=qb2_map[rung] * 1.001, t_perp=1.281),
        }
    row16_static["R3"]["B2_sep_ref_E"] = 2.0 * e1_map["R3"] * 0.998

    ts_dt = [0.0, 0.5, 1.0, 1.5, 2.0]
    s_dt = [
        {"t": t, "H": 27.99 * (1.0 + 4.0e-6 * t / 2.0), "r_rms_Bplus": R2_FROZEN_REF * (1.0 + 1.0e-5 * t), "B": 1.996, "deg": [2, 2, 2], "deg_ambiguous_count": 0, "f_core": 0.999}
        for t in ts_dt
    ]
    s_dt2 = [
        {"t": t, "H": 27.99 * (1.0 + 2.5e-7 * t / 2.0), "r_rms_Bplus": R2_FROZEN_REF * (1.0 + 1.0e-5 * t + 2.0e-7), "B": 1.996, "deg": [2, 2, 2], "deg_ambiguous_count": 0, "f_core": 0.999}
        for t in ts_dt
    ]

    row16_dyn = {
        "R1_dyn_D2_A0": _make_dyn_run(2, 27.80, R2_FROZEN_REF, 12.0, 0.25, h_r1d, q_body=qb2_map["R1"]),
        "R1_dyn_D2_A3": _make_dyn_run(2, 27.94, R2_FROZEN_REF, 12.0, 0.25, h_r1d, q_body=qb2_map["R1"]),
        "R1_dyn_D2_C0": _make_dyn_run(2, 27.80, R2_FROZEN_REF, 6.0, 0.05, h_r1d, collapse_at=0.80),
        "R1_dyn_D2_C1": _make_dyn_run(2, 22.80, R2_FROZEN_REF, 6.0, 0.05, h_r1d, shrink_to=0.63 * R2_FROZEN_REF),
        "R2_dyn_D2_A0": _make_dyn_run(2, 27.85, R2_FROZEN_REF * 1.003, 12.0, 0.25, h_r2d, q_body=qb2_map["R2"]),
        "R2_dyn_D2_A3": _make_dyn_run(2, 27.99, R2_FROZEN_REF * 1.003, 12.0, 0.25, h_r2d, q_body=qb2_map["R2"]),
        "R2_dyn_D2_C0": _make_dyn_run(2, 27.85, R2_FROZEN_REF, 6.0, 0.05, h_r2d, collapse_at=0.80),
        "R2_dyn_D2_C1": _make_dyn_run(2, 22.85, R2_FROZEN_REF, 6.0, 0.05, h_r2d, shrink_to=0.62 * R2_FROZEN_REF),
        "R3_dyn_D2_A3": _make_dyn_run(2, 27.94, R2_FROZEN_REF * 1.001, 12.0, 0.25, h_r3d, q_body=qb2_map["R3"]),
        "R2_dyn_D2_A3_dt2": {"series_dt": s_dt, "series_dt2": s_dt2},
    }

    row17_static = {}
    for rung in ("R1", "R2", "R3"):
        row17_static[rung] = {
            "B3": _make_static_state(3, e3_map[rung], r3_val, q_body=0.002),
            "B3_seed_asym": _make_static_state(3, e3_map[rung] * 1.0004, r3_val * 1.0005, q_body=0.002),
            "B4": _make_static_state(4, e4_map[rung], r4_val, q_body=-0.003),
            "B4_seed_asym": _make_static_state(4, e4_map[rung] * 1.0003, r4_val * 1.0004, q_body=-0.003),
        }
    row17_dyn = {
        "R1_dyn_D4_A3": _make_dyn_run(4, 52.97, R4_FROZEN_REF, 8.0, 0.25, h_r1d),
        "R1_dyn_D4_C0": _make_dyn_run(4, 52.71, R4_FROZEN_REF, 5.0, 0.05, h_r1d, collapse_at=0.80),
        "R2_dyn_D4_A3": _make_dyn_run(4, 53.07, R4_FROZEN_REF * 1.003, 8.0, 0.25, h_r2d),
        "R2_dyn_D4_C0": _make_dyn_run(4, 52.81, R4_FROZEN_REF, 5.0, 0.05, h_r2d, collapse_at=0.80),
    }

    c3d_r1 = {
        "Lam_tot": p7_eval["Lam_tot"] * 0.985,
        "Delta_N_MeV": p7_eval["Delta_N_MeV"] * 1.015,
        "r_p_fm": p7_eval["r_p_fm"] * 0.990,
        "r2_n_full_fm2": p7_eval["r2_n_full_fm2"] * 0.980,
        "g_A_pcac_ball": p7_eval["g_A_pcac_ball"] * 0.988,
        "mu_ratio_min": p7_eval["mu_ratio_min"] * 1.008,
    }
    c3d_r2 = {
        "Lam_tot": p7_eval["Lam_tot"] * 0.996,
        "Delta_N_MeV": p7_eval["Delta_N_MeV"] * 1.004,
        "r_p_fm": p7_eval["r_p_fm"] * 0.997,
        "r2_n_full_fm2": p7_eval["r2_n_full_fm2"] * 0.995,
        "g_A_pcac_ball": p7_eval["g_A_pcac_ball"] * 0.996,
        "mu_ratio_min": p7_eval["mu_ratio_min"] * 1.002,
    }

    r2_i1_fm2_ref = p7_eval["r_p_fm"] ** 2 - p7_eval["r2_n_full_fm2"]

    return {
        "row1": {
            "fd_grad_rel_err": 1.2e-10,
            "static": row1_static,
            "dynamical": row1_dyn,
            "embedded_summary": {
                "R2_barrier_over_E1": 1.85,
                "R2_S1_sub_r_late": eval_dyn_trajectory(row1_dyn["R2_dyn_S1_sub_z"], 1, 12.0, 0.25, R1_FROZEN_REF, 4.8)["r_late_mean"],
            },
        },
        "rows13_14": {
            "radial_rmax7": prof7,
            "radial_rmax9": prof9,
            "mut_no_omega_profile": prof_no_om,
            "external_field_variations": {
                "f1_Q_I1": 1.0 + 1.0e-9,
                "fr2_r2_I1_fm2": r2_i1_fm2_ref * (1.0 + 2.0e-9),
                "core_probe_rel_err": 3.0e-9,
                "shell_probe_rel_err": 4.0e-9,
                "mag_A3_rel_err": 2.0e-9,
            },
            "crosscheck_3d": {"R1": c3d_r1, "R2": c3d_r2},
            "embedded_summary": {
                "mu_ratio_min": p7_eval["mu_ratio_min"],
                "g_A_pcac_full": p7_eval["g_A_pcac_full"],
                "r2_n_full_fm2": p7_eval["r2_n_full_fm2"],
                "r_p_fm": p7_eval["r_p_fm"],
                "Delta_N_MeV": p7_eval["Delta_N_MeV"],
            },
        },
        "row16": {
            "static": row16_static,
            "dynamical": row16_dyn,
            "embedded_summary": {
                "R2_Delta_cl": 2.0 * e1_map["R2"] - e2_map["R2"],
                "R2_Qd_fm2": -0.2 * qb2_map["R2"],
            },
        },
        "row17": {
            "static": row17_static,
            "dynamical": row17_dyn,
            "embedded_summary": {
                "R2_gap3": (e2_map["R2"] + e1_map["R2"]) - e3_map["R2"],
                "R2_gap4": min(2.0 * e2_map["R2"], e3_map["R2"] + e1_map["R2"]) - e4_map["R2"],
            },
        },
        "g6_audit": {
            "equation_to_code_fidelity": True,
            "row1": {
                "B1_ref": _make_static_state(1, e1_map["R1"] * 1.001, r1_val),
                "snapback_d1": _make_static_state(1, e1_map["R1"] * 1.002, r1_val),
                "split_z_d1": {
                    "d": 1.00,
                    # Matches primary R1 d = 1.00 excursion (2.25 - 1 = 1.25), NOT d = 1.20 peak!
                    "E_fwd": e1_map["R1"] * 1.001 * 2.26,
                    "min_phi0_cut": -0.32,
                    "cap_status": "undefined",
                },
                "B2_split_ctrl": copy.deepcopy(row1_static["R1"]["B2_split_ctrl"]),
                "S1_sub_z": copy.deepcopy(row1_dyn["R1_dyn_S1_sub_z"]),
                "S1_sup_z": copy.deepcopy(row1_dyn["R1_dyn_S1_sup_z"]),
                "S1_C0": copy.deepcopy(row1_dyn["R1_dyn_S1_C0"]),
            },
            "rows13_14": {
                "radial_rmax7": copy.deepcopy(prof7),
                "radial_rmax9": copy.deepcopy(prof9),
                "mut_no_omega_profile": copy.deepcopy(prof_no_om),
                "crosscheck_3d_R1": copy.deepcopy(c3d_r1),
            },
            "row16": {
                "B1": copy.deepcopy(row16_static["R1"]["B1"]),
                "B2_seed_torus": copy.deepcopy(row16_static["R1"]["B2_seed_torus"]),
                "setA_unbound_ctrl": {"E1": 26.470, "E2": 54.710},
                "D2_A3": copy.deepcopy(row16_dyn["R1_dyn_D2_A3"]),
                "D2_C0": copy.deepcopy(row16_dyn["R1_dyn_D2_C0"]),
                "D2_C1": copy.deepcopy(row16_dyn["R1_dyn_D2_C1"]),
            },
            "row17": {
                "B3": copy.deepcopy(row17_static["R1"]["B3"]),
                "B4": copy.deepcopy(row17_static["R1"]["B4"]),
                "D4_A3": copy.deepcopy(row17_dyn["R1_dyn_D4_A3"]),
                "D4_C0": copy.deepcopy(row17_dyn["R1_dyn_D4_C0"]),
            },
        },
    }


def run_fixtures() -> int:
    base = build_passing_fixture()
    tests: list[tuple[str, Any, dict[str, int]]] = []

    def _add(name: str, mut_fn, expected_priorities: dict[str, int]) -> None:
        tests.append((name, mut_fn, expected_priorities))

    # --- Original 30 core fixtures ---
    _add("01_baseline_all_pass", lambda d: None, {"row1": 3, "rows13_14": 3, "row16": 3, "row17": 3})

    def _m02(d):
        d["row1"]["fd_grad_rel_err"] = 2.0e-8

    _add("02_r1_fd_grad_fail", _m02, {"row1": 1, "rows13_14": 3, "row16": 3, "row17": 3})

    def _m03(d):
        d["row1"]["static"]["R2"]["split_z"][3]["min_phi0_cut"] = 0.25
        d["row1"]["static"]["R2"]["split_z"][3]["cap_status"] = "admissible"

    _add("03_r1_static_bridge_code_check", _m03, {"row1": 1, "rows13_14": 3, "row16": 3, "row17": 3})

    def _m04(d):
        e1 = d["row1"]["static"]["R2"]["B1_ref"]["E2"] / 0.55
        for pt in d["row1"]["static"]["R2"]["split_diag"]:
            pt["E_fwd"] = e1 * 1.05
            pt["E_bwd"] = e1 * 1.05

    _add("04_r1_barrier_too_low", _m04, {"row1": 4, "rows13_14": 3, "row16": 3, "row17": 3})

    def _m05(d):
        d["row1"]["static"]["R2"]["B2_split_ctrl"]["cap_status"] = "undefined"

    _add("05_r1_b2_split_ctrl_fail", _m05, {"row1": 1, "rows13_14": 3, "row16": 3, "row17": 3})

    def _m06(d):
        d["row1"]["dynamical"]["R2_dyn_S1_sup_z"]["step_extrema"]["eta_max_step"] = 1.05

    _add("06_r1_dyn_step_eta_cross", _m06, {"row1": 1, "rows13_14": 3, "row16": 3, "row17": 3})

    def _m07(d):
        for arm in ("R1_dyn_S1_sup_z", "R2_dyn_S1_sup_z", "R3_dyn_S1_sup_z"):
            for row in d["row1"]["dynamical"][arm]["series"]:
                if row["t"] >= 6.0:
                    row["f_core"] = 0.60
        for row in d["g6_audit"]["row1"]["S1_sup_z"]["series"]:
            if row["t"] >= 6.0:
                row["f_core"] = 0.60

    _add("07_r1_dyn_sup_core_delocalized", _m07, {"row1": 4, "rows13_14": 3, "row16": 3, "row17": 3})

    def _m08(d):
        for row in d["row1"]["dynamical"]["R2_dyn_S1_C0"]["series"]:
            row["deg"] = [1, 1, 1]
            row["B"] = 0.996
            row["r_rms_Bplus"] = R1_FROZEN_REF
            row["r_rms_E"] = R1_FROZEN_REF * 1.15

    _add("08_r1_dyn_c0_pinned", _m08, {"row1": 1, "rows13_14": 3, "row16": 3, "row17": 3})

    def _m09(d):
        d["row1"]["dynamical"]["R2_dyn_S1_sub_z"]["series"].pop(10)

    _add("09_r1_dyn_timestamp_gap", _m09, {"row1": 1, "rows13_14": 3, "row16": 3, "row17": 3})

    def _m10(d):
        for row in d["row1"]["dynamical"]["R2_dyn_S1_sup_z"]["series"]:
            row["H"] += row["E_abs"] * 0.9
            row["E_abs"] *= 0.1

    _add("10_r1_dyn_sup_low_radiation", _m10, {"row1": 4, "rows13_14": 3, "row16": 3, "row17": 3})

    def _m11(d):
        d["rows13_14"]["radial_rmax7"]["psi"] = [v * 1.05 for v in d["rows13_14"]["radial_rmax7"]["psi"]]

    _add("11_r13_14_wrong_radius_broken", _m11, {"row1": 3, "rows13_14": 1, "row16": 3, "row17": 3})

    def _m12(d):
        d["rows13_14"]["mut_no_omega_profile"] = copy.deepcopy(d["rows13_14"]["radial_rmax7"])

    _add("12_r13_14_mut_no_omega_fails", _m12, {"row1": 3, "rows13_14": 1, "row16": 3, "row17": 3})

    def _m13(d):
        d["rows13_14"]["crosscheck_3d"]["R2"]["g_A_pcac_ball"] *= 1.12

    _add("13_r13_14_3d_crosscheck_fail", _m13, {"row1": 3, "rows13_14": 1, "row16": 3, "row17": 3})

    def _m14(d):
        d["rows13_14"]["external_field_variations"]["mag_A3_rel_err"] = 5.0e-5

    _add("14_r13_14_ext_var_mismatch", _m14, {"row1": 3, "rows13_14": 1, "row16": 3, "row17": 3})

    def _m15(d):
        d["g6_audit"]["rows13_14"]["radial_rmax7"]["F"] = [v * 0.999 for v in d["g6_audit"]["rows13_14"]["radial_rmax7"]["F"]]

    _add("15_r13_14_g6_radial_disagree", _m15, {"row1": 3, "rows13_14": 2, "row16": 3, "row17": 3})

    def _m16(d):
        d["row16"]["static"]["R2"]["B2_seed_sep11"]["E2"] *= 1.08

    _add("16_r16_seed_mismatch", _m16, {"row1": 3, "rows13_14": 3, "row16": 1, "row17": 3})

    def _m17(d):
        for rung in ("R1", "R2", "R3"):
            d["row16"]["static"][rung]["B2_seed_torus"]["Q_ij_fm2"] = _make_q_axial(+0.23)
            d["row16"]["static"][rung]["B2_seed_sep11"]["Q_ij_fm2"] = _make_q_axial(+0.23)
        d["g6_audit"]["row16"]["B2_seed_torus"]["Q_ij_fm2"] = _make_q_axial(+0.23)
        d["row16"]["embedded_summary"]["R2_Qd_fm2"] = -0.2 * 0.23

    _add("17_r16_static_Qd_sign_flip", _m17, {"row1": 3, "rows13_14": 3, "row16": 4, "row17": 3})

    def _m18(d):
        for rung in ("R1", "R2", "R3"):
            st2 = _make_static_state(2, d["row16"]["static"][rung]["B2_seed_torus"]["E2"] / 0.55, 0.3194, q_body=-0.23, t_perp=0.25)
            d["row16"]["static"][rung]["B2_seed_torus"]["L_pi"] = st2["L_pi"]
            d["row16"]["static"][rung]["B2_seed_torus"]["L_omega"] = st2["L_omega"]
            d["row16"]["static"][rung]["B2_seed_sep11"]["L_pi"] = st2["L_pi"]
            d["row16"]["static"][rung]["B2_seed_sep11"]["L_omega"] = st2["L_omega"]
        d["g6_audit"]["row16"]["B2_seed_torus"]["L_pi"] = d["row16"]["static"]["R1"]["B2_seed_torus"]["L_pi"]
        d["g6_audit"]["row16"]["B2_seed_torus"]["L_omega"] = d["row16"]["static"]["R1"]["B2_seed_torus"]["L_omega"]

    _add("18_r16_static_rotor_unbound", _m18, {"row1": 3, "rows13_14": 3, "row16": 4, "row17": 3})

    def _m19(d):
        d["row16"]["dynamical"]["R2_dyn_D2_A3"]["series"][25]["Q_ij_fm2"] = _make_q_axial(+0.10)

    _add("19_r16_dyn_Qd_flip_midrun", _m19, {"row1": 3, "rows13_14": 3, "row16": 4, "row17": 3})

    def _m20(d):
        for row in d["row16"]["dynamical"]["R2_dyn_D2_A3_dt2"]["series_dt2"]:
            if row["t"] > 0:
                row["H"] = 27.99 * (1.0 + 3.0e-6 * row["t"] / 2.0)

    _add("20_r16_dyn_dt2_order_fail", _m20, {"row1": 3, "rows13_14": 3, "row16": 1, "row17": 3})

    def _m21(d):
        for row in d["row16"]["dynamical"]["R2_dyn_D2_C1"]["series"]:
            row["r_rms_Bplus"] = 0.315

    _add("21_r16_dyn_c1_no_shrink", _m21, {"row1": 3, "rows13_14": 3, "row16": 1, "row17": 3})

    def _m22(d):
        for rung in ("R1", "R2", "R3"):
            e2 = d["row16"]["static"][rung]["B2_seed_torus"]["E2"] / 0.55
            st4 = _make_static_state(4, 2.0 * e2 + 0.5, 0.4005, q_body=-0.003)
            d["row17"]["static"][rung]["B4"] = st4
            d["row17"]["static"][rung]["B4_seed_asym"] = copy.deepcopy(st4)
        d["g6_audit"]["row17"]["B4"] = copy.deepcopy(d["row17"]["static"]["R1"]["B4"])
        e1 = d["row16"]["static"]["R2"]["B1"]["E2"] / 0.55
        e2 = d["row16"]["static"]["R2"]["B2_seed_torus"]["E2"] / 0.55
        e3 = d["row17"]["static"]["R2"]["B3"]["E2"] / 0.55
        e4 = d["row17"]["static"]["R2"]["B4"]["E2"] / 0.55
        d["row17"]["embedded_summary"]["R2_gap4"] = min(2.0 * e2, e3 + e1) - e4

    _add("22_r17_breakup_2E2_fail", _m22, {"row1": 3, "rows13_14": 3, "row16": 3, "row17": 4})

    def _m23(d):
        for arm in ("R1_dyn_D4_A3", "R2_dyn_D4_A3"):
            d["row17"]["dynamical"][arm]["series"][20]["deg"] = [3, 3, 3]
        d["g6_audit"]["row17"]["D4_A3"]["series"][20]["deg"] = [3, 3, 3]

    _add("23_r17_dyn_b4_deg_drop", _m23, {"row1": 3, "rows13_14": 3, "row16": 3, "row17": 4})

    def _m23b(d):
        d["row17"]["dynamical"]["R2_dyn_D4_A3"]["series"][20]["deg"] = [3, 3, 3]

    _add("23b_r17_single_grid_event_p1", _m23b, {"row1": 3, "rows13_14": 3, "row16": 3, "row17": 1})

    def _m23c(d):
        for row in d["row16"]["dynamical"]["R2_dyn_D2_C1"]["series"]:
            if row["t"] >= 0.50:
                row["B"] = 1.20

    _add("23c_r16_c1_charge_loss_before_con", _m23c, {"row1": 3, "rows13_14": 3, "row16": 1, "row17": 3})

    def _m24(d):
        for row in d["g6_audit"]["row16"]["D2_A3"]["series"]:
            row["r_rms_Bplus"] *= 1.075

    _add("24_g6_same_side_disagree_r16", _m24, {"row1": 3, "rows13_14": 3, "row16": 2, "row17": 3})

    def _m25(d):
        e2 = d["g6_audit"]["row16"]["B2_seed_torus"]["E2"] / 0.55
        d["g6_audit"]["row17"]["B4"] = _make_static_state(4, 2.0 * e2 + 0.5, 0.4005, q_body=-0.003)

    _add("25_g6_opposite_side_r17", _m25, {"row1": 3, "rows13_14": 3, "row16": 3, "row17": 2})

    def _m26(d):
        d["g6_audit"]["equation_to_code_fidelity"] = False

    _add("26_g6_eq_fidelity_false", _m26, {"row1": 2, "rows13_14": 2, "row16": 2, "row17": 2})

    def _m27(d):
        d["row16"]["embedded_summary"]["R2_Qd_fm2"] = 0.286

    _add("27_stale_summary_tampered", _m27, {"row1": 3, "rows13_14": 3, "row16": 2, "row17": 3})

    def _m28(d):
        d["row1"]["dynamical"]["R2_dyn_S1_sup_z"]["step_extrema"]["eta_max_step"] = 1.20
        d["g6_audit"]["equation_to_code_fidelity"] = False

    _add("28_p1_beats_p2_precedence", _m28, {"row1": 1, "rows13_14": 2, "row16": 2, "row17": 2})

    # --- New D17 Audit Remediation Hardening Fixtures (entry_1340-1344) ---
    # 29. Frozen § 2.6 r_4 = 0.400 (0.57 > 1.4*0.400 = 0.56 on R1_dyn_D4_A3 only -> P1, even if fitted r4=0.422!)
    def _m29(d):
        for rung in ("R1", "R2", "R3"):
            d["row17"]["static"][rung]["B4"]["r_rms"] = 0.422
            d["row17"]["static"][rung]["B4_seed_asym"]["r_rms"] = 0.422
        d["row17"]["dynamical"]["R1_dyn_D4_A3"]["series"][1]["r_rms_Bplus"] = 0.57

    _add("29_frozen_r4_0400_enforced", _m29, {"row1": 3, "rows13_14": 3, "row16": 3, "row17": 1})

    # 30. D4 launch eta0 > 0.25 with consistent step_ext -> P1
    def _m30(d):
        d["row17"]["dynamical"]["R2_dyn_D4_A3"]["series"][0]["eta_max_sample"] = 0.30
        d["row17"]["dynamical"]["R2_dyn_D4_A3"]["step_extrema"]["eta_max_step"] = 0.30

    _add("30_d4_launch_eta0_gt_025", _m30, {"row1": 3, "rows13_14": 3, "row16": 3, "row17": 1})

    # 31. D4 invalid dt = 1.0 (> 0.20*h) -> P1
    def _m31(d):
        d["row17"]["dynamical"]["R2_dyn_D4_A3"]["dt"] = 1.0

    _add("31_d4_dt_exceeds_cfl", _m31, {"row1": 3, "rows13_14": 3, "row16": 3, "row17": 1})

    # 32. Negative pre_tang_max_step -> P1
    def _m32(d):
        d["row17"]["dynamical"]["R2_dyn_D4_A3"]["step_extrema"]["pre_tang_max_step"] = -1.0e-6

    _add("32_negative_pre_tang_rejected", _m32, {"row1": 3, "rows13_14": 3, "row16": 3, "row17": 1})

    # 33. Pre-collapse R1 D4_C0 r_rms_E = null -> P1
    def _m33(d):
        d["row17"]["dynamical"]["R1_dyn_D4_C0"]["series"][2]["r_rms_E"] = None

    _add("33_pre_collapse_r_rms_E_null_p1", _m33, {"row1": 3, "rows13_14": 3, "row16": 3, "row17": 1})

    # 34. Post-collapse D4_C0 H = null & post-contraction D2_C1 H = null -> ALLOWED (stays P3 per § 2.6!)
    def _m34(d):
        d["row17"]["dynamical"]["R1_dyn_D4_C0"]["series"][-1]["H"] = None
        d["row16"]["dynamical"]["R1_dyn_D2_C1"]["series"][-1]["H"] = None

    _add("34_post_event_ctrl_H_null_allowed", _m34, {"row1": 3, "rows13_14": 3, "row16": 3, "row17": 3})

    # 35. Reproduced D4 Class A then G6-only post-event H = null -> P4 (NOT P2, per #851 readings 6-7!)
    def _m35(d):
        for arm in ("R1_dyn_D4_A3", "R2_dyn_D4_A3"):
            d["row17"]["dynamical"][arm]["series"][10]["deg"] = [3, 3, 3]
        d["g6_audit"]["row17"]["D4_A3"]["series"][10]["deg"] = [3, 3, 3]
        d["g6_audit"]["row17"]["D4_A3"]["series"][15]["H"] = None

    _add("35_g6_post_event_H_null_routes_p4", _m35, {"row1": 3, "rows13_14": 3, "row16": 3, "row17": 4})

    # 36. Empty pre_event_extrema on event run -> clean P1 (NO KeyError!)
    def _m36(d):
        d["row17"]["dynamical"]["R1_dyn_D4_A3"]["series"][10]["deg"] = [3, 3, 3]
        d["row17"]["dynamical"]["R1_dyn_D4_A3"]["pre_event_extrema"] = {}

    _add("36_empty_pre_event_extrema_no_crash", _m36, {"row1": 3, "rows13_14": 3, "row16": 3, "row17": 1})

    # 37. Null dynamical block -> clean P1 (NO AttributeError!)
    def _m37(d):
        d["row17"]["dynamical"] = None

    _add("37_null_dynamical_block_no_crash", _m37, {"row1": 3, "rows13_14": 3, "row16": 3, "row17": 1})

    # 38. D2_A3_dt2 truncated to t = 1.5 without event -> P1
    def _m38(d):
        d["row16"]["dynamical"]["R2_dyn_D2_A3_dt2"]["series_dt"].pop()
        d["row16"]["dynamical"]["R2_dyn_D2_A3_dt2"]["series_dt2"].pop()

    _add("38_dt2_truncated_no_event_p1", _m38, {"row1": 3, "rows13_14": 3, "row16": 1, "row17": 3})

    # 39. D2_A3_dt2 H0 = 0 -> clean P1 (NO ZeroDivisionError!)
    def _m39(d):
        d["row16"]["dynamical"]["R2_dyn_D2_A3_dt2"]["series_dt"][0]["H"] = 0.0

    _add("39_dt2_H0_zero_no_crash", _m39, {"row1": 3, "rows13_14": 3, "row16": 1, "row17": 3})

    # 40. D2_A3_dt2 Class A at t = 1.5 followed by H drift at t = 2.0 -> scored strictly pre-event (stays P3!)
    def _m40(d):
        d["row16"]["dynamical"]["R2_dyn_D2_A3_dt2"]["series_dt"][3]["deg"] = [1, 1, 1]
        d["row16"]["dynamical"]["R2_dyn_D2_A3_dt2"]["series_dt"][4]["H"] = 99.0

    _add("40_dt2_pre_event_scoring_only", _m40, {"row1": 3, "rows13_14": 3, "row16": 3, "row17": 3})

    # 41. R1-only D2_A0 B_minus/B_plus = 2.9% -> stays P3 (G16_dyn physical clauses are on R2_dyn per § 3!)
    def _m41(d):
        d["row16"]["dynamical"]["R1_dyn_D2_A0"]["series"][10]["B_minus"] = -0.058

    _add("41_r1_only_d2_a0_bminus_stays_p3", _m41, {"row1": 3, "rows13_14": 3, "row16": 3, "row17": 3})

    # 42. G6 Row 1 individual faults: E_sep=1, snap E2+=3, split_z_d1.d=1.2, sub eta0=0.6, sup E_kick=100 -> each P2!
    def _m42a(d):
        d["g6_audit"]["row1"]["B2_split_ctrl"]["E_sep"] = 1.0

    _add("42a_g6_r1_E_sep_fault", _m42a, {"row1": 2, "rows13_14": 3, "row16": 3, "row17": 3})

    def _m42b(d):
        d["g6_audit"]["row1"]["snapback_d1"]["E2"] += 3.0

    _add("42b_g6_r1_snap_E_fault", _m42b, {"row1": 2, "rows13_14": 3, "row16": 3, "row17": 3})

    def _m42c(d):
        d["g6_audit"]["row1"]["split_z_d1"]["d"] = 1.2

    _add("42c_g6_r1_split_wrong_d", _m42c, {"row1": 2, "rows13_14": 3, "row16": 3, "row17": 3})

    def _m42d(d):
        d["g6_audit"]["row1"]["S1_sub_z"]["series"][0]["eta_max_sample"] = 0.60
        d["g6_audit"]["row1"]["S1_sub_z"]["step_extrema"]["eta_max_step"] = 0.60

    _add("42d_g6_r1_sub_eta0_fault", _m42d, {"row1": 2, "rows13_14": 3, "row16": 3, "row17": 3})

    def _m42e(d):
        d["g6_audit"]["row1"]["S1_sup_z"]["E_kick"] = 100.0

    _add("42e_g6_r1_sup_Ekick_fault", _m42e, {"row1": 2, "rows13_14": 3, "row16": 3, "row17": 3})

    # 43. Primary R1 d=1.00 changed to E=16 while d=1.20 stays high -> G6 d=1.00 MUST disagree -> P2!
    def _m43(d):
        d["row1"]["static"]["R1"]["split_z"][2]["E_fwd"] = 16.0
        d["row1"]["static"]["R1"]["split_z"][2]["E_bwd"] = 16.0

    _add("43_r1_d1_vs_g6_d1_exact_match", _m43, {"row1": 2, "rows13_14": 3, "row16": 3, "row17": 3})

    # 44. G6-only 11% sponge absorption preserving H + E_abs on D2_A3 and D4_A3 -> P2 on both!
    def _m44(d):
        for gkey, arm in (("row16", "D2_A3"), ("row17", "D4_A3")):
            s = d["g6_audit"][gkey][arm]["series"]
            h0 = s[0]["H"]
            s[-1]["E_abs"] = 0.11 * h0
            s[-1]["H"] = h0 - s[-1]["E_abs"]

    _add("44_g6_only_11pct_absorption_p2", _m44, {"row1": 3, "rows13_14": 3, "row16": 2, "row17": 2})

    # 45. Set A hardening: deleting G6 SetA -> P2; G6 SetA E2=50 -> P2; primary negative vacuum SetA -> P1
    def _m45a(d):
        del d["g6_audit"]["row16"]["setA_unbound_ctrl"]

    _add("45a_g6_setA_missing_p2", _m45a, {"row1": 3, "rows13_14": 3, "row16": 2, "row17": 3})

    def _m45b(d):
        d["g6_audit"]["row16"]["setA_unbound_ctrl"]["E2"] = 50.0

    _add("45b_g6_setA_bound_E2_50_p2", _m45b, {"row1": 3, "rows13_14": 3, "row16": 2, "row17": 3})

    def _m45c(d):
        d["row16"]["static"]["setA_unbound_ctrl"] = {"E1": -2.08e-12, "E2": -9.74e-13}

    _add("45c_prim_setA_neg_vacuum_p1", _m45c, {"row1": 3, "rows13_14": 3, "row16": 1, "row17": 3})

    # 46. Nuclear seed & G6 checks: R2 sep11 axial lock -> P4; G6 axial lock -> P2; Q transverse degeneracy -> P1!
    def _m46a(d):
        l_pi = np.array(d["row16"]["static"]["R2"]["B2_seed_sep11"]["L_pi"])
        l_pi[5, 5] += 0.90
        d["row16"]["static"]["R2"]["B2_seed_sep11"]["L_pi"] = l_pi.tolist()

    _add("46a_r2_sep11_axial_lock_p4", _m46a, {"row1": 3, "rows13_14": 3, "row16": 4, "row17": 3})

    def _m46b(d):
        l_pi = np.array(d["g6_audit"]["row16"]["B2_seed_torus"]["L_pi"])
        l_pi[5, 5] += 0.12
        d["g6_audit"]["row16"]["B2_seed_torus"]["L_pi"] = l_pi.tolist()

    _add("46b_g6_b2_axial_lock_p2", _m46b, {"row1": 3, "rows13_14": 3, "row16": 2, "row17": 3})

    def _m46c(d):
        # Transverse degeneracy must route to P1 (NOT P4) per § 3 G16_static
        q = np.array(d["row16"]["static"]["R2"]["B2_seed_torus"]["Q_ij_fm2"])
        q[0, 0] += 0.02
        q[1, 1] -= 0.02
        d["row16"]["static"]["R2"]["B2_seed_torus"]["Q_ij_fm2"] = q.tolist()

    _add("46c_b2_trans_degen_routes_p1", _m46c, {"row1": 3, "rows13_14": 3, "row16": 1, "row17": 3})

    # 47. Asymmetric B3 anisotropy -> P4; G6 B4 anisotropy -> P2; clean integer degree miss -> P4 vs amb -> P1
    def _m47a(d):
        d["row17"]["static"]["R2"]["B3_seed_asym"]["Q_ij_fm2"] = _make_q_axial(0.10)

    _add("47a_r2_b3_asym_aniso_p4", _m47a, {"row1": 3, "rows13_14": 3, "row16": 3, "row17": 4})

    def _m47b(d):
        d["g6_audit"]["row17"]["B4"]["Q_ij_fm2"] = _make_q_axial(0.10)

    _add("47b_g6_b4_aniso_p2", _m47b, {"row1": 3, "rows13_14": 3, "row16": 3, "row17": 2})

    def _m47c(d):
        # Clean non-ambiguous integer degree miss on R2 B4 (matching G6 not needed on R2) -> P4
        d["row17"]["static"]["R2"]["B4"]["deg"] = [3, 3, 3]

    _add("47c_static_clean_int_deg_miss_p4", _m47c, {"row1": 3, "rows13_14": 3, "row16": 3, "row17": 4})

    def _m47d(d):
        # Ambiguous degree -> P1
        d["row17"]["static"]["R2"]["B4"]["deg_ambiguous_count"] = 1

    _add("47d_static_ambiguous_deg_p1", _m47d, {"row1": 3, "rows13_14": 3, "row16": 3, "row17": 1})

    # 48. Rows 13 & 14 hardening: rmax7 duplicated as rmax9 -> P1; missing G6 rmax9 -> P2; missing G6 no-omega -> P2;
    #     G6 Delta_N_3D = -1e12 -> P2; G6 PCAC mismatch -> P2; primary no-omega bad B / nonzero vector fields -> P1;
    #     negative external-field residual -> P1
    def _m48a(d):
        d["rows13_14"]["radial_rmax9"] = copy.deepcopy(d["rows13_14"]["radial_rmax7"])

    _add("48a_r13_14_rmax7_dup_as_rmax9_p1", _m48a, {"row1": 3, "rows13_14": 1, "row16": 3, "row17": 3})

    def _m48b(d):
        del d["g6_audit"]["rows13_14"]["radial_rmax9"]

    _add("48b_r13_14_missing_g6_rmax9_p2", _m48b, {"row1": 3, "rows13_14": 2, "row16": 3, "row17": 3})

    def _m48c(d):
        del d["g6_audit"]["rows13_14"]["mut_no_omega_profile"]

    _add("48c_r13_14_missing_g6_no_omega_p2", _m48c, {"row1": 3, "rows13_14": 2, "row16": 3, "row17": 3})

    def _m48d(d):
        d["g6_audit"]["rows13_14"]["crosscheck_3d_R1"]["Delta_N_MeV"] = -1.0e12

    _add("48d_r13_14_g6_3d_DeltaN_bad_p2", _m48d, {"row1": 3, "rows13_14": 2, "row16": 3, "row17": 3})

    def _m48e(d):
        # Corrupt Fp slightly at the outer tail of G6 rmax7 to break PCAC-Noether while keeping entry_801 tiny
        d["g6_audit"]["rows13_14"]["radial_rmax7"]["Fp"][-1] = -0.5

    _add("48e_r13_14_g6_pcac_mismatch_p2", _m48e, {"row1": 3, "rows13_14": 2, "row16": 3, "row17": 3})

    def _m48f(d):
        d["rows13_14"]["mut_no_omega_profile"]["Fp"] = [v * 0.0064 for v in d["rows13_14"]["mut_no_omega_profile"]["Fp"]]

    _add("48f_r13_14_no_omega_bad_B_p1", _m48f, {"row1": 3, "rows13_14": 1, "row16": 3, "row17": 3})

    def _m48g(d):
        d["rows13_14"]["mut_no_omega_profile"]["w0"] = [1000.0 for _ in d["rows13_14"]["mut_no_omega_profile"]["w0"]]

    _add("48g_r13_14_no_omega_nonzero_vec_p1", _m48g, {"row1": 3, "rows13_14": 1, "row16": 3, "row17": 3})

    def _m48h(d):
        d["rows13_14"]["external_field_variations"]["core_probe_rel_err"] = -1.0e-7

    _add("48h_r13_14_negative_ext_residual_p1", _m48h, {"row1": 3, "rows13_14": 1, "row16": 3, "row17": 3})

    # Run all dictionary mutation tests + standalone CLI/receipt/summary/radial-archive/malformed tests
    # --- Additional Entry 1350-1351 Final Audit Hardening Fixtures ---
    # 48i. True relative error on fr2_r2_I1_fm2 (target + 9e-7 => 1.229e-6 rel > 1e-6 -> P1!)
    def _m48i(d):
        p7_e = eval_radial_p283_profile(d["rows13_14"]["radial_rmax7"])
        d["rows13_14"]["external_field_variations"]["fr2_r2_I1_fm2"] = p7_e["probe_targets"]["fr2_r2_I1_fm2"] + 9.0e-7

    _add("48i_r13_14_fr2_true_rel_err_p1", _m48i, {"row1": 3, "rows13_14": 1, "row16": 3, "row17": 3})

    # 48j. Recorded field r_rms_E = null on R1_dyn_D4_A3 -> P1; on G6 D4_A3 -> P2; on R2_dyn_D2_C1 pre-contraction -> P1
    def _m48j(d):
        d["row17"]["dynamical"]["R1_dyn_D4_A3"]["series"][1]["r_rms_E"] = None

    _add("48j_d4_r1_r_rms_E_null_p1", _m48j, {"row1": 3, "rows13_14": 3, "row16": 3, "row17": 1})

    def _m48k(d):
        d["g6_audit"]["row17"]["D4_A3"]["series"][1]["r_rms_E"] = None

    _add("48k_d4_g6_r_rms_E_null_p2", _m48k, {"row1": 3, "rows13_14": 3, "row16": 3, "row17": 2})

    def _m48l(d):
        d["row16"]["dynamical"]["R2_dyn_D2_C1"]["series"][1]["r_rms_E"] = None

    _add("48l_d2_c1_pre_con_r_rms_E_null_p1", _m48l, {"row1": 3, "rows13_14": 3, "row16": 1, "row17": 3})

    # 48m. D2_A3_dt2: f_core = null at idx=2 -> P1; out-of-window deg=[0,0,0], t=9 hiding t=2 H=700 -> P1
    def _m48m(d):
        d["row16"]["dynamical"]["R2_dyn_D2_A3_dt2"]["series_dt"][2]["f_core"] = None

    _add("48m_dt2_f_core_null_p1", _m48m, {"row1": 3, "rows13_14": 3, "row16": 1, "row17": 3})

    def _m48n(d):
        d["row16"]["dynamical"]["R2_dyn_D2_A3_dt2"]["series_dt"][3]["deg"] = [0, 0, 0]
        d["row16"]["dynamical"]["R2_dyn_D2_A3_dt2"]["series_dt"][3]["t"] = 9.0
        d["row16"]["dynamical"]["R2_dyn_D2_A3_dt2"]["series_dt"][4]["H"] = 700.0

    _add("48n_dt2_out_of_window_event_rejected_p1", _m48n, {"row1": 3, "rows13_14": 3, "row16": 1, "row17": 3})

    passed = 0
    extra_tests = 8  # 00_nan, 49_receipt_binding, 50_receipt_missing_final_and_radial, 51_summary_phys_ok_and_framing, 52_malformed_json, 53_radial_probe_num_0, 54_radial_missing_from_receipt_cli, 55_framing_role_and_registered_mismatch
    total = len(tests) + extra_tests

    # 00. Strict RFC-8259 NaN rejection
    try:
        loads_strict_json('{"bad": NaN}')
        print("[FAIL] 00_rfc8259_nan_rejected: NaN was NOT rejected!")
    except ValueError:
        print("[PASS] 00_rfc8259_nan_rejected -> ValueError")
        passed += 1

    for name, mut_fn, exp in tests:
        d_copy = copy.deepcopy(base)
        mut_fn(d_copy)
        roundtripped = loads_strict_json(json.dumps(d_copy, allow_nan=False))
        res = evaluate_all(roundtripped)
        got = {k: res[k]["priority"] for k in ("row1", "rows13_14", "row16", "row17")}
        if got == exp:
            print(f"[PASS] {name} -> {got}")
            passed += 1
        else:
            print(f"[FAIL] {name}: expected {exp}, got {got}")
            for k in ("row1", "rows13_14", "row16", "row17"):
                if got[k] != exp[k]:
                    print(f"       {k}: {res[k]}")

    # 49-55: Receipt byte binding, 3rd radial archive verification, full summary & archive_framing binding, malformed JSON
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        p7_b = eval_radial_p283_profile(base["rows13_14"]["radial_rmax7"])
        ptgts = p7_b["probe_targets"]
        # Ensure base external_field_variations uses exact independent fr2 target
        base_rad_aligned = copy.deepcopy(base)
        base_rad_aligned["rows13_14"]["external_field_variations"]["f1_Q_I1"] = ptgts["f1_Q_I1"]
        base_rad_aligned["rows13_14"]["external_field_variations"]["fr2_r2_I1_fm2"] = ptgts["fr2_r2_I1_fm2"]
        rad_doc = {
            "radial_rmax7": copy.deepcopy(base_rad_aligned["rows13_14"]["radial_rmax7"]),
            "radial_rmax9": copy.deepcopy(base_rad_aligned["rows13_14"]["radial_rmax9"]),
            "mut_no_omega_profile": copy.deepcopy(base_rad_aligned["rows13_14"]["mut_no_omega_profile"]),
            "external_field_variations": copy.deepcopy(base_rad_aligned["rows13_14"]["external_field_variations"]),
            "diagnostics": {
                "external_field_variations_detail": {
                    "f1_Q_I1": ptgts["f1_Q_I1"],
                    "fr2_r2_I1_fm2": ptgts["fr2_r2_I1_fm2"],
                    "core_probe_num": ptgts["core_probe_num"],
                    "shell_probe_num": ptgts["shell_probe_num"],
                    "mag_A3_Lam_muV_num": ptgts["mag_A3_Lam_muV_num"],
                }
            },
        }
        b_p1 = json.dumps(base_rad_aligned, allow_nan=False).encode("utf-8")
        b_fn = json.dumps(base_rad_aligned, allow_nan=False).encode("utf-8")
        b_rad = json.dumps(rad_doc, allow_nan=False).encode("utf-8")
        (tdp / "m13_8_pass1_raw.json").write_bytes(b_p1)
        (tdp / "m13_8_final_raw.json").write_bytes(b_fn)
        (tdp / "m13_8_p283_radial.json").write_bytes(b_rad)

        def _make_rcpt(bp1: bytes, bfn: bytes, brad: bytes | None) -> dict[str, Any]:
            fm = {
                "m13_8_pass1_raw.json": {"sha256": hashlib.sha256(bp1).hexdigest(), "bytes": len(bp1)},
                "m13_8_final_raw.json": {"sha256": hashlib.sha256(bfn).hexdigest(), "bytes": len(bfn)},
            }
            if brad is not None:
                fm[RADIAL_ARCHIVE_NAME] = {"sha256": hashlib.sha256(brad).hexdigest(), "bytes": len(brad)}
            return {
                "task": "M13.8",
                "candidate_pin": EXPECTED_CANDIDATE_PIN,
                "solver_pins": dict(EXPECTED_SOLVER_PINS),
                "registered_verdict_framing": {
                    "authority": EXPECTED_FRAMING_AUTHORITY,
                    "registered_pass1_verdicts": dict(EXPECTED_RECEIPT_REGISTERED_VERDICTS),
                },
                "files": fm,
            }

        rcpt = _make_rcpt(b_p1, b_fn, b_rad)
        ok_good, e_good = verify_receipt(tdp, rcpt, input_bytes=b_fn, input_path=tdp / "m13_8_final_raw.json")
        ok_swap, e_swap = verify_receipt(tdp, rcpt, input_bytes=b'{"tampered": true}', input_path=tdp / "m13_8_final_raw.json")
        ok_rad_in, e_rad_in = verify_receipt(tdp, rcpt, input_bytes=b_rad, input_path=tdp / RADIAL_ARCHIVE_NAME)
        if ok_good and not ok_swap and any("receipt_input_bytes_mismatch" in x for x in e_swap) and not ok_rad_in:
            print("[PASS] 49_receipt_binds_actual_input_bytes -> mismatch & illegal radial --input rejected")
            passed += 1
        else:
            print(f"[FAIL] 49_receipt_binds_actual_input_bytes: good=({ok_good},{e_good}) swap=({ok_swap},{e_swap}) rad_in=({ok_rad_in},{e_rad_in})")

        rcpt_no_fn = copy.deepcopy(rcpt)
        del rcpt_no_fn["files"]["m13_8_final_raw.json"]
        ok_nf, e_nf = verify_receipt(tdp, rcpt_no_fn, input_bytes=b_p1, input_path=tdp / "m13_8_pass1_raw.json")
        if not ok_nf and any("receipt_missing_required_archive:m13_8_final_raw.json" in x for x in e_nf):
            print("[PASS] 50_receipt_requires_both_pass1_and_final -> missing final rejected")
            passed += 1
        else:
            print(f"[FAIL] 50_receipt_requires_both_pass1_and_final: ({ok_nf},{e_nf})")

        # 51: Tampered summary phys_ok and reasons rejected (with valid archive_framing)
        base_v = evaluate_all(base_rad_aligned)
        base_s = extract_headline_scalars(base_rad_aligned)
        exp_fr_fn = build_archive_framing(tdp / "m13_8_final_raw.json")
        good_sum = {"archive_framing": copy.deepcopy(exp_fr_fn), "verdicts": copy.deepcopy(base_v), "scalars": copy.deepcopy(base_s)}
        bad_sum = copy.deepcopy(good_sum)
        bad_sum["verdicts"]["row1"]["phys_ok"] = False
        bad_sum["verdicts"]["row1"]["num_reasons"] = ["injected_reason"]
        e_sg = verify_summary_payload(good_sum, base_v, base_s, expected_framing=exp_fr_fn)
        e_sb = verify_summary_payload(bad_sum, base_v, base_s, expected_framing=exp_fr_fn)
        if not e_sg and any("phys_ok" in x for x in e_sb) and any("num_reasons" in x for x in e_sb):
            print("[PASS] 51_summary_verifies_phys_ok_and_reasons -> tampered summary rejected")
            passed += 1
        else:
            print(f"[FAIL] 51_summary_verifies_phys_ok_and_reasons: good={e_sg} bad={e_sb}")

        # 52: Malformed raw JSON '{' handled cleanly without uncaught traceback
        bad_json = tdp / "broken.json"
        bad_json.write_text("{", encoding="utf-8")
        rc_bad, payload_bad = _run_cli_on_input(bad_json, receipt_json=None, data_dir=None, summary_json=None)
        if rc_bad == 1 and all(payload_bad["verdicts"][rg]["priority"] == 1 for rg in ("row1", "rows13_14", "row16", "row17")):
            print("[PASS] 52_malformed_json_clean_p1_no_traceback -> exit 1, all P1")
            passed += 1
        else:
            print(f"[FAIL] 52_malformed_json_clean_p1_no_traceback: rc={rc_bad}, payload={payload_bad}")

        # 53: Mutating diagnostics.external_field_variations_detail.core_probe_num = 0 WITH valid updated receipt digest -> Rows 13/14 P1!
        rad_bad = copy.deepcopy(rad_doc)
        rad_bad["diagnostics"]["external_field_variations_detail"]["core_probe_num"] = 0.0
        b_rad_bad = json.dumps(rad_bad, allow_nan=False).encode("utf-8")
        (tdp / RADIAL_ARCHIVE_NAME).write_bytes(b_rad_bad)
        rcpt_p_bad = tdp / "rcpt_probe_bad.json"
        rcpt_p_bad.write_text(json.dumps(_make_rcpt(b_p1, b_fn, b_rad_bad), allow_nan=False), encoding="utf-8")
        rc_53, pl_53 = _run_cli_on_input(tdp / "m13_8_final_raw.json", receipt_json=rcpt_p_bad, data_dir=tdp, summary_json=None)
        if rc_53 == 1 and pl_53["verdicts"]["rows13_14"]["priority"] == 1 and any("radial_probe_core_probe_num" in x for x in pl_53["verdicts"]["rows13_14"]["num_reasons"]):
            print("[PASS] 53_radial_archive_core_probe_zero_fails_r13_14 -> P1")
            passed += 1
        else:
            print(f"[FAIL] 53_radial_archive_core_probe_zero_fails_r13_14: rc={rc_53} r13_14={pl_53['verdicts']['rows13_14']}")

        # Restore valid radial file and test 54: dropping radial entry from receipt -> audit fail (P2)!
        (tdp / RADIAL_ARCHIVE_NAME).write_bytes(b_rad)
        rcpt_no_rad = tdp / "rcpt_no_rad.json"
        rcpt_no_rad.write_text(json.dumps(_make_rcpt(b_p1, b_fn, None), allow_nan=False), encoding="utf-8")
        rc_54, pl_54 = _run_cli_on_input(tdp / "m13_8_final_raw.json", receipt_json=rcpt_no_rad, data_dir=tdp, summary_json=None)
        if rc_54 == 1 and pl_54["verdicts"]["rows13_14"]["priority"] == 2 and any("receipt_missing_required_archive:m13_8_p283_radial.json" in x for x in pl_54["verdicts"]["rows13_14"]["audit_reasons"]):
            print("[PASS] 54_receipt_dropping_radial_archive_fails_audit -> P2")
            passed += 1
        else:
            print(f"[FAIL] 54_receipt_dropping_radial_archive_fails_audit: rc={rc_54} r13_14={pl_54['verdicts']['rows13_14']}")

        # 55: archive_framing role mismatch ('registered_pass1' on final) & wrong registered_pass1_verdicts.row16 = 3 rejected!
        bad_fr_role = copy.deepcopy(good_sum)
        bad_fr_role["archive_framing"]["archive_role"] = "registered_pass1"
        bad_fr_reg = copy.deepcopy(good_sum)
        bad_fr_reg["archive_framing"]["registered_pass1_verdicts"]["row16"] = 3
        e_role = verify_summary_payload(bad_fr_role, base_v, base_s, expected_framing=exp_fr_fn)
        e_reg = verify_summary_payload(bad_fr_reg, base_v, base_s, expected_framing=exp_fr_fn)
        if any("summary_framing_role_mismatch" in x for x in e_role) and any("summary_framing_registered_verdicts_mismatch" in x for x in e_reg):
            print("[PASS] 55_archive_framing_role_and_registered_verdicts_bound -> mismatches rejected")
            passed += 1
        else:
            print(f"[FAIL] 55_archive_framing_role_and_registered_verdicts_bound: role={e_role} reg={e_reg}")

    print(f"\nFixture summary: {passed}/{total} PASS")
    return 0 if passed == total else 1


def _run_cli_on_input(
    input_path: Path,
    receipt_json: Path | None,
    data_dir: Path | None,
    summary_json: Path | None,
) -> tuple[int, dict[str, Any]]:
    framing = build_archive_framing(input_path)
    try:
        data, raw_bytes = load_strict_json_with_bytes(input_path)
    except (OSError, EOFError, gzip.BadGzipFile, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        err_tag = f"input_load_error:{type(exc).__name__}"
        out = {
            rg: _route_verdict(False, False, False, [err_tag], [], [])
            for rg in ("row1", "rows13_14", "row16", "row17")
        }
        return 1, {"archive_framing": framing, "verdicts": out, "scalars": {}}

    out = evaluate_all(data)
    scalars = extract_headline_scalars(data) if isinstance(data, dict) else {}

    receipt_errs: list[str] = []
    if receipt_json is not None:
        ddir = data_dir if data_dir is not None else input_path.parent
        try:
            rcpt = load_strict_json(receipt_json)
            _, receipt_errs = verify_receipt(ddir, rcpt, input_bytes=raw_bytes, input_path=input_path)
        except (OSError, EOFError, gzip.BadGzipFile, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            receipt_errs.append(f"receipt_load_error:{type(exc).__name__}")
        if receipt_errs:
            for rg in ("row1", "rows13_14", "row16", "row17"):
                out[rg]["audit_ok"] = False
                out[rg]["audit_reasons"].extend(receipt_errs)
                if out[rg]["priority"] > 1:
                    out[rg]["priority"] = 2
                    out[rg]["verdict"] = P2_VERDICT
        else:
            # In receipt mode, also load the required 3rd radial archive & independently replay all 5 external-field probes!
            try:
                rad_obj = load_strict_json(ddir / RADIAL_ARCHIVE_NAME)
                rad_num_errs, rad_aud_errs = verify_radial_archive_probes(rad_obj, data)
            except (OSError, EOFError, gzip.BadGzipFile, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                rad_num_errs, rad_aud_errs = [f"radial_archive_load_error:{type(exc).__name__}"], []
            if rad_num_errs:
                out["rows13_14"]["num_ok"] = False
                out["rows13_14"]["num_reasons"].extend(rad_num_errs)
                out["rows13_14"]["priority"] = 1
                out["rows13_14"]["verdict"] = P1_VERDICT
            if rad_aud_errs:
                out["rows13_14"]["audit_ok"] = False
                out["rows13_14"]["audit_reasons"].extend(rad_aud_errs)
                if out["rows13_14"]["priority"] > 1:
                    out["rows13_14"]["priority"] = 2
                    out["rows13_14"]["verdict"] = P2_VERDICT

    sum_errs: list[str] = []
    if summary_json is not None:
        try:
            s_obj = load_strict_json(summary_json)
            sum_errs = verify_summary_payload(s_obj, out, scalars, expected_framing=framing)
        except (OSError, EOFError, gzip.BadGzipFile, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            sum_errs.append(f"summary_load_error:{type(exc).__name__}")
        if sum_errs:
            for rg in ("row1", "rows13_14", "row16", "row17"):
                out[rg]["audit_ok"] = False
                out[rg]["audit_reasons"].extend(sum_errs)
                if out[rg]["priority"] > 1:
                    out[rg]["priority"] = 2
                    out[rg]["verdict"] = P2_VERDICT

    payload = {"archive_framing": framing, "verdicts": out, "scalars": scalars}
    all_p3 = all(out[k]["priority"] == 3 for k in ("row1", "rows13_14", "row16", "row17"))
    rc = 0 if (all_p3 and not receipt_errs and not sum_errs) else 1
    return rc, payload


def main() -> int:
    ap = argparse.ArgumentParser(description="M13.8 raw-series hardened replay & mutation suite.")
    ap.add_argument("--input", type=Path, help="Path to strict RFC-8259 M13.8 raw JSON (or .json.gz) payload.")
    ap.add_argument("--receipt-json", type=Path, help="Optional SHA-256 + byte-length receipt JSON to verify.")
    ap.add_argument("--data-dir", type=Path, help="Archive directory for --receipt-json (defaults to --input parent).")
    ap.add_argument("--summary-json", type=Path, help="Optional summary JSON to cross-check against recomputed verdicts & scalars.")
    ap.add_argument("--write-summary", type=Path, help="Write recomputed verdicts & headline scalars to JSON.")
    ap.add_argument("--run-fixtures", action="store_true", help="Run all exposing mutation fixtures.")
    args = ap.parse_args()

    if args.run_fixtures:
        return run_fixtures()
    if not args.input:
        ap.error("Provide --input <json[.gz]> or --run-fixtures.")

    rc, payload = _run_cli_on_input(args.input, args.receipt_json, args.data_dir, args.summary_json)
    if args.write_summary is not None:
        args.write_summary.parent.mkdir(parents=True, exist_ok=True)
        args.write_summary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    print(json.dumps(payload, indent=2, allow_nan=False))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
