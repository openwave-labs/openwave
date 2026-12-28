#!/usr/bin/env python3
"""
M13.5 Standalone Raw-Series Hardened Replay Verifier & Targeted Mutation Suite
(Row 21: Held-Out v = 0.60 3D Boosted Lorentz Contraction on P282 + P273 5D N=1 BPS Wall UV Protection).

Standalone verifier (Python 3 stdlib + NumPy only; single-thread BLAS pinned;
zero repo-internal imports; strict RFC-8259 JSON parsing rejecting NaN/Infinity AND
duplicate object keys; transparent .json.gz support with single-read decompressed
byte binding to receipt SHA-256 & byte length).

Key properties (hardened through D17 pre-audit entry_1361-1366):
  - Exact 13-run held-out prospective v = 0.60 roster (9 primary + 4 G6):
      R1 (100^3, L=4.0, dt=0.008, CFL=0.20, T=8.0): R1_v00, R1_v60, R1_v60_mag_drop, R1_v60_mag_flip
      R2 (120^3, L=4.0, dt=1/150, CFL=0.20, T=8.0): R2_v00, R2_v60
      R3 (120^3, L=4.8, dt=0.008, CFL=0.20, T=8.0): R3_v00, R3_v60
      dt2 (120^3, L=4.0, dt=1/300, CFL=0.10, T=4.0): R2_v60_dt2
      G6 (100^3, L=4.0, 6th-order D6/Delta6 + Cholesky + Proca-2 + IIM dt=0.005, n_iter=4, T=8.0):
         G6_R1_v00, G6_R1_v60, G6_R1_v60_mag_drop, G6_R1_v60_mag_flip
    plus Sector B P273 Attempt 0002 (P282 d/w = 5.159686 & P272 d/w = 5.0209 + 3 UV mutations,
    including common non-BPS soft mass mutation non_bps_soft_mass_010L with m_soft = 0.10 * Lambda).
  - Single-read byte binding: selected primary & G6 files are read once as raw decompressed
    bytes and those exact parsed bytes are hashed against receipt slots (no substitution bypass).
  - Externally anchored solver pin: receipt separates archive_commit and solver_pin (40-hex);
    CLI requires --expected-pin <40-hex> anchored to annotated tag openwave-m13-5-pin-v3.
  - Scale-aware summary verification (1e-10 relative, <= 1e-30 at zero; zero 1e-15 floor)
    plus archive-hash & solver-pin binding between receipt and summary.
  - Safe superluminal |v_fit| >= 1 handling (JSON-safe null, never inf/nan; never credited as G4
    pass on controls; routes physical arms cleanly to Priority 4).
  - Bounded domain-checked periodic unwrap, matched [0, 4.0] dt2 ledger comparison with strict '<'
    above floors & dual Phi(t=4.0) SHA-256 cross-check, strict '<' G3 refinement, first-attempt
    chronological & aborted_attempts audit (requiring valid ISO-8601 UTC launch_utc & attempt_id),
    overflow-safe full P273 parameter/spectrum/per-level binding, direct unit_tests & G6 CUDA-checked
    numeric validation (rejecting null CUDA fallback), and 61 targeted single-fault mutation fixtures
    (--run-fixtures; targeted single-fault isolation, not claiming exhaustive branch coverage).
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
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
import math
import re
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Frozen M13.5 Held-Out v = 0.60 Specification Constants
# ---------------------------------------------------------------------------
SCHEMA_VERSION = "m13_5_v1"

M_PI_REF = 139.57 / 92.4
M_V_REF = 775.26 / 92.4
KAPPA4_REF = 0.0189270
G_OMEGA_REF = 8.68840
M0_REF = 14.559515179297085
R0_REF = 0.22790543003659547

P282_SLAB_D_OVER_W = 2.0 * 2.579842965214274  # 5.159685930428548
P272_SLAB_D_OVER_W = 5.0209
M_MESS_W_REF = 2.8
G0_YUKAWA_REF = 0.01
W_LAMBDA_REF = 10.0
ZERO_MODE_FLOOR_REF = 1e-4
ANALYTIC_HM_REF = (0.0, 6.0, 10.0, 12.0)

# Exact 3-4-5 Pythagorean rational Lorentz boost targets at held-out v = 0.60 = 3/5
V_HELDOUT = 0.60
GAMMA_HELDOUT = 1.25       # 5/4
INV_GAMMA_HELDOUT = 0.80   # 4/5
GAMMA_V_HELDOUT = 0.75     # 3/4
DT_REC = 0.20
DT_G6_REF = 0.005
G6_N_ITER_REF = 4

VERDICT_P1 = "INCONCLUSIVE — NUMERICS"
VERDICT_P2 = "AUDIT CONFLICT — UNRESOLVED"
VERDICT_P3 = "COVARIANT BOOST & WALL UV PROTECTION ON P282"
VERDICT_P4 = "HONEST NEGATIVE / ALTERNATIVE"

REQUIRED_ARCHIVE_FILES = ("m13_5_primary.json", "m13_5_g6.json")
REQUIRED_UV_MUTATIONS = (
    "opposite_chirality_5_8_vs_5_6",
    "thin_slab_Md1",
    "non_bps_soft_mass_010L",
)
HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

# Exact 9-run primary held-out v = 0.60 roster:
# label -> (N, L, T, dt, cfl, v_init, mag_sign, rung)
EXPECTED_PRIMARY_ARMS: dict[str, tuple[int, float, float, float, float, float, float, str]] = {
    "R1_v00": (100, 4.0, 8.0, 0.008, 0.20, 0.00, 1.0, "R1"),
    "R1_v60": (100, 4.0, 8.0, 0.008, 0.20, 0.60, 1.0, "R1"),
    "R1_v60_mag_drop": (100, 4.0, 8.0, 0.008, 0.20, 0.60, 0.0, "R1"),
    "R1_v60_mag_flip": (100, 4.0, 8.0, 0.008, 0.20, 0.60, -1.0, "R1"),
    "R2_v00": (120, 4.0, 8.0, 0.20 / 30.0, 0.20, 0.00, 1.0, "R2"),
    "R2_v60": (120, 4.0, 8.0, 0.20 / 30.0, 0.20, 0.60, 1.0, "R2"),
    "R3_v00": (120, 4.8, 8.0, 0.008, 0.20, 0.00, 1.0, "R3"),
    "R3_v60": (120, 4.8, 8.0, 0.008, 0.20, 0.60, 1.0, "R3"),
    "R2_v60_dt2": (120, 4.0, 4.0, 0.20 / 60.0, 0.10, 0.60, 1.0, "dt2"),
}

# Exact 4-run independent G6 held-out v = 0.60 roster:
# label -> (N, L, T, dt, n_iter, v_init, mag_sign, rung)
EXPECTED_G6_ARMS: dict[str, tuple[int, float, float, float, int, float, float, str]] = {
    "G6_R1_v00": (100, 4.0, 8.0, DT_G6_REF, G6_N_ITER_REF, 0.00, 1.0, "G6"),
    "G6_R1_v60": (100, 4.0, 8.0, DT_G6_REF, G6_N_ITER_REF, 0.60, 1.0, "G6"),
    "G6_R1_v60_mag_drop": (100, 4.0, 8.0, DT_G6_REF, G6_N_ITER_REF, 0.60, 0.0, "G6"),
    "G6_R1_v60_mag_flip": (100, 4.0, 8.0, DT_G6_REF, G6_N_ITER_REF, 0.60, -1.0, "G6"),
}


# ---------------------------------------------------------------------------
# Strict RFC-8259 JSON (No NaN/Inf, No Duplicate Keys) + Single-Read .json.gz
# ---------------------------------------------------------------------------
def _reject_const(val: str) -> Any:
    raise ValueError(f"Non-RFC-8259 constant rejected: {val}")


def _no_dup_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate_json_key:{k}")
        out[k] = v
    return out


def strict_json_loads(raw_text: str) -> Any:
    return json.loads(raw_text, parse_constant=_reject_const, object_pairs_hook=_no_dup_pairs)


def strict_json_dumps(obj: Any) -> str:
    return json.dumps(obj, indent=2, allow_nan=False)


def _read_raw_or_gz_bytes(path: Path) -> bytes | None:
    if path.is_file():
        if path.suffix == ".gz":
            with gzip.open(path, "rb") as fh:
                return fh.read()
        return path.read_bytes()
    gz = Path(str(path) + ".gz")
    if gz.is_file():
        with gzip.open(gz, "rb") as fh:
            return fh.read()
    return None


def safe_load_json_with_bytes(path: Path) -> tuple[Any, bytes | None, str | None]:
    """Read once as raw decompressed bytes and parse strictly (no NaN/Inf, no duplicate keys)."""
    try:
        raw = _read_raw_or_gz_bytes(path)
        if raw is None:
            return None, None, f"file_not_found:{path.name}"
        obj = strict_json_loads(raw.decode("utf-8"))
        return obj, raw, None
    except (OSError, ValueError, EOFError, UnicodeDecodeError, gzip.BadGzipFile) as exc:
        return None, None, f"json_load_error:{path.name}:{type(exc).__name__}"


def is_finite_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def is_exact_int(x: Any) -> bool:
    if isinstance(x, bool):
        return False
    if isinstance(x, int):
        return True
    if is_finite_num(x):
        return abs(float(x) - round(float(x))) <= 1e-12
    return False


def _parse_iso_utc(val: Any) -> float | None:
    """Strictly parse ISO-8601 UTC timestamp ('...Z' or explicit '+00:00') to POSIX seconds."""
    if not isinstance(val, str):
        return None
    s = val.strip()
    if not s or not (s.endswith("Z") or s.endswith("+00:00") or s.endswith("-00:00")):
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt_obj = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt_obj.tzinfo is None or dt_obj.utcoffset() != timezone.utc.utcoffset(dt_obj):
        return None
    return float(dt_obj.timestamp())


def _audit_first_attempt_logs(
    payload: Any,
    scored_res: dict[str, dict[str, Any]],
    expected_arms: set[str],
    prefix: str,
) -> list[str]:
    """
    Enforce § 2 first-attempt & chronological rules on aborted_attempts and supplemental_repeats:
      - Any aborted_attempts entry for a scored arm that is a numerical failure or lacks
        explicit hardware_interruption_recovery == True (or contains nonfinite_at / numerical
        snapshots / numerical error) fails (P1 on primary, P2 on G6).
      - Any supplemental_repeats entry with missing/invalid launch_utc or with launch_utc <=
        the scored first-attempt launch_utc fails (P1 on primary, P2 on G6).
    """
    fails: list[str] = []
    if not isinstance(payload, dict):
        return fails

    aborted = payload.get("aborted_attempts")
    if aborted is not None:
        if not isinstance(aborted, dict):
            fails.append(f"{prefix}:aborted_attempts_not_dict")
        else:
            for lbl, entries in aborted.items():
                if not isinstance(entries, list):
                    fails.append(f"{prefix}:aborted_attempts_entries_not_list:{lbl}")
                    continue
                for idx, ent in enumerate(entries):
                    if not isinstance(ent, dict):
                        fails.append(f"{prefix}:aborted_attempts_entry_not_dict:{lbl}[{idx}]")
                        continue
                    ent_sum = ent.get("summary") if isinstance(ent.get("summary"), dict) else ent
                    is_hw = ent_sum.get("hardware_interruption_recovery") is True
                    has_nonfinite = ent_sum.get("nonfinite_at") is not None
                    has_num_series = isinstance(ent.get("series"), list) and len(ent["series"]) > 0
                    has_step_ext = isinstance(ent.get("step_extrema"), dict) and len(ent["step_extrema"]) > 0
                    has_num_err = bool(ent_sum.get("numerical_error") or ent.get("numerical_error"))
                    if (not is_hw) or has_nonfinite or has_num_series or has_step_ext or has_num_err:
                        fails.append(f"{prefix}:aborted_attempts_numerical_or_unverified:{lbl}[{idx}]")

    sup = payload.get("supplemental_repeats")
    if sup is not None:
        if not isinstance(sup, dict):
            fails.append(f"{prefix}:supplemental_repeats_not_dict")
        else:
            for lbl, entries in sup.items():
                if not isinstance(entries, list):
                    fails.append(f"{prefix}:supplemental_repeats_entries_not_list:{lbl}")
                    continue
                for idx, ent in enumerate(entries):
                    if not isinstance(ent, dict):
                        fails.append(f"{prefix}:supplemental_repeat_entry_not_dict:{lbl}[{idx}]")
                        continue
                    ent_sum = ent.get("summary") if isinstance(ent.get("summary"), dict) else ent
                    rep_ts = _parse_iso_utc(ent_sum.get("launch_utc"))
                    if rep_ts is None:
                        fails.append(f"{prefix}:supplemental_repeat_invalid_launch_utc:{lbl}[{idx}]")
                        continue
                    if lbl in scored_res and scored_res[lbl].get("launch_ts") is not None:
                        if rep_ts <= float(scored_res[lbl]["launch_ts"]):
                            fails.append(f"{prefix}:supplemental_repeat_not_after_scored:{lbl}[{idx}]")
                    elif lbl in expected_arms:
                        fails.append(f"{prefix}:supplemental_repeat_without_scored_first_attempt:{lbl}[{idx}]")

    return fails


def check_uniform_timestamps(series: Any, T_exp: float, dt_rec: float = DT_REC) -> tuple[bool, str]:
    n_exp = int(round(T_exp / dt_rec)) + 1
    if not isinstance(series, list) or len(series) != n_exp:
        return False, f"len_mismatch({len(series) if isinstance(series, list) else 'bad'} vs {n_exp})"
    for idx, s in enumerate(series):
        if not isinstance(s, dict):
            return False, f"non_dict_sample_{idx}"
        t = s.get("t")
        if not is_finite_num(t):
            return False, f"nonfinite_t_at_{idx}"
        t_exp = idx * dt_rec
        if abs(float(t) - t_exp) > 1e-6:
            return False, f"timestamp_mismatch_at_{idx}({t} vs {t_exp})"
    return True, "ok"


# ---------------------------------------------------------------------------
# Single-Read Receipt & Scale-Aware Summary Verification (Priority 2 on Fail)
# ---------------------------------------------------------------------------
def verify_receipt(
    data_dir: Path,
    receipt: Any,
    *,
    loaded_bytes: dict[str, bytes | None],
    expected_pin: str | None,
) -> tuple[bool, list[str]]:
    """
    Verify receipt against the EXACT already-parsed decompressed bytes for required slots
    (preventing --primary-json/--g6-json substitution bypass) and externally anchored solver_pin.
    """
    errs: list[str] = []
    if not isinstance(receipt, dict):
        return False, ["receipt_not_dict"]

    # Externally anchored solver_pin (REQUIRED) vs archive_commit (REQUIRED)
    if not isinstance(expected_pin, str) or not HEX40_RE.match(expected_pin):
        errs.append("expected_pin_not_provided_or_invalid")

    archive_commit = receipt.get("archive_commit")
    if not isinstance(archive_commit, str) or not HEX40_RE.match(archive_commit):
        errs.append("receipt_invalid_40hex_archive_commit")

    solver_pin = receipt.get("solver_pin")
    if not isinstance(solver_pin, str) or not HEX40_RE.match(solver_pin):
        errs.append("receipt_invalid_40hex_solver_pin")
    elif isinstance(expected_pin, str) and HEX40_RE.match(expected_pin) and solver_pin != expected_pin:
        errs.append(f"receipt_solver_pin_mismatch({solver_pin} vs {expected_pin})")

    fmap = receipt.get("files")
    if not isinstance(fmap, dict):
        errs.append("receipt_missing_files_map")
        return False, errs

    for req in REQUIRED_ARCHIVE_FILES:
        if req not in fmap:
            errs.append(f"receipt_missing_entry:{req}")

    for rel, meta in fmap.items():
        if not isinstance(rel, str) or not rel:
            errs.append("receipt_invalid_file_key")
            continue
        if not isinstance(meta, dict):
            errs.append(f"receipt_meta_not_dict:{rel}")
            continue
        if rel in loaded_bytes:
            raw = loaded_bytes[rel]
            if raw is None:
                errs.append(f"receipt_selected_input_unreadable:{rel}")
                continue
        else:
            try:
                raw = _read_raw_or_gz_bytes(data_dir / rel)
            except (OSError, EOFError, gzip.BadGzipFile) as exc:
                errs.append(f"receipt_read_error:{rel}:{type(exc).__name__}")
                continue
            if raw is None:
                errs.append(f"receipt_file_not_found:{rel}")
                continue
        sha_exp = meta.get("sha256")
        if not isinstance(sha_exp, str) or not HEX64_RE.match(sha_exp) or sha_exp != hashlib.sha256(raw).hexdigest():
            errs.append(f"receipt_sha256_mismatch:{rel}")
        b_exp = meta.get("bytes")
        if not is_exact_int(b_exp) or int(round(float(b_exp))) != len(raw):
            errs.append(f"receipt_bytes_mismatch:{rel}")

    return len(errs) == 0, errs


def _compare_scalar_tree(path: str, got: Any, exp: Any, errs: list[str]) -> None:
    """Scale-aware scalar tree comparison (1e-10 relative; <= 1e-30 at zero; NO 1e-15 floor!)."""
    if isinstance(exp, dict):
        if not isinstance(got, dict):
            errs.append(f"summary_scalar_type:{path}")
            return
        exp_keys = set(exp.keys())
        got_keys = set(got.keys())
        if got_keys != exp_keys:
            missing = sorted(exp_keys - got_keys)
            extra = sorted(got_keys - exp_keys)
            errs.append(f"summary_scalar_keys:{path}(missing={missing},extra={extra})")
            return
        for k in sorted(exp_keys):
            _compare_scalar_tree(f"{path}.{k}" if path else k, got[k], exp[k], errs)
    elif isinstance(exp, bool):
        if not isinstance(got, bool) or got != exp:
            errs.append(f"summary_scalar_bool:{path}")
    elif is_finite_num(exp):
        if not is_finite_num(got):
            errs.append(f"summary_scalar_nonfinite:{path}")
            return
        a, b = float(got), float(exp)
        if b == 0.0:
            if abs(a) > 1e-30:
                errs.append(f"summary_scalar_value:{path}({a} vs 0.0)")
        else:
            if abs(a - b) > 1e-10 * abs(b):
                errs.append(f"summary_scalar_value:{path}({a} vs {b})")
    elif exp is None:
        if got is not None:
            errs.append(f"summary_scalar_null:{path}")
    else:
        if got != exp:
            errs.append(f"summary_scalar_eq:{path}")


def verify_summary_payload(summary: Any, base_res: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    if not isinstance(summary, dict):
        return ["summary_not_dict"]
    if summary.get("schema_version") != SCHEMA_VERSION:
        errs.append(f"summary_schema_version_mismatch({summary.get('schema_version')})")
    if summary.get("verdict") != base_res["verdict"]:
        errs.append(f"summary_verdict_mismatch({summary.get('verdict')} vs {base_res['verdict']})")
    pr = summary.get("priority")
    if isinstance(pr, bool) or not is_exact_int(pr) or int(round(float(pr))) != base_res["priority"]:
        errs.append(f"summary_priority_mismatch({pr} vs {base_res['priority']})")
    if summary.get("gates") != base_res["gates"]:
        errs.append("summary_gates_mismatch")
    if summary.get("reasons") != base_res["reasons"]:
        errs.append("summary_reasons_mismatch")
    if "archive_binding" in base_res:
        if summary.get("archive_binding") != base_res["archive_binding"]:
            errs.append("summary_archive_binding_mismatch")
    _compare_scalar_tree("scalars", summary.get("scalars"), base_res["scalars"], errs)
    return errs


# ---------------------------------------------------------------------------
# Per-Run Raw-Series & Step-Extrema Analysis
# ---------------------------------------------------------------------------
def analyze_single_boost_run(
    label: str,
    rec: Any,
    spec: tuple[Any, ...],
    *,
    is_g6: bool = False,
) -> dict[str, Any]:
    """Recompute all observables strictly from raw series + step extrema; flag integrity & replay mismatches."""
    if is_g6:
        exp_N, exp_L, exp_T, exp_dt, exp_niter, exp_v, exp_ms, rung = spec
        exp_cfl = None
    else:
        exp_N, exp_L, exp_T, exp_dt, exp_cfl, exp_v, exp_ms, rung = spec
        exp_niter = None

    integ_fails: list[str] = []
    replay_mismatches: list[str] = []

    if not isinstance(rec, dict):
        return {"integ_ok": False, "integ_fails": [f"{label}:not_dict"], "replay_mismatches": []}

    s_emb = rec.get("summary")
    ser = rec.get("series")
    ext = rec.get("step_extrema")

    if not isinstance(s_emb, dict) or not isinstance(ext, dict):
        return {"integ_ok": False, "integ_fails": [f"{label}:missing_summary_or_extrema"], "replay_mismatches": []}

    if s_emb.get("complete") is not True or s_emb.get("nonfinite_at") is not None:
        integ_fails.append(f"{label}:incomplete_or_nonfinite_flag")

    # Require valid ISO-8601 UTC launch_utc and non-empty attempt_id on EVERY scored run (§ 2)
    launch_ts = _parse_iso_utc(s_emb.get("launch_utc"))
    if launch_ts is None:
        integ_fails.append(f"{label}:invalid_or_missing_launch_utc")
    attempt_id = s_emb.get("attempt_id")
    if not isinstance(attempt_id, str) or len(attempt_id.strip()) == 0:
        integ_fails.append(f"{label}:invalid_or_missing_attempt_id")

    # Strict parameter match (N, L, T, dt, cfl/n_iter, v_init, mag_sign)
    if not is_exact_int(s_emb.get("N")) or int(round(float(s_emb["N"]))) != exp_N:
        integ_fails.append(f"{label}:N_mismatch")
    if not is_finite_num(s_emb.get("L")) or abs(float(s_emb["L"]) - exp_L) > 1e-12:
        integ_fails.append(f"{label}:L_mismatch")
    if not is_finite_num(s_emb.get("T")) or abs(float(s_emb["T"]) - exp_T) > 1e-12:
        integ_fails.append(f"{label}:T_mismatch")
    if not is_finite_num(s_emb.get("dt")) or abs(float(s_emb["dt"]) - exp_dt) > 1e-9:
        integ_fails.append(f"{label}:dt_mismatch")
    if exp_cfl is not None:
        if not is_finite_num(s_emb.get("cfl")) or abs(float(s_emb["cfl"]) - exp_cfl) > 1e-9:
            integ_fails.append(f"{label}:cfl_mismatch")
    if exp_niter is not None:
        if not is_exact_int(s_emb.get("n_iter")) or int(round(float(s_emb["n_iter"]))) != exp_niter:
            integ_fails.append(f"{label}:n_iter_mismatch")
    if not is_finite_num(s_emb.get("v_init")) or abs(float(s_emb["v_init"]) - exp_v) > 1e-12:
        integ_fails.append(f"{label}:v_init_mismatch")
    if not is_finite_num(s_emb.get("mag_sign")) or abs(float(s_emb["mag_sign"]) - exp_ms) > 1e-12:
        integ_fails.append(f"{label}:mag_sign_mismatch")

    ts_ok, ts_msg = check_uniform_timestamps(ser, exp_T)
    if not ts_ok:
        integ_fails.append(f"{label}:timestamps:{ts_msg}")

    req_sample_keys = (
        "t", "H_tot", "Pz", "B_tot", "B_plus", "B_minus", "deg_ambiguous_count",
        "z_cm_per", "rx", "ry", "rz", "rz_over_rperp", "f_core_com",
        "gauss_rel_global", "eta_max", "pre_norm_max", "pre_tang_max",
    )
    req_ext_keys = [
        "max_eta_step", "max_pre_norm_step", "max_pre_tang_step",
        "max_ledger_rel_step", "max_Pz_rel_step", "max_gauss_rel_step",
    ]
    if label == "R2_v60":
        req_ext_keys.append("max_ledger_rel_step_t4")

    for k in req_ext_keys:
        val = ext.get(k)
        if not is_finite_num(val):
            integ_fails.append(f"{label}:missing_or_nonfinite_ext:{k}")
        elif float(val) < 0.0:
            integ_fails.append(f"{label}:negative_ext:{k}({float(val):.2e})")

    if isinstance(ser, list):
        for idx, s in enumerate(ser):
            if not isinstance(s, dict):
                integ_fails.append(f"{label}:bad_sample_{idx}")
                continue
            for k in req_sample_keys:
                if not is_finite_num(s.get(k)):
                    integ_fails.append(f"{label}:missing_or_nonfinite_sample:{k}@{idx}")
            amb = s.get("deg_ambiguous_count")
            if not is_exact_int(amb) or int(round(float(amb))) < 0:
                integ_fails.append(f"{label}:malformed_amb@{idx}")
            deg = s.get("deg")
            if not isinstance(deg, list) or len(deg) != 3 or not all(isinstance(d, int) and not isinstance(d, bool) for d in deg):
                integ_fails.append(f"{label}:malformed_deg@{idx}")

    if integ_fails:
        return {"integ_ok": False, "integ_fails": integ_fails, "replay_mismatches": replay_mismatches}

    # Recompute strictly from raw series
    H0 = float(ser[0]["H_tot"])
    Pz0 = float(ser[0]["Pz"])
    B0 = float(ser[0]["B_tot"])
    if H0 <= 0.0 or B0 <= 0.0:
        integ_fails.append(f"{label}:nonpositive_H0_or_B0")
        return {"integ_ok": False, "integ_fails": integ_fails, "replay_mismatches": replay_mismatches}

    gam_init = 1.0 / math.sqrt(1.0 - exp_v * exp_v)
    inv_gam_init = 1.0 / gam_init

    ratios_all: list[float] = []
    ratios_late: list[float] = []
    rperp_late: list[float] = []
    rz_late: list[float] = []
    ts: list[float] = []
    Hs: list[float] = []
    Pzs: list[float] = []
    minvs: list[float] = []

    max_amb = 0
    deg_ok = True
    max_b_rel = 0.0
    max_bminus_frac = 0.0
    min_f_core = 1e9
    max_ledg_samp = 0.0
    max_ledg_samp_t4 = 0.0
    max_pz_samp = 0.0
    max_gg_samp = 0.0
    max_eta_samp = 0.0
    max_pn_samp = 0.0
    max_pt_samp = 0.0

    for s in ser:
        t = float(s["t"])
        H = float(s["H_tot"])
        Pz = float(s["Pz"])
        B = float(s["B_tot"])
        Bp = float(s["B_plus"])
        Bm = float(s["B_minus"])
        zc = float(s["z_cm_per"])
        rx, ry, rz = float(s["rx"]), float(s["ry"]), float(s["rz"])
        f_core = float(s["f_core_com"])
        gg = float(s["gauss_rel_global"])
        eta_s = float(s["eta_max"])
        pn_s = float(s["pre_norm_max"])
        pt_s = float(s["pre_tang_max"])

        # Domain-check periodic coordinate z_cm_per in [-L/2, L/2]
        if abs(zc) > 0.5 * exp_L + 1e-6:
            integ_fails.append(f"{label}:z_cm_per_out_of_domain({zc:.4f})@{t:.2f}")
            return {"integ_ok": False, "integ_fails": integ_fails, "replay_mismatches": replay_mismatches}
        if rx <= 0.0 or ry <= 0.0 or rz <= 0.0 or Bp <= 0.0:
            integ_fails.append(f"{label}:nonpositive_width_or_Bp")
            return {"integ_ok": False, "integ_fails": integ_fails, "replay_mismatches": replay_mismatches}
        if gg < 0.0 or eta_s < 0.0 or pn_s < 0.0 or pt_s < 0.0 or f_core < 0.0 or f_core > 1.0 + 1e-9:
            integ_fails.append(f"{label}:out_of_domain_sample_diag@{t:.2f}")
            return {"integ_ok": False, "integ_fails": integ_fails, "replay_mismatches": replay_mismatches}

        rp = 0.5 * (rx + ry)
        ratio = (2.0 * rz) / (rx + ry)
        if abs(ratio - float(s["rz_over_rperp"])) > 1e-10:
            replay_mismatches.append(f"{label}:rz_over_rperp_tamper@{t:.2f}")

        if s["deg"] != [1, 1, 1]:
            deg_ok = False
        max_amb = max(max_amb, int(round(float(s["deg_ambiguous_count"]))))
        max_b_rel = max(max_b_rel, abs(B - B0) / B0)
        max_bminus_frac = max(max_bminus_frac, abs(Bm) / Bp)
        min_f_core = min(min_f_core, f_core)
        ledg_cur = abs(H - H0) / H0
        max_ledg_samp = max(max_ledg_samp, ledg_cur)
        if t <= 4.0 + 1e-9:
            max_ledg_samp_t4 = max(max_ledg_samp_t4, ledg_cur)
        max_pz_samp = max(max_pz_samp, abs(Pz - Pz0) / H0)
        max_gg_samp = max(max_gg_samp, gg)
        max_eta_samp = max(max_eta_samp, eta_s)
        max_pn_samp = max(max_pn_samp, pn_s)
        max_pt_samp = max(max_pt_samp, pt_s)

        if H * H <= Pz * Pz:
            integ_fails.append(f"{label}:spacelike_EPz@{t:.2f}")
            return {"integ_ok": False, "integ_fails": integ_fails, "replay_mismatches": replay_mismatches}

        ts.append(t)
        Hs.append(H)
        Pzs.append(Pz)
        minvs.append(math.sqrt(H * H - Pz * Pz))
        ratios_all.append(ratio)
        if t >= 0.5 * exp_T - 1e-9:
            ratios_late.append(ratio)
            rperp_late.append(rp)
            rz_late.append(rz)

    # Bounded direct minimal-wrap unwrap (dz in (-L/2, L/2], zero while-loop!)
    z_unw = [float(ser[0]["z_cm_per"])]
    for idx in range(1, len(ser)):
        raw_dz = float(ser[idx]["z_cm_per"]) - float(ser[idx - 1]["z_cm_per"])
        dz = ((raw_dz + 0.5 * exp_L) % exp_L) - 0.5 * exp_L
        if dz <= -0.5 * exp_L:
            dz += exp_L
        z_unw.append(z_unw[-1] + dz)

    v_fit = float(np.polyfit(np.array(ts, dtype=np.float64), np.array(z_unw, dtype=np.float64), 1)[0])
    # Safe superluminal handling: JSON-safe None (NEVER inf or nan!)
    if abs(v_fit) < 1.0:
        inv_gam_fit: float | None = math.sqrt(1.0 - v_fit * v_fit)
    else:
        inv_gam_fit = None

    late_aspect = float(np.mean(ratios_late))
    late_rperp = float(np.mean(rperp_late))
    late_rz = float(np.mean(rz_late))
    mean_H = float(np.mean(Hs))
    mean_Pz = float(np.mean(Pzs))
    mean_Minv = float(np.mean(minvs))

    late_err_vinit = abs(late_aspect - inv_gam_init) / inv_gam_init
    late_err_vfit: float | None = (
        abs(late_aspect - inv_gam_fit) / inv_gam_fit if inv_gam_fit is not None else None
    )
    max_pt_err_vinit = max(abs(r - inv_gam_init) / inv_gam_init for r in ratios_all)

    # Verify per-step extrema bound EVERY snapshot extremum
    max_eta_step = float(ext["max_eta_step"])
    max_pn_step = float(ext["max_pre_norm_step"])
    max_pt_step = float(ext["max_pre_tang_step"])
    max_ledg_step = float(ext["max_ledger_rel_step"])
    max_pz_step = float(ext["max_Pz_rel_step"])
    max_gg_step = float(ext["max_gauss_rel_step"])
    max_ledg_step_t4 = float(ext["max_ledger_rel_step_t4"]) if is_finite_num(ext.get("max_ledger_rel_step_t4")) else None

    if (
        max_eta_step + 1e-12 < max_eta_samp
        or max_pn_step + 1e-12 < max_pn_samp
        or max_pt_step + 1e-12 < max_pt_samp
        or max_ledg_step + 1e-12 < max_ledg_samp
        or max_pz_step + 1e-12 < max_pz_samp
        or max_gg_step + 1e-12 < max_gg_samp
    ):
        replay_mismatches.append(f"{label}:step_extrema_below_snapshot")

    if label == "R2_v60" and max_ledg_step_t4 is not None:
        if max_ledg_step_t4 + 1e-12 < max_ledg_samp_t4 or max_ledg_step_t4 > max_ledg_step + 1e-12:
            replay_mismatches.append(f"{label}:step_extrema_t4_inconsistent")

    # Embedded per-run summary anti-tamper checks
    summary_checks = [
        ("H0", H0, 1e-10),
        ("B0", B0, 1e-10),
        ("v_fit", v_fit, 1e-8),
        ("late_aspect", late_aspect, 1e-8),
        ("mean_H", mean_H, 1e-8),
        ("mean_Pz", mean_Pz, 1e-8),
        ("max_ledger_rel_step", max_ledg_step, 1e-10),
    ]
    for key, val, tol in summary_checks:
        if key in s_emb:
            if not is_finite_num(s_emb[key]) or abs(float(s_emb[key]) - val) > tol:
                replay_mismatches.append(f"{label}:summary_tamper:{key}")

    # Native single-run integrity bounds (G1 for primary, G6 native for G6)
    if not deg_ok:
        integ_fails.append(f"{label}:deg_not_111")
    if max_amb > 0:
        integ_fails.append(f"{label}:deg_ambiguous({max_amb})")
    if max_eta_step > 0.999:
        integ_fails.append(f"{label}:eta_exceeds_0.999({max_eta_step:.6f})")
    if max_pn_step >= 1e-4 or max_pt_step >= 1e-4:
        integ_fails.append(f"{label}:pre_proj_defect(pn={max_pn_step:.2e},pt={max_pt_step:.2e})")
    ledg_lim = 1e-4 if rung in ("R2", "dt2") else 1e-3
    gg_lim = 0.02 if rung in ("R2", "dt2") else 0.05
    pz_lim = 1e-3 if rung in ("R2", "dt2") else 5e-3
    if max_ledg_step >= ledg_lim:
        integ_fails.append(f"{label}:ledger({max_ledg_step:.2e}>={ledg_lim:.2e})")
    if exp_ms == 1.0 and max_pz_step >= pz_lim:
        integ_fails.append(f"{label}:Pz_drift({max_pz_step:.2e}>={pz_lim:.2e})")
    if max_gg_step >= gg_lim:
        integ_fails.append(f"{label}:gauss({max_gg_step:.2e}>={gg_lim:.2e})")
    if exp_ms == 1.0:
        if max_b_rel >= 0.01:
            integ_fails.append(f"{label}:B_drift({max_b_rel:.4f})")
        if max_bminus_frac >= 0.02:
            integ_fails.append(f"{label}:B_minus_frac({max_bminus_frac:.4f})")
        if min_f_core < 0.85:
            integ_fails.append(f"{label}:f_core_com({min_f_core:.4f}<0.85)")

    return {
        "integ_ok": len(integ_fails) == 0,
        "integ_fails": integ_fails,
        "replay_mismatches": replay_mismatches,
        "H0": H0,
        "Pz0": Pz0,
        "B0": B0,
        "aspect0": ratios_all[0],
        "v_init": exp_v,
        "v_fit": v_fit,
        "gam_init": gam_init,
        "inv_gam_init": inv_gam_init,
        "inv_gam_fit": inv_gam_fit,
        "late_aspect": late_aspect,
        "late_rperp": late_rperp,
        "late_rz": late_rz,
        "late_err_vinit": late_err_vinit,
        "late_err_vfit": late_err_vfit,
        "max_pt_err_vinit": max_pt_err_vinit,
        "mean_H": mean_H,
        "mean_Pz": mean_Pz,
        "mean_Minv": mean_Minv,
        "minvs": minvs,
        "ratios_all": ratios_all,
        "z_unw": z_unw,
        "max_eta_step": max_eta_step,
        "max_ledger_rel_step": max_ledg_step,
        "max_ledger_rel_step_t4": max_ledg_step_t4,
        "max_Pz_rel_step": max_pz_step,
        "max_gauss_rel_step": max_gg_step,
        "max_b_rel": max_b_rel,
        "min_f_core": min_f_core,
        "phi_t4_sha256": s_emb.get("phi_t4_sha256"),
        "launch_ts": launch_ts,
    }


# ---------------------------------------------------------------------------
# Shared Physical Predicate Evaluators (Used Identically by R1, R2, and G6)
# ---------------------------------------------------------------------------
def _eval_g2_rung(
    prefix: str,
    r_v00: dict[str, Any],
    r_v60: dict[str, Any],
    *,
    peer_v00_label: str | None = None,
    peer_v00_fit: float | None = None,
) -> tuple[dict[str, bool], list[str], dict[str, Any]]:
    """Evaluate every physical G2 predicate on a (v=0.00, v=0.60) pair (JSON-safe on superluminal v_fit)."""
    E0 = r_v00["mean_H"]
    e_err = abs(r_v60["mean_H"] - r_v60["gam_init"] * E0) / (r_v60["gam_init"] * E0)
    p_err = abs(r_v60["mean_Pz"] - r_v60["gam_init"] * r_v60["v_init"] * E0) / (r_v60["gam_init"] * E0)
    m_mean_err = abs(r_v60["mean_Minv"] - E0) / E0
    m_pt_err = max(abs(m - E0) / E0 for m in r_v60["minvs"])

    sublum = 0.0 <= r_v60["v_fit"] < 1.0
    evf = r_v60["late_err_vfit"]
    evf_ok = (evf is not None) and (evf < 0.005)

    flags = {
        "v00_drift": abs(r_v00["v_fit"]) <= 1e-5,
        "late_err_vinit": r_v60["late_err_vinit"] < 0.01,
        "late_err_vfit": evf_ok,
        "max_pt_err_vinit": r_v60["max_pt_err_vinit"] < 0.015,
        "v_fit_acc": abs(r_v60["v_fit"] - r_v60["v_init"]) <= 0.010,
        "subluminal": sublum,
        "E_disp": e_err < 0.005,
        "Pz_disp": p_err < 0.005,
        "Minv_mean": m_mean_err < 0.005,
        "Minv_pt": m_pt_err < 0.005,
    }
    fails: list[str] = []
    if not flags["v00_drift"]:
        if peer_v00_label is not None and peer_v00_fit is not None:
            fails.append(f"g2:{prefix}_v00_drift({prefix}={r_v00['v_fit']:.2e},{peer_v00_label}={peer_v00_fit:.2e})")
        else:
            fails.append(f"g2:{prefix}_v00_drift({r_v00['v_fit']:.2e})")
    if not flags["late_err_vinit"]:
        fails.append(f"g2:{prefix}_late_err_vinit({r_v60['late_err_vinit']:.4f})")
    if not flags["late_err_vfit"]:
        if evf is None:
            fails.append(f"g2:{prefix}_late_err_vfit(null_superluminal)")
        else:
            fails.append(f"g2:{prefix}_late_err_vfit({evf:.4f})")
    if not flags["max_pt_err_vinit"]:
        fails.append(f"g2:{prefix}_max_pt_err_vinit({r_v60['max_pt_err_vinit']:.4f})")
    if not flags["v_fit_acc"]:
        fails.append(f"g2:{prefix}_v_fit_acc({r_v60['v_fit']:.5f})")
    if not flags["subluminal"]:
        fails.append(f"g2:{prefix}_v_fit_not_subluminal({r_v60['v_fit']:.5f})")
    if not flags["E_disp"]:
        fails.append(f"g2:{prefix}_E_disp({e_err:.4f})")
    if not flags["Pz_disp"]:
        fails.append(f"g2:{prefix}_Pz_disp({p_err:.4f})")
    if not flags["Minv_mean"]:
        fails.append(f"g2:{prefix}_Minv_mean({m_mean_err:.4f})")
    if not flags["Minv_pt"]:
        fails.append(f"g2:{prefix}_Minv_pt({m_pt_err:.4f})")

    metrics: dict[str, Any] = {
        "E0": E0,
        "v00_fit": r_v00["v_fit"],
        "v_fit": r_v60["v_fit"],
        "late_aspect": r_v60["late_aspect"],
        "late_err_vinit": r_v60["late_err_vinit"],
        "late_err_vfit": evf,
        "max_pt_err_vinit": r_v60["max_pt_err_vinit"],
        "E_disp_err": e_err,
        "Pz_disp_err": p_err,
        "Minv_mean_err": m_mean_err,
        "Minv_pt_err": m_pt_err,
        "max_eta_step": r_v60["max_eta_step"],
        "max_ledger_rel_step": r_v60["max_ledger_rel_step"],
        "max_gauss_rel_step": r_v60["max_gauss_rel_step"],
    }
    return flags, fails, metrics


def _eval_g4_pinch(
    prefix: str,
    r_phys: dict[str, Any],
    r_drop: dict[str, Any],
    r_flip: dict[str, Any],
) -> tuple[dict[str, bool], list[str], dict[str, Any]]:
    """
    Evaluate every physical G4 magnetic-pinch predicate on (phys, mag_drop, mag_flip).
    Superluminal |v_fit| >= 1 (non-real sqrt(1 - v_fit^2)) is NEVER credited as G4 success.
    """
    drp_drop = (r_drop["late_rperp"] - r_phys["late_rperp"]) / r_phys["late_rperp"]
    drz_drop = (r_drop["late_rz"] - r_phys["late_rz"]) / r_phys["late_rz"]
    drp_flip = (r_flip["late_rperp"] - r_phys["late_rperp"]) / r_phys["late_rperp"]
    drz_flip = (r_flip["late_rz"] - r_phys["late_rz"]) / r_phys["late_rz"]

    ep = r_phys["late_err_vfit"]
    ed = r_drop["late_err_vfit"]
    ef = r_flip["late_err_vfit"]

    phys_ok = (ep is not None) and (ep < 0.01)
    drop_ok = (ed is not None) and (ed >= 0.02)
    flip_ok = (ef is not None) and (ef >= 0.04)
    flip_gt_drop_ok = (ed is not None) and (ef is not None) and (ef > ed)

    flags = {
        "phys_err_vfit": phys_ok,
        "drop_err_vfit": drop_ok,
        "flip_err_vfit": flip_ok,
        "flip_gt_drop_err": flip_gt_drop_ok,
        "drop_drp": drp_drop >= 0.015,
        "drop_trans_dom": abs(drp_drop) > 2.0 * abs(drz_drop),
        "flip_drp": drp_flip >= 0.030,
        "flip_gt_drop_drp": drp_flip > drp_drop,
        "flip_trans_dom": abs(drp_flip) > 2.0 * abs(drz_flip),
    }
    fails: list[str] = []
    if ep is None:
        fails.append(f"g4:{prefix}_v_fit_superluminal_on_control:phys({r_phys['v_fit']:.5f})")
    elif not flags["phys_err_vfit"]:
        fails.append(f"g4:{prefix}_phys_err({ep:.4f})")
    if ed is None:
        fails.append(f"g4:{prefix}_v_fit_superluminal_on_control:mag_drop({r_drop['v_fit']:.5f})")
    elif not flags["drop_err_vfit"]:
        fails.append(f"g4:{prefix}_mag_drop_err({ed:.4f})")
    if ef is None:
        fails.append(f"g4:{prefix}_v_fit_superluminal_on_control:mag_flip({r_flip['v_fit']:.5f})")
    elif not flags["flip_err_vfit"]:
        fails.append(f"g4:{prefix}_mag_flip_err({ef:.4f})")
    if not flags["flip_gt_drop_err"] and ed is not None and ef is not None:
        fails.append(f"g4:{prefix}_flip_not_gt_drop_err({ef:.4f}<={ed:.4f})")
    if not flags["drop_drp"]:
        fails.append(f"g4:{prefix}_mag_drop_drp({drp_drop:.4f})")
    if not flags["drop_trans_dom"]:
        fails.append(f"g4:{prefix}_mag_drop_trans_dom({drp_drop:.4f},{drz_drop:.4f})")
    if not flags["flip_drp"]:
        fails.append(f"g4:{prefix}_mag_flip_drp({drp_flip:.4f})")
    if not flags["flip_gt_drop_drp"]:
        fails.append(f"g4:{prefix}_flip_not_gt_drop_drp({drp_flip:.4f}<={drp_drop:.4f})")
    if not flags["flip_trans_dom"]:
        fails.append(f"g4:{prefix}_mag_flip_trans_dom({drp_flip:.4f},{drz_flip:.4f})")

    metrics: dict[str, Any] = {
        "drop_err_vfit": ed,
        "flip_err_vfit": ef,
        "drop_drp": drp_drop,
        "drop_drz": drz_drop,
        "flip_drp": drp_flip,
        "flip_drz": drz_flip,
    }
    return flags, fails, metrics


def _check_kk_level_block(tag: str, blk: Any, exp_N: int, fails: list[str]) -> tuple[float | None, list[float] | None, list[float] | None]:
    if not isinstance(blk, dict):
        fails.append(f"p273:{tag}_missing")
        return None, None, None
    if not is_exact_int(blk.get("N")) or int(round(float(blk["N"]))) != exp_N:
        fails.append(f"p273:{tag}_N_mismatch")
    if not is_finite_num(blk.get("L_half")) or abs(float(blk["L_half"]) - 12.0) > 1e-12:
        fails.append(f"p273:{tag}_L_half_mismatch")
    evm = blk.get("evals_Hminus")
    evp = blk.get("evals_Hplus")
    ovs = blk.get("yukawa_overlaps_rel_to_y000")
    if not (isinstance(evm, list) and len(evm) == 4 and all(is_finite_num(v) for v in evm)):
        fails.append(f"p273:{tag}_evals_Hminus_bad")
        return None, None, None
    if not (isinstance(evp, list) and len(evp) == 3 and all(is_finite_num(v) for v in evp)):
        fails.append(f"p273:{tag}_evals_Hplus_bad")
        return None, None, None
    if not (isinstance(ovs, list) and len(ovs) == 4 and all(is_finite_num(v) for v in ovs)):
        fails.append(f"p273:{tag}_overlaps_bad")
        return None, None, None

    evm_f = [float(v) for v in evm]
    evp_f = [float(v) for v in evp]
    ovs_f = [float(v) for v in ovs]

    if abs(ovs_f[0] - 1.0) > 1e-12 or not (ovs_f[0] > ovs_f[1] > ovs_f[2] > ovs_f[3] > 0.0):
        fails.append(f"p273:{tag}_overlaps_monotonicity")

    # Recompute analytic error, zero-mode eval, and exact H_- / H_+ adjoint splitting from raw spectra
    max_an_err = max(abs(evm_f[i] - ANALYTIC_HM_REF[i]) for i in range(4))
    max_split = max(abs(evm_f[i + 1] - evp_f[i]) for i in range(3))
    z_ev = evm_f[0]

    st_err = blk.get("max_analytic_err")
    if not is_finite_num(st_err) or abs(float(st_err) - max_an_err) > 1e-11:
        fails.append(f"p273:{tag}_max_analytic_err_mismatch")
    st_zev = blk.get("zero_mode_eval")
    if not is_finite_num(st_zev) or abs(float(st_zev) - z_ev) > 1e-12:
        fails.append(f"p273:{tag}_zero_mode_mismatch")
    st_spl = blk.get("max_exact_adjoint_splitting")
    if not is_finite_num(st_spl) or abs(float(st_spl) - max_split) > 1e-12:
        fails.append(f"p273:{tag}_adjoint_split_mismatch")

    if abs(z_ev) >= 1e-10:
        fails.append(f"p273:{tag}_zero_mode({z_ev:.2e})")
    if max_split >= 1e-10:
        fails.append(f"p273:{tag}_adjoint_split({max_split:.2e})")
    if any(ev <= 0.0 for ev in evm_f[1:]):
        fails.append(f"p273:{tag}_nonpositive_excited_eval")
        return None, None, None

    return max_an_err, evm_f, ovs_f


def evaluate_p273(p273: Any) -> tuple[bool, list[str], dict[str, bool], list[str], dict[str, float]]:
    """Full Sector B P273 parameter, spectrum, overlap, and per-level sum verification."""
    integ_fails: list[str] = []
    phys_fails: list[str] = []
    if not isinstance(p273, dict):
        return False, ["p273:missing_or_not_dict"], {}, [], {}

    kk = p273.get("compatible_adjoint_kk")
    sym = p273.get("superspace_and_control")
    p282_s = p273.get("p282_slab_benchmark")
    p272_s = p273.get("p272_slab_benchmark")
    muts = p273.get("mutations")

    if not isinstance(sym, dict):
        integ_fails.append("p273:superspace_missing")
    elif sym.get("opposite_chirality_u1_sech2") != "5/8" or sym.get("opposite_chirality_v1_sech2") != "5/6":
        integ_fails.append("p273:sympy_5_8_vs_5_6_missing")

    fine_evm: list[float] | None = None
    fine_ovs: list[float] | None = None
    if not isinstance(kk, dict):
        integ_fails.append("p273:compatible_adjoint_kk_missing")
    else:
        c_err, _, _ = _check_kk_level_block("coarse", kk.get("coarse"), 300, integ_fails)
        f_err, fine_evm, fine_ovs = _check_kk_level_block("fine", kk.get("fine"), 600, integ_fails)
        p_conv_st = kk.get("p_conv")
        if c_err is not None and f_err is not None and f_err > 0.0 and c_err > 0.0:
            p_conv_rec = math.log2(c_err / max(f_err, 1e-16))
            if not is_finite_num(p_conv_st) or abs(float(p_conv_st) - p_conv_rec) > 1e-9:
                integ_fails.append(f"p273:p_conv_mismatch({p_conv_st} vs {p_conv_rec:.6f})")
            if p_conv_rec < 1.95:
                integ_fails.append(f"p273:p_conv({p_conv_rec:.4f})")
        else:
            integ_fails.append("p273:p_conv_uncomputable")

    exp_kk_m = (
        [ZERO_MODE_FLOOR_REF] + [math.sqrt(ev) / W_LAMBDA_REF for ev in fine_evm[1:]]
        if fine_evm is not None else None
    )
    exp_kk_g = (
        [G0_YUKAWA_REF * r for r in fine_ovs]
        if fine_ovs is not None else None
    )

    for tag, blk, d_ref in (("p282", p282_s, P282_SLAB_D_OVER_W), ("p272", p272_s, P272_SLAB_D_OVER_W)):
        if not isinstance(blk, dict):
            integ_fails.append(f"p273:{tag}_missing")
            continue
        for k in ("d_over_w", "M_mess_w", "M_mess_d", "m_soft_over_Lambda", "dc_gaussian_tot", "dc_rational_tot"):
            if not is_finite_num(blk.get(k)):
                integ_fails.append(f"p273:{tag}_nonfinite:{k}")
        d_ok = is_finite_num(blk.get("d_over_w")) and abs(float(blk["d_over_w"]) - d_ref) <= 1e-5
        m_ok = is_finite_num(blk.get("M_mess_w")) and abs(float(blk["M_mess_w"]) - M_MESS_W_REF) <= 1e-12
        if is_finite_num(blk.get("d_over_w")) and not d_ok:
            integ_fails.append(f"p273:{tag}_d_over_w_mismatch")
        if is_finite_num(blk.get("M_mess_w")) and not m_ok:
            integ_fails.append(f"p273:{tag}_M_mess_w_mismatch({blk['M_mess_w']})")
        # Guard math.exp against OverflowError (e.g. d_over_w = -300): compute ONLY after verifying positive pinned values!
        if d_ok and m_ok:
            md_exp = float(blk["M_mess_w"]) * float(blk["d_over_w"])
            ms_exp = math.exp(-md_exp)
            if is_finite_num(blk.get("M_mess_d")) and abs(float(blk["M_mess_d"]) - md_exp) > 1e-10:
                integ_fails.append(f"p273:{tag}_M_mess_d_mismatch")
            if is_finite_num(blk.get("m_soft_over_Lambda")):
                ms_got = float(blk["m_soft_over_Lambda"])
                if ms_got <= 0.0 or abs(ms_got - ms_exp) > 1e-10 * ms_exp:
                    integ_fails.append(f"p273:{tag}_m_soft_formula_mismatch({ms_got:.3e} vs {ms_exp:.3e})")

        # Bind recorded KK masses, couplings, and per-level sums to totals
        km = blk.get("kk_masses_over_Lambda")
        kg = blk.get("derived_kk_couplings")
        dcg_lvl = blk.get("dc_gaussian_per_level")
        dcr_lvl = blk.get("dc_rational_per_level")
        if not (isinstance(km, list) and len(km) == 4 and all(is_finite_num(v) for v in km)):
            integ_fails.append(f"p273:{tag}_kk_masses_missing")
        elif exp_kk_m is not None and any(abs(float(km[i]) - exp_kk_m[i]) > 1e-11 for i in range(4)):
            integ_fails.append(f"p273:{tag}_kk_masses_mismatch")
        if not (isinstance(kg, list) and len(kg) == 4 and all(is_finite_num(v) for v in kg)):
            integ_fails.append(f"p273:{tag}_kk_couplings_missing")
        elif exp_kk_g is not None and any(abs(float(kg[i]) - exp_kk_g[i]) > 1e-11 for i in range(4)):
            integ_fails.append(f"p273:{tag}_kk_couplings_mismatch")
        if not (isinstance(dcg_lvl, list) and len(dcg_lvl) == 4 and all(is_finite_num(v) for v in dcg_lvl)):
            integ_fails.append(f"p273:{tag}_dc_gaussian_per_level_missing")
        elif is_finite_num(blk.get("dc_gaussian_tot")):
            s_g = sum(float(v) for v in dcg_lvl)
            t_g = float(blk["dc_gaussian_tot"])
            if abs(s_g - t_g) > max(1e-30, 1e-10 * abs(t_g)):
                integ_fails.append(f"p273:{tag}_dc_gaussian_sum_mismatch")
        if not (isinstance(dcr_lvl, list) and len(dcr_lvl) == 4 and all(is_finite_num(v) for v in dcr_lvl)):
            integ_fails.append(f"p273:{tag}_dc_rational_per_level_missing")
        elif is_finite_num(blk.get("dc_rational_tot")):
            s_r = sum(float(v) for v in dcr_lvl)
            t_r = float(blk["dc_rational_tot"])
            if abs(s_r - t_r) > max(1e-30, 1e-10 * abs(t_r)):
                integ_fails.append(f"p273:{tag}_dc_rational_sum_mismatch")

    if not isinstance(muts, dict):
        integ_fails.append("p273:mutations_missing")
    else:
        for mk in REQUIRED_UV_MUTATIONS:
            if not is_finite_num(muts.get(mk)):
                integ_fails.append(f"p273:missing_mutation:{mk}")
        # Bind opposite-chirality sech^2 overlap proxy directly to derived n=1 coupling y_{011}
        if exp_kk_g is not None and is_finite_num(muts.get("opposite_chirality_5_8_vs_5_6")):
            y_u1 = exp_kk_g[1]
            opp_exp = abs(1.0 - (4.0 / 3.0) ** 2) * ((y_u1**2) / (6.0 * math.pi**2) * 0.5)
            opp_got = abs(float(muts["opposite_chirality_5_8_vs_5_6"]))
            if abs(opp_got - opp_exp) > 1e-10 * opp_exp:
                integ_fails.append("p273:opp_chirality_proxy_formula_mismatch")

    if integ_fails:
        return False, integ_fails, {}, [], {}

    phys_flags: dict[str, bool] = {}
    for tag, blk in (("p282", p282_s), ("p272", p272_s)):
        ms_ok = float(blk["m_soft_over_Lambda"]) < 1e-6
        dg_ok = abs(float(blk["dc_gaussian_tot"])) < 1e-15
        dr_ok = abs(float(blk["dc_rational_tot"])) < 1e-15
        phys_flags[f"{tag}_m_soft"] = ms_ok
        phys_flags[f"{tag}_dc_gauss"] = dg_ok
        phys_flags[f"{tag}_dc_rat"] = dr_ok
        if not ms_ok:
            phys_fails.append(f"p273:{tag}_m_soft>=1e-6")
        if not dg_ok:
            phys_fails.append(f"p273:{tag}_dc_gauss>=1e-15")
        if not dr_ok:
            phys_fails.append(f"p273:{tag}_dc_rat>=1e-15")

    for mk in REQUIRED_UV_MUTATIONS:
        m_ok = abs(float(muts[mk])) > 1e-8
        phys_flags[f"mut_{mk}"] = m_ok
        if not m_ok:
            phys_fails.append(f"p273:mutation_failed_to_expose:{mk}")

    metrics = {
        "p282_m_soft": float(p282_s["m_soft_over_Lambda"]),
        "p282_dc_gauss": abs(float(p282_s["dc_gaussian_tot"])),
        "p282_dc_rat": abs(float(p282_s["dc_rational_tot"])),
        "p272_m_soft": float(p272_s["m_soft_over_Lambda"]),
        "p272_dc_gauss": abs(float(p272_s["dc_gaussian_tot"])),
        "p272_dc_rat": abs(float(p272_s["dc_rational_tot"])),
        "mut_opposite_chirality_5_8_vs_5_6": abs(float(muts["opposite_chirality_5_8_vs_5_6"])),
        "mut_thin_slab_Md1": abs(float(muts["thin_slab_Md1"])),
        "mut_non_bps_soft_mass_010L": abs(float(muts["non_bps_soft_mass_010L"])),
    }
    return True, [], phys_flags, phys_fails, metrics


# ---------------------------------------------------------------------------
# Exhaustive 4-Priority Evaluation Engine (Strict P1 -> P2 -> P3 -> P4)
# ---------------------------------------------------------------------------
def evaluate_m13_5(
    prim: Any,
    g6: Any,
    *,
    summary: Any = None,
    receipt_errors: list[str] | None = None,
    summary_load_error: str | None = None,
    summary_checked: bool = False,
    archive_binding: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Exhaustive 4-priority evaluation of M13.5 (Held-Out v = 0.60, Row 21)."""
    reasons: dict[str, list[str]] = {
        "G1": [],
        "G2": [],
        "G3": [],
        "G4_integrity": [],
        "G4_physical": [],
        "G5_integrity": [],
        "G5_physical": [],
        "G6": [],
        "summary_mismatches": [],
    }
    scalars: dict[str, Any] = {}

    # 1. Primary payload header & unit tests (G1; never trust bare booleans!)
    if not isinstance(prim, dict):
        reasons["G1"].append("primary:missing_or_not_dict")
    else:
        if prim.get("schema_version") != SCHEMA_VERSION:
            reasons["G1"].append(f"primary:schema_version_mismatch({prim.get('schema_version')})")
        if prim.get("mode") != "registered":
            reasons["G1"].append(f"primary:mode_not_registered({prim.get('mode')})")

        ut = prim.get("unit_tests")
        if not isinstance(ut, dict) or ut.get("passed") is not True:
            reasons["G1"].append("unit_tests:not_passed")
        else:
            if not (is_finite_num(ut.get("semidiscrete_dH_dt_rel")) and 0.0 <= float(ut["semidiscrete_dH_dt_rel"]) < 1e-11):
                reasons["G1"].append("unit_tests:dH_dt")
            if not (is_finite_num(ut.get("mag_variation_order")) and float(ut["mag_variation_order"]) >= 3.5):
                reasons["G1"].append("unit_tests:mag_order")
            if not (is_finite_num(ut.get("mag_drop_mut_err")) and float(ut["mag_drop_mut_err"]) > 0.50):
                reasons["G1"].append("unit_tests:mag_drop_mut")
            if not (is_finite_num(ut.get("mag_flip_mut_err")) and float(ut["mag_flip_mut_err"]) > 1.50):
                reasons["G1"].append("unit_tests:mag_flip_mut")
            if ut.get("eta_boost_bound_ok") is not True:
                reasons["G1"].append("unit_tests:eta_boost_bound_flag")
            ebv = ut.get("eta_boost_values")
            if not isinstance(ebv, dict):
                reasons["G1"].append("unit_tests:eta_boost_values_missing")
            else:
                for ek, v_sq in (("v30", 0.09), ("v50", 0.25), ("v70", 0.49)):
                    val = ebv.get(ek)
                    if not (is_finite_num(val) and 0.0 <= float(val) < v_sq):
                        reasons["G1"].append(f"unit_tests:eta_boost_value:{ek}({val})")
            ewd = ut.get("eta_woodbury_vs_dense_err")
            if not (is_finite_num(ewd) and 0.0 <= float(ewd) < 1e-13):
                reasons["G1"].append(f"unit_tests:eta_woodbury_vs_dense({ewd})")
            if not (is_finite_num(ut.get("belinfante_Pz_rel")) and 0.0 <= float(ut["belinfante_Pz_rel"]) < 1e-11):
                reasons["G1"].append("unit_tests:belinfante_Pz")
            c_err = ut.get("cuda_vs_py_rhs_err")
            if not (is_finite_num(c_err) and 0.0 <= float(c_err) < 1e-13):
                reasons["G1"].append(f"unit_tests:cuda_vs_py_rhs_err({c_err})")

    # 2. Primary 9-run arm set & raw-series analysis (G1 + embedded replay_mismatch -> G6)
    p_res: dict[str, dict[str, Any]] = {}
    runs = prim.get("runs") if isinstance(prim, dict) else None
    if not isinstance(runs, dict):
        reasons["G1"].append("primary:runs_missing_or_not_dict")
    else:
        present = set(runs.keys())
        expected = set(EXPECTED_PRIMARY_ARMS.keys())
        if present != expected:
            reasons["G1"].append(
                f"primary:arm_set_mismatch(missing={sorted(expected - present)},extra={sorted(present - expected)})"
            )
        for label, spec in EXPECTED_PRIMARY_ARMS.items():
            if label not in runs:
                continue
            r = analyze_single_boost_run(label, runs[label], spec, is_g6=False)
            p_res[label] = r
            reasons["G1"].extend(r["integ_fails"])
            reasons["G6"].extend([f"replay_mismatch:{m}" for m in r["replay_mismatches"]])

    # 2b. Primary § 2 first-attempt / chronological audit on aborted_attempts & supplemental_repeats -> G1
    reasons["G1"].extend(_audit_first_attempt_logs(prim, p_res, set(EXPECTED_PRIMARY_ARMS.keys()), "primary"))

    def _has_obs(res_map: dict[str, dict[str, Any]], key: str) -> bool:
        return key in res_map and "late_aspect" in res_map[key]

    # 3. Matched [0, 4.0] dt2 comparison (R2_v60_dt2 vs R2_v60) -> G1 (strict '<' above 1e-6 floor!)
    if _has_obs(p_res, "R2_v60") and _has_obs(p_res, "R2_v60_dt2"):
        a = p_res["R2_v60"]
        b = p_res["R2_v60_dt2"]
        dt_meta = prim.get("dt2_comparison") if isinstance(prim, dict) else None
        a_ledg_t4 = a["max_ledger_rel_step_t4"]
        if a_ledg_t4 is None:
            reasons["G1"].append("dt2:missing_R2_v60_max_ledger_rel_step_t4")
        elif not (b["max_ledger_rel_step"] < a_ledg_t4 or (a_ledg_t4 < 1e-6 and b["max_ledger_rel_step"] < 1e-6)):
            reasons["G1"].append(f"dt2:ledger_did_not_strictly_shrink({b['max_ledger_rel_step']:.2e}>={a_ledg_t4:.2e})")
        n_m = len(b["ratios_all"])
        max_da = max(abs(a["ratios_all"][i] - b["ratios_all"][i]) for i in range(n_m))
        max_dz = max(abs(a["z_unw"][i] - b["z_unw"][i]) for i in range(n_m))
        if max_da >= 1e-3:
            reasons["G1"].append(f"dt2:aspect_diff({max_da:.2e})")
        if max_dz >= 1e-3:
            reasons["G1"].append(f"dt2:z_diff({max_dz:.2e})")

        if not isinstance(dt_meta, dict):
            reasons["G1"].append("dt2:comparison_meta_missing")
            phi_diff = None
        else:
            if not is_finite_num(dt_meta.get("t_matched")) or abs(float(dt_meta["t_matched"]) - 4.0) > 1e-12:
                reasons["G1"].append(f"dt2:t_matched_mismatch({dt_meta.get('t_matched')})")
            if dt_meta.get("ref_arm") != "R2_v60" or dt_meta.get("dt2_arm") != "R2_v60_dt2":
                reasons["G1"].append(f"dt2:arm_label_mismatch({dt_meta.get('ref_arm')},{dt_meta.get('dt2_arm')})")
            ref_sha = a.get("phi_t4_sha256")
            sub_sha = b.get("phi_t4_sha256")
            dt_ref_sha = dt_meta.get("ref_phi_t4_sha256")
            dt_sub_sha = dt_meta.get("dt2_phi_t4_sha256")
            if not (isinstance(ref_sha, str) and HEX64_RE.match(ref_sha) and dt_ref_sha == ref_sha):
                reasons["G1"].append("dt2:ref_phi_t4_sha256_mismatch")
            if not (isinstance(sub_sha, str) and HEX64_RE.match(sub_sha) and dt_sub_sha == sub_sha):
                reasons["G1"].append("dt2:dt2_phi_t4_sha256_mismatch")
            phi_diff = dt_meta.get("matched_phi_rel_diff")
            if not (is_finite_num(phi_diff) and 0.0 <= float(phi_diff) < 1e-2):
                reasons["G1"].append(f"dt2:phi_diff({phi_diff})")
        scalars["dt2"] = {
            "max_aspect_diff": max_da,
            "max_z_diff": max_dz,
            "R2_v60_ledger_t4": a_ledg_t4,
            "R2_v60_dt2_ledger": b["max_ledger_rel_step"],
            "matched_phi_rel_diff": float(phi_diff) if is_finite_num(phi_diff) else None,
        }

    # 4. G4 initial-state identity check (Priority 1; missing/unparseable runs -> G4_integrity fail so G4 is False!)
    g4_have = all(_has_obs(p_res, k) for k in ("R1_v60", "R1_v60_mag_drop", "R1_v60_mag_flip"))
    if not g4_have:
        reasons["G4_integrity"].append("g4:missing_required_runs")
    else:
        ref = p_res["R1_v60"]
        for ck in ("R1_v60_mag_drop", "R1_v60_mag_flip"):
            c = p_res[ck]
            if abs(c["H0"] - ref["H0"]) >= 1e-12 or abs(c["aspect0"] - ref["aspect0"]) >= 1e-12:
                reasons["G4_integrity"].append(f"g4_seed_mismatch:{ck}")

    # 5. G3 strict '<' refinement (R1_v60 -> R2_v60) & box isolation (R1 -> R3) -> Priority 1
    g3_ref_have = all(_has_obs(p_res, k) for k in ("R1_v00", "R1_v60", "R2_v00", "R2_v60"))
    g3_box_have = all(_has_obs(p_res, k) for k in ("R1_v00", "R1_v60", "R3_v00", "R3_v60"))
    if not (g3_ref_have and g3_box_have):
        reasons["G3"].append("g3:missing_required_runs")
    else:
        E0_r1 = p_res["R1_v00"]["mean_H"]
        E0_r2 = p_res["R2_v00"]["mean_H"]
        r1 = p_res["R1_v60"]
        r2 = p_res["R2_v60"]
        if not (r2["late_err_vinit"] < r1["late_err_vinit"] or (r1["late_err_vinit"] < 1e-3 and r2["late_err_vinit"] < 1e-3)):
            reasons["G3"].append("g3_refinement_aspect:v60")
        dv1 = abs(r1["v_fit"] - r1["v_init"])
        dv2 = abs(r2["v_fit"] - r2["v_init"])
        if not (dv2 < dv1 or (dv1 < 1e-3 and dv2 < 1e-3)):
            reasons["G3"].append("g3_refinement_vfit:v60")
        if not (r2["max_gauss_rel_step"] < r1["max_gauss_rel_step"] or (r1["max_gauss_rel_step"] < 5e-3 and r2["max_gauss_rel_step"] < 5e-3)):
            reasons["G3"].append("g3_refinement_gauss:v60")
        e1 = abs(r1["mean_H"] - r1["gam_init"] * E0_r1) / (r1["gam_init"] * E0_r1)
        e2 = abs(r2["mean_H"] - r2["gam_init"] * E0_r2) / (r2["gam_init"] * E0_r2)
        if not (e2 < e1 or (e1 < 5e-4 and e2 < 5e-4)):
            reasons["G3"].append("g3_refinement_energy:v60")

        E0_r3 = p_res["R3_v00"]["mean_H"]
        for vtag in ("v00", "v60"):
            r1v = p_res[f"R1_{vtag}"]
            r3v = p_res[f"R3_{vtag}"]
            if abs(r3v["late_aspect"] - r1v["late_aspect"]) / r1v["late_aspect"] >= 0.005:
                reasons["G3"].append(f"g3_box_aspect:{vtag}")
            if abs(r3v["v_fit"] - r1v["v_fit"]) >= 0.005:
                reasons["G3"].append(f"g3_box_vfit:{vtag}")
            if abs(r3v["mean_Minv"] / E0_r3 - r1v["mean_Minv"] / E0_r1) >= 0.002:
                reasons["G3"].append(f"g3_box_Minv:{vtag}")

    # 6. Sector B P273 evaluation (integrity -> G5_integrity P1; physical -> G5_physical P4)
    p273_iok, p273_ifails, p273_pflags, p273_pfails, p273_m = evaluate_p273(
        prim.get("p273") if isinstance(prim, dict) else None
    )
    reasons["G5_integrity"].extend(p273_ifails)
    reasons["G5_physical"].extend(p273_pfails)
    if p273_iok:
        scalars["p273"] = p273_m

    # 7. Primary physical predicates G2 (on BOTH R1 and R2) & G4 (on R1)
    r1_g2_flags: dict[str, bool] = {}
    r1_g4_flags: dict[str, bool] = {}
    r1_v00_fit = p_res["R1_v00"]["v_fit"] if _has_obs(p_res, "R1_v00") else None
    r2_v00_fit = p_res["R2_v00"]["v_fit"] if _has_obs(p_res, "R2_v00") else None

    if all(_has_obs(p_res, k) for k in ("R1_v00", "R1_v60")):
        r1_g2_flags, r1_g2_fails, r1_g2_m = _eval_g2_rung(
            "R1", p_res["R1_v00"], p_res["R1_v60"], peer_v00_label="R2", peer_v00_fit=r2_v00_fit
        )
        reasons["G2"].extend(r1_g2_fails)
        scalars["R1"] = r1_g2_m
    if all(_has_obs(p_res, k) for k in ("R2_v00", "R2_v60")):
        _, r2_g2_fails, r2_g2_m = _eval_g2_rung(
            "R2", p_res["R2_v00"], p_res["R2_v60"], peer_v00_label="R1", peer_v00_fit=r1_v00_fit
        )
        reasons["G2"].extend(r2_g2_fails)
        scalars["R2"] = r2_g2_m
    if g4_have:
        r1_g4_flags, r1_g4_fails, r1_g4_m = _eval_g4_pinch(
            "R1", p_res["R1_v60"], p_res["R1_v60_mag_drop"], p_res["R1_v60_mag_flip"]
        )
        reasons["G4_physical"].extend(r1_g4_fails)
        scalars["G4_R1"] = r1_g4_m

    # 8. Independent G6 audit + receipt errors (Priority 2; ALWAYS evaluated after P1 precedence)
    if receipt_errors:
        reasons["G6"].extend(receipt_errors)

    if not isinstance(g6, dict):
        reasons["G6"].append("g6:missing_or_not_dict")
    else:
        if g6.get("schema_version") != SCHEMA_VERSION:
            reasons["G6"].append(f"g6:schema_version_mismatch({g6.get('schema_version')})")
        if g6.get("mode") != "registered":
            reasons["G6"].append(f"g6:mode_not_registered({g6.get('mode')})")

        e2c = g6.get("equation_to_code_audit")
        if (
            g6.get("equation_to_code_fidelity") is not True
            or not isinstance(e2c, dict)
            or e2c.get("equation_to_code_fidelity") is not True
            or e2c.get("issues") != []
        ):
            reasons["G6"].append("g6:equation_to_code_fidelity_failed")
        else:
            if not is_exact_int(e2c.get("iim_n_iter")) or int(round(float(e2c["iim_n_iter"]))) != G6_N_ITER_REF:
                reasons["G6"].append(f"g6:e2c_iim_n_iter({e2c.get('iim_n_iter')})")
            if e2c.get("cuda_checked") is not True:
                reasons["G6"].append("g6:e2c_cuda_not_checked")
            e2c_bounds = (
                ("cheb_bvp_max_res", 1e-11),
                ("cholesky_vs_kkt_err", 1e-12),
                ("iim_time_reversibility_err", 1e-7),
                ("iim_step_pre_norm", 1e-7),
                ("iim_step_pre_tang", 1e-7),
                ("cuda_vs_python_rhs_rel_err", 1e-13),
            )
            for ek, elim in e2c_bounds:
                ev = e2c.get(ek)
                if not (is_finite_num(ev) and 0.0 <= float(ev) < elim):
                    reasons["G6"].append(f"g6:e2c_numeric_bound:{ek}({ev})")

        g6_runs = g6.get("runs")
        g6_res: dict[str, dict[str, Any]] = {}
        if not isinstance(g6_runs, dict) or set(g6_runs.keys()) != set(EXPECTED_G6_ARMS.keys()):
            reasons["G6"].append("g6:arm_set_mismatch")
        else:
            for label, spec in EXPECTED_G6_ARMS.items():
                r = analyze_single_boost_run(label, g6_runs[label], spec, is_g6=True)
                g6_res[label] = r
                if not r["integ_ok"]:
                    reasons["G6"].extend([f"g6_native:{m}" for m in r["integ_fails"]])
                reasons["G6"].extend([f"g6_replay_mismatch:{m}" for m in r["replay_mismatches"]])

        # G6 § 2 first-attempt / chronological audit on aborted_attempts & supplemental_repeats -> G6 (P2)
        reasons["G6"].extend(_audit_first_attempt_logs(g6, g6_res, set(EXPECTED_G6_ARMS.keys()), "g6"))

        if len(g6_res) == len(EXPECTED_G6_ARMS):
            if all(_has_obs(g6_res, k) for k in EXPECTED_G6_ARMS):
                g6_ref = g6_res["G6_R1_v60"]
                for ck in ("G6_R1_v60_mag_drop", "G6_R1_v60_mag_flip"):
                    c = g6_res[ck]
                    if abs(c["H0"] - g6_ref["H0"]) >= 1e-12 or abs(c["aspect0"] - g6_ref["aspect0"]) >= 1e-12:
                        reasons["G6"].append(f"g6_seed_mismatch:{ck}")

                g6_g2_flags, _, g6_g2_m = _eval_g2_rung("G6", g6_res["G6_R1_v00"], g6_res["G6_R1_v60"])
                g6_g4_flags, _, g6_g4_m = _eval_g4_pinch(
                    "G6", g6_res["G6_R1_v60"], g6_res["G6_R1_v60_mag_drop"], g6_res["G6_R1_v60_mag_flip"]
                )
                scalars["G6_R1"] = g6_g2_m
                scalars["G6_G4"] = g6_g4_m

                if all(_has_obs(p_res, k) for k in ("R1_v00", "R1_v60", "R1_v60_mag_drop", "R1_v60_mag_flip")):
                    E0_r1 = p_res["R1_v00"]["mean_H"]
                    E0_g6 = g6_res["G6_R1_v00"]["mean_H"]
                    for short in ("R1_v00", "R1_v60", "R1_v60_mag_drop", "R1_v60_mag_flip"):
                        pr = p_res[short]
                        gr = g6_res[f"G6_{short}"]
                        if abs(gr["late_aspect"] - pr["late_aspect"]) / pr["late_aspect"] > 0.005:
                            reasons["G6"].append(f"g6_quant_aspect:{short}")
                        if abs(gr["v_fit"] - pr["v_fit"]) > 0.005:
                            reasons["G6"].append(f"g6_quant_vfit:{short}")
                        if abs(gr["mean_Minv"] / E0_g6 - pr["mean_Minv"] / E0_r1) > 0.002:
                            reasons["G6"].append(f"g6_quant_Minv:{short}")

                    for tag in ("drop", "flip"):
                        if abs(g6_g4_m[f"{tag}_drp"] - scalars["G4_R1"][f"{tag}_drp"]) > 0.005:
                            reasons["G6"].append(f"g6_quant_pinch_drp:mag_{tag}")
                        if abs(g6_g4_m[f"{tag}_drz"] - scalars["G4_R1"][f"{tag}_drz"]) > 0.005:
                            reasons["G6"].append(f"g6_quant_pinch_drz:mag_{tag}")

                    # FULL same-side parity on EVERY shared G2 physical limit
                    for fk, r1_val in r1_g2_flags.items():
                        if g6_g2_flags.get(fk) != r1_val:
                            reasons["G6"].append(f"g6_straddle_g2:{fk}")

                    # FULL same-side parity on EVERY shared G4 physical limit
                    for fk, r1_val in r1_g4_flags.items():
                        if g6_g4_flags.get(fk) != r1_val:
                            reasons["G6"].append(f"g6_straddle_g4:{fk}")

        # G6 Sector B P273 audit (full integrity + 1% quantitative + FULL per-clause same-side parity)
        g6_piok, g6_pifails, g6_ppflags, _, g6_pm = evaluate_p273(g6.get("p273_audit"))
        if not g6_piok:
            reasons["G6"].extend([f"g6_p273:{m}" for m in g6_pifails])
        elif p273_iok:
            for mk in (
                "p282_dc_gauss", "p282_dc_rat", "p272_dc_gauss", "p272_dc_rat",
                "mut_opposite_chirality_5_8_vs_5_6", "mut_thin_slab_Md1", "mut_non_bps_soft_mass_010L",
            ):
                pv, gv = p273_m[mk], g6_pm[mk]
                if abs(gv - pv) / max(pv, 1e-30) > 0.01:
                    reasons["G6"].append(f"g6_p273_quant:{mk}")
            for fk, p_val in p273_pflags.items():
                if g6_ppflags.get(fk) != p_val:
                    reasons["G6"].append(f"g6_straddle_g5:{fk}")

    # 9. Build structured verdict (BEFORE summary self-verification so valid summary matches)
    def _build_result(cur_reasons: dict[str, list[str]]) -> dict[str, Any]:
        p1_ok = not (cur_reasons["G1"] or cur_reasons["G3"] or cur_reasons["G4_integrity"] or cur_reasons["G5_integrity"])
        p2_ok = not (cur_reasons["G6"] or cur_reasons["summary_mismatches"])
        g2_ok = (not cur_reasons["G2"]) and ("R1" in scalars) and ("R2" in scalars)
        g4_ok = not (cur_reasons["G4_integrity"] or cur_reasons["G4_physical"])
        g5_ok = not (cur_reasons["G5_integrity"] or cur_reasons["G5_physical"])

        if not p1_ok:
            priority, verdict = 1, VERDICT_P1
        elif not p2_ok:
            priority, verdict = 2, VERDICT_P2
        elif g2_ok and g4_ok and g5_ok:
            priority, verdict = 3, VERDICT_P3
        else:
            priority, verdict = 4, VERDICT_P4

        gates = {
            "G1": len(cur_reasons["G1"]) == 0,
            "G2": p1_ok and g2_ok,
            "G3": len(cur_reasons["G3"]) == 0,
            "G4": g4_ok,
            "G5": g5_ok,
            "G6": p2_ok,
        }
        out_res: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "verdict": verdict,
            "priority": priority,
            "gates": gates,
            "reasons": cur_reasons,
            "scalars": scalars,
        }
        if archive_binding is not None:
            out_res["archive_binding"] = archive_binding
        return out_res

    base_res = _build_result(copy.deepcopy(reasons))

    # 10. Optional / CLI-enforced summary verification (Priority 2 on mismatch; NEVER masks P1!)
    if summary_checked:
        if summary_load_error is not None:
            reasons["summary_mismatches"].append(summary_load_error)
        else:
            reasons["summary_mismatches"].extend(verify_summary_payload(summary, base_res))
        return _build_result(reasons)

    return base_res


# ---------------------------------------------------------------------------
# Synthetic Clean Bundle Builder & 55 Targeted Single-Fault Mutation Fixtures
# ---------------------------------------------------------------------------
def _make_synth_boost_run(
    N: int,
    L: float,
    T: float,
    dt: float,
    v_init: float,
    mag_sign: float,
    *,
    cfl: float | None = 0.20,
    n_iter: int | None = None,
    v_eff: float | None = None,
    aspect_scale: float = 1.0,
    rperp_scale: float = 1.0,
    rz_scale: float = 1.0,
    E0: float = M0_REF,
    E_scale: float = 1.0,
    Pz_scale: float | None = None,
    ledg_step: float = 2e-7,
    ledg_step_t4: float | None = None,
    pz_step: float | None = None,
    gauss_step: float = 2e-3,
    eta_step: float | None = None,
    phi_t4_sha256: str | None = None,
) -> dict[str, Any]:
    v_use = v_init if v_eff is None else v_eff
    gam = 1.0 / math.sqrt(1.0 - v_init * v_init)
    inv_gam = 1.0 / gam
    n_pts = int(round(T / DT_REC)) + 1
    r0_1d = R0_REF / math.sqrt(3.0)
    H_val = gam * E0 * E_scale
    Pz_val = gam * v_init * E0 * (E_scale if Pz_scale is None else Pz_scale)
    pz_s = ledg_step if pz_step is None else pz_step
    eta_val = min(0.32, v_init * v_init * 0.72 + 0.002) if eta_step is None else eta_step

    series = []
    for i in range(n_pts):
        t = round(i * DT_REC, 8)
        z_unw = v_use * t
        z_per = ((z_unw + 0.5 * L) % L) - 0.5 * L
        s_dyn = 0.0 if i == 0 else 1.0
        rp = r0_1d * (1.0 + s_dyn * (rperp_scale - 1.0))
        rz = r0_1d * inv_gam * (1.0 + s_dyn * (aspect_scale * rz_scale - 1.0))
        ratio = (2.0 * rz) / (rp + rp)
        H_t = H_val * (1.0 + 0.5 * ledg_step * math.sin(t))
        Pz_t = Pz_val * (1.0 + 0.2 * pz_s * math.cos(t))
        series.append({
            "t": t,
            "H_tot": H_t,
            "Pz": Pz_t,
            "B_tot": 0.9998,
            "B_plus": 0.9999,
            "B_minus": -0.0001,
            "deg": [1, 1, 1],
            "deg_ambiguous_count": 0,
            "z_cm_per": z_per,
            "rx": rp,
            "ry": rp,
            "rz": rz,
            "rz_over_rperp": ratio,
            "f_core_com": 0.975,
            "gauss_rel_global": gauss_step * (0.8 + 0.2 * (i / max(n_pts - 1, 1))),
            "eta_max": eta_val * 0.98,
            "pre_norm_max": 1e-7,
            "pre_tang_max": 1e-7,
        })

    z_unw_arr = [series[0]["z_cm_per"]]
    for idx in range(1, len(series)):
        raw_dz = series[idx]["z_cm_per"] - series[idx - 1]["z_cm_per"]
        dz = ((raw_dz + 0.5 * L) % L) - 0.5 * L
        if dz <= -0.5 * L:
            dz += L
        z_unw_arr.append(z_unw_arr[-1] + dz)
    ts_arr = np.array([row["t"] for row in series], dtype=np.float64)
    vf_rec = float(np.polyfit(ts_arr, np.array(z_unw_arr, dtype=np.float64), 1)[0])
    la_rec = float(np.mean([row["rz_over_rperp"] for row in series if row["t"] >= 0.5 * T - 1e-9]))
    mH_rec = float(np.mean([row["H_tot"] for row in series]))
    mPz_rec = float(np.mean([row["Pz"] for row in series]))

    summ: dict[str, Any] = {
        "complete": True,
        "incomplete": False,
        "nonfinite_at": None,
        "launch_utc": "2026-12-27T00:00:00Z",
        "attempt_id": "00000000-0000-0000-0000-000000000001",
        "N": N,
        "L": L,
        "T": T,
        "dt": dt,
        "v_init": v_init,
        "mag_sign": mag_sign,
        "H0": series[0]["H_tot"],
        "B0": series[0]["B_tot"],
        "v_fit": vf_rec,
        "late_aspect": la_rec,
        "mean_H": mH_rec,
        "mean_Pz": mPz_rec,
        "max_ledger_rel_step": ledg_step,
    }
    if cfl is not None:
        summ["cfl"] = cfl
    if n_iter is not None:
        summ["n_iter"] = n_iter
    if phi_t4_sha256 is not None:
        summ["phi_t4_sha256"] = phi_t4_sha256

    ext: dict[str, Any] = {
        "max_eta_step": eta_val,
        "max_pre_norm_step": 2e-7,
        "max_pre_tang_step": 2e-7,
        "max_ledger_rel_step": ledg_step,
        "max_Pz_rel_step": pz_s,
        "max_gauss_rel_step": gauss_step,
    }
    if ledg_step_t4 is not None:
        ext["max_ledger_rel_step_t4"] = ledg_step_t4
    else:
        ext["max_ledger_rel_step_t4"] = ledg_step

    return {"summary": summ, "step_extrema": ext, "series": series}


def _make_synth_p273() -> dict[str, Any]:
    coarse_evm = [4.176230728728924e-14, 5.975057375256014, 9.960344055034103, 11.976542158722598]
    coarse_evp = [5.975057375255917, 9.960344055034078, 11.976542158722541]
    coarse_ovs = [1.0, 0.5893200155933259, 0.29795974617314014, 0.09080811669773367]
    c_err = max(abs(coarse_evm[i] - ANALYTIC_HM_REF[i]) for i in range(4))
    c_spl = max(abs(coarse_evm[i + 1] - coarse_evp[i]) for i in range(3))

    fine_evm = [-1.4529427979390605e-13, 5.993769210590626, 9.990124641782256, 11.994259651617156]
    fine_evp = [5.9937692105904175, 9.990124641782057, 11.994259651617313]
    fine_ovs = [1.0, 0.5885058338400234, 0.2959248972806903, 0.08777077264244948]
    f_err = max(abs(fine_evm[i] - ANALYTIC_HM_REF[i]) for i in range(4))
    f_spl = max(abs(fine_evm[i + 1] - fine_evp[i]) for i in range(3))

    p_conv = math.log2(c_err / f_err)
    kk_m = [ZERO_MODE_FLOOR_REF] + [math.sqrt(ev) / W_LAMBDA_REF for ev in fine_evm[1:]]
    kk_g = [G0_YUKAWA_REF * r for r in fine_ovs]

    def _bench(d_w: float, dcg: list[float], dcr: list[float]) -> dict[str, Any]:
        md = M_MESS_W_REF * d_w
        return {
            "d_over_w": d_w,
            "M_mess_w": M_MESS_W_REF,
            "M_mess_d": md,
            "m_soft_over_Lambda": math.exp(-md),
            "kk_masses_over_Lambda": list(kk_m),
            "derived_kk_couplings": list(kk_g),
            "dc_gaussian_per_level": dcg,
            "dc_rational_per_level": dcr,
            "dc_gaussian_tot": sum(dcg),
            "dc_rational_tot": sum(dcr),
        }

    p282_g = [4.95e-18, 5.80e-19, 1.24e-19, 1.07e-20]
    p282_r = [4.82e-18, 5.71e-19, 1.22e-19, 1.09e-20]
    p272_g = [1.077e-17, 1.261e-18, 2.69e-19, 2.28e-20]
    p272_r = [1.049e-17, 1.241e-18, 2.63e-19, 2.25e-20]
    y_u1 = kk_g[1]
    opp_val = abs(1.0 - (4.0 / 3.0) ** 2) * ((y_u1**2) / (6.0 * math.pi**2) * 0.5)

    return {
        "superspace_and_control": {
            "opposite_chirality_u1_sech2": "5/8",
            "opposite_chirality_v1_sech2": "5/6",
        },
        "compatible_adjoint_kk": {
            "p_conv": p_conv,
            "coarse": {
                "N": 300, "L_half": 12.0,
                "evals_Hminus": coarse_evm, "evals_Hplus": coarse_evp,
                "analytic_Hminus": list(ANALYTIC_HM_REF),
                "zero_mode_eval": coarse_evm[0],
                "max_analytic_err": c_err,
                "max_exact_adjoint_splitting": c_spl,
                "yukawa_overlaps_rel_to_y000": coarse_ovs,
            },
            "fine": {
                "N": 600, "L_half": 12.0,
                "evals_Hminus": fine_evm, "evals_Hplus": fine_evp,
                "analytic_Hminus": list(ANALYTIC_HM_REF),
                "zero_mode_eval": fine_evm[0],
                "max_analytic_err": f_err,
                "max_exact_adjoint_splitting": f_spl,
                "yukawa_overlaps_rel_to_y000": fine_ovs,
            },
        },
        "p282_slab_benchmark": _bench(P282_SLAB_D_OVER_W, p282_g, p282_r),
        "p272_slab_benchmark": _bench(P272_SLAB_D_OVER_W, p272_g, p272_r),
        "mutations": {
            "opposite_chirality_5_8_vs_5_6": opp_val,
            "thin_slab_Md1": 2.6788251676333117e-7,
            "non_bps_soft_mass_010L": 4.754543753315613e-8,
        },
    }


REF_PHI_SHA = "b" * 64
DT2_PHI_SHA = "c" * 64
SYNTH_PIN = "1" * 40
SYNTH_ARCH_COMMIT = "2" * 40


def make_clean_m13_5_fixture() -> tuple[dict[str, Any], dict[str, Any]]:
    dt_r2 = 0.20 / 30.0
    dt_dt2 = 0.20 / 60.0
    runs = {
        "R1_v00": _make_synth_boost_run(100, 4.0, 8.0, 0.008, 0.00, 1.0, cfl=0.20, E0=14.54, ledg_step=3e-6, gauss_step=2e-3),
        "R1_v60": _make_synth_boost_run(100, 4.0, 8.0, 0.008, 0.60, 1.0, cfl=0.20, v_eff=0.5980, aspect_scale=1.0012, E0=14.54, E_scale=1.0010, ledg_step=1.0e-5, gauss_step=6.0e-3),
        "R1_v60_mag_drop": _make_synth_boost_run(100, 4.0, 8.0, 0.008, 0.60, 0.0, cfl=0.20, v_eff=0.5850, rperp_scale=1.080, rz_scale=1.020, E0=14.54, E_scale=1.0010, ledg_step=1.2e-5, gauss_step=6.2e-3),
        "R1_v60_mag_flip": _make_synth_boost_run(100, 4.0, 8.0, 0.008, 0.60, -1.0, cfl=0.20, v_eff=0.5580, rperp_scale=1.135, rz_scale=1.045, E0=14.54, E_scale=1.0010, ledg_step=2.0e-5, gauss_step=6.5e-3),
        "R2_v00": _make_synth_boost_run(120, 4.0, 8.0, dt_r2, 0.00, 1.0, cfl=0.20, E0=14.55, ledg_step=5e-7, gauss_step=5e-4),
        "R2_v60": _make_synth_boost_run(120, 4.0, 8.0, dt_r2, 0.60, 1.0, cfl=0.20, v_eff=0.5990, aspect_scale=1.0005, E0=14.55, E_scale=1.0004, ledg_step=2.0e-6, ledg_step_t4=1.5e-6, gauss_step=2.0e-3, phi_t4_sha256=REF_PHI_SHA),
        "R3_v00": _make_synth_boost_run(120, 4.8, 8.0, 0.008, 0.00, 1.0, cfl=0.20, E0=14.541, ledg_step=3e-6, gauss_step=2e-3),
        "R3_v60": _make_synth_boost_run(120, 4.8, 8.0, 0.008, 0.60, 1.0, cfl=0.20, v_eff=0.5981, aspect_scale=1.0011, E0=14.541, E_scale=1.0009, ledg_step=1.0e-5, gauss_step=6.0e-3),
        "R2_v60_dt2": _make_synth_boost_run(120, 4.0, 4.0, dt_dt2, 0.60, 1.0, cfl=0.10, v_eff=0.5990, aspect_scale=1.0005, E0=14.55, E_scale=1.0004, ledg_step=4.0e-8, gauss_step=2.0e-3, phi_t4_sha256=DT2_PHI_SHA),
    }

    p273 = _make_synth_p273()
    prim = {
        "schema_version": SCHEMA_VERSION,
        "task": "M13.5",
        "mode": "registered",
        "unit_tests": {
            "passed": True,
            "semidiscrete_dH_dt_rel": 7.4e-18,
            "mag_variation_order": 3.93,
            "mag_drop_mut_err": 1.0000,
            "mag_flip_mut_err": 1.9999,
            "eta_boost_bound_ok": True,
            "eta_boost_values": {"v30": 0.0501, "v50": 0.1571, "v70": 0.4005},
            "eta_woodbury_vs_dense_err": 0.0,
            "belinfante_Pz_rel": 0.0,
            "cuda_vs_py_rhs_err": 4.0e-14,
        },
        "dt2_comparison": {
            "t_matched": 4.0,
            "ref_arm": "R2_v60",
            "dt2_arm": "R2_v60_dt2",
            "ref_phi_t4_sha256": REF_PHI_SHA,
            "dt2_phi_t4_sha256": DT2_PHI_SHA,
            "matched_phi_rel_diff": 2.5e-5,
        },
        "p273": copy.deepcopy(p273),
        "runs": runs,
    }

    def _to_g6_run(r_in: dict[str, Any]) -> dict[str, Any]:
        r = copy.deepcopy(r_in)
        r["summary"]["dt"] = DT_G6_REF
        r["summary"]["n_iter"] = G6_N_ITER_REF
        r["summary"].pop("cfl", None)
        return r

    g6 = {
        "schema_version": SCHEMA_VERSION,
        "task": "M13.5",
        "mode": "registered",
        "equation_to_code_fidelity": True,
        "equation_to_code_audit": {
            "equation_to_code_fidelity": True,
            "issues": [],
            "iim_n_iter": G6_N_ITER_REF,
            "cheb_bvp_max_res": 7.0e-12,
            "cholesky_vs_kkt_err": 5.1e-16,
            "iim_time_reversibility_err": 1.03e-9,
            "iim_step_pre_norm": 5.8e-11,
            "iim_step_pre_tang": 1.8e-9,
            "cuda_checked": True,
            "cuda_vs_python_rhs_rel_err": 8.0e-14,
        },
        "p273_audit": copy.deepcopy(p273),
        "runs": {
            "G6_R1_v00": _to_g6_run(runs["R1_v00"]),
            "G6_R1_v60": _to_g6_run(runs["R1_v60"]),
            "G6_R1_v60_mag_drop": _to_g6_run(runs["R1_v60_mag_drop"]),
            "G6_R1_v60_mag_flip": _to_g6_run(runs["R1_v60_mag_flip"]),
        },
    }
    return prim, g6


def _nonempty_reason_keys(res: dict[str, Any]) -> list[str]:
    return [k for k, v in res["reasons"].items() if v]


def _make_receipt(
    prim_bytes: bytes,
    g6_bytes: bytes,
    *,
    archive_commit: str = SYNTH_ARCH_COMMIT,
    solver_pin: str = SYNTH_PIN,
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "archive_commit": archive_commit,
        "solver_pin": solver_pin,
        "files": {
            "m13_5_primary.json": {
                "sha256": hashlib.sha256(prim_bytes).hexdigest(),
                "bytes": len(prim_bytes),
            },
            "m13_5_g6.json": {
                "sha256": hashlib.sha256(g6_bytes).hexdigest(),
                "bytes": len(g6_bytes),
            },
        },
    }


def run_fixtures() -> int:
    """Run 61 targeted single-fault mutation fixtures (does not claim exhaustive branch coverage)."""
    passed = 0
    total = 0
    dt_r2 = 0.20 / 30.0
    dt_dt2 = 0.20 / 60.0

    def _assert_fixture(
        name: str,
        res: dict[str, Any],
        exp_priority: int,
        exp_verdict: str,
        extra_pred: Any = None,
    ) -> None:
        nonlocal passed, total
        total += 1
        ok = (
            res["priority"] == exp_priority
            and res["verdict"] == exp_verdict
            and (extra_pred is None or bool(extra_pred(res)))
        )
        if not ok:
            raise AssertionError(
                f"Fixture {name} FAILED: got priority={res['priority']} verdict={res['verdict']} "
                f"gates={res['gates']} reasons={res['reasons']}"
            )
        passed += 1
        brief = {k: v[:1] for k, v in res["reasons"].items() if v}
        print(f"[PASS] {name:50s} -> P{res['priority']} {res['verdict']} {brief}")

    def _to_g6(r_in: dict[str, Any]) -> dict[str, Any]:
        r = copy.deepcopy(r_in)
        r["summary"]["dt"] = DT_G6_REF
        r["summary"]["n_iter"] = G6_N_ITER_REF
        r["summary"].pop("cfl", None)
        return r

    # 1. Clean baseline P3 + full CLI .json.gz receipt & summary round-trip with --expected-pin
    p, g = make_clean_m13_5_fixture()
    res_clean = evaluate_m13_5(p, g)
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        pb = strict_json_dumps(p).encode("utf-8")
        gb = strict_json_dumps(g).encode("utf-8")
        with gzip.open(tdp / "m13_5_primary.json.gz", "wb") as fh:
            fh.write(pb)
        with gzip.open(tdp / "m13_5_g6.json.gz", "wb") as fh:
            fh.write(gb)
        rcpt_p = tdp / "receipt.json"
        rcpt_p.write_text(strict_json_dumps(_make_receipt(pb, gb)), encoding="utf-8")
        sum_p = tdp / "summary.json"
        buf_w = io.StringIO()
        with redirect_stdout(buf_w):
            rc_w = main([
                "--data-dir", str(tdp), "--receipt-json", str(rcpt_p),
                "--expected-pin", SYNTH_PIN, "--write-summary", str(sum_p), "--json",
            ])
        buf_v = io.StringIO()
        with redirect_stdout(buf_v):
            rc_v = main([
                "--data-dir", str(tdp), "--receipt-json", str(rcpt_p),
                "--expected-pin", SYNTH_PIN, "--summary-json", str(sum_p), "--json",
            ])
        res_cli = strict_json_loads(buf_v.getvalue())
    _assert_fixture(
        "01_clean_baseline_and_gz_cli_roundtrip_p3",
        res_cli, 3, VERDICT_P3,
        lambda r: rc_w == 0 and rc_v == 0 and res_clean["priority"] == 3 and all(r["gates"].values()) and not _nonempty_reason_keys(r),
    )

    # 2. Exact hyperbolicity boundary max_eta_step == 0.999 stays P3
    p, g = make_clean_m13_5_fixture()
    p["runs"]["R2_v60"]["step_extrema"]["max_eta_step"] = 0.999
    _assert_fixture("02_exact_eta_boundary_0999_p3", evaluate_m13_5(p, g), 3, VERDICT_P3)

    # 3. Per-step eta > 0.999 -> P1 G1 alone
    p, g = make_clean_m13_5_fixture()
    p["runs"]["R2_v60"]["step_extrema"]["max_eta_step"] = 0.9995
    _assert_fixture(
        "03_per_step_eta_crossing_p1", evaluate_m13_5(p, g), 1, VERDICT_P1,
        lambda r: _nonempty_reason_keys(r) == ["G1"] and any("eta_exceeds_0.999" in s for s in r["reasons"]["G1"]),
    )

    # 4. Negative step extremum -> P1 G1
    p, g = make_clean_m13_5_fixture()
    p["runs"]["R2_v60"]["step_extrema"]["max_gauss_rel_step"] = -1e-4
    _assert_fixture(
        "04_negative_step_extrema_p1", evaluate_m13_5(p, g), 1, VERDICT_P1,
        lambda r: any("negative_ext:max_gauss_rel_step" in s for s in r["reasons"]["G1"]),
    )

    # 5. Tight R2 ledger bound fail (>= 1e-4) -> P1 G1
    p, g = make_clean_m13_5_fixture()
    p["runs"]["R2_v60"]["step_extrema"]["max_ledger_rel_step"] = 2.0e-4
    p["runs"]["R2_v60"]["summary"]["max_ledger_rel_step"] = 2.0e-4
    _assert_fixture(
        "05_ledger_exceeds_r2_limit_p1", evaluate_m13_5(p, g), 1, VERDICT_P1,
        lambda r: _nonempty_reason_keys(r) == ["G1"] and any("ledger(" in s for s in r["reasons"]["G1"]),
    )

    # 6. Tight R2 Gauss bound fail (>= 0.02) -> P1 G1
    p, g = make_clean_m13_5_fixture()
    p["runs"]["R2_v60"]["step_extrema"]["max_gauss_rel_step"] = 0.025
    _assert_fixture(
        "06_gauss_exceeds_r2_limit_p1", evaluate_m13_5(p, g), 1, VERDICT_P1,
        lambda r: any("R2_v60:gauss(" in s for s in r["reasons"]["G1"]),
    )

    # 7. Tight R2 Pz drift fail (>= 1e-3) -> P1 G1
    p, g = make_clean_m13_5_fixture()
    p["runs"]["R2_v60"]["step_extrema"]["max_Pz_rel_step"] = 2.0e-3
    _assert_fixture(
        "07_pz_drift_exceeds_r2_limit_p1", evaluate_m13_5(p, g), 1, VERDICT_P1,
        lambda r: _nonempty_reason_keys(r) == ["G1"] and any("Pz_drift(" in s for s in r["reasons"]["G1"]),
    )

    # 8. Comoving core retention f_core_com < 0.85 -> P1 G1
    p, g = make_clean_m13_5_fixture()
    p["runs"]["R2_v60"]["series"][20]["f_core_com"] = 0.80
    _assert_fixture(
        "08_f_core_com_below_085_p1", evaluate_m13_5(p, g), 1, VERDICT_P1,
        lambda r: _nonempty_reason_keys(r) == ["G1"] and any("f_core_com(" in s for s in r["reasons"]["G1"]),
    )

    # 9. Topological degree deg != [1,1,1] -> P1 G1
    p, g = make_clean_m13_5_fixture()
    p["runs"]["R2_v60"]["series"][12]["deg"] = [1, 0, 1]
    _assert_fixture(
        "09_deg_not_111_p1", evaluate_m13_5(p, g), 1, VERDICT_P1,
        lambda r: _nonempty_reason_keys(r) == ["G1"] and any("deg_not_111" in s for s in r["reasons"]["G1"]),
    )

    # 10. Ambiguous tetrahedron count > 0 -> P1 G1
    p, g = make_clean_m13_5_fixture()
    p["runs"]["R2_v60"]["series"][10]["deg_ambiguous_count"] = 1
    _assert_fixture(
        "10_deg_ambiguous_nonzero_p1", evaluate_m13_5(p, g), 1, VERDICT_P1,
        lambda r: _nonempty_reason_keys(r) == ["G1"] and any("deg_ambiguous" in s for s in r["reasons"]["G1"]),
    )

    # 11. Missing timestamp -> P1 G1
    p, g = make_clean_m13_5_fixture()
    p["runs"]["R2_v60"]["series"].pop(15)
    _assert_fixture(
        "11_missing_timestamp_p1", evaluate_m13_5(p, g), 1, VERDICT_P1,
        lambda r: any("timestamps" in s for s in r["reasons"]["G1"]),
    )

    # 12. Swapped mag_sign attribution -> P1 G1
    p, g = make_clean_m13_5_fixture()
    p["runs"]["R1_v60_mag_drop"]["summary"]["mag_sign"] = -1.0
    _assert_fixture(
        "12_mag_sign_swap_attribution_p1", evaluate_m13_5(p, g), 1, VERDICT_P1,
        lambda r: any("mag_sign_mismatch" in s for s in r["reasons"]["G1"]),
    )

    # 13. Pre-exec unit test: eta_boost_values exceeds v^2 even while boolean claims True -> P1 G1
    p, g = make_clean_m13_5_fixture()
    p["unit_tests"]["eta_boost_values"]["v70"] = 0.50
    _assert_fixture(
        "13_unit_test_eta_value_numeric_fail_p1", evaluate_m13_5(p, g), 1, VERDICT_P1,
        lambda r: _nonempty_reason_keys(r) == ["G1"] and any("eta_boost_value:v70" in s for s in r["reasons"]["G1"]),
    )

    # 14. dt2 matched [0, 4.0] ledger EQUAL (1.5e-6 == 1.5e-6) fails strict '<' -> P1 G1
    p, g = make_clean_m13_5_fixture()
    p["runs"]["R2_v60_dt2"]["step_extrema"]["max_ledger_rel_step"] = 1.5e-6
    p["runs"]["R2_v60_dt2"]["summary"]["max_ledger_rel_step"] = 1.5e-6
    _assert_fixture(
        "14_dt2_equal_ledger_t4_fails_strict_lt_p1", evaluate_m13_5(p, g), 1, VERDICT_P1,
        lambda r: _nonempty_reason_keys(r) == ["G1"] and any("dt2:ledger_did_not_strictly_shrink" in s for s in r["reasons"]["G1"]),
    )

    # 15. dt2 matched-time aspect mismatch >= 1e-3 -> P1 G1
    p, g = make_clean_m13_5_fixture()
    p["runs"]["R2_v60_dt2"] = _make_synth_boost_run(
        120, 4.0, 4.0, dt_dt2, 0.60, 1.0, cfl=0.10, v_eff=0.5990, aspect_scale=1.0030, E0=14.55, E_scale=1.0004, ledg_step=4.0e-8, gauss_step=2.0e-3, phi_t4_sha256=DT2_PHI_SHA
    )
    _assert_fixture(
        "15_dt2_aspect_mismatch_p1", evaluate_m13_5(p, g), 1, VERDICT_P1,
        lambda r: _nonempty_reason_keys(r) == ["G1"] and any("dt2:aspect_diff" in s for s in r["reasons"]["G1"]),
    )

    # 16. G3 strict '<' refinement: equal Gauss (0.01 == 0.01 above 5e-3 floor) fails -> P1 G3
    p, g = make_clean_m13_5_fixture()
    p["runs"]["R1_v60"]["step_extrema"]["max_gauss_rel_step"] = 0.010
    p["runs"]["R2_v60"]["step_extrema"]["max_gauss_rel_step"] = 0.010
    _assert_fixture(
        "16_g3_equal_gauss_fails_strict_lt_p1", evaluate_m13_5(p, g), 1, VERDICT_P1,
        lambda r: _nonempty_reason_keys(r) == ["G3"] and r["reasons"]["G3"] == ["g3_refinement_gauss:v60"],
    )

    # 17. R1 -> R3 box-size shift >= 0.5% -> P1 G3 alone
    p, g = make_clean_m13_5_fixture()
    p["runs"]["R3_v60"] = _make_synth_boost_run(
        120, 4.8, 8.0, 0.008, 0.60, 1.0, cfl=0.20, v_eff=0.5981, aspect_scale=1.0120, E0=14.541, E_scale=1.0009, ledg_step=1.0e-5, gauss_step=6.0e-3
    )
    _assert_fixture(
        "17_r1_r3_box_shift_fail_p1", evaluate_m13_5(p, g), 1, VERDICT_P1,
        lambda r: _nonempty_reason_keys(r) == ["G3"] and r["reasons"]["G3"] == ["g3_box_aspect:v60"],
    )

    # 18. G4 initial seed mismatch -> P1 G4_integrity alone
    p, g = make_clean_m13_5_fixture()
    p["runs"]["R1_v60_mag_drop"]["series"][0]["H_tot"] += 1e-9
    p["runs"]["R1_v60_mag_drop"]["summary"]["H0"] = p["runs"]["R1_v60_mag_drop"]["series"][0]["H_tot"]
    p["runs"]["R1_v60_mag_drop"]["summary"]["mean_H"] = float(np.mean([s["H_tot"] for s in p["runs"]["R1_v60_mag_drop"]["series"]]))
    _assert_fixture(
        "18_g4_seed_mismatch_p1", evaluate_m13_5(p, g), 1, VERDICT_P1,
        lambda r: _nonempty_reason_keys(r) == ["G4_integrity"] and any("g4_seed_mismatch" in s for s in r["reasons"]["G4_integrity"]),
    )

    # 19. P273 adjoint KK convergence order < 1.95 (recomputed from raw spectra!) -> P1 G5_integrity
    p, g = make_clean_m13_5_fixture()
    p["p273"]["compatible_adjoint_kk"]["fine"]["evals_Hminus"][2] = 9.985
    p["p273"]["compatible_adjoint_kk"]["fine"]["evals_Hplus"][1] = 9.985
    p["p273"]["compatible_adjoint_kk"]["fine"]["max_analytic_err"] = 0.015
    p["p273"]["compatible_adjoint_kk"]["p_conv"] = math.log2(p["p273"]["compatible_adjoint_kk"]["coarse"]["max_analytic_err"] / 0.015)
    for btag in ("p282_slab_benchmark", "p272_slab_benchmark"):
        p["p273"][btag]["kk_masses_over_Lambda"][2] = math.sqrt(9.985) / W_LAMBDA_REF
    _assert_fixture(
        "19_p273_adjoint_conv_fail_p1", evaluate_m13_5(p, g), 1, VERDICT_P1,
        lambda r: _nonempty_reason_keys(r) == ["G5_integrity"] and any("p273:p_conv(" in s for s in r["reasons"]["G5_integrity"]),
    )

    # 20. Clean P4: G2 Lorentz contraction miss (>= 1.0%) on R1 & R2 (G3 & G6 clean)
    p, g = make_clean_m13_5_fixture()
    p["runs"]["R1_v60"] = _make_synth_boost_run(100, 4.0, 8.0, 0.008, 0.60, 1.0, cfl=0.20, v_eff=0.5980, aspect_scale=1.014, E0=14.54, E_scale=1.0010, ledg_step=1.0e-5, gauss_step=6.0e-3)
    p["runs"]["R3_v60"] = _make_synth_boost_run(120, 4.8, 8.0, 0.008, 0.60, 1.0, cfl=0.20, v_eff=0.5981, aspect_scale=1.014, E0=14.541, E_scale=1.0009, ledg_step=1.0e-5, gauss_step=6.0e-3)
    p["runs"]["R2_v60"] = _make_synth_boost_run(120, 4.0, 8.0, dt_r2, 0.60, 1.0, cfl=0.20, v_eff=0.5990, aspect_scale=1.012, E0=14.55, E_scale=1.0004, ledg_step=2.0e-6, ledg_step_t4=1.5e-6, gauss_step=2.0e-3, phi_t4_sha256=REF_PHI_SHA)
    p["runs"]["R2_v60_dt2"] = _make_synth_boost_run(120, 4.0, 4.0, dt_dt2, 0.60, 1.0, cfl=0.10, v_eff=0.5990, aspect_scale=1.012, E0=14.55, E_scale=1.0004, ledg_step=4.0e-8, gauss_step=2.0e-3, phi_t4_sha256=DT2_PHI_SHA)
    g["runs"]["G6_R1_v60"] = _to_g6(p["runs"]["R1_v60"])
    _assert_fixture(
        "20_g2_contraction_miss_p4", evaluate_m13_5(p, g), 4, VERDICT_P4,
        lambda r: any("g2:R2_late_err_vinit" in s for s in r["reasons"]["G2"]) and r["gates"]["G1"] and r["gates"]["G3"] and r["gates"]["G6"],
    )

    # 21. Clean P4: G2 relativistic E(v) dispersion miss (>= 0.5%) on R1 & R2 (G3 & G6 clean)
    p, g = make_clean_m13_5_fixture()
    p["runs"]["R1_v60"] = _make_synth_boost_run(100, 4.0, 8.0, 0.008, 0.60, 1.0, cfl=0.20, v_eff=0.5980, aspect_scale=1.0012, E0=14.54, E_scale=1.010, ledg_step=1.0e-5, gauss_step=6.0e-3)
    p["runs"]["R3_v60"] = _make_synth_boost_run(120, 4.8, 8.0, 0.008, 0.60, 1.0, cfl=0.20, v_eff=0.5981, aspect_scale=1.0011, E0=14.541, E_scale=1.010, ledg_step=1.0e-5, gauss_step=6.0e-3)
    p["runs"]["R2_v60"] = _make_synth_boost_run(120, 4.0, 8.0, dt_r2, 0.60, 1.0, cfl=0.20, v_eff=0.5990, aspect_scale=1.0005, E0=14.55, E_scale=1.008, ledg_step=2.0e-6, ledg_step_t4=1.5e-6, gauss_step=2.0e-3, phi_t4_sha256=REF_PHI_SHA)
    p["runs"]["R2_v60_dt2"] = _make_synth_boost_run(120, 4.0, 4.0, dt_dt2, 0.60, 1.0, cfl=0.10, v_eff=0.5990, aspect_scale=1.0005, E0=14.55, E_scale=1.008, ledg_step=4.0e-8, gauss_step=2.0e-3, phi_t4_sha256=DT2_PHI_SHA)
    p["runs"]["R1_v60_mag_drop"] = _make_synth_boost_run(100, 4.0, 8.0, 0.008, 0.60, 0.0, cfl=0.20, v_eff=0.5850, rperp_scale=1.080, rz_scale=1.020, E0=14.54, E_scale=1.010, ledg_step=1.2e-5, gauss_step=6.2e-3)
    p["runs"]["R1_v60_mag_flip"] = _make_synth_boost_run(100, 4.0, 8.0, 0.008, 0.60, -1.0, cfl=0.20, v_eff=0.5580, rperp_scale=1.135, rz_scale=1.045, E0=14.54, E_scale=1.010, ledg_step=2.0e-5, gauss_step=6.5e-3)
    g["runs"]["G6_R1_v60"] = _to_g6(p["runs"]["R1_v60"])
    g["runs"]["G6_R1_v60_mag_drop"] = _to_g6(p["runs"]["R1_v60_mag_drop"])
    g["runs"]["G6_R1_v60_mag_flip"] = _to_g6(p["runs"]["R1_v60_mag_flip"])
    _assert_fixture(
        "21_g2_dispersion_E_miss_p4", evaluate_m13_5(p, g), 4, VERDICT_P4,
        lambda r: _nonempty_reason_keys(r) == ["G2"] and any("g2:R2_E_disp" in s for s in r["reasons"]["G2"]),
    )

    # 22. Clean P4: G2 invariant mass M_inv miss (>= 0.5%) via Pz deficit
    p, g = make_clean_m13_5_fixture()
    p["runs"]["R1_v60"] = _make_synth_boost_run(100, 4.0, 8.0, 0.008, 0.60, 1.0, cfl=0.20, v_eff=0.5980, aspect_scale=1.0012, E0=14.54, E_scale=1.0010, Pz_scale=0.985, ledg_step=1.0e-5, gauss_step=6.0e-3)
    p["runs"]["R3_v60"] = _make_synth_boost_run(120, 4.8, 8.0, 0.008, 0.60, 1.0, cfl=0.20, v_eff=0.5981, aspect_scale=1.0011, E0=14.541, E_scale=1.0009, Pz_scale=0.985, ledg_step=1.0e-5, gauss_step=6.0e-3)
    p["runs"]["R2_v60"] = _make_synth_boost_run(120, 4.0, 8.0, dt_r2, 0.60, 1.0, cfl=0.20, v_eff=0.5990, aspect_scale=1.0005, E0=14.55, E_scale=1.0004, Pz_scale=0.985, ledg_step=2.0e-6, ledg_step_t4=1.5e-6, gauss_step=2.0e-3, phi_t4_sha256=REF_PHI_SHA)
    p["runs"]["R2_v60_dt2"] = _make_synth_boost_run(120, 4.0, 4.0, dt_dt2, 0.60, 1.0, cfl=0.10, v_eff=0.5990, aspect_scale=1.0005, E0=14.55, E_scale=1.0004, Pz_scale=0.985, ledg_step=4.0e-8, gauss_step=2.0e-3, phi_t4_sha256=DT2_PHI_SHA)
    g["runs"]["G6_R1_v60"] = _to_g6(p["runs"]["R1_v60"])
    _assert_fixture(
        "22_g2_Minv_miss_p4", evaluate_m13_5(p, g), 4, VERDICT_P4,
        lambda r: _nonempty_reason_keys(r) == ["G2"] and any("g2:R2_Minv_mean" in s for s in r["reasons"]["G2"]),
    )

    # 23. Clean P4: Single-grid physical miss (R1 misses E_disp 0.60%, R2 passes 0.40%, G3 & G6 clean)
    p, g = make_clean_m13_5_fixture()
    p["runs"]["R1_v60"] = _make_synth_boost_run(100, 4.0, 8.0, 0.008, 0.60, 1.0, cfl=0.20, v_eff=0.5980, aspect_scale=1.0012, E0=14.54, E_scale=1.0060, ledg_step=1.0e-5, gauss_step=6.0e-3)
    p["runs"]["R3_v60"] = _make_synth_boost_run(120, 4.8, 8.0, 0.008, 0.60, 1.0, cfl=0.20, v_eff=0.5981, aspect_scale=1.0011, E0=14.541, E_scale=1.0060, ledg_step=1.0e-5, gauss_step=6.0e-3)
    p["runs"]["R2_v60"] = _make_synth_boost_run(120, 4.0, 8.0, dt_r2, 0.60, 1.0, cfl=0.20, v_eff=0.5990, aspect_scale=1.0005, E0=14.55, E_scale=1.0040, ledg_step=2.0e-6, ledg_step_t4=1.5e-6, gauss_step=2.0e-3, phi_t4_sha256=REF_PHI_SHA)
    p["runs"]["R2_v60_dt2"] = _make_synth_boost_run(120, 4.0, 4.0, dt_dt2, 0.60, 1.0, cfl=0.10, v_eff=0.5990, aspect_scale=1.0005, E0=14.55, E_scale=1.0040, ledg_step=4.0e-8, gauss_step=2.0e-3, phi_t4_sha256=DT2_PHI_SHA)
    p["runs"]["R1_v60_mag_drop"] = _make_synth_boost_run(100, 4.0, 8.0, 0.008, 0.60, 0.0, cfl=0.20, v_eff=0.5850, rperp_scale=1.080, rz_scale=1.020, E0=14.54, E_scale=1.0060, ledg_step=1.2e-5, gauss_step=6.2e-3)
    p["runs"]["R1_v60_mag_flip"] = _make_synth_boost_run(100, 4.0, 8.0, 0.008, 0.60, -1.0, cfl=0.20, v_eff=0.5580, rperp_scale=1.135, rz_scale=1.045, E0=14.54, E_scale=1.0060, ledg_step=2.0e-5, gauss_step=6.5e-3)
    g["runs"]["G6_R1_v60"] = _to_g6(p["runs"]["R1_v60"])
    g["runs"]["G6_R1_v60_mag_drop"] = _to_g6(p["runs"]["R1_v60_mag_drop"])
    g["runs"]["G6_R1_v60_mag_flip"] = _to_g6(p["runs"]["R1_v60_mag_flip"])
    _assert_fixture(
        "23_single_grid_physical_miss_r1_only_p4", evaluate_m13_5(p, g), 4, VERDICT_P4,
        lambda r: (
            _nonempty_reason_keys(r) == ["G2"]
            and any("g2:R1_E_disp" in s for s in r["reasons"]["G2"])
            and not any("g2:R2_" in s for s in r["reasons"]["G2"])
        ),
    )

    # 24. Clean P4: G4 mag_drop fails to break covariance (primary & G6 agree)
    p, g = make_clean_m13_5_fixture()
    p["runs"]["R1_v60_mag_drop"] = _make_synth_boost_run(100, 4.0, 8.0, 0.008, 0.60, 0.0, cfl=0.20, v_eff=0.5980, rperp_scale=1.003, rz_scale=1.000, E0=14.54, E_scale=1.0010, ledg_step=1.2e-5, gauss_step=6.2e-3)
    g["runs"]["G6_R1_v60_mag_drop"] = _to_g6(p["runs"]["R1_v60_mag_drop"])
    _assert_fixture(
        "24_g4_mag_drop_no_breakdown_p4", evaluate_m13_5(p, g), 4, VERDICT_P4,
        lambda r: _nonempty_reason_keys(r) == ["G4_physical"] and any("g4:R1_mag_drop_err" in s for s in r["reasons"]["G4_physical"]),
    )

    # 25. Clean P4: G4 mag_flip fails transverse dominance |drp| > 2|drz| (primary & G6 agree)
    p, g = make_clean_m13_5_fixture()
    p["runs"]["R1_v60_mag_flip"] = _make_synth_boost_run(100, 4.0, 8.0, 0.008, 0.60, -1.0, cfl=0.20, v_eff=0.5580, rperp_scale=1.135, rz_scale=1.080, E0=14.54, E_scale=1.0010, ledg_step=2.0e-5, gauss_step=6.5e-3)
    g["runs"]["G6_R1_v60_mag_flip"] = _to_g6(p["runs"]["R1_v60_mag_flip"])
    _assert_fixture(
        "25_g4_mag_flip_weak_transverse_p4", evaluate_m13_5(p, g), 4, VERDICT_P4,
        lambda r: _nonempty_reason_keys(r) == ["G4_physical"] and any("g4:R1_mag_flip_trans_dom" in s for s in r["reasons"]["G4_physical"]),
    )

    # 26. Clean P4: G5 P273 UV suppression miss (|dc_gauss| >= 1e-15; per-level synced; primary & G6 agree)
    p, g = make_clean_m13_5_fixture()
    for obj in (p["p273"], g["p273_audit"]):
        obj["p282_slab_benchmark"]["dc_gaussian_per_level"] = [1.5e-15, 3e-16, 1.5e-16, 5e-17]
        obj["p282_slab_benchmark"]["dc_gaussian_tot"] = 2.0e-15
    _assert_fixture(
        "26_g5_p273_uv_suppression_miss_p4", evaluate_m13_5(p, g), 4, VERDICT_P4,
        lambda r: _nonempty_reason_keys(r) == ["G5_physical"] and r["reasons"]["G5_physical"] == ["p273:p282_dc_gauss>=1e-15"],
    )

    # 27. Clean P4: G5 P273 UV mutation non_bps_soft_mass_010L silent (|dc| <= 1e-8; primary & G6 agree)
    p, g = make_clean_m13_5_fixture()
    p["p273"]["mutations"]["non_bps_soft_mass_010L"] = 1e-12
    g["p273_audit"]["mutations"]["non_bps_soft_mass_010L"] = 1e-12
    _assert_fixture(
        "27_g5_p273_uv_mutation_silent_p4", evaluate_m13_5(p, g), 4, VERDICT_P4,
        lambda r: _nonempty_reason_keys(r) == ["G5_physical"] and any("mutation_failed_to_expose:non_bps_soft_mass_010L" in s for s in r["reasons"]["G5_physical"]),
    )

    # 28. G6 own native single-run integrity fail (G6 max_eta_step > 0.999) -> P2 G6 alone
    p, g = make_clean_m13_5_fixture()
    g["runs"]["G6_R1_v60"]["step_extrema"]["max_eta_step"] = 1.05
    _assert_fixture(
        "28_g6_native_eta_fail_p2", evaluate_m13_5(p, g), 2, VERDICT_P2,
        lambda r: _nonempty_reason_keys(r) == ["G6"] and any("g6_native:G6_R1_v60:eta_exceeds_0.999" in s for s in r["reasons"]["G6"]),
    )

    # 29. G6 equation_to_code numeric bound fails (iim_time_reversibility_err >= 1e-7) -> P2 G6 alone
    p, g = make_clean_m13_5_fixture()
    g["equation_to_code_audit"]["iim_time_reversibility_err"] = 2.0e-7
    _assert_fixture(
        "29_g6_e2c_numeric_fail_p2", evaluate_m13_5(p, g), 2, VERDICT_P2,
        lambda r: _nonempty_reason_keys(r) == ["G6"] and any("e2c_numeric_bound:iim_time_reversibility_err" in s for s in r["reasons"]["G6"]),
    )

    # 30. G6 quantitative contraction disagreement (> 0.5%) -> P2 G6 alone
    p, g = make_clean_m13_5_fixture()
    g["runs"]["G6_R1_v60"] = _make_synth_boost_run(100, 4.0, 8.0, DT_G6_REF, 0.60, 1.0, cfl=None, n_iter=G6_N_ITER_REF, v_eff=0.5980, aspect_scale=0.9945, E0=14.54, E_scale=1.0010, ledg_step=1.0e-5, gauss_step=6.0e-3)
    _assert_fixture(
        "30_g6_quant_contraction_disagree_p2", evaluate_m13_5(p, g), 2, VERDICT_P2,
        lambda r: _nonempty_reason_keys(r) == ["G6"] and any("g6_quant_aspect:R1_v60" in s for s in r["reasons"]["G6"]),
    )

    # 31. G6 straddles G2 late_err_vfit (< 0.5%) while within 0.5% quant tol -> P2 G6 alone
    p, g = make_clean_m13_5_fixture()
    p["runs"]["R1_v60"] = _make_synth_boost_run(100, 4.0, 8.0, 0.008, 0.60, 1.0, cfl=0.20, v_eff=0.5980, aspect_scale=0.9972, E0=14.54, E_scale=1.0010, ledg_step=1.0e-5, gauss_step=6.0e-3)
    p["runs"]["R3_v60"] = _make_synth_boost_run(120, 4.8, 8.0, 0.008, 0.60, 1.0, cfl=0.20, v_eff=0.5981, aspect_scale=0.9972, E0=14.541, E_scale=1.0009, ledg_step=1.0e-5, gauss_step=6.0e-3)
    g["runs"]["G6_R1_v60"] = _make_synth_boost_run(100, 4.0, 8.0, DT_G6_REF, 0.60, 1.0, cfl=None, n_iter=G6_N_ITER_REF, v_eff=0.5980, aspect_scale=0.9960, E0=14.54, E_scale=1.0010, ledg_step=1.0e-5, gauss_step=6.0e-3)
    _assert_fixture(
        "31_g6_straddle_g2_contraction_p2", evaluate_m13_5(p, g), 2, VERDICT_P2,
        lambda r: _nonempty_reason_keys(r) == ["G6"] and any("g6_straddle_g2:late_err_vfit" in s for s in r["reasons"]["G6"]),
    )

    # 32. G6 straddles G4 mag_drop transverse broadening (>= 1.5%) -> P2 G6
    p, g = make_clean_m13_5_fixture()
    p["runs"]["R1_v60_mag_drop"] = _make_synth_boost_run(100, 4.0, 8.0, 0.008, 0.60, 0.0, cfl=0.20, v_eff=0.5850, rperp_scale=1.016, rz_scale=0.995, E0=14.54, E_scale=1.0010, ledg_step=1.2e-5, gauss_step=6.2e-3)
    g["runs"]["G6_R1_v60_mag_drop"] = _make_synth_boost_run(100, 4.0, 8.0, DT_G6_REF, 0.60, 0.0, cfl=None, n_iter=G6_N_ITER_REF, v_eff=0.5850, rperp_scale=1.014, rz_scale=0.995, E0=14.54, E_scale=1.0010, ledg_step=1.2e-5, gauss_step=6.2e-3)
    _assert_fixture(
        "32_g6_straddle_g4_mag_drop_p2", evaluate_m13_5(p, g), 2, VERDICT_P2,
        lambda r: any("g6_straddle_g4:drop_drp" in s for s in r["reasons"]["G6"]),
    )

    # 33. G6 straddles G4 mag_flip transverse dominance (|drp| > 2|drz|) -> P2 G6
    p, g = make_clean_m13_5_fixture()
    p["runs"]["R1_v60_mag_flip"] = _make_synth_boost_run(100, 4.0, 8.0, 0.008, 0.60, -1.0, cfl=0.20, v_eff=0.5580, rperp_scale=1.135, rz_scale=1.066, E0=14.54, E_scale=1.0010, ledg_step=2.0e-5, gauss_step=6.5e-3)
    g["runs"]["G6_R1_v60_mag_flip"] = _make_synth_boost_run(100, 4.0, 8.0, DT_G6_REF, 0.60, -1.0, cfl=None, n_iter=G6_N_ITER_REF, v_eff=0.5580, rperp_scale=1.135, rz_scale=1.069, E0=14.54, E_scale=1.0010, ledg_step=2.0e-5, gauss_step=6.5e-3)
    _assert_fixture(
        "33_g6_straddle_g4_mag_flip_p2", evaluate_m13_5(p, g), 2, VERDICT_P2,
        lambda r: _nonempty_reason_keys(r) == ["G6"] and any("g6_straddle_g4:flip_trans_dom" in s for s in r["reasons"]["G6"]),
    )

    # 34. G6 P273 straddles |dc_gauss| < 1e-15 while within 1% quant tol -> P2 G6
    p, g = make_clean_m13_5_fixture()
    p["p273"]["p282_slab_benchmark"]["dc_gaussian_per_level"] = [0.996e-15, 0.0, 0.0, 0.0]
    p["p273"]["p282_slab_benchmark"]["dc_gaussian_tot"] = 0.996e-15
    g["p273_audit"]["p282_slab_benchmark"]["dc_gaussian_per_level"] = [1.004e-15, 0.0, 0.0, 0.0]
    g["p273_audit"]["p282_slab_benchmark"]["dc_gaussian_tot"] = 1.004e-15
    _assert_fixture(
        "34_g6_straddle_g5_p273_p2", evaluate_m13_5(p, g), 2, VERDICT_P2,
        lambda r: _nonempty_reason_keys(r) == ["G6"] and r["reasons"]["G6"] == ["g6_straddle_g5:p282_dc_gauss"],
    )

    # 35. Anti-tamper: cached rz_over_rperp altered AND step_extrema < snapshot -> P2 G6
    p, g = make_clean_m13_5_fixture()
    p["runs"]["R2_v60"]["series"][20]["rz_over_rperp"] += 1e-4
    p["runs"]["R2_v60"]["step_extrema"]["max_pre_norm_step"] = 5e-8
    _assert_fixture(
        "35_stale_rz_over_rperp_and_extrema_below_p2", evaluate_m13_5(p, g), 2, VERDICT_P2,
        lambda r: (
            _nonempty_reason_keys(r) == ["G6"]
            and any("rz_over_rperp_tamper" in s for s in r["reasons"]["G6"])
            and any("step_extrema_below_snapshot" in s for s in r["reasons"]["G6"])
        ),
    )

    # 36. Receipt missing bytes, bad SHA, missing file, bad archive_commit, mismatched solver_pin -> P2
    p, g = make_clean_m13_5_fixture()
    pb = strict_json_dumps(p).encode("utf-8")
    gb = strict_json_dumps(g).encode("utf-8")
    with tempfile.TemporaryDirectory() as td:
        bad_rcpt = {
            "archive_commit": "5f40992",
            "solver_pin": "9" * 40,
            "files": {"m13_5_primary.json": {"sha256": "0" * 64}},
        }
        ok_r, r_errs = verify_receipt(
            Path(td), bad_rcpt,
            loaded_bytes={"m13_5_primary.json": pb, "m13_5_g6.json": gb},
            expected_pin=SYNTH_PIN,
        )
    res_36 = evaluate_m13_5(p, g, receipt_errors=r_errs)
    _assert_fixture(
        "36_receipt_bad_bytes_sha_entry_commit_pin_p2", res_36, 2, VERDICT_P2,
        lambda r: (
            not ok_r
            and "receipt_invalid_40hex_archive_commit" in r["reasons"]["G6"]
            and any("receipt_solver_pin_mismatch" in s for s in r["reasons"]["G6"])
            and "receipt_missing_entry:m13_5_g6.json" in r["reasons"]["G6"]
            and "receipt_sha256_mismatch:m13_5_primary.json" in r["reasons"]["G6"]
            and "receipt_bytes_mismatch:m13_5_primary.json" in r["reasons"]["G6"]
        ),
    )

    # 37. Simultaneous P1 + bad receipt + bad summary -> P1 WINS!
    p, g = make_clean_m13_5_fixture()
    p["runs"]["R2_v60"]["step_extrema"]["max_eta_step"] = 1.25
    res_37 = evaluate_m13_5(
        p, g,
        summary={"verdict": "TAMPERED"},
        receipt_errors=["receipt_sha256_mismatch:m13_5_primary.json"],
        summary_checked=True,
    )
    _assert_fixture(
        "37_simultaneous_p1_and_bad_receipt_p1_wins", res_37, 1, VERDICT_P1,
        lambda r: any("eta_exceeds_0.999" in s for s in r["reasons"]["G1"]) and len(r["reasons"]["G6"]) > 0,
    )

    # 38. Tampered summary + null summary guard -> P2
    p, g = make_clean_m13_5_fixture()
    base_38 = evaluate_m13_5(p, g)
    bad_sum = copy.deepcopy(base_38)
    bad_sum["gates"]["G2"] = False
    bad_sum["scalars"]["R2"]["late_aspect"] += 1e-4
    res_38a = evaluate_m13_5(p, g, summary=bad_sum, summary_checked=True)
    res_38b = evaluate_m13_5(p, g, summary=None, summary_checked=True)
    _assert_fixture(
        "38_summary_mismatch_and_null_guard_p2", res_38a, 2, VERDICT_P2,
        lambda r: (
            "summary_gates_mismatch" in r["reasons"]["summary_mismatches"]
            and any("summary_scalar_value:scalars.R2.late_aspect" in s for s in r["reasons"]["summary_mismatches"])
            and res_38b["priority"] == 2
            and "summary_not_dict" in res_38b["reasons"]["summary_mismatches"]
        ),
    )

    # 39. CLI omits --receipt-json, --expected-pin, and --summary-json -> P2!
    p, g = make_clean_m13_5_fixture()
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        (tdp / "m13_5_primary.json").write_text(strict_json_dumps(p), encoding="utf-8")
        (tdp / "m13_5_g6.json").write_text(strict_json_dumps(g), encoding="utf-8")
        buf = io.StringIO()
        with redirect_stdout(buf):
            main(["--data-dir", str(tdp), "--json"])
        res_39 = strict_json_loads(buf.getvalue())
    _assert_fixture(
        "39_cli_omitted_receipt_pin_and_summary_p2", res_39, 2, VERDICT_P2,
        lambda r: (
            "receipt_json_not_provided" in r["reasons"]["G6"]
            and "expected_pin_not_provided_or_invalid" in r["reasons"]["G6"]
            and "summary_json_not_provided" in r["reasons"]["summary_mismatches"]
        ),
    )

    # 40. Malformed JSON '{' handled cleanly without traceback + RFC-8259 rejects NaN/Inf
    nan_rej, inf_rej = False, False
    try:
        strict_json_loads('{"x": NaN}')
    except ValueError:
        nan_rej = True
    try:
        strict_json_loads('{"x": Infinity}')
    except ValueError:
        inf_rej = True
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        (tdp / "m13_5_primary.json").write_text("{", encoding="utf-8")
        (tdp / "m13_5_g6.json").write_text("null", encoding="utf-8")
        (tdp / "bad_receipt.json").write_text("{", encoding="utf-8")
        (tdp / "bad_summary.json").write_text("null", encoding="utf-8")
        buf = io.StringIO()
        with redirect_stdout(buf):
            main([
                "--data-dir", str(tdp),
                "--receipt-json", str(tdp / "bad_receipt.json"),
                "--expected-pin", SYNTH_PIN,
                "--summary-json", str(tdp / "bad_summary.json"),
                "--json",
            ])
        res_40 = strict_json_loads(buf.getvalue())
    _assert_fixture(
        "40_malformed_json_and_nan_rejection_p1", res_40, 1, VERDICT_P1,
        lambda r: nan_rej and inf_rej and any("primary:missing_or_not_dict" in s for s in r["reasons"]["G1"]),
    )

    # --- NEW MARVIN D17 PRE-AUDIT FIXTURES (41-55: entry_1361-1365) ---

    # 41. entry_1361: --primary-json / --g6-json substitution bypass caught by single-read byte binding!
    p, g = make_clean_m13_5_fixture()
    p_forged = copy.deepcopy(p)
    p_forged["runs"]["R2_v60"]["step_extrema"]["max_eta_step"] = 0.50
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        pb = strict_json_dumps(p).encode("utf-8")
        gb = strict_json_dumps(g).encode("utf-8")
        (tdp / "m13_5_primary.json").write_bytes(pb)
        (tdp / "m13_5_g6.json").write_bytes(gb)
        forged_p = tdp / "forged_primary.json"
        forged_p.write_text(strict_json_dumps(p_forged), encoding="utf-8")
        rcpt_p = tdp / "receipt.json"
        rcpt_p.write_text(strict_json_dumps(_make_receipt(pb, gb)), encoding="utf-8")
        sum_p = tdp / "summary.json"
        buf_w = io.StringIO()
        with redirect_stdout(buf_w):
            main(["--data-dir", str(tdp), "--receipt-json", str(rcpt_p), "--expected-pin", SYNTH_PIN, "--write-summary", str(sum_p), "--json"])
        buf_atk = io.StringIO()
        with redirect_stdout(buf_atk):
            main([
                "--data-dir", str(tdp), "--primary-json", str(forged_p),
                "--receipt-json", str(rcpt_p), "--expected-pin", SYNTH_PIN,
                "--summary-json", str(sum_p), "--json",
            ])
        res_41 = strict_json_loads(buf_atk.getvalue())
    _assert_fixture(
        "41_primary_json_substitution_bypass_caught_p2", res_41, 2, VERDICT_P2,
        lambda r: "receipt_sha256_mismatch:m13_5_primary.json" in r["reasons"]["G6"],
    )

    # 42. entry_1361: Wrong --expected-pin against valid 40-hex receipt -> P2
    p, g = make_clean_m13_5_fixture()
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        pb = strict_json_dumps(p).encode("utf-8")
        gb = strict_json_dumps(g).encode("utf-8")
        (tdp / "m13_5_primary.json").write_bytes(pb)
        (tdp / "m13_5_g6.json").write_bytes(gb)
        rcpt_p = tdp / "receipt.json"
        rcpt_p.write_text(strict_json_dumps(_make_receipt(pb, gb)), encoding="utf-8")
        buf = io.StringIO()
        with redirect_stdout(buf):
            main([
                "--data-dir", str(tdp), "--receipt-json", str(rcpt_p),
                "--expected-pin", "f" * 40, "--write-summary", str(tdp / "s.json"), "--json",
            ])
        res_42 = strict_json_loads(buf.getvalue())
    _assert_fixture(
        "42_wrong_expected_pin_fails_p2", res_42, 2, VERDICT_P2,
        lambda r: any("receipt_solver_pin_mismatch" in s for s in r["reasons"]["G6"]),
    )

    # 43. entry_1361: Scale-aware summary rejects p282_dc_gauss = 1.001e-15 vs 5.66e-18 (no 1e-15 floor!)
    p, g = make_clean_m13_5_fixture()
    base_43 = evaluate_m13_5(p, g)
    tampered_43 = copy.deepcopy(base_43)
    tampered_43["scalars"]["p273"]["p282_dc_gauss"] = 1.001e-15
    res_43 = evaluate_m13_5(p, g, summary=tampered_43, summary_checked=True)
    _assert_fixture(
        "43_scale_aware_summary_catches_1e15_p273_p2", res_43, 2, VERDICT_P2,
        lambda r: any("summary_scalar_value:scalars.p273.p282_dc_gauss" in s for s in r["reasons"]["summary_mismatches"]),
    )

    # 44. entry_1362: Superluminal v_fit = 1.1 on G4 control NEVER credited as G4 pass & JSON-safe!
    p, g = make_clean_m13_5_fixture()
    p["runs"]["R1_v60_mag_drop"] = _make_synth_boost_run(100, 4.0, 8.0, 0.008, 0.60, 0.0, cfl=0.20, v_eff=1.10, rperp_scale=1.080, rz_scale=1.020, E0=14.54, E_scale=1.0010, ledg_step=1.2e-5, gauss_step=6.2e-3)
    g["runs"]["G6_R1_v60_mag_drop"] = _to_g6(p["runs"]["R1_v60_mag_drop"])
    res_44 = evaluate_m13_5(p, g)
    _ = strict_json_dumps(res_44)  # Must serialize cleanly without ValueError (no inf/nan!)
    _assert_fixture(
        "44_superluminal_vfit_on_control_fails_g4_safe_json", res_44, 4, VERDICT_P4,
        lambda r: (
            any("v_fit_superluminal_on_control:mag_drop" in s for s in r["reasons"]["G4_physical"])
            and r["scalars"]["G4_R1"]["drop_err_vfit"] is None
        ),
    )

    # 45. entry_1362: Superluminal v_fit = 1.1 on physical arm routes cleanly to P4 with JSON-safe null!
    p, g = make_clean_m13_5_fixture()
    p["runs"]["R1_v60"] = _make_synth_boost_run(100, 4.0, 8.0, 0.008, 0.60, 1.0, cfl=0.20, v_eff=1.12, aspect_scale=1.0012, E0=14.54, E_scale=1.0010, ledg_step=1.0e-5, gauss_step=6.0e-3)
    p["runs"]["R3_v60"] = _make_synth_boost_run(120, 4.8, 8.0, 0.008, 0.60, 1.0, cfl=0.20, v_eff=1.12, aspect_scale=1.0011, E0=14.541, E_scale=1.0009, ledg_step=1.0e-5, gauss_step=6.0e-3)
    p["runs"]["R2_v60"] = _make_synth_boost_run(120, 4.0, 8.0, dt_r2, 0.60, 1.0, cfl=0.20, v_eff=1.10, aspect_scale=1.0005, E0=14.55, E_scale=1.0004, ledg_step=2.0e-6, ledg_step_t4=1.5e-6, gauss_step=2.0e-3, phi_t4_sha256=REF_PHI_SHA)
    p["runs"]["R2_v60_dt2"] = _make_synth_boost_run(120, 4.0, 4.0, dt_dt2, 0.60, 1.0, cfl=0.10, v_eff=1.10, aspect_scale=1.0005, E0=14.55, E_scale=1.0004, ledg_step=4.0e-8, gauss_step=2.0e-3, phi_t4_sha256=DT2_PHI_SHA)
    g["runs"]["G6_R1_v60"] = _to_g6(p["runs"]["R1_v60"])
    res_45 = evaluate_m13_5(p, g)
    _ = strict_json_dumps(res_45)
    _assert_fixture(
        "45_superluminal_vfit_on_physical_p4_safe_json", res_45, 4, VERDICT_P4,
        lambda r: (
            any("g2:R2_v_fit_not_subluminal" in s for s in r["reasons"]["G2"])
            and r["scalars"]["R2"]["late_err_vfit"] is None
        ),
    )

    # 46. entry_1362: Out-of-domain z_cm_per (> L/2) rejected -> P1 G1
    p, g = make_clean_m13_5_fixture()
    p["runs"]["R2_v60"]["series"][5]["z_cm_per"] = 25.0
    _assert_fixture(
        "46_z_cm_per_out_of_domain_p1", evaluate_m13_5(p, g), 1, VERDICT_P1,
        lambda r: any("z_cm_per_out_of_domain" in s for s in r["reasons"]["G1"]),
    )

    # 47. entry_1362: R1/R2 rest drift reports BOTH R1_v00 and R2_v00 speeds
    p, g = make_clean_m13_5_fixture()
    p["runs"]["R2_v00"] = _make_synth_boost_run(120, 4.0, 8.0, dt_r2, 0.00, 1.0, cfl=0.20, v_eff=2.5e-5, E0=14.55, ledg_step=5e-7, gauss_step=5e-4)
    _assert_fixture(
        "47_rest_drift_reports_both_R1_and_R2_p4", evaluate_m13_5(p, g), 4, VERDICT_P4,
        lambda r: any("R1=" in s and "R2=" in s for s in r["reasons"]["G2"]),
    )

    # 48. entry_1362: Wrong dt / cfl / t_matched / ref_arm="R2_v70" / calibration mode rejected -> P1
    p, g = make_clean_m13_5_fixture()
    p["mode"] = "calibration"
    p["runs"]["R2_v60_dt2"]["summary"]["dt"] = 0.005
    p["runs"]["R2_v60_dt2"]["summary"]["cfl"] = 0.20
    p["dt2_comparison"]["t_matched"] = 2.0
    p["dt2_comparison"]["ref_arm"] = "R2_v70"
    _assert_fixture(
        "48_bad_mode_dt_cfl_tmatched_R2_v70_p1", evaluate_m13_5(p, g), 1, VERDICT_P1,
        lambda r: (
            any("mode_not_registered" in s for s in r["reasons"]["G1"])
            and any("R2_v60_dt2:dt_mismatch" in s for s in r["reasons"]["G1"])
            and any("R2_v60_dt2:cfl_mismatch" in s for s in r["reasons"]["G1"])
        ),
    )

    # 49. entry_1363: Duplicate JSON keys rejected cleanly without traceback
    dup_rejected = False
    try:
        strict_json_loads('{"a": 1, "a": 2}')
    except ValueError as exc:
        dup_rejected = "duplicate_json_key:a" in str(exc)
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        (tdp / "m13_5_primary.json").write_text('{"mode": "registered", "mode": "calibration"}', encoding="utf-8")
        (tdp / "m13_5_g6.json").write_text("{}", encoding="utf-8")
        buf = io.StringIO()
        with redirect_stdout(buf):
            main(["--data-dir", str(tdp), "--json"])
        res_49 = strict_json_loads(buf.getvalue())
    _assert_fixture(
        "49_duplicate_json_keys_rejected_p1", res_49, 1, VERDICT_P1,
        lambda r: dup_rejected and any("primary:missing_or_not_dict" in s for s in r["reasons"]["G1"]),
    )

    # 50. entry_1363: Missing primary runs NEVER leave G2/G3/G4 reported as True!
    p, g = make_clean_m13_5_fixture()
    p["runs"].pop("R1_v60")
    _assert_fixture(
        "50_missing_primary_sets_G2_G3_G4_false_p1", evaluate_m13_5(p, g), 1, VERDICT_P1,
        lambda r: (not r["gates"]["G1"]) and (not r["gates"]["G2"]) and (not r["gates"]["G3"]) and (not r["gates"]["G4"]),
    )

    # 51. entry_1364: P273 mutated M_mess_w = 1.0 (with untouched totals) fails P1 G5_integrity!
    p, g = make_clean_m13_5_fixture()
    p["p273"]["p282_slab_benchmark"]["M_mess_w"] = 1.0
    _assert_fixture(
        "51_p273_M_mess_w_tamper_fails_p1", evaluate_m13_5(p, g), 1, VERDICT_P1,
        lambda r: any("p273:p282_M_mess_w_mismatch" in s for s in r["reasons"]["G5_integrity"]),
    )

    # 52. entry_1364: P273 mutated m_soft_over_Lambda = 0.0 (with untouched totals) fails P1 G5_integrity!
    p, g = make_clean_m13_5_fixture()
    p["p273"]["p282_slab_benchmark"]["m_soft_over_Lambda"] = 0.0
    _assert_fixture(
        "52_p273_m_soft_zero_tamper_fails_p1", evaluate_m13_5(p, g), 1, VERDICT_P1,
        lambda r: any("p273:p282_m_soft_formula_mismatch" in s for s in r["reasons"]["G5_integrity"]),
    )

    # 53. entry_1364: P273 per-level sum disagrees with dc_gaussian_tot -> fails P1 G5_integrity!
    p, g = make_clean_m13_5_fixture()
    p["p273"]["p282_slab_benchmark"]["dc_gaussian_per_level"][0] *= 2.0
    _assert_fixture(
        "53_p273_per_level_sum_mismatch_p1", evaluate_m13_5(p, g), 1, VERDICT_P1,
        lambda r: any("p273:p282_dc_gaussian_sum_mismatch" in s for s in r["reasons"]["G5_integrity"]),
    )

    # 54. entry_1365: G6 cuda_vs_python_rhs_rel_err = null (NumPy fallback) rejected -> P2 G6!
    p, g = make_clean_m13_5_fixture()
    g["equation_to_code_audit"]["cuda_checked"] = False
    g["equation_to_code_audit"]["cuda_vs_python_rhs_rel_err"] = None
    _assert_fixture(
        "54_g6_cuda_null_fallback_rejected_p2", evaluate_m13_5(p, g), 2, VERDICT_P2,
        lambda r: (
            _nonempty_reason_keys(r) == ["G6"]
            and "g6:e2c_cuda_not_checked" in r["reasons"]["G6"]
            and any("cuda_vs_python_rhs_rel_err(None)" in s for s in r["reasons"]["G6"])
        ),
    )

    # 55. entry_1362/1365: G6 wrong n_iter != 4 or wrong dt != 0.005 rejected -> P2 G6!
    p, g = make_clean_m13_5_fixture()
    g["equation_to_code_audit"]["iim_n_iter"] = 6
    g["runs"]["G6_R1_v60"]["summary"]["dt"] = 0.010
    _assert_fixture(
        "55_g6_wrong_n_iter_or_dt_rejected_p2", evaluate_m13_5(p, g), 2, VERDICT_P2,
        lambda r: (
            _nonempty_reason_keys(r) == ["G6"]
            and any("e2c_iim_n_iter" in s for s in r["reasons"]["G6"])
            and any("G6_R1_v60:dt_mismatch" in s for s in r["reasons"]["G6"])
        ),
    )

    # --- MARVIN FINAL GO FIXTURES (56-61: entry_1370 & entry_1372) ---

    # 56. entry_1370: Numerical failure demoted to aborted_attempts (primary -> P1, G6 -> P2)
    p, g = make_clean_m13_5_fixture()
    p["aborted_attempts"] = {"R2_v60": [{"summary": {"complete": False, "nonfinite_at": 1.2}}]}
    _assert_fixture(
        "56_primary_aborted_numerical_failure_p1", evaluate_m13_5(p, g), 1, VERDICT_P1,
        lambda r: _nonempty_reason_keys(r) == ["G1"] and any("primary:aborted_attempts_numerical_or_unverified:R2_v60" in s for s in r["reasons"]["G1"]),
    )

    # 57. entry_1370: Numerical failure demoted to G6 aborted_attempts -> P2 (and valid hw recovery stays P3!)
    p, g = make_clean_m13_5_fixture()
    p["aborted_attempts"] = {"R2_v60": [{"summary": {"hardware_interruption_recovery": True, "nonfinite_at": None}}]}
    g["aborted_attempts"] = {"G6_R1_v60": [{"summary": {"complete": False, "nonfinite_at": 0.4}}]}
    _assert_fixture(
        "57_g6_aborted_numerical_and_valid_hw_ok_p2", evaluate_m13_5(p, g), 2, VERDICT_P2,
        lambda r: _nonempty_reason_keys(r) == ["G6"] and any("g6:aborted_attempts_numerical_or_unverified:G6_R1_v60" in s for s in r["reasons"]["G6"]),
    )

    # 58. entry_1370: Earlier-timestamped supplemental_repeats entry (Jan 1 behind Jan 2 scored -> P1/P2)
    p, g = make_clean_m13_5_fixture()
    p["runs"]["R2_v60"]["summary"]["launch_utc"] = "2026-01-02T00:00:00Z"
    p["supplemental_repeats"] = {"R2_v60": [{"summary": {"launch_utc": "2026-01-01T00:00:00Z"}}]}
    g["runs"]["G6_R1_v60"]["summary"]["launch_utc"] = "2026-01-02T00:00:00Z"
    g["supplemental_repeats"] = {"G6_R1_v60": [{"summary": {"launch_utc": "2026-01-01T00:00:00Z"}}]}
    res_58p = evaluate_m13_5(p, g)
    p2, g2 = make_clean_m13_5_fixture()
    g2["runs"]["G6_R1_v60"]["summary"]["launch_utc"] = "2026-01-02T00:00:00Z"
    g2["supplemental_repeats"] = {"G6_R1_v60": [{"summary": {"launch_utc": "2026-01-01T00:00:00Z"}}]}
    res_58g = evaluate_m13_5(p2, g2)
    _assert_fixture(
        "58_earlier_supplemental_repeat_fails_p1_and_p2", res_58p, 1, VERDICT_P1,
        lambda r: (
            any("primary:supplemental_repeat_not_after_scored:R2_v60" in s for s in r["reasons"]["G1"])
            and res_58g["priority"] == 2
            and any("g6:supplemental_repeat_not_after_scored:G6_R1_v60" in s for s in res_58g["reasons"]["G6"])
        ),
    )

    # 59. entry_1370/1372: Deleted launch_utc / attempt_id on scored run -> P1 (primary) / P2 (G6)
    p, g = make_clean_m13_5_fixture()
    p["runs"]["R2_v60"]["summary"].pop("launch_utc", None)
    p["runs"]["R2_v60"]["summary"]["attempt_id"] = ""
    res_59p = evaluate_m13_5(p, g)
    p2, g2 = make_clean_m13_5_fixture()
    g2["runs"]["G6_R1_v60"]["summary"].pop("launch_utc", None)
    g2["runs"]["G6_R1_v60"]["summary"].pop("attempt_id", None)
    res_59g = evaluate_m13_5(p2, g2)
    _assert_fixture(
        "59_missing_launch_utc_or_attempt_id_p1_and_p2", res_59p, 1, VERDICT_P1,
        lambda r: (
            any("R2_v60:invalid_or_missing_launch_utc" in s for s in r["reasons"]["G1"])
            and any("R2_v60:invalid_or_missing_attempt_id" in s for s in r["reasons"]["G1"])
            and res_59g["priority"] == 2
            and any("G6_R1_v60:invalid_or_missing_launch_utc" in s for s in res_59g["reasons"]["G6"])
            and any("G6_R1_v60:invalid_or_missing_attempt_id" in s for s in res_59g["reasons"]["G6"])
        ),
    )

    # 60. entry_1372 (1): dt2_comparison.dt2_phi_t4_sha256 mismatch with runs["R2_v60_dt2"]["phi_t4_sha256"] -> P1
    p, g = make_clean_m13_5_fixture()
    p["dt2_comparison"]["dt2_phi_t4_sha256"] = "d" * 64
    _assert_fixture(
        "60_dt2_phi_t4_sha256_cross_check_mismatch_p1", evaluate_m13_5(p, g), 1, VERDICT_P1,
        lambda r: _nonempty_reason_keys(r) == ["G1"] and r["reasons"]["G1"] == ["dt2:dt2_phi_t4_sha256_mismatch"],
    )

    # 61. entry_1372 (2): d_over_w = -300 in evaluate_p273 routes cleanly to P1 (ZERO OverflowError!)
    p, g = make_clean_m13_5_fixture()
    p["p273"]["p282_slab_benchmark"]["d_over_w"] = -300.0
    _assert_fixture(
        "61_p273_d_over_w_neg300_no_overflow_error_p1", evaluate_m13_5(p, g), 1, VERDICT_P1,
        lambda r: _nonempty_reason_keys(r) == ["G5_integrity"] and any("p273:p282_d_over_w_mismatch" in s for s in r["reasons"]["G5_integrity"]),
    )

    print(f"\nM13.5 TARGETED FIXTURE SUITE: {passed}/{total} PASS")
    return 0 if passed == total else 1


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Hardened standalone raw-series replay for OpenWave M13.5 (Held-Out v = 0.60, Row 21)."
    )
    ap.add_argument("--run-fixtures", "--test-fixtures", dest="run_fixtures", action="store_true")
    ap.add_argument("--data-dir", type=Path, help="Archive directory containing m13_5_primary.json[.gz] and m13_5_g6.json[.gz].")
    ap.add_argument("--primary-json", type=Path, help="Explicit path to m13_5_primary.json[.gz] (bound directly to receipt slot).")
    ap.add_argument("--g6-json", type=Path, help="Explicit path to m13_5_g6.json[.gz] (bound directly to receipt slot).")
    ap.add_argument("--receipt-json", type=Path, help="Required receipt JSON verifying SHA-256, decompressed bytes, archive_commit & solver_pin.")
    ap.add_argument("--expected-pin", type=str, help="Required 40-hex solver_pin SHA anchored to openwave-m13-5-pin-v3.")
    ap.add_argument("--summary-json", type=Path, help="Summary JSON to cross-check against recomputed verdicts, gates, reasons, binding & scalars.")
    ap.add_argument("--write-summary", type=Path, help="Write recomputed summary JSON to this path.")
    ap.add_argument("--json", action="store_true", help="Print full JSON verdict payload to stdout.")
    args = ap.parse_args(argv)

    if args.run_fixtures:
        return run_fixtures()

    if args.data_dir is None and (args.primary_json is None or args.g6_json is None):
        ap.error("Provide --data-dir <dir> (or both --primary-json and --g6-json), or --run-fixtures.")

    prim_path = args.primary_json if args.primary_json is not None else (args.data_dir / "m13_5_primary.json")
    g6_path = args.g6_json if args.g6_json is not None else (args.data_dir / "m13_5_g6.json")
    ddir = args.data_dir if args.data_dir is not None else prim_path.parent

    # Single-read: parse once and bind the exact parsed decompressed bytes to receipt & summary
    prim, prim_bytes, _ = safe_load_json_with_bytes(prim_path)
    g6, g6_bytes, _ = safe_load_json_with_bytes(g6_path)
    loaded_bytes = {
        "m13_5_primary.json": prim_bytes,
        "m13_5_g6.json": g6_bytes,
    }

    receipt_errs: list[str] = []
    if args.receipt_json is not None:
        rec_obj, _, rec_err = safe_load_json_with_bytes(args.receipt_json)
        if rec_err is not None:
            receipt_errs.append(f"receipt_load_failed:{rec_err}")
            if not (isinstance(args.expected_pin, str) and HEX40_RE.match(args.expected_pin)):
                receipt_errs.append("expected_pin_not_provided_or_invalid")
        else:
            _, r_errs = verify_receipt(
                ddir, rec_obj,
                loaded_bytes=loaded_bytes,
                expected_pin=args.expected_pin,
            )
            receipt_errs.extend(r_errs)
    else:
        receipt_errs.append("receipt_json_not_provided")
        if not (isinstance(args.expected_pin, str) and HEX40_RE.match(args.expected_pin)):
            receipt_errs.append("expected_pin_not_provided_or_invalid")

    archive_binding = {
        "solver_pin": args.expected_pin if (isinstance(args.expected_pin, str) and HEX40_RE.match(args.expected_pin)) else None,
        "files_sha256": {
            "m13_5_primary.json": hashlib.sha256(prim_bytes).hexdigest() if prim_bytes is not None else None,
            "m13_5_g6.json": hashlib.sha256(g6_bytes).hexdigest() if g6_bytes is not None else None,
        },
    }

    summary = None
    summary_load_err = None
    summary_checked = False
    if args.summary_json is not None:
        summary, _, summary_load_err = safe_load_json_with_bytes(args.summary_json)
        summary_checked = True
    elif args.write_summary is None:
        summary_load_err = "summary_json_not_provided"
        summary_checked = True
    else:
        print("Notice: --summary-json omitted while generating summary via --write-summary.", file=sys.stderr)

    res = evaluate_m13_5(
        prim, g6,
        summary=summary,
        receipt_errors=receipt_errs,
        summary_load_error=summary_load_err,
        summary_checked=summary_checked,
        archive_binding=archive_binding,
    )

    if args.write_summary is not None:
        args.write_summary.parent.mkdir(parents=True, exist_ok=True)
        args.write_summary.write_text(strict_json_dumps(res) + "\n", encoding="utf-8")

    if args.json:
        print(strict_json_dumps(res))
    else:
        print(f"Verdict (Priority {res['priority']}): {res['verdict']}")
        print(f"Gates: {res['gates']}")
        for k, v in res["reasons"].items():
            if v:
                print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
