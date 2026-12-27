#!/usr/bin/env python3
"""
M13.4b Hardened Raw-Series Replay Verifier & Exposing Mutation Suite.

Standalone verifier (Python 3 stdlib + NumPy only; single-thread BLAS pinned;
zero repo-internal imports; strict RFC-8259 JSON parsing rejecting NaN/Inf).

Implements verbatim the frozen pre-registration m13_4b_task_details.md
(commit 5472ce10, settling all #845 review items & § 8 clarifications):
  - Exact 12-run roster with R2/dt2 dual-shell balance < 3e-3 (5e-3 elsewhere)
  - Evolution projection work: R1->R2 & R1->R2_y reported only; R2->dt2 on [0,5]
    gated non-increasing OR both < 1e-6
  - G2 half-ball Omega_L charge-flux balance <= 0.02 (P1); post-fade-only gating
    of z=0 half-degree cut (failed fade never routes z=0 cut to P1)
  - G3 matched dt=0.005 (N_w=1601) on primary & G6; two-part non-tautological
    Parseval (< 1e-10 resolved, < 1e-3 total closure); single-component h_ell^(1)
    cross-spectrum; sequential unwrap from k_min = min{k: omega_k > M_c} with
    |step| < 0.75*pi; interior centered (tau_g, sigma_tau) identical on primary
    & G6; exact 32-pt Gauss-Legendre spherical-Hankel Wronskian phase inversion
  - G4 A_far & C_rebound R1/R2 event-status agreement (P1); R2->dt2 unwinding
    compared only when t_ann_R2 <= 4.25; high-k R1->R2 non-growing OR both < 1e-4
  - G5 d_late > d(0) + 0.10 alongside d_late - d_min >= 0.40
  - Strict 5-branch IF / ELSE IF verdict precedence:
    P1 -> P2 -> P3 -> P4a (CONTROL CONTRAST NOT ESTABLISHED) -> P4b (HONEST NEGATIVE)
"""
from __future__ import annotations

import os

# Pin single-thread BLAS strictly before importing NumPy.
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
import sys
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Frozen P282 & M13.4b Specification Constants (commit 5472ce10)
# ---------------------------------------------------------------------------
SCHEMA_VERSION = "m13_4b_v2"

F_PI_OVER_MU = 0.223595
M_PI_OVER_MU = 0.337740
M_PI_FPI = M_PI_OVER_MU / F_PI_OVER_MU  # 1.510498893... (~1.5105)
M1_VEC_FPI_REF = 8.3903
Y_CIGAR = 1.153731

R1_SHELL_FPI = 1.50
R2_SHELL_FPI = 1.90
DR_SHELL_FPI = R2_SHELL_FPI - R1_SHELL_FPI  # 0.40

DT_REC_FPI = 0.05
KK_T_START_FPI = 1.50
KK_T_END_FPI = 9.50
KK_DT_FPI = 0.005
KK_NW = 1601  # round((9.50 - 1.50) / 0.005) + 1
G6_NATIVE_DT_FPI = 0.0025

V_SINGLE = 0.25
EQ_EPS = 1e-14  # Absorbs IEEE-754 decimal ULP drift (e.g. 0.80 - 0.75) on inclusive bounds

VERDICT_P1 = "INCONCLUSIVE — NUMERICS"
VERDICT_P2 = "AUDIT CONFLICT — UNRESOLVED"
VERDICT_P3 = "ANNIHILATION TO RADIATION ON 5D PARENT P282"
VERDICT_P4A = "CONTROL CONTRAST NOT ESTABLISHED"
VERDICT_P4B = "HONEST NEGATIVE / ALTERNATIVE"

PRIORITY_LABELS = {
    1: "1",
    2: "2",
    3: "3",
    4: "4a",
    5: "4b",
}

# Refined 12-run roster (10 primary + 2 G6 audit; 288x576 / 360x720 / 320x640, delta=0.05, P_chi_var, dt=0.0025)
ROSTER: dict[str, dict[str, Any]] = {
    "R1_A_close": {
        "rung": "R1", "arm": "A_close", "role": "ann", "is_primary": True, "is_pair": True,
        "Nr": 288, "Nz": 576, "Ny": 24, "R_cigar": 31.5, "h_rz_cigar": 31.5 / 288,
        "dy_cigar": 2.0 * Y_CIGAR / 24, "dt_solver_fpi": 0.0025, "T_fpi": 10.0,
        "bal_limit": 5e-3, "kk_required": True,
    },
    "R1_A_far": {
        "rung": "R1", "arm": "A_far", "role": "ann", "is_primary": True, "is_pair": True,
        "Nr": 288, "Nz": 576, "Ny": 24, "R_cigar": 31.5, "h_rz_cigar": 31.5 / 288,
        "dy_cigar": 2.0 * Y_CIGAR / 24, "dt_solver_fpi": 0.0025, "T_fpi": 10.0,
        "bal_limit": 5e-3, "kk_required": True,
    },
    "R1_C_rebound": {
        "rung": "R1", "arm": "C_rebound", "role": "rebound", "is_primary": True, "is_pair": True,
        "Nr": 288, "Nz": 576, "Ny": 24, "R_cigar": 31.5, "h_rz_cigar": 31.5 / 288,
        "dy_cigar": 2.0 * Y_CIGAR / 24, "dt_solver_fpi": 0.0025, "T_fpi": 10.0,
        "bal_limit": 5e-3, "kk_required": False,
    },
    "R1_S_single": {
        "rung": "R1", "arm": "S_single", "role": "single", "is_primary": True, "is_pair": False,
        "Nr": 288, "Nz": 576, "Ny": 24, "R_cigar": 31.5, "h_rz_cigar": 31.5 / 288,
        "dy_cigar": 2.0 * Y_CIGAR / 24, "dt_solver_fpi": 0.0025, "T_fpi": 10.0,
        "bal_limit": 5e-3, "kk_required": False,
    },
    "R2_A_close": {
        "rung": "R2", "arm": "A_close", "role": "ann", "is_primary": True, "is_pair": True,
        "Nr": 360, "Nz": 720, "Ny": 24, "R_cigar": 31.5, "h_rz_cigar": 31.5 / 360,
        "dy_cigar": 2.0 * Y_CIGAR / 24, "dt_solver_fpi": 0.0025, "T_fpi": 10.0,
        "bal_limit": 3e-3, "kk_required": True,
    },
    "R2_A_far": {
        "rung": "R2", "arm": "A_far", "role": "ann", "is_primary": True, "is_pair": True,
        "Nr": 360, "Nz": 720, "Ny": 24, "R_cigar": 31.5, "h_rz_cigar": 31.5 / 360,
        "dy_cigar": 2.0 * Y_CIGAR / 24, "dt_solver_fpi": 0.0025, "T_fpi": 10.0,
        "bal_limit": 3e-3, "kk_required": True,
    },
    "R2_C_rebound": {
        "rung": "R2", "arm": "C_rebound", "role": "rebound", "is_primary": True, "is_pair": True,
        "Nr": 360, "Nz": 720, "Ny": 24, "R_cigar": 31.5, "h_rz_cigar": 31.5 / 360,
        "dy_cigar": 2.0 * Y_CIGAR / 24, "dt_solver_fpi": 0.0025, "T_fpi": 10.0,
        "bal_limit": 3e-3, "kk_required": False,
    },
    "R2_y_A_close": {
        "rung": "R2_y", "arm": "A_close", "role": "ann", "is_primary": True, "is_pair": True,
        "Nr": 288, "Nz": 576, "Ny": 48, "R_cigar": 31.5, "h_rz_cigar": 31.5 / 288,
        "dy_cigar": 2.0 * Y_CIGAR / 48, "dt_solver_fpi": 0.0025, "T_fpi": 10.0,
        "bal_limit": 5e-3, "kk_required": False,
    },
    "dt2_A_close": {
        "rung": "dt2", "arm": "A_close", "role": "ann", "is_primary": True, "is_pair": True,
        "Nr": 360, "Nz": 720, "Ny": 24, "R_cigar": 31.5, "h_rz_cigar": 31.5 / 360,
        "dy_cigar": 2.0 * Y_CIGAR / 24, "dt_solver_fpi": 0.00125, "T_fpi": 5.0,
        "bal_limit": 3e-3, "kk_required": False,
    },
    "R3_A_close": {
        "rung": "R3", "arm": "A_close", "role": "ann", "is_primary": True, "is_pair": True,
        "Nr": 320, "Nz": 640, "Ny": 24, "R_cigar": 35.0, "h_rz_cigar": 35.0 / 320,
        "dy_cigar": 2.0 * Y_CIGAR / 24, "dt_solver_fpi": 0.0025, "T_fpi": 10.0,
        "bal_limit": 5e-3, "kk_required": False,
    },
    "G6_A_close": {
        "rung": "G6", "arm": "A_close", "role": "ann", "is_primary": False, "is_pair": True,
        "Nr": 288, "Nz": 576, "Ny": 24, "R_cigar": 31.5, "h_rz_cigar": 31.5 / 288,
        "dy_cigar": 2.0 * Y_CIGAR / 24, "dt_solver_fpi": G6_NATIVE_DT_FPI, "T_fpi": 10.0,
        "bal_limit": 5e-3, "kk_required": True,
    },
    "G6_C_rebound": {
        "rung": "G6", "arm": "C_rebound", "role": "rebound", "is_primary": False, "is_pair": True,
        "Nr": 288, "Nz": 576, "Ny": 24, "R_cigar": 31.5, "h_rz_cigar": 31.5 / 288,
        "dy_cigar": 2.0 * Y_CIGAR / 24, "dt_solver_fpi": G6_NATIVE_DT_FPI, "T_fpi": 10.0,
        "bal_limit": 5e-3, "kk_required": False,
    },
}

PRIMARY_KEYS = tuple(k for k, v in ROSTER.items() if v["is_primary"])
PAIR_PRIMARY_KEYS = tuple(k for k, v in ROSTER.items() if v["is_primary"] and v["is_pair"])
G6_KEYS = tuple(k for k, v in ROSTER.items() if not v["is_primary"])
ALL_KEYS = tuple(ROSTER.keys())

# Cached 32-point Gauss-Legendre nodes/weights on [-1, 1] for spherical-Hankel Wronskian integral
_GL32_X, _GL32_W = np.polynomial.legendre.leggauss(32)
_HANKEL_COEFFS: dict[int, tuple[tuple[float, ...], tuple[float, ...]]] = {}


def _get_hankel_poly_coeffs(ell: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Precompute exact real/imag polynomial coefficients of sum_{m=0}^ell c_m (i/(2x))^m."""
    cached = _HANKEL_COEFFS.get(ell)
    if cached is not None:
        return cached
    re_c = [0.0] * (ell + 1)
    im_c = [0.0] * (ell + 1)
    for m in range(ell + 1):
        c = math.factorial(ell + m) / (math.factorial(m) * math.factorial(ell - m))
        r = m % 4
        if r == 0:
            re_c[m] = c
        elif r == 1:
            im_c[m] = c
        elif r == 2:
            re_c[m] = -c
        else:
            im_c[m] = -c
    res = (tuple(re_c), tuple(im_c))
    _HANKEL_COEFFS[ell] = res
    return res


# ---------------------------------------------------------------------------
# Strict RFC-8259 JSON Parsing & Serialization
# ---------------------------------------------------------------------------
def _reject_json_constant(val: str) -> Any:
    raise ValueError(f"Non-RFC-8259 JSON constant rejected: {val!r}")


def strict_json_loads(text: str) -> Any:
    return json.loads(text, parse_constant=_reject_json_constant)


def _read_raw_or_gz_bytes(path: Path) -> bytes | None:
    if path.is_file():
        return path.read_bytes()
    gz = path.with_suffix(path.suffix + ".gz")
    if gz.is_file():
        with gzip.open(gz, "rb") as fh:
            return fh.read()
    return None


def strict_json_load_file(path: Path) -> Any:
    raw = _read_raw_or_gz_bytes(path)
    if raw is None:
        raise FileNotFoundError(f"JSON file not found: {path} (or {path}.gz)")
    return strict_json_loads(raw.decode("utf-8"))


def strict_json_dumps(obj: Any) -> str:
    return json.dumps(obj, indent=2, allow_nan=False)


# ---------------------------------------------------------------------------
# Primitive Numeric & Array Validators
# ---------------------------------------------------------------------------
def is_finite_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def is_exact_int(x: Any) -> bool:
    if isinstance(x, bool):
        return False
    if isinstance(x, int):
        return True
    if is_finite_num(x):
        f = float(x)
        return abs(f - round(f)) <= 1e-12
    return False


def as_finite_vec(arr: Any, n_exp: int) -> np.ndarray | None:
    if not isinstance(arr, list) or len(arr) != n_exp:
        return None
    if not all(is_finite_num(v) for v in arr):
        return None
    out = np.asarray(arr, dtype=np.float64)
    return out if bool(np.all(np.isfinite(out))) else None


def as_nullable_float_list(arr: Any, n_exp: int) -> list[float | None] | None:
    if not isinstance(arr, list) or len(arr) != n_exp:
        return None
    out: list[float | None] = []
    for v in arr:
        if v is None:
            out.append(None)
        elif is_finite_num(v):
            out.append(float(v))
        else:
            return None
    return out


def as_nullable_int_list(arr: Any, n_exp: int) -> list[int | None] | None:
    if not isinstance(arr, list) or len(arr) != n_exp:
        return None
    out: list[int | None] = []
    for v in arr:
        if v is None:
            out.append(None)
        elif is_exact_int(v):
            out.append(int(round(float(v))))
        else:
            return None
    return out


def check_uniform_grid(
    arr: Any,
    t_start: float,
    t_end: float,
    dt_exp: float,
    tol: float = 1e-7,
) -> tuple[bool, np.ndarray | None, str]:
    n_exp = int(round((t_end - t_start) / dt_exp)) + 1
    vec = as_finite_vec(arr, n_exp)
    if vec is None:
        return False, None, f"grid_invalid_or_wrong_len(exp={n_exp})"
    expected = t_start + np.arange(n_exp, dtype=np.float64) * dt_exp
    max_err = float(np.max(np.abs(vec - expected)))
    if max_err > tol:
        return False, None, f"grid_nonuniform(max_err={max_err:.3e})"
    diffs = np.diff(vec)
    if not bool(np.all(diffs > 0.5 * dt_exp)):
        return False, None, "grid_nonmonotone_or_duplicate"
    return True, vec, "ok"


# ---------------------------------------------------------------------------
# Exact Spherical-Hankel h_ell^(1) Wronskian Phase Advance & Inversion
# ---------------------------------------------------------------------------
def _hankel_mod2_x2_scalar(ell: int, x: float) -> float:
    if ell == 0:
        return 1.0
    re_c, im_c = _get_hankel_poly_coeffs(ell)
    inv2x = 0.5 / x
    re = 0.0
    im = 0.0
    p = 1.0
    for rc, ic in zip(re_c, im_c):
        if rc:
            re += rc * p
        if ic:
            im += ic * p
        p *= inv2x
    return re * re + im * im


def _hankel_mod2_x2(ell: int, x: np.ndarray) -> np.ndarray:
    """
    Exact finite-polynomial identity for integer ell >= 0:
      x^2 * (j_ell(x)^2 + y_ell(x)^2) = |sum_{m=0}^ell (ell+m)!/(m!(ell-m)!) * (i/(2x))^m|^2.
    Zero cancellation, zero SciPy dependency, full IEEE-754 precision (~1e-15).
    """
    if ell == 0:
        return np.ones_like(x, dtype=np.float64)
    re_c, im_c = _get_hankel_poly_coeffs(ell)
    inv2x = 0.5 / x
    re = np.zeros_like(x, dtype=np.float64)
    im = np.zeros_like(x, dtype=np.float64)
    pow_inv = np.ones_like(x, dtype=np.float64)
    for rc, ic in zip(re_c, im_c):
        if rc:
            re += rc * pow_inv
        if ic:
            im += ic * pow_inv
        pow_inv = pow_inv * inv2x
    return re * re + im * im


def hankel_phase_advance(
    ell: int,
    k: float,
    r1: float = R1_SHELL_FPI,
    r2: float = R2_SHELL_FPI,
) -> float:
    """
    Exact outgoing spherical-Hankel Wronskian phase advance:
      Phi_ell(k) = int_{k*r1}^{k*r2} dx / (x^2 * (j_ell(x)^2 + y_ell(x)^2))
    evaluated via 32-point Gauss-Legendre quadrature.
    """
    if k <= 0.0:
        return 0.0
    if ell == 0:
        return k * (r2 - r1)
    a = k * r1
    b = k * r2
    mid = 0.5 * (a + b)
    half = 0.5 * (b - a)
    xs = mid + half * _GL32_X
    return float(half * float(np.dot(_GL32_W, 1.0 / _hankel_mod2_x2(ell, xs))))


def invert_hankel_phase(
    ell: int,
    target_dphi: float,
    r1: float = R1_SHELL_FPI,
    r2: float = R2_SHELL_FPI,
) -> float:
    """
    Unique positive root k_eff > 0 solving Phi_ell(k_eff) = target_dphi > 0.
    Uses guaranteed monotone bracket [target_dphi/(r2-r1), k_hi] + safeguarded
    Newton-Raphson with exact Leibniz derivative dPhi/dk (4-6 iterations to 1e-14).
    """
    if target_dphi <= 0.0:
        return 0.0
    dr = r2 - r1
    if ell == 0:
        return target_dphi / dr

    k_lo = target_dphi / dr
    f_lo = hankel_phase_advance(ell, k_lo, r1, r2) - target_dphi
    if f_lo >= 0.0:
        return k_lo

    k_hi = max(k_lo * 1.5, 1.0)
    f_hi = hankel_phase_advance(ell, k_hi, r1, r2) - target_dphi
    while f_hi < 0.0:
        k_lo = k_hi
        f_lo = f_hi
        k_hi *= 2.0
        f_hi = hankel_phase_advance(ell, k_hi, r1, r2) - target_dphi
        if k_hi > 1e8:
            break

    k_cur = 0.5 * (k_lo + k_hi)
    for _ in range(40):
        f_cur = hankel_phase_advance(ell, k_cur, r1, r2) - target_dphi
        if abs(f_cur) <= 1e-14 * target_dphi or (k_hi - k_lo) <= 1e-14 * max(1e-12, k_cur):
            return k_cur
        if f_cur < 0.0:
            k_lo = k_cur
        else:
            k_hi = k_cur
        # Exact Leibniz derivative dPhi_ell/dk = r2/P_ell(k*r2) - r1/P_ell(k*r1)
        df = r2 / _hankel_mod2_x2_scalar(ell, k_cur * r2) - r1 / _hankel_mod2_x2_scalar(ell, k_cur * r1)
        if df > 1e-15:
            k_new = k_cur - f_cur / df
            if k_lo < k_new < k_hi:
                k_cur = k_new
                continue
        k_cur = 0.5 * (k_lo + k_hi)
    return k_cur


# ---------------------------------------------------------------------------
# Observable Recomputations from Raw Time Series
# ---------------------------------------------------------------------------
def compute_t_ann(t: np.ndarray, h1_frac: np.ndarray, n_persist: int = 11, thresh: float = 0.25) -> float | None:
    """First snapshot where H_chi1(t)/H0 <= 0.25 for 11 consecutive snapshots (0.50 f_pi^-1)."""
    n = len(t)
    if n < n_persist:
        return None
    below = h1_frac <= thresh + EQ_EPS
    for i in range(n - n_persist + 1):
        if bool(np.all(below[i : i + n_persist])):
            return float(t[i])
    return None


def compute_d_series_ann(
    q_left: np.ndarray,
    q_right: np.ndarray,
    z1: list[float | None],
    z2: list[float | None],
    active_thresh: float = 0.15,
) -> tuple[list[float | None], bool, str]:
    """Compute separation d(t) = |z_-(t) - z_+(t)| while respective |Q_half| > 0.15."""
    n = len(q_left)
    d_list: list[float | None] = []
    for i in range(n):
        active_l = abs(float(q_left[i])) > active_thresh
        active_r = abs(float(q_right[i])) > active_thresh
        if active_l and z1[i] is None:
            return [], False, f"missing_z_plus_while_active(idx={i})"
        if active_r and z2[i] is None:
            return [], False, f"missing_z_minus_while_active(idx={i})"
        if active_l and active_r:
            assert z1[i] is not None and z2[i] is not None
            d_list.append(abs(z2[i] - z1[i]))
        else:
            d_list.append(None)
    return d_list, True, "ok"


def compute_first_inward_crossing(
    t: np.ndarray,
    d_list: list[float | None],
    thresh: float = 0.70,
) -> tuple[float | None, bool, str]:
    """Linearly interpolated first inward crossing of d = 0.70 f_pi^-1."""
    if not d_list or d_list[0] is None or d_list[0] <= thresh:
        return None, False, f"initial_d_not_above_{thresh}"
    for i in range(len(d_list) - 1):
        d0, d1 = d_list[i], d_list[i + 1]
        if d0 is not None and d1 is not None and d0 > thresh and d1 <= thresh:
            if abs(d1 - d0) < 1e-15:
                return float(t[i + 1]), True, "ok"
            frac = (thresh - d0) / (d1 - d0)
            return float(t[i] + frac * (t[i + 1] - t[i])), True, "ok"
    return None, True, "no_crossing"


def compute_c_rebound_separation(
    z1: list[float | None],
    z2: list[float | None],
) -> tuple[float | None, float | None, float | None, float | None]:
    """Compute (d0, d_late, d_min, d_late - d_min) for C_rebound; missing late pair -> d_late/d_rebound=None."""
    d_vals: list[float | None] = []
    for a, b in zip(z1, z2):
        if a is not None and b is not None:
            d_vals.append(abs(b - a))
        else:
            d_vals.append(None)
    d0 = float(d_vals[0]) if (d_vals and d_vals[0] is not None) else None
    if not d_vals or d_vals[-1] is None:
        return d0, None, None, None
    valid = [v for v in d_vals if v is not None]
    if not valid:
        return d0, None, None, None
    d_late = float(d_vals[-1])
    d_min = float(min(valid))
    return d0, d_late, d_min, float(d_late - d_min)


def _eval_c_rebound_physical(obs: dict[str, Any]) -> dict[str, Any]:
    """Evaluate per-run G5 physical predicates (never crashes on missing pair)."""
    reasons: list[str] = []
    half_ok = (
        abs(obs["Q_dP_left_T"] - 1.0) <= 0.03 + EQ_EPS
        and abs(obs["Q_dP_right_T"] - 1.0) <= 0.03 + EQ_EPS
    )
    if not half_ok:
        reasons.append(f"half_space_charge_fail(L={obs['Q_dP_left_T']:.4f},R={obs['Q_dP_right_T']:.4f})")

    d0 = obs.get("d0")
    d_late = obs.get("d_late")
    d_reb = obs.get("d_rebound")

    if d_reb is None or d_late is None or d0 is None:
        reb_min_ok = False
        reb_init_ok = False
        reasons.append("missing_resolved_pair_rebound")
    else:
        reb_min_ok = bool(d_reb >= 0.40 - EQ_EPS)
        if not reb_min_ok:
            reasons.append(f"d_rebound_fail({d_reb:.4f}<0.40)")
        reb_init_ok = bool(d_late > d0 + 0.10)
        if not reb_init_ok:
            reasons.append(f"d_late_not_gt_d0_plus_010(d_late={d_late:.4f}<=d0+0.10={d0+0.10:.4f})")

    ooc = obs.get("out_of_core_frac")
    if ooc is None:
        ooc_ok = False
        reasons.append("missing_resolved_pair_out_of_core")
    else:
        ooc_ok = bool(ooc < 0.25)
        if not ooc_ok:
            reasons.append(f"out_of_core_fail({ooc:.4f}>=0.25)")

    rebound_event = bool(half_ok and reb_min_ok and reb_init_ok)
    passed = rebound_event and ooc_ok
    return {
        "pass": passed,
        "rebound_event": rebound_event,
        "half_ok": half_ok,
        "reb_min_ok": reb_min_ok,
        "reb_init_ok": reb_init_ok,
        "ooc_ok": ooc_ok,
        "reasons": reasons,
    }


# ---------------------------------------------------------------------------
# G3 Frozen Parallel-Transported Spherical-Hankel KK Spectral Analyzer
# ---------------------------------------------------------------------------
def _wrap_neg_pi_pos_pi(x: float) -> float:
    """Wrap angle into (-pi, pi]."""
    y = ((x + math.pi) % (2.0 * math.pi)) - math.pi
    if y <= -math.pi:
        y += 2.0 * math.pi
    return y


def _resolve_phase_component(ch: dict[str, Any]) -> tuple[str | None, str]:
    """
    Determine named h_ell^(1) phase component ("E" or "F"):
      - explicit phase_component ("E" or "F") if provided;
      - default "F" if "_th_" or "_TM" is in id (vec_th / TM1 / TM2: X = F_{r theta});
      - default "E" for pion, vec_y, vec_ph, TE1/TE2, and fallback.
    """
    pc = ch.get("phase_component")
    if pc is not None:
        if pc in ("E", "F"):
            return str(pc), "ok"
        return None, f"bad_phase_component({pc})"
    cid = str(ch.get("id", ""))
    if ("_th_" in cid) or ("_TM" in cid):
        return "F", "ok"
    return "E", "ok"


def _unwrap_from_kmin(
    c12: np.ndarray,
    omega: np.ndarray,
    mass_fpi: float,
) -> dict[str, Any]:
    """
    Exact sequential unwrap from k_min = min{k : omega_k > M_c}:
      - starts at dphi[k_min] = phi0[k_min] (principal value in (-pi, pi])
      - steps dphi[k] = dphi[k-1] + wrap_{(-pi,pi]}(phi0[k] - phi0[k-1])
      - branch-ambiguous (stays in positive denominator):
          * dphi[k] <= 0 -> THAT BIN ONLY (unwrapping still continues upward;
            interior neighbor rule requires k-1, k, k+1 all unambiguous)
          * |wrap(phi0[k] - phi0[k-1])| >= 0.75 * pi (or |C12[k]| == 0) ->
            THAT BIN AND EVERY BIN ABOVE IT.
    Computes interior-only centered (tau_g, sigma_tau) on k > k_min where
    k-1, k, k+1 are all unambiguous (lowest bin k_min stays in denominator).
    """
    n_bins = len(omega)
    domega = float(omega[1] - omega[0]) if n_bins > 1 else 0.0
    above = np.where(omega > mass_fpi)[0]
    k_min = int(above[0]) if len(above) > 0 else n_bins

    dphi = np.full(n_bins, np.nan, dtype=np.float64)
    unambiguous = np.zeros(n_bins, dtype=bool)
    tau_g = np.full(n_bins, np.nan, dtype=np.float64)
    sigma_tau = np.full(n_bins, np.nan, dtype=np.float64)

    if k_min >= n_bins:
        return {"k_min": k_min, "dphi": dphi, "unambiguous": unambiguous, "tau_g": tau_g, "sigma_tau": sigma_tau}

    mag = np.abs(c12)
    phi0 = np.angle(c12)  # (-pi, pi]

    if mag[k_min] <= 0.0:
        return {"k_min": k_min, "dphi": dphi, "unambiguous": unambiguous, "tau_g": tau_g, "sigma_tau": sigma_tau}

    dphi[k_min] = float(phi0[k_min])
    unambiguous[k_min] = bool(dphi[k_min] > 0.0)

    for k in range(k_min + 1, n_bins):
        if mag[k] <= 0.0:
            break
        step = _wrap_neg_pi_pos_pi(float(phi0[k]) - float(phi0[k - 1]))
        if abs(step) >= 0.75 * math.pi:
            # Reached through unwrap step >= 0.75*pi: ambiguous from this bin upward
            break
        dphi[k] = float(dphi[k - 1]) + step
        # dphi[k] <= 0 marks THAT bin only as ambiguous; keep unwrapping upward
        unambiguous[k] = bool(dphi[k] > 0.0)

    # Interior bins ONLY: k > k_min with unambiguous k-1, k, k+1
    for k in range(k_min + 1, n_bins - 1):
        if unambiguous[k - 1] and unambiguous[k] and unambiguous[k + 1]:
            d_fwd = (float(dphi[k + 1]) - float(dphi[k])) / domega
            d_bwd = (float(dphi[k]) - float(dphi[k - 1])) / domega
            tau_g[k] = 0.5 * (d_fwd + d_bwd)
            sigma_tau[k] = 0.5 * abs(d_fwd - d_bwd)

    return {
        "k_min": k_min,
        "dphi": dphi,
        "unambiguous": unambiguous,
        "tau_g": tau_g,
        "sigma_tau": sigma_tau,
    }


def analyze_kk_traces(
    kk_raw: Any,
    H0: float,
    W2_win_step: float | None,
) -> dict[str, Any]:
    """
    Frozen matched dt=0.005 (N_w=1601) KK spectral analyzer (identical on primary & G6):
      - Two-part non-tautological Parseval:
          (i)  |W2_win_res_spec - W2_win_res_time| / H0 < 1e-10
          (ii) |(W2_win_res_spec + W2_win_rem_time) - W2_win_step| / H0 < 1e-3
      - Single-component h_ell^(1) cross-spectrum C12 = X1_hat * conj(X2_hat)
      - Sequential unwrap from k_min with |step| < 0.75*pi
      - Interior centered (tau_g, sigma_tau) with tau_g - sigma_tau > 0
      - Exact spherical-Hankel Wronskian inversion Phi_ell(k_eff) = dphi[k]
        with |omega^2 - k_eff^2 - M_c^2| / omega^2 <= 0.15.
    """
    reasons: list[str] = []
    if not isinstance(kk_raw, dict):
        return {"ok": False, "parseval_ok": False, "reasons": ["missing_kk_traces"]}
    if not is_finite_num(W2_win_step):
        return {"ok": False, "parseval_ok": False, "reasons": ["missing_W2_win_step"]}
    w2_step = float(W2_win_step)

    r1 = kk_raw.get("r1_fpi")
    r2 = kk_raw.get("r2_fpi")
    t_start = kk_raw.get("t_start_fpi")
    t_end = kk_raw.get("t_end_fpi")
    dt_kk = kk_raw.get("dt_fpi")
    n_w = kk_raw.get("N_w")

    if not (is_finite_num(r1) and abs(float(r1) - R1_SHELL_FPI) <= 1e-9):
        reasons.append(f"bad_r1_fpi({r1})")
    if not (is_finite_num(r2) and abs(float(r2) - R2_SHELL_FPI) <= 1e-9):
        reasons.append(f"bad_r2_fpi({r2})")
    if not (is_finite_num(t_start) and abs(float(t_start) - KK_T_START_FPI) <= 1e-9):
        reasons.append(f"bad_t_start_fpi({t_start})")
    if not (is_finite_num(t_end) and abs(float(t_end) - KK_T_END_FPI) <= 1e-9):
        reasons.append(f"bad_t_end_fpi({t_end})")
    if not (is_finite_num(dt_kk) and abs(float(dt_kk) - KK_DT_FPI) <= 1e-12):
        reasons.append(f"kk_dt_mismatch({dt_kk}!={KK_DT_FPI})")
    if not (is_exact_int(n_w) and int(round(float(n_w))) == KK_NW):
        reasons.append(f"bad_N_w({n_w}!={KK_NW})")
    if reasons:
        return {"ok": False, "parseval_ok": False, "reasons": reasons}

    dt = KK_DT_FPI
    n_w_exp = KK_NW

    t_ok, _t_vec, t_msg = check_uniform_grid(
        kk_raw.get("t"), KK_T_START_FPI, KK_T_END_FPI, dt, tol=1e-7
    )
    if not t_ok:
        reasons.append(f"kk_time_grid:{t_msg}")
        return {"ok": False, "parseval_ok": False, "reasons": reasons}

    channels = kk_raw.get("channels")
    if not isinstance(channels, list):
        reasons.append("kk_channels_not_list")
        return {"ok": False, "parseval_ok": False, "reasons": reasons}

    rem_raw = kk_raw.get("remainder_flux_r2")
    if rem_raw is None:
        rem_flux = np.zeros(n_w_exp, dtype=np.float64)
    else:
        rem_vec = as_finite_vec(rem_raw, n_w_exp)
        if rem_vec is None:
            reasons.append("kk_remainder_flux_r2_invalid")
            return {"ok": False, "parseval_ok": False, "reasons": reasons}
        rem_flux = rem_vec

    # Exact symmetric Hann taper w_j = sin^2(pi * j / (N_w - 1))
    j_idx = np.arange(n_w_exp, dtype=np.float64)
    w = np.sin(math.pi * j_idx / float(n_w_exp - 1)) ** 2
    w2 = w * w

    omega = 2.0 * math.pi * np.fft.rfftfreq(n_w_exp, d=dt)
    n_bins = len(omega)
    g_mult = np.full(n_bins, 2.0, dtype=np.float64)
    g_mult[0] = 1.0
    if n_w_exp % 2 == 0:
        g_mult[-1] = 1.0

    res_spec_terms: list[float] = []
    res_time_terms: list[float] = []
    denom_pos_terms: list[float] = []
    num_verified_terms: list[float] = []
    singlet_pos_terms: list[float] = []
    seen_ids: set[str] = set()

    for idx, ch in enumerate(channels):
        if not isinstance(ch, dict):
            reasons.append(f"channel_{idx}_not_dict")
            return {"ok": False, "parseval_ok": False, "reasons": reasons}
        cid = ch.get("id")
        species = ch.get("species")
        n_lvl = ch.get("n")
        ell = ch.get("ell")
        mass = ch.get("mass_fpi")

        if not isinstance(cid, str) or not cid or cid in seen_ids:
            reasons.append(f"channel_{idx}_bad_or_dup_id({cid})")
            return {"ok": False, "parseval_ok": False, "reasons": reasons}
        seen_ids.add(cid)

        if species not in ("pion", "vector", "singlet", "unresolved"):
            reasons.append(f"channel_{cid}_bad_species({species})")
            return {"ok": False, "parseval_ok": False, "reasons": reasons}
        if not (is_exact_int(n_lvl) and int(round(float(n_lvl))) >= 0):
            reasons.append(f"channel_{cid}_bad_n({n_lvl})")
            return {"ok": False, "parseval_ok": False, "reasons": reasons}
        if not (is_exact_int(ell) and int(round(float(ell))) >= 0):
            reasons.append(f"channel_{cid}_bad_ell({ell})")
            return {"ok": False, "parseval_ok": False, "reasons": reasons}
        if not (is_finite_num(mass) and float(mass) >= 0.0):
            reasons.append(f"channel_{cid}_bad_mass({mass})")
            return {"ok": False, "parseval_ok": False, "reasons": reasons}

        phase_comp, pc_msg = _resolve_phase_component(ch)
        if phase_comp is None:
            reasons.append(f"channel_{cid}_{pc_msg}")
            return {"ok": False, "parseval_ok": False, "reasons": reasons}

        n_int = int(round(float(n_lvl)))
        ell_int = int(round(float(ell)))
        mass_f = float(mass)

        if species == "pion" and abs(mass_f - M_PI_FPI) > 5e-3:
            reasons.append(f"channel_{cid}_pion_mass_mismatch({mass_f})")
        elif species == "singlet" and abs(mass_f) > 1e-9:
            reasons.append(f"channel_{cid}_singlet_mass_nonzero({mass_f})")
        elif species == "vector" and n_int == 1 and abs(mass_f - M1_VEC_FPI_REF) > 0.25:
            reasons.append(f"channel_{cid}_M1_mass_mismatch({mass_f})")

        e1 = as_finite_vec(ch.get("E_r1"), n_w_exp)
        f1 = as_finite_vec(ch.get("F_r1"), n_w_exp)
        e2 = as_finite_vec(ch.get("E_r2"), n_w_exp)
        f2 = as_finite_vec(ch.get("F_r2"), n_w_exp)
        if e1 is None or f1 is None or e2 is None or f2 is None:
            reasons.append(f"channel_{cid}_invalid_traces")
            return {"ok": False, "parseval_ok": False, "reasons": reasons}

        # Direct time-domain w^2-windowed resolved power
        res_time_terms.append(math.fsum(float(v) for v in (dt * w2 * e2 * f2)))

        # Exact DFT: X_hat[k] = sum_j w_j X_j exp(-i 2*pi*k*j / N_w)
        e1_hat = np.fft.rfft(w * e1)
        f1_hat = np.fft.rfft(w * f1)
        e2_hat = np.fft.rfft(w * e2)
        f2_hat = np.fft.rfft(w * f2)

        p2 = (dt / float(n_w_exp)) * g_mult * np.real(e2_hat * np.conj(f2_hat))
        res_spec_terms.extend(float(v) for v in p2)
        denom_pos_terms.extend(float(v) for v in p2 if v > 0.0)
        if species == "singlet":
            singlet_pos_terms.extend(float(v) for v in p2 if v > 0.0)

        eligible_channel = (
            (species == "pion" and n_int == 0 and 0 <= ell_int <= 8)
            or (species == "vector" and 1 <= n_int <= 5 and 0 <= ell_int <= 8)
        )
        if not eligible_channel:
            continue

        # Single-component cross-spectrum on the named h_ell^(1) field component
        if phase_comp == "E":
            c12 = e1_hat * np.conj(e2_hat)
        else:
            c12 = f1_hat * np.conj(f2_hat)

        kin = _unwrap_from_kmin(c12, omega, mass_f)
        k_min = kin["k_min"]
        dphi = kin["dphi"]
        tau_g = kin["tau_g"]
        sigma_tau = kin["sigma_tau"]

        # Count ONLY interior unambiguous bins k > k_min (k_min stays in denominator!)
        for k in range(k_min + 1, n_bins - 1):
            if p2[k] <= 0.0:
                continue
            tg = float(tau_g[k])
            st = float(sigma_tau[k])
            dp = float(dphi[k])
            if not (math.isfinite(tg) and math.isfinite(st) and math.isfinite(dp) and dp > 0.0):
                continue
            if not (tg - st > 0.0):
                continue

            om = float(omega[k])
            k_eff = invert_hankel_phase(ell_int, dp, R1_SHELL_FPI, R2_SHELL_FPI)
            disp_resid = abs(om * om - k_eff * k_eff - mass_f * mass_f) / (om * om)
            if disp_resid <= 0.15 + EQ_EPS:
                num_verified_terms.append(float(p2[k]))

    w2_win_res_spec = math.fsum(res_spec_terms)
    w2_win_res_time = math.fsum(res_time_terms)

    rem_weighted = dt * w2 * rem_flux
    w2_win_rem_time = math.fsum(float(v) for v in rem_weighted)
    rem_pos = math.fsum(float(v) for v in rem_weighted if v > 0.0)
    denom_pos_terms.append(rem_pos)

    denom_pos = math.fsum(denom_pos_terms)
    num_verified_pos = math.fsum(num_verified_terms)
    singlet_pos = math.fsum(singlet_pos_terms)

    # Two-part non-tautological Parseval checks
    parseval_res_err = abs(w2_win_res_spec - w2_win_res_time) / H0
    parseval_closure_err = abs((w2_win_res_spec + w2_win_rem_time) - w2_step) / H0
    if not (parseval_res_err < 1e-10):
        reasons.append(f"parseval_res_time_vs_spec_fail({parseval_res_err:.3e}>=1e-10)")
    if not (parseval_closure_err < 1e-3):
        reasons.append(f"parseval_total_closure_fail({parseval_closure_err:.3e}>=1e-3)")
    parseval_ok = len(reasons) == 0

    kk_verified_pos_share = (num_verified_pos / denom_pos) if denom_pos > 0.0 else 0.0
    singlet_pos_share = (singlet_pos / denom_pos) if denom_pos > 0.0 else 0.0

    return {
        "ok": parseval_ok,
        "parseval_ok": parseval_ok,
        "reasons": reasons,
        "W2_win_step": w2_step,
        "W2_win_res_spec": w2_win_res_spec,
        "W2_win_res_time": w2_win_res_time,
        "W2_win_rem_time": w2_win_rem_time,
        "W2_win_step_over_H0": w2_step / H0,
        "parseval_res_err": parseval_res_err,
        "parseval_closure_err": parseval_closure_err,
        "denom_pos": denom_pos,
        "num_verified_pos": num_verified_pos,
        "singlet_pos": singlet_pos,
        "rem_pos": rem_pos,
        "kk_verified_pos_share": kk_verified_pos_share,
        "singlet_pos_share": singlet_pos_share,
    }


# ---------------------------------------------------------------------------
# Pre-Exec & Single-Run Validation
# ---------------------------------------------------------------------------
def validate_pre_exec(pre: Any) -> dict[str, Any]:
    reasons: list[str] = []
    if not isinstance(pre, dict):
        return {"ok": False, "reasons": ["missing_pre_exec"]}
    for k in ("pure_gauge_max_err_e", "pure_gauge_max_err_S", "pure_gauge_max_err_Q"):
        v = pre.get(k)
        if not (is_finite_num(v) and 0.0 <= float(v) < 1e-10):
            reasons.append(f"pre_exec_{k}_fail({v})")
    for k in (
        "face_bc_minus_Y_ok",
        "face_bc_plus_Y_ok",
        "gauss_conservation_unit_ok",
        "variational_energy_work_unit_ok",
        "triple_charge_unit_ok",
    ):
        if pre.get(k) is not True:
            reasons.append(f"pre_exec_{k}_not_true({pre.get(k)})")
    for k in ("face_bc_minus_Y_err", "face_bc_plus_Y_err"):
        if k in pre and pre[k] is not None:
            v = pre[k]
            if not (is_finite_num(v) and 0.0 <= float(v) < 1e-10):
                reasons.append(f"pre_exec_{k}_fail({v})")
    return {"ok": len(reasons) == 0, "reasons": reasons}


def validate_single_run(
    run_key: str,
    rec: Any,
    g6_native_dt: float | None = None,
) -> dict[str, Any]:
    spec = ROSTER[run_key]
    role = spec["role"]
    is_pair = spec["is_pair"]
    is_g6 = not spec["is_primary"]
    g1_reasons: list[str] = []
    g4_single_reasons: list[str] = []

    if not isinstance(rec, dict):
        return {"valid_schema": False, "g1_single_ok": False, "g1_reasons": ["missing_run"], "g4_single_ok": False, "g4_single_reasons": ["missing_run"], "obs": {}}

    # 1. Grid metadata check
    grid = rec.get("grid")
    if not isinstance(grid, dict):
        return {"valid_schema": False, "g1_single_ok": False, "g1_reasons": ["missing_grid"], "g4_single_ok": False, "g4_single_reasons": ["missing_grid"], "obs": {}}

    for k in ("Nr", "Nz", "Ny"):
        if not (is_exact_int(grid.get(k)) and int(round(float(grid[k]))) == spec[k]):
            g1_reasons.append(f"grid_{k}_mismatch({grid.get(k)}!={spec[k]})")
    for k, tol in (("R_cigar", 1e-9), ("h_rz_cigar", 1e-9), ("dy_cigar", 1e-6), ("T_fpi", 1e-9)):
        v = grid.get(k)
        if not (is_finite_num(v) and abs(float(v) - spec[k]) <= tol):
            g1_reasons.append(f"grid_{k}_mismatch({v}!={spec[k]})")
    if not (is_finite_num(grid.get("Y_cigar")) and abs(float(grid["Y_cigar"]) - Y_CIGAR) <= 1e-6):
        g1_reasons.append(f"grid_Y_cigar_mismatch({grid.get('Y_cigar')})")
    if not (is_finite_num(grid.get("dt_rec_fpi")) and abs(float(grid["dt_rec_fpi"]) - DT_REC_FPI) <= 1e-12):
        g1_reasons.append(f"grid_dt_rec_mismatch({grid.get('dt_rec_fpi')})")

    dt_solver = grid.get("dt_solver_fpi")
    if not (is_finite_num(dt_solver) and float(dt_solver) > 0.0):
        g1_reasons.append(f"grid_dt_solver_invalid({dt_solver})")
        return {"valid_schema": False, "g1_single_ok": False, "g1_reasons": g1_reasons, "g4_single_ok": False, "g4_single_reasons": g1_reasons, "obs": {}}
    dt_solver_f = float(dt_solver)
    if abs(dt_solver_f - float(spec["dt_solver_fpi"])) > 1e-12:
        g1_reasons.append(f"grid_dt_solver_mismatch({dt_solver_f}!={spec['dt_solver_fpi']})")
    if is_g6 and g6_native_dt is not None and abs(dt_solver_f - g6_native_dt) > 1e-12:
        g1_reasons.append(f"g6_dt_mismatch_audit_meta({dt_solver_f}!={g6_native_dt})")

    # 2. H0 and seed projection work
    H0_raw = rec.get("H0")
    W_seed_raw = rec.get("W_proj_seed")
    if not (is_finite_num(H0_raw) and float(H0_raw) > 0.0):
        g1_reasons.append(f"invalid_H0({H0_raw})")
        return {"valid_schema": False, "g1_single_ok": False, "g1_reasons": g1_reasons, "g4_single_ok": False, "g4_single_reasons": g1_reasons, "obs": {}}
    H0 = float(H0_raw)
    if not (is_finite_num(W_seed_raw) and float(W_seed_raw) >= 0.0):
        g1_reasons.append(f"invalid_W_proj_seed({W_seed_raw})")

    # 3. Uniform snapshot time grid
    series = rec.get("series")
    if not isinstance(series, dict):
        g1_reasons.append("missing_series")
        return {"valid_schema": False, "g1_single_ok": False, "g1_reasons": g1_reasons, "g4_single_ok": False, "g4_single_reasons": g1_reasons, "obs": {}}

    T_fpi = float(spec["T_fpi"])
    n_snap = int(round(T_fpi / DT_REC_FPI)) + 1
    t_ok, t_vec, t_msg = check_uniform_grid(series.get("t"), 0.0, T_fpi, DT_REC_FPI, tol=1e-7)
    if not t_ok or t_vec is None:
        g1_reasons.append(f"series_t:{t_msg}")
        return {"valid_schema": False, "g1_single_ok": False, "g1_reasons": g1_reasons, "g4_single_ok": False, "g4_single_reasons": g1_reasons, "obs": {}}

    # 4. Required common series arrays
    q_dP = as_finite_vec(series.get("Q_dP"), n_snap)
    q_FF = as_finite_vec(series.get("Q_FF"), n_snap)
    b_U_raw = series.get("B_U")
    b_U_ok = isinstance(b_U_raw, list) and len(b_U_raw) == n_snap and all(is_exact_int(v) for v in b_U_raw)
    b_U = np.asarray([int(round(float(v))) for v in b_U_raw], dtype=np.int64) if b_U_ok else None
    hi_k = as_finite_vec(series.get("high_k_frac"), n_snap)
    w_proj_cum = as_finite_vec(series.get("W_proj_evol_cum"), n_snap)
    core_w = as_nullable_float_list(series.get("core_rms_width_cigar"), n_snap)

    for name, arr in (
        ("Q_dP", q_dP), ("Q_FF", q_FF), ("B_U", b_U),
        ("high_k_frac", hi_k), ("W_proj_evol_cum", w_proj_cum), ("core_rms_width_cigar", core_w),
    ):
        if arr is None:
            g1_reasons.append(f"series_invalid_{name}")
    if any(r.startswith("series_invalid_") for r in g1_reasons):
        return {"valid_schema": False, "g1_single_ok": False, "g1_reasons": g1_reasons, "g4_single_ok": False, "g4_single_reasons": g1_reasons, "obs": {}}
    assert q_dP is not None and q_FF is not None and b_U is not None and hi_k is not None and w_proj_cum is not None and core_w is not None

    if abs(float(w_proj_cum[0])) > 1e-12:
        g1_reasons.append(f"W_proj_evol_cum_t0_nonzero({w_proj_cum[0]})")
    if bool(np.any(np.diff(w_proj_cum) < -1e-12)):
        g1_reasons.append("W_proj_evol_cum_nonmonotone")

    # 5. Per-step extrema validation
    ext = rec.get("per_step_extrema")
    if not isinstance(ext, dict):
        g1_reasons.append("missing_per_step_extrema")
        return {"valid_schema": False, "g1_single_ok": False, "g1_reasons": g1_reasons, "g4_single_ok": False, "g4_single_reasons": g1_reasons, "obs": {}}

    n_steps_exp = int(round(T_fpi / dt_solver_f))
    if not (is_exact_int(ext.get("n_steps")) and int(round(float(ext["n_steps"]))) == n_steps_exp):
        g1_reasons.append(f"ext_n_steps_mismatch({ext.get('n_steps')}!={n_steps_exp})")

    for k in ("max_pre_gauss_resid", "max_post_gauss_resid", "max_pcg_resid", "W_proj_evol", "max_high_k_frac", "min_core_rms_width_cigar"):
        if not (is_finite_num(ext.get(k)) and float(ext[k]) >= 0.0):
            g1_reasons.append(f"ext_invalid_{k}({ext.get(k)})")
    if any(r.startswith("ext_invalid_") for r in g1_reasons):
        return {"valid_schema": False, "g1_single_ok": False, "g1_reasons": g1_reasons, "g4_single_ok": False, "g4_single_reasons": g1_reasons, "obs": {}}

    max_post_gauss = float(ext["max_post_gauss_resid"])
    w_proj_evol = float(ext["W_proj_evol"])
    max_hik_step = float(ext["max_high_k_frac"])
    min_width_step = float(ext["min_core_rms_width_cigar"])

    if abs(w_proj_evol - float(w_proj_cum[-1])) > 1e-12:
        g1_reasons.append(f"W_proj_evol_series_mismatch({w_proj_evol}!={w_proj_cum[-1]})")
    w_proj_evol_t5 = float(w_proj_cum[100]) if n_snap >= 101 else w_proj_evol
    if "W_proj_evol_t5" in ext and ext["W_proj_evol_t5"] is not None:
        if not is_finite_num(ext["W_proj_evol_t5"]) or abs(float(ext["W_proj_evol_t5"]) - w_proj_evol_t5) > 1e-12:
            g1_reasons.append(f"W_proj_evol_t5_mismatch({ext['W_proj_evol_t5']}!={w_proj_evol_t5})")

    # G1 per-step Gauss & evolution projection work bounds
    if not (max_post_gauss < 1e-8):
        g1_reasons.append(f"post_gauss_fail({max_post_gauss:.3e}>=1e-8)")
    if not (w_proj_evol / H0 < 1e-3):
        g1_reasons.append(f"W_proj_evol_fail({w_proj_evol/H0:.3e}>=1e-3)")

    # G1 global triple-charge agreement across ALL snapshots (<= 0.02)
    triple_err = float(np.max(np.maximum(np.abs(q_dP - q_FF), np.abs(q_dP - b_U.astype(np.float64)))))
    if not (triple_err <= 0.02 + EQ_EPS):
        g1_reasons.append(f"global_triple_charge_fail({triple_err:.4f}>0.02)")

    # Cross-check per-step high-k and min core width against raw snapshots (G4 / G6 single-run)
    snap_max_hik = float(np.max(hi_k))
    if max_hik_step < snap_max_hik - 1e-12:
        g1_reasons.append(f"ext_high_k_tamper({max_hik_step}<{snap_max_hik})")
    if not (max_hik_step < 0.02 and snap_max_hik < 0.02):
        g4_single_reasons.append(f"high_k_fail(step={max_hik_step:.4f},snap={snap_max_hik:.4f})")

    valid_widths = [v for v in core_w if v is not None]
    if not valid_widths or core_w[0] is None:
        g1_reasons.append("missing_core_rms_width")
    else:
        snap_min_w = float(min(valid_widths))
        if min_width_step > snap_min_w + 1e-12:
            g1_reasons.append(f"ext_min_width_tamper({min_width_step}>{snap_min_w})")
        min_req_w = 4.0 * float(spec["h_rz_cigar"])
        if not (min_width_step >= min_req_w - EQ_EPS and snap_min_w >= min_req_w - EQ_EPS):
            g4_single_reasons.append(f"min_core_width_fail(step={min_width_step:.4f},snap={snap_min_w:.4f}<{min_req_w:.4f})")

    obs: dict[str, Any] = {
        "H0": H0,
        "triple_err": triple_err,
        "max_post_gauss": max_post_gauss,
        "W_proj_evol_over_H0": w_proj_evol / H0,
        "W_proj_evol_t5_over_H0": w_proj_evol_t5 / H0,
        "max_high_k_frac": max_hik_step,
        "min_core_rms_width_cigar": min_width_step,
    }

    if not is_pair:
        # S_single comoving checks (Q_dP_omega_L must be None)
        if series.get("Q_dP_omega_L") is not None:
            g1_reasons.append("S_single_Q_dP_omega_L_must_be_null")
        h_com = as_finite_vec(series.get("H_com"), n_snap)
        w_com = as_finite_vec(series.get("W_com"), n_snap)
        z_core = as_finite_vec(series.get("z_core_1"), n_snap)
        max_bal_com_raw = ext.get("max_balance_com")
        if h_com is None or w_com is None or z_core is None or not (is_finite_num(max_bal_com_raw) and float(max_bal_com_raw) >= 0.0):
            g1_reasons.append("S_single_missing_comoving_fields")
            return {"valid_schema": False, "g1_single_ok": False, "g1_reasons": g1_reasons, "g4_single_ok": False, "g4_single_reasons": g4_single_reasons, "obs": obs}
        if abs(float(w_com[0])) > 1e-12:
            g1_reasons.append(f"W_com_t0_nonzero({w_com[0]})")
        if not (float(h_com[0]) > 0.0 and float(h_com[0]) / H0 >= 0.98 - EQ_EPS):
            g1_reasons.append(f"S_single_init_enclosure_fail({float(h_com[0])/H0:.4f}<0.98)")
        if not (abs(float(q_dP[0]) - 1.0) <= 0.02 + EQ_EPS):
            g1_reasons.append(f"S_single_init_charge_fail({q_dP[0]:.4f})")
        max_q_dev = float(np.max(np.abs(q_dP - 1.0)))
        if not (max_q_dev <= 0.02 + EQ_EPS and bool(np.all(b_U == 1))):
            g1_reasons.append(f"S_single_charge_cons_fail(max_dev={max_q_dev:.4f})")

        snap_bal_com = float(np.max(np.abs((h_com + w_com) - h_com[0]))) / H0
        max_bal_com = float(max_bal_com_raw)
        if max_bal_com < snap_bal_com - 1e-12:
            g1_reasons.append(f"ext_bal_com_tamper({max_bal_com}<{snap_bal_com})")
        if not (max_bal_com < spec["bal_limit"] and snap_bal_com < spec["bal_limit"]):
            g1_reasons.append(f"S_single_bal_fail(step={max_bal_com:.3e},snap={snap_bal_com:.3e})")

        w_com_frac = float(w_com[-1]) / H0
        ret_err = abs(float(h_com[-1]) / float(h_com[0]) - 1.0)
        track_err = float(np.max(np.abs(z_core - V_SINGLE * t_vec)))
        if not (w_com_frac < 0.02):
            g1_reasons.append(f"S_single_comoving_loss_fail({w_com_frac:.4f}>=0.02)")
        if not (ret_err < 0.02):
            g1_reasons.append(f"S_single_retention_fail({ret_err:.4f}>=0.02)")
        if not (track_err <= 0.05 + EQ_EPS):
            g1_reasons.append(f"S_single_track_fail({track_err:.4f}>0.05)")

        obs.update({
            "W_com_over_H0": w_com_frac,
            "retention_err": ret_err,
            "track_err": track_err,
            "max_balance_com": max_bal_com,
        })
    else:
        # Pair run (A_close, A_far, C_rebound)
        h1 = as_finite_vec(series.get("H_chi1"), n_snap)
        h2 = as_finite_vec(series.get("H_chi2"), n_snap)
        w1 = as_finite_vec(series.get("W_chi1"), n_snap)
        w2 = as_finite_vec(series.get("W_chi2"), n_snap)
        p2_out = as_finite_vec(series.get("P2_out"), n_snap)
        p2_in = as_finite_vec(series.get("P2_in"), n_snap)
        w2_in = as_finite_vec(series.get("W2_in"), n_snap)
        max_e1 = as_finite_vec(series.get("max_e_chi1"), n_snap)
        q_left = as_finite_vec(series.get("Q_dP_left"), n_snap)
        q_right = as_finite_vec(series.get("Q_dP_right"), n_snap)
        q_omega_L = as_finite_vec(series.get("Q_dP_omega_L"), n_snap)
        f_mid = as_finite_vec(series.get("F_mid"), n_snap)
        q_mid_cum = as_finite_vec(series.get("Q_mid_cum"), n_snap)
        f_outer = as_finite_vec(series.get("F_outer"), n_snap)
        q_outer_cum = as_finite_vec(series.get("Q_outer_cum"), n_snap)
        z0_anti = as_finite_vec(series.get("min_z0_antipode"), n_snap)
        z1 = as_nullable_float_list(series.get("z_core_1"), n_snap)
        z2 = as_nullable_float_list(series.get("z_core_2"), n_snap)

        req_pair = (
            ("H_chi1", h1), ("H_chi2", h2), ("W_chi1", w1), ("W_chi2", w2),
            ("P2_out", p2_out), ("P2_in", p2_in), ("W2_in", w2_in), ("max_e_chi1", max_e1),
            ("Q_dP_left", q_left), ("Q_dP_right", q_right), ("Q_dP_omega_L", q_omega_L),
            ("F_mid", f_mid), ("Q_mid_cum", q_mid_cum),
            ("F_outer", f_outer), ("Q_outer_cum", q_outer_cum),
            ("min_z0_antipode", z0_anti), ("z_core_1", z1), ("z_core_2", z2),
        )
        for name, arr in req_pair:
            if arr is None:
                g1_reasons.append(f"pair_series_invalid_{name}")
        bal1_raw = ext.get("max_balance_r1")
        bal2_raw = ext.get("max_balance_r2")
        if not (is_finite_num(bal1_raw) and float(bal1_raw) >= 0.0):
            g1_reasons.append(f"ext_invalid_max_balance_r1({bal1_raw})")
        if not (is_finite_num(bal2_raw) and float(bal2_raw) >= 0.0):
            g1_reasons.append(f"ext_invalid_max_balance_r2({bal2_raw})")
        if any(r.startswith("pair_series_invalid_") or r.startswith("ext_invalid_max_balance") for r in g1_reasons):
            return {"valid_schema": False, "g1_single_ok": False, "g1_reasons": g1_reasons, "g4_single_ok": False, "g4_single_reasons": g4_single_reasons, "obs": obs}

        assert h1 is not None and h2 is not None and w1 is not None and w2 is not None
        assert p2_out is not None and p2_in is not None and w2_in is not None and max_e1 is not None
        assert q_left is not None and q_right is not None and q_omega_L is not None
        assert q_mid_cum is not None and q_outer_cum is not None
        assert z0_anti is not None and z1 is not None and z2 is not None

        for name, vec in (("W_chi1", w1), ("W_chi2", w2), ("W2_in", w2_in), ("Q_mid_cum", q_mid_cum), ("Q_outer_cum", q_outer_cum)):
            if abs(float(vec[0])) > 1e-12:
                g1_reasons.append(f"{name}_t0_nonzero({vec[0]})")
        if bool(np.any(np.diff(w2_in) < -1e-12)):
            g1_reasons.append("W2_in_nonmonotone")
        if float(max_e1[0]) <= 0.0:
            g1_reasons.append(f"max_e_chi1_t0_nonpositive({max_e1[0]})")

        # Initial half-space seeds & enclosure
        exp_ql = +1.0
        exp_qr = -1.0 if role == "ann" else +1.0
        if not (abs(float(q_left[0]) - exp_ql) <= 0.02 + EQ_EPS and abs(float(q_right[0]) - exp_qr) <= 0.02 + EQ_EPS):
            g1_reasons.append(f"seed_half_charge_fail(L={q_left[0]:.4f},R={q_right[0]:.4f})")
        if not (float(h2[0]) / H0 >= 0.98 - EQ_EPS):
            g1_reasons.append(f"seed_enclosure_fail({float(h2[0])/H0:.4f}<0.98)")

        # Dual-shell energy-work balance (per-step extrema + raw snapshot cross-check)
        snap_bal1 = float(np.max(np.abs((h1 + w1) - h1[0]))) / H0
        snap_bal2 = float(np.max(np.abs((h2 + w2) - h2[0]))) / H0
        bal1 = float(bal1_raw)
        bal2 = float(bal2_raw)
        if bal1 < snap_bal1 - 1e-12:
            g1_reasons.append(f"ext_bal_r1_tamper({bal1}<{snap_bal1})")
        if bal2 < snap_bal2 - 1e-12:
            g1_reasons.append(f"ext_bal_r2_tamper({bal2}<{snap_bal2})")
        bal_lim = float(spec["bal_limit"])
        if not (bal1 < bal_lim and bal2 < bal_lim and snap_bal1 < bal_lim and snap_bal2 < bal_lim):
            g1_reasons.append(f"dual_shell_bal_fail(r1={bal1:.3e},r2={bal2:.3e},lim={bal_lim:.1e})")

        # Inbound shell energy (G4 across all 9 primary pair runs)
        w2_in_frac = float(w2_in[-1]) / H0
        if not is_g6 and not (w2_in_frac < 0.02):
            g4_single_reasons.append(f"inbound_energy_fail({w2_in_frac:.4f}>=0.02)")

        # Half-ball Omega_L charge-flux balance: |(Q_omega_L(0) - Q_omega_L(T)) - (dQ_mid + dQ_outer)|
        half_ball_bal_err = abs(
            (float(q_omega_L[0]) - float(q_omega_L[-1]))
            - (float(q_mid_cum[-1]) + float(q_outer_cum[-1]))
        )

        h1_frac = h1 / H0
        w2_frac_T = float(w2[-1]) / H0
        h1_frac_T = float(h1_frac[-1])
        t_ann = compute_t_ann(t_vec, h1_frac)

        obs.update({
            "W2_over_H0": w2_frac_T,
            "H_chi1_over_H0": h1_frac_T,
            "W2_in_over_H0": w2_in_frac,
            "max_balance_r1": bal1,
            "max_balance_r2": bal2,
            "t_ann": t_ann,
            "Q_dP_T": float(q_dP[-1]),
            "Q_FF_T": float(q_FF[-1]),
            "B_U_T": int(b_U[-1]),
            "Q_dP_left_T": float(q_left[-1]),
            "Q_dP_right_T": float(q_right[-1]),
            "Q_dP_omega_L_0": float(q_omega_L[0]),
            "Q_dP_omega_L_T": float(q_omega_L[-1]),
            "half_ball_balance_err": half_ball_bal_err,
            "dQ_mid": float(q_mid_cum[-1]),
            "dQ_outer": float(q_outer_cum[-1]),
            "min_z0_antipode_T": float(z0_anti[-1]),
            "peak_e_ratio": float(max_e1[-1]) / float(max_e1[0]) if float(max_e1[0]) > 0.0 else float("inf"),
            "global_Q_max_abs": float(np.max(np.abs(q_dP))),
            "global_Q_FF_max_abs": float(np.max(np.abs(q_FF))),
            "global_Q_max_dev_2": float(np.max(np.abs(q_dP - 2.0))),
            "global_Q_FF_max_dev_2": float(np.max(np.abs(q_FF - 2.0))),
            "all_B_U_zero": bool(np.all(b_U == 0)),
            "all_B_U_two": bool(np.all(b_U == 2)),
            "W2_win_step": float(ext["W2_win_step"]) if is_finite_num(ext.get("W2_win_step")) else None,
        })

        if n_snap >= 101:
            obs["W2_over_H0_p5"] = float(w2[100]) / H0
            obs["H_chi1_over_H0_p5"] = float(h1_frac[100])
            obs["t_ann_p5"] = compute_t_ann(t_vec[:101], h1_frac[:101])

        if role == "ann":
            hd_l = as_nullable_int_list(series.get("half_deg_L"), n_snap)
            hd_r = as_nullable_int_list(series.get("half_deg_R"), n_snap)
            if hd_l is None or hd_r is None:
                g1_reasons.append("ann_invalid_half_deg_arrays")
            else:
                obs["half_deg_L_T"] = hd_l[-1]
                obs["half_deg_R_T"] = hd_r[-1]
            d_list, d_ok, d_msg = compute_d_series_ann(q_left, q_right, z1, z2)
            if not d_ok:
                g1_reasons.append(f"ann_centroid:{d_msg}")
                obs["t_070"] = None
                obs["t_070_ok"] = False
            else:
                t070, c_ok, c_msg = compute_first_inward_crossing(t_vec, d_list, thresh=0.70)
                if not c_ok:
                    g1_reasons.append(f"ann_d070:{c_msg}")
                obs["t_070"] = t070
                obs["t_070_ok"] = c_ok
        elif role == "rebound":
            d0, d_late, d_min, d_rebound = compute_c_rebound_separation(z1, z2)
            obs["d0"] = d0
            obs["d_late"] = d_late
            obs["d_min"] = d_min
            obs["d_rebound"] = d_rebound
            h_u_cores = as_nullable_float_list(series.get("H_U_cores"), n_snap)
            if h_u_cores is None:
                g1_reasons.append("rebound_invalid_H_U_cores")
                obs["out_of_core_frac"] = None
            else:
                h_u_T = h_u_cores[-1]
                obs["out_of_core_frac"] = ((H0 - h_u_T) / H0) if h_u_T is not None else None

    return {
        "valid_schema": True,
        "g1_single_ok": len(g1_reasons) == 0,
        "g1_reasons": g1_reasons,
        "g4_single_ok": len(g4_single_reasons) == 0,
        "g4_single_reasons": g4_single_reasons,
        "obs": obs,
    }


# ---------------------------------------------------------------------------
# Full M13.4b Suite Evaluation (G1-G6 + Strict 5-Branch Precedence)
# ---------------------------------------------------------------------------
def _compare_summary(
    summary: dict[str, Any],
    recomputed_verdict: str,
    recomputed_priority: int,
    recomputed_gates: dict[str, bool],
    recomputed_scalars: dict[str, float | None],
) -> tuple[bool, list[str]]:
    mismatches: list[str] = []
    if not isinstance(summary, dict):
        return False, ["summary_not_dict"]
    if summary.get("verdict") != recomputed_verdict:
        mismatches.append(f"verdict_mismatch(summary={summary.get('verdict')!r},recomputed={recomputed_verdict!r})")
    if "priority" in summary and summary["priority"] != recomputed_priority:
        mismatches.append(f"priority_mismatch(summary={summary['priority']!r},recomputed={recomputed_priority!r})")
    if "priority_label" in summary and summary["priority_label"] != PRIORITY_LABELS[recomputed_priority]:
        mismatches.append(f"priority_label_mismatch(summary={summary['priority_label']!r},recomputed={PRIORITY_LABELS[recomputed_priority]!r})")
    s_gates = summary.get("gates")
    if not isinstance(s_gates, dict):
        mismatches.append("summary_missing_gates")
    else:
        for g in ("G1", "G2", "G3", "G4", "G5", "G6"):
            if s_gates.get(g) is not recomputed_gates[g]:
                mismatches.append(f"gate_{g}_mismatch(summary={s_gates.get(g)!r},recomputed={recomputed_gates[g]!r})")
    s_scalars = summary.get("scalars")
    if s_scalars is not None:
        if not isinstance(s_scalars, dict):
            mismatches.append("summary_scalars_not_dict")
        else:
            for k, v in s_scalars.items():
                if k not in recomputed_scalars:
                    continue
                rv = recomputed_scalars[k]
                if rv is None and v is None:
                    continue
                if (rv is None) != (v is None):
                    mismatches.append(f"scalar_{k}_null_mismatch(summary={v!r},recomputed={rv!r})")
                elif not is_finite_num(v) or abs(float(v) - float(rv)) > 1e-6:
                    mismatches.append(f"scalar_{k}_mismatch(summary={v!r},recomputed={rv!r})")
    return len(mismatches) == 0, mismatches


def _route_verdict(
    primary_integrity_ok: bool,
    g6_ok: bool,
    g2_phys_pass: bool,
    g3_phys_pass: bool,
    g5_phys_pass: bool,
) -> tuple[int, str]:
    """Strict 5-branch IF / ELSE IF precedence (zero dead zones, zero fall-through)."""
    if not primary_integrity_ok:
        return 1, VERDICT_P1
    elif not g6_ok:
        return 2, VERDICT_P2
    elif g2_phys_pass and g3_phys_pass and g5_phys_pass:
        return 3, VERDICT_P3
    elif g2_phys_pass and g3_phys_pass and (not g5_phys_pass):
        return 4, VERDICT_P4A
    else:
        return 5, VERDICT_P4B


def evaluate_m13_4b(
    pre_exec: Any,
    g6_audit: Any,
    runs: dict[str, Any],
    summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not isinstance(runs, dict):
        runs = {}

    # --- Pre-exec checks ---
    pre_res = validate_pre_exec(pre_exec)

    # --- Validate all 10 primary runs ---
    prim_results: dict[str, dict[str, Any]] = {}
    g1_reasons: list[str] = list(pre_res["reasons"])
    for k in PRIMARY_KEYS:
        if k not in runs:
            g1_reasons.append(f"missing_primary_run:{k}")
            prim_results[k] = {"valid_schema": False, "g1_single_ok": False, "g1_reasons": ["missing_run"], "g4_single_ok": False, "g4_single_reasons": ["missing_run"], "obs": {}}
        else:
            r = validate_single_run(k, runs[k])
            prim_results[k] = r
            for reason in r["g1_reasons"]:
                g1_reasons.append(f"{k}:{reason}")

    # G1 evolution projection work refinement:
    # R1->R2 & R1->R2_y reported ONLY (not gated at fixed dt);
    # R2->dt2 on [0, 5.0] gated: non-increasing OR both < 1e-6.
    proj_work_refinement: dict[str, Any] = {}
    for coarse_k, fine_k, c_field, f_field, gated in (
        ("R1_A_close", "R2_A_close", "W_proj_evol_over_H0", "W_proj_evol_over_H0", False),
        ("R1_A_far", "R2_A_far", "W_proj_evol_over_H0", "W_proj_evol_over_H0", False),
        ("R1_C_rebound", "R2_C_rebound", "W_proj_evol_over_H0", "W_proj_evol_over_H0", False),
        ("R1_A_close", "R2_y_A_close", "W_proj_evol_over_H0", "W_proj_evol_over_H0", False),
        ("R2_A_close", "dt2_A_close", "W_proj_evol_t5_over_H0", "W_proj_evol_over_H0", True),
    ):
        if prim_results[coarse_k]["valid_schema"] and prim_results[fine_k]["valid_schema"]:
            vc = float(prim_results[coarse_k]["obs"][c_field])
            vf = float(prim_results[fine_k]["obs"][f_field])
            ok_mono = (vf <= vc + EQ_EPS) or (vc < 1e-6 and vf < 1e-6)
            proj_work_refinement[f"{coarse_k}_to_{fine_k}"] = {
                "coarse": vc, "fine": vf, "gated": gated, "non_increasing_or_sub_1e6": ok_mono,
            }
            if gated and not ok_mono:
                g1_reasons.append(f"proj_work_dt2_monotonicity_fail({coarse_k}_t5={vc:.4e}<{fine_k}={vf:.4e})")

    g1_pass = len(g1_reasons) == 0

    # --- G3 KK Spectral Analysis on primary R1 & R2 scored radiation runs (identical formula) ---
    kk_primary: dict[str, dict[str, Any]] = {}
    g3_int_reasons: list[str] = []
    for k in ("R1_A_close", "R1_A_far", "R2_A_close", "R2_A_far"):
        if prim_results[k]["valid_schema"]:
            obs = prim_results[k]["obs"]
            kk_primary[k] = analyze_kk_traces(runs[k].get("kk_traces"), obs["H0"], obs.get("W2_win_step"))
            if not kk_primary[k]["parseval_ok"]:
                g3_int_reasons.extend(f"{k}:{r}" for r in kk_primary[k]["reasons"])
        else:
            kk_primary[k] = {"ok": False, "parseval_ok": False, "reasons": ["invalid_run"]}
            g3_int_reasons.append(f"{k}:invalid_run")

    g3_integrity_ok = len(g3_int_reasons) == 0

    # --- G2: Topological unwinding, half-ball balance, post-fade z=0 cut & clock ---
    g2_int_reasons: list[str] = []
    g2_phys_reasons: list[str] = []
    signed_clock_sep: float | None = None
    sigma_t_close: float | None = None
    sigma_t_far: float | None = None

    ann_core_ready = all(prim_results[k]["valid_schema"] for k in ("R1_A_close", "R2_A_close", "R1_A_far", "R2_A_far"))
    if not ann_core_ready:
        g2_int_reasons.append("missing_or_invalid_ann_runs")
    else:
        t070_r1_c = prim_results["R1_A_close"]["obs"].get("t_070")
        t070_r2_c = prim_results["R2_A_close"]["obs"].get("t_070")
        t070_r1_f = prim_results["R1_A_far"]["obs"].get("t_070")
        t070_r2_f = prim_results["R2_A_far"]["obs"].get("t_070")

        # One-resolution-only crossing -> Priority 1
        if (t070_r1_c is None) != (t070_r2_c is None):
            g2_int_reasons.append(f"one_res_only_crossing_A_close(R1={t070_r1_c},R2={t070_r2_c})")
        if (t070_r1_f is None) != (t070_r2_f is None):
            g2_int_reasons.append(f"one_res_only_crossing_A_far(R1={t070_r1_f},R2={t070_r2_f})")

        # Clean no-crossing on both resolutions -> physical predicate False (NOT P1!)
        both_cross_c = (t070_r1_c is not None) and (t070_r2_c is not None)
        both_cross_f = (t070_r1_f is not None) and (t070_r2_f is not None)
        if not (both_cross_c and both_cross_f):
            if t070_r1_c is None and t070_r2_c is None:
                g2_phys_reasons.append("A_close_clean_no_crossing_d070")
            if t070_r1_f is None and t070_r2_f is None:
                g2_phys_reasons.append("A_far_clean_no_crossing_d070")
        else:
            assert t070_r1_c is not None and t070_r2_c is not None and t070_r1_f is not None and t070_r2_f is not None
            sigma_t_close = math.hypot(DT_REC_FPI, t070_r2_c - t070_r1_c)
            sigma_t_far = math.hypot(DT_REC_FPI, t070_r2_f - t070_r1_f)
            signed_clock_sep = (t070_r2_f - t070_r2_c) - (sigma_t_far + sigma_t_close)
            if not (signed_clock_sep >= 0.50 - EQ_EPS):
                g2_int_reasons.append(f"insufficient_signed_clock_sep({signed_clock_sep:.6f}<0.50)")

        for k in ("R2_A_close", "R2_A_far"):
            o = prim_results[k]["obs"]
            # Integrity: global triple charge vanishes & half-ball Omega_L charge-flux balance <= 0.02
            if not (abs(o["Q_dP_T"]) <= 0.02 + EQ_EPS and abs(o["Q_FF_T"]) <= 0.02 + EQ_EPS and o["B_U_T"] == 0):
                g2_int_reasons.append(f"{k}:global_charge_nonzero(QdP={o['Q_dP_T']:.4f},QFF={o['Q_FF_T']:.4f},BU={o['B_U_T']})")
            if not (o["half_ball_balance_err"] <= 0.02 + EQ_EPS):
                g2_int_reasons.append(f"{k}:half_ball_charge_flux_balance_fail({o['half_ball_balance_err']:.4f}>0.02)")

            # Physical cancellation predicates (P4b if violated when balance & global charge hold)
            if not (abs(o["dQ_mid"] - 1.0) <= 0.05 + EQ_EPS):
                g2_phys_reasons.append(f"{k}:midplane_transfer_fail({o['dQ_mid']:.4f})")
            if not (abs(o["dQ_outer"]) <= 0.02 + EQ_EPS):
                g2_phys_reasons.append(f"{k}:outer_charge_leak_fail({o['dQ_outer']:.4f})")

            # Fade predicates & STRICT POST-FADE gating of z=0 half-degree cut
            fade_h1_ok = o["H_chi1_over_H0"] < 0.15
            fade_pk_ok = o["peak_e_ratio"] < 0.10
            fade_tann_ok = o["t_ann"] is not None
            if fade_h1_ok and fade_pk_ok and fade_tann_ok:
                # Read z=0 cut ONLY when all 3 fade clauses pass!
                if not (o["min_z0_antipode_T"] >= 0.15 - EQ_EPS):
                    g2_int_reasons.append(f"{k}:post_fade_z0_cut_ambiguous({o['min_z0_antipode_T']:.4f}<0.15)")
                elif o.get("half_deg_L_T") is None or o.get("half_deg_R_T") is None:
                    g2_int_reasons.append(f"{k}:missing_endpoint_half_deg_despite_admissible_cut")
                else:
                    if not (o["half_deg_L_T"] == 0 and o["half_deg_R_T"] == 0):
                        g2_phys_reasons.append(f"{k}:nontrivial_half_deg({o['half_deg_L_T']},{o['half_deg_R_T']})")
            else:
                # Failed fade (e.g. bound oscillon): DO NOT read half-degrees; route NOTHING from z=0 cut to P1!
                if not fade_h1_ok:
                    g2_phys_reasons.append(f"{k}:late_H_chi1_fail({o['H_chi1_over_H0']:.4f}>=0.15)")
                if not fade_pk_ok:
                    g2_phys_reasons.append(f"{k}:late_peak_e_fail({o['peak_e_ratio']:.4f}>=0.10)")
                if not fade_tann_ok:
                    g2_phys_reasons.append(f"{k}:censored_t_ann")

    g2_integrity_ok = len(g2_int_reasons) == 0
    g2_phys_pass = len(g2_phys_reasons) == 0
    g2_pass = g2_integrity_ok and g2_phys_pass

    # --- G3 Physical Predicates on R2 A_close & R2 A_far ---
    g3_phys_reasons: list[str] = []
    if g3_integrity_ok and prim_results["R2_A_close"]["valid_schema"] and prim_results["R2_A_far"]["valid_schema"]:
        for k in ("R2_A_close", "R2_A_far"):
            o = prim_results[k]["obs"]
            kk = kk_primary[k]
            if not (o["W2_over_H0"] >= 0.65 - EQ_EPS):
                g3_phys_reasons.append(f"{k}:W2_over_H0_fail({o['W2_over_H0']:.6f}<0.65)")
            if not (kk["W2_win_step_over_H0"] >= 0.25 - EQ_EPS and kk["denom_pos"] > 0.0):
                g3_phys_reasons.append(f"{k}:W2_win_fail(frac={kk['W2_win_step_over_H0']:.6f},pos={kk['denom_pos']:.4e})")
            if not (kk["kk_verified_pos_share"] >= 0.60 - EQ_EPS):
                g3_phys_reasons.append(f"{k}:kk_verified_share_fail({kk['kk_verified_pos_share']:.6f}<0.60)")
    else:
        g3_phys_reasons.append("g3_integrity_unavailable")

    g3_phys_pass = len(g3_phys_reasons) == 0
    g3_pass = g3_integrity_ok and g3_phys_pass

    # --- G5: Like-charge repulsive control (evaluated before G4 so G4 can check R1/R2 C_rebound event agreement) ---
    g5_int_reasons: list[str] = []
    g5_phys_reasons: list[str] = []
    g5_run_evals: dict[str, dict[str, Any]] = {}
    for k in ("R1_C_rebound", "R2_C_rebound"):
        if not prim_results[k]["valid_schema"]:
            g5_int_reasons.append(f"{k}:missing_or_invalid")
            continue
        o = prim_results[k]["obs"]
        if not (o["global_Q_max_dev_2"] <= 0.02 + EQ_EPS and o["global_Q_FF_max_dev_2"] <= 0.02 + EQ_EPS and o["all_B_U_two"]):
            g5_int_reasons.append(f"{k}:global_Q_plus2_cons_fail(dev={o['global_Q_max_dev_2']:.4f},BU_T={o['B_U_T']})")
        ev = _eval_c_rebound_physical(o)
        g5_run_evals[k] = ev
        for r in ev["reasons"]:
            g5_phys_reasons.append(f"{k}:{r}")

    g5_integrity_ok = len(g5_int_reasons) == 0
    g5_phys_pass = (len(g5_run_evals) == 2) and (len(g5_phys_reasons) == 0)
    g5_pass = g5_integrity_ok and g5_phys_pass

    # --- G4: Refinement, high-k, width, A_far/C_rebound R1/R2 event agreement & outer-boundary checks ---
    g4_reasons: list[str] = []
    for k in PRIMARY_KEYS:
        for r in prim_results[k]["g4_single_reasons"]:
            g4_reasons.append(f"{k}:{r}")

    # high-k R1 -> R2 on A_close: non-growing OR both < 1e-4
    if prim_results["R1_A_close"]["valid_schema"] and prim_results["R2_A_close"]["valid_schema"]:
        hk_r1 = prim_results["R1_A_close"]["obs"]["max_high_k_frac"]
        hk_r2 = prim_results["R2_A_close"]["obs"]["max_high_k_frac"]
        if not (hk_r2 <= hk_r1 + EQ_EPS or (hk_r1 < 1e-4 and hk_r2 < 1e-4)):
            g4_reasons.append(f"high_k_grew_R1_to_R2(R1={hk_r1:.5f}<R2={hk_r2:.5f})")

    # Refinement pairs on A_close
    ref_specs = (
        ("R1_A_close", "R2_A_close", False, 0.05, 0.25),
        ("R1_A_close", "R2_y_A_close", False, 0.05, 0.25),
        ("R1_A_close", "R3_A_close", False, 0.05, 0.25),
        ("R2_A_close", "dt2_A_close", True, 0.02, 0.10),
    )
    for k_a, k_b, use_p5, frac_tol, tann_tol in ref_specs:
        if not (prim_results[k_a]["valid_schema"] and prim_results[k_b]["valid_schema"]):
            g4_reasons.append(f"ref_missing_pair:{k_a}_vs_{k_b}")
            continue
        oa = prim_results[k_a]["obs"]
        ob = prim_results[k_b]["obs"]
        w2_a = oa["W2_over_H0_p5"] if use_p5 else oa["W2_over_H0"]
        w2_b = ob["W2_over_H0"]
        h1_a = oa["H_chi1_over_H0_p5"] if use_p5 else oa["H_chi1_over_H0"]
        h1_b = ob["H_chi1_over_H0"]

        if use_p5:
            # On R2 -> dt2 prefix [0, 5.0]: compare unwinding event status ONLY when t_ann_R2 <= 4.25
            ta_full = oa["t_ann"]
            if ta_full is not None and ta_full <= 4.25 + EQ_EPS:
                ta = oa["t_ann_p5"]
                tb = ob["t_ann"]
                if (ta is None) != (tb is None):
                    g4_reasons.append(f"one_sided_unwinding:{k_a}({ta})_vs_{k_b}({tb})")
                elif ta is not None and tb is not None:
                    if not (abs(ta - tb) <= tann_tol + EQ_EPS):
                        g4_reasons.append(f"ref_t_ann_diff:{k_a}_vs_{k_b}({abs(ta-tb):.6f}>{tann_tol})")
        else:
            ta = oa["t_ann"]
            tb = ob["t_ann"]
            if (ta is None) != (tb is None):
                g4_reasons.append(f"one_sided_unwinding:{k_a}({ta})_vs_{k_b}({tb})")
            elif ta is not None and tb is not None:
                if not (abs(ta - tb) <= tann_tol + EQ_EPS):
                    g4_reasons.append(f"ref_t_ann_diff:{k_a}_vs_{k_b}({abs(ta-tb):.6f}>{tann_tol})")

        if not (abs(w2_a - w2_b) <= frac_tol + EQ_EPS):
            g4_reasons.append(f"ref_W2_diff:{k_a}_vs_{k_b}({abs(w2_a-w2_b):.6f}>{frac_tol})")
        if not (abs(h1_a - h1_b) <= frac_tol + EQ_EPS):
            g4_reasons.append(f"ref_H_chi1_diff:{k_a}_vs_{k_b}({abs(h1_a-h1_b):.6f}>{frac_tol})")

    # R1 / R2 event-status agreement on A_far (unwinding event) -> P1 if disagreement
    if prim_results["R1_A_far"]["valid_schema"] and prim_results["R2_A_far"]["valid_schema"]:
        ta_f1 = prim_results["R1_A_far"]["obs"]["t_ann"]
        ta_f2 = prim_results["R2_A_far"]["obs"]["t_ann"]
        if (ta_f1 is None) != (ta_f2 is None):
            g4_reasons.append(f"A_far_R1_R2_unwinding_disagreement(R1={ta_f1},R2={ta_f2})")

    # R1 / R2 event-status & out-of-core side-of-limit agreement on C_rebound -> P1 if disagreement
    if "R1_C_rebound" in g5_run_evals and "R2_C_rebound" in g5_run_evals:
        if g5_run_evals["R1_C_rebound"]["rebound_event"] != g5_run_evals["R2_C_rebound"]["rebound_event"]:
            g4_reasons.append(
                f"C_rebound_R1_R2_event_disagreement(R1={g5_run_evals['R1_C_rebound']['rebound_event']},R2={g5_run_evals['R2_C_rebound']['rebound_event']})"
            )
        if g5_run_evals["R1_C_rebound"]["ooc_ok"] != g5_run_evals["R2_C_rebound"]["ooc_ok"]:
            g4_reasons.append(
                f"C_rebound_R1_R2_out_of_core_disagreement(R1_ok={g5_run_evals['R1_C_rebound']['ooc_ok']},R2_ok={g5_run_evals['R2_C_rebound']['ooc_ok']})"
            )

    g4_pass = len(g4_reasons) == 0

    # --- G6: Independent 2nd-agent audit on R1 grid (A_close, C_rebound) ---
    g6_reasons: list[str] = []
    g6_native_dt: float | None = None
    if not isinstance(g6_audit, dict):
        g6_reasons.append("missing_g6_audit_meta")
    else:
        if g6_audit.get("equation_to_code_fidelity_ok") is not True:
            g6_reasons.append("g6_equation_to_code_fidelity_fail")
        if g6_audit.get("uncorrected_bug_exposed") is not False:
            g6_reasons.append("g6_uncorrected_bug_exposed")
        if g6_audit.get("native_dt_pinned_pre_exec") is not True:
            g6_reasons.append("g6_native_dt_not_pinned_pre_exec")
        ndt = g6_audit.get("native_dt_fpi")
        if not (is_finite_num(ndt) and abs(float(ndt) - G6_NATIVE_DT_FPI) <= 1e-12):
            g6_reasons.append(f"g6_bad_native_dt({ndt}!={G6_NATIVE_DT_FPI})")
        else:
            g6_native_dt = float(ndt)

    g6_results: dict[str, dict[str, Any]] = {}
    for k in G6_KEYS:
        if k not in runs:
            g6_reasons.append(f"missing_g6_run:{k}")
            g6_results[k] = {"valid_schema": False, "g1_single_ok": False, "g1_reasons": ["missing_run"], "g4_single_ok": False, "g4_single_reasons": ["missing_run"], "obs": {}}
        else:
            r = validate_single_run(k, runs[k], g6_native_dt=g6_native_dt)
            g6_results[k] = r
            for reason in r["g1_reasons"]:
                g6_reasons.append(f"{k}:g1:{reason}")
            for reason in r["g4_single_reasons"]:
                g6_reasons.append(f"{k}:g4:{reason}")

    # G6_A_close native integrity + matched dt=0.005 KK Parseval + comparison vs primary R1_A_close
    kk_g6_a: dict[str, Any] = {"ok": False, "parseval_ok": False, "reasons": ["not_run"]}
    if g6_results["G6_A_close"]["valid_schema"]:
        og6 = g6_results["G6_A_close"]["obs"]
        if not (abs(og6["Q_dP_T"]) <= 0.02 + EQ_EPS and abs(og6["Q_FF_T"]) <= 0.02 + EQ_EPS and og6["B_U_T"] == 0):
            g6_reasons.append("G6_A_close:global_charge_nonzero")
        if not (og6["half_ball_balance_err"] <= 0.02 + EQ_EPS):
            g6_reasons.append(f"G6_A_close:half_ball_balance_fail({og6['half_ball_balance_err']:.4f}>0.02)")
        g6_fade_all = (og6["H_chi1_over_H0"] < 0.15) and (og6["peak_e_ratio"] < 0.10) and (og6["t_ann"] is not None)
        if g6_fade_all and not (og6["min_z0_antipode_T"] >= 0.15 - EQ_EPS):
            g6_reasons.append(f"G6_A_close:post_fade_z0_cut_ambiguous({og6['min_z0_antipode_T']:.4f})")

        kk_g6_a = analyze_kk_traces(runs["G6_A_close"].get("kk_traces"), og6["H0"], og6.get("W2_win_step"))
        if not kk_g6_a["parseval_ok"]:
            g6_reasons.extend(f"G6_A_close:kk:{r}" for r in kk_g6_a["reasons"])

        if prim_results["R1_A_close"]["valid_schema"] and kk_primary["R1_A_close"].get("parseval_ok") and kk_g6_a["parseval_ok"]:
            or1 = prim_results["R1_A_close"]["obs"]
            kkr1 = kk_primary["R1_A_close"]

            # Event / censor pairing
            if (og6["t_ann"] is None) != (or1["t_ann"] is None):
                g6_reasons.append(f"G6_A_close:t_ann_censor_mismatch(G6={og6['t_ann']},R1={or1['t_ann']})")
            elif og6["t_ann"] is not None and or1["t_ann"] is not None:
                if not (abs(og6["t_ann"] - or1["t_ann"]) <= 0.25 + EQ_EPS):
                    g6_reasons.append(f"G6_A_close:t_ann_diff({abs(og6['t_ann']-or1['t_ann']):.6f}>0.25)")

            if (og6.get("t_070") is None) != (or1.get("t_070") is None):
                g6_reasons.append(f"G6_A_close:capture_pairing_mismatch(G6={og6.get('t_070')},R1={or1.get('t_070')})")

            # Quantitative absolute tolerances (<= 0.05 even on same side of limits!)
            for label, va, vb in (
                ("W2_over_H0", og6["W2_over_H0"], or1["W2_over_H0"]),
                ("H_chi1_over_H0", og6["H_chi1_over_H0"], or1["H_chi1_over_H0"]),
                ("kk_verified_pos_share", kk_g6_a["kk_verified_pos_share"], kkr1["kk_verified_pos_share"]),
            ):
                if not (abs(va - vb) <= 0.05 + EQ_EPS):
                    g6_reasons.append(f"G6_A_close:{label}_diff({abs(va-vb):.6f}>0.05)")

            # Same side of EVERY shared primary G2/G3 limit (post-fade rule respected!)
            def _a_side_preds(o: dict[str, Any], kk: dict[str, Any]) -> dict[str, bool]:
                fade_ok = (o["H_chi1_over_H0"] < 0.15) and (o["peak_e_ratio"] < 0.10) and (o["t_ann"] is not None)
                hd_zero = bool(fade_ok and o.get("half_deg_L_T") == 0 and o.get("half_deg_R_T") == 0)
                return {
                    "g2_capture": o.get("t_070") is not None,
                    "g2_dQ_mid": abs(o["dQ_mid"] - 1.0) <= 0.05 + EQ_EPS,
                    "g2_dQ_outer": abs(o["dQ_outer"]) <= 0.02 + EQ_EPS,
                    "g2_H_chi1_lt_015": o["H_chi1_over_H0"] < 0.15,
                    "g2_peak_e_lt_010": o["peak_e_ratio"] < 0.10,
                    "g2_t_ann_finite": o["t_ann"] is not None,
                    "g2_post_fade_half_deg_zero": hd_zero,
                    "g3_W2_ge_065": o["W2_over_H0"] >= 0.65 - EQ_EPS,
                    "g3_W2_win_ge_025": (kk["W2_win_step_over_H0"] >= 0.25 - EQ_EPS and kk["denom_pos"] > 0.0),
                    "g3_kk_share_ge_060": kk["kk_verified_pos_share"] >= 0.60 - EQ_EPS,
                }

            preds_g6 = _a_side_preds(og6, kk_g6_a)
            preds_r1 = _a_side_preds(or1, kkr1)
            for pname in preds_g6:
                if preds_g6[pname] != preds_r1[pname]:
                    g6_reasons.append(f"G6_A_close:opposite_side_{pname}(G6={preds_g6[pname]},R1={preds_r1[pname]})")

    # G6_C_rebound native integrity + comparison vs primary R1_C_rebound
    if g6_results["G6_C_rebound"]["valid_schema"]:
        og6c = g6_results["G6_C_rebound"]["obs"]
        if not (og6c["global_Q_max_dev_2"] <= 0.02 + EQ_EPS and og6c["global_Q_FF_max_dev_2"] <= 0.02 + EQ_EPS and og6c["all_B_U_two"]):
            g6_reasons.append("G6_C_rebound:global_Q_plus2_cons_fail")

        if prim_results["R1_C_rebound"]["valid_schema"]:
            or1c = prim_results["R1_C_rebound"]["obs"]
            if (og6c.get("d_rebound") is None) != (or1c.get("d_rebound") is None):
                g6_reasons.append("G6_C_rebound:pair_resolution_mismatch_d_rebound")
            elif og6c.get("d_rebound") is not None and or1c.get("d_rebound") is not None:
                diff_d = abs(og6c["d_rebound"] - or1c["d_rebound"])
                if not (diff_d <= 0.05 + EQ_EPS):
                    g6_reasons.append(f"G6_C_rebound:d_rebound_diff({diff_d:.6f}>0.05)")

            if (og6c.get("out_of_core_frac") is None) != (or1c.get("out_of_core_frac") is None):
                g6_reasons.append("G6_C_rebound:pair_resolution_mismatch_out_of_core")
            elif og6c.get("out_of_core_frac") is not None and or1c.get("out_of_core_frac") is not None:
                diff_ooc = abs(og6c["out_of_core_frac"] - or1c["out_of_core_frac"])
                if not (diff_ooc <= 0.05 + EQ_EPS):
                    g6_reasons.append(f"G6_C_rebound:out_of_core_diff({diff_ooc:.6f}>0.05)")

            ev_g6 = _eval_c_rebound_physical(og6c)
            ev_r1 = g5_run_evals["R1_C_rebound"]
            for pname in ("half_ok", "reb_min_ok", "reb_init_ok", "ooc_ok", "pass"):
                if ev_g6[pname] != ev_r1[pname]:
                    g6_reasons.append(f"G6_C_rebound:opposite_side_g5_{pname}(G6={ev_g6[pname]},R1={ev_r1[pname]})")

    g6_audit_pass = len(g6_reasons) == 0

    # --- Recomputed key scalars ---
    r2c_obs = prim_results["R2_A_close"]["obs"] if prim_results["R2_A_close"]["valid_schema"] else {}
    r2f_obs = prim_results["R2_A_far"]["obs"] if prim_results["R2_A_far"]["valid_schema"] else {}
    r2reb_obs = prim_results["R2_C_rebound"]["obs"] if prim_results["R2_C_rebound"]["valid_schema"] else {}
    r2c_kk = kk_primary.get("R2_A_close", {})
    r2f_kk = kk_primary.get("R2_A_far", {})

    t_ann_c = r2c_obs.get("t_ann")
    t_ann_f = r2f_obs.get("t_ann")
    t_ann_diff = (float(t_ann_f) - float(t_ann_c)) if (t_ann_c is not None and t_ann_f is not None) else None

    scalars: dict[str, float | None] = {
        "R2_A_close_W2_over_H0": r2c_obs.get("W2_over_H0"),
        "R2_A_close_H_chi1_over_H0": r2c_obs.get("H_chi1_over_H0"),
        "R2_A_close_W2_win_over_H0": r2c_kk.get("W2_win_step_over_H0"),
        "R2_A_close_kk_verified_pos_share": r2c_kk.get("kk_verified_pos_share"),
        "R2_A_close_singlet_pos_share": r2c_kk.get("singlet_pos_share"),
        "R2_A_close_t_ann": t_ann_c,
        "R2_A_far_W2_over_H0": r2f_obs.get("W2_over_H0"),
        "R2_A_far_H_chi1_over_H0": r2f_obs.get("H_chi1_over_H0"),
        "R2_A_far_W2_win_over_H0": r2f_kk.get("W2_win_step_over_H0"),
        "R2_A_far_kk_verified_pos_share": r2f_kk.get("kk_verified_pos_share"),
        "R2_A_far_singlet_pos_share": r2f_kk.get("singlet_pos_share"),
        "R2_A_far_t_ann": t_ann_f,
        "t_ann_diff": t_ann_diff,
        "signed_clock_sep": signed_clock_sep,
        "R2_C_rebound_d0": r2reb_obs.get("d0"),
        "R2_C_rebound_d_late": r2reb_obs.get("d_late"),
        "R2_C_rebound_d_rebound": r2reb_obs.get("d_rebound"),
        "R2_C_rebound_out_of_core_frac": r2reb_obs.get("out_of_core_frac"),
    }

    # --- Strict 5-Branch IF / ELSE IF Precedence (raw recomputation first) ---
    primary_integrity_ok = (
        g1_pass
        and g2_integrity_ok
        and g3_integrity_ok
        and g4_pass
        and g5_integrity_ok
    )

    raw_priority, raw_verdict = _route_verdict(
        primary_integrity_ok, g6_audit_pass, g2_phys_pass, g3_phys_pass, g5_phys_pass
    )
    raw_gates = {
        "G1": g1_pass,
        "G2": g2_pass,
        "G3": g3_pass,
        "G4": g4_pass,
        "G5": g5_pass,
        "G6": g6_audit_pass,
    }

    # --- Summary tamper / reproduction check (Priority 2 if mismatched & primary clean) ---
    summary_match_ok = True
    summary_mismatches: list[str] = []
    if summary is not None:
        summary_match_ok, summary_mismatches = _compare_summary(
            summary, raw_verdict, raw_priority, raw_gates, scalars
        )

    g6_pass = g6_audit_pass and summary_match_ok
    priority, verdict = _route_verdict(
        primary_integrity_ok, g6_pass, g2_phys_pass, g3_phys_pass, g5_phys_pass
    )

    failed_physical_predicates: list[str] = []
    if not g2_phys_pass:
        failed_physical_predicates.extend(f"G2:{r}" for r in g2_phys_reasons)
    if not g3_phys_pass:
        failed_physical_predicates.extend(f"G3:{r}" for r in g3_phys_reasons)
    if not g5_phys_pass:
        failed_physical_predicates.extend(f"G5:{r}" for r in g5_phys_reasons)

    return {
        "schema_version": SCHEMA_VERSION,
        "verdict": verdict,
        "priority": priority,
        "priority_label": PRIORITY_LABELS[priority],
        "gates": {
            "G1": g1_pass,
            "G2": g2_pass,
            "G3": g3_pass,
            "G4": g4_pass,
            "G5": g5_pass,
            "G6": g6_pass,
        },
        "primary_integrity_ok": primary_integrity_ok,
        "g2_integrity_ok": g2_integrity_ok,
        "g2_phys_pass": g2_phys_pass,
        "g3_integrity_ok": g3_integrity_ok,
        "g3_phys_pass": g3_phys_pass,
        "g5_integrity_ok": g5_integrity_ok,
        "g5_phys_pass": g5_phys_pass,
        "g6_audit_pass": g6_audit_pass,
        "summary_match_ok": summary_match_ok,
        "failed_physical_predicates": failed_physical_predicates,
        "reasons": {
            "G1": g1_reasons,
            "G2_integrity": g2_int_reasons,
            "G2_physical": g2_phys_reasons,
            "G3_integrity": g3_int_reasons,
            "G3_physical": g3_phys_reasons,
            "G4": g4_reasons,
            "G5_integrity": g5_int_reasons,
            "G5_physical": g5_phys_reasons,
            "G6": g6_reasons,
            "summary_mismatches": summary_mismatches,
        },
        "scalars": scalars,
        "diagnostics": {
            "proj_work_refinement": proj_work_refinement,
            "half_ball_balance_err": {
                k: prim_results[k]["obs"].get("half_ball_balance_err")
                for k in ("R1_A_close", "R1_A_far", "R2_A_close", "R2_A_far")
                if prim_results[k]["valid_schema"]
            },
            "parseval": {
                k: {
                    "res_err": kk_primary[k].get("parseval_res_err"),
                    "closure_err": kk_primary[k].get("parseval_closure_err"),
                }
                for k in ("R1_A_close", "R1_A_far", "R2_A_close", "R2_A_far")
            },
        },
        "clock": {
            "sigma_t_close": sigma_t_close,
            "sigma_t_far": sigma_t_far,
            "signed_clock_sep": signed_clock_sep,
        },
    }


# ---------------------------------------------------------------------------
# Receipt SHA-256 Verification & Data Directory Loader
# ---------------------------------------------------------------------------
def verify_receipt(data_dir: Path, receipt: Any, summary_path: Path | None = None) -> tuple[bool, list[str]]:
    errs: list[str] = []
    if not isinstance(receipt, dict) or not isinstance(receipt.get("files"), dict):
        return False, ["invalid_receipt_structure"]
    files_map: dict[str, Any] = receipt["files"]
    required_rel = ["pre_exec.json", "g6_audit.json"] + [f"raw/{k}.json" for k in ALL_KEYS]
    for rel in required_rel:
        if rel not in files_map:
            errs.append(f"receipt_missing_entry:{rel}")
    for rel, meta in files_map.items():
        p = data_dir / rel
        raw = _read_raw_or_gz_bytes(p)
        if raw is None:
            errs.append(f"receipt_file_not_found:{rel}")
            continue
        sha = hashlib.sha256(raw).hexdigest()
        if not isinstance(meta, dict):
            errs.append(f"receipt_bad_meta:{rel}")
            continue
        if meta.get("sha256") != sha:
            errs.append(f"receipt_sha256_mismatch:{rel}")
        if "bytes" in meta and meta["bytes"] != len(raw):
            errs.append(f"receipt_bytes_mismatch:{rel}")
    if summary_path is not None and summary_path.is_file():
        try:
            rel_sum = str(summary_path.resolve().relative_to(data_dir.resolve()))
            if rel_sum in files_map:
                raw_s = summary_path.read_bytes()
                if files_map[rel_sum].get("sha256") != hashlib.sha256(raw_s).hexdigest():
                    errs.append(f"receipt_summary_sha256_mismatch:{rel_sum}")
        except ValueError:
            pass
    return len(errs) == 0, errs


def load_data_dir(data_dir: Path) -> tuple[Any, Any, dict[str, Any]]:
    pre_path = data_dir / "pre_exec.json"
    g6_path = data_dir / "g6_audit.json"
    pre_exec = strict_json_load_file(pre_path) if pre_path.is_file() else None
    g6_audit = strict_json_load_file(g6_path) if g6_path.is_file() else None
    runs: dict[str, Any] = {}
    for k in ALL_KEYS:
        p = data_dir / "raw" / f"{k}.json"
        if p.is_file() or p.with_suffix(p.suffix + ".gz").is_file():
            runs[k] = strict_json_load_file(p)
    return pre_exec, g6_audit, runs


# ---------------------------------------------------------------------------
# Synthetic Realistic Dataset Generator & Exposing Mutation Suite
# ---------------------------------------------------------------------------
def _synth_hankel_wave_pair(
    t: np.ndarray,
    mass_fpi: float,
    ell: int,
    omega_center: float,
    omega_width: float,
    target_w2_win: float,
    phase_sign: float = +1.0,
    phase_bias: float = 0.0,
    inject_jump_rad: float = 0.0,
    kmin_phase_override: float | None = None,
    phase_component: str = "E",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Construct realistic outgoing/inward spherical-Hankel h_ell^(1)(k r) wave pairs
    (E_r1, F_r1, E_r2, F_r2) on [1.50, 9.50] whose Hann-windowed DFT satisfies:
      - exact Phi_ell(sqrt(omega^2 - M_c^2)) phase advance from r1 to r2 across all k >= k_min,
      - exact time-vs-spectral Parseval identity,
      - positive outward power E2 * F2 >= 0 on shell r2.
    """
    n_w = len(t)
    dt = float(t[1] - t[0])
    w = np.sin(math.pi * np.arange(n_w, dtype=np.float64) / float(n_w - 1)) ** 2
    omega = 2.0 * math.pi * np.fft.rfftfreq(n_w, d=dt)

    spec1 = np.zeros(len(omega), dtype=np.complex128)
    spec2 = np.zeros(len(omega), dtype=np.complex128)
    t_mid = 0.5 * (t[0] + t[-1])

    above = np.where(omega > mass_fpi)[0]
    k_min = int(above[0]) if len(above) > 0 else len(omega)

    for k in range(k_min, len(omega)):
        om = float(omega[k])
        # Keep clean finite amplitude from k_min upward so sequential unwrapping is exact
        amp = math.exp(-0.5 * ((om - omega_center) / omega_width) ** 2)
        if k == k_min:
            amp = max(amp, 0.08 if kmin_phase_override is not None else 1e-2)
        elif amp < 1e-6:
            continue
        k_disp = math.sqrt(om * om - mass_fpi * mass_fpi)
        if k == k_min and kmin_phase_override is not None:
            dphi = float(kmin_phase_override)
        else:
            dphi = phase_sign * (hankel_phase_advance(ell, k_disp, R1_SHELL_FPI, R2_SHELL_FPI) + phase_bias * om)
        if inject_jump_rad != 0.0 and k >= k_min + 2:
            dphi += inject_jump_rad
        carrier = np.exp(-1j * om * (t_mid - t[0]))
        spec1[k] = amp * carrier
        spec2[k] = amp * carrier * np.exp(-1j * dphi)

    x1 = np.fft.irfft(spec1, n=n_w)
    x2 = np.fft.irfft(spec2, n=n_w)

    # Set E = F = x on shell 2 (exact positive Poynting power x2^2) and test distinct
    # non-phase component on shell 1 when phase_component == "F" (e.g. vec_th)
    raw_win = float(dt * np.sum((w * x2) ** 2))
    scale = math.sqrt(target_w2_win / raw_win) if (raw_win > 0.0 and target_w2_win > 0.0) else 0.0
    x1 *= scale
    x2 *= scale
    if phase_component == "F":
        # Corrupt E_r1 phase slightly while keeping F_r1/F_r2 exact h_ell^(1), proving
        # the verifier reads C12 strictly from F for vec_th!
        e1 = -x1.copy()
        f1 = x1.copy()
        e2 = x2.copy()
        f2 = x2.copy()
        return e1, f1, e2, f2
    return x1.copy(), x1.copy(), x2.copy(), x2.copy()


def _make_synth_kk_traces(
    H0: float,
    w2_win_frac: float = 0.40,
    pion_frac: float = 0.55,
    pion_ell: int = 1,
    pion_omega_center: float = 4.2,
    vec1_frac: float = 0.35,
    vec1_id: str = "vec_n1_th_l1_p0",
    vec1_ell: int = 1,
    vec1_phase_comp: str | None = "F",
    singlet_frac: float = 0.07,
    rem_frac: float = 0.03,
    phase_bias: float = 0.0,
    phase_sign: float = +1.0,
    inject_jump_rad: float = 0.0,
    pion_kmin_phase_override: float | None = None,
) -> tuple[dict[str, Any], float]:
    dt = KK_DT_FPI
    n_w = KK_NW
    t = KK_T_START_FPI + np.arange(n_w, dtype=np.float64) * dt
    w = np.sin(math.pi * np.arange(n_w, dtype=np.float64) / float(n_w - 1)) ** 2
    w2 = w * w

    tot_target = w2_win_frac * H0
    e1_p, f1_p, e2_p, f2_p = _synth_hankel_wave_pair(
        t, M_PI_FPI, pion_ell, pion_omega_center, 1.4, tot_target * pion_frac,
        phase_sign=phase_sign, phase_bias=phase_bias, inject_jump_rad=inject_jump_rad,
        kmin_phase_override=pion_kmin_phase_override, phase_component="E",
    )
    eff_vec_pc = vec1_phase_comp if vec1_phase_comp is not None else ("F" if ("_th_" in vec1_id or "_TM" in vec1_id) else "E")
    e1_v, f1_v, e2_v, f2_v = _synth_hankel_wave_pair(
        t, M1_VEC_FPI_REF, vec1_ell, 11.2, 1.6, tot_target * vec1_frac,
        phase_sign=phase_sign, phase_bias=phase_bias, inject_jump_rad=inject_jump_rad, phase_component=eff_vec_pc,
    )
    e1_s, f1_s, e2_s, f2_s = _synth_hankel_wave_pair(
        t, 0.0, 0, 4.5, 1.2, tot_target * singlet_frac,
        phase_sign=+1.0, phase_bias=0.0, inject_jump_rad=0.0, phase_component="E",
    )

    rem_env = w2.copy()
    rem_norm = float(dt * np.sum(w2 * rem_env))
    rem_flux = rem_env * ((tot_target * rem_frac) / rem_norm) if (rem_norm > 0.0 and rem_frac > 0.0) else np.zeros(n_w)

    p2_tot = e2_p * f2_p + e2_v * f2_v + e2_s * f2_s + rem_flux
    w2_win_step = float(dt * np.sum(w2 * p2_tot))

    kk_dict = {
        "r1_fpi": R1_SHELL_FPI,
        "r2_fpi": R2_SHELL_FPI,
        "t_start_fpi": KK_T_START_FPI,
        "t_end_fpi": KK_T_END_FPI,
        "dt_fpi": dt,
        "N_w": n_w,
        "t": [round(float(v), 9) for v in t],
        "kk_masses_fpi": {
            "pion": round(M_PI_FPI, 6),
            "singlet": 0.0,
            "vector": [M1_VEC_FPI_REF, 14.2, 20.1, 26.0, 31.9],
        },
        "channels": [
            {
                "id": f"pion_n0_y_l{pion_ell}_p0",
                "species": "pion",
                "n": 0,
                "ell": pion_ell,
                "mass_fpi": round(M_PI_FPI, 6),
                "phase_component": "E",
                "E_r1": e1_p.tolist(),
                "F_r1": f1_p.tolist(),
                "E_r2": e2_p.tolist(),
                "F_r2": f2_p.tolist(),
            },
            {
                "id": vec1_id,
                "species": "vector",
                "n": 1,
                "ell": vec1_ell,
                "mass_fpi": M1_VEC_FPI_REF,
                "phase_component": vec1_phase_comp,
                "E_r1": e1_v.tolist(),
                "F_r1": f1_v.tolist(),
                "E_r2": e2_v.tolist(),
                "F_r2": f2_v.tolist(),
            },
            {
                "id": "singlet_n0_y_l0_p0",
                "species": "singlet",
                "n": 0,
                "ell": 0,
                "mass_fpi": 0.0,
                "phase_component": "E",
                "E_r1": e1_s.tolist(),
                "F_r1": f1_s.tolist(),
                "E_r2": e2_s.tolist(),
                "F_r2": f2_s.tolist(),
            },
        ],
        "remainder_flux_r2": rem_flux.tolist(),
    }
    return kk_dict, w2_win_step


def _make_synth_run(
    run_key: str,
    *,
    H0: float = 16.0,
    w2_end_frac: float = 0.78,
    h1_end_frac: float = 0.05,
    peak_e_end_ratio: float = 0.04,
    t_cross: float | None = None,
    t_ann_center: float | None = None,
    no_capture: bool = False,
    oscillon: bool = False,
    oscillon_z0_antipode_T: float = 0.90,
    rebound_merger: bool = False,
    d_min_rebound: float = 0.72,
    d_rebound_target: float = 0.90,
    out_of_core_target: float = 0.08,
    w_proj_evol_frac: float = 2e-4,
    max_hik: float = 0.004,
    kk_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    spec = ROSTER[run_key]
    role = spec["role"]
    dt_solver = float(spec["dt_solver_fpi"])
    T_fpi = float(spec["T_fpi"])
    n_snap = int(round(T_fpi / DT_REC_FPI)) + 1
    t = np.arange(n_snap, dtype=np.float64) * DT_REC_FPI

    grid = {
        "Nr": spec["Nr"],
        "Nz": spec["Nz"],
        "Ny": spec["Ny"],
        "R_cigar": spec["R_cigar"],
        "Y_cigar": Y_CIGAR,
        "h_rz_cigar": spec["h_rz_cigar"],
        "dy_cigar": spec["dy_cigar"],
        "dt_solver_fpi": dt_solver,
        "dt_rec_fpi": DT_REC_FPI,
        "T_fpi": T_fpi,
    }

    w_proj_tot = w_proj_evol_frac * H0
    w_proj_cum = w_proj_tot * (t / T_fpi)
    high_k_arr = max_hik * (0.5 + 0.5 * np.sin(0.5 * math.pi * t / T_fpi))
    min_w_cigar = 5.0 * float(spec["h_rz_cigar"])

    if role == "single":
        h_com_0 = 0.992 * H0
        w_com = 0.005 * H0 * (t / T_fpi)
        h_com = h_com_0 - w_com + 2e-4 * H0 * np.sin(t)
        snap_bal_com = float(np.max(np.abs((h_com + w_com) - h_com[0]))) / H0
        z_core = V_SINGLE * t + 0.008 * np.sin(0.7 * t)
        series = {
            "t": [round(float(v), 6) for v in t],
            "H_chi1": None, "H_chi2": None, "W_chi1": None, "W_chi2": None,
            "H_com": h_com.tolist(), "W_com": w_com.tolist(),
            "P2_out": None, "P2_in": None, "W2_in": None, "max_e_chi1": None,
            "Q_dP": (1.0 + 0.002 * np.cos(t)).tolist(),
            "Q_FF": (1.0 + 0.001 * np.cos(t)).tolist(),
            "B_U": [1] * n_snap,
            "Q_dP_left": None, "Q_dP_right": None, "Q_dP_omega_L": None,
            "half_deg_L": None, "half_deg_R": None,
            "F_mid": None, "Q_mid_cum": None, "F_outer": None, "Q_outer_cum": None,
            "min_z0_antipode": None,
            "z_core_1": z_core.tolist(), "z_core_2": None,
            "H_U_cores": None,
            "high_k_frac": high_k_arr.tolist(),
            "core_rms_width_cigar": [min_w_cigar + 0.05] * n_snap,
            "W_proj_evol_cum": w_proj_cum.tolist(),
        }
        ext = {
            "n_steps": int(round(T_fpi / dt_solver)),
            "max_pre_gauss_resid": 2e-7,
            "max_post_gauss_resid": 3e-11,
            "max_pcg_resid": 5e-11,
            "W_proj_evol": float(w_proj_cum[-1]),
            "W_proj_evol_t5": float(w_proj_cum[100]),
            "max_balance_r1": None,
            "max_balance_r2": None,
            "max_balance_com": snap_bal_com + 1e-5,
            "W2_win_step": None,
            "max_high_k_frac": float(np.max(high_k_arr)) + 1e-5,
            "min_core_rms_width_cigar": min_w_cigar,
        }
        return {
            "schema_version": SCHEMA_VERSION, "run_key": run_key,
            "rung": spec["rung"], "arm": spec["arm"], "grid": grid,
            "H0": H0, "W_proj_seed": 1e-5 * H0,
            "per_step_extrema": ext, "series": series, "kk_traces": None,
        }

    if role == "rebound":
        h1_0 = 0.96 * H0
        h2_0 = 0.992 * H0
        w1 = 0.35 * H0 * np.clip((t - 3.0) / 7.0, 0.0, 1.0)
        w2 = 0.25 * H0 * np.clip((t - 4.0) / 6.0, 0.0, 1.0)
        h1 = h1_0 - w1
        h2 = h2_0 - w2
        w2_in = 0.002 * H0 * (t / T_fpi)
        q_dP = np.full(n_snap, 2.001, dtype=np.float64)
        q_FF = np.full(n_snap, 1.999, dtype=np.float64)
        b_U = [2] * n_snap
        q_l = np.full(n_snap, 1.0005, dtype=np.float64)
        q_r = np.full(n_snap, 1.0005, dtype=np.float64)
        q_omega_L = np.full(n_snap, 0.998, dtype=np.float64)
        if rebound_merger:
            z1_list: list[float | None] = [(-0.60 + 0.15 * tv) if tv <= 2.5 else None for tv in t]
            z2_list: list[float | None] = [(+0.60 - 0.15 * tv) if tv <= 2.5 else None for tv in t]
            h_u_cores: list[float | None] = [(0.95 * H0) if tv <= 2.5 else None for tv in t]
        else:
            d_t = np.where(
                t <= 2.0,
                d_min_rebound + (1.20 - d_min_rebound) * ((2.0 - t) / 2.0) ** 2,
                d_min_rebound + d_rebound_target * ((t - 2.0) / (T_fpi - 2.0)),
            )
            z1_list = [float(-0.5 * dv) for dv in d_t]
            z2_list = [float(+0.5 * dv) for dv in d_t]
            h_u_cores = [float((1.0 - out_of_core_target * (tv / T_fpi)) * H0) for tv in t]

        snap_bal1 = float(np.max(np.abs((h1 + w1) - h1[0]))) / H0
        snap_bal2 = float(np.max(np.abs((h2 + w2) - h2[0]))) / H0
        series = {
            "t": [round(float(v), 6) for v in t],
            "H_chi1": h1.tolist(), "H_chi2": h2.tolist(),
            "W_chi1": w1.tolist(), "W_chi2": w2.tolist(),
            "H_com": None, "W_com": None,
            "P2_out": np.gradient(w2, DT_REC_FPI).clip(min=0.0).tolist(),
            "P2_in": np.full(n_snap, 0.0002 * H0).tolist(),
            "W2_in": w2_in.tolist(),
            "max_e_chi1": np.full(n_snap, 5.0).tolist(),
            "Q_dP": q_dP.tolist(), "Q_FF": q_FF.tolist(), "B_U": b_U,
            "Q_dP_left": q_l.tolist(), "Q_dP_right": q_r.tolist(),
            "Q_dP_omega_L": q_omega_L.tolist(),
            "half_deg_L": [1] * n_snap, "half_deg_R": [1] * n_snap,
            "F_mid": [0.0] * n_snap, "Q_mid_cum": [0.0] * n_snap,
            "F_outer": [0.0] * n_snap, "Q_outer_cum": [0.0] * n_snap,
            "min_z0_antipode": [0.85] * n_snap,
            "z_core_1": z1_list, "z_core_2": z2_list,
            "H_U_cores": h_u_cores,
            "high_k_frac": high_k_arr.tolist(),
            "core_rms_width_cigar": [min_w_cigar + 0.05] * n_snap,
            "W_proj_evol_cum": w_proj_cum.tolist(),
        }
        ext = {
            "n_steps": int(round(T_fpi / dt_solver)),
            "max_pre_gauss_resid": 2e-7,
            "max_post_gauss_resid": 3e-11,
            "max_pcg_resid": 5e-11,
            "W_proj_evol": float(w_proj_cum[-1]),
            "W_proj_evol_t5": float(w_proj_cum[100]),
            "max_balance_r1": snap_bal1 + 2e-4,
            "max_balance_r2": snap_bal2 + 2e-4,
            "max_balance_com": None,
            "W2_win_step": None,
            "max_high_k_frac": float(np.max(high_k_arr)) + 1e-5,
            "min_core_rms_width_cigar": min_w_cigar,
        }
        return {
            "schema_version": SCHEMA_VERSION, "run_key": run_key,
            "rung": spec["rung"], "arm": spec["arm"], "grid": grid,
            "H0": H0, "W_proj_seed": 1e-5 * H0,
            "per_step_extrema": ext, "series": series, "kk_traces": None,
        }

    # Annihilation arm (A_close or A_far)
    is_far = (spec["arm"] == "A_far")
    d0 = 1.65 if is_far else 1.20
    t_cross_eff = t_cross if t_cross is not None else (1.90 if is_far else 1.00)
    t_ann_eff = t_ann_center if t_ann_center is not None else (3.10 if is_far else 2.20)
    t_ref_end = 10.0

    h1_0 = 0.97 * H0
    h2_0 = 0.992 * H0

    if no_capture:
        d_t = 0.88 + (d0 - 0.88) * ((t - 2.0) / 2.0) ** 2
        d_t = np.minimum(d_t, d0 + 0.30)
        z1_list = [float(-0.5 * dv) for dv in d_t]
        z2_list = [float(+0.5 * dv) for dv in d_t]
        q_l = np.full(n_snap, +1.001, dtype=np.float64)
        q_r = np.full(n_snap, -1.001, dtype=np.float64)
        q_mid_cum = np.zeros(n_snap, dtype=np.float64)
        q_outer_cum = np.zeros(n_snap, dtype=np.float64)
        q_omega_L = np.full(n_snap, +0.998, dtype=np.float64)
        hd_l: list[int | None] = [1] * n_snap
        hd_r: list[int | None] = [-1] * n_snap
        z0_anti = np.full(n_snap, 0.90, dtype=np.float64)
        w2 = 0.08 * H0 * (t / t_ref_end)
        w1 = 0.12 * H0 * (t / t_ref_end)
        h1 = h1_0 - w1
        h2 = h2_0 - w2
        max_e1 = np.full(n_snap, 5.0, dtype=np.float64)
        core_w_list: list[float | None] = [min_w_cigar + 0.05] * n_snap
    else:
        slope = (d0 - 0.70) / t_cross_eff
        d_raw = np.maximum(0.0, d0 - slope * t)
        if oscillon:
            s_raw = 1.0 / (1.0 + np.exp(-4.0 * (t - t_ann_eff)))
            s0 = float(1.0 / (1.0 + math.exp(-4.0 * (0.0 - t_ann_eff))))
            s10 = float(1.0 / (1.0 + math.exp(-4.0 * (t_ref_end - t_ann_eff))))
            s_unwind = (s_raw - s0) / (s10 - s0)
            q_l = 1.0 - s_unwind
            q_r = -(1.0 - s_unwind)
            q_mid_cum = 1.0 * s_unwind
            q_outer_cum = 0.002 * s_unwind
            q_omega_L = 1.0 - (q_mid_cum + q_outer_cum)
            h1 = h1_0 - (h1_0 - 0.48 * H0) * s_unwind
            w1 = h1_0 - h1
            w2 = 0.42 * H0 * s_unwind
            h2 = h2_0 - w2
            max_e1 = 5.0 * (1.0 - 0.55 * s_unwind)
        else:
            s_full = 0.5 * (1.0 + np.tanh(2.5 * (t - (t_ann_eff - 0.25))))
            s0 = float(0.5 * (1.0 + math.tanh(2.5 * (0.0 - (t_ann_eff - 0.25)))))
            s10 = float(0.5 * (1.0 + math.tanh(2.5 * (t_ref_end - (t_ann_eff - 0.25)))))
            s = (s_full - s0) / (s10 - s0)
            q_l = 1.0 - s
            q_r = -(1.0 - s)
            q_mid_cum = 1.0 * s
            q_outer_cum = 0.003 * s
            q_omega_L = 1.0 - (q_mid_cum + q_outer_cum)
            h1 = h1_0 - (h1_0 - h1_end_frac * H0) * s
            w1 = h1_0 - h1
            w2 = (w2_end_frac * H0) * s
            h2 = h2_0 - w2
            max_e1 = 5.0 * (1.0 - (1.0 - peak_e_end_ratio) * s)

        z1_list = [float(-0.5 * d_raw[i]) if abs(q_l[i]) > 0.15 else None for i in range(n_snap)]
        z2_list = [float(+0.5 * d_raw[i]) if abs(q_r[i]) > 0.15 else None for i in range(n_snap)]
        z0_anti = np.where((t >= t_cross_eff + 0.2) & (t <= t_ann_eff - 0.1), 0.05, 0.90)
        if oscillon:
            z0_anti[-1] = oscillon_z0_antipode_T
        hd_l = [None if z0_anti[i] < 0.15 else (1 if t[i] < t_ann_eff else 0) for i in range(n_snap)]
        hd_r = [None if z0_anti[i] < 0.15 else (-1 if t[i] < t_ann_eff else 0) for i in range(n_snap)]
        core_w_list = [(min_w_cigar + 0.05) if (abs(q_l[i]) > 0.15 or i == 0) else None for i in range(n_snap)]

    w2_in = 0.003 * H0 * (t / t_ref_end)
    snap_bal1 = float(np.max(np.abs((h1 + w1) - h1[0]))) / H0
    snap_bal2 = float(np.max(np.abs((h2 + w2) - h2[0]))) / H0

    kk_traces = None
    w2_win_step = None
    if spec["kk_required"]:
        kw = dict(kk_kwargs or {})
        if no_capture:
            kw.setdefault("w2_win_frac", 0.04)
            kw.setdefault("pion_frac", 0.20)
            kw.setdefault("vec1_frac", 0.10)
            kw.setdefault("singlet_frac", 0.50)
            kw.setdefault("rem_frac", 0.20)
        elif oscillon:
            kw.setdefault("w2_win_frac", 0.20)
        kk_traces, w2_win_step = _make_synth_kk_traces(H0, **kw)

    series = {
        "t": [round(float(v), 6) for v in t],
        "H_chi1": h1.tolist(), "H_chi2": h2.tolist(),
        "W_chi1": w1.tolist(), "W_chi2": w2.tolist(),
        "H_com": None, "W_com": None,
        "P2_out": np.gradient(w2, DT_REC_FPI).clip(min=0.0).tolist(),
        "P2_in": np.full(n_snap, 0.0003 * H0).tolist(),
        "W2_in": w2_in.tolist(),
        "max_e_chi1": max_e1.tolist(),
        "Q_dP": np.zeros(n_snap, dtype=np.float64).tolist(),
        "Q_FF": (0.001 * np.sin(t)).tolist(),
        "B_U": [0] * n_snap,
        "Q_dP_left": q_l.tolist(), "Q_dP_right": q_r.tolist(),
        "Q_dP_omega_L": q_omega_L.tolist(),
        "half_deg_L": hd_l, "half_deg_R": hd_r,
        "F_mid": np.gradient(q_mid_cum, DT_REC_FPI).tolist(),
        "Q_mid_cum": q_mid_cum.tolist(),
        "F_outer": np.gradient(q_outer_cum, DT_REC_FPI).tolist(),
        "Q_outer_cum": q_outer_cum.tolist(),
        "min_z0_antipode": z0_anti.tolist(),
        "z_core_1": z1_list, "z_core_2": z2_list,
        "H_U_cores": None,
        "high_k_frac": high_k_arr.tolist(),
        "core_rms_width_cigar": core_w_list,
        "W_proj_evol_cum": w_proj_cum.tolist(),
    }
    ext = {
        "n_steps": int(round(T_fpi / dt_solver)),
        "max_pre_gauss_resid": 2e-7,
        "max_post_gauss_resid": 3e-11,
        "max_pcg_resid": 5e-11,
        "W_proj_evol": float(w_proj_cum[-1]),
        "W_proj_evol_t5": float(w_proj_cum[100]) if n_snap >= 101 else float(w_proj_cum[-1]),
        "max_balance_r1": snap_bal1 + 2e-4,
        "max_balance_r2": snap_bal2 + 2e-4,
        "max_balance_com": None,
        "W2_win_step": w2_win_step,
        "max_high_k_frac": float(np.max(high_k_arr)) + 1e-5,
        "min_core_rms_width_cigar": min_w_cigar,
    }
    return {
        "schema_version": SCHEMA_VERSION, "run_key": run_key,
        "rung": spec["rung"], "arm": spec["arm"], "grid": grid,
        "H0": H0, "W_proj_seed": 1e-5 * H0,
        "per_step_extrema": ext, "series": series, "kk_traces": kk_traces,
    }


_CLEAN_BUNDLE_CACHE: tuple[dict[str, Any], dict[str, Any], dict[str, Any]] | None = None


def _make_clean_bundle() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    global _CLEAN_BUNDLE_CACHE
    if _CLEAN_BUNDLE_CACHE is not None:
        return copy.deepcopy(_CLEAN_BUNDLE_CACHE)
    pre_exec = {
        "schema_version": SCHEMA_VERSION,
        "pure_gauge_max_err_e": 1.1e-13,
        "pure_gauge_max_err_S": 2.3e-13,
        "pure_gauge_max_err_Q": 7.5e-14,
        "face_bc_minus_Y_ok": True,
        "face_bc_minus_Y_err": 0.0,
        "face_bc_plus_Y_ok": True,
        "face_bc_plus_Y_err": 1.2e-14,
        "gauss_conservation_unit_ok": True,
        "variational_energy_work_unit_ok": True,
        "triple_charge_unit_ok": True,
    }
    g6_audit = {
        "schema_version": SCHEMA_VERSION,
        "integrator": "staggered_leapfrog_midpoint_cs_2nd_order",
        "native_dt_fpi": G6_NATIVE_DT_FPI,
        "native_dt_pinned_pre_exec": True,
        "equation_to_code_fidelity_ok": True,
        "uncorrected_bug_exposed": False,
    }
    runs = {
        "R1_A_close": _make_synth_run("R1_A_close", w2_end_frac=0.77, h1_end_frac=0.055, t_cross=1.01, t_ann_center=2.22, w_proj_evol_frac=3.0e-4, max_hik=0.006, kk_kwargs={"w2_win_frac": 0.40, "phase_bias": 0.002}),
        "R1_A_far": _make_synth_run("R1_A_far", w2_end_frac=0.75, h1_end_frac=0.060, t_cross=1.91, t_ann_center=3.12, w_proj_evol_frac=3.0e-4, max_hik=0.006, kk_kwargs={"w2_win_frac": 0.39, "phase_bias": 0.002}),
        "R1_C_rebound": _make_synth_run("R1_C_rebound", d_min_rebound=0.72, d_rebound_target=0.88, out_of_core_target=0.09, w_proj_evol_frac=2.8e-4, max_hik=0.005),
        "R1_S_single": _make_synth_run("R1_S_single", w_proj_evol_frac=2.0e-4, max_hik=0.004),
        "R2_A_close": _make_synth_run("R2_A_close", w2_end_frac=0.78, h1_end_frac=0.050, t_cross=1.00, t_ann_center=2.20, w_proj_evol_frac=1.8e-4, max_hik=0.004, kk_kwargs={"w2_win_frac": 0.41, "phase_bias": 0.0}),
        "R2_A_far": _make_synth_run("R2_A_far", w2_end_frac=0.76, h1_end_frac=0.052, t_cross=1.90, t_ann_center=3.10, w_proj_evol_frac=1.8e-4, max_hik=0.004, kk_kwargs={"w2_win_frac": 0.40, "phase_bias": 0.0}),
        "R2_C_rebound": _make_synth_run("R2_C_rebound", d_min_rebound=0.72, d_rebound_target=0.90, out_of_core_target=0.08, w_proj_evol_frac=1.6e-4, max_hik=0.0035),
        "R2_y_A_close": _make_synth_run("R2_y_A_close", w2_end_frac=0.775, h1_end_frac=0.052, t_cross=1.005, t_ann_center=2.21, w_proj_evol_frac=2.2e-4, max_hik=0.005),
        "dt2_A_close": _make_synth_run("dt2_A_close", w2_end_frac=0.78, h1_end_frac=0.050, t_cross=1.00, t_ann_center=2.20, w_proj_evol_frac=0.6e-4, max_hik=0.004),
        "R3_A_close": _make_synth_run("R3_A_close", w2_end_frac=0.772, h1_end_frac=0.053, t_cross=1.01, t_ann_center=2.22, w_proj_evol_frac=2.9e-4, max_hik=0.0055),
        "G6_A_close": _make_synth_run("G6_A_close", w2_end_frac=0.775, h1_end_frac=0.052, t_cross=1.008, t_ann_center=2.21, w_proj_evol_frac=2.5e-4, max_hik=0.005, kk_kwargs={"w2_win_frac": 0.405, "phase_bias": 0.001}),
        "G6_C_rebound": _make_synth_run("G6_C_rebound", d_min_rebound=0.72, d_rebound_target=0.89, out_of_core_target=0.085, w_proj_evol_frac=2.4e-4, max_hik=0.005),
    }
    _CLEAN_BUNDLE_CACHE = (pre_exec, g6_audit, runs)
    return copy.deepcopy(_CLEAN_BUNDLE_CACHE)


def _build_matching_summary(res: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "verdict": res["verdict"],
        "priority": res["priority"],
        "priority_label": res["priority_label"],
        "gates": dict(res["gates"]),
        "scalars": dict(res["scalars"]),
    }


def _set_exact_w2_end_frac(run: dict[str, Any], target_frac: float) -> None:
    H0 = float(run["H0"])
    w2 = np.asarray(run["series"]["W_chi2"], dtype=np.float64)
    h2 = np.asarray(run["series"]["H_chi2"], dtype=np.float64)
    h2_0 = float(h2[0])
    scale = (target_frac * H0) / float(w2[-1])
    w2_new = w2 * scale
    w2_new[-1] = target_frac * H0
    h2_new = h2_0 - w2_new
    run["series"]["W_chi2"] = w2_new.tolist()
    run["series"]["H_chi2"] = h2_new.tolist()


def _set_exact_kk_share(run: dict[str, Any], target_share: float) -> None:
    H0 = float(run["H0"])
    kk = run["kk_traces"]
    n_w = kk["N_w"]
    kk["remainder_flux_r2"] = [0.0] * n_w
    dt = float(kk["dt_fpi"])
    w = np.sin(math.pi * np.arange(n_w, dtype=np.float64) / float(n_w - 1)) ** 2
    w2 = w * w

    base = analyze_kk_traces(kk, H0, run["per_step_extrema"]["W2_win_step"])
    num = base["num_verified_pos"]
    non_singlet_denom = base["denom_pos"] - base["singlet_pos"]
    s_target = num / target_share - non_singlet_denom
    assert s_target > 0.0 and base["singlet_pos"] > 0.0
    scale = math.sqrt(s_target / base["singlet_pos"])
    for ch in kk["channels"]:
        if ch["species"] == "singlet":
            for fld in ("E_r1", "F_r1", "E_r2", "F_r2"):
                ch[fld] = (np.asarray(ch[fld], dtype=np.float64) * scale).tolist()
    p2_tot = np.zeros(n_w, dtype=np.float64)
    for ch in kk["channels"]:
        p2_tot += np.asarray(ch["E_r2"], dtype=np.float64) * np.asarray(ch["F_r2"], dtype=np.float64)
    run["per_step_extrema"]["W2_win_step"] = float(dt * np.sum(w2 * p2_tot))


def _set_exact_w2_win_frac(run: dict[str, Any], target_frac: float) -> None:
    H0 = float(run["H0"])
    kk = run["kk_traces"]
    cur = float(run["per_step_extrema"]["W2_win_step"])
    ratio = (target_frac * H0) / cur
    amp_scale = math.sqrt(ratio)
    for ch in kk["channels"]:
        for fld in ("E_r1", "F_r1", "E_r2", "F_r2"):
            ch[fld] = (np.asarray(ch[fld], dtype=np.float64) * amp_scale).tolist()
    kk["remainder_flux_r2"] = (np.asarray(kk["remainder_flux_r2"], dtype=np.float64) * ratio).tolist()
    n_w = kk["N_w"]
    dt = float(kk["dt_fpi"])
    w = np.sin(math.pi * np.arange(n_w, dtype=np.float64) / float(n_w - 1)) ** 2
    p2_tot = np.asarray(kk["remainder_flux_r2"], dtype=np.float64).copy()
    for ch in kk["channels"]:
        p2_tot += np.asarray(ch["E_r2"], dtype=np.float64) * np.asarray(ch["F_r2"], dtype=np.float64)
    val = float(dt * np.sum((w * w) * p2_tot))
    run["per_step_extrema"]["W2_win_step"] = target_frac * H0 if abs(val - target_frac * H0) < 1e-12 else val


def run_self_test() -> int:
    print("Running M13.4b hardened replay fixture suite (commit 5472ce10)...")
    tests_passed = 0
    tests_total = 0

    def check(name: str, res: dict[str, Any], exp_verdict: str, extra_check=None) -> None:
        nonlocal tests_passed, tests_total
        tests_total += 1
        ok = (res["verdict"] == exp_verdict)
        if ok and extra_check is not None:
            ok = bool(extra_check(res))
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {name:48s} -> P{res['priority_label']:2s} {res['verdict']}")
        if not ok:
            print(f"         EXPECTED: {exp_verdict!r}")
            print(f"         REASONS : {res['reasons']}")
            print(f"         GATES   : {res['gates']}")
            print(f"         SCALARS : {res['scalars']}")
        else:
            tests_passed += 1

    # 01. Clean P3 pass (with matching summary!)
    pre, g6m, base_runs = _make_clean_bundle()
    res01_nosum = evaluate_m13_4b(pre, g6m, base_runs)
    sum01 = _build_matching_summary(res01_nosum)
    res01 = evaluate_m13_4b(pre, g6m, base_runs, summary=sum01)
    check("01_clean_p3_pass", res01, VERDICT_P3, lambda r: all(r["gates"].values()) and r["summary_match_ok"] and r["scalars"]["t_ann_diff"] is not None)

    # 02. Clean no-event / non-capture on BOTH R1 & R2 -> P4b (NOT P1!)
    pre2, g6m2, runs2 = _make_clean_bundle()
    for k in ("R1_A_close", "R2_A_close", "R1_A_far", "R2_A_far", "R2_y_A_close", "dt2_A_close", "R3_A_close", "G6_A_close"):
        runs2[k] = _make_synth_run(k, no_capture=True, w_proj_evol_frac=runs2[k]["per_step_extrema"]["W_proj_evol"] / runs2[k]["H0"], max_hik=runs2[k]["per_step_extrema"]["max_high_k_frac"] - 1e-5)
    check("02_clean_no_event_non_capture_p4b", evaluate_m13_4b(pre2, g6m2, runs2), VERDICT_P4B, lambda r: r["primary_integrity_ok"] and r["gates"]["G6"] and not r["g2_phys_pass"])

    # 03a. Clean oscillon retention -> P4b
    pre3, g6m3, runs3 = _make_clean_bundle()
    for k in ("R1_A_close", "R2_A_close", "R1_A_far", "R2_A_far", "R2_y_A_close", "dt2_A_close", "R3_A_close", "G6_A_close"):
        runs3[k] = _make_synth_run(k, oscillon=True, w_proj_evol_frac=runs3[k]["per_step_extrema"]["W_proj_evol"] / runs3[k]["H0"], max_hik=runs3[k]["per_step_extrema"]["max_high_k_frac"] - 1e-5)
    check("03a_clean_oscillon_retention_p4b", evaluate_m13_4b(pre3, g6m3, runs3), VERDICT_P4B, lambda r: r["primary_integrity_ok"] and r["gates"]["G6"] and not r["g2_phys_pass"])

    # 03b. Oscillon with min_z0_antipode[-1] = 0.04 < 0.15 -> MUST route to P4b, NOT P1!
    pre3b, g6m3b, runs3b = _make_clean_bundle()
    for k in ("R1_A_close", "R2_A_close", "R1_A_far", "R2_A_far", "R2_y_A_close", "dt2_A_close", "R3_A_close", "G6_A_close"):
        runs3b[k] = _make_synth_run(k, oscillon=True, oscillon_z0_antipode_T=0.04, w_proj_evol_frac=runs3b[k]["per_step_extrema"]["W_proj_evol"] / runs3b[k]["H0"], max_hik=runs3b[k]["per_step_extrema"]["max_high_k_frac"] - 1e-5)
    check("03b_oscillon_z0_antipode_lt_015_p4b_not_p1", evaluate_m13_4b(pre3b, g6m3b, runs3b), VERDICT_P4B, lambda r: r["primary_integrity_ok"] and r["gates"]["G6"] and len(r["reasons"]["G2_integrity"]) == 0)

    # 04. Clean low-KK-yield (G2 passes, verified KK share < 0.60, G6 agrees) -> P4b
    pre4, g6m4, runs4 = _make_clean_bundle()
    _set_exact_kk_share(runs4["R1_A_close"], 0.45)
    _set_exact_kk_share(runs4["R2_A_close"], 0.45)
    _set_exact_kk_share(runs4["G6_A_close"], 0.46)
    check("04_clean_low_kk_yield_p4b", evaluate_m13_4b(pre4, g6m4, runs4), VERDICT_P4B, lambda r: r["primary_integrity_ok"] and r["gates"]["G2"] and not r["g3_phys_pass"] and r["gates"]["G6"])

    # 05a. Clean C_rebound physical merger (G2 & G3 pass, ONLY G5 fails) -> P4a CONTROL CONTRAST NOT ESTABLISHED!
    pre5, g6m5, runs5 = _make_clean_bundle()
    for k in ("R1_C_rebound", "R2_C_rebound", "G6_C_rebound"):
        runs5[k] = _make_synth_run(k, rebound_merger=True, w_proj_evol_frac=runs5[k]["per_step_extrema"]["W_proj_evol"] / runs5[k]["H0"], max_hik=runs5[k]["per_step_extrema"]["max_high_k_frac"] - 1e-5)
    check("05a_clean_c_rebound_merger_p4a", evaluate_m13_4b(pre5, g6m5, runs5), VERDICT_P4A, lambda r: r["priority"] == 4 and r["priority_label"] == "4a" and r["primary_integrity_ok"] and r["g2_phys_pass"] and r["g3_phys_pass"] and not r["g5_phys_pass"] and r["gates"]["G6"])

    # 05b. C_rebound fallback: d_min = 0.50, d_late = 0.94 (d_late - d_min = 0.44 >= 0.40, but d_late <= 1.30!) -> P4a!
    pre5b, g6m5b, runs5b = _make_clean_bundle()
    for k in ("R1_C_rebound", "R2_C_rebound", "G6_C_rebound"):
        runs5b[k] = _make_synth_run(k, d_min_rebound=0.50, d_rebound_target=0.44, out_of_core_target=0.08, w_proj_evol_frac=runs5b[k]["per_step_extrema"]["W_proj_evol"] / runs5b[k]["H0"], max_hik=runs5b[k]["per_step_extrema"]["max_high_k_frac"] - 1e-5)
    check("05b_c_rebound_fallback_dlate_094_p4a", evaluate_m13_4b(pre5b, g6m5b, runs5b), VERDICT_P4A, lambda r: r["priority"] == 4 and any("d_late_not_gt_d0_plus_010" in s for s in r["reasons"]["G5_physical"]))

    # 06. Missing A_far -> P1
    pre6, g6m6, runs6 = _make_clean_bundle()
    del runs6["R2_A_far"]
    check("06_missing_A_far_p1", evaluate_m13_4b(pre6, g6m6, runs6), VERDICT_P1)

    # 07. One-resolution-only crossing -> P1
    pre7, g6m7, runs7 = _make_clean_bundle()
    runs7["R1_A_close"] = _make_synth_run("R1_A_close", no_capture=True, w_proj_evol_frac=3.0e-4, max_hik=0.006)
    check("07_one_res_only_crossing_p1", evaluate_m13_4b(pre7, g6m7, runs7), VERDICT_P1, lambda r: any("one_res_only_crossing" in s for s in r["reasons"]["G2_integrity"]))

    # 08. Reversed / insufficient signed clock separation (< 0.50) -> P1
    pre8, g6m8, runs8 = _make_clean_bundle()
    runs8["R1_A_far"] = _make_synth_run("R1_A_far", t_cross=1.20, w_proj_evol_frac=3.0e-4, max_hik=0.006, kk_kwargs={"w2_win_frac": 0.39, "phase_bias": 0.002})
    runs8["R2_A_far"] = _make_synth_run("R2_A_far", t_cross=1.18, w_proj_evol_frac=1.8e-4, max_hik=0.004, kk_kwargs={"w2_win_frac": 0.40, "phase_bias": 0.0})
    check("08_insufficient_clock_sep_p1", evaluate_m13_4b(pre8, g6m8, runs8), VERDICT_P1, lambda r: any("insufficient_signed_clock_sep" in s for s in r["reasons"]["G2_integrity"]))

    # 09. Parseval total-closure failure -> P1
    pre9, g6m9, runs9 = _make_clean_bundle()
    runs9["R2_A_close"]["per_step_extrema"]["W2_win_step"] += 0.005 * runs9["R2_A_close"]["H0"]
    check("09_parseval_closure_failure_p1", evaluate_m13_4b(pre9, g6m9, runs9), VERDICT_P1, lambda r: not r["g3_integrity_ok"] and any("parseval_total_closure_fail" in s for s in r["reasons"]["G3_integrity"]))

    # 10a. Projection-work R1 -> R2 increase at fixed dt is REPORTED ONLY (NOT gated!) -> P3
    pre10a, g6m10a, runs10a = _make_clean_bundle()
    H0_r2 = runs10a["R2_A_close"]["H0"]
    runs10a["R2_A_close"]["series"]["W_proj_evol_cum"] = [5.0e-4 * H0_r2 * (i / 200.0) for i in range(201)]
    runs10a["R2_A_close"]["per_step_extrema"]["W_proj_evol"] = 5.0e-4 * H0_r2
    runs10a["R2_A_close"]["per_step_extrema"]["W_proj_evol_t5"] = 2.5e-4 * H0_r2
    check("10a_proj_work_R1_R2_increase_reported_only_p3", evaluate_m13_4b(pre10a, g6m10a, runs10a), VERDICT_P3)

    # 10b. Projection-work R2 -> dt2 on [0, 5.0] increase (> 1e-6) -> P1
    pre10b, g6m10b, runs10b = _make_clean_bundle()
    H0_dt2 = runs10b["dt2_A_close"]["H0"]
    runs10b["dt2_A_close"]["series"]["W_proj_evol_cum"] = [1.2e-4 * H0_dt2 * (i / 100.0) for i in range(101)]
    runs10b["dt2_A_close"]["per_step_extrema"]["W_proj_evol"] = 1.2e-4 * H0_dt2
    runs10b["dt2_A_close"]["per_step_extrema"]["W_proj_evol_t5"] = 1.2e-4 * H0_dt2
    check("10b_dt2_prefix_proj_work_increase_p1", evaluate_m13_4b(pre10b, g6m10b, runs10b), VERDICT_P1, lambda r: any("proj_work_dt2_monotonicity_fail" in s for s in r["reasons"]["G1"]))

    # 10c. Projection-work R2 -> dt2 on [0, 5.0] increase when BOTH < 1e-6 -> PASSES G1 -> P3
    pre10c, g6m10c, runs10c = _make_clean_bundle()
    H0_r2c = runs10c["R2_A_close"]["H0"]
    runs10c["R2_A_close"]["series"]["W_proj_evol_cum"] = [6.0e-7 * H0_r2c * (i / 200.0) for i in range(201)]
    runs10c["R2_A_close"]["per_step_extrema"]["W_proj_evol"] = 6.0e-7 * H0_r2c
    runs10c["R2_A_close"]["per_step_extrema"]["W_proj_evol_t5"] = 3.0e-7 * H0_r2c
    runs10c["dt2_A_close"]["series"]["W_proj_evol_cum"] = [8.0e-7 * H0_r2c * (i / 100.0) for i in range(101)]
    runs10c["dt2_A_close"]["per_step_extrema"]["W_proj_evol"] = 8.0e-7 * H0_r2c
    runs10c["dt2_A_close"]["per_step_extrema"]["W_proj_evol_t5"] = 8.0e-7 * H0_r2c
    check("10c_dt2_prefix_proj_work_both_lt_1e6_p3", evaluate_m13_4b(pre10c, g6m10c, runs10c), VERDICT_P3)

    # 11. P1 + P2 simultaneous -> P1 wins strictly!
    pre11, g6m11, runs11 = _make_clean_bundle()
    runs11["R2_A_close"]["per_step_extrema"]["W2_win_step"] += 0.01 * runs11["R2_A_close"]["H0"]
    g6m11["uncorrected_bug_exposed"] = True
    bad_sum11 = copy.deepcopy(sum01)
    bad_sum11["verdict"] = VERDICT_P4B
    check("11_p1_plus_p2_precedence_p1_wins", evaluate_m13_4b(pre11, g6m11, runs11, summary=bad_sum11), VERDICT_P1)

    # 12. Same-side > 0.05 G6 disagreement -> P2
    pre12, g6m12, runs12 = _make_clean_bundle()
    _set_exact_w2_end_frac(runs12["R1_A_close"], 0.77)
    _set_exact_w2_end_frac(runs12["G6_A_close"], 0.83)
    check("12_g6_same_side_gt_005_p2", evaluate_m13_4b(pre12, g6m12, runs12), VERDICT_P2, lambda r: any("W2_over_H0_diff" in s for s in r["reasons"]["G6"]))

    # 13. Opposite-side G6 straddling 0.65 (within 0.02 <= 0.05!) -> P2
    pre13, g6m13, runs13 = _make_clean_bundle()
    _set_exact_w2_end_frac(runs13["R1_A_close"], 0.66)
    _set_exact_w2_end_frac(runs13["R2_A_close"], 0.67)
    _set_exact_w2_end_frac(runs13["R2_y_A_close"], 0.66)
    _set_exact_w2_end_frac(runs13["R3_A_close"], 0.66)
    _set_exact_w2_end_frac(runs13["dt2_A_close"], 0.67)
    _set_exact_w2_end_frac(runs13["G6_A_close"], 0.64)
    check("13_g6_opposite_side_limit_p2", evaluate_m13_4b(pre13, g6m13, runs13), VERDICT_P2, lambda r: any("opposite_side_g3_W2_ge_065" in s for s in r["reasons"]["G6"]))

    # 14. Summary tampering mismatch -> P2
    pre14, g6m14, runs14 = _make_clean_bundle()
    tampered_sum = copy.deepcopy(sum01)
    tampered_sum["scalars"]["R2_A_close_W2_over_H0"] = 0.99
    check("14_summary_tampering_mismatch_p2", evaluate_m13_4b(pre14, g6m14, runs14, summary=tampered_sum), VERDICT_P2, lambda r: not r["summary_match_ok"])

    # 15a. One-sided unwinding on A_close -> P1
    pre15a, g6m15a, runs15a = _make_clean_bundle()
    runs15a["R2_y_A_close"] = _make_synth_run("R2_y_A_close", oscillon=True, w_proj_evol_frac=2.2e-4, max_hik=0.005)
    check("15a_one_sided_unwinding_A_close_p1", evaluate_m13_4b(pre15a, g6m15a, runs15a), VERDICT_P1, lambda r: any("one_sided_unwinding" in s for s in r["reasons"]["G4"]))

    # 15b. A_far R1/R2 unwinding event disagreement -> P1!
    pre15b, g6m15b, runs15b = _make_clean_bundle()
    runs15b["R1_A_far"] = _make_synth_run("R1_A_far", oscillon=True, t_cross=1.91, w_proj_evol_frac=3.0e-4, max_hik=0.006, kk_kwargs={"w2_win_frac": 0.39, "phase_bias": 0.002})
    check("15b_A_far_R1_R2_event_disagreement_p1", evaluate_m13_4b(pre15b, g6m15b, runs15b), VERDICT_P1, lambda r: any("A_far_R1_R2_unwinding_disagreement" in s for s in r["reasons"]["G4"]))

    # 15c. C_rebound R1/R2 rebound event disagreement -> P1!
    pre15c, g6m15c, runs15c = _make_clean_bundle()
    runs15c["R1_C_rebound"] = _make_synth_run("R1_C_rebound", d_min_rebound=0.50, d_rebound_target=0.44, out_of_core_target=0.08, w_proj_evol_frac=2.8e-4, max_hik=0.005)
    runs15c["G6_C_rebound"] = _make_synth_run("G6_C_rebound", d_min_rebound=0.50, d_rebound_target=0.44, out_of_core_target=0.08, w_proj_evol_frac=2.4e-4, max_hik=0.005)
    check("15c_C_rebound_R1_R2_event_disagreement_p1", evaluate_m13_4b(pre15c, g6m15c, runs15c), VERDICT_P1, lambda r: any("C_rebound_R1_R2_event_disagreement" in s for s in r["reasons"]["G4"]))

    # 15d. R2 -> dt2 with t_ann_R2 = 4.60 > 4.25: dt2 on [0, 5.0] is censored, G4 skips event check -> P3!
    pre15d, g6m15d, runs15d = _make_clean_bundle()
    for k in ("R1_A_close", "R2_A_close", "R2_y_A_close", "R3_A_close", "dt2_A_close", "G6_A_close"):
        runs15d[k] = _make_synth_run(
            k, w2_end_frac=0.78, h1_end_frac=0.05, t_cross=1.00, t_ann_center=4.60,
            w_proj_evol_frac=runs15d[k]["per_step_extrema"]["W_proj_evol"] / runs15d[k]["H0"],
            max_hik=runs15d[k]["per_step_extrema"]["max_high_k_frac"] - 1e-5,
            kk_kwargs={"w2_win_frac": 0.40} if ROSTER[k]["kk_required"] else None,
        )
    check("15d_dt2_late_t_ann_gt_425_skips_censor_p3", evaluate_m13_4b(pre15d, g6m15d, runs15d), VERDICT_P3, lambda r: r["scalars"]["R2_A_close_t_ann"] > 4.25 and r["gates"]["G4"])

    # 16a. Post-fade z=0 cut ambiguity (< 0.15 when all 3 fade clauses pass) -> P1
    pre16a, g6m16a, runs16a = _make_clean_bundle()
    runs16a["R2_A_close"]["series"]["min_z0_antipode"][-1] = 0.10
    check("16a_post_fade_z0_cut_ambiguity_p1", evaluate_m13_4b(pre16a, g6m16a, runs16a), VERDICT_P1, lambda r: any("post_fade_z0_cut_ambiguous" in s for s in r["reasons"]["G2_integrity"]))

    # 16b. Half-ball Q_dP_omega_L charge-flux balance failure (> 0.02) -> P1!
    pre16b, g6m16b, runs16b = _make_clean_bundle()
    runs16b["R2_A_close"]["series"]["Q_dP_omega_L"][-1] += 0.05  # breaks balance by 0.05 > 0.02
    check("16b_Q_dP_omega_L_balance_failure_p1", evaluate_m13_4b(pre16b, g6m16b, runs16b), VERDICT_P1, lambda r: any("half_ball_charge_flux_balance_fail" in s for s in r["reasons"]["G2_integrity"]))

    # 16c. Clean half-ball balance & global triple charge, but dQ_mid = 0.10 (miss) -> P4b (NOT P1!)
    pre16c, g6m16c, runs16c = _make_clean_bundle()
    for k in ("R1_A_close", "R2_A_close", "G6_A_close"):
        runs16c[k]["series"]["Q_mid_cum"][-1] = 0.10
        runs16c[k]["series"]["Q_outer_cum"][-1] = 0.003
        runs16c[k]["series"]["Q_dP_omega_L"][-1] = runs16c[k]["series"]["Q_dP_omega_L"][0] - 0.103
    check("16c_dQ_mid_miss_with_clean_balance_p4b", evaluate_m13_4b(pre16c, g6m16c, runs16c), VERDICT_P4B, lambda r: r["primary_integrity_ok"] and r["gates"]["G6"] and any("midplane_transfer_fail" in s for s in r["reasons"]["G2_physical"]))

    # 17. Strict RFC-8259 rejects NaN / Infinity / -Infinity
    tests_total += 1
    rfc_ok = True
    for bad_txt in ('{"a": NaN}', '{"a": Infinity}', '{"a": -Infinity}'):
        try:
            strict_json_loads(bad_txt)
            rfc_ok = False
        except ValueError:
            pass
    if rfc_ok:
        tests_passed += 1
        print(f"  [PASS] {'17_strict_rfc8259_rejects_nan_inf':48s} -> ValueError raised")
    else:
        print(f"  [FAIL] {'17_strict_rfc8259_rejects_nan_inf':48s} -> accepted non-RFC-8259 constant!")

    # 18a/18b. Exact boundary 0.65 (W2(T)/H0 >= 0.65)
    for tag, val, exp in (("18a_boundary_W2_eq_065_pass", 0.65, VERDICT_P3), ("18b_boundary_W2_below_065_p4b", 0.65 - 1e-6, VERDICT_P4B)):
        p, g, r = _make_clean_bundle()
        for k in ("R1_A_close", "R2_A_close", "R2_y_A_close", "R3_A_close", "dt2_A_close", "G6_A_close"):
            _set_exact_w2_end_frac(r[k], val)
        check(tag, evaluate_m13_4b(p, g, r), exp)

    # 19a/19b. Exact boundary 0.25 (W2_win_step/H0 >= 0.25)
    for tag, val, exp in (("19a_boundary_W2win_eq_025_pass", 0.25, VERDICT_P3), ("19b_boundary_W2win_below_025_p4b", 0.25 - 1e-6, VERDICT_P4B)):
        p, g, r = _make_clean_bundle()
        for k in ("R1_A_close", "R2_A_close", "G6_A_close"):
            _set_exact_w2_win_frac(r[k], val)
        check(tag, evaluate_m13_4b(p, g, r), exp)

    # 20a/20b. Exact boundary 0.60 (kk_verified_pos_share >= 0.60)
    for tag, val, exp in (("20a_boundary_kk_share_eq_060_pass", 0.60, VERDICT_P3), ("20b_boundary_kk_share_below_060_p4b", 0.60 - 1e-6, VERDICT_P4B)):
        p, g, r = _make_clean_bundle()
        _set_exact_kk_share(r["R1_A_close"], val)
        _set_exact_kk_share(r["R2_A_close"], val)
        _set_exact_kk_share(r["G6_A_close"], val)
        check(tag, evaluate_m13_4b(p, g, r), exp)

    # 21a/21b. Exact boundary 0.50 (signed clock separation >= 0.50)
    for tag, tfar, exp in (("21a_boundary_clock_eq_050_pass", 1.60, VERDICT_P3), ("21b_boundary_clock_below_050_p1", 1.60 - 1e-6, VERDICT_P1)):
        p, g, r = _make_clean_bundle()
        r["R1_A_close"] = _make_synth_run("R1_A_close", t_cross=1.00, w_proj_evol_frac=3.0e-4, max_hik=0.006, kk_kwargs={"w2_win_frac": 0.40, "phase_bias": 0.002})
        r["R2_A_close"] = _make_synth_run("R2_A_close", t_cross=1.00, w_proj_evol_frac=1.8e-4, max_hik=0.004, kk_kwargs={"w2_win_frac": 0.41, "phase_bias": 0.0})
        r["R1_A_far"] = _make_synth_run("R1_A_far", t_cross=tfar, w_proj_evol_frac=3.0e-4, max_hik=0.006, kk_kwargs={"w2_win_frac": 0.39, "phase_bias": 0.002})
        r["R2_A_far"] = _make_synth_run("R2_A_far", t_cross=tfar, w_proj_evol_frac=1.8e-4, max_hik=0.004, kk_kwargs={"w2_win_frac": 0.40, "phase_bias": 0.0})
        check(tag, evaluate_m13_4b(p, g, r), exp)

    # 22a/22b. Exact boundary 0.05 on G6 shared scalar tolerance
    for tag, g6_val, exp in (("22a_boundary_g6_diff_eq_005_pass", 0.75 + 0.05, VERDICT_P3), ("22b_boundary_g6_diff_above_005_p2", 0.75 + 0.05 + 1e-6, VERDICT_P2)):
        p, g, r = _make_clean_bundle()
        _set_exact_w2_end_frac(r["R1_A_close"], 0.75)
        _set_exact_w2_end_frac(r["G6_A_close"], g6_val)
        check(tag, evaluate_m13_4b(p, g, r), exp)

    # 23a/23b. Exact boundary 0.05 on G4 refinement tolerance
    for tag, r2_val, exp in (("23a_boundary_g4_diff_eq_005_pass", 0.75 + 0.05, VERDICT_P3), ("23b_boundary_g4_diff_above_005_p1", 0.75 + 0.05 + 1e-6, VERDICT_P1)):
        p, g, r = _make_clean_bundle()
        _set_exact_w2_end_frac(r["R1_A_close"], 0.75)
        _set_exact_w2_end_frac(r["R2_y_A_close"], 0.75)
        _set_exact_w2_end_frac(r["R3_A_close"], 0.75)
        _set_exact_w2_end_frac(r["G6_A_close"], 0.75)
        _set_exact_w2_end_frac(r["R2_A_close"], r2_val)
        _set_exact_w2_end_frac(r["dt2_A_close"], r2_val)
        check(tag, evaluate_m13_4b(p, g, r), exp)

    # 24a. Inward h_ell^(2) KK wave excluded from propagating numerator -> P4b
    pre24a, g6m24a, runs24a = _make_clean_bundle()
    for k in ("R1_A_close", "R2_A_close", "G6_A_close"):
        runs24a[k] = _make_synth_run(
            k, w_proj_evol_frac=runs24a[k]["per_step_extrema"]["W_proj_evol"] / runs24a[k]["H0"],
            max_hik=runs24a[k]["per_step_extrema"]["max_high_k_frac"] - 1e-5,
            kk_kwargs={"w2_win_frac": 0.40, "phase_sign": -1.0},
        )
    check("24a_inward_kk_wave_excluded_p4b", evaluate_m13_4b(pre24a, g6m24a, runs24a), VERDICT_P4B, lambda r: r["primary_integrity_ok"] and r["scalars"]["R2_A_close_kk_verified_pos_share"] == 0.0)

    # 24b. Free outgoing ell=4 spherical-Hankel pion wave + ell=3 vec_th (phase_component="F") PASSES G3 -> P3!
    # (Demonstrates exact Wronskian Phi_ell inversion where plane-wave dphi/dr fails!)
    pre24b, g6m24b, runs24b = _make_clean_bundle()
    for k in ("R1_A_close", "R2_A_close", "R1_A_far", "R2_A_far", "G6_A_close"):
        runs24b[k] = _make_synth_run(
            k,
            t_cross=1.90 if "A_far" in k else 1.00,
            t_ann_center=3.10 if "A_far" in k else 2.20,
            w_proj_evol_frac=runs24b[k]["per_step_extrema"]["W_proj_evol"] / runs24b[k]["H0"],
            max_hik=runs24b[k]["per_step_extrema"]["max_high_k_frac"] - 1e-5,
            kk_kwargs={
                "w2_win_frac": 0.40,
                "pion_frac": 0.70,
                "pion_ell": 4,
                "vec1_frac": 0.22,
                "vec1_id": "vec_n1_th_l3_p0",
                "vec1_ell": 3,
                "vec1_phase_comp": "F",
                "singlet_frac": 0.05,
                "rem_frac": 0.03,
            },
        )
    check("24b_free_outgoing_hankel_ell4_pion_passes_g3", evaluate_m13_4b(pre24b, g6m24b, runs24b), VERDICT_P3, lambda r: r["scalars"]["R2_A_close_kk_verified_pos_share"] >= 0.80)

    # 24c. Phase step >= 0.75*pi triggers branch ambiguity from that bin upward -> P4b
    pre24c, g6m24c, runs24c = _make_clean_bundle()
    for k in ("R1_A_close", "R2_A_close", "G6_A_close"):
        runs24c[k] = _make_synth_run(
            k, w_proj_evol_frac=runs24c[k]["per_step_extrema"]["W_proj_evol"] / runs24c[k]["H0"],
            max_hik=runs24c[k]["per_step_extrema"]["max_high_k_frac"] - 1e-5,
            kk_kwargs={"w2_win_frac": 0.40, "inject_jump_rad": 0.85 * math.pi},
        )
    check("24c_branch_ambiguous_step_ge_075pi_p4b", evaluate_m13_4b(pre24c, g6m24c, runs24c), VERDICT_P4B, lambda r: r["primary_integrity_ok"] and r["scalars"]["R2_A_close_kk_verified_pos_share"] < 0.20)

    # 24d. Hann leakage phi0[k_min] = -0.02 at ell=5 while dphi[k] > 0 for k >= k_min + 1:
    # must NOT wipe out the channel (passes G3 -> P3!); also tests omitted phase_component "_TM" -> "F" default!
    pre24d, g6m24d, runs24d = _make_clean_bundle()
    for k in ("R1_A_close", "R2_A_close", "R1_A_far", "R2_A_far", "G6_A_close"):
        runs24d[k] = _make_synth_run(
            k,
            t_cross=1.90 if "A_far" in k else 1.00,
            t_ann_center=3.10 if "A_far" in k else 2.20,
            w_proj_evol_frac=runs24d[k]["per_step_extrema"]["W_proj_evol"] / runs24d[k]["H0"],
            max_hik=runs24d[k]["per_step_extrema"]["max_high_k_frac"] - 1e-5,
            kk_kwargs={
                "w2_win_frac": 0.40,
                "pion_frac": 0.70,
                "pion_ell": 5,
                "pion_omega_center": 6.5,
                "pion_kmin_phase_override": -0.02,
                "vec1_frac": 0.22,
                "vec1_id": "vec_n1_TM1_l2_p0",
                "vec1_ell": 2,
                "vec1_phase_comp": None,
                "singlet_frac": 0.05,
                "rem_frac": 0.03,
            },
        )
        # Remove explicit phase_component on vec1 to also exercise "_TM" -> "F" default
        del runs24d[k]["kk_traces"]["channels"][1]["phase_component"]
    # Verify phi0[k_min] is genuinely negative (< 0) after Hann windowing on R2_A_close pion channel
    _ch_p = runs24d["R2_A_close"]["kk_traces"]["channels"][0]
    _w = np.sin(math.pi * np.arange(KK_NW, dtype=np.float64) / float(KK_NW - 1)) ** 2
    _c12_p = np.fft.rfft(_w * np.asarray(_ch_p["E_r1"])) * np.conj(np.fft.rfft(_w * np.asarray(_ch_p["E_r2"])))
    _om = 2.0 * math.pi * np.fft.rfftfreq(KK_NW, d=KK_DT_FPI)
    _kmin_p = int(np.where(_om > M_PI_FPI)[0][0])
    _phi0_kmin = float(np.angle(_c12_p[_kmin_p]))
    check(
        "24d_hann_leakage_neg_kmin_ell5_passes_g3",
        evaluate_m13_4b(pre24d, g6m24d, runs24d),
        VERDICT_P3,
        lambda r: _phi0_kmin < 0.0 and r["scalars"]["R2_A_close_kk_verified_pos_share"] >= 0.80,
    )

    # 25. Tampered per-step extrema smaller than raw snapshot balance caught -> P1
    pre25, g6m25, runs25 = _make_clean_bundle()
    runs25["R1_A_close"]["series"]["H_chi1"][-1] += 0.004 * runs25["R1_A_close"]["H0"]
    runs25["R1_A_close"]["per_step_extrema"]["max_balance_r1"] = 1e-4
    check("25_extrema_tamper_caught_by_snapshots_p1", evaluate_m13_4b(pre25, g6m25, runs25), VERDICT_P1, lambda r: any("ext_bal_r1_tamper" in s for s in r["reasons"]["G1"]))

    # 26a/26b. Updated R2 dual-shell balance limit 3e-3 (2.5e-3 passes -> P3, 3.1e-3 fails -> P1)
    for tag, bal_v, exp in (("26a_R2_balance_25e4_lt_3e3_pass_p3", 2.5e-3, VERDICT_P3), ("26b_R2_balance_31e4_ge_3e3_fail_p1", 3.1e-3, VERDICT_P1)):
        p, g, r = _make_clean_bundle()
        r["R2_A_close"]["per_step_extrema"]["max_balance_r1"] = bal_v
        check(tag, evaluate_m13_4b(p, g, r), exp)

    # 27. high_k R1 -> R2 increase allowed when BOTH < 1e-4 -> P3
    pre27, g6m27, runs27 = _make_clean_bundle()
    runs27["R1_A_close"]["series"]["high_k_frac"] = [3.0e-5] * 201
    runs27["R1_A_close"]["per_step_extrema"]["max_high_k_frac"] = 3.0e-5
    runs27["R2_A_close"]["series"]["high_k_frac"] = [7.0e-5] * 201
    runs27["R2_A_close"]["per_step_extrema"]["max_high_k_frac"] = 7.0e-5
    check("27_high_k_R1_R2_both_lt_1e4_pass_p3", evaluate_m13_4b(pre27, g6m27, runs27), VERDICT_P3)

    # 28. S_single comoving track error > 0.05 -> P1
    pre28, g6m28, runs28 = _make_clean_bundle()
    runs28["R1_S_single"]["series"]["z_core_1"][-1] += 0.08
    check("28_s_single_track_error_p1", evaluate_m13_4b(pre28, g6m28, runs28), VERDICT_P1, lambda r: any("S_single_track_fail" in s for s in r["reasons"]["G1"]))

    # 29. Pre-exec pure-gauge violation (>= 1e-10) -> P1
    pre29, g6m29, runs29 = _make_clean_bundle()
    pre29["pure_gauge_max_err_Q"] = 1e-10
    check("29_pre_exec_pure_gauge_fail_p1", evaluate_m13_4b(pre29, g6m29, runs29), VERDICT_P1, lambda r: any("pure_gauge_max_err_Q" in s for s in r["reasons"]["G1"]))

    # 30a. C_rebound R2 global charge = +1.85 (all three estimators at 1.85) -> Priority 1!
    pre30a, g6m30a, runs30a = _make_clean_bundle()
    runs30a["R2_C_rebound"]["series"]["Q_dP"] = [2.0] + [1.85] * 200
    runs30a["R2_C_rebound"]["series"]["Q_FF"] = [2.0] + [1.85] * 200
    runs30a["R2_C_rebound"]["series"]["B_U"] = [2] + [1.85] * 200
    check("30a_c_rebound_global_Q_185_p1", evaluate_m13_4b(pre30a, g6m30a, runs30a), VERDICT_P1)

    # 30b. C_rebound R2 global triple charge agrees cleanly at Q=+1.0, B_U=+1 (G1 passes, G5 integrity fails) -> Priority 1!
    pre30b, g6m30b, runs30b = _make_clean_bundle()
    runs30b["R2_C_rebound"]["series"]["Q_dP"] = [2.0] + [1.0] * 200
    runs30b["R2_C_rebound"]["series"]["Q_FF"] = [2.0] + [1.0] * 200
    runs30b["R2_C_rebound"]["series"]["B_U"] = [2] + [1] * 200
    check(
        "30b_c_rebound_global_Q_100_g5_integrity_p1",
        evaluate_m13_4b(pre30b, g6m30b, runs30b),
        VERDICT_P1,
        lambda r: r["gates"]["G1"] and not r["g5_integrity_ok"] and any("global_Q_plus2_cons_fail" in s for s in r["reasons"]["G5_integrity"]),
    )

    # 31. G4 C_rebound out-of-core grid disagreement (R1=0.18 < 0.25 vs R2=0.30 >= 0.25) -> Priority 1!
    pre31, g6m31, runs31 = _make_clean_bundle()
    runs31["R1_C_rebound"] = _make_synth_run("R1_C_rebound", d_min_rebound=0.72, d_rebound_target=0.88, out_of_core_target=0.18, w_proj_evol_frac=2.8e-4, max_hik=0.005)
    runs31["G6_C_rebound"] = _make_synth_run("G6_C_rebound", d_min_rebound=0.72, d_rebound_target=0.89, out_of_core_target=0.19, w_proj_evol_frac=2.4e-4, max_hik=0.005)
    runs31["R2_C_rebound"] = _make_synth_run("R2_C_rebound", d_min_rebound=0.72, d_rebound_target=0.90, out_of_core_target=0.30, w_proj_evol_frac=1.6e-4, max_hik=0.0035)
    check(
        "31_c_rebound_R1_R2_out_of_core_disagreement_p1",
        evaluate_m13_4b(pre31, g6m31, runs31),
        VERDICT_P1,
        lambda r: any("C_rebound_R1_R2_out_of_core_disagreement" in s for s in r["reasons"]["G4"]),
    )

    # 32. Post-fade admissible z=0 cut (>= 0.15) with nontrivial half-degrees (+1, -1) -> P4b (NOT P1!)
    pre32, g6m32, runs32 = _make_clean_bundle()
    for k in ("R1_A_close", "R2_A_close", "G6_A_close"):
        runs32[k]["series"]["min_z0_antipode"][-1] = 0.85
        runs32[k]["series"]["half_deg_L"][-1] = 1
        runs32[k]["series"]["half_deg_R"][-1] = -1
    check(
        "32_post_fade_admissible_nontrivial_half_deg_p4b",
        evaluate_m13_4b(pre32, g6m32, runs32),
        VERDICT_P4B,
        lambda r: r["primary_integrity_ok"] and r["gates"]["G6"] and len(r["reasons"]["G2_integrity"]) == 0 and any("nontrivial_half_deg(1,-1)" in s for s in r["reasons"]["G2_physical"]),
    )

    # 33. C_rebound R1/R2 rebound_event disagreement masked by shared OOC failure -> must still route to P1!
    pre33, g6m33, runs33 = _make_clean_bundle()
    for k in ("R1_C_rebound", "G6_C_rebound", "R2_C_rebound"):
        runs33[k] = _make_synth_run(
            k,
            d_min_rebound=0.50,
            d_rebound_target=1.15 if k.startswith("R2") else 0.44,
            out_of_core_target=0.30,
            w_proj_evol_frac=2.8e-4,
            max_hik=0.005,
        )
    check(
        "33_c_rebound_R1_R2_event_disagree_both_ooc_fail_p1",
        evaluate_m13_4b(pre33, g6m33, runs33),
        VERDICT_P1,
        lambda r: any("C_rebound_R1_R2_event_disagreement" in s for s in r["reasons"]["G4"]),
    )

    print(f"\nFixture summary: {tests_passed}/{tests_total} PASSED.")
    return 0 if tests_passed == tests_total else 1


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="M13.4b Hardened Raw-Series Replay Verifier (commit 5472ce10)")
    ap.add_argument(
        "--run-fixtures", "--self-test", dest="run_fixtures", action="store_true",
        help="Run built-in exposing mutation & boundary fixture suite",
    )
    ap.add_argument("--data-dir", type=Path, help="Directory containing pre_exec.json, g6_audit.json, raw/*.json")
    ap.add_argument("--bundle-json", type=Path, help="Single consolidated JSON bundle")
    ap.add_argument("--summary-json", type=Path, help="Optional summary JSON to cross-check (mismatch -> P2)")
    ap.add_argument("--receipt-json", type=Path, help="Optional receipt JSON with SHA-256 checksums (used with --data-dir)")
    ap.add_argument("--write-summary", type=Path, help="Optional path to write recomputed summary JSON")
    ap.add_argument("--json", action="store_true", help="Emit full replay report as strict RFC-8259 JSON")
    args = ap.parse_args(argv)

    if args.run_fixtures:
        return run_self_test()

    if bool(args.data_dir) == bool(args.bundle_json):
        ap.error("Specify exactly one of --data-dir or --bundle-json (or --run-fixtures / --self-test)")

    if args.data_dir is not None:
        if args.receipt_json is not None:
            receipt = strict_json_load_file(args.receipt_json)
            r_ok, receipt_errs = verify_receipt(args.data_dir, receipt, args.summary_json)
            if not r_ok:
                out = {
                    "verdict": VERDICT_P2,
                    "priority": 2,
                    "priority_label": "2",
                    "receipt_ok": False,
                    "receipt_errors": receipt_errs,
                }
                print(strict_json_dumps(out))
                return 2
        pre_exec, g6_audit, runs = load_data_dir(args.data_dir)
        summary = strict_json_load_file(args.summary_json) if args.summary_json is not None else None
    else:
        bundle = strict_json_load_file(args.bundle_json)
        pre_exec = bundle.get("pre_exec")
        g6_audit = bundle.get("g6_audit")
        runs = bundle.get("runs", {})
        summary = strict_json_load_file(args.summary_json) if args.summary_json is not None else bundle.get("summary")

    res = evaluate_m13_4b(pre_exec, g6_audit, runs, summary=summary)
    if args.write_summary is not None:
        args.write_summary.write_text(strict_json_dumps(_build_matching_summary(res)) + "\n", encoding="utf-8")

    if args.json:
        print(strict_json_dumps(res))
    else:
        print(f"Verdict (Priority {res['priority_label']}): {res['verdict']}")
        print(f"Gates: {res['gates']}")
        if res["failed_physical_predicates"]:
            print(f"Failed physical predicates: {res['failed_physical_predicates']}")
        for k, v in res["reasons"].items():
            if v:
                print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
