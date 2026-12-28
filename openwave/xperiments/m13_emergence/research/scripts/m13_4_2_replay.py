#!/usr/bin/env python3
"""
M13.4.2 Hardened Raw-Series Replay Verifier & Verified Mutation Fixture Suite.

Standalone verifier (Python 3 stdlib + NumPy only; single-thread BLAS pinned;
zero repo-internal imports; strict RFC-8259 JSON parsing rejecting NaN/Inf;
transparent .json.gz support verifying exact decompressed byte SHA-256 & length).

Key hardening over M13.4.1 (closing all #852 § 4 and D17 review items):
  - Lean 4-run prospective fresh-arm roster (A_fast: v = +/-0.30, d0 = 1.30 f_pi^-1):
    R1_A_fast, R2_A_fast, dt2_A_fast (T=5 prefix, kk_applicable=False), G6_A_fast
  - Exact 17-digit P282 unit conversion f = 92.4 / (775.26 / sqrt(LAM1)) = 0.2235951412633094
    and pinned Ny=24 discrete KK eigenbasis masses (pion, singlet, vectors n=1..5)
  - Explicit mixed-instrument metadata + rung/arm/solver_family gated in every run JSON:
    balance_and_G3a_flux == "P_var" (full-action YM+CS Noether flux),
    inbound_G3b_G3c_flux == "P_band", r1=1.50, r2=1.90, quintic_C2, delta=0.05
  - Shell ledgers (W_chi1, W_chi2), dual-shell P_var balances, inbound W2_in, and
    the matched 1601-point Hann-windowed W2_win_step recomputed directly from compact
    per-step step_series arrays and cross-checked against ALL snapshot series & extrema
  - Stored per-step extrema (Gauss, W_proj_evol, high_k, min_core_rms_width) verified
    non-negative and cross-checked to bound snapshot series (Gauss is stored per-step only)
  - Tight P_var conservation budgets: < 1.0e-3 on R1/G6, < 5.0e-4 on R2/dt2
  - Numeric inequality checks on pre_exec.json (incl. full-action var_energy_work_err
    & runnable P_var mutation) and g6_audit.json (independent 2x2 SU(2) spatial solver)
  - G2 global triple-charge checked across ALL recorded snapshots; post-fade admissible
    missing half-degree (null) routes to Priority 1 (integrity), not P4 (physical miss)
  - G6 audit compared against R1 on EVERY shared G2 & G3 physical limit (capture,
    midplane & outer charge transfers, fade fractions, unwinding, non-null final
    half-degrees, outward work, windowed flux, and KK share) plus global charge &
    half-ball integrity
  - CLI enforces receipt & summary verification (omitting --receipt-json or
    --summary-json routes cleanly to Priority 2 unless --write-summary is generating
    a summary)
  - Strict P1 -> P2 -> P3 -> P4 precedence even on corrupt/malformed receipt/summary files
  - Verified mutation fixture suite (42 targeted fixtures; does not claim exhaustive
    branch coverage of every compound gate path)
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
import gzip
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Frozen M13.4.2 Specification Constants (exact full-precision P282 values)
# ---------------------------------------------------------------------------
SCHEMA_VERSION = "m13_4_2_v1"

LAM1 = 3.5194559625500417
UNIT_MEV = 775.26 / math.sqrt(LAM1)
F_PI_OVER_MU = 92.4 / UNIT_MEV          # 0.2235951412633094 (matches primary & G6)
M_PI_OVER_MU = 139.57 / UNIT_MEV        # 0.33773997690606156
M_PI_FPI = 139.57 / 92.4                # 1.5104978354978353
Y_CIGAR = 1.153730541483533
# Exact discrete Ny=24 Sturm-Liouville massive vector KK eigenvalues sqrt(lam_n) / F_PI_OVER_MU
M_VEC_NY24_FPI = (8.37796009, 14.04088379, 19.82187548, 25.54164348, 31.18826644)

V_FAST = 0.30
D0_FAST_FPI = 1.30
R1_SHELL_FPI = 1.50
R2_SHELL_FPI = 1.90
TAPER_DELTA_FPI = 0.05

DT_REC_FPI = 0.05
KK_T_START_FPI = 1.50
KK_T_END_FPI = 9.50
KK_DT_FPI = 0.005
KK_NW = 1601
G6_NATIVE_DT_FPI = 0.0025
EQ_EPS = 1e-14

VERDICT_P1 = "INCONCLUSIVE — NUMERICS"
VERDICT_P2 = "AUDIT CONFLICT — UNRESOLVED"
VERDICT_P3 = "ANNIHILATION TO RADIATION ON 5D PARENT P282"
VERDICT_P4 = "HONEST NEGATIVE / ALTERNATIVE"

PRIMARY_SOLVER_FAMILY = "primary_rkmk4_quaternion"
G6_SOLVER_FAMILY = "g6_indep_2x2_su2_verlet_midpoint_cs"

ROSTER: dict[str, dict[str, Any]] = {
    "R1_A_fast": {
        "rung": "R1", "arm": "A_fast", "is_primary": True,
        "solver_family": PRIMARY_SOLVER_FAMILY,
        "Nr": 288, "Nz": 576, "Ny": 24, "R_cigar": 31.5,
        "h_rz_cigar": 31.5 / 288, "dy_cigar": 2.0 * Y_CIGAR / 24,
        "dt_solver_fpi": 0.0025, "T_fpi": 10.0,
        "bal_limit": 1.0e-3, "kk_applicable": True,
    },
    "R2_A_fast": {
        "rung": "R2", "arm": "A_fast", "is_primary": True,
        "solver_family": PRIMARY_SOLVER_FAMILY,
        "Nr": 360, "Nz": 720, "Ny": 24, "R_cigar": 31.5,
        "h_rz_cigar": 31.5 / 360, "dy_cigar": 2.0 * Y_CIGAR / 24,
        "dt_solver_fpi": 0.0025, "T_fpi": 10.0,
        "bal_limit": 5.0e-4, "kk_applicable": True,
    },
    "dt2_A_fast": {
        "rung": "dt2", "arm": "A_fast", "is_primary": True,
        "solver_family": PRIMARY_SOLVER_FAMILY,
        "Nr": 360, "Nz": 720, "Ny": 24, "R_cigar": 31.5,
        "h_rz_cigar": 31.5 / 360, "dy_cigar": 2.0 * Y_CIGAR / 24,
        "dt_solver_fpi": 0.00125, "T_fpi": 5.0,
        "bal_limit": 5.0e-4, "kk_applicable": False,
    },
    "G6_A_fast": {
        "rung": "G6", "arm": "A_fast", "is_primary": False,
        "solver_family": G6_SOLVER_FAMILY,
        "Nr": 288, "Nz": 576, "Ny": 24, "R_cigar": 31.5,
        "h_rz_cigar": 31.5 / 288, "dy_cigar": 2.0 * Y_CIGAR / 24,
        "dt_solver_fpi": G6_NATIVE_DT_FPI, "T_fpi": 10.0,
        "bal_limit": 1.0e-3, "kk_applicable": True,
    },
}

PRIMARY_KEYS = [k for k, v in ROSTER.items() if v["is_primary"]]
G6_KEYS = [k for k, v in ROSTER.items() if not v["is_primary"]]
ALL_KEYS = PRIMARY_KEYS + G6_KEYS

_GL32_X, _GL32_W = np.polynomial.legendre.leggauss(32)
_HANKEL_POLY_CACHE: dict[int, tuple[tuple[float, ...], tuple[float, ...]]] = {}


def _get_hankel_poly_coeffs(ell: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    if ell not in _HANKEL_POLY_CACHE:
        p = []
        q = []
        for m in range(ell + 1):
            c = float(math.factorial(ell + m)) / (float(math.factorial(m) * math.factorial(ell - m)) * (2.0 ** m))
            if m % 2 == 0:
                p.append(((-1.0) ** (m // 2)) * c)
                q.append(0.0)
            else:
                p.append(0.0)
                q.append(((-1.0) ** ((m - 1) // 2)) * c)
        _HANKEL_POLY_CACHE[ell] = (tuple(p), tuple(q))
    return _HANKEL_POLY_CACHE[ell]


def _hankel_mod2_x2(ell: int, x: np.ndarray) -> np.ndarray:
    p_c, q_c = _get_hankel_poly_coeffs(ell)
    inv_x = 1.0 / x
    p_val = np.zeros_like(x, dtype=np.float64)
    q_val = np.zeros_like(x, dtype=np.float64)
    pw = np.ones_like(x, dtype=np.float64)
    for pc, qc in zip(p_c, q_c):
        if pc != 0.0:
            p_val += pc * pw
        if qc != 0.0:
            q_val += qc * pw
        pw = pw * inv_x
    return p_val * p_val + q_val * q_val


def hankel_phase_advance(ell: int, k_eff: float, r1: float = R1_SHELL_FPI, r2: float = R2_SHELL_FPI) -> float:
    if k_eff <= 0.0:
        return 0.0
    a, b = k_eff * r1, k_eff * r2
    mid, half = 0.5 * (a + b), 0.5 * (b - a)
    xs = mid + half * _GL32_X
    return float(half * np.sum(_GL32_W / _hankel_mod2_x2(ell, xs)))


def invert_hankel_phase(ell: int, target_phi: float, r1: float = R1_SHELL_FPI, r2: float = R2_SHELL_FPI) -> float | None:
    if not math.isfinite(target_phi) or target_phi <= 0.0:
        return None
    dr = r2 - r1
    lo = 0.0
    hi = max(target_phi / dr, 1e-6)
    while hankel_phase_advance(ell, hi, r1, r2) < target_phi:
        hi *= 2.0
        if hi > 1e6:
            return None
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if hankel_phase_advance(ell, mid, r1, r2) < target_phi:
            lo = mid
        else:
            hi = mid
        if (hi - lo) <= 1e-13 * max(1.0, hi):
            break
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------------------
# Strict RFC-8259 JSON + .json.gz I/O
# ---------------------------------------------------------------------------
def _reject_json_constant(val: str) -> Any:
    raise ValueError(f"Non-RFC-8259 JSON constant rejected: {val}")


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


def safe_load_json(path: Path) -> tuple[Any, str | None]:
    try:
        raw = _read_raw_or_gz_bytes(path)
        if raw is None:
            return None, f"file_not_found:{path.name}"
        return strict_json_loads(raw.decode("utf-8")), None
    except (OSError, ValueError, EOFError, UnicodeDecodeError, gzip.BadGzipFile) as exc:
        return None, f"json_load_error:{path.name}:{type(exc).__name__}"


def strict_json_dumps(obj: Any) -> str:
    return json.dumps(obj, indent=2, allow_nan=False)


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


def check_uniform_grid(t: np.ndarray, t0: float, dt: float, n_exp: int, tol: float = 1e-7) -> bool:
    if len(t) != n_exp:
        return False
    expected = t0 + dt * np.arange(n_exp, dtype=np.float64)
    return bool(np.max(np.abs(t - expected)) <= tol)


# ---------------------------------------------------------------------------
# Physical Event & KK Spectral Evaluators
# ---------------------------------------------------------------------------
def compute_t_ann(t: np.ndarray, h1_frac: np.ndarray, n_persist: int = 11, thresh: float = 0.25) -> float | None:
    n = len(t)
    if n < n_persist:
        return None
    for i in range(0, n - n_persist + 1):
        if bool(np.all(h1_frac[i : i + n_persist] <= thresh + EQ_EPS)):
            return float(t[i])
    return None


def compute_d_series(z1: list[float | None], z2: list[float | None], ql: np.ndarray, qr: np.ndarray) -> tuple[list[float | None], bool]:
    d_vals: list[float | None] = []
    for a, b, qli, qri in zip(z1, z2, ql, qr):
        active = (qli > 0.15) and ((-qri) > 0.15)
        if active:
            if a is None or b is None:
                return [], False
            d_vals.append(abs(b - a))
        else:
            d_vals.append(None)
    return d_vals, True


def compute_first_inward_crossing(t: np.ndarray, d_vals: list[float | None], d_thresh: float = 0.70) -> float | None:
    for i in range(1, len(t)):
        d_prev, d_curr = d_vals[i - 1], d_vals[i]
        if d_prev is not None and d_curr is not None and d_prev > d_thresh and d_curr <= d_thresh:
            frac = (d_prev - d_thresh) / max(d_prev - d_curr, 1e-30)
            return float(t[i - 1] + frac * (t[i] - t[i - 1]))
    return None


def _wrap_neg_pi_pos_pi(x: float) -> float:
    y = (x + math.pi) % (2.0 * math.pi) - math.pi
    return math.pi if y <= -math.pi else y


def _validate_kk_channel_basis(sp: Any, n_lvl: Any, ell: Any, mass: Any, pcomp: Any) -> bool:
    if not (is_exact_int(ell) and 0 <= int(round(float(ell))) <= 8 and is_exact_int(n_lvl) and is_finite_num(mass)):
        return False
    nv = int(round(float(n_lvl)))
    mv = float(mass)
    if sp == "pion":
        return nv == 0 and abs(mv - M_PI_FPI) <= 1e-4 and pcomp == "E"
    if sp == "singlet":
        return nv == 0 and abs(mv) <= 1e-12 and pcomp == "E"
    if sp == "vector":
        return 1 <= nv <= 5 and abs(mv - M_VEC_NY24_FPI[nv - 1]) <= 2e-3 and pcomp in ("E", "F")
    return False


def analyze_kk_traces(kk_traces: Any, H0: float, W2_win_recomputed: float, *, bypass_lag: bool = False) -> dict[str, Any]:
    reasons: list[str] = []
    out: dict[str, Any] = {
        "ok": False, "parseval_ok": False, "reasons": reasons,
        "W2_win_recomputed": float(W2_win_recomputed),
        "denom_pos": 0.0, "resolved_pos": 0.0, "rem_pos": 0.0,
        "verified_pos": 0.0, "singlet_pos": 0.0,
        "kk_verified_pos_share": None, "singlet_pos_share": None,
        "n_reached_lag": 0, "n_reached_disp": 0, "n_pass_disp": 0,
        "power_reached_disp": 0.0,
    }
    if not isinstance(kk_traces, dict):
        reasons.append("missing_kk_traces")
        return out
    r1 = kk_traces.get("r1_fpi"); r2 = kk_traces.get("r2_fpi")
    t_s = kk_traces.get("t_start_fpi"); t_e = kk_traces.get("t_end_fpi")
    dt = kk_traces.get("dt_fpi"); n_w = kk_traces.get("N_w")
    if not (
        is_finite_num(r1) and abs(float(r1) - R1_SHELL_FPI) <= 1e-12
        and is_finite_num(r2) and abs(float(r2) - R2_SHELL_FPI) <= 1e-12
        and is_finite_num(t_s) and abs(float(t_s) - KK_T_START_FPI) <= 1e-12
        and is_finite_num(t_e) and abs(float(t_e) - KK_T_END_FPI) <= 1e-12
        and is_finite_num(dt) and abs(float(dt) - KK_DT_FPI) <= 1e-12
        and is_exact_int(n_w) and int(round(float(n_w))) == KK_NW
    ):
        reasons.append("kk_meta_mismatch")
        return out
    t_arr = as_finite_vec(kk_traces.get("t"), KK_NW)
    rem_arr = as_finite_vec(kk_traces.get("remainder_flux_r2"), KK_NW)
    if t_arr is None or not check_uniform_grid(t_arr, KK_T_START_FPI, KK_DT_FPI, KK_NW):
        reasons.append("kk_bad_t_grid")
        return out
    if rem_arr is None:
        reasons.append("kk_bad_remainder")
        return out
    channels = kk_traces.get("channels")
    if not isinstance(channels, list) or len(channels) == 0:
        reasons.append("kk_missing_channels")
        return out

    w = np.sin(math.pi * np.arange(KK_NW, dtype=np.float64) / float(KK_NW - 1)) ** 2
    w2 = w * w
    omega = 2.0 * math.pi * np.fft.rfftfreq(KK_NW, d=KK_DT_FPI)
    dw = float(omega[1] - omega[0])
    n_freq = len(omega)
    mult = np.full(n_freq, 2.0, dtype=np.float64)
    mult[0] = 1.0
    if KK_NW % 2 == 0:
        mult[-1] = 1.0

    w_res_time = 0.0
    w_res_spec = 0.0
    w_rem_time = float(KK_DT_FPI * np.sum(w2 * rem_arr))
    w_rem_pos = float(KK_DT_FPI * np.sum(w2 * np.maximum(rem_arr, 0.0)))

    resolved_pos = 0.0
    verified_pos = 0.0
    singlet_pos = 0.0
    n_reached_lag = 0
    n_reached_disp = 0
    n_pass_disp = 0
    power_reached_disp = 0.0
    seen_ids: set[str] = set()

    for ch in channels:
        if not isinstance(ch, dict):
            reasons.append("kk_bad_channel")
            return out
        cid = ch.get("id")
        sp = ch.get("species")
        ell = ch.get("ell")
        n_lvl = ch.get("n")
        mass = ch.get("mass_fpi")
        pcomp = ch.get("phase_component")
        if not (isinstance(cid, str) and cid and cid not in seen_ids and _validate_kk_channel_basis(sp, n_lvl, ell, mass, pcomp)):
            reasons.append(f"kk_bad_channel_meta:{cid}")
            return out
        seen_ids.add(cid)
        e1 = as_finite_vec(ch.get("E_r1"), KK_NW)
        f1 = as_finite_vec(ch.get("F_r1"), KK_NW)
        e2 = as_finite_vec(ch.get("E_r2"), KK_NW)
        f2 = as_finite_vec(ch.get("F_r2"), KK_NW)
        if e1 is None or f1 is None or e2 is None or f2 is None:
            reasons.append(f"kk_bad_channel_arrays:{cid}")
            return out

        w_res_time += float(KK_DT_FPI * np.sum(w2 * e2 * f2))
        E2h = np.fft.rfft(w * e2)
        F2h = np.fft.rfft(w * f2)
        p_k = (KK_DT_FPI / float(KK_NW)) * mult * np.real(E2h * np.conj(F2h))
        w_res_spec += float(np.sum(p_k))

        pos_k = np.maximum(p_k, 0.0)
        ch_pos = float(np.sum(pos_k))
        resolved_pos += ch_pos
        if sp == "singlet":
            singlet_pos += ch_pos
            continue

        above = np.where(omega > float(mass))[0]
        if len(above) < 3:
            continue
        k_min = int(above[0])
        X1h = np.fft.rfft(w * (e1 if pcomp == "E" else f1))
        X2h = np.fft.rfft(w * (e2 if pcomp == "E" else f2))
        C12 = X1h * np.conj(X2h)
        phi0 = np.angle(C12)

        dphi = np.full(n_freq, np.nan, dtype=np.float64)
        ambig = np.ones(n_freq, dtype=bool)
        dphi[k_min] = float(phi0[k_min])
        ambig[k_min] = bool(dphi[k_min] <= 0.0)
        jump_tripped = False
        for k in range(k_min + 1, n_freq):
            step = _wrap_neg_pi_pos_pi(float(phi0[k] - phi0[k - 1]))
            dphi[k] = dphi[k - 1] + step
            if abs(step) >= 0.75 * math.pi - EQ_EPS:
                jump_tripped = True
            ambig[k] = bool(jump_tripped or dphi[k] <= 0.0)

        for k in range(k_min + 1, n_freq - 1):
            if pos_k[k] <= 0.0:
                continue
            if ambig[k - 1] or ambig[k] or ambig[k + 1]:
                continue
            n_reached_lag += 1
            tau_g = (dphi[k + 1] - dphi[k - 1]) / (2.0 * dw)
            sig_t = 0.5 * abs(((dphi[k + 1] - dphi[k]) / dw) - ((dphi[k] - dphi[k - 1]) / dw))
            if not bypass_lag and not (tau_g - sig_t > 0.0):
                continue
            n_reached_disp += 1
            k_eff = invert_hankel_phase(int(ell), float(dphi[k]), R1_SHELL_FPI, R2_SHELL_FPI)
            if k_eff is None:
                continue
            power_reached_disp += float(pos_k[k])
            om_k = float(omega[k])
            disp_err = abs(om_k * om_k - k_eff * k_eff - float(mass) ** 2) / (om_k * om_k)
            if disp_err <= 0.15 + EQ_EPS:
                n_pass_disp += 1
                verified_pos += float(pos_k[k])

    parseval_res_err = abs(w_res_spec - w_res_time) / H0
    signed_total = w_res_spec + w_rem_time
    parseval_closure_err = abs(signed_total - W2_win_recomputed) / H0
    parseval_ok = bool(parseval_res_err < 1e-10 and parseval_closure_err < 1e-3)
    if not (parseval_res_err < 1e-10):
        reasons.append(f"parseval_res_fail({parseval_res_err:.3e})")
    if not (parseval_closure_err < 1e-3):
        reasons.append(f"parseval_closure_fail({parseval_closure_err:.3e})")

    denom_pos = resolved_pos + w_rem_pos
    share = (verified_pos / denom_pos) if denom_pos > 0.0 else 0.0
    sing_share = (singlet_pos / denom_pos) if denom_pos > 0.0 else 0.0

    out.update({
        "ok": parseval_ok,
        "parseval_ok": parseval_ok,
        "W2_win_recomputed": float(W2_win_recomputed),
        "W2_win_signed_total": float(signed_total),
        "W2_win_res_spec": float(w_res_spec),
        "W2_win_res_time": float(w_res_time),
        "W2_win_rem_time": float(w_rem_time),
        "parseval_res_err": float(parseval_res_err),
        "parseval_closure_err": float(parseval_closure_err),
        "denom_pos": float(denom_pos),
        "resolved_pos": float(resolved_pos),
        "rem_pos": float(w_rem_pos),
        "verified_pos": float(verified_pos),
        "singlet_pos": float(singlet_pos),
        "kk_verified_pos_share": float(share),
        "singlet_pos_share": float(sing_share),
        "n_reached_lag": int(n_reached_lag),
        "n_reached_disp": int(n_reached_disp),
        "n_pass_disp": int(n_pass_disp),
        "power_reached_disp": float(power_reached_disp),
    })
    return out


# ---------------------------------------------------------------------------
# Numeric Validators for pre_exec.json, g6_audit.json, and Single Runs
# ---------------------------------------------------------------------------
def validate_pre_exec(pre: Any) -> list[str]:
    errs: list[str] = []
    if not isinstance(pre, dict) or pre.get("schema_version") != SCHEMA_VERSION:
        return ["pre_exec_missing_or_bad_schema"]
    for k in ("pure_gauge_max_err_e", "pure_gauge_max_err_S", "pure_gauge_max_err_Pvar", "pure_gauge_max_err_Q"):
        v = pre.get(k)
        if not (is_finite_num(v) and 0.0 <= float(v) < 1e-10):
            errs.append(f"pre_exec_{k}_fail({v})")
    for k in ("face_bc_minus_Y_err", "face_bc_plus_Y_err"):
        v = pre.get(k)
        if not (is_finite_num(v) and 0.0 <= float(v) < 1e-12):
            errs.append(f"pre_exec_{k}_fail({v})")
    for k, lim in (("unproj_gauss_order", 3.5), ("unproj_energy_order", 3.5)):
        v = pre.get(k)
        if not (is_finite_num(v) and float(v) > lim):
            errs.append(f"pre_exec_{k}_fail({v})")
    for k, lim in (("unproj_gauss_err_fine", 1e-6), ("unproj_energy_err_fine", 1e-8), ("var_energy_work_err", 1e-8)):
        v = pre.get(k)
        if not (is_finite_num(v) and 0.0 <= float(v) < lim):
            errs.append(f"pre_exec_{k}_fail({v})")
    qdp, qff, bu = pre.get("static_single_Q_dP"), pre.get("static_single_Q_FF"), pre.get("static_single_B_U")
    if not (is_finite_num(qdp) and abs(float(qdp) - 1.0) <= 0.02 + EQ_EPS
            and is_finite_num(qff) and abs(float(qff) - 1.0) <= 0.02 + EQ_EPS
            and is_exact_int(bu) and int(round(float(bu))) == 1):
        errs.append(f"pre_exec_static_triple_charge_fail({qdp},{qff},{bu})")
    mut = pre.get("pvar_sensitivity_mutation")
    if not isinstance(mut, dict):
        errs.append("pre_exec_missing_pvar_mutation")
    else:
        for tag, key, pred in (
            ("baseline", "baseline", lambda x: 0.0 <= x < 5e-4),
            ("noang", "noang_mut", lambda x: x > 0.05),
            ("pde_damp", "pde_damp_mut", lambda x: x > 0.05),
        ):
            blk = mut.get(key)
            if not isinstance(blk, dict):
                errs.append(f"pre_exec_mut_{tag}_not_dict")
                continue
            for sh in ("bal1_var", "bal2_var"):
                val = blk.get(sh)
                if not (is_finite_num(val) and pred(float(val))):
                    errs.append(f"pre_exec_mut_{tag}_{sh}_fail({val})")
    return errs


def validate_g6_audit(g6a: Any, g6_run_obs: dict[str, Any] | None) -> list[str]:
    errs: list[str] = []
    if not isinstance(g6a, dict) or g6a.get("schema_version") != SCHEMA_VERSION:
        return ["g6_audit_missing_or_bad_schema"]
    if not (is_finite_num(g6a.get("native_dt_fpi")) and abs(float(g6a["native_dt_fpi"]) - G6_NATIVE_DT_FPI) <= 1e-12):
        errs.append(f"g6_audit_bad_native_dt({g6a.get('native_dt_fpi')})")
    if g6a.get("solver_family") != G6_SOLVER_FAMILY:
        errs.append(f"g6_audit_bad_solver_family({g6a.get('solver_family')})")
    for k, lim in (
        ("pure_gauge_max_err_e", 1e-10),
        ("pure_gauge_max_err_S", 1e-10),
        ("pure_gauge_max_err_Pvar", 1e-10),
        ("pure_gauge_max_err_Q", 1e-10),
        ("action_fd_deriv_rel_err", 1e-8),
        ("gauss_conservation_err", 1e-8),
        ("var_energy_work_err", 1e-8),
        ("stokes_flux_err", 1e-8),
        ("parseval_unit_err", 1e-10),
    ):
        v = g6a.get(k)
        if not (is_finite_num(v) and 0.0 <= float(v) < lim):
            errs.append(f"g6_audit_{k}_fail({v})")
    vo = g6a.get("verlet_order")
    if not (is_finite_num(vo) and float(vo) > 1.8):
        errs.append(f"g6_audit_verlet_order_fail({vo})")
    if g6_run_obs is not None:
        h0_a = g6a.get("init_H0_cigar")
        if not (is_finite_num(h0_a) and abs(float(h0_a) - g6_run_obs["H0"]) / g6_run_obs["H0"] < 1e-10):
            errs.append(f"g6_audit_H0_mismatch({h0_a})")
        qt_a = g6a.get("final_Q_dP")
        if not (is_finite_num(qt_a) and abs(float(qt_a) - g6_run_obs["Q_dP_T"]) < 1e-10):
            errs.append(f"g6_audit_QT_mismatch({qt_a})")
    return errs


def validate_single_run(run_key: str, run: Any, *, spec_override: dict[str, Any] | None = None) -> dict[str, Any]:
    spec = spec_override if spec_override is not None else ROSTER[run_key]
    g1_reasons: list[str] = []
    g4_single_reasons: list[str] = []
    out: dict[str, Any] = {
        "valid_schema": False, "g1_single_ok": False, "g1_reasons": g1_reasons,
        "g4_single_ok": False, "g4_single_reasons": g4_single_reasons, "obs": {},
    }
    if (not isinstance(run, dict) or run.get("schema_version") != SCHEMA_VERSION
            or run.get("run_key") != run_key
            or run.get("rung") != spec["rung"]
            or run.get("arm") != spec["arm"]):
        g1_reasons.append(f"{run_key}:bad_header")
        return out

    # Explicit mixed-instrument metadata + solver_family validation
    inst = run.get("instrument")
    if not isinstance(inst, dict):
        g1_reasons.append(f"{run_key}:missing_instrument_meta")
        return out
    expected_inst = (
        ("balance_and_G3a_flux", "P_var"),
        ("inbound_G3b_G3c_flux", "P_band"),
        ("taper_profile", "quintic_C2"),
        ("solver_family", spec["solver_family"]),
    )
    for k, exp in expected_inst:
        if inst.get(k) != exp:
            g1_reasons.append(f"{run_key}:bad_instrument_{k}({inst.get(k)})")
    for k, exp in (
        ("r1_fpi", R1_SHELL_FPI), ("r2_fpi", R2_SHELL_FPI),
        ("taper_halfwidth_fpi", TAPER_DELTA_FPI),
        ("dt_solver_fpi", spec["dt_solver_fpi"]), ("dt_rec_fpi", DT_REC_FPI),
        ("arm_v", spec.get("arm_v", V_FAST)), ("arm_d0_fpi", spec.get("arm_d0_fpi", D0_FAST_FPI)),
    ):
        v = inst.get(k)
        if not (is_finite_num(v) and abs(float(v) - exp) <= 1e-12):
            g1_reasons.append(f"{run_key}:bad_instrument_{k}({v})")
    if inst.get("arm_charges") != [1, -1]:
        g1_reasons.append(f"{run_key}:bad_arm_charges({inst.get('arm_charges')})")

    # Grid validation
    grid = run.get("grid")
    if not isinstance(grid, dict):
        g1_reasons.append(f"{run_key}:missing_grid")
        return out
    for k in ("Nr", "Nz", "Ny"):
        if not (is_exact_int(grid.get(k)) and int(round(float(grid[k]))) == spec[k]):
            g1_reasons.append(f"{run_key}:bad_grid_{k}({grid.get(k)})")
    for k, exp in (("R_cigar", spec["R_cigar"]), ("h_rz_cigar", spec["h_rz_cigar"]),
                   ("dy_cigar", spec["dy_cigar"]), ("dt_solver_fpi", spec["dt_solver_fpi"]),
                   ("T_fpi", spec["T_fpi"])):
        v = grid.get(k)
        if not (is_finite_num(v) and abs(float(v) - exp) <= 1e-7):
            g1_reasons.append(f"{run_key}:bad_grid_{k}({v})")

    H0 = run.get("H0")
    if not (is_finite_num(H0) and float(H0) > 0.0):
        g1_reasons.append(f"{run_key}:bad_H0")
        return out
    H0 = float(H0)

    n_steps = int(round(spec["T_fpi"] / spec["dt_solver_fpi"]))
    n_snap = int(round(spec["T_fpi"] / DT_REC_FPI)) + 1
    dt_cig = spec["dt_solver_fpi"] / F_PI_OVER_MU

    # Compact per-step arrays: recompute W_chi1, W_chi2, max_balance_r1/r2, W2_in, W2_win_step directly
    ss = run.get("step_series")
    if not isinstance(ss, dict):
        g1_reasons.append(f"{run_key}:missing_step_series")
        return out
    s_idx = as_finite_vec(ss.get("step_idx"), n_steps + 1)
    s_H1 = as_finite_vec(ss.get("H_chi1"), n_steps + 1)
    s_H2 = as_finite_vec(ss.get("H_chi2"), n_steps + 1)
    s_P1 = as_finite_vec(ss.get("P1_var"), n_steps + 1)
    s_P2 = as_finite_vec(ss.get("P2_var"), n_steps + 1)
    s_P2b = as_finite_vec(ss.get("P2_band"), n_steps + 1)
    s_P2in = as_finite_vec(ss.get("P2_in"), n_steps + 1)
    if any(x is None for x in (s_idx, s_H1, s_H2, s_P1, s_P2, s_P2b, s_P2in)):
        g1_reasons.append(f"{run_key}:bad_step_series_arrays")
        return out
    if not bool(np.all(np.abs(s_idx - np.arange(n_steps + 1, dtype=np.float64)) <= 1e-12)):
        g1_reasons.append(f"{run_key}:bad_step_idx_grid")
        return out
    if float(np.min(s_P2in)) < -1e-14:
        g1_reasons.append(f"{run_key}:negative_step_P2_in({float(np.min(s_P2in)):.3e})")

    # Exact trapezoidal cumulative work and per-step shell balances recomputed directly from step_series
    W1_step = np.zeros(n_steps + 1, dtype=np.float64)
    W2_step = np.zeros(n_steps + 1, dtype=np.float64)
    W2in_step = np.zeros(n_steps + 1, dtype=np.float64)
    W1_step[1:] = np.cumsum(0.5 * dt_cig * (s_P1[:-1] + s_P1[1:]))
    W2_step[1:] = np.cumsum(0.5 * dt_cig * (s_P2[:-1] + s_P2[1:]))
    W2in_step[1:] = np.cumsum(0.5 * dt_cig * (s_P2in[:-1] + s_P2in[1:]))

    recomp_bal1 = float(np.max(np.abs(s_H1 + W1_step - s_H1[0]) / H0))
    recomp_bal2 = float(np.max(np.abs(s_H2 + W2_step - s_H2[0]) / H0))
    recomp_W2_in_T = float(W2in_step[-1])

    # Snapshot series & per-step extrema validation
    ser = run.get("series")
    ext = run.get("per_step_extrema")
    if not isinstance(ser, dict) or not isinstance(ext, dict):
        g1_reasons.append(f"{run_key}:missing_series_or_extrema")
        return out

    t_arr = as_finite_vec(ser.get("t"), n_snap)
    if t_arr is None or not check_uniform_grid(t_arr, 0.0, DT_REC_FPI, n_snap):
        g1_reasons.append(f"{run_key}:bad_t_grid")
        return out

    req_f = ("Q_dP", "Q_FF", "H_chi1", "H_chi2", "W_chi1", "W_chi2", "W2_in", "max_e_chi1",
             "Q_dP_left", "Q_dP_right", "Q_dP_omega_L", "Q_mid_cum", "Q_outer_cum",
             "min_z0_antipode", "high_k_frac", "W_proj_evol_cum")
    sv: dict[str, np.ndarray] = {}
    for k in req_f:
        v = as_finite_vec(ser.get(k), n_snap)
        if v is None:
            g1_reasons.append(f"{run_key}:bad_series_{k}")
            return out
        sv[k] = v
    bu_arr = as_nullable_int_list(ser.get("B_U"), n_snap)
    if bu_arr is None or any(x is None for x in bu_arr):
        g1_reasons.append(f"{run_key}:bad_B_U")
        return out
    z1 = as_nullable_float_list(ser.get("z_core_1"), n_snap)
    z2 = as_nullable_float_list(ser.get("z_core_2"), n_snap)
    w_snap = as_nullable_float_list(ser.get("core_rms_width_cigar"), n_snap)
    hd_l = as_nullable_int_list(ser.get("half_deg_L"), n_snap)
    hd_r = as_nullable_int_list(ser.get("half_deg_R"), n_snap)
    if z1 is None or z2 is None or w_snap is None or hd_l is None or hd_r is None:
        g1_reasons.append(f"{run_key}:bad_nullable_series")
        return out

    # Full anti-tamper cross-check: ALL 5 step_series ledgers vs snapshot series
    rec_stride = int(round(DT_REC_FPI / spec["dt_solver_fpi"]))
    for s_arr, k_snap in (
        (W1_step[::rec_stride], "W_chi1"),
        (W2_step[::rec_stride], "W_chi2"),
        (s_H1[::rec_stride], "H_chi1"),
        (s_H2[::rec_stride], "H_chi2"),
        (W2in_step[::rec_stride], "W2_in"),
    ):
        if float(np.max(np.abs(s_arr - sv[k_snap])) / H0) > 1e-11:
            g1_reasons.append(f"{run_key}:step_vs_snap_{k_snap}_mismatch")

    # Mandatory finite stored per-step extrema + non-negativity + anti-tamper bounds vs snapshots
    for k in ("max_post_gauss_resid", "W_proj_evol", "W_proj_evol_t5",
              "max_balance_r1", "max_balance_r2", "max_high_k_frac", "min_core_rms_width_cigar"):
        if not is_finite_num(ext.get(k)):
            g1_reasons.append(f"{run_key}:bad_ext_{k}")
            return out
    for k in ("max_post_gauss_resid", "W_proj_evol", "W_proj_evol_t5",
              "max_balance_r1", "max_balance_r2", "max_high_k_frac"):
        if float(ext[k]) < -1e-14:
            g1_reasons.append(f"{run_key}:negative_ext_{k}({ext[k]})")
    if float(ext["min_core_rms_width_cigar"]) <= 0.0:
        g1_reasons.append(f"{run_key}:nonpositive_min_width({ext['min_core_rms_width_cigar']})")
    if float(np.min(sv["high_k_frac"])) < -1e-14:
        g1_reasons.append(f"{run_key}:negative_snap_high_k")
    if float(np.min(sv["W_proj_evol_cum"])) < -1e-14:
        g1_reasons.append(f"{run_key}:negative_W_proj_cum")
    if n_snap > 1 and float(np.min(np.diff(sv["W_proj_evol_cum"]))) < -1e-12 * H0:
        g1_reasons.append(f"{run_key}:nonmonotone_W_proj_cum")

    idx_t5 = int(round(5.0 / DT_REC_FPI))
    if abs(float(sv["W_proj_evol_cum"][idx_t5]) - float(ext["W_proj_evol_t5"])) / H0 > 1e-11:
        g1_reasons.append(f"{run_key}:W_proj_t5_mismatch")
    if abs(float(sv["W_proj_evol_cum"][-1]) - float(ext["W_proj_evol"])) / H0 > 1e-11:
        g1_reasons.append(f"{run_key}:W_proj_T_mismatch")
    if float(np.max(sv["high_k_frac"])) > float(ext["max_high_k_frac"]) + 1e-11:
        g1_reasons.append(f"{run_key}:ext_high_k_below_snap")
    finite_widths = [w for w in w_snap if w is not None]
    if any(w <= 0.0 for w in finite_widths):
        g1_reasons.append(f"{run_key}:nonpositive_snap_width")
    if finite_widths and min(finite_widths) < float(ext["min_core_rms_width_cigar"]) - 1e-11:
        g1_reasons.append(f"{run_key}:ext_min_width_above_snap")

    if abs(float(ext["max_balance_r1"]) - recomp_bal1) > 1e-11:
        g1_reasons.append(f"{run_key}:ext_bal1_mismatch")
    if abs(float(ext["max_balance_r2"]) - recomp_bal2) > 1e-11:
        g1_reasons.append(f"{run_key}:ext_bal2_mismatch")

    # G1 physics/numerics checks
    if abs(float(sv["Q_dP_left"][0]) - 1.0) > 0.02 + EQ_EPS or abs(float(sv["Q_dP_right"][0]) + 1.0) > 0.02 + EQ_EPS:
        g1_reasons.append(f"{run_key}:init_half_charge_fail({sv['Q_dP_left'][0]:.4f},{sv['Q_dP_right'][0]:.4f})")
    if float(sv["H_chi2"][0]) / H0 < 0.98 - EQ_EPS:
        g1_reasons.append(f"{run_key}:init_enclosure_fail({sv['H_chi2'][0]/H0:.4f})")

    max_triple_diff = float(max(
        np.max(np.abs(sv["Q_dP"] - sv["Q_FF"])),
        np.max(np.abs(sv["Q_dP"] - np.asarray(bu_arr, dtype=np.float64))),
    ))
    if max_triple_diff > 0.02 + EQ_EPS:
        g1_reasons.append(f"{run_key}:triple_charge_fail({max_triple_diff:.4f})")

    if float(ext["max_post_gauss_resid"]) >= 1e-8:
        g1_reasons.append(f"{run_key}:post_gauss_fail({ext['max_post_gauss_resid']:.2e})")
    if float(ext["W_proj_evol"]) / H0 >= 1e-3:
        g1_reasons.append(f"{run_key}:W_proj_evol_fail({ext['W_proj_evol']/H0:.2e})")
    if recomp_bal1 >= spec["bal_limit"]:
        g1_reasons.append(f"{run_key}:bal1_var_fail({recomp_bal1:.3e}>={spec['bal_limit']:.1e})")
    if recomp_bal2 >= spec["bal_limit"]:
        g1_reasons.append(f"{run_key}:bal2_var_fail({recomp_bal2:.3e}>={spec['bal_limit']:.1e})")

    # G4 single-run resolution & boundary checks
    if recomp_W2_in_T / H0 >= 0.02:
        g4_single_reasons.append(f"{run_key}:inbound_fail({recomp_W2_in_T/H0:.4f})")
    max_hik = max(float(ext["max_high_k_frac"]), float(np.max(sv["high_k_frac"])))
    if max_hik >= 0.02:
        g4_single_reasons.append(f"{run_key}:high_k_fail({max_hik:.4f})")
    min_w = float(ext["min_core_rms_width_cigar"])
    if finite_widths:
        min_w = min(min_w, min(finite_widths))
    if min_w < 4.0 * spec["h_rz_cigar"] - EQ_EPS:
        g4_single_reasons.append(f"{run_key}:core_width_fail({min_w:.4f}<{4.0*spec['h_rz_cigar']:.4f})")

    # Recompute W2_win_step directly from step_series.P2_band on matched [1.50, 9.50] dt_kk=0.005 grid
    kk_res = None
    recomp_W2_win = None
    if spec["kk_applicable"]:
        kk_stride = int(round(KK_DT_FPI / spec["dt_solver_fpi"]))
        k0 = int(round(KK_T_START_FPI / spec["dt_solver_fpi"]))
        k1 = int(round(KK_T_END_FPI / spec["dt_solver_fpi"]))
        p2b_win = s_P2b[k0 : k1 + 1 : kk_stride]
        if len(p2b_win) != KK_NW:
            g1_reasons.append(f"{run_key}:bad_kk_window_slice")
            return out
        hann_w2 = (np.sin(math.pi * np.arange(KK_NW, dtype=np.float64) / float(KK_NW - 1)) ** 2) ** 2
        recomp_W2_win = float(KK_DT_FPI * np.sum(hann_w2 * (p2b_win / F_PI_OVER_MU)))
        if not is_finite_num(ext.get("W2_win_step")):
            g1_reasons.append(f"{run_key}:missing_ext_W2_win_step")
        elif abs(float(ext["W2_win_step"]) - recomp_W2_win) / H0 > 1e-11:
            g1_reasons.append(f"{run_key}:ext_W2_win_mismatch")
        kk_res = analyze_kk_traces(run.get("kk_traces"), H0, recomp_W2_win)
    else:
        if run.get("kk_traces") is not None:
            g1_reasons.append(f"{run_key}:unexpected_kk_on_prefix_run")
        if ext.get("W2_win_step") is not None:
            g1_reasons.append(f"{run_key}:unexpected_W2_win_step_on_prefix_run")

    d_vals, d_ok = compute_d_series(z1, z2, sv["Q_dP_left"], sv["Q_dP_right"])
    if not d_ok:
        g1_reasons.append(f"{run_key}:missing_active_centroid")
    t_070 = compute_first_inward_crossing(t_arr, d_vals, 0.70) if d_ok else None
    t_ann = compute_t_ann(t_arr, sv["H_chi1"] / H0)

    h1_t5 = float(sv["H_chi1"][idx_t5] / H0)
    w2_t5 = float(sv["W_chi2"][idx_t5] / H0)

    half_ball_err = abs((float(sv["Q_dP_omega_L"][0]) - float(sv["Q_dP_omega_L"][-1])) - (float(sv["Q_mid_cum"][-1]) + float(sv["Q_outer_cum"][-1])))
    max_abs_Q_all = float(max(np.max(np.abs(sv["Q_dP"])), np.max(np.abs(sv["Q_FF"]))))
    all_BU_zero = all(b == 0 for b in bu_arr)

    out["valid_schema"] = True
    out["g1_single_ok"] = len(g1_reasons) == 0
    out["g4_single_ok"] = len(g4_single_reasons) == 0
    out["obs"] = {
        "H0": H0,
        "H_chi1_over_H0": float(sv["H_chi1"][-1] / H0),
        "W2_over_H0": float(W2_step[-1] / H0),
        "H_chi1_t5_over_H0": h1_t5,
        "W2_t5_over_H0": w2_t5,
        "max_e_ratio": float(sv["max_e_chi1"][-1] / max(float(sv["max_e_chi1"][0]), 1e-30)),
        "bal1_var": recomp_bal1,
        "bal2_var": recomp_bal2,
        "W2_in_over_H0": float(recomp_W2_in_T / H0),
        "W_proj_evol_over_H0": float(ext["W_proj_evol"]) / H0,
        "W_proj_evol_t5_over_H0": float(ext["W_proj_evol_t5"]) / H0,
        "max_hik": max_hik,
        "min_width": min_w,
        "Q_dP_T": float(sv["Q_dP"][-1]),
        "max_abs_Q_all": max_abs_Q_all,
        "all_BU_zero": all_BU_zero,
        "half_ball_err": float(half_ball_err),
        "dQ_mid": float(sv["Q_mid_cum"][-1]),
        "dQ_outer": float(sv["Q_outer_cum"][-1]),
        "min_z0_T": float(sv["min_z0_antipode"][-1]),
        "half_deg_L_T": hd_l[-1],
        "half_deg_R_T": hd_r[-1],
        "t_070": t_070,
        "t_ann": t_ann,
        "kk_applicable": spec["kk_applicable"],
        "W2_win_over_H0": (float(recomp_W2_win / H0) if recomp_W2_win is not None else None),
        "kk": kk_res,
    }
    return out


# ---------------------------------------------------------------------------
# Full M13.4.2 Suite Evaluator (Strict P1 -> P2 -> P3 -> P4)
# ---------------------------------------------------------------------------
def verify_receipt(data_dir: Path, receipt: Any) -> tuple[bool, list[str]]:
    errs: list[str] = []
    if not isinstance(receipt, dict) or not isinstance(receipt.get("files"), dict):
        return False, ["invalid_receipt_structure"]
    fmap = receipt["files"]
    req = ["pre_exec.json", "g6_audit.json"] + [f"raw/{k}.json" for k in ALL_KEYS]
    for rel in req:
        if rel not in fmap:
            errs.append(f"receipt_missing_entry:{rel}")
    for rel, meta in fmap.items():
        try:
            raw = _read_raw_or_gz_bytes(data_dir / rel)
        except (OSError, EOFError, gzip.BadGzipFile) as exc:
            errs.append(f"receipt_read_error:{rel}:{type(exc).__name__}")
            continue
        if raw is None:
            errs.append(f"receipt_file_not_found:{rel}")
            continue
        if not isinstance(meta, dict) or meta.get("sha256") != hashlib.sha256(raw).hexdigest():
            errs.append(f"receipt_sha256_mismatch:{rel}")
        if not isinstance(meta, dict) or not is_exact_int(meta.get("bytes")) or int(round(float(meta["bytes"]))) != len(raw):
            errs.append(f"receipt_bytes_mismatch:{rel}")
    return len(errs) == 0, errs


def evaluate_m13_4_2(
    pre_exec: Any,
    g6_audit: Any,
    runs: dict[str, Any],
    summary: Any = None,
    receipt_errors: list[str] | None = None,
    summary_load_error: str | None = None,
    summary_checked: bool = False,
) -> dict[str, Any]:
    g1_reasons = validate_pre_exec(pre_exec)
    g2_int_reasons: list[str] = []
    g2_phys_reasons: list[str] = []
    g3_int_reasons: list[str] = []
    g3_phys_reasons: list[str] = []
    g4_reasons: list[str] = []
    g6_reasons: list[str] = list(receipt_errors or [])
    sum_mismatches: list[str] = ([summary_load_error] if summary_load_error else [])

    prim: dict[str, dict[str, Any]] = {}
    for k in PRIMARY_KEYS:
        if k not in runs or runs[k] is None:
            g1_reasons.append(f"missing_primary_run:{k}")
            prim[k] = {"valid_schema": False, "g1_single_ok": False, "g4_single_ok": False, "obs": {}}
        else:
            r = validate_single_run(k, runs[k])
            prim[k] = r
            g1_reasons.extend(r["g1_reasons"])
            g4_reasons.extend(r["g4_single_reasons"])

    # R2 -> dt2 evolution projection work on [0, 5.0]
    if prim["R2_A_fast"]["valid_schema"] and prim["dt2_A_fast"]["valid_schema"]:
        wp_r2 = prim["R2_A_fast"]["obs"]["W_proj_evol_t5_over_H0"]
        wp_dt = prim["dt2_A_fast"]["obs"]["W_proj_evol_t5_over_H0"]
        if not (wp_dt <= wp_r2 + EQ_EPS or (wp_r2 < 1e-6 and wp_dt < 1e-6)):
            g1_reasons.append(f"dt2_proj_work_increase({wp_r2:.2e}->{wp_dt:.2e})")

    # G2 & G3 evaluated on BOTH R1_A_fast and R2_A_fast
    if prim["R1_A_fast"]["valid_schema"] and prim["R2_A_fast"]["valid_schema"]:
        o1, o2 = prim["R1_A_fast"]["obs"], prim["R2_A_fast"]["obs"]
        if (o1["t_070"] is None) != (o2["t_070"] is None):
            g2_int_reasons.append(f"one_res_only_crossing(R1={o1['t_070']},R2={o2['t_070']})")
        elif o1["t_070"] is None:
            g2_phys_reasons.append("non_capture_no_d070_crossing")

        for tag, o in (("R1_A_fast", o1), ("R2_A_fast", o2)):
            if o["max_abs_Q_all"] > 0.02 + EQ_EPS or not o["all_BU_zero"]:
                g2_int_reasons.append(f"{tag}:global_Q_nonzero(maxQ={o['max_abs_Q_all']:.4f},allBU0={o['all_BU_zero']})")
            if o["half_ball_err"] > 0.02 + EQ_EPS:
                g2_int_reasons.append(f"{tag}:half_ball_balance_fail({o['half_ball_err']:.4f})")
            if abs(o["dQ_mid"] - 1.0) > 0.05 + EQ_EPS:
                g2_phys_reasons.append(f"{tag}:dQ_mid_miss({o['dQ_mid']:.4f})")
            if abs(o["dQ_outer"]) > 0.02 + EQ_EPS:
                g2_phys_reasons.append(f"{tag}:dQ_outer_miss({o['dQ_outer']:.4f})")
            fade_ok = (o["H_chi1_over_H0"] < 0.15) and (o["max_e_ratio"] < 0.10) and (o["t_ann"] is not None)
            if not fade_ok:
                g2_phys_reasons.append(f"{tag}:fade_fail(H1={o['H_chi1_over_H0']:.4f},er={o['max_e_ratio']:.4f},tann={o['t_ann']})")
            else:
                if o["min_z0_T"] < 0.15 - EQ_EPS:
                    g2_int_reasons.append(f"{tag}:post_fade_z0_cut_ambig({o['min_z0_T']:.4f})")
                elif o["half_deg_L_T"] is None or o["half_deg_R_T"] is None:
                    g2_int_reasons.append(f"{tag}:post_fade_missing_half_deg({o['half_deg_L_T']},{o['half_deg_R_T']})")
                elif o["half_deg_L_T"] != 0 or o["half_deg_R_T"] != 0:
                    g2_phys_reasons.append(f"{tag}:nontrivial_half_deg({o['half_deg_L_T']},{o['half_deg_R_T']})")

            # G3 Parseval integrity & physical radiation clauses (safe against kk=None or early error)
            kk = o["kk"]
            kk_valid = isinstance(kk, dict) and bool(kk.get("parseval_ok"))
            if not kk_valid:
                g3_int_reasons.extend([f"{tag}:{r}" for r in (kk["reasons"] if isinstance(kk, dict) and kk.get("reasons") else ["missing_kk"])])
            if o["W2_over_H0"] < 0.65 - EQ_EPS:
                g3_phys_reasons.append(f"{tag}:W2_below_065({o['W2_over_H0']:.4f})")
            if kk_valid:
                if o["W2_win_over_H0"] is None or o["W2_win_over_H0"] < 0.25 - EQ_EPS or kk["denom_pos"] <= 0.0:
                    g3_phys_reasons.append(f"{tag}:W2_win_below_025({o['W2_win_over_H0']})")
                sh = kk["kk_verified_pos_share"]
                if sh is None or sh < 0.60 - EQ_EPS:
                    g3_phys_reasons.append(f"{tag}:kk_share_below_060({sh})")

        # G4 R1 -> R2 refinement
        if (o1["t_ann"] is None) != (o2["t_ann"] is None):
            g4_reasons.append(f"one_sided_unwinding_R1_R2({o1['t_ann']},{o2['t_ann']})")
        elif o1["t_ann"] is not None and abs(o1["t_ann"] - o2["t_ann"]) > 0.25 + EQ_EPS:
            g4_reasons.append(f"R1_R2_t_ann_diff({abs(o1['t_ann']-o2['t_ann']):.4f})")
        if abs(o1["W2_over_H0"] - o2["W2_over_H0"]) > 0.05 + EQ_EPS:
            g4_reasons.append(f"R1_R2_W2_diff({abs(o1['W2_over_H0']-o2['W2_over_H0']):.4f})")
        if abs(o1["H_chi1_over_H0"] - o2["H_chi1_over_H0"]) > 0.05 + EQ_EPS:
            g4_reasons.append(f"R1_R2_H1_diff({abs(o1['H_chi1_over_H0']-o2['H_chi1_over_H0']):.4f})")
        sh1 = o1["kk"].get("kk_verified_pos_share") if isinstance(o1["kk"], dict) else None
        sh2 = o2["kk"].get("kk_verified_pos_share") if isinstance(o2["kk"], dict) else None
        if sh1 is not None and sh2 is not None and abs(sh1 - sh2) > 0.05 + EQ_EPS:
            g4_reasons.append(f"R1_R2_kk_diff({abs(sh1 - sh2):.4f})")
        if not (o2["max_hik"] <= o1["max_hik"] + EQ_EPS or (o1["max_hik"] < 1e-4 and o2["max_hik"] < 1e-4)):
            g4_reasons.append(f"R1_R2_high_k_growth({o1['max_hik']:.2e}->{o2['max_hik']:.2e})")

    # G4 R2 -> dt2 prefix [0, 5.0]
    if prim["R2_A_fast"]["valid_schema"] and prim["dt2_A_fast"]["valid_schema"]:
        o2, od = prim["R2_A_fast"]["obs"], prim["dt2_A_fast"]["obs"]
        if abs(o2["W2_t5_over_H0"] - od["W2_t5_over_H0"]) > 0.02 + EQ_EPS:
            g4_reasons.append(f"R2_dt2_W2_t5_diff({abs(o2['W2_t5_over_H0']-od['W2_t5_over_H0']):.4f})")
        if abs(o2["H_chi1_t5_over_H0"] - od["H_chi1_t5_over_H0"]) > 0.02 + EQ_EPS:
            g4_reasons.append(f"R2_dt2_H1_t5_diff({abs(o2['H_chi1_t5_over_H0']-od['H_chi1_t5_over_H0']):.4f})")
        if o2["t_ann"] is not None and o2["t_ann"] <= 4.25 + EQ_EPS:
            if od["t_ann"] is None:
                g4_reasons.append("R2_dt2_one_sided_early_unwinding")
            elif abs(o2["t_ann"] - od["t_ann"]) > 0.10 + EQ_EPS:
                g4_reasons.append(f"R2_dt2_t_ann_diff({abs(o2['t_ann']-od['t_ann']):.4f})")

    # G6 Independent Spatial-Operator & 2nd-Order Audit (G6_A_fast vs R1_A_fast)
    g6_obs = None
    if "G6_A_fast" not in runs or runs["G6_A_fast"] is None:
        g6_reasons.append("missing_G6_A_fast")
    else:
        rg6 = validate_single_run("G6_A_fast", runs["G6_A_fast"])
        g6_reasons.extend(rg6["g1_reasons"])
        g6_reasons.extend(rg6["g4_single_reasons"])
        if rg6["valid_schema"]:
            g6_obs = rg6["obs"]
            g6_kk_valid = isinstance(g6_obs["kk"], dict) and bool(g6_obs["kk"].get("parseval_ok"))
            if not g6_kk_valid:
                g6_reasons.append("G6_A_fast:parseval_fail")
            if g6_obs["max_abs_Q_all"] > 0.02 + EQ_EPS or not g6_obs["all_BU_zero"]:
                g6_reasons.append(f"G6_A_fast:global_Q_nonzero(maxQ={g6_obs['max_abs_Q_all']:.4f},allBU0={g6_obs['all_BU_zero']})")
            if g6_obs["half_ball_err"] > 0.02 + EQ_EPS:
                g6_reasons.append(f"G6_A_fast:half_ball_fail({g6_obs['half_ball_err']:.4f})")
            g6_fade_ok = (g6_obs["H_chi1_over_H0"] < 0.15) and (g6_obs["max_e_ratio"] < 0.10) and (g6_obs["t_ann"] is not None)
            g6_hd_admissible = False
            if g6_fade_ok:
                if g6_obs["min_z0_T"] < 0.15 - EQ_EPS:
                    g6_reasons.append(f"G6_A_fast:post_fade_z0_cut_ambig({g6_obs['min_z0_T']:.4f})")
                elif g6_obs["half_deg_L_T"] is None or g6_obs["half_deg_R_T"] is None:
                    g6_reasons.append(f"G6_A_fast:post_fade_missing_half_deg({g6_obs['half_deg_L_T']},{g6_obs['half_deg_R_T']})")
                else:
                    g6_hd_admissible = True
            if prim["R1_A_fast"]["valid_schema"]:
                o1 = prim["R1_A_fast"]["obs"]
                # G2 physical limits: capture, charge transfers, fade, unwinding, final half-degrees
                if (o1["t_070"] is not None) != (g6_obs["t_070"] is not None):
                    g6_reasons.append(f"G6_vs_R1_t070_opposite_side(R1={o1['t_070']},G6={g6_obs['t_070']})")
                if abs(o1["dQ_mid"] - g6_obs["dQ_mid"]) > 0.05 + EQ_EPS:
                    g6_reasons.append(f"G6_vs_R1_dQ_mid_diff({abs(o1['dQ_mid']-g6_obs['dQ_mid']):.4f})")
                if (abs(o1["dQ_mid"] - 1.0) <= 0.05 + EQ_EPS) != (abs(g6_obs["dQ_mid"] - 1.0) <= 0.05 + EQ_EPS):
                    g6_reasons.append(f"G6_vs_R1_dQ_mid_opposite_side(R1={o1['dQ_mid']:.4f},G6={g6_obs['dQ_mid']:.4f})")
                if abs(o1["dQ_outer"] - g6_obs["dQ_outer"]) > 0.02 + EQ_EPS:
                    g6_reasons.append(f"G6_vs_R1_dQ_outer_diff({abs(o1['dQ_outer']-g6_obs['dQ_outer']):.4f})")
                if (abs(o1["dQ_outer"]) <= 0.02 + EQ_EPS) != (abs(g6_obs["dQ_outer"]) <= 0.02 + EQ_EPS):
                    g6_reasons.append(f"G6_vs_R1_dQ_outer_opposite_side(R1={o1['dQ_outer']:.4f},G6={g6_obs['dQ_outer']:.4f})")
                if (o1["t_ann"] is None) != (g6_obs["t_ann"] is None):
                    g6_reasons.append("G6_vs_R1_event_mismatch")
                elif o1["t_ann"] is not None and abs(o1["t_ann"] - g6_obs["t_ann"]) > 0.25 + EQ_EPS:
                    g6_reasons.append(f"G6_vs_R1_t_ann_diff({abs(o1['t_ann']-g6_obs['t_ann']):.4f})")
                for fld in ("W2_over_H0", "H_chi1_over_H0"):
                    if abs(o1[fld] - g6_obs[fld]) > 0.05 + EQ_EPS:
                        g6_reasons.append(f"G6_vs_R1_{fld}_diff({abs(o1[fld]-g6_obs[fld]):.4f})")
                if (o1["H_chi1_over_H0"] < 0.15) != (g6_obs["H_chi1_over_H0"] < 0.15):
                    g6_reasons.append("G6_vs_R1_H1_opposite_side")
                if (o1["max_e_ratio"] < 0.10) != (g6_obs["max_e_ratio"] < 0.10):
                    g6_reasons.append(f"G6_vs_R1_max_e_ratio_opposite_side(R1={o1['max_e_ratio']:.4f},G6={g6_obs['max_e_ratio']:.4f})")
                r1_fade_ok = (o1["H_chi1_over_H0"] < 0.15) and (o1["max_e_ratio"] < 0.10) and (o1["t_ann"] is not None)
                r1_hd_admissible = (r1_fade_ok and o1["min_z0_T"] >= 0.15 - EQ_EPS
                                    and o1["half_deg_L_T"] is not None and o1["half_deg_R_T"] is not None)
                if r1_hd_admissible and g6_hd_admissible:
                    r1_hd0 = (o1["half_deg_L_T"] == 0 and o1["half_deg_R_T"] == 0)
                    g6_hd0 = (g6_obs["half_deg_L_T"] == 0 and g6_obs["half_deg_R_T"] == 0)
                    if r1_hd0 != g6_hd0:
                        g6_reasons.append(
                            f"G6_vs_R1_half_deg_opposite_side(R1=({o1['half_deg_L_T']},{o1['half_deg_R_T']}),"
                            f"G6=({g6_obs['half_deg_L_T']},{g6_obs['half_deg_R_T']}))"
                        )
                # G3 physical limits: outward work, windowed flux, verified KK share
                if (o1["W2_over_H0"] >= 0.65 - EQ_EPS) != (g6_obs["W2_over_H0"] >= 0.65 - EQ_EPS):
                    g6_reasons.append("G6_vs_R1_W2_opposite_side")
                o1_kk_ok = isinstance(o1["kk"], dict) and bool(o1["kk"].get("parseval_ok"))
                if o1_kk_ok and g6_kk_valid:
                    w1_win = o1["W2_win_over_H0"]
                    wg_win = g6_obs["W2_win_over_H0"]
                    if w1_win is not None and wg_win is not None:
                        if abs(w1_win - wg_win) > 0.05 + EQ_EPS:
                            g6_reasons.append(f"G6_vs_R1_W2_win_diff({abs(w1_win-wg_win):.4f})")
                        r1_win_ok = (w1_win >= 0.25 - EQ_EPS) and (o1["kk"]["denom_pos"] > 0.0)
                        g6_win_ok = (wg_win >= 0.25 - EQ_EPS) and (g6_obs["kk"]["denom_pos"] > 0.0)
                        if r1_win_ok != g6_win_ok:
                            g6_reasons.append(f"G6_vs_R1_W2_win_opposite_side(R1={w1_win:.4f},G6={wg_win:.4f})")
                sh1 = o1["kk"].get("kk_verified_pos_share") if isinstance(o1["kk"], dict) else None
                shg = g6_obs["kk"].get("kk_verified_pos_share") if isinstance(g6_obs["kk"], dict) else None
                if sh1 is not None and shg is not None:
                    if abs(sh1 - shg) > 0.05 + EQ_EPS:
                        g6_reasons.append(f"G6_vs_R1_kk_diff({abs(sh1-shg):.4f})")
                    if (sh1 >= 0.60 - EQ_EPS) != (shg >= 0.60 - EQ_EPS):
                        g6_reasons.append("G6_vs_R1_kk_opposite_side")
    g6_reasons.extend(validate_g6_audit(g6_audit, g6_obs))

    # Build headline scalars
    scalars: dict[str, Any] = {}
    for rk, o in (("R1_A_fast", prim["R1_A_fast"].get("obs", {})),
                  ("R2_A_fast", prim["R2_A_fast"].get("obs", {})),
                  ("G6_A_fast", g6_obs or {})):
        if o:
            kk = o.get("kk") or {}
            scalars[f"{rk}_W2_over_H0"] = o.get("W2_over_H0")
            scalars[f"{rk}_H_chi1_over_H0"] = o.get("H_chi1_over_H0")
            scalars[f"{rk}_W2_win_over_H0"] = o.get("W2_win_over_H0")
            scalars[f"{rk}_kk_verified_pos_share"] = kk.get("kk_verified_pos_share")
            scalars[f"{rk}_singlet_pos_share"] = kk.get("singlet_pos_share")
            scalars[f"{rk}_denom_pos"] = kk.get("denom_pos")
            scalars[f"{rk}_resolved_pos"] = kk.get("resolved_pos")
            scalars[f"{rk}_verified_pos"] = kk.get("verified_pos")
            scalars[f"{rk}_bal1_var"] = o.get("bal1_var")
            scalars[f"{rk}_bal2_var"] = o.get("bal2_var")
            scalars[f"{rk}_dQ_mid"] = o.get("dQ_mid")
            scalars[f"{rk}_dQ_outer"] = o.get("dQ_outer")
            scalars[f"{rk}_half_deg_L_T"] = o.get("half_deg_L_T")
            scalars[f"{rk}_half_deg_R_T"] = o.get("half_deg_R_T")
            scalars[f"{rk}_t_070"] = o.get("t_070")
            scalars[f"{rk}_t_ann"] = o.get("t_ann")
    if prim["dt2_A_fast"].get("obs"):
        od = prim["dt2_A_fast"]["obs"]
        scalars["dt2_A_fast_H_chi1_t5_over_H0"] = od.get("H_chi1_t5_over_H0")
        scalars["dt2_A_fast_W2_t5_over_H0"] = od.get("W2_t5_over_H0")
        scalars["dt2_A_fast_kk_applicable"] = False

    # Strict P1 -> P2 -> P3 -> P4 routing (P1 strictly before P2 receipt/summary/G6!)
    g1_ok = len(g1_reasons) == 0
    g2_int_ok = len(g2_int_reasons) == 0
    g3_int_ok = len(g3_int_reasons) == 0
    g4_ok = len(g4_reasons) == 0
    prim_int_ok = g1_ok and g2_int_ok and g3_int_ok and g4_ok
    g2_phys_ok = len(g2_phys_reasons) == 0
    g3_phys_ok = len(g3_phys_reasons) == 0
    g6_ok = len(g6_reasons) == 0

    if not prim_int_ok:
        prio, verdict = 1, VERDICT_P1
    elif not g6_ok:
        prio, verdict = 2, VERDICT_P2
    elif g2_phys_ok and g3_phys_ok:
        prio, verdict = 3, VERDICT_P3
    else:
        prio, verdict = 4, VERDICT_P4

    if summary_checked or summary is not None or summary_load_error is not None:
        if summary_load_error is None:
            if not isinstance(summary, dict):
                sum_mismatches.append("summary_not_dict_or_null")
            elif summary.get("verdict") != verdict or summary.get("priority") != prio:
                sum_mismatches.append(f"summary_verdict_mismatch({summary.get('verdict')}!={verdict})")
            elif not isinstance(summary.get("scalars"), dict):
                sum_mismatches.append("summary_scalars_not_dict")
            else:
                sc_s = summary["scalars"]
                for k, v in scalars.items():
                    vs = sc_s.get(k)
                    if isinstance(v, bool) or v is None:
                        if vs != v:
                            sum_mismatches.append(f"summary_scalar_mismatch:{k}")
                    elif not (is_finite_num(vs) and abs(float(vs) - float(v)) <= 1e-10 * max(1.0, abs(float(v)))):
                        sum_mismatches.append(f"summary_scalar_mismatch:{k}")
        if sum_mismatches and prim_int_ok:
            prio, verdict = 2, VERDICT_P2

    return {
        "schema_version": SCHEMA_VERSION,
        "verdict": verdict,
        "priority": prio,
        "gates": {
            "G1": g1_ok,
            "G2": g2_int_ok and g2_phys_ok,
            "G3": g3_int_ok and g3_phys_ok,
            "G4": g4_ok,
            "G6": g6_ok and len(sum_mismatches) == 0,
        },
        "primary_integrity_ok": prim_int_ok,
        "scalars": scalars,
        "reasons": {
            "G1": g1_reasons,
            "G2_integrity": g2_int_reasons,
            "G2_physical": g2_phys_reasons,
            "G3_integrity": g3_int_reasons,
            "G3_physical": g3_phys_reasons,
            "G4": g4_reasons,
            "G6": g6_reasons,
            "summary_mismatches": sum_mismatches,
        },
    }


# ---------------------------------------------------------------------------
# Verified Single-Fault Exposing Mutation Fixture Suite
# ---------------------------------------------------------------------------
def _synth_hankel_channel(
    t: np.ndarray, mass: float, ell: int, om_c: float, om_w: float, target_w2: float,
    phase_sign: float = +1.0, flat_phase_at_omc: bool = False, disp_mass_override: float | None = None,
):
    n_w = len(t); dt = float(t[1] - t[0])
    w = np.sin(math.pi * np.arange(n_w, dtype=np.float64) / float(n_w - 1)) ** 2
    omega = 2.0 * math.pi * np.fft.rfftfreq(n_w, d=dt)
    s1 = np.zeros(len(omega), dtype=np.complex128)
    s2 = np.zeros(len(omega), dtype=np.complex128)
    m_eff = mass if disp_mass_override is None else disp_mass_override
    phi_flat = hankel_phase_advance(ell, math.sqrt(max(om_c * om_c - m_eff * m_eff, 1e-6))) if flat_phase_at_omc else 0.0
    t_mid = 0.5 * (t[0] + t[-1])
    for k in range(1, len(omega)):
        om = float(omega[k])
        if om <= max(mass, m_eff) + 0.05:
            continue
        amp = math.exp(-0.5 * ((om - om_c) / om_w) ** 2)
        if amp < 1e-9:
            continue
        k_eff = math.sqrt(om * om - m_eff * m_eff)
        if flat_phase_at_omc:
            # Positive outward group delay tau_g = +0.02 > 0, but alternating curvature
            # makes sigma_tau > tau_g so every interior bin fails the lag margin tau_g - sigma_tau > 0
            # while remaining close enough to phi_flat to pass dispersion when lag is bypassed.
            phi = max(0.2, phi_flat + 0.02 * (om - om_c) + 0.08 * (1.0 if (k % 2 == 0) else -1.0))
        else:
            phi = phase_sign * hankel_phase_advance(ell, k_eff)
        base = amp * np.exp(-1j * om * t_mid)
        s1[k] = base
        s2[k] = base * np.exp(-1j * phi)
    x1 = np.fft.irfft(s1, n=n_w)
    x2 = np.fft.irfft(s2, n=n_w)
    safe = w > 1e-3
    e1 = np.zeros(n_w); e2 = np.zeros(n_w)
    e1[safe] = x1[safe] / w[safe]; e2[safe] = x2[safe] / w[safe]
    cur = float(dt * np.sum((w * w) * (e2 * e2)))
    sc = math.sqrt(abs(target_w2) / max(cur, 1e-30))
    e1 *= sc; e2 *= sc
    f1 = e1 * (1.0 if target_w2 >= 0 else -1.0)
    f2 = e2 * (1.0 if target_w2 >= 0 else -1.0)
    return e1, f1, e2, f2


def _make_synth_run(
    run_key: str, *, H0: float = 6.1, bal_inject: float = 0.0,
    phase_sign: float = +1.0, flat_phase_at_omc: bool = False, disp_mass_override: float | None = None,
    om_w_override: float = 1.5, mixed_inward_frac: float = 0.0, t_ann_shift: float = 0.0,
):
    spec = ROSTER[run_key]
    n_steps = int(round(spec["T_fpi"] / spec["dt_solver_fpi"]))
    n_snap = int(round(spec["T_fpi"] / DT_REC_FPI)) + 1
    dt_cig = spec["dt_solver_fpi"] / F_PI_OVER_MU
    t_step = spec["dt_solver_fpi"] * np.arange(n_steps + 1, dtype=np.float64)
    t_snap = DT_REC_FPI * np.arange(n_snap, dtype=np.float64)
    rec_stride = int(round(DT_REC_FPI / spec["dt_solver_fpi"]))

    tc = 4.2 + t_ann_shift
    sig = 0.55
    P_var = H0 * (0.96 / (2.0 * sig)) * (1.0 / np.cosh((t_step - tc) / sig) ** 2) * F_PI_OVER_MU
    W_ex = np.zeros(n_steps + 1, dtype=np.float64)
    W_ex[1:] = np.cumsum(0.5 * dt_cig * (P_var[:-1] + P_var[1:]))
    H1_step = H0 - W_ex + bal_inject * H0 * np.sin(0.5 * math.pi * t_step / spec["T_fpi"])
    H2_step = H0 - W_ex
    P2_in = np.full(n_steps + 1, 1e-5 * H0 * F_PI_OVER_MU)
    W2_in = np.zeros(n_steps + 1, dtype=np.float64)
    W2_in[1:] = np.cumsum(0.5 * dt_cig * (P2_in[:-1] + P2_in[1:]))

    P2_band = P_var.copy()
    kk_obj = None
    w2_win_val = None
    if spec["kk_applicable"]:
        kk_stride = int(round(KK_DT_FPI / spec["dt_solver_fpi"]))
        k0 = int(round(KK_T_START_FPI / spec["dt_solver_fpi"]))
        k1 = int(round(KK_T_END_FPI / spec["dt_solver_fpi"]))
        t_kk = np.round(KK_T_START_FPI + KK_DT_FPI * np.arange(KK_NW), 10)
        e1, f1, e2, f2 = _synth_hankel_channel(
            t_kk, M_VEC_NY24_FPI[0], 1, 11.5, om_w_override, 0.55 * H0,
            phase_sign=phase_sign, flat_phase_at_omc=flat_phase_at_omc, disp_mass_override=disp_mass_override,
        )
        chans = [{
            "id": "vec1_l1", "species": "vector", "n": 1, "ell": 1, "mass_fpi": M_VEC_NY24_FPI[0],
            "phase_component": "E", "E_r1": e1.tolist(), "F_r1": f1.tolist(),
            "E_r2": e2.tolist(), "F_r2": f2.tolist(),
        }]
        p2_kk_tot = e2 * f2
        if mixed_inward_frac > 0.0:
            ei1, fi1, ei2, fi2 = _synth_hankel_channel(
                t_kk, M_PI_FPI, 2, 5.0, 1.2, -mixed_inward_frac * H0, phase_sign=-1.0,
            )
            chans.append({
                "id": "pi_in_l2", "species": "pion", "n": 0, "ell": 2, "mass_fpi": M_PI_FPI,
                "phase_component": "E", "E_r1": ei1.tolist(), "F_r1": fi1.tolist(),
                "E_r2": ei2.tolist(), "F_r2": fi2.tolist(),
            })
            p2_kk_tot = p2_kk_tot + ei2 * fi2
        rem = 0.02 * np.abs(e2 * f2)
        P2_band_kk = (p2_kk_tot + rem) * F_PI_OVER_MU
        P2_band[k0 : k1 + 1 : kk_stride] = P2_band_kk
        hw2 = (np.sin(math.pi * np.arange(KK_NW) / (KK_NW - 1)) ** 2) ** 2
        w2_win_val = float(KK_DT_FPI * np.sum(hw2 * (P2_band_kk / F_PI_OVER_MU)))
        kk_obj = {
            "r1_fpi": R1_SHELL_FPI, "r2_fpi": R2_SHELL_FPI,
            "t_start_fpi": KK_T_START_FPI, "t_end_fpi": KK_T_END_FPI,
            "dt_fpi": KK_DT_FPI, "N_w": KK_NW, "t": t_kk.tolist(),
            "kk_masses_fpi": {"pion": M_PI_FPI, "singlet": 0.0, "vector": list(M_VEC_NY24_FPI)},
            "channels": chans, "remainder_flux_r2": rem.tolist(),
        }

    q_fade = 0.5 * (1.0 - np.tanh((t_snap - 2.1) / 0.20))
    ql = q_fade / max(q_fade[0], 1e-12)
    qr = -ql
    z1 = [(-0.5 * D0_FAST_FPI + V_FAST * float(ti)) if qli > 0.15 else None for ti, qli in zip(t_snap, ql)]
    z2 = [(+0.5 * D0_FAST_FPI - V_FAST * float(ti)) if qli > 0.15 else None for ti, qli in zip(t_snap, ql)]
    q_mid = 1.0 - ql
    q_out = np.full(n_snap, 1e-4) * q_mid

    wp_end = (5e-8 if run_key == "dt2_A_fast" else 1e-7) * H0
    wp_cum = np.linspace(0.0, wp_end, n_snap)
    idx_t5 = int(round(5.0 / DT_REC_FPI))
    wp_t5 = float(wp_cum[idx_t5])

    return {
        "schema_version": SCHEMA_VERSION,
        "run_key": run_key,
        "rung": spec["rung"],
        "arm": spec["arm"],
        "resumed_from_step": None,
        "instrument": {
            "balance_and_G3a_flux": "P_var",
            "inbound_G3b_G3c_flux": "P_band",
            "r1_fpi": R1_SHELL_FPI, "r2_fpi": R2_SHELL_FPI,
            "taper_profile": "quintic_C2", "taper_halfwidth_fpi": TAPER_DELTA_FPI,
            "dt_solver_fpi": spec["dt_solver_fpi"], "dt_rec_fpi": DT_REC_FPI,
            "dt_kk_fpi": KK_DT_FPI, "kk_window_fpi": [KK_T_START_FPI, KK_T_END_FPI],
            "arm_v": V_FAST, "arm_d0_fpi": D0_FAST_FPI, "arm_charges": [1, -1],
            "solver_family": spec["solver_family"],
        },
        "grid": {
            "Nr": spec["Nr"], "Nz": spec["Nz"], "Ny": spec["Ny"],
            "R_cigar": spec["R_cigar"], "Y_cigar": Y_CIGAR,
            "h_rz_cigar": spec["h_rz_cigar"], "dy_cigar": spec["dy_cigar"],
            "dt_solver_fpi": spec["dt_solver_fpi"], "dt_rec_fpi": DT_REC_FPI, "T_fpi": spec["T_fpi"],
        },
        "H0": H0,
        "W_proj_seed": 1e-3 * H0,
        "per_step_extrema": {
            "n_steps": n_steps,
            "max_pre_gauss_resid": 1e-6,
            "max_post_gauss_resid": 1e-12,
            "max_pcg_resid": 1e-11,
            "W_proj_evol": wp_end,
            "W_proj_evol_t5": wp_t5,
            "max_balance_r1": float(np.max(np.abs(H1_step + W_ex - H1_step[0]) / H0)),
            "max_balance_r2": float(np.max(np.abs(H2_step + W_ex - H2_step[0]) / H0)),
            "W2_win_step": w2_win_val,
            "max_high_k_frac": 2e-4 if spec["Nr"] == 288 else 1.5e-4,
            "min_core_rms_width_cigar": 0.72,
        },
        "step_series": {
            "step_idx": list(range(n_steps + 1)),
            "H_chi1": H1_step.tolist(),
            "H_chi2": H2_step.tolist(),
            "P1_var": P_var.tolist(),
            "P2_var": P_var.tolist(),
            "P2_band": P2_band.tolist(),
            "P2_in": P2_in.tolist(),
        },
        "series": {
            "t": np.round(t_snap, 10).tolist(),
            "Q_dP": [0.0] * n_snap,
            "Q_FF": [0.0] * n_snap,
            "B_U": [0] * n_snap,
            "z_core_1": z1, "z_core_2": z2,
            "high_k_frac": [1e-4] * n_snap,
            "core_rms_width_cigar": [0.75] * n_snap,
            "W_proj_evol_cum": wp_cum.tolist(),
            "H_chi1": H1_step[::rec_stride].tolist(),
            "H_chi2": H2_step[::rec_stride].tolist(),
            "W_chi1": W_ex[::rec_stride].tolist(),
            "W_chi2": W_ex[::rec_stride].tolist(),
            "P2_out": P_var[::rec_stride].tolist(),
            "P2_in": P2_in[::rec_stride].tolist(),
            "W2_in": W2_in[::rec_stride].tolist(),
            "max_e_chi1": (1.0 - 0.99 * (W_ex[::rec_stride] / H0)).tolist(),
            "Q_dP_left": ql.tolist(), "Q_dP_right": qr.tolist(),
            "Q_dP_omega_L": (ql - q_out).tolist(),
            "half_deg_L": [0] * n_snap, "half_deg_R": [0] * n_snap,
            "F_mid": [0.0] * n_snap, "Q_mid_cum": q_mid.tolist(),
            "F_outer": [0.0] * n_snap, "Q_outer_cum": q_out.tolist(),
            "min_z0_antipode": [1.95] * n_snap,
        },
        "kk_traces": kk_obj,
    }


def _make_clean_bundle():
    pre = {
        "schema_version": SCHEMA_VERSION,
        "pure_gauge_max_err_e": 1e-14, "pure_gauge_max_err_S": 1e-15,
        "pure_gauge_max_err_Pvar": 1e-15, "pure_gauge_max_err_Q": 1e-15,
        "face_bc_minus_Y_err": 0.0, "face_bc_plus_Y_err": 0.0,
        "unproj_gauss_order": 4.0, "unproj_gauss_err_fine": 1e-10,
        "unproj_energy_order": 4.0, "unproj_energy_err_fine": 1e-12,
        "var_energy_work_err": 1e-12,
        "static_single_Q_dP": 1.0, "static_single_Q_FF": 0.999, "static_single_B_U": 1,
        "pvar_sensitivity_mutation": {
            "baseline": {"bal1_var": 1.5e-4, "bal2_var": 6.3e-5},
            "noang_mut": {"bal1_var": 0.21, "bal2_var": 0.18},
            "pde_damp_mut": {"bal1_var": 0.072, "bal2_var": 0.079},
        },
    }
    runs = {k: _make_synth_run(k) for k in ALL_KEYS}
    g6a = {
        "schema_version": SCHEMA_VERSION,
        "native_dt_fpi": G6_NATIVE_DT_FPI,
        "solver_family": G6_SOLVER_FAMILY,
        "pure_gauge_max_err_e": 1e-14, "pure_gauge_max_err_S": 1e-14,
        "pure_gauge_max_err_Pvar": 1e-14, "pure_gauge_max_err_Q": 1e-14,
        "action_fd_deriv_rel_err": 1e-10, "gauss_conservation_err": 1e-12,
        "var_energy_work_err": 1e-12, "stokes_flux_err": 1e-12,
        "parseval_unit_err": 1e-15, "verlet_order": 2.0,
        "init_H0_cigar": runs["G6_A_fast"]["H0"], "final_Q_dP": 0.0,
    }
    return pre, g6a, runs


def _only_reasons(res: dict[str, Any]) -> dict[str, list[str]]:
    return {k: v for k, v in res["reasons"].items() if v}


def run_self_test() -> int:
    print("Running M13.4.2 verified mutation fixture suite...")
    passed = 0; total = 0

    def check(name: str, res: dict[str, Any], exp_v: str, pred=None):
        nonlocal passed, total
        total += 1
        ok = (res["verdict"] == exp_v) and (pred is None or pred(res))
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:52s} -> P{res['priority']} {res['verdict']}")
        if not ok:
            print("    REASONS:", _only_reasons(res))
        else:
            passed += 1

    # 01. Clean P3
    p, g, r = _make_clean_bundle()
    check("01_clean_p3_pass", evaluate_m13_4_2(p, g, r), VERDICT_P3,
          lambda x: x["scalars"]["dt2_A_fast_kk_applicable"] is False and _only_reasons(x) == {})

    # 02. Mixed inward/outward wave still passes when verified outward >= 60% of positive denom
    p, g, r = _make_clean_bundle()
    for k in ("R1_A_fast", "R2_A_fast", "G6_A_fast"):
        r[k] = _make_synth_run(k, mixed_inward_frac=0.10)
    check("02_mixed_inward_outward_valid_p3", evaluate_m13_4_2(p, g, r), VERDICT_P3)

    # 03. Tight P_var balance fail on R2 (6e-4 >= 5e-4) -> P1 alone
    p, g, r = _make_clean_bundle()
    r["R2_A_fast"] = _make_synth_run("R2_A_fast", bal_inject=6e-4)
    check("03_tight_pvar_balance_6e4_fail_p1", evaluate_m13_4_2(p, g, r), VERDICT_P1,
          lambda x: list(_only_reasons(x).keys()) == ["G1"] and len(x["reasons"]["G1"]) == 1 and "bal1_var_fail" in x["reasons"]["G1"][0])

    # 04. Wrong instrument label -> P1 alone
    p, g, r = _make_clean_bundle()
    r["R2_A_fast"]["instrument"]["balance_and_G3a_flux"] = "P_band"
    check("04_wrong_instrument_flux_label_p1", evaluate_m13_4_2(p, g, r), VERDICT_P1,
          lambda x: list(_only_reasons(x).keys()) == ["G1"])

    # 05. TRUE single-fault triple-charge disagreement (|Q_dP|=0.015, |Q_FF|=0.015 pass G2; |Q_dP-Q_FF|=0.030 fails G1 alone!)
    p, g, r = _make_clean_bundle()
    r["R2_A_fast"]["series"]["Q_dP"][50] = +0.015
    r["R2_A_fast"]["series"]["Q_FF"][50] = -0.015
    r["R2_A_fast"]["series"]["B_U"][50] = 0
    check("05_single_fault_triple_charge_only_p1", evaluate_m13_4_2(p, g, r), VERDICT_P1,
          lambda x: list(_only_reasons(x).keys()) == ["G1"] and len(x["reasons"]["G1"]) == 1 and "triple_charge_fail" in x["reasons"]["G1"][0])

    # 06. Intermediate integer global charge fault (Q_dP=Q_FF=B_U=1 at mid-run, 0 at end) -> G2_integrity P1 alone
    p, g, r = _make_clean_bundle()
    r["R2_A_fast"]["series"]["Q_dP"][50] = 1.0
    r["R2_A_fast"]["series"]["Q_FF"][50] = 1.0
    r["R2_A_fast"]["series"]["B_U"][50] = 1
    check("06_intermediate_integer_global_charge_p1", evaluate_m13_4_2(p, g, r), VERDICT_P1,
          lambda x: list(_only_reasons(x).keys()) == ["G2_integrity"])

    # 07. Single-fault Gauss residual fail -> G1 P1 alone
    p, g, r = _make_clean_bundle()
    r["R2_A_fast"]["per_step_extrema"]["max_post_gauss_resid"] = 2e-8
    check("07_post_gauss_fail_p1", evaluate_m13_4_2(p, g, r), VERDICT_P1,
          lambda x: list(_only_reasons(x).keys()) == ["G1"] and "post_gauss_fail" in x["reasons"]["G1"][0])

    # 08. Single-fault W_proj_evol fail (consistent with monotone snap series) -> G1 P1 alone
    p, g, r = _make_clean_bundle()
    h0_1 = r["R1_A_fast"]["H0"]
    wp_arr = np.linspace(0.0, 2e-3 * h0_1, len(r["R1_A_fast"]["series"]["W_proj_evol_cum"]))
    r["R1_A_fast"]["series"]["W_proj_evol_cum"] = wp_arr.tolist()
    r["R1_A_fast"]["per_step_extrema"]["W_proj_evol"] = float(wp_arr[-1])
    r["R1_A_fast"]["per_step_extrema"]["W_proj_evol_t5"] = float(wp_arr[100])
    check("08_W_proj_evol_fail_p1", evaluate_m13_4_2(p, g, r), VERDICT_P1,
          lambda x: list(_only_reasons(x).keys()) == ["G1"] and "W_proj_evol_fail" in x["reasons"]["G1"][0])

    # 09. Single-fault core RMS width fail -> G4 P1 alone
    p, g, r = _make_clean_bundle()
    r["R2_A_fast"]["per_step_extrema"]["min_core_rms_width_cigar"] = 0.30
    check("09_core_width_below_4h_p1", evaluate_m13_4_2(p, g, r), VERDICT_P1,
          lambda x: list(_only_reasons(x).keys()) == ["G4"] and "core_width_fail" in x["reasons"]["G4"][0])

    # 10. TRUE single-fault lag-margin fail: unambiguous positive phase with POSITIVE slope
    #     tau_g = +0.02 > 0 everywhere, yet curvature sigma_tau > tau_g fails tau_g - sigma_tau > 0
    #     while passing dispersion when lag alone is bypassed!
    p, g, r = _make_clean_bundle()
    for k in ("R1_A_fast", "R2_A_fast", "G6_A_fast"):
        r[k] = _make_synth_run(k, flat_phase_at_omc=True, om_w_override=0.6)
    res10 = evaluate_m13_4_2(p, g, r)
    kk10 = analyze_kk_traces(r["R2_A_fast"]["kk_traces"], r["R2_A_fast"]["H0"], r["R2_A_fast"]["per_step_extrema"]["W2_win_step"])
    kk10_nolag = analyze_kk_traces(r["R2_A_fast"]["kk_traces"], r["R2_A_fast"]["H0"], r["R2_A_fast"]["per_step_extrema"]["W2_win_step"], bypass_lag=True)
    check("10_true_single_fault_lag_margin_only_p4", res10, VERDICT_P4,
          lambda x: (list(_only_reasons(x).keys()) == ["G3_physical"]
                     and kk10["n_reached_lag"] > 5 and kk10["kk_verified_pos_share"] < 0.05
                     and kk10_nolag["kk_verified_pos_share"] >= 0.60))

    # 11. TRUE single-fault dispersion-only fail: >= 60% of positive denominator reaches
    #     dispersion check after passing lag & Hankel inversion, yet verified share < 0.01!
    p, g, r = _make_clean_bundle()
    for k in ("R1_A_fast", "R2_A_fast", "G6_A_fast"):
        r[k] = _make_synth_run(k, disp_mass_override=5.0, om_w_override=1.2)
    res11 = evaluate_m13_4_2(p, g, r)
    kk11 = analyze_kk_traces(r["R2_A_fast"]["kk_traces"], r["R2_A_fast"]["H0"], r["R2_A_fast"]["per_step_extrema"]["W2_win_step"])
    check("11_true_single_fault_dispersion_only_p4", res11, VERDICT_P4,
          lambda x: (list(_only_reasons(x).keys()) == ["G3_physical"]
                     and kk11["denom_pos"] > 0.0
                     and (kk11["power_reached_disp"] / kk11["denom_pos"]) >= 0.60
                     and kk11["kk_verified_pos_share"] < 0.01))

    # 12. TRUE single-fault clean physical miss (dQ_mid=0.20 ONLY; dQ_outer & half-ball balance clean!) -> P4
    p, g, r = _make_clean_bundle()
    for k in ("R1_A_fast", "R2_A_fast", "G6_A_fast"):
        q_out_end = r[k]["series"]["Q_outer_cum"][-1]
        r[k]["series"]["Q_mid_cum"][-1] = 0.20
        r[k]["series"]["Q_dP_omega_L"][-1] = r[k]["series"]["Q_dP_omega_L"][0] - (0.20 + q_out_end)
    check("12_single_fault_dQ_mid_miss_only_p4", evaluate_m13_4_2(p, g, r), VERDICT_P4,
          lambda x: list(_only_reasons(x).keys()) == ["G2_physical"] and all("dQ_mid_miss" in s for s in x["reasons"]["G2_physical"]))

    # 13. Pre-exec P_var mutation blind -> P1 alone
    p, g, r = _make_clean_bundle()
    p["pvar_sensitivity_mutation"]["pde_damp_mut"]["bal1_var"] = 1e-4
    check("13_pre_exec_pvar_mutation_blind_p1", evaluate_m13_4_2(p, g, r), VERDICT_P1,
          lambda x: list(_only_reasons(x).keys()) == ["G1"])

    # 14. Receipt-only error with clean primary -> P2 (NEVER P3)
    p, g, r = _make_clean_bundle()
    check("14_receipt_only_error_p2_never_p3",
          evaluate_m13_4_2(p, g, r, receipt_errors=["receipt_sha256_mismatch:raw/R2_A_fast.json"]), VERDICT_P2)

    # 15. Simultaneous P1 + bad receipt -> P1 wins strictly over P2
    p, g, r = _make_clean_bundle()
    r["R2_A_fast"]["per_step_extrema"]["max_post_gauss_resid"] = 1e-5
    check("15_simultaneous_p1_and_bad_receipt_p1_wins",
          evaluate_m13_4_2(p, g, r, receipt_errors=["receipt_sha256_mismatch:raw/R2_A_fast.json"]), VERDICT_P1)

    # 16. G6 independent spatial-operator audit FD derivative fail -> P2 alone
    p, g, r = _make_clean_bundle()
    g["action_fd_deriv_rel_err"] = 1e-5
    check("16_g6_audit_fd_deriv_fail_p2", evaluate_m13_4_2(p, g, r), VERDICT_P2,
          lambda x: list(_only_reasons(x).keys()) == ["G6"])

    # 17. Tampered step_series vs per_step_extrema balance -> P1
    p, g, r = _make_clean_bundle()
    r["R2_A_fast"]["per_step_extrema"]["max_balance_r1"] = 1e-9
    check("17_tampered_extrema_vs_step_series_p1", evaluate_m13_4_2(p, g, r), VERDICT_P1)

    # 18. Missing primary run -> P1
    p, g, r = _make_clean_bundle()
    del r["R2_A_fast"]
    check("18_missing_primary_run_p1", evaluate_m13_4_2(p, g, r), VERDICT_P1)

    # 19. R2 kk_traces = null -> P1 (no KeyError!)
    p, g, r = _make_clean_bundle()
    r["R2_A_fast"]["kk_traces"] = None
    check("19_R2_null_kk_traces_no_keyerror_p1", evaluate_m13_4_2(p, g, r), VERDICT_P1,
          lambda x: "G3_integrity" in _only_reasons(x))

    # 20. G6 kk_traces = null -> P2 (no KeyError!)
    p, g, r = _make_clean_bundle()
    r["G6_A_fast"]["kk_traces"] = None
    check("20_G6_null_kk_traces_no_keyerror_p2", evaluate_m13_4_2(p, g, r), VERDICT_P2,
          lambda x: list(_only_reasons(x).keys()) == ["G6"])

    # 21. Tampered snapshot series.W_chi1 -> P1
    p, g, r = _make_clean_bundle()
    r["R2_A_fast"]["series"]["W_chi1"][100] = 444.0
    check("21_tampered_snap_W_chi1_p1", evaluate_m13_4_2(p, g, r), VERDICT_P1,
          lambda x: any("step_vs_snap_W_chi1" in s for s in x["reasons"]["G1"]))

    # 22. Tampered snapshot core_rms_width below extrema -> P1
    p, g, r = _make_clean_bundle()
    r["R2_A_fast"]["series"]["core_rms_width_cigar"][0] = 0.01
    check("22_snap_width_below_extrema_p1", evaluate_m13_4_2(p, g, r), VERDICT_P1,
          lambda x: any("ext_min_width_above_snap" in s for s in x["reasons"]["G1"]))

    # 23. Tampered snapshot W_proj_evol_cum[-1] -> P1
    p, g, r = _make_clean_bundle()
    r["R2_A_fast"]["series"]["W_proj_evol_cum"][-1] = 1.0
    check("23_tampered_snap_W_proj_cum_p1", evaluate_m13_4_2(p, g, r), VERDICT_P1,
          lambda x: any("W_proj_T_mismatch" in s for s in x["reasons"]["G1"]))

    # 24. dt2 per_step_extrema.W2_win_step non-null -> P1
    p, g, r = _make_clean_bundle()
    r["dt2_A_fast"]["per_step_extrema"]["W2_win_step"] = 99.0
    check("24_dt2_nonnull_W2_win_step_p1", evaluate_m13_4_2(p, g, r), VERDICT_P1,
          lambda x: any("unexpected_W2_win_step_on_prefix_run" in s for s in x["reasons"]["G1"]))

    # 25. G6 claiming primary solver_family -> P2
    p, g, r = _make_clean_bundle()
    r["G6_A_fast"]["instrument"]["solver_family"] = PRIMARY_SOLVER_FAMILY
    check("25_G6_wrong_solver_family_p2", evaluate_m13_4_2(p, g, r), VERDICT_P2,
          lambda x: any("bad_instrument_solver_family" in s for s in x["reasons"]["G6"]))

    # 26. Post-fade admissible missing half_deg (null) -> P1 integrity (NOT P4!)
    p, g, r = _make_clean_bundle()
    r["R2_A_fast"]["series"]["half_deg_L"][-1] = None
    check("26_post_fade_missing_half_deg_p1_not_p4", evaluate_m13_4_2(p, g, r), VERDICT_P1,
          lambda x: any("post_fade_missing_half_deg" in s for s in x["reasons"]["G2_integrity"]))

    # 27. Arbitrary KK vector mass / n=0 rejected -> P1
    p, g, r = _make_clean_bundle()
    r["R2_A_fast"]["kk_traces"]["channels"][0]["n"] = 0
    check("27_invalid_kk_vector_n0_rejected_p1", evaluate_m13_4_2(p, g, r), VERDICT_P1,
          lambda x: any("kk_bad_channel_meta" in s for s in x["reasons"]["G3_integrity"]))

    # 28. True single-fault receipt missing 'bytes' on complete 6-file archive -> P2
    import tempfile
    p, g, r = _make_clean_bundle()
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        (tdp / "raw").mkdir()
        fmap = {}
        for rel, obj in [("pre_exec.json", p), ("g6_audit.json", g)] + [(f"raw/{k}.json", r[k]) for k in ALL_KEYS]:
            raw_b = strict_json_dumps(obj).encode("utf-8")
            (tdp / rel).write_bytes(raw_b)
            fmap[rel] = {"sha256": hashlib.sha256(raw_b).hexdigest(), "bytes": len(raw_b)}
        del fmap["pre_exec.json"]["bytes"]
        ok_r, errs_r = verify_receipt(tdp, {"files": fmap})
    total += 1
    if (not ok_r) and errs_r == ["receipt_bytes_mismatch:pre_exec.json"]:
        passed += 1
        print(f"  [PASS] {'28_single_fault_receipt_missing_bytes_p2':52s} -> {errs_r[0]}")
    else:
        print(f"  [FAIL] {'28_single_fault_receipt_missing_bytes_p2':52s} -> ok={ok_r} errs={errs_r}")

    # 29. Non-dict mutation block & literal null / non-dict summary scalars -> clean P1/P2 (no AttributeError)
    p, g, r = _make_clean_bundle()
    p["pvar_sensitivity_mutation"]["baseline"] = [1]
    res29a = evaluate_m13_4_2(p, g, r)
    p, g, r = _make_clean_bundle()
    res29b = evaluate_m13_4_2(p, g, r, summary=None, summary_checked=True)
    res29c = evaluate_m13_4_2(p, g, r, summary={"verdict": VERDICT_P3, "priority": 3, "scalars": [1]}, summary_checked=True)
    total += 1
    if res29a["verdict"] == VERDICT_P1 and res29b["verdict"] == VERDICT_P2 and res29c["verdict"] == VERDICT_P2:
        passed += 1
        print(f"  [PASS] {'29_non_dict_blocks_and_null_summary_p1_p2':52s} -> P1 / P2 / P2 (zero AttributeError)")
    else:
        print(f"  [FAIL] {'29_non_dict_blocks_and_null_summary_p1_p2':52s} -> {res29a['priority']}/{res29b['priority']}/{res29c['priority']}")

    # 30. Strict RFC-8259 rejects NaN/Inf
    total += 1
    try:
        strict_json_loads('{"x": NaN}')
        print(f"  [FAIL] {'30_rfc8259_rejects_nan':52s}")
    except ValueError:
        passed += 1
        print(f"  [PASS] {'30_rfc8259_rejects_nan':52s} -> ValueError raised")

    # 31. G6 fails dQ_mid while primary R1/R2 pass (and G6 half-ball stays consistent) -> P2 alone
    p, g, r = _make_clean_bundle()
    q_out_g = r["G6_A_fast"]["series"]["Q_outer_cum"][-1]
    r["G6_A_fast"]["series"]["Q_mid_cum"][-1] = 0.20
    r["G6_A_fast"]["series"]["Q_dP_omega_L"][-1] = r["G6_A_fast"]["series"]["Q_dP_omega_L"][0] - (0.20 + q_out_g)
    check("31_G6_dQ_mid_miss_vs_R1_p2", evaluate_m13_4_2(p, g, r), VERDICT_P2,
          lambda x: list(_only_reasons(x).keys()) == ["G6"] and any("dQ_mid_opposite_side" in s for s in x["reasons"]["G6"]))

    # 32. G6 fails dQ_outer while primary R1/R2 pass -> P2 alone
    p, g, r = _make_clean_bundle()
    q_mid_g = r["G6_A_fast"]["series"]["Q_mid_cum"][-1]
    r["G6_A_fast"]["series"]["Q_outer_cum"][-1] = 0.04
    r["G6_A_fast"]["series"]["Q_dP_omega_L"][-1] = r["G6_A_fast"]["series"]["Q_dP_omega_L"][0] - (q_mid_g + 0.04)
    check("32_G6_dQ_outer_miss_vs_R1_p2", evaluate_m13_4_2(p, g, r), VERDICT_P2,
          lambda x: list(_only_reasons(x).keys()) == ["G6"] and any("dQ_outer_opposite_side" in s for s in x["reasons"]["G6"]))

    # 33. G6 nontrivial final half-degree (1, 0) OR missing null half-degree -> P2 alone
    p, g, r = _make_clean_bundle()
    r["G6_A_fast"]["series"]["half_deg_L"][-1] = 1
    res33a = evaluate_m13_4_2(p, g, r)
    p, g, r = _make_clean_bundle()
    r["G6_A_fast"]["series"]["half_deg_L"][-1] = None
    res33b = evaluate_m13_4_2(p, g, r)
    check("33_G6_half_deg_mismatch_or_null_p2", res33a, VERDICT_P2,
          lambda x: (list(_only_reasons(x).keys()) == ["G6"]
                     and any("half_deg_opposite_side" in s for s in x["reasons"]["G6"])
                     and res33b["verdict"] == VERDICT_P2
                     and any("post_fade_missing_half_deg" in s for s in res33b["reasons"]["G6"])))

    # 34. G6 fails windowed flux W2_win < 0.25 while R1/R2 pass -> P2 alone
    p, g, r = _make_clean_bundle()
    # Scale G6 kk traces + P2_band_win down by 0.30 so Parseval still closes cleanly while W2_win/H0 < 0.25
    scale_f = math.sqrt(0.30)
    for ch in r["G6_A_fast"]["kk_traces"]["channels"]:
        for arr_k in ("E_r1", "F_r1", "E_r2", "F_r2"):
            ch[arr_k] = [v * scale_f for v in ch[arr_k]]
    r["G6_A_fast"]["kk_traces"]["remainder_flux_r2"] = [v * 0.30 for v in r["G6_A_fast"]["kk_traces"]["remainder_flux_r2"]]
    k0 = int(round(KK_T_START_FPI / G6_NATIVE_DT_FPI))
    k1 = int(round(KK_T_END_FPI / G6_NATIVE_DT_FPI))
    kk_stride = int(round(KK_DT_FPI / G6_NATIVE_DT_FPI))
    p2b = r["G6_A_fast"]["step_series"]["P2_band"]
    for idx in range(k0, k1 + 1, kk_stride):
        p2b[idx] *= 0.30
    r["G6_A_fast"]["per_step_extrema"]["W2_win_step"] *= 0.30
    check("34_G6_W2_win_miss_vs_R1_p2", evaluate_m13_4_2(p, g, r), VERDICT_P2,
          lambda x: list(_only_reasons(x).keys()) == ["G6"] and any("W2_win_opposite_side" in s for s in x["reasons"]["G6"]))

    # 35. Parseval closure check (ii) isolation -> G3_integrity P1 alone
    p, g, r = _make_clean_bundle()
    r["R2_A_fast"]["kk_traces"]["remainder_flux_r2"] = [v + 0.05 for v in r["R2_A_fast"]["kk_traces"]["remainder_flux_r2"]]
    check("35_parseval_closure_fail_p1", evaluate_m13_4_2(p, g, r), VERDICT_P1,
          lambda x: list(_only_reasons(x).keys()) == ["G3_integrity"] and any("parseval_closure_fail" in s for s in x["reasons"]["G3_integrity"]))

    # 36. Outward work W_2(T)/H_0 < 0.65 isolation (all 3 full runs scaled together -> P4 alone)
    p, g, r = _make_clean_bundle()
    for rk in ("R1_A_fast", "R2_A_fast", "G6_A_fast"):
        # Reduce P1_var/P2_var by 0.60 so W2/H0 ~ 0.58 < 0.65 while balances remain exact and fade stays < 0.15
        # Wait: H1 = H0 - W_ex, so scale P2_var alone (shell 2) while keeping shell 1 H1 < 0.15!
        spec_k = ROSTER[rk]
        dt_c = spec_k["dt_solver_fpi"] / F_PI_OVER_MU
        rec_s = int(round(DT_REC_FPI / spec_k["dt_solver_fpi"]))
        p2v = np.asarray(r[rk]["step_series"]["P2_var"], dtype=np.float64) * 0.60
        w2s = np.zeros_like(p2v)
        w2s[1:] = np.cumsum(0.5 * dt_c * (p2v[:-1] + p2v[1:]))
        h2s = r[rk]["H0"] - w2s
        r[rk]["step_series"]["P2_var"] = p2v.tolist()
        r[rk]["step_series"]["H_chi2"] = h2s.tolist()
        r[rk]["series"]["W_chi2"] = w2s[::rec_s].tolist()
        r[rk]["series"]["H_chi2"] = h2s[::rec_s].tolist()
        r[rk]["per_step_extrema"]["max_balance_r2"] = float(np.max(np.abs(h2s + w2s - h2s[0]) / r[rk]["H0"]))
    # Also keep dt2 matching R2 at t=5
    dt_c = ROSTER["dt2_A_fast"]["dt_solver_fpi"] / F_PI_OVER_MU
    rec_s = int(round(DT_REC_FPI / ROSTER["dt2_A_fast"]["dt_solver_fpi"]))
    p2v = np.asarray(r["dt2_A_fast"]["step_series"]["P2_var"], dtype=np.float64) * 0.60
    w2s = np.zeros_like(p2v); w2s[1:] = np.cumsum(0.5 * dt_c * (p2v[:-1] + p2v[1:]))
    h2s = r["dt2_A_fast"]["H0"] - w2s
    r["dt2_A_fast"]["step_series"]["P2_var"] = p2v.tolist()
    r["dt2_A_fast"]["step_series"]["H_chi2"] = h2s.tolist()
    r["dt2_A_fast"]["series"]["W_chi2"] = w2s[::rec_s].tolist()
    r["dt2_A_fast"]["series"]["H_chi2"] = h2s[::rec_s].tolist()
    r["dt2_A_fast"]["per_step_extrema"]["max_balance_r2"] = float(np.max(np.abs(h2s + w2s - h2s[0]) / r["dt2_A_fast"]["H0"]))
    check("36_W2_below_065_isolation_p4", evaluate_m13_4_2(p, g, r), VERDICT_P4,
          lambda x: list(_only_reasons(x).keys()) == ["G3_physical"] and all("W2_below_065" in s for s in x["reasons"]["G3_physical"]))

    # 37. R1 -> R2 refinement W2 diff > 0.05 -> G4 P1 alone
    p, g, r = _make_clean_bundle()
    r["R1_A_fast"] = _make_synth_run("R1_A_fast", t_ann_shift=0.0)
    # Shift R2 & dt2 P2_var by 0.92 (diff ~ 0.077 > 0.05, still >= 0.65!)
    for rk in ("R2_A_fast", "dt2_A_fast"):
        dt_c = ROSTER[rk]["dt_solver_fpi"] / F_PI_OVER_MU
        rec_s = int(round(DT_REC_FPI / ROSTER[rk]["dt_solver_fpi"]))
        p2v = np.asarray(r[rk]["step_series"]["P2_var"], dtype=np.float64) * 0.92
        w2s = np.zeros_like(p2v); w2s[1:] = np.cumsum(0.5 * dt_c * (p2v[:-1] + p2v[1:]))
        h2s = r[rk]["H0"] - w2s
        r[rk]["step_series"]["P2_var"] = p2v.tolist()
        r[rk]["step_series"]["H_chi2"] = h2s.tolist()
        r[rk]["series"]["W_chi2"] = w2s[::rec_s].tolist()
        r[rk]["series"]["H_chi2"] = h2s[::rec_s].tolist()
        r[rk]["per_step_extrema"]["max_balance_r2"] = float(np.max(np.abs(h2s + w2s - h2s[0]) / r[rk]["H0"]))
    check("37_R1_R2_refinement_W2_diff_p1", evaluate_m13_4_2(p, g, r), VERDICT_P1,
          lambda x: list(_only_reasons(x).keys()) == ["G4"] and any("R1_R2_W2_diff" in s for s in x["reasons"]["G4"]))

    # 38. R2 -> dt2 prefix mismatch W2(5) diff > 0.02 -> G4 P1 alone
    p, g, r = _make_clean_bundle()
    dt_c = ROSTER["dt2_A_fast"]["dt_solver_fpi"] / F_PI_OVER_MU
    rec_s = int(round(DT_REC_FPI / ROSTER["dt2_A_fast"]["dt_solver_fpi"]))
    p2v = np.asarray(r["dt2_A_fast"]["step_series"]["P2_var"], dtype=np.float64) * 0.90
    w2s = np.zeros_like(p2v); w2s[1:] = np.cumsum(0.5 * dt_c * (p2v[:-1] + p2v[1:]))
    h2s = r["dt2_A_fast"]["H0"] - w2s
    r["dt2_A_fast"]["step_series"]["P2_var"] = p2v.tolist()
    r["dt2_A_fast"]["step_series"]["H_chi2"] = h2s.tolist()
    r["dt2_A_fast"]["series"]["W_chi2"] = w2s[::rec_s].tolist()
    r["dt2_A_fast"]["series"]["H_chi2"] = h2s[::rec_s].tolist()
    r["dt2_A_fast"]["per_step_extrema"]["max_balance_r2"] = float(np.max(np.abs(h2s + w2s - h2s[0]) / r["dt2_A_fast"]["H0"]))
    check("38_R2_dt2_W2_t5_mismatch_p1", evaluate_m13_4_2(p, g, r), VERDICT_P1,
          lambda x: list(_only_reasons(x).keys()) == ["G4"] and any("R2_dt2_W2_t5_diff" in s for s in x["reasons"]["G4"]))

    # 39. Half-ball balance failure (> 0.02) -> G2_integrity P1 alone
    p, g, r = _make_clean_bundle()
    r["R2_A_fast"]["series"]["Q_dP_omega_L"][-1] += 0.05
    check("39_half_ball_balance_fail_p1", evaluate_m13_4_2(p, g, r), VERDICT_P1,
          lambda x: list(_only_reasons(x).keys()) == ["G2_integrity"] and any("half_ball_balance_fail" in s for s in x["reasons"]["G2_integrity"]))

    # 40. Post-fade z=0 antipode margin < 0.15 -> G2_integrity P1 alone
    p, g, r = _make_clean_bundle()
    r["R2_A_fast"]["series"]["min_z0_antipode"][-1] = 0.10
    check("40_post_fade_z0_margin_below_015_p1", evaluate_m13_4_2(p, g, r), VERDICT_P1,
          lambda x: list(_only_reasons(x).keys()) == ["G2_integrity"] and any("post_fade_z0_cut_ambig" in s for s in x["reasons"]["G2_integrity"]))

    # 41. Physical limit met on R2 and missed on R1 (G4 passes, G6 agrees with R1) -> P4 alone
    p, g, r = _make_clean_bundle()
    for rk in ("R1_A_fast", "G6_A_fast"):
        q_out_k = r[rk]["series"]["Q_outer_cum"][-1]
        r[rk]["series"]["Q_mid_cum"][-1] = 0.94
        r[rk]["series"]["Q_dP_omega_L"][-1] = r[rk]["series"]["Q_dP_omega_L"][0] - (0.94 + q_out_k)
    check("41_one_grid_physical_miss_G4_G6_ok_p4", evaluate_m13_4_2(p, g, r), VERDICT_P4,
          lambda x: list(_only_reasons(x).keys()) == ["G2_physical"] and x["reasons"]["G2_physical"] == ["R1_A_fast:dQ_mid_miss(0.9400)"])

    # 42. CLI omits --receipt-json or --summary-json -> routes cleanly to P2 (never silently P3!)
    p, g, r = _make_clean_bundle()
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        (tdp / "raw").mkdir()
        for rel, obj in [("pre_exec.json", p), ("g6_audit.json", g)] + [(f"raw/{k}.json", r[k]) for k in ALL_KEYS]:
            (tdp / rel).write_bytes(strict_json_dumps(obj).encode("utf-8"))
        import io
        from contextlib import redirect_stdout
        buf = io.StringIO()
        with redirect_stdout(buf):
            main(["--data-dir", str(tdp), "--json"])
        cli_res = strict_json_loads(buf.getvalue())
    check("42_cli_missing_receipt_and_summary_p2", cli_res, VERDICT_P2,
          lambda x: ("receipt_json_not_provided" in x["reasons"]["G6"]
                     and "summary_json_not_provided" in x["reasons"]["summary_mismatches"]))

    print(f"\nFixture summary: {passed}/{total} PASSED.")
    return 0 if passed == total else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="M13.4.2 Hardened Raw-Series Replay Verifier.")
    ap.add_argument("--run-fixtures", "--self-test", dest="run_fixtures", action="store_true")
    ap.add_argument("--data-dir", type=Path)
    ap.add_argument("--receipt-json", type=Path)
    ap.add_argument("--summary-json", type=Path)
    ap.add_argument("--write-summary", type=Path)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    if args.run_fixtures:
        return run_self_test()
    if args.data_dir is None:
        ap.error("Specify --data-dir or --run-fixtures")

    receipt_errs: list[str] = []
    if args.receipt_json is not None:
        rec, rec_err = safe_load_json(args.receipt_json)
        if rec_err is not None:
            receipt_errs.append(f"receipt_load_failed:{rec_err}")
        else:
            _, r_errs = verify_receipt(args.data_dir, rec)
            receipt_errs.extend(r_errs)
    else:
        receipt_errs.append("receipt_json_not_provided")

    pre, _ = safe_load_json(args.data_dir / "pre_exec.json")
    g6a, _ = safe_load_json(args.data_dir / "g6_audit.json")
    runs: dict[str, Any] = {}
    for k in ALL_KEYS:
        obj, _ = safe_load_json(args.data_dir / "raw" / f"{k}.json")
        if obj is not None:
            runs[k] = obj
    summary = None
    summary_load_err = None
    summary_checked = False
    if args.summary_json is not None:
        summary, summary_load_err = safe_load_json(args.summary_json)
        summary_checked = True
    elif args.write_summary is None:
        summary_load_err = "summary_json_not_provided"
        summary_checked = True
    else:
        print("Notice: --summary-json omitted while generating summary via --write-summary.", file=sys.stderr)

    res = evaluate_m13_4_2(
        pre, g6a, runs, summary=summary, receipt_errors=receipt_errs,
        summary_load_error=summary_load_err, summary_checked=summary_checked,
    )
    if args.write_summary is not None:
        out_sum = {
            "schema_version": SCHEMA_VERSION,
            "verdict": res["verdict"],
            "priority": res["priority"],
            "gates": res["gates"],
            "scalars": res["scalars"],
        }
        args.write_summary.write_text(strict_json_dumps(out_sum) + "\n", encoding="utf-8")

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
    sys.exit(main())
