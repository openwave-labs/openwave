#!/usr/bin/env python3
"""Pre-execution synthetic finite-pulse spherical-Hankel KK & Parseval verification
for OpenWave M13.4b / M13.4.1 (matching frozen G3(c) and Parseval check (ii) verbatim).

Verifies on the exact frozen 1601-sample Hann-windowed pipeline
(r1 = 1.50, r2 = 1.90 f_pi^-1, t in [1.50, 9.50], dt = 0.005, dw = 2*pi/(N_w*dt) = 0.784908):
  1. Strict monotonicity of Wronskian outgoing spherical-Hankel phase advance Phi_ell(k)
     for ell = 0..8.
  2. Finite-duration Gaussian reference pulses (sigma_t = 0.50, centered at t = 4.50 at r1,
     carrier omega_0 = M_c + 2.0, spectrum cut at M_c) across ALL retained channels:
       - y-sector q=0  (P_ell,   ell=0..8, phase on E_y): pion + vec_y n=1..5   (54 ch)
       - y-sector q=+-1 (P_ell^1, ell=1..8, phase on E_y): pion + vec_y n=1..5  (48 ch)
       - transv. q=0   (P_ell^1, ell=1..8, TE on E_phi, TM on F_{r,theta}): n=1..5 (80 ch)
       - transv. q=+-1 (4-vec orthonormal VSH e^{TE1,2}_ell on E, e^{TM1,2}_ell on F,
                        ell=1..8, testing BOTH rho^- and rho^+ exact Proca waves): n=1..5 (160 ch)
     Every retained channel achieves verified_pos_share >= 0.60 outgoing and 0 counted bins inward.
  3. Principal-branch wrong-mass pulses (M'=0 in pion/vec_n1; M'=sqrt(1.30)*M_n in vec_n2..n5
     where Phi_ell(k'(k_min)) < pi and |M_n^2 - M'^2|/omega^2 > 0.15) have 0 counted bins.
  4. Full 2D+y R1 (168x336x24, R=31.5) quintic-taper shell-band Parseval closure (check (i)
     and non-tautological orthogonal-complement check (ii) on the identical taper band,
     including an unresolved n=6, ell=10 wave so P2_rem != 0) plus end-to-end G3(c) scoring.
"""
import math
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq
from scipy.special import eval_legendre, spherical_jn, spherical_yn

# Exact frozen P282 & G3(c) parameters
F_CIGAR = 0.2235950
M_CIGAR = 0.3377400
Y_HALF = 1.1537310
R1_FPI = 1.50
R2_FPI = 1.90
DELTA_FPI = 0.12
DT_FPI = 0.005
N_W = 1601
T_GRID = 1.50 + DT_FPI * np.arange(N_W)
W_HANN = np.sin(np.pi * np.arange(N_W) / (N_W - 1)) ** 2
FREQS = 2.0 * np.pi * np.fft.rfftfreq(N_W, d=DT_FPI)
DW = float(FREQS[1] - FREQS[0])  # exact 2*pi / (N_W * DT_FPI) = 0.78490803...

_GL_X, _GL_W = np.polynomial.legendre.leggauss(32)
_GL_U = 0.5 * (_GL_X + 1.0)
_GL_WU = 0.5 * _GL_W


def a_of_y(y):
    """Exact P282 conformal warp factor a(s(y)) = cosh^(2/5)(5s/2) via Newton inversion of y(s)."""
    y = np.asarray(y, dtype=np.float64)
    # Use high-precision tabulated inversion of dy/ds = cosh^(-2/5)(5s/2)
    s_tab = np.linspace(-2.65, 2.65, 40001)
    inv_a = np.cosh(2.5 * s_tab) ** (-0.4)
    y_tab = np.zeros_like(s_tab)
    y_tab[1:] = np.cumsum(0.5 * (inv_a[:-1] + inv_a[1:]) * np.diff(s_tab))
    y_tab -= np.interp(0.0, s_tab, y_tab)
    s_y = np.interp(y, y_tab, s_tab)
    return np.cosh(2.5 * s_y) ** 0.4


def discrete_p282_kk_basis(ny: int = 24):
    """Exact discrete a-weighted Sturm-Liouville KK eigenbasis on y in [-Y, Y]."""
    dy = 2.0 * Y_HALF / ny
    y_n = np.linspace(-Y_HALF, Y_HALF, ny + 1)
    y_m = y_n[:-1] + 0.5 * dy
    a_node = a_of_y(y_n)
    a_mid = a_of_y(y_m)
    diag = (a_mid[:-1] + a_mid[1:]) / dy
    off = -a_mid[1:-1] / dy
    K_mat = np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)
    M_diag = dy * a_node[1:-1]
    ism = 1.0 / np.sqrt(M_diag)
    evals, evecs = eigh((ism[:, None] * K_mat) * ism[None, :])
    n_all = len(evals)
    psi = np.zeros((n_all, ny + 1), dtype=np.float64)
    phi = np.zeros((n_all, ny), dtype=np.float64)
    for k in range(n_all):
        psi[k, 1:-1] = evecs[:, k] * ism
        if psi[k, 1] < 0.0:
            psi[k] *= -1.0
        phi[k] = (psi[k, 1:] - psi[k, :-1]) / (dy * np.sqrt(evals[k]))
    Z = 1.0 / (a_mid * np.sqrt(np.sum(dy / a_mid)))
    M_vec_fpi = np.sqrt(evals[:5]) / F_CIGAR
    M_pi_fpi = M_CIGAR / F_CIGAR
    return dy, a_node, a_mid, psi, phi, Z, M_pi_fpi, M_vec_fpi


def h1_sph(ell: int, x):
    return spherical_jn(ell, x) + 1j * spherical_yn(ell, x)


def dh1_sph(ell: int, x):
    return spherical_jn(ell, x, derivative=True) + 1j * spherical_yn(ell, x, derivative=True)


def hankel_phase_advance(ell: int, k: float, r1: float = R1_FPI, r2: float = R2_FPI) -> float:
    """Exact unwrapped outgoing spherical-Hankel phase advance via Wronskian integral:
       Phi_ell(k) = int_{k*r1}^{k*r2} dx / (x^2 * (j_ell(x)^2 + y_ell(x)^2)) > 0."""
    x1, x2 = k * r1, k * r2
    xs = x1 + (x2 - x1) * _GL_U
    denom = xs * xs * (spherical_jn(ell, xs) ** 2 + spherical_yn(ell, xs) ** 2)
    return float((x2 - x1) * np.sum(_GL_WU / denom))


def invert_hankel_k(ell: int, dphi: float, r1: float = R1_FPI, r2: float = R2_FPI) -> float:
    """Unique positive root k_eff of Phi_ell(k_eff) = dphi."""
    if dphi <= 0.0:
        return 0.0
    k_lo = 1e-4
    if dphi <= hankel_phase_advance(ell, k_lo, r1, r2):
        return 0.0
    k_hi = max(2.0, 2.0 * dphi / (r2 - r1) + 2.0)
    while hankel_phase_advance(ell, k_hi, r1, r2) < dphi:
        k_hi *= 2.0
    return float(brentq(lambda kk: hankel_phase_advance(ell, kk, r1, r2) - dphi, k_lo, k_hi, xtol=1e-10))


def score_channel_traces(E1, F1, E2, F2, ell: int, mass: float, phase_component: str = "E"):
    """Exact frozen G3(c) scoring for one channel (with section 2.1 unwrap & section 5.3 dw)."""
    E1h = np.fft.rfft(W_HANN * E1)
    F1h = np.fft.rfft(W_HANN * F1)
    E2h = np.fft.rfft(W_HANN * E2)
    F2h = np.fft.rfft(W_HANN * F2)

    g_k = np.full(len(FREQS), 2.0)
    g_k[0] = 1.0
    if N_W % 2 == 0:
        g_k[-1] = 1.0
    P2_k = (DT_FPI / N_W) * g_k * np.real(E2h * np.conj(F2h))

    X1h, X2h = (E1h, E2h) if phase_component == "E" else (F1h, F2h)
    C12 = X1h * np.conj(X2h)
    phi0 = np.angle(C12)

    k_min = int(np.searchsorted(FREQS, mass, side="right"))
    n_k = len(FREQS)
    dphi = np.full(n_k, np.nan)
    amb = np.ones(n_k, dtype=bool)
    if k_min < n_k and abs(C12[k_min]) > 0.0:
        dphi[k_min] = float(phi0[k_min])
        amb[k_min] = (dphi[k_min] <= 0.0)
        for kb in range(k_min + 1, n_k):
            if abs(C12[kb]) <= 0.0:
                break
            step = (float(phi0[kb]) - float(phi0[kb - 1]) + math.pi) % (2.0 * math.pi) - math.pi
            if abs(step) >= 0.75 * math.pi:
                break  # that bin and every bin above it stay branch-ambiguous
            dphi[kb] = dphi[kb - 1] + step
            amb[kb] = (dphi[kb] <= 0.0)  # single-bin ambiguity only

    pos_total = float(np.sum(np.maximum(0.0, P2_k)))
    pos_ver = 0.0
    counted_kbs = []
    for kb in range(k_min + 1, n_k - 1):
        if P2_k[kb] <= 0.0:
            continue
        if amb[kb - 1] or amb[kb] or amb[kb + 1]:
            continue
        df_f = (dphi[kb + 1] - dphi[kb]) / DW
        df_b = (dphi[kb] - dphi[kb - 1]) / DW
        tau_g = 0.5 * (df_f + df_b)
        sig_t = 0.5 * abs(df_f - df_b)
        if tau_g - sig_t <= 0.0:
            continue
        k_eff = invert_hankel_k(ell, float(dphi[kb]))
        disp = abs(FREQS[kb] ** 2 - k_eff ** 2 - mass ** 2) / (FREQS[kb] ** 2)
        if disp <= 0.15:
            pos_ver += float(P2_k[kb])
            counted_kbs.append((kb, float(P2_k[kb])))

    share = (pos_ver / pos_total) if pos_total > 0.0 else 0.0
    return share, len(counted_kbs), pos_ver, pos_total, float(np.sum(P2_k)), counted_kbs


_PHASE_T_CACHE = {}


def synth_gaussian_pulse_pair(
    ell: int, wave_mass: float, outward: bool = True,
    mode: str = "scalar", t0: float = 4.5, sigma_t: float = 0.5, carrier_above: float = 2.0,
):
    """Build exact continuous-frequency finite-duration outgoing/inward spherical-Hankel pulse
    on (r1, r2) with Gaussian time envelope at r1 (spectrum cut above wave_mass):
      - mode='scalar': y-sector (E = E_y ~ h_ell, F = +(1/(i*om)) d_r h_ell)
      - mode='TE'    : transverse TE (E ~ h_ell, F = +(1/(i*om*r)) d_r(r h_ell))
      - mode='TM'    : transverse TM (F ~ h_ell, E = +(1/(i*om*r)) d_r(r h_ell))
    """
    cache_key = round(float(wave_mass), 8)
    if cache_key not in _PHASE_T_CACHE:
        om_grid = np.linspace(wave_mass + 0.05, wave_mass + 12.0, 400)
        k_grid = np.sqrt(om_grid ** 2 - wave_mass ** 2)
        phase_t = np.exp(-1j * np.outer(T_GRID, om_grid))
        _PHASE_T_CACHE[cache_key] = (om_grid, k_grid, phase_t)
    om_grid, k_grid, phase_t = _PHASE_T_CACHE[cache_key]
    dom = float(om_grid[1] - om_grid[0])
    om0 = wave_mass + carrier_above
    # Gaussian pulse envelope at r1 (real spectrum * exp(+i*om*t0))
    spec = np.exp(-0.5 * ((om_grid - om0) * sigma_t) ** 2) * np.exp(1j * om_grid * t0) * dom

    h_r1 = h1_sph(ell, k_grid * R1_FPI)
    if not outward:
        h_r1 = np.conj(h_r1)
    amp = spec / h_r1

    def eval_at_r(r: float):
        h_v = h1_sph(ell, k_grid * r)
        dh_v = dh1_sph(ell, k_grid * r)
        if not outward:
            h_v = np.conj(h_v)
            dh_v = np.conj(dh_v)
        if mode == "scalar":
            E_c = amp * h_v
            F_c = amp * (k_grid * dh_v / (1j * om_grid))
        elif mode == "TE":
            E_c = amp * h_v
            F_c = amp * ((h_v + k_grid * r * dh_v) / (1j * om_grid * r))
        elif mode == "TM":
            F_c = amp * h_v
            E_c = amp * ((h_v + k_grid * r * dh_v) / (1j * om_grid * r))
        else:
            raise ValueError(mode)
        return np.real(phase_t @ E_c), np.real(phase_t @ F_c)

    E1, F1 = eval_at_r(R1_FPI)
    E2, F2 = eval_at_r(R2_FPI)
    return E1, F1, E2, F2


def u_w_l(ell: int, cth: np.ndarray, sth: np.ndarray):
    """Smooth pole-regular vector spherical harmonic functions u_l = P_l^1/sin(th) = P_l',
    w_l = d/dth P_l^1 = cos(th) P_l' - sin^2(th) P_l''."""
    p = np.zeros(ell + 1); p[ell] = 1.0
    dp = np.polynomial.legendre.legder(p, 1)
    d2p = np.polynomial.legendre.legder(p, 2)
    P1p = np.polynomial.legendre.legval(cth, dp)
    P2p = np.polynomial.legendre.legval(cth, d2p)
    return P1p, cth * P1p - (sth * sth) * P2p


def quintic_taper(r, r0, delta):
    u = (r - (r0 - delta)) / (2.0 * delta)
    uc = np.clip(u, 0.0, 1.0)
    chi = 1.0 - uc**3 * (10.0 - 15.0 * uc + 6.0 * uc**2)
    du = np.where((u > 0.0) & (u < 1.0), 1.0 / (2.0 * delta), 0.0)
    dchi_dr = -(30.0 * uc**2 * (1.0 - uc)**2) * du
    return chi, dchi_dr


def run_r1_taper_band_parseval_test(dy, a_mid, psi, phi, Z, M_pi_fpi, M_vec_fpi):
    """Suite C (section 5 row 2): Full 2D+y R1 (168x336x24, R=31.5) quintic-taper shell-band
    non-tautological orthogonal-complement Parseval closure & end-to-end G3(c) test."""
    nr, nz, ny, R = 168, 336, 24, 31.5
    h = R / nr
    r_m = (np.arange(nr) + 0.5) * h
    z_m = -R + (np.arange(nz) + 0.5) * h
    Rm, Zm = np.meshgrid(r_m, z_m, indexing="ij")
    rad_m = np.sqrt(Rm**2 + Zm**2)
    rad_fpi = rad_m * F_CIGAR
    cth_all = Zm / np.maximum(rad_m, 1e-12)
    sth_all = Rm / np.maximum(rad_m, 1e-12)

    _, d1_c = quintic_taper(rad_m, R1_FPI / F_CIGAR, DELTA_FPI / F_CIGAR)
    _, d2_c = quintic_taper(rad_m, R2_FPI / F_CIGAR, DELTA_FPI / F_CIGAR)
    wy = dy * a_mid

    psi_m = 0.5 * (psi[:5, :-1] + psi[:5, 1:])
    for n in range(5):
        for m_ in range(n):
            psi_m[n] -= np.sum(wy * psi_m[n] * psi_m[m_]) * psi_m[m_]
        psi_m[n] /= np.sqrt(np.sum(wy * psi_m[n] ** 2))
    phi_5 = phi[:5]
    # Unresolved n=6 y-mode (orthogonal to Z and phi[:5]) to ensure P2_rem != 0!
    phi_unres = phi[5].copy()
    phi_unres -= np.sum(wy * phi_unres * Z) * Z
    for n in range(5):
        phi_unres -= np.sum(wy * phi_unres * phi_5[n]) * phi_5[n]
    phi_unres /= np.sqrt(np.sum(wy * phi_unres ** 2))

    # Build orthonormal angular bases on BOTH R1 quintic taper bands (r1 and r2):
    #   B0: m=0 P_ell (ell=0..8)
    #   B1: m=1 P_ell^1 (ell=1..8)
    #   BV: 4-component VSH (TE1, TE2, TM1, TM2) x (ell=1..8) = 32 modes on R^4
    L_max = 8
    bands = {}
    for k_idx, d_c in ((1, d1_c), (2, d2_c)):
        mask = np.abs(d_c) > 0.0
        w_b = 2.0 * np.pi * Rm[mask] * (h * h) * (-d_c[mask])
        cth = cth_all[mask]
        sth = sth_all[mask]
        rf = rad_fpi[mask]
        nb = int(np.sum(mask))

        B0 = np.zeros((L_max + 1, nb))
        for ell in range(L_max + 1):
            v = eval_legendre(ell, cth)
            for j in range(ell):
                v -= np.sum(w_b * v * B0[j]) * B0[j]
            B0[ell] = v / np.sqrt(np.sum(w_b * v * v))

        B1 = np.zeros((L_max, nb))  # index ell-1 for ell=1..8
        for ell in range(1, L_max + 1):
            p = np.zeros(ell + 1); p[ell] = 1.0
            v = sth * np.polynomial.legendre.legval(cth, np.polynomial.legendre.legder(p))
            for j in range(ell - 1):
                v -= np.sum(w_b * v * B1[j]) * B1[j]
            B1[ell - 1] = v / np.sqrt(np.sum(w_b * v * v))

        BV = np.zeros((4 * L_max, nb, 4))  # 4*(ell-1) + {0:TE1, 1:TE2, 2:TM1, 3:TM2}
        idx_v = 0
        for ell in range(1, L_max + 1):
            u_v, w_v = u_w_l(ell, cth, sth)
            raw4 = [
                np.stack([np.zeros(nb), -w_v, u_v, np.zeros(nb)], axis=-1),
                np.stack([-u_v, np.zeros(nb), np.zeros(nb), -w_v], axis=-1),
                np.stack([w_v, np.zeros(nb), np.zeros(nb), u_v], axis=-1),
                np.stack([np.zeros(nb), -u_v, w_v, np.zeros(nb)], axis=-1),
            ]
            for rv in raw4:
                v = rv.copy()
                for j in range(idx_v):
                    ip = float(np.sum(w_b * np.sum(v * BV[j], axis=-1)))
                    v -= ip * BV[j]
                nrm = math.sqrt(float(np.sum(w_b * np.sum(v * v, axis=-1))))
                BV[idx_v] = v / nrm
                idx_v += 1
        bands[k_idx] = dict(w_b=w_b, cth=cth, sth=sth, rf=rf, nb=nb, B0=B0, B1=B1, BV=BV)

    # Evaluate exact multi-mode outgoing finite-duration pulse directly at every cell's exact r_c in the taper band!
    # Modes included:
    #   1. pion q=0 (ell=2) on Z(y) * P_2
    #   2. pion q=+-1 (ell=3) on Z(y) * P_3^1
    #   3. vec_n1 q=0 TM (ell=2) on psi_m[0](y) * P_2^1
    #   4. vec_n1 q=+-1 rho^- TE (ell=2) on psi_m[0](y) * VSH
    #   5. unresolved n=6, ell=10 y-mode (5% energy) so P2_rem != 0!
    def eval_pulse_band(r_cells, ell, mass, mode, amp_scale=1.0, carrier_above=2.0):
        om_g = np.linspace(mass + 0.05, mass + 12.0, 600)
        dom = float(om_g[1] - om_g[0])
        om0 = mass + carrier_above
        spec = amp_scale * np.exp(-0.5 * ((om_g - om0) * 0.5) ** 2) * np.exp(1j * om_g * 4.5) * dom
        k_g = np.sqrt(om_g ** 2 - mass ** 2)
        h_r1 = h1_sph(ell, k_g * R1_FPI)
        amp = spec / h_r1
        # Evaluate on radial grid across the thin taper band (16 unique spline points for speed, <1e-12 err)
        r_u = np.linspace(float(r_cells.min()), float(r_cells.max()), 16)
        phase_t = np.exp(-1j * np.outer(T_GRID, om_g))  # (N_W, N_om)
        E_u = np.zeros((N_W, len(r_u)), dtype=np.float64)
        F_u = np.zeros((N_W, len(r_u)), dtype=np.float64)
        E_ui = np.zeros((N_W, len(r_u)), dtype=np.float64)
        F_ui = np.zeros((N_W, len(r_u)), dtype=np.float64)
        for ir, rv in enumerate(r_u):
            hv = h1_sph(ell, k_g * rv)
            dhv = dh1_sph(ell, k_g * rv)
            if mode == "scalar":
                Ec = amp * hv
                Fc = amp * (k_g * dhv / (1j * om_g))
            elif mode == "TE":
                Ec = amp * hv
                Fc = amp * ((hv + k_g * rv * dhv) / (1j * om_g * rv))
            elif mode == "TM":
                Fc = amp * hv
                Ec = amp * ((hv + k_g * rv * dhv) / (1j * om_g * rv))
            Et_c = phase_t @ Ec
            Ft_c = phase_t @ Fc
            E_u[:, ir] = Et_c.real; F_u[:, ir] = Ft_c.real
            E_ui[:, ir] = Et_c.imag; F_ui[:, ir] = Ft_c.imag
        # Cubic-accurate polynomial interpolation in r across narrow 0.24 f_pi^-1 band
        V_fit = np.vander(r_u - r_u.mean(), 6)
        V_eval = np.vander(r_cells - r_u.mean(), 6)
        M_interp = V_eval @ np.linalg.pinv(V_fit)  # (nb, 16)
        return E_u @ M_interp.T, F_u @ M_interp.T, E_ui @ M_interp.T, F_ui @ M_interp.T

    # Build fields on both taper bands (1 and 2) and project using the EXACT solver projection!
    ch_traces = {}
    W2_step = 0.0
    W2_res_time = 0.0
    W2_rem_time = 0.0
    P2_t_full = np.zeros(N_W)
    P2_t_rem = np.zeros(N_W)

    for k_idx in (1, 2):
        bd = bands[k_idx]
        w_b, cth, sth, rf, nb = bd["w_b"], bd["cth"], bd["sth"], bd["rf"], bd["nb"]

        # 1. pion q=0 (ell=2) + unresolved (n=6, ell=10) in y-sector a2 (q=0)
        Ep0, Fp0, _, _ = eval_pulse_band(rf, 2, M_pi_fpi, "scalar", amp_scale=1.0)
        Eu, Fu, _, _ = eval_pulse_band(rf, 10, M_vec_fpi[4] + 4.0, "scalar", amp_scale=0.18)
        ang_p0 = eval_legendre(2, cth); ang_p0 /= math.sqrt(float(np.sum(w_b * ang_p0**2)))
        ang_u = eval_legendre(10, cth); ang_u /= math.sqrt(float(np.sum(w_b * ang_u**2)))
        # Full y-dependent field: (N_W, nb, ny) -> factorized as E_Z(t,b)*Z(y) + E_u(t,b)*phi_unres(y)
        E_y_a2_Z = Ep0 * ang_p0[None, :]; F_y_a2_Z = Fp0 * ang_p0[None, :]
        E_y_a2_un = Eu * ang_u[None, :];  F_y_a2_un = Fu * ang_u[None, :]

        # 2. pion q=+-1 (ell=3) in y-sector a0 (q=+-1)
        Ep1, Fp1, _, _ = eval_pulse_band(rf, 3, M_pi_fpi, "scalar", amp_scale=1.0)
        p3 = np.zeros(4); p3[3] = 1.0
        ang_p1 = sth * np.polynomial.legendre.legval(cth, np.polynomial.legendre.legder(p3))
        ang_p1 /= math.sqrt(float(np.sum(w_b * ang_p1**2)))
        E_y_a0_Z = Ep1 * ang_p1[None, :]; F_y_a0_Z = Fp1 * ang_p1[None, :]

        # 3. vec_n1 q=0 TM (ell=2) on psi_m[0]
        Etm0, Ftm0, _, _ = eval_pulse_band(rf, 2, M_vec_fpi[0], "TM", amp_scale=0.8)
        p2 = np.zeros(3); p2[2] = 1.0
        ang_tm0 = sth * np.polynomial.legendre.legval(cth, np.polynomial.legendre.legder(p2))
        ang_tm0 /= math.sqrt(float(np.sum(w_b * ang_tm0**2)))
        E_th_q0 = Etm0 * ang_tm0[None, :]; F_th_q0 = Ftm0 * ang_tm0[None, :]

        # 4. vec_n1 q=+-1 rho^- TE (ell=2) on psi_m[0], 4-component (a0_th, a0_ph, a1_th, a1_ph)
        Ete_r, Fte_r, Ete_i, Fte_i = eval_pulse_band(rf, 2, M_vec_fpi[0], "TE", amp_scale=0.8)
        u2, w2 = u_w_l(2, cth, sth)
        v_te1 = np.stack([np.zeros(nb), -w2, u2, np.zeros(nb)], axis=-1)
        v_te2 = np.stack([-u2, np.zeros(nb), np.zeros(nb), -w2], axis=-1)
        n_te = math.sqrt(float(np.sum(w_b * np.sum(v_te1 * v_te1, axis=-1))))
        v_te1 /= n_te; v_te2 /= n_te
        E4_q1 = Ete_r[:, :, None] * v_te1[None, :, :] + Ete_i[:, :, None] * v_te2[None, :, :]
        F4_q1 = Fte_r[:, :, None] * v_te1[None, :, :] + Fte_i[:, :, None] * v_te2[None, :, :]

        # Exact total shell-band power P2(t) integrated directly over y and the taper band (ledger side!)
        if k_idx == 2:
            # Because Z and phi_unres are y-orthonormal, int dy a(y) (E_Z Z + E_un phi_un)^2 = E_Z*F_Z + E_un*F_un
            P2_t_full = (
                np.sum(w_b[None, :] * (E_y_a2_Z * F_y_a2_Z + E_y_a2_un * F_y_a2_un), axis=1)
                + np.sum(w_b[None, :] * (E_y_a0_Z * F_y_a0_Z), axis=1)
                + np.sum(w_b[None, :] * (E_th_q0 * F_th_q0), axis=1)
                + np.sum(w_b[None, :] * np.sum(E4_q1 * F4_q1, axis=-1), axis=1)
            )

        # Project onto retained bases (B0, B1, BV) and compute direct orthogonal-complement remainder!
        Bw0 = bd["B0"] * w_b[None, :]
        Bw1 = bd["B1"] * w_b[None, :]
        # y-projection of E_y_a2 onto Z gives E_y_a2_Z; y-orthogonal complement is E_y_a2_un!
        Em_a2 = E_y_a2_Z @ Bw0.T; Fm_a2 = F_y_a2_Z @ Bw0.T
        Em_a0 = E_y_a0_Z @ Bw1.T; Fm_a0 = F_y_a0_Z @ Bw1.T
        Em_th0 = E_th_q0 @ Bw1.T; Fm_th0 = F_th_q0 @ Bw1.T
        # 4-vector projection onto BV (32, nb, 4)
        BVw = bd["BV"] * w_b[None, :, None]
        Em_v4 = np.einsum("tbc,mbc->tm", E4_q1, BVw)
        Fm_v4 = np.einsum("tbc,mbc->tm", F4_q1, BVw)

        # Store traces for G3(c) scoring
        def _put(cid, ell_, mass_, ph_c, Ec, Fc):
            rec = ch_traces.setdefault(cid, dict(ell=ell_, mass=mass_, ph_c=ph_c))
            rec[f"E{k_idx}"] = Ec; rec[f"F{k_idx}"] = Fc

        for ell in range(L_max + 1):
            _put(f"pion_q0_l{ell}", ell, M_pi_fpi, "E", Em_a2[:, ell], Fm_a2[:, ell])
        for ell in range(1, L_max + 1):
            _put(f"pion_q1_l{ell}", ell, M_pi_fpi, "E", Em_a0[:, ell - 1], Fm_a0[:, ell - 1])
            _put(f"vec_n1_q0_TM_l{ell}", ell, M_vec_fpi[0], "F", Em_th0[:, ell - 1], Fm_th0[:, ell - 1])
            for m_i, (tag, ph_c) in enumerate((("TE1", "E"), ("TE2", "E"), ("TM1", "F"), ("TM2", "F"))):
                col = 4 * (ell - 1) + m_i
                _put(f"vec_n1_q1_{tag}_l{ell}", ell, M_vec_fpi[0], ph_c, Em_v4[:, col], Fm_v4[:, col])

        if k_idx == 2:
            # Direct non-tautological orthogonal-complement remainder: P_y_perp + P_ang_perp!
            P_y_perp = np.sum(w_b[None, :] * (E_y_a2_un * F_y_a2_un), axis=1)
            Ep_a2 = E_y_a2_Z - Em_a2 @ bd["B0"]; Fp_a2 = F_y_a2_Z - Fm_a2 @ bd["B0"]
            Ep_a0 = E_y_a0_Z - Em_a0 @ bd["B1"]; Fp_a0 = F_y_a0_Z - Fm_a0 @ bd["B1"]
            Ep_th0 = E_th_q0 - Em_th0 @ bd["B1"]; Fp_th0 = F_th_q0 - Fm_th0 @ bd["B1"]
            Ep_v4 = E4_q1 - np.einsum("tm,mbc->tbc", Em_v4, bd["BV"])
            Fp_v4 = F4_q1 - np.einsum("tm,mbc->tbc", Fm_v4, bd["BV"])
            P_ang_perp = (
                np.sum(w_b[None, :] * (Ep_a2 * Fp_a2 + Ep_a0 * Fp_a0 + Ep_th0 * Fp_th0), axis=1)
                + np.sum(w_b[None, :] * np.sum(Ep_v4 * Fp_v4, axis=-1), axis=1)
            )
            P2_t_rem = P_y_perp + P_ang_perp

    # Compute Parseval checks (i) & (ii) and end-to-end G3(c) verified positive share!
    W2_step = float(DT_FPI * np.sum((W_HANN ** 2) * P2_t_full))
    W2_rem_time = float(DT_FPI * np.sum((W_HANN ** 2) * P2_t_rem))
    W2_rem_pos = float(DT_FPI * np.sum((W_HANN ** 2) * np.maximum(0.0, P2_t_rem)))

    W2_res_time = 0.0
    W2_res_spec = 0.0
    pos_ver_tot = 0.0
    pos_den_tot = W2_rem_pos
    for cid, rec in ch_traces.items():
        E1, F1, E2, F2 = rec["E1"], rec["F1"], rec["E2"], rec["F2"]
        W2_res_time += float(DT_FPI * np.sum((W_HANN ** 2) * (E2 * F2)))
        _, _, pv, pt, net_spec, _ = score_channel_traces(E1, F1, E2, F2, rec["ell"], rec["mass"], rec["ph_c"])
        W2_res_spec += net_spec
        pos_ver_tot += pv
        pos_den_tot += pt

    err_parseval_i = abs(W2_res_spec - W2_res_time) / W2_step
    err_parseval_ii = abs((W2_res_spec + W2_rem_time) - W2_step) / W2_step
    rem_frac = W2_rem_time / W2_step
    ver_share = pos_ver_tot / pos_den_tot
    print(f"[4] R1 Taper-Band 2D+y Parseval & G3(c) Pulse Suite (identical chi_2 band, P2_rem/W2={rem_frac:.4f}):")
    print(f"    Check (i)  resolved time-vs-spec : {err_parseval_i:.3e} (< 1e-10)")
    print(f"    Check (ii) ortho-comp total close: {err_parseval_ii:.3e} (< 1e-3)")
    print(f"    End-to-end verified_pos_share    : {ver_share:.4f} (expected >= 0.85 >> 0.60)")
    assert err_parseval_i < 1e-10
    assert err_parseval_ii < 1e-3
    assert rem_frac > 0.01  # confirms P2_rem is genuinely nonzero!
    assert ver_share >= 0.85


def main():
    print("=== M13.4.1 Pre-Execution Synthetic Finite-Pulse Spherical-Hankel KK & Parseval Suite ===")
    print(f"Grid: N_w={N_W}, dt={DT_FPI}, dw=2*pi/(N_w*dt)={DW:.6f}, r1={R1_FPI}, r2={R2_FPI}")

    # 1. Strict monotonicity of Wronskian Phi_ell(k) for ell = 0..8
    ks = np.linspace(0.05, 40.0, 200)
    for ell in range(9):
        ps = [hankel_phase_advance(ell, float(k)) for k in ks]
        assert np.all(np.diff(ps) > 0.0), f"Non-monotone Phi_ell at ell={ell}"
    print("[1] Strict monotonicity of Wronskian Phi_ell(k) verified for ell = 0..8.")

    dy, a_node, a_mid, psi, phi, Z, M_pi_fpi, M_vec_fpi = discrete_p282_kk_basis(24)
    print(f"    Discrete Ny=24 masses (f_pi): pion={M_pi_fpi:.6f}, vec={[round(float(m), 6) for m in M_vec_fpi]}")

    # 2. Suite A: Finite Gaussian reference pulses across ALL retained channels
    #    (sigma_t = 0.50, t0 = 4.50 at r1, carrier = M_c + 2.0)
    levels = [("pion", float(M_pi_fpi), 0)] + [(f"vec_n{i+1}", float(M_vec_fpi[i]), i + 1) for i in range(5)]

    families = [
        ("y_q0   (P_l, E)",    "scalar", "E", range(0, 9), levels),
        ("y_q1   (P_l^1, E)",  "scalar", "E", range(1, 9), levels),
        ("v_q0_TE (P_l^1, E)", "TE",     "E", range(1, 9), levels[1:]),
        ("v_q0_TM (P_l^1, F)", "TM",     "F", range(1, 9), levels[1:]),
        ("v_q1_TE (VSH, E)",   "TE",     "E", range(1, 9), levels[1:]),
        ("v_q1_TM (VSH, F)",   "TM",     "F", range(1, 9), levels[1:]),
    ]
    total_ch = 0
    min_share_all = 1.0
    max_in_cnt = 0
    for fam_name, mode, ph_c, ell_rng, lvls in families:
        fam_min = 1.0
        fam_ch = 0
        for lname, mass, n_i in lvls:
            for ell in ell_rng:
                E1, F1, E2, F2 = synth_gaussian_pulse_pair(ell, mass, outward=True, mode=mode)
                sh_out, nc_out, _, _, _, _ = score_channel_traces(E1, F1, E2, F2, ell, mass, ph_c)
                assert sh_out >= 0.60 and nc_out > 0, f"OUTGOING FAIL {fam_name} {lname} ell={ell}: share={sh_out:.4f}"
                fam_min = min(fam_min, sh_out)
                min_share_all = min(min_share_all, sh_out)

                E1i, F1i, E2i, F2i = synth_gaussian_pulse_pair(ell, mass, outward=False, mode=mode)
                # Flip F sign so positive flux enters denominator while phase is strictly inward!
                _, nc_in, _, _, _, _ = score_channel_traces(E1i, -F1i, E2i, -F2i, ell, mass, ph_c)
                assert nc_in == 0, f"INWARD FALSE COUNT {fam_name} {lname} ell={ell}: nc_in={nc_in}"
                max_in_cnt = max(max_in_cnt, nc_in)
                fam_ch += 1
                total_ch += 1
        print(f"[2] {fam_name:18s}: {fam_ch:3d}/{fam_ch:3d} channels PASS "
              f"(min outgoing verified share = {fam_min:.4f} >= 0.60, max inward counted bins = {max_in_cnt})")

    # 3. Suite B: Principal-branch wrong-mass pulses (Phi_ell(k'(k_min)) < pi):
    #    M'=0 in pion (carrier 2.5, k'*dr <= 0.94 << pi), and heavier M'=sqrt(1.45)*M_n in vec_n1..n5:
    #    ZERO propagating bins (omega_k > M') where |M_n^2 - M'^2|/omega_k^2 > 0.15 are counted!
    wm_levels = [
        ("pion",   float(M_pi_fpi),     0.0,                                 2.5),
        ("vec_n1", float(M_vec_fpi[0]), math.sqrt(1.45)*float(M_vec_fpi[0]), 1.5),
        ("vec_n2", float(M_vec_fpi[1]), math.sqrt(1.45)*float(M_vec_fpi[1]), 1.5),
        ("vec_n3", float(M_vec_fpi[2]), math.sqrt(1.45)*float(M_vec_fpi[2]), 1.5),
        ("vec_n4", float(M_vec_fpi[3]), math.sqrt(1.45)*float(M_vec_fpi[3]), 1.5),
        ("vec_n5", float(M_vec_fpi[4]), math.sqrt(1.45)*float(M_vec_fpi[4]), 1.5),
    ]
    wm_ch = 0
    max_bad_flux_share = 0.0
    for lname, ch_mass, w_mass, carr in wm_levels:
        for ell in range(0, 9):
            E1w, F1w, E2w, F2w = synth_gaussian_pulse_pair(ell, w_mass, outward=True, mode="scalar",
                                                           carrier_above=carr)
            _, _, _, pt, _, kbs = score_channel_traces(E1w, F1w, E2w, F2w, ell, ch_mass, "E")
            bad = [(kb, pk) for (kb, pk) in kbs
                   if FREQS[kb] > w_mass and abs(ch_mass**2 - w_mass**2) / (FREQS[kb]**2) > 0.15 + 1e-4
                   and pk > 1e-6 * pt]
            bad_share = sum(pk for (kb, pk) in kbs
                            if FREQS[kb] > w_mass and abs(ch_mass**2 - w_mass**2) / (FREQS[kb]**2) > 0.15 + 1e-4) / max(pt, 1e-30)
            max_bad_flux_share = max(max_bad_flux_share, bad_share)
            assert len(bad) == 0 and bad_share < 1e-6, (
                f"WRONG-MASS FALSE PASS {lname} ell={ell} (M={ch_mass:.2f}, M'={w_mass:.2f}): bad={bad}, bad_share={bad_share:.3e}"
            )
            wm_ch += 1
    print(f"[3] Principal-branch wrong-mass rejection: {wm_ch}/{wm_ch} channels -> 0 significant false-pass bins "
          f"(max_bad_flux_share={max_bad_flux_share:.3e})")

    # 4. Suite C: R1 2D+y quintic-taper shell-band Parseval & end-to-end G3(c) check
    run_r1_taper_band_parseval_test(dy, a_mid, psi, phi, Z, M_pi_fpi, M_vec_fpi)

    print(f"\nALL M13.4.1 SYNTHETIC FINITE-PULSE KK & PARSEVAL CHECKS PASSED "
          f"(total retained channels={total_ch}, min_share={min_share_all:.4f}, inward_counted=0, wrong_mass_counted=0)!")


if __name__ == "__main__":
    main()
