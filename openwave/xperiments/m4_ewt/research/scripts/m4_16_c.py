#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
m4_16_c.py - Effective separation model for Sigma_2e-(r), X_eff(r), and G(r) for r >= r_e.

Scope and methodological status:
    This script implements a working model for r >= r_e in normalized electron
    units (m_e = c = 1 => E_e = 1) with base gravitational scale:
        G_Base = c^2 * r_e / m_e.

    The radial dependence is modeled as an effective balance approximation using
    the geometric ratio (r_e / r)^2 together with quantities from
    m4_7_ewt_emergence_engine.py (such as A_pi, N_geom, K_WC, and reference
    X_eff from gravity_sector). It is not a full field differential equation
    derived from a variational Lagrangian on the BCC lattice; the modulation of
    X_eff(r) via (Sigma_2e-(r) - 2) / A_pi is a working relation for probing
    scale behavior and asymptotic convergence.

Units and conventions:
    - r_m, r_e, r_nu, lambda_l: meters [m], subject to r_m >= r_e.
    - Sigma_2e-(r): dimensionless two-electron contribution in normalized units
      (E_e = 1 per electron; approaches 2.0 as r -> inf).
    - X_eff(r): dimensionless effective modulation factor anchored to x_eff_ref
      from gravity_sector.
    - G(r): effective gravitational constant in SI units [m^3 kg^-1 s^-2].
"""

from __future__ import annotations

import math
from typing import Any

try:
    from m4_7_ewt_emergence_engine import (
        BCC_IDEAL_PROJECTION_LP,
        C0,
        E_CHARGE_CODATA,
        G_CODATA,
        M_E,
        PI,
        R_E,
        compute_alpha_geometric,
        derive_lambda_l_geometric,
        derive_neutrino_radius,
        derive_planck_charge_from_e,
        gravity_sector,
    )
except ImportError:
    PI = math.pi
    C0 = 299792458.0
    M_E = 9.1093837015e-31
    R_E = 2.8179403262e-15
    E_CHARGE_CODATA = 1.602176634e-19
    G_CODATA = 6.674305e-11
    BCC_IDEAL_PROJECTION_LP = 1.0
    compute_alpha_geometric = None


def sigma_2e(r_m: float, r_e: float = R_E) -> float:
    """Compute the dimensionless two-electron term Sigma_2e-(r) for r >= r_e.

    In normalized electron units (m_e = c = 1 => E_e = 1), two electrons at
    large separation (r >> r_e) yield a baseline of 2.0, while closer separation
    adds a term proportional to (r_e / r)^2:
        Sigma_2e-(r) = 2 * (1 + (r_e / r)^2).

    Args:
        r_m: Evaluation radius/separation in meters; must satisfy r_m >= r_e.
        r_e: Classical electron radius in meters (defaults to R_E).

    Returns:
        Value of Sigma_2e-(r) (equals 4.0 at r_m == r_e; approaches 2.0 as r_m -> inf).

    Raises:
        ValueError: If r_m < r_e.
    """
    if r_m < r_e:
        raise ValueError(f"r_m ({r_m}) must be >= r_e ({r_e})")
    f_sep = (r_e / r_m) ** 2
    return 2.0 * (1.0 + f_sep)


def x_eff_of_r(
    r_m: float,
    x_eff_ref: float,
    a_pi: float,
    r_e: float = R_E,
) -> float:
    """Compute the effective factor X_eff(r) anchored to x_eff_ref.

    The two-electron excess above the asymptotic baseline (Sigma_2e-(r) - 2.0)
    is scaled by the geometric invariant A_pi = 4*pi^3 + pi^2 + pi:
        delta_rel = (Sigma_2e-(r) - 2.0) / A_pi,
        X_eff(r)  = x_eff_ref * (1.0 - delta_rel).

    At r = r_e this gives a small reduction relative to x_eff_ref (by 2 / A_pi),
    while for increasing r the (r_e / r)^2 term vanishes and X_eff(r) -> x_eff_ref.

    Args:
        r_m: Separation in meters (r_m >= r_e).
        x_eff_ref: Reference X_eff value from gravity_sector (or fallback).
        a_pi: Geometric factor A_pi = 4*pi^3 + pi^2 + pi.
        r_e: Classical electron radius in meters (defaults to R_E).

    Returns:
        Value of X_eff(r) at separation r_m.
    """
    s_2e = sigma_2e(r_m=r_m, r_e=r_e)
    s_2e_inf = 2.0
    delta_rel = (s_2e - s_2e_inf) / a_pi
    return x_eff_ref * (1.0 - delta_rel)


def g_of_r(
    r_m: float,
    n_geom: float,
    a_pi: float,
    n_nu_stat: float,
    x_eff_ref: float,
    k_wc: float = 10.0,
    r_e: float = R_E,
    m_e: float = M_E,
    c0: float = C0,
) -> float:
    """Compute the effective gravitational constant G(r) [SI] for r_m >= r_e.

    Uses the base scale G_Base = c^2 * r_e / m_e and the relation
    N_nu_eff(r) = N_nu_stat / X_eff(r):
        G(r) = G_Base / (A_pi^4 * N_geom^3 * K_WC * sqrt(N_nu_eff(r))).

    Args:
        r_m: Separation in meters (r_m >= r_e).
        n_geom: Geometric mode/node count N_geom for the BCC lattice.
        a_pi: Geometric factor A_pi.
        n_nu_stat: Statutory neutrino center count N_nu_statutory.
        x_eff_ref: Reference X_eff from gravity_sector.
        k_wc: Wave-center count K_WC (defaults to 10.0).
        r_e: Classical electron radius [m].
        m_e: Electron mass [kg].
        c0: Speed of light in vacuum [m/s].

    Returns:
        Value of G(r) in SI units [m^3 kg^-1 s^-2].

    Raises:
        ValueError: If r_m < r_e or if X_eff(r) <= 0.0.
    """
    g_base = (c0 ** 2) * r_e / m_e
    x_val = x_eff_of_r(
        r_m=r_m,
        x_eff_ref=x_eff_ref,
        a_pi=a_pi,
        r_e=r_e,
    )
    if x_val <= 0.0:
        raise ValueError(f"Non-positive X_eff(r) = {x_val} at r_m = {r_m}")
    n_nu_eff_r = n_nu_stat / x_val
    return (
        g_base
        / ((a_pi ** 4) * (n_geom ** 3) * k_wc * math.sqrt(n_nu_eff_r))
    )


def build_reference_parameters() -> dict[str, Any]:
    """Build baseline parameters from the M4.7 engine (or fallback constants)."""
    n_ideal = 8.0 * (PI ** 4)
    eta_bcc = math.sqrt(3.0) * PI / 8.0
    zeta = (1.0 - eta_bcc) / (eta_bcc * n_ideal)
    n_geom = n_ideal * (1.0 - zeta)
    a_pi = 4.0 * (PI ** 3) + (PI ** 2) + PI

    if compute_alpha_geometric is not None:
        eps_m = 1.0 / (n_geom * (PI ** 3))
        alpha_geom = 1.0 / compute_alpha_geometric(eps_m)
        q_p = derive_planck_charge_from_e(alpha_geom, E_CHARGE_CODATA)
        r_nu = derive_neutrino_radius(alpha_geom, q_p)["r_nu"]
        lambda_l = derive_lambda_l_geometric(
            alpha_geom=alpha_geom,
            r_e=R_E,
            r_nu=r_nu,
            N_geom=n_geom,
            L_p_geom=BCC_IDEAL_PROJECTION_LP,
            K_WC=10,
        )
        grav = gravity_sector(
            alpha_geom=alpha_geom,
            r_nu=r_nu,
            N_geom=n_geom,
            L_p_geom=BCC_IDEAL_PROJECTION_LP,
            K_WC=10,
            lambda_l=lambda_l,
            r_e=R_E,
            m_e=M_E,
            c0=C0,
        )
        n_nu_stat = grav["N_nu_statutory"]
        x_eff_ref = grav["X_eff"]
    else:
        n_nu_stat = 3.2959040398e52
        x_eff_ref = 5275.7683235656

    return {
        "n_geom": n_geom,
        "a_pi": a_pi,
        "n_nu_stat": n_nu_stat,
        "x_eff_ref": x_eff_ref,
    }


def main() -> None:
    """Print a table of Sigma_2e-(r), X_eff(r), and G(r) across r >= R_E."""
    params = build_reference_parameters()
    n_geom = params["n_geom"]
    a_pi = params["a_pi"]
    n_nu_stat = params["n_nu_stat"]
    x_eff_ref = params["x_eff_ref"]

    radii = [R_E, 2.0 * R_E, 10.0 * R_E, 1e-10, 1.0, 1e10]
    print(f"Reference X_eff (gravity_sector) = {x_eff_ref:.6f}")
    print(f"A_pi = 4*pi^3 + pi^2 + pi        = {a_pi:.12e}")
    print(f"{'r [m]':>12} {'Sigma_2e-':>14} {'X_eff(r)':>16} {'G(r) [SI]':>16}")
    print("-" * 62)
    for r_val in radii:
        s_val = sigma_2e(r_val)
        x_val = x_eff_of_r(r_val, x_eff_ref=x_eff_ref, a_pi=a_pi)
        g_val = g_of_r(
            r_m=r_val,
            n_geom=n_geom,
            a_pi=a_pi,
            n_nu_stat=n_nu_stat,
            x_eff_ref=x_eff_ref,
        )
        print(f"{r_val:12.4e} {s_val:14.6f} {x_val:16.6f} {g_val:16.6e}")

    print(f"\nReference G_CODATA = {G_CODATA:.6e}")


if __name__ == "__main__":
    main()