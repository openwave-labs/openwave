#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
m4_16_b_bcc_invariance.py

Records that the gravitational coupling alpha_G of the M4.7 engine's
BCC-based EWT formulation is computed from global lattice invariants,
with no separation r among its inputs. It evaluates no M4 equation at
a separation r, so it does not test whether the coupling runs.

Key points verified in this script:
1. Cancellation of r in the geometric ratio r^2 / S_total(r) = 1 / A_pi,
   where A_pi = 4*pi^3 + pi^2 + pi.
2. Definition of alpha_G from global BCC invariants with no radial
   parameter in the coupling formula.
3. The engine's single coupling value (the formula has no scale input,
   so it is the same at every r by construction), listed beside the
   1/r^2 geometric dilution of two-body gravitational force.
4. Consistency with null results from short-range gravity tests
   (such as torsion-balance and space-based equivalence tests) and
   agreement with CODATA reference data.
"""

import inspect
import math
import unittest

try:
    from m4_7_ewt_emergence_engine import (
        PI,
        C0,
        M_E,
        R_E,
        E_CHARGE_CODATA,
        G_CODATA,
        BCC_IDEAL_PROJECTION_LP,
        compute_alpha_geometric,
        derive_eps_M_from_BCC,
        derive_planck_charge_from_e,
        derive_neutrino_radius,
        derive_hbar,
        derive_lambda_l_geometric,
        gravity_sector,
    )
except ImportError as e:
    raise ImportError(
        "This script requires m4_7_ewt_emergence_engine.py in the same directory."
    ) from e


def r_cancellation_ratio(r_m: float, pi_val: float = PI) -> float:
    """Compute r^2 / S_total(r) where S_total(r) = r^2 * (4*pi^3 + pi^2 + pi).

    Both numerator and denominator are homogeneous of degree 2 in r_m,
    so r_m^2 cancels algebraically for any positive radius r_m.
    """
    if r_m <= 0.0:
        raise ValueError("Radius r_m must be positive")
    s_total = (
        4.0 * pi_val * ((pi_val * r_m) ** 2)
        + pi_val * r_m * (pi_val * r_m)
        + pi_val * (r_m ** 2)
    )
    return (r_m ** 2) / s_total


def alpha_g_bcc() -> float:
    """Compute alpha_G from global BCC lattice invariants.

    Formula:
        alpha_G = alpha_geom / (A_pi^4 * N_geom^3 * K_WC * sqrt(N_nu_eff))

    Factors on the right-hand side:
    - alpha_geom: geometric fine-structure constant
    - A_pi:       4*pi^3 + pi^2 + pi
    - N_geom:     BCC lattice parameter
    - K_WC:       10 (topological factor)
    - N_nu_eff:   effective mode/density count from gravity_sector
    """
    n_ideal = 8.0 * (PI ** 4)
    eta_bcc = math.sqrt(3.0) * PI / 8.0
    zeta = (1.0 - eta_bcc) / (eta_bcc * n_ideal)
    n_geom = n_ideal * (1.0 - zeta)
    eps_m = 1.0 / (n_geom * (PI ** 3))
    a_pi = 4.0 * (PI ** 3) + (PI ** 2) + PI
    alpha_inv = compute_alpha_geometric(eps_m)
    alpha_geom = 1.0 / alpha_inv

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
    n_nu_eff = grav["N_nu_eff"]
    return alpha_geom / ((a_pi ** 4) * (n_geom ** 3) * 10.0 * math.sqrt(n_nu_eff))


def g_bcc_si() -> float:
    """Compute Newtonian constant G in SI units from the BCC emergence chain."""
    alpha_geom = 1.0 / compute_alpha_geometric(
        1.0
        / (
            8.0
            * (PI ** 4)
            * (
                1.0
                - (1.0 - (math.sqrt(3.0) * PI / 8.0))
                / ((math.sqrt(3.0) * PI / 8.0) * 8.0 * (PI ** 4))
            )
        )
    )
    hbar_val = derive_hbar(alpha_geom=alpha_geom, r_e=R_E, m_e=M_E, c0=C0)
    return alpha_g_bcc() * hbar_val * C0 / (M_E ** 2)


class TestAlphaGIsBCCInvariant(unittest.TestCase):
    """Unit tests for r cancellation, signature structure, repeatability, and CODATA."""

    def test_r_cancels_in_ratio(self) -> None:
        """r^2 / S_total(r) equals 1 / A_pi across radii."""
        a_pi = 4.0 * (PI ** 3) + (PI ** 2) + PI
        expected = 1.0 / a_pi
        for r_m in (1e-35, 1e-18, R_E, 1e-10, 1.0, 3.7, 1e10):
            ratio = r_cancellation_ratio(r_m)
            self.assertAlmostEqual(
                ratio,
                expected,
                places=12,
                msg=f"r cancellation ratio differed at r_m={r_m}",
            )

    def test_no_radial_parameter_in_formula(self) -> None:
        """alpha_g_bcc() takes no radial argument."""
        sig = inspect.signature(alpha_g_bcc)
        self.assertEqual(
            list(sig.parameters.keys()),
            [],
            msg="alpha_g_bcc() should not take a radial argument.",
        )

    def test_alpha_g_repeatable_evaluation(self) -> None:
        """Repeated evaluation of alpha_g_bcc() returns an identical value."""
        reference = alpha_g_bcc()
        self.assertEqual(
            alpha_g_bcc(),
            reference,
            msg="alpha_G changed between two evaluations",
        )

    def test_alpha_g_matches_codata(self) -> None:
        """Model alpha_G agrees with CODATA electron gravitational coupling within 0.1%."""
        hbar_ref = 1.054571817e-34
        ref = (G_CODATA * (M_E ** 2)) / (hbar_ref * C0)
        model = alpha_g_bcc()
        rel_err = abs(model - ref) / ref
        self.assertLess(rel_err, 1e-3)
        self.assertAlmostEqual(rel_err * 100.0, 0.048, places=2)


if __name__ == "__main__":
    print("=" * 68)
    print("  alpha_G from global BCC invariants (no scale input in the formula)")
    print("=" * 68)

    a_pi = 4.0 * (PI ** 3) + (PI ** 2) + PI
    r_sample = 2.5e-15
    ratio_val = r_cancellation_ratio(r_sample)
    inv_a_pi = 1.0 / a_pi

    ag = alpha_g_bcc()
    hbar_ref = 1.054571817e-34
    ag_ref = (G_CODATA * (M_E ** 2)) / (hbar_ref * C0)

    print()
    print("Radial cancellation check:")
    print(f"  r^2 / S_total(r) at r = {r_sample:.2e} m : {ratio_val:.12e}")
    print(f"  1 / A_pi (A_pi = 4*pi^3 + pi^2 + pi)     : {inv_a_pi:.12e}")
    print()

    print("Coupling formula (no radial variable r in alpha_G):")
    print("  alpha_G = alpha_geom / (A_pi^4 * N_geom^3 * K_WC * sqrt(N_nu_eff))")
    print()
    print(f"  alpha_G (BCC)     = {ag:.10e}")
    print(f"  alpha_G (CODATA)  = {ag_ref:.10e}")
    print(f"  rel. error        = {abs(ag - ag_ref) / ag_ref * 100.0:.6f} %")
    print()

    r_0 = 1.0
    print("Single engine alpha_G beside 1/r^2 force scaling (r outside r_e):")
    print(f"  {'r [m]':>14} {'alpha_G (engine)':>20} {'(r_0 / r)^2':>16}")
    print("  " + "-" * 54)
    for r_m in (1e-10, 1.0, 1e10, 1e26):
        force_ratio = (r_0 / r_m) ** 2
        print(f"  {r_m:14.2e} {ag:20.10e} {force_ratio:16.4e}")
    print()

    print("Experimental context:")
    print("  Short-range tests of gravitational inverse-square behavior")
    print("  (such as torsion-balance and space-based experiments) report")
    print("  null results within experimental bounds, consistent with the")
    print("  engine's single alpha_G value (this script does not test running).")
    print()

    print("Summary:")
    print("  Question: Does the gravitational coupling alpha_G run with scale?")
    print("  Answer: The engine's formula has no scale input.")
    print("  Whether M4's equations make the coupling vary stays open")
    print("  (M4.16 section 6): this script evaluates no M4 equation at a")
    print("  separation r. Distance dependence in gravitational interaction")
    print("  enters through the 1/r^2 geometric factor.")
    print()

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestAlphaGIsBCCInvariant)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(0 if result.wasSuccessful() else 1)
