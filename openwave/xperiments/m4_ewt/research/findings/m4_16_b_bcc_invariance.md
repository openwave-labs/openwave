# M4.16b: The Engine's Gravitational Coupling Has No Scale Input (BCC Lattice Invariants)

**Script:** `m4_ewt/research/scripts/m4_16_b_bcc_invariance.py`  
**Engine dependency:** `m4_7_ewt_emergence_engine.py`  
**Criterion:** `Running coupling`: does the gravitational coupling $\alpha_G$ run with scale? The engine's formula has no scale input. Whether M4's equations make the coupling vary stays open ([M4.16 § 6](m4_16_running_coupling.md#6-road-to-partial-validation-running-coupling)).

**Scope**: Records that the M4.7 engine's $\alpha_G$ is computed from inputs that carry no separation, so the engine assigns one value at every scale by construction, and recomputes that value against the engine's CODATA reference. It evaluates no M4 equation at a separation $r$, so it does not test whether the coupling runs.

---

## 1. Formula Inputs & Amplitude Cancellation

In the M4.7 engine, $\alpha_G$ is computed from inputs that carry no separation, so the engine assigns it one value at every scale. Whether M4's equations make the coupling vary is not tested here and stays open ([M4.16 § 6](m4_16_running_coupling.md#6-road-to-partial-validation-running-coupling)).

- **Algebraic Cancellation of the Wave Amplitude $x$:** For $S_{\text{total}}(x) = 4\pi(\pi x)^2 + \pi x(\pi x) + \pi x^2 = x^2 A_\pi$ with $A_\pi = 4\pi^3 + \pi^2 + \pi$, the ratio
  $$\frac{x^2}{S_{\text{total}}(x)} = \frac{1}{A_\pi}$$
  is independent of the wave amplitude $x$ for any $x > 0$. The length that cancels is the wave amplitude, not a radial separation; this is why $A_\pi$, and so $\alpha_{\text{geom}} = 1/(A_\pi - \varepsilon_M)$, carries no amplitude.
- **Global BCC Coupling Formula:** The coupling is computed from global invariants without a radial coordinate $r$:
  $$\alpha_G = \frac{\alpha_{\text{geom}}}{A_\pi^4 N_{\text{geom}}^3 K_{WC} \sqrt{N_{\nu,\text{eff}}}}$$
  where $\alpha_{\text{geom}}$, $A_\pi$, $N_{\text{geom}}$, $K_{WC} = 10$, and $N_{\nu,\text{eff}}$ (from `gravity_sector`) are scale-independent lattice/sector quantities.
- **Coupling vs. Force Scaling:** The engine assigns $\alpha_G$ one value at every scale; in the two-body interaction, distance enters through the geometric $(r_0 / r)^2$ factor. This records the formula; it does not compute the coupling at separations.

---

## 2. Verification & Epistemic Breakdown

| Item | Classification | Result / Status |
| :--- | :--- | :--- |
| $x^2 / S_{\text{total}}(x) = 1 / A_\pi$ | **Algebraic identity** | Holds for any $x > 0$ by algebra; the test checks seven values from `1e-35` to `1e10` (`test_r_cancels_in_ratio`). |
| `alpha_g_bcc()` signature & repeatability | **Property of the formula** | Accepts no radial parameter, by construction (`test_no_radial_parameter_in_formula`); returns the same value on repeated evaluation (`test_alpha_g_repeatable_evaluation`). |
| CODATA comparison | **Numerical benchmark** | $\alpha_G(\text{BCC}) = 1.7526511766 \times 10^{-45}$ vs. CODATA $1.7518107074 \times 10^{-45}$; relative error `0.047977 %` (`test_alpha_g_matches_codata`). |

---

## 3. Reference Numerical Output (Verified against `m4_16_b_bcc_invariance.py`)

- $x^2 / S_{\text{total}}(x)$ at the script's sample value `2.50e-15`: `7.297336344065e-03`
- $1 / A_\pi$ ($A_\pi = 4\pi^3 + \pi^2 + \pi$): `7.297336344065e-03`
- $\alpha_G\text{ (BCC)}$: `1.7526511766e-45`
- $\alpha_G\text{ (CODATA)}$: `1.7518107074e-45`
- Relative error vs. CODATA: `0.047977 %`
- Unit test suite: 4 tests (count corrected at merge; the author's run, which reported 5, ended `OK`)

---

## 4. Scale Comparison Table ($r_0 = 1.0\ \text{m}$)

The $\alpha_G$ column is the single engine value, the same on every row; only $(r_0 / r)^2$ varies. Separations inside $r_e = 2.818 \times 10^{-15}\ \text{m}$ are left out, since M4.16 defines no local $G(r)$ or $\alpha_G(r)$ there.

| $r\ [\text{m}]$ | $\alpha_G$ (single engine value) | $(r_0 / r)^2$ |
| :--- | :--- | :--- |
| `1.00e-10` | `1.7526511766e-45` | `1.0000e+20` |
| `1.00e+00` | `1.7526511766e-45` | `1.0000e+00` |
| `1.00e+10` | `1.7526511766e-45` | `1.0000e-20` |
| `1.00e+26` | `1.7526511766e-45` | `1.0000e-52` |

---

## 5. Summary

- **Question:** Does the gravitational coupling $\alpha_G$ run with scale?
- **Answer:** The engine's formula has no scale input. Whether M4's equations make the coupling vary stays open ([M4.16 § 6](m4_16_running_coupling.md#6-road-to-partial-validation-running-coupling)).
- Unlike the post-hoc boundary onset profiles examined in M4.16, $\alpha_G$ in the M4.7 engine is computed from global lattice invariants with no separation among its inputs, so the engine assigns it one value at every scale by construction; this note evaluates no M4 equation at a separation $r$. Distance dependence in gravitational interaction enters through the $1/r^2$ geometric factor, with `0.047977 %` relative difference vs. CODATA.
- The gravitational coupling $\alpha_G$ is a function of $N_{\nu,\text{eff}}$. In the uniform vacuum, where the statutory background density takes its vacuum value $N_{\nu,\text{stat}}$ and $N_{\nu,\text{eff}} = N_{\nu,\text{stat}} / X_{\text{eff}}$ (with $X_{\text{eff}}$ from `compute_X_eff`), it is constant everywhere. In a region with a different medium state, which would correspond to a different $N_{\nu,\text{eff}}$, the formula would yield a different value. That would not be QFT running with momentum or energy scale but a dependence on the local medium state. The M4.7 engine computes one global $N_{\nu,\text{eff}}$, the wave engine's local density $\rho(r)$ does not feed $\alpha_G$, and how that state would vary in space remains an open question.
