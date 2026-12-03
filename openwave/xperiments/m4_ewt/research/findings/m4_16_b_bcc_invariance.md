# M4.16b: Scale Invariance of Gravitational Coupling from BCC Lattice Invariants

**Script:** `m4_ewt/research/scripts/m4_16_b_bcc_invariance.py`  
**Engine dependency:** `m4_7_ewt_emergence_engine.py`  
**Criterion:** `Running coupling`: does the gravitational coupling $\alpha_G$ run with scale? **No.**

**Scope**: complements and refines the earlier M4.16 onset study by showing directly from the BCC emergence chain (`m4_7_ewt_emergence_engine.py`) that the dimensionless gravitational coupling $\alpha_G$ is a global lattice invariant with no radial running across distance scales $r$. It verifies algebraic cancellation of $r$ in $r^2 / S_{\text{total}}(r) = 1 / A_\pi$, confirms that `alpha_g_bcc()` takes no radial argument, contrasts constant $\alpha_G$ across scales with $(r_0 / r)^2$ force scaling, and checks agreement with CODATA and short-range gravity null results.

---

## 1. Structural Invariance & Radial Cancellation

In this BCC formulation, the answer to whether the gravitational coupling $\alpha_G$ runs with scale is **No**:

- **Algebraic Cancellation of $r$:** For $S_{\text{total}}(r) = 4\pi(\pi r)^2 + \pi r(\pi r) + \pi r^2 = r^2 A_\pi$ with $A_\pi = 4\pi^3 + \pi^2 + \pi$, the ratio
  $$\frac{r^2}{S_{\text{total}}(r)} = \frac{1}{A_\pi}$$
  is independent of $r$ for any $r > 0$. At $r = 2.50 \times 10^{-15}\ \text{m}$, both evaluate to `7.297336344065e-03`.
- **Global BCC Coupling Formula:** The coupling is computed from global invariants without a radial coordinate $r$:
  $$\alpha_G = \frac{\alpha_{\text{geom}}}{A_\pi^4 N_{\text{geom}}^3 K_{WC} \sqrt{N_{\nu,\text{eff}}}}$$
  where $\alpha_{\text{geom}}$, $A_\pi$, $N_{\text{geom}}$, $K_{WC} = 10$, and $N_{\nu,\text{eff}}$ (from `gravity_sector`) are scale-independent lattice/sector quantities.
- **Coupling vs. Force Scaling:** While $\alpha_G$ remains constant across scales from $10^{-35}\ \text{m}$ to $10^{26}\ \text{m}$, two-body gravitational interaction distance scaling enters through the geometric $(r_0 / r)^2$ factor rather than a running coupling $\alpha_G(r)$.

---

## 2. Verification & Epistemic Breakdown

| Item | Classification | Result / Status |
| :--- | :--- | :--- |
| $r^2 / S_{\text{total}}(r) = 1 / A_\pi$ | **Algebraic identity** | Verified across radii (`1e-35` m to `1e10` m); `7.297336344065e-03` at `2.50e-15` m (`test_r_cancels_in_ratio`). |
| `alpha_g_bcc()` signature & invariance | **Structural invariant** | Accepts no radial parameters (`test_no_radial_parameter_in_formula`); constant across repeated evaluations (`test_alpha_g_constant_across_repeated_evaluations`). |
| CODATA comparison | **Numerical benchmark** | $\alpha_G(\text{BCC}) = 1.7526511766 \times 10^{-45}$ vs. CODATA $1.7518107074 \times 10^{-45}$; relative error `0.047977 %` (`test_alpha_g_matches_codata`). |
| Short-range gravity experiments | **Experimental consistency** | Torsion-balance and space-based tests report null results for scale-dependent deviations within current bounds. |

---

## 3. Reference Numerical Output (Verified against `m4_16_b_bcc_invariance.py`)

- `r^2 / S_total(r)` at $r = 2.50 \times 10^{-15}\ \text{m}$: `7.297336344065e-03`
- `1 / A_pi` ($A_\pi = 4\pi^3 + \pi^2 + \pi$): `7.297336344065e-03`
- $\alpha_G\text{ (BCC)}$: `1.7526511766e-45`
- $\alpha_G\text{ (CODATA)}$: `1.7518107074e-45`
- Relative error vs. CODATA: `0.047977 %`
- Unit test suite: `Ran 5 tests in 0.004s` — `OK`

---

## 4. Scale Comparison Table ($r_0 = 1.0\ \text{m}$)

| $r\ [\text{m}]$ | $\alpha_G$ | $(r_0 / r)^2$ |
| :--- | :--- | :--- |
| `1.00e-35` | `1.7526511766e-45` | `1.0000e+70` |
| `1.00e-20` | `1.7526511766e-45` | `1.0000e+40` |
| `1.00e-15` | `1.7526511766e-45` | `1.0000e+30` |
| `1.00e-10` | `1.7526511766e-45` | `1.0000e+20` |
| `1.00e+00` | `1.7526511766e-45` | `1.0000e+00` |
| `1.00e+10` | `1.7526511766e-45` | `1.0000e-20` |
| `1.00e+26` | `1.7526511766e-45` | `1.0000e-52` |

---

## 5. Summary

- **Question:** Does the gravitational coupling $\alpha_G$ run with scale?
- **Answer:** **No.**
- Unlike the post-hoc boundary onset profiles examined in M4.16, $\alpha_G$ in this BCC formulation is determined by global lattice invariants and does not exhibit radial running. Distance dependence in gravitational interaction enters through the $1/r^2$ geometric factor rather than a running coupling, with `0.047977 %` relative difference vs. CODATA and consistency with short-range gravity null results.