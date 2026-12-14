# REPORT

## 1. Equations and method

### Fields and layout

`z` has shape `(32, 8, 8, 2)`, complex. `A` and `E` have shape `(3, 32, 8, 8)`, real.
Shifts `r ± mu` are periodic rolls. `rho_bar` is fixed from `t = 0`. `kappa = lambda = q = 1/2`,
`h = 1/20`, and there are 4000 steps of `P B X Y Z S Z Y X B P`.

### Stages (each one is the exact flow of its own part)

- **P** (duration `tau`): `A -> A - tau E`. This is exact because `E` is constant in this stage.
- **B**: `E_mu -> E_mu + tau * sum_{nu != mu} (F_{mu nu}(r) - F_{mu nu}(r - nu))`, with
  `F_{mu nu} = A_mu(r) + A_nu(r+mu) - A_mu(r+nu) - A_nu(r)`. This is exact because `A` is
  constant in this stage.
- **S**: `z_r -> exp(-i h lambda rho_r) z_r`. This is exact because `rho_r` is invariant
  under this flow.
- **X, Y, Z** (axis `mu`, `tau = h/2`, `A` fixed): every line of sites along `mu` evolves
  on its own. There are 64 lines of length 32 for `x`, and 256 lines of length 8 for `y`
  and for `z`. For a line with link variables `U_a = exp(i q A_a)`, the periodic
  `N x N` Hermitian matrix is

  `H_aa = 2 kappa`, `H_{a,a+1} = -kappa conj(U_a)`, `H_{a+1,a} = -kappa U_a`.

  This gives `i dz/dt = H z` for each of the two components, with the same `H` for
  both. Batched `numpy.linalg.eigh` gives `H = V diag(w) V^H`. With
  `c(0) = V^H z(0)` (a vector of length N for each component), the flow is
  `c_m(t) = c_m(0) e^{-i w_m t}`, and `z(tau) = V c(tau)`.

  **Exact time integral of the current.**
  `j_a = 2 kappa Im( conj(U_a) * sum_c conj(z_{a,c}) z_{a+1,c} )`, and only the product
  `conj(z_a) z_{a+1}` depends on time. In the eigenbasis:

  ```text
  int_0^tau conj(z_a).z_b dt = sum_{m,n} conj(V_am) V_bn M_mn ,
  M_mn = ( sum_c conj(c_m,c(0)) c_n,c(0) ) * Phi_mn ,
  Phi_mn = int_0^tau e^{i (w_m - w_n) t} dt = tau * e^{i om tau/2} * sinc(om tau/2),  om = w_m - w_n
  ```

  The sinc form is exact and has no branch and no tolerance, including degenerate or
  nearly degenerate pairs. The integral of `j_a` is
  `2 kappa Im( conj(U_a) [conj(V) M V^T]_{a,a+1} )`, and `E_mu -= q * (that)`. The
  other two axes of `E` are not changed.

- **Broken control**: identical, except that the first `X` stage of each step skips the
  `E_x` update.

### Observables

- `d_n = sum f (rho - rho_bar) / sum f^2`
- `omega_hat` as specified
- `G_r = sum_mu (E_mu(r) - E_mu(r-mu)) - q (rho_r - rho_bar)`, with its maximum over sites and
  all 4001 saved times
- the largest relative change of `sum rho`

### Second route (check of the axis stage)

`solve.py` first runs each axis stage once on a random state with seed 12345, with
O(1) values of `z`, `A` and `E`. It runs the eigenbasis route and an independent route:
`scipy.linalg.expm` of each line's `H` for the end state, and 40-node Gauss-Legendre
quadrature of `j` along the `expm` flow for the integral. It also measures the change
in `G` and in the norm over that single stage. The tolerance, fixed before running, is
`1e-11`. If the two routes had disagreed, the script would have stopped without
picking one.

### Reference: linearised continuous-time frequency (derived, not recalled)

Linearise about `z = (1, 0) e^{-i lambda t}` with a perturbation that depends only on `x`.
Write `z_1 = (1 + u + i v) e^{-i lambda t}` and use the gauge-invariant
`W = grad v - q A`, which is proportional to `j_x`. This gives

`omega^2 = 2 kappa q^2 + kappa K^2 (kappa K^2 + 2 lambda)`, with `K = 2 sin(k/2)`.

That is a Bogoliubov branch with a plasma gap `2 kappa q^2`. The value is
`omega_lin = 0.51921471959676957`. It is only a reference: it ignores `O(h^2)`
splitting error and `O(eps)` nonlinear corrections, so it is not expected to equal
`omega_hat`.

## 2. Control criterion (written before any run)

This section was written before `solve.py` was run for the first time. The text below
is unchanged; it was only moved under the equations section.

The broken stepper leaves out the current's time integral in the first `X` stage of
every step. Here is what in items 2 to 4 would show that a stepper is broken:

- **Item 3, constraint (the deciding test).** All parts of a correct stepper keep `G_r`
  exactly: `P` and `S` do not touch `E` or `rho`, `B` adds a lattice divergence-free
  term, and each axis stage moves charge and `E` together through the lattice
  continuity equation. In a correct stepper `max |G_r|` can only grow through
  rounding, so it should stay near `1e-15` or below. **A stepper is called broken if
  `max_constraint > 1e-10`.** The scale of a real violation is `q * j * h`, with
  `j ~ eps`, which is about `1e-6` per step.
- **Item 4, norm.** Every `z` stage is unitary, and the control does not change any `z`
  stage. So the norm should stay at rounding level (`< 1e-10`) in both steppers. A norm
  change above `1e-10` would also mean broken, but **this item is not expected to catch
  this control**.
- **Item 2, omega_hat.** The linearised continuous-time theory (derived in the
  equations section) gives `omega^2 = 2 kappa q^2 + kappa K^2 (kappa K^2 + 2 lambda)`
  with `K = 2 sin(k/2)`. A correct second-order splitting at `omega h ~ 0.026` should
  agree with that to about `1e-3` relative or better. **A relative deviation above
  `1e-2` would mean broken.** Because the dropped current is what produces the
  plasma restoring force, I expect the control's frequency to move. But a missing
  half-stage of current could also mostly act like a rescaled `q`, so the frequency
  test is secondary and item 3 is primary.

The verdict is computed in `solve.py` from these fixed thresholds.

## 3. Results (`./py solve.py`)

Stage check (eigenbasis route compared with expm + quadrature, random O(1) state):

| axis | max abs dz | max abs dE | change in G over one stage | change in norm |
| --- | --- | --- | --- | --- |
| x | 5.1e-15 | 4.4e-16 | 1.6e-14 | 0 |
| y | 4.9e-15 | 4.4e-16 | 1.9e-14 | 0 |
| z | 5.1e-15 | 4.4e-16 | 2.0e-14 | 0 |

The two routes agree to rounding.

| Quantity | Correct stepper | Broken control |
| --- | --- | --- |
| `omega_hat` | 0.51922636505414810 | 0.31243673498203517 |
| max abs `G_r` (all sites, n = 0..4000) | 1.6745987449907733e-11 | 1.9056599020595880e-04 |
| max relative norm change | 8.5480511557989303e-12 | 8.6939344612346758e-12 |
| `G` at t = 0 (max over sites) | 1.6729239521451333e-16 | (same preparation) |

- `omega_hat / omega_lin - 1 = 2.24e-5` for the correct stepper. This is consistent
  with `O(h^2)` splitting error and `O(eps)` nonlinearity.
- Control verdict: **BROKEN**. `max_constraint = 1.9e-4`, far above `1e-10`, and
  `omega_hat` is 40% off the linear reference. As predicted, the norm does not
  distinguish the two steppers.
- `d_0 = 1.9999999999999066e-04`, which is `2 eps` as expected. The full series is in
  `d_series.json`.

## 4. What did not go as expected

1. **The correct stepper's drift is larger than I predicted.** Before the run I wrote
   that `max |G|` should stay "near `1e-15` or below". The run gave `1.7e-11`, and the
   norm drifted by `8.5e-12` relative. Both are still below the pre-declared `1e-10`
   thresholds, so the correct stepper is not flagged. But they are about four orders
   above the `G(0) = 1.7e-16` level. The single-stage check shows a `G` change of about
   `2e-14` per stage on an O(1) state, and the norm change at that size is zero. My
   likely explanation, which I did not test separately: the `eigh` eigenvectors are
   only unitary to rounding, which gives a small per-stage bias in `sum rho`. Over
   24000 axis stages that bias builds up nearly linearly. Because `G` contains
   `q (rho - rho_bar)` with `rho_bar` frozen at `t = 0`, the norm drift feeds directly
   into `G`: `q * 8.5e-12 * mean rho ≈ 4e-12`, which is the same order as what was
   observed. As the task requires, nothing was projected or renormalized.
2. **The control's `omega_hat` does not describe an oscillation.** In the control,
   `d_n` decays slowly: `2.0e-4, 1.88e-4, 1.66e-4, 1.35e-4, 0.97e-4` at
   `n = 0, 1000, 2000, 3000, 4000`. It does not oscillate at 0.31. The `arccos`
   estimator still returns a number, 0.3124, but here it measures the curvature of a
   slow drift, not a frequency. My guess before the run, that the dropped current
   would mostly act like a rescaled `q`, was wrong. Without the half-stage of current
   in `E_x`, the Gauss law fails, and the restoring force no longer tracks the charge
   density.
3. An attempt to save console output with `| tee run_log.txt` was refused by the
   permission system, so there is no run log file. The script was run directly, and
   the numbers above come from its printed output and `results.json`.
