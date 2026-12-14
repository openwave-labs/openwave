# REPORT

## Step one: own computation (written before anything in `solver/` was opened)

### State and conventions

- `z` has shape `(2, Nx, Ny, Nz)` (complex), `A` and `E` have shape `(3, Nx, Ny, Nz)` (real);
  `A[mu][r]` lives on the link `r -> r+mu`. Periodic shifts are `np.roll`.
- `rho_bar` is the mean of `rho` at time zero and is held fixed afterwards.

### Stages

- `P` (duration `tau`): `A -> A - tau*E` (exact; `dA/dt` does not depend on `A`).
- `B` (duration `tau`): `E_mu -> E_mu + tau * sum_{nu != mu} (F_{r,mu,nu} - F_{r-nu,mu,nu})` with `F` from the
  current `A` (exact; `A` is fixed during this flow).
- `S` (duration `h`): `z_r -> exp(-i h lambda rho_r) z_r` (exact; `rho_r` is invariant).
- `X`, `Y`, `Z` (duration `tau = h/2`), for axis `mu`, all lines along `mu` at once. Not by diagonalizing a hopping
  matrix. Route used: gauge change plus a DFT with shifted momenta.
  1. Along one line, label the sites `j = 0..N-1`, write `theta_j = q*A_{j,mu}`, `Phi_j = sum_{l<j} theta_l`,
     `Theta = sum_l theta_l`, `alpha = Theta/N`, and `phi_j = Phi_j - j*alpha`.
  2. Set `z_j = exp(i phi_j) v_j`. Then `exp(-i phi_j) conj(U_j) exp(i phi_{j+1}) = exp(-i alpha)` on **every**
     link, including the closing link `N-1 -> 0` (the open-line gauge `Phi` puts all of `Theta` on the closing
     link, and subtracting `j*alpha` spreads it uniformly). The line equation then reads
     `i dv_j/dt = kappa (2 v_j - e^{-i alpha} v_{j+1} - e^{i alpha} v_{j-1})`, which is translation-invariant.
  3. DFT: `c_m = sum_j v_j e^{-i p_m j}`, `p_m = 2 pi m / N` (`numpy.fft.fft`). The plane waves are exact eigenvectors
     with `omega_m = 2 kappa (1 - cos(p_m - alpha))` (the momenta shifted by the flux per link).
     So `v_j(t) = (1/N) sum_m c_m e^{-i omega_m t} e^{i p_m j}`, and after the stage `z = exp(i phi) * ifft(c e^{-i omega tau})`.
  4. Current integral, exact in that basis: `j_j = 2 kappa Im( conj(v_j) e^{-i alpha} v_{j+1} )` (gauge invariant,
     summed over the two components), and
     `int_0^tau conj(v_j) e^{-i alpha} v_{j+1} dt = (e^{-i alpha}/N^2) sum_{m,n} conj(c_m) e^{-i p_m j} I_{mn} c_n e^{i p_n (j+1)}`,
     `I_{mn} = int_0^tau e^{i(omega_m-omega_n)t} dt = tau e^{i Delta tau/2} sinc(Delta tau/2)`, `Delta = omega_m - omega_n`
     (the `sinc` form is exact and has no cancellation at `Delta -> 0`). Then `E_mu -> E_mu - q * 2 kappa Im(...)`.
- Order per step: `P(h/2) B(h/2) X Y Z (h/2 each) S(h) Z Y X B(h/2) P(h/2)`.

### Independent checks inside `solve.py` (tolerances fixed in the source before any run)

- Axis stage vs. a fine classical RK4 integration (2000 substeps) of the same axis sub-system (`z` and the
  `E_mu` current term together), on a small random lattice with random `A`, every axis: max abs difference must be
  `< 1e-9`. If this fails, the script stops and both numbers are reported.
- One full step on a random state that satisfies the constraint: constraint must stay `< 1e-11`.

### Expectation from linear theory (derived before running)

Linearizing about the uniform state `z = (1, 0)` for a longitudinal mode of lattice wave number `k`
(`s = 2 sin(k/2)`), with the gauge-invariant link phase `chi`, `d(rho)/dt = -div j`, `j = 2 kappa rho0 chi`,
`dchi/dt = -grad(lambda delta rho + pressure) + q E`, `dE/dt = -q j`, gives

`omega^2 = kappa^2 s^4 + 2 kappa rho0 (lambda s^2 + q^2)`

which for `kappa = lambda = q = 1/2`, `rho0 = 1`, `k = 2 pi/32` is `omega ~= 0.5192`. The splitting at `h = 1/20`
should shift this only at the `1e-4` relative level, and `O(eps)` nonlinear shifts are negligible.

### Control: what would show that a stepper is broken (written before the control was run)

Fixed before running:

- **Item 3 (constraint)**: the exact flow keeps `G = 0`; every stage of the correct scheme keeps `G` to round-off
  (`P` does not touch `E` or `rho`; `B` adds a lattice curl whose divergence is zero; `S` keeps `rho`; each axis stage
  takes `-q * integral of j` exactly, which matches the change of `rho` through the continuity equation). A
  `max_constraint` above `1e-10` means the stepper is broken. For the control I expect `O(eps) ~ 1e-4`, growing in time.
- **Item 4 (norm)**: every stage is unitary on `z` or leaves `z` alone, so the norm is kept to round-off whether or not
  `E` is updated. A `max_norm_change` above `1e-10` would mean the stepper is broken, but this item **cannot** detect the
  control's defect: I expect the control to pass it.
- **Item 2 (`omega_hat`)**: broken if it departs from the linear prediction `0.5192` by more than 1 %. For the control,
  half of the `q^2` (plasma) term goes missing on average, so I expect roughly
  `sqrt(kappa^2 s^4 + 2 kappa (lambda s^2 + q^2/2)) ~= 0.380`.

### Step-one results (`./py solve.py`, [wall time redacted])

Self-checks, all passed:

| Check | Value | Tolerance |
| --- | --- | --- |
| axis stage vs RK4, axis x / y / z | 2.2e-14 / 1.5e-14 / 1.4e-14 | 1e-9 |
| random constrained state, `max|G|` after 3 steps | 1.2e-14 | 1e-11 |

| Item | Correct stepper | Control (no current integral in first `X`) |
| --- | --- | --- |
| `omega_hat` | 0.519226365055602157 | 0.312436734799665550 |
| `max_constraint` | 2.9486e-14 | 1.9057e-04 |
| `max_norm_change` | 1.1768e-14 | 7.3275e-15 |
| `constraint_at_time_zero` | 1.6729e-16 | — |

`d_0 = 2.0e-4` (`= 2 eps`, as expected) and `d_4000 = -1.97024343306404290e-04`.
The linear prediction evaluates to `0.5192147`; the computed `omega_hat` is within `2.2e-5` relative of it.

Control verdict, by the criteria fixed above: **broken**. Its `max_constraint` (1.9e-4) is far above 1e-10, and its
`omega_hat` is 40 % below 0.5192. As predicted, the norm (item 4) does **not** detect the defect.

## Step two: the other implementation (`solver/`, first opened 2026-12-14 16:33:56 UTC)

Comparison script: `audit/compare.py`. Drift probe: `audit/drift.py`, which imports `solver/solve.py` without running
its `main`, so nothing in `solver/` was run as a script and no file was written or changed there.

### Numbers side by side

| Item | Mine | Other | Other - mine |
| --- | --- | --- | --- |
| `omega_hat` | 0.519226365055602157 | 0.51922636505414810 | -1.45e-12 |
| `max_constraint` | 2.95e-14 | 1.67e-11 | |
| `max_norm_change` | 1.18e-14 | 8.55e-12 | |
| `constraint_at_time_zero` | 1.6729239521451333e-16 | 1.6729239521451333e-16 | 0 |
| control `omega_hat` | 0.312436734799665550 | 0.31243673498203517 | +1.82e-10 |
| control `max_constraint` | 1.90565977e-04 | 1.90565990e-04 | +1.3e-11 |
| control `max_norm_change` | 7.33e-15 | 8.69e-12 | |
| control verdict | broken (constraint, omega) | BROKEN (constraint, omega) | same |

The two `d_series` have 4001 entries each, with at least 17 significant digits in every entry.
**Largest |d_mine - d_other| = 5.29e-13**, at `n = 3930`; with `max|d| = 2e-4` that is a relative `2.6e-9`. The
difference grows roughly linearly: 1.9e-13 at n=1000, 3.4e-13 at 2000, 4.8e-13 at 4000.

I found no physics error. Both routes give the same `omega_hat` to 1.5e-12 and the same `d` to 5e-13.

### Findings in `solver/solve.py`

1. **Systematic round-off drift in the eigen route (lines 104-107, 113).** On the same preparation, `audit/drift.py`
   measures the other stepper's relative norm change at -4.2e-15, -2.2e-13 and -4.4e-13 after 1, 100 and 200 steps.
   The loss is monotone and linear (about -2.2e-15 per step), and `G` grows in step with it (8.9e-13 at step 200). My
   FFT route stays at about 1e-15 over the same steps. The likely cause is that the `eigh` eigenvectors are not
   exactly unitary, which biases the norm the same way at every axis stage. Extrapolated to 4000 steps this gives about
   9e-12, which accounts for their `max_norm_change = 8.5e-12` and `max_constraint = 1.7e-11`. That is below the 1e-10
   thresholds, so it does not change any verdict. But their items 3 and 4 measure accumulated eigensolver bias, not the
   scheme's conservation, and they would cross 1e-10 after about 50 000 steps. This is a quality issue, not a departure
   from the task.
2. **The check route is not independent of the matrix (lines 138-159).** `axis_stage_check` uses `scipy.linalg.expm`
   on the same `line_hamiltonians` matrix. A mistake in building `H` (signs or placement of `U` vs `conj(U)`) would be
   shared by both routes and pass the check. I checked lines 86-87 by hand: row `a`, column `a+1` holds
   `-kappa conj(U_a)`, and row `a+1`, column `a` holds `-kappa U_a`. Both match the task. My FFT route builds no matrix
   and agrees, so the shared-input risk did not happen here.
3. **Constraint at time zero (lines 206, 245).** `G0` is computed before stepping, as required, but printed only
   after the full run, inside the `good` dictionary. That is a cosmetic departure from "check, before stepping".
4. **Lines 241, 254: the linear reference sets `rho0 = 1`.** The true value is `1 + eps^2/2`, so the error is
   negligible. It is the same formula I derived independently.
5. The step order (lines 123-134), `P`/`B`/`S` (56-75), the sinc form of the time integral (111),
   `Q[a,b] = conj(V) M V^T` (113, I checked it by index), the current sum over both components (112), the control
   (`with_current=not broken` in the first `X` only), the `omega_hat` slicing (215-217), and the 17-significant-digit
   formatting (`.16e`, 224) all match the task.

## What did not go as expected

- My control prediction for `omega_hat` was wrong. I wrote `~0.380`; the formula I gave actually evaluates to `0.367`
  (an arithmetic slip), and the run gave `0.312`. The heuristic "half of `q^2` is lost" undercounts the defect: once
  `G != 0` the dropped charge piles up in `E`. The verdict did not depend on the estimate, because the threshold was
  1 % from the correct-stepper value 0.5192.
- One shell command (a heredoc that wrote `audit/compare.py`) was denied by the permission layer. I wrote the same
  file with the file tool and ran it. Nothing else was affected.
- None of my own routes disagreed: the FFT axis stage matched the RK4 axis integration to 2e-14.
