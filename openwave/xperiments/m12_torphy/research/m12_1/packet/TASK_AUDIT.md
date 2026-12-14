# TASK (audit)

This directory is your whole world, and that is a rule, not a description of the
machine. Read nothing outside it, fetch nothing, and do not look for any other
source. If you read something outside it by accident, say so in `MANIFEST.md`: an
outside read is recoverable, concealing one is not.

There is no expected answer in this directory, and none is wanted. Your job is to
try to refute another implementer's work, not to confirm it. The folder `solver/`
holds that implementer's script and outputs. Do not open it until step one below is
saved.

## The system

A periodic lattice of `Nx * Ny * Nz` sites, in units where every constant not named
below is one. Each site `r` carries two complex amplitudes, `z_r = (z_r1, z_r2)`, with
`rho_r = |z_r1|^2 + |z_r2|^2`. Each link from `r` along axis `mu` (one of `x`, `y`,
`z`) carries two real numbers, `A_{r,mu}` and `E_{r,mu}`. Write `r+mu` for the next
site along `mu` (periodic) and `U_{r,mu} = exp(i * q * A_{r,mu})`. The coefficients are
`kappa`, `lambda` and `q`, and `rho_bar` is the spatial mean of `rho` at time zero.

```text
F_{r,mu,nu} = A_{r,mu} + A_{r+mu,nu} - A_{r+nu,mu} - A_{r,nu}

j_{r,mu}    = 2 * kappa * Im( conj(z_r) . conj(U_{r,mu}) * z_{r+mu} )
              (conj(z_r) . w is the sum over the two components of conj(z_r,c) * w_c)

i * dz_r/dt = kappa * sum over mu of ( 2 * z_r - conj(U_{r,mu}) * z_{r+mu} - U_{r-mu,mu} * z_{r-mu} )
              + lambda * rho_r * z_r

dA_{r,mu}/dt = - E_{r,mu}

dE_{r,mu}/dt = sum over nu != mu of ( F_{r,mu,nu} - F_{r-nu,mu,nu} ) - q * j_{r,mu}
```

The same `U` multiplies both components. The constraint, which holds at time zero and
which the exact evolution keeps:

```text
G_r = sum over mu of ( E_{r,mu} - E_{r-mu,mu} ) - q * ( rho_r - rho_bar ) = 0
```

## The preparation

| Item | Value |
| --- | --- |
| Lattice | `Nx = 32`, `Ny = 8`, `Nz = 8` |
| Coefficients | `kappa = lambda = q = 1/2` |
| Amplitude and wave number | `eps = 10^-4`, `k = 2 * pi / 32` |
| Step and length | `h = 1/20`, `4000` steps |

For `r = (a, b, c)` with indices starting at zero, `f_r = cos(k * a)`. At time zero:
`z_r = (1 + eps * f_r, 0)`, every `A` is zero, the `y` and `z` components of `E` are
zero, and

```text
E_{r,x} = q * [ eps * sin(k * (a + 1/2)) / sin(k / 2) + (eps^2 / 4) * sin(2 * k * (a + 1/2)) / sin(k) ]
```

Check, before stepping, that the constraint holds at time zero, and report its largest
absolute value over the sites.

## The stepping scheme

One step applies eleven stages in the order `P, B, X, Y, Z, S, Z, Y, X, B, P`. Each
stage lasts `h/2`, except `S`, which lasts `h`. Each stage is the EXACT flow of its own
part of the equations for its duration, with everything else held fixed:

| Stage | Exact flow for a duration `tau` |
| --- | --- |
| `P` | `A_{r,mu} -> A_{r,mu} - tau * E_{r,mu}` |
| `B` | `E_{r,mu} -> E_{r,mu} + tau * sum over nu != mu of ( F_{r,mu,nu} - F_{r-nu,mu,nu} )`, with `F` from the current `A` |
| `X`, `Y`, `Z` | At fixed `A`, the exact flow of the whole hopping operator of that one axis, all bonds of the axis at once: `i * dz_r/dt = kappa * ( 2 * z_r - conj(U_{r,mu}) * z_{r+mu} - U_{r-mu,mu} * z_{r-mu} )` for that `mu` only. During the same stage, that axis of `E` changes by `- q` times the time integral of `j_{r,mu}` over the stage, evaluated along the exact flow. The other two axes of `E` do not change |
| `S` | `z_r -> exp(-i * h * lambda * rho_r) * z_r` (this leaves `rho_r` unchanged) |

Arithmetic is IEEE double precision. Read the constraint and the norm on the raw
evolution: no projection, no renormalization, no correction of any kind between
stages or steps.

## Step one: your own computation, before you open `solver/`

Compute the items below and run the control further down, with your own
implementation, and save `solve.py`, `results.json`, `d_series.json` and the
step-one part of `REPORT.md` before you read anything in `solver/`. Once you have
opened `solver/`, do not change `solve.py`, `results.json` or `d_series.json`: an
error you then find in your own work goes into step two of `REPORT.md`, not into
those files.

1. The series `d_n = sum over r of f_r * ( rho_r(n * h) - rho_bar ) / sum over r of f_r^2`, for `n = 0, 1, ..., 4000`.
2. The number

   ```text
   omega_hat = (1 / h) * arccos( sum_{n=1}^{3999} d_n * ( d_{n+1} + d_{n-1} ) / ( 2 * sum_{n=1}^{3999} d_n^2 ) )
   ```

3. The largest absolute value of the constraint `G_r` over all sites and all saved
   times `n = 0, ..., 4000`.
4. The largest relative change of the total norm `sum over r of rho_r` from its value
   at time zero, over all saved times.

## The control

Build a deliberately broken stepper: identical, except that in the first `X` stage of
every step the time integral of the current is left out (`E` is not changed by that
stage). Run it on the same preparation and report items 2, 3 and 4 for it. Decide
before you run it, and write in `REPORT.md` before the run, what in items 2 to 4 would
show that a stepper is broken.

## Method

Do NOT take the axis stages by diagonalizing each line's hopping matrix: the other
implementer did that. Use a different route, for example a gauge change along each
line that moves all its link phases onto one closing link, followed by a discrete
Fourier transform with the momenta that phase shifts, and an exact time integral of
the current in that basis. State your route in `REPORT.md`.

## Step two: the other implementation, after step one is saved

Read the files in `solver/` by their paths (for example `solver/results.json`). Never
change directory out of this one. Then report in `REPORT.md`, in a section of its own:

- the difference between the other `omega_hat` and yours, and the largest difference
  between the two `d_series`;
- the other `max_constraint`, `max_norm_change` and control results beside yours;
- anything in `solver/solve.py` that departs from this task, or that you think is
  wrong, with the line and the reason. Do not change any file in `solver/`.

## Rules

- Run code only as `./py <script>`. That interpreter has `numpy`, `scipy`, `sympy` and `mpmath`.
- Fix every tolerance in the source before running. Do not tune anything after seeing a result.
- Print and write only paths relative to this directory.
- If two of your own routes disagree, report both numbers and stop. Do not pick.

## What to leave in this directory

| File | Content |
| --- | --- |
| `solve.py` | your whole step-one computation, runnable as `./py solve.py`, regenerating `results.json` and `d_series.json` |
| `results.json` | exactly this shape, every number a decimal string with at least 17 significant digits (`"nan"` if a value is not a number): `{"omega_hat": "...", "max_constraint": "...", "max_norm_change": "...", "constraint_at_time_zero": "...", "control": {"omega_hat": "...", "max_constraint": "...", "max_norm_change": "...", "verdict": "..."}}`, where `control` holds items 2, 3 and 4 for the broken stepper and your verdict on it in words |
| `d_series.json` | the list `d_0, ..., d_4000`, each a decimal string with at least 17 significant digits |
| `REPORT.md` | equations first: what was computed and how, including how each stage's exact flow and the current's time integral were taken, then the results, then step two, then anything that did not go as expected |
| `MANIFEST.md` | every file you read, including anything that loaded without being asked for; the interpreter and library versions; and a prior-knowledge statement: whether you recognize this system or this preparation, and whether you recalled any value of `omega_hat` from memory before computing it; and the time you first opened a file in `solver/` |
