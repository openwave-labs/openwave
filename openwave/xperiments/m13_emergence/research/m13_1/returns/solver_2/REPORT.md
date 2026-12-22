# Report

## 1. Equations and their check

`check_equations.py` (sympy) builds `U` as an explicit 2x2 matrix, evaluates it along the direction
(2,3,6)/7 at radius r, and gives a difference of exactly 0 for each of:

- `n[U]` against the printed `n(r) = -F' sin(F)^2 / (2 pi^2 r^2)`;
- `sum Tr(d_i U^dagger d_i U) = 2 (F'^2 + 2 sin(F)^2/r^2)`, `Tr(1-U) = 2 (1 - cos F)`;
- the Euler-Lagrange equation of the radial `E` in `F` (f = 1) against the printed F equation;
- the Euler-Lagrange equation in `w`, and `(-laplacian + M^2) w = g n`, against the printed w equation.

**All printed equations follow from the functional; no discrepancy.** The equation for `s` is a definition
and was used as printed.

## 2. Method

Radial integrals solved for (all with weight `4 pi r^2`):
`T1: F'^2/2 + sin(F)^2/r^2`, `T2: m^2 (1-cos F)`, `T3: w'^2/2`, `T4: M^2 w^2/2`, `T5: g w n`.

- **Unknowns.** `F = pi erfc(r) + r q(r)`, `w`, `s = r^2 y(r)`. This is a change of variables, not an
  approximation. The `1/r` terms go to the singular-term option of `solve_bvp`; the 0/0 cancellations at
  small r are done by series. `F`, `w`, `s` are solved together (the s equation does not feed back).
- **Meshes.** Fixed, `r_j = 20 (j/n)^2` continued to the box edge R, with n = 2000, 4000, 8000.
  `solve_bvp` was not allowed to add nodes (hence its status 1, "node limit": its residual estimate
  for the derivatives, 1.6e-8 to 2.7e-8 at n = 8000, is above the fixed `tol = 1e-10`). Acceptance
  instead rests on mesh convergence, the identities and the independent residual check below.
- **Integrals.** 5-point Gauss in every mesh interval, on the collocation spline.
- **Edge conditions** (none is "value zero"):
  - A: `F'/F` of `e^{-mr}(m/r + 1/r^2)`; `w'/w` of `e^{-Mr}/r`; `s'/s` of `e^{-Mr}(1 + 1/(Mr))`.
  - B: with `u = b/r^2`, `F = u - u^3/21 + 2u^5/385`, which solves the F equation without the `w'` term
    through order u^6 (checked with sympy); it gives `F'` as a function of `F` at the edge. For `w` and `s`,
    the same decaying exponentials as in A plus the power-law part forced by `F' sin(F)^2 ~ r^-7`
    (four terms of its large-r series).

### The part outside the box

For each level separately, the edge values of that level fix the amplitudes of the forms above, and the same
densities are integrated over them from R outward by Gauss quadrature. No other box enters. For set B the
leading part is `T1_out = 4 pi b^2 / R^3` with `b = R^2 F(R)`. For N the outside part is
`(F - sin F cos F)/pi` at the edge, integrated the same way. The term `T1` in set B:

| n | R | box integral of T1 | outside part | corrected T1 |
| --- | --- | --- | --- | --- |
| 8000 | 12 | 15.832413956222 | 8.617977778e-4 | 15.833275754000 |
| 8000 | 24 | 15.833168029195 | 1.077248047e-4 | 15.833275754000 |
| 2000 | 48 | 15.833262288083 | 1.346560123e-5 | 15.833275753685 |
| 4000 | 48 | 15.833262288380 | 1.346560123e-5 | 15.833275753982 |
| 8000 | 48 | 15.833262288399 | 1.346560123e-5 | 15.833275754000 |

Outside parts of the other set B terms are below 1e-16; of N, 2.9e-9 (R=12), 4.5e-11 (24), 7.1e-13 (48).
In set A at R=12 they are 1.6e-11 (T1), 1.3e-11 (T2), 1.8e-11 (I_a), and below 1e-21 for all terms at R >= 24.

### K

The map has unit determinant, so `n` is carried as a value and `T2` is unchanged. For a spherical field each
direction carries `T1/3`, giving `T1(t) = T1 (1 + 2 cosh 2t)/3`. `w` is solved again in Fourier space:
`W(t) = (g^2/2) int d^3q/(2pi)^3 |n(q)|^2 / (e^{-2t} qx^2 + e^{2t} qy^2 + qz^2 + M^2)`,
and `E(t) = T1(t) + T2 + W(t)`. `K` is the 7-point sixth-order second difference of `E(t)` at
`t = 0, ±h, ±2h, ±3h`; h = 0.02 was fixed beforehand as the reported step.

| route (n=8000, R=48) | K |
| --- | --- |
| step 0.01 | 35.162884283412 |
| **step 0.02 (reported)** | 35.162884284184 |
| step 0.04 | 35.162884327691 |
| second route, r-space perturbation | 35.162884283484 |

The second route does not use Fourier space or a step:
`K = (8/3)(T1 - T3) + (64 pi/15) int r^2 h chi dr`, `h = w'' - w'/r`, `(-lap_{l=2} + M^2) chi = h`.
It agrees to 2e-11 relative. The Fourier `E(0)` is 25.489465003710, equal to the r-space `E`.

## 3. Refinement

Set A

| level | E | T1 | N | I_a | I_b |
| --- | --- | --- | --- | --- | --- |
| n=2000, R=48 | 26.751675286200 | 14.681289603139 | 0.999999999988 | 0.919194911491 | 0.701638128215 |
| n=4000, R=48 | 26.751675286167 | 14.681289603483 | 0.999999999999 | 0.919194911519 | 0.701638128211 |
| n=8000, R=48 | 26.751675286165 | 14.681289603504 | 1.000000000000 | 0.919194911520 | 0.701638128211 |
| n=8000, R=12 | 26.751675286165 | 14.681289603504 | 1.000000000000 | 0.919194911520 | 0.701638128211 |
| n=8000, R=24 | 26.751675286165 | 14.681289603504 | 1.000000000000 | 0.919194911520 | 0.701638128211 |

Set B

| level | E | T1 | N | K |
| --- | --- | --- | --- | --- |
| n=2000, R=48 | 25.489465003701 | 15.833275753685 | 0.999999999988 | 35.162884283297 |
| n=4000, R=48 | 25.489465003710 | 15.833275753982 | 0.999999999999 | 35.162884284136 |
| n=8000, R=48 | 25.489465003711 | 15.833275754000 | 1.000000000000 | 35.162884284184 |
| n=8000, R=12 | 25.489465003711 | 15.833275754000 | 1.000000000000 | 35.162884284184 |
| n=8000, R=24 | 25.489465003711 | 15.833275754000 | 1.000000000000 | 35.162884284184 |

Changes per mesh doubling fall by about 16, as expected for fourth order. The last change is below
1e-10 everywhere, so at least 10 digits have settled (K: 10, limited by the step).

## 4. Results (n = 8000, R = 48)

| | set A | set B | control |
| --- | --- | --- | --- |
| E | 26.7516752862 | 25.4894650037 | 26.7898086024 |
| T1 | 14.6812896035 | 15.8332757540 | 14.0828846312 |
| T2 | 1.0076541312 | 0 | 0.9025676034 |
| T3 | 7.7419713287 | 6.5676459976 | 8.3784304174 |
| T4 | 3.3207602228 | 3.0885432521 | 3.4259259503 |
| T5 | 22.1254631030 | 19.3123784994 | 23.6087127354 |
| N | 1.0000000000 | 1.0000000000 | 1.0000000000 |
| I_a | 0.9191949115 | | |
| I_b | 0.7016381282 | | |
| K | | 35.1628843 | |

Checks not used in the solution:

| | set A | set B | control |
| --- | --- | --- | --- |
| (T1 + 3 T2 - T3 - 3 T4)/T1 | -2.8e-13 | -1.7e-13 | **-0.13247** |
| (T5 - 2(T3+T4))/T5 | -2.2e-14 | -1.1e-14 | -2.1e-14 |
| N - 1 | -4.7e-14 | -4.7e-14 | -5.2e-14 |

**Printed equations on the saved profiles** (9-point differences of the saved `dF`, `dw`, `ds`): for r > 0.05,
the largest residual is 3.3e-11 (F), 1.2e-11 (w), 2.3e-12 (s). Over all interior saved points it is 3e-10 for w,
2.3e-12 for s, and 1.3e-6 for F. That last figure occurs at r < 0.05 and is of the size expected from
rounding: `sin(2F)/r^2` with `F` near pi stored in double precision, at r ~ 2e-5.

**Other solutions.** `check_guesses.py` starts from 24 profiles per set (widths 0.5 to 4, three `w` heights).
All converge to the same solution, `F'(0) = -3.829492` (A) and `-3.656920` (B).

## 5. Control

### Control prediction (written before any run of solve.py)

The control changes only `c -> 0.9 c` in the F equation.

What will NOT show it: `N` (it is 1 for any profile from pi to 0), and `T5 = 2 (T3 + T4)` (it
follows from the w equation alone, which is intact).

What will show it: stretching `x -> lambda x` at stationary `U` gives the identity

    V = T1 + 3 T2 - T3 - 3 T4 = 0.

A solver is declared broken if `|V| / T1 > 1e-6`, or `|T5 - 2(T3+T4)| / T5 > 1e-6`, or
`|N - 1| > 1e-6`. For this control the F equation is that of `T1 + T2 + 0.9 W` (`W = T3 + T4`), so
I expect `V = -(T3 + 3 T4)/10`, with the other two tests passing. `E` should lie slightly above the
set A value, if the set A solution is a minimum; seen alone it would not reveal the fault.

### Outcome

It converged and is **broken** by the criterion: `V/T1 = -0.1325`, with the other two tests passing. The
prediction `V = -(T3 + 3 T4)/10 = -1.86562082683` matches the computed `V = -1.86562082684`. `E` is
0.14% above set A. The solver takes the control's `c` as an argument; nothing else differs.

## 6. Not as expected

- `solve_bvp` never reports status 0 on the fixed meshes; see section 2 for why this was accepted.
- The largest step (0.04) for `K` differs from the others by 4e-8, the expected truncation of the
  difference formula (it grows as h^6). It does not affect the required six digits.
- No result disagreed between routes, and `solve.py` was run once, without changes after seeing numbers.
- `diagnostics.json` (every term, box part and outside part at every level) is also written by `solve.py`. The
  `I_a` and `I_b` entries it holds for set B were not requested and are not to be used: `I_a` there
  converges only as 1/R and its outside integral is cut off at a finite radius.
