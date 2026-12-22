# REPORT

# Step one (written and saved before `solver/` was opened)

## Equations, and the check of the printed ones

`./py solve.py` starts with a `sympy` check. All four differences come out as exactly 0:

- `n[U]`, evaluated from the matrices at a generic direction with `r = 1`, equals `-F' sin(F)^2 / (2 pi^2 r^2)`.
  Dimensional scaling carries this to every `r`.
- `sum Tr(d_i U^dagger d_i U) = 2 (F'^2 + 2 sin(F)^2 / r^2)`, and `Tr(1 - U) = 2 (1 - cos F)`.
- Varying `F` in the radial functional gives the printed `F` equation.
- Varying `w` gives the printed `w` equation, which is `(-laplacian + M^2) w = g n`.

The printed equations are correct. With `f = 1`:

```text
T1 = 4 pi int [ r^2 F'^2/2 + sin(F)^2 ] dr       T2 = 4 pi int m^2 r^2 (1 - cos F) dr
T3 = 4 pi int r^2 w'^2/2 dr                      T4 = 4 pi int M^2 r^2 w^2/2 dr
T5 = -4 pi c int w F' sin(F)^2 dr                N  = -(2/pi) int F' sin(F)^2 dr
```

Two identities must hold at a true solution, and neither is imposed:

- `V = T1 + 3 T2 - T3 - 3 T4 = 0`, from scaling the field.
- `T5 = 2 (T3 + T4)`, from the `w` equation.

## Method

Newton's method on both equations at once, on a fixed multi-element Chebyshev-Lobatto grid of
degree 12. The element edges are `r = 2 sinh(xi)` with `xi` equally spaced. Values and first
derivatives are matched at each interface. The mesh does not adapt. The start is the best of 25
trial profiles by energy, and every run took 7 Newton steps. Integrals use 24 Gauss points per
element. `s` and the function `h` below come from linear solves on the same grid.

**K.** The map has determinant one, so `n` is only carried. In the carried coordinates only the
Laplacian changes, to `e^(-2t) dx^2 + e^(2t) dy^2 + dz^2`. Differentiating twice at `t = 0`:

```text
K = (8/3) (T1 - T3) + (16/15) 4 pi int r^2 q h dr
q = w'' - w'/r,     -h'' - 2h'/r + (6/r^2 + M^2) h = q
```

A second route in momentum space, where `nhat` is the Fourier transform of `n` and `k` runs to 60:

```text
K = (8/3) T1 + (g^2/2) int d^3k/(2 pi)^3 nhat^2 [ (32/15) k^4/(k^2+M^2)^3 - (8/3) k^2/(k^2+M^2)^2 ]
```

The two routes give 35.16288428345 and 35.16288428346. They share the same solution for `F`.

## The part outside the box

**Set A.** At the edge, `F` follows `exp(-r)(1+r)/r^2`, and `s` follows its own decaying linear
solution. The parts of `T1`, `T2` and `I_a` beyond `R` are integrated from that form with the
computed `F(R)`. The outside parts of `T3`, `T4`, `T5` and `I_b` are of order `exp(-2 M R)` or
smaller, below 1e-17 at the smallest box, and are left out.

**Set B.** Beyond the edge the `w` term in the `F` equation is negligible, and the rest depends
only on `F` and `ln r`. So `r F' = p(F)`, with `p p' + p = sin 2F` and `p = -2F + (4/21) F^3 + ...`.
Nine terms are used, with exact rational coefficients. This gives:

- the edge condition `F'(R) = p(F(R))/R`;
- the outside part of `T1`, which is `4 pi R (F(R)^2 + ...)`, again a nine-term series;
- the outside part of `N`, which is `(F(R) - sin(2F(R))/2)/pi`.

Only the box's own `F(R)` enters. The outside parts of `T3`, `T4`, `T5` fall at least as fast as
`R^-15` and are left out.

**Edge condition for `w`, both sets.** This is exact for a given source:
`w'(R) + (M + 1/R) w(R) = -(c/R) int_R^inf exp(-M(r-R)) F' sin(F)^2 / r dr`, with the tail form of `F`.

## Refinement, set A

| Level | E | T1 | N | I_a | I_b |
| --- | --- | --- | --- | --- | --- |
| 10 elements, R=36 | 26.75167523135 | 14.68083126029 | 1.000000000000 | 0.9190112839219 | 0.7013768838600 |
| 20 elements, R=36 | 26.75167528616 | 14.68128937744 | 1.000000000000 | 0.9191947754123 | 0.7016379709583 |
| 40 elements, R=36 | 26.75167528616 | 14.68128960390 | 1.000000000000 | 0.9191949116297 | 0.7016381283554 |
| 80 elements, R=36 | 26.75167528616 | 14.68128960350 | 1.000000000000 | 0.9191949115193 | 0.7016381282102 |
| R=12.2113, 56 elements | 26.75167528616 | 14.68128960350 | 1.000000000000 | 0.9191949115197 | 0.7016381282103 |
| R=20.9971, 68 elements | 26.75167528616 | 14.68128960350 | 1.000000000000 | 0.9191949115193 | 0.7016381282103 |
| R=36, 80 elements | 26.75167528616 | 14.68128960350 | 1.000000000000 | 0.9191949115193 | 0.7016381282102 |

## Refinement, set B

| Level | T1 in the box | T1 | E | N in the box | N | K |
| --- | --- | --- | --- | --- | --- | --- |
| 10 elements, R=36 | 15.83251404035 | 15.83254594790 | 25.48946501958 | 0.999999999996 | 1.000000000000 | 35.16103199051 |
| 20 elements, R=36 | 15.83324324285 | 15.83327516130 | 25.48946500371 | 0.999999999996 | 1.000000000000 | 35.16288272947 |
| 40 elements, R=36 | 15.83324383600 | 15.83327575446 | 25.48946500371 | 0.999999999996 | 1.000000000000 | 35.16288428467 |
| 80 elements, R=36 | 15.83324383553 | 15.83327575399 | 25.48946500371 | 0.999999999996 | 1.000000000000 | 35.16288428345 |
| R=12.2113, 56 elements | 15.83245792644 | 15.83327575400 | 25.48946500371 | 0.9999999973891 | 1.000000000000 | 35.16288428347 |
| R=20.9971, 68 elements | 15.83311488598 | 15.83327575399 | 25.48946500371 | 0.999999999899 | 1.000000000000 | 35.16288428346 |
| R=36, 80 elements | 15.83324383553 | 15.83327575399 | 25.48946500371 | 0.999999999996 | 1.000000000000 | 35.16288428345 |

All box levels use the finest mesh density, so the last mesh level and the last box level are the
same solution.

## Results

| Item | Set A | Set B | Control (set A) |
| --- | --- | --- | --- |
| E | 26.75167528616 | 25.48946500371 | 26.78980860237 |
| T1 | 14.68128960350 | 15.83327575399 | 14.08288463123 |
| T2 | 1.007654131173 | 0 | 0.9025676034110 |
| T3 | 7.741971328716 | 6.567645997568 | 8.378430417429 |
| T4 | 3.320760222769 | 3.088543252146 | 3.425925950290 |
| T5 | 22.12546310298 | 19.31237849943 | 23.60871273545 |
| N | 1.000000000000 | 1.000000000000 | 1.000000000000 |
| I_a | 0.9191949115193 | | |
| I_b | 0.7016381282102 | | |
| K | | 35.16288428345 | |
| V | -4e-12 | -1e-11 | -1.865620826834 |
| T5 - 2(T3+T4) | 6e-12 | 5e-12 | 2e-11 |

Also: `F'(0)` is -3.82949230391 (A) and -3.65691976293 (B); `w(0)` is 2.30531999233 (A) and
2.07989869708 (B); in B, `r^2 F -> 0.3442467107`. `F` falls steadily at the saved points in both sets.
The printed equations hold there to 1.1e-9 or better for `r > 0.01`. Nearer the origin, rounding
in the `1/r` terms grows, and `r^2` times the residual stays below 2.1e-10.

## The control

Criterion, saved in this file before the control was run:

> For a true stationary point, scaling `U(x) -> U(x/a)` at `a = 1` gives
> `V = T1 + 3*T2 - T3 - 3*T4 = 0`. A solver is called broken if `|V|/E > 1e-6`.
> If only the `F` equation carries `0.9*c`, its own scaling identity is
> `T1 + 3*T2 - 0.9*(T3 + 3*T4) = 0`, so I predict `V = -0.1*(T3 + 3*T4)`, far above the threshold.
> Two other quantities cannot show this fault: `N = 1` follows from the end values of `F` alone, and
> `T5 = 2*(T3 + T4)` follows from the `w` equation alone, which is not broken.

Outcome: it converged, with `V/E = -6.96e-2`, so it is detected as broken. `V = -1.865620826834`
against the predicted -1.86562082683. `N` and `T5 = 2(T3 + T4)` do not notice the fault, as predicted.
`E` moves by only 0.14 percent, so a plausible `E` is not evidence of a correct solver.

# Step two (after opening `solver/`)

I could not refute the other implementer's work. Every number and profile agrees with mine to about
1e-11 except `K`, which carries a small, explained error.

`compare.py` makes the comparison and `tails.py` one size check; both only print. Neither
`solver/solve.py` nor any part of it was run, because it writes `results.json` in the current directory.

## Differences, other minus mine

| Item | Set A | Set B | Control |
| --- | --- | --- | --- |
| E | -8.9e-14 | 3.7e-12 | -1.2e-12 |
| T1 | 4.4e-12 | 7.0e-12 | 8.1e-12 |
| T2 | 9.8e-13 | 0 | 1.8e-12 |
| T3 | -1.6e-12 | -7.8e-13 | -4.9e-13 |
| T4 | 1.6e-12 | 3.7e-13 | 3.6e-12 |
| T5 | -5.4e-12 | -3.7e-12 | -7.9e-12 |
| N | -2.0e-14 | -1.0e-13 | -2.0e-14 |
| I_a | 9.0e-13 | | |
| I_b | 3.9e-13 | | |
| K | | **-2.13e-7** | |

Largest absolute difference between the profiles over the 4001 points:

| Function | Set A | at r | Set B | at r |
| --- | --- | --- | --- | --- |
| F | 7.6e-13 | 0.426 | 4.3e-12 | 3.015 |
| dF | 3.0e-12 | 0.267 | 6.3e-12 | 0.726 |
| w | 5.3e-13 | 0.003 | 9.5e-13 | 3.015 |
| dw | 3.4e-12 | 0.290 | 7.9e-12 | 0.726 |
| s | 1.7e-13 | 3.604 | | |
| ds | 8.3e-13 | 0.709 | | |

Where the functions are tiny the relative difference is larger: up to 9.4e-8 in set A (at `r = 20`)
and 2.4e-8 in set B (`dw` near `r = 14.8`). I did not establish which side is less accurate there.

## The control results

| Item | Mine | Other |
| --- | --- | --- |
| E | 26.78980860237 | 26.78980860237 |
| T1 | 14.08288463123 | 14.08288463124 |
| T2 | 0.9025676034110 | 0.9025676034128 |
| T3 | 8.378430417429 | 8.378430417428 |
| T4 | 3.425925950290 | 3.425925950293 |
| T5 | 23.60871273545 | 23.60871273544 |
| N | 1.000000000000 | 0.99999999999998 |

Both call it broken, using the same scaling identity. The other verdict divides by `T1` (-0.1325),
mine by `E` (-0.0696); the violation is the same.

## Departures and errors in `solver/solve.py`

1. **Lines 264-279: `K` is a finite difference of `E` in `t`.** The Method section here forbids that.
   I cannot tell whether the other implementer was given the same rule. The reported value is the
   7-point formula at step 0.04, whose error falls as the sixth power of the step. On my own solution
   the same formula gives:

   | Step | Differenced `K` minus analytic `K` |
   | --- | --- |
   | 0.02 | -3.5e-9 |
   | 0.04 | -2.13e-7 |
   | 0.08 | -1.10e-5 |

   The step 0.04 error equals the whole gap between us. So 35.16288407 should be 35.16288428. It still
   meets the six-digit target for `K`, but its mesh and box tables settle on the shifted value and
   cannot reveal the error.
2. **Lines 239-241 and 295: the better `K` is computed but not reported.** `K_real` is an analytic
   second derivative, equivalent to my formula. The code only logs it, to `levels.txt`, which is not in
   `solver/`. The task says to report both numbers if two routes disagree; `results.json` does not.
3. **Line 231: the outside part of `T5` in set B is formally wrong.** `T5 = 2(T3 + T4)` holds over all
   space, but over the outside region alone it needs a surface term `4 pi R^2 w w'` at the edge. At
   `R = 12` that term is about 1.6e-17, so no reported digit changes.
4. **Lines 9 and 165: `solve_bvp` collocation.** Barred for me, and stated by the task to be the
   other implementer's route. Not a fault.

Checked by reading, with no error found: the regularized equations and their values at the origin
(65-114), the edge conditions (116-139), the tail series (30-61), the prefactors (193-202), the other
outside parts (208-230), and the control, which changes `c` in the `F` equation only (105, 384).

# What did not go as expected

- My first command, which would have written `solve.py` and `REPORT.md` from the shell and run the
  solver, was refused by the permission system. I created the files with the file-writing tool instead
  and ran the solver as a separate command.
- A command to hash the step-one files was also refused, so there are no checksums. File times show
  `solve.py`, `results.json` and `profiles.json` last written by 15:35:21, before `solver/` was
  opened at 15:35:51 or just after. They have not been changed since.
- Step two found no error in my step-one files. The size of the parts I left out at the smallest box
  was checked afterwards: at most 5e-18.
- `compare.py`, `tails.py` and `__pycache__/` are extra to the requested file list.
