# REPORT

## 1. Equations and their check

With `U = exp(i F xhat.tau)`, `check_equations.py` (sympy, working from the 2 by 2 matrices) gives

```text
n             = - F' sin(F)^2 / (2 pi^2 r^2)           as printed, sign included
(1/4) sum Tr  = F'^2 / 2 + sin(F)^2 / r^2
(1/2) Tr(1-U) = 1 - cos F
```

Varying the resulting radial functional in `F` and in `w` reproduces both printed equations with
zero remainder, and `(-lap + M^2) w = g n` is the printed `w` equation. **No discrepancy found.**
The equation for `s` is a definition in the task and was used as printed.

So, with `c = g / (2 pi^2)`:

```text
T1 = 2 pi int (r^2 F'^2 + 2 sin^2 F) dr      T2 = 4 pi m^2 int r^2 (1 - cos F) dr
T3 = 2 pi int r^2 w'^2 dr                    T4 = 2 pi M^2 int r^2 w^2 dr
T5 = -4 pi c int w F' sin^2 F dr             N  = -(2/pi) int F' sin^2 F dr
```

## 2. Method

* `scipy.integrate.solve_bvp` (4th-order collocation) on `[0, R]`, with no inner cutoff. The unknowns
  are regular at `r = 0`: `F = pi exp(-r^2) + r p`, `F'`, `w`, `w'`, and in set A `s/r^2`, `s'/r`.
  The `1/r` terms go to the solver's singular matrix `S`.
* The base mesh is refined adaptively (tolerance 1e-5) from a mesh that has nodes at 12, 18, 24, 36.
  Every interval is then halved four times, with a new solve each time. No nodes are added in those
  solves, so each mesh is exactly twice as fine as the one before.
* The box runs use the finest mesh cut at `R`, so all boxes have the same mesh density.
* Integrals: 6-point Gauss on every mesh interval.
* `K`: for the carried field, `T1(t) = (T1/3)(1 + e^(2t) + e^(-2t))` and `T2 = 0`. The map has unit
  determinant, so `n` is carried unchanged. `w` is solved again exactly in Fourier space, where its
  equation is algebraic, and `T3(t), T4(t), T5(t)` are integrated over `|q|` (0 to 60) and angles
  (24 x 16). `E(t)` is taken at `t = 0, +-h, +-2h, +-3h` with the 6th-order second-difference formula.
  `h = 0.04` was fixed in advance as the reported step.

## 3. The part outside the box

**Set B.** Beyond the edge `F` obeys `F'' + 2F'/r = sin(2F)/r^2`; the `w'` term there is of order
`r^-16`. Its decaying solution is a series in `u = A/r^2`: `F = u - u^3/21 + ...`, taken to `u^11`,
with coefficients from the recursion in `outer_series()`.

* Edge condition: `F'(R) = -(2/R) u dF/du`, with `u` found from `F(R)`. For `w`, the forced part
  (`~ r^-9`) is separated and the remainder obeys the `e^(-Mr)/r` condition.
* `A` follows from that box's own `F(R)`, and the outside part of `T1` is the integral of the same
  series over `r > R` (leading term `4 pi A^2 / R^3`). No extrapolation across boxes is used.
* The outside part of `N` is exact: `(2/pi)(F/2 - sin(2F)/4)` at the edge. The outside parts of
  `T3, T4, T5` use `w ~ r^-9` and are below 1e-13.
* `K` uses the corrected `T1`. The outside part of `n` is left out of the Fourier integral, where it
  matters only through the product `w n` beyond the edge, which is negligible.

| Box R | T1, box integral only | outside part | T1, infinite space | A |
| --- | --- | --- | --- | --- |
| 12 | 15.8324139562214 | 0.0008617977779 | 15.8332757539993 | 0.3442467107 |
| 18 | 15.8330204063422 | 0.0002553476571 | 15.8332757539993 | 0.3442467108 |
| 24 | 15.8331680291946 | 0.0001077248047 | 15.8332757539993 | 0.3442467108 |
| 36 | 15.8332438355373 | 0.0000319184620 | 15.8332757539993 | 0.3442467108 |

| Mesh nodes (R = 36) | T1, box integral only | T1, infinite space |
| --- | --- | --- |
| 523 | 15.8332438267465 | 15.8332757452155 |
| 1045 | 15.8332438349904 | 15.8332757534528 |
| 2089 | 15.8332438355051 | 15.8332757539671 |
| 4177 | 15.8332438355373 | 15.8332757539993 |

**Set A.** The edge conditions are the exact free forms `F ~ e^(-r)(1/r + 1/r^2)`, `w ~ e^(-Mr)/r`,
`s ~ e^(-Mr)(1 + 1/(Mr))`, and the integrals of those forms beyond `R` are added. They are visible only
at `R = 12`, where they add 1.6e-11 to `T1`, 1.3e-11 to `T2` and 1.8e-11 to `I_a`.

## 4. Control criterion (written before any solver run, including the control)

Items 1 and 2 contain two exact relations and one topological number.

* R1 (equation for `w` alone): multiplying `(-lap + M^2) w = g n` by `w` and integrating gives
  `T5 = 2 (T3 + T4)`.
* R2 (both equations): `U(x) -> U(x/lambda)` with `w` solved again must leave `E` stationary at
  `lambda = 1`, which gives `T1 + 3 T2 - T3 - 3 T4 = 0`.
* `N = 1` follows from `F(0) = pi`, `F(inf) = 0` alone.

Decision rule, fixed now: a solver is called broken if `|T1 + 3 T2 - T3 - 3 T4| / T1 > 1e-6`,
or `|T5 - 2 (T3 + T4)| / T5 > 1e-6`, or `|N - 1| > 1e-6`.

Prediction: the control changes only the `F` equation, so `N = 1` and R1 must still hold and
**cannot** reveal it. Only R2 can. The broken `F` equation is the stationarity condition of
`T1 + T2 + (9/10)(T5 - T3 - T4)`, so the control should give
`T1 + 3 T2 - T3 - 3 T4 = -(1/10)(T3 + 3 T4)`, far above the threshold. The value of `E` by itself
shows nothing unless the correct one is known.

(The text of this section has not been changed since; the sections around it were added afterwards.)

## 5. Refinement

Every entry is the infinite-space number from that level alone.

Set A, meshes at R = 36:

| Nodes | E | T1 | N | I_a | I_b |
| --- | --- | --- | --- | --- | --- |
| 685 | 26.7516752857188 | 14.6812896024631 | 0.9999999999234 | 0.9191949109407 | 0.7016381282827 |
| 1369 | 26.7516752861371 | 14.6812896034407 | 0.9999999999952 | 0.9191949114841 | 0.7016381282151 |
| 2737 | 26.7516752861632 | 14.6812896035017 | 0.9999999999997 | 0.9191949115181 | 0.7016381282109 |
| 5473 | 26.7516752861648 | 14.6812896035055 | 1.0000000000000 | 0.9191949115202 | 0.7016381282106 |

Set A, boxes at the finest density. All four boxes give the same 13 decimals:

| R | E | T1 | N | I_a | I_b |
| --- | --- | --- | --- | --- | --- |
| 12, 18, 24, 36 | 26.7516752861648 | 14.6812896035055 | 1.0000000000000 | 0.9191949115202 | 0.7016381282106 |

Set B, meshes at R = 36:

| Nodes | E | T1 | N | K |
| --- | --- | --- | --- | --- |
| 523 | 25.4894650189683 | 15.8332757452155 | 0.9999999995762 | 35.1628840345786 |
| 1045 | 25.4894650046664 | 15.8332757534528 | 0.9999999999735 | 35.1628840682228 |
| 2089 | 25.4894650037706 | 15.8332757539671 | 0.9999999999983 | 35.1628840703277 |
| 4177 | 25.4894650037146 | 15.8332757539993 | 0.9999999999999 | 35.1628840704876 |

Set B, boxes at the finest density:

| R | E | T1 | N | K |
| --- | --- | --- | --- | --- |
| 12 | 25.4894650037145 | 15.8332757539993 | 0.9999999999999 | 35.1628840704610 |
| 18 | 25.4894650037146 | 15.8332757539993 | 0.9999999999999 | 35.1628840704610 |
| 24 | 25.4894650037145 | 15.8332757539993 | 0.9999999999999 | 35.1628840704876 |
| 36 | 25.4894650037146 | 15.8332757539993 | 0.9999999999999 | 35.1628840704876 |

Mesh differences fall by about 16 per halving, as a 4th-order method should. Each box row is a separate
solve. The last two meshes agree to at least 11 significant digits in `E` in both sets.

## 6. Results

| | Set A | Set B | Control |
| --- | --- | --- | --- |
| E | 26.7516752862 | 25.4894650037 | 26.7898086024 |
| T1 | 14.6812896035 | 15.8332757540 | 14.0828846312 |
| T2 | 1.0076541312 | 0 (m = 0) | 0.9025676034 |
| T3 | 7.7419713287 | 6.5676459976 | 8.3784304174 |
| T4 | 3.3207602228 | 3.0885432521 | 3.4259259503 |
| T5 | 22.1254631030 | 19.3123784994 | 23.6087127354 |
| N | 1.0000000000 | 1.0000000000 | 1.0000000000 |
| I_a | 0.9191949115 | | |
| I_b | 0.7016381282 | | |
| K | | 35.162884 | |

`results.json` prints more digits than are settled: rely on about 11 for everything except `K`, and
on 8 for `K`.

### Independent checks

| Check | Set A | Set B | Control |
| --- | --- | --- | --- |
| `(T1 + 3 T2 - T3 - 3 T4) / T1` | -4e-15 | -4e-13 | **-0.1325** |
| `(T5 - 2(T3 + T4)) / T5` | 3e-14 | 1e-13 | 4e-14 |

* `I_b` recomputed as `-(8 pi/3) c int s F' sin^2 F dr` (its equation times `s`): 0.7016381282106, equal.
* `E` of set B at `t = 0` through the Fourier route: 25.4894650037129, against 25.4894650037146.
* `K` against the step: 35.1628733201 (h = 0.08), 35.1628840705 (h = 0.04), 35.1628842801 (h = 0.02).
  The differences shrink by about 51 to 64 per halving, which is the 6th-order truncation error.
* `K` by a second route with no `t` step and no Fourier integral. Expanding to second order gives
  `K = (8/3) T1 - (8/3) T3 + (16/15) int (lap w)(lap u) d^3x`, with `(-lap + M^2) u = w` solved in the
  same boundary value problem. It gives 35.1628842835. This differs from the reported `h = 0.04` value
  by 2.1e-7 (6e-9 relative), the truncation error of that step, and from the `h = 0.02` value by 3e-9.
  The routes agree.
* The saved profiles, differentiated numerically from `profiles.json` alone (`check_outputs.py`),
  satisfy the printed equations with residual at most 3.4e-9 for `r > 0.05`. The solver's own derivative
  gives at most 1.6e-8 for `r > 0.01`. Nearer the origin the printed form divides rounding error by
  `r^2`, so it was not tested there. `F` falls steadily at all saved points.

### Control

It converged. By the rule fixed in section 4 it is **broken, detected**: R2 is -0.1324743386, equal to the
value predicted for this defect, `-(1/10)(T3 + 3 T4)/T1`, to all printed digits. As predicted, `N` and
R1 do not see it. Its `E` differs from the correct one by only 0.14 percent and looks unremarkable.

## 7. Not as expected, and limits

* Nothing in the results contradicted the task's equations.
* One starting guess was used per set, and it converged directly. No search was made for other solutions
  of the same equations, nor was stability tested beyond `K`.
* Two shell commands were refused by the session's permission system. One would have created
  `check_equations.py` from the shell and deleted `ver.py`; the file was then made with the editor tool.
  The other would have copied the first run's outputs for a byte comparison. Instead `solve.py` was
  simply run twice (an unused helper function was removed in between), and the printed logs, to 13
  decimals, are the same. The scratch file `ver.py` (prints versions) is therefore still here.
