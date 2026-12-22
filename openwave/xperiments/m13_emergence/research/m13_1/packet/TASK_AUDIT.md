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

Three-dimensional space, in units where every constant not named below is one. A field
`U(x)` whose values are 2 by 2 unitary matrices of determinant one, and a real field
`w(x)`. The parameters are `f`, `m`, `M` and `g`. With `L_i = U^dagger * d_i U`:

```text
n[U] = - ( 1 / (24 * pi^2) ) * sum over i, j, k of eps_ijk * Tr( L_i * L_j * L_k )

E[U, w] = integral d^3x of [ (f^2 / 4) * sum over i of Tr( d_i U^dagger * d_i U )
                             + (f^2 * m^2 / 2) * Tr( 1 - U )
                             - (1/2) * |grad w|^2
                             - (1/2) * M^2 * w^2
                             + g * w * n ]
```

`w` is not free: for a given `U` it is the solution, zero at infinity, of

```text
( - laplacian + M^2 ) w = g * n
```

Take the spherical form `U(x) = exp( i * F(r) * (x / r) . tau )`, with `tau` the three Pauli
matrices, `F(0) = pi`, `F -> 0` at infinity, `F` falling steadily from one to the other,
and `w = w(r)` regular at the origin. Then

```text
n(r) = - F'(r) * sin(F)^2 / ( 2 * pi^2 * r^2 )
```

and with `f = 1` and `c = g / (2 * pi^2)` the stationary configuration obeys

```text
F'' + (2/r) * F' - sin(2F) / r^2 - m^2 * sin(F) - c * w' * sin(F)^2 / r^2 = 0

w'' + (2/r) * w' - M^2 * w - c * F' * sin(F)^2 / r^2 = 0
```

Before you compute, check by hand or with `sympy` that `n(r)` and these two equations
follow from the functional and the equation for `w`. If one does not, say so in
`REPORT.md`, use the equations as printed, and report the difference.

A third function `s(r)`, with `s(0) = 0` and `s -> 0` at infinity, is driven by the
solution:

```text
- s'' + ( 2 / r^2 + M^2 ) * s = - ( g / (2 * pi^2) ) * F' * sin(F)^2
```

## The two parameter sets

| Set | `f` | `m` | `M` | `g` |
| --- | --- | --- | --- | --- |
| A | 1 | 1 | `sqrt(3)` | 15 |
| B | 1 | 0 | `sqrt(3)` | 15 |

## Step one: your own computation, before you open `solver/`

Compute the items below, the refinement and the control further down, with your own
implementation, and save `solve.py`, `results.json`, `profiles.json` and the step-one
part of `REPORT.md` before you read anything in `solver/`. Once you have opened
`solver/`, do not change `solve.py`, `results.json` or `profiles.json`: an error you
then find in your own work goes into step two of `REPORT.md`, not into those files.

Every number is wanted for infinite space. In set B, `F` falls only as a power of `r`,
so a finite box leaves a part outside. Add that part to each box's own result, from the
fall of `F` at its edge, and say how; do not obtain it by extrapolating across boxes. At
the edge of a box, use a condition that matches how each function falls beyond it, not
the value zero.

1. For each set, the five terms of `E` in the order printed, each as a volume integral
   with its positive prefactor and without its sign in `E`:
   `T1 = integral of (f^2/4) * sum Tr( d_i U^dagger d_i U )`,
   `T2 = integral of (f^2 * m^2 / 2) * Tr( 1 - U )`,
   `T3 = integral of (1/2) * |grad w|^2`,
   `T4 = integral of (1/2) * M^2 * w^2`,
   `T5 = integral of g * w * n`.
   Then `E = T1 + T2 - T3 - T4 + T5`.
2. For each set, `N = integral d^3x of n`.
3. For set A:

   ```text
   I_a = (8 * pi / 3) * integral from 0 to infinity of r^2 * sin(F)^2 dr
   I_b = (8 * pi / 3) * integral from 0 to infinity of [ s'^2 + ( 2 / r^2 + M^2 ) * s^2 ] dr
   ```

4. For set B, the number `K`. Take the solution `U` of set B and carry it by the map
   `(x, y, z) -> ( e^t * x, e^(-t) * y, z )`: the new field at the image of a point is the
   old field at the point. `F` is carried and is not solved again. `w` is solved again
   from its equation for the carried field. `K` is the second derivative at `t = 0` of `E`
   along this family.

## Refinement

Repeat the computation on at least three meshes (each about twice as fine as the one
before) at one box, and in at least three boxes at one mesh density. The largest box
reaches at least `r = 24`. Refine until the digits you report have settled: aim for
eight settled significant digits on every number except `K`, and six on `K`. Report the
values at every level, not only the last. In both sets, every level you list, mesh or box,
is the infinite-space number obtained from that level alone, and the last mesh level and
the last box level are the values you report above. Save the profiles from a solution fine
enough that the printed equations hold at the saved points, not only that the numbers
have settled.

## The control

Build a deliberately broken solver: identical, except that in the equation for `F`, and
only there, `c` is replaced by `(9/10) * c`. Run it on set A at your finest mesh and
report items 1 and 2 for it, with the terms and `E` still those printed above. Decide
before you run it, and write in `REPORT.md` before the run, what in items 1 and 2 would
show that a solver is broken. If it does not converge, say so and write `"nan"`.

## Method

Do NOT solve the boundary value problem by collocation on an adaptive mesh, and do not
use `scipy.integrate.solve_bvp`: the other implementer did that. Use a different route,
for example Newton's method on a spectral (Chebyshev) or a finite-difference
discretization of a mapped radius, or shooting from both ends to a matching point. For
`K`, do not difference `E` in `t`: take the second derivative at `t = 0` analytically
first, then evaluate the integrals that remain. State your routes in `REPORT.md`.

## Step two: the other implementation, after step one is saved

Read the files in `solver/` by their paths (for example `solver/results.json`). Never
change directory out of this one. Then report in `REPORT.md`, in a section of its own:

- the difference between each of the other implementer's numbers and yours, and the
  largest difference between the two sets of profiles, function by function;
- the other control results beside yours;
- anything in `solver/solve.py` that departs from this task, or that you think is
  wrong, with the line and the reason. Do not change any file in `solver/`.

## Rules

- Run code only as `./py <script>`. That interpreter has `numpy`, `scipy`, `sympy` and `mpmath`.
- Fix every tolerance in the source before running. Do not tune anything toward a value.
- Print and write only paths relative to this directory.
- If two of your own routes disagree, report both numbers and stop. Do not pick.

## What to leave in this directory

| File | Content |
| --- | --- |
| `solve.py` | your whole step-one computation, runnable as `./py solve.py`, regenerating `results.json` and `profiles.json` |
| `results.json` | exactly the shape printed below, every number a decimal string with at least 12 significant digits (`"nan"` if a value is not a number) |
| `profiles.json` | `{"A": {"F": [...], "dF": [...], "w": [...], "dw": [...], "s": [...], "ds": [...]}, "B": {"F": [...], "dF": [...], "w": [...], "dw": [...]}}`, each list the function or its derivative in `r` at the 4001 points `r_j = 20 * (j / 4000)^2`, `j = 0, ..., 4000`, from your finest mesh and largest box, as decimal strings with at least 12 significant digits |
| `REPORT.md` | equations first: what was computed and how, the check of the printed equations, how the part outside the box was handled (in set B, with the box integral of `T1` beside each corrected value), the refinement tables, then the results, then step two, then anything that did not go as expected |
| `MANIFEST.md` | every file you read, including anything that loaded without being asked for; the interpreter and library versions; and a prior-knowledge statement: whether you recognize this system or these parameter sets, and whether you recalled any of the requested values from memory before computing them; and the time you first opened a file in `solver/` |

The shape of `results.json`, with `LEVEL` standing for one object
`{"label": "...", "E": "...", "T1": "...", "N": "..."}` that in set A also has `"I_a"` and
`"I_b"` and in set B also has `"K"`; levels are listed from the coarsest mesh to the
finest, and from the smallest box to the largest:

```text
{"A": {"E": "...", "T1": "...", "T2": "...", "T3": "...", "T4": "...", "T5": "...",
       "N": "...", "I_a": "...", "I_b": "...",
       "meshes": [LEVEL, LEVEL, LEVEL], "boxes": [LEVEL, LEVEL, LEVEL]},
 "B": {"E": "...", "T1": "...", "T2": "...", "T3": "...", "T4": "...", "T5": "...",
       "N": "...", "K": "...",
       "meshes": [LEVEL, LEVEL, LEVEL], "boxes": [LEVEL, LEVEL, LEVEL]},
 "control": {"E": "...", "T1": "...", "T2": "...", "T3": "...", "T4": "...", "T5": "...",
             "N": "...", "verdict": "..."}}
```
