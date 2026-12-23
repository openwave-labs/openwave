# M13.3 maintainer review: the P282 soliton evolved by a second route, and the radial control read twice

> Task: [M13.3](../tasks/m13_3_task_details.md). The author's record is the
> [method note](m13_3_method_note.md). This note is the maintainers' side: the gates
> recomputed from the raw samples, a second evolution written from the equations, where the
> registered audit conflict comes from, and the decision on the particle stability row,
> made at the merge of [#831](https://github.com/openwave-labs/openwave/pull/831) on
> 2026-12-23.
>
> **Verdict.** Every number recomputed agrees, and the soliton persists by a second route too.
> The registered verdict stays AUDIT CONFLICT, UNRESOLVED, as the author scored it. The conflict
> comes from how the charge of the radial control was read. Our own
> radial field, read as the 3D runs are, meets the event rule on time. The row is decided on its own test, and stays at ✅, now on
> `v0.2.1`.
>
> **Scope**: a classical $`B = 1`$ soliton of the pinned $`\pi + E_4 + \omega`$ action in flat
> space, at the one parameter set of `P282`, over $`t \le 18`$ on spacings $`0.0625`$ and
> $`0.0417`$; it licenses "this state persists in free evolution there" and does not license
> persistence of the full five-dimensional tower, on the wall, or with quantum corrections, a
> particle identification, or any other row.

## 1. Where the audit conflict comes from

G6 (b) asks the radial run of `C0` for the event rule of G5, before $`t = 5`$. The author's radial
audit reads its own radial quantities, and with those no branch of the rule fires:

| Branch of G5 | In 3D | In the radial audit |
| --- | --- | --- |
| Degree falls from 1 to 0 | fires at $`t = 0.30`$ | not defined there |
| $`B(t) \lt 0.85\, B(0)`$ | fires at $`t = 0.30`$ | $`B`$ is a telescoping sum, fixed by $`F(0) = \pi`$ and $`F(R) = 0`$: it is 1 at every step, whatever the field does |
| $`r_{\mathrm{rms},B^+}`$ and $`r_{\mathrm{rms},E}`$ both below $`0.70\, r_0`$ | does not fire before the unwinding | the energy radius starts at $`1.50\, r_0`$ and its lowest sample is $`1.347\, r_0`$ |

**The collapse is there.** We evolved `C0` in $`1+1`$ dimensions with our own solver, on
four spacings:

| Spacing | $`r_{\mathrm{rms},B^+}`$ passes $`0.70\, r_0`$ at | At $`t = 0.24`$ | Core inside two cells at | Lowest $`r_{\mathrm{rms},E}`$ |
| --- | --- | --- | --- | --- |
| $`0.005`$ | $`0.1496`$ | $`0.2347\, r_0`$ | $`t = 0.25`$ | $`1.28\, r_0`$ |
| $`0.0025`$ | $`0.1496`$ | $`0.2347\, r_0`$ | $`t = 0.25`$ | $`1.28\, r_0`$ |
| $`0.00125`$ | $`0.1496`$ | $`0.2347\, r_0`$ | $`t = 0.25`$ | $`1.29\, r_0`$ |
| $`0.000625`$ | $`0.1496`$ | $`0.2347\, r_0`$ | $`t = 0.25`$ | $`1.29\, r_0`$ |

The two coarser runs go to $`t = 5`$ and the two finer ones to $`t = 0.5`$; the lowest energy radius
falls near $`t = 0.25`$ in all four. The core shrinks at a rate that does not depend on the grid, and
at $`t = 0.25`$ it has reached the grid spacing on every one of them. Outside the innermost cells the field has then unwound, as in
3D. Only the pinned value at the origin keeps the sum at 1.

**The plan's own estimator sees it.** G6 applies "the same common offline estimator" to the
fields of both solvers. We put our radial field on the grids of `R1` and `R2` and read it like a 3D
run, with the charge as $`h^3 \sum B^0`$ from fourth-order derivatives, and the degree:

| Grid | $`B`$ at $`t = 0.15`$, radial field | $`B`$ at $`t = 0.15`$, the author's 3D run | $`B \lt 0.85\, B(0)`$ from | Degree 0 from |
| --- | --- | --- | --- | --- |
| `R1`, $`64^3`$ | $`0.890`$ | $`0.888`$ | $`t = 0.20`$ | $`t = 0.20`$ |
| `R2`, $`96^3`$ | $`0.971`$ | $`0.971`$ | $`t = 0.20`$ | $`t = 0.25`$ |

Read this way the control meets G6 (b), well before $`t = 5`$, and it follows the 3D runs. So the
conflict is between two ways to read one collapse, not between two solvers.

**What this does and does not change.** It is our field, read after the outcome was known, so it
does not rename the verdict. The author can settle that: read the radial audit's own `C0` field with
`evaluate_common_observables` on the grids of `R1` and `R2`, and log the outcome in a dated row.
The plan names the common estimator for both solvers. It does not say how a radial field gets onto
it, and it adds that the radial audit cannot audit the degree; the charge alone meets the rule. The
maintainers approved the plan ([#830](https://github.com/openwave-labs/openwave/pull/830)) without seeing
that gap. The author scored what the audit had measured and adjusted nothing after the fact.

**For a later plan**: each branch of a pass condition is checked before the freeze on the solver and
the estimator that have to meet it.

## 2. The second evolution

The field equations of [§ 2 of the task page](../tasks/m13_3_task_details.md), solved differently
from both of the author's 3D solvers:

| Piece | The author's two solvers | Here |
| --- | --- | --- |
| Space derivatives | fourth order, the same stencils in both | sixth order |
| $`\Phi \cdot \partial_i \Phi = 0`$ | broken by the stencil, repaired by the multiplier $`\mu`$ | every gradient projected on the tangent space, $`\mu = 0`$ |
| Vector field | $`(\omega_0, \boldsymbol{\omega}, \mathbf{E}_\omega)`$ or $`(\omega_0, \boldsymbol{\omega}, \dot{\boldsymbol{\omega}})`$ | all four components second order in time, from $`\partial_\mu \omega^\mu = 0`$ |
| Kick | `A3`, $`0.5\%`$ of the mass as kinetic energy | our own `LOP`, $`1\%`$, no mirror symmetry, no net motion |

The two solvers of the author share their space derivatives, so their agreement to
$`4 \times 10^{-7}`$ checks the time stepping, the vector equation and the algebra, and not the
error of the grid. The grid error is what G3 reads, $`0.9\%`$ in the radius between `R1` and `R2`.

Stored in [`m13_3_maintainer_recompute.json`](../data/m13_3_maintainer_recompute.json), with the
commands in the [receipt](../data/m13_3_maintainer_receipt.json) and the code in
[`m13_3_maintainer_recompute.py`](../scripts/m13_3_maintainer_recompute.py).

| Case | Grid, box | To | Degree | Late mean $`r_{\mathrm{rms},B^+} / r_0`$ | Axis ratio, first and last |
| --- | --- | --- | --- | --- | --- |
| LOP | $`64^3`$, 4 | 18 | 1 throughout | 0.9994 | 1.132, 1.000 |
| LOP | $`96^3`$, 4 | 18 | 1 throughout | 1.0008 | 1.132, 1.000 |
| LOP, both stabilizers off | $`64^3`$, 4 | 1.2 | 1, then 0 at $`t = 0.20`$ | none | none |
| LOP, both stabilizers off | $`96^3`$, 4 | 1.2 | 1, then 0 at $`t = 0.25`$ | none | none |

- The radius stays between $`0.978`$ and $`1.018`$ of $`r_0`$ on $`96^3`$, with at least
  $`98.3\%`$ of the charge inside $`2\, r_0`$ and $`\kappa_4 \lvert v \rvert^2`$ below $`0.061`$. The shape relaxes back to round.
- The author's late means are $`0.9896`$ on $`64^3`$ and $`0.9983`$ on $`96^3`$ (`A3`). Ours, from
  another kick and with sixth-order derivatives, differ from 1 by $`0.0006`$ and $`0.0008`$.
- Our own solution of the static equations gives the mass $`14.55951`$ and the radius
  $`0.227905`$, the author's to six digits.
- This scheme does not conserve the lattice energy exactly: with the absorbing layer off, it moves by up
  to $`0.017\%`$ over $`t = 2`$. The author's ledger, at $`1 \times 10^{-7}`$, is the one to quote for conservation.

## 3. The author's record, checked

- G1 to G5 and `A_C1` recomputed from the 803 raw samples by our own reader, and G6 from the
  audits' own series: every outcome is the one reported, and every value of the shipped summary
  equals the raw file's.
- The solver is the one pinned before the launch, unchanged. The audit solvers, the radial
  solver and the magnetic-force test were read in full as text, and that test calls the solver's own
  `compute_rhs`. The hashes of the ten pinned files equal the ones in the summary JSON.
- None of the author's scripts was run, the replay included.
- On the grid of `R2` the pure-Skyrme run `R2_C1_desc` also meets the G5 rule, by charge loss at
  $`t = 0.45`$. The hyperbolicity limit is already crossed at that sample
  ($`\kappa_4 \lvert v \rvert^2 = 3.75`$), so this is the loss of resolution that the note describes. The rule
  separates collapse from resettling where the core is resolved: on the fine grid and in the
  radial run.
- The $`0.0082\, r_0`$ quoted for the radial `C0` at $`t = 9`$ is $`0.37`$ of that run's spacing. It
  says "at the grid", not a size.
- The box shift of $`0.05\%`$ over $`t \in [3.5, 5]`$ is between the means of that window. Sample
  by sample the largest difference there is $`0.16\%`$.
- The replay reads the G6 values, the time-step test and the unit tests from the shipped summary,
  also with `--full-json`.

## 4. The decision on the row

[The bar](../../../../../MODELS.md#summary-status) is the one quoted in the
[M13.2 review](m13_2_maintainer_review.md#4-the-decision-on-the-row), and the row's test is "the
particle state persists in free evolution".

**The test is met on `v0.2.1`.** The soliton persists from four starts by the author and one of ours, on two
grids and in two boxes, and the same solver without its two stabilizers collapses.

**Does the registered verdict hold the row down?** What missed is one reading of the
collapse control. It says nothing about the soliton, and § 1 shows where it comes from. M13.2 was decided in
the same way: its G6 did not pass as written either, no registered verdict fitted, and the mark
rests on G1 to G5 and on the maintainers' own evolution. The marked cells of the other columns on this row
cite no radial control.

**The reasons for ⚠️ weighed in the M13.2 review, read again for `v0.2.1`:**

| Reason | On `v0.2.1` |
| --- | --- |
| Supplied parameters | No longer a toy set: the couplings follow from meson data, the five-dimensional action and one supplied cutoff. There is one parameter set, so the persistence at two other couplings that M13.2 found was not tested here. A supplied setting is a caveat on M5's validated cell as well |
| Derrick stability among the criteria that selected the action | Carries over for the vector-field route ([`P264`](https://github.com/vantasnerdan/emergence/blob/e627fb68cca78b54fb0bf9f22cd6f3396c600804/proposals/P264-stage3-nonlinear-condensed-matter/attempts/0001/derivation.md)). The Skyrme term comes with the five-dimensional action, and the truncation that keeps these terms is supplied. The comparison with M10's cell in the M13.2 review applies unchanged |
| Not an electron | Unchanged |
| One finite window, a prepared start | Unchanged: $`t = 18`$, 79 times the radius |

None of them is new to this row: the M13.2 review set each one beside the cells that carry a mark.

**The timing, for the record.** The run started before the plan's review was done, and the gate wording was
amended after the author had read the four `R1` lines. The wording came from the maintainers, who
did not know of the run. Both are in the task page's Deviations Log.

**What would move the cell down.** A run of the pinned action, resolved in spacing and box, in
which a kick of this size disperses, collapses or unwinds the soliton.

## 5. Not checked

Other parameter sets and other cutoffs, windows beyond $`t = 18`$ in three dimensions, larger
kicks, rotation, quantum corrections, the full five-dimensional tower, and the soliton on the wall.
The fields behind the time-step test are not saved, so its field difference was read and not
recomputed.
