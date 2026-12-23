# M13.2 maintainer review: the free evolution recomputed, row 4 at validated

> Task: [M13.2](../tasks/m13_2_task_details.md). The author's record is the
> [method note](m13_2_method_note.md). This note is the maintainers' side: the gates
> recomputed from the raw samples, a second evolution written from the equations, and the
> decision on the particle stability row, made at the merge of
> [#827](https://github.com/openwave-labs/openwave/pull/827) on 2026-12-23.
>
> **Verdict.** Every number checked agrees. The soliton persists by a second route too,
> after a kick with no mirror symmetry. The row moves to ✅, with its caveats in the cell.
>
> **Scope**: a classical $B = 1$ soliton of the pinned Adkins-Nappi action in flat space, at
> the toy set $(1, 1, \sqrt{3}, 15)$, over $t \le 30$ on spacings $0.125$ and $0.0833$ and
> boxes $8$ and $12$; it licenses "this state persists in free evolution there" and does not
> license persistence at measured ratios, on the wall, or with quantum corrections, a
> particle identification, or any other row.

## 1. The second evolution

The same field equations as [§ 2 of the task page](../tasks/m13_2_task_details.md), solved
differently. With $\partial_\mu \omega^\mu = 0$ all four components of the vector field
obey a second-order equation, with $J = (B^0, \mathbf{B})$:

```math
\partial_t^2 \omega_\mu = \nabla^2 \omega_\mu - m_V^2 \omega_\mu + g_\omega J_\mu - \gamma \, \partial_t \omega_\mu
```

$\Phi$ moves along great circles of $S^3$ in a kick-drift-kick step of second order. The
charge is read twice: as $h^3 \sum B^0$, and as the degree of the map, the signed count of
grid tetrahedra whose image contains a fixed point of $S^3$, at three points. The degree is
an integer and has no derivative in it.

The start `LOP` breaks every mirror symmetry of the grid: a center off the symmetry point,
oblique shears and graded squeezes of a few percent (axis ratio $1.11$), and a lopsided
velocity. The author's arms A0, A1 and A2 keep the three mirror planes, so they do not
kick a translation, a rotation or an odd-parity mode.

| Object | Function in [`m13_2_maintainer_recompute.py`](../scripts/m13_2_maintainer_recompute.py) |
| --- | --- |
| The static profile | `static_profile` |
| $B^\mu$, the force on $\Phi$, the vector equation | `forces` |
| The great-circle step | `drift` |
| The degree | `degree` |
| The starts, the step loop | `start_field`, `evolve` |

## 2. Results

Stored in [`m13_2_maintainer_recompute.json`](../data/m13_2_maintainer_recompute.json), with
the commands in the [receipt](../data/m13_2_maintainer_receipt.json).

| Case | Grid, box | To | Degree | Late mean radius | Axis ratio, first and last |
| --- | --- | --- | --- | --- | --- |
| A0 | $64^3$, 8 | 30 | 1 throughout | 0.4020 | 1.000, 1.000 |
| LOP | $64^3$, 8 | 30 | 1 throughout | 0.4020 | 1.111, 1.001 |
| LOP | $96^3$, 8 | 30 | 1 throughout | 0.4051 | 1.112, 1.002 |
| LOP | $96^3$, 12 | 30 | 1 throughout | 0.4020 | 1.111, 1.000 |
| LOP, $g_\omega = 10$ | $64^3$, 8 | 15 | 1 throughout | 0.2824 | 1.113, 1.000 |
| LOP, $g_\omega = 25$ | $64^3$, 8 | 15 | 1 throughout | 0.5803 | 1.107, 1.005 |
| LOP, $g_\omega = 0$ | $64^3$ and $96^3$, 8 | 1.5 | 1 to $t = 0.3$, 0 at $t = 0.4$ | none | none |

- The radius is $0.4058$ in the continuum. The author's late means are $0.4031$ on $64^3$
  and $0.4053$ on $96^3$.
- The kick sets the soliton moving: its center drifts steadily and ends about $0.2$ from the
  origin, and the shape relaxes back to round.
- **The soliton also persists at couplings $10$ and $25$**, on $64^3$ to $t = 15$. What it needs
  is the vector field.
- Halving the step twice changes the late radius of a run to $t = 2$ by $3 \times 10^{-7}$
  and then $6 \times 10^{-8}$, the ratio of a second-order scheme.
- This scheme does not conserve the lattice energy exactly: with the absorbing layer off, it
  moves by $0.05$ percent over $t = 2$ at every step size. The author's ledger, at
  $7 \times 10^{-7}$, is the one to quote for conservation.

## 3. The author's record, checked

- G1 to G5 recomputed from the 556 raw samples by our own reader: all pass, and every value
  of the shipped summary equals the raw file's.
- The physics module and the run script pinned at `40355bba` were read in full as text. The
  hashes of the eleven pinned files equal the ones in the summary JSON. The numbers quoted from the two audit solvers match their JSON files, to rounding.
- None of the author's scripts was run, the replay included.

G6 did not pass as written, and no § 5 verdict fits, as the task page says. The mark below
rests on G1 to G5 and on § 2 here, not on G6.

## 4. The decision on the row

[The bar](../../../../../MODELS.md#summary-status): "**✅ validated**: the property comes out
of that process and meets the row's test. **⚠️ partial**: it comes out with something still
supplied (a value the model is calibrated to earns nothing by itself; a state the process
returns once that value is set can), or with part of the row open." The row's test: "the
particle state persists in free evolution".

**The test is met.** Persistence is an outcome of the run, and the same solver without the
vector field shows that it can fail. The column's
[platform pointers](../m13_platform_pointers.md) named this test for the row before the run.

**Each reason for ⚠️, set against the cells that already carry a mark:**

| Reason | What the other records show |
| --- | --- |
| The four parameters are supplied, at toy ratios | True of M5's validated cell as well, which rests on a toy-parameter stack. Here the soliton also persists at two other couplings |
| The action was selected with Derrick stability among the criteria ([`P264`](https://github.com/vantasnerdan/emergence/blob/e627fb68cca78b54fb0bf9f22cd6f3396c600804/proposals/P264-stage3-nonlinear-condensed-matter/attempts/0001/derivation.md)) | M5's potential was selected among three forms by which one "pins a compact virial-balanced minimum" ([M5.21.2b](../../../m5_liquid_crystal/research/tasks/m5_21_2b_task_details.md)), a criterion of the same kind |
| The soliton is not an electron | [M10's review](../../../m10_oph/research/findings/m10_4_maintainer_review.md) of this row does not ask for a species among its routes to ✅ |
| One finite window, a prepared start | True of M5's cell, on one box |

A reason that would also move a validated cell is not the reason, so none of these holds the
row at ⚠️. They are caveats, and the cell's text carries them.

**Against M10's ⚠️.** M10's cell is partial because a pattern of memory records was chosen with
the row's criterion and the solution known, and the outcome turns on that pattern. Here the
piece in question is the pinned action itself, selected on static criteria before any run in
time existed. This is the closest of the comparisons, and a reader who counts the selection of
an action the way that review counts the pattern would read the row as ⚠️. M10's review says that
its reading would move M5's cell too, through its author, if M5's record showed a choice made
for this row. It looked at M5's seed and box, not at the potential. This decision does not
read a static stability criterion for an action or a potential as that kind of choice, and it
applies that to both columns.

**What would move the cell down.** A run of the pinned action, resolved in spacing and box, in
which a kick of this size disperses, collapses or unwinds the soliton.

## 5. Not checked

Measured ratios, windows beyond $t = 30$ in three dimensions, larger kicks, rotation,
quantum corrections, and the soliton on the wall.
