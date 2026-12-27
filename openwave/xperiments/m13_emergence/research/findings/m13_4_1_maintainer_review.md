# M13.4.1 maintainer review: the gates recomputed from the raw records, and the antimatter row moved to partial

> Task: [M13.4.1](../tasks/m13_4_1_task_details.md). The author's record is the
> [method note](m13_4_1_method_note.md). This note is the maintainers' side: the first pass and
> the revised suite recomputed from the raw records by an AI agent's own reader, what the two
> changes of instrument do, the author's record checked, and the decision on the antimatter row,
> made at the merge of [#852](https://github.com/openwave-labs/openwave/pull/852) on 2026-12-27.
>
> **Verdict.** Every number of the author's record that we recomputed agrees. The registered verdict is the one the plan gives
> on the first pass: INCONCLUSIVE, NUMERICS. The revised suite, changed after that outcome,
> returns annihilation to radiation on every physical clause of the plan; on the plan's own energy
> flux its second pair and its like-charge control still miss the balance limit. The row moves to
> partial.
>
> **Scope**: a classical head-on pair of opposite baryon number on the five-dimensional
> $`U(2)`$ Yang-Mills and Chern-Simons action of the pinned `v0.2.1` geometry, with exact axial
> symmetry imposed, at one speed and from two separations, on the grids of the revised suite; it
> licenses "the pair loses its charge through the midplane and sends $`0.97`$ to $`0.98`$ of its
> energy outward, about half of the energy identified mode by mode as outgoing massive waves, while a
> like-charge pair rebounds" and does not license a registered pass, the same outcome without the
> imposed symmetry or at other speeds, electrons, photons, a quantum rate, or any other row.

## 1. The registered verdict, from the first pass

The four records of the first pass (`c8af6ce`, grid $`168 \times 336 \times 24`$, the plan's flux
and taper) are in the author's archive beside the revised suite. Read by the same script:

| Run | Balance, shells 1 and 2 | Limit | Least core width | Limit $`4h`$ |
| --- | --- | --- | --- | --- |
| `R1 A_close` | $`9.29\times 10^{-3}`$, $`9.73\times 10^{-3}`$ | $`5\times 10^{-3}`$ | $`0.7477`$ | $`0.75`$ |
| `R1 A_far` | $`2.80\times 10^{-2}`$, $`2.77\times 10^{-2}`$ | $`5\times 10^{-3}`$ | $`0.5363`$ | $`0.75`$ |
| `R1 C_rebound` | $`1.44\times 10^{-2}`$, $`1.23\times 10^{-2}`$ | $`5\times 10^{-3}`$ | $`1.023`$ | $`0.75`$ |
| `R1 S_single` | $`7.31\times 10^{-5}`$ (comoving) | $`5\times 10^{-3}`$ | $`1.068`$ | $`0.75`$ |

**Priority 1.** The verdict table sends a miss of the dual-shell balance or of the width to
INCONCLUSIVE, NUMERICS, and the three pair runs miss the first and both annihilation runs the
second. The plan has no second scored pass. The method note states the same verdict.

The two annihilation records of that pass already show the charge carried through the midplane ($`0.99965`$ and
$`0.99960`$) and the core fading ($`H_{\chi_1}(T)/H_0 = 0.0154`$ and $`0.0318`$). Their share of
windowed flux in verified bins is $`0.573`$ and $`0.410`$, against a limit of $`0.60`$ that the
plan scores on `R2`; the plan's `R2` grid was not run.

## 2. The revised suite, recomputed

**What changed after the first pass**, by the Deviations Log of the task page and the note: the grids
($`288 \times 576`$ and $`360 \times 720`$ where the plan has $`168 \times 336`$ and
$`224 \times 448`$), the box of `R3` ($`35.0`$ where the plan has $`36.0`$), the time step
(halved, after a further partial run), the flux read by the energy balance and by $`W_2`$ (a
discrete Noether flux, `P_var`, where the plan has the shell power of its Poynting vector), the
half-width of the taper on both shells and on the comoving window ($`0.05`$ where the plan has
$`0.12`$), a parity assert of the audit ($`10^{-8}`$ where it was $`10^{-12}`$), and, in the replay, the
event that G4 compares on the like-charge arm.

**What was read.** The 24 files of `vantasnerdan/emergence@b7ef37d6`, folder `results/m13_4_1`,
each checked against its git hash; the 14 files of the [receipt](../data/m13_4_1_receipt.json)
carry its SHA-256. Our script recomputes from the sampled series the quantities of gates G1, G2,
G4, G5 and G6 that the series carry, and recomputes G3 (c) from the stored modal traces with its
own implementation of the plan's rules; the per-step values it takes as stored are listed in
section 6. The 18 scalars of the [summary](../data/m13_4_1_summary.json) agree to
$`3\times 10^{-16}`$: 16 are recomputed, and the two windowed fluxes are stored values that
close against the modal sum plus the remainder to $`2\times 10^{-15}`$ of $`H_0`$. The note's
table agrees in every column our script computes.

| Quantity | Limit | `R2 A_close` | `R2 A_far` |
| --- | --- | --- | --- |
| Charge through the midplane | within $`0.05`$ of 1 | $`0.99966`$ | $`0.99958`$ |
| Charge through the outer hemisphere | at most $`0.02`$ | $`6.0\times 10^{-5}`$ | $`4.2\times 10^{-4}`$ |
| Half-ball charge balance | at most $`0.02`$ | $`1.1\times 10^{-7}`$ | $`3.6\times 10^{-7}`$ |
| $`H_{\chi_1}(T)/H_0`$ | under $`0.15`$ | $`0.0115`$ | $`0.0103`$ |
| Peak density at $`T`$ over its start | under $`0.10`$ | $`7.7\times 10^{-4}`$ | $`2.1\times 10^{-2}`$ |
| Crossing of separation $`0.70`$ | reported | $`1.0120`$ | $`1.9057`$ |
| Unwinding time | finite | $`4.85`$ | $`5.60`$ |
| $`W_2(T)/H_0`$, new flux | at least $`0.65`$ | $`0.9768`$ | $`0.9793`$ |
| $`W_2(T)/H_0`$, the plan's flux | at least $`0.65`$ | $`0.9741`$ | $`0.9697`$ |
| Windowed flux over $`H_0`$ | at least $`0.25`$ | $`0.6986`$ | $`0.8354`$ |
| Share of it in verified bins | at least $`0.60`$ | $`0.8118`$ | $`0.6107`$ |

The signed clock separation of the two arms is $`0.7936`$, against a limit of $`0.50`$: the
second arm tests the timing separately, which the two arms of M13.4 did not. The global charge of
an opposite pair is zero from the start, so what the charge rows show is the transfer: each half
goes from $`\pm 1`$ to 0 with more than $`0.9995`$ through the midplane. The outward work means
radiation only together with that small leakage of charge through the outer hemisphere: the like-charge
control also reads $`W_2(T)/H_0 = 0.99`$, because its two cores leave the shell.

**The like-charge control.** On `R2 C_rebound` the charge stays at 2 on all three estimators,
the half charges at 1, the pair turns around at $`d_{\min} = 0.5345`$ and reaches
$`d_{\mathrm{late}} = 4.524`$, and $`0.120\%`$ of the energy lies outside the two core balls,
against a limit of $`25\%`$.

**Refinement.** Differences of $`W_2/H_0`$ and of $`H_{\chi_1}/H_0`$ at the end of the common
interval. The plan's limit is $`0.05`$ on the `A_close` pairs and on `G6` against `R1`
($`0.02`$ for the half time step); for `A_far` it asks that both grids show the unwinding, which
they do. The unwinding times differ by at most $`0.05`$, against a limit of $`0.25`$:

| Pair | $`W_2/H_0`$ | $`H_{\chi_1}/H_0`$ | What it tests |
| --- | --- | --- | --- |
| `R1` to `R2`, `A_close` | $`2.6\times 10^{-4}`$ | $`2.5\times 10^{-4}`$ | Spacing $`0.109`$ to $`0.0875`$ |
| `R1` to `R2`, `A_far` | $`1.7\times 10^{-3}`$ | $`1.1\times 10^{-3}`$ | The same, on the second arm |
| `R1` to `R2_y` | $`2.0\times 10^{-3}`$ | $`9.9\times 10^{-4}`$ | Twice the points across the slab |
| `R2` to `dt2`, at $`t = 5`$ | $`3.1\times 10^{-6}`$ | $`3.6\times 10^{-6}`$ | Half the time step |
| `R1` to `R3` | $`3.9\times 10^{-11}`$ | $`1.2\times 10^{-9}`$ | The larger box |
| `R1` to `G6`, `A_close` | $`2.1\times 10^{-4}`$ | $`1.4\times 10^{-5}`$ | A second-order time integrator |

The two records of the box test are distinct, not copies. By the plan's own estimate the
boundary cannot return before $`T`$ on either box, so that test could hardly fail. The `G6` runs
are read in section 4.

## 3. What the two changes of instrument do

### 3.1 The flux of the energy balance

| Run | Limit | New flux, shells 1 and 2 | The plan's flux, stored | The plan's flux, shell 2, rebuilt |
| --- | --- | --- | --- | --- |
| `R1 A_close` | $`5\times 10^{-3}`$ | $`1.6\times 10^{-5}`$, $`2.3\times 10^{-5}`$ | not logged | $`3.8\times 10^{-3}`$ |
| `R1 A_far` | $`5\times 10^{-3}`$ | $`2.6\times 10^{-4}`$, $`3.1\times 10^{-4}`$ | not logged | $`1.26\times 10^{-2}`$ |
| `R1 C_rebound` | $`5\times 10^{-3}`$ | $`4.3\times 10^{-4}`$, $`4.3\times 10^{-4}`$ | $`7.0\times 10^{-3}`$, $`2.9\times 10^{-3}`$ | $`2.8\times 10^{-3}`$ |
| `R2 A_close` | $`3\times 10^{-3}`$ | $`1.4\times 10^{-5}`$, $`1.7\times 10^{-5}`$ | $`2.4\times 10^{-3}`$, $`2.8\times 10^{-3}`$ | $`2.7\times 10^{-3}`$ |
| `R2 A_far` | $`3\times 10^{-3}`$ | $`3.3\times 10^{-4}`$, $`3.9\times 10^{-4}`$ | $`9.7\times 10^{-3}`$, $`1.00\times 10^{-2}`$ | $`1.02\times 10^{-2}`$ |
| `R2 C_rebound` | $`3\times 10^{-3}`$ | $`2.7\times 10^{-4}`$, $`2.7\times 10^{-4}`$ | $`4.6\times 10^{-3}`$, $`2.7\times 10^{-3}`$ | $`2.7\times 10^{-3}`$ |
| `R2_y A_close` | $`5\times 10^{-3}`$ | $`5.4\times 10^{-5}`$, $`6.6\times 10^{-5}`$ | $`2.7\times 10^{-3}`$, $`3.0\times 10^{-3}`$ | $`3.1\times 10^{-3}`$ |
| `R3 A_close` | $`5\times 10^{-3}`$ | $`1.6\times 10^{-5}`$, $`2.3\times 10^{-5}`$ | $`3.6\times 10^{-3}`$, $`3.8\times 10^{-3}`$ | $`3.8\times 10^{-3}`$ |

The balance on the plan's flux was logged at the taper of $`0.05`$; the one record of these grids
at $`0.12`$, the diagnostic of `R2 A_close`, holds no balance. The last column is ours: the sampled shell power of the plan's flux, integrated over the
samples and set against the enclosed energy. On the first pass, where the stored balance is on
that flux, it returns the stored values to within $`1\%`$; on `dt2` it reads $`1.3\times 10^{-3}`$
against a stored $`7.4\times 10^{-4}`$, so it is good to about $`6\times 10^{-4}`$.

**On the plan's flux the second pair misses the limit on both grids, and the control misses it
on shell 1.** `R2 A_far` reads more than three times its limit, and by our rebuild `R1 A_far`
reads two and a half times its own. The first arm meets it wherever it was logged or rebuilt
(shell 1 of `R1 A_close` was neither), and so do its three refinements. The note says the same
of the runs it logged.

**The limits were written for the plan's flux, and the new flux reads far under them.** On the
same trajectory the balance on the new flux is 7 to 230 times smaller than on the plan's flux, by
the note's own figures, so
the limits of $`5\times 10^{-3}`$ and $`3\times 10^{-3}`$ stand 8 to 430 times above what it
reads. From `R1` to `R2` it falls by $`28\%`$ on the first arm and $`36\%`$ on the control and
rises by $`24\%`$ on the second arm. The balance on the plan's flux falls with the
spacing ($`9.7\times 10^{-3}`$ in the first pass, $`3.8\times 10^{-3}`$ on `R1` by our rebuild,
$`2.8\times 10^{-3}`$ on `R2`, shell 2 of `A_close`; the time step and the taper changed as well
after the first pass): it reads the mismatch between that flux and the discrete energy.

The author's archived mutation report, read and not rerun, shows two gross errors that the new
balance catches: without the angular block of the flux it reads about $`0.2`$, and with a damping
added to the equations $`0.07`$ to $`0.08`$, more than ten times the limits. The same report
runs a grid of $`84 \times 168`$, twice as coarse as the first pass, where the new flux reads
$`1.6\times 10^{-4}`$ and $`6.3\times 10^{-5}`$ and the plan's flux $`1.35\times 10^{-2}`$ and
$`2.5\times 10^{-2}`$. The note itself says that this
test shows sensitivity and not grid convergence. So in the revised suite the balance says little
about the spatial resolution; the refinement pairs of section 2 test it.

**The physical clauses do not turn on the choice.** The outward work on the two fluxes differs
by $`0.0028`$ and $`0.0096`$ of $`H_0`$, against a margin of $`0.32`$ over the limit, and the
windowed flux is scored on the plan's flux in both passes.

### 3.2 The taper and the verified share

Gate G3 (c) asks that verified outgoing bins carry at least $`60\%`$ of the positive windowed
flux, with the remainder (the flux outside the retained modes: levels above 5, multipoles above
8, and the part below one cell) kept in the denominator.

| Record | Taper | Share | Remainder in the denominator | Share of the resolved flux | Verified, over $`H_0`$ |
| --- | --- | --- | --- | --- | --- |
| First pass, `R1 A_close` | $`0.12`$ | $`0.5730`$ | $`38.7\%`$ | $`0.935`$ | $`0.41`$ |
| First pass, `R1 A_far` | $`0.12`$ | $`0.4102`$ | $`53.1\%`$ | $`0.874`$ | $`0.30`$ |
| `R2 A_close`, read again | $`0.12`$ | $`0.6340`$ | $`32.3\%`$ | $`0.937`$ | $`0.44`$ |
| `R2 A_close` | $`0.05`$ | $`0.8118`$ | $`11.7\%`$ | $`0.919`$ | $`0.57`$ |
| `R1 A_close` | $`0.05`$ | $`0.8062`$ | $`12.5\%`$ | $`0.921`$ | $`0.57`$ |
| `G6 A_close` | $`0.05`$ | $`0.8068`$ | $`12.5\%`$ | $`0.922`$ | $`0.57`$ |
| `R2 A_far` | $`0.05`$ | $`0.6107`$ | $`27.9\%`$ | $`0.848`$ | $`0.51`$ |
| `R1 A_far` | $`0.05`$ | $`0.5995`$ | $`28.2\%`$ | $`0.835`$ | $`0.49`$ |

**On one trajectory the taper alone moves the share by 18 points, through the remainder.** As
the note reports, on `R2 A_close` the share is $`0.81`$ at $`0.05`$ and $`0.63`$ at $`0.12`$,
with the same windowed flux ($`0.6986`$ and $`0.6984`$ of $`H_0`$). What differs is the
remainder: $`0.082`$ of $`H_0`$ at $`0.05`$ and $`0.226`$ at $`0.12`$. The remainder also
differs between the arms and between the grids.

**The waves themselves pass.** Of the flux resolved in the retained modes, $`0.84`$ to $`0.94`$
passes the outgoing-wave tests in every record, the first pass included. The lag rule rejects
almost nothing. The dispersion rule rejects 1 to 5 points, and a tolerance of $`0.10`$ or
$`0.25`$ in place of $`0.15`$ moves the share by at most half a point. The verified flux is mostly the
first massive vector level (mass $`8.38\ f_\pi`$): $`59\%`$ of the denominator on `A_close` and
$`46\%`$ on `A_far`, with the pion at $`5\%`$ and $`4\%`$.

**The second arm sits at its limit.** It reads $`0.6107`$ on `R2`, where the gate is scored,
and $`0.5995`$ on `R1`, and on these grids only at the half-width of $`0.05`$: the revised suite
holds no record of that arm at $`0.12`$, as the note says, and in the first pass, on the coarse
grid, it read $`0.41`$. Its remainder is already $`28\%`$ at $`0.05`$, and on the first arm the
remainder nearly triples at $`0.12`$, so at the plan's taper that arm would very probably read under $`0.60`$.
That is an inference of ours and not a measurement.

In units of $`H_0`$ the verified flux is $`0.57`$ and $`0.51`$ on the two arms. The plan says
that the gate certifies at least $`0.15`$.

## 4. The author's record, checked

**What was read and what was run.** The 24 raw files, as data. The replay script, all 2,998
lines, as text, by a separate AI agent. None of the author's code was run: every value above
is computed, or read from the records, by a script of ours that does not start from the replay.
The values marked stored and the readings of the mutation report are the author's. The solvers in the author's
repository were not opened.

**The replay script.** It reads JSON, reaches no network and starts no process. It applies the
limits of the plan with the roster of the revised suite written in, so it cannot score the first
pass. Its header says that it implements the frozen plan "verbatim" and names commit `5472ce10`
and `M13.4b`, while a comment further down names the refined roster; left as printed. Beyond
that:

| What the replay does | What the plan asks |
| --- | --- |
| Reads the balance from series that carry no label of flux or taper | The plan fixes one flux and one taper |
| Takes the pre-execution checks and the flags of the audit record as stored values | "strictly from raw time series, `dt = 0.005` KK traces, and per-step extrema" (G6) |
| Reads the global charges of G2 at the last sample only | The plan names no time |
| On a failed receipt prints Priority 2 before any gate is computed | Priority 1 comes first |
| Has 53 fixtures which, by the reading of that agent, turn on about 30 distinct failing conditions | "exposing mutation fixtures" |

On the last row: no fixture fails, alone, the triple-charge limit, the Gauss limit, the limit
of $`10^{-3}`$ on the projection work, the width, the lag rule or the dispersion rule. Fixture `30a` sets $`B_U`$ to
$`1.85`$, which is rejected as not an integer before either charge limit is reached. The pair
records its fixtures start from satisfy the energy balance, the half-ball balance and the closure
by construction, and have no bin of negative flux. Parseval check (i) is an identity of the
discrete transform, which the plan calls a code check. The fixtures bear on no value in this
review.

**The audit runs.** The plan asks G6 for an "Independent 2nd-agent solver" with "independently
coded" reconstructions. The note says that the `G6` runs share the force, projection and
observable code of the primary solver, that the reconstruction was checked as a parity of energy
and charge printed in the run log, and that it is not a field of the audit record. What differs
is the time integrator, which the plan names and which was delivered. The agreement of `G6` with `R1` therefore tests the time stepping and
says nothing about the spatial operators. The audit record holds three flags, the integrator's name
and its time step.

**The lineage.** The note maps each run to its commit and names two resumes from a checkpoint.
The three changes of grid, flux and taper were announced on the thread of
[#845](https://github.com/openwave-labs/openwave/pull/845) before the revised suite; the halved
time step and the loosened assert followed later runs. The completion choices of the action (the
full $`U(2)`$ Chern-Simons normalization, the live massless singlet, the Wilson-line pion mass,
the fixed faces) were declared on the task page before any run; whether the outcome depends on
them was not tested.

## 5. The decision on the row

[The bar](../../../../../MODELS.md#summary-status): "the row moves when its observable is
computed on the model's own process in-platform", with ⚠️ for a property that "comes out with
something still supplied", "or with part of the row open", and 🚧 for "nothing runnable returns
it yet". The row's test is "pair annihilation to radiation; follow-on: positronium 2γ/3γ".

**The row moves to partial.** The revised suite, a time evolution of the column's
five-dimensional action run by the author after the registered first pass and recomputed by us
from the raw records, returns the annihilation: each half loses its charge, the energy leaves, about half of it is identified as
outgoing massive waves, and the like-charge pair rebounds. The words "nothing runnable returns it
yet" no longer describe the row. The registered verdict stays INCONCLUSIVE, NUMERICS, and the row is decided on
its own test, as Row 4 was at [M13.3](m13_3_maintainer_review.md).

**Why partial and not validated.** The scorecard names this mark "partial / with caveats", and
the [review standards](../../../../../dev_docs/PR_REVIEW_STANDARDS.md#7-gate-e-modelsmd-cell-changes)
give it to a result that is real but "weaker than the cell it would claim". The caveats are
these. The column froze its grids, its flux, its taper and its limits before the runs. On the
plan's first grid, the only one of the plan's grids that was run, neither pair arm met them
(section 1). On the finer grids, the second arm and the like-charge control still miss the
balance limit on the plan's flux, and the second arm's verified share sits at its limit at the
narrower taper; no record gives the balance on the plan's flux at the plan's taper on those
grids, or the second arm at that taper. The revised suite meets the limits it was scored on, with the flux and the taper
chosen after the first outcome, and its audit runs share the spatial code of the primary solver
(section 4). The earlier text of this cell, and of the
[M13.4 review](m13_4_maintainer_review.md), named a registered run with valid numerics as what
can move the row; that named a route, and this move is on the evidence of the revised suite,
with that route still open. Tested against the two cells that already carry a mark on this row,
in the M5 and M4 columns: neither record shows a limit of its own plan missed on the instrument
that plan names, so the reason is this column's own.

**What can move it further.** A head-on pair at a speed or separation not run before, classified
as annihilation to radiation in a registered run whose grids, energy flux, taper and limits were
fixed before it, with every limit met. The row is then decided at review, from the artifact.

**Ideas for the route, the author's to take or leave.** The first meets the sentence above;
the second and the third each settle one caveat.

1. Register one new arm on the revised instruments as they stand: another speed, or a third
   separation. It can pass, since the first arm reads $`0.81`$ against $`0.60`$; it can miss,
   since the second arm reads $`0.6107`$ and $`0.5995`$. The runs of this suite, registered again,
   would not count: their outcome is known. A balance limit set for the flux it reads, and not
   carried over from the plan's flux, would make that gate one that a run of this quality can miss.
2. For the second arm and the control, the balance on the plan's own flux at a finer spacing.
   Between the two grids the second arm fell from $`1.26\times 10^{-2}`$ to $`1.0\times 10^{-2}`$,
   against $`3\times 10^{-3}`$, so it can pass or miss and may need a much finer grid.
3. One arm on a solver whose spatial operators are written independently of the primary's. Its
   agreement can hold, as that of the two time integrators does, and it can fail, since the
   present audit shares the operators.

**Routes looked at, not offered.** The whole plan again at the taper of $`0.12`$: the second arm
would very probably miss the share. The row's follow-on, positronium: this action has neither an
electron nor a photon.

**What would move it down.** A resolved run of this action in which the head-on pair at these
settings passes through, stays bound, or keeps its energy.

## 6. Not checked

The solver, the audit solver and their unit tests; the fields behind the samples and the
projection of the fields onto the modes; the per-step values our script takes as stored (the
Gauss residual, the projection work, the windowed flux, the largest high-wavenumber fraction,
the least core width, the maxima of the balance on the plan's flux, the outward work on the
plan's flux, which our rebuild returns to $`2\times 10^{-4}`$ of $`H_0`$); the pre-execution checks and
the flags of the audit record, which our script does not read; the shell-1 balance on the plan's
flux where it was not logged, and the balance on the plan's flux at the plan's taper, which no
record of the revised suite holds; the mutation report
of the flux, read and not rerun; the like-charge control at the taper of $`0.12`$ on the revised grids; other speeds,
impact parameters and orientations of the pair; the outcome without the imposed axial symmetry.

Stored in [`m13_4_1_maintainer_recompute.json`](../data/m13_4_1_maintainer_recompute.json),
with the command in the [receipt](../data/m13_4_1_maintainer_receipt.json) and the code in
[`m13_4_1_maintainer_recompute.py`](../scripts/m13_4_1_maintainer_recompute.py), whose self-test
sends clean outgoing and inward waves through the spectral route and requires the first to be
counted and the second not.
