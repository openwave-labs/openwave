# M12.3 maintainer review: the stored states recomputed, two runs evolved again, and row 4 read

> Task: [M12.3](../tasks/m12_3_task_details.md). The author's record is the [method note](m12_3_method_note.md), with the results folder and the stored states in the author's repository at commit [`07a593a9`](https://github.com/fiedorowiczsz-eng/torus-physics/tree/07a593a9322e85ab76a21c11094677c82b94c75b/openwave/m12_3_results). This note is the maintainers' side: the energy map and the charge map of every stored state computed again by a program written for the review, every score recomputed from them, the author's reducer run on the record and on altered copies, two of the 14 runs evolved again from the pinned source, and the reading of the particle stability row. It was written at the merge of [#874](https://github.com/openwave-labs/openwave/pull/874) on 2027-01-01, after the author's answer to the one question of the first review (section 8).
>
> **Verdict.** Every number of the author's record that we recomputed agrees, to roundoff. The registered verdict stands as reported: PASS. The task is closed. The particle stability cell of the M12 column moves to ✅, with its limits in the cell.
>
> **Scope**: a prepared unit-degree texture on the periodic unit lattices of sides 18 and 24, after two kicks of 2 percent of its rest energy, at the stored times (every 0.5 through 36 and 48) and at two step sizes. It licenses "on these two boxes and windows the texture keeps the registered fractions of its charge and energy inside fixed radii, a degree-zero packet of the same added energy disperses, and the stored states of the two runs that were evolved again are what the pinned solver returns". It does not license a statement on larger boxes, longer times, other kicks, a spatial continuum limit, formation, or an electron.

## 1. What was checked, and how

An AI agent working for the maintainers wrote [`m12_3_maintainer_recompute.py`](../scripts/m12_3_maintainer_recompute.py) from the formulas of the method note and of the task page. It imports nothing of the author's and applies no step of the model. Its recorded output is [`m12_3_maintainer_recompute.txt`](../data/m12_3_maintainer_recompute.txt).

What the program takes from the contribution: the stored arrays and the receipt of each run folder; with `--source`, the two rest states of the pinned source; the array layout, read from the pinned solver and its README (the order of the fields, the site index, where links, faces and dual cubes sit); the constants and the limits of the plan; and the author's `observations.json`, for comparison only. The maintainers had read the pinned solver in full at the review of [#868](https://github.com/openwave-labs/openwave/pull/868), and the author's reader and verdict script at the review of [#869](https://github.com/openwave-labs/openwave/pull/869).

| Step | Result |
| --- | --- |
| The results folder at the pinned commit | The checksum list has the digest that the method note prints (`1fc7c1f9…5bcb`), its 34 files match, and the six digests of the pull request body match. The registration file of the record is byte for byte the task page at the merge commit `0fafaf2f` |
| The stored states | The 14 archives of the release match their digests. Extracted with a check of every member path, they hold 1,576 files, which match the list of 1,580 together with the four record files of the results folder |
| The pinned source | 23 of 23 files match the inventory, and the inventory has the pinned digest |
| Energy map and charge map of all 774 stored states | Section 2 |
| The scores, the step comparison, the drift and the controls | Section 3 |
| The author's reducer, contained, on the record and on 16 altered copies | Section 5 |
| Two of the 14 runs evolved again from the pinned source | Section 6 |
| The launch and execution receipts of the record | Section 7 |
| The method note opened in a browser at the head of the pull request | 25 of 26 formulas typeset. One display formula showed an error, and one had lost a pair of braces and showed a comma where a thin space was written. The three display formulas are now fenced `math` blocks, a maintainer edit |

The checks of this note used about 1.3 core-hours: the second evolution of two runs on 2 cores, and the recorded run of the program on 12 cores.

## 2. The stored states against maps computed here

The energy of a state is computed from the star of each dual site, its kinetic term and the four links of each face, as section 1 of the method note writes them, and assigned to the primal sites as section 2 of the note says. The charge map is integrated on the 24 tetrahedral paths of each dual cube with a Gauss-Legendre rule of order 8 in each variable.

| Compared, on all 774 stored states | Largest difference |
| --- | ---: |
| Energy map here against the map that the solver stored, per site | `3.3e-15` |
| Total energy here against the author's reader | `1.8e-11` |
| Charge map here against the map that the solver stored, per site | `8.3e-14` |
| Total of the charge map here against the sector (1, or 0 for the free control) | `1.8e-12` |
| Gauss residual, from the stored link field and the charge map here (limit `1e-10`) | `8.3e-14` |
| Least neighbor dot (the edge certificate needs more than 0.866025) | 0.910600 |

The program was armed on one stored state before its word was used: one direction, one momentum, one link phase and one link field moved by a small amount are each seen in the energy map, a center moved by one site changes H5 by 0.025, a mirrored state carries the opposite charge, and one reversed direction is seen in the charge map.

The page's energy is also a constant of the stored histories while its parts trade. On the kick C-A of side 24 at h = 0.01 the texture energy moves between 22.39 and 22.62 and the kinetic energy between 0.13 and 0.36, and their sum with the link field stays within `6.3e-6`. The largest relative drift of the primary runs is `3.4e-7` at h = 0.01 and `8.6e-8` at h = 0.005, a ratio of 4.000.

## 3. The scores, from the maps computed here

The nine scores of section 5 of the task page were computed from the energy map and the charge map of this review, around the energy maximum of each state, which is chosen again at every state. No state has two tied maxima. In the kick C-A the maximum sits on 3 sites in turn on side 18 and on 4 on side 24 during the window; in C-R it stays on one.

| Readout | Side 18 | Side 24 | Limit |
| --- | ---: | ---: | ---: |
| Least B5 | 0.671175 | 0.582326 | at least 0.45 |
| Least A5 | 0.661327 | 0.579022 | at least 0.43 |
| Least B7 | 0.929119 | 0.859190 | at least 0.60 |
| Least H5 | 0.542827 | 0.473028 | at least 0.35 |
| Least H7 | 0.779928 | 0.709542 | at least 0.50 |
| Half radius of the absolute charge | 3.742 to 4.123 | 4.123 to 4.583 | 2 to 7 |
| Half radius of the energy | 4.123 to 4.583 | 4.359 to 5.099 | 2 to 7 |
| Largest difference of a fraction between the two step sizes | `3.9e-6` | `3.2e-6` | 0.02 |
| Largest difference of a half radius between the two step sizes | 0 | 0 | 0.5 |
| Free control: H5 at the origin at launch | 0.948659 | 0.976206 | at least 0.75 |
| Free control: least of the largest H5 over all centers, in the window from n/2 to n | 0.105193 | 0.055955 | below 0.35 at one state |
| Omission: largest difference of a momentum after one step | `3.911e-7` | `3.376e-7` | above `1e-10` |
| Largest relative energy drift, all runs of the side | `9.50e-6` | `9.61e-6` | `1e-5` |

- **Against the author's reader.** On the 680 primary states and the four one-step copies at launch, the five fractions equal the reader's to `1.8e-12` and the four half radii are equal. The same scores computed from the charge map that the solver stored differ from ours by `1.8e-12` at most. The 340 paired times are all within the limits. The half radii are whole shells, so a difference of zero means the same shell.
- **The closest limit** is the energy drift of the free control, `9.61e-6` on side 24 at t = 2 and `9.50e-6` on side 18, against `1e-5`. The author's note names it.
- **The rules of section 6 of the task page.** Every condition of rule 1 that this program computes holds: the schedules, the energy and charge maps, the Gauss residual, the sector, the edge certificate, the drift, the launch, the step agreement, the free control and the size of the omission. With the conditions that it does not compute (section 10) as the author's reader reports them, no inequality of section 5 of the task page is missed at any state, and rule 4 gives PASS.

## 4. The time course, and the two boxes

These are readings of the same maps. They bear on how the cell is worded.

| Run at h = 0.01 | H5 at launch | Least H5 | H5 at the last state | Means of the four quarters of the window |
| --- | ---: | ---: | ---: | --- |
| C-R, side 18 | 0.5842 | 0.5447 at t = 8.5 | 0.6324 | 0.5929, 0.5695, 0.5768, 0.5744 |
| C-A, side 18 | 0.5839 | 0.5428 at t = 8.5 | 0.6186 | 0.5905, 0.5652, 0.5733, 0.5721 |
| C-R, side 24 | 0.5168 | 0.4773 at t = 48 | 0.4773 | 0.5306, 0.4951, 0.5126, 0.4907 |
| C-A, side 24 | 0.5166 | 0.4730 at t = 14 | 0.4831 | 0.5280, 0.4912, 0.5104, 0.4887 |

H5 rises at first, falls, and then moves up and down: in none of the four runs do its quarter means decline monotonically. On side 24 the kick C-R has its least H5 at its last stored state. The box is periodic with no absorbing layer, so what the core radiates returns.

Against the rest state, the energy inside radius 5 moves between -4.9 and +15.1 percent on side 18 and between -6.1 and +17.0 percent on side 24. Its mean over the window lies between +0.3 and +1.4 percent in the four runs: the ball does not lose energy on average. On side 24 it ends below its rest value, at -5.2 percent (C-R) and -4.1 percent (C-A).

| The rest state, computed here | Side 18 | Side 24 | Change |
| --- | ---: | ---: | ---: |
| Total energy | 23.9507 | 22.3930 | -6.5 percent |
| Energy inside radius 5 | 13.9418 | 11.5005 | -17.5 percent |
| Largest site energy | 0.08262 | 0.06071 | -26.5 percent |
| H5 | 0.5821 | 0.5136 | |
| B5 | 0.6969 | 0.6123 | |
| Half radius of the energy | 4.472 | 5.000 | |

The core is weaker on the larger box. The author's note says the same: "The larger box starts with a wider rest profile (half-energy radius 5.00 versus 4.47). These two fixed-spacing volumes do not settle the large-box behavior." The launch energy is 1.02 times the rest energy on all four kicks, to `2e-14`.

The free control spreads and then gathers again in the periodic box: its largest H5 over all centers is back at 0.300 at the last state of side 18 and at 0.155 on side 24. It is a degree-zero packet on one great circle, which carries no area cost. The task page says of it: "This arm does not match the total charged energy or isolate a unique stabilizer." No run of the suite removes or weakens the quartic cost.

## 5. The author's reducer

[`m12_3_reproduce.py`](../scripts/m12_3_reproduce.py) was read in full (134 lines, standard library only) and run once at the head `12a55c90`, in a sandbox with the network denied, on a copy of the results folder. It exits 0 and prints the headline of the method note: 774 frames, 340 pairs, the five minima, the step differences, the largest drift and the two free minima.

It was then run on 16 altered copies of the record, and one unaltered copy pinned again by the same route, which passes. Three copies keep the pinned checksum list: one changed byte stops at the digest of the file, and a deleted list and a deleted file stop on the missing file. For the other 13 the list was regenerated and the copy of the script carried the new list digest in its one constant, so that the checks behind the digests were the ones reached. Each of the 13 stops at the check it was built for: shells that disagree with the stored scores, a core lost with consistent scores, a step disagreement, a drift above the limit, a wrong degree count, a free control that never spreads, an omission with no effect, a FAIL in the verdict file, a missing frame, an edge below the certificate, another review receipt, a Gauss residual above the limit, a missing run.

As the note says, the reducer starts from the shell sums that the author's reader saved. It does not read a stored state.

## 6. Two runs evolved again

The pinned `solver_v2.cpp` (digest `7641cadd…6f98`) was compiled with the flags of the task page and run in a sandbox with the network denied, from the pinned inputs, for two of the 14 runs: the kick C-A on side 24 at h = 0.01 (4,800 steps), which holds the five least fractions of the suite, and the free control on side 24 (2,400 steps), which holds the closest limit. The compiler and the processor differ from the author's (Apple clang 21 on arm64, against Apple clang 14 on x86_64).

| Run | Stored states compared | Largest difference of any state value | Of the total energy |
| --- | ---: | ---: | ---: |
| C-A, side 24, h = 0.01 | 97 | `8.0e-14` | `7.1e-15` |
| Free control, side 24 | 49 | 0 | 0 |

The least H5 of the second evolution is 0.473028 at t = 14, and the drift of the second free control is `9.6115914e-6` at t = 2, as in the author's record. The other 12 runs were not evolved again. This is the same program on another machine: it shows that the stored states of these two runs are what the pinned source returns from the pinned inputs, and it cannot show an error of that source.

## 7. The record and its dated deviations

The results folder dates four deviations: two power checks before the collection that needed a parsing fix, a first launch session, an extra diagnostic of the author-side reviewer that exceeded its own limit of `1e-11` in 200 frames (inside the registered `1e-8`) until it was evaluated on unit directions, and redacted public copies of some metadata.

The first launch session is the one that bears on the rules. The plan says: "Run once per prescribed arm. Log every attempt and retain partial files. No discretionary restart". The pinned README says: "An interrupted or prematurely accessed suite is INVALID. No retry or replacement is permitted under the same plan." The record holds an extract of the session listing, taken at 16:41:40 UTC, with the first session dead and the record folder holding the registration and the release and nothing else: no lock, no collector output, no execution log, no run folder. The lock of the one collection is stamped 16:42:09 UTC with attempt 1 and no retry, and the execution log has 14 starts and 14 ends in sequence, from 16:42:30 to 18:37:19 UTC, each start with the digest of its input and each end with exit 0.

We read this as the author does: no arm had started, so no run was interrupted and none was repeated. The limits of that reading are the record's own. The listing is an extract. The launcher scripts are in the record as digests and not as text. The first launch and the receipt of the author's digest carry the same second, so their order is not shown. And nothing in a record can show what ran on another copy. The note says: "The no-early-access assessment also relies on author and operator disclosures."

The author-side review is described in the note as the review of #869 asked: an AI agent in a separate session on the same machine, which knew the preliminary outcome. The maintainers signed no receipt.

## 8. Row 4: how the mark is read

The mark is read off three published texts, as [Gate E](../../../../../dev_docs/PR_REVIEW_STANDARDS.md#7-gate-e-modelsmd-cell-changes) of the review standards asks, and set beside every cell that carries a mark on the row. It is a comparison with those texts, not a judgment of the maintainers.

- **The bar** ([`MODELS.md`](../../../../../MODELS.md#summary-status)): "**✅ validated**: the property comes out of that process and meets the row's test. **⚠️ partial**: it comes out with something still supplied (a value the model is calibrated to earns nothing by itself; a state the process returns once that value is set can), or with part of the row open. **🚧 not yet tested**: nothing runnable returns it yet, whatever the model declares."
- **The row's test**: "the particle state persists in free evolution".
- **The cell's sentence**, written by the author and merged with #868: "It must retain a localized core with finite size and excess energy in free evolution, after perturbations and as the box grows. Degree alone cannot establish this."

| Clause | Read against the record | Delivered |
| --- | --- | --- |
| "retain a localized core" | The fractions of section 3, at every stored state of the eight primary runs. A uniform state would hold 8.8 and 3.7 percent in the radius-5 ball | Yes, over the windows |
| "with finite size" | Both half radii stay between 3.7 and 5.1 on boxes of half side 9 and 12 | Yes, on each box |
| "and excess energy" | H5 and H7 of section 3 | Yes |
| "in free evolution" | The solver applies no damping, drive, projection or cleaning, and nothing is relaxed between the kick and the first scored state | Yes |
| "after perturbations" | Two kicks of 2 percent, one amplitude each | Yes |
| "as the box grows" | Two box sizes. See below | Yes, on the reading registered before the runs |
| "Degree alone cannot establish this" | The scores are fractions and radii. The degree is a consistency check | Respected |

**The clause on the box.** How the clause is tested was on the page before the runs. Section 1 of the task page, merged with [#869](https://github.com/openwave-labs/openwave/pull/869): "The test asks whether the proposed classical particle retains a resolved, finite-energy core under free evolution as the box grows. Spatial spacing is a physical input fixed at one. Changing $n$ tests volume." Section 5 of that page: "No bound between frames or extrapolation to all volumes is implied." Section 6 of the [canonical](../m12_theory_canonical.md) page: "The particle candidate is a finite-excess-energy unit-degree texture, with a persistent localized core defined by fixed-radius fractions and quantiles across volumes." So the clause asks that the same fixed radii hold the registered fractions on each registered volume, and they do. The reader is the registered one, and not one chosen after the outcome. The clause is not delivered as a statement on large boxes: section 4 shows a weaker core on the larger box, and two volumes do not say where that leads. The cell states that as a limit.

**The supplied pieces: where the record of this row draws the line.** The bar gives ⚠️ to a property that "comes out with something still supplied". Two cells of this row show how that has been read.

- M10's cell holds ⚠️ and says: "The record pattern was chosen knowing this row's criterion." Its line names what the row would need: "the record pattern, or on blank memories the coupling, fixed by something independent of this row's target, shown by what was known beforehand for this row and the choices set aside". Its [review](../../../m10_oph/research/findings/m10_4_maintainer_review.md) rests the mark on two points taken together: the pattern is a choice on which the outcome turns, and, in the words of that column's canonical page, "The 94% criterion and the interference solution were known when the eleven-record source was chosen."
- M13's cell holds ✅ and says: "Supplied: a truncated action, Derrick stability among its selection criteria; couplings from meson data, one cutoff."
- The [review of M13.2](../../../m13_emergence/research/findings/m13_2_maintainer_review.md) sets the two side by side:

> M10's cell is partial because a pattern of memory records was chosen with the row's criterion and the solution known, and the outcome turns on that pattern. Here the piece in question is the pinned action itself, selected on static criteria before any run in time existed. This is the closest of the comparisons, and a reader who counts the selection of an action the way that review counts the pattern would read the row as ⚠️. M10's review says that its reading would move M5's cell too, through its author, if M5's record showed a choice made for this row. It looked at M5's seed and box, not at the potential. This decision does not read a static stability criterion for an action or a potential as that kind of choice, and it applies that to both columns.

**The author's answer.** The author's design record lists what the author had seen before the design, runs in time on sides 18 and 24 among it, and says: "Box sizes, scales, duration, available step sizes, diagnostics and the choice of stabilizer are informed by this history." Section 1 of the task page says that "The chosen sizes, times, gates and constants reflect that information." The pages did not say what the choice of stabilizer was a choice among, when it was made, or which constants the runs had set. The first review of #874 asked. The [answer](https://github.com/openwave-labs/openwave/pull/874#issuecomment-8279946112), of 2027-01-01, in the author's words:

- On the stabilizer: "I knew the Row 4 criterion. I chose V2 + V4 to resist collapse before the 31 December core runs. I kept it for M12.3 after seeing them." And: "In a precursor, static trials varied the comparison and quartic weight, including zero. On the trial family V2 alone had no finite-size minimum. V4 added a cost proportional to 1/R."
- On what was set aside: "I set aside a separate massless channel whose charge could spread and used texture degree as the source. One and two repeats allowed unwinding, so I chose three. I set the tetrahedral covariance to I/32 to reproduce the earlier relative weight."
- On the constants: "Those runs set none of the five model values." And: "I chose α = 1/16 after earlier static trials." Of the sentence of the task page: "Section 1 was too broad. The runs informed retention of the model and helped me choose test settings such as the 2% kicks and localization gates."
- On the dates: the public design record and specification postdate the runs, and the author's private records of 30 December hold the cost and the values. "Small-grid checks came earlier. Public commits cannot establish this order, and I cannot reconstruct every trial."

| What the answer gives | Beside the published texts |
| --- | --- |
| Stated: V2 + V4 was chosen "to resist collapse"; in a precursor, static trials "varied the comparison and quartic weight, including zero", and on the trial family the quadratic cost alone "had no finite-size minimum" | A static stability criterion for a potential. The M13.2 decision "does not read a static stability criterion for an action or a potential as that kind of choice, and it applies that to both columns": to M13's action, and to M5's potential, which that review describes as "selected among three forms by which one "pins a compact virial-balanced minimum"" |
| Stated: the criterion of the row was known, and the choice came "before the 31 December core runs", which are the runs in time on sides 18 and 24 | M10's mark rests on a pattern chosen with the criterion and the solution known. The answer states the first. On the second it gives an order: the choice came before the runs on these boxes |
| Stated: the runs in time of 31 December "set none of the five model values" | Section 6 of the canonical page lists the charge scale, the coupling and the inertia as supplied. The cell names the couplings |
| Stated: "I kept it for M12.3 after seeing them", and "The runs informed retention of the model" | The published texts speak of a piece that was "chosen" or "selected". They do not say how a piece that is kept after runs were seen is read. The answer puts the choice before those runs and says that they set none of the model values. The nearest published case is M13's cell at ✅, a candidate kept after persistence was seen in a run in time, with differences that are stated below |
| Not stated: whether the unwinding at one and two repeats, the spreading of the charge in the channel that was set aside, and the small-grid checks were seen in runs in time, and whether any run in time came before the choice | A record showing that one of these choices was made from what persisted in runs in time would make it a choice of the kind that M10's cell carries. The cell says that it moves down with such a record |
| Resting on the statement alone: the order of the choice and the runs | The author's repository has two public commits in that window, the freeze of 2026-12-31 and the results. The M10.4 review read a statement of what was known when a piece was chosen as "what the rule asks for". There the statement is on the canonical page; here it is on the pull request, and this page records it |

**The reasons that could hold the row at ⚠️** were set beside every cell that carries a mark on this row.

| A reason for ⚠️ | The cell that already answers it |
| --- | --- |
| The stabilizer was chosen for stability, with the criterion of the row known | M13 at ✅: "Derrick stability among its selection criteria". M5 at ✅, by the M13.2 review: a potential chosen because it "pins a compact virial-balanced minimum" |
| No run of the suite removes or weakens the stabilizer | M13 at ✅ reports such a control: "without both stabilizers it collapses". M5 at ✅ reports none |
| The couplings and the start are supplied | M13 at ✅: "couplings from meson data, one cutoff". M5 at ✅: "started from a mid-descent snapshot" |
| One or two boxes, and a core that changes with the box | M5 at ✅: "one window, one box", and "Its core is not compact: the half-energy radius follows the box" |
| A finite window | M5 at ✅: "one window" |
| Not an electron | M13 at ✅: "Classical, not an electron" |
| The grounds of the other two cells at ⚠️ | M7: "persistence fails in ~2 periods". M4: "fragile under perturbation". Neither is in this record |

None of these separates this result from a cell at ✅, so each is named in the cell or in this page and none decides the mark. The column's own rule asks for the same: a row moves with "Its observable computed on the pinned system in-platform, with the supplied pieces named." The row therefore moves to ✅, on the record as it stands. The M10.4 review left M5's cell in the same way: "So item 4 leaves M5's cell where it is, on the record as it stands, with the box caveat the cell already carries. The same reading moves M5's cell, through its author, if its record shows a choice made for this row."

The reading that is applied here is the published one of the M13.2 review, and the paragraph quoted above says itself that another reader "would read the row as ⚠️". One difference from M13's case is stated plainly. That paragraph speaks of an action "selected on static criteria before any run in time existed". The author's answer gives that order for the runs on sides 18 and 24 and leaves it unstated for the earlier small-grid checks. So the reading is applied on the record as it stands, and the cell says what moves the row down if a record shows a choice made from what persisted in runs in time.

**Two questions that the published texts do not decide.** Each is named as open, with how the mark is read while it is.

The first is the term "in-platform". The bar and the column's rule use it and do not define it. Two published sentences gloss it: the onboarding page has ✅ as "validated in-platform (runnable reproduction exists)", and the introduction of `MODELS.md` says that every cell "is backed by a runnable script or a research document in this repository". Here the solver is one file in the author's repository, pinned by commit and digest, and the runs are the author's. In the OpenWave repository are the method note, the reducer, and the maintainers' program with its output. The maintainers evolved two of the 14 runs again from the pinned source, and computed the observables of all 14 with a program of their own. They did not write the time step again from the page, and hold no implementation of it. The first review said that how these facts meet the term would be read with the mark. Both sentences are met as written: a runnable reproduction exists (section 11), and the note, the reducer and the maintainers' program are in the repository. Where the solver is does not separate this result from M13's cell at ✅, whose column "is scored on one pinned candidate, since 2026-12-23 the author's repository at `v0.2.1`". One thing does differ. The review of M13.3 had an evolution written by the maintainers ("The soliton persists from four starts by the author and one of ours"), and it says that the mark of M13.2 "rests on G1 to G5 and on the maintainers' own evolution". Here the maintainers wrote none: they evolved two runs again with the author's pinned solver. None of the texts quoted here asks for an evolution written by the maintainers, and a search of the platform's rule pages found no sentence that does. So the mark is read on the two sentences as written. Whether the term should ask for one is not decided by the published texts, and stays open by name.

The second is the piece that was kept. The published texts speak of a piece that was "chosen" or "selected". They do not say how a piece that is kept after runs were seen is read. The author kept the stabilizer after the runs in time on sides 18 and 24, and puts its choice before them. The nearest published case is M13's cell at ✅: the Deviations Log of M13.2 records a pilot that its author had seen before the registered runs ("R1 A0/A2 persisted; R1 C0 collapsed"), and its logged amendments name no change of the action. The two cases differ in two ways. M13's plan had been filed "ahead of any execution", before its pilot, while the M12 author's earlier runs came before the registration. And the M12 author says that the runs "informed retention of the model", which the M13 log does not say. This question was on the page before the registered runs, and it is not first met now. The plan disclosed the earlier runs, and section 7 of the [approval of the plan](https://github.com/openwave-labs/openwave/pull/869#pullrequestreview-6576154138) quoted the sentence of the design record on them and said to the author: "Your own pages already name what a cell would record beside a result." The mark is read as that review framed it: the history is recorded in the cell, which names the stabilizer as chosen before earlier evolutions on these boxes, by the author's statement. How the texts read a kept piece in general is not decided by them, and stays open by name.

## 9. What moves the row, and the limits that the cell states

The cell says what moves the row down, in two parts.

1. **On the pinned system and an otherwise valid suite, an inequality of the M12.3 plan missed after launch for the same case and stored time at both step sizes.** That follows rule 2 of section 6 of the task page: "**FAIL** if otherwise valid and at least one post-launch inequality in the first three rows of § 5 fails on both time steps for the same case, inequality and physical frame."
2. **A record showing that the stabilizer, the comparison or the charge source was chosen from what persisted in runs in time.** Section 8 says why.

The limits that the cell and this page state are these. Each could be taken up by a later task of the column. None is asked, and the next step is the author's.

| Limit | What the record shows |
| --- | --- |
| Two volumes | The core is weaker on side 24. A third volume would help to show whether the fractions level off or keep falling |
| Two crossing times | H5 moves up and down with no monotone decline of its quarter means. One run has its least H5 at its last state |
| One kick size, two shapes | Both kicks add 2 percent and share the same link kick |
| Supplied pieces | The couplings, the rest states, the comparison, the charge source and the stabilizer are inputs. The stabilizer was chosen to resist collapse, with the criterion of the row known and before the earlier runs in time on these boxes, by the author's statement. The comparison and the charge source were chosen against unwinding and spreading. No run of the suite removes or weakens the quartic cost, and the free control carries none |

## 10. Not checked

| Not Checked | What Stands In Its Place |
| --- | --- |
| The time step was not written again from the page | The solver was read against the page at the review of #868; the energy of the page is conserved along the stored histories with a drift that falls fourfold when the step is halved; two runs evolved again return the stored states |
| 12 of the 14 runs were not evolved again | Their stored states were read, and their scores recomputed |
| The launch states were not rebuilt from the kick formulas of the task page | Each charged launch energy is 1.02 times the rest energy, and the runs of one kick start from the same stored state at both step sizes |
| The stationarity of the two rest states | The author's preparation program reports it to `8e-15`; it was not recomputed. Stationarity is not a statement of a minimum |
| The exact preimage count of the degree | The charge map integrated here sums to the sector within `1.8e-12` on every state |
| The reference for the first step, and the zero impulse of the omitted copy | The size of the omission was computed here from the two stored copies. The reference value is the author's reader's |
| The step, branch and convergence limits of the solver, the flux cut of the ball charges, the two-order check of the quadrature, the unit and tangent limits, the Bloch residual, the extrema of the chart between stored states, the centroids, the energy RMS and the radius that holds 90 percent | Taken as the author's reader reports them |
| Any state between two stored states | Nothing: the plan scores stored states only |
| The order of the author's design choices and earlier runs | The author's statement on the pull request (section 8). No public file dates it |
| That the logged collection was the only one | Nothing can show it from a record (section 7) |
| The author-side review and its figures | Taken as described in the method note |

## 11. Reproduce

From the repository root, with NumPy installed. The program needs the 14 run folders of the [release](https://github.com/fiedorowiczsz-eng/torus-physics/releases/tag/openwave-m12-3-results), extracted and checked against `RAW_SHA256SUMS` as the [method note](m12_3_method_note.md#5-inspection-and-dated-deviations) describes, and the results folder at the pinned commit. `--source` adds the two rest states of the pinned source folder. `--rerun` adds a folder that holds a second evolution, and is not needed for the rest.

```sh
python3 -I openwave/xperiments/m12_torphy/research/scripts/m12_3_maintainer_recompute.py \
    ../m12-evidence/raw ../m12-evidence/openwave/m12_3_results/observations.json \
    --source ../m12-evidence/openwave/m12_v2 --jobs 12 --out recompute.txt
```

The recorded output holds the figures of sections 2, 3, 4 and 6. Of its 40 lines that can fail, 7 test the program itself on altered copies of one stored state, 29 compare a computed value with a stored value, a pinned digest or a limit of the plan, and 4 belong to the second evolution. The digest checks, the sandbox runs and the 16 altered copies of section 5 were made with scratch scripts that are not in the repository.

The checks of this note were run by AI agents working for the maintainers, and its text was drafted with that assistance. Independent agents tried to refute a first sheet of these facts, read the mark from the published texts alone before and after the author's answer, and read this page against its sources. Their findings are folded in.
