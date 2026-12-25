# M13.7 maintainer review: the gates recomputed from the raw records, and the two wave rows moved to partial

> Task: [M13.7](../tasks/m13_7_task_details.md). The author's record is the
> [method note](m13_7_method_note.md). This note is the maintainers' side: the gates and the two
> verdicts recomputed from the raw records by an AI agent's own reader, the dipole runs set
> beside predictions posted before any run, the author's record checked, and the decision on the
> two wave rows, made at the merge of
> [#843](https://github.com/openwave-labs/openwave/pull/843) on 2026-12-25.
>
> **Verdict.** Every gated number we could recompute agrees, and the registered verdict of both
> rows is the one the plan gives: PASSES ON P282 BENCHMARK. Both rows move to partial: their
> observables are returned by time evolutions of a registered run, on declared wave operators.
> Maxwell is run, not recovered, and the Klein-Gordon relation is returned, not emergent; every
> value the gates compare with was fixed before any run.
>
> **Scope**: the declared five-dimensional Maxwell field with its supplied face term, the pion
> waves of the pinned $`\pi + E_4 + \omega`$ action and the first level of the Dirichlet tower of
> `P282`, on the grids of the plan; it licenses "the registered run of M13.7 passes its gates on
> both rows, and the solvers return the waves of the declared equations", which is what the two
> partial marks record, and does not license Maxwell's equations or the Klein-Gordon relation as
> results that emerge from the model, a validated mark on either row, a statement on the coupling
> strength, or any other row.

## 1. The verdicts, from the raw records

The two raw result files at `vantasnerdan/emergence@0768eb8a`, folder `data/m13_7`, carry the
SHA-256 of the [receipt](../data/m13_7_receipt.json). Our
[reader](../scripts/m13_7_maintainer_recompute.py) shares no code with the author's replay. It
takes the files as data and recomputes, from the recorded series, what §§ 3 and 4 of the plan
need: the receiver observables of `A1`, every modal frequency with our own version of the plan's
estimator, the fits, the held-out errors, the wrong-model controls, the refinement from `R1` to
`R2`, the linear reference of the nonlinear residual, and the comparison with the audit. All 23
runs keep the plan's sampling times, with no sample missing or doubled.

Set beside the shipped summary: the 59 receiver readings and residual norms agree to
$`10^{-9}`$; the 34 speeds, masses, levels and control values agree to seven digits (three values near zero,
the two photon masses and the mass of `B1_m0`, to $`4\times 10^{-9}`$); the three gated held-out errors
agree to within $`3\%`$ of their value. The reader's self-test changes the records in memory in
six ways, and the verdict changes each time.

| Row 29, on `R2` | Recomputed | Limit of the plan |
| --- | --- | --- |
| Impedance at $`r_1`$, $`r_2`$ against the continuum (`A1_py` and `A1_pz`) | $`-0.082\%`$, $`-0.117\%`$ | $`3\%`$ |
| Peak delay against the continuum | $`+3.282\%`$ | $`5\%`$ |
| Cross-polarization, longitudinal leakage | at most $`8.1\times 10^{-16}`$, $`6.1\times 10^{-16}`$ | $`10^{-6}`$, $`10^{-3}`$ |
| Poynting alignment at the peak on $`r_2`$ | $`1.000000`$ | above $`0.999`$ |
| Photon fit of `A2_face`: $`c_{\mathrm{fit}}^2`$, $`m_{\mathrm{fit}}^2`$, held-out error | $`0.9999981`$, $`4.6\times 10^{-7}`$, $`2.2\times 10^{-6}`$ | each within $`2\times 10^{-3}`$ |
| Massive level, `A2_face` and `A2_bulk` | $`0.551766`$, $`0.859149`$ | within $`5\times 10^{-3}`$ of $`0.55178`$, $`0.85920`$ |
| Wrong speed $`0.85`$ on the held-out modes | relative rms $`0.150`$ | at least $`0.04`$ |

| Row 30, on `R2` | Recomputed | Limit of the plan |
| --- | --- | --- |
| Pion fit of `B1_half`: $`c_{\mathrm{fit}}^2`$, $`m_{\mathrm{fit}}^2`$, held-out error | $`0.999415`$, $`2.28213`$, $`7.8\times 10^{-4}`$ | $`5\times 10^{-3}`$, $`5\times 10^{-3}`$ of $`2.28160`$, $`2\times 10^{-3}`$ |
| Residual ratio $`r(\varepsilon/2)/r(\varepsilon)`$, as run | $`0.249987`$ | $`[0.15, 0.35]`$ |
| Mass mutations on `R1`: $`m_{\mathrm{fit}}^2`$ of `B1_m0`, `B1_m2` | $`2.47\times 10^{-3}`$, $`9.1280`$ | below $`5\times 10^{-3}`$; within $`5\times 10^{-3}`$ of $`9.1264`$ |
| `B2_warped`: $`c_{\mathrm{fit}}^2`$, gap, held-out error | $`0.9999995`$, $`3.518417`$, $`2.6\times 10^{-7}`$ | $`2\times 10^{-3}`$, $`5\times 10^{-3}`$ of $`3.51946`$, $`2\times 10^{-3}`$ |
| `B2_flat`: gap | $`0.370693`$ | within $`5\times 10^{-3}`$ of $`0.370726`$ |
| Wrong models, smallest relative rms of the four | $`0.045`$ | at least $`0.04`$ |

Every paired error falls from `R1` to `R2`: the three readings of `A1` for both polarizations,
the photon speed and both massive levels of `A2`, and the speed and mass of `B1_half` and
`B2_warped`. The sixth-order audit meets each of its limits on `R1`, and on the twelve
quantities we compared across the two solvers it falls on the same side of the primary's limit
as the primary does. Read top to bottom, § 4 of the plan gives PASSES ON P282 BENCHMARK for each
row.

**What the records hold no series for.** The energy drift, the source work, the Gauss residual,
the boundary-plane energy, $`\max \eta`$, the defect energy, $`E_4(0)/H(0)`$ and the packet
impedance and speed of `A2` are stored as one number per run. We took them as stored, as the
replay does; a wrong value among them would not show in either. The audit's equation-to-code
review and its `native_numerics_ok` marks are stored flags.

**The hidden-face trace.** G2 (c) names it as corroboration of the massive level and sets no
limit on it. On `R2 A2_face` its spectrum peaks near $`0.55`$ with a signal-to-noise ratio of $`39`$
($`39.9`$ in the note), and one fitted tone ($`0.541`$) leaves $`79\%`$ of the windowed power
of the trace unexplained; the note reports this. On `R2 A2_bulk` it peaks at $`2.495`$, the second massive level, and not at
$`0.859`$. So the corroboration is weak on the face-coupled run and absent on the bulk-only
run. The level itself is read on the projected channel, where one tone leaves
$`2\times 10^{-16}`$ of the windowed power unexplained.

**The signal-to-noise ratios.** Ours and the author's differ (for the massive level of `A2`,
$`481`$ and $`190`$ against $`407`$ and $`172`$), because the two estimators pad the record to
different lengths and the median moves with the padding. All lie well above the limits. One
pure tone at these frequencies, in these windows, reads between about $`165`$ and $`625`$
depending on its phase and on the padding, so equal values on `R1`, `R2` and the audit are what a single tone
gives.

## 2. The dipole runs against predictions posted before the run

At the review of the plan we solved the massless mode of the plan's dipole pulse with a code of
our own, exact in time, with the fourth-order and the sixth-order derivative on the grids of the
runs, and with a spectral derivative as the continuum reference. The table of predicted errors
is in [that review](https://github.com/openwave-labs/openwave/pull/840#pullrequestreview-6499306899),
posted before any run of M13.7, to $`0.1\%`$; the five-digit values below come from the same
code, the `dipole` part of
[`m13_7_maintainer_checks.py`](../scripts/m13_7_maintainer_checks.py). The runs land on those
numbers.

| Reading | `R1`, fourth order | `R2`, fourth order | Audit on `R1`, sixth order |
| --- | --- | --- | --- |
| $`E/B`$ at $`r_1`$: predicted, run | $`0.98114`$, $`0.98108`$ | $`0.96325`$, $`0.96317`$ | $`0.94491`$, $`0.94484`$ |
| $`E/B`$ at $`r_2`$: predicted, run | $`0.97164`$, $`0.97151`$ | $`0.98930`$, $`0.98929`$ | $`1.00582`$, $`1.00583`$ |
| Peak delay: predicted, run | $`1.82987`$, $`1.83002`$ | $`1.78916`$, $`1.78917`$ | $`1.74633`$, $`1.74639`$ |

The largest relative difference is $`1.3\times 10^{-4}`$. Our continuum reference
($`0.963968`$, $`0.990451`$, delay $`1.732358`$) and the author's ($`0.963964`$, $`0.990450`$,
$`1.732312`$) differ by at most $`2.7\times 10^{-5}`$, relative, and the limits of G1 (d) hold
against either. The prediction is for the massless mode alone, so the agreement also says that
the massive modes add nothing visible to the face field at these receivers.

## 3. The author's record, checked

**Pins and times, from the commit record of the author's branch.** #840 merged at 18:50:28 UTC
on 2026-12-24.

| Commit | Time (UTC) | What it pins |
| --- | --- | --- |
| `c93e5d16` | 19:03:56 | Solver, dipole reference, audit script, replay: the pin ahead of execution |
| `38fecd09` | 19:21:23 | The solver alone changes (the low-memory form, after the first launch stopped for memory on `R2 A1_py`) |
| `fe389142` | 21:00:16 | The raw records; the replay, changed after the runs |
| `6f2ade8c`, `0768eb8a` | 21:03:33, 21:08:30 | Two more changes of the replay |

The audit script and the dipole reference are the same files at all five commits, and the raw
records are the same files at the last three. The stated run time, $`5{,}699.9`$ s, fits between
the second and the third commit ($`5{,}933`$ s). The replay grew from $`29{,}722`$ bytes at the
pin to $`55{,}747`$ bytes in this pull request, whose copy is the file at `0768eb8a`. The first
launch had completed both `R1 A1` runs; the note gives their readings, which equal those of the
final runs to the printed digits. A commit record cannot show which bytes a run used. Both
changes after the pin, of the solver and of the replay, are in the
[Deviations Log](../tasks/m13_7_task_details.md#deviations-log).

**The reading of G4B.** The replay pinned ahead of execution applied the energy limit of G4B to
all four `B2` runs. The coarse run `R1 B2_warped` reads $`1.028\times 10^{-6}`$ against
$`10^{-6}`$, so that replay scored Row 30 INCONCLUSIVE, NUMERICS. After the runs the author
changed the replay to apply the limit on the two `R2` runs, and discloses this in the note with
both outputs. Two things weigh against the change: § 5 of the plan makes the pinned replay part
of the delivery, so it is the best evidence of how the author read G4B before the runs, and the
reading that passes was adopted after the result was known. We still read the verdict from the
plan, because the plan is the registration and its clause is plain: "On `R2` `B2_warped` (zero
4D mass term!, projected onto $`\psi_1^{\mathrm{Dir}}`$): energy drift $`\lt 10^{-6}`$". It
stands in the text as first filed (`3700b188`), and the amendments before the merge did not
touch it; G3 words its energy limit "across ALL B1 runs", and G1 and G2 state theirs before they
name a grid. The limit lies on `R2 B2_warped`, which reads $`3.3\times 10^{-7}`$, and Row 30
passes. The miss on the coarse run is $`2.8\%`$ of a limit the plan does not put on it, on a run
whose gap is within $`6.7\times 10^{-4}`$ of the level. Our reader prints both readings.

**The replay.** A separate agent read all 1,116 lines; nothing of it was run. It reads two JSON
files and writes nothing. Three things a reader of the note should know:

1. It recomputes the receiver observables, the frequencies, the fits, the residual, the controls
   and the refinement from the recorded series. The scalars listed in § 1, and the continuum
   reference, it reads ready-made. The G5 row of the plan asks the replay to recompute all gates
   "directly from raw time series"; for those scalars, G2 (a) among them, the records leave
   nothing to recompute from. Priority 2 names a replay that "does not reproduce a gate". The
   replay returns the pass of every gate, the scalar ones from the stored numbers, so no gate
   is left unreproduced and priority 2 is not met; the unmet wording of the G5 row is in the
   Deviations Log.
2. For Row 29 it tests a mismatch with the stored summary before three checks of priority 1
   (the wrong-model control, the refinement and G1 (a), (b)), so a record that failed one of
   those and also disagreed with its summary would be scored at priority 2. It refines `A1` on
   one polarization and on the largest of the three errors, and leaves out the bulk level. None
   of this changes a verdict here: our reader takes each pair by itself and both polarizations.
3. Its 20 fixtures (the file's header says 18) all start from records that the script generates
   itself. Three of the five audit records of the clean case are copies of the primary's, and a
   fourth is a copy with one value changed.

**The nonlinear residual.** As run, $`r(\varepsilon)`$ measures $`\pi_1/\varepsilon`$ against a
linear evolution started from the linearized seed $`\theta_1/\varepsilon`$. The plan asks for a
"solver-matched linear KG" evolution and does not name its start. The seed of the plan is
$`\pi_1 = \theta_1 \sin\lvert\theta\rvert / \lvert\theta\rvert`$, which differs from
$`\theta_1`$ at order $`\varepsilon^2`$ already at $`t = 0`$. We computed the residual against
three references, each with the $`\Delta_4`$ symbol and the RK4 step of the run:

| Reference, on `R2` | $`r(0.04)`$ | $`r(0.02)`$ | Ratio |
| --- | --- | --- | --- |
| The linearized seed (as run; equal to the stored value to $`10^{-9}`$) | $`6.859\times 10^{-5}`$ | $`1.715\times 10^{-5}`$ | $`0.249987`$ |
| The same, at the first sample alone | $`1.2385\times 10^{-4}`$ | $`3.0964\times 10^{-5}`$ | $`0.2500`$ |
| The seed itself, and equally the run's own first sample | $`1.5125\times 10^{-4}`$ | $`3.7814\times 10^{-5}`$ | $`0.250011`$ |

A linear equation of motion follows the third reference exactly, and against the first it would
still read a ratio of $`1/4`$, from the shape of the seed alone. So the gate as run cannot tell a
nonlinear equation from a linear one. Measured against the seed itself, the residual is not zero
and scales as $`\varepsilon^2`$ to four digits, on both grids: the nonlinear terms of the
equation are in the record. Which of them (the constraint of the target sphere, $`E_4`$,
$`\omega`$) the records do not separate. The first sample of each run equals our own
construction of the seed's modes to $`2\times 10^{-16}`$. We approved this gate at the review of
the plan and wrote in "What the gates read" that it reads the nonlinear terms; the Deviations
Log now says what it reads.

**Equal values across runs.** The massive levels of the audit and of `R2` agree to eight digits
because both use the same $`s`$ grid of 97 nodes and the level is read at $`k = 0`$, where the
order of the $`x`$ derivative does not enter; the gap of `B2_warped` is the intercept of its
fit, and agrees as closely. So on those two readings the audit does not test the $`s`$
discretization separately. The two polarizations of `A1` are mirror images, and `A2_face` and
`A2_bulk` share the massless mode: with no face term at all, `A2_bulk` returns the same photon
fit.

**Corrected in the note at the merge**, each from the shipped data: the level of `R1 A2_bulk`
($`0.859081`$, printed $`0.859075`$) and the Gauss diagnostic of the two `R1 B1` runs
($`0.057`$ and $`0.058`$, printed $`0.041`$).

**Not reproduced, and left as printed.** Some values of ungated runs in the note's tables do not
come out of the raw records with the plan's estimator, whichever padding is used, and the
summary does not hold them: the fits of the two `B1_eps` runs (on `R1`,
$`m_{\mathrm{fit}}^2 = 2.28301`$ printed against $`2.28322`$; on `R2`, $`2.28191`$ against
$`2.28213`$) and held-out errors of `R1`, of the flat control and of the audit (for `R1 B1_m2`,
$`2.13\times 10^{-3}`$ printed against $`1.66\times 10^{-3}`$; for the audit's `B2_warped`,
$`2.7\times 10^{-8}`$ against about $`5\times 10^{-9}`$). No gate reads them. Where they come
from is a question to the author. Also left: "agree to 15 digits" for the two polarizations,
which holds for the impedance and the delay.

## 4. The decision on the rows

[The bar](../../../../../MODELS.md#summary-status): "A cell reports what the model's own process
returns. A property fixed by what the model declares before any run (an assigned integer, a
calibrated value, a symmetry of the declared field or cell) is recorded in the cell's text and
earns no icon: a declared or installed source is inherited, and the row moves when its
observable is computed on the model's own process in-platform." Partial is for a property that
"comes out with something still supplied (a value the model is calibrated to earns nothing by
itself; a state the process returns once that value is set can), or with part of the row open".
The rows' tests are "Maxwell recovered; transverse waves at c" and "emergent
$`\omega^2 = k^2 + m^2`$ for matter waves".

**Both rows move to partial**, with the caveat in each cell.

**Why they move.** Each row's observable has now been computed on the column's own process, in
a run registered in this repository whose raw records we recomputed: two transverse
polarizations at c, and the relation $`\omega^2 = k^2 + m^2`$, each read in a time evolution.
The declared pieces (the Maxwell term, the pion mass, the operator and its interval) earn
nothing here. What earns the partial mark is the row's observable computed in time, which is the
second half of the same sentence of the bar: "the row moves when its observable is computed on
the model's own process in-platform". The column's scoring rule says the same under "What moves
a row" ([canonical page](../m13_theory_canonical.md) § 8): "Its observable computed on the
column's own process in-platform, with the supplied pieces named". On these rows M6's cell
states the rule: "Declared, not returned", moving with "a propagating transverse mode at c
computed under the certified v11 spec". M5's mark applied it: its partial mark on the
Klein-Gordon row rests in part on vacuum branches that follow the relation "as the declared
action implies", returned by a time evolution, and also on readings about a relaxed state. The
bar's definition of not yet tested, "nothing runnable returns it yet", no longer describes these
two rows.

**What "in-platform" means here.** The runs were made by the author, on the author's compute,
under a plan registered here, and we recomputed the gates from the raw records. We ran no
evolution of our own, unlike M13.2 and M13.3. Two things of ours stand beside the records, both
posted in the review of #840 before the runs: the dipole solution of § 2, and the linear limits
of the declared equations on the `R2` grids, which the runs meet.

| Reading on `R2` | Posted before the run | Run |
| --- | --- | --- |
| `B1`, error of $`c_{\mathrm{fit}}^2`$ | $`5.9\times 10^{-4}`$ | $`5.85\times 10^{-4}`$ |
| `B1`, error of $`m_{\mathrm{fit}}^2`$ | $`2.3\times 10^{-4}`$ | $`2.29\times 10^{-4}`$ |
| `B1`, held-out error | $`7.8\times 10^{-4}`$ | $`7.83\times 10^{-4}`$ |
| `B2`, error of the gap | $`3.0\times 10^{-4}`$ | $`2.96\times 10^{-4}`$ |

**Why partial, and not validated.** Each test has a half that the run does not meet.

- **Row 29, "Maxwell recovered".** Maxwell is run, not recovered. The canonical page declares
  the field and its speed: the Neumann condition "selects the flat massless 4D photon
  ($`v_g = c = 1`$ ...)" (§ 3.1). The ledger lists a "positive face EM kinetic matching input"
  that supplies $`99.1\%`$ of $`1/e^2`$ (§ 6); it sets the strength of the coupling and not the
  wave, since `A2_bulk`, which has none, returns the same photon.
- **Row 30, "emergent".** The relation is returned, and it is not emergent. In `B1` the pion
  mass is an input of the ledger, and at these amplitudes, in the plan's words, "the fits of G3
  read the linear pion equation with the declared $`m_\pi`$". In `B2` there is no
  four-dimensional mass term and the gap comes out of the warped interval, but it is the first
  eigenvalue of the declared operator on the declared interval: the length follows from the
  cutoff ratio $`10`$, an input, and a static solve gives $`3.51946`$ without any run. Our own
  solve of $`-(a^2\psi')' = \lambda\psi`$ gives $`3.51947`$, and mass ratios $`1.6802`$ and
  $`2.3811`$ for the next two levels, the values the canonical page gives for the $`a_1`$ and
  the $`\rho'`$ against the $`\rho`$: the gap is the $`\rho`$ level of the tower, whose measured
  mass fixes the unit $`r_0`$ (§ 6). By the bar, "a value the model is calibrated to earns
  nothing by itself": the value of the gap earns nothing, and what the mark records is the
  relation that the evolution returned.

**What the marks do not say.** No outcome of the physics was open in this run. Each part reads
linear waves about the vacuum with a declared wave operator, and every value the gates compare
with was fixed before any run: the speed, the two massive levels, $`m_\pi^2`$ and the two gaps
are printed in the plan, and the continuum dipole comes from a reference script pinned before
the runs. The plan's paragraph "What the gates read" goes through them gate by gate. The run
confirms the solvers against those values. Other cells on these rows describe such a field as
"installed, not emergent" (M8, M10) and say that its "free propagation reads an installed
field" (M12); that description holds here, and it is why the marks are partial and why the
cells say "run, not recovered" and "not emergent". Those cells stay where they are: on these
rows nothing has been run in-platform in those columns. The bar is one for every column, so a
registered time evolution of a declared wave is read the same way wherever it is run.

**What the run shows**, and the cells record: from compact current pulses, with no mode
preloaded, the solvers return the waves of the declared equations. The impedance of the face
field is within $`0.12\%`$ of the three-dimensional dipole solution at both receivers, with the
peak delay $`3.3\%`$ late on this grid; the massive level shifts between the face-coupled and
the bulk-only case; the pion fit and the gap land on their values.

**What can move them further**, in the words of the M8 cells on these two rows:

- **Row 29:** "a returned field whose equations are Maxwell's, with two transverse polarizations
  propagating at c".
- **Row 30:** "the dispersion of small perturbations about a selected state, read in a time
  evolution of the model's own matter dynamics, giving $`\omega^2 = k^2 + m^2`$ with the
  relation and $`m`$ returned, not installed".

Whether that is validated is decided at review, from the artifact.

**Routes.** We looked at two and offer neither as one that works, and we name a third that we
did not examine.

1. **The next levels of the tower.** The ledger lists $`m_{a_1}/m_\rho = 1.680`$ and
   $`m_{\rho'}/m_\rho = 2.38`$ as predictions (measured: $`1.59`$ to $`1.63`$, and about
   $`1.89`$). A run on those levels would read as `B2` does: they are levels of the declared
   operator, known from the static solve. It would not take row 30 further.
2. **The face term from the model's own content.** If the charged content of the wall produced
   the face term, the kinetic term that carries $`99.1\%`$ of the photon's $`1/e^2`$ would be
   the model's own, with the bulk term still declared. We checked the size only, with the
   textbook one-loop formula, in which a Weyl fermion of charge $`q`$ adds
   $`q^2/(24\pi^2)\,\ln(\Lambda^2/\mu^2)`$: for the five charges of the anomaly-free set
   ($`\sum q^2 = 220`$) a ratio of scales of $`10`$, the cutoff ratio of the probe, gives
   $`4.3`$, which is $`40\%`$ of $`10.81`$, and the full value needs a ratio of about $`340`$.
   One loop is a size estimate there and no more. Two premises are open, and the background
   page bears on the first: of `v0.1.0` it says that the wall's $`U(1)`$ of these five charges
   is chiral, with "no vectorlike electromagnetism", and of `v0.2.1` that a vectorlike wall
   electron with an input mass was added. Whether those charges couple to this photon, and what
   sets the lower scale for massless fermions, we cannot say. This is a question, not a route.
3. **Not examined: waves about the soliton.** One state has been returned in-platform so far,
   the soliton of M13.3. Small waves about it, read in a time evolution, are
   the kind of result the wording for row 30 describes. Whether they return a relation and a
   mass of their own we did not look at.

## 5. Not checked

The author's solver, audit script, dipole reference script and unit tests were not read and not
run; the low-memory form of the solver was not compared with the first. The fields behind the
samples are not in the record. The stored scalars and flags of § 1 were taken as stored. Whether
the runs used the pinned files is the author's statement. The figure was not regenerated.
