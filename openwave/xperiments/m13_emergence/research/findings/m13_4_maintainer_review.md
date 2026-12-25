# M13.4 maintainer review: the verdict recomputed from the raw records, and what the series show at contact

> Task: [M13.4](../tasks/m13_4_task_details.md). The author's record is the
> [method note](m13_4_method_note.md). This note is the maintainers' side: the run states and the
> verdict recomputed from the raw records, what the series show at contact, the author's record
> checked, and the decision on the antimatter row, made at the merge of
> [#841](https://github.com/openwave-labs/openwave/pull/841) on 2026-12-24.
>
> **Verdict.** Every number recomputed agrees, and the registered verdict is the one the plan
> gives: INCONCLUSIVE, NUMERICS. Every annihilation run loses the hyperbolicity guarantee at
> contact, on both grids, in both boxes and in both solvers. The row stays not yet tested.
>
> **Scope**: the classical $`B = +1/-1`$ and $`B = +1/+1`$ pairs of the pinned
> $`\pi + E_4 + \omega`$ action of `P282`, on the grids, boxes and arms of the plan; it licenses
> "the registered run ended at INCONCLUSIVE, NUMERICS, with the limit on $`\eta`$ missed by
> every annihilation run" and does not license annihilation to radiation, its absence, a statement
> on the well-posedness of the model at contact, or any other row.

## 1. The verdict, from the raw records

The four raw result files at `vantasnerdan/emergence@7c777744` carry the SHA-256 of the
[receipt](../data/m13_4_receipt.json). Our own reader takes them as data and recomputes, from the
sampled series, what §§ 4 and 5 of the plan need. All 11 runs keep the plan's sampling times, with
no sample missing or doubled. The 121 values we compared with the shipped summary are equal.

| Run | $`\max \eta`$ | Tangency defect | State by the plan's limits |
| --- | --- | --- | --- |
| `R1 A_headon` | $`4.955`$ | $`1.56\times 10^{-3}`$ | `INVALID_NUMERICS` ($`\eta`$, tangency) |
| `R2 A_headon` | $`3.618`$ | $`8.9\times 10^{-4}`$ | `INVALID_NUMERICS` ($`\eta`$) |
| `R3 A_headon` | $`5.046`$ | $`1.66\times 10^{-3}`$ | `INVALID_NUMERICS` ($`\eta`$, tangency) |
| `G6 A_headon` | $`4.876`$ | $`3.7\times 10^{-10}`$ | `INVALID_NUMERICS` ($`\eta`$) |
| `A_gentle` on `R1`, `R2`, `G6` | $`3.418`$, $`3.581`$, $`3.356`$ | below $`10^{-3}`$ | `INVALID_NUMERICS` ($`\eta`$) |
| `C_rebound` on `R1`, `R2`, `R3`, `G6` | $`0.085`$, $`0.081`$, $`0.085`$, $`0.080`$ | below $`10^{-6}`$ | `RETAINED_OR_RESEPARATED` |

**Priority 1.** "Any required primary run missing/malformed or classified `INVALID_NUMERICS`":
the three required `A_headon` runs are. The limit is $`\max \eta \le 0.999`$.

**No second attempt.** It opens only if the failures are "ledger, mismatch, norm or tangency
limits", and "a loss of hyperbolicity ($`\max \eta \gt 0.999`$) stays
`INCONCLUSIVE — NUMERICS`, and its first time and place are recorded". They are, in the summary.

**The like-charge runs.** G5 passes on all four: the pair turns around at $`t = 1.7`$ with
$`d_{\min}`$ between $`0.536`$ and $`0.539`$, moves apart for $`4.3`$ and reaches
$`d_{\mathrm{late}}`$ between $`2.126`$ and $`2.151`$, with the degree at 2 throughout. The
separations, charges and degrees are read from the series; that two lumps are resolved in the late
window, and their half-box degrees, are flags of the record, taken as given.

Stored in [`m13_4_maintainer_recompute.json`](../data/m13_4_maintainer_recompute.json), with the
command in the [receipt](../data/m13_4_maintainer_receipt.json) and the code in
[`m13_4_maintainer_recompute.py`](../scripts/m13_4_maintainer_recompute.py).

## 2. What the series show at contact

`R2`, sample by sample ($`d_{\mathrm{meas}}`$, $`B_+`$, and the largest $`\eta`$ recorded for the
sample):

| $`t`$ | `A_headon`: $`d_{\mathrm{meas}}`$ | $`B_+`$ | $`\eta`$ | `A_gentle`: $`d_{\mathrm{meas}}`$ | $`B_+`$ | $`\eta`$ |
| --- | --- | --- | --- | --- | --- | --- |
| $`1.0`$ | $`0.699`$ | $`0.998`$ | $`0.094`$ | $`0.694`$ | $`0.998`$ | $`0.035`$ |
| $`1.6`$ | $`0.430`$ | $`0.990`$ | $`0.085`$ | $`0.517`$ | $`0.978`$ | $`0.062`$ |
| $`1.8`$ | $`0.382`$ | $`0.920`$ | $`0.236`$ | $`0.473`$ | $`0.884`$ | $`0.247`$ |
| $`1.9`$ | $`0.377`$ | $`0.783`$ | $`0.556`$ | $`0.462`$ | $`0.740`$ | $`0.486`$ |
| $`2.0`$ | $`0.394`$ | $`0.503`$ | $`0.988`$ | $`0.463`$ | $`0.479`$ | $`0.947`$ |
| $`2.1`$ | $`0.420`$ | $`0.163`$ | $`2.072`$ | $`0.499`$ | $`0.160`$ | $`3.162`$ |
| $`2.2`$ | $`0.346`$ | $`0.047`$ | $`2.988`$ | $`0.321`$ | $`0.083`$ | $`3.581`$ |
| $`2.8`$ | $`0.573`$ | $`0.028`$ | $`3.618`$ | $`0.576`$ | $`0.023`$ | $`2.090`$ |
| $`3.0`$ | $`0.784`$ | $`0.012`$ | $`1.309`$ | $`0.792`$ | $`0.010`$ | $`1.710`$ |
| $`3.2`$ | $`1.129`$ | $`0.005`$ | $`0.388`$ | $`1.086`$ | $`0.005`$ | $`0.285`$ |

**The limit is crossed gradually, and for about one time unit.** On `R2`, $`\eta`$ roughly
doubles from sample to sample between $`t = 1.7`$ and $`2.1`$ and stays above 1 until after
$`t = 3.0`$; on the other runs it is back under 1 at $`t = 3.0`$. The first crossing comes while
the charge is being lost, and the largest value of `A_headon` comes later, at $`t = 2.6`$ to
$`2.8`$. Nothing in the series is tied to a sample time.

**The finer grid of this run did not bring it under the limit.** The largest values are $`4.95`$
and $`5.05`$ at $`h = 0.0625`$ ($`4.88`$ with sixth-order derivatives), $`3.62`$ at
$`h = 0.0417`$, and $`3.56`$ there at half the time step. Two spacings do not say where a third
would land.

**Neither did the lower speed.** `A_gentle` starts at $`v_0 = 0.15`$ and reads $`3.42`$ and
$`3.58`$. $`\eta`$ is $`0.67`$ to $`1`$ of the recorded $`\kappa_4 \lvert v_T \rvert^2`$, and the two
peak within two samples of each other, so the level follows the field velocity during and just
after the unwinding.

**The two arms share their clock.** $`1.20 - 0.50\,t`$ and $`1.00 - 0.30\,t`$ cross at
$`t = 1.0`$, so both pairs are at separation $`0.70`$ then, and both lose their charge one time
unit later ($`t_{\mathrm{ann}} = 2.001`$ and $`1.992`$). From $`t = 1.6`$ to $`2.1`$ the slower
pair is the farther apart and has lost more charge. `A_gentle` therefore does not test the timing
separately. An arm that reaches $`0.70`$ at another time would.

**The invalid runs agree with each other.** $`W_{\mathrm{comm}}(S_2; T)/H(0)`$ lies between
$`0.983`$ and $`0.992`$ on the four `A_headon` runs, $`t_{\mathrm{ann}}`$ between $`1.9996`$
and $`2.0028`$, and the share of energy at high wavenumber falls from $`1.8\times 10^{-2}`$ to
$`3.2\times 10^{-3}`$ from `R1` to `R2`. The plan registers none of this as a test of
hyperbolicity, so it changes nothing in the verdict.

## 3. The author's record, checked

**The solver pin.** The plan merged at 13:25 UTC. A first solver was pinned at 13:37, a run of
`R1 A_headon` was started on it, and it was stopped and discarded when the audit agent found a
sign error in the seam flux. The corrected solver was committed at 13:49 and the record at
17:59; the reported run time fits between the two, closely. The correction flips the sign of
$`F_{\mathrm{seam}}`$, which is at most $`3.5\times 10^{-8}`$ at $`T`$ in every run, against
limits of $`0.05`$ on it and $`0.25`$ on the charge balance: no state could turn on it. The same
commit moves the gathering of the 26 shell points to the GPU, which the note describes as the
same arithmetic; we did not check that. The discarded run is now a row of the task page's
Deviations Log. How far it had got, and whether any of its output was read, is asked in the
approval.

**What was read.** The four raw files, as data. The replay script, in full as text, by a
separate agent. None of the author's code was run, and the solvers in the author's repository
were not opened.

**The replay script.** It reads JSON and writes nothing, and it reaches the verdict by the
plan's rule: $`\max \eta \gt 0.999`$ makes a run invalid, and an invalid required run is
priority 1. Beyond that path it is weaker than §§ 4 and 6 of the plan describe:

| What the replay does | What the plan asks |
| --- | --- |
| Takes the code-fidelity flag, the unit tests' `all_passed`, the Parseval `valid` flag, the lumps and the admissible cuts as given | "no stale summary booleans" (§ 4) |
| Reads the ledger and the `S2` mismatch ready-made | Both follow from $`H`$, $`E_{\mathrm{abs}}`$, $`E_{\chi_2}`$ and $`W_{\mathrm{comm}}`$ in the same samples |
| Checks the first time, the last time and that the times increase, so a missing sample passes | "no missing or duplicate times" (§ 4) |
| Compares the flux and $`B_{\mathrm{left}}`$ of the two time-step runs at the last sample only, and does not read their $`\eta`$ | "matched-time" agreement; G2 covers these runs |
| Has no code for the second attempt | § 5 registers it |
| In its 14 fixtures the two time-step runs are copies of one series and `R1`, `R2` and `R3` come from one generator, so no fixture makes G3, G4 or a time-step difference fail | "exposing mutations" (§ 6) |

Our reader recomputes rows two to four of this table, and the recomputed ledger and mismatch
equal the stored ones. Like the replay, it takes the flags of the first row as given.
`dt_ok = true` in the summary means that the two runs agree; both cross the limit on $`\eta`$
($`3.62`$ and $`3.56`$).

**Unit tests.** The "drop" and "flip" errors of the magnetic-force test equal $`1 - e`$ and
$`2 - e`$ exactly, with $`e`$ the base error, so they add nothing to it.

**Two sentences of the note, corrected at the merge.** The two-shell lag is $`3.35`$ and
$`3.65`$ on the four `A_headon` runs and on `G6 A_gentle`, not on every run. `G6` is another
solver on the grid of `R1`, not a third step of refinement, and its $`H_{\mathrm{defect}}`$ is the
largest of the four. Left as printed: the final charge of `R3 A_headon` is $`8.9\times 10^{-6}`$,
where the note gives $`0.00000`$ for all runs; and "below $`0.4`$ by $`t = 3.2`$ and $`0.05`$ by
$`t = 4.0`$" holds on `R2` and `G6`, while `R1` and `R3` read $`0.42`$ and $`0.06`$ there.

**Not gated, for the record.** On the four like-charge runs the 26-point quadrature of the
flux through `S2` is $`2.6`$ to $`2.7`$ times the flux of the full grid; on the annihilation runs
the ratio is $`0.94`$ to $`0.98`$.

## 4. The decision on the row

[The bar](../../../../../MODELS.md#summary-status): "the row moves when its observable is
computed on the model's own process in-platform". The row's test is "pair annihilation to
radiation".

**The row stays not yet tested.** The plan's own rule for this outcome is "no physics claim
made", and the method note claims none. What the invalid runs show (the charge lost at
$`t = 2.0`$, $`98\%`$ to $`99\%`$ of the energy through the outer shell) is on the record as a
raw reading.

**What can move it.** A registered run in which `A_headon` is classified
`ANNIHILATION_TO_RADIATION` with valid numerics; the plan's priority 4 is enough for that, and
the row is decided at review, from the artifact. On this record two limits are missed: $`\eta`$ on every
annihilation run, and the tangency defect on `R1` and `R3`, a miss of the kind the registered
second attempt exists for.

**A question on the bound.** The plan calls $`\eta \le 0.999`$ sufficient and "not proof of
complex roots". We tested the symbol of § 2 of the task page on random states. Of 600 states with
$`\eta`$ below 1, none has a complex root in any of 400 directions, as the plan's proof says. Of
1,200 states with $`\eta`$ above 1, every one has a complex root in some direction; at
$`\eta = 3.6`$ the largest imaginary part is at least $`0.09`$. If that holds in general, the
bound is also necessary, and the cells that crossed it were not hyperbolic. The fields at those
cells are not in the record, so this is a test of the algebra and not of the run. The test is the
`--symbol-test` part of our script. If the bound is necessary, a run of this action whose
$`\eta`$ passes 1 at contact cannot have valid numerics, and the route needs a contact that stays
under the limit, or more than this action.

**Answered by the author (2026-12-24).** In a
[reply](https://github.com/openwave-labs/openwave/pull/841#issuecomment-8043952364) the author
gives an argument that the bound is necessary as well as sufficient: with $`G = X X^T`$ and
$`S = G - v v^T`$, $`\eta = \kappa_4 v^T (I + \kappa_4 G)^{-1} v`$ and
$`\det(I + \kappa_4 S) = \det(I + \kappa_4 G)(1 - \eta)`$, so $`\eta \gt 1`$ exactly when
$`S`$ has an eigenvalue below $`-1/\kappa_4`$, and a complex root then lies along a direction
built from the eigenvectors of $`S`$. Our check, in
[`m13_4_maintainer_bound_check.py`](../scripts/m13_4_maintainer_bound_check.py), added at the
merge of [#843](https://github.com/openwave-labs/openwave/pull/843): both identities hold to
$`5\times 10^{-12}`$ on 4,000 random states; of the 1,955 of them above the bound, each has
exactly one such eigenvalue; below the bound, at $`\eta = 0.90`$ and $`0.999`$, none of 400
states has a complex root in 400 random directions; above it, at $`\eta = 1.001`$, $`1.01`$,
$`1.10`$ and $`2.0`$, all 800 states have a complex root along the direction the argument
names, $`X^T e_3`$. We tested the statement and did not check the last step of the argument, the
passage from the rest frame to a real direction in the lab frame, line by line. In the author's
words, a later run for this row needs "a gentler channel that stays below $`\eta = 1`$ or more
of the 5D tower carried through contact". The first half of idea 1 below is answered, as far as our test goes.

**Ideas for the route, the author's to take or leave.**

1. Settle the question above first: a proof or a counterexample for $`\eta \gt 1`$, and the
   fields saved at the first crossing so that the roots can be computed there. If the roots are
   complex, that is a result about this action at contact, and it can be registered as one.
2. If the three-dimensional action is not hyperbolic through contact, look at what it leaves
   out. The pinned action keeps $`\pi`$, $`E_4`$ and $`\omega`$ of the five-dimensional theory,
   and the field velocity is largest during and just after the unwinding. A run that carries
   more of the tower through contact would test whether the loss belongs to the truncation. It
   would need its own hyperbolicity criterion, registered beforehand, and the canonical page's
   open tension on the full tower without the Chern-Simons term bears on it.
3. Give the second arm its own clock, so that the two arms test the timing separately: a pair
   that reaches separation $`0.70`$ at another time.

## 5. Not checked

The solver, the audit solver and their unit tests; the fields behind the samples; whether the
recorded $`\eta`$ of a sample covers every stage since the last one; the lump and half-box flags
of the record; the Parseval decomposition and the field-norm differences of the time-step test,
which were read and not recomputed; other speeds, separations and orientations of the pair.
