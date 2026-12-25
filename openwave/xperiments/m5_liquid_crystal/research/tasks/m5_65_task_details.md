# M5.65: the crossing of two lines at δ = 0.4, from relaxed states

> Opened 2026-12-01 when [M5.63](m5_63_task_details.md) was closed at its static stage: the crossing that M5.63 planned as its stage X continues here, under the author's answers of 2026-12-01 on discussion #186 ([discussioncomment-20044536](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20044536), 05:35 UTC, and [discussioncomment-20057093](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20057093), 15:23 UTC). Roadmap row: [`m5_roadmap.md`](../m5_roadmap.md). Thread record: [`m5_32_convo.md`](m5_32_convo.md). The runs it follows: part E of [M5.62](m5_62_task_details.md) and the static rows of M5.63.

**Status: parts T and N planned on 2026-12-25 ([the plan](#task-planning-2026-12-25-parts-t-and-n-one-go-with-the-second-part-of-m578)), joined from the author's ask of 2026-12-24; the crossing is a stub.** No plan was written when this document was opened; nothing runs before a plan, its audit and the user's go. The draft of the crossing inside M5.63 (its stage X, sections X.1 to X.15) was never frozen and never ran; it is superseded by the plan this task will write, and stays in that document as written.

## The ask

The ask is the one M5.63 opened with (the author's answer of 2026-11-30 to the interim post of M5.62, quoted there): a crossing of two lines of different class from "a pair relaxed at rest, with the stepper's controls repeated on that seed", on the action of M5.42 with $L_1 = 0.03$ and the time part of M5.47, with a same-class pair as a control and every core resolved. Two posts of 2026-12-01 fixed what M5.63 had left open (evidence, not resolution).

| Point | The Author's Words | What It Fixes |
| --- | --- | --- |
| The gaps | "For unequal gaps with resolved cores, δ = 0.4 is a compromise (gaps 0.6 and 0.4)." "Either is fine with us if the plan states the core radius in spacings." | the crossing runs at δ = 0.4, the choice recorded in M5.63 on 2026-12-01 |
| Which J to cross | "the split state, reported as such. It is lower, both tilt sizes reach it, and it is what we expected on 29 Nov" | the J/K rows start from the split state (an I line off the axis beside a K-like core) |
| A second row | "If it is cheap, keep the symmetric J crossing as a second row, labelled as a crossing from a state that is not the minimum." | an optional row from the untilted symmetric J structure, with that label |
| The core radius on a moving line | "contracted, as you propose, with both radii printed. Please gate on the contracted radius (at least about two spacings at γ = 1.25), so a speed that fails it drops out instead of being read." | the resolution rule reads the contracted core; a speed that fails it is not run or not read |
| OW62-E1 | "yes, at δ = 0.4 at each speed whose core stays resolved, with the equal-gap pair at δ = 0.5 printed beside." | the same-class pair is scored at δ = 0.4; the pair at δ = 0.5 is a print |

**The author's expectation, registered on 2026-12-01 and, in their words, "not yours to score":** "the K line passes or reconnects with the K piece (commuting classes), and its crossing with the I piece leaves a −1 tether, or two ½ lines of one class (I and K do not commute)." A plan quotes it beside the words of its rows and does not score it. The author restated it on 2026-12-01 at 20:34 UTC ([discussioncomment-20063697](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20063697)), naming this run "the M5.62 crossing": "Our registered expectation for the M5.62 crossing is unchanged: the K line passes or reconnects with the K piece, and the I piece leaves a −1 tether or two ½ lines of one class." Capstone 5.1 (Part I, Sec. I.0b), read that day, lists the crossing as the test of one of its routes to a protected proton in the 3×3 reading: "non-commuting lines cannot cross without a −1 tether".

## What the static rows of M5.63 hand over

All at δ = 0.4, half-width 12, read from the record of M5.63 (its sections S40.14 to S40.39); the end fields are local, with their regeneration commands in its section S40.23.

| Item | State On 2026-12-01 |
| --- | --- |
| The relaxed K lines and I lines | CONVERGED at spacings 0.3 and 0.25; $r_c$ 0.4926 and 0.4912 (K), 1.0199 and 1.0189 (I) |
| The untilted symmetric J structure | R-J40-030 CONVERGED, R-J40-025 LOOSE (gate 0.4 percent above the bar); K-like core $r_c$ 0.4831 and 0.4820, the band 3.21 to 4.47 |
| The split state | T-J40-030-a CONVERGED on a gate 0.6 percent under the bar: an I piece 5.01 to 5.10 from a K-like core 0.43 to 0.45 off the axis; the three other tilted rows LOOSE, with the same reads as prints |
| The resolution at rest | RES met at both spacings ($r_c / h$ 1.61 and 1.93 on the twin, 1.64 and 1.96 on the K line) |
| Whether the split state is lower | not read at δ = 0.4 under the frozen rule (LOOSE ends); printed: 10.6 and 10.7 percent below the twin at spacings 0.3 and 0.25 |
| The box | not read; printed: the piece 4.2, 5.0 and 6.3 from the core in half-boxes 9, 12 and 18, two of the three from LOOSE ends |

## What a plan has to settle

1. **An end rule for the static states.** In the runs of M5.63 of 2026-12-01, twelve of twenty-three relaxations (five of the twelve rows at δ = 0.4, five of the seven continued rows, two of the four box rows) stopped above the gate of $10^{-5}$ at stops where the optimizer no longer lowered $U$; on the rows at δ = 0.4 and the continued rows the restarts moved $U$ by at most $2.2 \times 10^{-11}$ of its value. A plan states, before its rows, what such a stop gives: a gate tied to the precision of $U$, another optimizer or precision, or a second test that a stopped end must pass; with a control that a state that is not an end fails it.
2. **The reading of the author's gate on the contracted radius.** The rule of M5.63 reads "every core spans at least about two spacings" as $r_c \ge h$, and for a moving line $r_c / (\gamma h) \ge 1$. At γ = 1.25 the K-like core of the twin then reads 1.29 spacings at spacing 0.3 and 1.54 at 0.25, and passes. Read as a contracted radius of two spacings it passes at neither spacing and asks a spacing of 0.19 or finer. The plan puts the two readings to the author with its default. Settled by the author's answer of 2026-12-02 (the section at the end of this document): the first reading.
3. **The start states of the pairs.** The split state is on record from one CONVERGED row at one spacing; the plan states how a pair with a split J is relaxed at rest at two spacings, in the box of the pairs, and which stored end it starts from; whether the symmetric J row is cheap enough to keep.
4. **The box.** The distance of the piece from the core followed the box in the prints of M5.63. The plan states the box of the pairs, what the piece's distance is in it, and what the crossing reads if the I piece and the K line meet before the cores do.
5. **The reader of the crossing on a split J.** The typed graph of the draft in M5.63 read a J structure with a ring; the split state has no ring and a second line. The words (PASS, RECONNECT, TETHER, BRIDGE and the rest) need their reachability shown in the geometry of the rows, for the K piece and for the I piece.
6. **The open findings of the fourth audit of the draft** (M5.63, the section on the author's answer on the gaps): a reconnection of two K lines whose corners still touch read BRIDGE; TETHER on a J/K row readable only at small separations; the critical path against the cap; the bound of one control of the stepper without a basis; a default start that the reachability checks never covered. Each is settled in the new geometry or shown not to arise there.
7. **The scoring of OW62-E1** by the table the author accepted on 2026-11-29, with the stricter reading printed beside it (the question EQ4 of the draft is withdrawn), at δ = 0.4, at each speed whose contracted core passes the gate.
8. **The stepper's controls on the relaxed seed**, the two that were not met on the analytic seed in part E of M5.62 among them.

## The author's answer of 2026-12-02: the gate is on the diameter, the box print reads as a pair pushed apart

The author answered the results post that closes M5.62 on 2026-12-02 at 06:55 UTC ([discussioncomment-20073321](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20073321); [thread record](m5_32_convo.md)). Two of its points bear on this task (evidence, not resolution), and its order puts [M5.64](m5_64_task_details.md) before it: "Order: M5.64 first."

| Point | The Author's Words | What It Fixes |
| --- | --- | --- |
| The gate on a moving core | "your default, the contracted radius of at least one spacing, both radii printed. My \"two spacings\" meant the diameter." | item 2 of the list above is settled: a speed is read while $r_c / (\gamma h) \ge 1$. On the twin's K-like core that holds up to $\gamma = r_c / h$ of 1.61 at spacing 0.3 and 1.93 at 0.25, and γ = 1.25 passes at both (1.29 and 1.54 spacings) |
| The print of the box | "As a print, the piece-to-core distance growing with the box (4.2, 5.0, 6.3 in half-boxes 9, 12, 18) reads like a pair pushed apart until the faces stop it, not a bound pair; we do not ask for more on it now." | no further box rows are asked. For items 3 and 4: on the author's reading the split state is two lines that repel, held at a distance the box sets, so the plan states the distance of the I piece from the K-like core as a property of the box of the pairs, not of the state, and says what a "J" row crosses when its two lines stand that far apart |

**After the record: the author's post of 2026-12-02 18:57 UTC.** In the answer to the plan post of [M5.64](m5_64_task_details.md) ([discussioncomment-20088379](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20088379); [thread record](m5_32_convo.md)) the author proposes a protected barrier "later (M5.65 or after)". It is filed as its own stub, [M5.66](m5_66_task_details.md); the scope of this task is unchanged.

## Held on 2026-12-13, behind the series M5.71

The author's answer of 2026-12-13 to the post on the medium under the field ([discussioncomment-20371335](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20371335); [thread record](m5_32_convo.md)) reads: "After M5.70, let your next runs go to the medium question. Hold the queued tasks meanwhile". This task was a queued task of that day. Its roadmap row moved from NEXT to BACKLOG, and it stays as written until the series [M5.71](m5_71_task_details.md) is reviewed or the author asks for it.

## Released on 2026-12-18

The series [M5.71](m5_71_task_details.md) closed on the author's answer of 2026-12-18 ([discussioncomment-20504117](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20504117); [thread record](m5_32_convo.md)): "The series stops, as its rule says, and the records stay." The reply does not name the held tasks: the reading made on OpenWave, on the user's decision, is that a hold given for the time of the series ended with it, and the roadmap row returned from BACKLOG to NEXT. Nothing else on this page changed: the task was a stub at that date, and its place among the released tasks was put on the list of questions for the next post from OpenWave.

## Joined on 2026-12-25: two runs asked with version 5.0 of the chain paper

With version 5.0 of the chain paper the author named three runs "that would help most, if they fit into M5" ([discussioncomment-20705895](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20705895), 2026-12-24 19:12 UTC; [thread record](m5_32_convo.md); evidence, not resolution). On the user's decision of 2026-12-25 the open list does not grow, and two of the three joined this task, which holds the relaxed lines at δ = 0.4; the third joined the second part of [M5.78](m5_78_task_details.md). The crossing of two lines stays this task's last part, as written above, with no plan.

| Part | The Author's Words | What The Paper Says (version 5.0; [citations](../../theory/_CITATIONS.md); not checked) |
| --- | --- | --- |
| T, the tension | "The tension of a straight half-turn line about the charge axis, for δ = 0.4, 0.2, 0.1. We find 5.4 δ²." | p. 208: "Take the lengths 1, δ, 0. A half-turn line about the charge axis weighs 5.4 δ² per length", and a line about the middle or the short axis "weighs 1.9 to 5.3 (at δ = 0.4)"; the numbers are from a second solver, which the paper elsewhere describes as running a tensor with a connection of its own. p. 207: where an axis leans, a line "has no tension", for "every line of an axis whose tilts have no stiffness of second order". p. 204: of the three half-turn lines at the lengths 1, 0.4, 0, "the third such line falls apart into the other two" |
| N, the closed line without charge | "A closed line without charge, started from its time derivative. In a tensor field with a quadratic gradient term it splits into −1, 0 and +1. Does it in M5?" | p. 207: a closed half-turn line of the charge axis with one whole turn carries charge 1.0000; "without the turn it is gone after 2R/c"; "driven by its time derivative one closed line without charge splits into three, with −1, 0 and +1 turns. From the same M the reversed derivative closes them". p. 208: a line about the middle or the short axis, "closed to a ring", "is gone after about R/c with 57 to 81 % of its energy in light". The splitting run is cited from section 11.9 of the companion paper on beta decays; the deposited version 8.0 of that paper holds no such section, so the start of that run (the field and its time derivative) was not available when this plan was written |

## TASK PLANNING (2026-12-25): parts T and N, one go with the second part of M5.78

**Status of this plan.** Drafted on 2026-12-25. An independent AI agent tried to refute the draft and another checked its numbers and quotations against the record and the paper; their findings are folded into the text below. The go waits for the post of the plan on the thread and the author's answer. The crossing is not in this plan.

**Scope.** Part T reads the energy per length of a straight half-turn line about the long axis on OpenWave's action, term by term, at δ = 0.4, 0.2 and 0.1, with and without the quadratic gradient term, from upright and from leaning starts. Part N releases a closed half-turn line of the long axis without a whole turn, at rest and with a time derivative, and reads whether it goes, and whether it splits into closed lines with whole turns. Both parts and part Q of [M5.78](m5_78_task_details.md#task-planning-2026-12-25-the-second-part-q-what-holds-the-loop-of-a-charge-at-rest) run in one go.

### P1. The action, the names and the reading of "the charge axis"

The field is a real symmetric 3 × 3 matrix M on a cubic grid of spacing h, with the faces held. The static energy is that of [M5.42](m5_42_task_details.md) ([`m5_42_eq42.py`](../scripts/m5_42_eq42.py)), which the author accepted for the crossing on 2026-11-30:

```math
U = h^{3} \sum_{n} \Big[ L_{1} \sum_{i} \lvert \partial_{i} M \rvert^{2} + \kappa \sum_{i \lt j} \lvert [\partial_{i} M, \partial_{j} M] \rvert^{2} + v \sum_{k=1}^{3} \big( \mathrm{tr}\, M^{k} - c_{k} \big)^{2} \Big] = U_{2} + U_{4} + U_{V}
```

with $`c_{k} = 1 + \delta^{k}`$, so that the vacuum has the lengths 1, δ, 0 on the axes $`e_{1}, e_{2}, e_{3}`$; κ = v = 1; the mirror-averaged stencil. $`U_{2}`$ is the quadratic gradient term, $`U_{4}`$ the curvature term, $`U_{V}`$ a potential of the lengths. The time part is that of [M5.47](m5_47_task_details.md) ([`m5_47_evolve.py`](../scripts/m5_47_evolve.py), unchanged): with $`R = \partial_{t} M`$,

```math
T = h^{3} \sum_{n} \Big[ L_{1} \lvert R \rvert^{2} + \kappa \sum_{i} \lvert [R, \partial_{i} M] \rvert^{2} \Big], \qquad E = T + U
```

stepped by the fourth-order Runge-Kutta scheme on (M, p), $`p = \partial T / \partial R`$, the outer shell of nodes held.

| Name | Meaning On OpenWave |
| --- | --- |
| the long axis | $`e_{1}`$, the eigenvector of the largest length |
| a line of class I, J, K | a half-turn line about $`e_{1}, e_{2}, e_{3}`$: once around it the two other axes turn by half a turn ([M5.62](m5_62_task_details.md), part E) |
| the gap of a line | the difference of the two lengths it turns: δ for I, 1 for J, 1 − δ for K |
| a half-turn line of the long axis | a line around which the long axis itself comes back reversed: class J or K |
| a whole turn along a closed line | the degree of the long axis on a closed surface around the line, read up to its sign |

**The reading used, put to the author as a question.** "The charge axis" is read as the long axis. The line of part T is then class I, whose gap is δ, which is what a weight proportional to δ² asks for; the paper's 1.9 to 5.3 for the two other lines at δ = 0.4 is 5.4 times the squares of their gaps, 0.36 and 1. The closed line of part N is a closed half-turn line of the long axis: at δ = 0.4 that is class K, since the one converged tilted row of [M5.63](m5_63_task_details.md) at that δ showed the J line falling apart into an I line and a K-like core, as page 204 of the paper reports for the author's own lines.

### P2. Part T: the rows

The instrument is that of stage S40 of M5.63: L-BFGS-B on the six components from the analytic line of class I along x (core blend $`r_{s} = 0.6`$ at δ = 0.4, scaled as below), all six faces held at the untilted seed, at most three restarts ([`m5_63_s40_run.py`](../scripts/m5_63_s40_run.py), `run_cont`). That script fixes its gate, its restart tolerance and $`L_{1}`$; the new driver, `m5_65_t_run.py`, carries the same continuation with those three numbers as arguments, lists the rows, adds the reader's window for δ = 0.2 and 0.1, and logs the energy by term, the gate, the lean and the largest change between neighboring free nodes every 100 iterations. The iteration cap is 10 000 per row.

| Family | Rows | δ | $`L_{1}`$ | Half-Width H | Spacing (Nodes Per Side) | Start |
| --- | --- | --- | --- | --- | --- | --- |
| the box ladder | T40-09, T40-12, T40-18 | 0.4 | 0.03 | 9, 12, 18 | 0.3 (61, 81, 121); T40-12 also at 0.25 (97) | upright; T40-12 also leaning by 0.3 |
| the scaled rows | T20-24, T10-48 | 0.2, 0.1 | 0.03 | 24, 48 | 0.6 and 0.5; 1.2 and 1.0 (81 and 97) | upright |
| the fixed box | T20-12, T10-12 | 0.2, 0.1 | 0.03 | 12 | 0.3 (81) | upright |
| without the quadratic term | Z40-12, Z40-18 | 0.4 | 0 | 12, 18 | 0.3 (81, 121); Z40-12 also at 0.25 (97), from the same three starts | upright, leaning by 0.1, leaning by 0.3 |
| without the quadratic term, smaller δ | Z20-12, Z10-12 | 0.2, 0.1 | 0 | 12 | 0.3 (81) | upright and leaning by 0.3 |

T40-12 upright at both spacings is the stored pair R-I40-030 and R-I40-025 of M5.63 and is read, not rerun. In the scaled rows the box, the spacing and the blend are those of T40-12 multiplied by 0.4/δ.

**A leaning start.** The upright seed keeps the long axis along the line at every node, and the energy cannot move it off: the components that would lean it stay zero to rounding in the stored ends of M5.63. The paper's way for a line to lose its tension is an axis that leans. So a leaning row starts from the seed turned about y by the angle $`\varepsilon\, e^{-(r/2)^{2}} \cos^{2}(\pi x / 2H)`$, r the distance to the axis, ε = 0.1 or 0.3, with the faces at the untilted line. The sizes and the factor along the line are those of the tilt of M5.63, section S.4; the turn here is about y, with a width of 2. T40-12 leans at spacing 0.3 only; Z40-12 leans at both spacings. Every end and every stop is printed with its energy.

**The end rule (item 1 of the list above, for these rows).** Only an end that is CONVERGED by the rule of M5.63 gives a read. The gate is that of M5.63, $`10^{-5}`$ on the largest gradient entry over h³, multiplied by (δ/0.4)³, the factor by which the gradient of the turned components falls with δ, and the restart tolerance is multiplied by the same factor, so that a restart cannot stop above the gate by its own rule. An end that stops above the gate gives no read of a weight; the stopped-state readings that M5.63 printed are not used here. The rows Z are read at their cap by the rule of P4, whether or not they end.

### P3. Part T: the reads

| Read | Definition |
| --- | --- |
| the energy per length, by term | $`U_{2}, U_{4}, U_{V}`$ summed over the planes $`\lvert x \rvert \le H/2`$ (trapezoid, end planes at half weight), divided by H: the middle half of the box, the rule of the box rows of M5.63. At H = 12 it is the read of stage S |
| the core radius $`r_{c}`$ | reader (l) of M5.63 in the plane x = 0: the radius at which the azimuthal mean of the least gap first reaches $`g_{\ast} = \tfrac12 \min(\delta, 1 - \delta)`$, on radii from 0 to H/2 |
| the class | the holonomy on circles around the axis, reader (a) of M5.62: I around, 1 beside |
| the lean | the largest of $`\lvert M_{xy} \rvert, \lvert M_{xz} \rvert`$ over the middle half |
| RES | $`r_{c} \ge h`$ on the row itself |

### P4. Part T: what is stated before the run, the checks and the words

Away from its core an upright straight line of class I is a rigid half turn of the pair $`e_{2}, e_{3}`$: its two derivatives are multiples of one matrix, so $`U_{4} = 0`$ there, the lengths are the vacuum's, so $`U_{V} = 0`$, and the quadratic term alone is left, with density $`L_{1} \delta^{2} / (2 r^{2})`$. Between the radii a and R that is

```math
\frac{U_{2}}{\text{length}} = \pi L_{1} \delta^{2} \ln \frac{R}{a}
```

So on this action, with its quadratic gradient term, the weight of an upright line grows with the logarithm of the distance to the wall. A weight of 5.4 δ² with no box then names a box, or an action in which that logarithm is cut off. That is the first question to the author (P10).

**With the quadratic term part T gives numbers, checks and one word.** The logarithm in the box is known before the run and is run as a check of the instrument (CT1 and CT5 of P5). The dependence on δ is not known in closed form: the potential carries a part in the third power of M that does not scale with the rest, and the curvature term changes the shape of the core, so neither the energy per length over δ² nor the core radius times δ is a constant.

| Item | Rule |
| --- | --- |
| printed, without a word | for every row the three terms per length, $`r_{c}`$, and $`T / (L_{1} \delta^{2})`$; between neighboring δ the exponent of the whole energy per length, in the scaled rows and in the fixed box |
| UPRIGHT IS LOWEST | T40-12 from its leaning start ends CONVERGED with an energy per length within $`10^{-4}`$, relative, of the upright end and a lean under 0.01 |
| LEANS | that end is CONVERGED, lower than the upright end by more than $`10^{-4}`$, relative, with a lean of 0.01 or more |
| no word | anything else: an end that is higher, an end that did not converge, a lower end without a lean. It is printed as found |

**Without the quadratic term a plan-time probe changed the words.** On 2026-12-25 the row Z40-12 was run from its upright start at spacing 0.3 for 1500 iterations ([`m5_65_probe_z_row.py`](../scripts/m5_65_probe_z_row.py); [output](../data/m5_65_plan_probes.txt)). The energy per length of the whole box fell from 0.0439 at the seed to a plateau of 0.016759, held from iteration 100 to 400 while the gate fell no lower than $`4 \times 10^{-4}`$ at the logged iterations. Then the row left the plateau and was still falling at the cap, at 0.01505, 10 percent under the plateau, the potential falling and the curvature term steady. With the fall, the largest change of an entry of M between neighboring nodes rose from 0.082, the seed's own value, to 0.30 at iteration 500 and 0.40 at the cap: the whole of δ within one spacing. The lean stayed zero, as it must from an upright start. So on this grid the upright line without the quadratic term leaves its plateau by a break. The curvature term does not see a gradient in which M changes along one direction only, so the field can jump across a sheet at no cost in that term. A CONVERGED end is not expected, and words that need one could not fire.

The words below replace them, read at the cap of 10 000 iterations. The plateau of an upright row is its energy per length at the smallest gate among its first 1000 iterations, logged every 100. A break is a change of δ/2 or more in an entry of M between two neighboring free nodes; the seeds read 0.082 and 0.068 at spacings 0.3 and 0.25.

| Word | Read On | Rule |
| --- | --- | --- |
| HOLDS UPRIGHT | Z40-12 at spacings 0.3 and 0.25, all three starts | every start ends CONVERGED within 1 percent of the plateau of the upright row of its spacing, with a lean under 0.01 and no break |
| LEAVES BY A BREAK OF THE GRID | the upright start of Z40-12 | at either spacing the energy per length at the cap is more than 5 percent under the plateau, with a break. It is a state the grid sets, and nothing is said by it about the continuum |
| LEAVES BY LEANING | the leaning starts of Z40-12 | at both spacings a leaning start is, at the cap, more than 5 percent under the plateau of the upright row of the same spacing, with a lean of 0.01 or more and no break |
| no word | | anything else, a fall with neither a lean nor a break among it; it is printed as found |

The second and the third word are read on different starts and can both hold; both are then stated. The upright start at spacing 0.3 already met the second word at iteration 1500 of the probe, so that branch is known before the run; what the run adds is the leaning starts, the finer spacing, the larger box, the smaller δ and the cap.

Printed without a word: for every row Z the energy per length by term, the gate, the lean and the largest change between neighbors every 100 iterations, at both boxes and both spacings; whether the fall is slower in the larger box; the same for δ = 0.2 and 0.1. No weight per length is stated for a row that has no end.

$`T / (L_{1} \delta^{2})`$ is OpenWave's number in OpenWave's units: at δ = 0.4 and H = 12 the stored row gives 11.49. It is not set against the author's 5.4, whose units, box and action differ.

**Known before the run (not blind).** The stored rows: 0.055144 and 0.055165 per length and $`r_{c}`$ of 1.0199 and 1.0189 for the I line at spacings 0.3 and 0.25; 0.196958 and 0.4926 for the K line. A probe of 2026-12-25 split the stored I line of the whole box into 0.0384, 0.0066 and 0.0118 per length for $`U_{2}, U_{4}, U_{V}`$. **The drafter's expectation, not scored:** an exponent a little under 2 in the scaled rows and above 2 in the fixed box, where the logarithm shrinks with the core; the upright line lowest with the quadratic term. Without the quadratic term the upright start is expected to read LEAVES BY A BREAK OF THE GRID, as the probe did; no expectation is written for the leaning starts, which are where a line that leans as page 207 of the paper describes could show.

### P5. Part T: controls (three tries each; a control not met gives no word from what it guards)

| Control | Input | Met When | An Input On Which It Returns The Other Answer |
| --- | --- | --- | --- |
| CT1, the log law | the analytic line of class I at H = 9, 12, 18, not relaxed; then the relaxed box ladder | the slope of $`U_{2}`$ per length in ln H over $`\pi L_{1} \delta^{2} = 0.015080`$ within 0.01 of 1 on the seeds (probe of 2026-12-25: 1.000, 1.000) and within 0.05 on the ladder | the analytic line of class K: 2.25 on both intervals (probe: 2.250, 2.250) |
| CT2, the terms and the continuation | the stored T40-12 end under the evaluator of M5.42; T40-12 upright at spacing 0.3 run again by the new driver with the gate and the tolerance of M5.63 | $`U_{2} + U_{4} + U_{V}`$ equals the stored U to $`10^{-12}`$; the rerun ends CONVERGED with U within $`10^{-9}`$, relative, of the stored end | $`L_{1}`$ set to 0.3: both differ |
| CT3, the lean and the break | the leaning seed at ε = 0.3; the upright seed with the field of one half-space (z above 3) turned by a quarter turn about x | the lean read is above 0.01 on the first and its energy is above the upright seed's; the second reads a break, a largest change of δ between neighbors | the upright seed: a lean of zero to rounding and a largest change of 0.082, under δ/2 |
| CT4, the reader's window | the analytic I line at δ = 0.2 and 0.1 with the scaled blend | class I around, 1 beside; $`r_{c}`$ within 8 percent of the closed form of M5.63 | a blend twice as wide: $`r_{c}`$ outside 8 percent |
| CT5, the logarithm between boxes | at δ = 0.2 and at 0.1, the scaled row of 81 nodes and the fixed-box row | the difference of their $`U_{2}`$ per length over $`\pi L_{1} \delta^{2} \ln (H_{\text{scaled}} / 12)`$ within 0.05 of 1; printed, and it guards no word | the same on the analytic K lines at those δ: 16 and 81 |

### P6. Part N: the seed, the rows and the default start

**On record.** [M5.20](m5_20_task_details.md) and [M5.20.1](m5_20_1_task_details.md) followed a closed vortex loop in time on the action and with the instrument of that series: every run unwound, in M5.20.1 nine at the lengths 1, δ, 0 and one at δ = 0, with the energy conserved in the closed boxes. The relaxed unit that [M5.47](m5_47_task_details.md) evolved holds one loop with a whole turn. No closed line without a whole turn was followed on the action of P1.

**The seed.** A closed line of class K in the plane z = 0.07 (set off the nodes), radius $`R_{0}`$, its axis through (0.11, 0.17), off the nodes. With Ω(x) the solid angle under which the ring's disc is seen from x, which jumps by 4π across the disc and tends to 0 far away:

```math
e_{1} = \cos \tfrac{\Omega}{4}\, \hat{x} + \sin \tfrac{\Omega}{4}\, \hat{z}, \qquad e_{2} = - \sin \tfrac{\Omega}{4}\, \hat{x} + \cos \tfrac{\Omega}{4}\, \hat{z}, \qquad e_{3} = \hat{y}
```

Around the core circle the long axis makes its half turn; far away the field is uniform, so the line has no whole turn. Ω is harmonic, so away from the core the seed is a rest state of the quadratic term for a turn in one fixed plane, and the curvature term vanishes there. At a distance d from the core circle the three lengths are those of the stored relaxed straight K line of M5.63 at the same distance from its axis (the azimuthal mean of its end at spacing 0.3), so that the core starts near its own rest shape.

**The grid.** δ = 0.4, $`L_{1} = 0.03`$, spacing 0.3, reads every 0.25. The time step is fixed by a pilot before any row: NR-30 and ND-8 run to t = 3 at steps 0.02, 0.01 and 0.005 in turn, and the largest step at which the energy of both moves by less than $`2 \times 10^{-4}`$ of E(0) is the step of every row; if none does, no row of part N runs.

| Row | $`R_{0}`$ | Half-Width (Nodes) | Start | Runs To t |
| --- | --- | --- | --- | --- |
| NR-30 | 3.0 | 12 (81) | at rest | 12 |
| NR-30-D, NR-30-B, NR-30-F | 3.0 | 12; 15 (101); 12 at spacing 0.25 (97) | at rest: half the time step; the larger box; the finer spacing | 12 |
| NR-30-L | 3.0 | 12 (81) | at rest, the seed turned about z by the angle 0.1 on half of the ring (the profile of the default start below) | 12 |
| NR-45 | 4.5 | 15 (101) | at rest | 15 |
| ND-2, ND-4, ND-8 | 4.5 | 15 (101) | the default start below, $`\omega_{0} = 2, 4, 8`$ | 15 |
| ND-4-D, ND-4-B, ND-4-F | 4.5 | 15; 18 (121); 15 at spacing 0.25 (121) | ND-4 at half the time step; in the larger box; at the finer spacing | 15 |
| NA | as given | | the author's start, if the answer to P10 gives it, by a dated amendment | |

A wave that leaves the ring, or the driven region two units outside it, and reflects at the held faces is back at the ring after 17.7 on the rows at $`R_{0} = 3`$ and after 16.7 at the earliest on the rows at 4.5, later than every last read.

**The default start (OpenWave's own, not the author's).** The frame is set turning about z on one half of the ring: $`\partial_{t} M = \Omega_{t}(x)\, [G_{z}, M]`$ with $`G_{z}`$ the generator of the turn about z and

```math
\Omega_{t} = \omega_{0}\; \tfrac12 \Big( 1 + \tanh \frac{x - x_{0}}{1} \Big)\; e^{-(d/2)^{2}}
```

$`x_{0}`$ the x of the ring's axis and d the distance to the core circle, set to zero on the shell. Around the core the long axis sweeps a half circle in its plane, so where the frame has turned once about z on one half of the ring and not on the other, the two arcs between them carry one whole turn each, in opposite senses. One turn takes $`2\pi / \omega_{0}`$, which is 3.1, 1.6 and 0.8 for the three strengths, against 4.5 for a wave to cross the radius. The start can wind the line up, with the energy put in by hand; a null on it says nothing about the author's start.

### P7. Part N: the reads and the words

| Read | Definition |
| --- | --- |
| the lines | the pierced plaquettes of the long axis and their connected sets, the reader of [M5.44](m5_44_task_details.md): a set of 8 or more is a line, with its center, radius and spread |
| the whole turns of a line | the degree of the long axis on a closed box surface of grid nodes around that line alone, the reader of [M5.46](m5_46_task_details.md): the smallest box that stays 1.5 away from every plaquette of the line and of every other line, enlarged by one spacing up to five times until it is liftable (no pierced triangle, gap above 0.2); a whole number up to its sign, or no number |
| the sense of two lines | the same read on a box around both: 0 for opposite senses |
| the resolution, printed | for a line read at two reads in a row: $`r_{c} / (\gamma h)`$ with γ from the rate of change of its radius, the quantity of the author's gate of 2026-12-02 for the crossing. It gates no word here: a line that closes at a speed near 1 falls under it before it goes, so the gate would void the event it guards. The rows at the finer spacing are the guard |
| the energies | T, U and E at every step |

A row gives a word only when its energy stays within $`10^{-3}`$ of E(0). $`t_{g}`$ is the first time from which no line is left up to the last read.

| Word | Read On | Rule |
| --- | --- | --- |
| GONE | NR-30 and NR-45 | $`t_{g} \le 3 R_{0}`$ on both. $`t_{g} / R_{0}`$ is printed beside the paper's 2 (p. 207) and its "about" 1 (p. 208) |
| GONE LATE | the same | no line at the last read of both, and $`t_{g} > 3 R_{0}`$ on at least one |
| STAYS | the same | at the last read of either a line of radius at least $`R_{0} / 2`$ is left |
| no word | | anything else |
| SPLITS INTO THREE WITH WHOLE TURNS 1, 0, 1 | each driven row | at reads spanning at least one unit of time: exactly three lines, whole numbers 1, 0 and 1 on the surfaces around each, and 0 on a surface around the two that read 1 |
| NO SPLIT | each driven row | at no read more than one line; whether the line goes is printed |
| other | each driven row | any other count or set of whole turns, reported as found, with no word |

GONE and STAYS are words for the line of the seed, whose third axis points one way everywhere; NR-30-L says whether a start off that plane ends the same (CN7).

### P8. Part N: controls (three tries each)

| Control | Input | Met When | An Input On Which It Returns The Other Answer |
| --- | --- | --- | --- |
| CN1, the stepper's record | the input of E1 of M5.47 | its recorded drift and ratio within 1 percent; the vacuum dispersion within 1 percent | the same input at twice the time step: a drift about thirty times the recorded one |
| CN2, the seed's quiet | the straight K line built as the seed is, from the lengths of the stored relaxed line, at rest, to t = 10 | the largest T per length under 2 percent of the line's energy per length | the analytic line with the blend $`r_{s} = 0.6`$ of M5.62: above 2 percent |
| CN3, the event | a manufactured field of three closed lines: two coaxial rings of radius 3 of opposite sense and a ring of radius 2 without a whole turn | three lines; 1, 1 and 0 on the surfaces around each; 0 around the first two (probe of 2026-12-25: met, at spacing 0.5, on a field without a core, with the angle of the ring taken in its meridian plane and not as the solid angle of P6) | two point sources of the same sign (`pair_field` of M5.46): 2 around both |
| CN4, the seed | the seed at $`R_{0} = 4.5`$ | one line of radius within half a spacing of 4.5; 0 on a liftable surface around it that stays at least 3 inside the faces (probe, under the conditions of CN3: met) | the ring opened from a hedgehog (`ring_field` of M5.46): 1 |
| CN5, the step | NR-30-D and ND-4-D | the same word as the row; $`t_{g}`$ within 0.25 where both have one, otherwise the same count of lines at the last read and the radius of each within one spacing; the energy drift at least 8 times smaller | a comparison of two rows |
| CN6, the box | NR-30-B and ND-4-B | the same word; $`t_{g}`$ within 0.5 where both have one, otherwise the same count of lines at the last read and the radius of each within one spacing | a comparison of two rows |
| CN7, the spacing and the plane | NR-30-F, NR-30-L and ND-4-F | the same word as the row; $`t_{g}`$ within 0.5 where both have one | a comparison of two rows |

A word of the rest rows needs CN1, CN2, CN4 and the four repeats of NR-30 (NR-30-D, -B, -F, -L); NR-45 has no repeat of its own and stands on those of NR-30. The word of ND-4 needs CN1 to CN4 and its three repeats (ND-4-D, -B, -F); ND-2 and ND-8 have no repeats of their own, and their words stand on the repeats of ND-4 and are stated so. The reversal control of the stepper (K5 of M5.62, part E) is not asked: the scheme damps content the grid does not resolve ([M5.47](m5_47_task_details.md)), and a seed that is not a solution turns part of its energy into motion at once, as part E recorded on its analytic seed of two lines.

### P9. The run budget, the parallel shape and the cut order

| Item | Value |
| --- | --- |
| part T at its caps | about $`2 \times 10^{11}`$ node-evaluations: 22 new rows of 61³ to 121³ nodes at 10 000 iterations, and the rerun of CT2 |
| part N at its caps | about $`4 \times 10^{10}`$ node-steps of four evaluations each: twelve rows, the pilot and the controls, at the smallest step of the pilot |
| part Q (M5.78) at its caps | about $`1.9 \times 10^{11}`$ node-evaluations |
| the fit | the three parts together fit one go, which is capped at 48 hours of wall time on one workstation ([roadmap conventions](../m5_roadmap.md#conventions)); the rate is measured on the first rows, before the rest are queued |
| the parallel shape | independent rows in a pool of single-threaded processes, the largest grids first; the dynamics rows in the same pool. No row is split inside |

| Cut, In This Order, If The Rate At The Go Asks For It | What It Withholds |
| --- | --- |
| the ladder QE of part Q at half-box 27 | the word of QE; the stored word of M5.44 for that coefficient stands |
| the ladder QD at half-box 27 | the word of QD; M5.44 gave that coefficient no word, and its radii stand |
| ND-8, then ND-2 | those two rows; ND-4 and its controls stay |
| T10-12 | its prints and its half of CT5 |

No control row is cut: a cut that would remove one removes the words it guards, and is stated so.

Sustained compute load: yes.

### P10. Questions to the author, with the defaults the run takes

| # | Question | Default |
| --- | --- | --- |
| 1 | On which action and in which box does a half-turn line about the charge axis weigh 5.4 δ²? On OpenWave's action, with its quadratic term, the energy per length of that line grows with the logarithm of the distance to the wall | the numbers of P4 are printed in OpenWave's units; no number is set against 5.4 |
| 2 | The start of the run in which a closed line without charge splits, as a formula or a file: the field and its time derivative at t = 0, the action and its couplings, the box. The deposited version 8.0 of the companion paper does not hold its section 11.9 | the default start of P6, stated as OpenWave's own |
| 3 | Is the charge axis the long axis, so that the line of part T is class I, the closed line of part N a closed half-turn line of the long axis (class K at δ = 0.4), and the charge of part Q the closed loop of the relaxed unit of M5.42? | yes |

### P11. Blindspot pass, consumers, and what this go does not do

| Risk | Guard |
| --- | --- |
| a reader trusted before it showed the other answer | every control of a reader names an input on which it returns the other answer; CN5 to CN7 are comparisons of two rows |
| a number set by the spacing or the box | two spacings on T40-12, Z40-12 and the scaled rows; the box ladder; NR-30-B, NR-30-F, ND-4-B |
| a stop read as an end | only CONVERGED ends give a read (P2) |
| a start that cannot reach the state in question | leaning starts in part T; NR-30-L in part N |
| a word that cannot fire, or is decided before the run | CT1, CN3 and CN4 were probed on 2026-12-25 with the readers of the run, under the conditions stated in P8; CN2 was not probed, and if it is not met in three tries part N does not run; the logarithm, known before the run, is a check without a word; the words without the quadratic term were rewritten twice at plan time, first because they needed an end the row does not reach, then because the first reading of the probe had missed its break |
| a start that manufactures the event | the default start is OpenWave's own and is named so; the rows at rest are the baseline; the energy put in is printed beside every driven row |
| a moving core the grid does not resolve | the rows at the finer spacing, NR-30-F and ND-4-F; the resolution is printed at every read |
| the long-axis reader on a field with a melted region | a read on a surface with a gap at or under 0.2 gives no whole number |

**Consumers.** The author's statements of pages 204, 207 and 208, read against OpenWave's action. The crossing of this task (the K line's blend and its quiet under the stepper, CN2). No cell of [`MODELS.md`](../../../../../MODELS.md) moves from this go: a line that splits is not a beta decay, and the row of the weak force is not read here.

**Not in this go.** The crossing; the author's own solver or files; any action but the one of P1; the share of a ring's energy that leaves as light; a continuum limit; a claim on what the lines are as particles.

**Research body.** The plan-time probes of 2026-12-25 are stored: [`m5_65_probe_terms.py`](../scripts/m5_65_probe_terms.py), [`m5_65_probe_loop.py`](../scripts/m5_65_probe_loop.py), [`m5_65_probe_slope.py`](../scripts/m5_65_probe_slope.py), [`m5_65_probe_rings.py`](../scripts/m5_65_probe_rings.py), [`m5_65_probe_z_row.py`](../scripts/m5_65_probe_z_row.py), with their [output](../data/m5_65_plan_probes.txt). The findings go in `m5_65_findings.md`; scripts `m5_65_t_run.py`, `m5_65_n_run.py`, `m5_65_reads.py`; a summary JSON and plots under `data/` and `plots/`; the heavy fields local, with their regeneration commands.
