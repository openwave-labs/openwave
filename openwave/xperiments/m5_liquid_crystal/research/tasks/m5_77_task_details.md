# M5.77: the kick at 3/2 with the plain gradient term added

> Opened 2026-12-18 as a stub, on two answers of the author on discussion #186: the task was named on 2026-12-16 ([discussioncomment-20462443](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20462443)) and its terms were given on 2026-12-18 ([discussioncomment-20504117](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20504117)). Roadmap row: [`m5_roadmap.md`](../m5_roadmap.md). Thread record: [`m5_32_convo.md`](m5_32_convo.md). The run it follows: [M5.75](m5_75_task_details.md).

**Status: STAGED 2026-12-20 (UTC): the plan of the TASK PLANNING section below was audited in a fresh context, revised, rechecked and revised again (its Audits paragraph), and nothing runs before the user's go; since 2026-12-20 it holds three parts: the continuation of M5.75's descents, the kick with the plain gradient term, and the three items of [M5.76](m5_76_task_details.md) (the sections of 2026-12-19 and 2026-12-20). The author answered its open questions on 2026-12-19 (the section of that date).** The author named the task for one outcome of M5.75: "If M5.75 confirms this, the natural next task is the same kick with the plain term ½ tr(∂Q)² added, the term that M5.71.3 finds REPRODUCES." No plan was written when this document was opened; nothing runs before the result of M5.75, a plan, its audit and the user's go. The author's statements below are evidence, not resolution; the grades S and H are the author's own (derived or computed, a hypothesis).

## The terms the author gave (2026-12-18 UTC)

| Item | The Author's Words |
| --- | --- |
| the coefficient | "A rule rather than a bare number. Under uniform scaling with quartic $`a/R`$, potential $`b R^{3}`$ and gradient $`c R`$ (three dimensions), the gradient and quartic energies are equal at the old minimum $`R_0^{4} = a/3b`$ when $`c_* = \sqrt{3ab}`$. We propose the ladder $`c / c_* = 0.1, 0.3, 1`$." |
| the rung that bears on the claim | "The rung $`0.1`$ is the one that bears on our claim that the term is needed only for the directions the commutator does not price." |
| a size known before the run | "With the term, the virial reads $`E_2 - E_4 + 3 E_0 = 0`$, so each rung's size can be predicted before the run." |
| an expectation, dated before the run | "Our expectation, recorded before the run: on every rung the fall stops at a finite core (H)." |
| the line and its two vectors | "Yes: solve the line and its two vectors again with the term first." |
| the logarithm | "The logarithm is expected and acceptable, since it is the standard tension of a global winding (S)." |
| a check | "for the unequal pair $`\lambda_1 \neq \lambda_2`$ twisting with angle $`\varphi = w \theta`$, $`\tfrac{1}{2} \mathrm{tr} (\partial Q)^{2} = (\lambda_1 - \lambda_2)^{2} \lvert \nabla \varphi \rvert^{2}`$. So the line energy should read $`E(R) = 2 \pi K (\lambda_1 - \lambda_2)^{2} w^{2} \ln (R / r_c) + B`$. We suggest printing the fitted slope against this value as a check, and comparing the core energy $`B`$ across rungs." |
| where the kick can fall | the commutator "vanishes identically when all gradients commute: on every texture that depends on one coordinate only (walls), and on every texture whose twisting shares one axis"; "That second case includes a line's cross-section winding about the line. There the quartic is zero, and that is where the kick can fall (S)." |

## The algebra, checked at the desk (2026-12-18)

The statements above that are algebra were reproduced symbolically, with a control that fails on a wrong coefficient ([`m5_77_scaling_check.py`](../scripts/m5_77_scaling_check.py), ten checks): the old minimum $`R_0^{4} = a / 3b`$, the coefficient $`c_* = \sqrt{3ab}`$, the stationarity $`E_2 - E_4 + 3 E_0 = 0`$, the density of the winding

```math
\tfrac{1}{2} \mathrm{tr} (\partial Q)^{2} = (\lambda_1 - \lambda_2)^{2} \lvert \nabla \varphi \rvert^{2}
```

and the vanishing of the commutator on it at fixed eigenvalues. Nothing of the field was computed: no state was solved, and no number of the stored line enters.

**The same scaling on a line's cross-section.** The rule is written for three dimensions, and the kick of M5.75 is on a line. Per unit length, with the cross-section scaled by $`R`$, the quartic goes as $`R^{-2}`$ and the potential as $`R^{2}`$ (the page of [M5.75](m5_75_task_details.md)), with the old minimum at $`R_0^{4} = a / b`$, where both equal $`\sqrt{ab}`$; the plain term does not change with $`R`$ except through the logarithm of the wall's radius over the core's. So the analogue of the rule on a line is not a coefficient fixed by $`a`$ and $`b`$ alone: the gradient and quartic energies are equal at $`R_0`$ when $`K`$ times the gradient integral of the whole cross-section equals $`\sqrt{ab}`$, and that integral holds the core's own part and $`2 \pi (\lambda_1 - \lambda_2)^{2} w^{2} \ln (R_w / R_0)`$, so it depends on the wall's radius $`R_w`$ and on the core's profile. The stationarity in $`R`$ then reads, if the inner radius of the winding scales with the core,

```math
E_0 - E_4 = \pi K (\lambda_1 - \lambda_2)^{2} w^{2}
```

whose right side is half the author's slope. By it the term moves a line's core outward, where in three dimensions it moves a core inward. Two limits of these forms: they scale one profile as a whole, and a line's quartic comes from its core alone, since outside it, at fixed eigenvalues, the commutator of a winding about one axis vanishes, while it does not vanish where the eigenvalues change (check 8). This is a reading made at the desk from the author's own forms; it is not the author's statement, and the plan asks.

## What a plan has to settle first

1. **The rule on a line.** Whether $`c_*`$ is meant from the three-dimensional forms, or redefined for a line's cross-section, and from which numbers of the stored line $`a`$ and $`b`$ are read; the question goes to the author before the plan is frozen.
2. **What the three-term scaling leaves out.** The key of M5.75 carries a pin and the eigenvalue-gradient term beside the quartic; the plan states how each scales and whether the predicted size of a rung includes them.
3. **The second solve.** The line and its two vectors are stationary for the functional without the term, so both are solved again on every rung of the ladder before any kick.
4. **The wall.** With the term, a line's energy grows with the logarithm of the wall's radius; the words rest on falls counted from each run's own start, as in M5.75, and the plan states what the wall's radius does to the fitted slope and to $`B`$.
5. **The overlap.** The second item of [M5.76](m5_76_task_details.md) is a quadratic term on the minor block only; the plan states what each task reads that the other does not.
6. **The size.** Three rungs of the coefficient on the ladder of resolutions of M5.75, against one go.

## The continuation of M5.75's descents, joined to this task (2026-12-19)

[M5.75](m5_75_task_details.md) closed with no endpoint ([findings](m5_75_findings.md)): from both kicks and on all four resolutions the energy fell by 0.498 to 0.510 of the line's energy in 300 steps and was still changing, the change stayed at the kick's own numbers (3/2 and 0), and the ladder's rule, which had no outcome for that, read NOT DECIDED. On the user's decision the continuation is part of this task and opens no task of its own.

| Part | What It Is | What Its Plan Settles |
| --- | --- | --- |
| first: the functional of M5.75, no term added | the descents continued from the stored stops of M5.75 (the fields at the stops are kept with their sha256 in its summary) to an endpoint, or to a cap stated with what it can no longer show | the route (the record route crept at a small radius; the second route's pair-to-time run fell by 0.531 in 100 trust-region steps after its gradient phase, with its sampling check at 0.66 of its bar); a ladder rule with an outcome for a fall that stays at the kick's own numbers; the budget of one go |
| second: the plain gradient term | the ladder of three coefficients that the author gave, on the line solved again with the term | as written below |

**The author's condition.** The author named this task "If M5.75 confirms this", the expectation of a fall into the finest numbers every rung carries. M5.75's words give no statement on that expectation, and at its stops the two top numbers of each rung held at most 4.8e-08 of the change. Whether the second part stands as named, in what order the two parts run, and what the first part's endpoint would have to show, is asked of the author with the results of M5.75.

## The author's answers of 2026-12-19 (UTC)

The author answered the eight questions of the results post of M5.75 ([discussioncomment-20547756](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20547756); [thread record](m5_32_convo.md); evidence, not resolution). Five of them bear on this task.

| Question | The Author's Words | What It Fixes |
| --- | --- | --- |
| the order of the open tasks | "M5.77 part 1, with the added outcome of answer 3; then the Coulomb target (answer 8); then M5.78, M5.80, M5.79, and the rest as the roadmap lists them." | the first part of this task runs first |
| whether the second part stands | "Part 2 stands without waiting for part 1's endpoint. Its condition was that the fall runs where the commutator does not price, and M5.75 shows exactly that (commutator −0.01 of −0.50). The plain term prices those directions, so the ladder c/c\* = 0.1, 0.3, 1 tests whether it stops the fall. Expectation, registered before the run: the fall shrinks monotonically along the ladder and is below 0.1 E_line at c/c\* = 1." | the second part stands and does not wait for the first; one expectation dated before the run, which a plan quotes beside its words |
| what the continuation is read for | "Read the continuation for three outcomes. (a) A DEFORMED LINE: an endpoint on every rung, content ≥ 0.9 at ν = 3/2 and 0, f_top ≤ 1e-3, and the fall converged within 1e-2. This is acceptable as a ladder outcome. (b) MOVES TO THE GRID'S LIMIT, as written. (c) MOVES TO THE WALL, which the plan did not cover: the share of the change in the outer tenth of the radius grows along the run, and the fall rises when the wall goes from 8 to 12. Please store the radial profile of the change, the O2 readout, at every stop." | three outcomes for the ladder's rule, one of them new; a rerun with the wall at 12; the radial profile of the change stored at every stop, the one readout that M5.75 did not store |
| the coefficient on a line | "On a cross-section the plain gradient term is scale-free (2D Derrick). There c sets only the core radius, r_c ∝ √(c/a), and adds the logarithm. So label the 3D values as such (your default) and read the ladder as a ladder of core sizes, a factor √10 per two rungs. Each rung needs at least 3 radial points inside r_c at c/c\* = 0.1." | the three values of the three-dimensional rule, labeled as such; a resolution condition on the smallest rung |
| the slope of the stationarity relation | "Yours: E₀ − E₄ = πK(λ₁−λ₂)²w², half the log slope 2πK(λ₁−λ₂)²w². This is the virial dE/dλ = −S + 2E₀ − 2E₄ = 0 with S the log slope. Please read it at every endpoint as a check. Your check 8 is right too: inside the core the commutator is (λ₁−λ₂)(∇φ × ∇(λ₁−λ₂)) times the generator, not zero." | the relation of the desk check above stands and is read at every endpoint; check 8 stands |

**The author's reading of M5.75, which changes no word of it.** The fall is "a resolved deformation of the core, not a move to the grid's limit"; the term A2 and the pin pay for it, "so the descent runs in directions the commutator does not price"; the stored line's own counts of values below the band, 88, 136 and 184, equal $`4N - 8`$ in the number of carrying angles: "That is a band that grows with angular resolution, not a few modes. The line was never a local minimum of this discrete functional, and the ν = 3/2 kick picked one direction out of that band." "So a plain continuation may keep sliding rather than end, and whether an endpoint exists inside the wall is itself a question." The record of [M5.75](m5_75_findings.md) agrees on the numbers quoted; on the grid of twice the radial density its count is the one of the grid with the same angles.

**What the answers leave to the plan.**

1. **The place of the second part.** The order names the first part, then the Coulomb target of [M5.78](m5_78_task_details.md); the second part "stands without waiting". The plan's default: both parts under one plan, and the second in the same go if the budget of one go holds it.
2. **Two sizes the outcomes need.** "Converged within 1e-2" names no quantity and no pair of rungs, and "the fall rises" from the wall 8 to the wall 12 names no size. The plan states both with their reasons before any run, and a control that each can fail.
3. **No endpoint inside the cap.** The author's reading expects that a continuation may not end. The plan gives the ladder's rule an outcome for a descent that spends its cap, with what such a stop can no longer show.
4. **The wall at 12.** The line and its two vectors are solved on that wall first; the plan sizes the arm against one go.
5. **The grid on the smallest rung.** At least 3 radial points inside the core radius at the coefficient 0.1 of the rule's value; the plan reads the core radius on each grid of M5.75 and says which grids pass.
6. **The third part.** The three items joined below, sized at the plan; they run after the first two parts and take a go of their own if one go does not hold all three.

## The three items of M5.76, joined to this task (2026-12-20)

On the user's decision the open list does not grow and tasks are joined. [M5.76](m5_76_task_details.md) held three short items that the author placed "as one short task after the kick": whether a separable form is exact at zero coupling, whether a quadratic term on the minor block removes the trend there, and the sign of the kinetic operator of record on the lowest two vectors of one stored background. They read the stored line, its two vectors and the code of the kick, and the fifth point of § What a plan has to settle first already asks what the second item and the plain term each read. They are the third part of this task; the document of M5.76 stays as their record, and its row left the roadmap's NEXT.

## Gate

The result of [M5.75](m5_75_task_details.md), read against the author's condition; a plan, its audit, the user's go. If M5.75 does not read as the author expected, the task is put to the author again before any plan. It was put to the author with the results of M5.75, and the answers of 2026-12-19 lift that condition: what remains is a plan, its audit and the user's go.

## TASK PLANNING (2026-12-20)

This section governs the run. Its objects are M5.75's: key H-2 of M5.70's Hessian read (reading A2, $`K_\lambda / \sqrt{\kappa H}`$ = 0.051, δ = 0.03, ε = δ/10, the wall 8), its stored ½ line and its two stored vectors at ν = 3/2 on A24, A36, A48 and B24, and the stored stops of M5.75's descents; besides them, the same key's line solved on the wall 12 (part 1), the same key's line solved again with the plain gradient term (part 2), and for part 3 the stored line of the zero-coupling key H0-1 and the stored line of H-2 on A24. What is unchanged is cited by section of [M5.75's plan](m5_75_task_details.md#task-planning-2026-12-16) ("M5.75 § n") and of [M5.74's plan](m5_74_task_details.md#task-planning-2026-12-14-staged-the-words-are-fixed-before-any-kick) ("M5.74 § n") and not written again; what differs is written here. Equations (G1) to (G14), the controls C-15 to C-30, the readouts O13 to O18 and the probes Q10 to Q24 are this plan's; (E1) to (E7) name M5.74's equations and (F1) to (F8) M5.75's. The records of M5.70, M5.73, M5.74 and M5.75 are read only. The author's answers are evidence, not resolution, and no rule, bar or cap below is set toward the author's dated statements.

**Audits.** The plan was audited once in a fresh context: 4 blockers, 6 major and 5 minor findings, each checked before it was folded, by reading, in symbols, by arithmetic or on a toy (Q19 to Q22 and the audit's toys rerun). The blockers: the slope's bar of $`10^{-4}`$ was set at K = 0, where the far split relaxes exponentially, while at K > 0 the winding's tension pulls it in algebraically, by K/(2Hρ²), so that the fitted slope falls short of the closed form by more than the bar at K3 (now (G9) is checked against the slope with that tail, within 1e-5, and the closed form is printed beside); C-24's bar of 1e-10 was set against a linear interpolation that is 4e-5 off the closed form (now the interpolant's root by a second code path within round-off, and the closed form within 1e-4); the kinetic sign was fixed before the run by the block structure while § 12 said it was not (now disclosed with its derivation (G14) and its premises read as numbers, § 12); and FALLS FURTHER, NO ENDPOINT was close to given by the trails' own creep, while the blindspot pass claimed the clause caught it (now disclosed as the expected word, § 13, with three prints beside it). The major findings: the stationarity relation left out a flux at the held wall (now the wall term is written, both forms read, the bar set on a toy, and the check at endpoints made on the difference from the line); KEEPS THE TREND was predicted and not disclosed (disclosed, with a question); EXACT was a pointwise identity, stricter than "exact in the continuum" (now defined on the lowest value of the one-dimensional problem, with an infimum given its own reading); the cut order shortened part 1 before part 2 and named the cap as a number in the words (reordered; "the cap" in the words); a row of § 10 read "no statement" where a stop's fall can refute the size (now "differs"); part 2's cap had no stated basis (stated, with its consequence). The minor ones: the numbers of § 3 over all eight record trails, (F5) and the term, the continued run's radius bound and the counter of the radial check, the clauses marked as this plan's additions and § 13's list completed, C-22 (a)'s transition, an outcome for a sector solve that misses its end test, and C-16 on another library build. One finding was folded in part: the audit put the continued runs' radius bound at 4 to 64 times M5.75's; the stored states give 8 to 256 times, which is folded. Two points not from the audit were added: a question on the ladder of core sizes, and the direction in which a dilation lowers the energy at the stops (§ 13). A recheck of the revision in a fresh context closed 11 of the 15 findings and 4 in part, and found 2 blockers, 2 major and 5 minor points, all checked and folded. The blockers: the slope's tail left out the radial stiffness that A2 puts on the half-gap, $`2 K_\lambda w`$ with $`w = w_4(\delta, \varepsilon)`$ = 0.9999, 21 to 213 times K, so that a control would have failed on correct output (now the far field is derived with every term that acts on the half-gap, the predicted slope carries its $`\rho^{-4}`$ term, and the bars are set at ten times the readings of a toy with A2, Q23); and the first short read was close to given NOT EXACT by the stored values while the page suggested the other reading (now disclosed, and the read rebuilt on the symbolic residual as a function of the radius and on the stored gaps across the three zero-coupling keys and the grids, with a question on the limit meant). The major ones: the wall term and the width of the wall layer left out the same stiffness (both corrected, the wall form made a print, the check made on σ with a bar of ten times the toy's reading, and C-21's and C-23's known answers taken from the toy with A2); and the rules of part 2 without B24 and at a lowered cap were not written (written). The minor ones: the words that STATIONARITY MISSED removes, the wall arm run as 300 steps and a continuation under the wall 8 side's rules, and three numbers.

**Scope.**

| Part | In This Task | Not In This Task |
| --- | --- | --- |
| part 1, the continuation | the eight record stops of route R1 continued by R1 to the cap of § 3 on A24, A36, A48, B24; on A24 the two stops of the second seed, the stop of the second sign and the three stops with n = 0 continued as prints and as a code control; the wall arm: the line solved on the wall 12 on grid A, its two vectors at 3/2, both record kicks by R1 to the same cap on A24 | the stops of route R2 (§ 2); a second route; the wall 12 on A36, A48, B24; any other wall |
| part 2, the plain gradient term | (G6) at the three coefficients of (G7), on A24, A36, A48, B24 at the wall 8: the line solved again on grids A and B at each, its two vectors at 3/2, both record kicks by R1, cap 300 | the term on the wall 12; any other coefficient; kicks at other numbers |
| part 3, the three items of [M5.76](m5_76_task_details.md) | the separable ansatz at zero coupling, the quadratic term on the minor block at zero coupling, the sign of the kinetic operator of record on the two stored vectors of one background (§ 12) | a kick or a descent with the minor-block term; a dynamics |
| outcomes | the rule (G3) per record kick over the four resolutions, for part 1 and for each coefficient of part 2 | a continuum statement |

**Definition of done.** The words of §§ 7 and 10 given, or the control of § 14 that was not met named with its consequence; every readout of § 6 printed for every run, the radial profiles of O13 stored at every stated step and at every end or stop; the carries of §§ 4 and 9 on each line; the three readings of § 12; the summary JSON, the findings page and the figures written; the doc checker clean on every touched page; the files of M5.70, M5.73, M5.74 and M5.75 unchanged (C-29).

**Gating.** The plan's independent audit with its findings folded; the plan's post on the thread when the user sends it; then the user's go. Every question of § 16 carries a default that lets the task run, so the go waits on no answer, and an answer that comes after the run is recorded as a dated note and changes no word. The order of the three parts is the author's (answers of 2026-12-19): part 1 first, part 2 without waiting for part 1's endpoint, part 3 after both.

**Run budget.** Sized in § 15 in M5.75's units: about 5.9e9 sampled node-evaluations, 8.8e9 local-Hessian points, 1.7e7 ring projections, 2.5e5 banded factorizations and 3.8e5 triangular solve pairs at every cap, over 40 runs and part 3's three short items; one process for the controls, then a pool of at most 12 single-threaded processes. One go is capped at 48 hours of wall time; the plan aims at 30, and the cut order of § 15 applies if the projection passes 30.

**Blindspot pass.**

| Family | Risk Here | Answer |
| --- | --- | --- |
| unvalidated instrument | the continued run's start and its bookkeeping; the readouts O13 to O18; the outer-tenth share; the comparison of the two walls; the plain term, its gradient and Hessian; the sector solve with the term; the core radius and the grid condition; the slope fit; the stationarity reader; the three items' instruments | C-15 to C-28 and C-30, each with a known answer and a failing input, before any of it touches a stored stop or a solved line; C-16 shows that the new frozen set takes M5.75's own steps to the bit; M5.75's C-1 to C-5, C-8, C-9 and C-11 to C-14 rerun under the new identity as reproductions, and C-10 extended as C-29 |
| artifact read as result | a fall taken from the sampling; an endpoint set by the route; a clause met by the start; a wall effect that is the spread of the common perturbation; a slope set by the fit window | (F4) and (F5) unchanged; (F4) is blind to the new term, which is exact on the sampled angles, and (F5) reads its radial quadrature as it reads the commutator's (§ 8); one route, named in every endpoint sentence, with the second seed and the second sign as prints; § 13 lists every clause the stops meet; (G4)'s bar holds the second seed's spread; C-25 |
| unfalsifiable check | an outcome that the start already gives, as a cap spent again by a stop that only keeps creeping; a stationarity relation that holds by construction | FALLS FURTHER, NO ENDPOINT is the expected word (§ 13) and does not tell a further fall of the same creep from a faster or a slower one: three prints sit beside it (§ 5); the kinetic sign and KEEPS THE TREND are known before the run under stated premises, disclosed (§§ 12, 13), and the run reads the premises; the stationarity reader fails on the stored stops, which are not stationary (C-21) |
| resolution mistaken for accuracy | an endpoint or a fall read on one rung | every outcome asks the four resolutions and a fall converged across them; the wall arm is on A24 alone and says so in its license; the content by number and by radius at every stated step |
| ceiling-to-point creep | a cap spent read as "no endpoint exists"; a stop's fall read as the fall; three-dimensional values read as a line's | a stop's fall is a lower bound on the fall to any endpoint along the route, and its energy an upper bound on the lowest (F1) reachable from the kick; FALLS FURTHER, NO ENDPOINT licenses the descents up to the cap only; the coefficient is labeled three-dimensional (§ 8) |
| wrong diagnostic for the regime | a quadratic model trusted where the functional turns over; a virial read away from a stationary point; a dated expectation read off a capped run | the trust region's ratio q on every step (§ 3); (G5) checked at solved lines and endpoints only, with the held wall's term, and printed elsewhere; the expectations of part 2 are read from endpoints, and from a stop only where its fall, a lower bound, already refutes one (§ 10) |

**Consumers.**

| Consumer | What It Reads | Instrument Check It Needs |
| --- | --- | --- |
| the author's three outcomes for the continuation (answer 3) | the rule (G3) for part 1 and the words of § 7 | C-15 to C-21, C-30, M5.75's controls |
| the author's two dated expectations on the term | the outcome per coefficient and the table of § 10 | C-22 to C-25, C-21 |
| the author's checks: the slope, the core energy, the stationarity relation | (G5), (G9), (G10) at every solved line and endpoint | C-21, C-25 |
| the zero-coupling trend and the kinetic sign | the three readings of § 12 | C-26 to C-28 |
| the results post on the thread | the words, the falls, the readouts, the figures | all of § 14 |

**Research body.** The scripts `m5_77_continue.py` (the continuation, the wall arm and their readouts), `m5_77_plain.py` (the term (G6), its gradient and Hessian, the sector solve with it, the core radius, the slope fit), `m5_77_reads.py` (part 3), `m5_77_run.py` (the controls, the carries, the launcher, the readers, the rule (G3), the words) and `m5_77_report.py` (the summary, the figures) in [`../scripts/`](../scripts/), importing M5.75's [`m5_75_energy.py`](../scripts/m5_75_energy.py), [`m5_75_descent.py`](../scripts/m5_75_descent.py) and [`m5_75_run.py`](../scripts/m5_75_run.py) and what they import unchanged, beside the desk check [`m5_77_scaling_check.py`](../scripts/m5_77_scaling_check.py); the summary `m5_77_summary.json` in [`../data/`](../data/); the findings `m5_77_findings.md` beside this page; the figures `m5_77_continuation.png` (the fall along every continued descent and the wall arm, from the kick), `m5_77_profiles.png` (O13 at the stated steps), `m5_77_ladder.png` (the content by number per rung) and `m5_77_plain.png` (part 2's falls along the ladder of coefficients, the enclosed energy and its slope) in [`../plots/`](../plots/). The fields at the ends and stops stay local under `research/checkpoints/m5_77/run/`, with a manifest.

### 1. What is unchanged

| Item | Taken From | What Differs Here |
| --- | --- | --- |
| the energy (F1) with $`n_E = 3N`$, its gradient and Hessian (F2), the degrees (F3), the checks (F4) and (F5), O10 | M5.75 § 1 | part 2 adds the term (G6), exact on the sampled angles (§ 8) |
| route R1: the metric $`\mathsf M = \mathsf H_{\mathrm{line}} + 10 \ \mathsf G`$, the shift rule, the step along negative curvature with the seed w (generator 7578), the round-off rule, a sector's own minimum, the end test in its two grades | M5.75 § 4 | the start and the cap of part 1 (§§ 2, 3); part 2's metric is built on the line with the term (§ 9) |
| the kicks (E3) at s = 0.01, the common perturbation n (generators 7576 and 7577), the pre-test (E4) | M5.75 § 3, M5.74 § 3 | the wall arm and part 2 apply them to their own lines and vectors |
| the readouts O1 to O12 | M5.75 § 6, M5.74 § 5 | O13 to O18 added (§ 6) |
| the words' lists, the bars across resolutions, the two spectator choices | M5.75 § 7, M5.74 § 6 | the outcomes (G3); the end word's rule on two routes dropped (one route) |
| the controls C-1 to C-14 | M5.75 § 8 | C-1 to C-5, C-8, C-9 and C-11 to C-14 rerun under the new identity as reproductions of M5.75's readings; C-10 extended as C-29; C-6 replaced by C-30 for the continuation; C-7's return is not read again |
| the run rules, the memory rule, a code fault | M5.74 § 8, M5.75 § 9 | each stored stop's sha256 is checked before it is read (C-17) |

### 2. Part 1: the starts

The stored stops of M5.75 are the states at the stops of its runs, kept with the sha256 that its summary lists (`datasets_sha256`); C-17 checks each before it is read.

| Stop | Res. | Sha256 Of The Stop | Fall Φ / E_line At Step 300 | Role |
| --- | --- | --- | --- | --- |
| `R1_A24_dir+` | A24 | `5e9df64b38d6008b5605c227791279fc687ee10c53089f43e4b24a86db841a4e` | 0.5024 | record |
| `R1_A36_dir+` | A36 | `9445c31f0c8d4dd732626d6f496eb2dc940383e0dbcb9139c75809244351a705` | 0.4983 | record |
| `R1_A48_dir+` | A48 | `774036658769650556a7e912724af7813b9cdcf1edbc80de71e5f33d6b383104` | 0.4994 | record |
| `R1_B24_dir+` | B24 | `8ee4ba2195ce869bd0471cf437d2a4504b2749ae5acee31736511db69d1815e6` | 0.5 | record |
| `R1_A24_time+` | A24 | `b313b5e151dc2863e470a2dd8d5e516c1c66c9b041f373bc41d7b89479095405` | 0.5096 | record |
| `R1_A36_time+` | A36 | `3d14d58ae84ef082595b31dffcb50efa612863154fbba507412654574cbbfec2` | 0.5004 | record |
| `R1_A48_time+` | A48 | `a780b8655afc63ef6c8d04275262d429d90ba1a089127c9838ac495a1b229775` | 0.4992 | record |
| `R1_B24_time+` | B24 | `89f9ea8c42a1151e415dd6d53957432b40eaa878554cffed4213a5cdf6160c02` | 0.502 | record |
| `R1_A24_dir+_n7577` | A24 | `de4945e521f0218e9d7a0a0d74dddbb02fa2e3b5a26fba9abcd243284402939c` | 0.4983 | the second seed: a print, and the spread of (G4) |
| `R1_A24_time+_n7577` | A24 | `23c76c263a76dfb52c7638b8e813dc42bedbf77e5675b70aaaed059544396286` | 0.5052 | the same |
| `R1_A24_dir-` | A24 | `4888cb728ab76a31fb5d487692d02566bfcc194d560742c2300bca56f34ffd87` | 0.502 | the second sign: a print |
| `R1_A24_dir+_n0` | A24 | `0a9d598a4a87f08fb57a738ffbb8cc6378ce8922315fad397aad23939190eaee` | 0.50285 | the pair of C-30; the descent in its own sector |
| `R1_A24_dir-_n0` | A24 | `9e6eb1f2f6dfe2a7f38d023fbe4943dfc4ba6b3d78494c2dc56922fc0d4d5f42` | 0.50285 | the same |
| `R1_A24_time+_n0` | A24 | `313362d05720c264393a5a4add133c1e0b06722a3254364c13e9b4ac08e5ae8a` | 0.50051 | the descent in its own sector: a print |
| `R2_A24_dir+` | A24 | `e3e0e57f0c7c332b2f2ca305ccc614e5d1205f004313e8c58fad2caf26edb469` | 0.0014 | not continued |
| `R2_A24_time+` | A24 | `58c70fa3ec01b5d28ce156ca8096f9929d0dfe9c0fa54cc3984a57ded6aae3d1` | 0.5309 | not continued |

**Why the two stops of R2 are not continued.** The pair-to-director stop took no step of its trust region (none of the 12 trial factorizations succeeded there), so R1's shift rule cannot continue from it: it would end FACTORIZATIONS SPENT at once. The pair-to-time stop holds (F4) at 0.66 of its bar, the one stop of the record near a sampling bar, after a route whose first phase the continuation does not have. Both falls stay prints. No second route is run: in M5.75 neither route reached an endpoint to compare, the outcomes the author set (answer 3) do not ask one, and its budget goes to the wall arm. So every endpoint of part 1 is "reached by one route, R1, from the stored stop", and its sentence says so.

**What a continued run counts.** With s the step counted from the kick, so that the continuation's own step k is s = 300 + k, and $`x_{\mathrm{kick}}`$ the start of M5.75's run:

```math
\Phi (s) = \Delta^{(n_E)} [x_{\mathrm{kick}}] - \Delta^{(n_E)} [x_s] , \qquad \Phi_c = \Delta^{(n_E)} [x_{300}] - \Delta^{(n_E)} [x_{\mathrm{end}}] \qquad (G1)
```

Φ is M5.75's fall (F7), counted from the same start; Φc is the continuation's own fall. A continued run starts at the stored stop, at the radius the stored state holds after step 300 (the last step's new radius, a quarter of the step's radius where the last step was rejected), with M5.75's start energy as its own. The round-off rule's bound on the radius ($`10^{4}`$ times the run's first radius) is read from that radius, which the stored states put at 8 to 256 times M5.75's first radius, so the bound for SHALLOW SADDLE AT ROUND-OFF is that many times higher than in M5.75; the counter of (F5), every 50th accepted step, restarts at the continuation's first step. C-15 sees neither. No step of M5.75 is repeated. A resume of a continued run is M5.75's (every 10 steps). The wall arm's two runs (§ 4) take the same two phases, so that the two walls are compared under one set of rules: 300 steps from the kick under M5.75's rules, the state saved, then a continuation from that stop under the rules of this paragraph.

### 3. Part 1: the route and its cap

**What limited the record route** (Q10, from the stored step trails of the eight record runs):

| Fact | Value |
| --- | --- |
| steps accepted, rejected | 208 to 215 accepted, 85 to 92 rejected of 300; every rejected step read q below zero (−0.007 to −3110): the energy rose on it |
| where the model fails | a step at twice the last accepted radius, at about 1.5e-4 to 3e-4 in the norm of M, after steps accepted with q near 1 |
| the radius | doubled on success at the boundary, quartered on failure: it cycled between about 5e-6 and 3e-4; its median 3e-4 over steps 1 to 50 and 3.7e-5 or 7.4e-5 over steps 151 to 300, by run |
| q of the accepted steps 151 to 300 | median 0.98 |
| the shift μ | median about 3 over steps 1 to 50, 16 to 35 over steps 151 to 300; 36 to 53 steps spent all 12 trials |
| steps along negative curvature | 139 to 169; the completion's lowest value down to −569 in the metric M |
| the fall per step | about $`6 \times 10^{-3} \ E_{\mathrm{line}}`$ over the first 50 steps, 2.5e-4 to 3.3e-4 over the last 50; between steps 100 and 300 it fell as $`s^{-1.1}`$ to $`s^{-1.4}`$ (Q11) |

The quadratic model held inside a small radius and failed just outside it, with the energy rising: the radius was set by the size over which the functional is near its second-order model, which its eigenvalue terms bound (A2 turns over where $`\Delta_P^2`$ passes $`\varepsilon^2`$, the ordered eigenvalues kink where two cross; M5.75 § 1), and not by the rules. On a toy curved valley whose walls turn over at a width ε (Q16), the same rules accepted 216 to 243 of 300 steps (the record runs: 208 to 215), at a radius near $`\sqrt{\varepsilon}`$; halving the radius in place of quartering it accepted fewer steps and changed the fall per step by less than 15 percent. R2's trust region took radii up to 6.8e-3 from the state its L-BFGS-B phase left, whose lowest value in the metric was −7.7e5, and along it the difference between the energy on 6N and on 3N angles grew by 13.6 orders of ten, (F4) reading 0.66 of its bar at the stop (M5.75 findings § 4): a route whose words would rest near the sampling bar.

**The route: R1, unchanged.** Everything of M5.75 § 4 is shared: the energy, the metric M factorized once per run on the run's own rung, the shift rule, the completion along negative curvature with the same seed w, the round-off rule, a sector's own minimum for the runs with n = 0, the end test in its two grades, which tells a minimum within the band from a saddle (C-5, rerun). What differs: the start and its radius (§ 2), the cap, the frozen identity; C-16 shows that the new frozen set takes M5.75's own first steps to the bit, so that a continued run is the step M5.75's route would have taken next.

**The cap.** 700 continued steps on every rung, so step 1000 from the kick, the same on every rung; below, "the cap" is this value, with the round-off rule's Newton steps counted against it. Basis: the budget of one go that also holds part 2 (§ 15). The extrapolation of the trails (Q11, a print on which no bar rests) puts the further fall by the cap at 0.065 to 0.093 of the line's energy, and the fall per step there at 4e-5 to 7e-5 of it. What a run that spends this cap can no longer show: whether an endpoint exists inside the wall; the limit of its fall; whether its content leaves the numbers 3/2 and 0 or reaches the wall after the cap; whether the rungs agree at an endpoint.

### 4. Part 1: the wall at 12

| Item | Standard |
| --- | --- |
| the grid | grid A's 751 nodes, 16 more at its ratio $`q = 1.0245933`$ ($`8 q^k`$, k = 1 to 16, the last at 11.801) and the wall at 12 (768 nodes; the last element's ratio 1.0169); inside the wall 8 the nodes are grid A's to the bit, so the core is carried alike on both walls; with 24 angles, "A24w12" |
| the line | M5.70's continuation (the read's damped Newton, its end test) on the line's own sector, from the stored A line with its wall values at the 17 new nodes; L1 (against IE-G by the read's code on this grid), L2, L6 of M5.75 § 2; L5's count printed beside 88 (no value is due) |
| its vectors | the block at 3/2 by the read's code on this line, its values below −1e-5 bisected, `inverse_vector` (seed 7071) at the lowest value with pair-to-director content above 0.5 and at the lowest with pair-to-time content above 0.5; L3's contents printed beside grid A's; L4 against its own bisected value; the pre-test (E4) |
| the kicks | (E3) at s = 0.01 on its own vectors; n the same field of the continuum sampled at its nodes, at A24's amplitude, unscaled |
| the descents | both record kicks by R1 in M5.75's two phases: 300 steps from the kick under M5.75's rules, the state saved, then a continuation from that stop to the cap under the rules of § 2 (the radius the state holds, the round-off bound read from it, the counter of (F5) restarted), as on the wall 8; fresh kicks, whose first phase repeats no stored step |
| the comparison | (G4) at every stated step both runs reached: the wall 12 run against M5.75's own wall 8 run (its stored trail to step 300, its continuation after it); the wall 8 side is not rerun, and C-16 ties the frozen set to M5.75's trail |
| what it can show | whether, from the same kick by the same route at the same step, the fall on the larger disk exceeds the fall on the wall 8 by more than the second seed's spread; whether the change reaches the outer tenth of the larger disk |
| what it cannot show | a trend in the wall's radius (two walls); any rung but A24; a limit of the fall; the plain term's logarithm, which part 2 reads on the wall 8 |
| size | one sector solve and one carry on 768 radial nodes; two runs to the cap on 55296 sampled nodes |

M5.70's wall readout read the values of H-2 at 3/2 as DOES NOT FOLLOW THE WALL (walls 2 to 471, grids B and C; [findings](m5_70_hessian_findings.md)); the vectors on A24w12 are expected near grid A's, printed and not a bar.

### 5. Part 1: the outcomes

The share of the change in the outer tenth of the disk and its radial profile, with $`P_{\mathrm{out}}`$ the projection on the rings at $`\rho \ge 0.9 R_w`$ and $`P_k`$ on ring k:

```math
\omega_{\mathrm{out}} = \frac{\lVert P_{\mathrm{out}} (x - x_{\mathrm{line}}) \rVert_{\mathsf G}^2}{\lVert x - x_{\mathrm{line}} \rVert_{\mathsf G}^2} , \qquad p_k = \frac{\lVert P_k (x - x_{\mathrm{line}}) \rVert_{\mathsf G}^2}{\lVert x - x_{\mathrm{line}} \rVert_{\mathsf G}^2} \qquad (G2)
```

The rule (G3), per record kick over A24, A36, A48 and B24 (the wall arm on A24), at the ends or stops of the continued runs, each outcome by the first row that applies; $`w_{3/2}`$, $`w_0`$ and $`f_{\mathrm{top}}`$ are (F7)'s:

| Outcome | Rule (G3) | Licenses | Does Not License |
| --- | --- | --- | --- |
| DEFORMED LINE | an endpoint on every rung, none flagged AT THE ANGULAR LIMIT or AT THE INNER CUT; on each, $`w_{3/2} + w_0 \ge 0.9`$, $`f_{\mathrm{top}} \le 10^{-3}`$ and, this plan's addition, $`\omega_{\mathrm{out}} \le 10^{-3}`$; the fall converged: $`\lvert \Phi_r - \Phi_{\mathrm{A48}} \rvert \le 10^{-2} \ \Phi_{\mathrm{A48}}`$ for r = A24, A36 and $`\lvert \Phi_{\mathrm{B24}} - \Phi_{\mathrm{A24}} \rvert \le 10^{-2} \ \Phi_{\mathrm{A24}}`$ | (F1) at key H-2 and the wall 8 has, on each of the four resolutions, a local minimum within the band reached from the kick by R1, its change held at the kick's own numbers, the falls agreeing within 1e-2 | a minimum of the continuum functional; the global minimum; an endpoint another route reaches; anything beyond the rungs run |
| A MINIMUM ON THE LADDER | the same with the content clause missed | the same, with the content printed | the same |
| MOVES TO THE GRID'S LIMIT | M5.75 § 5 as written, at the ends or stops of the continued runs | M5.75 § 5's | M5.75 § 5's |
| MOVES TO THE WALL | (a) on every rung at the wall 8, $`\omega_{\mathrm{out}} \ge 10^{-3}`$ at the end or stop and at least ten times its value at step 300 (at these stops the floor decides, the factor being met by any share above it); (b) on A24, for this kick, the rise (G4) | from this kick, by this route, the change moved toward the wall on each rung, and on A24 the fall is larger with the wall at 12 than at 8 | a dependence on the wall's radius beyond two walls; an endpoint; anything on another rung at the wall 12 |
| FALLS FURTHER, NO ENDPOINT | on A24, A36 and A48 an end or a stop with (F4) and (F5) held at every check; no endpoint on some rung; on each, $`\Phi_c \gt 10^{-2} \ \Phi(300) + 10^{-11} \lvert E_{\mathrm{line}} \rvert`$, $`f_{\mathrm{top}} \lt 0.1`$ and $`\omega_{\mathrm{out}} \lt 10^{-3}`$ | on each angular rung, the descent continued from the stored stop to its cap lowered (F1) further by Φc, the energy an upper bound on the lowest (F1) reachable from the kick, with no endpoint on the rungs named; printed beside it, with no bar: the fall per step over the last 100 steps against the trail's own power law fitted on steps 100 to 300 (a ratio), the count below $`-10^{-5}`$ at the stop against the count at step 300, and σ of (G5) at the stop against its value at step 300 | that no endpoint exists; that the fall converges, or where; that the continuation is the same creep, or a faster or a slower fall; anything after the cap |
| NOT DECIDED | every other case, with what is missing named | nothing | |

The rise of the fall with the wall, at the last stated step $`s_*`$ both runs reached (the cap when both spend it; where one ends at an endpoint, its step, the other run read there):

```math
\Phi_{12} (s_*) - \Phi_{8} (s_*) \gt \max \left( 2 \left\lvert \Phi_{8}^{(7576)} (s_*) - \Phi_{8}^{(7577)} (s_*) \right\rvert , \ 10^{-2} \ \Phi_{8} (s_*) \right) \qquad (G4)
```

**The sizes the author's text leaves open, and their reasons.** "Converged within 1e-2" is read on the fall Φ from the run's own start, the quantity of M5.75's convergence clause, with its pairs (A24 and A36 against A48) and the radial pair B24 against A24, since the outcome asks an endpoint on all four. "Content ≥ 0.9 at ν = 3/2 and 0" is read as the sum of the two weights. "Grows along the run" asks a share at least 1e-3 and at least ten times its value at step 300: the stops hold 4e-22 to 3e-20 (Q13), so the absolute floor keeps a growth of round-off from counting, and the factor asks growth, not a floor; M5.74's REACHES THE WALL fired at 0.1 of the change beyond ρ = 4, a wider band. "The fall rises" asks (G4): twice the second seed's spread is the size by which one kick by one route on A24 already differs with the common perturbation alone (0.0041 and 0.0044 of the line's energy at step 300, M5.75 findings § 9), and 1e-2 is the author's own scale of convergence. The two walls are compared at the last step both reached, so that neither is read at a step the other did not take. The clause on the outer share in DEFORMED LINE is this plan's addition, so that an endpoint near the wall cannot read as a deformed line. The three prints beside FALLS FURTHER, NO ENDPOINT carry no bar: on M5.75's record a power law fitted on steps 100 to 200 predicted the mean fall per step over steps 201 to 300 within a ratio of 0.88 to 1.49 (Q21), a reach of 100 steps, while the continuation's last 100 steps lie 600 steps beyond the fit, a reach the record does not measure; so the word alone does not tell the same creep from a faster or a slower fall, and the plan says so. Each of the sizes above is a question of § 16.

### 6. What is read

M5.75 § 6 at every end and stop (O1 to O12), and:

| # | Readout | Definition |
| --- | --- | --- |
| O13 | the radial profiles of the change | M5.74's O2 profiles: at each radius the angle averages of $`\lambda_{(3)} - \lambda_{(3)}^{\mathrm{line}}`$ and $`\lambda_{(4)} - \lambda_{(4)}^{\mathrm{line}}`$ and their largest deviation over the angles; $`p_k`$ of (G2) per ring; stored at every stated step and at every end or stop |
| O14 | the outer tenth | the outer share of (G2) at every stated step and at every end or stop |
| O15 | the stationarity relation | (G5) at every endpoint, a check; at every stated step and stop, a print |
| O16 | the continued run | Φ(s) and Φc of (G1); O12's trail from step 301 |
| O17 | the two walls | $`\Phi_{12}(s)`$, $`\Phi_8(s)`$ and the second seed's spread at every stated step; (G4) |
| O18 | part 2's line and its checks | rc and the grid condition (G8), Sfit (G9), B (G10) at every solved line and endpoint |

The stated steps: 300 (the stored stop), 350, 400, 500, 700 and the cap in part 1; M5.75's 10, 30, 100 and 300 in part 2.

**The stationarity relation.** A dilation of the cross-section by λ leaves A2 and the plain term unchanged, scales the commutator term by $`\lambda^{-2}`$ and the pin by $`\lambda^{2}`$, and moves the inner end of the winding with the core; at a stationary point with the wall held, with $`E_4`$ the commutator term and $`E_{\mathrm{pin}}`$ the pin, each of the functional on 3N angles, and $`u'_w`$ the radial slope of the half-gap at the wall:

```math
\sigma = \frac{E_{\mathrm{pin}} - E_4 - \pi K (\lambda_1 - \lambda_2)^{2} w^{2}}{E_{\mathrm{pin}} + E_4} , \qquad \sigma_W = \sigma + \frac{\pi R_w^2 k {u'_w}^2}{E_{\mathrm{pin}} + E_4} , \qquad k = K + 2 K_\lambda w_4 (\delta, \varepsilon) , \qquad \lambda_1 - \lambda_2 = \delta , \quad w = \tfrac{1}{2} \qquad (G5)
```

σ is the desk check's relation, which the author confirmed (answer 5): it holds on an unbounded cross-section. With the wall held, the dilation's identity carries a flux at the wall, $`\pi R_w^2 k {u'_w}^2`$, with k the whole radial stiffness on the half-gap, the plain term's K and A2's $`2 K_\lambda w_4`$ (A2's density on the pair, `eig_dens`, is $`\tfrac{1}{2} w_4 (\Delta \lambda)'^2`$ with $`\Delta \lambda = 2u`$; on this key $`w_4`$ = 0.9999 at the far split), and the slope at the wall is not zero once the term pulls the far split in (§ 10); the wall term of σW is this plan's addition (question 12), read with $`u'_w`$ the outer element's difference. Both are read. On a functional without the term, K = 0, both read $`E_{\mathrm{pin}} = E_4`$. At the stored line it holds to round-off: σ = −7.4e-16 on A and −2.9e-15 on B (Q13): on a geometric radial grid a dilation by the node ratio is a shift of the nodes, exact away from the axis element and the wall. At the stored stops σ = −0.46 to −0.48: the stops are far from stationary along a dilation, which would lower the energy at a rate of about −0.32 of the line's energy per unit of ln λ. The checks. At a solved line with the term: $`\lvert \sigma \rvert \le 1.5 \times 10^{-4}`$, and σW printed with no bar. Basis: a toy of the radial problem with A2 (Q23), at the key's δ and H and at other parameters (δ = 0.05, H = 2, a quartic weight 0.3), on grid A's geometry and on twice its nodes, read $`\lvert \sigma \rvert`$ at most 1.1e-5 at K1 to K3 (at K3: 1.08e-5 at the key's parameters, 3.8e-6 at the others), so the bar stands 14 times above it. The layer over which the far split bends to its held value at the wall is $`\sqrt{k / 2H}`$, 0.23 on the key (0.16 at the toy's other parameters), and the outer element of grid A is 0.19 long, 0.8 of it: the element's difference holds 50 to 52 percent of the flux at the key's parameters on grid A and about 70 percent on twice its nodes, so σW does not converge with the grid and is a print. At an endpoint: $`\lvert \sigma - \sigma_{\mathrm{line}} \rvert \le 10^{-6}`$, σ taken relative to the line's $`E_{\mathrm{pin}} + E_4`$, with $`\sigma_{\mathrm{line}}`$ the line's own on that rung. It rests on the wall's flux being a property of the far field, the same at the line and at the endpoint where the change does not reach the wall: it is read where the outer share at the endpoint is below 1e-6 (the record stops hold at most 3e-20) and printed with no bar otherwise; the line's reading at K = 0, $`10^{-15}`$, is the basis of the bar. A miss names the line or the endpoint STATIONARITY MISSED. A line so named runs no kick, and its words read NOT DECIDED with it named. An endpoint so named counts as no endpoint for DEFORMED LINE and A MINIMUM ON THE LADDER (parts 1 and 2), and so for the energy word FALLS, the end words SPLITS THE SPECTATOR PAIR and ANOTHER ENDPOINT and the words on the two spectator choices; it is read as a stop with the flag carried in every sentence.

### 7. The words

Every word is fixed here, before any continued step, per record kick over the four resolutions, each by the first line of its list that applies; an answer of the author after the run changes no word. The bars across resolutions are M5.75 § 7's, with the falls Φ from the kick.

**The energy, per record kick.**

| # | If | The Word |
| --- | --- | --- |
| 1 | SAMPLING NOT HELD or RADIAL SAMPLING NOT HELD on a run the word needs | NOT DECIDED |
| 2 | a guarding control not met (C-16, C-17 and C-30 among them); ENERGY ROSE; for the wall arm, a carry check or the pre-test not met | NOT DECIDED |
| 3 | DEFORMED LINE or A MINIMUM ON THE LADDER, and $`\Phi_{\mathrm{A24}} \gt e_\Phi + 10^{-8} \lvert E_{\mathrm{line}} \rvert`$ | FALLS, "resolved" when $`e_\Phi \le 0.1 \ \Phi_{\mathrm{A24}}`$ |
| 4 | MOVES TO THE GRID'S LIMIT or MOVES TO THE WALL | FALLS ON EVERY RUNG, the outcome named |
| 5 | FALLS FURTHER, NO ENDPOINT | FALLS ON EVERY RUNG, "no endpoint within the cap" |
| 6 | every other case, with what is missing named | NOT DECIDED |

FALLS and FALLS ON EVERY RUNG license and do not license what M5.75 § 7 writes, with the fall from the kick.

**The end, per record kick.** M5.75 § 7's list, with three changes: its rule 3 (the two routes apart) is dropped; its rules 4 and 5 read DEFORMED LINE or A MINIMUM ON THE LADDER, with the description agreeing across the four (M5.74 § 6's bars); its rule 6 reads MOVES TO THE GRID'S LIMIT or MOVES TO THE WALL and gives the outcome as the word. Rules 7 and 8 stand (NOT RESOLVED IN THE GRID; NOT CONVERGED with each run's reason, the word under FALLS FURTHER, NO ENDPOINT). Every endpoint sentence carries "reached by one route, R1, from M5.75's stop".

**The two spectator choices.** M5.75 § 7, unchanged.

**Against the author's dated statements.** M5.75's tables (its § 7 and its section of 2026-12-16) apply unchanged, with DEFORMED LINE in the rows of A MINIMUM ON THE LADDER and MOVES TO THE WALL and FALLS FURTHER, NO ENDPOINT in "any other": no statement on the expectation of 2026-12-14 or the opinion of 2026-12-15. Against the expectation of 2026-12-16 (a fall into the finest numbers the rung carries): MOVES TO THE GRID'S LIMIT agrees; DEFORMED LINE and A MINIMUM ON THE LADDER differ; every other outcome gives no statement. The author's reading of 2026-12-19 ("a plain continuation may keep sliding rather than end") is a reading, not a dated expectation, and carries no row.

### 8. Part 2: the functional and the coefficient

With A and B of (E1) (B holds Dφ with its co-rotation $`\tfrac{1}{2} [J, \cdot \ ]`$), the plain term $`\tfrac{1}{2} \mathrm{tr} (\partial Q)^2`$ with Q the field of (1') whole (question 7) at (E1)'s Gauss points, and the energy of part 2 the change from the line solved with the term, $`X_{\mathrm{line}, K}`$:

```math
\mathcal Q^{(n)} = \sum_{k, q, j} W_q L_k \rho_{kq} \frac{2\pi}{n} \ \tfrac{1}{2} \left( \lVert A_{kj} \rVert_F^2 + \left\lVert \frac{B_{kqj}}{\rho_{kq}} \right\rVert_F^2 \right) , \qquad \Delta_K [x] = \left( E_{\mathrm{PG}}^{(n_E)} + K \mathcal Q^{(n_E)} \right) \left[ I_{n_E} X(x) \right] - \left( E_{\mathrm{PG}}^{(n_E)} + K \mathcal Q^{(n_E)} \right) \left[ X_{\mathrm{line}, K} \right] \qquad (G6)
```

summed per sample as (F1). 𝒬 is quadratic in the samples: on a field the grid carries its density holds numbers up to N − 1, so it is exact on $`n \ge N`$ angles, like the trace part of the pin (F3), so (F4) sees only the eigenvalue terms; radially its angular part is a quadratic over a linear function of t, integrated by the six points to the order M5.75 § 1 states for the commutator, so (F5) reads the term's radial quadrature as it reads the commutator's. Its gradient is $`K \mathsf C^{\mathsf T} I_{n_E}^{\mathsf T} \nabla_Y \mathcal Q`$, linear in x, and its Hessian $`K \mathsf L`$ is constant: $`\mathsf L`$ is assembled once per grid on N angles (exact by the degree) and added to the band of (F2), whose width it shares (an element couples a ring with its neighbor; Dφ is dense within a ring).

**The coefficient, by the author's rule,** read as the three-dimensional rule with c the gradient energy at the old size, $`c = K \mathcal Q [X_{\mathrm{line}}]`$, and labeled as three-dimensional values (answer 4):

```math
c_* = \sqrt{3 a b} , \qquad a = E_4 [X_{\mathrm{line}}] , \quad b = E_{\mathrm{pin}} [X_{\mathrm{line}}] , \qquad K_j = \frac{c_j}{c_*} \ \frac{c_*}{\mathcal Q [X_{\mathrm{line}}]} , \qquad \frac{c_j}{c_*} = 0.1, \ 0.3, \ 1 \qquad (G7)
```

The numbers of the stored line on grid A at the wall 8 (Q12, Q14), read from the line itself, undisplaced: $`a = E_4`$ = 1.6050010e-5 and $`b = E_{\mathrm{pin}}`$ = 1.6050010e-5 (equal by (G5) at K = 0), the A2 energy = 2.9905760e-5, the line's energy = 6.2005780e-5; $`\mathcal Q [X_{\mathrm{line}}]`$ = 5.7980063e-3 (radial 3.03e-4, angular 5.495e-3; beyond ρ = 1 it holds 2.952e-3, against the pure winding's $`\tfrac{\pi}{2} \delta^2 \ln 8`$ = 2.940e-3); so $`c_*`$ = 2.7799433e-5, $`K_* = c_* / \mathcal Q`$ = 4.794654e-3, and the three-dimensional values K1 = 4.794654e-4, K2 = 1.438396e-3, K3 = 4.794654e-3. The same three K serve every rung and grid B (whose own numbers give $`K_*`$ = 4.794539e-3, 2.4e-5 of it apart; printed). A2 enters neither a nor b: in three dimensions it scales as the gradient term, and on a line's cross-section it is unchanged by a dilation like the plain term; counted with c it leaves no positive $`c_*`$, since on the stored line it alone exceeds the quartic (2.99e-5 against 1.61e-5). The pin scales as the potential. Question 6 asks the reading.

**What the rule predicts before the run.** At the solved line, by (G5): $`E_{\mathrm{pin}} - E_4 = \tfrac{\pi}{4} K \delta^2`$ = 3.389e-7, 1.017e-6, 3.389e-6 (0.021, 0.063, 0.211 of a). The line's energy to first order in K, $`E_{\mathrm{line}} + K \mathcal Q [X_{\mathrm{line}}]`$: 6.4786e-5, 7.0346e-5, 8.9805e-5. The core under the desk check's uniform scaling ($`R^2 - R^{-2} = \tfrac{\pi}{4} K \delta^2 / a`$): wider by the factors 1.0053, 1.0160, 1.0541. The plain term's own length against the pin, $`\sqrt{K / H}`$: 0.022, 0.038, 0.069, inside the stored core radius 0.0937 of (G8). So on this key these estimates do not give the ladder of core sizes, a factor $`\sqrt{10}`$ per two rungs, that answer 4 reads; they are printed beside the solved rc (O18) and carry no word.

### 9. Part 2: the second solve, the grid condition, the kicks

| Step | Standard |
| --- | --- |
| the line | on grids A and B, M5.70's continuation (the read's damped Newton) on the line's own sector (the entries s, u, $`e_0`$, $`e_3`$, independent of the angle: M5.74's C-7 subspace) for the sector energy of (E1) plus $`K \mathcal Q`$, a continuation in the coefficient: from the stored line to K1, from that end to K2, from that to K3; M5.70's end test on the sector (the factorization of $`\mathsf H + \sigma \mathsf G`$, the half decrement at most 1e-24 of the energy); a solve that misses its end test reads NOT SOLVED: its coefficient on that grid, and every later one in the continuation, runs no carry and no kick, and every word that needs them reads NOT DECIDED with it named. A24, A36 and A48 carry grid A's line |
| its carry on each rung | M5.75 § 2 with ΔK: L1, the energy on 3N angles against the solve's own within 1e-13; L2, the half decrement over all entries with $`\mathsf H + 10 \ \mathsf G`$ at most 1e-24 of the energy; L5, the count below −1e-5, printed beside 88, 136, 184 (no value is due: it is a result); L6; (G5) with $`\lvert \sigma \rvert \le 1.5 \times 10^{-4}`$, σW printed; (G8); (G9) with $`\lvert S_{\mathrm{fit}} / S_{\mathrm{tail}} - 1 \rvert \le 2 \times 10^{-5}`$, Sfit / S printed |
| its vectors | the block at 3/2 of the line with the term (the read's block plus the term's block at that number), its values below −1e-5 bisected by the read's code, `inverse_vector` (seed 7071) at the lowest value with pair-to-director content above 0.5 and at the lowest with pair-to-time content above 0.5, normalized in G; L4, the assembled Hessian's quotient along each against its bisected value within 1e-8; the pre-test (E4) |
| no negative direction at 3/2 | where the block at 3/2 has no value below −1e-5 on a rung, or no vector of one kind, that kick is not run there, and the rung reads THE LINE HOLDS AT 3/2 for it, with the counts at every number printed: a result, not a missing run |
| the kicks | (E3) at s = 0.01 on the new vectors; n the same field of the continuum, at the amplitude (E3) fixes on A24 at that coefficient |
| the descents | R1 with ΔK in place of $`\Delta`$ and the metric $`\mathsf M_K = \mathsf H_{\mathrm{line}, K} + 10 \ \mathsf G`$, factorized once per run (a rung where it does not factorize reads NOT CARRIED); cap 300 on every rung; the end test over all ten entries in its two grades. Basis of the cap: the budget of one go with part 1, and M5.75's own cap, so that each fall at step 300 with the term sits beside M5.75's fall at step 300 without it, step for step, as a print. Its consequence: at this cap M5.75 reached no endpoint, so the dated expectations of § 10 are likely to read "no statement", unless a line holds at 3/2, a run ends, or a stop's fall already refutes the size |

**The core radius and the grid condition,** with u the pair's half-gap of the solved line (the read's entry u; $`u(R_w) = \delta / 2`$), rc, the core radius, by linear interpolation between nodes, the axis node not counted:

```math
u (r_c) = \tfrac{1}{2} \ u (R_w) , \qquad \# \lbrace k \ge 1 : \rho_k \lt r_c \rbrace \ge 3 \ \ \text{at} \ \ K_1 \qquad (G8)
```

A rung that fails it at K1 is not read at any coefficient: its words read NOT DECIDED, "the grid does not hold the core"; at K2 and K3 it is printed. At plan time, from the stored line: rc = 0.0937 on A and on B, with 567 and 1134 nodes inside; by § 8's estimates rc lies near 0.094 to 0.099, and even at the plain term's own length at K1, 0.022, 507 nodes of A and 1013 of B lie inside. Every grid is expected to pass by two orders; the condition fails only for a core inside the first three radii, below about 1.05e-7 (C-24).

### 10. Part 2: the words, the author's checks and the wall

**The outcome per coefficient,** per record kick over the four rungs: the rule (G3) with three changes. THE LINE HOLDS AT 3/2 comes first, when every rung reads it for that kick's vector; a line that holds on some rungs only reads NOT DECIDED, "the rungs disagree on the line". MOVES TO THE WALL is not read (no wall arm in part 2); the flag REACHES THE WALL (M5.74 § 4) is carried in the sentence. FALLS FURTHER, NO ENDPOINT reads FALLS, NO ENDPOINT, with M5.75's resolved fall $`\Phi \gt 10^{-2} \ \lvert \Delta_K \rvert + 10^{-11} \lvert E_{\mathrm{line}, K} \rvert`$ on each angular rung in place of its continuation clause. The energy, end and choices words are § 7's per coefficient, THE LINE HOLDS AT 3/2 giving the energy word NO FALL AT 3/2; their bars use $`E_{\mathrm{line}, K}`$, the energy of the line with the term on that rung (question 8), with M5.75's line energy printed beside. Across the ladder of coefficients, printed with no word: the falls per rung and coefficient and their order, rc, Sfit and B. Every outcome of part 2 names the rungs it rests on. Where the cut order removes part 2's B24 runs (§ 15), the clauses on B24 are dropped, the outcome's license says "on the three angular rungs; the radial rung not run", and no outcome is withheld for that reason alone. Where it lowers part 2's cap to 200, the cap is that value in every rule of part 2, the stated steps are 10, 30, 100 and 200, and the step-for-step print sets each fall beside M5.75's at step 200.

**The checks the author asked for.** The slope, from the enclosed energy of one line or endpoint, with $`E_{\mathrm{enc}}(R)`$ the sum of (G6)'s and (E1)'s terms over the elements inside the radius R:

```math
S_{\mathrm{fit}} = \frac{d E_{\mathrm{enc}}}{d \ln R} \ \ \text{fitted on} \ \ 2 \le R \le 6 , \qquad S = 2 \pi K (\lambda_1 - \lambda_2)^{2} w^{2} = \tfrac{\pi}{2} K \delta^{2} , \qquad S_{\mathrm{tail}} = \text{the fit on the same window of} \ S \left( 1 - \frac{K}{2 H R^2} + \frac{K (K + 4 k)}{4 H^2 R^4} \right) \qquad (G9)
```

S is the author's closed form, printed beside every fit. The far field of the half-gap obeys the Euler-Lagrange equation of every term that acts on it, the plain term K (radial and angular), A2's radial stiffness $`2 K_\lambda w_4`$ (k of (G5) holds both radial parts) and the pin; its solution in even powers of $`1/\rho`$ is $`u = \tfrac{\delta}{2} - \tfrac{K \delta}{4 H} \rho^{-2} - \tfrac{K \delta (4k - K)}{8 H^2} \rho^{-4}`$ (in symbols, Q23), so the winding's tension pulls the far split in, and the enclosed slope is the bracket of (G9) times S, the plain term's loss, the pin's gain and the radial stiffness together; A2 enters at $`\rho^{-4}`$ through k, which is 21 to 213 times K on this key. On the window the slope falls short of S by about 2e-5, 7e-5 and 2.2e-4 at K1, K2, K3. The check, at every solved line and printed at every endpoint: $`\lvert S_{\mathrm{fit}} / S_{\mathrm{tail}} - 1 \rvert \le 2 \times 10^{-5}`$. Basis: a toy with A2 (Q23) on grid A's geometry and on twice its nodes read at most 1.8e-6 at K1 to K3 (at the key's δ and H: 7.2e-7, 8.6e-7, 1.8e-6; at other parameters: 1.8e-8, 4.6e-8, 1.5e-7), so the bar stands 11 times above it; the form without the $`\rho^{-4}`$ term read up to 7.5e-6 on the same toy. At K = 0 the stored line's own window reads −3.1e-6 on A and −3.0e-6 on B (Q18), so the window from 2 to 6 leaves the core's tail out. Whether the comparison with the tail is the check the author meant is question 11. The core energy, per rung and coefficient, its spread across the rungs printed:

```math
B = E_{\mathrm{line}, K} - S \ln \frac{R_w}{r_c} \qquad (G10)
```

and the same with an endpoint's energy at every endpoint. The stationarity relation (G5) at every solved line and endpoint, with its check of § 6.

**What the wall does.** The falls are counted from each run's own start, and the start and the stop carry the same outer winding (both vectors hold their weight in the core to nine digits, M5.75's carry), so the wall's logarithm cancels in Φ to the order of the change at the wall (the outer share, printed). Sfit is read inside the wall and does not depend on it to the order of the half-gap's tail there. B is the line's energy less the logarithm, wall-independent to the same order, while $`E_{\mathrm{line}, K}`$ grows by S per unit of $`\ln R_w`$, so the 0.1 of the second expectation below is read on the wall 8 only.

**Against the author's two dated expectations,** set beside the words and not scored into them: (2026-12-18, marked H) "on every rung the fall stops at a finite core"; (2026-12-19) "the fall shrinks monotonically along the ladder and is below 0.1 E_line at c/c\* = 1". A fall at a stop is a lower bound on the fall to any endpoint along the route, so a stop can refute the second clause of the second statement and confirm nothing.

| Outcome At A Coefficient | Against 2026-12-18 | Against 2026-12-19 |
| --- | --- | --- |
| DEFORMED LINE or A MINIMUM ON THE LADDER | agrees at that coefficient, with rc printed at every endpoint | read across the coefficients where each has endpoints: "shrinks monotonically" when $`\Phi_{0.1} \gt \Phi_{0.3} \gt \Phi_1`$ on every rung, each difference above the two coefficients' spreads $`e_\Phi`$ summed; "below 0.1" when $`\Phi_1 \le 0.1 \ E_{\mathrm{line}, K_3}`$ on every rung |
| THE LINE HOLDS AT 3/2 | agrees (no fall) | the fall read as 0 at that coefficient |
| MOVES TO THE GRID'S LIMIT, or the flag REACHES THE WALL | differs | no statement on the order; at c/c\* = 1, differs in the size where a fall already passes 0.1 of $`E_{\mathrm{line}, K_3}`$ |
| FALLS, NO ENDPOINT | no statement | no statement on the order; at c/c\* = 1, differs in the size where a stop's fall already passes 0.1 of $`E_{\mathrm{line}, K_3}`$, otherwise no statement |
| NOT DECIDED | no statement | no statement |

### 11. The overlap with part 3

On the stored line the change from the base lies in the pair block alone: its entries other than s and u are zero to the bit (Q12). There the plain term and a quadratic term on the minor block are equal, and so are their outer logarithms, since the far field's gradient is the pair block's half winding. They part on every entry outside the pair block. The plain term prices all ten, the pair-to-spectator entries among them, where both vectors at 3/2 hold their weight (to nine digits, M5.75's carry) and where the two lowest vectors of the zero-coupling trend live (pair-to-time, then pair-to-director, M5.73 findings § 9): along them it adds $`K ( \lVert \partial_\rho v \rVert^2 + \lVert D_\varphi v \rVert^2 / \rho^2 )`$ to the second variation. The term on the minor block does not touch those entries at second order; it acts on them only through the line it changes.

| Read | Part 2, The Plain Term | Part 3's Second Item, The Minor Block |
| --- | --- | --- |
| what it reads | whether a direct stiffness on the directions the commutator leaves unpriced stops the kicked fall, at coupling 0.051 | whether the zero-coupling trend follows the pair block's core, which the term changes, or the angular algebra on the off-block entries, which it leaves |
| what it does not read | the trend at zero coupling | a fall; a direct stiffness on the directions of 3/2 |

### 12. Part 3: the three short reads

**The separable ansatz at zero coupling.** The description of M5.73's zero-coupling values, as the author rewrote it, and the second variation of (E1) at zero coupling ($`K_\lambda = 0`$: the commutator and the pin) along a separable family, a radial profile f times a constant vector Z on the four antiperiodic entries at one number:

```math
\mu_\nu = - \frac{(2\nu - 1)^2}{8 \nu^2} = - \frac{1}{2} \left( \frac{\ell}{\nu} \right)^2 , \quad \ell = \nu - \tfrac{1}{2} ; \qquad \delta^2 E \left[ \mathrm{Re} \left( f(\rho) Z e^{i \nu \varphi} \right) \right] = \int \left( \alpha_\nu \lvert f' \rvert^2 + \gamma_\nu \ \mathrm{Re} ( \bar f f' ) + \beta_\nu \lvert f \rvert^2 \right) \rho \ d\rho \qquad (G11)
```

Method: in symbols, on the closed form (4) of M5.70 at zero coupling (the read's seed), the coefficients $`\alpha_\nu`$, $`\gamma_\nu`$, $`\beta_\nu`$ for ν = 3/2 to 23/2 and for the two entry structures of the lowest vectors. The read answers "exact in the continuum" in two parts. (i) The symbolic reduction on the closed form, its coefficients and its residual from the description, $`\beta_\nu / g - \mu_\nu`$ with g the weight of G, printed as functions of the radius together with $`\alpha_\nu`$ and $`\gamma_\nu`$, so that the read says where the description fails: in the core, at the wall, or nowhere; the place names the limit in which the residual vanishes (the split to zero, the wall to infinity, or none). (ii) The gap between the lowest stored value and the description, known values of the record, across the three zero-coupling keys (δ = 0.03, 0.01, 0.003) and the grids A, B, C, B′ and C′; the gap is extrapolated in the grid from A, B and C with the order the three give, and in the split by a power fitted over the three keys. Words: AN IDENTITY, when the reduction is the identity $`\alpha_\nu = \gamma_\nu = 0`$, $`\beta_\nu = \mu_\nu g`$ at every ρ; the stored values exclude it on the stored lines, which the sentence says. EXACT IN THE LIMIT, the limit named: the residual of (i) vanishes in the limit it names, and the gap of (ii), extrapolated to that limit, lies within the extrapolation's own step at every number read; the wall to infinity cannot be read from the record, which holds no zero-coupling line at another wall, and reads "not readable". NOT EXACT: every other case, with the gap and the residual printed. Which limit "in the continuum" means is question 16; the default is the limit the residual names, the others printed. Known before the run, from the stored values (Q24): the gaps fall fourfold per doubling of the radial density (the ratio of successive differences is 4.00 at every key and number) and the inner cut moves them by under 1.1e-8; extrapolated in the grid they are 3.1e-6 to 5.5e-6 at δ = 0.03, 3.4e-7 to 6.1e-7 at 0.01 and 2.4e-8 to 5.6e-8 at 0.003, falling as $`\delta^{2}`$; H0-1's lowest value equals H0-2's second on every grid. So the description is not exact on a line of finite split in the limit of the grid alone, the word at fixed split would be NOT EXACT, and the gap vanishes as the split goes to zero; the identity cannot hold on the stored lines. Known answer: C-26. Size: one symbolic reduction and eleven one-dimensional eigenproblems per grid. Taken from the author's text: the description and "a separable ansatz at zero coupling should show whether it is exact in the continuum". Added: the family, the closed form as the background (the stored ends are continued from it and lie within 4e-4 of its values, M5.73's P5), the residual as a function of the radius, the extrapolations of the stored gaps and the three words.

**The quadratic term on the minor block,** with Π the projector on the co-rotating pair plane (the entries ordered time, pair, pair, director), which holds the two smallest eigenvalues 0 and δ, so that $`\Pi B \Pi`$ is Dφ of the pair block with its co-rotation:

```math
\mathcal Q_{\mathrm{mb}} = \sum_{k, q, j} W_q L_k \rho_{kq} \frac{2\pi}{N} \ \tfrac{1}{2} \left( \lVert \Pi A_{kj} \Pi \rVert_F^2 + \left\lVert \frac{\Pi B_{kqj} \Pi}{\rho_{kq}} \right\rVert_F^2 \right) , \qquad \Pi = \mathrm{diag} (0, 1, 1, 0) \qquad (G12)
```

The coefficient by (G7) on H0-1's stored line on grid A: a = b = 1.4137515e-5, $`\mathcal Q_{\mathrm{mb}} = \mathcal Q`$ = 5.9594895e-3 on it, $`c_*`$ = 2.4486894e-5, $`K_{\mathrm{mb}, *}`$ = 4.108891e-3, and the three values 0.1, 0.3 and 1 of it. Method: H0-1's line solved again with $`K_{\mathrm{mb}} \mathcal Q_{\mathrm{mb}}`$ by § 9's sector solve on grids A and B, then its half-integer blocks at ν = 3/2 to 23/2 by the read's code with the term's block, the lowest two values bisected. Words: KEEPS THE TREND, at every coefficient, number and grid $`\lvert \mu / \mu_\nu - 1 \rvert \le 10^{-2}`$ (the stored values lie within 1e-5 of the description on C); REMOVES THE TREND, at $`K_{\mathrm{mb}, *}`$ no value below −1e-5 at any half-integer number on both grids; CHANGES THE TREND, every other case, the values printed. Taken from the text: "a quadratic term acting only on the minor block" and the test "does that term remove the zero-coupling trend?". Added: the form (G12), the minor block read as the co-rotating pair plane, the coefficient rule carried over from part 2, the key and the grids. The author's statement that the term gives a charge finite energy with an $`r^{-4}`$ tail concerns a charge in three dimensions; on a ½ line its outer energy is the plain term's logarithm (§ 11). Known before the run: the term has no second variation on the entries outside the pair plane, where the two lowest vectors of the trend live (§ 11), so it moves the values only through the line it changes; the stored values are independent of δ, the pair block's size, to 1e-4 over H0-1 to H0-3 (M5.73 findings § 9), and the term widens the core by a few percent at most (§ 8); so KEEPS THE TREND is the expected word. Question 14 asks whether the term is meant to reach the pair-to-spectator entries.

**The sign of the kinetic operator of record,** the time-space part of the action of record ([registry](../m5_theory_canonical.md) § 1: $`L = - \sum_{\mu \lt \nu} \eta^{\mu\mu} \eta^{\nu\nu} \langle F_{\mu\nu}, F_{\mu\nu} \rangle_\eta`$ with $`F_{\mu\nu} = [\partial_\mu M, \partial_\nu M]_\eta`$, whose kinetic operator `k_apply` the registry gives in closed form) as a quadratic form in a velocity V on a static background with gradients $`A_\rho = \partial_\rho M`$, $`A_\varphi = \rho^{-1} \partial_\varphi M`$:

```math
T [V] = \kappa \sum_{i = \rho, \varphi} \int \left\langle [V, A_i]_\eta , [V, A_i]_\eta \right\rangle_\eta \ dA , \qquad [X, Y]_\eta = X \eta Y - Y \eta X , \quad \langle F, G \rangle_\eta = \mathrm{tr} \left( \eta F \eta G^{\mathsf T} \right) , \quad \eta = \mathrm{diag} (-1, 1, 1, 1) \qquad (G13)
```

Taken from the author's text: the operator "comes from the time-space commutators and depends on the gradients", and its sign "on the lowest two vectors, on one stored background, would settle the dynamics". Added: the map of the entries, (1')'s field read as the record's covariant tensor with its time-time entry negated and every other entry as stored (the record's convention for stored fields: storage at +g, the covariant vacuum at −g; registry § 5, the row of the research-endpoint load), the velocity alike; κ = 1 and (E1)'s measure; the background, H-2's stored line on A24; the velocities, its two stored vectors at 3/2 in the lab frame by (E2). The reading: $`T[V]`$ against $`T_F[V]`$, the same sum with η replaced by the identity, which is positive on every V: POSITIVE when $`T \gt 10^{-8} \ T_F`$, NEGATIVE when $`T \lt - 10^{-8} \ T_F`$, NULL between; the parts by entry printed, and the vector's overlap with the exact null direction $`V \propto \eta`$. Known before the run, under three premises: (i) the background's gradients lie in the pair block (the stored line holds no entry outside it, Q12, and its turn by $`U(\varphi / 2)`$ keeps them there); (ii) each velocity is pure in its kind, pair-to-time or pair-to-director (the lab map (E2) is a turn of the pair plane and keeps each kind pure, Q20); (iii) the map of the entries above. With $`v`$ the velocity's pair column and $`A_i`$ the gradients' pair blocks, the cross term between the two kinds vanishing:

```math
T [V_{\mathrm{time}}] = - 2 \kappa \sum_i \int \lVert A_i v \rVert^2 \ dA \lt 0 , \qquad T [V_{\mathrm{dir}}] = + 2 \kappa \sum_i \int \lVert A_i v \rVert^2 \ dA \gt 0 , \qquad T [V_{\mathrm{time}} + V_{\mathrm{dir}}] = T [V_{\mathrm{time}}] + T [V_{\mathrm{dir}}] \qquad (G14)
```

So under the premises the sign is known: NEGATIVE on the pair-to-time vector and POSITIVE on the pair-to-director vector, on any background of this kind. The item stays, since the author asked for the sign on the stored objects: the run reads each premise as a number with a bar, (i) the weight of the gradients outside the pair block over their whole, at most 1e-12, (ii) each vector's weight in the other kind, at most 1e-6 (M5.75's carry: 3.2e-11 and 4.7e-13), and reads the form's values. Where a premise holds, the word is the sign with "fixed by the block structure"; where one fails, the sign is read as computed, with the premise named. Question 13 asks whether a background or vectors on which the sign is not fixed in advance are wanted. Size: one background, two vectors, evaluated on 3N angles (the form is of degree four in the samples, exact on $`n \ge 2N - 1`$).

### 13. Known before the run

Read before this plan was written: M5.75's page, findings and summary, its stored step trails and stops (their numbers, their per-term energies, their contents by number and by radius); the numbers of the stored lines of Q12 to Q14 and Q18; M5.70's wall readout. M5.75's falls, contents and counts at the stops are known. The clauses of (G3) that the stops already meet or miss, read at the stops as the start of the continuation:

| Clause | At The Stored Stops | What Follows |
| --- | --- | --- |
| DEFORMED LINE: $`w_{3/2} + w_0 \ge 0.9`$ | met on every record stop (0.99976 to 0.99981) | the run can miss it, not meet it; DEFORMED LINE rests on the endpoints and the convergence |
| DEFORMED LINE: $`f_{\mathrm{top}} \le 10^{-3}`$, $`\omega_{\mathrm{out}} \le 10^{-3}`$ | met (at most 4.8e-8 and 3.1e-20) | the same |
| DEFORMED LINE: the fall converged | pair-to-director: 0.0061, 0.0022, 0.0048, met; pair-to-time: 0.0209, missed, 0.0024, 0.0148, missed (relative differences of the three pairs) | read only at endpoints; the stops' values are prints |
| DEFORMED LINE, A MINIMUM ON THE LADDER: an endpoint on every rung | missed: every record stop is CAP SPENT | |
| MOVES TO THE GRID'S LIMIT: $`f_{\mathrm{top}} \ge 0.1`$; the ratios of the mean number | missed (4.8e-8; 1.0003, 1.0001 and 1.0001, 0.9994) | |
| MOVES TO THE GRID'S LIMIT: the sampling held, the fall resolved | met | |
| MOVES TO THE WALL (a) | missed: the outer share 4e-22 to 3e-20 at the stops; along M5.75's runs it fell, from 1e-15 to 8e-14 at the kicks | |
| MOVES TO THE WALL (b) | not readable: no run on the wall 12 | |
| FALLS FURTHER, NO ENDPOINT: Φc resolved | not met: $`\Phi_c = 0`$ at the start by (G1) | the clause the start cannot give |
| no flag AT THE ANGULAR LIMIT or AT THE INNER CUT | met: no stop carries a flag | |
| FALLS FURTHER, NO ENDPOINT: no endpoint on some rung | met: no rung has one | |
| (G5) | σ = −0.46 to −0.48 | a print: no endpoint |

**The expected words.** On the trails' own extrapolation (Q11) the continuation spends its cap with a further fall of 0.065 to 0.093 of the line's energy, and its clause on Φc, about 0.005 of it, is met after about 20 steps of the stops' own creep (2.5e-4 to 3.3e-4 per step over the last 50 on every record trail, Q10). So FALLS FURTHER, NO ENDPOINT is the expected word of part 1, and an endpoint would have to clear the 916 to 2849 values below the band at the stops. The three prints beside it (§ 5) are what the run adds; they carry no bar. Of part 3, the kinetic sign is fixed by the block structure under its premises (G14), KEEPS THE TREND is the expected word of the second item, and for the first the stored zero-coupling values give NOT EXACT at fixed split in the limit of the grid and a gap that vanishes as the split goes to zero, and they exclude an identity on the stored lines (§ 12).

**A dilation at the stops.** σ below zero at the stops means $`E_{\mathrm{pin}} \lt E_4`$ there, so a dilation of the cross-section with λ above one, a wider core, lowers the energy (by about 0.32 of the line's energy per unit of ln λ). The change already moved outward along M5.75's runs: the radius that holds half of it went from 0.056 at the kick to 0.17 at the stops (Q13). A continuation is therefore expected, if anything, to spread the change outward, toward the wall, which is the direction MOVES TO THE WALL reads; this is a reading known before the run, and no rule changes for it.

**The band of the line, and an endpoint "on every rung".** The stored line's counts below −1e-5, 88, 136 and 184, are $`4N - 8 = 8 (N/2 - 1)`$: eight values at each half-integer number from 3/2 to the rung's top (M5.70's supplementary read; M5.75 § 3), and at the stops the counts are 916 to 2849, growing with N too. The end test asks no value below −1e-5 over all ten entries, so an endpoint on a finer rung must clear a band that the line itself makes larger there, under the same cap. DEFORMED LINE and A MINIMUM ON THE LADDER therefore ask most of A48; runs that end on A24 and A36 and not on A48 read NOT DECIDED with A48 named, and no outcome rests on the coarser rungs alone. An endpoint on every rung would show that the descent from the kick leaves none of that band on any rung run.

**What guards against steering.** The route, its cap, the outcomes, every bar and every word are fixed here before any continued step, any solve with the term, any line on the wall 12 and any read of part 3; every bar rests on M5.75's record, a constructed problem, a toy, the stored lines' own numbers or the author's stated sizes.

### 14. Controls

M5.75's rule (M5.75 § 8): a control not met after three tries means no word from what it guards; between tries only a defect of the control's own script may change; no control is run on its own input before the freeze; where an input was read before (in M5.75's go or record, or in this plan's probes), "Already Read" names it, and that control is a reproduction of a known reading. "Derived" marks a failing input that runs in the go.

| # | Control | Known Answer, Bar | The Input That Fails It | Guards | Already Read |
| --- | --- | --- | --- | --- | --- |
| C-15 | the continuation's bookkeeping | on C-13's ring, case (b), at 24 angles by R1: 60 steps run straight equal to the bit 30 steps continued for 30 more from the state and radius at step 30, with the run's start energy carried; Φ of (G1) equal | the continuation started at the rule's own first radius (a tenth of $`\lVert x_{\mathrm{start}} - x_{\mathrm{line}} \rVert_{\mathsf M}`$): the iterates part (derived) | every word of part 1 | none |
| C-16 | the new frozen set on M5.75's own route | from `R1_A24_dir+`'s kick (M5.75's start, rebuilt by (E3) with seed 7576), 10 steps by the new set: every step's energy, radius, ratio q, shift and trials equal to M5.75's stored trail to the bit, on the same library build as M5.75's run (its versions recorded); on another build, within 1e-12 relative, read and said so, and every comparison with M5.75's trail then carries "another build" | the metric's shift 10 replaced by 11: the trail parts at step 1 (derived) | the wall comparison, every word of part 1 | M5.75's stored trail (a reproduction) |
| C-17 | the stops read back | each stop's sha256 against M5.75's summary; its change (F1) on 3N angles against the stored change at the stop within 1e-15 relative; O8 within 1e-12 | a copy of a stop with one sample changed by 1e-12: refused (derived) | the starts | the hashes (Q15: all 16 match); the changes and O8 (M5.75's record: a reproduction) |
| C-18 | the outer tenth and the radial profiles | (G2) and O13 on fields with planted shares in the outer tenth and planted ring profiles (seed 7701), within 1e-10 | the outer band's edge at $`0.8 R_w`$: missed (derived) | MOVES TO THE WALL, O13 | none |
| C-19 | the comparison of the two walls | (G4) on planted trails: a rise above both terms reads a rise; a difference within twice the planted seed spread does not; one within $`10^{-2} \ \Phi_8`$ does not | (G4) without its seed term reads the second as a rise (derived) | MOVES TO THE WALL | none |
| C-20 | the rule (G3) | planted sets, one meeting each outcome and one missing each clause; M5.75's eight record stops as an input: NOT DECIDED, "no endpoint" and "no further fall" named | FALLS FURTHER, NO ENDPOINT without its clause on Φc reads the stored stops as that outcome: a word the start would give (derived) | (G3), every word | the stops' clauses (§ 13) |
| C-21 | the stationarity reader | (G5) at K = 0 on the stored line: $`\lvert \sigma \rvert`$ and $`\lvert \sigma_W \rvert \le 10^{-6}`$ on A and B; on the stored record stops $`\lvert \sigma \rvert \ge 0.1`$; the wall term with the whole stiffness k on Q23's toy with A2 (other parameters, grid A's geometry, K3) against its own value, 1.49e-6 of $`E_{\mathrm{pin}} + E_4`$, within 1e-12 | A2 counted with the pin: the line reads σ = 0.48, refused (derived) | O15, the check at every endpoint and line | both readings (Q13: −7.4e-16, −2.9e-15; −0.46 to −0.48) |
| C-22 | the plain term | (a) on a constructed pure winding (the pair block at constant split δ turning by φ/2 between r0 and $`R_w`$, the base elsewhere): $`\mathcal Q = \tfrac{\pi}{2} \delta^2 \ln (R_w / r_0')`$ summed over the elements outside the one that holds the transition at r0 ($`r_0'`$ its outer node), to the quadrature's order, within 1e-10 relative; (b) the gradient against central differences on toy fields carried by 24 angles (seed 7702), within 1e-6 of the largest entry; (c) the constant Hessian against differences of the gradient, within 1e-8; (d) on N and on 3N angles equal within 1e-14 | Dφ without $`\tfrac{1}{2} [J, \cdot \ ]`$: (a) reads 0 (derived) | part 2, part 3's second item | (a) at the stored line's own winding: the integral beyond ρ = 1 against the pure winding's (Q12; not the control's input) |
| C-23 | the sector solve with the term | (a) at K = 0 from the stored line: the end test at once, the profile within 1e-12; (b) on grid A at the wall 8 at $`K = 10^{-2}`$, a coefficient the run does not use, the solve's end meets (G5) with $`\lvert \sigma \rvert \le 5 \times 10^{-4}`$ and (G9) with $`\lvert S_{\mathrm{fit}} / S_{\mathrm{tail}} - 1 \rvert \le 4 \times 10^{-5}`$ (Q23's toy with A2 at that K, at the key's δ and H: 4.2e-5 and 3.6e-6; at other parameters 1.5e-5 and 3.3e-7: margins 12 and 11) | the term's gradient scaled by 0.9 in the solve: (b) misses (G5) and (G9) (derived) | part 2's lines, part 3's second item | none |
| C-24 | the core radius and the grid condition | on grid A, constructed half-gaps $`u = \tfrac{\delta}{2} \tanh (\rho / r_0)`$: rc equal to the root of the piecewise-linear interpolant found by a second code path (bisection on it) within 1e-14 relative, and to $`r_0 \ \mathrm{artanh} (\tfrac{1}{2})`$ within 1e-4 relative (linear interpolation on grid A's ratio errs by about $`(\Delta\rho / \rho)^2 / 8`$ = 7.6e-5 times a factor below one at that point; the audit's toy read 3e-6 to 4e-5); an r0 that leaves 2 nodes inside fails (G8), one that leaves 3 passes | the axis node counted: the profile with 2 nodes passes (derived) | (G8), every rung of part 2 | the stored line's rc (Q12; not the control's input) |
| C-25 | the slope fit and the core energy | on the constructed winding of C-24 with $`r_0 = 0.1`$ and K = 1: the fit against the constructed field's own analytic enclosed slope within 1e-6 on the window 2 to 6; $`S_{\mathrm{tail}}`$'s code against Q23's toy within 1e-8; B of (G10) against its closed form within 1e-8 relative | the window from 0.01 to 6: off by more than 1e-2 (derived) | (G9), (G10) | the stored line's slope by window (Q18; not the control's input) |
| C-26 | the separable reduction | (a) the reduction of (G11) on the pin alone, a multiplication operator: $`\alpha = \gamma = 0`$ as an identity; (b) the one-dimensional problem with its entry vector free along ρ (the closure of the family) on H0-1's stored line, the background whose values the record holds, reproduces the stored lowest values at 3/2, 7/2 and 23/2 on A, B and C within 1e-6 relative (an independent assembly of the same second variation; M5.73's agreed within 6.6e-9); on the closed form it is printed against them, 4e-4 apart being the distance of the two backgrounds | the co-rotation dropped from Dφ: (b) misses (derived) | item 1 | (b): M5.70's stored values (a reproduction) |
| C-27 | the minor-block term | (a) on the stored lines, where only the pair block changes, $`\mathcal Q_{\mathrm{mb}} = \mathcal Q`$ within 1e-14 relative; (b) on a field with content in the pair-to-spectator entries only, $`\mathcal Q_{\mathrm{mb}}`$ of the change reads 0 to round-off and 𝒬 does not | Π replaced by the identity: (b) nonzero (derived) | item 2, § 11 | none |
| C-28 | the kinetic operator | (a) on diagonal gradients $`A = \mathrm{diag} (a_0, \dots, a_3)`$: $`T`$ on the unit entry (i, j) equal to $`2 \eta_i \eta_j (\eta_j a_j - \eta_i a_i)^2`$ within 1e-12 relative; (b) against the registry's `k_apply` on random backgrounds within 1e-12; (c) $`T[\eta] = 0`$ within 1e-14; (d) (G14) on random pair-block gradients and pure velocities of each kind, the cross term zero within 1e-14 | the Frobenius contraction in place of $`\langle \cdot , \cdot \rangle_\eta`$: (a) reads every entry nonnegative (derived) | item 3 | none |
| C-29 | the stored files untouched | M5.75's C-10 with `research/checkpoints/m5_75/` added to the listing: identical before the first import and after the last process | one byte changed in a copied toy folder (derived) | every word | the listing of the four folders at plan time (file counts and sizes) |
| C-30 | the two signs, continued | on A24, `R1_A24_dir+_n0` and `R1_A24_dir-_n0` continued 30 steps: every iterate of the − sign the image by $`\mathcal D`$ of the + sign's, equal to the bit | M5.75's term breaking the flip, 1e-12 of the energy at one node: the iterates part (derived) | every word of part 1 | the two stops: images to the bit at step 300 (M5.75's C-6, a reproduction) |

M5.75's C-1 to C-5, C-8, C-9 and C-11 to C-14 run under the new identity with their known answers, bars and failing inputs; each is a reproduction of M5.75's reading and says so.

### 15. Sizes, parallel shape, run rules and the cut order

**Units:** M5.75 § 9's, independent of the machine. A run of R1 at its cap of c steps: 4c node-evaluations per sampled node, c + 1 Hessians, 13c + 1 factorizations, 20c solve pairs. The sampled nodes per evaluation: 54072 (A24), 81108 (A36), 108144 (A48), 108072 (B24), 55296 (A24w12).

| Part | Runs | At Caps: Node-Evaluations, Local-Hessian Points, Ring Projections, Factorizations |
| --- | --- | --- |
| part 1, the continuations, 700 steps | 2 on each of A24, A36, A48, B24; on A24 the second seed (2), the second sign (1), n = 0 (3) | 2.9e9, 4.3e9, 8.4e6, 1.27e5 |
| part 1, the wall arm, 1000 steps | 2 on A24w12; one sector solve, one carry | 4.4e8, 6.6e8, 1.5e6, 2.6e4 |
| part 2, 300 steps | 24: 2 kicks, 3 coefficients, 4 rungs; 6 sector solves, 12 carries | 2.5e9, 3.8e9, 6.8e6, 9.4e4 |
| part 3 | three items: a symbolic reduction and 33 one-dimensional eigenproblems; 6 sector solves and 66 half-integer blocks; two quadratic forms | under 1e7 node-evaluations; 66 block reads by the read's code |
| the serial part | C-15 to C-30, M5.75's controls as reproductions, the timing unit, C-29's listings | under 1e8 node-evaluations, 1e8 local-Hessian points, 300 factorizations |
| **all, at caps** | 40 runs and part 3 | **about 5.9e9 node-evaluations, 8.8e9 local-Hessian points, 1.7e7 ring projections, 2.5e5 banded factorizations, 3.8e5 solve pairs** |

**Memory, as a rule.** M5.75 § 9's: four banded arrays declared per run at its resolution, the element blocks on 3N angles held one chunk at a time, the launcher starting a run only while the declared arrays of the running runs stay under the value fixed at the launch from the machine's memory; the term's constant Hessian is added into the run's own band and declares none.

**Parallel shape.** One single-threaded process runs C-29's first listing, the timing unit, C-15 to C-25, C-26 to C-28, C-30 and M5.75's reproduced controls. Then a pool of at most 12 single-threaded processes, longest first: the A48 continuations; part 2's chains on A48 (each a line's carry at one coefficient, then its two kicks), A36, B24; the remaining continuations (A36, B24, A24); the wall arm (its solve and carry, then its two runs); part 2's A24 chains; the A24 prints; part 3's three items last. Part 2's six sector solves run first in the pool, each before the carries that need it. Then one process for the readers, the rules, the words, the summary, the figures and C-29's second listing.

**The timing unit and the projection** (before any control): M5.75's timing unit on the four resolutions and on A24w12, with the term's assembly beside it. The projection is the larger of the slowest chain (an A48 continuation after the serial part) and the total over 12 slots under the memory rule, against 30 hours. A projection made at plan time from M5.75's measured rates at their slow end (Q17; its numbers are kept with the probes, not here) puts the slowest chain under 30 hours. The memory value is fixed at the launch; the schedule was computed at two values: at M5.75's own, which admits five runs on A48 at once, the cut order reaches its step (5) (steps (3) and (5) both act) and leaves part 1 whole; at a value that admits eight, the total stays under 30 hours with no cut. So the three parts are planned as one go.

**The cut order,** once, before the controls, while the projection passes 30 hours. The cap is never lowered on some rungs only. While the slowest chain passes (it is part 1's A48 continuation, which only part 1's cap shortens): (A) the continuation's cap to 800 steps from the kick on every rung, the wall arm's with it; (B) to 600. While the total over 12 slots passes, part 1, the author's first priority, is shortened last among the parts, and a step that does not lower the projection is skipped: (1) the second sign's continuation; (2) the three continuations with n = 0, beyond C-30's 30 steps; (3) part 2's B24 runs (part 2's rules then read A24, A36 and A48 as § 10 writes it); (4) part 3 to a go of its own; (5) part 2's cap to 200 on every rung (kept on every angular rung, since the rule asks the fall converged across them, and set at a step M5.75's trail holds, so that the step-for-step print stands, as § 10 writes it); (6) the continuation's cap to 800 on every rung, the wall arm's with it, then to 600; (7) part 2 to a go of its own, which stands as its own record with its own review. Never cut: the controls; the solves and carries of what runs; the eight record continuations; the second seed's continuations (the spread of (G4)); the wall arm; part 2's record kicks on A24, A36 and A48 at the three coefficients, unless step (7). If the projection still passes 48 hours when the list is spent, the go does not start and the plan returns for an amendment. Goes are never placed back to back to pass the cap of one.

| Run Rule | Standard |
| --- | --- |
| scripts, stored files, checkpoints, the wall cap, a code fault | M5.74 § 8 and M5.75 § 9, unchanged; each stop's sha256 checked before it is read (C-17), a stop that fails it starts no run and every word that needs the run reads NOT DECIDED |
| a check missed | the run stops; nothing is rerun at another cap, coefficient or nE in the go |

### 16. Questions open to the author

The words of §§ 7 and 10 are given under these defaults; an answer that comes after the run is recorded as a dated note and changes no word.

| # | Question | Default |
| --- | --- | --- |
| 1 | Is "content ≥ 0.9 at ν = 3/2 and 0" in outcome (a) the sum of the weights of the change at the two numbers? | yes, the sum $`w_{3/2} + w_0`$ |
| 2 | In outcome (a), which quantity and which rungs does "the fall converged within 1e-2" compare? | the fall from the run's own start: A24 and A36 against A48, and B24 against A24, each within 1e-2 of the finer rung's fall |
| 3 | In outcome (c), what growth of the share of the change in the outer tenth of the radius counts as "grows along the run"? | a share of at least 1e-3 at the end or stop and at least ten times its value at step 300, on every rung at the wall 8 |
| 4 | In outcome (c), on which rungs, at which step and by how much must the fall rise when the wall goes from 8 to 12? | on A24, from fresh kicks on the line solved on the wall 12, by the same route to the same total cap, compared at the last step both runs reached, by more than twice the spread of the second seed and more than 1e-2 of the fall on the wall 8 |
| 5 | The continuation runs 700 more steps on every rung (1000 from the kick); a run that spends this cap with a further fall reads FALLS FURTHER, NO ENDPOINT. Is that the reading of a continuation that does not end? | yes |
| 6 | In the rule $`c_* = \sqrt{3ab}`$ on the line, which energies of the stored line are a, b and c? | a the commutator term, b the pin, c the coefficient times the line's plain-gradient integral on the wall 8; A2 in none of them |
| 7 | Is Q in $`\tfrac{1}{2} \mathrm{tr} (\partial Q)^2`$ the whole field of the functional of record, or its traceless part? | the whole field |
| 8 | In "below 0.1 E_line at c/c\* = 1", is E_line the energy of the line solved with the term at that coefficient, or the line of M5.75? | the line solved with the term, the other printed beside |
| 9 | Is the quadratic term on the minor block the plain term restricted to the co-rotating pair plane (G12), with its coefficient by the same rule, read at the zero-coupling key H0-1? | yes |
| 10 | For the kinetic operator of record, is the field of the functional read as the covariant tensor with its time-time entry negated and its other entries unchanged? | yes |
| 11 | With the term, the winding's tension pulls the far split in, so the fitted slope of the line's energy in the logarithm is expected below the closed form $`2 \pi K (\lambda_1 - \lambda_2)^2 w^2`$ by that tail's amount. Is the comparison with the tail the check that was meant? | yes: the check against the slope with the tail, the closed form printed beside |
| 12 | With the wall held, the stationarity relation carries a flux at the wall, $`\pi R_w^2 k {u'_w}^2`$, with k the whole radial stiffness on the half-gap. Should the relation be read with that term, or as confirmed, without it? | as confirmed, within a bar that holds the wall's flux at solved lines, and on the difference from the line at endpoints; the form with the wall term printed beside |
| 13 | On a background whose gradients lie in the pair block, the sign of the kinetic operator on a pure pair-to-time or pair-to-director vector follows from the block structure. Is a background, or a pair of vectors, wanted on which the sign is not fixed in advance? | no: the stored line and vectors, with the premises read |
| 14 | Is the term on the minor block meant to act on the pair-to-spectator entries, where the lowest vectors of the trend live, or on the pair plane only? | the pair plane only, as (G12) writes it |
| 15 | At this key the plan's estimates put the core wider by half a percent to five percent across the three coefficients. Is the ladder of core sizes, a factor of the square root of ten per two rungs, expected here, and does the condition of three radial points refer to the core radius of (G8)? | the three values stand as computed; the solved core radius is printed; the condition refers to (G8) |
| 16 | For the separable ansatz on a line of finite split inside a wall, which limit does "exact in the continuum" mean: the wall to infinity at fixed split, the split to zero, or the grid alone? | the limit that the residual of the reduction names, the others printed |

### 17. Plan-time probes

Reads of the stored record and toys only; local, not tracked. No descent was continued or started, no line of the functional was solved with the term or on the wall 12 (Q19 solved a toy radial problem of its own), and the term was evaluated on no displaced field; it was evaluated on the stored line itself, which gives the rule's inputs, and the stored stops were read. The scripts of record were imported only from a copy outside the stored folders, and C-29's listing of the four stored folders was taken before the first probe and after the last, the same.

| # | Read | Consequence |
| --- | --- | --- |
| Q10 | M5.75's step trails (radius, q, shift, trials, steps along negative curvature, rejected steps) of every run | § 3 |
| Q11 | the fall along the eight record trails and its decay between steps 100 and 300 | § 3, the cap |
| Q12 | the stored line's terms on A and B ($`E_4 = E_{\mathrm{pin}}`$ to round-off, the A2 energy, 𝒬 and its radial split), its half-gap profile, the entries it holds | §§ 8, 9, 11 |
| Q13 | (G5) at the stored line and at the stops; the outer share at the kicks and the stops; the radius that holds half of the change (0.056 at the kick, 0.17 at the stops) | §§ 5, 6, 13 |
| Q14 | (G7)'s numbers on A and B; the first-order predictions; the core estimates and the nodes inside them; H0-1's numbers | §§ 8, 9, 12 |
| Q15 | the sha256 of the 16 stored stops against M5.75's summary: all match | § 2, C-17 |
| Q16 | M5.75's trust-region rules on a toy curved valley with walls that turn over at a width ε (ε from 1e-1 to 1e-4), and with halving in place of quartering | § 3 |
| Q17 | the pool's schedule under the memory rule at the slow end of M5.75's measured rates, with the cut order's steps | § 15 |
| Q18 | the slope of the stored line's enclosed plain integral on four windows | (G9) |
| Q19 | a toy of the radial problem (the half-gap of a ½ winding with the plain term, the pin and a quartic, the wall held) on grid A's geometry, solved by Newton to round-off, at other parameters and at the run's: the far split's tail, the slope against S and against the tail, σ and σW; with no A2, so superseded for the bars by Q23 | (G5), (G9) |
| Q20 | in symbols: (G14), the cross term, and a turn of the pair plane on each kind | § 12 |
| Q21 | M5.75's eight record trails: a power law fitted on steps 100 to 200 against the mean fall per step over steps 201 to 300 | § 5 |
| Q22 | the reordered cut order's projection at two memory values, with Q17's schedule | § 15 |
| Q23 | the far field of the half-gap with the plain term, A2's radial stiffness and the pin, in symbols; Q19's toy with A2 at the key's ratio of stiffnesses, at the key's δ and H and at other parameters, on grid A's geometry and twice its nodes: the slope against both predictions, σ, σW and the share of the flux the outer element holds | (G5), (G9), C-21, C-23, C-25 |
| Q24 | the stored zero-coupling gaps of H0-1 to H0-3 on A, B, C, B′, C′ at four numbers, their grid extrapolation and their dependence on δ | § 12 |

### 18. Not blind

Read before the plan was written: this page's sections of 2026-12-18 to 2026-12-20 and the desk check; M5.75's page, findings and summary, its stored trails, stops and carries; M5.74's plan; M5.70's pages where the functional, the line, the wall readout and the solve are defined; M5.73's page and findings for the vectors and the kinetic forms; M5.76's page; the registry of record; the author's posts of 2026-12-14, 2026-12-15, 2026-12-18 and 2026-12-19 (the answers) as archived. Known: M5.75's falls, contents, counts and stops; the route's radius cycle; the stops' σ and outer share; the stored lines' numbers; that the values at 3/2 do not follow the wall; that FALLS FURTHER, NO ENDPOINT is the expected word of part 1, that the kinetic sign is fixed by the block structure under its premises, that KEEPS THE TREND is expected, and that the stored zero-coupling values give NOT EXACT at fixed split in the limit of the grid, with a gap vanishing as the split goes to zero (§§ 12, 13); the plan's audit and its toys. Not known: whether a continued descent ends, where and with what content; the fall on the wall 12; the lines solved with the term, their counts and values at 3/2, their falls and checks; the three readings of part 3.

### 19. Not computed

| Item | Why |
| --- | --- |
| the stops of R2 continued; a second route | § 2 |
| the wall 12 on A36, A48, B24; any other wall | the budget; (G4) reads A24 |
| the plain term on the wall 12; a slope from two walls | the budget; the slope is read from the enclosed energy (G9) |
| kicks at numbers other than 3/2 | M5.75's scope |
| an escalation of a cap or of nE after a reading | a rule chosen after a reading |
| the term's second variation along the stored vectors at plan time | evaluating the term on the displaced line is the run |
| bending and helical modes; the time evolution; a value of the continuum functional | M5.75 § 14 |
