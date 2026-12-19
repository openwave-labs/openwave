# M5.75: the kicked relaxation at 3/2 with the energy sampled on more angles than carry the field

> Opened 2026-12-16 at the review of [M5.74](m5_74_task_details.md), whose descents reached no endpoint and whose fall in energy was, at 13 of its 17 stops, a property of the grid's angular sampling ([findings](m5_74_findings.md) § 8b). Roadmap row: [`m5_roadmap.md`](../m5_roadmap.md). Thread record: [`m5_32_convo.md`](m5_32_convo.md).

**Status: planned on 2026-12-16 (UTC), audited once, revised, rechecked and revised again; run under the user's go of 2026-12-18 (UTC) ([findings](m5_75_findings.md)); reviewed and closed on 2026-12-19 (UTC).** The TASK PLANNING below fixes the energy, the starts, the routes of descent, the ladder of resolutions, the readouts, the words, the controls and the budget before any run. The plan was posted and answered on 2026-12-16 (UTC), every default standing, and the author's answers of 2026-12-18 (UTC) change nothing in it; nothing ran before the user's go.

## The task

Repeat the kicked relaxation of M5.74 on the stored ½ line of M5.70 with the energy, its gradient and its Hessian evaluated on more angles than carry the field, so that a fall cannot come from the sampling, and with "no endpoint on any resolution" as an outcome the run can give and score.

## What M5.74 left

| Fact | Where |
| --- | --- |
| all 17 kicked descents stopped at their damped cap (200 steps on path I; 30 after path II's L-BFGS-B part), none reached an endpoint; the endpoint words read NOT CONVERGED, the energy words and the word on the two spectator choices NOT DECIDED | [findings](m5_74_findings.md) §§ 3, 4 |
| on twice and four times the run's angles, the 13 stops of path I with the common perturbation lay above their own start; 10 of them above the line, by $`3.7 \times 10^{-5}`$ to $`9.4 \times 10^{-3}`$ of the line's energy | § 8b |
| two falls held on more angles: the pair with no common perturbation (the stop $`1.797 \times 10^{-6}`$ of the line's energy below it, the start $`1.43 \times 10^{-6}`$), and path II ($`1.333 \times 10^{-3}`$ and $`1.312 \times 10^{-3}`$ below the line on 48 and 96 angles) | § 8b |
| the damped steps: the Levenberg parameter of the last kept steps between 0.01 and 1; at the stops 453 to 2106 values below $`-10^{-5}`$ (the line: 88 on 24 angles); every stop with the perturbation but one held 0.29 to 0.99 of its change at the two top periodic numbers (the other, 0.63 at the two top antiperiodic numbers) | § 4 |
| path II: L-BFGS-B lowered the energy on 24 angles by about $`1.3 \times 10^{-3}`$ of the line's in 65 and 64 evaluations (23 and 25 iterations), then stopped on scipy's test that an iteration lowered the objective, the summed energy over its start, by nothing; 30 damped steps followed | § 4 |
| the carries and the pre-test met on every resolution; every control met | §§ 6, 7 |

## The author's answers of 2026-12-16 (UTC)

The plan went out on 2026-12-16 ([discussioncomment-20461095](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20461095)) and the author answered the same day, before any run ([discussioncomment-20462443](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20462443); [thread record](m5_32_convo.md); evidence, not resolution). The defaults of § 11 stand: questions 1, 2 and 4 as asked; the choices of questions 3 and 5, stated in the post, "are fine as written". No word, bar, start, route or control changes.

**A third dated statement, recorded before the run.** "with the commutator quartic alone, angular structure that commutes with the radial change costs nothing, so a fall into the finest numbers the rung carries is expected." It is set beside the two statements of § 7, per record kick, and carries no word of its own:

| The Outcome Of § 5 | Against The Expectation Of 2026-12-16 |
| --- | --- |
| MOVES TO THE GRID'S LIMIT | agrees, on the descents up to their caps |
| A MINIMUM ON THE LADDER | differs |
| NOT DECIDED | no statement |

**The functional here is not the commutator quartic alone.** Key H-2 carries the pin and the eigenvalue-gradient term of reading A2, which is quadratic in the gradients of the eigenvalues. What costs nothing is angular structure that commutes with the radial change and leaves the eigenvalues where they are. The expectation is read on that functional, and the findings say so.

**The scaling argument in the same answer.** The author writes that "the quartic plus the eigenvalue potential gives no size, by Derrick scaling", as the reason why a positive quadratic gradient term is necessary. Under a uniform scaling by $`R`$ the two energies are $`a R^{-1} + b R^{3}`$ in three dimensions and $`a R^{-2} + b R^{2}`$ per unit length of a line; with $`a, b \gt 0`$ each has one minimum, at $`R^{4} = a / 3b`$ and $`R^{4} = a / b`$. So this scaling gives a size and does not show the term to be necessary. The capstone 6.6 says the same (its paragraph 26: the quartic and the potential "already balance at a finite core in three dimensions", and in a line's cross-section "wherever the charged axis supplies the second gradient"); what its tables exclude is the quartic alone. The argument that bears on this task is the other one, the directions the commutator does not price, which no uniform scaling sees.

**The next task the author names,** if the run confirms the expectation: the same kick with ½ tr(∂Q)² added. It is not opened here. Its plan would have to settle two things first: the line and its two vectors are stationary for the functional without the term, so both are solved again with it; and the plain term prices every winding of unequal eigenvalues outside the core, so a line's energy grows with the logarithm of the wall's radius (the capstone 6.6 asks for no quadratic stiffness of the charge axis outside the core, where a point charge's energy would grow linearly with the radius). It also meets the second item of [M5.76](m5_76_task_details.md), a quadratic term on the minor block only.

**Gate.** The plan's post and the author's answer are done; what is left is the user's go.

## The author's answers of 2026-12-18 (UTC)

The post on [M5.71.3](m5_71_3_task_details.md) and [M5.71.4](m5_71_4_task_details.md) ([discussioncomment-20501804](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20501804)) carried the scaling point of the section above as a question, and two questions on the task the author named after this one. The author answered in a reply under it ([discussioncomment-20504117](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20504117); [thread record](m5_32_convo.md); evidence, not resolution). No word, bar, start, route or control of this plan changes.

**The scaling point.** "Agreed, and the unpriced directions can be named exactly. The commutator $`[\partial_i Q, \partial_j Q]`$ vanishes identically when all gradients commute: on every texture that depends on one coordinate only (walls), and on every texture whose twisting shares one axis, so that $`\partial_i Q = \partial_i \varphi \ [J, Q]`$ for one generator $`J`$. That second case includes a line's cross-section winding about the line. There the quartic is zero, and that is where the kick can fall (S)." The author adds that this is what paragraph 26 of the capstone means by "wherever the charged axis supplies the second gradient". The grade S is the author's. The two cases are one line of algebra each; the second was checked symbolically for an unequal pair at fixed eigenvalues, and where the eigenvalues change in space the commutator of the same winding is not zero ([`m5_77_scaling_check.py`](../scripts/m5_77_scaling_check.py), checks 5 and 8): it is proportional to the split times the cross product of the split's gradient with the winding's, the radial change meeting the angular one. So on a line the quartic vanishes outside the core and not inside it, which is how question 2 of § 11 put it. It sits beside the expectation of 2026-12-16 and carries no word. As the section above says, the functional of this task is not the commutator quartic alone.

**The task after this one, [M5.77](m5_77_task_details.md).** The author's answers on the kick with ½ tr(∂Q)² (a rule for its coefficient, the second solve of the line, a check on the line's energy, and an expectation dated before that run) are recorded on its page. It stays behind this task's result, as the author conditioned it on 2026-12-16.

**Gate.** The answer that the roadmap row waited for is in; what is left is the user's go.

## TASK PLANNING (2026-12-16)

This section governs the run. Its object is M5.74's: key H-2 of M5.70's Hessian read (reading A2, $`K_\lambda / \sqrt{\kappa H}`$ = 0.051, δ = 0.03, ε = δ/10, the wall 8), its stored ½ line and its two stored vectors at ν = 3/2. What is unchanged is cited by section of [M5.74's plan](m5_74_task_details.md#task-planning-2026-12-14-staged-the-words-are-fixed-before-any-kick) ("M5.74 § n") and not written again; what differs is written here. Equations (F1) to (F8), the controls C-1 to C-14 and the probes Q0 to Q9 are this plan's; (E1) to (E7) name M5.74's equations. The records of M5.70, M5.73 and M5.74 are read only. The author's answers are evidence, not resolution.

**Audits.** The plan was audited once in a fresh context: 2 blockers, 8 major and 6 minor findings, each checked before it was folded, by reading, by arithmetic or on a toy (Q6 to Q9); one was folded in part (below). The blockers: C-13's known answer was wrong (the band minima of the functional it named sit at low numbers, so the rule read A MINIMUM there, and from a small start the trust region stopped at the top numbers: an unstated start decided), and every fall was counted from the line, below which every start already lies, so three clauses were met before the run. Their fixes: C-13 rebuilt on one ring with stated starts and four cases (Q6), and A MINIMUM ON THE LADDER given a clause of convergence of the fall; every fall counted from the run's own start (§§ 5, 7, 10). The major findings: caps decided the ladder (now one cap on every rung, the ordering of the falls a print, the outcome renamed MOVES TO THE GRID'S LIMIT with a license on the descents only, the content read along the descent); M5.70's 8 negative directions at every half-integer number were not stated, and the common perturbation seeded A24's top numbers only (stated; the perturbation now holds numbers up to 5 and 11/2); the trust region had no rule at round-off, for spent factorizations, at a vanishing gradient, or for a sector's own minimum (four rules, probed in Q7); C-5's failing input could not fail (it now starts at the saddle, Q7); C-12's known answer was unknown (now a closed form on (F4)'s own quantity, Q8); the words overlapped (three ordered lists); controls had already been run on their inputs in M5.74's go and reads (a column says which, and C-11 gains a reference that does not share (F1)'s density); (F5), O9 and R2's resume had no control (C-14, C-9 (h), M5.74's deviation 4). The minor ones: path II's cap, the stop's cause stated as an inference, the objective's scale, the sizes rescaled with the measured exponents, question 2 reworded, two rows added to the table against the author's statements, a symbol used twice, L6's reach, a timing sentence, the stopped probes disclosed, (F4)'s blind spot, A36's count. Folded in part: the decision asked C-13's case without a minimum to read neither outcome; from a small start the trust region moves it into the top numbers, which MOVES TO THE GRID'S LIMIT describes correctly (Q6), so that case runs from two starts, and only the start at number 3 reads neither. A recheck of the revision closed 13 of the 16 and found 1 blocker and 3 major points, all folded: the inverse iteration's start could vanish where the gradient does (now a fixed floor, confined to the run's own sector and to n's numbers, of n's size); an endpoint at a true minimum could be refused by round-off (now two grades of endpoint); a shallow saddle could hold the round-off rule (now the radius grows); and the probe's rules differed from the page's (Q7 rerun with the page's rules). The second revision was not audited again.

**Scope.**

| Part | In This Task | Not In This Task |
| --- | --- | --- |
| object | M5.74's line and vectors (M5.74 §§ 1, 2), carried to four resolutions: A24, A36, A48 (grid A, 24, 36, 48 carrying angles) and B24 | other keys, walls, inner cuts; grids C, B′, C′ |
| energy | (F1): the density of (E1) summed on $`n_E = 3N`$ angles of the field that N angles carry, through the exact interpolation; its gradient and Hessian as maps of the same unknowns (F2) | (E1) at its carrying angles; any new term in the functional |
| descent | route R1, the record: a trust region in the metric of M5.74's preconditioner, with the exact Hessian and steps along negative curvature; route R2 on A24: preconditioned L-BFGS-B on the change summed per sample, then R1's trust region | M5.74's damped driver as a route; a time evolution |
| outcomes | a minimum that agrees across the ladder; descents that move into the grid's limit; not decided | a continuum statement |
| the zero-coupling trend and the kinetic operator | none | [M5.76](m5_76_task_details.md) |

**Definition of done.** The words of § 7 given, or the control of § 8 that was not met named with its consequence; every readout of § 6 printed for every run; the carry checks of § 2 on each resolution; C-11 read; the summary JSON, the findings page and the figures written; the doc checker clean on every touched page; the files of M5.70, M5.73 and M5.74 unchanged (C-10).

**Gating.** The plan's independent audit with its findings folded (done once, above); the plan's post on the thread and the author's answer to it (every question of § 11 carries a default that lets the task run, and an answer after the run changes no word); then the user's go.

**Run budget.** Sized in § 9 in machine-free units: about $`2.8 \times 10^{9}`$ sampled node-evaluations, $`2.1 \times 10^{9}`$ local-Hessian points, $`4.2 \times 10^{6}`$ ring projections, $`6.5 \times 10^{4}`$ banded factorizations and $`1.2 \times 10^{5}`$ triangular solve pairs at every cap, over 18 runs; one process for the controls and the carries, then a pool of at most 12 single-threaded processes, one per run. One go is capped at 48 hours of wall time; the plan aims at 30, and the cut order of § 9 applies if the projection passes 30.

**Blindspot pass.**

| Family | Risk Here | Answer |
| --- | --- | --- |
| unvalidated instrument | the interpolated energy, its gradient through the interpolation's adjoint, the projected assembly, the trust region and its rules, the checks (F4) and (F5), the ladder's reader: new code | C-2, C-4, C-5, C-9, C-11 to C-14 meet known answers before any of it touches the line; the line's carry on the new energy reproduces M5.74's numbers (§ 2) |
| artifact read as result | a fall taken from the sampling of the eigenvalue terms, which no finite $`n_E`$ makes exact (F3); a fall at the radial quadrature; an endpoint set by the route; a clause met by the start | (F4) and (F5) with their own outcome; two routes on A24; C-11; every fall counted from the run's own start, and the clauses a start meets listed (§ 10) |
| unfalsifiable check | a ladder rule that no outcome can reach, or that every outcome reaches | C-13 reaches each outcome of (F8) on a constructed problem with a known answer, and each case is another's failing input |
| resolution mistaken for accuracy | a minimum or a fall read on one rung | every word asks the four resolutions and a fall converged across them; the content by number and by radius at every end and along the descent (O8, O9) |
| ceiling-to-point creep | a stop's energy read as an endpoint; a capped descent read as "no endpoint exists"; any of it read as a continuum statement | a stop gives an upper bound with no endpoint word; MOVES TO THE GRID'S LIMIT licenses a statement on the descents up to their caps only (§ 5) |
| wrong diagnostic for the regime | a descent read as a dynamics; a quasi-Newton stop read as a minimum; a sector's minimum read as a minimum | only the trust region's end test, a factorization over all ten entries, makes an endpoint (§ 4); MINIMUM IN ITS SECTOR ONLY |

**Consumers.**

| Consumer | What It Reads | Instrument Check It Needs |
| --- | --- | --- |
| the author's two dated statements | the words of § 7 and their table against the statements | § 2, C-1 to C-14 |
| the results post on the thread | the words, the falls with their spreads, the ladder's readouts, the figures | all of § 8 |
| a later task on the functional's regularization | the outcome of § 5 and the content by number along each descent (O8) | C-12, C-13 |

**Research body.** The scripts `m5_75_energy.py` (the interpolated energy, its gradient and the projected Hessian), `m5_75_descent.py` (the routes, the end test, the checks), `m5_75_run.py` (the controls, the carries, the launcher, the readers and the words) and `m5_75_report.py` (the summary and the figures) in [`../scripts/`](../scripts/), importing M5.74's [`m5_74_kick.py`](../scripts/m5_74_kick.py) and the scripts it imports unchanged; the summary `m5_75_summary.json` in [`../data/`](../data/); the findings `m5_75_findings.md` beside this page; the figures `m5_75_descent.png` (the energy along each descent on 3N and on 6N angles), `m5_75_ladder.png` (the content by number at the stated steps and at every end, per rung) and `m5_75_sections.png` (M5.74's O7) in [`../plots/`](../plots/). The fields at the ends stay local under `research/checkpoints/m5_75/run/`, with a manifest.

### 1. The energy

**The field and the energy.** The unknowns x are M5.74's on N carrying angles (M5.74 § 1: the axis's ten lab numbers, each free ring's samples, the Nyquist content of the periodic entries and the wall ring held), $`X(x)`$ their samples, and $`I_n`$ the exact spectral interpolation to n angles (M5.74's `interp_angles`): the co-rotating numbers of the grid kept as they are (periodic $`\lvert m \rvert \lt N/2`$, antiperiodic $`\lvert \nu \rvert \le (N - 1)/2`$), none added. With $`E_{\mathrm{PG}}^{(n)}`$ the functional (E1) on the same radial grid with n angles:

```math
\Delta^{(n)} [x] = E_{\mathrm{PG}}^{(n)} \left[ I_n X(x) \right] - E_{\mathrm{PG}}^{(n)} \left[ X_{\mathrm{line}} \right] \quad \text{summed per sample} , \qquad n_E = 3N \qquad (F1)
```

The record's energy is $`\Delta^{(n_E)}`$, the change from the line summed per sample against the line's sample (M5.74's form of (E4)). Its gradient and Hessian are maps of the same unknowns, with $`\mathsf C`$ the linear part of $`x \mapsto X`$:

```math
\nabla_x \Delta^{(n_E)} = \mathsf C^{\mathsf T} I_{n_E}^{\mathsf T} \ \nabla_Y E_{\mathrm{PG}}^{(n_E)} , \qquad \mathsf H = \mathsf C^{\mathsf T} I_{n_E}^{\mathsf T} \ \mathsf H_Y^{(n_E)} \ I_{n_E} \mathsf C \qquad (F2)
```

$`\mathsf H_Y^{(n_E)}`$ is M5.74's element assembly at 3N angles (its local Hessian at a general point, C-3); each element's three ring blocks are multiplied by the ring's interpolation matrix before the band is formed, so the band keeps M5.74's size on N angles and the samples on 3N angles never form a band.

**Which terms alias, and why.** On a field the grid carries, every entry of $`\tilde M`$ and of $`D_\varphi \tilde M`$ at a Gauss point is a trigonometric polynomial in φ of numbers at most $`m_* = (N - 1)/2`$, and the sum on n equal angles integrates $`e^{i k \varphi}`$ exactly for $`\lvert k \rvert \lt n`$ and aliases it onto $`k \pm n`$ otherwise. $`A`$ and $`B`$ are linear in x ($`J`$, the generator of the pair plane in $`D_\varphi`$, commutes with $`\mathrm{diag}(g, 0, 0, 1)`$), and the pin is $`H \left( \mathrm{tr} \ \tilde M^2 - 2 \sum_a d_a \lambda_{(a)} + \sum_a d_a^2 \right)`$, so:

```math
\kappa \left\lVert [A, B/\rho] \right\rVert_F^2 : \ \lvert k \rvert \le 4 m_* = 2N - 2 ; \qquad \mathrm{tr} \ \tilde M^2 : \ \lvert k \rvert \le N - 1 ; \qquad \sum_a d_a \lambda_{(a)} , \ F_{A2} : \ \text{not polynomial in } \tilde M \qquad (F3)
```

The commutator term is exact on $`n \ge 2N - 1`$ angles and the trace part of the pin on $`n \ge N`$. The ordered-eigenvalue part of the pin and the term A2 are exact on no finite n: their angular sums converge at a rate set by how close the eigenvalues come against the field's angular change (a kink of $`\lambda_{(a)}`$ where two cross; the A2 term turns over where $`\Delta_P^2`$ passes $`\varepsilon^2`$). At the line, angle independent, the second variation is a product of two fields carried by N angles, numbers at most N − 1: the line's values, counts and stationarity on 3N angles are M5.74's (§ 2).

**What $`n_E`$ is needed: the probes.** Q1, on toys of grid A carried by 24 angles (§ 12): the commutator term on 48, 72 and 96 angles agreed with 192 within $`1.2 \times 10^{-15}`$ of its change on every toy and was off by up to $`2.3 \times 10^{-2}`$ on 24; the A2 term and the pin on 48 angles were off by up to $`2.2 \times 10^{-2}`$ and $`2.6 \times 10^{-3}`$ of their changes on rough toys, converging irregularly (A2 on a kicked toy: $`5.5 \times 10^{-4}`$, $`6.4 \times 10^{-3}`$, $`9.6 \times 10^{-5}`$ on 48, 72, 96). Q2 and Q3 ran descents on a toy carried by 12 angles and read each stop on more angles:

| Descent On The Toy | $`n_E`$ | Fall On $`n_E`$ / Toy Line | Its Change On $`2 n_E`$ Against $`n_E`$ |
| --- | --- | --- | --- |
| L-BFGS-B, 3000 iterations (Q2) | N | $`3.87 \times 10^{-2}`$ | 0.12 of the change |
| the same | 2N | $`4.04 \times 10^{-2}`$ | $`3.3 \times 10^{-6}`$ |
| the same | 3N | $`4.06 \times 10^{-2}`$ | $`3.2 \times 10^{-9}`$ |
| M5.74's damped driver, 200 steps (Q3) | 2N | 0.747 | $`3.6 \times 10^{-3}`$, all of it in A2 |
| the same, stopped at a failed factorization after 97 steps | 3N | 0.734 | $`3.3 \times 10^{-5}`$ |
| the same, after 96 steps | 4N | 0.643 | $`3.2 \times 10^{-4}`$ |

So 2N, the least sampling at which the commutator is exact, still left a long descent free to take a part of its fall from the sampling of A2, and 3N did not on the toys. The record samples on $`n_E = 3N`$ and checks on 6N.

**The sampling check (F4)**, the outcome it can give, and its bar:

```math
\frac{\left\lvert \Delta^{(2 n_E)} [x] - \Delta^{(n_E)} [x] \right\rvert}{10^{-3} \ \lvert \Delta^{(n_E)} [x] \rvert + 10^{-12} \ \lvert E_{\mathrm{line}} \rvert} \le 1 \qquad (F4)
```

read at every 10th iterate of R2's first phase, at every accepted step of the trust region, and at every end or stop (where the change on 12N angles is printed beside). A miss stops the run with SAMPLING NOT HELD (§ 7). Basis: the bar lies 30 times above the toy's worst case at 3N and three times below its case at 2N; the floor $`10^{-12} \lvert E_{\mathrm{line}} \rvert`$ is M5.74's bound on a rise (M5.74 § 14). Its blind spot: a component of the density at a number that is a multiple of $`2 n_E`$ aliases alike on $`n_E`$ and on $`2 n_E`$ angles, so (F4) cannot see it. What covers it at every end and stop: the change on 12N angles (O10), which separates the multiples of 6N that are not multiples of 12N, and the per-term readout; at the steps between, nothing. The size of the eigenvalue terms' content at such numbers is estimated only from one toy of Q1 (A2 on 96 against 192 within $`10^{-4}`$ of its change on the kicked toy).

**The radial counterpart.** The six Gauss points do not alias in the same way. Each element carries its field linearly between its two nodes, so no field lies between the samples for the quadrature to miss: the commutator's integrand $`W_q L_k \lVert [A, B] \rVert_F^2 / \rho`$ is a quadratic in t over a linear one, integrated by six points to order $`(L_k / \rho)^{12}`$ (on the axis element $`B`$ vanishes linearly and it is a polynomial), and the eigenvalue terms see the whole linear field of the element. What remains is a quadrature error of a fixed field, largest where two eigenvalues cross inside an element, checked by

```math
\frac{\left\lvert \Delta_{12}^{(n_E)} [x] - \Delta^{(n_E)} [x] \right\rvert}{10^{-4} \ \lvert \Delta^{(n_E)} [x] \rvert + 10^{-12} \ \lvert E_{\mathrm{line}} \rvert} \le 1 \qquad (F5)
```

with $`\Delta_{12}`$ the change on 12 Gauss points per element, at every 50th accepted step and at every end or stop; a miss reads RADIAL SAMPLING NOT HELD, with the same consequence as (F4). Basis: on grid A's toys the two agreed within $`8.9 \times 10^{-9}`$ of the change (Q1); on the toy grid of 30 radii, whose elements are 37 percent of their radius long, within $`1.1 \times 10^{-5}`$ at every stop, the same for every $`n_E`$, which no descent took (Q2). That (F5) fires where it should is C-14. The radial resolution itself is the rung B24.

### 2. The carry

M5.74 § 2 on each of the four resolutions, its checks L1 to L5 and their words unchanged, evaluated with (F1). By (F3) the readings on A24, B24 and A48 are M5.74's to round-off (findings § 7): they test the new code against a known answer. L5 is due at 88 on A24 and B24, at 136 on A36 and at 184 on A48: 8 values below $`-10^{-5}`$ at every half-integer number from 3/2 to the rung's top, as M5.70's supplementary read found on every grid ([findings](m5_70_hessian_findings.md)) and M5.74's count on 48 angles read. One check is added: L6, the line's energy by (F1) on 3N angles against (E1) on N angles within $`10^{-13}`$ relative; the line is independent of the angle, so L6 tests only the angular weights and the interpolation of a constant field. The pre-test (E4) runs as M5.74 § 3 wrote it, with (F1): a kick of one harmonic at 3/2 has numbers at most 6 in its commutator term, which (E1) on N angles held exactly, and M5.74's starts read the same on N, 2N and 4N angles (findings § 8b), so it is expected at M5.74's ratios.

### 3. The starts

The kicks are M5.74's (E3), with its amplitude rule and its pre-test. The common perturbation $`n`$ is M5.74's field of the continuum with one change: it holds the numbers up to 5 (periodic) and 11/2 (antiperiodic) only, its coefficients drawn from the generator seeded 7576 (the second seed 7577) in M5.74's order, its amplitude fixed on A24 by (E3) and used unscaled elsewhere.

**Why the perturbation changed, and what was known.** At the line every rung offers descent at its own top numbers: M5.70's supplementary read found 8 negative directions at every half-integer number from 3/2 to 23/2 on every grid, and on 48 angles 8 at every half-integer number the grid carries (184 = 8 × 23, § 2). M5.74's perturbation held the numbers up to 11 and 23/2, the top numbers of A24 and of no finer rung, so it seeded A24's top numbers directly and the finer rungs' not at all: a difference across the rungs set by the start, which bears on the top-number content and the mean number of § 5. With numbers up to 5 and 11/2, the start puts nothing at or near the top of any rung (the lowest top number is 10 on A24). The route's seed (§ 4) holds the same numbers, lies in the run's own sector and is no larger than n: so growth at the top numbers, or in the other sector beyond n's level, does not come from the start or from the route's seed; it comes from the descent through the products of the functional, or from the round-off of the arithmetic, which this plan does not separate from it. The starts therefore differ from M5.74's in their perturbation; the kicks and their amplitude do not.

| Start | Where | Route | Role |
| --- | --- | --- | --- |
| pair-to-director +, s = 0.01, with $`n`$ | A24, A36, A48, B24 | R1; R2 on A24 | record |
| pair-to-time +, s = 0.01, with $`n`$ | A24, A36, A48, B24 | R1; R2 on A24 | record |
| pair-to-director + and −, n = 0 | A24 | R1 | the code control C-6; the descent in its own sector |
| pair-to-time +, n = 0 | A24 | R1 | the descent in its own sector |
| pair-to-director −, with $`n`$ | A24 | R1 | the print of the two signs (M5.74 C-6 (b)) |
| both record kicks, the second seed | A24 | R1 | a print (M5.74 § 6) |

**What the perturbation is for.** Each start is fixed by the flip of the other spectator axis ($`\mathcal T`$ for the pair-to-director kick, $`\mathcal D`$ for the pair-to-time kick, M5.74 § 5), so without $`n`$ a descent never leaves its sector. $`n`$ puts $`10^{-6}`$ of the kick into the other sector, so that an endpoint unstable against the other spectator choice can leave it; growth of that part far beyond its start (M5.74's sector reading $`A_{\mathrm{other}}`$) says the sector's endpoint is not a minimum against the other choice.

| Start | What It Can Show | What It Cannot Show |
| --- | --- | --- |
| a record kick | the fall, the end, the split, the sector, whether the end is a minimum against the other spectator choice; the ladder's outcome | anything at another key or for another kick |
| a kick with n = 0 | the lowest state its sector reaches from the kick, and whether that state is a minimum over all ten entries or of its sector only | whether a descent leaves the sector: nothing puts it there |
| the second sign, the second seed | whether the end depends on the sign under the turn by $`2\pi/3`$, or on $`n`$ at its level | a word: both are prints |

### 4. The descent

**What M5.74's numbers say.** The damped driver crept: its Levenberg shift, a multiple of the absolute diagonal, had to pass the most negative of hundreds of values (453 to 2106 at the stops), so every step was of the size of the gradient over the shift, and 200 steps made no switch to Newton steps. The preconditioned quasi-Newton route fell about a thousand times further in 65 evaluations and needed no Hessian after its preconditioner. It stopped on scipy's test that an iteration lowered the objective, the summed energy over its start, by nothing; that the change it missed lay below the round-off of the summed energy is an inference, as its trail was not stored. It has no end test: a quasi-Newton stop cannot tell a minimum from a saddle.

**What the toy says.** Q3 ran four routes from one start on the toy of Q0 carried by 12 angles, the energy on 3N angles, the exact Hessian (F2) (dense on the toy), the trust region's subproblem solved exactly by eigenvectors in place of the trial factorizations below:

| Route On The Toy | Fall / Toy Line, By Hessians Used | How It Ended |
| --- | --- | --- |
| M5.74's damped driver | 0.081 at 20, 0.543 at 50, 0.734 at 97 | its first Newton step, taken with no energy test, reached a state whose factorization failed (a value of $`-4.0 \times 10^{4}`$): NOT CONTINUED |
| the trust region in the metric $`\mathsf G`$, after 1500 L-BFGS-B iterations (0.152) | 0.204 at 25, 0.249 at 49 | the radius fell to between $`10^{-6}`$ and $`10^{-4}`$ and stayed there: in the metric of the samples the core entries, of small weight, set every step; the probe was stopped there |
| the trust region in the metric $`\mathsf M`$ below, from the start | 0.338 at 23, 0.522 at 43, 0.638 at 60 | still falling, 62 values below $`-10^{-5}`$; the probe was stopped there |
| the same, after 1500 L-BFGS-B iterations (0.152) | 0.356 at 20, 0.554 at 40, 0.625 at 58 | the same, 53 values below $`-10^{-5}`$ |

On the toy the gradient route bought little before the trust region, and the trust region in $`\mathsf M`$ fell per Hessian as the damped driver did, with a test on every step; in M5.74's run the gradient route fell a thousand times further than the damped driver. The record is the trust region in $`\mathsf M`$; the gradient route followed by it is the second route.

**The metric of the steps.** $`\mathsf M = \mathsf H_{\mathrm{line}} + 10 \ \mathsf G`$, M5.74's preconditioner of path II, factorized once per run (by (F3) it is the same on N and on 3N angles); 10 lies above the line's lowest value, −5.68.

**Route R1, the record: the trust region,** with the exact Hessian (F2):

```math
s = \underset{\lVert s \rVert_{\mathsf M} \le r}{\mathrm{arg \ min}} \left( g^{\mathsf T} s + \tfrac{1}{2} s^{\mathsf T} \mathsf H s \right) , \qquad q = \frac{\Delta^{(n_E)} [x + s] - \Delta^{(n_E)} [x]}{g^{\mathsf T} s + \tfrac{1}{2} s^{\mathsf T} \mathsf H s} \qquad (F6)
```

The step is $`s = - (\mathsf H + \mu \mathsf M)^{-1} g`$ with $`\mu \ge 0`$ the smallest shift that makes the banded factorization succeed and the step fit the radius. A step is accepted when $`q \gt 10^{-4}`$; the radius is quartered when $`q \lt 1/4`$ and doubled when $`q \gt 3/4`$ at the boundary; it starts at a tenth of $`\lVert x_{\mathrm{start}} - x_{\mathrm{line}} \rVert_{\mathsf M}`$, and at no less than $`10^{3} \nu_0`$, with $`\nu_0`$ the size of the seed below. The numerator of q is a difference of two changes summed per sample, so it carries no round-off of the whole energy. Cap: 300 steps, the same on every rung. Its rules, each made to end:

| Rule | Standard |
| --- | --- |
| the shift | trial factorizations of $`\mathsf H + \mu \mathsf M`$: μ = 0, then 1 ($`\mathsf M`$ lies above the line's lowest value), then four times larger to the 6th trial, then ten times larger; once one succeeds, the remaining trials bring μ down by bisection toward the last that failed while the step stays inside the radius, or onto the radius by Newton's iteration on $`1/\lVert s \rVert_{\mathsf M} - 1/r`$; at most 12 trials per step. If none of the 12 succeeds the run ends, FACTORIZATIONS SPENT, its state read as a stop |
| the step along negative curvature | where the step at the final shift lies inside the radius while $`\mathsf H + \sigma_b \mathsf G`$ does not factorize, it is completed to the radius along the lowest vector of $`(\mathsf H, \mathsf M)`$, by 20 solve pairs of inverse iteration with the same factor, with the sign that lowers the model. The iteration starts from the step plus $`x - x_{\mathrm{line}}`$ plus a seed w of fixed size $`\lVert w \rVert_{\mathsf M} = \nu_0`$, so that the start never vanishes, also where the gradient and the change from the line both do. w is drawn from the generator seeded 7578 and confined to the run's own spectator sector (even under the flip that fixes its start) and to the numbers n holds (up to 5 and 11/2); $`\nu_0 = \lVert n \rVert_{\mathsf M}`$ on the run's resolution, the same number for the n = 0 runs, whose w is also even under the other flip, so that the flips of § 3 are kept to the bit; in C-5, $`\nu_0 = 10^{-6}`$ |
| round-off | when the model's predicted decrease is below $`10^{3} \rho`$, with $`\rho = 10^{-15} \lvert E_{\mathrm{line}} \rvert`$ the round-off of the summed energy (M5.74's timing unit measured $`9.8 \times 10^{-16}`$ of it), q is no longer read. If $`\mathsf H + \sigma_b \mathsf G`$ does not factorize, the radius is multiplied by 4 at each such step until the predicted decrease passes $`10^{3} \rho`$; if it reaches $`10^{4}`$ times its start first, the run ends SHALLOW SADDLE AT ROUND-OFF: no endpoint, the lowest value and its predicted decrease printed. If it factorizes, all 30 full Newton steps on it follow, with no energy test, and the state with the least half decrement among them is kept (a step at which the factorization fails ends them); the end is then read by the grades below. In C-5 and C-13, whose reference energy is zero, ρ is $`10^{-15}`$ times the sum of the absolute values of the per-sample terms |
| a sector's own minimum | for the n = 0 runs the end test is also read on the unknowns of the run's own sector (even under the flip that fixes its start); when it passes there and fails over all ten entries, the run ends MINIMUM IN ITS SECTOR ONLY, with the count of the other block below $`-\sigma_b`$ |

**The end test,** both routes, as M5.74 § 4 with (F1), in two grades. Both ask that $`\mathsf H + \sigma_b \mathsf G`$ factorize ($`\sigma_b = 10^{-5}`$: no value below $`-10^{-5}`$ in the metric of the samples, over all ten entries) and that (F4) and (F5) hold there. WITHIN THE BAND: the half decrement $`\tfrac{1}{2} g^{\mathsf T} (\mathsf H + \sigma_b \mathsf G)^{-1} g`$ is nonnegative and at most $`10^{-24} \lvert E_{\mathrm{line}} \rvert`$. AT ROUND-OFF: the 30 Newton steps of the round-off rule were run and the least decrement kept is at most $`10^{-16} \lvert E_{\mathrm{line}} \rvert`$, below the round-off of the summed energy itself and five orders below the smallest energy difference any word reads ($`10^{-11} \lvert E_{\mathrm{line}} \rvert`$, § 5). Both grades are an endpoint for every word; the grade and the decrement are printed beside the word. Above $`10^{-16}`$ the run ends STALLED AT ROUND-OFF, with no endpoint. Why two grades: the bar $`10^{-24}`$ was met on problems independent of the angle (M5.70's continuations on the sector, M5.74's C-7 and L2, the last with the shift 10 in place of $`\sigma_b`$); at a minimum that depends on the angle, the turn about the axis is a direction of value near zero, so $`\mathsf H + \sigma_b \mathsf G`$ has a value near $`\sigma_b`$ there and divides the gradient's round-off along it by $`\sigma_b`$: on the recheck's ring the least decrement was $`3 \times 10^{-26} \ \text{to} \ 1.7 \times 10^{-25}`$ of the energy with $`\sigma_b`$ against $`10^{-31}`$ with the shift 10, and on the real grids, with far more terms in each sum, it may lie above $`10^{-24}`$. The end test tells a minimum within the band from a saddle: a state with a value below $`-\sigma_b`$ fails the factorization whatever its gradient (C-5). The counts of values below $`-10^{-6}, -10^{-5}, -10^{-4}`$ are printed at every end and stop.

**What the probes read of the rules** (Q7, rerun with the page's rules after the recheck, dense toys at other parameters than the controls', with ρ and $`\mathsf M`$ as C-5 and C-13 define them): on 12 decoupled double wells started exactly at the saddle (gradient zero, $`x = x_{\mathrm{line}}`$), the trust region left along negative curvature from the seed's floor ($`\nu_0 = 10^{-6}`$) and ended WITHIN THE BAND after 16 and 17 steps (two seeds), every $`\lvert y_i \rvert`$ equal to 1 to the last digit; without the completion it stayed at the saddle for its 300 steps. On the ring functionals of C-13 (12 runs) every run reached an endpoint: 6 WITHIN THE BAND and 6 AT ROUND-OFF, the least decrements $`1.9 \times 10^{-24} \ \text{to} \ 1.7 \times 10^{-23}`$ of the fall; none ended STALLED AT ROUND-OFF, and none reached the enlargement's bound, which the probes did not exercise. A first form of the shift rule had a sign error and crept until fixed; the first form of the probes kept a floor the page did not state, and stopped the Newton steps at the first that did not lower the decrement, which left two decrements, $`8.0 \times 10^{-21} , \ 4.5 \times 10^{-20}`$ in the energy's units ($`1.6 \times 10^{-24}`$ of the fall), above that run's bar.

**Route R2, the second.** L-BFGS-B (memory 50) in $`y = L^{\mathsf T} (x - x_{\mathrm{line}})`$, $`L L^{\mathsf T} = \mathsf M`$, on the objective $`\Delta^{(n_E)}[x]`$, unscaled: with ftol and gtol 0 no test of scipy's depends on the objective's scale, and what removes the round-off of the whole energy from its comparisons is the sum per sample. Cap 10000 evaluations, ending at the cap or when an iteration lowers the objective by nothing; then R1's trust region from its last iterate, cap 100 steps. On A24 for the two record kicks. A resume runs its L-BFGS-B part again from its start, as M5.74's path II did (M5.74's deviation 4). Shared with R1: the start, (F1) with its checks, the gradient, the Hessian (F2), the metric $`\mathsf M`$, the trust region of the end and its rules, the end test. Not shared: the route from the start to the trust region. Its role: an endpoint reached by both routes is not a property of the route; where they end apart (M5.74 § 6's bars: d of (E7) at most $`10^{-4}`$, energies within $`10^{-9} \lvert E_{\mathrm{line}} \rvert`$), the route decides the endpoint (§ 7).

| Case | Recorded |
| --- | --- |
| a cap spent, FACTORIZATIONS SPENT, STALLED AT ROUND-OFF, SHALLOW SADDLE AT ROUND-OFF | no endpoint, with the reason; the state saved; its energy an upper bound on the lowest (F1) reachable from the start; readouts "at the stop" |
| MINIMUM IN ITS SECTOR ONLY | an n = 0 run's end: a minimum of its sector, a saddle over all entries |
| (F4) or (F5) missed | SAMPLING NOT HELD or RADIAL SAMPLING NOT HELD (§ 1); the run stops; its last state that met the check is printed and enters no rule |
| an accepted step or the end above its start by more than $`10^{-12} \lvert E_{\mathrm{line}} \rvert`$ | ENERGY ROSE (M5.74 § 14, item 1); no accepted step of either route can rise, so it reads a code fault |
| the wall, the inner cut | REACHES THE WALL, AT THE INNER CUT (M5.74 § 4, unchanged) |
| an endpoint with more than $`10^{-3}`$ of its change at the two top numbers of either kind | AT THE ANGULAR LIMIT (§ 7) |
| past the wall cap of the go | CUT (M5.74 § 4) |

### 5. The ladder, and the descents that move into the grid's limit

The rungs are A24, A36 and A48 in angle and B24 in radius; the numbers of angles are multiples of 6, so the turn by $`2\pi/3`$ stays a shift of the grid. The content of the change by co-rotating number (integer on the periodic entries, half-integer on the antiperiodic ones), with $`P_m`$ the projection on number m, and the fall from the run's own start:

```math
w_m = \frac{\lVert P_m (x - x_{\mathrm{line}}) \rVert_{\mathsf G}^2}{\lVert x - x_{\mathrm{line}} \rVert_{\mathsf G}^2} , \qquad f_{\mathrm{top}} = \sum_{\lvert m \rvert \in \mathrm{top}} w_m , \qquad \bar m = \sum_m \lvert m \rvert \ w_m , \qquad \Phi = \Delta^{(n_E)} [x_{\mathrm{start}}] - \Delta^{(n_E)} [x] \qquad (F7)
```

with "top" the two top numbers of each kind on the rung (periodic N/2 − 1 and N/2 − 2, antiperiodic (N − 1)/2 and (N − 3)/2). $`f_{\mathrm{top}}`$ and $`\bar m`$ are read at steps 10, 30, 100 and 300 and at every end or stop, with no clause on the steps between, so that a reader sees whether the content arrives early or late. The drop below the line, $`D = - \Delta^{(n_E)}[x]`$, and the ordering of the falls across the rungs are printed beside and carry no clause. The rule, per record kick, over the four resolutions, at the ends or stops of R1, with the same cap on every rung:

| Outcome Of The Ladder | Rule (F8) | Licenses | Does Not License |
| --- | --- | --- | --- |
| A MINIMUM ON THE LADDER | an endpoint on every resolution; the description agreeing across the four (M5.74 § 6's bars, A36 added to its list); $`f_{\mathrm{top}} \le 10^{-3}`$ on each; the fall converged: $`\lvert \Phi_r - \Phi_{48} \rvert \le 10^{-2} \ \Phi_{48}`$ for r = 24 and 36; R2 on A24 at the same endpoint | (F1) at key H-2 and the wall 8 has, on each of the four resolutions, a local minimum within the band reached from the kick, the same within the bars | a minimum of the continuum functional; the global minimum; anything beyond 48 angles or grid B |
| MOVES TO THE GRID'S LIMIT | on A24, A36 and A48 an end or a stop with (F4) and (F5) held at every check, and: $`f_{\mathrm{top}} \ge 0.1`$ on each; $`\bar m_{36} / \bar m_{24} \ge 1.25`$ and $`\bar m_{48} / \bar m_{36} \ge 1.16`$ (half of the rungs' ratios 1.5 and 4/3 above one); on each, a fall resolved above the sampling, $`\Phi \gt 10^{-2} \ \lvert \Delta^{(n_E)} \rvert + 10^{-11} \lvert E_{\mathrm{line}} \rvert`$ | from these kicks, by this route, on each rung run, the descent up to its cap moved into the finest angular numbers the rung carries; where every rung ended at an endpoint, those endpoints lie there | that no endpoint exists on a rung (unless the runs ended at endpoints); that the continuum functional has no minimum; a limit of the fall; anything on a rung not run |
| NOT DECIDED | every other case, with what is missing named | nothing | |

The convergence bar of the fall: on C-13's case (b), a minimum at number 4 whose third harmonic A24 does not carry, the band minima's falls on 24 and 36 lie $`3.4 \times 10^{-3}`$ apart (Q6, exact by a scaling of its parameters); on its case without a minimum, 0.10 apart; the family of M5.74's kick is held on 24 angles to $`1.5 \times 10^{-11}`$ of its energy at order-one size (M5.74's P7). B24 enters the first outcome and is printed beside the second, which reads the angle only. Each outcome is reached and missed on C-13. Neither is a continuum statement beyond the ladder.

### 6. What is read

M5.74 § 5 at every end and stop, unchanged: the sector $`A_{\mathrm{other}}`$, the split (E6), O1 to O7, the distance (E7) over two turns (M5.74 § 14, item 3). O6's flag part is replaced by § 4's table and § 5. Added:

| # | Readout | Definition |
| --- | --- | --- |
| O8 | the angular content | $`w_m`$ of (F7) by number and kind, $`f_{\mathrm{top}}`$, $`\bar m`$, at the start, at steps 10, 30, 100, 300 and at every end or stop |
| O9 | the radial content | the fractions of $`\lVert x - x_{\mathrm{line}} \rVert_{\mathsf G}^2`$ in the radial bands bounded by $`\rho = 10^{-5}, 10^{-3}, 10^{-2}, 0.1, 1, 4`$ |
| O10 | the energy on more samples | the change on 3N, 6N and 12N angles and on 12 Gauss points, each per term (the commutator, A2, the pin); M5.74's lab-frame energy on 96 lab angles beside |
| O11 | the fall and the drop | Φ of (F7) and D per resolution and their ordering across the rungs; beside them, as a print, M5.74's stop of the same kick on 2N angles (findings § 8b) |
| O12 | the route | the evaluations, iterations and steps of each phase; the radius, q and μ at every step; the steps along negative curvature, the Newton steps of the round-off rule |

### 7. The words

Every word is fixed here, before any run, per record kick on R1 over the four resolutions; R2, the second seed and the second sign enter where named. An answer of the author after the run changes no word. The readouts compared across resolutions and their bars are M5.74 § 6's, with r over A24, A36, A48 and B24 and the spread of the falls $`e_\Phi = \sum_{r \ne \mathrm{A24}} \lvert \Phi_r - \Phi_{\mathrm{A24}} \rvert`$. The prints of the second seed and the second sign, and their qualifiers, are M5.74 § 6's. Each word is given by the first line of its list that applies.

**The energy, per record kick.**

| # | If | The Word |
| --- | --- | --- |
| 1 | SAMPLING NOT HELD or RADIAL SAMPLING NOT HELD on a run the word needs | NOT DECIDED |
| 2 | a guarding control not met; the pre-test not MET on some resolution; ENERGY ROSE | NOT DECIDED |
| 3 | A MINIMUM ON THE LADDER and $`\Phi_{\mathrm{A24}} \gt e_\Phi + 10^{-8} \lvert E_{\mathrm{line}} \rvert`$ | FALLS, "resolved" when $`e_\Phi \le 0.1 \ \Phi_{\mathrm{A24}}`$ |
| 4 | MOVES TO THE GRID'S LIMIT | FALLS ON EVERY RUNG |
| 5 | every other case, with what is missing named | NOT DECIDED |

FALLS licenses: (F1) has on each resolution a local minimum within the band reached from the kick, lower than its start by the fall printed (and lower than the line by the drop beside it); not a value of the continuum functional, the global minimum, stability along the line, or a decay under a dynamics. FALLS ON EVERY RUNG licenses: on each angular rung the descent from the kick lowered (F1) by the fall printed, an upper bound on the lowest (F1) reachable from the start; not an endpoint, nor a fall of the continuum.

**The end, per record kick.**

| # | If | The Word |
| --- | --- | --- |
| 1 | SAMPLING NOT HELD or RADIAL SAMPLING NOT HELD on a run the word needs | NOT DECIDED |
| 2 | a guarding control not met | NOT DECIDED |
| 3 | endpoints of R1 and R2 on A24 apart by the bars of § 4 | NOT DECIDED, "the route decides the endpoint" |
| 4 | A MINIMUM ON THE LADDER with $`\Sigma_{\mathrm{end}} \ge \max (10 \ \Sigma_{\mathrm{start}}, 10^{-6})`$ (E6) | SPLITS THE SPECTATOR PAIR, with the readings "the pair-to-spectator amplitude decayed" ($`A_{\mathrm{ps}} \le 10^{-3}`$ on every resolution) or "with a tilted core"; the sentence names the eigenvalue that carries the split and the sector reading (M5.74 § 6) |
| 5 | A MINIMUM ON THE LADDER | ANOTHER ENDPOINT, O2 to O5 printed |
| 6 | MOVES TO THE GRID'S LIMIT | MOVES TO THE GRID'S LIMIT, O2 to O9 printed "at the end or stop" |
| 7 | endpoints on every resolution (the description not agreeing, or AT THE ANGULAR LIMIT or AT THE INNER CUT at one, or the fall not converged, or R2 on A24 without an endpoint) | NOT RESOLVED IN THE GRID |
| 8 | every other case | NOT CONVERGED, with each run's reason |

**The two spectator choices.**

| # | If | The Word |
| --- | --- | --- |
| 1 | a kick whose energy word is not FALLS, resolved | NOT DECIDED (where both read FALLS ON EVERY RUNG: "no endpoint", the falls on each rung printed side by side) |
| 2 | $`\lvert \Phi_{\mathrm{dir}} - \Phi_{\mathrm{time}} \rvert \le e_{\mathrm{dir}} + e_{\mathrm{time}} + 10^{-8} \lvert E_{\mathrm{line}} \rvert`$ | EQUAL |
| 3 | $`\lvert \Phi_{\mathrm{dir}} - \Phi_{\mathrm{time}} \rvert \gt 10 (e_{\mathrm{dir}} + e_{\mathrm{time}}) + 10^{-7} \lvert E_{\mathrm{line}} \rvert`$ | DIFFERENT, the larger fall named |
| 4 | between the two bars | NOT DECIDED |

EQUAL and DIFFERENT license and do not license as M5.74 § 6 wrote them, with the falls from the start in place of the drops (in M5.74 the two kicks started at drops below the line about $`2 \times 10^{-9}`$ of its energy apart, findings § 8b).

**Against the author's two dated statements.** The registered expectation (2026-12-14): "the 3/2 kick lowers the energy, and the endpoint splits the spectator pair, with the two signs of the kick (or the two spectator choices) reaching mirror-equivalent endpoints of equal energy". The dated opinion (2026-12-15, marked by the author as an opinion): "we now expect DIFFERENT, with the director-like choice (vacuum 1, nearer the pair) falling further", read as $`\Phi_{\mathrm{dir}} \gt \Phi_{\mathrm{time}}`$. The two signs are a code control and a print and bear on neither (M5.74 § 6). "Lowers the energy" is read only from a fall counted from the start and given as a word (FALLS or FALLS ON EVERY RUNG), never from a drop below the line, which every start already has.

| Energy And End | The Two Choices | Against The Registered Expectation (2026-12-14) | Against The Dated Opinion (2026-12-15) |
| --- | --- | --- | --- |
| FALLS; SPLITS, the amplitude decayed | EQUAL | agrees in full | differs |
| FALLS; SPLITS, with a tilted core | EQUAL | agrees in the fall, the split and the equal energies; differs in the residual | differs |
| FALLS; SPLITS (either reading) | DIFFERENT, the pair-to-director fall the larger | agrees in the fall and the split; differs in the equal energies | agrees |
| FALLS; SPLITS (either reading) | DIFFERENT, the pair-to-time fall the larger | agrees in the fall and the split; differs in the equal energies | differs in the direction |
| FALLS; ANOTHER ENDPOINT | EQUAL | agrees in the fall and the equal energies; differs in the endpoint | differs |
| FALLS; ANOTHER ENDPOINT | DIFFERENT | agrees in the fall; differs in the endpoint and the equal energies | agrees, or differs in the direction, by the larger fall |
| FALLS ON EVERY RUNG; MOVES TO THE GRID'S LIMIT | NOT DECIDED | agrees in the fall on each rung; no statement on the endpoint, which the descents did not reach | no statement |
| any other | NOT DECIDED | no statement either way | no statement either way |

**What M5.74's amendment taught the rules.** Three of its rules could not be met as written. Here: the bound on a rise is in the rule from the start (§ 4's table); (E7) is scanned over two turns; C-9 (d) carries M5.74's amended bars from the start, with its failing input; and C-6 is written for ends and stops alike, every iterate equal to the bit with a signed zero read as zero, so that no reading of it is left to the record.

### 8. Controls

One rule, M5.74 § 7's: a control not met after three tries means no word from what it guards; between tries only a defect of the control's own script may change, never a bar, a grid, an amplitude, a seed or a known answer, and each change is logged. **Inputs already read.** Where a control's input was run before this plan (in M5.74's go, in M5.74's read after the words, or in this plan's audit), the column "Already Read" names it with its reading, and that control is a reproduction of a known reading, and says so in the record. For every other control the rule stands: no control is run on its own input before the freeze; the code is tested before the freeze on other inputs only (other seeds and parameters, the toys of Q0 to Q8), each listed with its reading; a control run on its own input before the freeze is recorded with its reading, and no bar of it can change after that reading. "Derived" marks a failing input that runs in the go.

| # | Control | Known Answer, Bar | The Input That Fails It | Guards | Already Read |
| --- | --- | --- | --- | --- | --- |
| C-1 | (F1) on fields independent of the angle | M5.74's C-1 with (F1) on 3N angles: IE-G within $`10^{-13}`$ relative on the closed form on A and B at 24, 36, 48 carrying angles | $`D_\varphi`$ without $`\tfrac{1}{2} [J, \cdot \ ]`$ (derived) | L1, L6, every energy | M5.74's go, on (E1) at 24 and 48 (A24 and A48 $`3.9 \times 10^{-16}`$, B24 $`1.8 \times 10^{-15}`$): equal on (F1) by (F3); 36 not read |
| C-2 | the gradient (F2) | central differences of (F1) on toy fields carried by 24 angles with content at every number (seed 7581), within $`10^{-6}`$ of the largest entry | the gradient on the 3N samples taken at every third sample in place of $`I_{n_E}^{\mathsf T}`$ (derived) | both routes | none |
| C-3 | the local Hessian at a general point | M5.74's C-3, unchanged | M5.74's | L2, L4, both routes | M5.74's go, every part met, its failing input read (a reproduction) |
| C-4 | the projected assembly | (a) products with random vectors (seed 7582) against central differences of (F2) at a toy point with gaps of order one, within $`10^{-6}`$; (b) at the closed form along $`\mathrm{Re}[Z e^{i \nu \varphi}]`$ against the read's block, within $`10^{-10}`$ relative, at ν = ½, 3/2, 7/2 and n = 0, 1, 3 | the projection by the interpolation on N in place of 3N angles (derived) | L4, L5, both routes | (b): M5.74's go on N angles (at most $`5.8 \times 10^{-12}`$), equal by (F3); (a) none |
| C-5 | the trust region and the end test | 20 decoupled double wells, the energy written as the change per sample from the saddle, $`\sum_i (y_i^4 - 2 y_i^2)`$, started exactly at the saddle y = 0 (gradient zero), the seeded vector of § 4 from its seed: (i) the trust region reaches an endpoint (either grade, with the change, −20, in place of $`E_{\mathrm{line}}`$) with every $`\lvert y_i \rvert`$ within $`10^{-10}`$ of 1 and the change within $`10^{-12}`$ of −20; (ii) at y = 0 the end test reads "not an endpoint", its count below $`-\sigma_b`$ equal to 20; (iii) a stable chain returns; (iv) M5.74's chain two-well: mirror endpoints, energies equal within $`10^{-9}`$ | (i) the step along negative curvature removed: the run stays at y = 0 for its 300 steps (Q7: it did, at 12 wells); (ii) the end test on the decrement alone: it reads an endpoint (derived) | both routes, every endpoint | (iv) M5.74's go (P5); (i) to (iii) none (Q7 at 12 wells, other seeds, the page's rule: WITHIN THE BAND after 16 and 17 steps, every $`\lvert y_i \rvert`$ equal to 1) |
| C-6 | the two signs | on A24, the pair-to-director kick with n = 0, both signs by R1 to their ends or stops: every iterate of the − sign the image by $`\mathcal D`$ of the + sign's, equal to the bit (a signed zero read as zero), and the energies at the ends or stops equal to the bit | M5.74's: a term breaking the flip, $`10^{-12}`$ of the energy, linear in $`a_{13}`$ at one node (derived) | every word | the failing input: M5.74's go (the iterates parted after one damped step); the kick with n = 0: M5.74's go by its own route |
| C-7 | a return on (F1) | M5.74's C-7 with (F1), by R1: RETURNS TO THE LINE in the line's own sector at s = 0.01 and s = 1 | M5.74's: the same start with the end test over all ten entries (derived) | the end test's return | the starts: M5.74's go (returns by its driver; the failing input NO RETURN) |
| C-8 | the count | M5.74's C-8, unchanged, at 24, 36 and 48 angles | M5.74's | the counts, L5 | 24 and 48: M5.74's go (a reproduction); 36 not read |
| C-9 | the readers | M5.74's C-9 (a) to (e) with M5.74 § 14's bars; (f) $`w_m`$, $`f_{\mathrm{top}}`$, $`\bar m`$ on fields with planted spectra (seed 7584) within $`10^{-10}`$; (g) the rule (F8) on planted sets of $`f_{\mathrm{top}}`$, $`\bar m`$, Φ and the ends, one meeting each outcome and one missing each clause; (h) O9 on fields with planted fractions in each radial band, within $`10^{-10}`$ | the number of a periodic sample read as half-integer: (f) misses; the bands' edges shifted by one node: (h) misses (derived) | the readouts, every word | (a) to (e): M5.74's go, with (d)'s reading off the scan known (M5.74 § 15); (f) to (h) none |
| C-10 | the stored files untouched | M5.74's C-10, with `research/checkpoints/m5_74/run/` added to the listing | M5.74's | every word | M5.74's go, on its listing |
| C-11 | the sampling, on known fields | M5.74's 13 stops of path I with the perturbation, which (E1) on their own N angles rated below their start and below the line: (F1) on each stop's own resolution rates every one above its start, and the ten that M5.74's read after the words found above the line above it; it reproduces that read's change on 4N angles within $`10^{-9} \lvert E_{\mathrm{line}} \rvert`$ (its own 2N and 4N values agree within $`4.1 \times 10^{-10}`$ at every stop), and a second evaluation that shares no density code with (F1), M5.73's lab-frame density on 3N lab angles, agrees with (F1) within $`10^{-9} \lvert E_{\mathrm{line}} \rvert`$ (on 96 lab angles it lay within $`1.6 \times 10^{-15}`$ of the 4N value at every stop) | (F1) with $`n_E = N`$: it reproduces M5.74's ratings below the start (derived) | the energy, every word | M5.74's read after the words: every stop on 2N and 4N angles and on 96 lab angles, six of them on 3N by an evaluation of its own (a reproduction) |
| C-12 | the check (F4) can fire | on the toy grid of 30 radii carried by 24 angles, the pin alone (A2 off), the pair at the centre of its vacuum ($`s = \delta/2`$) and $`u = \tfrac{\delta}{4} \cos 9 \varphi`$: the pin's change per unit area is $`2 \langle u^2 \rangle - 2 \delta \langle \lvert u \rvert \rangle`$, and the mean of $`\lvert \cos 9 \varphi \rvert`$ on 72 and 144 equal angles is the mean of $`\lvert \cos (2 \pi j / n') \rvert`$ over n' = 8 and 16, $`\tfrac{1}{4} \cot \tfrac{\pi}{8}`$ and $`\tfrac{1}{8} \cot \tfrac{\pi}{16}`$: (F4)'s ratio is 52.0, it must fail; with $`u = \tfrac{\delta}{4} (2 + \cos 9 \varphi)`$, no crossing, every sum is exact and the ratio is 0 to round-off, it must pass | (F4) read against $`\Delta^{(n_E)}`$ itself in place of $`\Delta^{(2 n_E)}`$: it never fires (derived) | SAMPLING NOT HELD, every word | none (Q8 at numbers 6, 7, 10: closed form and code agree to every printed digit) |
| C-13 | the ladder's rule | one ring, one periodic entry u carried by 24, 36, 48 angles and evaluated on 3N (every term a polynomial: exact), by R1 (its metric $`\mathsf M`$: the Hessian at u = 0 shifted one above its lowest value) and R2 (its counterpart: L-BFGS-B in that metric, then R1's trust region), the record's end test in its two grades with the run's fall Φ in place of $`\lvert E_{\mathrm{line}} \rvert`$ (the energy at u = 0 is zero; Q7's least decrements $`1.9 \times 10^{-24} \ \text{to} \ 1.7 \times 10^{-23}`$ of the fall), the fall convergence and content clauses of (F8), the route's comparison by the energies within $`10^{-9}`$ and $`w_m`$ within $`10^{-6}`$ (the counterpart of (E7) on a ring, whose minima turn freely); the radial rung, the sector, the split and the residual do not apply. Starts: S, a field of size $`10^{-6}`$ with equal content at every carried number, its phases drawn number by number from the generator seeded 7594 (the numbers two rungs share get the same phases); T3, the triangle wave of number 3 and slope 1 cut at the rung's top number. (a) $`\int - \tfrac{1}{2} u_\varphi^2 + \tfrac{1}{4} u^4`$ from S: the band minimum is one wave at the top number, energy $`- M^4/6`$ (M the top number), and the descent ends there: MOVES TO THE GRID'S LIMIT; (b) (a) plus $`\tfrac{c}{2} u_{\varphi\varphi}^2`$, c = 1/32, from S: one wave at number 4, fall 32/3 on 24 (its third harmonic not carried), larger by $`3.4 \times 10^{-3}`$ of it on 36 and 48: A MINIMUM ON THE LADDER; (c) $`\int (u_\varphi^2 - 1)^2 + u^2 - 1`$ from S: the descent moves into the top numbers and ends at their local minima: MOVES TO THE GRID'S LIMIT, while its band minima sit at numbers 2 to 4; (c′) the same from T3: endpoints at number 3 whose falls differ by 0.10 across the rungs: NOT DECIDED | each case is another's failing input; and (F8) without its convergence clause reads (c′) as A MINIMUM ON THE LADDER (derived) | § 5, every word | (c) and (c′): the audit's probe at these parameters (band minima at numbers 3 to 4, falls 0.736, 0.791, 0.828; from a small start, top-number minima); (a) and (b): none (Q6 at other parameters, exact by scaling) |
| C-14 | the check (F5) can fire | on the toy grid of 30 radii, the pin alone, u linear on element 15, from $`-0.37 \ \delta/4 \ \text{to} \ 0.63 \ \delta/4`$ at its two nodes, so crossing zero at t = 0.37 inside it, and zero at every other node: the Gauss sums on 6 and 12 points and the exact integral (split at the crossing) are closed forms: (F5)'s ratio 93.5, it must fail; the crossing at a node (t = 0): the ratio 0 to round-off, it must pass | (F5) read with 6 points on both sides: it never fires (derived) | RADIAL SAMPLING NOT HELD, every word | none (Q8 at t = 0.29 and 0.5: ratios 33 and 47) |

### 9. Sizes, parallel shape, run rules and the cut order

**Units, independent of the machine:** a sampled node-evaluation (one evaluation of (F1) and its gradient at one radial node and one of the 3N angles; an energy alone, and a check on 6N angles, counted at their own nodes); a local-Hessian point (M5.74's, at 3N angles); a ring projection (one element's three ring blocks carried from 3N to N angles); a banded factorization and a banded copy at N angles (M5.74's sizes: about $`8.2 \times 10^{7}`$ values on A24, $`1.9 \times 10^{8}`$ on A36, $`1.6 \times 10^{8}`$ on B24, $`3.4 \times 10^{8}`$ on A48); a triangular solve pair. The sampled nodes per evaluation: 54072 (A24), 81108 (A36), 108144 (A48), 108072 (B24).

**A run at its caps.** R1: 300 steps, each with one Hessian, at most 12 trial factorizations and the end test's, 20 solve pairs, 2 evaluations and one check, besides the factorization of $`\mathsf M`$; the Newton steps of the round-off rule count against the 300; so 1200 node-evaluations per sampled node, 301 Hessians, 3901 factorizations and 6000 solve pairs. R2: 10000 evaluations, as many solve pairs and 1000 checks, then 100 steps of R1's; 12400 node-evaluations per sampled node, 101 Hessians, 1301 factorizations, 12000 solve pairs.

| Part | Runs | At Caps: Node-Evaluations, Local-Hessian Points, Ring Projections, Factorizations |
| --- | --- | --- |
| R1 on A24 | 8: the two record kicks, the three with n = 0, the second sign, the two second-seed runs | $`5.2 \times 10^{8}`$, $`7.8 \times 10^{8}`$, $`1.8 \times 10^{6}`$, 31208 |
| C-7 | 2 on A24 (s = 0.01 and 1), counted on the full grid at R1's caps | $`1.3 \times 10^{8}`$, $`2.0 \times 10^{8}`$, $`4.5 \times 10^{5}`$, 7802 |
| R2 on A24 | 2: the two record kicks | $`1.3 \times 10^{9}`$, $`6.5 \times 10^{7}`$, $`1.5 \times 10^{5}`$, 2602 |
| R1 on A36 | 2: the two record kicks | $`2.0 \times 10^{8}`$, $`2.9 \times 10^{8}`$, $`4.5 \times 10^{5}`$, 7802 |
| R1 on A48 | 2: the same | $`2.6 \times 10^{8}`$, $`3.9 \times 10^{8}`$, $`4.5 \times 10^{5}`$, 7802 |
| R1 on B24 | 2: the same | $`2.6 \times 10^{8}`$, $`3.9 \times 10^{8}`$, $`9.0 \times 10^{5}`$, 7802 |
| the serial part | 4 carries (a Hessian, three counts and two vector recomputations each), 4 pre-tests, C-1 to C-14 on toys and constructed problems | under $`10^{8}`$ node-evaluations, $`10^{7}`$ local-Hessian points, 50 factorizations and 12 counts over ring blocks |
| **all, at caps** | 18 runs | **about $`2.8 \times 10^{9}`$ node-evaluations, $`2.1 \times 10^{9}`$ local-Hessian points, $`4.2 \times 10^{6}`$ ring projections, $`6.5 \times 10^{4}`$ banded factorizations and as many copies, $`1.2 \times 10^{5}`$ solve pairs** |

**What the larger sampling costs.** Sampling on 3N angles triples the sampled nodes of every evaluation and the local-Hessian points of every Hessian, adds a ring projection per element and Hessian (whose work grows with the square of the sampled angles times the carrying ones), and leaves the banded factorizations at M5.74's sizes. The record route spends one Hessian per step as M5.74's driver did, and up to 13 factorizations per step where the driver spent about two; the second route moves most of its work to evaluations.

**Memory, as a rule.** M5.74 § 8's rule, with four banded arrays declared per run at its resolution (the Hessian, its shifted copy, the factor of $`\mathsf M`$, the trust region's factor) and the element blocks on 3N angles held one chunk at a time.

**Parallel shape.** One single-threaded process runs C-10's first listing, the timing unit, C-1 to C-5, C-8, C-9, C-11 to C-14, then the carries and pre-tests on the four resolutions. Then a pool of at most 12 single-threaded processes, one per run, longest first: the A48 runs, the A36 runs, the B24 runs, then A24 (R1, R2, C-7). Then one process for the readers, the ladder's rule, the words, the summary, the figures and C-10's second listing.

**The timing unit and the projection** (before any control): 20 evaluations of (F1) and its gradient, 2 Hessians (local Hessians, projection, band) and 20 factorizations and copies on each resolution, on toy fields of the same size; wall times and counts only. The projection: the larger of the slowest run at its caps with the serial part before the pool, and the total over 12 slots with the memory rule, against 30 hours.

**The cut order,** once, before the controls, while the projection passes 30 hours. The cap is never lowered on some rungs only. While the slowest run passes: (A) R1's cap to 200 steps on every rung; (B) to 150 on every rung. While the total over 12 slots passes: (1) the second seed; (2) the second sign; (3) the pair-to-time kick with n = 0; (4) R2 (the endpoint word then says "one route", and A MINIMUM ON THE LADDER drops its clause on R2). Never cut: the controls, the carries, the record kicks on the four resolutions, the code-control pair of C-6. If the projection still passes 48 hours when the list is spent, the go does not start and the plan returns for an amendment.

| Run Rule | Standard |
| --- | --- |
| scripts, stored files, checkpoints, the wall cap, a code fault | M5.74 § 8, unchanged; R1 saves its state every 10 steps; R2's first phase saves its iterate every 10 iterations, and a resume runs it again from its start (M5.74's deviation 4) |
| a check missed | the run stops; nothing is rerun at another $`n_E`$ in the go |

### 10. Known before the run

Everything M5.74 showed ([findings](m5_74_findings.md)), its stored stops among it, was read before this plan was written, and M5.70's supplementary read with it: 8 negative directions at every half-integer number from 3/2 to 23/2 on every grid, and 8 at every half-integer number 48 angles carry, so that at the line every rung offers descent at its own top numbers (§ 3). By construction: the line's carry on (F1) reads M5.74's numbers (§ 2); the pre-test reads M5.74's ratios; the two signs of one kick are images under the flip and the turn (M5.74 § 3); each kick with n = 0 stays in its sector. From M5.74's stops: the sampling on N angles let the descents fall into the top periodic numbers; on 2N and 4N angles the stops of path I with the perturbation lay above their start. That is C-11's known answer, read as such: the stops are fields whose ratings are known, not starts.

**What a start meets before any step.** Every start lies below the line, by about $`1.43 \times 10^{-6}`$ of its energy (M5.74's findings § 4): a clause on the drop below the line would be met before the run, so no word rests on the drop, and every fall is counted from the run's own start (Φ of (F7)). The pre-test is met before any step as in M5.74. A start has $`f_{\mathrm{top}} = 0`$ on every rung (the kick at 3/2, the perturbation at numbers up to 5 and 11/2) and a mean number set by the kick, so the content clauses of (F8) are not met at the start; Φ is zero there.

**The two falls that held are comparisons, not starts.** The pair with n = 0 fell by $`3.7 \times 10^{-7}`$ of the line's energy beyond its start in 200 damped steps; path II fell to about $`1.3 \times 10^{-3}`$ below the line. Both were found by descents of an energy that rewarded content its sampling could not price, and path II's stop holds 0.69 of its change at the two top periodic numbers, so starting from either would start from a state chosen by the old sampling, at a place in the landscape the plan would have picked after seeing it. The starts are M5.74's kicks with the perturbation of § 3; the two falls are printed beside the new falls (O11) and carry no bar, no cap and no word. What they did inform is the choice of a gradient route for the long fall (§ 4); no bar, cap or word rests on their size.

What guards against steering: the energy, the sampling and its checks, the routes, their rules and caps, the ladder and its rule, the bars and the words are fixed here before any run of the new energy on the line; every bar rests on a constructed problem, a toy, M5.74's record or the read's own numbers, never on a kicked state of (F1).

### 11. Questions open to the author

The words of § 7 are given under these defaults; an answer that comes after the run is recorded as a dated note and changes no word.

| # | Question | Default |
| --- | --- | --- |
| 1 | M5.74's energy summed the density at the same angles that carry the field, and most of its fall came from that sampling. Is the static energy meant the angle integral of the density of the field the grid carries, here with the commutator term exact and the eigenvalue terms checked on twice the sampling (§ 1)? | yes |
| 2 | The functional has no quadratic gradient term. The commutator prices angular change only where $`[A, B]`$ does not vanish, that is where the radial change does not commute with the angular one; the pin and A2 price eigenvalues and their gradients. How should a run be reported in which, on every rung, the descent moves into the finest angular numbers the rung carries (§ 5)? | as MOVES TO THE GRID'S LIMIT, a statement on the descents up to their caps, with no term added in this task |
| 3 | Are the starts M5.74's kicks again (both spectator choices at 3/2, s = 0.01), with the common perturbation now holding numbers up to 5 and 11/2 so that no rung's top numbers are seeded by the start, and with M5.74's two falls that held on more angles printed as comparisons and not used as starts (§§ 3, 10)? | yes |
| 4 | Is a trust region with the exact Hessian and steps along negative curvature, its end test a factorization over all ten entries, an acceptable route of record, with a quasi-Newton descent followed by the same trust region as the second route (§ 4)? | yes |
| 5 | The energy word, the two choices and the comparison with the two dated statements are read from the fall counted from each run's own start, not from the drop below the line. Where both kicks move into the grid's limit, the comparison of the two spectator choices reads NOT DECIDED and the falls on each rung are printed side by side. Is that the reading meant? | yes |

### 12. Plan-time probes

Run on toys (the closed form of zero coupling at IE's seed on grid A, or relaxed on a toy grid of the axis and 30 geometric radii from $`10^{-3}`$ to 8, with constructed perturbations and a constructed 3/2 harmonic; one ring with one entry; decoupled double wells; never the stored line displaced along a stored vector, never a stored stop) and in symbols; local, not tracked. No energy of the stored line kicked in a new way was evaluated, and no descent started from the line or from a stored stop. Six runs of Q3 were stopped before their end: two first attempts on 2N angles (their output lost), the trust region in $`\mathsf G`$ from the start on 3N (no output), and the three trust-region runs of § 4's table; a four-step trial of the trust region saved its stop locally, unread.

| # | Read | Consequence |
| --- | --- | --- |
| Q0 | the toy line: the closed form relaxed on (E1) within the sector independent of the angle on the toy grid of 30 radii; its lowest value −5.70 in the metric, 40 values below $`-10^{-5}`$ (the stored line: −5.68 and 88) | a toy with the line's negative directions, for Q2 and Q3 |
| Q1 | toys on grid A carried by 24 angles (content up to number 3, at every number, at the two top numbers, a 3/2 harmonic), the change per term on 24 to 192 angles: the commutator exact from 48 on within $`1.2 \times 10^{-15}`$; A2 and the pin off on 48 by up to $`2.2 \times 10^{-2}`$ and $`2.6 \times 10^{-3}`$ of their changes, irregularly convergent; 12 against 6 Gauss points within $`8.9 \times 10^{-9}`$ | (F3), (F5) |
| Q2 | L-BFGS-B on the toy at $`n_E`$ = N, 2N, 3N: the stop's change on $`2 n_E`$ against $`n_E`$ 0.12, $`3.3 \times 10^{-6}`$, $`3.2 \times 10^{-9}`$; 12 against 6 Gauss points $`1.1 \times 10^{-5}`$ at every stop | (F4), (F5) |
| Q3 | routes on the toy carried by 12 angles: M5.74's damped driver on 2N, 3N, 4N angles (0.747, 0.734, 0.643 of the toy line's energy; on 2N it took $`3.6 \times 10^{-3}`$ of its fall from A2's sampling; on 3N and 4N a Newton step with no energy test ended it at a failed factorization); on 3N, the trust region in $`\mathsf G`$ after L-BFGS-B, in $`\mathsf M`$ from the start and in $`\mathsf M`$ after L-BFGS-B (§ 4's table); no route reached an endpoint where the probe was stopped | § 4, (F4) |
| Q4 | the cost of one evaluation, one Hessian (local Hessians on the sampled angles and the projection) and one factorization on toys of the four planned sizes, sampled on 2N angles; the rates, their measured growth with the sampled angles and their scaling to 3N are kept with the probes | § 9 |
| Q5 | in symbols, the degrees of (F3) and the commutation of $`J`$ with the vacuum; on the toy line, the Hessian of (F1) on 3N angles projected to N against M5.74's on N within $`1.0 \times 10^{-14}`$ of its largest entry, the energy within $`2.2 \times 10^{-16}`$ | §§ 1, 2 |
| Q6 | C-13's ring at other parameters (the quartic weight halved in (a) and (b), whose band minima then scale exactly; the weight of $`u^2`$ halved in (c)), band minima by dense minimization from every single-number start and six random ones, and the trust region from S and T3: (a) the band minimum one wave at the top number and the descent there; (b) number 4, the falls on 36 and 48 $`3.4 \times 10^{-3}`$ above 24's and equal to $`9 \times 10^{-8}`$; (c) band minima at numbers 2 to 3 (falls 0.781, 0.834, 0.863), the descent from S at the top numbers (0.664 to 0.666), from T3 at number 3 (0.777, 0.834, 0.863) | C-13, (F8) |
| Q7 | the trust region's rules on 12 wells at the saddle and on Q6's ring, rerun with the page's rules after the recheck (§ 4) | § 4, C-5, C-13 |
| Q8 | the closed forms of C-12 and C-14 against the code path at other parameters: (F4)'s ratio 0.59, 22.1 and 2.38 at numbers 7, 6 and 10 (the code equal to every printed digit), 0 to round-off without a crossing; (F5)'s ratio 33 and 47 with the crossing at t = 0.29 and 0.5, $`2 \times 10^{-12}`$ at a node | C-12, C-14 |
| Q9 | the audit's toys rerun: C-13's former functional, the trust region at round-off, the wells from the saddle plus $`10^{-8}`$ with and without the completion, and the recheck's ring of the decrement's floor: the readings reproduced | the folds |

### 13. Not blind

Read before the plan was written: M5.74's task page and findings, its summary (the read after the words), its scripts; the pages of M5.70 and M5.73 where the functional, the line and the vectors are defined, M5.70's supplementary read among them (8 negative directions at every half-integer number from 3/2 to 23/2); the author's answers archived from discussion comments 20379836 and 20415072 and the thread record; the audit's report and toys. Known as the author's statements: the expectation registered on 2026-12-14 and the opinion dated 2026-12-15, before this plan. Not known: whether any descent on (F1) ends, where, with which split, residual and sector, which outcome the ladder gives, and whether the two spectator choices end at equal falls.

### 14. Not computed

| Item | Why |
| --- | --- |
| the separable ansatz, the quadratic term on the minor block, the kinetic operator of record | [M5.76](m5_76_task_details.md) |
| a rung of 96 carrying angles; grids C, B′, C′ | the budget (§ 9); the ladder's words are limited to the rungs run |
| the s = $`10^{-1}`$ starts of M5.74 | the budget; the amplitude dependence is not read |
| an escalation of $`n_E`$ within the go after a missed check | a rule chosen after a reading; a missed check is an outcome (§ 1) |
| an endpoint's stability against bending and helical perturbations | the cross-section only (M5.74 § 1) |
| the time evolution, any kinetic term; a value of the continuum functional | a descent of the static functional |

## TASK REVIEW (2026-12-19 UTC; approved the same day)

**Task Duration:** 11:29 (from the go to the review; one go, two reads of the serial part)
**Usage Cap Triggered:** NO

**Results.** The run went through from one frozen set of scripts: 18 runs, the fourteen controls met at their first try, each failing input failing, the stored files of M5.70, M5.73 and M5.74 unchanged ([findings](m5_75_findings.md)).

| Read | Status |
| --- | --- |
| The ladder's outcome for each of the two kicks: NOT DECIDED | ✅ measured: no endpoint on any resolution, and the content at the two top numbers of each rung at most 4.8e-08 where MOVES TO THE GRID'S LIMIT asks 0.1 |
| The energy of each kick, and the two spectator choices: NOT DECIDED; the end of each kick: NOT CONVERGED | ✅ measured: every run of the record route spent its 300 steps |
| Against the author's dated statements: no statement | ✅ by the plan's tables |
| The fall from the start at the stops: 0.498 to 0.510 of the line's energy on A24, A36, A48 and B24, for both kicks | ✅ measured, with no word: an upper bound on the lowest (F1) reachable from the start; (F4) and (F5) held at every check, the same on four times the angles, on twice the Gauss points and in the lab frame |
| Where the fall sits: the term A2 0.33, the pin 0.17, the commutator under 0.01 of the line's energy; the number 3/2 holds 0.93 of the change and the number 0 holds 0.07; by radius between 0.01 and 1 | ✅ measured, with no word |
| The stops: 916 to 2849 values below the band, against 88, 136 and 184 at the line; the mean change per step over the last 50 steps about 3e-04 of the line's energy, negative | ✅ measured: no stop is near a minimum |
| The second route: one run ended at its first trust-region step (no factorization succeeded) after a fall of 0.0014; the other fell by 0.531 with (F4) at 0.66 of its bar | ⚠️ a print: the one fall of the record that stands close to its sampling bar |

![The drop below the line along every descent, against the trust-region step, on 3N and on 6N angles](../plots/m5_75_descent.png)

**Issues / blockers.**

| Issue | Family |
| --- | --- |
| The ladder's rule had two outcomes and neither covered what the runs did: a fall of half the line's energy at the kick's own numbers with no endpoint inside the cap. The rule read NOT DECIDED and no energy word was given | wrong diagnostic for the regime |
| The cap of 300 steps, fixed before the run, decided the end word; the energy was still changing at every stop | ceiling-to-point creep (guarded: the stops are upper bounds with no endpoint word) |
| The radial profiles of one readout were not stored | the definition of done, missed in one readout |

**Checks of the record.** The code was read by a second and a third reader before anything ran on the stored line, and again after its fixes: 5 blockers, all in the saving, resuming and word paths, were fixed before the freeze. The numbers check recomputed the page's cells, every word and every hash and found two mismatched labels. A reader of the record found the words to follow from the files and listed one false sentence and fourteen points of wording and disclosure. All were folded; the fold was read by the maintainer and not by a further reader. The writers and the readers of the record were of one kind, so the maintainer read the findings page and the figures against the result files.

**Deviations from plan.** (1) The first launch stopped before any run on a defect of the launcher's gate; the read was repeated from the start under a second frozen identity, the first kept whole and compared. No rule of the plan covers a defect of the launcher: a decision of the run took the code-fault row of M5.74 § 8 as the nearest rule, and the change between the two frozen sets holds two lines beyond the gate that touch no arithmetic (findings § 11). (2) Six control inputs ran at their own input before the freeze, each recorded with its reading (findings § 7). (3) The readings of findings § 12, eight of them laxer than the plan's words (D-1, D-3, D-7, D-18, D-25 and three of the rows added after the record's reading); no word rests on any, and the "met" of seven controls rests on a reading, each named there. (4) The radial profiles of O2 were not stored.

**Action needed.** The descents continued from their stored stops to an endpoint, with a rule that has an outcome for a fall at the kick's own numbers: joined to [M5.77](m5_77_task_details.md) on the user's decision, with no new task. The results go to the author in one post, with the order of the open tasks asked there.

**Scope**: 18 descents of the discrete energy (F1) at one key and one wall, from the stored ½ line kicked at ν = 3/2 on four resolutions, each stopped at its cap or by its factorizations; no statement on an endpoint, a spectator split, the equality of the two choices, a fall into the grid's limit, the continuum, or a motion in time.

**Findings.** From both kicks and on all four resolutions the kicked ½ line lowered its energy by half within 300 steps and was still descending, with the change at the kick's own angular number and the sampling checks held. No descent reached an endpoint, so the plan's rules read NOT DECIDED and NOT CONVERGED. The content did not move toward the top numbers of any rung.

**Research docs created / updated.** [`m5_75_findings.md`](m5_75_findings.md); [`m5_75_summary.json`](../data/m5_75_summary.json); the scripts [`m5_75_energy.py`](../scripts/m5_75_energy.py), [`m5_75_descent.py`](../scripts/m5_75_descent.py), [`m5_75_run.py`](../scripts/m5_75_run.py), [`m5_75_report.py`](../scripts/m5_75_report.py); the figures [`m5_75_descent.png`](../plots/m5_75_descent.png), [`m5_75_ladder.png`](../plots/m5_75_ladder.png) and [`m5_75_sections.png`](../plots/m5_75_sections.png); two rows of the [registry of recipes](../m5_theory_canonical.md) (§§ 5.4, 6); this page.
