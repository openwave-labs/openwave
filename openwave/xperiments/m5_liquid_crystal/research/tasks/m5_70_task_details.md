# M5.70: the open reads of M5.68 (a Hessian of the ½ line's cross-section, its relaxations to convergence, the census on one wall again)

> Opened 2026-12-06 when [M5.68](m5_68_task_details.md) was closed with no tension stated ([findings](m5_68_findings.md)). Roadmap row: [M5 roadmap](../m5_roadmap.md). Thread record: [`m5_32_convo.md`](m5_32_convo.md).

**Status.** This document was opened as a stub, with no plan. A plan of part a alone was written on 2026-12-10 ([TASK PLANNING](#task-planning-2026-12-10-staged-the-words-are-frozen-before-any-run) below) and audited four times that day; by the cut of its § 0 the go it describes runs the energy rows alone, and the Hessian read of the cross-section stays open. The author answered the plan's five questions on 2026-12-10 ([the answer, recorded](#the-authors-answer-to-the-five-questions-2026-12-10-recorded-2026-12-11)): the first reading is the form meant, the second a control, and a read is registered. [Amendment 1](m5_70_amendment_1.md) of 2026-12-11 folds that answer into the energy rows and governs where it differs from the plan below. The author confirmed on 2026-12-11 that those rows stand after version 6.1 of the volume ([the answer, recorded](#the-authors-answer-to-the-two-questions-of-the-amendment-post-2026-12-11)). The energy rows ran under the go of 2026-12-11; their record is the [findings](m5_70_findings.md), and their review, approved the same day, is [below](#task-review-2026-12-11-the-energy-rows-approved-the-same-day). The author answered the results on 2026-12-12 ([the answer, recorded](#the-authors-answer-to-the-results-of-the-energy-rows-2026-12-12-recorded-2026-12-13)): the first reading at the largest coupling is not pursued, and the Hessian read is asked for at the two couplings under the ceiling. The Hessian read was planned on 2026-12-13 in [amendment 2](m5_70_amendment_2.md), audited three times before it was made public; The author answered its questions on 2026-12-13 ([the answer, recorded](#the-authors-answer-to-the-plans-questions-2026-12-13)), confirming its defaults; it runs on the user's go. Parts b and c have no plan and are not sized against the compute budget: a plan sizes its rows first, and rows beyond one go of 48 hours are named for the roadmap's COMPUTE HELP WANTED table.

## What M5.68 left open

| Part | What M5.68 Did | What Stayed Open |
| --- | --- | --- |
| a | the energy per unit length of the symmetric continuous-core line, RESOLVED on the author's action at $K_\lambda / \sqrt{\kappa H} = \sqrt{10}$ and 0; one kicked return on two grids in the frozen block at $\sqrt{10}$ | whether that line is a minimum among continuous perturbations of its cross-section: no Hessian label exists, so every tension gate stayed closed |
| b | kicked polar relaxations with seven and ten components free, and the lattice arms, ended at their caps still falling | where those descents end, and whether the lattice words (withheld for control C11) can be given |
| c | the census on one wall: 18 of 22 grafts NOT CONVERGED; one end on the center-inverted image of the A end, which the distance did not recognize | the author's statement on one exterior at δ = 0.3 and 0.1; a distance that allows for the box's symmetries |

## What a plan has to settle

1. **A Hessian read of the cross-section that is validated on the rows' grids.** The reader of M5.68 (amendments 2 and 3 in [`m5_68_amendment_2.md`](m5_68_amendment_2.md)) was not run: its values and vectors were not resolved against a matrix scale near $10^{15}$, its residual bar was not applied, and control C26 could not be met as worded. A plan needs a read whose counts and values are shown against a dense solve at sizes that bracket the rows', with the directions that are null in the continuum removed (the twist; at $K_\lambda = 0$ the area-preserving family).
2. **What a Hessian can mean at the axis.** On toy lines at $\sqrt{10}$ a negative value at angular number 1 in the core grew with the radial resolution, and the eigenvalue-gradient term is not twice differentiable where the pair is degenerate. A plan states which read carries the question there (a relaxation's energy drop and its convergence with the grid, or a regularized second variation), before any label.
3. **Caps that let a descent end, or a rule for one that does not.** The lattice arms and the polar rows at stages a2 and a3 need either longer caps, sized, or an end rule that reads a slowing descent; and control C11 needs an object and a known answer that belong together.
4. **The census on one wall**: a continuation that fires when the reference row itself is the unconverged one; a distance minimized over the symmetries of the box; caps sized so that the rows at δ = 0.3 and 0.1 can end.
5. **The order and the cut.** Parts a, b and c are separable; a plan may take one and leave the others, and says which rows are beyond one go.

## Not computed

Everything above. The couplings between 0 and $\sqrt{10}$, among them the range under the author's hydrogen ceiling, were not computed in M5.68 either; a plan here may add one, sized.

## The author's answer of 2026-12-07: a regular form of the term, and two couplings under the ceiling

The author answered the results post of [M5.68](m5_68_task_details.md) on 2026-12-07 at 05:54 UTC ([discussioncomment-20197230](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20197230); [thread record](m5_32_convo.md); archived verbatim in [`../archive/d186/`](../archive/d186/_INDEX.md)) and put this task third: "M5.64 first, then M5.69, then M5.70." Nothing of the answer was checked on OpenWave when this section was written (evidence, not resolution).

| Point | The Author's Words | What A Plan Does With It |
| --- | --- | --- |
| The toy Hessian values | "We agree they say nothing: the eigenvalue-gradient term is not twice differentiable where the pair is degenerate." | point 2 of the list above stands |
| A regular form | "replace" the sum of the squared eigenvalue gradients "by a regular form. One" that was checked on the author's side that day "weights each pair by Δ⁴/(Δ⁴ + ε⁴), with Δ the pair's gap and ε below the vacuum gap. It is smooth through the degenerate point, so a Hessian becomes readable." | a change of the action, made by the author. The post does not write the functional in full (which expression each weight multiplies) or fix $\varepsilon$: a plan takes both from the author's document or asks, then shows at plan time that the term is twice differentiable at a degenerate pair and what it does to the bound at $K_\lambda = 0$ |
| Two couplings | "Please also add rows at K_λ/√(κH) = 0.0126 and 0.051.", the author's hydrogen ceiling for four strands and for a bundle | rows at both values, sized; the rows of M5.68 at $\sqrt{10}$ are far above the ceiling by the author's reading |
| The lattice descents of M5.68 | "they are the kind of result the regular form above would make interpretable." | the author's expectation, not a registered read |

## The author's word of 2026-12-09, and what the capstone prints on a regular form (recorded 2026-12-10)

In the answer of 2026-12-09 that closed the question of [M5.69](m5_69_task_details.md) ([discussioncomment-20269349](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20269349); [thread record](m5_32_convo.md)) the author wrote "M5.70 as planned." This task was therefore next in the author's order. When this section was written the document held no plan; the plan below was written the same day, and nothing runs before the user's go.

The volume the author's Zenodo record held on 2026-12-10 (version 5.9 of 9 December 2026, volume 1, filed in the [citations](../../theory/_CITATIONS.md); none of its code was run) was searched for the regular form named in the answer of 2026-12-07. Evidence, not resolution: nothing of it was checked on OpenWave when this section was written.

| Passage Of The Volume | What It Prints | What It Leaves Open For A Plan |
| --- | --- | --- |
| the paragraph on the projector sector, dated 7 December there | "a regular gap filter" on the gradient of the tensor, with the square of the commutator with the tensor as its operator, "of weights ∆4 /(∆4 + ϵ4 ), harmless for ϵ well below the vacuum minor gap" (the weights of the answer of 2026-12-07, as the text extraction prints them) | the filter weights the part of the gradient that turns the frame, pair by pair; the volume does not write it as a replacement of the sum of the squared eigenvalue gradients, and fixes no value of ε |
| the paragraph on the eigenvalue gradient | the term "is not twice differentiable where the weak pair is degenerate", with a rotating split as the counterexample, and "A smooth replacement built from M alone", written there with a minus sign and coefficients $a_k$ in front of the squared gradients of the trace moments $\mathrm{tr} \ M^k$, $k$ = 1 to 4, and marked there as a hypothesis | a second candidate, different from the weights of the answer of 2026-12-07 |

So the author's documents do not fix the functional for the rows of this task: which expression each weight multiplies, what the form reads at a degenerate pair, and the value of ε. A plan writes its reading as equations, shows on the author's counterexample that the form has a second variation at a degenerate pair, and puts the reading to the author with a default before any row.

## TASK PLANNING (2026-12-10; staged: the words are frozen before any run)

> The plan of part a of the stub only: the cross-section of the straight ½ line on a regular form of the eigenvalue-gradient term, its energy at four couplings, and a Hessian read validated on the rows' grids. Equation, section, control and row numbers that name no file refer to [M5.68](m5_68_task_details.md) and [its amendments](m5_68_amendment_2.md). Nothing here ran on a row's object; the plan-time probes are listed in § 11.

**Audits (2026-12-10).** The plan was audited four times in fresh contexts before it was made public, and every audit found a blocker in the Hessian read. The first: a control of the pin that correct code could not meet, with 8 major and 9 minor findings and a ruling on the size of the assembly. The second: a gate presented as reachable that the plan's own numbers closed, with 2 major and 8 minor findings. The third: the read asked for the lowest values of blocks whose lowest values are all members of a nearly null family, so the value it needed was never computed, and the density bar of the rule (21) failed on the plan's own numbers; with 3 major and 8 minor findings. The maintainers then ruled that the read be made simpler (a block read by a count of its values below a floor, values computed only where the count is not zero, one word per unit) and that one more blocker in it would cut it from this go. The fourth audit found one, with 6 major and 8 minor findings, so the read is cut (§ 0). The findings of the first three audits were reproduced or checked with the drafter's own probes and folded, each fold being read by the audit that followed; the findings of the fourth are listed in § 0 and are not folded. The four audits reproduced with their own code the readings of § 2 and the identities behind them, the defects on the author's counterexample, the first-order energies of § 1 row 13, the tail (19), the quotations and the sizes.

### 0. The cut of 2026-12-10: the Hessian read and the kicked relaxations are not in this go

> Where this section and a later one differ, this section governs. The later sections keep the read as it stood after the third fold: a design on record with open faults, not a rule of this go.

| | In This Go | Not In This Go |
| --- | --- | --- |
| rows (§ 6) | E, E0, EC | P, HN, KR |
| instruments (§ 4) | IE, the energy of the line | IH with its floors, counts and the rule (21); IK |
| controls (§ 5) | C-0 on the synthetic background, C-1, C-2, C-3 for IE, C-5, C-6, C-7, C-17 for the E rows | C-0 on the P backgrounds, C-3 and C-4 for IK, C-8 to C-16, C-18 |
| words (§ 7) | the end words of IE; RESOLVED per key; the ε read on the energies (the sizes and the exponent) | every word of a unit, TENSION READ, every gate |
| the sentence of the energy table | "the energy of the symmetric continuous-core line under reading R at this ε; no statement on whether it is a minimum (no Hessian read in this go)" | the sentences of § 7 |
| expectations (§ 8) | X6 | X1 to X5 |
| the budget (§ 10) | the units E, E0 and EC with their controls, about $3.8 \times 10^{10}$ node-evaluations at their caps; the E parts of the timing unit; the trim steps that name E rows | every other unit and trim step |

**Why.** Four audits each found a blocker in the Hessian read, and the first three folds each changed its design. A read that fails four audits is not run on the strength of a fifth draft. The energies do not depend on it: the readings, their identities and the first-order energies were reproduced by every audit.

**The open faults of the read as it stands below** (the fourth audit's findings, in the maintainers' words; not folded, not rechecked):

| # | Grade | Fault |
| --- | --- | --- |
| 1 | blocker | the numerical part of a block's floor is a fixed fraction of the block's largest diagonal entry, which on these graded grids is of the order of the inverse square of the inner cut: the floor it gives is many orders above the floors of § 1 row 2, every count would be zero, and every unit would read NO VALUE BELOW THE FLOOR whatever the line does. A count on a graded pencil needs no floor tied to the block's scale |
| 2 | major | a dense solve of these graded pencils is limited by round-off at a level above the K0 unit's floor on its finer grids, so the dense complement cannot carry that unit's count, and control C-9 could not be met by correct code |
| 3 | major | the rule (21) needs a value on the coarser grids too, where the floors are larger and the value sits inside the cluster near zero; no rule computes or matches it there, so a resolved negative value below about $10^{-2}$ could not be reached |
| 4 | major | the row units have no floor on the finest grid of the lower cut: the family's own values exist on four of the five grids only |
| 5 | major | the K0 unit has no read of the cut at integer numbers |
| 6 | major | a bounded operator with an inverse-square weight just under its critical coupling and a known negative value reads positive on these grids, so the read would say NO VALUE BELOW THE FLOOR; the limits name only operators with no lower bound, and no control covers the case |
| 7 | major | the sentence of TENSION READ drops the limits of the unit's own sentence (perturbations uniform along the line, the angular numbers read, the stage) |
| 8 | minor | eight points: a word that cannot be reached; a grid factor counted twice in § 10; the exponent behind the cut ratio of 3; which grid's floor decides SIGN NOT CERTAIN; § 3's "bounded" for A2 resting on one displacement; the pair rule of the kicked rows where both drops are near zero; a memory cap not stated; the count of the audits |

**What a plan of the read needs before it is written again.** The functional fixed by the author (question 1 of § 9): what is null, and so what a floor must allow for, depends on it. Then: counts by bisection on the graded pencil itself, with no floor tied to the block's scale; values on every grid the rule uses; a floor on every grid; a control on an operator with a singular weight at the axis that is bounded and has a known negative value; sentences that carry their limits. The read stays an open part of this task, to be planned under its own audit and go.

### 1. Scope, what the plan-time reads changed, limits, done, gating

| Part | In This Go | Why |
| --- | --- | --- |
| a | the symmetric ½ line of action (1) with the eigenvalue-gradient term replaced by a regular form (two readings, § 2), at $K_\lambda / \sqrt{\kappa H}$ = 0, 0.0126, 0.051 and $\sqrt{10}$, δ = 0.03 and 0.01: its energy per unit length against the wall, a Hessian read per angular number by counts of values below a floor, and kicked relaxations along a resolved negative direction | the maintainers' ruling of 2026-12-10; the author's answer of 2026-12-07 |
| b | not planned; stays in the stub | it was the costly part of M5.68, and most of its arms ended still falling at their caps |
| c | not planned; stays in the stub | the census on one wall is a separate question from the line's cross-section |

**The central fact, and what is free.** For a field uniform along the line, the quartic and the pin of (1) are invariant under every area-preserving map of the cross-section, on any background, at every stage: the quartic density is multiplied by the square of the map's Jacobian determinant while the area element takes the determinant once, and the pin is pointwise (amendment 1 of M5.68, (9)). So at $K_\lambda = 0$ the family (10) is exactly null, and above zero only the regular term can price it. What is free, by the construction of each term:

| Direction | Unweighted Term And A2 (Terms Of The Eigenvalue Fields Only) | Quartic And Pin | B |
| --- | --- | --- | --- |
| a turn of the frame at a fixed gap, anywhere | costs nothing, exactly, at any coupling: these terms see only the eigenvalue fields | the pin nothing; the quartic only where the gap has a gradient (for the pair's own angle) or through the winding (for rotations mixing the pair plane with the director or the time axis, § 4) | priced at order $\varepsilon^4$: $2 K_\lambda (1 - w(\Delta)) \lvert \nabla \delta \theta \rvert^2$ times the squared gap |
| the radial twist (number 0) | nothing, exactly | nothing, exactly | priced: $8 K_\lambda (1 - w(2b)) b^2 \eta'^2$, at full weight where $2b \lt \varepsilon$ |
| a rearrangement of the core that moves the gap profile, where $2b \gt \varepsilon$ | A2 prices it at full strength, $2 K_\lambda \lvert \nabla \delta b \rvert^2$ (the unweighted term the same); where $2b \lt \varepsilon$ A2 prices it at order $(2b / \varepsilon)^4$ | nothing (area-preserving) | priced by the full gradient |

So under the unweighted term and A2 the pattern of the pair's frame outside the core, where the gap is flat, is free by construction, exactly; the gap profile of the core is fixed at the order of the coupling wherever $2b \gt \varepsilon$. This is the property the volume asks of its own smooth replacement ("zero for pure rotations, and therefore free of any 1/r2 exterior energy", as the text extraction prints it): a term of the eigenvalue fields alone has it, reading B does not (it prices a pure rotation at order $\varepsilon^4$, which is the exterior energy (19)). On the line's far field B's angle density is $2 K_\lambda (1 - w(\delta)) b_0^2 \lvert \nabla \delta (2\theta) \rvert^2$, whose coefficient is $4.5 \times 10^{-8} K_\lambda$ at δ = 0.03, ε = δ/10 and $5.6 \times 10^{-10} K_\lambda$ at δ/30. **Known before the run, by these facts:** on the grids of § 4, values of the family above zero coupling sit near zero, within or near the grid's own error on the null family; the read of § 4 therefore counts values below a floor set by that error, and does not split vectors into the family and the rest.

**What the plan-time reads changed** (probes of § 11, on analytic or synthetic fields only):

| # | Read | Consequence For The Plan |
| --- | --- | --- |
| 1 | The central fact on a synthetic background that is not stationary (the winding line with a smooth perturbation of all ten entries), along a finite area-preserving flow of the plane (largest displacement 0.155, Jacobian determinant 1 within $5 \times 10^{-13}$): the quartic changes by $-2.2 \times 10^{-15}$ relative, the pin by $+3.6 \times 10^{-7}$ and $-8.0 \times 10^{-8}$ on grids of 400 and 800 points a side (the quadrature of the pin's cone at the axis); along a flow that changes area (the failing input) the quartic changes by a factor 44 and the pin by $-0.19$. Along the same area-preserving flow the term of A2 changes by $+0.57$ and that of B by $+0.58$ | C-0; the floor of § 4 |
| 2 | The grid's own error on the null family: on the frozen block at the closed form of $`K_\lambda = 0`$, the most negative own value of the family per number, on each grid of § 4 (the inner radius held, the plan-time stand-in for the axis grids). Ten times it: at 40 radii per decade $`8.9 \times 10^{-3}`$ (number 1) to 0.17 (number 12); at 80, $`2.3 \times 10^{-3}`$ to $`4.7 \times 10^{-2}`$, at both cuts; at 160, $`5.7 \times 10^{-4}`$ to $`1.2 \times 10^{-2}`$, at both cuts; falling fourfold per doubling of the density and rising about linearly with the number. At number 0 the family is the radial twist, removed; the block without it has no negative value (lowest $`+1.36`$). The whole block's lowest value lies within 9 percent of the family's own lowest at every number up to 12 on every grid, and the count of the whole block below ten times it is 0 everywhere | the floor $`\varphi^{*}_n`$ of § 4, ten times the own value of the K0 unit on the same grid and number |
| 3 | A count of values below a shift by the inertia of the Schur complements over node blocks equals a dense count on the K0 block of number 1 (its 44 small negative values unremoved) at shifts $`-8.95 \times 10^{-3}`$, $`-2 \times 10^{-4}`$, $`-10^{-5}`$ and at a positive shift between clusters (0, 4, 6, 100 values); at a shift inside the cluster of exact zeros it is wrong (73 against 53); without the Schur update it is wrong at every shift but the first (0, 0, 62, 94) | the count at $`-\varphi^{*}_n`$, which lies outside that cluster by the factor 10 (C-18) |
| 4 | The rule (21) with the sign test: a smooth state of scale 1 with the known values $-0.03$, $-0.01$, $-0.0033$, $-0.001$ ($-\Delta_1$ shifted on the unit disk) reads $-0.0300 \pm 4.9 \times 10^{-4}$, $-0.0100 \pm 4.9 \times 10^{-4}$, $-0.0033 \pm 4.8 \times 10^{-4}$ and $-0.0010 \pm 4.8 \times 10^{-4}$, each with $r = 0.252$; a positive value $+0.001$ is positive on the finest grid and is never counted | the bars of (21); the size of a resolved negative value (§ 4, the limits) |
| 5 | The plan's own number-1 sequence at $K_\lambda = 0$ off the family ($+1.483$, $+1.399$, $+1.369$) gives $r = 0.357$, $\mu_\infty = 1.352$ and a remainder of 0.0167, above the first draft's bar of 1 percent | the rule words only negative values now, and its bar is the sign of $\mu_\infty$ with its remainder, not a fraction of its size |
| 6 | The maintainers' first reading A, over all six pairs of the 4 × 4, keeps half of the author's defect at a degenerate pair: $-1.999$ over $k^2 \eta^2$ at $t = 10^{-6}$, against $-3.998$ for the unweighted term (the author's $-4$) | not carried; A2 (defect $-9.9 \times 10^{-14}$) and B ($-7.9 \times 10^{-13}$) are (§ 2) |
| 7 | The volume's gap filter is $`\tfrac{1}{8} \langle \partial M_\perp, \mathcal A (\mathcal A^2 + \epsilon^4)^{-1} \partial M_\perp \rangle`$ with $`\mathcal A = \mathrm{ad}_{M_\perp}^2`$, on the spatial part: weights $`w(\Delta)`$ on the frame's rotation rates | B is the full gradient less that operator composed with $`\mathcal A`$, on the whole 4 × 4 field, without the factor ⅛ (§ 2) |
| 8 | B's density outside the core, $2 K_\lambda (1 - w(\delta)) b_0^2 / \rho^2$, makes its energy grow as $\ln R$ with the coefficient (19) | C-7 |
| 9 | The pin is a cone at a degenerate pair (defect over $t^2$ as $0.0328/t$ at δ = 0.03, which is $2H\delta \cdot c$ with $c = 8/\pi - 2 = 0.546$); at the line its second variation is a finite form with the weight $1/b$ ($S / H^1$ from $-2.2 \times 10^{-3}$ to $-2.2 \times 10^{-6}$ for $r_0$ from $10^{-2}$ to $10^{-5}$), and alone it follows the inner cut | § 3, C-15 |
| 10 | The unweighted term at the line, along a localized displacement of the line's zero: $-0.993$, $-0.999$, $-1.000$ times $K_\lambda$ times the $H^1$ norm at $r_0$ = $10^{-3}$ to $10^{-5}$; A over all pairs $-0.500$, A2 $-1.7 \times 10^{-13}$, B $+2.000$ | the source of M5.68's toy values that grew with the radii |
| 11 | At a fixed inner cut every value converges with the density, one set by the cut included (the pin alone: ratios 0.698, 0.679 at the cut $10^{-5}$); the cut read of (21) at the bar $10^{-3}$ gives the known word on every operator of its sets | (21) and its limit |
| 12 | Every block above number 0 is doubly degenerate; the complex assembly needs no angle samples and reproduces probe C's real one within $1.3 \times 10^{-12}$; through an eigen-solve inside the weak cluster B's local Hessian loses accuracy as the half-gap falls (its value block moves by 0.18 and 3.1 of its size at $b = 10^{-8}$ and $10^{-9}$) | § 4, C-8 |
| 13 | At δ = 0.03 and 0.01 the new couplings sit at $K_\lambda / (\delta \sqrt{\kappa H})$ from 0.42 to 5.1. To first order the excess over the bound (4) is 0.37 and 1.48 of the bound at δ = 0.03, 1.10 and 4.4 at δ = 0.01 (unweighted term, wall 8). Against it, at the wall 8: A2 shifts it by $-2.557$ percent at ε = δ/10 and $-0.296$ percent at δ/30 at both δ (ratio 8.64); B by $+2.957$ and $+0.307$ percent at δ = 0.03 (ratio 9.62), $+2.976$ and $+0.308$ at δ = 0.01 (ratio 9.67); at the wall 1, B by $+2.885$ and $+2.904$ percent at δ/10 (ratios 9.41 and 9.47) | the energies depend on ε by amounts known in size before the run (§ 7) |

**Limits.** The run gives, per reading, ε, coupling and δ: the energy per unit length of the symmetric continuous-core line against the wall; per stage, one word on the cross-section among perturbations uniform along the line, on the radial elements of IR (a) with the angle in Fourier numbers 0 to 12 and ½ to 23/2; for a resolved negative direction at δ = 0.03 and ε = δ/10, where a kicked descent goes on the polar grid. The Hessian read is a count of values below the floor $`\varphi^{*}_n`$ (§ 1 row 2): a negative value smaller than the floor is not excluded (the floor reaches $`1.2 \times 10^{-2}`$ at number 12 on the finest density and $`4.7 \times 10^{-2}`$ on the next), and a negative value is resolved only where it is counted on the finest density at both cuts and its sign survives the remainder of (21) (for a smooth state of scale 1 on these grids, sizes above about $`5 \times 10^{-4}`$, § 1 row 4). Numbers above 12 (23/2) are not read. It cannot give bending or helical modes, a floor over all finite-energy fields (zero over fields discontinuous at the axis, § 1 row 3 of M5.68), the author's discretization, anything on physical δ, or a functional the author has not confirmed (both readings are OpenWave's).

**Definition of done.** Every row of § 6 ended with a word or CUT; every control of § 5 met or recorded as failed with its consequence; the tables of §§ 4 and 6 filled; the doc checker clean on every touched file.

**Gating.** This plan's audit in a fresh context, the folds, then the user's go. No prediction of the author is scored (§ 8). The questions of § 9 run on their defaults if the author has not answered at the go.

### 2. The regular forms, as OpenWave reads them

The weight of the answer of 2026-12-07, with $\Delta$ a gap and ε the regularization:

```math
w(\Delta) = \frac{\Delta^4}{\Delta^4 + \varepsilon^4} , \qquad \lambda_{(1)} \le \lambda_{(2)} \le \lambda_{(3)} \le \lambda_{(4)} \ \text{the ordered eigenvalues of } M , \qquad \Delta_{ab} = \lambda_{(b)} - \lambda_{(a)} \qquad (17)
```

**Reading A, the maintainers' first reading (not carried).** With the identity $\sum_a x_a^2 = \tfrac{1}{4} (\sum_a x_a)^2 + \tfrac{1}{4} \sum_{a \lt b} (x_a - x_b)^2$ over the four eigenvalues, $F_A = \tfrac{1}{4} \lvert \nabla \mathrm{tr} M \rvert^2 + \tfrac{1}{4} \sum_{a \lt b} w(\Delta_{ab}) \lvert \nabla \Delta_{ab} \rvert^2$. At a degenerate weak pair $\lambda = s \pm b$ the four cross pairs hold $\lvert \nabla (\lambda_c - s) \mp \nabla b \rvert^2$ with weights near 1, so $\lvert \nabla b \rvert^2$, the non-smooth part, keeps the coefficient $1 + w(2b) \to 1$ (the unweighted term has 2). It is not twice differentiable there (§ 1, rows 6 and 10); its only role here is the failing input of control C-2.

**Reading A2 (carried; OpenWave's construction).** The ordered spectrum is partitioned into two disjoint pairs, the weak pair $(1, 2)$, which is the pair degenerate on the line's axis, and the remaining pair $(3, 4)$; the identity with two terms is applied within each pair and the gap term of each pair is weighted. The pair $(2, 3)$ and the four other pairs are not weighted. The answer's "each pair" does not select this partition; it is the smallest change of the term that is smooth at the degenerate weak pair:

```math
F_{A2} = \sum_{P \in \lbrace (1,2), (3,4) \rbrace} \left[ \tfrac{1}{2} \left\lvert \nabla \left( \lambda_{P_1} + \lambda_{P_2} \right) \right\rvert^2 + \tfrac{1}{2} \ w(\Delta_P) \left\lvert \nabla \Delta_P \right\rvert^2 \right] , \qquad \tfrac{1}{2} w(\Delta) \lvert \nabla \Delta \rvert^2 = \frac{\Delta^2 \left\lvert \nabla (\Delta^2) \right\rvert^2}{8 \left( \Delta^4 + \varepsilon^4 \right)} \qquad (18)
```

$\lambda_{P_1} + \lambda_{P_2}$ and $\Delta_P^2$ are smooth functions of $M$ wherever the pair is separated from the rest of the spectrum ($\lambda_{(2)} \lt \lambda_{(3)}$), so $F_{A2}$ is smooth there, the degenerate weak pair included; it is not smooth where $\lambda_{(2)} = \lambda_{(3)}$ (on and near the line that gap is at least $1 - \delta$). On the weak pair alone it is the 2 × 2 reading of the maintainers' scoping probe.

**Reading B (carried; OpenWave's construction).** With $`\mathcal A = \mathrm{ad}_M^2`$, which acts on the eigenbasis entry $`(a, b)`$ as $`\Delta_{ab}^2`$, and $`V`$ the eigenvectors:

```math
F_B = \sum_i \left\langle \partial_i M , \ \varepsilon^4 \left( \mathcal A^2 + \varepsilon^4 \right)^{-1} \partial_i M \right\rangle = \sum_i \left( \lVert \partial_i M \rVert_F^2 - \left\langle \partial_i M , \ \mathcal A \cdot \mathcal A \left( \mathcal A^2 + \varepsilon^4 \right)^{-1} \partial_i M \right\rangle \right) = \sum_a \lvert \nabla \lambda_{(a)} \rvert^2 + \sum_i \sum_{a \ne b} \left( 1 - w(\Delta_{ab}) \right) \left( V^{\mathsf T} \partial_i M \ V \right)_{ab}^2
```

$\mathcal A (\mathcal A^2 + \epsilon^4)^{-1}$ is the operator of the volume's filter (lines 5210 to 5214 of the text file), which the volume writes with the factor ⅛ on the spatial part $M_\perp$ of the tensor. B departs from it in two ways, both named: it composes the operator with $\mathcal A$ and subtracts the result from the full gradient, and it acts on the whole 4 × 4 field with no factor ⅛. $F_B$ is a rational function of $\mathrm{ad}_M$ applied to $\partial M$: analytic in $M$ at every point, any number of degeneracies included.

**The action of the rows**, $R \in \lbrace A2, B \rbrace$, κ = H = 1, g = 3, d = (0, δ, 1, g), no ½ (the author's ruling of 2026-12-07):

```math
E^{(R)} = \int \mathrm{d}^2 x \left[ \kappa \sum_{i \lt j} \lVert [\partial_i M, \partial_j M] \rVert_F^2 + K_\lambda F_R + H \sum_a \left( \lambda_{(a)}(M) - d_{(a)} \right)^2 \right] \qquad (1')
```

| Property | A2 | B |
| --- | --- | --- |
| nonnegative | yes (weights in [0, 1]) | yes ($\varepsilon^4 (\mathcal A^2 + \varepsilon^4)^{-1} \ge 0$) |
| against the unweighted $F_0 = \sum_a \lvert \nabla \lambda_{(a)} \rvert^2$, pointwise, with every gap of the two pairs at least $\Delta_p$ (A2) or every gap at least $\Delta_{min}$ (B) | $0 \le F_0 - F_{A2} \le (\varepsilon / \Delta_p)^4 \ F_0$ | $0 \le F_B - F_0 \le (\varepsilon / \Delta_{min})^4 \left( \lVert \partial M \rVert_F^2 - F_0 \right)$: set by the frame's rotation, not by $F_0$ (a pure rotation has $F_0 = 0$ and $F_B \gt 0$) |
| one degenerate pair | smooth (defect $-9.9 \times 10^{-14}$ at $t = 10^{-6}$) | smooth ($-7.9 \times 10^{-13}$) |
| more than one degeneracy | not smooth where $\lambda_{(2)} = \lambda_{(3)}$ | smooth everywhere |
| bound (4) | holds at every $K_\lambda$: the quartic and the pin complete the square of (4) and the term only adds | the same |
| at $K_\lambda = 0$ | absent: the rows at 0 are those of M5.68 | the same |

**The frozen block (3) and the line (4).** With $p = b (\cos 2\theta, \sin 2\theta)$ the traceless part of the pair block, the term of (3) becomes $2 K_\lambda (\lvert \nabla s \rvert^2 + w(2b) \lvert \nabla b \rvert^2)$ under A2 and $2 K_\lambda (\lvert \nabla s \rvert^2 + \lvert \nabla b \rvert^2 + (1 - w(2b)) b^2 \lvert \nabla 2\theta \rvert^2)$ under B. On the line ($\theta = \varphi / 2$, $\lvert \nabla 2\theta \rvert = 1/\rho$):

```math
T_{A2} = 2\pi \int_0^R \rho \ \mathrm{d}\rho \left[ 8 \kappa \left( \frac{b b'}{\rho} \right)^2 + 2 K_\lambda \ w(2b) \ b'^2 + 2H (b - b_0)^2 \right] , \qquad T_{B} = 2\pi \int_0^R \rho \ \mathrm{d}\rho \left[ 8 \kappa \left( \frac{b b'}{\rho} \right)^2 + 2 K_\lambda \left( b'^2 + \left( 1 - w(2b) \right) \frac{b^2}{\rho^2} \right) + 2H (b - b_0)^2 \right] \qquad (4')
```

```math
T_B(R_2) - T_B(R_1) \ \to \ \pi K_\lambda \delta^2 \ \frac{\varepsilon^4}{\delta^4 + \varepsilon^4} \ \ln \frac{R_2}{R_1} \quad \text{where } b = b_0 \text{ on } [R_1, R_2] \qquad (19)
```

In the symmetric sector (5) the diagonal slots and the (time, director) block have no gradient and the cross entries of $\partial M$ vanish, so under both readings each slot sits at its vacuum value and stages a2 and a3 equal a1 there (the decoupling of § 2, control C-17).

**What the volume prints on the open points** (evidence, not resolution; version 5.9, volume 1, the text file of the [citations](../../theory/_CITATIONS.md)):

| Lines | Section | What It Prints |
| --- | --- | --- |
| 3050 to 3062 | Sec. I.0d, paragraph 5 | the term is not twice differentiable where the weak pair is degenerate, with the rotating split $w_1 = \eta \cos kz$, $w_2 = \eta \sin kz$ and a defect of $-4 K_\lambda k^2 \eta^2$ as the counterexample; "A smooth replacement built from M alone", written $-\sum_k a_k \lvert \nabla \mathrm{tr} M^k \rvert^2$, $k$ = 1 to 4, with its coefficients $a_k$ and the minus sign as the text extraction prints them and marked there as a hypothesis, "zero for pure rotations, and therefore free of any 1/r2 exterior energy" (as the text extraction prints it) |
| 2951 | Sec. I.0d, table of rounds | "the eigenvalue-gradient term has no Hessian at the weak doublet" |
| 3846 to 3853 | Sec. I.0d, paragraph 29 | the strands pass the hydrogen bound for $K_\lambda / \sqrt{\kappa H}$ below 0.0126 (four separated) or 0.051 (bundle) |
| 5210 to 5214 | the paragraph "The projector sector tested" (5.7-rc13) | the filter with the factor ⅛ on the spatial part, "of weights ∆4 /(∆4 + ϵ4 ), harmless for ϵ well below the vacuum minor gap" |
| 4117 to 4133, 7221 | paragraph 37; kill test 8 | M5.68 as the test of a floor on this action, then of the tension against the cross-section radius; no row of M5.70 is named |

No passage fixes ε, the δ of the rows, or which expression each weight multiplies; none registers a read for this task.

### 3. Which terms have a second variation on the line

The line's background is smooth at the axis: $b$ opens linearly ($b \approx \rho \sqrt{b_0 / 2}$ on the closed form), so $p$ is linear in $(x, y)$ there. Per term, by derivation (D) and by the plan-time probes (P; the numbers of § 1):

| Term | At A Degenerate Point (D, P) | At The Line, Smooth Perturbations (D, P) | Consequence For The Read |
| --- | --- | --- | --- |
| quartic | a polynomial in $\partial M$: smooth | the frozen block's quartic is $8 \kappa (\det \partial p)^2$; its second variation holds $8 \kappa (\mathrm{cof} \ \partial p_0 : \partial \delta p)^2$, a divergence term near the axis; $S / H^1 \to 0.030$ at numbers 1 to 3 and 0.060 along the breathing at 0 (P) | a bounded form; stiffens the divergence part only |
| pin | a cone: $-2H\delta \lvert p \rvert$; defect grows as $1/t$ (P) | $2H (b - b_0) \lvert \delta p_\perp \rvert^2 / b$: weight $1/b \sim 1/\rho$, integrable on a disk; $S / L^2$ grows as $1/r_0$, $S / H^1$ falls as $r_0$ (P) | a finite form with a singular weight, form-bounded by a gradient stiffness; alone it has no lower bound, and its lowest value follows the inner cut as $1/r_1$ (C-15) |
| unweighted $\sum \lvert \nabla \lambda \rvert^2$ (the failing input) | defect $-4 K_\lambda k^2 \eta^2$ (P: $-3.998$) | the axis term $2 K_\lambda \nabla b \cdot \nabla (\lvert \delta p_\perp \rvert^2 / b)$ leaves a negative boundary part at $\rho = 0$, $S / H^1 \to -K_\lambda$ at number 1 ($-0.993$, $-0.999$, $-1.000$ at $r_0$ = $10^{-3}$ to $10^{-5}$; P) | not semibounded: a negative value follows the cut; read at ε = 0 as the control of the instrument (the ε = 0 units, a print) |
| A over all pairs | defect $-2.000$ (P) | $S / H^1 = -0.500 \ K_\lambda$ (P) | not carried |
| A2 | smooth (P) | $S / H^1 \to 0$ as $(r_0 / \rho_\varepsilon)^4$ (P) | bounded; near the axis only the quartic and the pin act |
| B | smooth (P) | $S / H^1 \to +2 K_\lambda$ (P) | bounded, with a positive gradient stiffness at the axis |

The pin does not spoil the read, so nothing is put to the author about it; the finding is stated with the results.

### 4. The instruments

**IE, the energy of the line** (rows E, E0, EC, and the backgrounds P of the Hessian reads). The one-dimensional functional of sector (5) on linear elements, the solver of amendment 2 § VI unchanged in its rules (the twist entry and the (time, director) entry held, $u \ge 0$, L-BFGS-B memory 50 cap 20000, at most 40 damped Newton steps, the end words CONVERGED, STATIONARY, NOT A MINIMUM, CAPPED, NOT CONVERGED; RESOLVED when both grids' ends are CONVERGED and agree within $10^{-4}$). The regular term is evaluated at the six Gauss points on the linearly interpolated $\tilde M$, as the quartic is; the ε = 0 column (E0) is the unweighted term on the same quadrature (M5.68 used differences of nodal eigenvalues; control C-6 compares them).

**IH, the Hessian read per angular number** (rows HN). At a background in sector (5) the second variation separates by co-rotating number: integer $n$ on the six entries inside the pair block and the (time, director) block ($s, u, v, e_0, e_3, m_{03}$), half-integer $\nu$ on the four antiperiodic entries (pair plane to director: a2; pair plane to time: a3). A perturbation of number $n$ (ν for the antiperiodic entries) is carried by a complex amplitude per entry, and its quadratic form needs no angle samples:

```math
\delta \tilde M = \mathrm{Re} \left[ Z(\rho) \ e^{i n \varphi} \right] , \qquad Y = \left( Z , \ Z' , \ \frac{i n Z + \tfrac{1}{2} [J, Z]}{\rho} \right) , \qquad \mathbf z^{\mathsf H} \mathsf H_n \mathbf z = \pi \int \rho \ \mathrm{d}\rho \ Y^{\mathsf H} h(\rho) \ Y , \qquad \mathsf H_n \mathbf z = \mu \ \mathsf G_n \mathbf z \qquad (20)
```

with $h(\rho)$ the 30 × 30 matrix of second derivatives of the density of (1') in $(\tilde M, \partial_\rho \tilde M, D_\varphi \tilde M / \rho)$ at each Gauss point (so $\mathsf H_n$ is the Hessian of $E$ on number $n$), and $\mathsf G_n$ the lumped area weight times π times the Frobenius weight of each entry (1 on the diagonal, 2 off it).

| Item | Rule |
| --- | --- |
| the local Hessian $h$ | once per background and grid, at every Gauss point, the 465 second derivatives of the density by hyper-dual numbers (new code). The 4 × 4 is first brought by plane rotations between the weak cluster and the other eigenvalues only (gaps of order $1 - \delta$) to a block form; no rotation is made inside the weak cluster. In that cluster's own basis, with $W = c + q \cdot \sigma$ its 2 × 2 block: the pin uses $\mathrm{tr} W$ and $\lvert q \rvert$ (its genuine weight $1/b$); A2's pair terms use $\Delta^2 = 4 \lvert q \rvert^2$ and $\nabla (\Delta^2)$ in the form (18); B's cluster part is $\varepsilon^4 (\mathcal A_W^2 + \varepsilon^4)^{-1} = 1 - 16 \lvert q \rvert^2 (\lvert q \rvert^2 - q q^{\mathsf T}) / (16 \lvert q \rvert^4 + \varepsilon^4)$ on the traceless part, a rational form with no division by $\lvert q \rvert$; the cross weights $w(\lambda_c - \lambda_a)$ enter as the 2 × 2 matrix function of $W$ by its divided difference, evaluated by its Taylor series where $\lvert q \rvert \lt 10^{-3}$ (C-8 (c)) |
| assembly per number | the element matrices of (20) from $h$ and the complex local vectors; every complex value at $n \ge 1$ and at every ν stands for two real directions, at $n = 0$ for one; counts are printed in real directions |
| blocks | at integer numbers two, a1 ($s, u, v$) and a2 (adds $e_0, e_3$), the a3 block being the a2 block once $m_{03}$ is removed; at half-integer numbers two, a2 (pair to director) and a3 (adds pair to time): 50 blocks per grid for $n$ = 0 to 12 and ν = ½ to 23/2, the list read; numbers above it are not read (a limit) |
| radial grids | per unit five backgrounds solved by IE, each with the axis node and geometric radii to $R = 8$: at the cut $r_1 = 10^{-5}$, D1, D2, D3 = 40, 80, 160 radii per decade (238, 474, 946 nodes); at the cut $10^{-6}$, L2 and L3 = 80 and 160 per decade (554 and 1107 nodes) |
| the axis and the wall | the wall held; at the axis node only the combination of lab number 0 is free (the diagonal slots at $n = 0$; at $n = 1$ the pair combination that displaces the line's zero; at ν = ½ the antiperiodic combination of lab number 0) |
| removed exactly | the radial twist (the $v$ entry at $n = 0$; under B it carries B's positive lift, removed with it); the (time, director) rotation at a3 (the $m_{03}$ entry at every number: null at every order for the quartic, the pin, A2 and the unweighted term; B lifts it at order $(\varepsilon / 2)^4$); at $K_\lambda = 0$ the family (10) at every integer number, by a dense $\mathsf G$-orthogonal complement in the K0 unit on D1, D2, D3 and L2 (at most 4730 complex unknowns per block); each removed span's own values are printed |
| the floor of a block | $`\varphi^{*}_n = \max(10 \lvert \mu^{sd}_n \rvert, \ \varphi^{num})`$, with $`\mu^{sd}_n`$ the most negative own value of the family (10) in the K0 unit of the same δ, on the same grid (density and cut) and number, 0 where it has none (number 0 after the twist's removal, and every half-integer number, where there is no family); $`\varphi^{num} = 10^{-12}`$ plus $`10^{-8}`$ of the largest diagonal of $`\mathsf G^{-1/2} \mathsf H_n \mathsf G^{-1/2}`$ in the block. Basis of the factor 10: at $`K_\lambda = 0`$ the whole block's lowest value lies within 9 percent of the family's own (§ 1 row 2), and a row's background changes the grid's error on the family at the order of the coupling. Sizes at plan time in § 1 row 2 |
| the read of a block | the count $`N_n`$ of values of the pencil below $`-\varphi^{*}_n`$, by the inertia of $`\mathsf G^{-1/2} (\mathsf H_n + \varphi^{*}_n \mathsf G_n) \mathsf G^{-1/2}`$ over node blocks (a complex version of `schur_count` of `m5_68_radial.py`, which standardizes each block by $`\mathsf G^{-1/2}`$ and counts the inertia of the Schur complements; the complex version is new code; at $`K_\lambda = 0`$ the dense complement's solve), on D2, D3, L2, L3, and on D1 where the count elsewhere is not zero. A cluster of values near zero, within the floor, does not enter |
| values | only where $`N_n \ge 1`$: exactly the $`N_n`$ values below $`-\varphi^{*}_n`$, by bisection on the count to $`10^{-10}`$ of each value, with their vectors by one inverse iteration each; matched across grids by number and order; worded by (21). Beside each value its vector's weight in the family's span, inside $`\rho_{1/2}`$ and beyond $`\rho_{0.9}`$ is printed (a print, never a test) |
| which grids count | a negative word needs the value counted on D3 and on L3 (the finest density at each cut); D1, D2 and L2 give its sequence for (21) whether or not it is counted there. A value counted on one of D3 and L3 and not the other, or on D2 or L2 and on neither of them, is at the floor's edge: the unit reads NOT RESOLVED with that reason |

**The exterior, per reading and stage** (where $b' \approx 0$ and the line is its far field; derived, and the squared commutators computed at plan time). Every direction is counted alike.

| Exterior Direction | Stage | Quartic And Pin | A2 | B |
| --- | --- | --- | --- | --- |
| the pair's angle $\delta \theta(\rho, \varphi)$ at fixed gap | a1 to a3 | zero at second order where $b' = 0$ (the cross product of (3) does not see it); a member of the family | zero | $2 K_\lambda (1 - w(\delta)) b_0^2 \lvert \nabla \delta (2\theta) \rvert^2$ |
| a rotation mixing the pair plane with the director, radially varying | a2, a3 | priced by the quartic at second order: $\lVert [[G, \tilde M], \partial_\varphi \tilde M] \rVert_F^2 = 4.2 \times 10^{-4}$ and $4.5 \times 10^{-4}$ for the two axes of the plane at δ = 0.03 (that is $2 b_0^2$) | the quartic's price | the quartic's price plus a lift of order $(\varepsilon / (1 - \delta))^4$ |
| a rotation mixing the pair plane with the time axis | a3 | the same, $4.0 \times 10^{-3}$ | the same | the same |
| the (time, director) rotation | a3 | zero at every order (removed) | zero | order $(\varepsilon / 2)^4$ |
| a constant rotation of the whole frame | a1 to a3 | a symmetry, broken by the held wall: a positive value set by the wall | the same | the same |

**The rule with the radial resolution**, for each value counted below the floor. With $\mu_1, \mu_2, \mu_3$ the matched value on D1, D2, D3, $d_1 = \mu_2 - \mu_1$, $d_2 = \mu_3 - \mu_2$, $r = d_2 / d_1$, and $\mu'_2, \mu'_3$ on L2, L3:

```math
\mu_\infty = \mu_3 + d_2 \frac{r}{1 - r} , \qquad \varrho = \lvert d_2 \rvert \frac{r}{1 - r} , \qquad \mu'_\infty = \mu'_3 + (\mu'_3 - \mu'_2) \frac{r}{1 - r} , \qquad \varrho' = \lvert \mu'_3 - \mu'_2 \rvert \frac{r}{1 - r} \qquad (21)
```

When $`\lvert d_1 \rvert`$ and $`\lvert d_2 \rvert`$ are both at most $`\varphi^{num}`$ the sequence is settled: $`r = 0`$, $`\mu_\infty = \mu_3`$, $`\varrho = \lvert d_2 \rvert`$, $`\mu'_\infty = \mu'_3`$, $`\varrho' = \lvert \mu'_3 - \mu'_2 \rvert`$.

| Word Of A Value | Condition |
| --- | --- |
| NOT CONVERGED IN THE DENSITY | not settled and not $0 \lt r \le 0.8$ |
| SIGN NOT CERTAIN | $`\mu_\infty + \varrho \ge -\varphi^{*}_n`$ |
| CONVERGED, CUT-INDEPENDENT | $`\lvert \mu'_\infty - \mu_\infty \rvert \le 10^{-3} \lvert \mu_\infty \rvert + \varrho + \varrho'`$: the value is negative with its remainder, printed as $`\mu_\infty \pm \varrho`$ (the fraction $`\varrho / \lvert \mu_\infty \rvert`$ printed) |
| FOLLOWS THE CUT | $`\mu'_\infty \le 3 \mu_\infty`$: the value followed the cut over the decade read, at least as $`r_1^{-1/2}`$ (a bounded operator whose state lies below the cut reads this word too) |
| CUT-DEPENDENT | any other case |

The bars (0.8, $10^{-3}$, 3) and the tenfold cut were fixed on a calibration set and tested on a different set (C-13), linear elements on $[0, 1]$ with the grids above, the axis free only at $n = 0$ ($j_{\nu,1}$ is the first positive zero of the cylinder function $J_\nu$):

| Set | Operator | Known Answer | Read At Plan Time |
| --- | --- | --- | --- |
| calibration | $-\Delta_0 - 10/\rho$ | $-100$ | CONVERGED, CUT-INDEPENDENT, $-100.0$ |
| calibration | $-\Delta_0 - 1/\rho^2$ | no lower bound | FOLLOWS THE CUT, ratio of the cut reads 100 |
| calibration | the pin-only frozen block on the closed form at $K_\lambda = 0$ | its weight $1/b$ follows the cut | FOLLOWS THE CUT, $r = 0.402$, ratio 10.0 |
| calibration | the plan's own K0 blocks of the frozen block, numbers 1 to 12, every grid | theorem (8): no value below the floor | count 0 everywhere (§ 1 row 2) |
| test | $-\Delta_1 - (j_{1,1}^2 + m)$, $m$ = 0.03, 0.01, 0.0033, 0.001 (a smooth state of scale 1) | $-m$ | CONVERGED, CUT-INDEPENDENT: $-0.0300$, $-0.0100$, $-0.0033$, $-0.0010$, each $\pm 4.8 \times 10^{-4}$ to $4.9 \times 10^{-4}$ |
| test | $-\Delta_1 - (j_{1,1}^2 - 0.001)$ | $+0.001$ | positive on D3 and L3: not counted |
| test | $-\Delta_0 - 30/\rho$ | $-900$ | CONVERGED, CUT-INDEPENDENT, $-900.0$ |
| test | $-\Delta_1 - 4/\rho^2$ (above the critical coupling 1) | no lower bound | FOLLOWS THE CUT, ratio 100 |
| test | $-\Delta_0 - 10^6/\rho$ (bounded; its state's scale below the lower cut) | $-10^{12}$ | FOLLOWS THE CUT, ratio 4.42: the word says what was seen, not that the form is unbounded |
| test | $-\Delta_0 - 3 \times 10^5/\rho$ (bounded; its state's scale between the cuts) | $-9 \times 10^{10}$ | CUT-DEPENDENT |

**Limits of the rule.** A negative value whose size is under its remainder reads SIGN NOT CERTAIN (on these grids about $5 \times 10^{-4}$ for a smooth state of scale 1); a drift under $10^{-3}$ of the value per decade of the cut is not detected; a fall that sets in only below the lower cut is not seen, and an operator with no lower bound whose values on these grids stay positive (an inverse square barely above its critical coupling, a log-weighted inverse square; both read positive values at plan time) is not counted at all.

**IK, the kicked relaxation** (rows KR). The polar grid of amendment 2 (G1 = 400 radii by 32 angles, G2 = 600 by 24, co-rotating field (11), derivative (12), the twist and the Nyquist directions held) with the term of (1'); the kick is the D3 vector of the deciding value, interpolated in ρ and evaluated per angle with its complex phase, with amplitude $a$ set by $\tfrac{1}{2} \mu a^2 \lVert v \rVert_{\mathsf G}^2 = -10^{-4} E_{\mathrm{PS}}$ (one sign, +v, the plan's choice); L-BFGS as PR, cap 60000 iterations, then the continuation test of § 4.3 (1000 plain iterations, $10^{-6}$).

| Word Per Grid | Condition |
| --- | --- |
| RETURNS | CONVERGED, $\lvert E - E_{\mathrm{PS}} \rvert \le 10^{-5} E_{\mathrm{PS}}$, the $\mathsf G$-amplitude along $v$ at most 0.2 of the kick's |
| DESCENDS TO A LOWER END | CONVERGED, $E \lt E_{\mathrm{PS}} (1 - 10^{-5})$; the drop and $S_\lambda$, $Q$, $\Delta_d$, $D_A$ printed |
| STILL FALLING, SLOWING | at the cap, the continuation moved more than $10^{-6}$, and the drop over the last 12000 iterations is at most 0.01 of the drop of the run |
| STILL FALLING | at the cap, otherwise |
| no label | any other case |

The pair of grids by amendment 2 § V: the same word with drops within 5 percent reads the word "(agrees on two grids)"; otherwise NOT RESOLVED IN THE GRID; STILL FALLING on either grid reads NOT COMPARED, its energy an upper bound on the lowest line reached.

**Scripts and reuse.**

| Script (New) | What It Holds | Reused, By File And Function |
| --- | --- | --- |
| `m5_70_regular.py` | (17), (18), B, (1'), (4'), (19): densities and gradients in the 4 × 4, the sector and the frozen block; the hyper-dual density in the weak cluster's own basis (§ 4) | [`m5_68_terms.py`](../scripts/m5_68_terms.py): `cfg_i`, `d_target`, `closed_form_b`, `bound4`, `J_PAIR`, `ENT`; [`m5_68_radial.py`](../scripts/m5_68_radial.py): `build_M`, `sector_eigs`, `quartic_i` |
| `m5_70_radial.py` | IE: the energy with the regular term, its objective, rows E, E0, EC, P; words | `m5_68_radial.py`: `Grid1D`, `grid_1d`, `far_X`, `seed_1d`, `descended_mask`, `hess_1d_banded`, `newton_polish_1d`, `profile_reads`, `bound`; the body of `solve_1d` (copied with the new objective, its rules unchanged); `m5_68_lattice.py`: `RowCtx` |
| `m5_70_hessian.py` | IH: the local Hessian, the complex assembly (20), the axis condition, the floors and counts, the rule (21), the words of § 7 | `m5_68_radial.py`: the Schur recursion of `schur_count` (generalized to complex blocks in new code) |
| `m5_70_polar.py` | IK: the polar energy with the regular term, the kick, the words | `m5_68_radial.py`: `Polar`, `phi_deriv`, `D_phi`, `sym_field`, the quartic and pin of `_energy_core`, `held_projector`, `asym_measure`, `area_measure`, `measures`, `pr_pair`; `m5_68_lattice.py`: `lbfgs_run`, `continuation` |
| `m5_70_report.py` | tables, plots, the gate | |

### 5. Controls

One rule (§ 5 of M5.68): a control not met after three tries means no read from what it guards. "Run" marks a failing input run at plan time; "derived" one that was not, and is run in the go.

| # | Control | Known Answer, Bar | The Input That Fails It | Guards |
| --- | --- | --- | --- | --- |
| C-0 | the central fact: the quartic and the pin along a finite area-preserving flow of the plane, on a synthetic background that is not stationary, and on each P background in the go | constant within the quadrature's accuracy: plan time $-2.2 \times 10^{-15}$ (quartic), $+3.6 \times 10^{-7}$ and $-8.0 \times 10^{-8}$ (pin, 400 and 800 points a side); bar $10^{-5}$ | a flow that changes area: the quartic by a factor 44, the pin by $-0.19$ (run) | the floor's basis |
| C-1 | the bounds of § 2 against the unweighted term, pointwise, on random smooth 4 × 4 fields along a line (generic fields and pure rotations, gaps from 10ε to 100ε) | no point outside the bounds; plan time 0 of 81920 points | the weight $\Delta^2 / (\Delta^2 + \varepsilon^2)$: 71501 (B) and 76494 (A2) points outside (run) | (18), B |
| C-2 | the author's rotating split in the 4 × 4 | defect over $k^2 \eta^2$ at $t = 10^{-5}$ below $10^{-6}$; plan time $9.9 \times 10^{-10}$ (A2), $7.9 \times 10^{-9}$ (B) | the unweighted term ($-3.998$) and reading A over all pairs ($-1.999$) (run) | the readings' smoothness |
| C-3 | gradients of the regular terms against central differences (random 4 × 4 fields with distinct eigenvalues; the sector; the polar grid) | $10^{-7}$ relative (C6's bar) | the eigenvector of the wrong eigenvalue in a weight (derived) | IE, IK |
| C-4 | the polar energy of a sector field against the one-dimensional functional on the same radii | $10^{-13}$ relative | the angular derivative without $\tfrac{1}{2} [J, \cdot]$ (derived) | IK |
| C-5 | the code at $K_\lambda = 0$ | $T$ over (4) at $R$ = 8 within $10^{-5}$ of M5.68's 1.0000015, both δ, both grids | the coupling read from a default of $\sqrt{10}$: by M5.68 A.3 that line reads 43.04 over (4) at $R$ = 8 (derived) | EC, the K0 unit |
| C-6 | the ε = 0 column at $\sqrt{10}$ against M5.68's R1-i (not blind) | within $10^{-4}$ relative at every wall, both δ | the ½ normalization: 24.20 against 43.04 at $R$ = 8 by M5.68 A.3 (derived) | E0 |
| C-7 | the tail (19) | B rows at $\sqrt{10}$, ε = δ/10: $T(471) - T(32)$ equal to (19) within $10^{-2}$ relative, both δ | reading A2 in place of B, which has no tail (derived) | the B rows' wall read |
| C-8 | the local Hessian and the assembly against independent evaluations | (a) the complex assembly restricted to the pair's traceless part on the closed form at $K_\lambda = 0$, numbers 1 and 2, 40 radii: twice its values equal probe C's real angle-sampled values within $10^{-9}$ relative; plan time $1.3 \times 10^{-12}$; (b) at a3 on a synthetic profile, the local Hessian against central differences of the analytic gradient with a step tied to the local half-gap, within $10^{-6}$ of each diagonal; (c) the local Hessian of B's and A2's terms alone at a point with the weak half-gap $b$ from $10^{-2}$ to $10^{-12}$: every block settles as $b$ falls, within $10^{-6}$ of its size between $10^{-8}$ and $10^{-12}$ | (a) the co-rotation term dropped from $Y$: a relative difference of $2.6 \times 10^{3}$ (run); (b) the step $10^{-2}$ (derived); (c) B through an eigen-solve with rotations inside the weak cluster: its value block moves by 0.18 and 3.1 of its size at $b = 10^{-8}$ and $10^{-9}$ (run) | IH under A2 and B |
| C-9 | the values found below a floor, on the K0 unit's blocks at D1 for $n \le 3$ and on the model operators | each within $10^{-8}$ of a dense solve | bisection to $10^{-11}$ of the global Gershgorin scale (M5.68's reader): errors of order $10^{2}$ at a scale of $10^{13}$ (derived from M5.68 A.13) | the values |
| C-10 | theorem (8) on the closed form, frozen block, D1 and D2, $n \le 3$, the family removed | no value below $-2 \times 10^{-3}$; plan time on 40 to 160 radii none (lowest $+1.37$ to $+1.48$ at number 1) | the family not removed: $-0.031$ and $-0.008$ on 40 and 80 radii (run) | the K0 unit |
| C-11 | the vacuum $\mathrm{diag}(g, \delta, 0, 1)$, no winding, per number, against the scalar radial problem of the same elements ($S_n$ the stiffness of $-\Delta_n$, $M_c$ and $M_l$ the consistent and lumped masses), within $10^{-9}$ relative | on eigenvalue directions the values of $(2 K_\lambda c \ S_n + 2H M_c, \ M_l)$, $c = 1$ for each diagonal entry under B and for each pair's sum under A2, $c = w(\Delta_P)$ for each pair's difference under A2; on off-diagonal entries the values of $(2 K_\lambda (1 - w(\Delta_{ab})) S_n, \ M_l)$ under B, exactly zero under A2. Plan time (30 radii, $n$ = 1 and 3, $K_\lambda = 0.5$): within $2 \times 10^{-12}$ | B with $w$ in place of $1 - w$: 14.03 against $1.40 \times 10^{-3}$ (run) | IH's coefficients |
| C-13 | the rule (21) on the test set of § 4 | every test operator reads the word of the table; plan time all | the rule without the cut read: $-\Delta_1 - 4/\rho^2$ reads CONVERGED, CUT-INDEPENDENT (run) | the words of (21) |
| C-14 | ε resolved by the grid, evaluated on each row's own background in the run | at least 40 free nodes of D1 where $2b \lt \varepsilon$; the fewest expected, about 56, at $\sqrt{10}$, δ = 0.01, ε = δ/30, estimated on the unweighted profile of M5.68 § 4.2 ($\rho_{0.1}$, $b$ linear near the axis), not on a profile of A2 or B | ε = $10^{-4} \delta$ (derived) | every HN unit |
| C-15 | the pin's form: the pin's density alone on the closed form at $K_\lambda = 0$, frozen block, the five grids | FOLLOWS THE CUT, the ratio of the cut reads within 10 ± 2 (the weight $1/b$); plan time $\mu_\infty = -6.93 \times 10^{4}$, $r = 0.402$, ratio 10.0 | the cone smoothed, $\sqrt{\lvert p \rvert^2 + (b_0 / 10)^2}$ in place of $\lvert p \rvert$: CONVERGED, CUT-INDEPENDENT, $-36.0$, ratio 1.0 (run) | § 3, the cut read |
| C-16 | the kick, on each KR start, on its own polar grid | the energy changes along the kick at $a/10$ and $a/20$ are negative and their ratio is 4 within 2 percent | a random vector of the same norm (a positive change) (derived) | IK |
| C-17 | the decoupling in the sector, each reading | IE with the a3 mask returns the a1 value within $10^{-8}$ at δ = 0.03, $R$ = 8 (a guard not shown able to fail on the stage mask) | the pin on unsorted eigenvalues (derived) | E, P at a2, a3 |
| C-18 | the count: on the K0 block of number 1 at D1 with the family not removed (a cluster of 44 small negative values and near-zero ones), at shifts below the cluster, inside its negative part and between positive clusters, and on each K0 unit block at its floor in the run | the count equal to a dense count; plan time 0, 4, 6, 100 at $`-8.95 \times 10^{-3}`$, $`-2 \times 10^{-4}`$, $`-10^{-5}`$ and a positive shift between clusters | the count without the Schur update: 0, 0, 62 for the last three (run); a shift inside the cluster of exact zeros: 73 against 53 (run), which is why the count is made only at $`-\varphi^{*}_n`$, outside the cluster by the factor 10 | every word of § 7 |

### 6. The rows

| Rows | Instrument | Reading, ε | $K_\lambda / \sqrt{\kappa H}$ | δ | Grids, Walls | Count |
| --- | --- | --- | --- | --- | --- | --- |
| E | IE | A2, B; ε = δ/10, δ/30 | 0.0126, 0.051, $\sqrt{10}$ | 0.03, 0.01 | 1500 and 3000 radii from $10^{-7}$ (M5.68's R1 grids); $R$ = 0.5, 1, 2, 4, 8, 15, 32, 128, 471 | 216 keys, 432 solves |
| E0 | IE | the unweighted term, ε = 0 | the same | the same | the same | 54 keys, 108 solves |
| EC | IE | none | 0 | the same | $R$ = 8 | 2 keys, 4 solves |
| P | IE | the units of HN | | | the five grids of § 4, $R$ = 8 | 32 units, 160 solves |
| HN | IH | A2, B at both ε (24 units); K0 (2 units, no reading, no ε); ε = 0 (6 units, a print: their local Hessian carries the unweighted term's real $1/b$ through the weak cluster, which no control pins, so their word is printed and opens nothing) | 0, 0.0126, 0.051, $\sqrt{10}$ | 0.03, 0.01 | the five grids; $n$ = 0 to 12, ν = ½ to 23/2 | 32 units, 8000 blocks |
| KR | IK | per (reading, coupling) at ε = δ/10, and the K0 unit: the lowest stage that reads A NEGATIVE VALUE, RESOLVED, kicked along its most negative value's vector; named before the go by this rule | 0, 0.0126, 0.051, $\sqrt{10}$ | 0.03 | G1 and G2 | at most 7 units, 14 runs |

Every key of E reads RESOLVED or the word of its pair (amendment 2 § VI). Each P background's end word is printed; a background that is not CONVERGED reads NOT READ for its HN unit. The seeds: the closed form of (4) (as M5.68 R1-i); at the new couplings the same seed.

### 7. Words, sentences, gates, and what follows a negative value

**The word of a unit** (reading, ε, coupling, δ, stage; the K0 unit has no reading and no ε), by the first test that holds, each with its sentence for the energy table:

| Word | Condition | Sentence |
| --- | --- | --- |
| NOT READ | a guarding control not met, a block not read, a background not CONVERGED | "the energy of the symmetric continuous-core line; no Hessian statement at this stage: [the reason]" |
| ε NOT RESOLVED BY THE GRID | C-14 not met | "the energy of the symmetric continuous-core line; no Hessian statement at this stage: ε is not resolved by the grid" |
| A NEGATIVE VALUE, RESOLVED | in some block, a value counted on D3 and L3 that reads CONVERGED, CUT-INDEPENDENT (its number, its multiplicity in real directions, $\mu_\infty \pm \varrho$, and its prints) | "the energy of the symmetric continuous-core line; not a minimum at this stage: a negative value $\mu_\infty \pm \varrho$ at number $n$" |
| NEGATIVE, FOLLOWS THE CUT | no word above, and a value counted on D3 and L3 that FOLLOWS THE CUT | "the energy of the symmetric continuous-core line; no statement on a minimum at this stage: a negative value that followed the inner cut" |
| NO VALUE BELOW THE FLOOR | the count is 0 on D2, D3, L2 and L3 in every block read | "the energy of the symmetric continuous-core line; no value of the second variation below the floor $`\varphi^{*}_n`$ at this stage (the floors printed per number; numbers 0 to 12 and ½ to 23/2): a local minimum among those perturbations to within the floor" |
| NOT RESOLVED | every other case (a counted value whose word is NOT CONVERGED IN THE DENSITY, SIGN NOT CERTAIN or CUT-DEPENDENT; a value at the floor's edge) | "the energy of the symmetric continuous-core line; no statement at this stage: [the reason]" |

For the K0 unit, whose dense complement is not read on L3, L2 takes L3's place in both counts. Each unit gets exactly one word, the last a catch-all. A sentence is given per ε; where the two ε give different words, both sentences are printed with "the word depends on ε". Where an E key at the wall 8 is not RESOLVED, the sentence opens "the energy, not resolved on two grids, of the symmetric continuous-core line" and no gate opens.

**ε.** The energies are known to depend on ε before the run (§ 1 row 13: 0.3 to 3 percent against the RESOLVED bar of $10^{-4}$). The read on an energy key is the size and the exponent: $T_{\delta/10} - T_0$, $T_{\delta/30} - T_0$ and $p = \ln [(T_{\delta/10} - T_0) / (T_{\delta/30} - T_0)] / \ln 3$ against the ε = 0 column $T_0$, printed per key, with no word.

**The gate.** TENSION READ for (reading, coupling, δ, stage): NO VALUE BELOW THE FLOOR at both ε, the E keys RESOLVED at the walls read, and C-0 to C-18 met where they guard. Its sentence: "the tension of the straight ½ line at this stage among continuous fields near it, on the regular form R, to within the floor $`\varphi^{*}_n`$ (printed per number)". For the K0 unit, TENSION READ: NO VALUE BELOW THE FLOOR with its E keys RESOLVED: "the tension of the straight ½ line at this stage on the action at $`K_\lambda = 0`$, among continuous fields near it, the area-preserving family aside (null), to within the numerical floor". **Where it can be reached by the plan-time numbers:** at $`K_\lambda = 0`$, a1 it restates theorem (8) (a control); at $`K_\lambda = 0`$, a2 and a3 it is open (a negative value is expected, § 8); above zero coupling at a1 it is open, with the floors of § 1 row 2 on the row's grids (on L3 and D3 from $`5.7 \times 10^{-4}`$ at number 1 to $`1.2 \times 10^{-2}`$ at number 12, on D2 and L2 four times larger); at a2 and a3 a negative value is expected. A family value of the row's background beyond the floor is computed and, falling with the density, reads SIGN NOT CERTAIN, so it gives NOT RESOLVED, not a false negative value.

| Gate Of M5.68 (A.8) | Here |
| --- | --- |
| (i) at 0, a1 | the theorem (8): a control (C-10, C-5), not a read |
| (i) at 0, a2 and a3 | REOPENED: the K0 unit's word |
| (i) at $\sqrt{10}$, a1 to a3, on the unweighted term | the ε = 0 units, a print: stays closed |
| (ii), every stage | stays closed: action (ii) is not planned |
| new: (1') under A2 and B at 0.0126, 0.051, $\sqrt{10}$ | the gate above |

**What follows a negative value.** Rows KR, sized in § 10, for the subset named in § 6. The kick's number must be one the polar grid holds: numbers up to 11 (11.5) run on G1 and G2; the number 12 runs on G1 alone, marked "one grid", with no pair word. Every other unit with A NEGATIVE VALUE, RESOLVED is listed under "Not computed" with its vector stored. A descent's word is a print on where the line goes; it opens no gate.

### 8. The author's predictions and the drafter's expectations

**Registered by the author:** none for this task. The answer of 2026-12-07 states an expectation ("they are the kind of result the regular form above would make interpretable") about the lattice descents of part b, which is not planned; the answer of 2026-12-09 says "M5.70 as planned." **Nothing is scored.**

**Known before the run** (by construction, not expectations): the family is exactly null at $K_\lambda = 0$; under the unweighted term and A2 the frame's turn at a fixed gap costs nothing from the term at any coupling; B prices it at order $\varepsilon^4$; the energies depend on ε by the sizes of § 1 row 13.

**Registered expectations of the drafter** (marked as such; not scored; written with § 1 and the M5.68 record known):

| # | Expectation | Basis |
| --- | --- | --- |
| X1 | K0 unit at a2 and a3: A NEGATIVE VALUE, RESOLVED at a half-integer number (the pair-to-director entries), about 70 percent | M5.68 amendment 3 § VII (toy values off (10) at a2, $-0.41$) and A.7 (PR0 ends 67 to 92 percent below $E_{\mathrm{PS}}$, still falling): not blind |
| X2 | A2 and B above zero coupling, a2 and a3: A NEGATIVE VALUE, RESOLVED at a half-integer number, about 55 percent | M5.68 A.7: PR ends at $\sqrt{10}$, a2 and a3, 0.04 to 9.6 percent below $E_{\mathrm{PS}}$, still falling |
| X3 | A2 and B above zero coupling, a1: NO VALUE BELOW THE FLOOR, about 45 percent; NOT RESOLVED (a family value beyond the floor on the row's background), about 30 percent | M5.68 A.7: the kicked line at a1 returned on two grids at $\sqrt{10}$; § 1 row 2 |
| X4 | the ε = 0 units at a1: NEGATIVE, FOLLOWS THE CUT at number 1, about 75 percent (a print) | § 3 and M5.68 amendment 2 § III |
| X5 | the exponents $p$ of the energies within 0.2 of the first-order values 1.96 (A2) and 2.04 to 2.07 (B), about 70 percent | § 1 row 13 |

### 9. Questions open to the author

| # | Question | Default |
| --- | --- | --- |
| 1 | Which functional is the regular form: A2 (the weak pair and the remaining pair, each weighted on its gap gradient), B (the full gradient less the volume's filter composed with $`\mathrm{ad}_M^2`$ on the whole tensor), or the volume's sum of squared gradients of $`\mathrm{tr} M^k`$? A term of the eigenvalue fields alone, like A2 and the unweighted term, leaves the turn of the frame at a fixed gap free, so the pattern of the pair's frame outside the core is not fixed by it, as the volume asks of its own replacement ("zero for pure rotations"); B prices that turn at order $`\varepsilon^4`$ and gives the line the exterior energy (19). Which is meant? Reading A over all six pairs keeps half the defect and is not run | A2 and B as two columns |
| 2 | The value of ε | δ/10 and δ/30 |
| 3 | The δ of the rows: at δ = 0.03 and 0.01 the couplings 0.0126 and 0.051 sit at $K_\lambda / (\delta \sqrt{\kappa H})$ = 0.42 to 5.1, not in the regime of the volume's formula $T \sim \pi K_\lambda \delta^2 / \log [K_\lambda / (\delta \sqrt{\kappa H})]$ | 0.03 and 0.01, M5.68's |
| 4 | A registered read for this task | none; nothing scored |
| 5 | Parts b and c of the stub | not in this go; they stay in the stub |

### 10. The run budget

**Units.** A node-evaluation of the one-dimensional or polar energy with its gradient (an L-BFGS iteration counted 1.5, a Newton step 30, as amendment 2 § VIII); a local-Hessian point, one hyper-dual evaluation of the density at one Gauss point for one of the 465 pairs of the 30 local variables; a count, one inertia count over at most 1107 node blocks of at most 10 complex unknowns; a dense block, one integer number and stage of the K0 unit by the complement (at most 4730 complex unknowns).

| Unit | Rows | At Caps | Class Of Record |
| --- | --- | --- | --- |
| E, E0, EC | 544 solves | $(20000 \times 1.5 + 40 \times 30) \times 4502$ per key pair: $3.8 \times 10^{10}$ node-evaluations | M5.68 R1 rows (amendment 2 § VIII), the regular term priced by the timing unit |
| P | 160 solves | $32 \times 3319 \times 31200$: $3.3 \times 10^{9}$ node-evaluations | the same |
| local Hessians | 32 units, five grids | $32 \times 19884 \times 465$: $3.0 \times 10^{8}$ local-Hessian points | new |
| counts | 8000 blocks | one count each on four grids, and where a count is not zero at most 16 values at 40 counts and one inverse iteration each on five grids: at most $3.2 \times 10^{4} + 8000 \times 5 \times 656 = 2.6 \times 10^{7}$ counts at caps | M5.68's direct reader (amendment 1 § III), per node |
| K0 dense blocks | 2 units × 13 numbers × 2 stages × 4 grids | 208 dense blocks | new |
| KR | 14 runs | $(60000 + 1000) \times 1.5 \times (12800 + 14400)$ per unit, 7 units: $1.7 \times 10^{10}$ node-evaluations | M5.68 PR rows at three times their cap |
| controls | | under $2 \times 10^{9}$ node-evaluations and $10^{7}$ local-Hessian points | |
| **all, at caps** | | **$6.1 \times 10^{10}$ node-evaluations, $3.1 \times 10^{8}$ local-Hessian points, at most $2.6 \times 10^{7}$ counts, 208 dense blocks** | |

The count cap is the case of every block of every unit carrying 16 values below its floor; the expected number is far smaller (most blocks count 0 and cost one count per grid), and the projection of the timing unit prices the cap.

**Parallel shape.** One queue, at most 12 single-threaded processes (one thread each), shared by every unit: an HN unit runs its local Hessians when its five backgrounds exist, then its blocks split per grid into processes; a KR run starts when its unit's word exists; E rows fill the other slots, longest first. The critical path is a P background on L3, then its unit's local Hessians and counts, then a KR run on G2. **Memory** by array count: a K0 dense block at most 1.5 GiB; a local Hessian set at most $6636 \times 900$ numbers; every other process the PR class or smaller, under 1 GiB.

**The timing unit** (before any control): 200 iterations of one E row (B, ε = δ/30, $\sqrt{10}$, δ = 0.01, $R$ = 8, 3000 radii) and of its A2 twin; the local Hessians of one unit on D1; 50 counts on L3; one K0 dense block on D3; 200 iterations of a KR run on G2. Wall times and counts only; nothing read; the state discarded. **The projection:** the critical path and the total over 12 slots at caps, the larger of the two. **The trim,** once, before the controls, while the projection passes the cap of the go, the first step still in this order is taken (the sizes above aim well below that cap): (1) the KR runs on G2 (each KR word then reads on G1 alone, marked "one grid", and no pair word is given); (2) the E keys at $R$ = 0.5, 1 and 15; (3) the ε = 0 HN units (a print); (4) every KR run (the words stand alone; listed under "Not computed"); (5) every E, E0, P and HN row at ε = δ/30, δ = 0.01 (at δ = 0.01 the sentences are then given at ε = δ/10 alone, marked "one ε", and TENSION READ there reads "not decided: one ε"). Never trimmed: the controls; at δ = 0.03 every E key at $R$ = 2, 4, 8, 32, 128, 471 and every A2, B and K0 HN unit with its five grids; at δ = 0.01 the same at ε = δ/10 and ε = 0 (energies), and the K0 unit. Every step leaves each remaining unit a word by § 7. A trimmed row reads CUT, "trimmed at launch". If the projection still passes the cap when the list is spent, the go does not start and the plan returns for an amendment. **The wall cap:** 48 hours from the go; a running row is saved and reads CUT; nothing needs a decision mid-run. What does not fit is named for the roadmap's COMPUTE HELP WANTED table.

### 11. What was known, faults, blindspots, consumers, research body, deviations, not computed

**Known when the plan was written.** The stub with the author's answers of 2026-12-07 and 2026-12-09; the volume's passages of § 2; the M5.68 record (the R1 energies at $\sqrt{10}$ and 0; the toy Hessians at $\sqrt{10}$, number 1, growing with the radii; the toy values off (10) at $K_\lambda = 0$, a2 and a3; the PR prints at a2 and a3; the invariance (9) of its amendment 1); the maintainers' scoping probe on a 2 × 2 block; the three audits of this plan. **Not blind:** the E0 rows at $\sqrt{10}$ and the EC rows (M5.68's numbers), the words of the ε = 0 units, the K0 unit at a2 and a3, the readings (written with the author's counterexample known), and the first-order sizes of § 1 row 13. **The plan-time probes** (local, not tracked): the defects of every term at a degenerate pair of the 4 × 4; per-term second variations at the closed form of $K_\lambda = 0$ along localized perturbations, by hyper-dual numbers; the frozen block's per-number Hessian on that closed form, its family's own values on the plan's grids, and the counts against a dense count; the two solvers; the first-order energies and shifts; the rule (21) on model operators and on the pin-only block; the complex local-Hessian assembly against the real one, and the vacuum against the scalar radial problem; the eigen route of B's local Hessian near a degenerate pair; the bounds of § 2 on random fields; the invariance of the quartic and the pin along finite flows. No line was solved at a new coupling or on a regular form, and no Hessian of such a line was read.

**Faults of the earlier plans and the rule here.**

| Fault (Where) | Rule Here |
| --- | --- |
| a read that asked for the lowest values of blocks whose lowest values all belong to a nearly null family, and a split of vectors by weight inside near-degenerate clusters (this plan's third draft) | a count below a floor set by the grid's own error on the family; values only where it is not zero; weights a print |
| a density bar that failed on the plan's own numbers (this plan's third draft) | the bar is the sign of $\mu_\infty$ with its remainder; the plan's own blocks in the calibration set |
| a gate presented as reachable while the plan's own numbers closed it (this plan's second draft) | § 7 says where TENSION READ can be reached, with the floor |
| a sentence table that contradicted the word table (this plan's third draft) | one sentence beside each word |
| a class that excused negative values on a false basis (this plan's second draft) | no class; a vector's weights are prints |
| a Hessian reader whose values were not resolved against a matrix scale near $10^{15}$ (M5.68 A.13) | counts and bisection to each value's own size (C-9, C-18) |
| a control that could not be met as worded (C26 of M5.68; C-15 of the first draft) | every control above met by correct code at plan time or derived, its failing input marked run or derived |
| a resolution rule that cannot tell a value of the cut from a value of the line (this plan's first draft) | the cut read of (21); a calibration set and a different test set (C-13); the limits stated |
| a penalty for a non-local null span whose bias grew with the radii (M5.68 amendment 3 § I) | the family removed by an exact complement in the K0 unit only |
| toy Hessian values at the axis that grew with the radial resolution, read as values (M5.68 amendment 2 § III) | the word NEGATIVE, FOLLOWS THE CUT |
| an eigen-solve inside the weak cluster for a smooth term (this plan's second draft) | the weak cluster's own basis; C-8 (c); the ε = 0 units, which no control pins, a print |
| a regular form checked on a 2 × 2 block only (the scoping probe) | C-2 on the 4 × 4 |
| descents still falling at their caps (M5.68 A.7) | the KR cap tripled and the word STILL FALLING, SLOWING |
| C11 paired one object with another object's known answer (M5.68 review) | every known answer above is computed on the object it guards |
| a Hessian at a point that is not stationary (M5.64 amendment 4) | the backgrounds are CONVERGED by IE's Newton end word on the grid the Hessian uses; $\lVert g \rVert$ printed with every word |
| rows without a compute budget (M5.64 amendment 5) | § 10 |

**Blindspot pass.**

| Family | Risk Here | Fold |
| --- | --- | --- |
| an unvalidated instrument | the local Hessian where the weak gap is near round-off; the count inside a cluster | the weak cluster's own basis, C-8; the count only at $`-\varphi^{*}_n`$, C-18 |
| an artifact read as a result | the inner cut sets a value; a family value of the row beyond the floor | the cut read; the sign test (SIGN NOT CERTAIN) |
| a check that cannot fail | C-17 on the stage mask | stated; C-3 and C-6 carry the solver |
| resolution mistaken for accuracy | a value counted on the finest grids only | (21) needs its sequence and its remainder |
| a diagnostic outside its regime | the floor taken from the K0 unit and used at $K_\lambda \gt 0$ | its factor 10 and the sign test; X3 |
| ε set below the grid | the region $2b \lt \varepsilon$ unresolved | C-14 on each row's background |
| a reading changes the action | B adds the exterior energy (19); A2 leaves the frame's turn free | §§ 1, 7 and question 1; C-7 |

**Consumers.**

| Sub-Result | Reader | Instrument Check It Needs |
| --- | --- | --- |
| E tables with their sentences | the author's paragraph 37 (a floor, then the tension against the radius) and paragraph 29 (the two couplings) | C-1 to C-7, C-17 |
| the words | the author's sentence that the regular form makes a Hessian readable; question 1 | C-0, C-8 to C-15, C-18 |
| KR words | where the line goes when it is not a minimum | C-3, C-4, C-16 |

The record names no scorecard row ([`MODELS.md`](../../../../../MODELS.md)) for part a of M5.68; none is read again after this task unless a TENSION READ is stated. **Research body:** scripts `m5_70_*.py` in [`../scripts/`](../scripts/) (§ 4), data `m5_70_*` in [`../data/`](../data/) (summary JSON tracked, arrays local with a manifest), plots `m5_70_*` in [`../plots/`](../plots/), the findings in `m5_70_findings.md` beside this document.

**Deviations.** None at the plan.

**Not computed.**

| Item | Why |
| --- | --- |
| part b | the costly part of M5.68, most of its arms still falling at their caps; it stays in the stub |
| part c | a separate question from the line's cross-section; it stays in the stub |
| reading A over all six pairs | not twice differentiable at a degenerate pair (§ 1) |
| the volume's trace-moment form | not the weights the answer names; question 1 |
| numbers above 12 (23/2) | the list read; a negative value there is not excluded |
| the family's own form along finite flows | since the quartic and the pin are invariant along the flows, the second derivative of $E$ along a finite flow is $K_\lambda$ times that of the regular term alone; it would not sign the full Hessian (a coupling to the stiff directions of second order in the coupling, not positive): not planned |
| a word for the ε = 0 units | their local Hessian is not pinned by a control: printed only |
| action (ii) | not in the ask of the answer of 2026-12-07 |
| the K0 unit at L3 | the dense complement passes the memory of a process there; its count on L3 is replaced by L2's at equal density |
| KR at δ = 0.01, ε = δ/30, and at stages above the lowest negative one | the budget's subset (§ 6); their vectors are stored |
| a Hessian at walls other than 8 | the wall dependence is read on the energies (and (19)) only |
| perturbations varying along the line; the author's discretization; physical δ | as M5.68 § 11 |
| the Hessian of a descended end (KR) | not planned |

This section changes no sentence above it.

## The author's answer to the five questions (2026-12-10; recorded 2026-12-11)

The author answered the plan post on 2026-12-10 at 19:11 UTC ([discussioncomment-20298170](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20298170); [thread record](m5_32_convo.md); archived verbatim in [`../archive/d186/`](../archive/d186/_INDEX.md)). Evidence, not resolution: nothing of the answer was checked on OpenWave when this section was written. The answer rests on a version of the author's volume (6.0, of 10 December 2026) that was not read on OpenWave at that time. This section records; it changes no rule of the plan above. An amendment, dated before any run, folds the answer into the rows, the controls and the budget.

| # | Question Of § 9 | The Author's Answer | What An Amendment Does With It |
| --- | --- | --- | --- |
| 1 | which functional | "A2 is the intended form. Keep B beside it as a control column. Skip the trace-moment form: it is a hypothesis in the volume and has no fixed coefficients." | A2 becomes the reading of the rows, B a control column; both were already columns of rows E, so no row changes |
| 2 | ε | "ε = δ/10 and δ/30 are fine. Please report the trend toward ε → 0, since that limit is what the form is meant to approach." | the ε read of § 7 (the two sizes against the ε = 0 column and the exponent) is that trend on two points; whether a third, smaller ε is added is settled in the amendment |
| 3 | δ | "δ = 0.03 and 0.01 are fine as numerical rows. If affordable, add δ = 0.003, so that the scaling in δ can be read" | rows at δ = 0.003 are sized against the budget and guarded by the zero-coupling control at that δ before they are promised |
| 4 | a registered read | "Yes, a code-level read, stated before the run" (the table below) | the read is recorded word for word, with the readings OpenWave makes of its terms; the task is no longer without a registered read, and the read is not blind (its part (c) quotes numbers of the plan) |
| 5 | the parts left out | "Next: the Hessian read, under A2 and with the known null families projected out explicitly" | not in this go (§ 0 stands); the read is planned after the energies, under its own audit and go |

**The read the author registered**, "code level, not physics", "At the stated walls (0.5 to 471) and couplings". The author adds: "If (a) or (b) fails, the code or the identities fail, not the physics."

| Part | The Author's Words | What The Plan As Posted Holds | What An Amendment Settles |
| --- | --- | --- | --- |
| (a) | "A2, exterior. The energy difference between the walls at 100 and 471 agrees with the zero-coupling exterior within the grid's own convergence error. No term grows as ln R." | walls at 32, 128 and 471, none at 100; a zero-coupling row (EC) at the wall 8 alone | a wall at 100 on rows E and E0; zero-coupling rows at the walls the read uses; what "the grid's own convergence error" is on a difference of two solves |
| (b) | "B, exterior. The same difference matches πK_λδ²·ε⁴/(δ⁴+ε⁴)·ln(471/100) within 5 %." | control C-7 holds the tail (19) at the largest coupling and ε = δ/10, between the walls 32 and 471, to one percent | the size of the formula against the grids' error on each key, computed before the run: at the small couplings and at ε = δ/30 the formula is a small fraction of the line's energy, so a rule stated before the run says on which keys a match to 5 percent can be read at all |
| (c) | "Size. At ε = δ/10, the excess over the bound shifts from the unweighted term by −2.56 % (A2) and by +2.96 to +2.98 % (B), as your first-order numbers give, within 1 % of that excess." | those numbers are of first order in the coupling, on the closed-form profile of zero coupling, with the wall at 8 (§ 1 row 13); the rows are relaxed solves at couplings up to $`\sqrt{10}`$ | the wall and the rows on which (c) is taken, the reading of the tolerance, and a control in which the code's functional on the closed form returns the first-order numbers themselves |

**The reasons the author gives** (the author's, with the author's grades; none tested on OpenWave):

| Point | The Author's Words |
| --- | --- |
| why A2 (graded as derived, given the reading of 6.0) | with the field written as an oriented frame, the curl of the connection on the minor plane is "the topological 2-form"; in 6.0 that connection "is the electromagnetic potential. It carries no stiffness of its own."; a term that prices a pure turn of the minor pair's frame gives it one: "Along a line it costs a logarithm per unit length, which is exactly the exterior term of B"; "So A2 is the reading, and B measures what a non-free turn would cost." |
| small δ (graded a hypothesis) | "In 6.0 the vacuum minor gap is zero."; δ is read "not as a vacuum number but as a field" that "switches on inside cores and wherever the frame is distorted"; "So your rows at δ = 0.03 and 0.01 test the code and the form, and the physics is in the trend as δ falls." |
| what the exterior rows check | the rows under A2 are called "a direct check" of one half of the reading of the minor-axis lines in 6.0: no tension from the frame's turn |
| M5.69 | "The measured overlap stays recorded as your reading, as you wrote. Nothing in 6.0 changes it." |

**The author's suggestion for the Hessian read.** "Audits 3 and 4 failed because the near-zero cluster is a known null space, not noise. Under A2 two families are exactly flat": the area-preserving maps of the cross-section and "The frame's turn at fixed gap outside the core". The steps proposed: build both families analytically on the background, per angular number; "Remove their span from each m-block with an exact projector before the eigen-solve"; "Count values below the floor only on the complement", with an absolute floor "set by the grid error measured on the projected null modes themselves".

**A note of OpenWave's on the first family** (algebra, written with the answer; not audited, no run). What was checked at plan time (C-0) is that the quartic and the pin do not change along an area-preserving map. The eigenvalue-gradient term is not covered by that check, under any reading. The shear $`(x, y) \to (x + a \sin y, \ y)`$ preserves area, and for a field $`f`$ that depends on the radius alone

```math
\int \lvert \nabla \tilde f \rvert^2 = \int \lvert \nabla f \rvert^2 + a^2 \int \cos^2 y \ (\partial_x f)^2 , \qquad \tilde f(x, y) = f(x - a \sin y, \ y)
```

(the cross term vanishes by the parity of $`f`$ in $`x`$). Every term of A2 is of this kind on the symmetric line, where the eigenvalues depend on the radius alone: the gradient of a pair's sum, and the weighted gradient of a pair's gap, which is the gradient of a function of the gap. So above zero coupling this member of the family costs energy at second order in $`a`$, in proportion to the coupling: the family is flat at $`K_\lambda = 0`$, and above it at least this member is lifted, not null. A projector that removes a span which is not null can hide a negative value of the full form (the lowest value on a complement is never below the lowest value of the whole). A plan of the read therefore checks, before any projector is used, which of the two families is null on each row's background, and for a span that is only nearly null uses a count that stays exact, such as a count on the span added to a count on its Schur complement.

**What follows.** An amendment of this plan, written and audited before any run; then the user's go for the energy rows; then the results, with the registered read, on the thread. The Hessian read is planned after that, with the functional now fixed.

## The author's answer to the two questions of the amendment post (2026-12-11)

The author answered the post on [amendment 1](m5_70_amendment_1.md) on 2026-12-11 at 15:04 UTC ([discussioncomment-20320610](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20320610); [thread record](m5_32_convo.md); archived verbatim in [`../archive/d186/`](../archive/d186/_INDEX.md)). Evidence, not resolution: nothing of the answer was checked on OpenWave when this section was written. The answer opens: "The amendment and the scoring of my read are fair, and I have no objection before the run. It is right to note that the read is not blind." It asks nothing. This section records; § IX of the amendment holds the one print it adds.

| # | Question Of The Post | The Author's Answer | What Follows |
| --- | --- | --- | --- |
| 1 | after version 6.1, do the rows of the amendment remain the ask, or do they wait for the parent card's action | "Run the rows as amended. The M5.68 action with δ = 0.03, 0.01 and 0.003, and A2 with B as the control, is still what I want. Waiting for the parent card would not give this test" | the rows run as amended, on the user's go; no row, control or word changes |
| 2 | the area-preserving family, counted and not projected above zero coupling | "Hessian read: agreed, count rather than project."; "My earlier projector suggestion is withdrawn." | an input of the plan of the Hessian read, which is not in this go (§ 0 stands) |

**The author's reasons on the first question** (the author's; none tested on OpenWave):

| Point | The Author's Words |
| --- | --- |
| why the parent card gives no such test | on the card of 6.1 the minor pair is exactly degenerate: "Its lines are tensionless by construction, so there is no line energy to read there." |
| the three δ | "Your three δ values are the controlled approach to that card. If the A2 differences X_A2 shrink toward zero as δ → 0 at fixed ε/δ, that is the continuity check 6.1 needs." |
| A2 after 6.1 | "A2 still stands after 6.1, although light is now an independent field. With a degenerate pair, a turn inside the pair is the zero-weight plane by symmetry (one zero plane out of six). A2 is the reading that keeps that turn null and weights the gap gradient." |
| how the result is quoted | "I'll quote the result as on the M5.68 action, not as the parent card's." |
| the runs on the parent card | they "can come later, each with its own plan." |
| part (c) at the largest coupling | "I agree a miss is likely. If it misses, that only says first order does not describe the relaxed line at that coupling, and the closed-form control separates that from a code error. Printing rather than scoring δ = 0.003 is right." |

**The sentence on the three δ, as OpenWave reads it.** It is an expectation of the author stated before the run, on quantities the rows already hold: the difference of part (a) of the registered read, at the three δ, at each of the two ratios of ε to δ and each coupling. It is not a fourth part of the registered read and carries no word. Part (a) expects that difference inside the grids' error at every δ; where that holds, the print shows a zero within the error at each δ and no trend can be fitted, which is what the grids can say about continuity. § IX of the amendment names the print. If the trim of the amendment removes δ = 0.003, the print stands on two δ and says so.

**The author's words on the Hessian read** (an input of its plan; nothing of it is designed here):

| Point | The Author's Words |
| --- | --- |
| the identity for the shear | "Your shear formula holds." |
| the family above zero coupling | "So above zero coupling the area-preserving family is lifted at order a²K_λ at every angular number above 0." |
| why not a projector | "Projecting out a span that is not null can only raise the lowest value on the complement, so it could hide a negative mode." |
| what is removed and what is counted | "Please remove only the exactly null directions (angular number 0, and the frame's turn at fixed gap), then count on the rest and on its Schur complement. My earlier projector suggestion is withdrawn." |

**What follows.** The user's go for the energy rows of the amendment; then the results, with the registered read, on the thread. The Hessian read is planned after that, under its own audit and go, with the faults listed in § 0 still open. The three runs on the parent card have no plan.

## TASK REVIEW (2026-12-11; the energy rows; approved the same day)

**Task Duration:** 01:59 (from the go to the review, both on 2026-12-11; one go)
**Usage Cap Triggered:** NO

**Results.** The record is the read with control C-6 not met (its first try); the read after the instrument was guarded is a supplementary read outside the plan's written rules ([findings](m5_70_findings.md) § 1). The maintainers ruled this at the review.

| Read | Status |
| --- | --- |
| 954 solves, nothing trimmed: 893 CONVERGED, 60 NOT CONVERGED (all under A2, 53 at √10), 1 stopped on an error of the instrument at their first run | ✅ measured |
| Part (a) of the author's registered read, A2 exterior: PARTLY READ, 11 AGREES, 7 NOT READ (each holds an A2 solve NOT CONVERGED); no key fails; the same in both reads | ✅ by the frozen rule; ⚠️ not blind |
| Part (b), B exterior: MET, 9 MATCHES at ε = δ/10 (the formula within about 0.1 percent against a window of 5 percent), 9 NOT READABLE ON THESE GRIDS at ε = δ/30; the same in both reads | ✅ by the frozen rule; ⚠️ not blind |
| Part (c), the size: NOT MET. The record: 6 OUTSIDE ONE POINT (all at the wall 100), 5 WITHIN ONE POINT, 109 NOT READ. The supplementary read: 47, 57 and 16 | ✅ by the frozen rule; ⚠️ not blind |
| The trend toward ε = 0: exponents near 2 for both readings; in the record at δ = 0.003 alone, in the supplementary read at the three δ | ✅ measured, a print |
| The print of amendment § IX: a zero within the grids' error wherever it reads; one line reads at the three δ | ✅ measured, a print |
| Every control met with its failing input shown, except C-6 at its first try | ✅ measured |
| A recomputation of every table from the end files, with an independent functional on the 954 stored profiles: no mismatch | ✅ measured |

**Issues / blockers.** (1) Unvalidated instrument: one solve of the unweighted term stopped on a division that underflowed where the weak gap vanished at a trial point; no control and no self-test had exercised that corner, and that one end left C-6 not met, which withheld 54 keys of the unweighted column and with them most of part (c) and the ε reads at δ = 0.03 and 0.01. (2) 60 solves under A2 ended NOT CONVERGED, 59 of them at the descent's cap of 20000 iterations: A2 at √10 is not resolved at most walls. (3) The second try of C-6 was ruled by the maintainers on a rule that the plan does not contain; an audit of the record found this, and the first read was made the record. (4) No copy of the report script from before the rows was kept, so that its rules did not change after the rows rests on the run's log and on the check that the stored words are rebuilt exactly from the stored ends.

**Deviations from plan.** The supplementary read (the guard, one solve run again, an identity check on the other 179 solves of the unweighted term, all identical bit for bit). Controls C-5 (extended) and C-20 evaluated per δ, readings of the maintainers; for C-20 the pooled reading was the stricter one. Two failing inputs did not fail in the way the plan says (C-0's pin moved the other way; C-17's was read from ends that did not converge), and C-20's cannot fail by construction. A margin held back in the projection, which trimmed nothing. The full list is § 10 of the findings.

**Action needed.** The results go to the author in one post on the thread, with both reads and the order of events. The Hessian read under A2 follows in the author's order, with only the exactly null directions removed and the rest counted (the author's answer of 2026-12-11), under its own plan, audit and go; the faults of § 0 stay open until that plan answers them. The lattice descents, the census and the three runs on the parent card of version 6.1 have no plan. No cell of the scorecard moves: the read is at code level by the author's word.

**Scope.** This licenses the energies of the symmetric continuous-core line on the action of M5.68 with δ fixed, on OpenWave's code, and the words of the author's registered read as scored by amendment 1, not blind. It says nothing on whether any line is a minimum, nothing on physical δ or on the parent card of version 6.1, and A2 at √10 is not resolved at most walls.

**Findings.** Wherever the grids read it, the author's form A2 adds no term growing as the logarithm of the wall to the line's exterior, and the control form B carries the logarithm of the author's formula at ε = δ/10. The first-order sizes hold for A2 at the two smaller couplings and fail for B from 0.051 up: first order does not describe the relaxed line there. One solve stopped on a fault of the instrument, so most of part (c) is read only in a supplementary read made after the fact.

**Research docs created / updated.** [`m5_70_findings.md`](m5_70_findings.md) (the record); the scripts [`m5_70_regular.py`](../scripts/m5_70_regular.py), [`m5_70_radial.py`](../scripts/m5_70_radial.py), [`m5_70_report.py`](../scripts/m5_70_report.py); data [`m5_70_summary.json`](../data/m5_70_summary.json); the plots `../plots/m5_70_*.png` (seven; the profiles and part (c) first); the [roadmap](../m5_roadmap.md) row and its change-log entry; one instrument and two anti-recipes in the [canonical registry](../m5_theory_canonical.md) (§§ 5.4 and 6).

## The author's answer to the results of the energy rows (2026-12-12; recorded 2026-12-13)

The author answered the results post on 2026-12-12 at 09:48 UTC ([discussioncomment-20337165](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20337165); [thread record](m5_32_convo.md); archived verbatim in [`../archive/d186/`](../archive/d186/_INDEX.md)). Evidence, not resolution: apart from the arithmetic named below, nothing of the answer was checked on OpenWave when this section was written. The answer asks nothing. This section records; it changes no word of the [findings](m5_70_findings.md) and designs nothing of the Hessian read.

| # | Question Of The Post | The Author's Answer | What Follows |
| --- | --- | --- | --- |
| 1 | should the first reading at the largest coupling be pursued before the Hessian read | "A2 at √10: not pursued."; "The default is right. √10 is far above the hydrogen ceiling, and the two couplings under it carry what we need. Please plan the Hessian read at 0.0126 and 0.051." | not pursued; the 60 solves that did not converge stay on record as they ended; the Hessian read is planned at the two couplings under the ceiling |
| 2 | should the supplementary read of part (c) be quoted at all | "Quote both, each under its name."; "Score the record (the wall 100) and show the supplementary read beside it as supplementary."; the guard "was made after the rows, so it should not change a word of the record." | the findings already show both, each under its name; nothing changes |

**How the author quotes the registered read** (the author's words):

| Part | The Author's Words |
| --- | --- |
| (a) | "Under A2 no exterior logarithm appears above about 4 × 10⁻⁷ of πK_λδ² at any key that reads, and the residue has the factor-4 pattern of quadrature error."; "We will quote (a) as PARTLY READ and (b) as MET." |
| (b) | "Under B the coefficient of ln R matches the closed form to 0.1 % at ε = δ/10 for all three δ and couplings. The keys at δ/30 are rightly unread, as the amendment said in advance." |
| (a) and (b) together | "So the two weightings differ in the exterior exactly as intended: A2 removes the exterior logarithm, and B keeps the logarithm we computed." |
| (c) | "We accept the prescribed sentence: the first-order numbers do not describe the relaxed line at the listed keys." |
| (c), the control reading | "its shift grows with the wall, so only its wall-8 numbers are comparable with the registered ones." |

**The author's arithmetic on part (c), and what OpenWave checked of it.** The author fits the four shifts of the first reading that the record holds at the wall 100 against the coupling in units of $`\delta \sqrt{\kappa H}`$ (0.42, 1.26, 1.7 and 5.1): "s = −2.539 − 0.0738 x, with residuals ≤ 0.013 points."; "At x = 17 it gives −3.79, against −3.30 printed, so the drift saturates above x ≈ 5."; "The first-order table is thus the x → 0 limit of A2 (−2.54 against our −2.56). The miss at larger couplings is a second-order term of roughly −0.074 points per unit of K_λ/(δ√(κH))." A least-squares line through the four values of the findings rounded to three decimals (§ 7.1: −2.557, −2.636, −2.677, −2.911) gives the same slope and intercept, residuals up to 0.013, −2.849 at 4.2 and −3.794 at 17: the arithmetic is reproduced. What it rests on, as OpenWave reads it: four points that mix two values of δ, so a dependence on that ratio alone is not separated from separate dependences on the coupling and on δ; the two values at δ = 0.003 it is compared with are prints at the wall 8, not scored; and the one value of the first reading at the largest coupling (−4.002 at a ratio of 105, where the line would give −10.3) lies on the saturated side. No plan of OpenWave registered this fit before the run; it is the author's reading of the table, not a part of the registered read.

**The author's words on the Hessian read** (inputs of its plan; nothing of it is designed here):

| Point | The Author's Words |
| --- | --- |
| the couplings | "Please plan the Hessian read at 0.0126 and 0.051." |
| a rule for faults found after the rows | "For the Hessian plan, a written rule for code faults found after the rows would settle this in advance (stop, guard, rerun only the stopped solves, report both)." |
| the first readout | "the count of exactly null directions, against the symmetries we expect (translations, rotations and the internal rotations the action keeps);" |
| the second readout | "the lowest few remaining eigenvalues and their eigenvectors' content (exterior or core, radial or twist);" |
| the third readout | "whether the lowest eigenvalue's dependence on the wall separates a core mode from an exterior one." |
| what the values would say | "A negative eigenvalue at either coupling would answer whether the line is a minimum. If all are positive, the smallest gives the stiffness of the softest direction, which we would compare with the drift slope above." |

**Notes of OpenWave on these inputs** (written with the record; not audited, no run).

| # | Note |
| --- | --- |
| 1 | The instruments of M5.68 and of this task hold the field at the wall. A held wall breaks the translations of the line and the constant rotation of the whole frame (§ 4 above lists that rotation as "a positive value set by the wall"), so on these instruments those symmetries need not give exact zeros (not computed). A plan of the read says, per symmetry, whether what is expected is an exact zero or a value that follows the wall; the third readout is where that shows |
| 2 | The answer of 2026-12-11 named what is removed ("angular number 0, and the frame's turn at fixed gap"); this answer names the symmetries a count is compared with. The two lists are not the same list. A plan of the read keeps them apart: what is removed before the count, and what the count of zeros is expected to be |
| 3 | The values asked for (the lowest few, with their vectors) are more than the count that the maintainers' ruling of 2026-12-10 left in the read, and several of the faults of § 0 concern values near zero on graded grids. A plan of the read states what a printed value near zero can and cannot say on its grids before any value is promised |
| 4 | The comparison of the smallest positive value with the slope of the fit above is the author's. No rule for it exists on OpenWave; a plan either states one before the run or prints the value without a word |

**The notice of the same day, and what version 6.2 prints on this task.** At 19:11 UTC the author announced version 6.2 of the volume with three companion papers and named three tests ([thread record](m5_32_convo.md)). The notice does not name this task; the volume does, in two places (filed in the [citations](../../theory/_CITATIONS.md) on 2026-12-13 and read as text; evidence, not resolution; none of its code was run; the companion papers were not read). (1) Of the line of the minor pair on the parent card it says that its energy "vanishes quadratically with the split" and that a comparison with this task "needs their split convention". (2) It quotes three line energies in OpenWave's convention, "relaxed A2", at δ = 0.03, 0.01 and 0.003, with the sentence that "every computed line energy falls toward zero with the split" and that the first reading has no logarithmic tail and the control reading a computable one. The three numbers agree to their printed digits with the rows of the [findings](m5_70_findings.md) at the coupling 0.0126 and ε = δ/10; between neighboring values of δ those energies fall with the local exponents 2.67 and 2.47 (§ 8.2 of the findings), on the action of M5.68 at a fixed coupling, which is not the parent card. The volume's paragraphs on the eigenvalue-gradient term and on the regular gap filter read word for word as in version 6.1, so the regular form of this task is still OpenWave's reading, confirmed by the author on the thread and printed in no version. The three tests of the notice have no plan.

**What follows.** A plan of the Hessian read under the first reading at the two couplings, written to answer the faults listed in § 0, audited in fresh contexts, put on the thread, and run only on the user's go.

## The plan of the Hessian read (2026-12-13)

The plan is [amendment 2](m5_70_amendment_2.md), staged before any run: counts of the values of the second variation below the rungs of a fixed ladder, by the inertia of the shifted matrix, on five radial grids, under the first reading at the two couplings under the ceiling. It answers the faults of § 0 in one table and governs where it differs from § 4 above. It was audited three times in fresh contexts and then read once more by a narrow check; its § I states what each found.

| Where The Plan Departs From The Author's Ask Or From The Energy Rows | Why (The Plan's Section) |
| --- | --- |
| nothing is removed before the count | on the discrete functional no direction of the free space is null at every order, and the count of a whole block equals the count on any span plus the count on its Schur complement (§ IV) |
| the second variation is read on the functional with the pin at the Gauss points | the form of the energy rows, extended off the sector, fails the known answer at zero coupling; the two forms are equal on the sector (§ IV) |
| the backgrounds are the stored ends continued in memory to a strict end test, not the ends as stored | the rows' bar of stationarity is too loose for the twist block, and on several ends the first node sits at the seed (§ IV, § XII) |
| every completed item is run again after a code fault, as an identity check | the author wrote "rerun only the stopped solves"; the rule is otherwise the author's (§ X) |

**What follows.** The plan's post on the thread with its questions ([thread record](m5_32_convo.md)); the author's answer; the user's go.

## The author's answer to the plan's questions (2026-12-13)

The author answered the post that carried the plan on 2026-12-13 at 19:23 UTC ([discussioncomment-20371335](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20371335); [thread record](m5_32_convo.md); archived verbatim in [`../archive/d186/`](../archive/d186/_INDEX.md)). The answer asks nothing. This section records what bears on this task; it changes no rule of [amendment 2](m5_70_amendment_2.md), whose defaults the answer confirms.

| # | Question Of The Post | The Author's Answer | What Follows |
| --- | --- | --- | --- |
| 4 | is a count of the values inside a narrow band around zero, per angular number, what the symmetries are compared with | "Yes: a count of values in a narrow band around zero, per angular number, as a print." | readout 1 of amendment 2 stands as written: a print, no word |
| 5 | does the author register a read before the run | "No registration needed. Nothing is scored." | nothing is scored |
| 6 | δ and ε of the read; the norm in which a stiffness is meant | "As planned, with ε = δ/30 and δ = 0.003 as added columns. For the stiffness, use the norm of your energy rows, per unit length, printed beside the slope, no word." | the units and the trim order stand; the smallest positive value is printed beside the slope with no word |

**The norm, as OpenWave reads it** (written before the run). The energy rows are per unit length of the line, in the units where κ = H = 1. The metric of amendment 2, the area weight of the cross-section with the weight of each entry, is the norm of a perturbation uniform along the line per unit length in those units. So the value is printed in that metric, which is the plan's own; no rule changes, and no word is attached to the comparison.

**On the departures of the plan** the answer says nothing; the post stated them with their reasons, and the read runs with them as planned.

**What follows.** The user's go for the Hessian read. By the same answer the next runs after this task go to the question of the medium under the field, and the tasks queued behind this one are held; that route's tasks are opened in the roadmap by a later landing. The go was given on 2026-12-13, and the route was filed the same day as the series [M5.71](m5_71_task_details.md).

## The Hessian read (2026-12-13): run under amendment 2

The read ran on 2026-12-13 under [amendment 2](m5_70_amendment_2.md), with the author's answers of the section above beside it. Its record is [`m5_70_hessian_findings.md`](m5_70_hessian_findings.md), with the summary [`m5_70_hessian_summary.json`](../data/m5_70_hessian_summary.json) and the scripts [`m5_70_hessian.py`](../scripts/m5_70_hessian.py) and [`m5_70_hessian_report.py`](../scripts/m5_70_hessian_report.py).

| Point | What The Findings State |
| --- | --- |
| the record | every one of the 338 units reads NOT READ: control C-21 was not met in its value-accuracy part (four grid entries on the two known-answer operators with values of order $`10^{-5}`$), and by the plan's § VII a control not met gives no read from what it guards |
| the supplementary read | a second read under its own name, defined and frozen in the scripts before any unit ran, with two stated exceptions; the plan grants it no standing and it is not the record. It reads no value below $`-10^{-6}`$ at the numbers 0 to 12 and at ½ at every coupled key, and NEGATIVE at the half-integer numbers 3/2 to 23/2 at every coupled key |
| the run | 39 new solves converged; all 97 backgrounds were continued and met the stationarity control; no code fault; nothing trimmed |
| the author's readouts | printed under the supplementary read; the smallest positive value was not resolved (it lies inside the band), so the comparison with the slope is not answered |

## TASK REVIEW (2026-12-13; the Hessian read; approved the same day)

**Task Duration:** 03:09 (from the go to the review, both on 2026-12-13; one go)
**Usage Cap Triggered:** NO

**Results.** The record is the plan's, applied as written: with control C-21 not met in its value-accuracy part, every unit reads NOT READ. A supplementary read stands beside it under its own name; the plan grants it no standing ([findings](m5_70_hessian_findings.md) § 2). The maintainers decided this before any unit ran.

| Read | Status |
| --- | --- |
| 136 items, nothing trimmed, no code fault: 39 new solves CONVERGED; 97 backgrounds continued, the stationarity control met on each | ✅ measured |
| The record: 338 of 338 units NOT READ (C-21: 1.1e-9 to 2.0e-9 against a bar of 5e-10 on four grid entries of the two operators with values of order $`10^{-5}`$) | ✅ by the frozen rule |
| The supplementary read, numbers 0 to 12 and ½: NO VALUE BELOW $`-10^{-6}`$ at every coupled key | 🔶 a supplementary read, not the record |
| The supplementary read, ν = 3/2 to 23/2: NEGATIVE at every coupled key (110 units), the same counts in one bracket on the five grids, DOES NOT FOLLOW THE WALL; the lowest vectors in the pair-to-time and pair-to-director entries, in the core | 🔶 a supplementary read, not the record; no known answer at half-integer numbers |
| Zero coupling at half-integer numbers: the same pattern, printed only | ⚠️ a print, no word by the plan |
| The author's comparison of a smallest positive value with the slope: not answered (the value lies inside the band and was not resolved) | ❌ not computed |

**Issues / blockers.**

| Issue | Family |
| --- | --- |
| C-21's value-accuracy bar was set at plan time from values of $`10^{-3}`$ and larger; it was not met on values of order $`10^{-5}`$, and the frozen rule withheld every word | resolution mistaken for accuracy |
| C-22's known answer for one operator was the whole-plane value, not the value on the disk the grids discretize | unvalidated instrument |
| C-25 (d)'s derived failing input is the same function: the control was not shown able to fail | unfalsifiable check |
| C-25 (d) was met at the one (δ, ε) pair it was read at; at four other pairs the units use the same quantity lies above its bar, by the exact function's own dependence on the half-gap | artifact read as result |
| The assembly at half-integer numbers was validated on a background with a half-gap of order one, not inside the core where the NEGATIVE vectors lie | unvalidated instrument |

**Deviations from plan.** Listed in full in the [findings](m5_70_hessian_findings.md) § 9 (15 deviations, 31 readings). The main ones: the supplementary read and a disk-referenced judgment of the numbering were added after the first tries of the controls were known and before any unit ran; a supplementary accuracy check of the local Hessian was added before any control ran, with a stricter rule; one control got a second try after a defect of its own reference evaluation was fixed, its bar and steps unchanged; the scripts were frozen and hashed before the timing unit and the controls; the run's files carry a stricter string than the plan's for the readouts of a unit that is not read.

**Action needed.** One results post on the thread. A kicked relaxation along a NEGATIVE vector would test the supplementary read's word; it needs its own plan and has none. The faults of the plan's controls named above are for any later read of this kind.

**Scope**: the second variation of the discrete functional among perturbations uniform along the line, at the numbers 0 to 12 and ½ to 23/2, on five radial grids at the wall 8; the record gives no word, the supplementary read gives its words under two stated exceptions; neither gives a statement on bending or helical modes, on the continuum operator outside the brackets, or on a smallest positive value.

**Findings.** Under the frozen plan the Hessian read gives no word, because one control's accuracy clause was not met. A supplementary read of the same end files finds no negative value at the integer numbers and at ½, and finds the symmetric line not a minimum of the discretized functional against half-integer tilts of the pair plane toward the time axis and toward the director, at every coupled key.

**Research docs created / updated.** [`m5_70_hessian_findings.md`](m5_70_hessian_findings.md); [`m5_70_hessian_summary.json`](../data/m5_70_hessian_summary.json); [`m5_70_hessian.py`](../scripts/m5_70_hessian.py), [`m5_70_hessian_report.py`](../scripts/m5_70_hessian_report.py); the figures [`m5_70_h_words.png`](../plots/m5_70_h_words.png), [`m5_70_h_counts.png`](../plots/m5_70_h_counts.png), [`m5_70_h_lowest.png`](../plots/m5_70_h_lowest.png), [`m5_70_h_backgrounds.png`](../plots/m5_70_h_backgrounds.png); this page; the [roadmap](../m5_roadmap.md).

## The author's answer to the results of the Hessian read (2026-12-14 UTC)

The author answered the results post nine minutes after it ([discussioncomment-20375900](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20375900); [thread record](m5_32_convo.md); archived verbatim in [`../archive/d186/`](../archive/d186/_INDEX.md)). Evidence, not resolution. It changes nothing of the record of this task, which is closed.

| # | Question Of The Post | The Author's Answer | What Follows |
| --- | --- | --- | --- |
| 1 | the two reads side by side, or a rerun under corrected controls | "Side by side, no rerun. The record stays NOT READ; the supplementary read is a print with its two stated exceptions." | no rerun; the supplementary read is cited as a print |
| 2 | a kicked relaxation along the lowest vector at 3/2 | "Not yet a kick. First the two checks below; they need no new solve. If the negative values survive both, then yes, a kicked relaxation at 3/2 under its own plan." | the two checks are filed as [M5.73](m5_73_task_details.md); no kicked relaxation is planned before it is reviewed |
| 3 | the map of the review's δ to M5's δ | the review's δ is the difference of the two minor eigenvalues in units of the long-axis order, so it is 3δ/(2 − δ) of M5's for the spatial block read linearly; "This is my reading (H), not a derived statement." | recorded on the page of [M5.71.1](m5_71_1_task_details.md) |

On the negative values of the supplementary read the author wrote: "I cannot tell from here whether they are a property of the field or of the discrete problem, and I would not put a word on them yet." The three cautions and the question that go with it (a known answer at half-integer numbers at the axis; the kinetic norm of each negative vector; the trend with the number at zero coupling; which components the half-integer block takes as sign-changing) are quoted in the thread record and are the subject of [M5.73](m5_73_task_details.md).

