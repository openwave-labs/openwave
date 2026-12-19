# M5.77: the kick at 3/2 with the plain gradient term added

> Opened 2026-12-18 as a stub, on two answers of the author on discussion #186: the task was named on 2026-12-16 ([discussioncomment-20462443](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20462443)) and its terms were given on 2026-12-18 ([discussioncomment-20504117](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20504117)). Roadmap row: [`m5_roadmap.md`](../m5_roadmap.md). Thread record: [`m5_32_convo.md`](m5_32_convo.md). The run it follows: [M5.75](m5_75_task_details.md).

**Status: a stub; since 2026-12-19 it holds two parts, the continuation of M5.75's descents and the kick with the plain gradient term (the section of that date).** The author named the task for one outcome of M5.75: "If M5.75 confirms this, the natural next task is the same kick with the plain term ½ tr(∂Q)² added, the term that M5.71.3 finds REPRODUCES." No plan was written when this document was opened; nothing runs before the result of M5.75, a plan, its audit and the user's go. The author's statements below are evidence, not resolution; the grades S and H are the author's own (derived or computed, a hypothesis).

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

## Gate

The result of [M5.75](m5_75_task_details.md), read against the author's condition; a plan, its audit, the user's go. If M5.75 does not read as the author expected, the task is put to the author again before any plan.
