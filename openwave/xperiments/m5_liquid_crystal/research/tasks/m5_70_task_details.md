# M5.70: the open reads of M5.68 (a Hessian of the ½ line's cross-section, its relaxations to convergence, the census on one wall again)

> Opened 2026-12-06 when [M5.68](m5_68_task_details.md) was closed with no tension stated ([findings](m5_68_findings.md)). Roadmap row: [M5 roadmap](../m5_roadmap.md). Thread record: [`m5_32_convo.md`](m5_32_convo.md).

**Status: a stub.** No plan was written when this document was opened; nothing runs before a plan, its audit and the user's go. Nothing here is sized against the compute budget: a plan sizes its rows first, and rows beyond one go of 48 hours are named for the roadmap's COMPUTE HELP WANTED table.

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

In the answer of 2026-12-09 that closed the question of [M5.69](m5_69_task_details.md) ([discussioncomment-20269349](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20269349); [thread record](m5_32_convo.md)) the author wrote "M5.70 as planned." This task is therefore next in the author's order; it is still a stub, and nothing runs before a plan, its audit and the user's go.

The volume the author's Zenodo record held on 2026-12-10 (version 5.9 of 9 December 2026, volume 1, filed in the [citations](../../theory/_CITATIONS.md); none of its code was run) was searched for the regular form named in the answer of 2026-12-07. Evidence, not resolution: nothing of it was checked on OpenWave when this section was written.

| Passage Of The Volume | What It Prints | What It Leaves Open For A Plan |
| --- | --- | --- |
| the paragraph on the projector sector, dated 7 December there | "a regular gap filter" on the gradient of the tensor, with the square of the commutator with the tensor as its operator, "of weights ∆4 /(∆4 + ϵ4 ), harmless for ϵ well below the vacuum minor gap" (the weights of the answer of 2026-12-07, as the text extraction prints them) | the filter weights the part of the gradient that turns the frame, pair by pair; the volume does not write it as a replacement of the sum of the squared eigenvalue gradients, and fixes no value of ε |
| the paragraph on the eigenvalue gradient | the term "is not twice differentiable where the weak pair is degenerate", with a rotating split as the counterexample, and "A smooth replacement built from M alone", a sum of squared gradients of trace moments, marked there as a hypothesis | a second candidate, different from the weights of the answer of 2026-12-07 |

So the author's documents do not fix the functional for the rows of this task: which expression each weight multiplies, what the form reads at a degenerate pair, and the value of ε. A plan writes its reading as equations, shows on the author's counterexample that the form has a second variation at a degenerate pair, and puts the reading to the author with a default before any row.
