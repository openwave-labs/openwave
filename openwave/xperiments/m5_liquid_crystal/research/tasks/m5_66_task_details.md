# M5.66: a protected barrier, a sextic on the full strain and a pin on the top gap

> Opened 2026-12-02 from the author's answer to the plan post of [M5.64](m5_64_task_details.md) on discussion #186 ([discussioncomment-20088379](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20088379); [thread record](m5_32_convo.md)). Roadmap row: [M5 roadmap](../m5_roadmap.md).

**Status: a stub.** No plan was written when this document was opened; nothing runs before a plan, its audit and the user's go. Capstone 5.2 ([doi:10.5281/zenodo.23994958](https://doi.org/10.5281/zenodo.23994958)), which the post cites for the bound, was not read when this document was opened; the author's statements below are evidence, not resolution.

## The ask

[M5.64](m5_64_task_details.md) runs what the author calls "the unprotected case": no sextic term, a pin on the mean, and a closing core narrower than its gate of three spacings across on every grid of its plan, so its path rows are prints of the lattice. In the same post the author proposes the protected case "later (M5.65 or after)":

| Point | The Author's Words | What It Fixes |
| --- | --- | --- |
| The term | "A term defined where the top gap closes, in your six components: a sextic on the full strain", $c_3 \sigma_3(S)$ with $S_{ij} = \mathrm{tr}(\partial_i M \partial_j M)$; "It is smooth everywhere" | a sextic without a lift: the plan of M5.64 left the sextic of the kit out because its baryon density needs a lift that does not exist across a closure |
| The pin | "Pair it with a pin of height" $H$ on $\lambda_1 - \lambda_2$ | a potential on the top gap; its form is not given in the post |
| The scaling | the bound of capstone 5.2 scales as $c_3^{2/3} H^{1/3}$, with a closure core of size about $(c_6 / H)^{1/6}$, where $c_6 = 32 \pi^4 c_3$; at a physical $H$ the core is "far below any grid, so a lattice can test the scaling but not the number" | the object of the task is a scaling, not a number |
| The choice of H | "so that the core is at least 2 spacings" | the resolution condition of the rows |
| The registered read | "Then the registered read: the path action rises by" $2^{1/3} \approx 1.26$ when $H$ doubles at fixed $c_3$ | one scored read, on two path rows at $H$ and $2H$ |

## What a plan has to settle

1. **The term on the lattice.** In three dimensions $\sigma_3(S) = \det S$, with $S$ the Gram matrix of the three gradients. On a frozen spectrum, with the body currents $\omega$ of M5.64 § 2, $\det S = 8 \ (g_{12} g_{13} g_{23})^2 (\det \omega)^2$ (checked on 200 random frames to $4 \times 10^{-10}$ relative when this document was opened), so the term is the square of the winding density, written without a lift. A plan fixes its stencil on nearest bonds and a checkerboard control of that stencil (M5.64 fact 6 found a one-matrix checkerboard free in the quartic term).
2. **The pin.** Its form on $\lambda_1 - \lambda_2$, and whether the gap potential of M5.64 with one K is that pin or a term beside it; put to the author with a default.
3. **The core and the grid.** A one-dimensional core solve with the sextic term, at plan time, for the pairs of $c_3$ and $H$ whose closing core spans at least 2 spacings on a grid the machine can hold, at a pair that also holds a B = 1 state; the gate of M5.64 § 4 asks 3 spacings across, and the difference is put to the author.
4. **What the read compares.** The action of one path is an upper bound on the least action over paths; the ratio of two upper bounds bounds nothing. A plan states what the ratio of two path actions at $H$ and $2H$ can and cannot say, and the tolerance on 1.26 before any run.
5. **The author's statements not checked.** That the full strain bounds the hard-block strain of capstone 5.2, the bound itself, and its carry-over from the 4 × 4 tensor to the 3 × 3 frame, which the author calls "conditional".
6. **What M5.64 leaves.** Its path engine, readers and controls, and its reads of the core's transverse radius on the unprotected rows.

## Capstone 5.2, read after the opening (2026-12-02)

Volume 1 of capstone 5.2 was read the same day at its Part I, Sec. I.0c (paragraphs 1 to 3 and Table 6); volume 2 and the sources archive were not. Nothing of it was recomputed on OpenWave (evidence, not resolution). Four statements of that section bear on a plan:

| Statement Of Capstone 5.2 | What It Means For A Plan |
| --- | --- |
| the protecting potential is a pin on the nearest top gap, and the inequality behind the bound pairs the sextic with a potential of the form $H (1 - h^2)^2$, $h$ the top gap in units of its vacuum value | the gap potential of M5.64 on the top gap, $K (1 - (g_{12} / s_{12})^2)^2$, has that form with $H = K$; item 2 above starts from it |
| the sextic of the hard block equals $32 \pi^4$ times the squared product of the gaps below the top times the squared winding density | the same structure as the identity of item 1 on the full strain; the two normalizations are compared at plan time |
| at a doubled top eigenvalue the strain of the hard block is discontinuous, and a saddle solver on it needs interface rules or a smooth completion | the reason the post proposes the full strain, which is smooth in the six components |
| in one calibration the sextic is tied to the quartic through one determinant; the capstone calls that tie a choice, not forced | $c_3$ is a free parameter of the rows, as the post treats it (a read at fixed $c_3$) |

## The author's answer of 2026-12-03: the identity checks, and the term runs on the soft rows

In the answer to the results post of stage S of [M5.64](m5_64_task_details.md) ([discussioncomment-20109839](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20109839); [thread record](m5_32_convo.md)) the author confirms the identity of item 1: "Your M5.66 identity checks." With $S = W^{\mathsf T} G W$, $G = \mathrm{diag}(2 g_{12}^2, 2 g_{13}^2, 2 g_{23}^2)$ and $W$ the body currents, $\det S = 8 (g_{12} g_{13} g_{23})^2 (\det \omega)^2$. The consequence the author draws: "on a frozen spectrum this term vanishes where a gap closes, so it cannot carry a barrier there. The barrier in 5.2 comes from paths where the spectrum moves too (all six components free)", where $S$ keeps the gradients of the eigenvalues; "So M5.66 should run on the soft rows." A plan of this task therefore runs the six components of $M$, as the soft rows of M5.64 do, and reads the term where the gradients of the eigenvalues enter it. The same post names this task as "the next stage" if no K of M5.64 holds from a continuation start.

## The author's post of 2026-12-03 19:04 UTC: capstone 5.3 prints the sextic on a full strain

In a post on capstone 5.3 ([discussioncomment-20117021](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20117021); [thread record](m5_32_convo.md); the capstone at [doi:10.5281/zenodo.23994958](https://doi.org/10.5281/zenodo.23994958), read at its Sec. I.0c as evidence, not resolution) the author restates the three items of the table above and adds one.

| Item | The Post Of 2026-12-03 19:04 UTC | Against This Document |
| --- | --- | --- |
| The term as the capstone prints it | $\sigma_3(\tilde D)$ with $\tilde D = D^h + \tfrac12 \ \partial h \otimes \partial h$, $D^h$ the strain of the hard block and $h$ the nearest top gap; "equal to $`\sigma_3(D^h)`$ at fixed gap" | not the form of the post of 2026-12-02, $c_3 \sigma_3(S)$ with $S_{ij} = \mathrm{tr}(\partial_i M \partial_j M)$, which is the one given "in your six components" |
| The components | "so M5.66 should run with all components free" | as recorded on 2026-12-03 above (the six components of $M$) |
| The registered read | "The registered read stands" | unchanged: the path action against $2^{1/3} \approx 1.26$ when $H$ doubles at fixed $c_3$ |
| The resolution | "test the scaling, not the number", with $H$ "chosen so the core spans at least 2 spacings" | unchanged |
| The soft sector | the v1 action gives commuting soft gradients "no static cost"; the quadratic gradient term of the kit on all six components "probably already prevents this" | a plan of this task keeps that term on all six components and states it |

**The two strains compared (a check made when this note was written).** For a real symmetric $3 \times 3$ $M$ with eigenvalues $\lambda_a$, gaps $g_{ab}$ and body currents $\omega^{ab}_i$, $S_{ij} = \sum_a \partial_i \lambda_a \partial_j \lambda_a + 2 \sum_{a \lt b} g_{ab}^2 \omega^{ab}_i \omega^{ab}_j$ and, with the top eigenline as the hard block, $D^h_{ij} = 2 \sum_{b \ne 1} g_{1b}^2 \omega^{1b}_i \omega^{1b}_j$ and $h = \lambda_1 - \lambda_2$, so that

```math
S - \tilde D = \tfrac12 \ \partial (\lambda_1 + \lambda_2) \otimes \partial (\lambda_1 + \lambda_2) + \partial \lambda_3 \otimes \partial \lambda_3 + 2 g_{23}^2 \ \omega^{23} \otimes \omega^{23} \succeq 0
```

and $\det S \ge \det \tilde D$: the term of the post of 2026-12-02 bounds from above the term the capstone prints, as that post said of the projected sextic. Checked on 20000 random gradients at one point, a quarter of them near a closing top gap (the least eigenvalue of $S - \tilde D$ non-negative to rounding; $\det S \ge \det \tilde D$ on every sample); not checked on a lattice. $\tilde D$ needs the top eigenline, which is not defined where the top gap closes; $S$ does not. **For the plan of this task:** which of the two terms the rows run, and whether a read on $\sigma_3(S)$ tests a statement made for $\sigma_3(\tilde D)$, is a question for the author at plan time (default: $\sigma_3(S)$, the form given for the six components).

## The author's ruling of 2026-12-04: the rows run the sextic on S; what the read can and cannot test

In the answer to the results post of the print rows of [M5.64](m5_64_task_details.md) ([discussioncomment-20127181](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20127181); [thread record](m5_32_convo.md)) the author rules on the question of the note above: "M5.66: run" $\sigma_3(S)$. "Use" $S_{ij} = \mathrm{tr}(\partial_i M \ \partial_j M)$ "on the six components, as you propose. It is defined where the top gap closes, and" $\tilde D$ "is not." The comparison of the two strains is accepted: $S - \tilde D \succeq 0$ gives $\det S \ge \det \tilde D$ pointwise, "since determinants are monotone on positive semidefinite matrices."

| Item | The Author's Words | For The Plan Of This Task |
| --- | --- | --- |
| What the read can test | a history costs at least as much with $\sigma_3(S)$ as with $\sigma_3(\tilde D)$, "so every lower bound proved for the" $\tilde D$ "form also holds for your rows. A path found below the capstone's bound would contradict capstone 5.3. That is the falsifying direction, and it is the one worth running." | the action of a path is an upper bound on the least action over paths (the author, 2026-12-02), so a path below a lower bound is a contradiction; the plan states the bound in the units of the rows before any path is set against it |
| What it cannot test | a barrier above the bound "does not show that the" $\tilde D$ "bound is tight. Record such a result as \"consistent\", not \"confirmed\"." | the word of such a row is CONSISTENT, never a confirmation |
| The registered read | "The scaling read stays the cleanest": the path action against $2^{1/3} \approx 1.26$ when $H$ doubles at fixed $c_3$ | unchanged |
| The resolution | "Choose" $H$ "so the bounce core spans at least 2 spacings." | unchanged |

**Points for the plan (notes made when this section was written; not computed).**

1. **The other terms.** The order $\sigma_3(S) \ge \sigma_3(\tilde D)$ is shown for the sextic alone. A lower bound moves to the rows only if every other term of their action is no smaller than the term the bound used, and the time part is the same. As read in capstone 5.3 (Sec. I.0c, evidence, not resolution), the bound rests on two inequalities that use the sextic and the pin on the nearest gap only, and its size is set by $c_3^{2/3} H^{1/3}$; the remaining terms of the kit (the quadratic and quartic gradients, the lower pin, the trace pin) are sums of squares. The capstone's first inequality is written for a field with three gaps below the top, and the rows here have two: the plan writes the bound for the real symmetric $3 \times 3$ field, with the charge it uses, in the units of the rows.
2. **A path below the bound on a lattice.** A lattice functional can count less than the continuum for a core near the spacing (the synthetic point closures of M5.64), so a path below the bound contradicts the capstone only on a resolved core and on two grids. The plan fixes that gate before a row runs.
3. **Whether the scaling can be read.** $2^{1/3}$ is the scaling of the sextic and the pin alone, which fits the combination $c_3^{2/3} H^{1/3}$. With the quadratic and quartic gradients of the kit present, a path's action follows it only where those two terms carry the action. A larger $H$ gives a smaller core, and the core must span 2 spacings: the plan checks at plan time that a pair of $H$ exists on its grids where both conditions hold, and that the read can return either word.
4. **The term on a history.** Whether $\sigma_3$ on a path is taken over the three space directions or with the time direction as well is read from the capstone at plan time. The order of the two strains does not depend on the number of directions, and each principal minor of a positive semidefinite matrix is monotone, so $\sigma_3(S) \ge \sigma_3(\tilde D)$ holds in both cases.

## Held on 2026-12-13, behind the series M5.71

The author's answer of 2026-12-13 to the post on the medium under the field ([discussioncomment-20371335](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20371335); [thread record](m5_32_convo.md)) reads: "After M5.70, let your next runs go to the medium question. Hold the queued tasks meanwhile". This task was a queued task of that day. Its roadmap row moved from NEXT to BACKLOG, and it stays as written until the series [M5.71](m5_71_task_details.md) is reviewed or the author asks for it.

## Released on 2026-12-18

The series [M5.71](m5_71_task_details.md) closed on the author's answer of 2026-12-18 ([discussioncomment-20504117](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20504117); [thread record](m5_32_convo.md)): "The series stops, as its rule says, and the records stay." The reply does not name the held tasks: the reading made on OpenWave, on the user's decision, is that a hold given for the time of the series ended with it, and the roadmap row returned from BACKLOG to NEXT. Nothing else on this page changed: the task was a stub at that date, and its place among the released tasks was put on the list of questions for the next post from OpenWave.

## The author's note of 2026-12-19 (UTC) on the local sextic

In the answers of that day ([discussioncomment-20547756](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20547756); [thread record](m5_32_convo.md); evidence, not resolution, not checked) the author reports a change to the candidate action of their paper after its second release: "the local sextic makes the evolution non-hyperbolic at some admissible gradients. In the certified action the sextic is therefore the static limit of a propagating ω coupled to the baryon current, with static energy (g_ω²/2)∫B(m_ω² − ∇²)⁻¹B and g_ω²/4π = 20.0. The local sextic stays as its m_ω → ∞ limit." The read of this task is a static path action, where by that statement the local term stays as a limit. A plan states that its rows use the local term as ruled on 2026-12-04, that no evolution with it is read, and whether the form with a finite mass is wanted as a second row, which is the author's to say.

## On hold in the backlog since 2026-12-25

With version 5.0 of the chain paper the author named three runs "that would help most, if they fit into M5" ([discussioncomment-20705895](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20705895); [thread record](m5_32_convo.md)). This task is not among them. On the user's decision the roadmap row moved from NEXT to the head of BACKLOG that day, behind a later ask of the author; the three runs joined [M5.78](m5_78_task_details.md) and [M5.65](m5_65_task_details.md). Nothing else on this page changed.
