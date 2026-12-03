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
