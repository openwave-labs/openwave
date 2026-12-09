# M5.67: the rows of the gap-closing barrier that the maintainers' compute does not hold

> Opened 2026-12-04, when the path stage of [M5.64](m5_64_task_details.md) was cut to a compute budget ([amendment 5](m5_64_path_stage.md)); amended 2026-12-05 by [amendment 6](m5_64_path_stage.md) of the same plan, which takes the minimum-energy path at K = 1000 on 96 nodes out of its queue: that row runs only under the amendment's fallback (the set of amendment 5 as written) and is filed here where it did not run. Roadmap row: [M5 roadmap](../m5_roadmap.md).

**Status: a stub, open to contributors.** Nothing of it ran when this document was opened. The maintainers run on one workstation and cap one go at 48 hours of wall time, with every row counted at its caps; a row that does not fit is filed here and is not promised. Anyone with more compute can take a row: the plan that fixes its reads and words exists. When this document was opened the code of the static stages was in the repository and the code of the path stage was not: that stage writes the minimum-energy path, and the direct lowering of the action with its gradient control is left to whoever takes its rows.

## The rows

Sizes are in the unit of the plan of M5.64 (§ 12 of its [task document](m5_64_task_details.md)): one node-evaluation is one evaluation of the energy with its gradient at one node. A full path row (the minimum-energy path, its refinement, and the direct lowering of the action) costs about $1.06 \times 10^6 N^3$ at its caps by § 12, and up to $1.2 \times 10^6 N^3$ with its reads and the largest refinement the plan allows (amendment 5, § I); the sizes below are those of § 12. Memory is the rule of the same section, for 24 images, with one read at once; each further read running at once adds $1152 N^3$ bytes, and the count of reads at once follows from the memory ceiling of the machine by equation (13) of [amendment 6](m5_64_path_stage.md) of the same plan.

| Rows | Size At Caps, Each | Memory, One Read At Once | What They Would Show |
| --- | --- | --- | --- |
| The direct lowering of the action at $N = 96$, K = 300, 500, 1000 (three rows) | $6.5 \times 10^{11}$ | 5 GB, plus 1.0 GB per further read | whether a lowering started at the minimum-energy path finds a lower action; on the toy of the plan's controls it stayed at that path's action, 56 percent above the least one |
| The minimum-energy path at $N = 96$, K = 1000 (PATH1000-96: 24 images, the refinement, no lowering), where it did not run in M5.64 | $3.9 \times 10^{11}$ (amendment 5, § I) | 5 GB, at most 12.7 GB with the refinement; plus 1.0 GB per further read | the path words and the budget by term at the deepest K on the grid of the other path rows; beside PATH500-96, the author's pair 500 and 1000 for the ratio of core radii, where LATTICE-LIMITED is the expected word at that grid |
| Path rows at $N = 144$, K = 300, 500, 1000 (three rows, both methods) | $3.2 \times 10^{12}$ ($9.6 \times 10^{11}$ for the minimum-energy path alone) | 17 GB, plus 3.4 GB per further read | how the barrier and its budget by term change with the grid, on cores still below the gate |
| The Hessian print on the three ends at $N = 144$ | $3.6 \times 10^{10}$ | about 32 GB (extrapolated) | the lowest eigenvalues of the lattice Hessian on the ends with the larger cores |
| Rows on grids where the core spans 1.25 spacings as a design radius: $N = 164$ at K = 300, $N = 186$ at K = 500 | $4.7 \times 10^{12}$, $6.8 \times 10^{12}$ | 25 GB, 36 GB; plus 5.1 GB, 7.4 GB per further read | a read of the ratio of core radii on cores of the size the author named for it; under the band rule of the plan the word there is still NOT RESOLVED (its MET needs about 2.5 spacings at the lower K for the pair 300 and 500, and 1.9 for 500 and 1000), so a test of the ratio needs a finer grid still, or a rule the author accepts |
| Rows on grids that pass the plan's resolution gate: $N = 197$ at K = 300, $N = 223$ at K = 500 | $8.1 \times 10^{12}$, $1.2 \times 10^{13}$ | 43 GB, 63 GB; plus 8.8 GB, 12.8 GB per further read | the first rows whose design cores pass the gate; a reported barrier also needs the words METASTABLE and GAP CLOSURE of the plan (§ 6), and the author holds that the barrier of this action is set by the core cutoff |

M5.64 runs one reduced form of the row at K = 300, $N = 144$ when its go holds it: the minimum-energy path with 12 images, without the refinement and without the lowering (PATH300-144-12, amendment 6). The row in its full form (24 images, the refinement, the lowering) stays here, as do the rows at K = 500 and 1000 on that grid. A row that the fit rule of amendment 6 trims at launch (PATH500-96 first) is listed in the record of the path stage and filed here.

The grids of the last two lines are those of [amendment 4, § II](m5_64_path_stage.md). A row on a new grid needs a held state on that grid first: a descent from the seed at K = 1000 and the continuation to the lower K, of the class of the static and print rows of M5.64, each about $1.2 \times$ its iteration cap $\times N^3$. The caps of the plan were set for 96 and 144 nodes; a finer grid may need them raised, which is a dated amendment before the run.

## What a contributor needs

| Item | Where |
| --- | --- |
| The plan, with every read, word and control | [the task document of M5.64](m5_64_task_details.md) and [its path stage](m5_64_path_stage.md) |
| The code | `research/scripts/m5_64_*.py`; the script of the minimum-energy path is named in the record of the path stage; the lowering of the action is not written |
| The inputs | the ends of the print rows are local arrays, not tracked; § 9 of the findings of stage S2 in the task document gives the command that regenerates each |
| The run rules | one thread per process; a row is cut at a wall cap fixed before it starts; the controls of an instrument run before its rows on the machine at hand |
| How to report | a pull request with the summary JSON, the logs of the controls and the commands run; the maintainers recompute what their machine holds (the reads on the stored images) before a row enters the record |

A contributor who plans a long run says so first, on the repository or on the model's thread, so that the plan can be amended for the machine at hand before the run and not after it.

## Not planned here

No row of this document is scheduled. The protected barrier, with a sextic on the full strain and a pin on the top gap, is [M5.66](m5_66_task_details.md); its plan sizes its own rows against the same cap.

## Note of 2026-12-08: what the path stage of M5.64 showed about the sizes above

The path stage of [M5.64](m5_64_task_details.md) ran on 2026-12-07 and 2026-12-08 ([findings](m5_64_path_findings.md)). Its three path rows, the minimum-energy path of this document's method 1 at K = 300 on 96 nodes (24 images), at K = 300 on 144 nodes (12 images) and at K = 500 on 96 nodes (24 images), each ended at the cap of 4000 iterations without meeting the end rule: the perpendicular force stayed four to five orders of magnitude above its bar for the whole run, with no trend toward it. **So the sizes this document gives for a path row are sizes at a cap that did not reach convergence on any row that ran**, and a row taken from this document should not be assumed to converge within them. The record does not say what would have converged (more iterations, another initial path, another relaxation of the string, a finer grid): the findings print the histories of the end-rule quantities and assert no cause. The row at K = 1000 on 96 nodes was not in the queue of that go and stays in this document. The scripts of that stage (`m5_64_path.py`, `m5_64_hessian.py`) are the code a contributor would start from.

## Note of 2026-12-08: the author's suggestion of a constrained descent at fixed size

In the answer of 2026-12-08 to the record of the path stage of [M5.64](m5_64_task_details.md) ([thread record](m5_32_convo.md)), the author suggests, for a later attempt at the path, "replacing the string with a **constrained descent at fixed size**: minimize the energy at fixed baryon rms radius R (or fixed radius of the equal-eigenvalue ball), stepping R down from the relaxed value until the core reaches one spacing, on two grids. It needs no string convergence. It gives E(R) directly. The grid dependence then tells whether the top is continuum or lattice." And: "If useful, this could be filed in M5.67 in place of the larger-cap rows."

It is noted here as the author offered. **It is not planned and not sized, and no row of the table above is removed.** What a plan would have to settle before a row:

| Point | What Is Open |
| --- | --- |
| The constraint | how a descent holds the size (a penalty, a multiplier or a projection), with a control on a case of known answer |
| Which size | the author names two: the baryon rms radius, and the radius of the ball where the spatial eigenvalues are equal |
| The steps | the step of R, the end rule of each step, and where the stepping stops |
| The reads at each step | the gaps, the slip and closure signals of M5.64, the core against the spacing |
| What E(R) shows | whether a constrained minimum found by a descent bounds the barrier of a path, and from which side |
| The size of the rows | a set of relaxations on two grids is of the class of the static rows of M5.64; a plan sizes it against the budget of one go before it is called beyond it |
