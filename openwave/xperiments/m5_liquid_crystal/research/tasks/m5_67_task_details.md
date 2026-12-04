# M5.67: the rows of the gap-closing barrier that the maintainers' compute does not hold

> Opened 2026-12-04, when the path stage of [M5.64](m5_64_task_details.md) was cut to a compute budget ([amendment 5](m5_64_path_stage.md)). Roadmap row: [M5 roadmap](../m5_roadmap.md).

**Status: a stub, open to contributors.** Nothing of it ran when this document was opened. The maintainers run on one workstation and cap one go at 48 hours of wall time, with every row counted at its caps; a row that does not fit is filed here and is not promised. Anyone with more compute can take a row: the plan that fixes its reads and words exists. When this document was opened the code of the static stages was in the repository and the code of the path stage was not: that stage writes the minimum-energy path, and the direct lowering of the action with its gradient control is left to whoever takes its rows.

## The rows

Sizes are in the unit of the plan of M5.64 (§ 12 of its [task document](m5_64_task_details.md)): one node-evaluation is one evaluation of the energy with its gradient at one node. A full path row (the minimum-energy path, its refinement, and the direct lowering of the action) costs about $1.06 \times 10^6 N^3$ at its caps by § 12, and up to $1.2 \times 10^6 N^3$ with its reads and the largest refinement the plan allows (amendment 5, § I); the sizes below are those of § 12. Memory is the rule of the same section, for 24 images.

| Rows | Size At Caps, Each | Memory | What They Would Show |
| --- | --- | --- | --- |
| The direct lowering of the action at $N = 96$, K = 300, 500, 1000 (three rows) | $6.5 \times 10^{11}$ | 5 GB | whether a lowering started at the minimum-energy path finds a lower action; on the toy of the plan's controls it stayed at that path's action, 56 percent above the least one |
| Path rows at $N = 144$, K = 300, 500, 1000 (three rows, both methods) | $3.2 \times 10^{12}$ ($9.6 \times 10^{11}$ for the minimum-energy path alone) | 17 GB | how the barrier and its budget by term change with the grid, on cores still below the gate |
| The Hessian print on the three ends at $N = 144$ | $3.6 \times 10^{10}$ | about 32 GB (extrapolated) | the lowest eigenvalues of the lattice Hessian on the ends with the larger cores |
| Rows on grids where the core spans 1.25 spacings as a design radius: $N = 164$ at K = 300, $N = 186$ at K = 500 | $4.7 \times 10^{12}$, $6.8 \times 10^{12}$ | 25 GB, 36 GB | a read of the ratio of core radii on cores of the size the author named for it; under the band rule of the plan the word there is still NOT RESOLVED (its MET needs about 2.5 spacings at the lower K for the pair 300 and 500, and 1.9 for 500 and 1000), so a test of the ratio needs a finer grid still, or a rule the author accepts |
| Rows on grids that pass the plan's resolution gate: $N = 197$ at K = 300, $N = 223$ at K = 500 | $8.1 \times 10^{12}$, $1.2 \times 10^{13}$ | 43 GB, 63 GB | the first rows whose design cores pass the gate; a reported barrier also needs the words METASTABLE and GAP CLOSURE of the plan (§ 6), and the author holds that the barrier of this action is set by the core cutoff |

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
