# M13 / EMERGENCE (FIVE-STAGE CONTINUUM EMERGENCE EFT), ROADMAP

> Column roadmap. Index of work only; results live in the task documents. Live: [IN PROGRESS](#in-progress). Queued: [BACKLOG](#backlog). Closed: [DONE](#done). Reading rules: [§ CONVENTIONS](#conventions). The author creates and orders the tasks here.

## IN PROGRESS

| TaskID | Title | Description | Gated By |
| --- | --- | --- | --- |

## BACKLOG

> Every row is the author's to create, in the pull request that brings the task, and runs on the author's compute.

| TaskID | Title | Description | Gated By |
| --- | --- | --- | --- |

## STATUS AT A GLANCE (2026-12-23)

| Question | Answer |
| --- | --- |
| Where is M13? | Admitted 2026-12-21 ([discussion #815](https://github.com/openwave-labs/openwave/discussions/815)). Scaffolded by [T15](../../../../dev_docs/tasks/t15_task_details.md): the [briefing](../__M13_model_briefing.md), the [canonical](m13_theory_canonical.md) and the `MODELS.md` column, opened with every row at 🚧. The certification gate M13.1 closed on 2026-12-22. M13.2 moved one cell on 2026-12-23, particle stability, to ✅ |
| What is the pinned candidate? | The paper of record (Zenodo 25399376) and the author's repository at `v0.1.0` (`e627fb6`), proposals `P254` to `P270`: a domain wall with chiral gauge matter, an Adkins-Nappi soliton sector and bimetric gravity |
| What is the open problem? | No output is yet a prediction of a measured value |
| What is supplied? | Both gravity actions, the soliton's four parameters, the wall potential and profile, the charge set and the supersymmetric regulator, by the author's table ([canonical](m13_theory_canonical.md) § 4) |
| Who runs what? | Maintainers ran M13.1, the one maintainer-run task of the column. The author runs and brings every later task, on the author's own compute. Maintainers review, at maintainer pace |

## CONVENTIONS

> Standing reading rules. Dated events live in [§ CHANGE-LOG](#change-log).

**Spec of record.** [`m13_theory_canonical.md`](m13_theory_canonical.md), drafted from the paper of record, the author's repository at `v0.1.0`, commit `e627fb68cca78b54fb0bf9f22cd6f3396c600804`, and the author's posts whose hashes it records. The column scores one pinned candidate at a time: a changed action or an added sector is a new candidate with its ancestry kept.

**Task IDs.** `M13.<n>`, allocated by whoever creates the row, in the same pull request ([`ROADMAP_STANDARDS.md`](../../../../dev_docs/ROADMAP_STANDARDS.md) § 6). Every script, data file and finding carries the id of a registered row.

**Mode of work.** Headless first. No launcher and no GUI until a cell exists.

**Standing rules.** Bring your own compute: after M13.1, every run is the author's or a contributor's ([`ONBOARDING_MODELS.md`](../../../../ONBOARDING_MODELS.md#bring-your-own-compute-byoc)). Terms before runs: a result that will claim a cell files its gates and inputs first. The run record stays in the author's repository at a pinned public commit; the pull request brings the method note ([`METHOD_NOTE.md`](../../../../dev_docs/METHOD_NOTE.md)) and a small script that regenerates the headline number. Adversarial audit on substantive claims ([`AI_HYGIENE.md`](../../../../AI_HYGIENE.md) § 1). One pull request per concern.

## DONE

| TaskID | Title | Description | Completed |
| --- | --- | --- | --- |
| ✅ [M13.1](tasks/m13_1_task_details.md) | Certification gate: the static B = 1 hedgehog of the Adkins-Nappi sector | Closed 2026-12-22. Clean rooms, working from the written equations alone, reproduce the author's seven values: energies and inertias within $3.1 \times 10^{-8}$ (tolerance $10^{-6}$), shear stiffness within $7.7 \times 10^{-8}$ (tolerance $10^{-4}$); no cell moves. Full record: [note](findings/m13_1_method_note.md) + [task](tasks/m13_1_task_details.md) | 2026-12-22 |
| ✅ [M13.2](tasks/m13_2_task_details.md) | Free-evolution persistence of the B = 1 Adkins-Nappi soliton | ⚠️ Closed 2026-12-23. Primary G1–G5 pass on 3D free evolution at toy Set A (R2 $\max \lvert \Delta B \rvert / B_0 \le 8.3\times 10^{-4}$, box shift $0.0023\%$, C0 collapses at $t \approx 0.5$); G6 qualitative corroboration (logged Verlet/D2 deviations, not literal §5 pass); row 4 moves to ✅. Full record: [note](findings/m13_2_method_note.md) + [task](tasks/m13_2_task_details.md) + [review](findings/m13_2_maintainer_review.md) | 2026-12-23 |

## CHANGE-LOG

**COLUMN ADMITTED, ROADMAP STAGED AHEAD OF THE SCAFFOLD (2026-12-21).** The application on [discussion #815](https://github.com/openwave-labs/openwave/discussions/815) was admitted as M13 the day it opened, on `v0.1.0` of the author's repository. Every row opens at 🚧. M13.1 is registered as the certification gate, on the first of the two options the author offered, and it asks the author to confirm its system, outputs and tolerances, with a default if no answer arrives before the scaffold is merged. The scaffold, the `MODELS.md` column, the roster and the invitation are the platform task [T15](../../../../dev_docs/tasks/t15_task_details.md).

**SCAFFOLD BUILT, THE AUTHOR'S FOUR ANSWERS FOLDED IN (2026-12-22).** The author answered the admission reply's four questions on the thread ([discussioncomment-20619585](https://github.com/openwave-labs/openwave/discussions/815#discussioncomment-20619585)) and confirmed the admission terms: a table of each sector's own process, supplied terms and tier; the system, outputs and default tolerances of M13.1, with one correction to a reference field, recorded there in a dated amendment; the five answers of the FAQ; and the label "Emergence (M13)" with the folder `m13_emergence`. The scaffold of [T15](../../../../dev_docs/tasks/t15_task_details.md) brings the column's pages and its `MODELS.md` column, every row at 🚧. The points left for the author are in the [canonical](m13_theory_canonical.md) § 11.

**M13.1 CLOSED: THE CERTIFICATION GATE HOLDS (2026-12-22).** Three clean rooms solved the static soliton from the written equations, by two routes, and their returns and verdicts were merged ([#820](https://github.com/openwave-labs/openwave/pull/820)) before any value of the author was transcribed. The author's seven values at `v0.1.0` are then reproduced within the declared tolerances ([method note](findings/m13_1_method_note.md)). It certifies the written equations against the author's numbers, at two parameter sets, and moves no cell. The backlog is the author's from here.

**M13.2 PRE-REGISTERED: 3D FREE-EVOLUTION PERSISTENCE (2026-12-23).** Originally filed at `f9f8c50` ahead of execution, then amended (with the v1 R1 pilot disclosed in the deviations log) to revise gates G1 to G6, pin discretization/sponge parameters, and add core/global Gauss and `P268` magnetic-force checks for [M13.2](tasks/m13_2_task_details.md). Targets `MODELS.md` row 4 (Particle stability) on the pinned `v0.1.0` Adkins-Nappi action at disclosed toy Set A, executed on author compute and independently audited in a follow-up PR.

**M13.2 EXECUTED & AUDITED: FINITE-WINDOW BOUNDED PERSISTENCE AT TOY SET A (2026-12-23).** Official v2 3D GPU run (`vantasnerdan/emergence@40355bba`) passed all primary gates G1–G5 across R1/R2/R3 and C0, with gate metrics from all 556 recorded primary samples independently recomputed by Marvin; two independent audit solvers (3D geodesic Velocity-Verlet and $(1+1)$D radial to $T = 100$) provide qualitative corroboration with protocol deviations logged honestly (no § 5 verdict label literally fits because D2 reads $B(0) = 0.860$ on R1 before evolution). Submitted for maintainer review on row 4.

**ROW 4 MOVES TO ✅, THE COLUMN'S FIRST CELL (2026-12-23).** At the merge of [#827](https://github.com/openwave-labs/openwave/pull/827) the maintainers recomputed the gates from the raw samples and evolved the soliton by a second route, with a kick that has no mirror symmetry. It persists. The cell carries its caveats: a supplied action selected with Derrick stability as a criterion, toy parameters, a classical soliton claimed as neither electron nor nucleon. The [maintainer review](findings/m13_2_maintainer_review.md) has the numbers and the comparison with the other marked cells.
