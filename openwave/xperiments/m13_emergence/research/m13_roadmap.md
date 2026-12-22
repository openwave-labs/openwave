# M13 / EMERGENCE (FIVE-STAGE CONTINUUM EMERGENCE EFT), ROADMAP

> Column roadmap. Index of work only; results live in the task documents. Live: [IN PROGRESS](#in-progress). Queued: [BACKLOG](#backlog). Closed: [DONE](#done). Reading rules: [§ CONVENTIONS](#conventions). The author creates and orders the tasks here.

## IN PROGRESS

| TaskID | Title | Description | Gated By |
| --- | --- | --- | --- |

## BACKLOG

> The certification gate first, maintainer-run. Every later row is the author's to create, in the pull request that brings the task, and runs on the author's compute.

| TaskID | Title | Description | Gated By |
| --- | --- | --- | --- |
| 🚧 [M13.1](tasks/m13_1_task_details.md) | Certification gate: the static B = 1 hedgehog of the Adkins-Nappi sector | STAGED 2026-12-21. Blind recompute of the hedgehog's energy and moment of inertia at the author's benchmark, and of the energy and shear stiffness of the massless-pion case, from the written equations, by an implementer who has seen neither the author's code nor the values. Certifies the equations against the author's implementation, and moves no cell. | [T15](../../../../dev_docs/tasks/t15_task_details.md) scaffold merged + the plan's audit + maintainer go |

## STATUS AT A GLANCE (2026-12-22)

| Question | Answer |
| --- | --- |
| Where is M13? | Admitted 2026-12-21 ([discussion #815](https://github.com/openwave-labs/openwave/discussions/815)). Scaffolded by [T15](../../../../dev_docs/tasks/t15_task_details.md): the [briefing](../__M13_model_briefing.md), the [canonical](m13_theory_canonical.md) and the `MODELS.md` column, every row at 🚧. No cell is tested |
| What is the pinned candidate? | The paper of record (Zenodo 25399376) and the author's repository at `v0.1.0` (`e627fb6`), proposals `P254` to `P270`: a domain wall with chiral gauge matter, an Adkins-Nappi soliton sector and bimetric gravity |
| What is the open problem? | No output is yet a prediction of a measured value |
| What is supplied? | Both gravity actions, the soliton's four parameters, the wall potential and profile, the charge set and the supersymmetric regulator, by the author's table ([canonical](m13_theory_canonical.md) § 4) |
| Who runs what? | Maintainers run M13.1, the one maintainer-run task of the column. The author runs and brings every later task, on the author's own compute. Maintainers review, at maintainer pace |

## CONVENTIONS

> Standing reading rules. Dated events live in [§ CHANGE-LOG](#change-log).

**Spec of record.** [`m13_theory_canonical.md`](m13_theory_canonical.md), drafted from the paper of record, the author's repository at `v0.1.0`, commit `e627fb68cca78b54fb0bf9f22cd6f3396c600804`, and the author's two posts whose hashes it records. The column scores one pinned candidate at a time: a changed action or an added sector is a new candidate with its ancestry kept.

**Task IDs.** `M13.<n>`, allocated by whoever creates the row, in the same pull request ([`ROADMAP_STANDARDS.md`](../../../../dev_docs/ROADMAP_STANDARDS.md) § 6). Every script, data file and finding carries the id of a registered row.

**Mode of work.** Headless first. No launcher and no GUI until a cell exists.

**Standing rules.** Bring your own compute: after M13.1, every run is the author's or a contributor's ([`ONBOARDING_MODELS.md`](../../../../ONBOARDING_MODELS.md#bring-your-own-compute-byoc)). Terms before runs: a result that will claim a cell files its gates and inputs first. The run record stays in the author's repository at a pinned public commit; the pull request brings the method note ([`METHOD_NOTE.md`](../../../../dev_docs/METHOD_NOTE.md)) and a small script that regenerates the headline number. Adversarial audit on substantive claims ([`AI_HYGIENE.md`](../../../../AI_HYGIENE.md) § 1). One pull request per concern.

## DONE

| TaskID | Title | Description | Completed |
| --- | --- | --- | --- |

## CHANGE-LOG

**COLUMN ADMITTED, ROADMAP STAGED AHEAD OF THE SCAFFOLD (2026-12-21).** The application on [discussion #815](https://github.com/openwave-labs/openwave/discussions/815) was admitted as M13 the day it opened, on `v0.1.0` of the author's repository. Every row opens at 🚧. M13.1 is registered as the certification gate, on the first of the two options the author offered, and it asks the author to confirm its system, outputs and tolerances, with a default if no answer arrives before the scaffold is merged. The scaffold, the `MODELS.md` column, the roster and the invitation are the platform task [T15](../../../../dev_docs/tasks/t15_task_details.md).

**SCAFFOLD BUILT, THE AUTHOR'S FOUR ANSWERS FOLDED IN (2026-12-22).** The author answered the admission reply's four questions on the thread ([discussioncomment-20619585](https://github.com/openwave-labs/openwave/discussions/815#discussioncomment-20619585)) and confirmed the admission terms: a table of each sector's own process, supplied terms and tier; the system, outputs and default tolerances of M13.1, with one correction to a reference field, recorded there in a dated amendment; the five answers of the FAQ; and the label "Emergence (M13)" with the folder `m13_emergence`. The scaffold of [T15](../../../../dev_docs/tasks/t15_task_details.md) brings the column's pages and its `MODELS.md` column, every row at 🚧. The points left for the author are in the [canonical](m13_theory_canonical.md) § 11.
