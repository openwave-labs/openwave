# M12 / TORPHY (TORUS PHYSICS), ROADMAP

> Column roadmap. Index of work only; results live in the task documents. Live: [IN PROGRESS](#in-progress). Queued: [BACKLOG](#backlog). Closed: [DONE](#done). Reading rules: [§ CONVENTIONS](#conventions). The author creates and orders the tasks here.

## IN PROGRESS

| TaskID | Title | Description | Gated By |
| --- | --- | --- | --- |

## BACKLOG

> The certification gate of the pre-v2 system, maintainer-run, is closed (M12.1, in DONE). Every later row is the author's to create, in the pull request that brings the task.

| TaskID | Title | Description | Gated By |
| --- | --- | --- | --- |
| 🚧 [M12.3](tasks/m12_3_task_details.md) | Free 3D persistence of a unit texture | Two box sizes, finite kicks, step refinement, dispersal and magnetic controls. Row 4 requested for review. | Accepted v2 candidate and pinned public inputs |

## STATUS AT A GLANCE (2026-12-31)

| Question | Answer |
| --- | --- |
| Where is M12? | Admitted 2026-12-13 ([discussion #790](https://github.com/openwave-labs/openwave/discussions/790)). Both [closed tasks](#done) belong to the [pre-v2 specification](m12_theory_canonical_pre_v2.md). All criteria remain at 🚧. See the [briefing](../__M12_model_briefing.md) |
| What is next? | [M12.3](tasks/m12_3_task_details.md) is the proposed particle stability test. A later wave test would use the same [frozen source](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34a0142595295b6cef38762e62ab3faedf780d79/openwave/m12_v2/solver_v2.cpp) |
| What is the pinned candidate? | [TorPhy v2](m12_theory_canonical.md) at [`openwave-m12-v2-freeze`](https://github.com/fiedorowiczsz-eng/torus-physics/tree/openwave-m12-v2-freeze). A unit texture with tangent momentum couples to oriented link pairs through a geometric current on a periodic cubic lattice |
| What kind of column? | Tier 1. The [canonical](m12_theory_canonical.md) § 4 gives the Hamiltonian, the symplectic form and a local phase-space action |
| What is outside the column? | The application's closed formulas, clock metric and standalone potentials. The [canonical](m12_theory_canonical.md) §§ 6 to 8 distinguish the supplied coupling and normalization from the proposed observables |
| Who runs what? | Maintainers ran M12.1, the certification gate. The author runs and brings every later task, on the author's own compute. Maintainers review, at maintainer pace |

## CONVENTIONS

> Standing reading rules. Dated events live in [§ CHANGE-LOG](#change-log).

**Spec of record.** The [v2 canonical](m12_theory_canonical.md) governs future work. The [pre-v2 canonical](m12_theory_canonical_pre_v2.md) retains the original thread hashes and governs every historical task and change-log reference through M12.2, including its § 7 vacuum definition. The column scores one candidate at a time. A changed equation requires a new candidate with its ancestry kept.

**Task IDs.** `M12.<n>`, allocated by whoever creates the row, in the same pull request ([`ROADMAP_STANDARDS.md`](../../../../dev_docs/ROADMAP_STANDARDS.md) § 6). Every script, data file and finding carries the id of a registered row.

**Mode of work.** Headless first. No launcher and no GUI until a cell exists.

**Standing rules.** Terms before runs: a result that will claim a cell files its gates and inputs first. The run record stays in the author's repository at a pinned public commit; the pull request brings the method note ([`METHOD_NOTE.md`](../../../../dev_docs/METHOD_NOTE.md)) and a small script that regenerates the headline number. Adversarial audit on substantive claims ([`AI_HYGIENE.md`](../../../../AI_HYGIENE.md) § 1). One pull request per concern.

## DONE

| TaskID | Title | Description | Completed |
| --- | --- | --- | --- |
| ✅ [M12.1](tasks/m12_1_task_details.md) | Certification gate: the frequency of a longitudinal density oscillation | Closed 2026-12-15. Two clean rooms, working from the written specification alone, reproduce the author's revealed frequency to $4.6 \times 10^{-11}$ against a tolerance of $10^{-9}$; no cell moves. Full record: [note](findings/m12_1_method_note.md) + [task](tasks/m12_1_task_details.md) | 2026-12-15 |
| ✅ [M12.2](tasks/m12_2_task_details.md) | Coupled three-dimensional step | Closed 2026-12-30. Author-run: on both grids the FFT solver stays within $4.4 \times 10^{-15}$ of the Taylor reference against a limit of $3 \times 10^{-11}$, and all seven injected faults are seen, the impulse checks catching the one that the endpoint misses. Verdict PASS on C4, C5 and the pair, recomputed by the maintainers' separate implementation; no cell moves. Full record: [note](findings/m12_2_method_note.md) + [review](findings/m12_2_maintainer_review.md) | 2026-12-30 |

## CHANGE-LOG

**COLUMN ADMITTED, ROADMAP STAGED AHEAD OF THE SCAFFOLD (2026-12-13).** The application on [discussion #790](https://github.com/openwave-labs/openwave/discussions/790) was admitted as M12 on the field system the author wrote out in the thread that day, after the first description of the process was withdrawn. Every row opens at 🚧. M12.1 is registered as the certification gate, from the author's own offer, and it asks the author for one definition (how an axis step of the stepping scheme is taken), with a default if none arrives before the scaffold is merged. The scaffold, the `MODELS.md` column, the roster and the invitation are the platform task [T13](../../../../dev_docs/tasks/t13_task_details.md).

**SCAFFOLD LANDED, THE AUTHOR'S FOUR ANSWERS FOLDED IN (2026-12-14).** The author answered the admission reply's four questions on the thread on 2026-12-13 ([discussioncomment-20374344](https://github.com/openwave-labs/openwave/discussions/790#discussioncomment-20374344)): the axis stage is reading (a), in IEEE double precision; the scope and the ledger for the pinned system; the energy function adopted as the generator, with the action, so the column files as tier 1; and the label "TorPhy (M12)" with the folder `m12_torphy`. The author also reported that the salt of the reference commitment posted for M12.1 was lost, and offered a replacement commitment; M12.1 records both in a dated amendment before any packet exists. The scaffold of [T13](../../../../dev_docs/tasks/t13_task_details.md) brought the column's pages and its `MODELS.md` column, every row at 🚧.

**M12.1: THE ROOMS RAN, G1 TO G5 RECORDED (2026-12-14).** Two headless clean rooms implemented the pinned system and the stepping scheme from the packet alone, by two different routes for the axis stage (a direct diagonalization, and a gauge change with a Fourier transform). Their frequencies agree to $1.5 \times 10^{-12}$, the constraint and the norm hold in both, the broken control is rejected in both, and both sit inside the band of the linear frequency. The record is the [commitment](findings/m12_1_commitment.md), merged before the author's reference file is requested. G6, the comparison with that file, is the next step. No `MODELS.md` cell moves.

**M12.1: G6 AGREES WITH THE AUTHOR'S VALUE (2026-12-15).** The author revealed the reference file on the thread; its hash matches the replacement commitment, and the solver room's frequency is $4.6 \times 10^{-11}$ from the author's value of 0.5192263651, against the tolerance of $10^{-9}$ declared before the reveal. The [method note](findings/m12_1_method_note.md) carries the equations, the code map and all six checks. No `MODELS.md` cell moves; the row moves to DONE on the maintainer's approval.

**M12.1 CLOSED (2026-12-15, maintainer approval).** The terminal review was approved and the row moved to DONE. The certification gate is passed: the written equations and stepping scheme, implemented in clean rooms by two routes, return the author's number on the gate's preparation. No `MODELS.md` cell moves. The next rows are the author's to create.

**M12.2 PROPOSED (2026-12-30).** The author proposes a [coupled step comparison](tasks/m12_2_task_details.md) following [discussion #790](https://github.com/openwave-labs/openwave/discussions/790#discussioncomment-20889447). D4 and D5 served as development cases. C4 and C5 remain reserved.

**M12.2 REGISTERED (2026-12-30).** The plan was accepted by the merge of [pull request #861](https://github.com/openwave-labs/openwave/pull/861); the review there states what the maintainers checked and what they did not. It discloses that their check applied the first stage of the coarse step to the two reserved inputs and computed the second stage's impulse without applying it; no stage after the first was applied to them, and no candidate, reference or comparison was run on them. The author answered [on the pull request](https://github.com/openwave-labs/openwave/pull/861#issuecomment-8227417881): C4 and C5 stand unchanged, the state after the first P is recorded as an observed intermediate state, the check is treated as input qualification, and the disclosure goes into the results record. The pinned solver commit carries the tag `openwave-m12-2-registration`. The author's definition of the vacuum for the transverse test is recorded in the [canonical](m12_theory_canonical.md) § 7.

**M12.2 READINGS CONFIRMED BY THE AUTHOR (2026-12-30).** In the same answer the author confirmed two readings stated in the review: the second auditor's review, with the independent review of the task page's § 7, is the author's to supply with the results, separate from the review of the pull request; and an INVALID verdict that carries a missed candidate limit records an open disagreement between the candidate and the reference, with the attribution left open. Where a candidate limit is missed and a witness fails, the author undertook to report the missed limit first, as the maintainers asked, and to keep both reasons.

**M12.2 RESULTS SUBMITTED (2026-12-30).** The author reports C4 PASS, C5 PASS and aggregate PASS under the [registered plan](tasks/m12_2_task_details.md). The [method note](findings/m12_2_method_note.md) links the pinned evidence, reader and receipt. The [first-P disclosure](findings/m12_2_disclosure.md) carries forward the observation in #861. The [second auditor](findings/m12_2_second_audit.md) confirmed 15 claims and qualified three. No `MODELS.md` cell moves. Closure awaits maintainer approval.

**M12.2 CLOSED (2026-12-30).** The results were accepted by the merge of [pull request #864](https://github.com/openwave-labs/openwave/pull/864): C4 PASS, C5 PASS, aggregate PASS under the registered plan. The [maintainer review](findings/m12_2_maintainer_review.md) records what was checked: an implementation of the step written for the review by an AI agent, with no FFT and no Taylor series, agrees with every stored state of the author's record to an absolute `9e-15`; the readouts recomputed from the stored arrays agree with the author's summary to roundoff; our reading of the verdict rules gives PASS for both cases and the pair, with the author's 22 receipts read as stored; and the author's reader reproduces its headline file and stops on five altered copies of the record. The same page lists what was not checked, among it the author's other programs, which were not run. Four notes ride with the closure: the two reference degrees are identical in this arithmetic, so their comparison cannot show an error that both share; edges of the offline reader and of the scalar checker, which act on no measured value; and the place of the evidence, on tagged side branches of the author's repository. No `MODELS.md` cell moves.

**TORPHY V2 CANDIDATE UPDATE (2026-12-31).** The author replaces the original amplitudes, Maxwell term and splitting scheme with a unit texture, compact link clocks and a geometric coupling. The [published implementation](https://github.com/fiedorowiczsz-eng/torus-physics/tree/34a0142595295b6cef38762e62ab3faedf780d79/openwave/m12_v2) is pinned at [`34a0142595295b6cef38762e62ab3faedf780d79`](https://github.com/fiedorowiczsz-eng/torus-physics/commit/34a0142595295b6cef38762e62ab3faedf780d79). The [archived canonical](m12_theory_canonical_pre_v2.md) records the exact system used by M12.1 and M12.2. Neither result transfers. This update changes no score and registers no task. The prospective charged and free inputs have only been prepared and checked at time zero. Evolution requires a merged registration and separate author release.

**CANDIDATE UPDATE MERGED (2026-12-31).** [Pull request #868](https://github.com/openwave-labs/openwave/pull/868) was merged: the column is scored on TorPhy v2 at the pin above, and M12.1 and M12.2 stay closed on the [pre-v2 page](m12_theory_canonical_pre_v2.md). The review, made with AI agents, checked the archived page against the page it replaces (the same bytes); the 23 digests of the source inventory and the two pinned digests against the files at the pinned commit; the formulas of §§ 2 to 6 of the [canonical](m12_theory_canonical.md), by an independent check with scripts written for the review (the printed equations follow from the printed two-form and energy); and `solver_v2.cpp`, read in full against the page. Nothing of the pinned folder was compiled or run, and the maintainers hold no implementation of the v2 step. The reserved inputs were hashed and sized, and a safety screen and one text search passed over them; no value in them was decoded or computed on. The merge registers no task, moves no cell and accepts no part of the M12.3 procedure described in the pinned folder: that is read at the registration. Maintainer edits at the merge: three lines of `README.md` and `CLAUDE.md`, punctuation, one blockquote, the backlog note and this entry.
