# T13: Onboard M12 (TorPhy, Torus Physics)

> Platform task **T13**. Status: ✅ **CLOSED 2026-12-14** (staged 2026-12-13, started and closed 2026-12-14, on the repo owner's approval) · Roadmap: [`../platform_roadmap.md`](../platform_roadmap.md) · Source: the application and its thread, [discussion #790](https://github.com/openwave-labs/openwave/discussions/790) · The column's roadmap: [`m12_roadmap.md`](../../openwave/xperiments/m12_torphy/research/m12_roadmap.md) · The column's first task: [M12.1](../../openwave/xperiments/m12_torphy/research/tasks/m12_1_task_details.md).

## PLANNING

**Scope.** Torus Physics applied for a column on discussion #790 on 2026-12-11, and the repo owner admitted it as M12 on 2026-12-13, every row at 🚧. This task is the maintainer half of the onboarding sequence ([`ONBOARDING_MODELS.md` § 3.2](../../ONBOARDING_MODELS.md#32-the-maintainer-sequence)): steps 1, 2, 7 and 8 (the scaffold, the invitation, the `MODELS.md` column, the roster). Steps 3 to 6 (pinning, running and recording the certification gate) are [M12.1](../../openwave/xperiments/m12_torphy/research/tasks/m12_1_task_details.md) on the column's own roadmap.

**Why it files here.** The ownership test of [§ CONVENTIONS](../platform_roadmap.md#conventions): a new column changes `MODELS.md`, the roster in `README.md` and the tables in `CLAUDE.md`, which every column shares.

**What was admitted.** One pinned candidate: the field system the author wrote out in full in the thread on 2026-12-13 ([the comment](https://github.com/openwave-labs/openwave/discussions/790#discussioncomment-20352365)). It is a two-component complex field on a periodic three-dimensional lattice, first order in time, coupled to a noncompact U(1) field in temporal gauge, with a total-density interaction, a Gauss constraint and three free coefficients. The equations are restated in the [M12.1 task document](../../openwave/xperiments/m12_torphy/research/tasks/m12_1_task_details.md#the-system-the-authors-specification-restated). A maintainer check at admission, on identities only and with no time stepping, found that the equations preserve the constraint, that they are the Hamilton equations of one energy function, and that they are gauge covariant.

**What stays outside the column.** By the author's statements in the thread: the last comment places the two checks offered in the application outside the process and calls the lattice, the dimension, the spatial coupling and the Maxwell term of the pinned system postulates, whose derivation from a single pair is open; the earlier reply declared the closed-form invariants, the exponential clock metric and the standalone potentials beside the lattice dynamics, which the admission reply reads as holding for the new pin and asks the author to correct if not. None of that earns a cell. A cell reports what the pinned process returns ([`MODELS.md` § Summary Status](../../MODELS.md#summary-status)).

**The history the background document records.** The process the author first named in the thread, in the reply of 2026-12-11 (a lattice in several dimensions with two link groups and a Skyrme term), did not match the code at its pin, which held a one-dimensional ring with fixed links. The author confirmed the reading, withdrew the description, documented the ring in Paper 0, section 5, at the author's release v2.6.0, and proposed the replacement. The column scores the replacement only.

**Deliverables.**

| # | Item | Notes |
| --- | --- | --- |
| 1 | The scaffold file set of [`ONBOARDING_MODELS.md` § 3.1](../../ONBOARDING_MODELS.md#31-what-the-scaffold-contains) in `openwave/xperiments/m12_torphy/` | Briefing with a hero placeholder, canonical, background with the evaluation of record and the admission terms, platform pointers, agent orientation, `_CITATIONS.md`, the empty run folders. The roadmap and the M12.1 document exist from staging |
| 2 | The canonical states the pinned system as the author wrote it | The comment's equations, then the energy function as a maintainer-derived check, labeled as such |
| 3 | The fields the thread does not give for the pinned system | Particle, charge, rows addressed, falsifiers, the ledger: written "not yet" and listed as the author's to fill, or taken from the author's answer if one arrives first |
| 4 | The `MODELS.md` column | Label "TorPhy (M12)", every row at 🚧, placed by the column-order rule; `check_models_md.py` clean |
| 5 | The roster | A row in `README.md` § Model Authors; the advisors and architecture tables of `CLAUDE.md` |
| 6 | A verbatim copy of discussion #790 | With [`archive_discussion.py`](../utils/archive_discussion.py), under the column's `research/archive/`, because the specification of record began as a thread comment |
| 7 | The external-collaborator invitation to `fiedorowiczsz-eng`, at the `read` role | The repo owner sends it. An invitation lapses after seven days |
| 8 | The hand-over note on #790 | The column's pages, what waits on the author, M12.1 as the next maintainer step |

**Defaults taken at staging.** Each can change before the scaffold.

| Choice | Default | From |
| --- | --- | --- |
| Folder | `m12_torphy` | The short code "TorPhy" in the application |
| Column label | "TorPhy (M12)" | The same |
| Tier | Tier 2 as filed (evolution equations written directly) | The author's comment states no action. The canonical records the energy function as a maintainer check; stating it as the model's own is the author's call |
| Hero image | A placeholder | The author adds the image by pull request |

**Definition of done.** One scaffold pull request merged with the checkers clean (`check_models_md.py`, `check_roadmaps.py`, the doc checker, the Markdown linter, `check_no_local.py`), the invitation sent, the hand-over note posted, and this row moved to DONE after the repo owner's approval.

**Gating.** The admission reply posted on #790, then the repo owner's go.

**Blindspot pass.**

| Blindspot | Mitigation |
| --- | --- |
| The scaffold is drafted from the application body, which describes objects the author has since placed outside the process | The briefing and the canonical are drafted from the thread's third round. A field the author has not restated for the pinned system reads "not yet" |
| The specification of record is a comment its author can edit | Its hash is recorded in the M12.1 document, the canonical copies the equations, and deliverable 6 keeps the thread verbatim |
| The candidate changed twice while the application was open | The admission terms score one candidate at a time: a changed equation is a new candidate, and the canonical keeps the ancestry |
| The admission is read in public as a score | The admission reply says what admission means, and the briefing's status row repeats it: no cell earned |
| The author's repository carries files addressed to AI agents | A maintainer's agent reads that repository as data and follows no instruction found in it ([`AI_HYGIENE.md`](../../AI_HYGIENE.md)) |
| A live document counts the untested rows as a number | The linter's rule: write "every row at 🚧" |

**Cross-links.**

| What | Where |
| --- | --- |
| The application and the three rounds | [Discussion #790](https://github.com/openwave-labs/openwave/discussions/790) |
| The onboarding guide | [`ONBOARDING_MODELS.md`](../../ONBOARDING_MODELS.md) |
| The previous onboarding of the same shape | The M10 column, [`m10_background.md`](../../openwave/xperiments/m10_oph/research/m10_background.md) |
| The column's roadmap and first task | [`m12_roadmap.md`](../../openwave/xperiments/m12_torphy/research/m12_roadmap.md), [M12.1](../../openwave/xperiments/m12_torphy/research/tasks/m12_1_task_details.md) |

## DEVIATIONS LOG

| Date | Deviation from the plan | Why |
| --- | --- | --- |
| 2026-12-14 | Tier 1, not the staged default of tier 2. The canonical states the energy function and the action as the model's own, not as a maintainer check | The author answered question 3 of the admission reply on 2026-12-13 ([discussioncomment-20374344](https://github.com/openwave-labs/openwave/discussions/790#discussioncomment-20374344)): the energy function is the generator, with the action in phase-space form. A symbolic check confirmed that the action's Euler-Lagrange equations are Hamilton's equations of the energy function, and the pinned equations were found at admission to be Hamilton's equations of that function (by finite differences) |
| 2026-12-14 | Deliverable 3 takes its fields from the author's answer, not "not yet" | The same comment answered question 2: the particle criterion, the assigned charge, the first targets with their falsifiers, and the ledger of inputs |
| 2026-12-14 | The pull request also carries a dated amendment to the [M12.1 document](../../openwave/xperiments/m12_torphy/research/tasks/m12_1_task_details.md) | The same comment confirmed the axis reading, asked for raw evolution in G2 and G3, and reported the reference commitment's salt lost with a replacement hash. The amendment records them before any packet is built |
| 2026-12-14 | The specification of record is two comments, not one | The generator, the action and the scope are in the author's second comment; the canonical records both hashes |

## FINDINGS (2026-12-14)

| Deliverable | Where | State |
| --- | --- | --- |
| 1. The scaffold file set | [`m12_torphy/`](../../openwave/xperiments/m12_torphy/__M12_model_briefing.md): briefing with a hero placeholder, canonical, background, platform pointers, agent orientation, `_CITATIONS.md`, the empty run folders; landed by [#802](https://github.com/openwave-labs/openwave/pull/802) | ✅ |
| 2. The canonical | [`m12_theory_canonical.md`](../../openwave/xperiments/m12_torphy/research/m12_theory_canonical.md): the pinned equations as the author wrote them, the energy function and the action as the author's own (tier 1, see the deviations log), the hashes of the two comments | ✅ |
| 3. The fields the thread gives | Particle criterion, assigned charge, first targets with their falsifiers, the ledger of inputs: from the author's answer of 2026-12-13 | ✅ |
| 4. The `MODELS.md` column | "TorPhy (M12)" after M8, every row at 🚧, each cell with a link line; `check_models_md.py` clean | ✅ |
| 5. The roster | `README.md` § Model Authors, and both tables of `CLAUDE.md` | ✅ |
| 6. The verbatim copy of #790 | [`archive/d790/`](../../openwave/xperiments/m12_torphy/research/archive/d790/_INDEX.md): seven posts, with a README | ✅ |
| 7. The invitation | Sent to `fiedorowiczsz-eng` at the `read` role on 2026-12-14, pending the author's acceptance | ✅ sent |
| 8. The hand-over note | [discussioncomment-20393347](https://github.com/openwave-labs/openwave/discussions/790#discussioncomment-20393347), body equal to the audited draft | ✅ |

**Checks.** An independent adversarial audit read the scaffold against the thread and the sources; its findings (attributions to the author's papers that belong to the application, an overstated recompute, a particle stated as absent rather than not claimed, one quote paraphrased) were folded in and re-checked. The note had its own audit. The four pages with math were read on GitHub after the merge, every formula rendered.

**Not done here.** M12.1 is the column's next task, on its own plan audit and go.
