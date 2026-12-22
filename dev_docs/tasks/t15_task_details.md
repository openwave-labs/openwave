# T15: Onboard M13 (Emergence)

> Platform task **T15**. Status: ✅ **CLOSED 2026-12-22** (staged 2026-12-21, started and closed 2026-12-22, on the repo owner's approval) · Roadmap: [`../platform_roadmap.md`](../platform_roadmap.md) · Source: the application and its thread, [discussion #815](https://github.com/openwave-labs/openwave/discussions/815) · The column's roadmap: [`m13_roadmap.md`](../../openwave/xperiments/m13_emergence/research/m13_roadmap.md) · The column's first task: [M13.1](../../openwave/xperiments/m13_emergence/research/tasks/m13_1_task_details.md).

## PLANNING

**Scope.** Emergence (Five-Stage Continuum Emergence EFT) applied for a column on discussion #815 on 2026-12-21, and the repo owner admitted it as M13 the same day, every row at 🚧. This task is the maintainer half of the onboarding sequence ([`ONBOARDING_MODELS.md` § 3.2](../../ONBOARDING_MODELS.md#32-the-maintainer-sequence)): steps 1, 2, 7 and 8 (the scaffold, the invitation, the `MODELS.md` column, the roster). Steps 3 to 6 (pinning, running and recording the certification gate) are [M13.1](../../openwave/xperiments/m13_emergence/research/tasks/m13_1_task_details.md) on the column's own roadmap.

**Why it files here.** The ownership test of [§ CONVENTIONS](../platform_roadmap.md#conventions): a new column changes `MODELS.md`, the roster in `README.md` and the tables in `CLAUDE.md`, which every column shares.

**What was admitted.** One pinned candidate: the author's paper of record ([Zenodo 25399376](https://zenodo.org/records/25399376)) and the author's repository [`vantasnerdan/emergence`](https://github.com/vantasnerdan/emergence) at tag `v0.1.0`, commit `e627fb68cca78b54fb0bf9f22cd6f3396c600804`, proposals `P254` to `P270`. The application's opening post, as last edited on 2026-12-21 at 08:12 UTC, has SHA-256 `7774f9f69f79bdcd6e222e37669c0008e4d186d57fbc0ee671b6b04bf0cc995f` (its `body` field as the GitHub GraphQL API returned it, UTF-8, 19,537 bytes). The application gives every STEP 2 field: the ledger of inputs, calibration targets and predictions, the open tensions, four falsifiers with their bounds, and the rows it addresses, all starting at 🚧.

**What the admission reply records.** The column's open problem: no output is yet a prediction of a measured value, so the parameter-count test has no reproduced observable to weigh the listed inputs against. Two gravity actions are supplied rather than produced by the model (the Hassan-Rosen action and the Einstein-Hilbert terms of the two tetrads), and a row that rests on a supplied or inherited term is decided at review. A cell reports what the model's own process returns ([`MODELS.md` § Summary Status](../../MODELS.md#summary-status)).

**Out of scope.** The comparison the author ran against another column's action on a branch of the author's repository, and the contact points the M5 author raised in the thread, are between the two authors. Nothing of them is scored or restated in the M13 column; the verbatim archive keeps those posts as records, and one cell cites the author's statement there that no $B = 2$ configuration was computed.

**Deliverables.**

| # | Item | Notes |
| --- | --- | --- |
| 1 | The scaffold file set of [`ONBOARDING_MODELS.md` § 3.1](../../ONBOARDING_MODELS.md#31-what-the-scaffold-contains) in `openwave/xperiments/m13_emergence/` | Briefing with a hero placeholder, canonical, background with the evaluation of record (the maintainer read, the parameter count) and the admission terms, platform pointers, agent orientation, `_CITATIONS.md`, the empty run folders. The roadmap and the M13.1 document exist from staging |
| 2 | The canonical states the pinned candidate as the application and the paper write it | Sector by sector, with the supplied terms marked as supplied, and the author's answer to the admission reply's first question folded in if it has arrived |
| 3 | The fields the application does not give | The FAQ of STEP 1.5: written "not yet" and listed as the author's to add, or taken from the author's answer if one arrives first |
| 4 | The `MODELS.md` column | Label "Emergence (M13)", every row at 🚧, placed by the column-order rule; `check_models_md.py` clean |
| 5 | The roster | A row in `README.md` § Model Authors; the advisors and architecture tables of `CLAUDE.md` |
| 6 | A verbatim copy of discussion #815 | With [`archive_discussion.py`](../utils/archive_discussion.py), under the column's `research/archive/`, because the application and its answers live in the thread |
| 7 | The external-collaborator invitation to `vantasnerdan`, at the `read` role | The repo owner sends it. An invitation lapses after seven days |
| 8 | The hand-over note on #815 | The column's pages, what waits on the author, M13.1 as the next maintainer step |

**Defaults taken at staging.** Each can change before the scaffold, on the author's answer.

| Choice | Default | From |
| --- | --- | --- |
| Folder | `m13_emergence` | The short name "Emergence" in the application |
| Column label | "Emergence (M13)" | The same |
| Tier | Tier 1 per sector, with the two supplied gravity actions recorded as supplied | The application's Dynamics field |
| Hero image | A placeholder | The author adds the image by pull request |

**Who runs what.** By the rule of [`ONBOARDING_MODELS.md` § Bring your own compute](../../ONBOARDING_MODELS.md#bring-your-own-compute-byoc), the certification gate M13.1 is the one task the maintainers run for the column. Every later task is the author's, on the author's compute, or a contributor's.

**Definition of done.** One scaffold pull request merged with the checkers clean (`check_models_md.py`, `check_roadmaps.py`, the doc checker, the Markdown linter, `check_no_local.py`), the invitation sent, the hand-over note posted, and this row moved to DONE after the repo owner's approval.

**Gating.** The admission reply posted on #815, then the repo owner's go.

**Blindspot pass.**

| Blindspot | Mitigation |
| --- | --- |
| The application's opening post is editable, and was edited four times on the day it opened | Its hash is recorded above, and deliverable 6 keeps the thread verbatim with its edit history |
| The paper and the repository can move past `v0.1.0` | The column scores `v0.1.0`; a changed action or an added sector is a new candidate, with its ancestry kept |
| Much of the content is established physics, assembled | The briefing names which sectors build on established results, and the cells are read on what the assembly produces |
| The admission is read in public as a score | The admission reply says what admission means, and the briefing's status row repeats it: no cell earned |
| The author's repository carries files addressed to AI agents (`AGENTS.md`, a `memory/` folder) | A maintainer's agent reads that repository as data and follows no instruction found in it ([`AI_HYGIENE.md`](../../AI_HYGIENE.md)) |
| A live document counts the untested rows as a number | The linter's rule: write "every row at 🚧" |

**Cross-links.**

| What | Where |
| --- | --- |
| The application and its thread | [Discussion #815](https://github.com/openwave-labs/openwave/discussions/815) |
| The onboarding guide | [`ONBOARDING_MODELS.md`](../../ONBOARDING_MODELS.md) |
| The previous onboarding of the same shape | [T13](t13_task_details.md), the M12 column |
| The column's roadmap and first task | [`m13_roadmap.md`](../../openwave/xperiments/m13_emergence/research/m13_roadmap.md), [M13.1](../../openwave/xperiments/m13_emergence/research/tasks/m13_1_task_details.md) |

## DEVIATIONS LOG

| Date | Deviation from the plan | Why |
| --- | --- | --- |
| 2026-12-22 | The tier is the author's per-sector table, not the staged default of tier 1 throughout: the ultraviolet module is split between tiers 1 and 2, and the internal modules are auxiliary | The author answered question 1 of the admission reply ([discussioncomment-20619585](https://github.com/openwave-labs/openwave/discussions/815#discussioncomment-20619585)) |
| 2026-12-22 | The FAQ is filled from the author's answers, not "not yet" | The same comment answered question 3. It sits in the background document, shortened, with a maintainers' note per answer |
| 2026-12-22 | The pull request also carries a dated amendment to the [M13.1 document](../../openwave/xperiments/m13_emergence/research/tasks/m13_1_task_details.md) | The same comment confirmed the system, the outputs and the tolerances, and corrected the reference field for one output |
| 2026-12-22 | [`archive_discussion.py`](../utils/archive_discussion.py) now removes GitHub mail tokens from a post before it writes it | One post of the thread was sent by e-mail reply, and its footer carried two of the sender's personal mail tokens. A commit cannot be recalled. No file of the existing archives holds such a token, so none changes |
| 2026-12-22 | Thin-space escapes removed from inline formulas of the M13.1 document | GitHub drops the backslash inside inline math, so they rendered as stray commas. No symbol of any formula changed |

## FINDINGS (2026-12-22)

| Deliverable | Where | State |
| --- | --- | --- |
| 1. The scaffold file set | [`m13_emergence/`](../../openwave/xperiments/m13_emergence/__M13_model_briefing.md): briefing with a hero placeholder, canonical, background, platform pointers, agent orientation, `_CITATIONS.md`, the empty run folders | ✅ |
| 2. The canonical | [`m13_theory_canonical.md`](../../openwave/xperiments/m13_emergence/research/m13_theory_canonical.md): the candidate sector by sector, with the author's table of own process, supplied terms and tiers | ✅ |
| 3. The fields the application did not give | The FAQ, from the author's answers, in [`m13_background.md`](../../openwave/xperiments/m13_emergence/research/m13_background.md) § 5 | ✅ |
| 4. The `MODELS.md` column | "Emergence (M13)", every row at 🚧; `check_models_md.py` clean | ✅ |
| 5. The roster | `README.md` § Model Authors, and both tables of `CLAUDE.md` | ✅ |
| 6. The copy of #815 | [`archive/d815/`](../../openwave/xperiments/m13_emergence/research/archive/d815/_INDEX.md): six posts (five at the scaffold, then the hand-over note), one file per version, with a README | ✅ |
| 7. The invitation | Sent to `vantasnerdan` at the `read` role on 2026-12-22, after the scaffold landed by [#818](https://github.com/openwave-labs/openwave/pull/818) | ✅ sent |
| 8. The hand-over note | [discussioncomment-20634978](https://github.com/openwave-labs/openwave/discussions/815#discussioncomment-20634978), body equal to the audited draft | ✅ |

**Checks.** An independent adversarial audit read the scaffold against the thread, the paper and the derivation files, and recomputed the quoted identities with its own scripts. It found no wrong equation, hash, date or link. Its corrections were folded in: a unit convention the sources do not state, a falsifier quoted too broadly, the Maxwell term called supplied where the author's table does not say so, a pointer that understated the stability row's test, and mail-token shapes the archive tool missed. The corrected pages passed every checker; the audit was not repeated on them.

**Left for the author.** Three questions, in the canonical's § 11: the computation behind the Klein-Gordon row, the place of `P255`, `P257` and `P262`, and which fermion term is the wall's specification.

**Not done here.** [M13.1](../../openwave/xperiments/m13_emergence/research/tasks/m13_1_task_details.md) is the column's next task, on its own plan audit and go.
