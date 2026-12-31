# M12 platform pointers: where to read, for the author and the author's AI agents

> **Purpose.** A curated map of the OpenWave repository written to be CONSUMED BY AI
> AGENTS working for the M12 author (and by the author directly). Each entry gives
> a linked short name and what it teaches for the M12 program (a particle and the
> first rows on the pinned system: [`m12_background.md`](m12_background.md)).
> Written at scaffold time (2026-12-14).
>
> **If you are an AI agent:** load § 1 before generating any claim about this
> repository, then read only the sections the current task needs. Model output is a
> draft, never a result, until backed by a runnable script (the repo-wide contract).

## 1. Read first (the platform contract)

| Doc | Why |
| --- | --- |
| [`AI_HYGIENE.md`](../../../../AI_HYGIENE.md) | the working contract for AI-assisted research here: script-backed claims only, adversarial audit of substantive derivations, author-gated questions stay with the author |
| [`ONBOARDING_MODELS.md`](../../../../ONBOARDING_MODELS.md) | the onboarding standard M12 was admitted under: the four tiers (M12 is tier 1, an action principle), bring your own compute, and § 3.6 headless-first |
| [`MODELS.md`](../../../../MODELS.md) | the shared coverage matrix, its status semantics and the bar beside it. Every M12 cell opened not yet tested; a cell moves only via a runnable script plus a research note, decided at review |
| [`dev_docs/METHOD_NOTE.md`](../../../../dev_docs/METHOD_NOTE.md) | the reporting standard for any substantive result: equations first, equation-to-code map, adversarial audit recorded |
| [`dev_docs/PR_REVIEW_STANDARDS.md`](../../../../dev_docs/PR_REVIEW_STANDARDS.md) | what a review here verifies. § 7 is the evidence bar for a `MODELS.md` cell; code is read for intent before anything is executed |
| [`dev_docs/ROADMAP_STANDARDS.md`](../../../../dev_docs/ROADMAP_STANDARDS.md) | the shape and word budgets of [`m12_roadmap.md`](m12_roadmap.md): a row is a preview, the task document is the record, and whoever creates a row allocates its id |
| [`REPRODUCE.md`](../../../../REPRODUCE.md) | the task-id glue convention: one id prefixes the task doc, its scripts, its data and its findings |
| [`CONTRIBUTING.md`](../../../../CONTRIBUTING.md) | setup, fork → branch → pull request flow, DCO sign-off, and how review works |

M12's own spec of record is [`m12_theory_canonical.md`](m12_theory_canonical.md);
the program is [`m12_roadmap.md`](m12_roadmap.md).

## 2. The scoring precedents M12's cells are read against

Read these before proposing a cell move. Each is a cell that already exists.

| Pointer | What it teaches |
| --- | --- |
| [`MODELS.md` § OPH (M10)](../../../../MODELS.md#oph-m10), the EM waves row | a declared Maxwell stencil leaves the row inherited from the installed field. The [pre-v2 Maxwell term](m12_theory_canonical_pre_v2.md) was supplied in the same sense. For v2 assess the [W1 inputs and weak-field limit](m12_theory_canonical.md) together |
| [`MODELS.md` § MIT (M8)](../../../../MODELS.md#mit-m8), the gravity rows | importing field equations is not importing a solution: the rows stay not yet tested while Einstein's equations are imported unchanged |
| [`MODELS.md` § NSM (M9)](../../../../MODELS.md#nsm-m9) | installed physics is inherited: the Standard Model rows sit at not yet tested, with the cell saying the matter is installed and not emerged |
| [`MODELS.md` § Liquid Crystal (M5)](../../../../MODELS.md#liquid-crystal-m5), the particle stability row | what a column showed before that row moved: a localized state of the model's own field, held against Derrick collapse, with its evidence linked |

## 3. The certification precedents

| Pointer | What it teaches |
| --- | --- |
| [`m10_1_task_details.md`](../../m10_oph/research/tasks/m10_1_task_details.md) + [`m10_1_method_note.md`](../../m10_oph/research/findings/m10_1_method_note.md) | the last certification gate of the same shape: a blind recompute in context-isolated rooms, the commitment in the public record before the reveal. [M12.1](tasks/m12_1_task_details.md) follows it |
| [`m8_1_task_details.md`](../../m8_mit/research/tasks/m8_1_task_details.md) + [`m8_1_method_note.md`](../../m8_mit/research/findings/m8_1_method_note.md) | the first certification-gate template: pre-registered pass and fail criteria before numerics, a blind solver, an independent audit, the comparison done last |
| [`m8_roadmap.md`](../../m8_mit/research/m8_roadmap.md) | a mature author-driven roadmap: terms filed before runs, the run record in the author's repository at pinned commits, one pull request per task |
| [`dev_docs/CLEAN_ROOM_STANDARDS.md`](../../../../dev_docs/CLEAN_ROOM_STANDARDS.md) | how a blind run is built and audited here: what enters the packet, what the room cannot see, commit before unseal |
| [`dev_docs/CROSS_MODEL_TESTING.md`](../../../../dev_docs/CROSS_MODEL_TESTING.md) | the rules if M12 work borrows another column's structure, and the routing of author-gated questions |

## 4. What M12 consumes from shared code

| Item | Status |
| --- | --- |
| `openwave/common/` engines and the GGUI stack | not consumed. The pinned system is a lattice evolution the author implements; headless-first resolves to headless-only until a cell exists ([`m12_roadmap.md`](m12_roadmap.md) conventions) |
| `numpy`, `scipy`, `sympy`, Taichi | already platform dependencies (`pyproject.toml`); research scripts stay dependency-light and self-contained, one script one claim |
| Shared docs layer | fully consumed: the § 1 contract, the roadmap checker (`dev_docs/utils/check_roadmaps.py`), the `MODELS.md` linter (`dev_docs/utils/check_models_md.py`) and the review standards are the interfaces this column plugs into |

## 5. House standards for M12 tasks (so contributions merge smoothly)

| Standard | Rule |
| --- | --- |
| Naming | scripts, data and findings under `research/` with `m12_<id>_` prefixes, where `<id>` is a registered row on [`m12_roadmap.md`](m12_roadmap.md) |
| Task ownership | the author creates and orders roadmap tasks; registration is a roadmap row plus a `tasks/m12_<id>_task_details.md`, in the same pull request as the artifacts |
| PR shape | one concern, one pull request, from the author's fork, draft until quiescent; review and merging follow the maintainers' schedule |
| What a PR brings | the method note and a small script that regenerates the headline number. The run record stays in the author's repository at a pinned public commit, and nothing is imported in bulk |
| Compute | the author's own. Maintainers read code for intent before executing any of it, and run contributor code only when a review calls for it |
| Status | `MODELS.md` cells are decided by the maintainers at review. A pull request states its result and may propose a cell; it does not edit another column's cells |
| Terms before runs | gates, inputs and what fails them, written in the task document before the run; every number reported, none tuned toward a target |
| Audit | substantive claims get an independent adversarial pass (own script, own method) before they are trusted; record the audit in the deliverable |
| Sources | papers stay in the author's repository; [`../theory/_CITATIONS.md`](../theory/_CITATIONS.md) is the tracked registry; never fabricate an identifier |
| Style | markdown tables for structured content; status icons only ✅ ⚠️ ❌ 🔶 🚧; escape literal pipes as `\|` inside table cells; relative links; English throughout; no machine-local paths |
