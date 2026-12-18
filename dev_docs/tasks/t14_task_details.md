# T14: A checker job on every pull request

> Platform task **T14**. Status: 🚧 **STAGED 2026-12-18**, for later, on the repo owner's decision · Roadmap: [`../platform_roadmap.md`](../platform_roadmap.md) · The checkers: [`../utils/`](../utils) · The review procedure they serve: [`../PR_REVIEW_STANDARDS.md`](../PR_REVIEW_STANDARDS.md).

## PLANNING

**Scope.** At staging, the `main protection` ruleset required a pull request, an approving review from a code owner and one status check, the DCO sign-off. The four checkers of [`dev_docs/utils/`](../utils) ran in two places only: in the `.githooks/pre-commit` hook of a clone whose owner has set `core.hooksPath` ([`CONTRIBUTING.md`](../../CONTRIBUTING.md)), and by hand at a maintainer's review. A pull request from a clone without the hook path therefore reached review with none of them run. This task adds a GitHub Actions job that runs the checkers on every pull request, so the result is on the pull request before anyone reads it.

**Why it files here.** The ownership test of [§ CONVENTIONS](../platform_roadmap.md#conventions): the checkers and the merge rules are tooling that every column shares.

**What the job runs.**

| Checker | What it guards | Mode for the job |
| --- | --- | --- |
| [`check_models_md.py`](../utils/check_models_md.py) | The cell budget and the derived tables of [`MODELS.md`](../../MODELS.md) | Whole file |
| [`check_roadmaps.py`](../utils/check_roadmaps.py) | The word budgets and row shapes of [`ROADMAP_STANDARDS.md`](../ROADMAP_STANDARDS.md) | Every roadmap |
| [`check_file_size.py`](../utils/check_file_size.py) | The 1 MB cap per committed file | The pull request's range |
| [`check_no_local.py`](../utils/check_no_local.py) | No machine-local absolute path in committed content | The pull request's changed files |

**What was measured at staging (2026-12-18).** `check_models_md.py` and `check_roadmaps.py` exited clean on the tree. `check_file_size.py` exited clean on the range ahead of `main`. `check_no_local.py --tracked` did not: it reported 328 lines in six tracked files, all under one column's research folder and already on `main`. A job that ran the path check on the whole tree would therefore fail on every pull request, whatever the pull request changed.

**Deliverables.**

| # | Item | Notes |
| --- | --- | --- |
| 1 | A workflow under `.github/workflows/` triggered by `pull_request` | Never `pull_request_target`: the job reads a contributor's branch and must hold no secret and no write token |
| 2 | The four checkers run as one job with a fixed name | A ruleset requires a check by name, and a job skipped by a condition counts as passed, so the job carries no condition |
| 3 | The path check and the size check run on the pull request's own changes | The whole-tree path check is not clean, see above |
| 4 | A decision on the 328 existing lines | Three routes: a per-line `allow-local-path` waiver, a `<repo>/` placeholder rewrite by the column's author, or leaving them as they are. The files belong to a column with an author, so the author is asked first |
| 5 | A paragraph in [`CONTRIBUTING.md`](../../CONTRIBUTING.md) and a line in [`PR_REVIEW_STANDARDS.md`](../PR_REVIEW_STANDARDS.md) | What the job checks, how to run the same checks before pushing, and that the local hook stays the earlier line of defense |
| 6 | The job starts advisory | Visible on the pull request, not required for a merge. Making it required is a change to the ruleset, which the repo owner makes after the job has run on real pull requests |

**Defaults taken at staging.** Each can change before the work starts.

| Choice | Default | From |
| --- | --- | --- |
| Runner | GitHub-hosted, the standard Linux image | The checkers use the Python standard library only, to be confirmed at the start |
| Trigger | Every pull request against `main` | The ruleset protects `main` only |
| First state | Advisory | A red mark on a contributor's pull request for something a maintainer edit fixes today is a cost paid by the contributor |
| The Markdown linter and the doc checker | Not in the first version | The doc checker is not a file of this repository, and the linter is named in [`CLAUDE.md`](../../CLAUDE.md) without a pinned tool |

**Definition of done.** The workflow merged, a test pull request carrying one deliberate violation per checker shown failing and then passing once fixed, the two documents updated, the decision on the existing lines recorded here, and this row moved to DONE after the repo owner's approval. Whether the job becomes required is recorded as a dated line here when the repo owner decides it.

**Gating.** The repo owner's go.

**Blindspot pass.**

| Blindspot | Mitigation |
| --- | --- |
| A workflow that runs a contributor's code with repository secrets | The `pull_request` trigger, read-only permissions declared in the workflow, no secret referenced, and the checkers taken from the base branch so a pull request cannot rewrite the check that judges it |
| The job passes because it did not run | A fixed job name, no condition, and deliverable 2's test pull request |
| A checker that passes on an empty selection | `check_no_local.py --require-files` exists for this case; the other three are checked for the same behavior at the start |
| The job replaces the review | It does not: the checkers verify form (budgets, sizes, paths), and the claim-to-artifact recompute of [`PR_REVIEW_STANDARDS.md`](../PR_REVIEW_STANDARDS.md) stays a maintainer's work |
| The terms a maintainer's local hook guards are listed in a public workflow | The job runs the tracked checkers only. A hook a maintainer installs under `$GIT_DIR/hooks/` is never part of it |
| A required check blocks the repo owner's own pull requests on a runner outage | The advisory start, and the ruleset's existing bypass for pull requests |

**Cross-links.**

| What | Where |
| --- | --- |
| The hook that runs two of the checkers locally | `.githooks/pre-commit`, enabled per clone as [`CONTRIBUTING.md`](../../CONTRIBUTING.md) describes |
| The rule the path check enforces | [`CLAUDE.md` § No machine-local paths](../../CLAUDE.md#no-machine-local-paths-mandatory) |
| The code-owner rule the ruleset applies | `.github/CODEOWNERS` |
| The review procedure | [`PR_REVIEW_STANDARDS.md`](../PR_REVIEW_STANDARDS.md) |

## DEVIATIONS LOG

| Date | Deviation from the plan | Why |
| --- | --- | --- |

## FINDINGS

None yet: the task is staged.
