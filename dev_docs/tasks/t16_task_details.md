# T16: The bar of the scorecard, read for what an author can know before a run

> Platform task **T16**. Status: 🚧 **STAGED 2026-12-31**, on the repo owner's decision · Roadmap: [`../platform_roadmap.md`](../platform_roadmap.md) · The scorecard: [`../../MODELS.md`](../../MODELS.md) · The task that wrote the bar: [T11](t11_task_details.md) · The task that wrote the tests: [T1](t1_task_details.md) · The review procedure: [`../PR_REVIEW_STANDARDS.md`](../PR_REVIEW_STANDARDS.md). This plan was drafted by an AI agent working for the maintainers.

## PLANNING

**The question.** Can an author read, before a run, what earns each mark of [`MODELS.md`](../../MODELS.md)? And is each mark within reach of some result, or does a text ask for more than a run can return?

**Why it is asked now.** A mark is read off three published texts: the bar, the test of the row, and the line of the cell that says what the row still needs. A maintainer compares a result with them and is not the judge ([`PR_REVIEW_STANDARDS.md`, Gate E](../PR_REVIEW_STANDARDS.md#7-gate-e-modelsmd-cell-changes)). That holds only as far as the texts decide. The texts were written at different times: the tests by [T1](t1_task_details.md), the bar by [T11](t11_task_details.md), and the cells' lines one review at a time. [T11](t11_task_details.md) re-read every validated cell under the bar; it did not ask whether the bar and the tests are themselves set so that an author can aim at them. The review of [pull request #870](https://github.com/openwave-labs/openwave/pull/870) met four places where they did not decide:

| What the review met | Where |
| --- | --- |
| A cell's line that a run met to the letter and that was wider than the bar | the spin row of M5; the line was reworded at that merge |
| Lines whose clauses two readers read in two ways | the charge quantization and electric force rows of M5 |
| A test that names several things and does not say whether validated needs all of them | "boosted states contract, c-limited", the Lorentz covariance row |
| No text on whether a field that the action declares holds a row at partial once everything else is returned | left open in section 6 of the approval of #870, for the electric force; a second question was left open there for charge quantization |

**The count at staging (2026-12-31).** Nine columns, 31 rows each, 279 cells: 4 validated (M5 three, M13 one), 48 partial, 8 negative, 219 not yet tested. The count alone does not say whether the bar is high or the columns are young; the task reads the texts to find out.

**Why it files here.** The ownership test of [§ CONVENTIONS](../platform_roadmap.md#conventions): the bar, the tests and the cell rules of the scorecard are shared by every column.

**What the task reads.**

| # | Text | Asked of it |
| --- | --- | --- |
| 1 | The bar (one paragraph under "Summary Status") | What "something still supplied" and "part of the row open" cover, each with a marked cell that shows it; what a declared term holds back and what it does not; whether the rule by which the review of #870 moved a row (the registered run delivers the cell's line as written, and the line is within the bar) belongs in the scorecard, in these or other words |
| 2 | Each of the 31 tests | Is it readable in one way; does it say what validated needs as against partial; can a result reach it, and can one miss it; where it names several things, are all of them needed |
| 3 | Each cell's line ("moves with", "moves back with", "moves down with") in every column | Is it within the bar; does it name a result and not a route; does it say which mark it leads to; does a looser reading of one of its clauses exist |
| 4 | The marks as they stand, row by row | Which rows carry a validated cell in any column and which in none; for a row with none, whether a text is the reason |
| 5 | The two questions left open in the approval of #870 | A proposed answer for each, tested against the cells that already carry a mark on the two rows |

**What the task is not.**

| Not | Because |
| --- | --- |
| A lowering of the bar by default | The finding may be that a text is unclear, too strict, too loose, or sound. Each is reported as found |
| A move of any icon | No cell changes inside the audit. A re-read of cells is the second part, after the repo owner's decisions on the texts, and covers every column under the same text |
| A run | Desk work on published texts and merged records. No script of a column is executed |
| A re-opening of the criteria set | The 31 rows stay. A row that is found unreachable is reported, and what to do with it is a decision of its own |

**Method.**

| Step | How |
| --- | --- |
| 1. Read | The five texts above, by an AI agent, into one table per text: the finding, the evidence (a quoted sentence, a cell, a merged review), and its class: sound, unclear, too strict, too loose |
| 2. Attack | Each finding goes to an independent agent on a different model, with a neutral brief, whose task is to refute it from the same texts |
| 3. Propose | For each finding that stands, a proposed wording. Each proposal is tested both ways before it is listed: every cell that already carries a mark on the row is set beside it, and a wording that would move one of them is listed with that cell |
| 4. Decide | The findings and proposals go to the repo owner, row by row. Nothing lands before the decisions |
| 5. Land | The decided texts in one pull request, with the linters of [`../utils/`](../utils) |
| 6. Re-read | The cells that a changed text touches, in every column, the rows of #870 first. The author of a column is asked on the rows of that column before a cell of theirs changes, as [T11](t11_task_details.md) did |

**Deliverables.**

| # | Item |
| --- | --- |
| 1 | The findings, in this document: one table for the bar, one for the tests, one for the cells' lines, one for the rows without a validated cell |
| 2 | The proposed wordings with the cells each was tested against |
| 3 | The repo owner's decisions, dated, in the Deviations Log or in a section of their own |
| 4 | The pull request with the decided texts |
| 5 | The list of cells to re-read, and the record of the re-read when it is done |

**Definition of done.** Every one of the 31 tests and every cell's line carries a finding; every finding has been attacked once; the decisions are recorded; the texts are merged; the re-read is either done and recorded or staged as a task of its own; the roadmap row is moved to DONE after the repo owner's approval.

**Budget.** A desk task with no compute: no core-hours. The cost is agent time and the repo owner's decisions, which are counted at the start from the number of findings that stand.

**Gating.** The repo owner's go.

**Blindspot pass.**

| Blindspot | Mitigation |
| --- | --- |
| The audit is run by the side that wrote the texts and applied them | Step 2: an independent agent on a different model attacks each finding. A column's author may challenge any finding on the pull request of step 5 |
| A wording is changed to fit one result | Step 3: each proposal is set beside every marked cell of its row, in every column, before it is listed |
| A changed text moves cells without their authors | Step 6: the author of a column is asked on the rows of that column first |
| The audit reads the texts and not how reviews applied them | The merged reviews that decided marks are part of the evidence of step 1, by pull request number |
| A row that no column can reach is kept because removing it looks like lowering the bar | Such a row is reported with the reason, and the decision is the repo owner's, apart from the audit |
| A rule changes while a pull request that depends on it is open | No text lands while a results pull request that asks for a mark is under review; the decided texts wait for its merge |

**Cross-links.**

| What | Where |
| --- | --- |
| The scorecard: the bar, the matrix, the tests, the cells | [`../../MODELS.md`](../../MODELS.md) |
| How a cell change is reviewed | [`../PR_REVIEW_STANDARDS.md`, Gate E](../PR_REVIEW_STANDARDS.md#7-gate-e-modelsmd-cell-changes) |
| The review that met the four places | [pull request #870](https://github.com/openwave-labs/openwave/pull/870), sections 4 to 6 of its approval |
| The earlier re-read of the validated cells | [T11](t11_task_details.md) |
| The criteria set and the tests | [T1](t1_task_details.md) |

## DEVIATIONS LOG

| Date | Deviation from the plan | Why |
| --- | --- | --- |

## FINDINGS

None yet: the task is staged.
