# Earning a Mark: a Guide for Model Authors

> For an author, or an author's AI agent, who plans a run aimed at a row of [`MODELS.md`](../MODELS.md). Read it when a task is being planned and again before a pull request is opened. It gathers what the published texts say about how a mark is earned, and turns the questions a review asks into things a plan can state beforehand. It adds no rule: a sentence in quotation marks is a published text, the others describe those texts or suggest how to use them, and where this guide and a text differ, the text governs. Drafted by an AI agent working for the maintainers, from the audit recorded in [T16](tasks/t16_task_details.md).

## Contents

| § | Section |
| --- | --- |
| 1 | [The texts that decide a mark](#1-the-texts-that-decide-a-mark) |
| 2 | [Declared or returned](#2-declared-or-returned) |
| 3 | [Validated, partial, negative](#3-validated-partial-negative) |
| 4 | [Designing the run](#4-designing-the-run) |
| 5 | [From plan to cell: the pull requests](#5-from-plan-to-cell-the-pull-requests) |
| 6 | [The rows, one by one](#6-the-rows-one-by-one) |
| 7 | [What the texts leave open](#7-what-the-texts-leave-open) |

## 1. The texts that decide a mark

Gate E of the review standards says how a mark is read: "A mark is read off the published texts: the bar, the row's test, and the line of the cell that says what the row still needs. A row moves when the registered run delivers that line as written and the line is itself within the bar. Where a clause is delivered only in part, or as a looser reader reads it, the row stays, the cell names the clause, and the review says so. A review does not state a mark as a judgment of the maintainers: a maintainer compares with the published rules and is not the judge."

Read each of these for the row before a run is designed.

| Text | Where | What it gives |
| --- | --- | --- |
| The bar | [`MODELS.md` § Summary Status](../MODELS.md#summary-status), the paragraph "The bar, one for every column" | What each mark means, for every row and every column |
| The row's test | [`MODELS.md` § Simplest Test per Criterion](../MODELS.md#simplest-test-per-criterion) | "The cheapest concrete experiment that would earn each row". Where a test names a mechanism or a route, "neither is required" |
| The regime | the last column of the matrix, defined under the bar | `static`: "the row can be earned without time evolution, from a state the model's own process selects and the structure of that state"; `dynamic`: "it cannot"; `both`: "the row has both sub-questions" |
| The cell's line | the tail of the column's own cell that opens "→ moves with", "moves back with" or "moves down with" | Where a review has written one: "A cell below ✅ says what it moves back with, a cell at ✅ what it moves down with". Many cells carry none; the bar and the test are then what the result is read against |
| The same row in the other columns | the per-model tables | How the row has been worded elsewhere. Another column's line does not bind a column: the approval of [#870](https://github.com/openwave-labs/openwave/pull/870) quotes three of them "to show how the row is worded elsewhere". A review still sets a proposed mark beside the line of every cell on the row, so they are worth reading |
| Gate E | [`PR_REVIEW_STANDARDS.md` § 7](PR_REVIEW_STANDARDS.md#7-gate-e-modelsmd-cell-changes) | The rule quoted above, and what a review does with each kind of cell change |

The bar, in its own words: "**✅ validated**: the property comes out of that process and meets the row's test. **⚠️ partial**: it comes out with something still supplied (a value the model is calibrated to earns nothing by itself; a state the process returns once that value is set can), or with part of the row open. **🚧 not yet tested**: nothing runnable returns it yet, whatever the model declares."

A mark is read off the bar; the shorter status legends on other pages summarize it. Two things to know about a line. Meeting it to the letter is not always enough: "A cell line that a run met to the letter and that proves wider than the bar is reworded in the open, and the review says that the change is the maintainers'". And most lines do not name the mark they lead to; where that matters to a plan, it is a question to put in the plan.

## 2. Declared or returned

The first question for a planned result is on which side of this sentence of the bar it falls: "A property fixed by what the model declares before any run (an assigned integer, a calibrated value, a symmetry of the declared field or cell) is recorded in the cell's text and earns no icon: a declared or installed source is inherited, and the row moves when its observable is computed on the model's own process in-platform."

The table quotes how the bar, cells and one review have worded it, each for its own row and column. They are examples of the bar being read, not further rules.

| Kind | As worded | Where |
| --- | --- | --- |
| An integer that the definition assigns | "The loads are integers by the carrier's definition, so quantization is declared, not an outcome" | M10, charge quantization, not yet tested |
| A value the model is calibrated to | "a value the model is calibrated to earns nothing by itself; a state the process returns once that value is set can" | the bar, in its sentence on partial |
| A symmetry of the declared cell | "Both follow from the cell's declared symmetry, for any rule that respects it" (of two readings taken under a half turn of the cell) | M10, spin-½ statistics, not yet tested |
| A property that every field of the declared kind has | "A class that every field of degree one has is fixed by the declared field, and relaxing a charge cannot change it" | the approval of #870, on M5's spin-½ row |
| A declared law, not run in-platform | "The Maxwell stencil is declared, so the row is inherited from the installed equations and is not an emergence claim" | M10, EM waves, not yet tested |
| The wave of a declared term, returned by a registered run | "a registered run that returns the wave of a declared term reads partial"; in the cell: "Maxwell is run, not recovered: the connection and the square of its curvature are declared" | the approval of #870; M5, EM waves, partial |
| The same declared term, on a row whose test does not ask that the law come out | Asked whether the declared connection and the square of its curvature count as "something still supplied": "Our reading, for the M5 cell on this action: they do not count." | the [review of the plan of M5.85](https://github.com/openwave-labs/openwave/pull/876#pullrequestreview-6580033625), section 3; M5, electric force |
| A declared integer, on a row whose line says what the process has to show | "Our reading: for this column the test asks nothing beyond what the M5 line names, and no clause is added to that line." | the same review, section 3; M5, charge quantization |

Whether a result is declared or returned is not always plain before a run (§ 7). The closest author-facing texts on what a model puts in are [`ONBOARDING_MODELS.md` § 1.1 and § 1.2](../ONBOARDING_MODELS.md#11-the-one-question-that-matters-prediction-or-post-fit): prediction or post-fit, the ledger of inputs, calibration targets and predictions, and [the parameter-count test](../ONBOARDING_MODELS.md#the-parameter-count-test). A plan that carries that ledger for the row shows a review what is set and what is to come out.

## 3. Validated, partial, negative

| The texts say | For a plan |
| --- | --- |
| Validated: "the property comes out of that process and meets the row's test" | State which clauses of the test the run reads. Some tests offer alternatives with "or". The antimatter test names a "follow-on", which the task that wrote the tests records as "confirmed secondary" ([T1](tasks/t1_task_details.md)) |
| Partial: "with part of the row open" | State which clauses the run leaves unread, so that the result is not read as more. The place for it on a results page is the scope line of [Gate C, C9](PR_REVIEW_STANDARDS.md#5-gate-c-claim-to-artifact), "naming what the result licenses and what it does not" |
| Partial: "with something still supplied" | The bar does not list what counts. Cells have named, each for its own row: "J being supplied" (M5, de Broglie clock); "its value is source-set" (M7, charge quantization); "N_c = 3 and three meson anchors are supplied" (M13, baryons bound state). One reading says what does not count, for one cell (§ 7). State what the run is given |
| "a value the model is calibrated to earns nothing by itself" | Name every value that is set. The rest-energy test asks for "one anchor" and "a second quantity fixed by that anchor"; other tests do not say how many |
| Negative: "❌ is a result. It merges on the same evidence bar as a positive" | A run that shows a row is not met is a contribution, on the same footing |

Two tests end with a clause on a strength: "credited only when it follows from the model's own mechanism, never fitted" (electric force, Newton limit). For the electric force the approval of #870 read it as "the credit that the row's test keeps apart, whatever the mark".

## 4. Designing the run

Gates C and D of the review standards list what a review checks. The items below turn those checks to the author's side: each is something a plan can state before the run, so that the review finds it there. None is a requirement of the scorecard, and some decide whether a plan can merge: "an outcome with no verdict, or an arm that cannot start, is a blocking defect of the plan" (item 6).

| # | A plan can state | What a review does with it |
| --- | --- | --- |
| 1 | The row's test and, where the column's cell has a line, that line, each clause beside the registered line that reads it | [C10](PR_REVIEW_STANDARDS.md#5-gate-c-claim-to-artifact): "Where the plan quotes the sentence of a cell that it aims at, each clause of that sentence is set beside the line that reads it, at the review of the plan and from the programs" |
| 2 | For each state: how it starts, how long it is relaxed or evolved, and what the start already carries | C10: "how the state starts, how long it is relaxed, and how the reader classes its readings against the reader that the sentence refers to. A start that already carries the result, or a reader with a looser class, is named in that review, before the run" |
| 3 | For each reader: what it counts as the event, and what it does with a reading it cannot make | C10, as above. For one row the approval of #870 asked for exits "read so that a surface which cannot be read for another reason is not counted as cut" |
| 4 | That each line a script prints as passed can fail | [D10](PR_REVIEW_STANDARDS.md#6-gate-d-the-adversarial-pass): "Mutation-test every line a script prints as PASS: change the thing it checks to something wrong and confirm it goes red" |
| 5 | That each line can pass, with the solver and the reader that have to meet it | D15: "take each branch of each pass condition, name the solver and the estimator that will read it, and show that it can fire there" |
| 6 | A verdict for every outcome, and that every arm can start | D17: "construct outcomes and walk them through the verdict table" |
| 7 | Any symmetry of the setup that fixes a clause before a run | D17: "a clause that the symmetry decides tests the code and not the physics" |
| 8 | Which pass is scored | C10: "A plan also says which pass is scored: whether a second pass exists, what triggers it, and what it may change; where the plan names none, the first pass is the scored one" |
| 9 | The controls, the size of the known systematic error, the knobs, the convergence, the physical time of the run, and what would falsify the claim | Gate D, rows D3 to D9, ask each of these of a result |
| 10 | The numerical aids (damping, a sponge, friction, held faces) and the grids, boxes and spacings | Cells print them with the result, for example "in two boxes and at two spacings" and "under friction" (M5, charge quantization) |
| 11 | The regime of the row, against the kind of run planned | A `dynamic` row is one that cannot "be earned without time evolution" |

The artifacts that a result needs are in Gate C: something runnable behind every claim (C1), the analysis step (C2), a metric defined unambiguously (C4), the reproduction route (C6), and the scope line (C9).

## 5. From plan to cell: the pull requests

The scorecard describes a validation as "a runnable script + a short research note documenting pass/fail against one of the criteria". Gate E's rule speaks of "the registered run", and the [lessons log](PR_REVIEW_STANDARDS.md#14-lessons-log) of the review standards records runs whose plan was fixed in a pull request before running. Whether a mark needs such a plan is not written (§ 7), and no text prints the path as one procedure; its pieces are in the review standards, and the table gathers them.

| Step | What | Where it is written |
| --- | --- | --- |
| 1. The plan | A pull request with the plan, before the run, its instruments pinned and public, in the pull request or in the author's repository. It can carry the items of § 4, and any question on which the result's mark would turn. A pre-registration "caps near paper length, about 8,000 words", and work that a plan puts on the maintainers "binds only on explicit maintainer acceptance" | C10 on plans whose "instruments are pinned and public"; D15 and D17 on what is asked of a plan before it freezes; [§ 12.2](PR_REVIEW_STANDARDS.md#122-the-process-weight-budget-the-rule-for-ruling-less) on its length; [§ 4.1](PR_REVIEW_STANDARDS.md#41-the-commitment-sweep-and-the-loud-notification) on obligations |
| 2. The review of the plan | Reads the programs as well as the page, for the things quoted in § 4, items 1 to 3 | C10 |
| 3. The run | On the author's compute, or a contributor's. "A frozen document changes only by dated addendum", and since 2026-08-14 "only the pre-registered outcome matrix and commitments are append-only". A deviation goes into the deviations log | [`ONBOARDING_MODELS.md` § Bring your own compute](../ONBOARDING_MODELS.md#bring-your-own-compute-byoc); [§ 10.3](PR_REVIEW_STANDARDS.md#103-one-document-one-merge); [§ 12.1](PR_REVIEW_STANDARDS.md#121-finding-tiers-what-may-cost-a-round-adopted-2026-08-14); C10 |
| 4. The results | A pull request with the record and the findings. It may ask for a mark or for none: "The PR produces a result but proposes no cell change" is the "Correct default for an external contributor", and "The maintainer decides separately whether the result now merits a cell move" | Gate E; the reporting shape is [`METHOD_NOTE.md`](METHOD_NOTE.md) |
| 5. The review of the results | The icon is re-derived from the artifact: "A cell claim is not accepted on the PR body's description of the artifact". Where a row does not move, the review says what would move it, in its own body, and the cell says the same | Gate E |

A reviewed plan narrows what is read at the results and does not settle it: at #870 two rows stayed where they were on points that the review of the plan had not named. A pull request that "replaces the candidate a column is scored on" (a changed equation, an added term, a different lattice, a moved pin) is "A pull request of its own, with no task and no cell change in it". A model that is a spectral or eigenvalue problem with no time evolution can earn rows "for static observables only" ([`ONBOARDING_MODELS.md`, the fit scorecard](../ONBOARDING_MODELS.md#fit-scorecard)).

## 6. The rows, one by one

The tests are short, one line each. The table does not repeat them: read the test first, in [`MODELS.md`](../MODELS.md#simplest-test-per-criterion), then every cell of the row. For each row the table names what the test does not say, which a plan can state so that the review reads the result the way the author meant it.

| Row | Not said by the test: to state in the plan |
| --- | --- |
| Charge quantization | By which ways a split is attempted; whether the unit is returned or declared (§ 7) |
| Electron rest energy (mass) | Which second quantity the anchor fixes, and how closely it is to agree |
| de Broglie clock | Which of the three properties the run reads, and what is supplied |
| Particle stability | The state put forward as the particle; the length of the free evolution; the grids and boxes |
| Magnetic moment μ | The tolerance on g |
| Angular momentum J | What sets the unit ℏ |
| Spin-½ statistics | Which states the sign is read on |
| Antimatter + annihilation | The pair, and the dynamics under which it annihilates |
| Neutrinos | The scale that makes the state light |
| Neutrino oscillations | The tolerance on the angles |
| Lepton mass spectrum | Which masses are set and which come out; the tolerance on the ratios |
| Quarks | The mechanism named in the test is not required: what carries the fractional charge |
| Baryons: bound state | Whether the quark content is returned or supplied |
| Baryons: mass ordering + charge profile | Which particle the profile is read on |
| Baryons: exact masses | The inputs; the tolerance |
| Deuteron | What the quadrupole moment is compared with |
| Nuclear structure | Which of the three items the run reads |
| Mesons | Which states; how the strange decay is shown on a row whose regime is `static` |
| Dark matter | Which of the two alternatives |
| Electric force | How the far field comes to be in the state; the range of distances; whether the strength is an anchor (§ 7) |
| Lorentz covariance | The speeds read; the directions on the grid |
| Strong force: confinement | Which charges; the unit that turns the tension into GeV/fm; the tolerance |
| Running coupling | Which quantity is the coupling; the scales probed |
| Weak force: muon decay | Whether a rate is claimed |
| Weak force: beta decay | Nothing further |
| Gravity: Newton limit | The source of the field; whether the strength is an anchor |
| Gravity: local metric phenomena | Which of the phenomena; the source of the metric |
| Cosmology | Whether, and how closely, Λ is compared with measurement |
| EM waves | Whether the Maxwell term is declared (§ 2, last row of the table) |
| Quantum wave equation | Whether the wave operator is declared; on which state the dispersion is read |
| Orbital quantization | What the levels are read against |

## 7. What the texts leave open

The texts do not decide every case before a run, and no text says that a question put in a plan is answered at the review of the plan. An author can still put it there, so that it is on the record before the run. Gate E says of a question that the texts do not decide, and on which the mark does not turn, that it "is named as open in the review and listed with its commitments". A review of a plan can answer such a question: it then says what the row asks, as a reading of the maintainers stated in the open, and it promises no mark.

| Open | Where it is recorded |
| --- | --- |
| Where "declared" ends and "returned" begins, in general; what a declared law earns on a row whose test does not ask that the law be recovered, beyond the one cell read below; when a property put into the starting state counts as returned; whether a mark needs a plan fixed before the run; which governs where a cell's line asks more than the row's test | [T16](tasks/t16_task_details.md), § 2, findings A2, A3, A4, A5 and A9 |

Two questions were left open at the approval of #870, section 6, each with "It is read when such a result arrives". The plan of M5.85 put both on record before its runs, and the [review of that plan](https://github.com/openwave-labs/openwave/pull/876#pullrequestreview-6580033625), section 3, answered them. Each reading is made for one cell and moves no other.

| Question, in the words of #870 | The reading | Its scope |
| --- | --- | --- |
| "whether the declared connection and the square of its curvature count as "something still supplied" under the bar once the start no longer carries the field" | "Our reading, for the M5 cell on this action: they do not count." They stay recorded in the cell, and the strength stays the credit that the row's test keeps apart. It rests on the words of the tests: the test of EM waves says "Maxwell recovered", and the test of the electric force names no such clause | "The reading is made for the M5 cell on this action, where the charges are states of the model's own field. It moves no other cell, and each other cell of the row keeps the reason that it states" |
| "what else the row's test asks once both clauses are delivered, since the unit is declared here and the test says that a split is impossible" | "Our reading: for this column the test asks nothing beyond what the M5 line names, and no clause is added to that line." The integer stays recorded as declared. On a split the review repeats #870: "a split by another way is not read" | "This is a reading of the M5 line. It reads no other column's line, and those stand as written." |

## See also

| Doc | For |
| --- | --- |
| [`MODELS.md`](../MODELS.md) | The bar, the tests, the matrix and every cell |
| [`PR_REVIEW_STANDARDS.md`](PR_REVIEW_STANDARDS.md) | How a pull request is reviewed: Gate C (claim to artifact), Gate D (the adversarial pass), Gate E (cell changes) |
| [`ONBOARDING_MODELS.md`](../ONBOARDING_MODELS.md) | The path of a new column, who brings what, and the self-evaluation of what a model puts in |
| [`CONTRIBUTING.md`](../CONTRIBUTING.md) | Setup, the fork and branch flow, the sign-off, and how review works |
| [`METHOD_NOTE.md`](METHOD_NOTE.md) | The reporting standard for findings: equations first, then the map from equation to code |
| [`../CLAUDE.md`](../CLAUDE.md) | The doc map of the repository |
| [`tasks/t16_task_details.md`](tasks/t16_task_details.md) | The audit this guide came from: what the bar, the tests and the cells' lines leave open |
