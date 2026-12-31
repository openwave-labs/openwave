# T16: The bar of the scorecard, read for what an author can know before a run

> Platform task **T16**. Status: ✅ **DONE 2026-12-31** (staged, run, reduced and closed the same day, on the repo owner's decisions) · Roadmap: [`../platform_roadmap.md`](../platform_roadmap.md) · The scorecard: [`../../MODELS.md`](../../MODELS.md) · The task that wrote the bar: [T11](t11_task_details.md) · The task that wrote the tests: [T1](t1_task_details.md) · The review procedure: [`../PR_REVIEW_STANDARDS.md`](../PR_REVIEW_STANDARDS.md). This plan was drafted by an AI agent working for the maintainers.

## PLANNING

> **Scope reduced on 2026-12-31, by the repo owner's decision, after the findings below.** The task makes clearer what an author has to do to earn a mark: how to design a run for a row and how to claim it in a pull request. Its product is a guide for authors, [`../SCORECARD_GUIDE.md`](../SCORECARD_GUIDE.md). The task examines no mark and re-reads no cell: the matrix stands as it is. Of the plan below, text 4 of "What the task reads", step 6 of the method and deliverable 5 no longer apply.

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
| 2026-12-31 | Step 3 proposes no changed wording of the bar, a test or a line. The guide quotes the texts as they stand and says what each leaves to the plan of a run | The reduced scope: a resource for authors, with the texts and the matrix unchanged |
| 2026-12-31 | The attack of step 2 refuted or qualified 42 of the 55 findings of the first draft. The findings below are the folded ones; the first draft is not kept in this record | The folds changed the substance of the two proposed answers of text 5, which are reported as open with two readings each |
| 2026-12-31 | The task is reduced to a guide for authors. No mark is examined, no cell is re-read, and the findings that set a present mark beside a text are taken out of this record. The re-read of step 6 is dropped | The repo owner's decision: the aim is to give authors what they need to design a run and to claim a row; the matrix stands as it is |
| 2026-12-31 | Rides this task, on the repo owner's request: the per-model tables of [`MODELS.md`](../../MODELS.md) are put in the order of the model IDs, and the rule is written beside the column-order rule, in Gate E and in the linter (check 8). Every section moved whole: the set of section digests is the same before and after, and one en dash in a moved line became a hyphen | A change of rank reordered whole sections and filled the diff of a mark with moved text. From now on a change of rank reorders the score-board and the matrix only |
| 2026-12-31 | The cells were read from [`MODELS.md`](../../MODELS.md) and the records named in § 6; the scripts and notes that the cells link were not opened | The task reads the texts an author meets before a run; whether a cell's evidence supports its mark is the re-read of step 6 |

## FINDINGS (2026-12-31)

> Steps 1 and 2 of the method, on [`MODELS.md`](../../MODELS.md) at commit `667ef293`. Read by an AI agent working for the maintainers; attacked by three independent agents on a different model, each with the same texts and a brief to refute; counts and quotations rechecked by a fourth agent with its own parser. No script of a column was run, no cell was changed, and no mark is proposed.

### 1. Summary

| # | Finding |
| --- | --- |
| 1 | The core of the bar holds and is within reach: a property that the declaration fixes earns nothing, and what the process returns earns the mark |
| 2 | An author cannot always read, before a run, on which side of that line a result falls. Two cases were decided or left open at a review: the spin row was "decided at the review of a registered run", and two questions were left open at #870 (§ 2, A3; § 6) |
| 3 | The bar gives the split that the tests do not print: every clause of a test for validated, some of them for partial ("or with part of the row open"). An author who reads a test alone does not meet it (§ 2, A1) |
| 4 | The sentence that moves a row (the registered run delivers the cell's line as written, and the line is within the bar) is in the review standards and not in the scorecard (§ 2, A2) |
| 5 | The tests are one clause each. Tolerances, anchors, mechanism words and the regime are where they leave an author without an answer; the readings that fill those gaps sit in single cells of single columns (§ 3) |
| 6 | 51 cells carry a line that says what the row needs, and 4 more say it in prose; 224 cells say nothing. 47 of the 51 lines do not name the mark they lead to (§ 4) |
| 7 | What follows from 1 to 6 is a guide for authors, not a change of any cell (§ 5, § 7) |

### 2. The bar

| ID | Finding | Evidence |
| --- | --- | --- |
| A1 | The bar decides what a test with an open clause earns: "or with part of the row open" is partial, and [T11](t11_task_details.md) applied it so ("The test's clause on a split is open"). The tests do not repeat it | Cells that print it: M13 mass ordering ("The mass ordering does not"), M13 nuclear structure ("No level or halo computed"), M5 neutrino oscillations ("Oscillation dynamics not yet run") |
| A2 | The bar ranks itself and the test ("meets the row's test"). The rank of a cell's line is in [Gate E](../PR_REVIEW_STANDARDS.md#7-gate-e-modelsmd-cell-changes) only: a row moves when the run "delivers that line as written and the line is itself within the bar". For a line that asks more than the test, no text says whether the test or the line governs | The scorecard links the review standards once, for the linter. The approval of #870 says of the rule: "How they are applied is printed in this form nowhere" |
| A3 | Where "declared" ends and "returned" begins has more than one reading before a run. "Something still supplied" has, in the cells, covered a constraint value, an external source, inputs, a declared term on a row that asks for the law, and a configuration chosen knowing the row. The bar's own examples and its parenthesis on calibration do not draw that line | Approval of #870, on the spin row: "Whether the class read on relaxed states is a measured sign that comes out of the model's own process, or is fixed by what is declared, is decided at the review of a registered run". M5 clock: "J being supplied". M7 charge: "its value is source-set". M13 baryons: "N_c = 3 and three meson anchors are supplied" |
| A4 | What a declared law earns when a registered run returns it is written for one case: "a registered run that returns the wave of a declared term reads partial". The tests differ in words: "Maxwell recovered" and "emergent ω² = k² + m²" ask that the law come out; "far-field 1/r potential at charge e" does not. No sentence of the bar says whether that difference decides | post of 2026-12-30, quoted in the approval of #870; tests |
| A5 | No text says when a property that is put into the starting state counts as returned. One cell carries the requirement for its own row: "the 1/d law on states whose far field is returned, not put in at the start" | M5 electric force |
| A6 | Numerical aids (damping, a sponge, friction) are not treated in the bar. Cells name them where a run used them | M5 charge: "under friction" |
| A7 | How many values may be set is said in the rest-energy test alone ("one anchor"). Limits for other rows sit in single lines of one column | M8 dark matter: "with a₀ set, ⚠️ at most"; M8 exact masses: "neither a calibration input" |
| A8 | The negative mark has no definition in the bar. The page says of it: "A ❌ is a result, not an embarrassment" | the bar; § Summary Count |
| A9 | Gate E speaks of "the registered run"; the bar says "in-platform" and does not define it. The scorecard does not say whether a mark needs a plan registered before the run, nor which action is "the model's own process" when a column has run several | the bar; Gate E |
| A10 | Wording: "earns no icon" while the cell carries the not-yet-tested icon; "a declared or installed source is inherited", whose meaning the sentence on not yet tested gives | the bar |

### 3. The 31 tests

The bar supplies the split that the tests do not print: every item of a test for validated, some for partial. Two tests add their own (the rest energy states the validated condition, spin-½ names the partial one). So a test with several items is not unclear for that alone. The table lists what each test leaves open beyond it. "In one cell" means that the reading exists on the page, in a single column's cell, and not in the test.

| # | Row | What the test leaves open | Evidence |
| --- | --- | --- | --- |
| 1 | Charge quantization | Whether the unit itself must come out, or only that a split fails. Open question of #870 (§ 6) | M8: "a whole unit the process returns and conserves. ✅ also needs the process to exclude a split into half units"; M10: "the unit as an outcome"; M13: "coming out in whole units while an attempt to divide it fails on converged grids" |
| 2 | Electron rest energy | Which second quantity, and how closely it must agree | M5's line names two quantities: "a charge whose size a run fixes, the same on two boxes and under the bound; then ħΩ/E = 1 on that state" |
| 3 | de Broglie clock | Which of its three properties partial needs. Two texts differ | T11: partial is "the clock exists as a state with J supplied"; M8's line puts "an oscillation at mc²/ℏ" first and "✅ also needs it to start itself and hold that frequency" |
| 4 | Particle stability | Duration, grids, perturbations, a control, and the size of the state. The block is the electron's and the state need not be one | What cells have read: M13 "two grids and boxes, compression, shear, lopsided kicks; without both stabilizers it collapses"; M12 "a localized core with finite size and excess energy in free evolution, after perturbations and as the box grows" |
| 5 | Magnetic moment | The tolerance of "g ≈ 2". The regime `dynamic` and M8's line read the Larmor response as needed; the test does not say it | M8: "with g read against 2 and its Larmor response tested" |
| 6 | Angular momentum J | What may be anchored so that ℏ/2 comes out and is not set. Two columns read the row in two ways | M5: "the state half", "J is constraint-carried"; M7: "ℏ/2 or ℏ is the units-contract decision"; M8: "returned, not declared" |
| 7 | Spin-½ statistics | The test's validated clause has no exclusion of a class that the declared field fixes; #870 added one to M5's line alone. No cell shows that a run can return that clause. The approval's finding is limited to one action | Approval of #870: "neither asks that the sign be selected by the dynamics as a step on top of the class"; M10: "Both follow from the cell's declared symmetry" |
| 8 | Antimatter + annihilation | How the radiation is to be identified. The follow-on is not required ([T1](t1_task_details.md)) | M13's line: "classified as annihilation to radiation"; M8's: "with charge and energy accounted for" |
| 9 | Neutrinos | The scale of "light" | M8: "a light neutral state released in a decay the dynamics carries" |
| 10 | Neutrino oscillations | The tolerance on the angles | M5 partial: "Oscillation dynamics not yet run" |
| 11 | Lepton mass spectrum | The tolerance on the ratios; which masses may be anchors | M5: "electron and muon fix a circulant, Koide imposed, the tau held out" |
| 12 | Quarks | The test is written in one column's mechanism, which the note above the table makes optional. The reading without it is in two cells | M8: "fractional charges the process returns on quark states it selects"; M4: "so the row's test is fractional charge inside the bound state" |
| 13 | Baryons: bound state | Whether "three-quark" is the reading or a named mechanism | M13's line: "three units of quark number are returned by the column's own process"; M8: "with three quarks' valence content" |
| 14 | Baryons: ordering + profile | The test does not print whose profile; the cells that say read the neutron's | M13, M8, M10 |
| 15 | Baryons: exact masses | A tolerance; how many inputs | M8: "neither a calibration input"; M10: "seven measured inputs" |
| 16 | Deuteron | Size. By its letter the mass clause is met by a binding fifty times the measured one | M13 partial: "bound by 116.5 MeV (measured 2.22)", line "of the measured order"; M8's line names no size |
| 17 | Nuclear structure | Nothing beyond the bar's split; two lines differ on the halos | M8 keeps "halo-nucleus lifetimes"; M13's line drops them |
| 18 | Mesons | The regime is `static` and the test asks for decays | test: "strange decays (Λ⁰ → p + π⁻)" |
| 19 | Dark matter | What ties "a stable neutral massive state" to dark matter. The regime is `static` and the test says "stable" | M8's line: "(with a₀ set, ⚠️ at most), or a stable neutral massive state it selects" |
| 20 | Electric force | What "credited" does to the mark, and whether "at charge e" needs a returned unit. Open question of #870 (§ 6) | Strength kept apart: approval of #870, M5, M10, and M8's own gravity line. Folded in: M8's line on this row ("with its strength α derived") |
| 21 | Lorentz covariance | Whether the first clause is met by a declaration, and how far "c-limited" must be read. On record since [T1](t1_task_details.md): "reword the simplest-test row, or split the criterion into equation-level and boosted-solution rows" | M8's line: "a returned state that, set moving, persists contracted by γ and stays c-limited, with no frame preferred at scales well below the arena's" |
| 22 | Confinement | The unit and tolerance of "~1 GeV/fm". The title and "(Cornell)" point to colour charges; one column reads like electric charges | M8, M10 read colour; M5: "like charges string-confined" |
| 23 | Running coupling | What separates a running coupling from a classical form factor with an onset at the core | M5: "audited as NOT a renormalized coupling or β-function"; M8's line: "read as a physical interaction strength" |
| 24 | Muon decay | Whether a rate belongs to the row; what counts as the neutral ejecta | M5: "Missing: any rate or coupling"; M8: "for the rate, a lifetime not supplied or fitted" |
| 25 | Beta decay | Nothing: parity is a deliberate clause ([T1](t1_task_details.md)) and the bar gives the split | M8's line carries it |
| 26 | Gravity: Newton limit | "credited", as row 20; what a declared gravity action earns when run (A4) | M8's line: "for the strength, G from its own mechanism, never fitted" |
| 27 | Gravity: metric | How many of the phenomena, and on what source | M8: "light bending, and gravitational time dilation or the Shapiro delay, computed on a metric sourced by returned configurations" |
| 28 | Cosmology | That Λ agree with measurement is not asked; the second clause is met by a page. Columns set their own limits | M5: "Λ_own = 0 exactly"; M8 names a threshold of its own |
| 29 | EM waves | Nothing: "recovered" is read in one sentence shared by three columns | M5, M13, M8: "a returned field whose equations are Maxwell's, with two transverse polarizations propagating at c" |
| 30 | Klein-Gordon | Nothing: "emergent" is read in one sentence shared by two columns | M13, M8: "with the relation and m returned, not installed" |
| 31 | Orbital quantization | "hydrogen-like" | M8's line: "read against hydrogen's −1/n² series" |

Further points on the tests as a set:

| Point | Evidence |
| --- | --- |
| Mechanism words stand in six tests, though "neither is required": "topological", "from internal circulation", "minima", "three-quark", "via the GEM route", "from standing waves" | the test table and its note |
| The regime and the test disagree on four rows: mesons (`static`, decays), dark matter and baryons bound state (`static`, "stable", while particle stability is `dynamic`), charge quantization (`static`, with a line that asks for exits) | matrix; tests |

### 4. The cells' lines

A line is a tail that opens "→ moves with", "moves back with" or "moves down with".

| Count | Value |
| --- | --- |
| Lines | 51: "moves with" 43, "moves back with" 7, "moves down with" 1; M8 31, M5 8, M13 8, M6 3, M10 1 |
| Requirements stated in prose | 4: three M10 cells ("What would move it: ...") and M4 running coupling ("Moves with an onset that M4's own equations compute") |
| Cells that state no requirement | 224 of 279; none in any cell of M7, M9, M12 |
| Other arrow tails | 23 (M4 13, M5 10): pointers to open work or to a record; two name a route |

| ID | Finding | Lines |
| --- | --- | --- |
| C1 | 47 of 51 lines do not name the mark they lead to. For 17 it can be read elsewhere (15 sit on a partial cell; "back" means back to validated for a cell that moved in T11). For 30 it cannot: M13 charge, 28 lines of M8, M5 Lorentz ("moves down with", no mark). M8 cosmology says "moves back with" and never carried a validated mark. M8 uses two conventions: a first step and "✅ also needs" (charge, clock), or the whole validated condition (rest energy) | named |
| C2 | Lines that can be delivered as written by a run whose result is bad, which matters because a row moves when the line is delivered | M5 Klein-Gordon ("a driven wave on the axis at ω = 4 whose phase advances or decays", and no ω² = k² + m²); M6 stability ("free evolution of the neutral profile"); M6 dark matter ("a stability run and the mass chain re-derived"); M8 magnetic moment ("with g read against 2 and its Larmor response tested"); M8 orbital ("read against hydrogen's −1/n² series"); M8 metric (no value asked); M13 nuclear ("compared with measurement") |
| C3 | Lines that name a route, a set-up or a procedure, where Gate E asks for a result | M5 charge ("the same ladder", "a reader that tells"); M5 Klein-Gordon (the set-up); M13 antimatter ("a head-on pair at a speed or separation not run before ... in a registered run whose grids, energy flux, taper and limits were fixed before it"); M13 deuteron ("in a registered run with every limit met"); M10 stability ("shown by what was known beforehand"); M8 stability ("on a route ruled on #512"); M8 cosmology ("its error budget frozen before scoring"); M8 Newton limit ("sourced by a stress tensor from the model's own mode content") |
| C4 | Lines that ask more than the row's test (A2) | M13 deuteron ("of the measured order"); M13 antimatter; M10 stability; M13 charge ("that the column offers as its carrier"); M8 electric force (α folded in); M8 running coupling; M8 antimatter ("with charge and energy accounted for"); M5 rest energy and M5 clock (two boxes, two spacings) |
| C5 | Lines that ask less than the row's test | M5 clock (no "self-starting"; it asks for ħΩ/E = 1 "at the physical J" while the cell says "J being supplied"); M5 Klein-Gordon; M13 nuclear structure (no halos); M6 stability; M6 EM waves; M5 electric force (the earlier line ended "with α not fitted", the merged one is silent on α and on "at charge e") |
| C6 | Lines on one row that differ between columns | Spin-½: M5's has "where the declared field does not fix it for every state", M8's has no such exclusion, M10's prose asks "a factor of two the process produces". Clock: M8 asks for the self-start, M5 does not. Deuteron: M13 asks a size, M8 none. Nuclear structure: M8 keeps the halos. Mass ordering: M8 "from no calibrated input", M13 a source "fixed without the neutron-proton difference". EM waves: M6's against the shared sentence. Klein-Gordon: M5's against the shared sentence. Electric force: α in M8's, apart elsewhere |
| C7 | Two lines of M5 name what the row "moves back with" while a question that the approval of #870 left open may hold the row where it is | M5 electric force; M5 charge quantization (§ 6) |
| C8 | One sentence shared by several columns works for Klein-Gordon ("with the relation and m returned, not installed"). The shared EM waves sentence has a looser reading: "a returned field whose equations are Maxwell's, with two transverse polarizations propagating at c" is close to what M13's cell already reports, and only the reach of "returned" separates them | M5, M13, M8 |

### 5. The marks as they stand: not part of the task

By the repo owner's decision of 2026-12-31 the task examines no mark and re-reads no cell. The matrix stands as it is, and nothing in this record bears on a present mark.

### 6. The two questions left open in the approval of #870

Neither is decided by a published text. Each has two readings. They bear on runs that are not yet planned. The approval says of each: "It is read when such a result arrives". No text says that a question put in a plan is answered at the review of the plan.

| Question | Reading 1 | Reading 2 |
| --- | --- | --- |
| Electric force: do a declared connection and the square of its curvature count as "something still supplied" once the start no longer carries the field? | Yes. The nearest published sentence is worded for the wave: "a registered run that returns the wave of a declared term reads partial" | No. The test asks "far-field 1/r potential at charge e" and has neither "recovered" nor "emergent" |
| Charge quantization: what else does the test ask once the clauses of a cell's line on a split are delivered? | Nothing else: the integer is recorded as declared, and what a process can return is that a split fails | The unit itself must come out, as two lines of the row say: "a whole unit the process returns and conserves"; "the unit as an outcome" |

### 7. What the task produces, and what is left to the repo owner

| # | Item | State |
| --- | --- | --- |
| 7.1 | A guide for authors, [`../SCORECARD_GUIDE.md`](../SCORECARD_GUIDE.md): the three texts that decide a mark, declared against returned, validated against partial, how to design a run so that each clause of a row is read by a line that can fail, how to carry it through a plan and a results pull request, and the 31 rows one by one with what each test leaves to the plan | done; approved by the repo owner on 2026-12-31 |
| 7.2 | The two questions of § 6 | open; by the approval of #870 each "is read when such a result arrives", unless the repo owner decides it earlier |
| 7.3 | Whether the scorecard itself should carry the sentence that moves a row, and whether a line should name the mark it leads to | not decided; the guide quotes the texts as they stand |
| 7.4 | The order of the per-model tables (see the Deviations Log) | done with this record: sections by model ID, the rule in [`MODELS.md` § Summary Count](../../MODELS.md#summary-count), a row of Gate E and check 8 of [`check_models_md.py`](../utils/check_models_md.py) |

### 8. The attack, and what was not checked

| Item | Record |
| --- | --- |
| The bar and the two questions (12 findings) | 2 stood, 8 qualified, 2 refuted: the finding that the core rule has one reading, and the proposed answer to the charge question, whose quotation of M8's line was cut |
| The 31 tests | 8 stood, 20 qualified, 3 refuted (rows 14, 18, 25): the split is given by the bar, and a reading that the draft called absent stood in another column's cell |
| The lines and the marks (12 findings) | 3 stood, 8 qualified, 1 refuted. The attack added the class of C2 and the four requirements in prose. The findings on the marks are not kept (§ 5) |
| The recount | 8 of 9 numerical claims matched; one was corrected. 45 of 50 quotations matched word for word, four differed by a capital or markup, and one was truncated and is restored |
| The guide | attacked twice by an independent agent on a different model. The first pass found sentences that no text backs, among them a promise that the review of a plan answers an open question, a definition of "something still supplied", and entries of the row table that asked more than their test; the guide was rewritten. The second pass found every quotation and link correct and listed 20 further points, of which 19 are folded; the fold of the second pass was checked by the writing agent only |
| Folded by | the writing agent; the folded text was not attacked a second time. The quotations added in the fold were each found in their source by script |
| Not checked | the scripts and notes behind the cells; merged reviews other than #870; `ONBOARDING_MODELS.md` and `CONTRIBUTING.md`, where an author may meet part of Gate E; the physics statements about what a declared term implies, which no computation tested |

## TASK REVIEW (2026-12-31)

**Task Duration:** 01:05 (from 2026-12-31 14:27 EST to 2026-12-31 15:32 EST)
**Usage Cap Triggered:** NO

**Results.**

- ✅ The bar, the 31 tests, the 51 lines of the cells and the review rules for a cell change were read, and the findings attacked by three independent agents on a different model; counts and quotations were rechecked by a fourth. 42 of the 55 findings of the first draft were qualified or refuted, and the folded findings are §§ 1 to 6 above.
- ✅ The task was reduced by the repo owner to what serves an author before a run. Its product is [`../SCORECARD_GUIDE.md`](../SCORECARD_GUIDE.md), linked from the doc map, the scorecard, the contributing, tutorial and onboarding pages, the README and the review standards.
- ✅ Riding the task: the per-model tables of [`MODELS.md`](../../MODELS.md) follow the order of the model IDs, with the rule in the scorecard, in Gate E and in the linter.

**Issues.** The first draft of the guide stated things that no published text says; an independent agent found them, the guide was rewritten, and a second pass found every quotation and link correct. The folds of that second pass were checked by the writing agent only.

**Deviations from plan.** As logged above: no re-read of any cell, no changed wording of the bar, a test or a line, and the section order as a rider.

**Action needed.** None on the maintainers' side. The questions of § 6 and § 7.3 stay open.

**Scope.** The audit read the texts an author meets before a run and the guide explains them; neither supports a claim about any present mark, and no script of a column was run.

**Findings.** The core of the bar is sound and within reach. What an author lacked was one page that gathers the texts a mark is read from and says what a plan can state beforehand; that page is the guide.

**Research docs created / updated.** [`../SCORECARD_GUIDE.md`](../SCORECARD_GUIDE.md) (new); this record; [`../platform_roadmap.md`](../platform_roadmap.md); [`../../MODELS.md`](../../MODELS.md) (section order, links); [`../PR_REVIEW_STANDARDS.md`](../PR_REVIEW_STANDARDS.md) (a Gate E row, links); [`../utils/check_models_md.py`](../utils/check_models_md.py) (check 8).
