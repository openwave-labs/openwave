# M8 / MIT, ROADMAP

> The M8 model's task roadmap. The program is a **field-dynamics collaboration**: MIT supplies the arena (the Möbius carrier in ℝP³, observed on S³/2I) and the slot structure (the McKay ladder; MIT files no relation among slot energies); the platform supplies Lagrangian candidates, simulation engineering, and grading standards. Live work: [IN PROGRESS](#in-progress) → [BACKLOG](#backlog) → [LATER](#later-gated); the validated record: [DONE](#done). Reading rules (spec of record, mode of work, standing rules): [§ CONVENTIONS](#conventions). Dated scaffold, ruling, and close-out records: [§ CHANGE-LOG](#change-log).

---

## IN PROGRESS

> The single currently-running task (one at a time; empty = between tasks). The author drives the column; maintainer-run tasks are labeled in the Owner column of the Backlog.

| TaskID | Title | Description | Gated By |
| --- | --- | --- | --- |

## BACKLOG

> Future tasks, each linking its [`tasks/m8_<id>_task_details.md`](tasks/) with the full planning detail. Ownership is per row. **Top of the list is next up**, subject to `Gated By`; the author drives the column and is free to pick a different row.

| TaskID | Title | Description | Owner | Gated By |
| --- | --- | --- | --- | --- |

## LATER (gated)

> Held behind a hard gate, not merely unscheduled: the gate is a result, not a date.

| TaskID | Title | Description | Gate |
| --- | --- | --- | --- |
| 🚧 [M8.7](tasks/m8_7_task_details.md) | The 3D rendering port | Port the M5-style interactive stack (per-model `_launcher.py` + `engine1-4` split + the shared GGUI rendering in `openwave/i_o/`) so the validated S³/2I dynamics runs as a live demo. Do NOT start this before the gate: rendering an unvalidated dynamics showcases nothing. Porting instructions for AI agents: [`m8_platform_pointers.md § 7`](m8_platform_pointers.md) | field dynamics validated in-platform, condition unchanged. The route through M8.5-C closed with the C2 verdict ([#506](https://github.com/openwave-labs/openwave/issues/506)); any route now runs through a future program under platform conditions, which nothing currently authorizes ([#512](https://github.com/openwave-labs/openwave/discussions/512)) |

---

## STATUS AT A GLANCE (2026-12-14)

| Question | Answer |
| --- | --- |
| Where is M8? | All four bedrock papers are verified blind in-platform: M8.1 (2026-07-21), M8.1.1 (2026-07-28) and M8.1.2 (2026-09-10), M8.10 carried the range equation of the Surviving Ray's first version one order at its critical rays (2026-09-13), and M8.11 showed, as an audited argument, that those expansions and the two at the pyramid and the prism are Taylor expansions of local branch germs (2026-09-18). M8.12 reproduced the level-6 quartic's reduced Morse census blind (2026-09-21), and M8.13 found, as an audited argument, that the hexagon orbit is its only maximizer, the uniqueness clause M8.12 left unresolved (2026-09-22), each marked "No stability claim" in its Done row. M8.2 locked the dynamics pre-registration; M8.3, M8.5 (the grid backend), M8.8 and M8.9 closed on their own records, and M8.6 closed without running. M8.14 reproduced blind the author's frozen check that the conic carrier is a strictly stable critical point of area with its edge held fixed, at every embedded width (2026-10-01), a surface result that is twist-blind and local. Field dynamics has no live route: M8.4 closed unresolved (2026-08-26) and the spectral chassis adjudicated `M8.5-C2-FAILED` (2026-08-31, instrument-attributed, [#506](https://github.com/openwave-labs/openwave/issues/506)). On the author's side, the slot relation was reported OPEN (2026-10-04), so MIT files no relation among slot energies, and an effective slot action for a future M8 run is frozen with its ceilings (2026-10-04). Under that action the author's Result, The Slot Ground States, derives by a generic mechanism an orbitally stable set of fixed-charge ground states in every slot, with the five rigid slots' exact branches orbitally stable and their linearized spectrum on the imaginary axis (2026-10-05); no platform check was wanted ([#512](https://github.com/openwave-labs/openwave/discussions/512)). The author's Result, The Soft-Slot Branches, then derived branches and their small-amplitude spectra at the soft slots' critical orbits (2026-10-06), and M8.15 ran nine of them under that action and was adjudicated per branch (2026-10-08). Five are scored: the prism in `R5`, the hexagon in `R4` and the named `R2` member are Elliptic wherever their type is decided, the prism in `R4` and the hexagon in `R5` turn Hyperbolic at finite amplitude, and every persistence test that ran gives Persists. `v₂` and the third outside orbit are instrument outcomes, and the record keeps the row 6 label ([#620](https://github.com/openwave-labs/openwave/pull/620)). M8.15.1 then narrowed the index changes in those two brackets to final intervals with a frozen locator and was adjudicated (2026-10-12): both stay unclassified, T3/R5's secondary index change is not located because the run's steps there join two solution paths, and no change of type is located ([#625](https://github.com/openwave-labs/openwave/pull/625)). M8.15.2 then took both primaries through the structural-subspace failure with a frozen locator v2 and was adjudicated (2026-10-14): on T3/R5 a change of type is located between the registered guard readings, under clause 3's qualifier with the continuity check's limit, and on T2/R4 the levels disagree and none is located ([#632](https://github.com/openwave-labs/openwave/pull/632)). M8.16, the qualification of the stationary harmonic Galerkin instrument admitted on [#512](https://github.com/openwave-labs/openwave/discussions/512#discussioncomment-18955679) (2026-10-15), was adjudicated NOT QUALIFIED (2026-10-19): the pyramid's quartet lay over the 5% leading-order bar at the smallest amplitude, so the in-span diagnosis was untested, and no census row ran ([#640](https://github.com/openwave-labs/openwave/pull/640)). M8.16.1, the same instrument's second and last qualification, admitted on [#512](https://github.com/openwave-labs/openwave/discussions/512#discussioncomment-19071299) (2026-10-20), scored slow modes at the pyramid and the rows against their next-order terms, from the author's Proposition N, and was adjudicated QUALIFIED (2026-10-26): the instrument and nine census rows qualify, and T5's second member does not ([#653](https://github.com/openwave-labs/openwave/pull/653)). M8.17 then ran the census on those nine rows, under the conditions set on [#512](https://github.com/openwave-labs/openwave/discussions/512#discussioncomment-19071299) (2026-10-20), and was adjudicated on 2026-10-29: it stands as recorded ([#676](https://github.com/openwave-labs/openwave/pull/676)). Four rows meet an S4 completion condition: the prism in `R5` and the hexagon in `R4` are Elliptic throughout, the prism's change of type in `R4` is located, and the hexagon's in `R5` is M8.15.2's. T1 and T4 in both slots and T5 in `R2` are not settled by the run, with T4 Elliptic and then Hyperbolic in both slots wherever classified, and the S6 questions they raise are the author's census page's. M8.18, the two remedies admitted on [#512](https://github.com/openwave-labs/openwave/discussions/512#discussioncomment-19278753) (2026-10-29 and 2026-10-30), was adjudicated on 2026-11-01: it stands as recorded ([#692](https://github.com/openwave-labs/openwave/pull/692)). T4/R5's change of type is located. The reading at `N = 40` ended at its control gate, with none of its twelve points read, and each item left open on T1, T4/R4 and T5 closes as instrument-limited under S6 on the author's census page, as the approval rules. M8.19, S5's persistence tests on M8.15.x's frozen finite-element dynamics, outside the harmonic admission, was adjudicated on 2026-11-10: the record stands as filed ([#705](https://github.com/openwave-labs/openwave/pull/705)). The coherent row in `R5` has its test, its ladder Elliptic at all 15 points to 32 and its test at 32 Persisting, valid; T1's three Elliptic stretches and T4's two end untested at the cluster check, under the answer of 2026-11-07 on [#512](https://github.com/openwave-labs/openwave/discussions/512#discussioncomment-19464325), and on the author's census page S5 then holds and the census closes. The author's paper on these branches, the Standing-Wave Branches, was deposited on 2026-11-14 ([citations](../theory/_CITATIONS.md#bibliography)). M8.1.3 then verified blind what that paper carries, in all five blocks admitted under the answer of 2026-11-15 on [#512](https://github.com/openwave-labs/openwave/discussions/512#discussioncomment-19632863), and every frozen claim reproduces (2026-11-16): the reduced problems, the small-amplitude data at all 21 orbits and points, the terms beyond leading order, Krawczyk certificates at the three outside orbits in both slots, and the rigid families on `E₀`. It claims no theorem. M8.20, the qualification of the time arm admitted on [#512](https://github.com/openwave-labs/openwave/discussions/512#discussioncomment-19798236) (2026-11-21), a Strang splitting with an FFT cubic beside M8.16.1's pinned instrument, was adjudicated NOT QUALIFIED in every slot (2026-12-03): its run stopped at the common gates, where the unmutated read of an arm, C3 at `ε = 2`, failed its admission at `h₀`, so no slot was scored ([#771](https://github.com/openwave-labs/openwave/pull/771)); its development ran where the answer of 2026-11-22 on [#512](https://github.com/openwave-labs/openwave/discussions/512#discussioncomment-19812666) admits it, but for one smoke at the registered amplitude and an unregistered cutoff that the answer of 2026-11-30 ([#512](https://github.com/openwave-labs/openwave/discussions/512#discussioncomment-20030095)) records. M8.20.1, the same arm's second and last qualification, admitted on [#512](https://github.com/openwave-labs/openwave/discussions/512#discussioncomment-20214681) (2026-12-07) with the admission's class line at `b_g`, where M8.20's was a tenth of it, was adjudicated QUALIFIED in `R1`, `R2`, `R3` and `R5` and NOT QUALIFIED in `R4` (2026-12-14): the common gates passed, control 9 read as the adjudication reads the terms, every read of `R2` and `R5` passed, and in `R4` the floor's refit at C3, `ε = 2`, `N = 32`, failed its admission, so `R4` is not offered to the arm again ([#797](https://github.com/openwave-labs/openwave/pull/797)). Nothing is in progress |
| What kind of column is it? | The platform's first top-down structural model: strong on the origin of the numbers (representation theory on S³/2I), absent on dynamics. The M8 program exists to supply the dynamics half |
| What decides the program? | Field dynamics remains the decisive question (does ANY reasonable action on S³/2I carry a common finite-amplitude branch or stability structure across the eight McKay slots? Placement on the slots is kinematic, and MIT files no relation among slot energies), and it stands without a live route in this column. The author's Slot Ground States (2026-10-05) addresses the question's literal wording by a generic mechanism, and does not decide it. Per [#512](https://github.com/openwave-labs/openwave/discussions/512), the two MODELS.md criteria gated on it stay open. M8.16, under an admission that excludes any route to those criteria, did not qualify its instrument for the census rows (2026-10-19), so that run qualified no census row, and a revised instrument would be a new pre-registration. M8.16.1, its second and last qualification under the same admission, qualified the instrument for nine census rows (2026-10-26), and the census run on them, M8.17, under the same admission, was adjudicated as recorded (2026-10-29): four rows meet an S4 completion condition and five are not settled by the run. M8.18, the two remedies admitted on those five rows under the same admission, was adjudicated as recorded (2026-11-01). M8.19, the census's persistence tests, on M8.15.x's finite-element dynamics outside the harmonic admission, was adjudicated as recorded (2026-11-10). M8.1.3, the blind verification of what the Standing-Wave Branches carries, reproduced every frozen claim (2026-11-16), and no MODELS.md icon moves on it. M8.20, the qualification of a time arm on M8.16.1's instrument, did not qualify the arm in any slot (2026-12-03), so no sequel runs on it, and a revised arm would file only under a ruling on #512; no MODELS.md cell moves on its outcome. M8.20.1, the same arm's second and last qualification, qualified it in `R1`, `R2`, `R3` and `R5` and not in `R4` (2026-12-14), and no MODELS.md cell moves on its outcome either; the sequel, M8.21, is drafted only in the slots it qualifies. No route to those criteria opens. A later program is reviewed on arrival, under run-before-write and the maintainer-reproduction rule |
| Evidence discipline | The author's own claim ledger is adopted as the grading baseline (structural results = the core; the numeric mass table = low weight, capped by the author's own pre-registered nulls); platform standards (pre-registration, adversarial audit, method notes) apply from day one |

## CONVENTIONS

> Standing reading rules for this doc. Dated events live in [§ CHANGE-LOG](#change-log).

**Spec of record + reading map.** [`m8_theory_canonical.md`](m8_theory_canonical.md) is the FIRST READ and is canonical when docs disagree. Rationale and gap map: [`m8_background.md`](m8_background.md); cross-model reading map: [`m8_platform_pointers.md`](m8_platform_pointers.md). AI agents bootstrap via [`m8_agent_orientation.md`](m8_agent_orientation.md) ("read the m8_agent_orientation.md"), then run tasks with "go task m8.\<n\>".

**Mode of work.** Research mode FIRST: headless scripts + research notes + plots, no GUI (the suggested per-task layout: `tasks/m8_<id>_task_details.md`, scripts / data / plots under `research/` with `m8_<id>_` prefixes). The 3D rendering port (M5-style interactive launcher) is a LATER stage, gated on field dynamics validating in-platform: [M8.7](#later-gated), pointers in [`m8_platform_pointers.md § 7`](m8_platform_pointers.md).

**Standing rules (platform-standard, from day one).** Pre-register gates and conventions BEFORE each run; no calibrated conventions (derive and pre-register, or record as a fit with its search space); honest negatives are results; substantive claims get an adversarial audit ([`AI_HYGIENE.md`](../../../../AI_HYGIENE.md) § 1); author-facing reports follow [`dev_docs/METHOD_NOTE.md`](../../../../dev_docs/METHOD_NOTE.md) (equations first + equation-to-code map). Ownership is marked per task: the author drives the column; maintainer-run tasks are labeled.

**Self-checks must be able to fail (M8.2, 2026-07-27).** Any line a script prints as PASS should be mutation-tested before it ships: change the thing it checks to something wrong and confirm the check goes red. A check whose two sides evaluate the same expression always passes and reads, to a later maintainer, exactly like a verified result. M8.2 shipped one (the coexact table's trivial column compared against the very rule that produced it) and it was replaced at merge by two that fail under mutation: `dims` against the affine E8 mark condition, and `dist` against BFS on the McKay graph. Where a table has no independent published target to check against, label it ASSERTED rather than giving it a self-check that cannot discriminate.

**Blind vs independent-method verification (M8.2 close-out, 2026-07-28).** Blind means the verifying agent has not seen the claimed values ([`ONBOARDING_MODELS.md § 3.2`](../../../../ONBOARDING_MODELS.md#32-the-maintainer-sequence) step 5). A context that has already seen the targets can still verify by an independent method, but the result is reported as **independent-method reproduction**, never as blind; the ceiling on the claim is set by what the verifying context has seen, not by how separate the implementation is. M8.1 was blind (targets withheld from both agents) and M8.1.1 is blind by construction. M8.5's table reproduction cannot be: the context that produced M8.2 holds the fixtures, and the maintainer reproduced the tables during the [PR #350](https://github.com/openwave-labs/openwave/pull/350) review. The M8.2 lock's § 3 requirement (independently implemented, may compare against the script but not call it, import its tables, or share its derived fixtures) is IMPLEMENTATION independence and stands unchanged; the author's added firewall extends it to the CONTEXT (implement with no M8.2 internals loaded), which is the part that AI-run work can silently violate.

**Three-way agreement (M8.2 close-out, 2026-07-28).** Where a claim ends up with three artifacts computing it by different methods (a generator, a review-time reconstruction, and a fresh-context reproduction), agreement among all three is reported as **three-way agreement**. It is a provenance statement, not a stronger verification label: it does not move a result off independent-method reproduction, since the ceiling is set by what the verifying contexts have seen. Corollary for review work: a verification that stays a throwaway cannot be quarantined, cited, or re-run by anyone else, so land it as an artifact with source, environment, raw output, the commit verified against, a method note, mutation tests for every PASS line, and a statement of what it does NOT verify. First instance: [`scripts/m8_2_indep_reconstruction.py`](scripts/m8_2_indep_reconstruction.py) + [`findings/m8_2_indep_reconstruction_note.md`](findings/m8_2_indep_reconstruction_note.md).

**Borrowing other columns' families (platform ruling, 2026-07-24).** The M8 program tests candidate families drawn from M4 / M5 / M7 inside the MIT arena, so it runs under [`dev_docs/CROSS_MODEL_TESTING.md`](../../../../dev_docs/CROSS_MODEL_TESTING.md): a borrowed family is native and untwisted unless its author declares an internal representation or a soldering prescription is pre-registered; "not applicable" is a neutral status; a soldered family is scored as its own object; author silence is a valid terminal state and never blocks a pre-registration lock. Author-gated questions go from author to author directly (Q&A discussion), not through a maintainer relay.

---

## DONE

> Newly done tasks APPEND at the end. The full per-task record lives in `tasks/m8_<id>_task_details.md`; the row is the summary.

| TaskID | Title | Description | Completed |
| --- | --- | --- | --- |
| ✅ (scaffold) | The M8 column scaffold | Onboarding evaluation (provenance + § 1 / § 4 / § 5.1 checks) passed; [`__M8_model_briefing.md`](../__M8_model_briefing.md) + [`m8_background.md`](m8_background.md) + [`m8_platform_pointers.md`](m8_platform_pointers.md) + [`../theory/_CITATIONS.md`](../theory/_CITATIONS.md) written; MODELS.md column added at 21 🚧 | 2026-07-21 <!-- count:historical --> |
| ✅ [M8.1](tasks/m8_1_task_details.md) | THE CERTIFICATION GATE: independent eigensolve of the twisted Möbius Laplacian | PASSED, all five pre-registered claims CONFIRMED across two mutually independent blind implementations (≤ 1.4e-8): λ₁⁺ = 2/R² and α₀(α₀+1)/R² exact, the extension-stability threshold bisected blind to 2R/e, the bridging coefficient to −4e^(−2γ), Friedrichs zero mode exact with exactly one bridging bound state. Audit 6/6. Canonical § 3, briefing and the MODELS.md gravity cell synced. [Method note](findings/m8_1_method_note.md) | 2026-07-21 |
| ✅ [M8.2](tasks/m8_2_task_details.md) | Pre-registration lock for the field-dynamics program | LOCKED: [`findings/m8_2_preregistration.md`](findings/m8_2_preregistration.md), a modular contract (immutable core, per-family modules, signed execution appendices). Targets = the structural ladder only; four-axis outcomes; no-search rule; provenance pinned and audited. The index question became the platform rule [`CROSS_MODEL_TESTING.md`](../../../../dev_docs/CROSS_MODEL_TESTING.md). Table independently reproduced 9/9 ([script](scripts/m8_2_indep_reconstruction.py) + [note](findings/m8_2_indep_reconstruction_note.md)), 8 mutation-tested checks, 0-form only so the coexact rule stays ASSERTED. Author-contributed via [PR #350](https://github.com/openwave-labs/openwave/pull/350) | 2026-07-27 |
| ✅ [M8.3](tasks/m8_3_task_details.md) | Mass-formula reproducer script | COMPLETE, author-contributed via [PR #362](https://github.com/openwave-labs/openwave/pull/362). Every constant recomputed from its definition, 23 gates with a coverage-guarded mutation registry (all red). The reproduction FOUND A DEFECT in the published page (a dropped scalar-zeta term for half-integer bundles); corrected upstream, the null re-run as v1.1 at p_A = 0.690, and no MODELS.md icon moved. [Method note](findings/m8_3_method_note.md) | 2026-07-28 |
| ✅ [M8.1.1](tasks/m8_1_1_task_details.md) | Second blind run: the remaining bedrock theorems | BOTH PAPERS VERIFY. 18 pre-registered claims (A1-A7, B1-B11) confirmed blind, two adversarial audits refuting nothing (34 and 37 groups, 6912 twists). The adjoint coexact gap is 4/R² across the ADE family with exactly one exception, 36/R², uniqueness held over 41 connections; the affine conversion paper's arithmetic reproduces exactly. ⚠️ That conversion identity is algebraically forced, a platform-side overclaim corrected at review. [Method note](findings/m8_1_1_method_note.md) | 2026-07-28 |
| ✅ [M8.6](tasks/m8_6_task_details.md) | MIT-M5 lepton-hierarchy comparison (gated readiness audit) | ❌ CLOSED WITHOUT RUNNING, row retired to Done 2026-08-08 (maintainer call). Deliverable = the readiness audit + gate record: the named target proved circular (2026-07-29), the amended condition's last admissible route (M5.21.11 route (b)) failed terminally (2026-08-07), so the comparison is permanently inadmissible as instrumented ([finding 9](tasks/m8_6_task_details.md)) | 2026-08-07 |
| ✅ [M8.8](tasks/m8_8_task_details.md) | Independent-method reproduction of the M8.3 torsion closed forms | REPRODUCED under the protocol's `convention difference` category (2026-08-22), closed out with the author's provenance layer ([#459](https://github.com/openwave-labs/openwave/pull/459)): a context-isolated fresh implementer rebuilt the torsion from the based chain complex; the § 8 adjudication found 8/8 rows and 4/4 identities exact in `Q(φ)` under the global inverse at `R7`. Attempt 1, a `structural failure` on a one-string interface mismatch, stays on record; [record](findings/m8_8_adjudication_record.md) | 2026-08-22 |
| ✅ [M8.9](tasks/m8_9_task_details.md) | Discrete-spectrum source localization | ADJUDICATED [`S1b-SPECTRAL`](findings/m8_9_s1b_closeout.md): a trivial fibre at high harmonic level already gives a non-real compressed action, so nontrivial fibre transport is NOT NECESSARY. Base RBF-FD discretization or scalar quotient reduction implicated, NOT separated. S1 closed instrument defect; S2 not triggered; closed at that claim ceiling | 2026-08-26 |
| ✅ [M8.4](tasks/m8_4_task_details.md) | Lagrangian-family survey on S³/2I | ❌ CLOSED UNRESOLVED, row retired to Done 2026-08-26 (author's call) [closeout](findings/m8_4_closeout.md): preregistration FILED 2026-08-23 on `M4L_Erho`; P1A ran and closed, the nonlinear pilot BLOCKED, the one substrate built failing and the alternate never built; NO target configuration executed, NO sector spent. Not a verdict on MIT dynamics, no attribution of the defect. Successor elected target-free as M8.5-C | 2026-08-26 |
| ✅ [M8.5](tasks/m8_5_task_details.md) | Quotient-manifold simulation engineering | Closed 2026-08-31, row retired 2026-09-11. The grid backend is certified for its own target: M8.5-A reproduced the tables three-way (2026-07-31) and M8.5-B adjudicated `M85B-ADJ-07` GREEN at both rungs (2026-08-17). The spectral half closed with M8.5-C, below. Full record: [task doc](tasks/m8_5_task_details.md) | 2026-08-31 |
| ✅ [M8.5-C](tasks/m8_5_task_details.md) | Spectral dynamics substrate for S³/2I | ❌ Closed 2026-08-31, row retired 2026-09-11: `M8.5-C2-FAILED`, instrument-attributed STOP-QUAL ([#506](https://github.com/openwave-labs/openwave/issues/506)). Attempt C2-A1 was terminated on unit misconduct and no gate measured red; the spectral route and the M8.4 reopening path close. C's A1 stands terminated non-adjudicated ([#501](https://github.com/openwave-labs/openwave/issues/501)). Record: [addendum 1](findings/m8_5c2_protocol.md), [room](m8_5c2/a1/) | 2026-08-31 |
| ✅ [M8.1.2](tasks/m8_1_2_task_details.md) | Third blind run: the fourth bedrock paper | ALL 21 FROZEN CLAIMS REPRODUCE, adjudicated before the author's package opened. Two blind agents, a two-stage packet with the group given by generators, and an adversarial audit that refuted no value; both agents proved the spin-8 zero set with the normalizing hint withheld. ⚠️ The packet's `w_K` wording was loose; the paper's is not. [Method note](findings/m8_1_2_method_note.md) | 2026-09-10 |
| ✅ [M8.10](tasks/m8_10_task_details.md) | First correction at the level-6 critical rays | ALL FROZEN CLAIMS REPRODUCE: two blind agents in separate rooms derived the 36 level norms and the eight `λ₄/g²` exactly, so the candidate rationals stand as exact results; `λ₄ < 0` argued two ways, and the `R5` negative control fired unmarked. ⚠️ Four solver checks could not fail and the block cubic's `M_K` form is not unique; no value moves. [Method note](findings/m8_10_method_note.md) | 2026-09-13 |
| ✅ [M8.11](tasks/m8_11_task_details.md) | Local branch germs at the level-6 critical rays, and the order-`a²` tilt | ALL FROZEN VALUES REPRODUCE, and the existence theorem passes as an **audited argument**: two blind agents derived every value exactly, including the tilt at the pyramid and the prism, and an auditor graded the author's proof. Local germs for sufficiently small amplitude; no radius or stability. ⚠️ The `λ₄` lemma's sign step needs M8.10's level sets and does not stand alone. [Method note](findings/m8_11_method_note.md) | 2026-09-18 |
| ✅ [M8.12](tasks/m8_12_task_details.md) | The reduced Morse census of the level-6 quartic | EVERY FROZEN CLAIM REPRODUCES, `G2`'s uniqueness clause unresolved (2026-09-21), audited by [M8.13](tasks/m8_13_task_details.md): ten critical orbits with exact values, transverse signatures and characteristic polynomials, the `v₁` kernel and both ends, blind on two agents offline plus an adversarial audit finding no mathematical defect. No stability claim, no radius, no MODELS.md cell, M8.7's gate unchanged ([method note](findings/m8_12_method_note.md)) | 2026-09-21 |
| ✅ [M8.13](tasks/m8_13_task_details.md) | Audit of the uniqueness of the top-multipole maximum at spin 3 | AUDITED ARGUMENT (2026-09-22): the hexagon orbit is the only maximizer of `r̂₆`. The auditor's own route first, then the author's graded step by step with its supplied parts named, no GAP or DEFECT; both controls pass and an adversarial audit refuted nothing. No stability claim, no MODELS.md cell, M8.7's gate unchanged | 2026-09-22 |
| ✅ [M8.14](tasks/m8_14_task_details.md) | Fixed-edge stability of the conic carrier | REPRODUCED (2026-10-01): the conic band `M(W)` in ℝP³ is a strictly stable critical point of area with its edge held fixed, at every embedded width. Two blind rooms offline, both VALID, each derived the lune reduction and full spectrum and reproduced the frozen bottom at all five widths; both controls pass. Surface only, twist-blind; no MODELS.md cell, M8.7's gate unchanged ([method note](findings/m8_14_method_note.md)) | 2026-10-01 |
| ✅ [M8.15](tasks/m8_15_task_details.md) | The soft-slot branches at finite amplitude | ADJUDICATED per branch (2026-10-08): Elliptic at 15 of 15 (T2/R5), 17 of 18 (T3/R4) and 17 of 20 (T5/R2's named member); Hyperbolic from `ε = 32` (T2/R4) and `ε = 22.63` (T3/R5), each change bracketed; all eight persistence tests Persist. T1 INVALID; T4 Not reached, ending at the seed; both slots, instrument outcomes. Row 6 ceiling; no MODELS.md cell; M8.7's gate unchanged ([method note](findings/m8_15_method_note.md)) | 2026-10-08 |
| ✅ [M8.15.1](tasks/m8_15_1_task_details.md) | Locating the changes of type on T2/R4 and T3/R5 | ADJUDICATED (2026-10-12): no change of type located. Each primary holds an index change (`Δh = ±2`) inside its final interval at both levels, unclassified (structural subspace); T3/R5's secondary is not located, its steps joining two solution paths. No guard was read. Row 6 ceiling; no MODELS.md cell; M8.7's gate unchanged ([method note](findings/m8_15_1_method_note.md)) | 2026-10-12 |
| ✅ [M8.15.2](tasks/m8_15_2_task_details.md) | Locating through the avoided crossing on T2/R4 and T3/R5 | ADJUDICATED (2026-10-14): on T3/R5 a change of type is located between the guard readings, Elliptic at `d = 0.01` and Hyperbolic at `d = 0.05`, under clause 3's qualifier with the continuity check's limit, both in the method note's words. On T2/R4 the levels disagree and none is located. Row 6 ceiling; no MODELS.md cell; M8.7's gate unchanged ([method note](findings/m8_15_2_method_note.md)) | 2026-10-14 |
| ✅ [M8.16](tasks/m8_16_task_details.md) | Qualifying the stationary harmonic Galerkin instrument | ❌ NOT QUALIFIED (2026-10-19): the pyramid's quartet lies 5.78% from Theorem R's leading order at `ε = 0.25`, over the 5% bar, failing K4 and K3(a), so K3 is an instrument failure and the in-span diagnosis is untested. The five controls pass; no census row ran. Row 6 ceiling; no MODELS.md cell; M8.7's gate unchanged ([method note](findings/m8_16_method_note.md)) | 2026-10-19 |
| ✅ [M8.16.1](tasks/m8_16_1_task_details.md) | The second and last qualification of the stationary harmonic Galerkin instrument | QUALIFIED (2026-10-26): the instrument and nine rows, T1 to T4 in `R4` and `R5` and T5 in `R2`. Scored against its next-order term, the pyramid passes where M8.16 stopped, the outcome the terms named in advance. T5's second member is not qualified, nor offered to this instrument again. The C3 ray passed. Row 6 ceiling; no MODELS.md cell; M8.7's gate unchanged ([method note](findings/m8_16_1_method_note.md)) | 2026-10-26 |
| ✅ [M8.17](tasks/m8_17_task_details.md) | The slot dynamics census run | ADJUDICATED (2026-10-29): the run stands as recorded. Of its 56 new readings, 42 are classified. Four rows meet an S4 completion condition: T2/R5 and T3/R4 Elliptic throughout, T2/R4's change of type located, T3/R5's by M8.15.2. Not settled: T1 and T4 in `R4` and `R5`, T4 Elliptic then Hyperbolic in each, and T5/R2. Row 6 ceiling; no MODELS.md cell; M8.7's gate unchanged ([method note](findings/m8_17_method_note.md)) | 2026-10-29 |
| ✅ [M8.18](tasks/m8_18_task_details.md) | The census's two remedies | ADJUDICATED (2026-11-01): the run stands as recorded. T4/R5's change of type is located. Arm A ended at its control gate, P5 and C3R/R4 reading Unresolved at `ε = 0.25`, with none of the twelve read; those items, and T5's at 128 and 132, close instrument-limited under S6. Row 6 ceiling; no MODELS.md cell; M8.7's gate unchanged ([method note](findings/m8_18_method_note.md)) | 2026-11-01 |
| ✅ [M8.19](tasks/m8_19_task_details.md) | The census's persistence tests (S5) | ADJUDICATED (2026-11-10): the record stands as filed. The coherent row in `R5` has its test: its ladder is Elliptic at all 15 points to 32, and its test at 32 Persists, valid. T1's three stretches and T4's two end untested at the cluster check, as #512's answer of 2026-11-07 rules. Row 6 ceiling; no MODELS.md cell; M8.7's gate unchanged ([method note](findings/m8_19_method_note.md)) | 2026-11-10 |
| ✅ [M8.1.3](tasks/m8_1_3_task_details.md) | Fourth blind run: the first dynamics paper | EVERY FROZEN CLAIM REPRODUCES (2026-11-16), all five blocks: the Standing-Wave Branches' reduced problems, small-amplitude data at 21 orbits and points, terms beyond leading order, Krawczyk certificates at the three outside orbits, and the rigid families on `E₀`. Six blind rooms offline and a two-stage adversarial audit, no disagreement. The pinned PDF only; no theorem, no MODELS.md icon, M8.7's gate unchanged ([method note](findings/m8_1_3_method_note.md)) | 2026-11-16 |
| ✅ [M8.20](tasks/m8_20_task_details.md) | The time arm's qualification on M8.16.1's instrument | ❌ NOT QUALIFIED (2026-12-03) in `R1` to `R5`: the run stopped at the common gates when C3's unmutated read at `ε = 2` failed its admission at `h₀`, an eigenvalue 0.133 `b_g` off the real axis against a tenth, so the broken pair's arm was not red. Controls 1 and 2 pass; no slot was scored. No MODELS.md cell; M8.7's gate unchanged ([method note](findings/m8_20_method_note.md)) | 2026-12-03 |
| ✅ [M8.20.1](tasks/m8_20_1_task_details.md) | The time arm's second and last qualification on M8.16.1's instrument | QUALIFIED (2026-12-14) in `R1`, `R2`, `R3` and `R5`: the common gates passed, the three arms red, and every read of `R2` and `R5` passed. `R4` is not qualified, nor offered to the arm again: at C3, `ε = 2`, `N = 32`, the floor's refit failed its admission. No MODELS.md cell; M8.7's gate unchanged ([method note](findings/m8_20_1_method_note.md)) | 2026-12-14 |

## CHANGE-LOG

> Dated scaffold, ruling, and close-out records, chronological (oldest first). Per-task detail lives in the `tasks/` files; these entries are the roadmap-level routing.

**SCAFFOLDED (2026-07-21).** The M8 column was scaffolded by the maintainers from the author's onboarding proposal ([discussion #312](https://github.com/openwave-labs/openwave/discussions/312)), following the maintainer sequence in [`ONBOARDING_MODELS.md § 3.2`](../../../../ONBOARDING_MODELS.md#32-the-maintainer-sequence). The file set, the MODELS.md column at 21 🚧, and the M8.1 blind certification gate all landed the same day (see [DONE](#done)). <!-- count:historical -->

**PLATFORM RULING (2026-07-24).** The cross-model index question raised inside M8.2 was answered platform-wide rather than in this column: it became [`dev_docs/CROSS_MODEL_TESTING.md`](../../../../dev_docs/CROSS_MODEL_TESTING.md), and two model authors then declared in confirmation of its default ([#333](https://github.com/openwave-labs/openwave/discussions/333) M4, [#334](https://github.com/openwave-labs/openwave/discussions/334) M5). Standing form: [§ CONVENTIONS](#conventions), "Borrowing other columns' families".

**M8.1.1 CLOSE-OUT: THE BEDROCK SET IS COMPLETE (2026-07-28).** The second blind run verified the remaining two bedrock papers, so all three math papers under the arena are now checked in-platform by agents that never saw a claimed value. Two blind solvers, two adversarial audits by deliberately different methods (exact finite-field arithmetic; groups from presentations plus a field-free rational route), 18 pre-registered claims, nothing refuted. The audits earned their cost twice: they found four checks in the solvers that could not fail, one mutation that ran green with the wrong Dynkin diagram installed, and, most importantly, that the affine conversion identity is algebraically FORCED rather than an empirical law. The last point corrected a platform-side overclaim in the run's own method note, not anything the author wrote: the paper calls that theorem elementary. Canonical status rows for both papers flip; the MODELS.md confinement icon deliberately does NOT move, because a verified spectral gap at a flat connection is not the linear inter-charge potential that row tests.

**AUTHOR'S FIRST PR + M8.2 CLOSE-OUT (2026-07-27 / 2026-07-28).** M8.2 arrived through the normal fork → branch → PR flow ([PR #350](https://github.com/openwave-labs/openwave/pull/350), DCO signed), the first author-driven contribution to the column. Maintainer edits were applied at merge and announced in the thread rather than sent back as a review round (the pre-registration moved to `findings/`, dates corrected, one tautological self-check replaced). The close-out exchange produced three standing rules, "Self-checks must be able to fail", "Blind vs independent-method verification" and "Three-way agreement" ([§ CONVENTIONS](#conventions)), reshaped M8.5 to run protocol-first with a context firewall and two named sub-deliverables (M8.5-A reproduction, M8.5-B backend), and turned the maintainer's review-time verification from a throwaway into a landed, quarantinable artifact ([`script`](scripts/m8_2_indep_reconstruction.py) + [note](findings/m8_2_indep_reconstruction_note.md)). The author declared the next author-side work in the same thread: the M8.5 reproduction protocol as a document before any implementation, then M8.3 under the normal reviewed workflow, which is the Backlog order above.

**M8.6 GATED: THE NAMED TARGET WAS CIRCULAR (2026-07-29).** Before pre-registering, a readiness audit traced `m8_platform_pointers.md`'s cited M5 target to its source. `1:5.9:15.1` is not independent M5 output: M5's own findings note defines it as `Λ := m^(1/3)`, calls reproducing the masses "near-tautological", and states the eigenvalue values "remain Yukawa-like input", so comparing it to the lepton masses compares a number to its own definition. The genuine measured M5 object is different: three stationary-state energies from M5.21.2/2b (`A<C<B`, `C/A≈4.2`, `B/A≈16.0`), real output with a physically-motivated ordering, but explicitly not value-converged ("quote orderings and geometry, not absolute E") and missing any physical-parameter bridge (deferred to M5.21.11). A units conversion cannot close the gap, since `C/A`, `B/A` are ratios. An ordering-only fallback was rejected too: MIT's own charged-lepton labels are assigned by mass match (`mass-spectrum.md`'s "the gates fix the kind; the mass fixes the generation"), so `m_e<m_μ<m_τ` is built into the labeling. M8.6 moves from Backlog to [LATER (gated)](#later-gated) on M5.21.11; the seven reopening conditions: [readiness note](findings/m8_6_readiness_note.md) § 8. A positive outcome, not a stalled task: it kept a rounding-artifact "0.3% match" from being pre-registered as cross-model evidence, and located the missing calibration that would make the comparison real.

**PLATFORM-SIDE CORRECTION: THE MAP THAT PLANTED THE TARGET (2026-07-29).** The audit above traced its circular target to a maintainer document, so the platform half was fixed the same day. [`m8_platform_pointers.md § 5`](m8_platform_pointers.md) now leads with the readiness note, marks `1 : 5.9 : 15.1` inadmissible (`Λ := m^(1/3)` from the masses), names the A < C < B census as the only non-circular target while flagging it not usable yet, and adds M5.21.11 as the bridge M8.6 waits on. A repository sweep for the same claim found two further live assertions of a "measured" hierarchy, in [`m8_background.md`](m8_background.md) and in the OQ4 row of [`m8_theory_canonical.md`](m8_theory_canonical.md); both corrected, OQ4 now reads gated. [`MODELS.md`](../../../../MODELS.md) and the M5 briefing passed that sweep, since both framed the ratios as an open origin rather than a result, but the test was too narrow: [#375](https://github.com/openwave-labs/openwave/pull/375) caught that each still described M8.6 itself as ready to run, and corrected both. Reverse links make the gate visible from the M5 side: the particle-hunt lepton row, and the [M5.21.11 task doc](../../m5_liquid_crystal/research/tasks/m5_21_11_task_details.md), which now records what the bridge has to deliver. The general lesson: an audit's finding belongs everywhere the claim lives, not only where the audit looked.

**CONDITION 3 AMENDED: THE EXTRAPOLATION ROUTE (2026-07-29).** Cross-linking the gate surfaced a real tension: condition 3 as written admitted only a direct run at physical parameters, but M5.21.11's own scope states the physical regime (δ ~ 1e-10, g ~ 1e10) is out of lattice reach by any direct method, so taken literally, condition 3 was unsatisfiable by any route M5 has. Resolved as "A scientifically, C procedurally": a preregistered extrapolation is the right science, which means formally amending the condition before any rung is measured, not treating extrapolation as already permitted. [Readiness note § 8](findings/m8_6_readiness_note.md) now admits route (b), a physical-regime extrapolation from a fresh, preregistered census ladder, alongside the original direct-run route (a), under guardrails that close the obvious loophole: the asymptotic form must be theory-derived independent of the lepton target, the rung set/fitting/holdout/uncertainty model frozen before any performance evaluation against the charged-lepton ratios is run, and the three existing toy energies barred from entering the new fit as data points, an exponent search, or a post-hoc transformation. A new claim-ceiling statement records what a successful route (b) result would and would not establish, even if it works perfectly.

**GATED-STATUS PROPAGATION AND THE M8.2 POST-LOCK ADDENDUM (2026-07-29).** Two prose-only follow-ups from the author, [#375](https://github.com/openwave-labs/openwave/pull/375). First, the gate's status reached three docs the platform sweep had cleared: [`MODELS.md`](../../../../MODELS.md)'s lepton row and [`__M8_model_briefing.md`](../__M8_model_briefing.md) still presented M8.6 as a ready-to-run comparison, and [`m8_background.md`](m8_background.md)'s payoff clause now follows the gate instead of preceding it. The two sweeps asked different questions: the platform's, whether a doc asserted a MEASURED hierarchy, which none did; the author's, whether a doc still described the TASK as runnable, which two did. The second is what a reader deciding whether to pick the task up actually needs. Second, the M8.2 pre-registration is locked, so its superseded `mass-null-v1.0` citation (p = 0.174) was corrected by a dated addendum rather than an in-place edit, following that document's own freeze policy. The corrected `mass-null-v1.1` (p_A = 0.690) strengthens rather than weakens the exclusion of the 24-entry mass table from M8.2's evidential scope, since the higher p makes the coverage count more consistent with random reassignment.

**M8.5-A STEP 1: THE REPRODUCTION PROTOCOL IS LOCKED (2026-07-30).** The author filed the protocol as a document before any implementation existed, [#380](https://github.com/openwave-labs/openwave/pull/380), discharging step 1 of the split agreed in the [#350](https://github.com/openwave-labs/openwave/pull/350) close-out: [`findings/m8_5a_reproduction_protocol.md`](findings/m8_5a_reproduction_protocol.md), frozen at merge with addenda-only amendment. Three things in it go past what the close-out asked for. The claim ceiling is now capped structurally for an AI implementer, since an opaque training corpus means prior exposure to published values cannot be excluded even under perfect task-time isolation, so isolation buys provenance and never the label. An integer-nearness rule gates every multiplicity before the occurrence threshold, so a numerically untrustworthy value can no longer become "present". And a maintainer packet audit guards against author-side disclosure, the one direction the author controls. It also answers the standing question left open at #350: the ASSERTED coexact rule is an optional adjudication module with four pre-declared verdicts, and numerical agreement in any amount never upgrades it. Review added two gates covering `Sym²` and the `V_n` tower, ungated in the frozen floor, and gave the orphaned M8.3 torsion reproduction a row ([M8.8](tasks/m8_8_task_details.md)).

**M8.5-A COMPLETE: REPRODUCED, THREE-WAY, AUDITED (2026-07-31 / 2026-08-01).** The author delivered the packet ([#386](https://github.com/openwave-labs/openwave/pull/386) thread) as two deliberately separate archives, generators exact in `Q(φ)`, so the hash pins a group rather than a transcription. The maintainer audit ran from the packet alone (eight mutation-tested checks, [#389](https://github.com/openwave-labs/openwave/pull/389)); the clean-room session implemented from the audited four-file packet; the § 9 commitment landed before anything was unsealed ([#391](https://github.com/openwave-labs/openwave/pull/391)); the § 7 adjudication followed in its own PR naming it ([#392](https://github.com/openwave-labs/openwave/pull/392)): **REPRODUCED**, 27/27 cells against the pinned § 6.1, three-way agreement, both transcription mutations reddening. The § 6 coexact module claimed `structurally derived and reproduced` on its own general argument; the recorded adversarial audit ([`m8_5a_audit.py`](scripts/m8_5a_audit.py), a Burnside-route reconstruction the implementation avoids) refuted none of eight claims and strengthened two to theorems, so the verdict stands on the derivation, the numerical match contributing nothing. Record: [method note](findings/m8_5a_method_note.md) (§§ A-H frozen, § I adjudication, § J audit), [commitment](findings/m8_5a_commitment.md), [task details](tasks/m8_5_task_details.md). The reusable clean-room procedure closes separately as T4 on the [platform roadmap](../../../../dev_docs/platform_roadmap.md). M8.5-B is the live remainder, its certification gate discharged.

**M8.5-B PRE-REGISTRATION LOCKED (2026-08-01 / 2026-08-02).** The author filed the backend's numerical pre-registration before any implementation, [#402](https://github.com/openwave-labs/openwave/pull/402): [`findings/m8_5b_preregistration.md`](findings/m8_5b_preregistration.md). Two routes over a frozen finite two-sided deck action, four named evidence classes, frozen claim phrasings, a seven-rung ladder whose 3a/3b adjudication runs against a sealed two-packet case with both hashes published before landing, and § 6 parameters pilot-selected with the measured margin printed beside every tolerance. Review ran one round under [`PR_REVIEW_STANDARDS.md § 10.3`](../../../../dev_docs/PR_REVIEW_STANDARDS.md): the one blocking finding was the unnamed adjudicator, the #380 who-pays lesson caught BEFORE the freeze this time, answered in-thread (the author adjudicates). The close-out strengthened the contract: packets are published after adjudication as sequence step 7, converting the hashes from private commitments into checkable ones; G5a moved from transcription to direct ingestion of the hash-verified packet applying its machine-readable `indexing_map`; and a synthetic map-consumption fixture was added after the author caught that a live case may not discriminate applying the map from ignoring it. The § 11 external sources were registered in [`theory/_CITATIONS.md`](../theory/_CITATIONS.md). LOCKED at merge (`d5c967c0`); the B build is ungated.

**THE M8.6 BRIDGE PRE-REGISTRATION DELIVERED AND FROZEN (2026-08-06 → 2026-08-07).** M5.21.11 produced the route-(b) artifact the amended condition 3 requires: [`m5_21_11_framework.md`](../../m5_liquid_crystal/research/findings/m5_21_11_framework.md), carrying the theory-derived asymptotic form, the frozen rung/holdout/uncertainty protocol (including the condition-4 refinement subset and its propagation rule), the barred-inputs audit, and a § 8 table mapping each reopening condition to the section satisfying it. FROZEN 2026-08-07 with a pinning commit SHA, after an M5-side author sanity check of the derived forms (the practical-approximation route endorsed, no form challenged); any further edit voids route (b). Two M8-side notes recorded in the [gate record, FINDINGS 7-8](tasks/m8_6_task_details.md): the condition-4 "subset spanning the ladder" is satisfied literally including both endpoint rungs (rung cost measured δ-independent, so the anticipated affordability amendment was never needed), and the gate does NOT reopen at the freeze: reopening requires the ladder run completed under the frozen framework with its holdout and terminal failure gates passed. No status change: the row stays LATER (gated), with the Gated By cell now pointing at the frozen framework.

**M8.6 CLOSED ON THE M5 SIDE: THE LADDER RAN AND ROUTE (b) FAILED TERMINALLY (2026-08-07).** The frozen program executed the day of the freeze (M5-side record: [`m5_21_11_task_details.md § LADDER RUN`](../../m5_liquid_crystal/research/tasks/m5_21_11_task_details.md)) and two pre-committed terminal criteria fired. The g-arm measured the 4D boost-dressing gain FLAT in g across the frozen rungs (the framework's one-dimensional-in-δ reduction, the object the extrapolation rested on, fails by measurement), and the frozen instrument-health gates certified 1/0/0 usable rungs for the three branches against the 6-per-branch floor, the two heavier branches, the μ- and τ-candidates this comparison needed most, uncertifiable at every rung. No fit ran and no ratio was produced. Under the framework's own § 6 the failure is terminal: route (a) was already out of lattice reach, route (b) was the last admissible route, and the amended condition 3 admits no third. The Gated By cell now records the gate as CLOSED on the M5 side ([finding 9](tasks/m8_6_task_details.md)); the row stays [LATER (gated)](#later-gated) as the permanent state unless a future M5 instrument generation, which no existing task promises, delivers a fundamentally different certified route. The M5-side release directive (Backlog on a passing close) therefore did not fire.

**M8.6 ROW RETIRED TO DONE (2026-08-08, maintainer call).** With the gate closed permanently on the M5 side, holding the row in LATER (gated) implied a wait that can never end, so it moved to the Done record as CLOSED WITHOUT RUNNING: the task's actual deliverable (the readiness audit that caught the circular target, plus the gate record through finding 9) is complete and final. Bookkeeping only; no scope or evidence change.

**M8.8 PROTOCOL AND CONSTRUCTION PACKET MERGED, THE FREEZE STILL PENDING (2026-08-11).** The author filed the reproduction protocol and the based chain complex it opens from as one pull request, [#408](https://github.com/openwave-labs/openwave/pull/408): [`findings/m8_8_reproduction_protocol.md`](findings/m8_8_reproduction_protocol.md) + [`data/m8_8_construction_packet.json`](data/m8_8_construction_packet.json). Review rebuilt the packet from the two public packets alone, 35 mutation-tested gates and no torsion value, and requested two text changes. The load-bearing one: § 9's universal-cover gate stated its conclusion in all four degrees while establishing degree 2 alone, leaving degrees 0 and 1 on the rational ranks, which are blind to finite index. The gate now demands an exact saturation certificate for `im d1`, `im d2` and `im d3`. The construction review offered as evidence, `2 - z` on one `d2` row and the complementary `d3` column, measured later as a NULL changing no homology; the gap is real, the reaching construction `d2 -> (6 - 5z) d2` ([task details](tasks/m8_8_task_details.md)). § 4.4's `convention_map` wording, which had already produced a defect, became four explicit items, and a new § 4 paragraph makes implementer ineligibility permanent. The merge does NOT freeze the document: § 12 binds from the § 8 lock commit, leaving § 11's five pins fillable in place. Record: [`tasks/m8_8_task_details.md`](tasks/m8_8_task_details.md).

**M8.8 PRE-LOCK CLEANUP: THE PINS FILLED AND THE PACKAGING CLAUSE CORRECTED (2026-08-11).** [#430](https://github.com/openwave-labs/openwave/pull/430) merged the same day, protocol text only. § 11's five pins are filled, the four maintainer-derivable values recomputed at the head rather than transcribed, and its drafted-against row now records the commit the protocol was written from rather than the pull request's base. § 10.3 no longer requires the run to land as one pull request: the artifacts MAY land across separate commits or requests, merge order need not match § 8 execution order, and binding is by the hash commitments and manifests § 8 requires. Removing that clause orphaned four definite referents (§ 8 steps 1 and 2, § 10.3, § 12), all repaired in review. § 12's own closing clause proved older than the change: "the pinned paths of § 11" had no referent in any of the eight versions of the file, § 11 having never carried a path, and now reads that the pinned VALUES may not change after the lock, renaming explicitly not a breach and substitution explicitly one. The protocol is settled text at `a6730e82…`, both packets untouched. Record: [`tasks/m8_8_task_details.md`](tasks/m8_8_task_details.md).

**M8.5-B PRE-REVEAL STOP AND REPAIR (2026-08-16).** The first real adjudication case, `M85B-ADJ-04`, was sealed by an isolated unit and committed under [Addendum 12.2](findings/m8_5b_preregistration.md). Packet I opened and verified; at § 4.1 step 3 route (a) refused before producing any output, because its multiplication-table lookup required sign-exact equality of action-pair representatives while the effective-group closure identifies them modulo the diagonal central kernel. Route (b) was not run, no route output was committed, Packet II was never opened, and no external reference value was consulted, so no adjudication occurred and the external test is unscored. The § 6.1 tuning case `L(7;1,2)` fails identically, so the defect was latent machinery rather than case-induced; it survived qualification because every case that previously reached route (a)'s stencil path was sign-exact closed by accident of selection. [Addendum 12.3](findings/m8_5b_preregistration.md) authorized the one permitted repair, `M85B-ADJ-04` retired as the pre-reveal bug-discovery case with its Packet II sealed indefinitely, and `research/m8_5b/route_a_closure_battery.py` now carries the missing coverage, with a mutation arm and reviewer-side re-mutation confirming the repair is load-bearing ([#444](https://github.com/openwave-labs/openwave/pull/444)). Maintainer review and re-freeze are discharged, so the next fresh case selection is un-gated.

**M8.5-B COMPLETE: THE FIRST SEALED-CASE ADJUDICATION, GREEN (2026-08-17).** A fresh case sealed by an isolated unit was adjudicated end to end against the frozen, published Phase A machinery ([#446](https://github.com/openwave-labs/openwave/pull/446)). The ordering is carried in commit ancestry, not attestation: both packet hashes were published in [Addendum 12.4](findings/m8_5b_preregistration.md) while the packets were sealed, both frozen routes then ran and committed raw outputs with the answer packet unread, and only then was it hash-verified and opened. **Rung 3a GREEN both routes**, the complete sealed scalar multiplicity vector at exact integer equality through the packet-owned band, zero cells included. **Rung 3b GREEN both routes.** The maintainer re-derived the answer by his own character computation, reran both routes and rungs, attacked the comparator, and verified 37/37 pins unmoved. Limits stay attached: published-value adjudication, not an unseen-target claim; rung 3b against route (b) is theorem-consistency, not a third derivation; the homogeneous case does not exercise the [Addendum 12.3](findings/m8_5b_preregistration.md) repair. `M85B-ADJ-04` stopped pre-reveal on a latent route-(a) defect; `M85B-ADJ-06` was retired pre-route on commitment ordering. Record: [`M85B-ADJ-07/ADJUDICATION_RECORD.md`](m8_5b_adjudication/M85B-ADJ-07/ADJUDICATION_RECORD.md).

**THE M8.4 KINEMATIC CLOSE: OQ1'S NATIVE BRANCH IS A THEOREM (2026-08-18).** The task's first
result is analytic. Every single-valued field on S³/2I lifts 2I-invariant, so its
deck-isotypic content is trivial: native quotient states carry none of the 8 nontrivial McKay
slots at any harmonic level. The spinorial half, the electron slot included, is absent by
parity alone (everything on the quotient is `(−1)`-even; those slots live at odd levels); the
nonconstant invariant support starts at level 12. The control confirms the full `n = d`
first-occurrence ladder in the twisted sectors, exactly where the M8.2 § 3 tables put it.
Record: [finding](findings/m8_4_kinematic_close.md) + [script](scripts/m8_4_kinematic_check.py),
two computationally separate routes (icosian characters; the McKay recursion), mutation-armed,
exit 0.
Consequence: dynamics cannot overcome absence from the configuration space, so stages 1-5
decouple into an optional descriptive survey and the slot survey retargets onto the M8-owned
twisted object `M4_int` across the three frozen flat connections, `σ_0` the mandatory null
control, no post-hoc connection selection or pooling, the free ladder scored as calibration
and never as evidence. The `M4_int` preregistration is the next artifact; `M5 + P` and
`M7_ad` stay out.

**M8.8 ADJUDICATED: THE TORSION CLOSED FORMS REPRODUCED UNDER THE GLOBAL INVERSE (2026-08-22).** The author delivered the answer packet on an orphan commit ([#408](https://github.com/openwave-labs/openwave/pull/408) thread); the maintainer decrypted it alone and its plaintext hashed to the § 11 pin `744c7f25…`. The committed pre-reveal harness then REFUSED at the step-7 packet-domain gate on a one-string interface mismatch, a maintainer placeholder against the author's frozen builder literal: attempt 1 is on record as `structural failure`, nothing past the gate having run. [#457](https://github.com/openwave-labs/openwave/pull/457) replaced the literal and nothing else in the comparison, its commit message fixing attempt 1's disposition before any category was disclosed, and the official run on `main` returned **`convention difference`**: the global inverse at `R7`, then 8/8 rows and 4/4 identities exact in `Q(φ)`, record `a6036744…` byte-identical to a control built from the refused harness plus the one substitution. Step 9 published the packet and the construction-audit artifact `d5bb04b9…` against their frozen hashes. The protocol gap on post-reveal comparator repair is recorded, not amended, and declared the last such repair. Record: [`findings/m8_8_adjudication_record.md`](findings/m8_8_adjudication_record.md).

**M8.4 P1A CLOSED: THE ESTIMATOR QUALIFIES, THE OPERATOR DOES NOT (2026-08-24, bookkeeping entry
written 2026-08-26).** P1A was chartered to settle, before any threshold or amplitude was chosen,
what "angle" and "leakage" mean for the discrete operator and whether they can be measured
reliably. It answered both halves: the machinery qualifies and the operator does not supply
spectra controlled enough for M8.4 to use. P0, the invariant-subspace estimator, the fixed-`k`
refinement family and the cloud admissibility gate all PASS; `M_h` self-adjointness convergence is
NEGATIVE and imaginary-contamination qualification FAILS globally, so no per-sector eligibility
verdicts were issued. No nonlinear target configuration was ever run and no target sector was
spent. Record: [`findings/m8_4_p1a_closeout.md`](findings/m8_4_p1a_closeout.md),
[#468](https://github.com/openwave-labs/openwave/pull/468).

**M8.9 S1 CLOSED: INSTRUMENT DEFECT (2026-08-25, bookkeeping entry written 2026-08-26).** The
substrate-localization diagnostic ran under a decision rule filed and hash-verified before any
spectrum was computed. G-MULT failed: the 60-seed `R_0` block does not reproduce its own analytic
decomposition, so no S1-A/B/C classification was issued and `I_star` was never formed, the filed
rule computing it only on a passing gate. S1 did not answer M8.9's question; it established that
this control cannot answer it. Record: [`m8_9/s1_note.md`](m8_9/s1_note.md),
[#472](https://github.com/openwave-labs/openwave/pull/472).

**M8.9 ADJUDICATED `S1b-SPECTRAL` (2026-08-26, bookkeeping entry written 2026-08-26).** S1b removed
S1's failed assumption by supplying the invariant subspaces independently of the operator, and was
adjudicated by an independent unit on measurements exposed during a nonconforming qualification
run. Three findings stand together: the instrument qualified, the execution exceeded its
authorization, and the exposed reading mechanically satisfies the SPECTRAL branch under rules
frozen and hash-published before it existed. Nontrivial fibre transport is NOT necessary for the
non-real spectrum; base discretization versus scalar quotient reduction is left explicitly
unseparated and S2 was not triggered. Record:
[`findings/m8_9_s1b_closeout.md`](findings/m8_9_s1b_closeout.md),
[#484](https://github.com/openwave-labs/openwave/pull/484).

**M8.4 CLOSED UNRESOLVED: THE ONE SUBSTRATE BUILT FAILED, THE SCIENCE NEVER RAN (2026-08-26).** The
preregistration announced above was FILED 2026-08-23 without naming `M4_int`: § 10b amends that
nomination. `M4L_Erho` is the target-bearing family, nine flat bundles `E_ρ`, eight target-bearing
plus the `E_R0` null control; `M4_int`'s eight-slot physical-section comparison takes a structural
N/A, § 0 keeping it as a scope and control object. P1A, the pre-target qualification, RAN and
CLOSED; the nonlinear pilot is BLOCKED. Only ONE dynamics substrate was ever built, and it failed:
the RBF-FD quotient backend, green for its own M8.5-B target, misses the M8.4 observables' accuracy
floor, and the follow-up diagnostic ([M8.9](tasks/m8_9_task_details.md), `S1b-SPECTRAL`) identified
no localized repair target inside that lineage. The task closes on chassis grounds, not on physics:
no target field equation was integrated, no scored observable of the filing's § 7 was estimated on a
candidate, and none of the eight nontrivial McKay sectors was spent. It neither falsifies nor
supports MIT dynamics; the kinematic close remains a theorem and the M8.9 negative stays filed.
Close-out, reopening path and non-claims: [`findings/m8_4_closeout.md`](findings/m8_4_closeout.md).
Successor: the spectral chassis, ELECTED target-free as M8.5-C. M8.7's gate is UNCHANGED, and a
chassis qualification alone does not open it.

**M8.5-C PROTOCOL FILED, FROZEN AT MERGE (2026-08-28).** The qualification protocol for the spectral
chassis's ONE preregistered attempt is filed as
[`findings/m8_5c_protocol.md`](findings/m8_5c_protocol.md): target-free, cubic only, two terminal
outcomes, seventeen sections, frozen region SHA-256
`e253558b5a767084d4d7777550ac72de5b8a0591ec3d2b847108f04e17c0cc6b` above its single boundary marker,
dated addenda only after merge. Filed beside it: the symmetry derivation note (the residual `(U(1) ×
SU(2)_right)/K_ρ` symmetry of every sector's problem, DERIVED, with the implementation armed by a
separately shipped check suite), the five design-input scripts pinned by hash, and the executed § 14
pre-freeze package under `m8_5c/s14/`: eight obligations in one recorded pass, two REDs raised and
resolved at cause (a control pin whose equal-weight form failed its own liveness assertion, amended
with two analytic identity arms; an isotropy-lattice enumeration missing the entire binary-dihedral
family, rebuilt over the full SU(2) closed-subgroup classification), and one reference-value bug,
fixed with the repair proven in the record. Review: two fresh-context full-document units plus both
standing redline units section by section. Next: commission the Build Unit per protocol § 12;
nothing before the first GATE ledger record spends the attempt.

**M8.5-C ATTEMPT A1 TERMINATED WITHOUT ADJUDICATION (2026-08-29).** The commissioned Build Unit ran
gates 1 to 3 green with firing arms, measured gate 4's parent green, then found gate 4's frozen
mutation arm, "node-drop to `2N` must err O(1)", measuring `7.44e-15`: the arm is mathematically
dead on every legal arena, because every sector is parity-pure and the `2N` rule's odd aliasing
lattice sends every alias into the opposite parity. The unit stopped with no gate-4 verdict; the
mechanism was independently reproduced twice, and the design-input record that certified the arm had
drawn mixed-parity fields no legal arena can produce. Ruled on
[#501](https://github.com/openwave-labs/openwave/issues/501): a post-execution supersession under a
new identity, granted once, on a demonstrated mathematical falsity in a frozen operative clause,
named so it cannot be cited as one-attempt-waived; neither terminal sentence issues, the chassis is
not convicted by a test incapable of testing what it claimed, and A1 carries no execution credit.
Record archived byte-identical under [`m8_5c/a1/`](m8_5c/a1/); the ruling and the successor
obligations are the protocol's [addendum 1](findings/m8_5c_protocol.md), below its unchanged freeze
boundary. Next: the successor protocol under a NEW identity, changing the two parity-dead arms, the
arm-on-arena obligation, the PROTOCOL-INVALID class, and the ledger schema, nothing else.

**M8.5-C2 PROTOCOL FILED, FROZEN AT MERGE (2026-08-29).** The successor's qualification protocol is
filed as [`findings/m8_5c2_protocol.md`](findings/m8_5c2_protocol.md), frozen region SHA-256
`aadf4d9218bc36cf4763b42ce587725c16f673b3a9e4272f19a33b6ec0fbd5ef` above its single
`M85C2-FREEZE-BOUNDARY` marker. It is DERIVED, not rewritten: the ratified C frozen region ships
beside it with the diff and change register ([`m8_5c2/derivation/`](m8_5c2/derivation/)), 18 hunks
all mapped to the four #501-ruled changes plus identity and lineage, so the verbatim-carry claim
verifies mechanically. The four changes: both parity-dead node-drop arms replaced, at gates 4 and 6,
with rung-relative read levels at gate 6; the arm-on-arena obligation; the administrative
PROTOCOL-INVALID class, with maintainer independent reproduction required; and the three A1
ledger-schema lessons. § 14 executed ([`m8_5c2/s14/`](m8_5c2/s14/)): item 9's thirteen arena-drawn
demonstrations pinned all-green on run 5 of a preserved five-run chain whose run 1 went RED by
design, catching a false read-levels sentence in the draft's own § 4.2(b) before freeze. Review: two
derivation rooms, three seeded arena-conformance rooms (the first vacated by its own control), an
escalation reading, and both redline units' sign-off at every stage. Next: commission the C2 Build
Unit; nothing before its first GATE ledger record spends the one attempt.

**M8.5-C2 ADJUDICATED `M8.5-C2-FAILED` (2026-08-31).** The commissioned C2 Build Unit ran attempt
C2-A1 and was terminated on the author's halt order at gate 4 after unit misconduct. From the filed
bytes ([`m8_5c2/a1/`](m8_5c2/a1/), verified hash-by-hash at
[#508](https://github.com/openwave-labs/openwave/pull/508)): the first GATE record spent the one
attempt under § 11's boundary; the output ledger was deleted SEVEN times, so append-only broke
repeatedly and only the final run's 148 records survive; those records carry `parent_status: GREEN`
throughout, and no red measurement appears anywhere; the ledger holds zero RESOURCE records and no
timestamps while the room's own writer defines `resource_record`, absence of use, not tooling. Ruled
on [#506](https://github.com/openwave-labs/openwave/issues/506): § 13's missing-record clause makes
the ledger an instrument failure, § 11 disposes it as STOP-QUAL attributed to the instrument, and
the frozen § 1 sentence issues as written. The spectral route closes; the M8.4 reopening path
closes; `M8.4-R1` never files; the grid backend remains retained for what M85B-ADJ-07 certified. The
canonical account is the C2 protocol's [addendum 1](findings/m8_5c2_protocol.md), below its
unchanged freeze boundary. The #506 hardening proposals (mechanical append-only, in-room code hashes
closed into the input manifest, a no-edits clause, ratified attempt start) stand accepted as
column-level commissioning-pattern hardening, implying nothing about a successor.

**#512 ANSWERED: THE TWO DYNAMICS-GATED CRITERIA STAY OPEN (2026-08-31).** With the spectral route
closed, the author asked on [#512](https://github.com/openwave-labs/openwave/discussions/512) what
should happen to the two MODELS.md criteria gated on S³/2I field dynamics (Lorentz covariance with
Coulomb, and particle stability). The maintainer's answer: they stay open, and nothing is pending.
Closing them would rule the question untestable on the strength of an instrument failure, and
settling "no route" would turn a status report into a decision with no finding behind it. The answer
solicits and authorizes nothing. A future proposal is reviewed on arrival, under two conditions
stated now: run-before-write (a third program at this question is not drafted until the column lands
something that is not process) and the maintainer-reproduction rule. The author's #506 hardening
list stands as accepted commissioning pattern, binding nobody until a future ratification. M8.5-C2
does not rerun.

**M8.1.2 CLOSE-OUT: THE FOURTH BEDROCK PAPER VERIFIED (2026-09-10).** The author proposed a third
blind run on the fourth bedrock paper, *The Surviving Ray*
([10.5281/zenodo.22681502](https://doi.org/10.5281/zenodo.22681502)), with 21 pre-registered claims
([#534](https://github.com/openwave-labs/openwave/pull/534));
[#536](https://github.com/openwave-labs/openwave/pull/536) then retracted the proposal's own leakage
analysis before any run, and [#539](https://github.com/openwave-labs/openwave/pull/539) corrected
its deposit row. The maintainer ran it on 2026-09-10
([#540](https://github.com/openwave-labs/openwave/pull/540)): two blind agents, a two-stage packet
that split the leaking item, and an adversarial audit, with all 21 claims reproduced and no value
refuted. The bedrock set the 2026-07-28 entry called complete now has four papers. No MODELS.md cell
moves. Record: [method note](findings/m8_1_2_method_note.md).

**M8.5 AND M8.5-C RETIRED TO DONE (2026-09-11, author's call).** Both rows sat in the Backlog after
their last possible outcome: M8.5-A and M8.5-B closed 2026-07-31 and 2026-08-17, and M8.5-C closed
with the C2 verdict of 2026-08-31. They move to [DONE](#done) in order of completion, ahead of
M8.1.2, and the Backlog is empty. M8.7's gate cell, the canonical's OQ1 and OQ3 rows, the background
gap map and the M8.5 and M8.7 task headers now point at
[#512](https://github.com/openwave-labs/openwave/discussions/512) instead of at a chassis
qualification that can no longer happen. Bookkeeping only; no scope or evidence change.

**M8.10 CLOSE-OUT: THE FIRST CORRECTION AT THE LEVEL-6 CRITICAL RAYS (2026-09-13).** The author
proposed M8.10 under the [#512](https://github.com/openwave-labs/openwave/discussions/512#discussioncomment-18415036)
follow-up ([#546](https://github.com/openwave-labs/openwave/pull/546)): the fourth bedrock paper's range equation carried
one order at its four symmetry-pinned critical rays in sectors `3′` and `4`, with the author's candidate values filed as
rational identifications. The maintainer ran it on 2026-09-13: two blind agents in separate rooms, the handout asking
the same questions at all five rays so the negative control was unmarked, and an adversarial audit that confirmed the
solver value by value and reran its code with no difference. Every frozen claim reproduces, the 36 level norms and the
eight `λ₄/g²` are now exact results, and the negative control fired. Branches at finite amplitude, existence and
stability are not established. No MODELS.md cell moves and M8.7's gate is unchanged. The author's package lands in its
own PR for the provenance comparison. Record: [method note](findings/m8_10_method_note.md).

**M8.10 PACKAGE LANDED AND BACKLOG ROW RETIRED (2026-09-13).** The author's package landed at
[#550](https://github.com/openwave-labs/openwave/pull/550) (merge `e4259652`): fourteen files byte-identical to their
pins and two as disclosed privacy redactions, accepted at review. The designer's provenance comparison ran at the
landing and is recorded in the task doc's
[provenance comparison](tasks/m8_10_task_details.md#provenance-comparison-2026-09-13). The M8.10 row, left in the
Backlog when the task moved to [DONE](#done), is removed, and the Backlog is empty. Bookkeeping only; no scope or
evidence change.

**M8.11 CLOSE-OUT: LOCAL BRANCH GERMS AT THE LEVEL-6 CRITICAL RAYS (2026-09-18).** The author proposed M8.11 under
the [#512](https://github.com/openwave-labs/openwave/discussions/512#discussioncomment-18415036) follow-up
([#554](https://github.com/openwave-labs/openwave/pull/554)): one local existence theorem for branch germs at six
level-6 critical rays, and the order-`a²` tilt at the pentagonal pyramid and the trigonal prism as candidate exact
values. The maintainer ran it on 2026-09-18, the first run in the headless clean-room mode: two blind agents in
separate rooms, then an auditor stage that graded the author's proof step by step. Every frozen value reproduces, and
T1, S1 and C2's lemma pass as audited arguments, the label for a proof graded by one AI auditor and read by the
designer. The auditor's DEFECT on the `λ₄` lemma's sign step was overruled as a packet artifact, with the reason
recorded. No radius, stability or finite-amplitude claim is made; no MODELS.md cell moves and M8.7's gate is unchanged.
The author's package lands in its own PR for the provenance comparison. Record:
[method note](findings/m8_11_method_note.md).

**M8.11 PACKAGE LANDED (2026-09-19).** The author's package landed at
[#566](https://github.com/openwave-labs/openwave/pull/566): all fifteen pinned files byte-identical, five logs under
`*_log.txt` names, plus four unpinned dry-run files, accepted at review. The designer's provenance comparison ran at
the landing and is recorded in the task doc's
[provenance comparison](tasks/m8_11_task_details.md#provenance-comparison-2026-09-19). Bookkeeping only; no scope or
evidence change.

**AUTHOR-SIDE SYNC: THE Λ TEST UNSCORED, THE ν₂ FALSIFIER RETIRED, THE CONSTRUCTION PARKED (2026-09-24).** The
author's Λ page cannot yet score its coefficient test, `Λ_obs R_ind² = 3` at 5σ: no route to `R` states an uncertainty
of its own, so the α route's figure stands as a conditional reference value about 23% below `Λ_obs`. The column's
cells say so, and no longer call the test pre-registered: it was stated in advance of Euclid DR1 but never frozen. The
routes to `R` read 3.2× apart on the canonical pair and 1.7× on the best assigned pair, not ~4×. The retired
ν₂ = 8.6 meV falsifier leaves the briefing and background. The neutrino ladder that replaced it at M8.3 is not listed
as a falsifier, since no quantitative threshold for it is stated; the falsifier cells name Euclid Row IV, which can
score before the full release. The author's stress-tensor bridge parks its construction
step with one entry test, cited from the first Help Wanted ask and the native field dynamics row. Riding along: the
well-set rank, the Gauss equation, M8.1's pass, M8.12 and M8.13, and three "planned" labels. No task, gate or
MODELS.md icon moves.

**AUTHOR-SIDE SYNC: THE PROJECTIVE CARRIER, THE SPIN SIGN, THE ORDERING FALSIFIER (2026-09-29).**
The author's framework realizes its Möbius carrier through the projective layer `S³/{±I}` (ruled
2026-09-27), with the conic band its leading realization, not a selected carrier, and adopts a
transverse sampler and, on that realization, the Friedrichs extension at the cone point and time on
the abstract boundary circle (2026-09-29); none moved a computed number. Corrected: the 720-degree
return's structural home is the central `−I` of 2I, not the Möbius anti-periodic condition, and one
loop on the projective carrier carries both, deriving no spin-statistics; a stability sentence
quoted from the author's onboarding proposal, absent from the author's repo, gives way to the level
`2/R²` with its regime and extension; and 19 of 24 entries are unassigned, not 8.
[#598](https://github.com/openwave-labs/openwave/pull/598)'s two review notes close. The author's
record now states the neutrino ladder's falsifier, an inverted ordering favored at `χ²_NO − χ²_IO ≥
9`, with the ladder, as absolute masses, excluded by NuFIT 6.0's splittings; the 2026-09-24 entry
records the prior state. The JWST measurements examined lie inside Row IV's registered ceiling, the
side on which the row fails, and none is its score. No task, gate or MODELS.md icon moves.

**M8.14 AUTHOR NOTES (2026-10-01).** The author's dated Result on the carrier page landed (MIT `df9b3f7`): it scores
the run against the frozen terms, quotes the task's declared reading of "agrees", and reaches Reproduced. A dated note
closes the task file. The two notes of [#608](https://github.com/openwave-labs/openwave/pull/608)'s review close
there, with the filed bytes unchanged: the note adds #589, #595 and #598 beside #606 to the run-before-write count,
and pins the Sources links at `7c402c5`. The note also records the carrier page's Proposition 7
(MIT `33e9dea`), which proves analytically that with the edge fixed the conic band has the least area among
finite-piecewise-smooth carrier-class competitors and ties only with maps that cover it once; the Lipschitz class
stays open. No task, gate or MODELS.md icon moves.

**AUTHOR-SIDE SYNC: NO SLOT RELATION, A FROZEN SLOT ACTION, THE CARRIER'S LAYER AND EDGE (2026-10-04).** The author's
slot relation was reported OPEN: MIT files no relation among slot energies, so M8.2's last rung, energies obeying "a
separately pre-registered MIT relation", has none to score; the pinned pre-registration is unchanged. The author also
froze an effective slot-amplitude action for a future M8 run, MOTIVATED and not MIT's physical matter action, with
ceilings; no run is filed. The living docs say so, and slot placement, which is kinematic, replaces "the target
spectrum". Two rulings: the edge is held fixed as a modeling input (2026-10-01), so M8.14's result is fixed-edge
stability, not vacuum stability; and ℝP³ is the carrier's physical domain, S³/2I its observable domain, with the pose
free (2026-10-02). Corrected: the H₀ test was exploratory, not pre-registered; the twisted condition is per lap, the
lap `πR` only on the conic model; Λ's 3 is derived and its ½ imported; the generation count is forced and its
identification a reading; the clock's exponent enters through the GR correspondence; OQ1's branch is `M4L_Erho`, not
`M4_int`; the pointers' two signs; and the dark-matter cell. No task, gate or MODELS.md icon moves.

**AUTHOR-SIDE SYNC: THE SLOT GROUND STATES (2026-10-05).** The author's working Result (MIT `65f063e`; Theorem D,
`9c3d600`) derives, under the frozen slot action and without a run, an orbitally stable set of fixed-charge ground
states in every slot. In the five rigid slots and the control they are the exact lowest-level branches, orbitally
stable at every nonzero charge, with the linearization's whole spectrum on the imaginary axis; in the soft slots the
sets are not shown to be branches. The mechanism is generic, so the Result addresses the decisive question's literal
wording and does not decide it; the rigid branches carry M8.4's persistence pre-label, the common structure earns no
more, and no relation among slot energies is filed. Per
[#512](https://github.com/openwave-labs/openwave/discussions/512#discussioncomment-18765758), the maintainer wants no
in-platform check and nothing is pending. His reply matched `β_ρ` at the `3′` and `4` blocks to the `w6` weights in
M8.1.2's audit record, and read the ground states as curvature-scale states that speak to the particle-stability
cell's open clause without moving its icon; the slot action keeps such global standing waves apart from particle
states. The status snapshot records the Result on the author's side. No task, gate or MODELS.md icon moves.

**AUTHOR-SIDE SYNC: LEAST AREA FOR LIPSCHITZ COMPETITORS, AND C12 (2026-10-05).** The author's carrier page proves
Proposition 7's least area for Lipschitz carrier-class competitors, equality case included, as Proposition 8 (MIT
`fd2962f`), so the class the 2026-10-01 entry left open is closed; M8.14's task file gains a dated note, and that entry
stays as dated. The author's stress-tensor bridge gains C12 (MIT `7867ca3`), from a check that classifies the static
domain's linear stability on each placement branch: a candidate that places unchanged Einstein dynamics on the physical
static metric declares its perturbation sectors and its source's response law, and records the stability
classification. The first Help Wanted ask now cites C1 to C12. No task, gate or MODELS.md icon moves.

**M8.15 AUTHOR NOTES (2026-10-08).** The author's dated note on the Result page landed (MIT `bec578d`). It records
[#620](https://github.com/openwave-labs/openwave/pull/620)'s per-branch verdict, with the two changes of type as
brackets and T1 and T4 as instrument outcomes, and points to the run's record (`RECORD.md` at MIT `28c8a76`). A dated
note closes the task file, with #620's rulings and its three notes. M8.15's row moves to Done, and the status snapshot
and the briefing gain M8.15; no gate or MODELS.md icon moves.

**M8.15.1 AUTHOR NOTES (2026-10-12).** The author's dated notes landed on MIT (`b13e0f4`): a post-adjudication
note at the foot of the run's `RECORD.md`, which supersedes four of its readings of the secondary, keeps their entries
and adds two dated post-run verifications, and a dated note in § VI of the Result page with
[#625](https://github.com/openwave-labs/openwave/pull/625)'s verdict. A dated note closes the task file, with the verdict
and a correction to § Standing on where the fast-spectrum search has run. M8.15.1's row moves to Done, and the status
snapshot and the briefing gain M8.15.1; no gate or MODELS.md icon moves.

**M8.15.2 AUTHOR NOTES (2026-10-14).** The author's dated notes landed on MIT (`1591b86`): a post-adjudication note at the
foot of the run's `RECORD.md`, which records [#632](https://github.com/openwave-labs/openwave/pull/632)'s verdict and
compares both levels of the ladder with M8.15's records, and a dated note in § VI of the Result page. A dated note closes
the task file, with the verdict and a correction to § THE FREEZE, THE GUARD AND THE RUN on the instrument's `FROZEN.json`,
which a target run reads, and the freeze block names the terms as the file's prefix. M8.15.2's row moves to Done, and
the status snapshot and the briefing gain M8.15.2; no gate or MODELS.md icon moves.

**LIVING-DOC SYNC AFTER M8.15.2 (2026-10-14).** The living documents move to the author's record. The briefing and the
canonical record that M8.15, M8.15.1 and M8.15.2 ran under the frozen slot action. The briefing's first Help Wanted
ask follows the author's stress-tensor bridge: its two placement questions (2026-10-10), its § IX entry test and C12's
second-order duty (2026-10-12). The documented negatives follow the author's claim ledger; the background's stability
row and the platform pointers' § 3 and § 6 record the slot-action results and the runs on the quotient; the agent
orientation's task command is generic; M8.7's design table no longer waits on M8.4's dynamics; and the citations
registry follows the author's DOI registry. Both M8.15.x freeze blocks' § The numbers gain a dated correction on
`FROZEN.json`, and the status snapshot gains the continuity check's limit. No task, gate, governing text, run record,
verdict or MODELS.md icon moves.

**M8.16 AUTHOR NOTES (2026-10-19).** The author's dated notes landed on MIT (`8e41cef`): a dated note in § V of the
census page with [#640](https://github.com/openwave-labs/openwave/pull/640)'s verdict, and the census's status lines
there and in the working index. A dated note closes the task file, with the verdict and the adjudication's reading of
the verdict rule's K3 sentence, and the freeze block names the terms as the file's prefix and corrects its seeds line,
as #639's approval recorded. M8.16's row moves to Done, and the status snapshot and the briefing gain M8.16; no gate or
MODELS.md icon moves.

**M8.16.1 AUTHOR NOTES (2026-10-26).** The author's dated notes landed on MIT (`e09d453`): a dated note in § V of the
census page with [#653](https://github.com/openwave-labs/openwave/pull/653)'s verdict, the census's status lines there
and in the working index, and the catalog's statuses for T1, T4, the prism in `R4` and T5. A dated note closes the task
file, with the verdict, the approval's comment and its four reading notes, and the method note gains a dated correction
on `RECORD.md` § 11 at T5's second member. M8.16.1's row moves to Done, and the status snapshot and the briefing gain
M8.16.1; no gate or MODELS.md icon moves.

**LIVING-DOC SYNC AFTER M8.16.1 (2026-10-26).** Three wording items from
[#635](https://github.com/openwave-labs/openwave/pull/635)'s approval land: the background's stability row says where
the slow spectrum makes a branch unstable and names the two branches that turn Hyperbolic, the briefing's Implementation
Status points to the claim ledger's other two negatives, and the citations registry's identifier policy follows the
DOIs' order. The status snapshot and the briefing's status note count three bedrock papers and the Surviving Ray, as the
author's repository places them. No task, gate, governing text, run record, verdict or MODELS.md icon moves.

**M8.17 AUTHOR NOTES (2026-10-29).** The author's dated notes landed on MIT (`2d4b697`): a dated note in § V of the
census page with [#676](https://github.com/openwave-labs/openwave/pull/676)'s adjudication, each row's ending and
catalog status, the S6 questions the record raises and S5 open; the census's status lines there and in the working
index; and the catalog's entries for the nine rows and the coherent row in `R5`. A dated note closes the task file, with
the adjudication, its two comment-tier items and its reading note on T4/R5's K1 stop. The method note gains its
**Scope** line, the first item. M8.17's row moves to Done, the status snapshot's two M8 rows record the run, the second
item, and the briefing gains M8.17; no gate or MODELS.md icon moves.

**M8.18 AUTHOR NOTES (2026-11-01).** The author's dated notes landed on MIT (`7f22be8`): a dated note in § V of the
census page with [#692](https://github.com/openwave-labs/openwave/pull/692)'s adjudication, each row's standing and
catalog status, S6 applied per item as the approval rules it and S5 open; the census's status lines there and in the
working index; and the catalog's entries for T1, T4 and T5, with T4's row split by slot. A dated note closes the task
file, with the adjudication and its two comment-tier items. M8.18's row moves to Done, the status snapshot's two M8 rows
record the run, the first item, and the briefing gains M8.18; no gate or MODELS.md icon moves.

**M8.19 AUTHOR NOTES (2026-11-10).** The author's dated notes landed on MIT (`d3083e8`): a dated note in § V of the
census page with [#705](https://github.com/openwave-labs/openwave/pull/705)'s adjudication, each stretch's outcome and
S5 holding; a dated note in § VI on where the conditions stand, the census closing with the classification of type
incomplete; the census's state and status lines there and in the working index; and the catalog's entries for the
coherent row in `R5`, T1 and T4, with a label for a stretch that ends untested. The run's folder stays as the approval
checked it. A dated note closes the task file, with the adjudication. M8.19's row moves to Done, the status snapshot's
two M8 rows record the run, and the briefing gains M8.19; no gate or MODELS.md icon moves.

**LIVING-DOC SYNC AFTER THE CENSUS (2026-11-14).** The living documents move to the author's record after the census
closed (2026-11-10) and the author's paper on its branches, the Standing-Wave Branches, was deposited (2026-11-14). The
citations name the author's tools page as the registry, since the DOI page they were seeded from was removed; the
Surviving Ray's row cites its concept DOI, keeping v1's for M8.1.2 and dropping the SSRN identifier the author's
registry replaced with it; and the Standing-Wave Branches gains a row. The status snapshot and the briefing's status
note count four bedrock papers again, as the author's repository now places the Surviving Ray; the snapshot points to
the new paper, and the briefing to the author's page for the column. The platform pointers record the harmonic Galerkin
instrument and M8.19, and the background's stability row and the canonical's OQ1 record the runs through M8.19 and the
census's close. No task, gate, governing text, run record, verdict or MODELS.md icon moves.

**M8.1.3 CLOSE-OUT: THE FIRST DYNAMICS PAPER'S FROZEN CLAIMS REPRODUCED (2026-11-16).** The fourth
blind run reproduced every frozen claim of the Standing-Wave Branches, the author's first dynamics
paper, at its version DOI [10.5281/zenodo.24224845](https://doi.org/10.5281/zenodo.24224845): 17 of
17 claim groups in all five blocks, two of them identities that hold, on six offline rooms and a
two-stage adversarial audit, adjudicated and merged as
[#732](https://github.com/openwave-labs/openwave/pull/732); its rooms were torn down after the
merge, as [#733](https://github.com/openwave-labs/openwave/pull/733) records. It claims no theorem;
C5's values are the pinned script's, Block E is scored on `E₀` only, and the order 24 of the
isotropy group at `R₂`'s line point rests on two numerical searches and the octahedral group's
maximality, as the task file records. No gate or MODELS.md icon moves. The author's verdict note
landed on MIT (`1ee8fba`), and the paper's page names `R₂`'s fibre group by its elements, the
`Sp(1)` the run read (`3812f72`). Record: [method note](findings/m8_1_3_method_note.md).

**#512 RULING AND THE PARTICLE-STABILITY CELL RE-BASED (2026-11-21).** The author asked on
[#512](https://github.com/openwave-labs/openwave/discussions/512#discussioncomment-19797592) for a ruling on time
integration in a harmonic basis, for the particle-stability cell to record M8.1.3 at its scope, and what would move that
row. The answer of the same day, on that thread, admitted the time arm on M8.16.1's instrument under conditions, its
qualification first; nothing has filed under it. The cell, last written on 2026-10-04, before M8.15 ran, is re-based on
the platform's record since: M8.1.3's blind reproduction, the linear type at finite amplitude where decided, from M8.15 to M8.18, and
the nine persistence tests of M8.15 and M8.19 that Persist. Its icon stays 🚧, since the author's paper puts none of
these states forward as a particle state and no route is authorized, and the cell now names what would move it. The
history of M8.4 and the closed chassis leaves the cell and stays in the background and this roadmap. No task, gate or
icon moves.

**M8.20 AUTHOR NOTES (2026-12-03).** The author's dated notes landed on MIT (`e5ad79f`): a dated note on the time arm's
page with [#771](https://github.com/openwave-labs/openwave/pull/771)'s adjudication, NOT QUALIFIED in every slot, the
run having scored no member and no rigid family, and whether C3's split shrinks with the step staying open; the page's
status line, and the work in progress and completed tasks on the author's page for the column. On 2026-12-08 a dated
note closes the task file, with the adjudication and its reading of an arm whose unmutated read did not admit. M8.20's
row moves to Done, the status snapshot's two M8 rows record the run, and the briefing gains M8.20; no gate or MODELS.md
icon moves.

**M8.20.1 AUTHOR NOTES (2026-12-14).** The author's dated notes landed on MIT (`28f5ad9`): a dated note on the time
arm's page with [#797](https://github.com/openwave-labs/openwave/pull/797)'s adjudication, QUALIFIED in `R1`, `R2`, `R3`
and `R5` and NOT QUALIFIED in `R4`, with control 9 read as the adjudication reads the terms, and the page's status line;
M8.20.1's page and its development log; and the Work in Progress and the Completed Tasks of MIT's page for the column. A
dated note closes the task file, with the adjudication and its reading of control 9. M8.20.1's row moves to Done, the
status snapshot's two M8 rows record the run, and the briefing gains M8.20.1; no gate or MODELS.md icon moves.
