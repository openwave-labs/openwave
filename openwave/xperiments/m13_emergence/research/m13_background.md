# M13 background: what Emergence has, what it lacks, and why the column exists

> **Purpose.** This is the gap map behind the M13 column: what Emergence brings to
> the platform, what it is missing, and what a column for it is for. It was written
> by the maintainers at scaffold time (2026-12-22) from the application thread
> ([discussion #815](https://github.com/openwave-labs/openwave/discussions/815)),
> the paper of record and the author's repository at `v0.1.0`. The author owns the
> science; corrections by pull request or discussion are welcome.

## 1. What Emergence is

Emergence (Five-Stage Continuum Emergence EFT) starts from a question about assembly.
Chiral fermions on a wall, a stable soliton and ghost-free two-metric gravity each
exist in the literature; the author asks whether they stay consistent once they are
coupled in one infrared window, and checks the couplings one at a time: anomaly
inflow, stress conservation, spin-2 ghosts, preferred-frame speed shifts. Several of
the routes tried failed, and the application lists them as negatives.

Among the columns, M13 is a set of effective field theories rather than one field
with one action: each sector has its own action, and no parameter of one sector is
derived from another in the ledger. It is closest to the soliton columns in its $B = 1$
hedgehog, and to M9 in its gravity, where the action is supplied. The specification of
record is [`m13_theory_canonical.md`](m13_theory_canonical.md).

## 2. The gap map (what the M13 program must supply)

| Gap | The statement | What supplies it |
| --- | --- | --- |
| No prediction of a measured value | The ledger reads "0 SI/PDG lab mass predictions yet". This is the column's defining open problem | A first output set against data, with a unit anchor |
| No electron | The unbroken chiral $U(1)$ leaves all five wall fermions massless, and there is no vectorlike electromagnetism | A sector that gives a massive charged state. The application names no route to an electron; it names $SU(2)_L \times U(1)_Y$ with a Higgs field as an example route to a vectorlike electromagnetism for the soliton's coupling |
| Toy parameters | The soliton runs use $(1, 1, \sqrt{3}, 15)$, not measured ratios, and the four values are not derived from the wall | Runs at measured ratios, and a derivation from the wall |
| Supplied gravity | The Hassan-Rosen action and the tetrads' Einstein-Hilbert terms are supplied | An induced kinetic term with the right sign (the author's third open frontier) |
| The soliton's charge | `P267` and `P268` treat it differently | One electromagnetic coupling for the soliton |
| The clock beyond the rigid rotor | The rigid $J = 3/2$ level turns faster than the computed non-rigid branch reaches | Finite-rotation, non-rigid and one-loop corrections (the first open frontier) |
| The ultraviolet protection | A diagnostic, not realized on the wall | Wall dynamics that implement it (the second open frontier) |

> **`v0.2.1` update (2026-12-23, preserving the `v0.1.0` scaffold gap map above as historical record):** On the active `v0.2.1` candidate pin ([`m13_theory_canonical.md`](m13_theory_canonical.md)), `P282`–`P283` deliver the first zero-fit predictions against measured data ($m_{a_1}/m_\rho = 1.680$, minimally gauged $\mu_p/\mu_n = -1.443$, $g_A = 0.821$, $\langle r_n^2\rangle = -0.248\ \mathrm{fm}^2$, plus the documented minimal-YM KSRF-II miss $1.50$ vs $0.99$), `P272`/`P276` add a vectorlike wall electron (calibrated input $m_e = 0.511\ \mathrm{MeV}$), `P271` resolves the 2D/3D non-rigid sub-pion rotating branch, and `P273` Attempt `0002` places 4D $\mathcal{N}=1$ superspace protection on the wall; supplied gravity kinetic terms, the minimal-YM KSRF-II miss, 1-loop soliton Casimir shifts, and dynamical flavor selection remain open.

## 3. Evidence weight (the grading the column starts with)

| Layer | Weight | Why |
| --- | --- | --- |
| The written equations | read, not run | The sectors are written out in the paper and the derivation files. [M13.1](tasks/m13_1_task_details.md) tests whether one of them can be implemented from the page |
| The author's numerical suites | author-side, not run here | 17 proposals with 19 verifier runs (the application) |
| The Lean library | author-side, not built here | 531 checked theorem declarations, helper lemmas included, in six modules with no `sorry` (the application). By the paper and the author's answer, it certifies identities of the reduced models, not the physics |
| Numbers and identities quoted in the paper | 36 checks recomputed by the maintainers, all agree | From the stated formulas and quoted inputs (§ 4). It confirms arithmetic, not premises |
| The paper | the author's own publication | Recorded in [`../theory/_CITATIONS.md`](../theory/_CITATIONS.md) |

The practical rule for M13 tasks: **one row at a time, with the supplied pieces and the
toy parameters named.**

## 4. Onboarding evaluation of record (2026-12-19 to 2026-12-22)

| Check | Result |
| --- | --- |
| Provenance | Author account and public repository real and active; the application is a complete STEP 2 briefing with its ledger, negatives, open tensions, falsifiers and AI disclosure |
| First read, 2026-12-19 | 36 checks by a maintainers' script on numbers and identities quoted in the paper and its derivation files; all agree. The groups are in the [admission reply](https://github.com/openwave-labs/openwave/discussions/815#discussioncomment-20598757), section 3 |
| Four points raised then | The rigid $J = 3/2$ level above the computed branch, with no run at measured ratios; the soliton's charge under the wall's $U(1)$; no electron; the Sakharov sign resting on one unit. The author's application lists all four as open tensions |
| The pure-shear kernel, 2026-12-21 | Recomputed exactly (SymPy): the ratio to the $2E_2$ kernel has its minimum $\frac{2}{5} + \frac{4\sqrt{6}}{15} \approx 1.0532$ at $k^2/m_V^2 = 3 + 2\sqrt{6}$, above $31/30$ |
| The parameter count | No reproduced observable to weigh the inputs against. The count is run again when the first output is set against data |
| At scaffold, 2026-12-22 | Recomputed: the dielectric profile as $\mathrm{sech}^4$, the four-form identity at one random integer pair of tetrads, the three-kernel sum, the bound $27/236$. All agree |
| Tier | Per sector, by the author's answer ([canonical](m13_theory_canonical.md) § 4) |
| Not checked | None of the repository's scripts ran, no Lean build, no boundary-value solve, no Hessian spectrum, no loop quadrature, no running. Whether any bound is new to the literature was not looked at |

**Why admitted.** Admission asks whether the model hands the platform a closed system
to integrate, solve or eigen-decompose; cell status asks what has been derived. Each
sector writes its equations out, so the column opens. Nothing has been computed
in-platform, so every cell opens at 🚧. In the words of the onboarding guide, "A
decision is about testability, not about whether anyone agrees with the physics."

## 5. The author's FAQ

The five objections of [`ONBOARDING_MODELS.md`](../../../../ONBOARDING_MODELS.md) § 1.5,
with the author's answers of 2026-12-22, shortened by the maintainers. The full wording
is in the [archived post](archive/d815/_INDEX.md). These are the author's statements;
the last column says what the maintainers did with them.

| Objection | The author's answer | Maintainers' note |
| --- | --- | --- |
| "With enough machinery you can fit any numbers." | No empirical mass or coupling is fitted or claimed as a prediction. Reported numbers are identities of the stated actions or toy-ratio benchmarks | Matches the ledger |
| "Is one input really one input?" | The model claims neither "one input" nor "zero free parameters"; supplied scales, ratios and choices are listed in the ledger | Matches the ledger |
| "This theorem is really a definition / an identification." | Three kinds are kept apart: machine-checked identities of reduced models, numerical results, and physical identifications with supplied actions. Lean covers the first only | Matches the paper's own statement of scope |
| "Isn't the argument circular?" | What is not derived from an earlier stage is labeled supplied or conditional: both gravity actions, the soliton's parameters, the supersymmetric regulator. Failed routes are kept as negatives | Matches the canonical's §§ 4 and 10 |
| "This reproduces a known numerical coincidence." | No coincidence is used. The model builds on standard blocks and tests them together, "alongside new exact bounds" | The novelty of the bounds is the author's claim and was not checked |

## 6. Admission terms of record

From the admission reply
([discussioncomment-20598757](https://github.com/openwave-labs/openwave/discussions/815#discussioncomment-20598757)),
confirmed by the author on 2026-12-22:

| # | Term |
| --- | --- |
| 1 | **Your compute.** The runs, scripts and AI tokens behind every claim after M13.1 are the author's ([bring your own compute](../../../../ONBOARDING_MODELS.md#bring-your-own-compute-byoc)). The platform supplies the criteria, the scaffold and the review |
| 2 | **One pull request per concern,** from the author's fork with DCO sign-off, reviewed at maintainer pace |
| 3 | **The author owns the roadmap.** The author creates and orders the tasks on [`m13_roadmap.md`](m13_roadmap.md), and every script, data file and finding carries its task id |
| 4 | **Terms before runs.** A result that will claim a cell files its gates and inputs before the run |
| 5 | **The record stays with the author, in public.** The run record lives in the author's repository at a pinned public commit. The pull request brings the [method note](../../../../dev_docs/METHOD_NOTE.md) and a small script that regenerates the headline number. Nothing is imported in bulk |
| 6 | **One candidate at a time.** The column scores `v0.1.0` (at admission; `v0.2.1` since 2026-12-23). A changed action or an added sector is a new candidate, with its ancestry kept |
| 7 | **What admission means.** A column with every row at 🚧 and no cell earned |
