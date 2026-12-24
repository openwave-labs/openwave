# M5.80: a reading of the gates of the author's main paper, and of its decision D4

> Opened 2026-12-18 on the author's post of that day ([discussioncomment-20526159](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20526159); evidence, not resolution), the third of three items under "Where OpenWave could help most". Roadmap row: [`m5_roadmap.md`](../m5_roadmap.md). Thread record: [`m5_32_convo.md`](m5_32_convo.md).

**Status: closed on 2026-12-23.** The reading was made and frozen that day on the user's go, and its review was approved the same day ([the review](#task-review-2026-12-23-utc-approved-the-same-day)). The record is [`m5_80_findings.md`](m5_80_findings.md), with the values from outside the paper in [`m5_80_value_sheet.md`](m5_80_value_sheet.md), the scripts `m5_80_*.py` under [`research/scripts/`](../scripts/), their outputs under [`research/data/m5_80_outputs/`](../data/m5_80_outputs/) and the summary [`m5_80_summary.json`](../data/m5_80_summary.json). A plan was written on 2026-12-23 ([the section of that date](#task-planning-2026-12-23-the-reading-of-the-gates-and-of-decision-d4-on-version-40)) and was read four times by a second reader, with every finding folded in; nothing was read into a result before the go. The author answered the plan's post on 2026-12-23 ([the answer](#the-authors-answer-to-the-three-questions-2026-12-23-utc); [a second post](#the-authors-second-post-2026-12-23-utc-version-41-is-out)): the three defaults stand. Version 4.1 of the paper was filed the same day, and [Amendment 1](#amendment-1-2026-12-23-two-tables-of-version-41-with-their-context-quoted-beside-the-reading-after-it), approved by the user that day, sets two of its tables beside the result after the reading, as quotations. The author named the task's place in the run order on 2026-12-19 and named it next on 2026-12-23.

## The ask

"Criticism of the gates, and of decision D4: the even pion-mass pin (m_π ∝ v) against the odd, GMOR one."

The post describes the paper's section 10: "one candidate final action, ten anchors (G_N, G_F, m_H, m_W, m_Z, m_π, f_π, M_N, Δ−N, m_e) and nine gates: ππ scattering, the nucleon, nuclear one-pion exchange, neutron stars, the electron, m_π(v), no new light states, baryon number, and the electron's weak couplings." The milestone the post names for version 2.0 is one coefficient set that passes gates one to seven.

## What the record holds

| Item | State |
| --- | --- |
| the paper (version 1.0, doi:10.5281/zenodo.25397022, with source and scripts) | not filed when this stub was opened; the text of D4 and of the gates is known only from the post |
| the capstone 6.7, with its table that separates native results from matched or imported ones | not filed when this stub was opened |
| earlier reads of the author's documents | the capstone 6.6 and its predecessors, filed and cited in [`_CITATIONS.md`](../../theory/_CITATIONS.md) |

## What the task is

A desk reading with no run on a grid. Per gate and for D4: what the paper states, what would make the gate fail, which anchors it consumes, whether it is independent of the anchors, and a check by a script wherever a script can decide (a count of anchors against gates, a scaling, a closed form). For D4 the two candidates are stated side by side: a pion mass linear in the vacuum value, and the relation of the standard theory in which the squared pion mass is linear in the quark mass; the reading says what each predicts for the dependence that gate six names, and what data or lattice result separates them.

## What a plan has to settle first

| Question | Why It Decides The Task |
| --- | --- |
| the files | the paper, its source and its scripts are filed first under [`theory/`](../../theory/) with their rows in `_CITATIONS.md`; none of its scripts is run |
| the standard of a criticism | each point quotes the paper, states a check that can fail, and gives its result; a point with no check is marked as an opinion |
| the reader | the reading is made twice in separate contexts and the two are compared, as for every result of record |
| what goes to the author | the points with their checks, in the post that reports the task; the author rules on each |

## The paper filed, and the author's order (2026-12-19 UTC)

The paper's second release (version 2.0, 92 pages) was filed on 2026-12-19 with its rows in [`_CITATIONS.md`](../../theory/_CITATIONS.md); its source and scripts were not. In the answers of that day ([discussioncomment-20547756](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20547756); [thread record](m5_32_convo.md); evidence, not resolution) the author placed this task after [M5.78](m5_78_task_details.md) and named one change made after that release: "the local sextic makes the evolution non-hyperbolic at some admissible gradients. In the certified action the sextic is therefore the static limit of a propagating ω coupled to the baryon current, with static energy (g_ω²/2)∫B(m_ω² − ∇²)⁻¹B and g_ω²/4π = 20.0. The local sextic stays as its m_ω → ∞ limit." The reading states which release it reads, and takes the candidate action with that change only from a text the author has published.

## Not in this task

Any run of the paper's action on a grid; the charge radius ([M5.78](m5_78_task_details.md)); the twisting core ([M5.79](m5_79_task_details.md)).

## TASK PLANNING (2026-12-23): the reading of the gates and of decision D4, on version 4.0

This section plans a desk reading and does none of it. It fixes the release, the list of what is read, the form of a point, the words, the checks, the two readers and the comparison. The paper is a statement of the author: evidence, not resolution. Points are P-1 on and checks K-1 on; pages are those of the PDF of version 4.0.

**In short.** Version 4.0 still prints the nine gates and the ten anchors of the ask, in its section 10.2. Its guide to the reader (p. 8) calls sections 7 to 12 "the record of how we got there" and the present state pages 1 to 5 and sections A.48 to A.53; pages 3 and 5 carry other lists. Decision D4, open in versions 2.0 and 3.0, is decided there: a quark mass in the level, an odd pin. The reading takes the nine gates as printed, sets each beside the present state, and reads the evidence given for D4.

**Scope.** In: the inventory of § 2 (the action, the anchors, the nine gates in 17 parts and 44 numbered statements, D4 with its candidates and evidence), read by quotations, derivations, short scripts on quoted inputs and comparison with cited values. Not in: anything else in the 283 pages; other releases, except for what moved (§ 2); a run on a grid or of the paper's action; any script of the author's, opened, fetched or run; the physics beyond a check; the model as a whole; any cell of [`MODELS.md`](../../../../../MODELS.md).

**Definition of done.** Every numbered statement of § 2 has its word from each reader and a joint word, every part its summary; each of the 12 evidence rows of D4 has its answers; every point has the fields of § 3; the scripts run clean with their failing inputs; the comparison of § 6 is written; the joint points have been through one independent attempt to refute them. **Gating:** this plan's independent audit with its findings folded in; the plan's post on the thread and the author's answer; the user's go. **Run budget:** none, desk work in one go, at most three single-threaded processes at once.

**Size.** One value sheet of about 20 entries; two readings, each of 44 statements, 12 evidence rows and 22 checks; one comparison; one refutation pass over the joint points. A reader files at most three points per gate and six on D4, the ones with the strongest checks; a point on the action or a ledger counts under the gate that uses it, and what is left out is listed by title. The caps allow 33 points per reader, so at most 66 before the comparison; 12 to 20 joint points are expected.

### 1. The release and how it is read

Version 4.0 (22 December 2026, 283 pp; [citations](../../theory/_CITATIONS.md)), and no other for a word. The text extraction serves to search; **every quotation that holds a formula, a root, a fraction, an index or a table row is taken from the PDF page as an image.** The extraction displaces square roots, and D4 is a statement about one: it prints the odd pin's scaling as "mπ ∝ v", the same as the even pin's. Pages 1, 3, 5, 10, 33 to 36, 73, 76 and 134, and parts of pages 8, 9, 30, 41, 66, 74, 77, 88, 99, 111, 119, 121, 122, 140, 205, 223, 237 and 256 to 258, with pages 31 and 95, were viewed as images for this plan: equations (10) and (11), Table 6, all nine gates and the passages on D4 are legible there. A statement that stays illegible is listed as not read, never guessed. The release's source archive is not on file and is not fetched.

**Standing.** Page 8 sorts the release: pages 1 to 5 and sections A.48 to A.53 "are the present state (v4.0)"; sections 2 to 6 "give the structure of the chain and hold"; sections 7 to 12 and the earlier appendices "are the record of how we got there; most of their nucleon numbers" belong to earlier cards "and are superseded". Below these are PRESENT, STRUCTURE and RECORD. A fourth standing, WITHDRAWN, overrides them: the release withdraws, drops, corrects or supersedes that very number, card or calculation, at a page that is named with it. (Page 8's general sentence on "most of" the record's nucleon numbers leaves a passage at RECORD, since it does not say which.) **The rule.** A withdrawn number is never used against the present state, and no check charges a present-state page with leaving it out. The only point such a passage can carry is that the release still prints it at one place and withdraws it at another, where that is so. A search of the whole release for its words of withdrawal was made for this plan; of the passages cited below it marks five: (w1) the quark's dressing in A.43, a pion loop on each quark, with the table of p. 121 and its discussion on p. 122, "counted them twice and is withdrawn" (p. 140; also pp. 5, 127, 133, 257), cited in E1, E5 and G2a; the rest of A.43 is not withdrawn there, and p. 3 cites it for Δ−N; (w2) the bound $`M_Z`$ ≳ 4.2 GeV of p. 36, "withdrawn as not binding" (p. 258; also pp. 41, 125); (w3) the star card SO4-L14 of p. 31, "superseded card" (pp. 31, 35), "must be recomputed" (p. 99), behind G4a.3 to G4a.5 and in K-10 and K-21; (w4) the size 0.17 fm as a bound, "superseded below by 0.15 fm" (p. 19; also p. 9), used in G5c.2; (w5) one sentence of p. 95, "a doubled σ removes it", said of the zero $`k^*`$ of G3a, overtaken by p. 30 (removed "only for" σN ≳ 118 MeV or a smaller $`g_{\pi NN}`$) and p. 223 ("removed only above 118 MeV"), while the pair 0.2028 and 1.387 on that page stands. Section 1 of the release, which holds page 8, is not sorted there and is read as PRESENT.

**The author's posts of 2026-12-23** ([thread record](m5_32_convo.md)), statements of the author after the release: a version 4.1 is in preparation; "since version 4.0 the leptons of the paper are quanta of a first-order level; spin ½ and g = 2 come with it and are inherited. The twisting core is the older picture." This bears on G5a, whose text derives the three equalities "from the lifted frame" and "from the clock core". The gate is read as printed, with that statement beside it. No word of this reading speaks for a release that is not on file.

### 2. The inventory

**The candidate action**, equation (10), p. 33, "The candidate final action", in the release's notation:

```math
\mathcal{L}_{\mathrm{final}} = \sqrt{-g} \, \Big[ \tfrac{R}{2\kappa} - \tfrac12 (D_\mu n)^{T} D^\mu n - \lambda_H (n^{T} n - v^2)^2 + c \, u \cdot n - \mathcal{K}^{\mu}{}_{\mu}(M, \chi) + \tfrac{1}{32 e_S^2} \mathrm{tr} \, [D_\mu M, D_\nu M]^2 + c_6 B_\mu B^\mu - V_6(\mathrm{spec} \, M) - \tfrac14 W^a_{\mu\nu} W^{a\mu\nu} - \tfrac14 Y_{\mu\nu} Y^{\mu\nu} + g' Y_\mu (J^\mu_{\mathrm{top}} + \tfrac12 B^\mu) + \kappa_Z \tilde Z_\mu J^\mu_{\mathrm{top}} \Big]
```

**Equation (11)**, p. 35, the hadronic part as narrowed, which carries χ, $`M_Z`$ and β, absent from equation (10):

```math
\frac{\mathcal{L}_{\mathrm{had}}}{\sqrt{-g}} = \frac{F_\pi^2}{2} \Big[ - \tfrac12 \langle \mathrm{tr} \, Y_\mu Y^\mu \rangle - \tfrac{Z_k(z) - 1}{2} (\partial z)^2 - A h G^\mu{}_\mu + \tfrac{b_4}{4} \langle \mathrm{tr} [Y_\mu, Y_\nu]^2 \rangle + b_6 (2 \pi^2)^2 \mathcal{B}_\mu \mathcal{B}^\mu - m_\pi^2 (z - s)^2 (x + \chi x^2) - \tfrac{M_Z^2 h}{2 (1 + \beta h)} - \tfrac12 M_H^2 \, \mathrm{tr} S^2 \Big] + \sum_{k=1}^{N} \bar\psi_k (i \gamma^\mu \nabla_\mu - m \Gamma \cdot u) \psi_k
```

Its note says that the section "predates the one-weight repair" and that every card since uses the weight V1. **The alignment term.** Equation (10) keeps $`c \, u \cdot n`$, the form of the branch B1. What p. 134 drops is "a pin on the field alone", B1 and B2 with it. What the release says of the term that stays: "the alignment is the odd one" (p. 33); the first line of page 1 is "the grandparent, Eq. (10) after the decisions of page 5", $`m_0`$ stands for c in the level below, and the two lines "describe the same pions at two levels and are not to be added" (p. 8); "(B4) is how (B1) arises" (p. 119). No page read says in one sentence how the term and the dropping of B1 go together. **The sextic term.** The change named on 2026-12-19 is in the release as a note under equation (11), p. 35: the local term makes the evolution "non-hyperbolic at some admissible gradients (S); for dynamics the sextic is to be read as the low-momentum limit of a propagating ω", with $`g_\omega = 15.87`$ on one card. Equation (10) prints the local form. Page 1 writes the ω in the level below, not in the first line. **Two levels.** Page 1 counts 13 numbers in the first line (8 measured, 5 open: g, ε, δ, V″, κθ) and five more in the level it computes with, "To derive: m, gω, mω, αstr, κZ".

**The anchors**, Table 6, p. 34: "Ten measured numbers".

| Coefficient | Anchor | Status In The Release |
| --- | --- | --- |
| κ | $`G_N`$ | the field's metric level |
| $`v, \lambda_H, g_w, g'_w`$ | $`G_F, m_H, m_W, m_Z`$ | standard; "α(0) follows ... (a check)" |
| c | $`m_\pi`$ | the row prints the even pin, "excluded since (D4)" |
| $`f_\pi^2`$ | $`f_\pi`$ | S |
| $`e_S`$ | $`l_1 + l_2 = 0`$ at 547 MeV on the card V1, Δ−N on V0 | 8.7 ± 0.6, C |
| $`c_6`$, that is $`g_\omega`$ | $`M_N`$ | 15.9 on the old card, 5.7 to 11.1 with the quark level |
| core size a, its potential; κθ, δ(r) | $`m_e`$, for the second pair "(to be shown)"; size ≲ 0.15 fm | C for the core; O for the second pair |
| g′, κZ | g′ from $`G_F, m_W, m_Z`$; κZ "from the electron's vector Z coupling" | S for one photon; O for the axial and W couplings |
| g, ε | bounded only | H |
| e/2 of the Goldstone-Wilczek current; the spin lift χ | "none (fixed by Q)"; none, "if a lift" | S; H |

By the table's own note not yet fixed: the curvatures of V₆, the amplitude stiffnesses, a and its potential, (g, ε), κZ. Two other counts stand in the release: page 3 adds $`m_\omega`$ and $`g_{\pi NN}`$ "in the pair" and a proposed dark-energy density; page 8 counts "twelve measured anchors, one fitted quark mass and the singlet length, fourteen".

**The other ledgers**, on which K-1 is defined together with Table 6:

| Place | What It Fixes, And By What | Standing |
| --- | --- | --- |
| Fig. 10, p. 33 | $`v, \lambda_H, g_w, g'_w`$ at the electroweak level; $`f_\pi, m_\pi`$ at the chiral level, which "tests" $`l_1, l_2`$, ππ; $`e_S, c_6`$ by $`M_N`$ and Δ−N at the baryon level, which "tests" $`g_A`$, σN, μ, r; κZ in the lower block; $`m_e`$ in the core | RECORD |
| table of p. 36, "fixed by" | χ = 0.2466 by "card (L15)", tested on $`a_0^2`$; $`e_S = 8.7`$ by $`l_1 + l_2 = 0`$ at 547 MeV; $`M_Z`$ ≳ 4.2 GeV by $`\bar l_1`$ within 1σ (WITHDRAWN, p. 258); $`M_Z / \sqrt\beta`$ = 30.6 MeV by $`M_N`$, Δ−N; A, b₆ by the classical energy and Δ−N, or by $`\mu_V`$; m "open" | RECORD |
| table of p. 88 | "$`e_S = 8.7`$, $`a_0^2 = -0.0440`$ (anchors; ...)" | RECORD |
| p. 119 | χ of the level 0.266, "the odd pin's 0.25, the fit to $`a_0^2`$ 0.247" | RECORD |

**The nine gates**, section 10.2, pp. 34 and 35: "The predictions, each a gate the candidate must pass". Grades are the release's: S exact, C computed, H hypothesis, O open. A gate that states several things is read in parts, and every number or statement in a part has its own index: G1a.2 is the second of G1a. The text of all nine gates is in section 10.2, so its standing is RECORD; the last column names where the same quantity stands in the present state, or in the structure.

| Part | Numbers And Statements | Condition As Printed, And The Release's Own Verdict | Grade | Same Quantity Elsewhere |
| --- | --- | --- | --- | --- |
| G1a chiral, tree | (1) "measured l₂/l₁ ≈ −0.45 against −1 for the Skyrme term alone"; (2) $`l_2 = -l_1 = 0.0112`$ at $`e_S = 4.73`$; (3) "six times the measured l₂"; (4) "the amplitude modes add +0.0109 to l₁"; (5) "leaving l₁ ≈ −0.0003" | the measured ratio; "tree matching fails G1 (constraint)"; p. 41: "Gate G1 then constrains instead of failing" | (1) O; (2) to (5) C | p. 41, RECORD: one mode, $`F_\pi^2/M_Z^2`$, 0.0107; p. 256, RECORD: two modes, 0.01086 |
| G1b D waves | (1) $`10^3 a_2^0 = 3.54`$ against 1.75; (2) $`e_S = 8.7`$ "where the data satisfy l₁ + l₂ = 0"; (3) the one-loop D waves "agree with the data's own one-loop values within 1σ" | (1) "miss"; (3) agreement, like with like (p. 44) | C | pp. 2, 8 |
| G1c quartic pin | (1) $`a_0^2 = -0.0440`$ | "against −0.0444(10)" | C | p. 5, Fig. 2 |
| G2a nucleon | (1) $`g_A`$ 0.91 to 0.92; (2) σN 22 (V0) to 46 MeV (V1); (3) $`g_A`$ 1.10/0.94 "on the finite matching"; (4) $`\mu_p, \mu_n`$ and (5) radii, named without a number in the gate; (6) "one mass gives gA and µV together, conditionally" | "short (a constraint on the tested truncation)" | none printed | moments: pp. 3, 5, 140 (A.51: $`\mu_p - \mu_n`$ 3.9 to 4.8, $`\mu_p + \mu_n`$ 0.58 to 0.68); radii: p. 5 (Fig. 2, as ratios); those of p. 121 are WITHDRAWN (p. 140); $`g_A`$ and σN: pp. 3, 5 |
| G2b N−Δ | (1) "N−Δ M1", named without a number in the gate; on p. 74 "the collective NΔ moment is $`\mu_V / \sqrt 2 = 3.33 \, \mu_N`$ on C5, a large-$`N_c`$ relation rather than an independent test"; 3.328 on p. 205 | none | none printed | pp. 74, 205, RECORD; none found in the present state |
| G3a pion exchange | (1) $`A = 2 (g'_{\pi NN}/g_{\pi NN} - \sigma_N/M_N)`$, 0.205 on p. 30; (2) its zero $`k^* = 1.38 \, \mathrm{fm}^{-1}`$, p. 30 | "matching", no target value | C | p. 95, RECORD: 0.2028 with 1.387, which stands; its "a doubled σ removes it" does not (pp. 30, 223) |
| G3b counterflow | (1) a limit from the companion nuclear model, $`g_{\pi NN}`$ ≲ 35 to 39 | the limit | C | $`g_{\pi NN}`$ on p. 5 |
| G4a stars | current card: (1) 3.14 M⊙, (2) 12.06 km; superseded card, WITHDRAWN (pp. 31, 35): (3) 2.63 M⊙, (4) 11.5 to 11.7 km with crust, and (5) "in β equilibrium" the mass and radii "nearly unchanged (C for the proxy, Sec. 9; not yet recomputed on P90)" | 2.08 M⊙, 2.35 ± 0.17 M⊙, the NICER radii and tides; "too stiff"; "conditional sensitivity studies only" | C | pp. 3, 4, 5 |
| G4b cohesion | card V0: (1) 305 MeV per baryon, (2) over-bound by 289, (3) 362 with the rotor energy; card V1: (4) −287 to −357 MeV, K = 2.5 to 3.0 GeV | "against 16"; "waits behind saturation (constraint)" | none printed | pp. 3, 5 |
| G5a electron | (1) j = ½; (2) $`\hbar\omega = m_e c^2`$; (3) g = 2 | the three equalities | O | pp. 2, 4, 5 |
| G5b size, hydrogen | (1) static spread ≲ 0.15 fm; (2) the energy floor of 4.4 MeV that rests on it (p. 19) | the bound | none printed | p. 9 |
| G5c size, Bhabha | (1) the size against Bhabha scattering; (2) the form factor 7 × 10⁻⁴ at 10 GeV for 0.17 fm (p. 19), a size superseded as a bound | none; "excluded by Bhabha scattering" on p. 19 | (1) O; (2) S and C | none found |
| G6 variation | "$`m_\pi \propto v`$, twice the Standard Model's sensitivity of deuteron binding to v (S for the scaling), if D4 keeps the even pin and its coefficient does not depend on v (an assumption, not forced); with the odd pin, which is in use, the Standard Model's $`\sqrt v`$": (1) the power for the even pin; (2) for the odd pin; (3) the factor two for the deuteron, "only at fixed $`\Lambda_{\mathrm{QCD}}`$" (p. 237) | none | S for the scaling | pp. 9, 10 (STRUCTURE for p. 10) |
| G7 spectrum | (1) "no new light states: charged vectors, extra scalars, doublet levels below $`m_\pi`$" | the statement | none; "(every round)" | p. 9 |
| G8a baryon number | (1) "conserved wherever E is invertible" | the statement | S | p. 4 |
| G8b proton decay | (1) "only through det E = 0 events, whose cost the full E dynamics must give" | none | O | p. 4 |
| G9 weak couplings | (1) $`g_A^e = -\tfrac12`$; (2) $`g_V^e \approx -0.04`$; (3) the W coupling to νe | the measured values | O | p. 4 |

**What moved since the ask.** Version 1.0 is not on file. The nine titles are the same in versions 2.0, 3.0 and 4.0. From 2.0 to 3.0: G2 took the V1 and finite-matching numbers, G4 the current card's 3.14 M⊙, G5 the bound 0.15 for 0.17 fm. From 3.0 to 4.0 one clause: G6 says that the odd pin "is in use". Table 6 gave $`e_S`$ to Δ−N in 2.0. **What stands beside the nine.** Page 3 has its own line "Gates": the gluing of the baryon current across the lower ring, a conserved current through a melt, π⁰ → γγ. Page 5 weighs choices by data. These are not read as gates; a number on pages 1 to 5 or in A.48 to A.53 that gives the same quantity as a gate is. A proposed "gate G0" (p. 237) does not stand in section 10.2 and is not read.

**Decision D4, the candidates.** The release weighs five branches, defined on p. 73, beside the bare even pin of section 2.1. The power of v is printed on p. 10 for the bare pin and on p. 77 for B1 to B4.

| Candidate | Definition In The Release | Pion Mass Against v | State In The Release |
| --- | --- | --- | --- |
| bare even pin | $`c \, \mathrm{tr}(M^2 n n^{T})`$, or $`(u \cdot n)^2`$; no quartic of its own: "an even pin must add that x² term" (p. 10) | $`\propto v`$ | "excluded" (pp. 10, 111) |
| B1 | "the odd pin on an oriented lift V = H⁻¹U, M headless"; the form $`c \, u \cdot n`$ | $`\propto \sqrt v`$, "a linear spurion" | "dropped" as "a pin on the field alone" (p. 134) |
| B2 | "the even pin c M₀₀ with the quartic the ππ threshold asks for added" | $`\propto v`$, "a quadratic one" | "dropped" (p. 134) |
| B3 | the gap-product weight $`W_{\mathrm{gap}} = \prod_i (z - b_i)^2`$, "headless with a stiffness vanishing at twofold degeneracy" | $`\propto v`$ | "out" (p. 3) |
| B4 | an "aligned scalar spurion in the spinor layer's mass operator": the quark mass in the level | $`\propto \sqrt v`$ | in use; "(B4) is how (B1) arises" (p. 119) |
| B5 | "a mixed or parent-sourced breaking" | not printed | even share "below 6 %" (p. 3) |

State: "Decided since (Sec. A.48): the odd pin, as a quark mass in the level; mπ ∝ v is excluded" (p. 10); page 3 names what would reopen it, "a pin on the field that tells u from d (open: WZW; the author's word)". (Ranges quoted in this section are written with a hyphen or "to".) Version 2.0 kept both pins; version 3.0 weighed the branches at 45/20/5/18/12 percent. **The evidence:**

| Row | Evidence As Printed | Where, And Standing |
| --- | --- | --- |
| E1 | strong $`m_n - m_p`$: "exactly zero" for "a pin on the field alone"; with a quark mass in the level 1.8 to 5.4 MeV; 2.52(29) measured. Other printed values: 2.9 to 4.0 cranked and 5.0 projected (p. 119); 1.16 to 2.00 times the data in Fig. 2 (p. 5) | pp. 5, 134 PRESENT; 119 RECORD. The values of pp. 121 and 122 are WITHDRAWN (p. 140) and are not evidence |
| E2 | the ππ quartic: χ = 0.2466, "the odd pin's own ¼"; χ = 0 gives $`a_0^2 = 0`$ | p. 10 STRUCTURE; p. 99 RECORD |
| E3 | an even admixture, which $`a_0^2`$ "bounds to 6 %" | pp. 3, 5, 134 PRESENT |
| E4 | Ke4 data "put more than 94 % of $`m_\pi^2`$ into the term linear in the quark mass" | p. 119 RECORD |
| E5 | σN: 49 to 64 against 44 to 59 MeV (p. 5); by branch on p. 119, where B2 is "weakened, not excluded" | p. 5 PRESENT; 119 RECORD. The σN values of pp. 121 and 122, and the sentence there that σN cannot judge the pin "before the dressing is settled", are WITHDRAWN with the quark's dressing in A.43 (p. 140) |
| E6 | "with an oriented u, which the sign of charge and the odd pin need, the even pin has two vacua", with a wall of $`2 F_\pi^2 m_\pi = (133 \, \mathrm{MeV})^3`$ against (0.93 MeV)³ | p. 134 PRESENT |
| E7 | the tested gap weight: $`g_A`$ 0.153 and a phase of 88.6° against 50.5 ± 5.4°, where B1, B2, B4 and B5 give 44.3°; "other gap-weight actions are untested" (p. 76) | p. 3 PRESENT; p. 76 RECORD |
| E8 | Goldberger-Treiman discrepancy: 4.8 (even) against 2.7 percent (odd) in a proxy, 17.79 against 17.27 on the card, "a genuine choice" | p. 10 STRUCTURE |
| E9 | "Even pins need a source linear in $`m_q`$ to keep leading GMOR" | p. 76 RECORD |
| E10 | the isospin onset, in two passages: "bare even pin excluded; B1, B2 pass the onset; B3's tested weight fails; B4, B5 untested" (p. 111); "every branch has its isospin onset at $`\mu_I = m_\pi`$" (p. 77) | pp. 77, 111 RECORD |
| E11 | the odd pin "favoured on four counts: ππ, a single vacuum", the σ-term, and the finite-isospin pressure, the last "consistency, not a prediction" | p. 66 RECORD |
| E12 | "the odd pin is T-odd; a combined transformation with n → −n can preserve it (S for the transformation)" | p. 10 STRUCTURE |

### 3. The standard of a point

Every point carries, in this order: (1) the quotation, verbatim, with page, section and the release's grade letter; (2) the claim, one sentence that the check can show false; (3) the check, its K number, script or derivation, and its inputs with their places; (4) "fails if", the condition, written before the check is run; (5) the result, a number or the last line of the derivation, with the failing input and its reading; (6) the class: CHECKED BY SCRIPT, CHECKED BY DERIVATION, CHECKED AGAINST A CITED VALUE, NOT CHECKABLE FROM THE TEXT (what is missing is named), or OPINION. A point on a RECORD passage says so in its first line, with the present-state number beside it where there is one; a WITHDRAWN passage follows the rule of § 1. An OPINION carries no word and stands apart.

**The word.** One per numbered statement, by the grade attached to that statement: the first that applies, in this order. The outcome of every test is printed beside it, so an earlier word hides no later one. Where a statement is OUTSIDE A DESK READING and an input of it is also not printed, the earlier word governs and the point still names the missing item.

| # | Word | When |
| --- | --- | --- |
| 1 | OPEN IN THE RELEASE | the release grades the statement O |
| 2 | OUTSIDE A DESK READING | the number is the output of a field solution or of a computation that this reading does not make; the reading then checks only what a desk can (the same quantity quoted in two places, the arithmetic that follows from the number, the comparison with a cited value) and says so in the point. No fault of the paper |
| 3 | NOT CHECKABLE FROM THE TEXT | a gap in the paper: no number or statement to test, or an input that is not printed; the missing item is named |
| 4 | NOT REPRODUCED | the interval of the recomputed number, each quoted input moved across its last digit, does not meet the interval of the quoted number; or the derivation fails |
| 5 | CONSUMES ITS ANCHOR | K-1: the quantity tested is an anchor in one of the ledgers of § 2, or a relation the release states fixes it from anchors that carry the same measured quantity; the ledger is named, and ledgers that disagree are all named |
| 6 | REPRODUCED | none of the above |

**The summary of a part** is a count, how many statements got each word, never one word for all; those OUTSIDE A DESK READING are counted apart from those NOT CHECKABLE FROM THE TEXT, and what a desk check of them gave is listed beside the count. Statements on an earlier card and on the current one are counted apart, as are V0 and V1 and those that are WITHDRAWN. **The data column** stands beside the word and does not change it: filled per numbered statement: the release's own word for that statement, with its place, where it says that the number passes, misses, is short, fails or is a constraint (a "fails" in a gate's text may be said of one of its statements only); a word the release gives to a whole gate is quoted once in the summary, not repeated at each number; otherwise MET or NOT MET by the printed condition; VALUE NOT SOURCED where the outside value could not be read at a source; NO CONDITION only where the release prints neither a condition nor a verdict. No word judges the model.

**Implied before the reading.** These words follow from the inventory alone; they are no findings. § 7 lists what the plan-time scripts add.

| Statement | Word | Basis |
| --- | --- | --- |
| G1a.1; G5a.1 to 3; G5c.1; G8b.1; G9.1 to 3 | OPEN IN THE RELEASE | the letter O at the statement, pp. 34, 35 |
| G2a.1 to 6, G4b.1, G4b.4 | OUTSIDE A DESK READING | outputs of field solutions, not made here; G2a.4 and 5 have their numbers on pp. 3, 5 and 140, not in the gate |
| G3a.1, G3b.1 | OUTSIDE A DESK READING, with the missing item named | outputs of a kernel and of the companion model. Missing for A: no value of $`g'_{\pi NN}`$ was found in print, and the 118 MeV of p. 30 is $`M_N g'_{\pi NN}/g_{\pi NN}`$ itself, so A has no independent check. Missing for G3b.1: input and derivation, unless K-9 finds them |
| G2b.1 | CONSUMES ITS ANCHOR, if reproduced | the release's own sentence on p. 74, a relation to $`\mu_V`$ "rather than an independent test" |
| the 6 percent of E3 | NOT CHECKABLE FROM THE TEXT, unless found elsewhere | pp. 3, 5 and 134 print neither the χ from which the share is counted nor its confidence |
| G5b.1 | CONSUMES ITS ANCHOR, if reproduced | "static size ≲ 0.15 fm" in the anchor column of Table 6, p. 34 |
| G1b.2 | CONSUMES ITS ANCHOR, if reproduced | $`l_1 + l_2 = 0`$ is the anchor of $`e_S`$, Table 6 and p. 36 |
| G1c.1 | CONSUMES ITS ANCHOR, if reproduced | $`a_0^2`$ among the anchors on p. 88; "the fit to $`a_0^2`$" on p. 119; "card (L15)" on p. 36 disagrees and is named; p. 238 calls $`a_0^2`$ "a prediction only if χ was not fixed on it" |

Not implied by the inventory: G1a.2 to 5, G1b.1 and 3, G3a.2, G4a, G4b.2 and 3, G5b.2, G5c.2, G6, G7, G8a, and whether the four "if reproduced" are. Of D4, the exclusions that a row itself prints are implied (E1: the pins on the field alone; E7: the tested form of B3; E10: the bare even pin), as is the 6 percent above; the other answers of § 5 are not, and § 7 says what the plan's scripts already showed for E2, E3 and E6.

### 4. The checks

Each script prints its inputs with their pages and runs one failing input, which must be flagged. The formula of a check is derived or taken from a cited source, never from the release alone. The table says what is computed and what counts as a failure, not what is expected.

| Check | On | What Is Computed | Counts As A Failure | Failing Input |
| --- | --- | --- | --- | --- |
| K-1 | all | the matrix of coefficients, anchors and numbered statements, over Table 6, Fig. 10, p. 36, p. 88, p. 119 and equations (10), (11) | a coefficient with two different anchors; a statement that is its own input | a toy ledger with one planted fit |
| K-2 | anchors | the counts of pp. 3, 8 and 34, enumerated | a count that its own list does not give | one anchor removed |
| K-3 | G1a | $`l_2 = 1/(4 e_S^2)`$; the shift of $`l_1`$ as printed in three places: 0.0107 from one mode by $`F_\pi^2/M_Z^2`$ at 889 MeV (p. 41), 0.01086 from two modes, 889 and 5000 MeV (p. 256), 0.0109 in the gate, the weight of each mode derived from equation (11); the ratios | a printed number outside the interval; if a weight cannot be derived from what is printed, that item is named as missing | 889 replaced by 950 MeV |
| K-4 | G1b | the scale where $`l_1 + l_2 = 0`$, $`e_S`$ there, and the one-loop D-wave formula on the constants of p. 44 | the same | γ₁ and γ₂ exchanged; the sign of $`l_1`$ changed |
| K-5 | G1c, E2 | $`a_0^2`$ as a function of χ, derived; every place that states the origin of χ, listed | the value outside the interval; two origins that differ | χ = 0 |
| K-6 | G2a | $`g_A`$, moments, radii and σN over all places of § 2 that are not WITHDRAWN: definition, card, number | one quantity, one card, two numbers | the half and the whole of $`\mu_p + \mu_n`$ exchanged |
| K-7 | G2b | the N−Δ moment of pp. 74 and 205 from the relation printed there and the $`\mu_V`$ of the same card; the inputs of the moment, each with its place | the printed number outside the interval; an input without a place | a factor 1 for $`1/\sqrt 2`$ |
| K-8 | G3a | $`k^*`$ from A and $`m_\pi`$ for the two printed pairs, pp. 30 and 95; the inputs of A, each with its place and what it is computed from | a pair that does not close; an input without a place | $`m_\pi`$ = 100 MeV |
| K-9 | G3b | a search of the release for the origin, the unit and the object of the limit, its terms listed | one of the three without a place | the same search for a phrase known to be there must find it |
| K-10 | G4a, G4b | star structure from the printed energy splits of both cards (pp. 31, 233); the arithmetic of 305, 289, 362, 73.25. A result on the superseded card carries no point against the present state | a printed number outside the interval | the rest mass left out of ε; the rotor energy counted twice |
| K-11 | G5b, G5c | the size from 0.012 ± 0.006 fm² (p. 66) at a stated confidence; the least energy of a density of that size; the form factor of p. 19 at 10 GeV against a published limit | outside the interval; no confidence at which the bound is the printed one | the ball's radius for its rms |
| K-12 | G5a | the inputs of each of the three equalities, as the release derives it, and the anchors among them | an equality whose inputs are not printed | an equality with no anchor among its inputs, to be listed as such |
| K-13 | G6 | the powers of v for each candidate of § 2, derived, with what is held fixed. The factor two for the deuteron is not computed; its two printed conditions are quoted | a printed power not obtained under a printed condition | $`F_\pi`$ moving with v |
| K-14 | G7 | every mass of an extra state in the passages of § 2 and pages 1 to 5, against $`m_\pi`$ | a mass below $`m_\pi`$; a named class with no mass printed | a planted state at 100 MeV |
| K-15 | G8a | whether an invertible E gives a continuous lift and a conserved degree, by derivation or counterexample | a counterexample with E invertible | a path through det E = 0 |
| K-16 | G9 | $`g_V^e`$ for each definition of the weak angle; the axial coupling that the printed current gives | the printed value reached by no definition | sin²θ = ¼ |
| K-17 | anchors | α from $`G_F, m_W, m_Z`$ at tree level and with the running, against α(0) | α(0) outside the stated error of the running | the running left out |
| K-18 | E1 | $`\mathrm{tr} \, \mathcal{M}(U + U^{\dagger})`$ and its powers for two flavors with unequal masses; the strong mass difference each candidate allows; all printed ranges side by side, with their cards, WITHDRAWN ones left out | a term in $`m_u - m_d`$ where the release has none; a range that omits a printed value of its own card that stands | U in SU(3) |
| K-19 | E2, E3 | for each χ the release prints (0.2466, 0.247, ¼, 0.262, 0.266; pp. 10, 36, 73, 119): $`a_0^2`$, and the largest even share s, with χ(1 − s), that −0.0444(10) allows at 68, 95 and 99.7 percent, two-sided; χ of the sign-invariant pin of p. 66; a search for the χ and the confidence that belong to the printed 6 percent | reported χ by χ: the printed share not obtained at any of the three; the χ or the confidence of the printed share without a place. A match with one χ at one confidence does not establish which the release used | a share of 0.2, to be rejected at 99.7 percent for every χ |
| K-20 | E4, E6, E9 | the power of $`m_\pi^2`$ in the quark mass for each candidate, v entering as $`m_q`$ at a fixed Yukawa coupling; the wall energy, derived, with its premise | a printed number or power not obtained | the wall of the odd pin |
| K-21 | action | the static limit of the propagating ω, $`(g_\omega^2/2) \int B (m_\omega^2 - \nabla^2)^{-1} B`$, and the local constant K of p. 31 for both printed $`g_\omega`$. A result on the superseded card (K = 958) carries no point against the present state | outside the interval | $`m_\omega`$ halved |
| K-22 | all | the standing sweep: for every passage of § 2 on which a word or an answer rests, and every other quotation used in a point, a search of the release for a withdrawal of that number, card or calculation. Terms: withdrawn, dropped, superseded, corrected, counted twice, must be recomputed, no longer, not binding, excluded, wrong, stale, and the passage's section and card names; the terms and every hit recorded with its page, also when there is none | a passage or quotation without its record; a withdrawn number used as if it stood | the quark's dressing in A.43, which the search must find withdrawn |

**Values from outside the paper.** One sheet is made before the readings, by neither reader: threshold ππ constants and the D-wave lengths, the ππ phase at 550 MeV, $`g_A`$, the nucleon moments and radii, σN, pulsar masses and radii, the tidal limits, a published limit on the electron's size from Bhabha scattering, the hydrogen radii, $`m_W, m_Z, G_F`$, α and the electron's Z couplings, the lattice $`m_n - m_p`$, the Ke4 share, the lattice dependence of $`m_\pi^2`$ on the quark mass, the wall limit, the one-loop D-wave formula. Each entry is read at its source during the task, by DOI or in a standard compilation with its edition, and carries the words quoted and the place. No value comes from memory. Where a source cannot be opened the entry says so, and a comparison that needs it is VALUE NOT SOURCED in the data column; the recomputation from quoted inputs, and with it the word, is unaffected. Each reader opens at least three entries again and records a mismatch.

### 5. Decision D4, how it is read

The question of the ask was even against odd: the bare even pin, $`m_\pi \propto v`$, against $`c \, u \cdot n`$, for which p. 10 prints $`m_\pi^2 = c v (F_\pi^{-2} + v^{-2})`$. The release answers with six candidates, so every evidence row is answered against the table of § 2, four answers each: (a) for each of the six candidates EXCLUDES, LEAVES or SAYS NOTHING, by the row's own argument, with its premise; (b) the word of the row's number, by § 3; (c) the standing, and whether another row, a gate or an anchor already contains the same quantity; (d) what a script decides and what stays the literature's.

**What can separate them.** The vacuum value is not varied in a laboratory, so what is compared with data is the dependence on the quark mass: lattice results on $`m_\pi^2`$ against $`m_q`$, which p. 73 names as a test, and the Ke4 share of E4. A script decides the powers, χ, the even share, the wall energy and the two-flavor trace; the lattice slope, the Ke4 share, the measured phase and the wall limit stay the literature's. **What the reading adds where the release has decided:** the table of rows against candidates, and from it which rows, taken alone, leave only the candidate in use, and which candidates no row on file excludes. The reading does not decide D4 again.

### 6. The two readers and the comparison

Two readings in separate contexts, neither knowing the other's files. **They share** the inventory of § 2, the words, the definitions of the checks, the value sheet and the release; **they are independent** in their derivations, their scripts, their choice of points and the answers to § 5. Agreement therefore says nothing on an error of the inventory or of a check's definition.

Each works from one packet, a copy of §§ 1 to 6 without the paragraph "In short", without the table "Implied before the reading" and what follows it in § 3, and with no § 7: these say what the plan already saw, and it does not give the number of points expected. It adds the file paths and the meaning of the card names. A reader opens the packet, the value sheet, version 4.0 (text and PDF) and the method standards of the repository, and an outside source only to check the sheet. Barred: the task page, every other file of the plan's making, the other releases, other documents of the author's, and the thread. A document the release cites for a gate's number is named as missing unless it is on file. Each writes its own scripts and runs only those.

Each files its words, points and scripts, frozen with a hash before the other is seen. The comparison goes statement by statement, evidence row by evidence row and point by point, with one of three entries. AGREE. DIFFER: settled by the check, both scripts run on both sets of inputs, then a derivation, never by a vote. FOUND BY ONE: kept only if its check is run again by the other side. What is still unsettled is UNSETTLED, with both results and no word.

**Rules.**

| Case | Rule |
| --- | --- |
| refutation | one independent attempt on each joint point; a refuted point is withdrawn and listed as withdrawn, with the refutation |
| a reader who cannot finish | files what is done and lists the statements and rows not read; what one reader alone read gets no joint word, and the findings say so |
| a changed point; a failed check | a point changed after the comparison is logged with both texts; a check that fails is reported, not dropped, also when it fails against the reading |
| a point that touches an item of § 7 or of the table of implied words | tagged "seen at plan time" in the findings |
| the plan | no threshold, word or statement is changed after the first reading starts; a defect is disclosed with the words it touched |

### 7. Seen at plan time, not results

Impressions; none is a point, and a check named here is not blind. The readers do not get this section. The sweep of § 1 was made after an earlier version of this plan had used the withdrawn numbers of pp. 121 and 122 as evidence. (a) Section 10, which prints the gates, is on page 8's list of the record, most of whose nucleon numbers "are superseded"; G2a and G4a carry card numbers that differ from pages 3 and 5. (b) $`e_S`$ is anchored on $`l_1 + l_2 = 0`$, a quantity of G1's own sector. χ has "card (L15)" in the column "fixed by" on p. 36, "the fit to a20" is 0.247 on p. 119, and p. 88 lists $`e_S = 8.7`$ and $`a_0^2 = -0.0440`$ as anchors. (c) κZ takes the electron's vector Z coupling as its anchor, and G9 lists that coupling. G5a names $`\hbar\omega = m_e c^2`$, and $`m_e`$ is an anchor. (d) G6 opens with the prediction of the pin that the release excludes. Page 9 says that a pin on the field alone "would give mπ ∝ v"; pages 5 and 134 use the same phrase for the odd and the even pin. (e) As page 5 prints E1, it drops the odd and the even pin on the field alone together. (f) Page 5 gives 1.8 to 5.4 MeV for the strong $`m_n - m_p`$; the range 1.16 to 2.00 of Fig. 2 on that page is 2.9 to 5.0 MeV. The two may cover different sets of cards. (g) No derivation of "35 to 39" in G3b, and no value of $`g'_{\pi NN}`$, was found by a search of the release. (h) The four rows E2, E3, G1c and p. 88 rest on one measured number, $`a_0^2`$. (i) E10 and the text of p. 134 give different reasons for dropping even pins; p. 111 lets B2 pass. (j) The strong $`m_n - m_p`$ of p. 121, 0.3 to 2.5 MeV, partly below the range of p. 5, is WITHDRAWN (p. 140) and says nothing on that range. (k) Page 35 says of β equilibrium "not yet recomputed on P90"; p. 233 gives that card's star with electrons, 3.14 M⊙ and 12.06 km.

Small scripts tried whether checks are possible, on quoted inputs and, for $`m_W, m_Z, G_F`$, sin²θ, $`m_\omega`$ and unit constants, on trial values from memory that count for nothing: $`l_2`$ 0.01117 at 4.73; the scale 547.4 MeV and $`e_S`$ 8.69; $`a_0^2`$ −0.04399 at χ = 0.2466; A = 0.2045 with k* = 1.38 fm⁻¹; 289 and 362.25 MeV; K = 1578 to 1580 MeV fm³ for $`g_\omega`$ = 15.87; the floor 4.46 MeV at 0.15 fm; the size bound 0.148 fm one-sided and 0.154 two-sided at 95 percent; the form factor 7.0e-4; the wall (132.9 MeV)³; $`g_V^e`$ −0.038 with the effective angle and −0.055 with the mass ratio; 1/α = 132.3 at tree level, before the running; an even share of 0.06, counted from χ = ¼, at 2.5 of the quoted errors of $`a_0^2`$. The first version of K-3 used one amplitude mode, $`F_\pi^2/M_Z^2`$ = 0.010756 at 889 MeV, which misses the printed 0.0109; p. 256 prints 0.01086 from two modes, and p. 41 prints 0.0107 for one, which the interval of the inputs (0.01073 to 0.01078) just meets. The second mode at equal weight would add 0.00034 and give 0.01110; the difference to 0.01086 asks for a weight near 0.31 (one third gives 0.01087), not derived here. The first version of K-19 failed by construction. The largest even shares at 68, 95 and 99.7 percent are 1.3, 3.5 and 5.8 percent from χ = 0.2466 (5.9 at three errors), 1.5, 3.7 and 6.0 from 0.247, 2.7, 4.8 and 7.1 from ¼, 7.1, 9.2 and 11.3 from 0.262, and 8.5, 10.6 and 12.7 from 0.266, the value p. 119 gives for the level; a share of 0.2 lies 6.4 errors or more away for each of them. That 6 percent is met near 99.7 percent from 0.2466 and 0.247 does not establish that the release used either. Also printed by the scripts: $`l_1`$ and $`l_2`$ of −0.0040 and 0.0019 at 770 MeV; "six times" as 6.2; A = 0.158 and 0.126 for σN = 44 and 59 MeV; $`k^*`$ = 1.387 for A = 0.2028; $`a_0^0`$ = 0.158; $`c^{1/3}`$ = 8.70 MeV; the logarithmic slope 0.500 of the odd pin's mass in v; the ball's floor 3.86 and 3.94 MeV at 0.03 fm² and 0.17 fm; E₆/K = 0.243 and 0.209 fm⁻³; the virial sums of the two splits, 0.2 and 1.7 MeV, and their totals, 865.6 and 1150.1; (Δ−N)/12 = 24.4 MeV; the rotor energy 73.3 MeV; the tree value 1.124e-5 GeV⁻² of $`G_F`$ from α; even shares of 0.027, 0.05 and 0.1 at 1.0, 2.0 and 4.3 of the quoted errors. By these, REPRODUCED or, where § 3 says so, CONSUMES ITS ANCHOR is the likely word of G1a.2, 3 and 5, G1b.2, G1c.1, G3a.2, G4b.2 and 3, G5b.1 and 2, G5c.2 and G6.2. The energy splits of both star cards are printed, so K-10 has its inputs; it was not run.

### 8. Blindspot pass, consumers, files

| Family | Risk Here | Answer |
| --- | --- | --- |
| unvalidated instrument | the extraction; a formula recalled by a reader | formulas from page images; each formula derived or cited; a failing input per script |
| artifact read as result | a lost root, or a record number read as an error of the present state | § 1; the first line of a point on the record |
| unfalsifiable check | a word that follows from a grade, a gap in the print or the limits of a desk (OUTSIDE A DESK READING); a claim no number can miss | those words are named beforehand (§ 3) and in § 7; "fails if" is written before the check |
| resolution mistaken for accuracy | a number that reproduces taken as a gate that is right | REPRODUCED speaks of the arithmetic from quoted inputs; the data column is separate |
| ceiling-to-point creep | a bound (size, mass limit, even share) read as a value; a point on one card read as one on the model | bounds stay bounds, with their confidence; the claim names the card |
| wrong diagnostic for the regime | a tree-level relation against data that include loops; a proxy star against real ones | the order and the scheme are part of the claim |

Two readers can share one blind spot: agreement is no check, and only the check carries a point. **Consumers:** the author, who rules on each point; a later plan that takes a gate or a coefficient of the action, which needs the words and K-1 of that part. **Files:** `m5_80_findings.md` beside this page, `m5_80_*.py` under `research/scripts/`, `m5_80_summary.json` under `research/data/`; none exists yet. **To the author:** the joint points with their checks and the unsettled ones, opinions apart, in one post.

### 9. Questions to the author; not blind, not computed

| # | Question | Default |
| --- | --- | --- |
| 1 | Which text should be criticized? Version 4.0 prints nine gates, G1 to G9, in section 10.2, which its page 8 counts to the record; page 3 has a line "Gates" of its own (the gluing of the baryon current, a conserved current through a melt, π⁰ → γγ); a version 4.1 is in preparation; and G5 derives the electron's spin and g from the frame and the clock core, while the post of 2026-12-23 calls the twisting core the older picture. | G1 to G9 as printed in version 4.0, each beside the present-state numbers; page 3's line is not read as gates; G5 is read as printed with the post beside it; nothing is said on version 4.1 |
| 2 | Which set of anchors belongs to the gates: the ten of Table 6 (p. 34), or the fourteen inputs counted on page 8? | the ten of Table 6 with the replacement its note states; the other lists are printed beside it |
| 3 | Version 4.0 gives D4 as decided for a quark mass in the level, and its page 3 names "the author's word" among what is open. What is the state of D4 for the author? | decided, as printed; the reading sets each piece of evidence against the bare even pin and the five branches B1 to B5 |

**Not blind.** Read for this plan: this page; the author's posts of 2026-12-18 to 2026-12-23; in version 4.0 pages 1, 3 to 5 and 8 to 10, page 2 in part, sections 10.1 to 10.3 and 10.12, A.42 and A.48 in part, the passages named in § 2, and passages found by searching for the gates, the anchors and D4; the gates and the D4 passages of versions 2.0 and 3.0. The rest of version 4.0 was not read, so a statement elsewhere may answer something listed in § 7. The plan was changed on the same day after an independent read of its first version. **Not computed.** Any star; the D-wave formula; the weight of the second amplitude mode; any comparison with a value from outside the paper, none of which was looked up.

## The author's answer to the three questions (2026-12-23 UTC)

The plan went to the author in one post ([discussioncomment-20661437](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20661437)) and was answered the same day ([discussioncomment-20665700](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20665700); [thread record](m5_32_convo.md); evidence, not resolution). The author asks "for no change of its rules" and takes the three defaults. The answer also names pages of a version 4.1 of the paper, which the post announces for the same day. That version was not on file when this section was written, and nothing here was checked against it.

| # | The Author's Answer | Against The Plan |
| --- | --- | --- |
| 1 | The default is right. The nine sentences G1 to G9 are word for word the same in version 4.1. Beside them that version adds a Table 8 (p. 36): for each gate the present number, what goes in, and the state. "If your readers may use one page of a later release, please take that one for the present-state column"; its numbers replace those of version 4.0, "whose quark sea was an approximation". Page 3's line "Gates" is another list and is left out. G5 as printed, with the post beside it | the default of question 1 stands. The offered page lies outside the plan as written: § 1 reads "Version 4.0 ... and no other for a word", and § 6 bars "the other releases". It enters the reading only by a dated amendment |
| 2 | For the nine sentences, the ten anchors of Table 6 (Table 7 in version 4.1) with the replacement its note states. For the present state, twelve numbers counted on page 8 of version 4.1: $`F_\pi, m_\pi, m_\omega, g_{\pi NN}`$, the kinetic $`M_N`$ and the quark mass, "the only one adjusted", and $`G_F, m_W, m_Z, m_H, G, m_e`$ | the default of question 2 stands for the gates. Page 8 of version 4.0 counts otherwise ("twelve measured anchors, one fitted quark mass and the singlet length, fourteen"), and K-1 and K-2 are defined on version 4.0; the second list enters only by an amendment |
| 3 | Decided, as printed: a quark mass in the level (B4). "The author's word" on page 3 was left from the time when all branches were kept open, and is gone in version 4.1. One thing would reopen the decision: "a term on the field alone that tells u from d". A Table 10 (p. 134 of version 4.1) lists nine pieces of evidence and what each excludes | the default of question 3 stands. The 12 rows E1 to E12 are those of version 4.0 |

The author lists six corrections that the plan led to in version 4.1:

| Item Of The Plan | The Author's Statement | Beside The Plan, And Checked At The Desk |
| --- | --- | --- |
| the 6 percent (E3) | it does not come from $`a_0^2`$; its source is the Ke4 analysis of Colangelo, Gasser and Leutwyler (Phys. Rev. Lett. 86, 5008), "more than 94 % of $`m_\pi^2`$ is linear in the quark mass"; pages 3 and 5 and the D4 paragraph did not say so | the plan's implied word for the 6 percent was NOT CHECKABLE FROM THE TEXT. By this statement E3 and E4 rest on one number, 6 being 100 less 94. The source was not opened |
| $`a_0^2`$ (G1c, E2) | no test for a card whose quartic was fitted, χ = 0.2466; for the odd pin's own χ = ¼ it is one, −0.0446 "with nothing set", against −0.0444(10) | agrees with the implied word CONSUMES ITS ANCHOR for G1c.1. The plan-time −0.04399 at χ = 0.2466 gives −0.04460 at ¼ if $`a_0^2`$ is proportional to χ, which is 0.2 of the quoted error from the measured value |
| the D waves (G1b) | $`e_S`$ is no input any more and follows from the sea: 1.67 and 0.25 against 1.75(3) and 0.17(1), in 10⁻³; "The second one misses by 47 %" | numbers of version 4.1. The arithmetic: 0.25 over 0.17 is 1.47; the two differences are 2.7 and 8 of the quoted errors |
| the N−Δ moment (G2b) | it follows $`\mu_V`$ and is no test of its own | agrees with the implied word CONSUMES ITS ANCHOR for G2b.1 |
| the two formulas of G3 | "Superseded by the pair itself" | the post does not say what the pair is; the text of version 4.1 has to |
| $`g_V^e`$ (G9) | −0.037 with the effective weak angle, −0.054 with the angle from $`m_W / m_Z`$; "Inherited in both cases" | −0.037 and −0.054 follow from $`-\tfrac12 + 2 \sin^2\theta`$ on trial values of the angle and of the two masses that were not read at a source; the plan-time trial gave −0.038 and −0.055 |

The author names K-22, K-18 and K-19 as the checks of most interest. The six statements above are of the author and came after the plan; the packet of the two readers does not hold them, and the findings list them once, apart from the points ([Amendment 1](#amendment-1-2026-12-23-two-tables-of-version-41-with-their-context-quoted-beside-the-reading-after-it)). Whether pages of version 4.1 enter the reading was open when this section was written; Amendment 1 settles it. Nothing was read into a result.

## The author's second post (2026-12-23 UTC): version 4.1 is out

Two hours after the answer the author posted again ([discussioncomment-20668644](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20668644); [thread record](m5_32_convo.md); evidence, not resolution): version 4.1 is published under the DOI of all versions, the three answers are given once more, and the post tells what is new in the release, with the table of the paper's page 2. "I ask for no run." Version 4.1 was filed the same day ([citations](../../theory/_CITATIONS.md)).

| Item | What The Second Post Says | Beside The First Answer, And Checked At The Desk |
| --- | --- | --- |
| question 1 | the default; "For the present-state column please use Table 8 of version 4.1 (page 36)". G5 as printed; with leptons as quanta of the level "its spin, clock and g are inherited and are no test" | the offer of the first answer, now a request. Table 8 is on p. 36 of the filed release |
| question 2 | the ten of Table 6 for the nine sentences, the twelve inputs for the present state; $`g_{\pi NN} = 13.07`$ and $`M_N`$ "are measured stand-ins, so by your words G3 consumes them" | the same lists. The sentence on G3 applies a word of the plan to the present state; the words of the reading are given on version 4.0 |
| question 3 | decided, B4. The strong part of $`m_n - m_p`$ "decides by zero against non-zero: its size depends on the rule for the cut-off (5.2 to 5.8 MeV here, about 2 MeV with another), the zero of a pin on the field alone does not". The term $`c \, u \cdot n`$ of page 1 "is the image of the level's mass term for equal masses of u and d; their difference is inherited" | new: how the term of equation (10) and the dropping of B1 go together, which § 2 of the plan found said in no one sentence of version 4.0 |
| K-21 | "the ω's coupling is 9.00 in the present level and in the bare knot", and $`g_\omega^2/4\pi = 20.0`$, given on 2026-12-19, "belongs to an old card only" | new. The value of 2026-12-19 is quoted above on this page as the author's statement of that day; K-21 runs on version 4.0 as printed |
| G1b, E3, G2b, G9 | as in the first answer; on G1b also that the sea's quartic "is not a pure commutator" | the same four statements. The first answer's statements on $`a_0^2`$ and on the two formulas of G3 are not repeated and not withdrawn |
| what is new | both levels together have 14 numbers "instead of 18, nine in use", the quark mass alone adjusted; the pair on the level's own $`g_{\pi NN}`$ (11.4) and $`M_N`$; a list of what does not agree ($`g_A`$ 13 percent low, the nucleon's mass 24 percent high, the strong part of $`m_n - m_p`$ twice too large, among others) | 11.4 is 12.8 percent below 13.07; 1151 to 1179 MeV is 22.6 to 25.6 percent above 938.9; nine in use and five idle are the count of the caption of Table 1 (p. 9). The rest was not checked |
| the table of page 2 | 31 rows with the columns "M5 now", "Target", "Here" and "SM+GR"; "M5 now" and "Target" "are as I read them on December 14" | the column "M5 now" equals the M5 column of [`MODELS.md`](../../../../../MODELS.md) row by row, 31 of 31, and the four rows of totals equal the counts of their columns. The column "Here" is on the paper's own bar and is no mark of the scorecard |

The corrections of the two posts together are seven: the six of the first answer and the one on K-21. No task follows from the post, and no cell of the scorecard moves.

## Amendment 1 (2026-12-23): two tables of version 4.1, with their context, quoted beside the reading, after it

The plan above is frozen and is not edited. This amendment was approved by the user on 2026-12-23 and is appended before anything of the task has been done. It was read twice by a second reader; after the second read it was cut down to quotations and one check, and read once more, with the findings of that read folded in. It follows [the author's answer](#the-authors-answer-to-the-three-questions-2026-12-23-utc) and the filing, on the same day, of version 4.1 of the paper (23 December 2026, 318 pp; [citations](../../theory/_CITATIONS.md)). Items are A1 on; pages are those of the PDF of version 4.1 unless version 4.0 is named.

**Why.** Version 4.1 says of the nine gate sentences (p. 35): "The sentences above were written for cards without quarks and are kept as printed", and "Table 8 is the present state." Its guide (p. 8) says that its section A.54 "replaces the nucleon and pair numbers" of sections A.48 to A.51, "whose sea is approximate; the choices made there stand", and that section A.58 corrects two of those numbers. A reading that sets each gate beside the present-state numbers of version 4.0 alone would set it beside numbers that the next release replaces. The author offered one page for the present state, the one with Table 8; the answer also names Table 7 and Table 10. The change list of version 4.1 says that Tables 8 and 10 were written "for OpenWave's M5.80" (p. 288).

**What does not change.** The two readings, their packet, the inventory, the six words, the checks K-1 to K-22, the value sheet, the comparison and the refutation pass are those of the plan, on version 4.0. Every word is given to a statement of version 4.0 as printed, and none to a number of version 4.1. The packet names version 4.1 only as "in preparation" and holds nothing of it. No word, answer or point is moved, tagged or regrouped by this amendment.

**Clauses of the plan that this amendment adds to.** Scope ("other releases, except for what moved"); § 1 ("Version 4.0 ... and no other for a word"; "No word of this reading speaks for a release that is not on file"); § 6 (who may open what); § 8 (the files); § 9, default 1 ("nothing is said on version 4.1"); the checks, by one; the definition of done and the size.

### A1. Before the freeze, and after it

**Before.** The two readers, the maker of the value sheet, and whoever makes the comparison and the refutation pass work from the packet and the files it names. They do not open version 4.1, the author's answer of 2026-12-23, this amendment, or this page. The writer of this amendment has read all of these, and therefore gives no word, settles no difference and refutes no point. **The freeze.** The joint words, the joint answers on D4 and the joint points, with what is UNSETTLED, are fixed with a hash once the refutation pass is done. **After.** The passages below are copied from the page images of version 4.1 into the findings, as quotations, and the copy is checked cell by cell against the images by a reader other than the one who made it.

| Page Of Version 4.1 | What Is Quoted | Where It Stands In The Findings |
| --- | --- | --- |
| 5 | one sentence, "Wrong on the one left: ...", whole; nothing else of the page | at the head of the section |
| 8 | the first paragraph of "How to read this paper", whole; in the paragraph "How many numbers, and which must follow", the sentence on what the level below adds, with the quark mass "fitted to the data of page 5" | at the head of the section |
| 9 | the caption of Table 1, whole | at the head of the section |
| 34 | the caption of Table 7, whole | beside the counts of K-2 |
| 35 | the paragraph "The nine gates as they stand in v4.1", whole, with the table's criterion and its twelve inputs | at the head of the section |
| 36 | Table 8 with its caption, every row: "gate", "now (data)", "goes in", "state" | each row beside the summary of that gate's parts |
| 134 | Table 10 with its caption, every row: "evidence", "number", "excludes", "leaves"; the paragraph "The pion's mass: two flavours decide" | after the reading's own table of evidence against candidates |

Besides these and the gate sentences of pp. 34 and 35, which K-23 compares, nothing of version 4.1 is read for the task, and nothing is said on that release as a whole. The sentence of p. 5 and the caption of Table 1 are quoted because Table 8 alone would mislead in both directions. Table 7 says that the nucleon mass is no anchor any more, Table 8 has no row for it, and p. 5 lists it among what is wrong, at +24 percent. The cell of G1 uses "the measured ρ", which is not among the twelve inputs of p. 35 and is declared in the caption of Table 1. And p. 35 calls the quark mass "the only one adjusted" without saying to what: p. 8 says it is fitted to the data of page 5, which hold quantities that Table 8 calls met. A cell that stays illegible in the image is marked as not read, never guessed.

### A2. What the quotations are, and are not

The quotations are the author's statement of the present state, set beside a reading of version 4.0: evidence, not resolution. Nothing in them is recomputed: most of the numbers of Table 8 are outputs of field solutions. No entry of the reading's own is derived from them: no relation between a number of version 4.0 and one of version 4.1 is entered, no row of Table 10 is mapped onto E1 to E12, and no cell of Table 10 is called the same as or different from a joint answer. Where a number of version 4.0 on which a point rests has another value in a quoted table, both can be seen side by side, and the author rules on each point.

The findings state three things at the head of the section. (a) The points are points on version 4.0. Version 4.1 replaces the nucleon and pair numbers of its sections A.48 to A.51 as a class (p. 8), and Table 8 shows that numbers of other gates moved as well, the radius of the stars among them; so a point that rests on a present-state number of version 4.0 may not hold for version 4.1, and the reading does not say which do. (b) Tables 8 and 10 were written for this task, so where a joint answer and Table 10 say the same, that is no independent confirmation. (c) The six corrections listed in the author's answer came after the plan; the readers did not have them; they are listed once, as the author stated them.

### A3. One more check

| Check | On | What Is Computed | Counts As A Failure | Failing Input |
| --- | --- | --- | --- | --- |
| K-23 | the gate sentences | G1 to G9 on pp. 34 and 35 of version 4.0 against pp. 34 and 35 of version 4.1, from the page images, word by word, with every number, index and grade letter | a word, a number, an index or a grade letter that differs, each quoted from both | a copy with one grade letter altered, which must be found |

K-23 is made after the freeze. The nine sentences of each release are typed from the page images, each transcript is checked against its images by a reader other than the one who typed it, and a script compares the two transcripts token by token; the failing input is a copy of one transcript. If a sentence differs, both texts are printed, the row of Table 8 for that gate is marked as set beside a changed sentence, and the word, given on version 4.0, stands.

### A4. Done, size, and what goes to the author

**Definition of done**, added to that of the plan: the quotations of A1 are in the findings and have been checked against the page images; K-23 has run with its failing input; the three statements of A2 stand at the head of the section. **Size:** two tables of nine rows, two captions, three paragraphs and two sentences copied and checked; one check; desk work, in the same go. **Files:** a section of its own in `m5_80_findings.md`; the script of K-23 with the others. **To the author:** that section in the post that reports the task, apart from the points.

### A5. Seen when this amendment was written, not results

Pages 8, 9, 34, 35, 36 and 134 were viewed as images, with the sentences of pp. 5 and 288 in the extracted text, and the two releases' extracted texts were compared. (a) The extracted texts of the nine gate sentences are the same in both releases but for the order of the two digits of one fraction in G5 and one displaced line, effects of the extraction. (b) Table 10 gives 5.2 to 5.8 MeV, "twice too much", for the strong part of $`m_n - m_p`$ with a quark mass in the level, where version 4.0 has 1.8 to 5.4. (c) Table 10 already holds a table of evidence against candidates, the thing § 5 says the reading adds, which is why it is quoted only after the freeze. (d) Two earlier drafts of this amendment added a table of relations per statement, a tag for replaced numbers, a map of Table 10 onto E1 to E12 and two checks on the inputs. Each of two reads found entries that two people would fill differently, a tag that would mark numbers which version 4.1 prints unchanged, and a check that would fail for no fault of the paper. They were dropped for quotations.

**Note to A2 (c), 2026-12-23, approved by the user the same day and added before the first reading started.** The author posted a second time on 2026-12-23, after this amendment was drafted ([the second post](#the-authors-second-post-2026-12-23-utc-version-41-is-out)). Statement (c) covers the corrections of both of the author's posts of that day, seven in all: the six of the first answer and the one on K-21. They came after the plan, the readers did not have them, and they are listed once, as the author stated them.

## TASK REVIEW (2026-12-23 UTC; approved the same day)

**Task Duration:** 01:48 (from the go to the review; one go, one freeze of the reading)
**Usage Cap Triggered:** NO

**Results.**

| Read | Status |
| --- | --- |
| the 44 numbered statements of the nine gates, version 4.0 | ✅ a joint word for 43: 15 REPRODUCED (four of them on items that the release itself withdraws), 6 CONSUMES ITS ANCHOR, 11 OUTSIDE A DESK READING, 9 OPEN IN THE RELEASE, 1 NOT CHECKABLE FROM THE TEXT (G1b.1), 1 NOT REPRODUCED (G8a.1); 1 UNSETTLED, with no word (G7.1) |
| decision D4, twelve rows of evidence against six candidates | ✅ 71 of 72 cells answered, one UNSETTLED (E10 against B3). No row taken alone leaves only the candidate in use; E1 comes nearest and leaves B4 and B5. No row excludes B4 or B5. B1 is excluded by E1 alone |
| the points | 🔶 24 stand after one attempt to refute each, 13 unchanged and 11 with a narrower text; 1 was withdrawn (J-8); four added paragraphs stand. A point is a claim with a check, and the author rules on each |
| K-23, the gate sentences of versions 4.0 and 4.1 | ✅ 0 differences in each of the nine gates |
| the scripts | ✅ 85 run again from the repository root, every output the same as stored |
| the passages of version 4.1 (Amendment 1) | ✅ copied after the freeze and checked against the page images, 80 table cells and 36 sentences the same; nothing was derived from them, and no word was given to a number of that release |

**Issues / blockers.** Both readers called one mass not printed that page 250 of the release prints; the refutation attempt found it, and J-8 was withdrawn with its refutation (unvalidated instrument: the search terms of K-14 did not reach that page). Ten results of the readers' checks failed against the reading, in nine of the checks (K-1, K-5, K-6, K-9, K-11, K-13, K-14, K-19 and K-20), and are reported, not dropped. The first version of the findings called the roles of the reading "persons", which no file supports; the audit of the page found it, and the findings now say what each role was. Five numbers in frozen texts are corrected in the audit section of the findings, each with both texts; none changes a word, a cell or a count. One word and one cell stayed unsettled.

**Deviations from plan.** Sixteen places in the plan's definitions were read in two ways by the readers or needed a note; they are listed with the words they touch. A few conditions "fails if" were worded after their script had run, and the findings say which. One reader's first command loaded a closed text into memory without displaying it. The reading filed 25 joint points where 12 to 20 were expected, and the value sheet holds 70 entries where about 20 were expected. After the freeze four roles worked at once, where the plan sets three processes. Five stored outputs and the two transcripts of K-23 print passages of the release at length with its credits and are kept with the working files. Texts changed by a refutation attempt were not put to a second attempt. The reading, the comparison, the refutation attempts and the audit of the page shared one way of working and can share a blind spot; the check of the numbers was made another way.

**Action needed.** The result goes to the author in one post, with the passages of version 4.1 apart from the points, as Amendment 1 sets it. No task follows from the reading. No cell of [`MODELS.md`](../../../../../MODELS.md) moves. The registry of recipes and the model briefing state nothing that a reading of the paper changes, so neither was edited.

**Scope**: a desk reading of the statements of version 4.0 as printed; it licenses a word on each numbered statement, points with a check each, and a table of evidence against candidates, and it licenses no statement on the model, on the numbers of version 4.1, on any cell of the scorecard or on decision D4 itself.

**Findings.** Of the 44 statements of the nine gates, 15 reproduce from their quoted inputs, 6 test a number that is one of the release's own anchors, 1 fails as printed (baryon number, which the release itself limits on another page) and 1 has no word; 24 points stand after an attempt to refute each, and one was withdrawn by that attempt. For decision D4 no row of evidence taken alone leaves only the candidate in use, and no row excludes it. The nine gate sentences are the same in version 4.1, word for word.

**Research docs created / updated.** [`m5_80_findings.md`](m5_80_findings.md); [`m5_80_value_sheet.md`](m5_80_value_sheet.md); [`m5_80_summary.json`](../data/m5_80_summary.json); the scripts `m5_80_*.py` under [`research/scripts/`](../scripts/), with the runner [`m5_80_run_all.py`](../scripts/m5_80_run_all.py); the outputs under [`research/data/m5_80_outputs/`](../data/m5_80_outputs/); this page; the [roadmap](../m5_roadmap.md).

**Note of 2026-12-23, after the review.** The review above says that five stored outputs and the two transcripts of K-23 are kept with the working files. They were added to the repository the same day, on the user's ruling that a name which the paper prints may stand inside a verbatim quotation of the paper's published text: the outputs under [`research/data/m5_80_outputs/`](../data/m5_80_outputs/), the transcripts as [`m5_80_k23_gates_v40.txt`](../data/m5_80_k23_gates_v40.txt) and [`m5_80_k23_gates_v41.txt`](../data/m5_80_k23_gates_v41.txt). The result of the reading is not touched.

**Note of 2026-12-24, the author's rulings on the result.** The author answered the post of the result on 2026-12-24 ([discussioncomment-20678425](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20678425), verbatim in the [archive](../archive/d186/2026-12-24T015430Z_20678425_JarekDuda.txt)): "I confirm all 24 points and accept the two words, G1b.1 and G8a.1. I ask for no run." The rulings are recorded here as the author's. The review above, the [findings](m5_80_findings.md) and the [summary](../data/m5_80_summary.json) are not rewritten: they state what version 4.0 prints, and the rulings state what the author means and what a later version will say.

| Item | The author's ruling | What it meets in the reading | Looked up in the filed texts |
| --- | --- | --- | --- |
| The 24 points, J-1 to J-25 without J-8 | each confirmed. By the author's table, ten are met by version 4.1 as it stands (J-1, J-2, J-4, J-11, J-12, J-13, J-16, J-17, J-20, J-23) and fourteen lead to a change announced for a version 4.2 (J-3, J-5, J-6, J-7, J-9, J-10, J-14, J-15, J-18, J-19, J-21, J-22, J-24, J-25) | the points stand as filed | the passages of version 4.1 that the rulings cite from pp. 4, 9, 36, 37, 132 and 134 are there. No version 4.2 is on file, and none was read |
| J-9 and the word of G8a.1 | the gate means the ungauged degree; relative to the Higgs the number may change where the Higgs passes through zero, "and it is wanted". The word NOT REPRODUCED is accepted | the point and the word stand | pp. 4 and 132 of version 4.1 have the release of the winding at a Higgs zero and "holds for the ungauged degree"; the author states that the gate and Table 8 do not say it yet |
| J-14 | the odd pin needs an oriented u, and the sign of charge needs only a relative sign, "so p. 134 is wrong there" | the point stands with both added paragraphs | p. 134 of versions 4.0 and 4.1 has "with an oriented u, which the sign of charge and the odd pin need" |
| J-25 and opinion O-2 of reader A | the term $`\varepsilon\,B^\mu J^3_\mu`$ is allowed and splits proton and neutron, and its coefficient would be one more number: "E1 excludes B1 as a complete account, not with such a term added". "Reader A is right: only E1 separates B1 from B4." The author keeps B4 | the point stands; [§ 6.1 of the findings](m5_80_findings.md#61-rows-against-candidates-answer-a) has B1 excluded by E1 alone | nothing |
| The word of G1b.1 | accepted. "The missing scale is 770 MeV", which with the printed $`l_2 = 0.01119`$ and $`l_1 = -0.01119 + 0.01086`$ returns 3.540 and 1.045 | the word NOT CHECKABLE FROM THE TEXT stands: it says that version 4.0 prints no matching scale | the stored [output](../data/m5_80_outputs/m5_80_c_d_scale.out.txt) of [`m5_80_c_d_scale.py`](../scripts/m5_80_c_d_scale.py): with one pion mass of 138.04 MeV both printed numbers are returned for scales of 764 to 778 MeV; with 139.57 MeV in the logarithm and 138.04 MeV in the prefactor, which is how the check read the two masses of p. 9, 3.54 is returned for 770 to 787 MeV and 1.05 for 772 to 797 MeV, so 770 MeV is the lower end of the first range and outside the second |
| The three names of gate 7 (G7.1) | charged vectors are gauge waves beside W, and the action in use has none (p. 16); extra scalars are the amplitude and the lower tilts, the amplitude at 4.2 GeV or more without quarks (p. 36), and as the level's own scalar 2m at 0.77 GeV in version 4.0 and 0.91 GeV in version 4.1; doublet levels are the minor doublet (pp. 11, 16), lowest at 4913 MeV (p. 250). "All lie above the pion." | G7.1 was left without a word, and its missing item was this list with a mass of a charged vector field beyond the W. The list is the author's, given after the reading; no word is assigned here. A mass of a charged vector stays unprinted for version 4.0: the author's table has "none" there, and for version 4.1 the partners of W and Z near $`10^{10.5}`$ GeV | the passages cited from pp. 11, 16, 36 and 250 of version 4.0 are there |
| Page 111, the cell E10 against B3 | "B3's tested weight fails" repeats the failure of the tested weight in $`g_A`$ and in the ππ phase; "It does not speak of the onset." "So the cell E10 against B3 is LEAVES." | the one unsettled cell of the table of D4, and the same clause of answer (c) of E10 ([§ 8.3 of the findings](m5_80_findings.md#83-what-stayed-unsettled)). With the ruling the table reads 16 EXCLUDES, 38 LEAVES, 18 SAYS NOTHING and no unsettled cell. Neither statement on D4 changes: no row taken alone leaves only B4, and no row excludes B4, or B5 with an even share below the bound | both passages are there: p. 111, and p. 77 with "every branch has its isospin onset at" the pion mass |

The lookups are text searches of the two filed texts and the reading of one stored output, made by an AI agent; an independent agent then read this note against the author's post, the two texts and the output before it was filed. The agent that read the note ran the stored script again and got the stored output. Both agents, apart, computed the author's two numbers again with 138.04 MeV in both places and got 3.540 and 1.045; those calculations are not stored, and no script was added. No word of the reading moves, no cell of [`MODELS.md`](../../../../../MODELS.md) moves, and no task follows.

**The author's confirmation (2026-12-24 UTC).** The author answered the post that recorded the rulings ([discussioncomment-20696529](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20696529), verbatim in the [archive](../archive/d186/2026-12-24T131610Z_20696529_JarekDuda.txt)): "Thank you, the record is right. The two D-wave numbers use 770 MeV and m_π = 138.04 MeV in both places of the formula, your first row. Version 4.2 prints both." That is the row of the stored [output](../data/m5_80_outputs/m5_80_c_d_scale.out.txt) with one pion mass throughout. No version 4.2 is on file.
