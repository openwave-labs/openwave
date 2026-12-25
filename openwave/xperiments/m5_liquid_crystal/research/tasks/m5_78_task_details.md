# M5.78: the three minima of the census: a ring or not, the charge radius, the form factor

> Opened 2026-12-18 on the author's post of that day ([discussioncomment-20526159](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20526159); evidence, not resolution), the first of three items under "Where OpenWave could help most". Roadmap row: [`m5_roadmap.md`](../m5_roadmap.md). Thread record: [`m5_32_convo.md`](m5_32_convo.md).

**Status: the first part, the Coulomb exponent, CLOSED on 2026-12-23 (UTC) with the word NOT DECIDED, NOT CONVERGING ([findings](m5_78_findings.md); the review is the last section of this page). It ran on the plan staged on 2026-12-21: its plan was read twice and revised twice and was posted on the thread on 2026-12-22 (UTC); the author answered its three questions the same day (the section after the plan), and Amendment 1, the last section of this page, written after those answers and before any run, changed the plan where they bear on it; Amendment 2, written after the code was read and before any control ran, corrected one control; in the second part the reading of the three minima has no plan.** **Since 2026-12-25 the second part also holds part Q, what holds the loop of a charge at rest, joined from the author's ask of 2026-12-24 and planned that day ([the plan](#task-planning-2026-12-25-the-second-part-q-what-holds-the-loop-of-a-charge-at-rest)).** The page holds the two parts since 2026-12-20. Nothing runs before the plan's audit, its post on the thread, the author's answer and the user's go.

## The ask

"Your three lepton minima: do they have a ring, and what are their charge ⟨r²⟩ and form factor? The hydrogen bound (static ⟨r²⟩ ≲ 0.03 fm²) is the sharpest at-rest test I know."

The same post states where the bound comes from: "Hydrogen against muonic hydrogen bounds an electron's static charge spread to ≲ 0.17 fm. There its classical Coulomb energy is ≥ 2.5 MeV, so the 511 keV is not classical Coulomb energy." Both numbers are the author's; neither was recomputed when this stub was opened.

## What the record holds

| Item | What Exists | What It Does Not Give |
| --- | --- | --- |
| the three minima | the converged census of [M5.21.2b](m5_21_2b_task_details.md): three stationary minima, A below C below B, each seed held at its own far field | three minima in one exterior: by the author's run of 2026-12-04 the B and C seeds relax onto A on A's wall, and the census on one wall in [M5.68](m5_68_task_details.md) was mostly not converged |
| a ring | the tracer of [M5.23.2](m5_23_2_task_details.md), which read one closed torus in the core of the snapshots of [M5.21.10](m5_21_10_task_details.md) on a 64³ grid | the same read on the three census minima; a read on a finer grid |
| the rod's localization | the question of [M5.8.8](m5_8_8_task_details.md), in the backlog, not computed | an answer |
| a clock with a frequency | the constraint-carried electron of [M5.21.9](m5_21_9_task_details.md), with $`dE/dJ = \omega_*`$ | a charge density on that state, or its radius |
| a charge radius, a form factor | nothing: no reader of a charge density's second moment or of its transform was written | everything the ask names |

## What a plan has to settle first

| Question | Why It Decides The Task |
| --- | --- |
| which states are "the three lepton minima" | the census minima sit in three exteriors; a radius read on them is a read of three boundary-held states, and the plan says so or names other states |
| which density is the charge density | the post gives the charge as the degree of the body charge axis; the plan writes the density whose integral is that degree on the fields of record, with a known-answer control (a seeded core of known degree and known radius) |
| which length is the unit | a radius in lattice units meets a bound in femtometers only through a length the model fixes; the candidate is the clock's own length $`c / \omega_*`$, read as the reduced Compton length, in which the bound is about $`4 \times 10^{-4}`$; the author names the map |
| what "static" means for a state that carries a clock | the bound is on a spread at rest; the plan states whether the density is read on a static minimum, on a time average over the clock's period, or both |
| the form factor's range | the transform of the density on a finite box, with the momenta the box and the spacing resolve stated beside every value |

## The author's answers of 2026-12-19 (UTC), and the Coulomb target joined as the first part (2026-12-20)

The author answered the eight questions of the results post of [M5.75](m5_75_task_details.md) ([discussioncomment-20547756](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20547756); [thread record](m5_32_convo.md); evidence, not resolution). The order given there: the first part of [M5.77](m5_77_task_details.md), "then the Coulomb target (answer 8)", then this task.

| Question | The Author's Words | What It Fixes |
| --- | --- | --- |
| the states, the density, the unit | "Your default, with one addition: report two radii, the degree density of the charge axis (the charge, since Coulomb is the curvature of that axis) and the energy density. In LdGS they may differ, and only the first meets the hydrogen bound. Use the clock's length c/ω\* as the unit." | the census minima in their own exteriors; two radii per state, of the degree density of the charge axis and of the energy density; the unit is the clock's length |
| a target of the paper's section 10.4 ahead of the list | "Yes, one target ahead: Coulomb (10.4 item 2). It is cheap, axisymmetric, and the prediction is registered: seeded with the flux-labelling map and relaxed, E_int·d tends to a constant with a²/d³ core corrections, exponent 1", against 1.4 to 1.7, the author's figure for the two-body reads on OpenWave ([M5.21.4](m5_21_4_task_details.md)). "The script is coulomb_relax.py in the paper's source. The second certified action comes as a note first, then a static functional in your stencil conventions plus seeds." | one target runs ahead of this task's reading; its expectation is dated before the run; the author's script was not read and is not run |

**Why the target is this task's first part.** On the user's decision the open list does not grow and tasks are joined ([change-log](../m5_roadmap.md#change-log)). The target and the reading stood next to each other in the author's order, and they read one object: the answer above names the degree density of the charge axis as the charge, "since Coulomb is the curvature of that axis", and the paper's item reads the electric field as that curvature. One reader of that form, with one known-answer control, serves both parts.

| Part | What It Is | What Its Plan Settles |
| --- | --- | --- |
| first: the Coulomb exponent | two cores of fixed degree on an axisymmetric grid, seeded with the flux-labelling map and relaxed; the interaction energy times the distance against the distance, for opposite and for like charges | as listed below |
| second: the three minima | a ring or not, the two radii, the form factor, on the census minima | § What a plan has to settle first, with the answer above |

**What the paper states on the target** (version 2.0, section 10.4, item 2; [citations](../../theory/_CITATIONS.md); the author's statements, not checked). The static energy of the charge axis is the square of its curvature form. For cores of fixed degrees that energy is bounded below by the Maxwell energy of the point charges, and the flux-labelling map attains the bound; for like charges only as an infimum, by a map with a seam. The paper reports a relaxation of its own on an axisymmetric lattice in which the local exponent rises toward 1 under refinement (0.764, 0.874, 0.934 at one, two and four cells per quarter of the distance). Its prediction for OpenWave: seeded with that map and relaxed, the product tends to a constant with core corrections falling as $`a^{2} / d^{3}`$, and "a remaining quadratic stiffness on the charge axis would show as an exponent above 1."

**What a plan has to settle for the first part.**

1. **The energy that is lowered.** The curvature energy of the charge axis alone, the action of record on OpenWave, or the paper's candidate action, whose static functional the author announces as a note first. The paper's text is read for it; what it does not decide is asked of the author before the plan is frozen.
2. **The seed.** Written from the paper's formulas, with a check that its curvature form reproduces the field of two point charges away from the cores.
3. **The resolution.** By the paper's own numbers a coarse grid reads an exponent below 1. The plan states the cells per distance at which an exponent is read, the ladder of refinements, and a known-answer control that a wrong exponent fails.
4. **The like charges.** The bound is not attained by a smooth map there; the plan states what a relaxation can show for that sign.
5. **The record it is set against.** The two-body reads of [M5.21.4](m5_21_4_task_details.md) ([note](../findings/m5_21_4_note.md)) and the row of the electric force in [`MODELS.md`](../../../../../MODELS.md); the plan states which of their numbers the run can and cannot bear on.

## Not in this task

The magnetic moment and the question of where a twist stops ([M5.79](m5_79_task_details.md)); the gates of the author's paper ([M5.80](m5_80_task_details.md)); any new minimization in the reading of the three minima, which reads states that exist or are regenerated from tracked scripts (the first part of 2026-12-20 relaxes two cores and is not bound by this sentence).

## The first part runs next after M5.77 (2026-12-21)

By the author's order of 2026-12-19 the Coulomb target, the first part of this task, is the run that follows [M5.77](m5_77_task_details.md): the exponent of the interaction against distance, registered by the author as 1, where the M5 column reads 1.4 to 1.7. [M5.79](m5_79_task_details.md) follows it. The author's own script for this target sits in the source of the paper's record; it was not downloaded and is not run. The second part of this task keeps its place after the first. Nothing runs before a plan, its audit and the user's go.

## TASK PLANNING (2026-12-21): the first part, the Coulomb exponent

This section governs the run of the first part; the second part gets no plan here. Its source on the target is the paper's version 2.0, section 10.4, item 2 ([citations](../../theory/_CITATIONS.md)), read from its text extraction and taken as the author's statements, evidence, not resolution. The author's script was not downloaded, is not fetched and is not run: everything below is written from the paper's formulas. Equations (H1) to (H9), controls C-31 to C-42, readouts O19 to O24 and probes Q25 to Q38 are this plan's. No rule, bar or cap below is set toward the author's registered expectation; § 8 lists what is known before the run. In prose and tables the distances are written d0, 2d0, 4d0 and the boxes R0, 2R0, 4R0, with $`d_0`$ the smallest distance and $`R_0 = 40 d_0`$.

**Revisions.** The plan was revised twice before its post; each change was checked by derivation, by the record's code or on toys off the planned grids (Q32 to Q38).

**Scope.** The only read of this task whose answer is not known before the run is arm B: OpenWave's static functional of record, relaxed from the flux-labeling seed in a constrained class: the field axisymmetric, the charge axis in the meridional plane with the twist ψ of the minor frame as its only freedom out of that plane, the field held on its spectrum, the cores on the axis. This functional holds a pair only through the lattice: its energy sees the tensor alone and the two held axis values are one tensor, so on toys off the planned grids a pair fewer than 8 spacings apart unwound (§ 2, Q36). The run therefore reads three distances on three rungs and two distances on the coarsest, each state with a read of whether both its cores are still there.

| Item | In This Task | Not In This Task |
| --- | --- | --- |
| energies | arm B, the static commutator of record at δ = 0.3 held on its spectrum (H3); arm A, the curvature energy of the charge axis alone (H1), as a control with a known answer | the paper's candidate action (its equation 9), whose static functional the author announced as a note; the 4×4 field; the eigenvalue penalty off the spectrum |
| states | two cores of unit degree and opposite flux on the axis, in both arms; single cores as references | the folded pair (§ 6); a pair of total degree 2; cores off the axis; a dynamics |
| ladder | d0, 2d0, 4d0 on rungs 2 to 4, 2d0 and 4d0 on rung 1, every pair at least 8 spacings apart; boxes R0, 2R0 (arm A), R0, 2R0, 4R0 (arm B, rungs 1 to 3), R0, 2R0 (arm B, rung 4) | pairs closer than 8 spacings; cores of finite size; a continuum statement beyond the ladder's extrapolation |
| record | the numbers of [M5.21.4](m5_21_4_task_details.md) and of the scorecard row that § 7 names | any cell of [`MODELS.md`](../../../../../MODELS.md): no move is made or promised |

**Definition of done.** The word of § 5 given for arm B, or the control of § 9 that was not met named with its consequence; C-34's reading of arm A; the readouts O19 to O24 printed for every state; the summary JSON, the findings page and the figures written; the doc checker clean on every touched page; the files of record that are imported unchanged (C-41).

**Gating.** This plan's independent audit with its findings folded (two reads, folded); the plan's post on the thread and the author's answer; then the user's go. Every question of § 12 carries a default that lets the task run; an answer that comes after the run is recorded as a dated note and changes no word.

**Run budget.** The run rule: one go of at most 48 hours of wall time, plans aimed at 30, counted with every state at its evaluation cap. Sized in § 11: about 1.0e11 node-evaluations of arm B as planned and 2.6e11 at the caps (2.5 times every state's planned evaluations), the largest state 7.6e9 and 1.9e10; 8.4e9 node-products of arm A's linear solves; one process for the controls, then a pool of at most 12 single-threaded processes. A projection made at plan time from rates measured on toys of the planned sizes, at their slow end with an allowance for a full pool, puts the case at the caps under the aim; the cut order of § 11 applies if the projection at the go does not.

**Blindspot pass.**

| Family | Risk Here | Answer |
| --- | --- | --- |
| unvalidated instrument | the two lattice energies and their gradients; the seeds; the box terms; the solvers; the exponent reader and the rule | C-31 to C-42, each with a known answer and a failing input, before any two-core state of arm B is relaxed; C-34 reads arm A's solved pairs through the run's reader and rule |
| artifact read as result | a pair that unwound read as an interaction; a box term read as a law; a stalled optimizer read as an energy; a self-energy share that differs between discretizations | the core read (C-42) in the gate of every arm B state; (H7) and the boxes (O19); the gate of C-37; each interaction energy formed inside one discretization only |
| unfalsifiable check | arm A's answer is fixed before the run; a uniqueness check on a convex problem | arm A is a control (C-34), not a result; C-36 is labeled a solver check; the information of the task rests on arm B alone |
| resolution mistaken for accuracy | an exponent read on one spacing; a lattice core read as the a²/d³ form | every word asks four rungs and their convergence (§ 5); the order of the correction in h/d is a print (O20) |
| ceiling-to-point creep | an extrapolated exponent read as measured | the extrapolation (H9) is licensed only under its convergence clauses and is named an extrapolation; NO LIMIT and NOT DECIDED are words of their own |
| wrong diagnostic for the regime | a power law fitted where the interaction carries a logarithm in the spacing or a slow tail in the box (arm B's seed, § 8) | the box and the drift of the constant are read before any exponent (§ 5) |

**Consumers.**

| Consumer | What It Reads | Instrument Check It Needs |
| --- | --- | --- |
| the author's registered prediction | arm B's word; C-34's reading of arm A in the paper's own energy is printed beside it and bears no evidence, its answer being known | C-31 to C-38, C-42 |
| the author's sentence on a remaining stiffness | EXPONENT ABOVE 1 or its absence in arm B | C-38, C-39 |
| the scorecard's electric-force row | § 7, with no cell moved | all of § 9 |
| the results post on the thread | the word, O19 to O24, the figures | all of § 9 |

**Research body.** The scripts `m5_78_energy.py` (the two lattice energies and their gradients, the seeds, the box terms), `m5_78_run.py` (the controls, the solves, the gate, the readers, the rule, the launcher) and `m5_78_report.py` (the summary, the figures) in [`../scripts/`](../scripts/); the summary `m5_78_summary.json` in [`../data/`](../data/); the findings `m5_78_findings.md` beside this page; the figures `m5_78_exponent.png` (the interaction energy times d against d, per rung and box) and `m5_78_fields.png` (the relaxed fields against the seeds) in [`../plots/`](../plots/). The relaxed fields stay local under `research/checkpoints/m5_78/run/`, with a manifest. The plan's own toys stay local under `research/checkpoints/m5_78/plan_time/`.

### 1. The energy that is lowered

The paper's item reads the electric field as the curvature of the charge axis, $`F = n^{*}\omega`$ with ω the area form of the unit sphere, says that "the axis has no stiffness of its own, so its static energy is" the square of that curvature, and registers its prediction for OpenWave on that energy: "seeded with the flux-labelling map and relaxed", the product of the interaction energy and the distance tends to a constant, "and a remaining quadratic stiffness on the charge axis would show as an exponent above 1". The text decides arm A as the object of the prediction. It does not say which functional of OpenWave the last sentence is read against; the plan reads it against the static functional of record, arm B, with question 1 of § 12. The candidate action of the paper's equation 9 is not run: its display is not legible in the text extraction in its fractions, and its static functional for this grid is the author's announced note.

```math
E_A[n] = \int \lvert n^{*}\omega \rvert^{2} \, d^{3}x , \qquad \lvert n \rvert = 1 \qquad (H1)
```

With the cores on the axis the field is taken equivariant, $`n = (\sin\Theta \cos\phi, \sin\Theta \sin\phi, \cos\Theta)`$ with $`\Theta(\rho, z)`$, and with $`u = \cos\Theta`$ (Q25 (b), in symbols):

```math
E_A = 2\pi \int\!\!\int \frac{\lvert \nabla u \rvert^{2}}{\rho} \, d\rho \, dz = 2\pi \int\!\!\int \frac{\sin^{2}\Theta \, \lvert \nabla \Theta \rvert^{2}}{\rho} \, d\rho \, dz \qquad (H2)
```

Arm B is the static commutator of the instrument of record ([M5.21.2b](m5_21_2b_task_details.md), the functional of M5.21.4) on the 3×3 field held on its spectrum $`(1, \delta, 0)`$, where the eigenvalue penalty of record vanishes, with the frame of the census seed (the minor axis on the azimuth) as its start and the twist ψ of the minor frame about n relaxed:

```math
E_B = \int 4 \sum_{i \lt j} \big\lVert [\partial_i M, \partial_j M] \big\rVert^{2} d^{3}x , \quad M = n n^{T} + \delta \, e_2 e_2^{T} , \quad e_2 = \cos\psi \, \hat\phi + \sin\psi \, (n \times \hat\phi) \qquad (H3)
```

On a projector the commutator is the curvature (Q25 (a)): for $`P = n n^{T}`$, $`\lVert [\partial_i P, \partial_j P] \rVert^{2} = 2 \lvert \partial_i n \times \partial_j n \rvert^{2}`$, so arm B at δ = 0 is eight times arm A and its Coulomb coefficient is 64π where arm A's is 8π:

```math
E_B \big\rvert_{\delta = 0} = 8 \, E_A , \qquad E_{\mathrm{int}}^{A} = \frac{8 \pi q_1 q_2}{d} \ \text{for point charges} \qquad (H4)
```

| Piece | Taken From The Paper | Added Here |
| --- | --- | --- |
| arm A | the energy, its quadratic form in u, the fixed cores, the seed, the lattice ladder in cells per quarter of d | the lattice (H5), the box term, its use as a control |
| arm B | nothing: the paper names a quadratic stiffness as the alternative | the functional of record held on its spectrum, the twist free, the same lattice, seed and rule, a third box |
| why on the spectrum | | off it, descent annihilates an antipair through a melt along the axis ([M5.17](m5_17_task_details.md) on its earlier potential with core disks pinned, M5.21.4 at every distance): "relaxed" there does not hold two cores |

### 2. The unknowns, the grid, how the cores are held

The unknown is u (arm A) or the pair (Θ, ψ) (arm B) on a vertex lattice of the half-plane: spacing h uniform for $`\rho \le 6 d_0`$ and $`\lvert z \rvert \le 6 d_0`$, then each spacing 1.04 times the last; the last node sits on the box, at $`\rho = R`$ and $`\lvert z \rvert = R`$, the last cell taking between half and one and a half of the grown spacing. Arm A's energy is summed over the lattice's edges, with $`\ell_e`$ the edge's length, $`\ell_e^{\perp}`$ the length of its dual edge (half the neighboring spacings summed, a single half at the box and on the axis) and $`\rho_e`$ its radius (its midpoint for a radial edge); edges on the axis are not summed:

```math
E_{A,h}[u] = 2\pi \sum_{e} \frac{\ell_e^{\perp}}{\ell_e \, \rho_e} (\Delta_e u)^{2} \qquad (H5)
```

Arm B is discretized as the record's symmetrized stencil carried to the half-plane: the energy of the all-forward branch and the energy of the all-backward branch, each with the channels $`\partial_\rho M`$, $`[J, M]/\rho`$ and $`\partial_z M`$ on one-sided node differences, averaged (the record's `branches()` in [`m5_21_2b_a_instrument.py`](../scripts/m5_21_2b_a_instrument.py), where the forward branch leaves the difference zero on its last row and the backward branch on its first, as here); trapezoid weights $`2\pi \rho_i \ell_i \ell_j`$ in place of the record's uniform $`h^{3}`$, the axis nodes at weight zero; double precision throughout.

**Held, never relaxed.** The axis nodes: u = ±1 (Θ = 0 or π) on each segment and u = 0 (Θ = π/2) at the node of each core, which fixes each core's place and its degree, the flux of $`n^{*}\omega`$ through a surface around a core being 2π times the jump of u across it; ψ = 0 on the axis, the cores' nodes included. The outer nodes: the seed's values, the Maxwell field of the state's own charges, with ψ = 0. Every other node relaxes. In arm A the held values fix each core, u being the field. In arm B they do not: its energy sees only M, and M is the same at Θ = 0 and Θ = π with ψ = 0, so the field between two cores can turn back to the outer value at the cost of the two core nodes alone, about $`16\pi\delta^{2}/h`$; the pair is held only by the barrier its separation sets on the lattice. On toys off the planned grids (h = 1/6 and 1/10, Q36) pairs 4 and 6 spacings apart unwound and pairs 8 and 12 apart held to the gate, as on the second read's toys at 4 and 8. Every pair of the run is therefore at least 8 spacings apart: on rung 1 only 2d0 and 4d0 are solved. Every arm B state passes the core read of C-42 before any of its energies is read. The twist is free everywhere off the axis and the box. **The regularization at the cores** is the lattice: the core is one node, its self-energy grows as 1/h and cancels in (H7), and the only core size is h.

**Relaxed.** Arm A: the quadratic form solved by conjugate gradients from the seed, to a relative residual of 1e-12; by linearity the pair is the sum of its two singles and a constant (§ 8). Arm B: limited-memory quasi-Newton descent (20 pairs) from the seed. The gate (C-37), on every arm B state: the gradient's norm over the free nodes at most 1e-6 of its value at the start, 200 further evaluations changing the energy by less than 1e-9 of it, and the core read of C-42 giving each core its charge; a state that misses the gate within 2.5 times its planned evaluations (§ 11) is not read.

### 3. The seed and its control

With $`\cos\theta_k = (z - z_k)/r_k`$ and $`z_{1,2} = \mp d/2`$, the opposite-charge flux-labeling map is

```math
u = 1 - \cos\theta_1 + \cos\theta_2 \qquad (H6)
```

It solves the Stokes equation of (H2) exactly and its curvature form equals the field of two unit point charges of opposite sign to round-off (Q25 (c)). The control C-32 asks that agreement, pointwise, at a distance and on points not read at plan time; its failing input is the record's angle-additive map of M5.21.4, $`\alpha = \theta_2 - \theta_1 + \pi`$, whose curvature form departs from the two-charge field by a median of 0.90 of it (Q30).

### 4. The interaction energy

```math
E_{\mathrm{int}}(d; R) = E_{\mathrm{pair}} - E_1 - E_2 + c_{\mathrm{arm}} T_{\mathrm{out}} , \qquad T_{\mathrm{out}} = 2 \int_{\mathrm{outside\ the\ box}} E_1 \cdot E_2 \, d^{3}x , \quad c_A = 1 , \ c_B = 8 \qquad (H7)
```

Every term is formed on one lattice, one box and one discretization: the pair, core 1 alone and core 2 alone, each with its own Maxwell data on the outer nodes; the reflection of the box makes the two singles' energies equal, checked by C-40 and then used. $`T_{\mathrm{out}}`$, here with unit charges of opposite sign, is the closed-form energy that the box removes from the cross term of the two point fields, by quadrature (C-35): 0.56 at R0 against 8π/d (Q29); without it the reference leaves a term that does not depend on d and raises a local exponent above 1 (§ 7). In arm A, whose field is Maxwell's, (H7) is complete. In arm B it covers the curvature share only. The share that the minor frame adds outside the box has no closed form: at the seed it falls slowly with the box (Q33, Q34), so arm B is solved in three boxes on rungs 1 to 3 and in R0 and 2R0 on rung 4, and the box enters the rule (§ 5). The distances: the paper's triple, the pairs 8 to 128 spacings apart inside the uniform region (§ 2), the boxes 10, 20 and 40 times the largest distance. The box residual between two boxes is the interaction energy at the larger less that at the smaller, over its magnitude at the larger; it is printed for every state (O19).

### 5. The exponent and the outcomes

Rungs are numbered 1 to 4, with spacing $`h_r = d_0/4, d_0/8, d_0/16, d_0/32`$: one, two, four and eight cells per quarter of d0. On rung r the exponent $`p_r`$ is minus the least-squares slope of the logarithm of the interaction energy's magnitude against ln d over the rung's distances (two on rung 1, printed only), and $`K_r`$ is 4d0 times the interaction energy at 4d0, every energy taken at its box limit. **The box limit (arm B).** On rungs 1 to 3, at each distance, the box ratio κ_b is the change from 2R0 to 4R0 over the change from R0 to 2R0 (zero when the latter vanishes). The limit is the Aitken value over the three boxes when the magnitude of κ_b is at most 0.6; otherwise the 4R0 value when that magnitude is below 1 and the 2R0 to 4R0 residual times it over one less it, the remainder of a geometric tail, is at most 2e-4; otherwise there is none. On rung 4 (R0 and 2R0) the limit is the Aitken value with rung 3's κ_b at the same distance, when that ratio is at most 0.6 in magnitude and within 0.1 of rung 2's; otherwise the 2R0 value when its remainder under rung 3's ratio is at most 2e-4; otherwise there is none. C-34 (arm A) reads the 2R0 value. **The ladder.** From the three changes of K, a geometric approach plus a constant drift b, and the extrapolation in h at each distance by Aitken's rule over rungs 2 to 4, the paper's own extrapolation:

```math
\Delta_n = \frac{K_{n+1} - K_n}{\lvert K_4 \rvert} = a \varrho^{n} + b , \quad \varrho = \frac{\Delta_3 - \Delta_2}{\Delta_2 - \Delta_1} , \quad b = \Delta_3 - (\Delta_3 - \Delta_2) \frac{\varrho}{\varrho - 1} \ \ (b = \Delta_3 \ \text{if} \ \Delta_2 = \Delta_1) \qquad (H8)
```

```math
E_{\infty}(d) = E_4 + (E_4 - E_3) \frac{\kappa_d}{1 - \kappa_d} , \quad \kappa_d = \frac{E_4 - E_3}{E_3 - E_2} , \qquad p_{\infty} = -\frac{d \ln \lvert E_{\infty} \rvert}{d \ln d} \ \text{(least squares, three distances)} \qquad (H9)
```

The rule, per arm, takes the first outcome whose clauses all hold:

| Outcome | Clauses |
| --- | --- |
| NOT READ | a control guarding it not met, or a state it needs missed the gate, its core read included |
| SIGN CHANGES | the interaction energy does not have one sign over all distances, rungs and boxes; where the sign changes is printed |
| NO LIMIT IN THE BOX | arm B: no box limit at some distance on rungs 1 to 3 |
| NOT DECIDED, BOX NOT CARRIED | arm B: no box limit at some distance on rung 4 |
| NO LIMIT UNDER REFINEMENT | the changes do not decrease: $`\lvert \Delta_2 \rvert`$ and $`\lvert \Delta_3 \rvert`$ at least 1e-3, each at least 0.9 of the one before |
| NOT DECIDED, DRIFT NOT SEPARATED | $`\lvert \varrho \rvert \lt 1`$ and $`\lvert b \rvert \ge 10^{-3}`$ |
| NOT DECIDED, NOT CONVERGING | $`\lvert \varrho \rvert \ge 1`$, or at some distance $`\lvert \kappa_d \rvert \gt 0.75`$ unless both of its last two changes are below 2e-4 of $`E_4`$ |
| EXPONENT 1 | $`\lvert p_{\infty} - 1 \rvert \le 0.01`$ and $`\lvert p_4 - 1 \rvert \le 0.1`$ |
| EXPONENT ABOVE 1 | $`p_{\infty} - 1 \ge 0.1`$ and $`p_4 - 1 \ge 0.1`$ |
| EXPONENT BELOW 1 | $`p_{\infty} - 1 \le -0.1`$ and $`p_4 - 1 \le -0.1`$ |
| NOT DECIDED, BETWEEN BARS | none of the above |

**The bars.** 0.01 on the extrapolation is the paper's own Aitken reading, 1.01; 0.1 on the finest rung holds the paper's own ladder (0.934 at four cells per quarter) and is missed by 1.4 to 1.7; 0.1 for an exponent away from 1 keeps the classes apart; 0.9 for changes that do not decrease separates a logarithmic drift (ratio 1) from a slow approach (0.76 for a correction in $`(h/d)^{0.4}`$); 0.75 on $`\kappa_d`$ admits an approach at first order or an oscillating one; 1e-3 on the drift is ten times C-34's box bar; 2e-4 on a box remainder is a fifth of the drift bar; 0.6 on the box ratio separates a 1/R box term (0.5) from the slower tail of arm B's seed and was set after that tail's 0.66 was read (Q34). A ladder that converges but not geometrically can read NOT DECIDED and cannot read NO LIMIT (Q37). A drift of the constant below 1e-3 per halving is below what four rungs separate, and a word of EXPONENT 1 says so. **What the extrapolation may claim:** an exponent at the ladder's limit for the lattice core, named an extrapolation; not a value for cores of finite size, not the coefficient of a²/d³, not the paper's three numbers, which depend on its own lattice. The order of the leading correction in h/d at fixed d is a print (O20).

### 6. The like charges

The paper states that for like charges the Maxwell energy "is the infimum, attained by a Lipschitz map with a seam rather than by a smooth one", the folded map whose flux coordinate runs over [0, 2] and whose axis sits at the antipode on the surface where it reaches 1. Two facts close this sign for the present task. First, its answer is known: with $`v = f(\Theta)`$, $`f' = -\lvert \sin\Theta \rvert`$, the energy (H2) is the same convex form in v, the folded map is $`v = \cos\theta_1 + \cos\theta_2 - 1`$, the unique minimizer, and on the lattice in v the folded pair's interaction energy is exactly minus the opposite pair's, so it adds nothing to C-34 (Q32). Second, in OpenWave's convention of one continuous lift, which reads a core's charge as the flux of $`n^{*}\omega`$ and calls a pair like when the far flux is 2 (M5.21.4), the folded pair's cores carry fluxes +1 and −1 and its far flux is 0 (Q32): it is an antipair there, like only for a headless axis whose lift is flipped across the seam. A like pair in OpenWave's convention has total degree 2, which this class (one azimuthal winding, a regular axis) cannot hold. This plan therefore holds no like pair: the folded pair is not run, and question 2 of § 12 asks which pair the paper's statement means.

### 7. The record it is set against

| Number Of Record | What The Run Can Bear On | What It Cannot |
| --- | --- | --- |
| M5.21.4's local exponent 1.4 to 1.7 and its ratios 2.05 to 1.22 (n48), antipair, seed level | what the same functional gives, relaxed from the flux-labeling seed in a constrained class: axisymmetric, on its spectrum, the cores held on the axis, with a closed-form box term for the curvature share and three boxes for the rest | the record's own values: they were read on the angle-additive seed with core blends, unrelaxed, in three dimensions, on boxes 48 and 72 with no box term; the run reproduces none of them |
| the like sector's string, slope 7.0 and 6.2 | nothing: no like pair in OpenWave's convention is run | the string |
| the row's mark, its sentence "the 1/d exponent is not confirmed (local 1.4-1.7)" and its door | nothing directly: the run is not the door's relaxed states extrapolated in the box at fixed spacing, and arm A bears on no number of record | α, which stays an anchor; the 1/r⁴ tail of a relaxed single (printed in O21, not read); any move of the mark |

Two plan-time readings bear on the record and are analogues, not reproductions: at the record's ratios of distance to box (h = 1.5, half-boxes 24 and 36, d = 10.5 to 30), the reference without the box term gives the exact two-charge map local exponents of 1.29 to 2.40 at the half-box 36 and 1.54 to 5.84 at 24, in arm A (Q26); and in arm A the record's angle-additive map carries an energy above the flux-labeling map's of about one Coulomb term, 23.4 to 24.7 over d against 8π = 25.1 (Q27), so that its own interaction in that energy is near zero.

### 8. Known before the run

| Item | Known | What Follows |
| --- | --- | --- |
| arm A in the continuum | the flux-labeling map is the unique minimizer at fixed cores and attains −8π/d: exponent 1 (§ 3, H4) | arm A is a control (C-34) |
| arm A on this lattice | a linear solve: the pair is the sum of its two singles plus a constant, which the form annihilates, so the interaction energy is twice the cross form of the two singles; Q28 solved the single core of d0 on every planned rung and box, so that energy at d0 follows from plan-time solves (it was not formed); the seed with (H7) at 2R0 reads EXPONENT 1 under the rule of § 5 (Q38) | C-34's answer is all but known; it checks the run's reader and rule on real lattice output |
| the folded pair | § 6: its energy is minus the opposite pair's on the lattice in v, and its fluxes are +1 and −1 | not run |
| arm B's seed, refinement | the part of the interaction that δ adds changes by about 2.09 per halving of h at 4d0 in a box of 10 d0 (Q27); on the planned grids at 2R0 with 8 T_out, $`K_r / (-64\pi)`$ = 0.858, 0.915, 0.974, 1.033, changes of 0.055 to 0.057 of K per halving, ratios near 1 (Q33) | the seed meets NO LIMIT UNDER REFINEMENT: the minor frame's line on the axis, cut at the spacing, gives the interaction a share in ln(1/h) |
| arm B's seed, the box | with 8 T_out, the box residual from R0 to 2R0 at 4d0 rises from 4e-4 to 8.8e-3 along the rungs; the box ratio is 1.5 to 5.9 on rung 1, 0.85 to 1.09 on rung 2, 0.72 to 0.83 on rung 3; the change from 640 d0 to 1280 d0 is still 1.0e-3 to 1.3e-3 (Q33, Q34) | the seed meets NO LIMIT IN THE BOX on every rung under § 5; whether relaxation removes it, or the drift in h, is the run's question |
| an unwound pair | both cores read flux 0 and the energy is about $`16\pi\delta^{2}/h`$, the two core nodes (27.4 and 45.4 at h = 1/6 and 1/10 against 27.1 and 45.2, Q36); read as an interaction energy it would be a strong attraction | it is not read: the gate refuses it, and a word that needs it reads NOT READ with the state named |
| arm B, a single core | relaxation lowered a single core's energy by 0.17 of the seed's on the second rung (Q28) | the seed is far from arm B's minimum |
| off the spectrum | descent annihilates an antipair (M5.17, M5.21.4) | arm B is held on the spectrum (question 1) |

### 9. Controls

A control not met after three tries means no word from what it guards; between tries only a defect of the control's own script may change. "Already Read" names a plan-time reading of the same kind of input; where the run's input differs, the control is a test, and where it is the input that was read, the control is a reproduction of the number named and no word rests on it alone.

| # | Control | Known Answer, Bar | The Input That Fails It | Guards | Already Read |
| --- | --- | --- | --- | --- | --- |
| C-31 | the energies and gradients | arm A's matrix symmetric and equal to (H5) on random fields within 1e-12; arm B's gradient against central differences on toy fields (generator seed 7801) within 1e-6 of the largest entry | the adjoint of $`[J, M]/\rho`$ with its sign flipped: missed (derived) | every word | other toys (Q28: 2.6e-10) |
| C-32 | the seed's field | (H6) at d = 3 d0 against the two-charge field, analytic derivatives, within 1e-12 relative on points (seed 7804) at least d/4 from both cores | the angle-additive map: median 0.90 off | the seed | d0 by differences, 2.3e-6 (Q30); a test |
| C-33 | a single core, arm A | at z = −1.5 d0, from u = 1 inside, Maxwell data held: $`\lvert u - \cos\theta \rvert \le 5 \times 10^{-3}`$ at r > 8h on every rung | the axis nodes left free: missed (derived) | how the cores are held | 1.83e-3 at z = −d0/2 on every rung (Q28); the bar was set after it |
| C-34 | the closed-form case | arm A's opposite pairs solved on the distances and rungs of § 2 and two boxes, read at 2R0 by (H7) and the rule with its box step left out: EXPONENT 1 and $`K_{\infty}`$ within 1e-3 of −8π; box residual at most 1e-4 (a bar set after the seed's 3e-5, Q29) | (H7) without $`T_{\mathrm{out}}`$: NOT DECIDED, BETWEEN BARS, and residual 0.011 to 0.047 (derived) | (H7), the reader, the rule | the seed's ladder, EXPONENT 1 with the box term and BETWEEN BARS without (Q38); the solved pairs were not formed |
| C-35 | the box term | $`T_{\mathrm{out}}`$ by the outside quadrature against 8π/d minus an inside quadrature, within 1e-9 | the box's lids left out: missed (derived) | (H7) | the outside values (Q29); a reproduction |
| C-36 | the solver (not physics: the problem is convex) | arm A's pair at 2d0 on the first rung from the seed, from the angle-additive map mapped to the same held values and from a random inside (seed 7802): energies within 1e-10 relative | conjugate gradients stopped at 10 iterations (derived) | the solve | none |
| C-37 | the gate | on the first rung, an arm B single stopped at 50 evaluations is refused; the full descent passes | a gate on the energy change over 10 evaluations alone accepts the stopped one (derived) | every arm B energy | none |
| C-38 | the reader and the rule | the sets below read their planted words | the first read's NO LIMIT clause (one ratio above 0.75) gives the converging set with $`x^{0.4}`$ NO LIMIT (derived) | every word | all sets (Q37); a reproduction |
| C-39 | arm B's pair chain at δ = 0 | on rungs 2 and 3, at R0 and 2R0, pairs and singles relaxed at δ = 0, gated with their core reads: each interaction energy with 8 T_out within twice the seed's own difference from 8 times C-34's at the same rung, distance and box, plus 1e-3 of it (a bar set after Q33) | the box term with $`c_B = 1`$: about 4 percent off at 4d0 (derived) | arm B's pair chain, (H7) for arm B | the seeds' difference: 0.011 at d0 on rung 2, 0.0015 on rung 3 (Q33) |
| C-40 | the reflection | on the first rung, the two singles' energies equal within 1e-12 relative (arm A), 1e-8 (arm B, ten times the gate's energy tolerance) | the lattice shifted by h/2 in z: missed (derived) | the use of one single | none |
| C-42 | the core read | for each core, the oriented flux on the node paths of the half-squares of half-width 2h and 3h about its node, the lift of n carried along the path by continuity, (u at the start less u at the end) over 2: the seed reads +1 and −1 on both paths; the unwound end state of a pair 6 spacings apart, relaxed on an off-plan toy in the go, reads 0 | the read with u = cos Θ at each node, the lift not carried: ±1 on the unwound state (Q36) | every arm B word | Q36 on off-plan toys; the run's inputs are new |
| C-41 | the files of record untouched | a listing of the imported scripts of record and of their folders, identical before the first import and after the last process | one byte changed in a copied listing (derived) | every word | none |

C-38's sets, on the run's rungs, distances and boxes, with x = h/d: $`E = -\big[ d^{-p} (1 + c\,x^{q}) + B \ln(d/h)/d \big] \big(1 + A\,(R_0/R)^{t}\big)`$. EXPONENT 1: p = 1, B = A = 0, (c, q) = (±1, 1), (±1, 2), (3.8, 1), (−3.8, 1), and c = 0.5 (−1)^r on rung r with q = 1; (c, q) = (1, 1) with A = 5e-3, t = 1, and with A = 5e-3 × 0.05 × 2^r. ABOVE 1: p = 1.5, (c, q) = (±1, 1). BELOW 1: p = 0.85, (c, q) = (±1, 1). BETWEEN BARS: p = 1.05, (1, 1). NO LIMIT UNDER REFINEMENT: p = 1, c = 0, B = 0.005 and 0.05. DRIFT NOT SEPARATED: (1, 1), B = 0.005. NOT CONVERGING: (1, 0.3). NO LIMIT IN THE BOX: (1, 1), A = 0.02, t = 0.25. BOX NOT CARRIED: (1, 1), A = 5e-3, t = 2 on rungs 1 and 2 and 1 on rungs 3 and 4. SIGN CHANGES: (1, 1) with its 4d0 value on rung 3 at 2R0 negated. NOT READ: (1, 1) with one state's gate refused. Converging ladders that must not read NO LIMIT: p = 1 with the correction $`x^{0.4}`$, $`x \ln(1/x)`$, $`3 x \ln(1/x)`$, $`-2x + 20x^{2}`$ or $`x - 6x^{2}`$ in place of $`c\,x^{q}`$. All read their words at plan time (Q37).

Arm B's second start: on rung 2 every pair is relaxed again from the seed with ψ drawn uniformly within ±0.3 (seed 7803); the spread is the largest over those pairs of the difference of the two interaction energies over the first's magnitude, and a spread above 1e-3 makes arm B's word NOT DECIDED, the spread named.

### 10. Readouts

| # | Readout |
| --- | --- |
| O19 | the interaction energy per arm, rung, distance and box, with $`T_{\mathrm{out}}`$, the box residuals and arm B's box ratio |
| O20 | $`p_r`$, the two local exponents, $`\kappa_d`$, $`p_{\infty}`$, the fit (H8); the order of the correction in h/d at each d |
| O21 | $`K_r`$ against −8π (arm A) and −64π (arm B), and against the single core's own far coefficient, its energy density times $`r^{4}/8`$ in two far windows, one near the equator and one near the axis, printed separately because at δ = 0.3 the minor frame's share depends on the angle |
| O22 | each state's fall from its seed, the largest change of u, and in arm B the range of ψ |
| O23 | arm B: the part of the interaction energy the relaxation removed from the seed's, per rung and box |
| O24 | the folded pair's energy from arm A's solves by the identity of § 6, as a print |

### 11. Sizes, parallel shape, run rules and the cut order

**Units.** A node-evaluation is one energy and gradient at one node; a node-product, one product of the matrix with a vector at one node. Nodes per state at R0, 2R0 and 4R0: 10296, 15753 and 22791 on rung 1; 24531, 33670 and 43660; 61776, 75855 and 90525; 166753 and 189420 (R0, 2R0) on rung 4. Planned evaluations to the gate for an arm B single core at R0: 3628 measured on rung 2 (Q28); on rung 3 the descent reached 1.13e-3 of its start at 1741 evaluations, where rung 2's reached 1.05e-3 at 1000; on rung 2 the stretch from 1e-3 to 1e-6 took 2.6 times as long as the stretch before it. The plan takes 1800, 3628, 7300 and 1.46e4 on rungs 1 to 4, twice that for a pair and 1.37 and 1.88 times that at 2R0 and 4R0 (the conjugate-gradient counts' factor, Q28). Every state's evaluation cap is 2.5 times its planned count.

| Part | States | Planned | At The Caps |
| --- | --- | --- | --- |
| arm B, rung 1 | 2 pairs and 2 singles, three boxes | 8.1e8 | 2.0e9 |
| arm B, rungs 2 and 3 | 3 pairs and 3 singles each, three boxes | 2.7e10 | 6.8e10 |
| arm B, rung 4 | 3 pairs and 3 singles, two boxes | 5.6e10 | 1.4e11 |
| C-39 | pairs and singles at δ = 0 on rungs 2 and 3, R0 and 2R0 | 1.3e10 | 3.3e10 |
| the second start | 3 pairs on rung 2, three boxes | 3.3e9 | 8.3e9 |
| the other controls | § 9 | under 2e9 | under 5e9 |
| **all** | in node-evaluations | **1.0e11** | **2.6e11** |
| the largest state | a rung-4 pair at 2R0 | 7.6e9 | 1.9e10 |
| arm A, C-34 | 3 pairs and 3 singles on the rungs of § 2, two boxes | 8.4e9 node-products | the same, solved to its residual |

**Parallel shape.** One single-threaded process runs C-41's first listing, a timing unit (the evaluations of each arm on the four rungs, timed, alone and with a second process beside it) and the controls other than C-34 and C-39. Then a pool of at most 12 single-threaded processes, one state each, longest first: arm B's fourth rung (pairs at 4R0, 2R0, R0, then singles), its third, second and first; the second start; C-39; C-34's solves; C-42's off-plan unwound state first of all. Then one process for the readers, the rule, the summary, the figures and C-41's second listing. Parallelism is across states only. A graphics processor in single precision is not used: the interaction energy is 1 to 4 percent of a pair's energy on the finest rung and is read to 1e-3, so the energies need about 2e-5 relative and the gate 1e-6, out of reach of single precision over sums of 1e5 nodes.

**The cut order,** once, before the controls, if the projection at the caps from the timing unit's rate with a second process beside it, raised by half for a full pool, passes 30 hours: (1) the second start; (2) C-39 to rung 2; (3) the evaluation cap of every state to twice its planned count, a state that misses the gate under it being NOT READ. Never cut: arm B's four rungs and their boxes, the controls other than those named, C-34. When the list is spent, the go starts if the projection at the caps is under 48 hours, and otherwise does not start and the plan returns for an amendment. No cut acts during the run.

| Run Rule | Standard |
| --- | --- |
| checkpoints | every relaxed state written on arrival, with its gate's numbers; a restart reads them and runs only what is missing |
| a code fault | the faulting state stops; a fix that changes no number of a finished state is allowed once and logged; otherwise the go stops |
| the wall cap | at 48 hours the pool stops; states not finished are not read and every word that needs them reads NOT READ |
| a check missed | the run of what it guards stops; nothing is rerun at another spacing, box or bar in the go |

### 12. Questions open to the author

Three questions whose answer changes the run. Two further points are the plan's choices: the folded pair is not run (§ 6), and the cores are single lattice nodes (§ 2), because neither functional sets a core size.

| # | Question | Default |
| --- | --- | --- |
| 1 | The paper's last sentence on the target names a remaining quadratic stiffness as what an exponent above 1 would show. The plan reads it against OpenWave's static functional at its working δ, held on its spectrum, because off it the pair unwinds through a melt along the axis. On the spectrum, at the seed, the minor frame's line on the axis gives the interaction a share that grows as ln(1/h) and a part outside the box that falls slowly with the box. On the lattice this functional holds a pair only 8 spacings apart or more. Which functional of OpenWave is the sentence meant for, and is the read on the spectrum acceptable? | arm B as written, with both NO LIMIT words among its outcomes |
| 2 | In OpenWave's convention of one continuous lift, the folded map of the paper's item has core fluxes +1 and −1 and far flux 0, the sector OpenWave calls an antipair; a pair of total degree 2 lies outside the axisymmetric class with a regular axis. Which pair does the paper's statement on like charges mean, and is a read of it wanted on OpenWave? | no like pair in this task; the folded pair's energy printed from arm A by the identity of § 6 (O24) |
| 3 | How are the cores held on the paper's axisymmetric lattice, and does the form a²/d³ refer to cores of a size the field sets? On that lattice the local exponent reads 0.764 at one cell per quarter of d; on this plan's lattice the exact map reads 1.019 there. | the paper's three numbers are not replayed; the order of the correction in h/d is printed (O20); no word rests on either |

### 13. Plan-time probes

Toys, constructed fields, unrelaxed seeds, single cores and synthetic ladders only; no two-core state was relaxed on a planned grid (Q36's pairs are on off-plan toys) and no exponent was read from a relaxed state. Local, not tracked; no script of record was imported.

| # | Read | Consequence |
| --- | --- | --- |
| Q25 | (H4)'s identity on 2000 random draws; (H2) in symbols; the opposite map's Stokes residual (zero) and its field against two point charges (1.1e-15) | § 1, § 3 |
| Q26 | the seed's interaction energy without the box term, on the ladder and at the record's ratios of distance to box | § 4, § 7 |
| Q27 | arm B's seed in a box of 10 d0: δ = 0 against arm A, the part δ adds, against h; the angle-additive map's excess in arm A | §§ 1, 7, 8 |
| Q28 | the gradients against differences; a single core in arm A by conjugate gradients on every rung and box; an arm B single core by descent on the second and third rungs; arm B's cost per evaluation on the planned grids | §§ 2, 11, C-33, C-37 |
| Q29 | $`T_{\mathrm{out}}`$ by quadrature; the seeds' interaction energies with it on the planned grids, both boxes | §§ 4, 8, C-34 |
| Q30 | the seeds' curvature forms against the two-charge fields, and the failing maps | C-32 |
| Q31 | the largest jump of Θ between neighbors in the folded seed (no longer used) | none |
| Q32 | the folded map in v, in symbols; its oriented-lift fluxes; the identity between the folded and the opposite pair in v, by linearity | § 6 |
| Q33 | arm B's seed on the planned grids at R0 and 2R0 with 8 T_out, at δ = 0.3 and 0: the box residuals | §§ 4, 8, C-39 |
| Q34 | arm B's seed at 4R0, the box ratios and extrapolations; and at 640 d0 against 1280 d0 | §§ 4, 5, 8 |
| Q35 | the first revision's rule on its sets and on the arm A seed's ladder (superseded by Q37, Q38) | none |
| Q36 | arm B pairs at 4, 6, 8 and 12 spacings relaxed to the gate on off-plan toys (h = 1/6 and 1/10, R = 10, growth 1.12): the core read, carried and not carried, and the end energies | §§ 2, 8, C-42 |
| Q37 | the rule of § 5 coded from its text on C-38's sets and on six converging ladders that must not read NO LIMIT | § 5, C-38 |
| Q38 | the arm A seed's ladder at 2R0 through the rule, with and without the box term; the sizes of § 11 | C-34, § 11 |

### 14. Not blind

Read before this plan was written: this page; the paper's sections 6.4, 10.1 to 10.4 and appendix A.16 in the text extraction; M5.21.4's page and method note; M5.17's two-charge section; the record's instrument code for its stencil; the electric-force row of `MODELS.md`; the registry of record; the thread's rows of 2026-12-18 to 2026-12-20 and the author's post of 2026-12-19 as archived; the plan of [M5.77](m5_77_task_details.md) for its form; the plan's two revisions. Known: § 8 and the probes' numbers. Not known: any relaxed arm B energy, any relaxed exponent, whether arm B's logarithm in the spacing or its tail in the box survives relaxation.

### 15. Not computed

| Item | Why |
| --- | --- |
| the paper's candidate action | its static functional for this grid is the author's announced note |
| the folded pair; a pair of total degree 2; cores off the axis | § 6, question 2 |
| cores of finite size, the a²/d³ coefficient | no field of either arm sets a core size (question 3) |
| arm B off its spectrum with the penalty of record | the annihilation channel of § 1 |
| a rerun at another spacing, box or bar after a reading | a rule chosen after a reading |

## The author's answers to the plan's three questions (2026-12-22 UTC)

The author answered on the thread ([thread record](m5_32_convo.md)), with version 4.0 of the paper released the same day ([citations](../../theory/_CITATIONS.md)), whose section 10.4, item 2, carries the same corrections. The answers are the author's statements, evidence, not resolution. They change no clause of the plan above by themselves: a change of the plan is a dated amendment on this page.

| # | The Author's Answer | What It Bears On |
| --- | --- | --- |
| 1 | The paper's sentence is withdrawn: a term quadratic in the gradients of the charge axis adds a string to the pair and to each single core an energy that grows with the box, so it gives an exponent below 1 and no limit in the box, not an exponent above 1. The functional meant was any one that keeps such a term, which arm B does not. The read on the spectrum is acceptable, and its continuum answer is a closed form: the reduced form (H3) takes with $`m = (\sin\Theta \cos\psi, \sin\Theta \sin\psi, \cos\Theta)`$ has its minimum at ψ = 90°, where it is the form (H2) in the path length $`s(\Theta) = (1-\delta) \int_0^{\Theta} \sqrt{\sin^{2} t + \delta^{2} \cos^{2} t} \, dt`$, so that $`E_{\mathrm{int}} = -\frac{64\pi}{d} \big[ (1-\delta) \, \mathrm{E}(1-\delta^{2}) \big]^{2}`$, exponent 1 for every δ and 0.589 of −64π at δ = 0.3. The plan's seed at ψ = 0 is a saddle (0.668), which the plan's second start would leave. The author asks for a start at ψ = 90°, held on the axis and the box, the outer nodes on the closed-form map and $`c_B = 8 \cdot 0.589`$ in (H7), and registers EXPONENT 1 with that constant. A caution of the author's: the hold of a pair 8 spacings apart is not tested at ψ = 90° | § 1's reading of the sentence and the consumer row that cites it; the seed's twist, the held values and the box term of arm B (§§ 2 to 4); the three boxes and the box clause of § 5; the second start (§ 9); the rows of § 8 on arm B's seed; the least separation of a pair (§ 2, Q36); the sizes (§ 11) |
| 2 | The statement on like charges means the pair of total degree 2, with the azimuth of the axis reversed beyond the seam: both cores then have flux +1 and the far flux is 2. (H2) does not see the sign of the azimuth, so the folded print O24, $`+8\pi/d`$, is that pair's energy. No extra run | § 6 and the label of O24 |
| 3 | The paper's three exponents (0.764, 0.874, 0.934) are withdrawn: the cores sat half a cell beyond the last held node, so the distance was d + h. The plan's bars can stay and its default is right. The form a²/d³ is for cores whose size the field sets and which have a quadrupole moment; neither arm has them | the reasons § 5 gives for two bars, which cite those numbers; question 3's default stands |

**Read the same day, at the desk.** The reduced form against the density of (H3), with the plan's own ψ, on 4,000 random draws of Θ, ψ, their gradients, the radius and δ: equal to 1.6e-9 by differences. The constants at δ = 0.3: 0.5891 at ψ = 90° and 0.6677 at ψ = 0. The reduced form at ψ = 90° is at most its value at any other twist for the same Θ, term by term, so the minimum over the twist is there when 90° is held on the boundary. The author's formula in d + h returns 0.766, 0.874 and 0.935. Not checked that day: the author's lattice numbers, the string of the plain gradient term, the hold of a pair at ψ = 90°.

**What follows for the plan as written.** With the seed at ψ = 0 the gradient in the twist vanishes by symmetry, so the main descent would stay at ψ = 0 while the second start leaves it: by § 9 the spread would exceed its bar and arm B's word would be NOT DECIDED, whatever the exponent. The plan is therefore not run as written.

## Amendment 1 (2026-12-22 UTC), written after the author's answers and before any run: arm B's twist, its outer nodes, its box term and its constant

**What answered.** The author answered the three questions of § 12 on 2026-12-22 (UTC) ([discussioncomment-20636063](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20636063); evidence, not resolution). They withdraw the sentence that a remaining quadratic stiffness shows as an exponent above 1, give a closed form for arm B, name the like pair they mean, and ask that their three numbers be dropped. The closed form was derived again here (Q39). The plan above is not edited: each change names the clause, what it read and what it reads. Equations continue at (H10), controls at C-43, readouts at O25, probes at Q39. The probes are toys and constructed fields, local and not tracked.

### A1. The closed form of arm B

With $`m = (\sin\Theta\cos\psi, \sin\Theta\sin\psi, \cos\Theta)`$ and $`J = \Theta_\rho \psi_z - \Theta_z \psi_\rho`$, (H3) on the half-plane is

```math
E_B = 16\pi \int\!\!\int \Big[ \frac{(1-\delta)^2 \lvert \nabla m_3 \rvert^2 + \delta^2 \lvert \nabla m_1 \rvert^2 + \delta^2 (1-\delta)^2 \lvert \nabla m_2 \rvert^2}{\rho} + \delta^2 \rho J^2 \big[ \cos^2\psi + (1-\delta)^2 \sin^2\psi \big] \Big] \, d\rho \, dz \qquad (H10)
```

**Proved in symbols.** The densities of (H3) and (H10) are the same rational function (difference zero, Q39). The density of (H10) less $`8 \lvert \nabla s \rvert^2 / \rho^2`$, with s below, is a sum of terms none of which is negative, and it vanishes for ψ = 90° throughout. Hence every field costs at least the energy of its s, which is (H2) with s in place of u. That form is convex, its minimizer at fixed cores is linear in the u of (H6), and

```math
s(\Theta) = (1-\delta) \int_0^{\Theta} \sqrt{\sin^2 t + \delta^2 \cos^2 t} \; dt , \quad s = s(\pi) \frac{1-u}{2} , \quad c(\delta) = \Big( \frac{s(\pi)}{2} \Big)^2 = \big[ (1-\delta) \, \mathsf{E}(1-\delta^2) \big]^2 , \quad E_{\mathrm{int}} = -\frac{64 \pi \, c(\delta)}{d} \qquad (H11)
```

with $`\mathsf{E}`$ the complete elliptic integral of the second kind in the parameter convention. The energies of point cores are infinite; as in arm A, the last equality is for differences formed at one regularization of the cores. The elliptic integral and a quadrature of s both give c(0.3) = 0.589108843612, and s(π/2) = s(π)/2, so a core's node keeps Θ = π/2. The author's relaxed pairs on a lattice of their own remain their statement. **What the run reads after this.** The continuum answer of both arms is known before the run: exponent 1, with −8π in arm A and −64π c(δ) in arm B. The Scope's sentence that arm B is the only read whose answer is not known, and the "not known" of § 14 as far as it means the continuum, no longer hold. Arm B is a control of the closed form on OpenWave's stencil: the run reads whether the lattice instrument of record, in its own variables, reaches that answer under refinement with pairs that hold. Not known are the relaxed energies of a pair on the planned grids, their approach in h and in the box, and whether each pair holds there. For δ above 0 the energy (H10) has a share in ln(1/h) wherever Θ is linear in ρ at the axis, for any twist: the flux-labeling start has it, and the minimizer, with Θ quadratic in ρ there, has not.

### A2. What changes in the plan's clauses

| Clause | It Read | It Reads |
| --- | --- | --- |
| §§ 1, 2, the twist | ψ = 0 at the start, on the axis and on the outer nodes; the minor axis on the azimuth | ψ = 90° at the start, on the axis nodes (the cores' included) and on the outer nodes; free elsewhere. In (H3) the minor axis $`e_2`$ is then n × φ̂, in the meridional plane, and the azimuth is the direction of eigenvalue 0 |
| § 2, the outer nodes | Θ = arccos u | Θ from (H11), $`\Theta = s^{-1}\big(s(\pi)(1-u)/2\big)`$, u the Maxwell data of the state itself (the pair's, or each single's own). The axis values stand |
| § 3, the main start | arccos u, ψ = 0 | ψ = 90° everywhere; on the free nodes arccos u on rungs 1 to 3 and (H11), with no draw, on rung 4 (A3, A10) |
| § 9, the second start | the seed with ψ within ±0.3 (seed 7803), rung 2, every pair | (H11) on the free nodes, ψ = 90° plus a uniform draw within ±0.1 (A3), generator seed 7803; rung 2, every pair, R0 and 2R0; the bar 1e-3 and the word NOT DECIDED stand. A second start that misses the gate, its core read included, makes the word NOT DECIDED, the state named: the ladder's own states were read and a check was not completed. NOT READ stays for a state of the main ladder |
| § 4, (H7) | $`c_B = 8`$, the curvature share only | $`c_B = 8 \, c(\delta)`$ = 4.71287 at δ = 0.3, complete in the continuum (A4) |
| §§ 4, 5, the boxes of arm B | three on rungs 1 to 3; the box ratio, Aitken's value, the remainder | R0 and 2R0 on every rung, read at 2R0; the box ratio is not formed |
| § 5, the two box words, NO LIMIT IN THE BOX and NOT DECIDED, BOX NOT CARRIED | no box limit at some distance on rungs 1 to 3, or on rung 4 | one word in the same place of the order, NOT DECIDED, BOX RESIDUAL ABOVE BAR: the box residual from R0 to 2R0 exceeds 5e-4 in magnitude at some distance on some rung. The two words are no longer outcomes |
| § 1 "a third box", the Scope's ladder row, § 7 "three boxes for the rest", § 10 O19's box ratio, § 11's pairs at 4R0, the default of question 1 "both NO LIMIT words", § 5's paragraph "The bars" where it gives reasons for 2e-4 on a box remainder and 0.6 on the box ratio | as named | two boxes with the complete box term; no box ratio, no state at 4R0; one box bar, 5e-4, with the reason in A4; of the two words only NO LIMIT UNDER REFINEMENT |
| §§ 4, 11, arm B's singles | one single per distance, its mirror image taken as equal (C-40) | both singles solved (A5); C-40 keeps its arm A half, and in arm B the difference is printed |
| § 6, O24 | the folded pair, "holds no like pair" | labeled the like pair with a seam (A6) |
| § 10, O21 | $`K_r`$ against −64π; the single's far coefficient in two windows | $`K_r`$ against −64π and against −64π c(δ); the far coefficient against c(δ) in both windows, because (H11) has no dependence on the angle there |
| § 10, a new readout | | O26: for every rung-4 state the fall of the energy from its start, and for its singles the largest difference of u from (H11) beyond 8 spacings, set beside A7's 0.026. A readout: no bar, no word. O22 and O23 measure from each state's own start, so on rung 4 they are measured from (H11), and O23's rung-4 value does not continue the series of rungs 1 to 3 |

### A3. The starts, and how close a pair may be

**What each start checks.** The gradient in ψ vanishes at ψ = 90° by the mirror symmetry φ → −φ, on the lattice too, so the main start stays in that plane and says nothing about stability against the twist; ψ = 0 is stationary for the same reason, and the plan's seed would have stayed on a saddle at 0.6677 of −64π. The second start is the only check that leaves the plane. In the continuum there is one minimizer in the class of lifts held at 0 and π on the axis segments; the energy sees M, for which 0 and π are one tensor, so without that hold an unwound field costs less. On the lattice the unwound state exists below it, so two starts that agree check the solver, the twist and the hold, not a global minimum. It is also the check, on every pair of rung 2, that a start built on (H11) and one whose free nodes do not hold it end in the same state. **Rung 4's main start** is (H11), for the size of the run (A9). Not taken: (H11) on every rung, because all four rungs would then start on a field that already reads the expected word unrelaxed (A7), and no main descent would arrive there from elsewhere; arccos u on rung 4, because its longest state, sized at its cap with the largest measured factors, could pass the 48 hours alone. No start independent of (H11) is run on rung 4: arrival at the minimum from an independent start is shown on rungs 1 to 3 and compared with a start from (H11) on rung 2 only. **The draw.** With ±0.3 on every free node, a single on rung 2, started from (H11), lost its core with generator seeds 7803 and 1 and kept it with 2; from arccos u, and on rungs 1 and 3, it kept it with 7803. A lost core reads 0: Θ = 0 and π are one tensor, so the core opens off the axis into a ring that widens into the coarse cells, where it costs less (radius 13.3 to 13.7 d0 and energy 187, still falling, after 8000 evaluations, against 519 held). A single, too, is held only by the barrier of § 2. From (H11) at R0 with the distance d0, a single on rung 2 held in four draws of four within ±0.1 and in two of two within ±0.2; within ±0.1 it also held once from arccos u, once each on rungs 1 and 3, and at 2R0 in three of three (one each at d0, 2d0 and 4d0) (Q43, Q49, Q50, Q52; three of these ran to the gate, one on rung 1 and two on rung 2, the others were stopped after 300 to 400 evaluations; the lost ones had parted by 500). The draw is ±0.1, chosen after ±0.3 had lost singles on a planned grid. The reason: a core lost at ±0.3 is the lattice's unwinding channel, the barrier of § 2, and not the twist, while any draw that leaves the plane tests the plane's stability, since an unstable direction grows from any amplitude. Not taken: ±0.3 inside the uniform region only (held in three draws of three on rung 2), which leaves the outer region untested, and ±0.3 kept, which would probably read NOT DECIDED for the lattice's reason.

**The least separation (Q41).** Q36's toys at ψ = 90° with the outer nodes of (H11): pairs 4 spacings apart unwound on both; pairs 6, 8, 12 and 16 apart held to the gate on both, from the main start and from starts drawn within ±0.1 and ±0.3, each pair's end energies agreeing to every printed digit (1e-4). The least separation that held is 6 and the ladder's stays 8: § 2 and its distances stand. These toys are smaller and less stretched than the planned grids, and no pair was relaxed on a planned grid. **C-42** takes as its unwound state a pair 4 spacings apart, after 2500 evaluations, with no gate asked: 6 no longer unwinds. On the toys that state reads 0 carried and ±1 uncarried on both paths from 50 evaluations on. Its energy ends near 0.12/h (0.714 and 1.152), not near the value of § 8's row, because the twist turns by 0.62 on the nodes beside the two cores.

### A4. The box term and the box clause

**Complete.** In all of space the minimizer has s linear in u. The outer nodes carry its trace, so inside the box its restriction is the minimizer, and inside and outside alike its energy is 8 c(δ) times arm A's on the same u. This holds for the pair and for each single with its own u, so the box removes exactly $`8 \, c(\delta) \, T_{\mathrm{out}}`$ from the cross term. At δ = 0, c = 1, ψ does not enter M and (H11) is arccos u: C-39 keeps its statement and bar and takes both singles. **Why the three-box clause goes.** With nothing left for a third box to extrapolate, the box ratio is a quotient of two lattice remainders and can have any size. On the planted set (c, q) = (1, 1) with noise of 1e-8 to 3e-5 in each box value, the plan's clause read NO LIMIT IN THE BOX on 1595 of 1600 ladders and the amended clause read EXPONENT 1 on all of them (Q45, Q53).

**The bar 5e-4** is half of each of the two bars it protects, the drift bar of § 5 and the constant's bar below, both 1e-3. It was set after two readings: (H11), unrelaxed, has a residual of 1.57e-4 on rung 2 at 4d0, and relaxed pairs on off-plan toys raised theirs by 1.2 to 1.3 times, which would put that state at § 5's 2e-4, the bar first taken. That residual is the stretched grid's: 5.2e-5, 7.0e-5, 1.57e-4 and 2.2e-4 at growth 1.01, 1.02, 1.04 and 1.06. The grid is not changed: a growth of 1.02 would change the lattice of every probe and control already read and raise the nodes by half on rung 4 and by three quarters on rungs 1 and 2. **What the word may claim.** Two boxes cannot show that no limit exists, so the clause says only that the residual is above its bar. EXPONENT 1 then stands on energies at 2R0 with the complete box term and a residual under the bar; the residual alone bounds no slow tail (a planted tail with A = 2.7e-3, t = 0.25 passes at 4.3e-4 and leaves 2.3e-3 beyond 2R0), and for the absence of one the derivation above and C-44 stand.

**C-38's sets.** The sets without a box term stand and read their words; those with one read (Q53):

| Word | It Read | It Reads |
| --- | --- | --- |
| EXPONENT 1 | A = 5e-3, t = 1 | A = 8e-4, t = 1 (residual 4.0e-4) |
| EXPONENT 1 | A = 5e-3 × 0.05 × 2^r, t = 1 | A = 1e-3 × 0.05 × 2^r, t = 1 (to 4.0e-4 on rung 4) |
| NOT DECIDED, BOX RESIDUAL ABOVE BAR | NO LIMIT IN THE BOX: A = 0.02, t = 0.25 | the same set |
| the same | BOX NOT CARRIED: A = 5e-3, t = 2 on rungs 1 and 2 and 1 on rungs 3 and 4 | the same set |
| the same | | two sets added: A = 5e-3, t = 1; A = 2e-3 × 0.05 × 2^r, t = 1 (above the bar on rung 4 only, 8.0e-4) |

The failing input of the amended clause: the rule with its box step left out reads EXPONENT 1 on A = 0.02, t = 0.25 and on both added sets. **The constant (O25).** $`K_\infty`$ is 4d0 times $`E_\infty(4d_0)`$ of (H9), with the 4d0 energy of rung 4 itself where both of its last two changes are below 2e-4, the same for both arms. When arm B's word is EXPONENT 1, and only then, a second word is given: CONSTANT MET when $`K_\infty`$ is within 1e-3 of −64π c(δ), C-34's bar, and CONSTANT NOT MET otherwise. C-38 takes two sets for it, (c, q) = (1, 1) with every energy scaled: by 1.0005 it reads CONSTANT MET, and by 1.002, the failing input, CONSTANT NOT MET, both under EXPONENT 1 (Q53). The wrong box coefficient $`c_B = 8`$ moves the constant of A7's closed-form fields by 3.1e-2, but the box clause catches it first (residual 3.0e-2).

### A5. The two singles

The record's stencil pairs a forward radial difference with a forward axial one, and backward with backward. A reflection in z turns that into the other pairing, so arm B's two singles have different lattice energies: by 8.3e-7 of the energy relaxed on rung 2 at 4d0, 1.5e-5 of the interaction energy there (Q42, Q43). The same difference stands on rung 1's unrelaxed fields (4.0e-6 at ψ = 0, 1.9e-6 at 90°), so correct code would have missed C-40's bar of 1e-8 for arm B. Both singles are solved, which removes the assumption and changes no bar. Not taken: one single with a new bar, which would have been set after this reading.

### A6. The like pair

The author means the pair of total degree 2, with the azimuth of the axis reversed beyond the seam. Checked (Q46): with the reversal where Θ > π the axis is continuous across the seam, its degrees are +1 and +1 at the cores and 2 far away (with no reversal −1, +1 and 0), and the density of (H2) is the same, since it holds the azimuth's sign squared. O24's print, +8π/d in the continuum, is therefore the energy of this pair, two azimuths joined at a seam, which § 6's class of one azimuth leaves out. The map is continuous on the seam and not Lipschitz there, with or without the reversal: Θ approaches π as the square root of the distance to the seam, where the paper's text says Lipschitz, while the density of (H2) stays bounded. This is a reading for the author and changes no clause. Nothing is run for it, and arm B is not read for it.

### A7. Known before the run, added to § 8

| Item | Known |
| --- | --- |
| arm B in the continuum | A1: exponent 1 for every δ below 1, the constant 0.5891 of −64π at δ = 0.3 |
| (H11) on the planned grids, unrelaxed, new box term, 2R0 (Q44, Q45) | $`K_r`$ over −64π c(δ): 1.0104, 1.0026, 1.0006, 1.0001; box residuals at most 6.8e-5, 1.6e-4, 7.9e-5 and 6.0e-5 on rungs 1 to 4; EXPONENT 1 and CONSTANT MET (1.00003) |
| arccos u, unrelaxed, the same way (the main start of rungs 1 to 3) | 1.130, 1.181, 1.229, 1.276; box residuals to 1.2e-2; NOT DECIDED, BOX RESIDUAL ABOVE BAR. The rise is the share in ln(1/h) of A1 |
| a single core from the main start (Q43) | to the gate at 2660 evaluations on rung 2 and 6401 on rung 3; the energy falls by 0.048 and 0.049 of the start's; the core held; ψ stays at 90° |
| a single core from (H11), no draw (Q52, Q55) | rung 2: to the gate at 1908 evaluations at R0 and 3385 at 2R0; rung 3: at 4273 and 7768; the same end energies as from arccos u within 2e-9 where both were gated. Rung 4 at R0, stopped at 4798 evaluations and 8.4e-6 of its start's gradient: the core held. On rungs 3 and 4 the energy falls by 0.062 of the start's, against 0.049 from arccos u on rung 3: on the lattice (H11) starts higher |
| the same from the second start | rung 2, ±0.1: to the gate at 6087 (11301 at 2R0), the same energy within 1e-9, ψ within 0.015 of 90°; rung 3, ±0.3: the core held, at 1.2e-6 of its start at the probe's cap, the same energy within 2e-8 |
| the relaxed single against (H11) | u differs by up to 0.026 beyond 8 spacings on rungs 2 and 3 alike (and on rung 4's stopped single), falling as h/r: the core sits about 0.2 h off its node, to the same side for both cores of a pair |
| C-39's margin at 8 spacings, on an off-plan toy (h = 1/6, δ = 0) | the relaxed interaction energy is 1.96e-2 off 8 times arm A's at R = 20 and 1.97e-2 at 40, against bars of 2.29e-2 and 2.32e-2: met with little room; at 16 spacings 8.4e-4 and 1.1e-3 against 4.2e-3 and 4.7e-3. No bar changes |

The rows of § 8 on arm B's seed and single at ψ = 0 (Q27, Q28, Q33, Q34) no longer describe the run.

### A8. New controls

| # | Control | Known Answer, Bar | The Input That Fails It | Guards | Already Read |
| --- | --- | --- | --- | --- | --- |
| C-43 | the reduced form | (H3)'s density against (H10)'s on 4000 random fields (seed 7805), analytic derivatives, δ = 0.1, 0.3, 0.6: within 1e-12 relative | the coefficients of $`m_1`$ and $`m_2`$ swapped: median 6e-2 off at δ = 0.3 | $`c_B`$, O25 | 2.7e-15 (Q39); a reproduction |
| C-44 | the outer map | on the outer nodes of every grid, s(Θ) within 1e-12 of its value in (H11), relative to s(π); the Stokes residual of s there, at ρ above R/20, by fourth-order differences, at most 1e-6 of the sum of its terms and the gradient over R | Θ = arccos u there: 2.9e-2 off, residual 0.9 | (H7) for arm B, the box clause | 3e-16 and 5e-9 on two grids (Q47); a test on the others |

### A9. Sizes and the cut order, in place of § 11's

**Rungs 1 to 3 and C-39, from arccos u.** Planned evaluations for a single at R0: 1360, 2660 and 6400, measured; the factor per halving is 1.96 and then 2.41, rising, where the plan took 2. § 11's factors of 1.37 for 2R0 and 2 for a pair are contradicted by measurement, and the largest measured replace them (Q43, Q52): a single at 2R0 takes 1.89 times its count at R0; a pair takes 2.74 times a single at R0 and 3.41 times at 2R0, on off-plan toys. The pair's factor rises with the box over the distance (near 1 below 4, 2.7 at 40, 2.5 to 3.4 at 50 to 80), so the pairs at 4d0 should need less than planned. The second start takes 6100 and 11300 for a single at R0 and 2R0 on rung 2, and 1.7 times that for a pair.

**Rung 4, from (H11).** The count to the gate is extrapolated: 9600 for a single at R0 and 17800 at 2R0, from rung 3's measured 4273 and 7768 by the largest measured factors per halving, 2.24 and 2.29 (rung 2 to rung 3). On rung 4 itself the single at R0 was measured to 1e-5 of its start's gradient, reached at 3468 evaluations against 2077 on rung 3; the factors there at 1e-3, 1e-4 and 1e-5 are 1.5, 1.6 and 1.7, below the 2.24 taken (Q55). A pair takes 1.81 times a single at R0 and 1.60 times at 2R0, the largest measured for this start, from one toy (h = 1/10, 8 spacings, boxes 25 and 50 times the distance); no pair was relaxed on a planned grid. What to distrust: the single counts of rungs 1 to 3 at R0 are measured on planned grids, as are those at 2R0 except rung 3's from arccos u, which was stopped before its gate; rung 4's end is extrapolated, and every pair factor is a toy's. The cap stays at 2.5 times the planned count.

| Part | States | Planned | At The Caps |
| --- | --- | --- | --- |
| arm B, rung 1 | 2 pairs and 4 singles, two boxes | 5.7e8 | 1.4e9 |
| arm B, rungs 2 and 3 | 3 pairs and 6 singles each, two boxes | 2.4e10 | 6.1e10 |
| arm B, rung 4 | 3 pairs and 6 singles, two boxes | 5.5e10 | 1.4e11 |
| C-39 | as rungs 2 and 3, at δ = 0 | 2.4e10 | 6.1e10 |
| the second start | 3 pairs on rung 2, two boxes | 2.7e9 | 6.8e9 |
| the other controls | § 9, A8 | under 2e9 | under 5e9 |
| **all** | 108 states and the other controls | **1.1e11** | **2.7e11** |
| the largest state | a rung-4 pair at 2R0 | 5.4e9 | 1.3e10 |

**The run budget** stays at one go of at most 48 hours, with the aim of 30. At the slow-end rate, on 12 processes with the longest state first, the planned run is under 30 hours and the run at the caps is under 48 with no cut taken, for the pool and for the longest state both. At these sizes the pool sets the time and not the longest state. § 11's trigger stands: the cuts begin when the projection at the caps, from the timing unit, passes 30 hours, and at the slow-end rate that projection lies just under 30, so cut (1) may be taken at the go. **The cut order,** otherwise a reserve: (1) the evaluation cap of every state to twice its planned count, with § 11's consequence; (2) C-39 to rung 2, taken only if the pool and not the longest state sets the projection, since otherwise it shortens nothing. Never cut, beside § 11's list: the second start, the only check that leaves the plane ψ = 90°, and small.

### A10. What falls away, and what stands

The consumer row on a remaining stiffness goes, and with it § 1's reading of that sentence as the reason for arm B. Question 1 is answered (the author meant a functional with a term quadratic in the gradients of the axis, which arm B has not; the read on the spectrum is accepted), question 2 in A6, question 3 by its default. The paper's three numbers go as a reason for the bars of § 5 (the author: a distance read as d where it was d + h), and those bars stay as they were: changing one now would be a choice made after an answer. The one bar of § 5 that changes is the box bar, 2e-4 to 5e-4 (A4). The author's dated expectation is EXPONENT 1 with the constant 0.589 of −64π; no bar was set toward it. Four changes of this amendment remove or narrow a route to a word other than the expected one, and all were made after plan-time readings: the box clause, replaced after it read NO LIMIT IN THE BOX on ladders planted with exponent 1 and lattice noise (A4); the box bar, raised after a projection put the expected reading at about 2e-4 (A4); the draw, cut after ±0.3 lost singles (A3); and rung 4's start, moved to (H11) after the counts of Q52 (A9).

**What rung 4's start costs.** The unrelaxed (H11) ladder already reads EXPONENT 1 and CONSTANT MET, with 1.0001 on rung 4 (A7), so on that rung the word does not show that the descent moved. The guards that stand: the gate is relative to the start's gradient, and that gradient is nearly the same for the two starts (117.5 from (H11) against 110.5 from arccos u on a rung-2 single, a ratio of 1.06 on every rung), so the gate catches a descent that stops early to within 6 percent of the same bar, and cannot tell one stationary state from another; rungs 1 to 3 start from arccos u, which catches a ladder that arrives elsewhere there and says nothing of rung 4 alone; the second start compares the two kinds of start on every pair of rung 2, and on no finer rung; O26 shows how far each rung-4 state moved, and has no bar. Everything not named here stands: arm A and C-34, the lattice, the stencil, the gate, the core read, the rungs and distances, the other clauses and bars of the rule, § 11's pool order, the run rules, C-41. The definition of done takes in C-43, C-44, O25 and O26.

**What was read before this amendment.** The author's post; the plan's own probes; Q39 to Q55 (symbols, unrelaxed fields and single cores on planned grids, pairs on off-plan toys only, planted ladders). No control or run of this task had run, no two-core state was relaxed on a planned grid, and no exponent or constant was read from a relaxed pair; the interaction energies of relaxed toy pairs were formed for their box residual and for C-39's margin.

## Amendment 2 (2026-12-23 UTC), written after the code was read and before any control or run: C-37's failing input, when a control is met, the extrapolation at a converged distance

**What prompted it.** The run's code was read by a second and a third reader before anything of the task ran. Three clauses, of § 9 and § 5, could not be carried out as written or left a choice open. The plan and Amendment 1 are not edited: each change names the clause, what it read and what it reads. No control had run at its own input and no two-core state had been relaxed on a planned grid. The readings below are of single cores that are not any control's input (Q56, local and not tracked).

### B1. C-37's failing input

| Clause | It Read | It Reads |
| --- | --- | --- |
| § 9, C-37, the input that fails it | a gate on the energy change over 10 evaluations alone accepts the stopped one (derived) | on the full descent, the first evaluation at which the energy's change over the last 10 evaluations is below 1e-9 of the energy: a gate on that change alone accepts the state there, and the gate of C-37 refuses it, its gradient being above 1e-6 of the start's. The evaluation, the gradient's ratio there and the energy there less the gated energy are printed |
| § 9, C-37, the known answer | the single stopped at 50 evaluations is refused; the full descent passes | the same, and the control asks what makes the two true: the stopped state's gradient is above 1e-6 of the start's, and the gradient of the field that is read, computed again from that field, is at most 1e-6 of the start's |

The plan's row was derived and the derivation was wrong: at 50 evaluations the energy still changes by 5.6e-4 to 7.6e-4 of itself over 10 evaluations, so the weak gate refuses the stopped state as the gate does, and the row showed nothing. What the row was written for is a descent on a plateau of the energy taken for its end. As first coded, the control was also met with the gradient's bar at 1e-4, 1e-2 or left out: the second row closes that. Read before this amendment, on three single cores from arccos u, with evaluations counted from 1:

| Single Core | The Weak Gate Accepts At | Gradient Over The Start's There | Energy There Less The Gated, Relative | The Gate Opens At |
| --- | --- | --- | --- | --- |
| rung 2, d0, R0 | 1571 | 3.3e-4 | 3.2e-8 | 2541 |
| rung 3, d0, R0 | 3177 | 3.4e-4 | 1.1e-7 | 6345 |
| an off-plan toy (h = 0.22, R = 25, δ = 0.4) | 510 | 4.1e-5 | 2.1e-9 | 740 |

C-37's own input, on rung 1, was not read. If the weak gate accepts nowhere before the gate opens there, the failing input does not fail and C-37 is not met. The third column also says what the gate's gradient clause is worth to the words: the energy at the weak gate's point lies within 1.1e-7 of the gated one, where the words need about 2e-5 (§ 11), so that clause guards what counts as a relaxed state and not a digit the words read. C-37 does not test the gate's other clause, the energy over 200 further evaluations: it is met with that clause left out, and the clause is tested only on a planted trace in the code's own self-test.

### B2. When a control is met

§ 9 gives each control a known answer with its bar and an input that fails it, and does not say whether the failing input enters "met". It reads: a control is met in a try when its known answer holds within its bar and the same control is not met on its failing input, both run in that try; a failing input marked "derived" is run all the same. Where the row says how the failing input fails (a word, a size), that is printed beside what was read; a failure of another kind is reported and does not unmeet the control. The three tries of § 9 are counted for every control, those formed in the pool included (C-34, C-39 and the unwound state of C-42), except C-41, which has one: a second listing could pass after a file was restored. Between tries only the control's own function may change (§ 9). The scripts are then frozen again, and the results already finished stand when the two frozen copies are identical outside that one function, a comparison the driver makes and records; such a fix is counted by the tries and is not the one fix of § 11's code-fault rule.

### B3. The extrapolation at a converged distance

(H9) as written divides by one less $`\kappa_d`$ also where the last two changes at a distance are too small for their quotient to be read, and it has no value at $`\kappa_d = 1`$. The rule that read C-38's sets at plan time (Q37, Q53) took $`E_{\infty} = E_4`$ at every distance whose last two changes are both below 2e-4 of $`E_4`$: the exception § 5 writes into the NOT CONVERGING clause and A4 writes for the constant. It reads: that exception holds for $`E_{\infty}`$ at every distance, in $`p_{\infty}`$ as in $`K_{\infty}`$. This is not the stricter of the two readings: on 20,000 planted ladders with noise the two differ on 38, which read EXPONENT 1 with the exception and NOT DECIDED, BETWEEN BARS without it. Therefore $`p_{\infty}`$ and the word are also formed by (H9) with no exception and printed beside the rule's, and where the two words differ, or (H9) as written has no value, the findings give both and say so first.

### B4. What stands, and what the code settles with no clause changed

No bar, grid, start, draw, cap, coefficient or word changes, and no known answer other than C-37's second row. The frozen code settles, inside the plan's words: the gate's energy clause is read on the lowest energy of its window, so a trial step of the routine that raises the energy does not count against a state; C-32's comparison runs on the map the starts use; C-41 guards arm A's word as it guards arm B's; O22's fall is recorded for arm A; the difference of arm B's two singles is printed (A5); the sentence of § 5 that a drift below 1e-3 per halving is not separated is printed with a word of EXPONENT 1; the second start's spreads are printed whatever the ladder's word; a result or a saved descent written under one frozen identity of the scripts is refused under another, apart from B2's fix of a control and § 11's one fix. One fact of the plan as it stands, stated because it bears on the second start: its gate is relative to its own start's gradient, which the draw raises (137.6 on a rung-2 single, against 110.5 for the main start there, arccos u), so in absolute terms that gate is 25 percent looser than the main start's.

**What was read before this amendment.** The two reads of the code, with their own toys and planted ladders; the three descents of B1; a read of this amendment's text, which found the 25 percent, C-41's single try and the fix of a control between tries. Nothing else of the task had run.

## TASK REVIEW (2026-12-23 UTC; approved the same day), the first part

**Task Duration:** 02:46 (from the go to the review; one go, one freeze of the scripts)
**Usage Cap Triggered:** NO

**Results.** The run went through from one frozen set of scripts: 153 states (108 gated descents of arm B, 44 solves of arm A, the unwound state of C-42), no code fault, nothing cut, the 15 controls met at their first try with each failing input failing, the files of record unchanged ([findings](m5_78_findings.md)).

| Read | Status |
| --- | --- |
| Arm B, the static commutator of record held on its spectrum at δ = 0.3: NOT DECIDED, NOT CONVERGING | ✅ measured: both parts of the clause held. The ratio of (H8) read 1.0236, at least 1; at 1d0 κ_d read 0.8800, above 0.75, with its last two changes 1.08e-2 and 9.54e-3 of the finest energy. No statement on the exponent is made |
| Arm B's constant (O25) | ✅ by the rule: not given, since the word is not EXPONENT 1 |
| Arm B's readouts on rungs 1 to 4: the exponent 1.0152, 1.0144, 1.0109, 1.0056; the constant over −64π c(δ) 1.0186, 1.0090, 1.0030, 1.0009; the box residuals at most 2.09e-4 against 5e-4 | ✅ measured, with no word. The extrapolations of (H9) read 0.9542 and 0.9997 of the constant, and their licensing clauses were not met |
| The second start, every pair of rung 2 in both boxes | ✅ measured: the same interaction energy within 1.3e-8, against a bar of 1e-3 |
| Arm A (C-34), the curvature energy with its known answer: EXPONENT 1, the constant 1.000096 of −8π | ✅ measured: a control, which bears no evidence on arm B |
| Against the author's dated expectation (EXPONENT 1 with the constant 0.589 of −64π): no statement | ✅ by the plan's tables, since the word is NOT DECIDED; the readouts are printed beside it as numbers |

![The interaction energy times the distance, against the distance, for both arms, per rung and box, with the constants of the continuum](../plots/m5_78_exponent.png)

**Issues / blockers.**

| Issue | Family |
| --- | --- |
| The rule of § 5 licenses a word only for a ladder that approaches geometrically. Arm B's changes shrank faster from rung to rung (the ratios of the changes of K read 0.61 and 0.36), which the rule reads as NOT CONVERGING; the plan had stated that a ladder converging but not geometrically can read NOT DECIDED | wrong diagnostic for the regime |
| Rung 4 started from the closed form (Amendment 1), whose unrelaxed reading was already 1.0001 of the constant; no start independent of it was run on that rung | artifact read as result (guarded: stated in A10 and on the page; rungs 1 to 3 started from arccos u, and the second start compared the two kinds of start on rung 2) |
| The largest box residual, 2.09e-4, lies above the bar first taken, 2e-4, which Amendment 1 raised to 5e-4 after a plan-time reading; at the first bar the word would have been NOT DECIDED, BOX RESIDUAL ABOVE BAR | artifact read as result (guarded: both are words of NOT DECIDED, and the page states it) |
| The failing input of C-37 was derived in the plan and did not fail as derived | unfalsifiable check (closed by Amendment 2 before the freeze) |
| The plan sized the run from plan-time probes at about ten times the node-evaluations per unit of work that the run's code needed | none: a planning estimate, on the safe side |

**Checks of the record.** The code was read by two readers before anything ran and read again after its fixes: no blocker; the points found (records of different script versions mixing on a restart, counted tries for the pool's controls, the bars of the controls held outside the functions that a repair may change) were fixed before the freeze. After the run a numbers check recomputed 6,068 fields of the summary, every table row, every word and every hash and found one rounded bound; a reader of the record recomputed both words from the state records, evaluated 19 stored fields with code of their own (energies equal to 5e-16) and read all 108 gates, found no word or statement that did not follow, and listed three points of disclosure and eight of wording, which the page took.

**Deviations from plan.** (1) Amendment 1, written after the author's answers and approved before the go. (2) Amendment 2, written after the code was read and approved before the freeze: C-37's failing input and known answer, what "met" asks of a control, the extrapolation at a converged distance; it changes no bar, start, cap or word. (3) Nineteen readings of sentences the plan left open, each listed on the findings page with its clause (§ 9); none bears on a word.

**Action needed.** The results go to the author in one post, with both amendments. The second part of this task, the three minima, has no plan.

**Scope**: 108 relaxed states of OpenWave's static commutator held on its spectrum at δ = 0.3, axisymmetric, the cores on the axis, on four rungs, three distances and two boxes; a reading of how the lattice instrument approaches its continuum answer, with no statement on the continuum exponent, on the closed form, on cores of finite size, on like charges or on a dynamics.

**Findings.** On OpenWave's static functional of record, two opposite cores relaxed on four grids gave NOT DECIDED, NOT CONVERGING under the plan's rule: the exponent read 1.0152, 1.0144, 1.0109 and 1.0056 from the coarsest grid to the finest and the constant came within 9e-4 of the closed form on the finest, but the approach was not geometric, so the rule licenses no word. The control arm on the curvature energy read EXPONENT 1 with its constant within 1e-4, and all 15 controls were met at their first try.

**Research docs created / updated.** [`m5_78_findings.md`](m5_78_findings.md); [`m5_78_summary.json`](../data/m5_78_summary.json); the scripts [`m5_78_energy.py`](../scripts/m5_78_energy.py), [`m5_78_run.py`](../scripts/m5_78_run.py), [`m5_78_report.py`](../scripts/m5_78_report.py); the figures [`m5_78_exponent.png`](../plots/m5_78_exponent.png), [`m5_78_fields.png`](../plots/m5_78_fields.png); the [roadmap](../m5_roadmap.md); the [registry of recipes](../m5_theory_canonical.md) §§ 5.4 and 6.

## The author's reading of the result (2026-12-23 UTC)

On the results post the author answered the same day ([discussioncomment-20646030](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20646030); [thread record](m5_32_convo.md); evidence, not resolution). A note after the close; it changes no word of this page.

| # | The Author's Answer | Checked At The Desk |
| --- | --- | --- |
| 1 | The word stands and the author adds no rule after the numbers. The arrangement by d/h is exact on a lattice: the functional held on its spectrum has no length of its own, so the interaction energy times d depends only on d/h and on the box over d, and the run's states are one ladder in d/h. The author's own solve reads 1.0288, 1.0180, 1.0086, 1.0028 and 1.0008 of the constant at d/h = 8 to 128. A form read from those numbers, $`1 + F(\delta\,d/h)\,(h/d)^{2}`$, with a cause: a cone of opening about δ at the axis, resolved only at several h/δ, so that second order starts near d/h of 20/δ | the run's column of the findings' § 5.1 against the author's: within 6e-4 at every d/h. The run's offsets from 1 times (d/h)² read 1.88, 4.73, 9.05, 12.17 and 14.97 at d/h = 8 to 128, inside the ranges the author gives for F. The author's own numbers and the cause were not recomputed |
| 2 | No rule of the author's own: one written after the run would be fitted to it. With second order the last two rungs extrapolate to 1.0002 of the constant, "my reading after the run, not a word". A repeat, which the author does not ask for, would take one ladder in d/h from 20/δ upward, with boxes in units of d | the arithmetic: (4 × 1.000914 − 1.003026) / 3 = 1.000210. It is the author's reading and no word of this task |
| 3 | The seam of the like pair: the author's word was wrong; the map is continuous with Hölder exponent 1/2 and not Lipschitz, and a version 4.1 of the paper corrects the sentence. A plain gradient term diverges logarithmically on the seam and turns it into a wall of finite width | agrees with A6; the remark on the plain term was not checked |

The author's archive of code and numbers attached to the post was not downloaded, and no code of the author's was run. The remark that the exponent at fixed h and the constant are one function of d/h, and the bound d/h of 20/δ, bear on any later ladder of this kind and are recorded in the [registry of recipes](../m5_theory_canonical.md) § 6 with the run's own reading.

## Joined on 2026-12-25: the core of a charge at rest, asked with version 5.0 of the chain paper

With version 5.0 of the chain paper the author named three runs "that would help most, if they fit into M5" ([discussioncomment-20705895](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20705895), 2026-12-24 19:12 UTC; [thread record](m5_32_convo.md); evidence, not resolution). The third: "The core of a charge at rest. The curvature term and a potential of the lengths don't hold it. Which term of M5 does?" On the user's decision of 2026-12-25 the open list does not grow, and this run joined the second part of this task as part Q; the two other runs joined [M5.65](m5_65_task_details.md). The reading of the three minima of the census (a ring or not, two radii, the form factor) stays in the second part as written, with no plan, and its sentence under "Not in this task" still binds it: part Q relaxes states, the reading of the minima does not.

**What the paper says** (version 5.0, p. 207; [citations](../../theory/_CITATIONS.md); the author's statements, not checked). A charge is there a closed half-turn line of the charge axis with one whole turn. "At rest nothing holds it yet (constraint). Far from other charges its energy is the curvature term and a potential of the lengths." An axis that leans can bring the curvature of a line's core to zero, "and then the line has no tension"; this "concerns every line of an axis whose tilts have no stiffness of second order". Two candidates are named for what could hold it: a term $`g^{2} V \lvert \partial M \rvert^{2}`$ that is zero in the vacuum, or a connection of the tensor's own.

**What the record of OpenWave held on 2026-12-25.** On OpenWave's action the three terms are the curvature term, a potential of the lengths, and a quadratic gradient term with the coefficient $`L_{1}`$ ([M5.65, P1](m5_65_task_details.md#p1-the-action-the-names-and-the-reading-of-the-charge-axis)).

| Record | What It Holds |
| --- | --- |
| [M5.42](m5_42_task_details.md), [M5.44](m5_44_task_details.md) | the unit charge relaxed at rest with the faces held is not a hedgehog of the long axis down to a point (with free faces at $`L_{1} = 0.3`$ no half turn is left in the box, M5.44, section 11): with $`L_{1} > 0`$ the long axis makes its half turn on one closed loop, and outside the loop it is the hedgehog. At δ = 0.3 the loop's radius is 4.10, 5.97, 7.67, 10.47 on half-boxes 6, 9, 12, 18 at $`L_{1} = 0.3`$ and 4.00, 5.47, 6.51, 7.93 at $`L_{1} = 0.1`$: the word of M5.44 was NEITHER, the growth slowing, "four boxes do not pick a law" |
| [M5.45](m5_45_task_details.md), [M5.46](m5_46_task_details.md) | at δ = 0.05 and $`L_{1} = 0.03`$ the loop's radius reads 3.293 on half-boxes 8 and 10 at spacing 0.5, and 3.316 on both at spacing 0.25; M5.45 read 3.10 to 3.14 on its own starts, beside the author's 3.13. Pulled apart with free faces, the unit relaxed back as one loop |
| M5.44 (sections 7 and 15), M5.45 | without the quadratic term, at δ = 0.3: a loop that reads 3.15, 3.29, 3.38 on half-boxes 6, 9, 12 at spacing 0.375, but moves with the spacing (3.15, 3.76, 3.80 on half-box 6), with only the first state converged, so the row carried no word. At δ = 0.05: no radius word; in M5.45 one small set of pierced plaquettes of 0.9 to 2.3 spacings with a different normal in each state, the state depending on its start, "a core the grid does not resolve". Of the 21 states without the quadratic term that M5.44 read, 8 had one loop and the rest 3 to 17 |

So, with the faces held and the quadratic term, the record holds a loop at every coefficient that was run, a growth with the box that slows as the coefficient falls, and one pair of boxes at the smallest coefficient, a quarter apart in size, on which the loop did not move. Without the quadratic term it holds reads that carried no word: at δ = 0.3 one converged state and a read that moved with the spacing, at δ = 0.05 a core under the grid that depended on its start. It does not say whether the loop has a radius of its own, with the quadratic term or without it: no ladder goes beyond that one pair. That is what part Q reads.

## TASK PLANNING (2026-12-25): the second part, Q, what holds the loop of a charge at rest

**Status of this plan.** Drafted on 2026-12-25 with the plan of parts T and N of [M5.65](m5_65_task_details.md), for one go with them. An independent AI agent tried to refute the draft and another checked its numbers and quotations; their findings are folded into the text below. The go waits for the post of the plan on the thread and the author's answer. The action, the names, the run budget, the parallel shape and the questions to the author are in that plan (its sections P1, P9 and P10) and are not repeated.

**Scope.** For the unit charge relaxed at rest on OpenWave's action: whether the loop on which the long axis makes its half turn keeps a radius of its own when the box grows, at four values of the coefficient of the quadratic gradient term and without that term, and how the three terms of the energy share it. Part Q answers one thing: whether the loop has a radius that does not follow the box, with the quadratic term and without it. It gives no word on which single term holds the loop beyond that comparison. Definition of done: the ladders below read by the rule of Q3, the controls of Q4 met or the words they guard withheld, and the table of Q3 printed.

### Q1. The rows

The instrument is the relaxation of M5.42, unchanged: L-BFGS-B over the six components from the seed of [`m5_42_eq42.py`](../scripts/m5_42_eq42.py) (the author's frame on the faces, the lengths brought to their mean inside a radius of about 1.2), J = 0, the faces held, the mirror-averaged stencil, stops at 1000, 3000 and 10 000 iterations (the cap), the labels SMOOTH and CONVERGED of M5.42. A new driver, `m5_78_q_run.py`, lists the rows.

| Ladder | δ | $`L_{1}`$ | Spacing | Half-Boxes Stored | Half-Boxes Run |
| --- | --- | --- | --- | --- | --- |
| QA | 0.05 | 0.03 | 0.5 | 8, 10 | 15, 22.5 (61 and 91 nodes per side) |
| QA, the finer spacing (a control, CQ5) | 0.05 | 0.03 | 0.25 | 8, 10 | 15 (121) |
| QB | 0.3 | 0.03 | 0.375 | none | 6, 9, 12, 18 (33, 49, 65, 97) |
| QB, the finer spacing (a control, CQ5) | 0.3 | 0.03 | 0.25 | none | 9 (73) |
| QC | 0.3 | 0.01 | 0.375 | none | 6, 9, 12, 18 |
| QC, the finer spacing (a control, CQ5) | 0.3 | 0.01 | 0.25 | none | 9 (73) |
| QD | 0.3 | 0.1 | 0.375 | 6, 9, 12, 18 | 27 (145) |
| QE | 0.3 | 0.3 | 0.375 | 6, 9, 12, 18 | 27 (145) |
| QZ, without the quadratic term | 0.3 | 0 | 0.375 | 6 (the one converged state) | 9, 12, 18, each from two starts; 6 from the second start |
| QZ, the finer spacing (a control, CQ5) | 0.3 | 0 | 0.25 | none | 6, 9 (49 and 73) |

The stored ends are those of M5.42 (δ = 0.3) and of M5.46 (the base states at δ = 0.05); they are read, not rerun. Every ladder is in the symmetric sector of M5.42, the one the mirror-averaged stencil reaches from the seed.

**The rows of QZ.** Without the quadratic term five of the six states of M5.42 at δ = 0.3, J = 0 and held faces stood unconverged at the cap, and at δ = 0.05 the state depended on its start (M5.45). So each row of QZ at spacing 0.375 runs from two starts, the seed (continued from the stored stop of M5.42 where one exists) and the end of the QB row of the same box, with a cap of 20 000 iterations. A row of QZ gives a radius to a word only when both starts end SMOOTH and CONVERGED with radii within 5 percent of each other.

### Q2. The reads

| Read | Definition |
| --- | --- |
| the loop | the reader of M5.44: the connected sets of pierced plaquettes of the long axis; for the loop its radius, its spread, its distance off its plane, and the radius by the second method (the smallest gap of the two larger lengths on 72 half planes) |
| the whole turn | the reader of M5.46 on the box surface and on the largest liftable cube that surrounds the loop |
| the terms | $`U_{2}, U_{4}, U_{V}`$ of the end, by the evaluator of M5.42, and beside them $`U_{2}`$, $`-U_{4}`$ and $`3 U_{V}`$, the rates at which the three terms change under a uniform dilation of the field: the curvature term gains from a larger state, the two others lose. In a box with held faces the three do not sum to zero, and the wall carries the rest; they are printed, without a word |
| the end | the labels of M5.42; a row that is not SMOOTH and CONVERGED gives no radius to a word |
| the largest change between neighbors, printed | for the rows of QZ, the largest change of an entry of M between two neighboring free nodes, beside that of the QB row of the same box. A plan-time probe on a straight line without the quadratic term found the field leaving its plateau by a jump of δ within one spacing ([M5.65, P4](m5_65_task_details.md#p4-part-t-what-is-stated-before-the-run-the-checks-and-the-words)); the print says whether a state of QZ carries such a jump |
| the resolution | a radius goes to a word only when its loop has 40 plaquettes or more and a radius of at least 4 spacings; M5.44 and M5.45 gave no radius word on cores of 0.9 to 2.3 spacings |

### Q3. The words, and what is stated before the run

The rule is that of M5.44 (its section 2, row 3), read on each ladder at its coarser spacing between its two largest boxes, where the box grows by a half. Asking the second method as well is an addition to that rule.

| Word | Rule |
| --- | --- |
| SATURATES | the radius changes by less than 5 percent, by the reader and by the second method |
| SCALES WITH THE BOX | the radius over the half-box changes by less than 5 percent, by both |
| NEITHER | anything else, with both changes printed |

Printed without a word: the radius and the three terms for every row; for the ladders that read SATURATES, the radius against $`L_{1}`$. No extrapolation in the box is made.

QZ reads the author's sentence directly. SATURATES on QZ would say that on OpenWave's action the curvature term and the potential of the lengths alone give the loop a radius of its own; a ladder of QZ without a word leaves the sentence open on OpenWave. Two things stand against a word on QZ before the run, and both are stated so that the rows are not read as more than they are: the states may not converge, and the stored pair of spacings on half-box 6 (3.15 against 3.76) already fails CQ5, so a word needs the finer state, once converged, to move by about a sixth. QZ is run for its prints, and a word would be news.

**Known before the run (not blind).** A probe of 2026-12-25 ([`m5_65_probe_loop.py`](../scripts/m5_65_probe_loop.py); [output](../data/m5_65_plan_probes.txt)) read the four stored base states of M5.46 with the two readers: one loop, radius 3.293 by both methods on half-boxes 8 and 10 at spacing 0.5, and 3.316 on both at spacing 0.25. Between the two boxes at spacing 0.5 the quadratic term rose from 10.70 to 14.11 while the curvature term went from 11.30 to 11.68 and the potential from 5.30 to 5.40. So QA starts from a pair that already agrees, over a box growth of a quarter; its rows at 15 and 22.5 are the test.

**The drafter's expectation, not scored.** Outside the loop the field is the hedgehog of the long axis, whose quadratic energy grows in proportion to the size of the box and whose curvature energy is largest near the center; a larger loop sheds both. The loop itself is a line, whose weight per length grows with the logarithm of its radius ([M5.65, P4](m5_65_task_details.md#p4-part-t-what-is-stated-before-the-run-the-checks-and-the-words)). Such a balance can sit at a radius that does not depend on the box; the argument is a sketch and leaves out how the three terms share it. If that picture is right, QA, QB and QC read SATURATES, the saturated radius is larger for a larger $`L_{1}`$, and QD and QE still read NEITHER at half-box 27; if QA reads NEITHER at half-boxes 15 and 22.5, the picture is wrong and the findings say so. Without the quadratic term the picture says nothing. The record's reads at δ = 0.3 change by 4 and 3 percent from box to box, which would read SATURATES if those states were ends, while at δ = 0.05 the core sits under the grid. The drafter expects QZ to end without a word for want of converged ends, and writes that down so that a word on QZ, either way, is read as news: SATURATES would stand against the paper's sentence that the curvature term and a potential of the lengths do not hold a charge at rest, on OpenWave's action and not on the chain's.

### Q4. Controls (three tries each; a control not met gives no word from what it guards)

| Control | Input | Met When | An Input On Which It Returns The Other Answer |
| --- | --- | --- | --- |
| CQ1, the relaxation | the base state of M5.46 on half-box 8 at spacing 0.5, relaxed again by the new driver | U within $`10^{-6}`$ of the stored 27.3009; one loop, radius within 0.01 of 3.293 | $`L_{1}`$ set to 0.1: both differ |
| CQ2, the loop reader | the manufactured loops of M5.44 at radii 3, 4.25 and 7 | one loop, the radius within half a spacing | a uniform field: no loop |
| CQ3, the rule | the stored ladder of M5.42 at $`L_{1} = 0.3`$, half-boxes 12 and 18 | NEITHER, +36 percent and −9 percent, as M5.44 recorded | the stored base states on half-boxes 8 and 10: under 5 percent by both methods |
| CQ4, the whole turn | every end | 1 on the largest liftable cube around the loop that stays two spacings inside the faces | the neutral ring of [M5.65, CN4](m5_65_task_details.md#p8-part-n-controls-three-tries-each): 0 |
| CQ5, the spacing | at spacings 0.5 and 0.25: QA at half-box 15. At 0.375 and 0.25: QB and QC at half-box 9, QZ at half-boxes 6 and 9 | the two radii of each pair within 3 percent of each other; the difference is printed beside every radius of the ladder as its resolution. Not met: that ladder gives prints and no word. QD and QE have no pair of their own: M5.44 read 4.097, 4.100 and 4.103 at three spacings on half-box 6 at their larger coefficient | the stored states without the quadratic term on half-box 6: 3.15 against 3.76, 19 percent |

### Q5. Blindspot pass, consumers, and what part Q does not do

| Risk | Guard |
| --- | --- |
| a radius that moves in steps of the grid read as constant | CQ5 asks two spacings to agree within 3 percent; the resolution rule of Q2; two methods on every loop |
| one valley taken for the minimum (M5.42, its two sectors) | every ladder is stated as the symmetric sector; the broken sector is not read |
| a state that depends on its start (M5.45, without the quadratic term) | two starts on every row of QZ at spacing 0.375, and a word only where they agree |
| a stop read as an end | only SMOOTH and CONVERGED ends give a radius to a word |
| the wall felt by the loop | the word is read only between the two largest boxes; the loop's distance to the faces is printed |
| a word that cannot fire | CQ3 shows NEITHER and the 5 percent branch on stored states |

**Consumers.** The author's question, and the statement of page 207 that nothing holds a charge at rest in the chain's action; the reading of the three minima of this task, which needs to know whether a charge at rest on this action has a size of its own. No cell of [`MODELS.md`](../../../../../MODELS.md) moves from part Q.

**Not in part Q.** A box beyond the largest row; the broken sector; the term $`g^{2} V \lvert \partial M \rvert^{2}`$ or a connection, which are not in OpenWave's action; any statement about the author's chain action.

**Research body.** The findings in `m5_78_q_findings.md`; the driver `m5_78_q_run.py` and a reader script; a summary JSON and plots under `data/` and `plots/`; the heavy fields local, with their regeneration commands.

## The author's answer of 2026-12-25 UTC, for part Q

The author answered the plan post on 2026-12-25 at 19:05 UTC ([discussioncomment-20743900](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20743900); [thread record](m5_32_convo.md); evidence, not resolution): "Yes, the charge axis is the long axis, for all three parts." The reading of part Q stands, and no row, read, word or control of part Q changes. The same post lists the question again, as the third of three runs: "The core of a charge at rest: which term of M5 holds it?" Part Q answers a part of it, as its scope states: whether the loop has a radius of its own with the quadratic term and without it, and no word on which single term holds the loop beyond that comparison.

[Amendment 1 of M5.65](m5_65_task_details.md#amendment-1-2026-12-25-utc-written-after-the-authors-answers-and-before-any-run) adds one print that reads the ends of the ladders QB and QZ of this part: the energy of the charge at rest beside the energy per length of a straight half-turn line of the long axis on the same potential, at δ = 0.3, without a word. It asks nothing new of part Q, whose rows already print the three terms of every end.
