# M5.78: the three minima of the census: a ring or not, the charge radius, the form factor

> Opened 2026-12-18 on the author's post of that day ([discussioncomment-20526159](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20526159); evidence, not resolution), the first of three items under "Where OpenWave could help most". Roadmap row: [`m5_roadmap.md`](../m5_roadmap.md). Thread record: [`m5_32_convo.md`](m5_32_convo.md).

**Status: a stub; since 2026-12-20 it holds two parts, the Coulomb target that the author placed ahead on 2026-12-19 and the reading of the three minima (the section of that date).** No plan was written when this document was opened; nothing runs before a plan, its audit and the user's go. Its place in the run order is the author's to name.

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
