# M5.78: the three minima of the census: a ring or not, the charge radius, the form factor

> Opened 2026-12-18 on the author's post of that day ([discussioncomment-20526159](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20526159); evidence, not resolution), the first of three items under "Where OpenWave could help most". Roadmap row: [`m5_roadmap.md`](../m5_roadmap.md). Thread record: [`m5_32_convo.md`](m5_32_convo.md).

**Status: a stub.** No plan was written when this document was opened; nothing runs before a plan, its audit and the user's go. Its place in the run order is the author's to name.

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

## Not in this task

The magnetic moment and the question of where a twist stops ([M5.79](m5_79_task_details.md)); the gates of the author's paper ([M5.80](m5_80_task_details.md)); any new minimization: the task reads states that exist or are regenerated from tracked scripts.
