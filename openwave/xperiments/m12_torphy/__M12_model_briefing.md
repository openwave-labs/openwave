# M12 TorPhy (Torus Physics): Model Briefing

> **What M12 brings.** A pair of complex phase oscillations, $(z_1, z_2)$, on every
> site of a periodic three-dimensional lattice, coupled to its neighbors through a
> dynamical $U(1)$ gauge field. The matter equation is first order in time, the
> link fields carry a lattice Maxwell term, and one energy function generates the
> whole evolution: an action principle in phase-space form. The lattice, the
> dimension, the coupling and the Maxwell term are postulated, and no particle is
> claimed on the pinned system yet. It was admitted with every criterion not yet
> tested in-platform (discussion #790, 2026-12-13). Model ID M12 was assigned in
> the maintainers' first reply on that thread (2026-12-11).
>
> **Hero image: placeholder.** Every model briefing opens with one. The author
> chooses the image and the link it opens, and adds it here by pull request.

## Identity

| Field | Value |
| --- | --- |
| Model ID | M12 |
| Name | Torus Physics (Lekcja modulo), short name TorPhy |
| Author | Szymon Fiedorowicz, independent researcher, sole author of the formalism, the Lean 4 library and the papers (the application) |
| Author contact | GitHub [@fiedorowiczsz-eng](https://github.com/fiedorowiczsz-eng), for author-gated questions (definitions, intent, which statement is the specification of record); routing convention in [`dev_docs/CROSS_MODEL_TESTING.md`](../../../dev_docs/CROSS_MODEL_TESTING.md) § 6 |
| Lineage | As the application states it: the modular phase-clock decomposition $x = nT + r$, de Broglie phase clocks, Skyrme solitons, the Fock and Kustaanheimo-Stiefel Hopf projection, the Yilmaz and Watt-Misner exponential clock metric, the Koide and Brannen phase clock, Boyle and Turok's Weyl cancellation. The pinned system itself is a gauged two-component lattice field of nonlinear Schrödinger type with a noncompact lattice Maxwell term in temporal gauge |
| Primary sources | The pinned system is the author's comment on the application thread, with the generator and the scope in the author's next comment ([`research/m12_theory_canonical.md`](research/m12_theory_canonical.md) § 1). Author repository [fiedorowiczsz-eng/torus-physics](https://github.com/fiedorowiczsz-eng/torus-physics), pinned at v2.6.0 (`7edbceb`) for the papers; registry in [`theory/_CITATIONS.md`](theory/_CITATIONS.md). The author's implementation of the pinned system is private |
| In-repo | Headless only. No launcher. The first task is the certification gate [`research/tasks/m12_1_task_details.md`](research/tasks/m12_1_task_details.md) |
| Application | [discussion #790](https://github.com/openwave-labs/openwave/discussions/790); admission reply [discussioncomment-20368182](https://github.com/openwave-labs/openwave/discussions/790#discussioncomment-20368182); verbatim copy in [`research/archive/d790/`](research/archive/d790/_INDEX.md) |

## Model Profile (what it brings, short form)

| Attribute | M12 |
| --- | --- |
| Substrate | A periodic three-dimensional lattice. Each site carries $z_r \in \mathbb{C}^2$; each link a real potential and a real electric field, in temporal gauge. A fixed neutralizing background enters Gauss's law. The lattice, its dimension, the spatial coupling and the Maxwell term are postulated |
| Vacuum / dynamics | Tier 1: an action in phase-space form, whose generator $H$ (electric and plaquette energy, covariant hopping, a total-density interaction $\frac{\lambda}{2}\rho^2$) gives first-order matter equations and the link equations. Gauss's law is imposed at the start and carried by the flow. No Skyrme term, no second link group, no drive, no relaxation |
| Particle | None claimed: the author has no derivation of a persistent particle on the pinned system. A candidate must stay localized, with finite size and excess energy, in free evolution, after perturbations and as the box grows |
| Charge | Assigned: one input coupling $q$, the same for both components, with the source $q(\rho - \bar\rho)$. No unit of charge is derived |
| Derrick escape | Not addressed: no localized state is claimed, and the pinned system has no Skyrme term |
| Clock | Not addressed: no particle state is claimed to carry one |
| EM | A dynamical $U(1)$ link field with a lattice Maxwell term. The Maxwell term is supplied (the author's statement) |
| Quantum | A deterministic evolution of complex amplitudes in units with $\hbar = 1$; no quantum observable is addressed on the pin |
| Gravity | None on the pinned system. The exponential clock metric of the author's papers is declared outside the candidate |
| Free parameters | $\kappa$, $\lambda$, $q$, plus the inputs of the author's ledger ([`research/m12_theory_canonical.md`](research/m12_theory_canonical.md) § 6) |
| Lab anchor | None on the pinned system |
| Formal artifacts | A Lean 4 library, a proof graph and a NumPy suite in the author's repository, none run in-platform; the implementation of the pinned system is private |
| Next falsifier | The author's, for the first physical targets: a gap that persists in the long-wavelength vacuum limit (against transverse electromagnetic propagation), and no stable 1/r range for a resolved source (against the electrostatic potential) |

## Decision-Relevant Attributes

| Attribute | M12 |
| --- | --- |
| The defining open problem | A particle on the pinned system: a configuration that meets the author's own criterion. None is claimed yet ([`research/m12_background.md`](research/m12_background.md) § 2) |
| How a cell moves | A row's observable computed on the pinned system in-platform, with the supplied pieces named; a declared piece is recorded in the cell's text and earns no icon of its own ([`research/m12_theory_canonical.md`](research/m12_theory_canonical.md) § 9) |
| Predictions | None filed on the pinned system. The constants in the application come from formulas the author places outside the candidate |
| Outside the candidate | The application's two checks, the closed-form invariants, the exponential clock metric and the standalone potentials (the author's statements). Not scored; the numbers of the two checks were recomputed in the maintainers' first reply ([`research/m12_background.md`](research/m12_background.md) § 4) |

## Field Configuration of Particles

Standing demand: state the field configuration of each particle, and whether it
uses topological vortices. On the pinned system no particle is claimed yet: the
author has no derivation of one.

| Particle | Configuration in TorPhy | Topological vortex? |
| --- | --- | --- |
| Any species, on the pinned system | None claimed. The author's criterion for a candidate: localized, finite size, excess energy, persistent in free evolution, under perturbation and as the box grows | Not claimed |
| The application's picture | Closed stationary winding loops held against collapse by a three-term Skyrme energy, with a smooth core. Outside the candidate: the pinned system has no Skyrme term | Not part of the pinned system |

## Implementation Status

Registered column. Every `MODELS.md` cell is at 🚧, and the per-row summaries are
in [`MODELS.md` § TorPhy (M12)](../../../MODELS.md#torphy-m12). Nothing below is an
in-platform result.

| Sector | Status |
| --- | --- |
| The pinned system | Written in full; checked by the maintainers as identities at fixed states (constraint, continuity, Hamilton form, gauge covariance, norm); stepped in time on one preparation by M12.1 |
| All criteria rows | 🚧 No row is addressed by a result on the pinned system |
| Certification gate | ✅ M12.1 closed 2026-12-15: two clean rooms, from the written specification alone, reproduce the author's frequency of a longitudinal density oscillation within $4.6 \times 10^{-11}$ against a tolerance of $10^{-9}$. It certifies the equations and the scheme on one preparation, so no cell moves. Note: [`research/findings/m12_1_method_note.md`](research/findings/m12_1_method_note.md) |

## Roadmap

| Task | What lands |
| --- | --- |
| M12.1 | Certification gate, closed 2026-12-15: a blind, maintainer-run recompute of the frequency of a small longitudinal density oscillation on a 32 by 8 by 8 lattice. The author's number agrees. It certified the written equations and scheme and moved no cell |
| Later tasks | Created and ordered by the author on [`research/m12_roadmap.md`](research/m12_roadmap.md). The author's stated order: the full three-dimensional coupling, then transverse electromagnetic propagation in vacuum and the electrostatic potential |
| Rendering | Not before a cell exists. Headless first |

## Help Wanted

| Contribution | What it would settle |
| --- | --- |
| A particle candidate on the pinned system | The column's defining open problem: a configuration tested against the author's criterion, on the column's own equations |
| The two first targets, run independently | Whether transverse waves propagate with no long-wavelength gap, and whether a resolved source has a stable 1/r range, read against the author's falsifiers |
| A second implementation of the stepping scheme | An independent check of the scheme beyond M12.1's one preparation, with the plaquette stages exercised |

Flow: [`ONBOARDING_MODELS.md`](../../../ONBOARDING_MODELS.md) STEP 3, then
[`CONTRIBUTING.md`](../../../CONTRIBUTING.md): fork, branch, pull request, DCO
sign-off (`git commit -s`).

## Rich Context for Deep Reader

Spec of record: [`research/m12_theory_canonical.md`](research/m12_theory_canonical.md).
Gap map and onboarding evaluation: [`research/m12_background.md`](research/m12_background.md).
Program: [`research/m12_roadmap.md`](research/m12_roadmap.md).
Agent front door: [`research/m12_agent_orientation.md`](research/m12_agent_orientation.md).
Cross-model reading map: [`research/m12_platform_pointers.md`](research/m12_platform_pointers.md).
Citations: [`theory/_CITATIONS.md`](theory/_CITATIONS.md).
Author-gated questions stay with the author.
