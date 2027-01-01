# M12 TorPhy (Torus Physics): Model Briefing

> **What M12 brings.** TorPhy v2 couples a unit quaternion texture to compact
> link clocks. The author proposes to test whether a localized texture persists
> and whether weak disturbances propagate as transverse electromagnetic waves.
> Both questions use one Hamiltonian on a periodic cubic lattice.
> The [original candidate](research/m12_theory_canonical_pre_v2.md) was admitted
> on 2026-12-13 in [discussion #790](https://github.com/openwave-labs/openwave/discussions/790).
> M12.1 and M12.2 apply only to that candidate.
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
| Lineage | As the application states it: the modular phase-clock decomposition $x = nT + r$, de Broglie phase clocks, Skyrme solitons, the Fock and Kustaanheimo-Stiefel Hopf projection, the Yilmaz and Watt-Misner exponential clock metric, the Koide and Brannen phase clock, Boyle and Turok's Weyl cancellation. The [pre-v2 model](research/m12_theory_canonical_pre_v2.md) coupled a complex doublet to a noncompact Maxwell field |
| Primary sources | [v2 specification](research/m12_theory_canonical.md), [public code and inputs](https://github.com/fiedorowiczsz-eng/torus-physics/tree/34a0142595295b6cef38762e62ab3faedf780d79/openwave/m12_v2) at [`openwave-m12-v2-freeze`](https://github.com/fiedorowiczsz-eng/torus-physics/tree/openwave-m12-v2-freeze). The [registry](theory/_CITATIONS.md) separates the original papers and thread from this candidate |
| In-repo | Headless only. [Original certification gate](research/tasks/m12_1_task_details.md) and [coupled-step comparison](research/tasks/m12_2_task_details.md) closed on the earlier system |
| Application | [discussion #790](https://github.com/openwave-labs/openwave/discussions/790); admission reply [discussioncomment-20368182](https://github.com/openwave-labs/openwave/discussions/790#discussioncomment-20368182); verbatim copy in [`research/archive/d790/`](research/archive/d790/_INDEX.md) |

## Model Profile (what it brings, short form)

| Attribute | M12 |
| --- | --- |
| Substrate | A periodic cubic lattice with unit spacing. Each dual site carries a unit quaternion and tangent momentum. Each oriented primal link carries a pair described by phase and electric coordinate |
| Vacuum / dynamics | Tier 1. Local phase-space action with a geometric coupling. The reference vacuum has uniform texture, zero momenta and flat links. See [§§ 2 to 5](research/m12_theory_canonical.md) for the chart, energies and step |
| Particle | The proposed particle is a localized unit-degree texture. It kept its core in free evolution on two boxes over two crossing times (M12.3). Larger boxes, longer times and species identification remain open |
| Charge | Gauss's law uses signed texture density with a fixed compensator. The charge scale $q$ is an input |
| Derrick escape | The quadratic and quartic costs compete. M12.3 ran a free evolution test under finite perturbations on two boxes; the cell states its limits |
| Clock | Link clocks are variables. A clock carried by a particle has yet to be demonstrated |
| EM | The oriented product of four link clocks gives the nonlinear face energy. The proposed weak-field limit and its assumptions are in [§§ 3 and 6](research/m12_theory_canonical.md) |
| Quantum | Classical dynamics. No quantum observables claimed |
| Gravity | None on the pinned system. The exponential clock metric of the author's papers is declared outside the candidate |
| Free parameters | $q=1/2$, $S=J=4$, $\alpha=1/16$, $m=3$, $\kappa=1$ in lattice units. [§§ 2 to 6](research/m12_theory_canonical.md) name the normalization, channel, inertia and coupling assumptions |
| Lab anchor | None on the pinned system |
| Formal artifacts | [Frozen C++17 source](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34a0142595295b6cef38762e62ab3faedf780d79/openwave/m12_v2/solver_v2.cpp) and [inventory](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34a0142595295b6cef38762e62ab3faedf780d79/openwave/m12_v2/SOURCE_SHA256SUMS). The original Lean library provides no in-platform validation of v2 |
| Next falsifier | Loss of a resolved localized core under free perturbation. For the wave target, a persistent gap or a missing transverse polarization |

## Decision-Relevant Attributes

| Attribute | M12 |
| --- | --- |
| The defining open problem | Does the proposed texture retain a finite localized core as the box grows? See [the v2 specification](research/m12_theory_canonical.md) § 6 |
| How a cell moves | A row's observable computed on the pinned system in-platform, with the supplied pieces named; a declared piece is recorded in the cell's text and earns no icon of its own ([`research/m12_theory_canonical.md`](research/m12_theory_canonical.md) § 9) |
| Predictions | One prospective outcome filed: M12.3, PASS ([note](research/findings/m12_3_method_note.md)). The [design log](https://github.com/fiedorowiczsz-eng/torus-physics/blob/34a0142595295b6cef38762e62ab3faedf780d79/openwave/m12_v2/m12_3_design_log.md) discloses earlier exploratory work |
| Outside the candidate | The application's two checks, the closed-form invariants, the exponential clock metric and the standalone potentials (the author's statements). Not scored; the numbers of the two checks were recomputed in the maintainers' first reply ([`research/m12_background.md`](research/m12_background.md) § 4) |

## Field Configuration of Particles

The proposed configuration and its topology are distinct questions from the identification of a physical particle.

| Particle | Configuration in TorPhy | Topological vortex? |
| --- | --- | --- |
| Unit texture | No species is identified. The proposed classical configuration is a map to $S^3$ of degree one, with a localized excess-energy core | Three-dimensional degree. No line vortex assumed |
| The application's picture | The closed winding loops of the application remain outside v2 | Separate proposal |

## Implementation Status

Historical certification below concerns the [archived system](research/m12_theory_canonical_pre_v2.md) alone. One `MODELS.md` cell is at ✅, particle stability, and the others are at 🚧. The per-row summaries are
in [`MODELS.md` § TorPhy (M12)](../../../MODELS.md#torphy-m12).

| Sector | Status |
| --- | --- |
| The pinned system | [TorPhy v2](research/m12_theory_canonical.md). Static inputs and author-side development checks are available. The six inputs of M12.3 were released by the author and run in one collection on 2026-12-31 |
| Particle stability | ✅ M12.3 closed 2027-01-01, author-run on 2026-12-31: after two 2% kicks on sides 18 and 24 the unit texture keeps a resolved core through two crossing times at both step sizes. The limits are in the cell. Note: [`research/findings/m12_3_method_note.md`](research/findings/m12_3_method_note.md), review: [`research/findings/m12_3_maintainer_review.md`](research/findings/m12_3_maintainer_review.md) |
| All other criteria rows | 🚧 No other row is addressed by a result on the pinned system |
| Certification gate | ✅ M12.1 closed 2026-12-15: two clean rooms, from the written specification alone, reproduce the author's frequency of a longitudinal density oscillation within $4.6 \times 10^{-11}$ against a tolerance of $10^{-9}$. It certifies the equations and the scheme on one preparation, so no cell moves. Note: [`research/findings/m12_1_method_note.md`](research/findings/m12_1_method_note.md) |

## Roadmap

| Task | What lands |
| --- | --- |
| M12.1 | Certification gate, closed 2026-12-15: a blind, maintainer-run recompute of the frequency of a small longitudinal density oscillation on a 32 by 8 by 8 lattice. The author's number agrees. It certified the written equations and scheme and moved no cell |
| M12.3 | Particle stability on TorPhy v2, closed 2027-01-01: an author-run, registered test of a kicked unit texture on two box sizes, verdict PASS. The maintainers computed the energy and charge maps and the scores again from the stored states. It moved the particle stability cell to ✅ |
| Later tasks | Created separately on the [roadmap](research/m12_roadmap.md). The author plans electromagnetic waves next, with the same source revision |
| Rendering | Not before a cell exists. Headless first |

## Help Wanted

| Contribution | What it would settle |
| --- | --- |
| Particle stability | Test core persistence after finite perturbations at fixed spacing as the volume grows |
| Wave propagation | Check both transverse polarizations and the weak-field equations after a separate registration |
| A second implementation of the stepping scheme | Check the v2 current and both reciprocal reactions. Keep all prospective starts reserved pending registration and release |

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
