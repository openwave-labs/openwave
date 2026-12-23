# M13 Emergence (Five-Stage Continuum Emergence EFT): Model Briefing

> **What M13 brings.** An assembly of continuum effective field theories, sector by
> sector: a finite-thickness wall in $(4+1)$ dimensions that traps chiral fermions
> and a $U(1)$ gauge field, a topological soliton held up by a massive vector field,
> and a two-metric gravity sector whose actions are supplied. The author's question
> is whether the sectors stay consistent once they are coupled inside one infrared
> window. No output is yet a prediction of a measured value, and there is no
> electron yet. It was admitted with every criterion not yet tested in-platform
> (discussion #815, 2026-12-21).

[![Conceptual illustration by the author, AI-generated, not a simulation output: a dividing wall, a hedgehog soliton with a toroidal ring, and two coupled metric grids](research/images/m13_hero.jpg)](https://vantasner.io/journal/shared-eft-window/)

## Identity

| Field | Value |
| --- | --- |
| Model ID | M13 |
| Name | Five-Stage Continuum Emergence EFT, short name Emergence |
| Author | Dan Woods, Vantasner AG, Basel, Switzerland; sole author of the OpenWave column. The paper of record has a second author, `@CharlesScottBradley`, and credits two AI research assistants (the application and the paper) |
| Author contact | GitHub [@vantasnerdan](https://github.com/vantasnerdan), for author-gated questions (definitions, intent, which statement is the specification of record); routing convention in [`dev_docs/CROSS_MODEL_TESTING.md`](../../../dev_docs/CROSS_MODEL_TESTING.md) § 6 |
| Lineage | As the application states it: domain-wall chiral fermions (Callan-Harvey 1985, Kaplan 1992), Sakharov induced gravity (1967), Adkins-Nappi massive-vector chiral solitons (1984), Hassan-Rosen and Hinterbichler-Rosen ghost-free bimetric and tetrad gravity (2012), and the radiative Lorentz-invariance bounds of Collins et al. (2004) and Anber-Donoghue (2011) |
| Primary sources | The paper of record, [Zenodo 25399376](https://zenodo.org/records/25399376), and the author's repository [vantasnerdan/emergence](https://github.com/vantasnerdan/emergence) at `v0.1.0` (`e627fb6`), proposals `P254` to `P270`; registry in [`theory/_CITATIONS.md`](theory/_CITATIONS.md) |
| In-repo | Headless only. No launcher. The first task is the certification gate [`research/tasks/m13_1_task_details.md`](research/tasks/m13_1_task_details.md) |
| Application | [discussion #815](https://github.com/openwave-labs/openwave/discussions/815); admission reply [discussioncomment-20598757](https://github.com/openwave-labs/openwave/discussions/815#discussioncomment-20598757); the author's answers [discussioncomment-20619585](https://github.com/openwave-labs/openwave/discussions/815#discussioncomment-20619585) and [discussioncomment-20652694](https://github.com/openwave-labs/openwave/discussions/815#discussioncomment-20652694); verbatim copy in [`research/archive/d815/`](research/archive/d815/_INDEX.md) |

## Model Profile (what it brings, short form)

| Attribute | M13 |
| --- | --- |
| Substrate | Continuum fields, one set per sector: a scalar kink wall in $(4+1)$ dimensions with trapped chiral fermions and a localized $U(1)$ field; an $SU(2)$ chiral field $U(x)$ with a massive vector $\omega_\mu$; two metrics $(g, f)$ or two tetrads $(E_+, E_-)$ |
| Vacuum / dynamics | Tier 1, an action per sector, for the wall, the soliton and gravity (the author's claim). The ultraviolet module is split: tier 1 for its supersymmetric loop action, tier 2 for its running equations. The gravity actions are supplied ([`research/m13_theory_canonical.md`](research/m13_theory_canonical.md) § 4) |
| Particle | A $B = 1$ hedgehog soliton of the chiral field, stabilized by the massive vector; plus massless chiral fermions trapped on the wall. No electron |
| Charge | Chiral $U(1)$ charges, five of them at the least for an anomaly-free chiral set; the set $\lbrace 1, 5, -7, -8, 9 \rbrace$ is chosen. The soliton's baryon number is topological. The two are not joined: the soliton's electromagnetic charge is an open tension |
| Derrick escape | The repulsion of the massive vector field, sourced by the baryon density, against the gradient energy (the author's result at a toy parameter set; not run in-platform) |
| Clock | The rotor levels of the soliton, from rigid collective quantization at toy ratios (the author's result) |
| EM | A massless $U(1)$ mode of a five-dimensional Maxwell term with a wall-shaped dielectric profile. The profile is supplied |
| Quantum | Collective quantization of the soliton with half-integer spin, an established construction that the column builds on |
| Gravity | Two supplied actions: Hassan-Rosen bimetric gravity with matter on one metric, and two tetrads with their Einstein-Hilbert terms and a four-form potential |
| Free parameters | Listed sector by sector in the author's ledger ([`research/m13_theory_canonical.md`](research/m13_theory_canonical.md) § 6). The author claims neither "one input" nor "zero free parameters" |
| Lab anchor | None yet: no SI unit anchor |
| Formal artifacts | A Lean 4 library, 17 verification suites and the paper's source in the author's repository, none run in-platform |
| Next falsifier | The author lists four, with bounds ([`research/m13_theory_canonical.md`](research/m13_theory_canonical.md) § 9). The one on the column's own soliton: non-rigid, finite-rotation or loop corrections that push the $J = 3/2 \to 1/2$ rotor gap to the pion mass or above at the benchmark |

## Decision-Relevant Attributes

| Attribute | M13 |
| --- | --- |
| The defining open problem | The first prediction of a measured value ([`research/m13_background.md`](research/m13_background.md) § 2) |
| How a cell moves | A row's observable computed on the column's own process in-platform, with the supplied pieces named ([`research/m13_theory_canonical.md`](research/m13_theory_canonical.md) § 8) |
| Predictions | Structural and dimensionless statements only (the author's ledger). No particle mass and no coupling is predicted or fitted |
| Supplied, not produced | Both gravity actions, the soliton's four parameters, the wall potential and dielectric profile, the charge set, the supersymmetric regulator (the author's table) |

## Field Configuration of Particles

Standing demand: state the field configuration of each particle, and whether it
uses topological vortices.

| Particle | Configuration in Emergence | Topological vortex? |
| --- | --- | --- |
| The $B = 1$ soliton | $U = \exp(i F(r) \hat{\mathbf{r}} \cdot \boldsymbol{\tau})$ with $F(0) = \pi$ and $F(\infty) = 0$, and a vector field $\omega_0(r)$ sourced by the baryon density. It is a parent-model object at toy ratios; the application does not claim it as a proton or a neutron | No vortex: a point-like texture with winding in $\pi_3(SU(2)) = \mathbb{Z}$ |
| The wall fermions | Five massless chiral zero modes bound to the kink | No: they are bound by the kink's sign change |
| Electron | None in `v0.1.0`: the unbroken chiral $U(1)$ leaves all five fermions massless | Not claimed |

## Implementation Status

Registered column. One `MODELS.md` cell is at ✅, particle stability, and the others are
at 🚧; the per-row summaries are in
[`MODELS.md` § Emergence (M13)](../../../MODELS.md#emergence-m13). Nothing below is an
in-platform result, except the certification gate and the free evolution of M13.2.

| Sector | Status |
| --- | --- |
| Wall, chiral fermions, $U(1)$ | 🚧 Author-side. The charge sums were recomputed by the maintainers |
| The soliton in free evolution | ✅ [M13.2](research/findings/m13_2_method_note.md), author-run, recomputed by the maintainers ([review](research/findings/m13_2_maintainer_review.md)): it persists at the toy benchmark, and collapses without its vector field |
| Soliton statics and rotor | 🚧 Author-side. The margin of the pure-shear kernel and the rotor arithmetic were recomputed by the maintainers; the static soliton's boundary-value problem was solved in M13.1 |
| Gravity | 🚧 Author-side, on supplied actions |
| Ultraviolet Lorentz protection | 🚧 Author-side. A diagnostic module, not yet realized on the wall (the author's statement) |
| Certification gate | ✅ [M13.1](research/findings/m13_1_method_note.md): the static soliton at two parameter sets, recomputed in clean rooms, returns the author's seven values within the tolerances. It moves no cell |

## Roadmap

| Task | What lands |
| --- | --- |
| M13.1 (closed 2026-12-22) | Certification gate: a maintainer-run recompute in clean rooms of the soliton's energies, inertias and shear stiffness from the written equations. Certifies the equations against the author's numbers and moves no cell. The one maintainer-run task of the column |
| M13.2 (closed 2026-12-23) | The soliton in free evolution in three dimensions, run by the author. Particle stability moves to ✅ |
| Later tasks | Created and ordered by the author on [`research/m13_roadmap.md`](research/m13_roadmap.md), and run on the author's compute |
| Rendering | Not before a cell exists. Headless first |

## Help Wanted

| Contribution | What it would settle |
| --- | --- |
| The soliton at measured ratios | Whether the author's sub-threshold rotor line survives away from the toy parameter set |
| Non-rigid and finite-rotation corrections to the rotor | The fourth falsifier, on the column's own soliton |
| An electron: a vectorlike charged state on the wall | The largest gap in the column's particle rows |
| Wall dynamics that realize the supersymmetric regulator, or a fixed point with $\gamma_* \ge 0.5$ | Whether the ultraviolet protection belongs to the model or stays a diagnostic |

The author's own list is in the application; its first item was M13.1.

Flow: [`ONBOARDING_MODELS.md`](../../../ONBOARDING_MODELS.md) STEP 3, then
[`CONTRIBUTING.md`](../../../CONTRIBUTING.md): fork, branch, pull request, DCO
sign-off (`git commit -s`).

## Rich Context for Deep Reader

Spec of record: [`research/m13_theory_canonical.md`](research/m13_theory_canonical.md).
Gap map, onboarding evaluation and the author's FAQ: [`research/m13_background.md`](research/m13_background.md).
Program: [`research/m13_roadmap.md`](research/m13_roadmap.md).
Agent front door: [`research/m13_agent_orientation.md`](research/m13_agent_orientation.md).
Cross-model reading map: [`research/m13_platform_pointers.md`](research/m13_platform_pointers.md).
Citations: [`theory/_CITATIONS.md`](theory/_CITATIONS.md).
Author-gated questions stay with the author.
