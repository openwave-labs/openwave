# M12 background: what TorPhy has, what it lacks, and why the column exists

> **Purpose.** This is the gap map behind the M12 column: what Torus Physics brings
> to the platform, what it is missing, and what a column for it is for. It was
> written by the maintainers at scaffold time (2026-12-14) from the application
> thread ([discussion #790](https://github.com/openwave-labs/openwave/discussions/790))
> and the author's public repository. The author owns the science; corrections by
> pull request or discussion are welcome.
>
> **Scope.** This is the original onboarding evaluation. References to the pinned system and numbered canonical sections below refer to the [pre-v2 canonical](m12_theory_canonical_pre_v2.md). The [v2 canonical](m12_theory_canonical.md) governs future work.

## 1. What TorPhy is

Torus Physics (Lekcja modulo) is built around one object: a pair of complex phase
oscillations, $(z_1, z_2) \in \mathbb{C}^2$, read as a clock on the torus. The
application presented it as a framework with a reversible single-site update, a
Lean 4 library and a set of closed formulas for constants. Over three rounds on the
thread the column was narrowed to one closed field system that runs: the pair
placed on every site of a periodic three-dimensional lattice, coupled to its
neighbors through a dynamical $U(1)$ gauge field, first order in time, with a
total-density interaction. The author postulates the lattice, the dimension, the
coupling and the Maxwell term; deriving them from a single pair is open.

Among the columns, M12 is a field model like M4 to M7, but it opens one step
earlier: no particle is claimed on the pinned system yet (the author has no
derivation of one). It is tier 1, an action principle in phase-space form. The
specification of record is [`m12_theory_canonical_pre_v2.md`](m12_theory_canonical_pre_v2.md).

## 2. The gap map (what the M12 program must supply)

| Gap | The statement | What supplies it |
| --- | --- | --- |
| No particle claimed on the pin | The author has no derivation of a persistent particle on the pinned system | A configuration that stays localized, with finite size and excess energy, in free evolution, after perturbations and as the box grows (the author's criterion) |
| Charge is assigned | Both components carry one input coupling $q$; no unit of charge is derived | Open, by the author's statement |
| The postulates | The lattice, its dimension, the spatial coupling and the Maxwell term are postulated | Their derivation from a single pair, open |
| The electromagnetic rows rest on a supplied term | The Maxwell term is supplied (the author's statement) | A row computed on the pinned system still names it; the rule is [`m12_theory_canonical_pre_v2.md`](m12_theory_canonical_pre_v2.md) § 9 |
| No gravity on the pin | The pinned system has no gravitational sector; the exponential clock metric is declared outside it | Open |
| No prediction on the pin | None is filed on the pinned system. The application's numbers belong to formulas outside the candidate. The targets of its first check were measured before the formulas were written; its forward items are falsifiers of the objects outside the candidate | A forward number from the pinned system, filed before its run |

## 3. Evidence weight (the grading the column starts with)

| Layer | Weight | Why |
| --- | --- | --- |
| The pinned system | written in full, maintainer-checked as identities | Closed and self-consistent at fixed states (the canonical's § 3 table). Nothing was stepped in time at admission, so [M12.1](tasks/m12_1_task_details.md) ran blind; it closed 2026-12-15, with the author's number reproduced |
| The author's implementation | author-side, private | Not public at scaffold time and not read. M12.1 compared the written specification with it on one number, and they agree (2026-12-15) |
| The Lean library, the proof graph and the NumPy suite | author-side, not rebuilt here | The application reports 5,012 theorems across 99 modules with no `sorry`, checked by two independent proof checkers (the application). Not reproduced, and most of it concerns objects outside the candidate |
| The application's two checks | recomputed in the first-pass reply, outside the candidate | The arithmetic reproduces (§ 4); apart from $6\pi^5$, the other closed formulas of the application were not recomputed. That confirms the arithmetic, not the premises, and none of it is scored |
| The papers | the author's own publication | Recorded in [`../theory/_CITATIONS.md`](../theory/_CITATIONS.md) |

The practical rule for M12 tasks: **one row at a time, on the pinned system, with
the supplied pieces named.** The column's credibility starts with a particle on its
own process.

## 4. Onboarding evaluation of record (2026-12-11 to 2026-12-13)

The thread ran three rounds before the decision. Every number below was computed by
the maintainers with their own scripts, from formulas in the thread, with none of
the author's code run.

| Check | Result |
| --- | --- |
| Provenance | Author account and public repository real and active; the application is a complete STEP 2 briefing with fifteen fields, residuals and a forced-versus-ansatz split stated up front |
| Round 1: the application's two checks | Every number reproduces (table below). Both checks sit on closed formulas and a declared metric, so their rows would stay 🚧 after a certification |
| Round 1: the parameter count | The coupling is one observable against at least three choices (table below); the lepton ratios at phase 2/9 are the same numbers as M10's lepton register, counted there as a fit; $6\pi^5$ is a known numerical coincidence (Lenz, 1951) |
| Round 2: the named process against the code | The process named in the author's first answer (a lattice on $\mathbb{T}^d$ with $U(1)$ and $U(2)$ links and a Skyrme term) did not match the code at its pin `5d4d3d1`, which held a one-dimensional ring with fixed links and velocity Verlet, and no Skyrme force. The specification of record printed no time-evolution field equation |
| Round 3: the replacement | The author confirmed the reading, withdrew the description, documented the ring in Paper 0 § 5 (v2.6.0) and wrote out the pinned system in full. The maintainers checked it at fixed states ([`m12_theory_canonical_pre_v2.md`](m12_theory_canonical_pre_v2.md) § 3) |
| Tier | Tier 2 as filed (evolution equations); the equations are the Hamilton equations of one energy function. On 2026-12-13 the author adopted that function as the generator and wrote the action: tier 1 |
| Not checked | The author's private implementation; the Lean build and its theorem count; the NumPy suite; the papers beyond Paper 0 § 5; what the pinned system returns on any row |

**Round 1, the recompute.** Reference values: CODATA 2022.

| Quantity | The application | Recomputed |
| --- | --- | --- |
| $j$ at $m = 1/5$ | 148176/25 | 148176/25, exact |
| $\alpha_{\mathrm{geom}}^{-1}$ at $m = 1/5$ | 137.05015 | 137.050152 (+0.01033%) |
| $m_\mu / m_e$ at phase 2/9 | 206.770 | 206.770316 (+9.83 ppm) |
| $m_\tau / m_e$ at phase 2/9 | 3477.47 | 3477.4728 |
| $\sin^2\theta_{13}$ from $(2/9)/\sqrt{2}$ | 0.02449 | 0.024489 |
| $6\pi^5$ | 1836.1181 | 1836.118109 (−0.00188%) |
| Exponential metric, first post-Newtonian order | $\beta = \gamma = 1$ | $\beta = \gamma = 1$ |
| Critical impact parameter | $2eM$, +4.63% | $2eM$, +4.627% |

**Round 1, where the freedom sits in the coupling.** The denominator's form and
its two coefficients are chosen:

| Denominator | $\alpha_{\mathrm{geom}}^{-1}$ at $m = 1/5$ |
| --- | --- |
| $q/\sqrt{2}$ alone | 137.950945 |
| $q/\sqrt{2} + q^2/2$ | 136.604153 |
| $q/\sqrt{2} + q^2/3$ | 137.050152 |
| $q/\sqrt{2} + q^2/4$ | 137.274246 |

An exact match would need $q^2/2.9533$, and the value moves fast with $m$ (99.817
at $m = 1/4$, 175.859 at $m = 1/6$).

**The longitudinal frequency, for the record.** Linearizing the pinned equations
about the uniform state gives, for the longitudinal density mode that M12.1
excites, in continuous time,

```math
\omega^2 = \kappa^2 K^2 + 2 \lambda \bar\rho \kappa K + 2 \kappa q^2 \bar\rho , \qquad K = 2 - 2\cos k
```

confirmed against a numerical Jacobian of the written right-hand sides. It fixes
the leading digits of M12.1's number only: a second-order scheme at its step size
shifts the frequency far above the comparison's tolerance.

**Why admitted.** Admission asks whether the model hands the platform a closed
system that runs; cell status asks what has been derived. The pinned system is
written in full and closed, so the column opens. No row is derived on it, so every
cell opens at 🚧. In the words of the onboarding guide, "A decision is about
testability, not about whether anyone agrees with the physics."

## 5. Admission terms of record

From the admission reply
([discussioncomment-20368182](https://github.com/openwave-labs/openwave/discussions/790#discussioncomment-20368182)),
which follows the terms of the M10 admission with one addition (term 5 says
"public"):

| # | Term |
| --- | --- |
| 1 | **Your compute.** The runs, scripts and AI tokens behind every claim are the author's ([bring your own compute](../../../../ONBOARDING_MODELS.md#bring-your-own-compute-byoc)). The platform supplies the criteria, the scaffold and the review |
| 2 | **One pull request per concern,** from the author's fork with DCO sign-off, reviewed at maintainer pace |
| 3 | **The author owns the roadmap.** The author creates and orders the tasks on [`m12_roadmap.md`](m12_roadmap.md), and every script, data file and finding carries its task id |
| 4 | **Terms before runs.** A result that will claim a cell files its gates and inputs before the run |
| 5 | **The record stays with the author, in public.** The run record lives in the author's repository at a pinned public commit. The pull request brings the [method note](../../../../dev_docs/METHOD_NOTE.md) and a small script that regenerates the headline number. Nothing is imported in bulk. M12.1 needs no code from the author; a result pull request does need its code public |
| 6 | **One candidate at a time.** The column scores the pinned system. A changed equation, an added term or a different lattice is a new candidate, with its ancestry kept |
| 7 | **What admission means.** A column with every row at 🚧 and no cell earned |
