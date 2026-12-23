# M13 / EMERGENCE (FIVE-STAGE CONTINUUM EMERGENCE EFT), ROADMAP

> Column roadmap. Index of work only; results live in the task documents. Live: [IN PROGRESS](#in-progress). Queued: [BACKLOG](#backlog). Closed: [DONE](#done). Reading rules: [§ CONVENTIONS](#conventions). The author creates and orders the tasks here.

## IN PROGRESS

| TaskID | Title | Description | Gated By |
| --- | --- | --- | --- |

## BACKLOG

> Queued `v0.2.1` matrix program: standalone Row 4 `P282` soliton free evolution (`M13.3`), Track 1 dynamical PDE & zero-fit BVP tasks (`M13.4`–`M13.8`), and Track 2 sector-split analytical/compatibility tasks (`M13.9`–`M13.12`). Each runs on author compute after task pre-registration.

| TaskID | Title | Description | Gated By |
| --- | --- | --- | --- |
| 🚧 M13.3 | Free-evolution persistence of P282 pi+E4+omega soliton | Track 1 (Row 4 on `v0.2.1`, queued first): standalone 3D free-evolution stability test of the pinned `P282` soliton ($\kappa_4 = 0.018927, g_\omega = 8.6884, m_V = 8.3903, m_\pi = 1.5105$) with zero-$`\omega`$ collapse control; decides Row 4 on `v0.2.1` ahead of `M13.4`–`M13.8` | `v0.2.1` pin PR + task pre-registration |
| 🚧 M13.4 | Pair annihilation vs. repulsive rebound (3D GPU) | Track 1 (Row 8): unconstrained 3D free evolution of $B=+1/-1$ annihilation versus $B=+1/+1$ rebound on the pinned `P282` action (prior pilot on `v0.1.0` toy Set A lives on `collab/openwave-m13-3`) | `M13.3` + task pre-registration |
| 🚧 M13.5 | Boosted Lorentz contraction and wall UV protection | Track 1 (Row 21): 3D boosted soliton Lorentz contraction and magnetic pinch controls on `P282` (prior Set A pilot on `collab/openwave-m13-4`) paired with `P273` Attempt `0002` 5D $\mathcal{N}=1$ BPS wall sequestering (prior pilot on `P272` slab) | `M13.3` + task pre-registration |
| 🚧 M13.6 | Non-rigid sub-pion rotating soliton branch | Track 1 (Row 3): `P271` 2D/3D seeded non-rigid rotating branch ($`\Omega_h = 0.93505 < m_\pi = 1`$, prior Set A pilot on `collab/openwave-m13-5`; rotating-branch benchmark, not self-starting $\omega = mc^2/\hbar$) extended to `P282` | `M13.3` + task pre-registration |
| 🚧 M13.7 | Single-metric NEC-exact Maxwell waves and pion Klein-Gordon | Track 1 (Rows 29–30): `P282` UV-capped 6D $`\mathrm{AdS}_6`$ probe ($`r_{\mathrm{UV}} = 10`$, interior NEC $= 0$, zero supplied dielectric; slab gives $`0.9\%`$ of $1/e^2$, face term $`99.1\%`$) Neumann photon and Dirichlet $\rho$ waves, plus 3D $S^3$ pion Klein-Gordon | `v0.2.1` pin PR + task pre-registration |
| 🚧 M13.8 | Zero-fit gauged baryons, split barrier, deuteron, and nuclei | Track 1 (Rows 1, 13–17): `P282`–`P283` zero-fit $B=1$ gauged currents ($\mu_p/\mu_n = -1.443$, $g_A = 0.821$, $\langle r_n^2\rangle = -0.248\ \mathrm{fm}^2$, $\Delta - N = 392.3\ \mathrm{MeV}$), 3D $B=2$ deuteron ($`+4.27\%`$, $Q_d = +0.046\ \mathrm{fm}^2$), plus `P282` reruns of `P277`/`P279` split barrier and $B=3,4$ nuclei | `M13.3` + task pre-registration |
| 🚧 M13.9 | Induced tetrad gravity, geodesic optics, DM proxy, cosmology | Track 2 (Rows 19, 26–28): `P274`–`P275` corrected face mixing $\chi = 6.80\times 10^{-6}$, numerical null-geodesic light deflection and Shapiro delay, geometric DM proxy, and shared $c_{\mathrm{dS}} = 1$ zero-bare-$`\Lambda`$ Hassan-Rosen self-acceleration (supplied gravity actions noted) | `v0.2.1` pin PR + task pre-registration |
| 🚧 M13.10 | Wall electron, EM couplings, Coulomb, and Hydrogen orbitals | Track 2 (Rows 2, 5, 6, 20, 23, 31): calibrated wall electron ($m_e = 0.511\ \mathrm{MeV}$ on `P272` slab), Gordon $g=2$, Belinfante $J=\hbar/2$, KK $1/r$ Coulomb (Row 20 face term $`99.1\%`$ on `P282`), running coupling, and radial Hydrogen orbitals (prior `P259` dielectric noted) | `v0.2.1` pin PR + task pre-registration |
| 🚧 M13.11 | Magnetized T2/Z2 flavor alignment, neutrinos, and PMNS | Track 2 (Rows 9–11): `P281`/`P283` discrete-choice $(4,5,-9)$ holdout and aligned $Q=(5,0,0,+)$ overlap (with 16-bundle search accounting and single-Higgs $J_{\mathrm{CP}} = 0$) plus `P278` smooth-overlap neutrino and 3-flavor PMNS ODE | `v0.2.1` pin PR + task pre-registration |
| 🚧 M13.12 | WZW spin-1/2, quarks, mesons, confinement, and weak decays | Track 2 (Rows 7, 12, 18, 22, 24–25): `P277`/`P279` 720° WZW sign $(-1)^{N_c B}$, $SU(3)$ GMO mesons, anomaly-forced fractional quarks, dual-superconductor flux-tube BVP ($\sigma = 0.950\ \mathrm{GeV/fm}$), and chiral $V-A$ muon/beta decay templates (compatibility scope labeled) | `v0.2.1` pin PR + task pre-registration |

## STATUS AT A GLANCE (2026-12-23)

| Question | Answer |
| --- | --- |
| Where is M13? | Admitted 2026-12-21 ([discussion #815](https://github.com/openwave-labs/openwave/discussions/815)). M13.1 closed 2026-12-22; M13.2 moved Row 4 (particle stability) to ✅ on 2026-12-23 on `v0.1.0`. Active candidate pin updated to `v0.2.1` (`5f40992`) with `M13.3`–`M13.12` queued |
| What is the pinned candidate? | [vantasnerdan/emergence](https://github.com/vantasnerdan/emergence) at `v0.2.1` (`5f40992`), proposals `P254`–`P283` (`18` Lean 4.37.1 modules / `686` theorems, `30/30` Python oracles), preserving `v0.1.0` (`e627fb6`, Zenodo 25399376) ancestry |
| What changed in `v0.2.1`? | Bulk-NEC-exact UV-capped 6D $\mathrm{AdS}_6$ probe unifies finite-norm photon and pion/meson/baryon tower (`P280`, `P282`); full gauged baryon currents (`P283`: minimally gauged $\mu_p/\mu_n = -1.443$, PCAC–Noether $g_A = 0.821$), aligned $T^2/\mathbb{Z}_2$ flavor (`P281`, `P283`), plus `P271`–`P279` |
| What is supplied? | Passive UV cutoff $r_{\mathrm{UV}}/r_0 = 10$ on vacuum 6D $`\mathrm{AdS}_6`$ probe, positive face EM kinetic matching input $`\Delta(1/e^2)=10.8107`$, PDG meson anchors $`(f_\pi, m_\pi, m_\rho)`$, HR/tetrad structure, BPS superpotential, and discrete $T^2/\mathbb{Z}_2$ flux selection ([canonical](m13_theory_canonical.md) § 4) |
| Who runs what? | Maintainers ran M13.1 (the one maintainer-run task). The author runs `M13.2`–`M13.12` on author compute and submits replayable notes/scripts; maintainers review and update `MODELS.md` at maintainer pace |

## CONVENTIONS

> Standing reading rules. Dated events live in [§ CHANGE-LOG](#change-log).

**Spec of record.** [`m13_theory_canonical.md`](m13_theory_canonical.md), pinned to [vantasnerdan/emergence](https://github.com/vantasnerdan/emergence) at `v0.2.1` (`5f409928a37a2bb99b100a798d293ae198895e66`), with `v0.1.0` (`e627fb68cca78b54fb0bf9f22cd6f3396c600804`) and the three archived application posts kept intact as ancestry. The column scores one pinned candidate at a time: a changed action or an added sector is a new candidate with its ancestry kept.

**Task IDs.** `M13.<n>`, allocated by whoever creates the row, in the same pull request ([`ROADMAP_STANDARDS.md`](../../../../dev_docs/ROADMAP_STANDARDS.md) § 6). Every script, data file and finding carries the id of a registered row.

**Mode of work.** Headless first. No launcher and no GUI until a cell exists.

**Standing rules.** Bring your own compute: after M13.1, every run is the author's or a contributor's ([`ONBOARDING_MODELS.md`](../../../../ONBOARDING_MODELS.md#bring-your-own-compute-byoc)). Terms before runs: a result that will claim a cell files its gates and inputs first. The run record stays in the author's repository at a pinned public commit; the pull request brings the method note ([`METHOD_NOTE.md`](../../../../dev_docs/METHOD_NOTE.md)) and a small script that regenerates the headline number. Adversarial audit on substantive claims ([`AI_HYGIENE.md`](../../../../AI_HYGIENE.md) § 1). One pull request per concern.

## DONE

| TaskID | Title | Description | Completed |
| --- | --- | --- | --- |
| ✅ [M13.1](tasks/m13_1_task_details.md) | Certification gate: the static B = 1 hedgehog of the Adkins-Nappi sector | Closed 2026-12-22 (`v0.1.0`). Clean rooms, working from the written equations alone, reproduce the author's seven values: energies and inertias within $3.1 \times 10^{-8}$ (tolerance $10^{-6}$), shear stiffness within $7.7 \times 10^{-8}$ (tolerance $10^{-4}$); no cell moves. Full record: [note](findings/m13_1_method_note.md) + [task](tasks/m13_1_task_details.md) | 2026-12-22 |
| ✅ [M13.2](tasks/m13_2_task_details.md) | Free-evolution persistence of the B = 1 Adkins-Nappi soliton | Closed 2026-12-23 (`v0.1.0` toy Set A). Primary G1–G5 pass on 3D free evolution (R2 $\max \lvert \Delta B \rvert / B_0 \le 8.3\times 10^{-4}$, box shift $`0.0023\%`$, C0 collapses at $t \approx 0.5$); G6 qualitative corroboration (logged deviations); maintainers recomputed gates and ran a second evolution; Row 4 moves to ✅. Record: [note](findings/m13_2_method_note.md) + [task](tasks/m13_2_task_details.md) + [review](findings/m13_2_maintainer_review.md) | 2026-12-23 |

## CHANGE-LOG

**COLUMN ADMITTED, ROADMAP STAGED AHEAD OF THE SCAFFOLD (2026-12-21).** The application on [discussion #815](https://github.com/openwave-labs/openwave/discussions/815) was admitted as M13 the day it opened, on `v0.1.0` of the author's repository. Every row opens at 🚧. M13.1 is registered as the certification gate, on the first of the two options the author offered, and it asks the author to confirm its system, outputs and tolerances, with a default if no answer arrives before the scaffold is merged. The scaffold, the `MODELS.md` column, the roster and the invitation are the platform task [T15](../../../../dev_docs/tasks/t15_task_details.md).

**SCAFFOLD BUILT, THE AUTHOR'S FOUR ANSWERS FOLDED IN (2026-12-22).** The author answered the admission reply's four questions on the thread ([discussioncomment-20619585](https://github.com/openwave-labs/openwave/discussions/815#discussioncomment-20619585)) and confirmed the admission terms: a table of each sector's own process, supplied terms and tier; the system, outputs and default tolerances of M13.1, with one correction to a reference field, recorded there in a dated amendment; the five answers of the FAQ; and the label "Emergence (M13)" with the folder `m13_emergence`. The scaffold of [T15](../../../../dev_docs/tasks/t15_task_details.md) brings the column's pages and its `MODELS.md` column, every row at 🚧. The points left for the author are in the [canonical](m13_theory_canonical.md) § 11.

**M13.1 CLOSED: THE CERTIFICATION GATE HOLDS (2026-12-22).** Three clean rooms solved the static soliton from the written equations, by two routes, and their returns and verdicts were merged ([#820](https://github.com/openwave-labs/openwave/pull/820)) before any value of the author was transcribed. The author's seven values at `v0.1.0` are then reproduced within the declared tolerances ([method note](findings/m13_1_method_note.md)). It certifies the written equations against the author's numbers, at two parameter sets, and moves no cell. The backlog is the author's from here.

**M13.2 PRE-REGISTERED: 3D FREE-EVOLUTION PERSISTENCE (2026-12-23).** Originally filed at `f9f8c50` ahead of execution, then amended (with the v1 R1 pilot disclosed in the deviations log) to revise gates G1 to G6, pin discretization/sponge parameters, and add core/global Gauss and `P268` magnetic-force checks for [M13.2](tasks/m13_2_task_details.md). Targets `MODELS.md` row 4 (Particle stability) on the pinned `v0.1.0` Adkins-Nappi action at disclosed toy Set A, executed on author compute and independently audited in a follow-up PR.

**M13.2 EXECUTED & AUDITED: FINITE-WINDOW BOUNDED PERSISTENCE AT TOY SET A (2026-12-23).** Official v2 3D GPU run (`vantasnerdan/emergence@40355bba`) passed all primary gates G1–G5 across R1/R2/R3 and C0, with gate metrics from all 556 recorded primary samples independently recomputed by Marvin; two independent audit solvers (3D geodesic Velocity-Verlet and $`(1+1)`$D radial to $T = 100$) provide qualitative corroboration with protocol deviations logged honestly (no § 5 verdict label literally fits because D2 reads $B(0) = 0.860$ on R1 before evolution). Submitted for maintainer review on row 4.

**ROW 4 MOVES TO ✅, THE COLUMN'S FIRST CELL (2026-12-23).** At the merge of [#827](https://github.com/openwave-labs/openwave/pull/827) the maintainers recomputed the gates from the raw samples and evolved the soliton by a second route, with a kick that has no mirror symmetry. It persists. The cell carries its caveats: a supplied action selected with Derrick stability as a criterion, toy parameters, a classical soliton claimed as neither electron nor nucleon. The [maintainer review](findings/m13_2_maintainer_review.md) has the numbers and the comparison with the other marked cells.

**CANDIDATE PIN ADVANCED TO `v0.2.1` & 31-ROW MATRIX PROGRAM QUEUED (2026-12-23).** Moves the column specification from `v0.1.0` (`e627fb6`, preserved as frozen ancestry for M13.1/M13.2) to `v0.2.1` (`5f40992`, proposals `P254`–`P283`, `18` Lean 4.37.1 modules / `686` theorems, `30/30` Python oracles). Adopts ONE canonical bulk-NEC-exact UV-capped 6D $`\mathrm{AdS}_6`$ 5D diameter-probe action (`P282`, zero supplied dielectric $`Z`$, induced Skyrme $`E_4`$ + 5D CS $`\omega_\mu`$), adds full gauged baryon currents and aligned $T^2/\mathbb{Z}_2$ flavor (`P283`), documents the minimal-YM KSRF-II miss (`1.50` vs `0.99`), lists wall Yukawa $g_Y$ in § 6, preserves Row 4's existing `v0.1.0` scope without touching `MODELS.md`, queues standalone `P282` Row 4 free evolution first (`M13.3`), and queues Track 1 (`M13.4`–`M13.8`, 11 rows) alongside sector-split Track 2 (`M13.9`–`M13.12`, 19 rows).

**THE PIN MERGED, WITH MAINTAINER EDITS (2026-12-23).** At the merge of [#829](https://github.com/openwave-labs/openwave/pull/829) the maintainers kept the `v0.1.0` canonical page word for word ([ancestry page](m13_theory_canonical_v0_1_0.md)), restored the scoring rules of § 8 and the author's agreement on supplied gravity actions in § 4 of the [canonical](m13_theory_canonical.md), and updated the pin in `MODELS.md`. No icon moves: a new pin moves none by itself, up or down, and row 4 stays validated with its scope, `v0.1.0`. M13.3 decides that row for `v0.2.1`, in either direction.
