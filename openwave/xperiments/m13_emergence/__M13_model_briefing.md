# M13 Emergence (Five-Stage Continuum Emergence EFT): Model Briefing

> **What M13 brings.** A continuum five-stage effective field theory program uniting a
> $`(4+1)`$D warped stereoma interface, emergent Wilson-line chiral solitons stabilized
> by induced Skyrme $E_4$ and 5D $U(2)$ Chern-Simons $\omega_\mu$ coupling, wall-realized
> 5D $\mathcal{N}=1$ BPS UV Lorentz protection, and two-face induced Hassan-Rosen
> tetrad gravity. Admitted on `v0.1.0` (discussion #815, 2026-12-21; Row 4 validated
> via [M13.2](research/findings/m13_2_maintainer_review.md) on 2026-12-23, and on `v0.2.1`
> via [M13.3](research/findings/m13_3_maintainer_review.md) the same day); active
> candidate pin updated to `v0.2.1` (`5f40992`, `P254`–`P283`) with full `v0.1.0`
> ancestry preserved.

[![Conceptual illustration by the author, AI-generated, not a simulation output: a dividing wall, a hedgehog soliton with a toroidal ring, and two coupled metric grids](research/images/m13_hero.jpg)](https://vantasner.io/journal/shared-eft-window/)

## Identity

| Field | Value |
| --- | --- |
| Model ID | M13 |
| Name | Five-Stage Continuum Emergence EFT, short name Emergence |
| Author | Dan Woods, Vantasner AG, Basel, Switzerland; sole author of the OpenWave column. The paper of record has a second author, `@CharlesScottBradley`, and credits two AI research assistants (the application and the paper) |
| Author contact | GitHub [@vantasnerdan](https://github.com/vantasnerdan), for author-gated questions (definitions, intent, which statement is the specification of record); routing convention in [`dev_docs/CROSS_MODEL_TESTING.md`](../../../dev_docs/CROSS_MODEL_TESTING.md) § 6 |
| Lineage | Domain-wall chiral fermions (Callan-Harvey 1985, Kaplan 1992), Sakharov induced gravity (1967), Adkins-Nappi massive-vector chiral solitons (1984), Sakai-Sugimoto 5D Yang-Mills/CS Wilson-line pions (2005), Hassan-Rosen and Hinterbichler-Rosen ghost-free bimetric/tetrad gravity (2012), Collins et al. (2004) UV Lorentz bounds, and magnetized-torus $T^2/\mathbb{Z}_2$ flavor zero modes (Cremades-Ibáñez-Marchesano 2004) |
| Primary sources | Active candidate pin: [vantasnerdan/emergence](https://github.com/vantasnerdan/emergence) at `v0.2.1` (`5f40992`), proposals `P254` to `P283`. Ancestry baseline (`v0.1.0`, `e627fb6`, `P254`–`P270`) and published paper of record: [Zenodo 25399376](https://zenodo.org/records/25399376); registry in [`theory/_CITATIONS.md`](theory/_CITATIONS.md) |
| In-repo | Headless only. Certification gate [`M13.1`](research/tasks/m13_1_task_details.md) and the free evolutions [`M13.2`](research/tasks/m13_2_task_details.md) and [`M13.3`](research/tasks/m13_3_task_details.md) are closed, the pair run [`M13.4`](research/tasks/m13_4_task_details.md) ended inconclusive on its numerics, its continuation on the five-dimensional action [`M13.4.1`](research/tasks/m13_4_1_task_details.md) moved Row 8 to ⚠️ with a registered verdict of inconclusive on numerics, and the wave run [`M13.7`](research/tasks/m13_7_task_details.md) passed its registered gates and moved Rows 29 and 30 to ⚠️, and the baryon and nuclei run [`M13.8`](research/tasks/m13_8_task_details.md) moved Rows 13, 14, 16 and 17 to ⚠️, with a registered pass on Rows 13 and 14 only, and left Row 1 at 🚧; `v0.2.1` tasks `M13.5`, `M13.6` and `M13.9` to `M13.12` are queued on [`research/m13_roadmap.md`](research/m13_roadmap.md) |
| Application | [discussion #815](https://github.com/openwave-labs/openwave/discussions/815); admission reply [discussioncomment-20598757](https://github.com/openwave-labs/openwave/discussions/815#discussioncomment-20598757); author answers [discussioncomment-20619585](https://github.com/openwave-labs/openwave/discussions/815#discussioncomment-20619585) and [discussioncomment-20652694](https://github.com/openwave-labs/openwave/discussions/815#discussioncomment-20652694); verbatim copy in [`research/archive/d815/`](research/archive/d815/_INDEX.md) |

## Model Profile (what it brings, short form — `v0.2.1`)

| Attribute | M13 (`v0.2.1`) |
| --- | --- |
| Substrate | Continuum fields on ONE bulk-NEC-exact UV-capped 6D Einstein $`\mathrm{AdS}_6`$ soliton 5D antipodal diameter probe ($`r_{\mathrm{UV}}/r_0 = 10`$, $a(s) = \cosh^{2/5}(5s/2)$, zero supplied dielectric $Z$, `P282`) hosting bulk $`U(2)\times U(1)_Y`$ gauge fields, chiral + vectorlike wall fermions, emergent 4D $`SU(2)`$ Wilson-line solitons ($`\pi + E_4 + \omega`$), and two-face induced tetrads $`(E_+, E_-)`$ |
| Vacuum / dynamics | Tier 1 actions per sector ([`research/m13_theory_canonical.md`](research/m13_theory_canonical.md) § 4); compatibility workspaces (`P276`–`P279`) explicitly separated from dynamical PDE/BVP derivations |
| Particle | $B = 1..4$ topological chiral solitons (baryons & light nuclei) stabilized by induced $E_4$ + 5D CS $\omega_\mu$; vectorlike 4D wall electron (calibrated input $m_e = 0.511\ \mathrm{MeV}$) + minimal anomaly-free 5-Weyl chiral set |
| Charge | Anomaly-free wall charges (including anomaly-forced fractional quark hypercharges `P279`) + topological baryon number $B \in \mathbb{Z}$ via $Q = B/2 + I_3$ |
| Derrick escape | Induced 5D YM Skyrme $E_4$ + 5D CS $\omega_\mu$ baryon repulsion (physical scale, `P282`); persistence validated in-platform on `P282` ([M13.3](research/findings/m13_3_maintainer_review.md)) and on `v0.1.0` toy Set A ([M13.2](research/findings/m13_2_maintainer_review.md)) |
| Clock | 2D axisymmetric non-rigid sub-pion rotating soliton branch ($`\Omega_h = 0.93505 < m_\pi = 1`$, `P271`), dynamically evolved in 3D on `v0.1.0` Set A (`collab/openwave-m13-5`, author-side; queued as `M13.6`) |
| EM | Massless Neumann 4D photon on the `P282` UV-capped 6D $`\mathrm{AdS}_6`$ probe ($`r_{\mathrm{UV}}/r_0 = 10`$, $a(s) = \cosh^{2/5}(5s/2)$, zero supplied dielectric $Z$; bulk slab gives $`0.9\%`$ of $1/e^2$, supplied positive face matching term $\Delta(1/e_4^2) = 10.8107$ gives $`99.1\%`$) |
| Quantum | 720° WZW spin-$`\frac{1}{2}`$ sign $(-1)^{N_c B}$ (`P277`), collective quantization + exact toroidal $\omega$ inertia (`P268`, `P281`), radial Hydrogen orbitals (`P276`) |
| Gravity | Two-face induced Hassan-Rosen / two-tetrad EFT (`P274` Attempt `0002`, $\chi = 6.80\times 10^{-6}$ at $\Lambda_-/\Lambda_+ = 1/420$), numerical geodesic deflection/Shapiro & shared $c_{\mathrm{dS}}=1$ zero-bare-$`\Lambda`$ self-acceleration (`P275`); non-perturbative fermion-to-tetrad measure remains open |
| Free parameters | Listed sector by sector in [`research/m13_theory_canonical.md`](research/m13_theory_canonical.md) § 6 (zero fitted baryon parameters beyond $N_c = 3$ and PDG $f_\pi, m_\pi, m_\rho$; 1 real modulus $T$ in `P281` B2 holdout) |
| Lab anchor | Anchored to PDG $(f_\pi = 92.4, m_\pi = 139.57, m_\rho = 775.26)\ \mathrm{MeV}$ (`P272`, `P280`–`P283`) |
| Formal artifacts | `18` Lean 4.37.1 modules (`686` checked theorem declarations, zero `sorry`), `30/30` reproducible Python/SymPy/SciPy oracles, plus archived RTX 3070 CuPy GPU scripts/receipts (`v0.2.1`, author-side) |
| Next falsifier | Documented minimal-YM truncation miss $\mathrm{KSRF\text{-}II} \ge 3/2$ vs measured $0.99$ (`P280`/`P282`), pion-only $g_A^2(\mu_S/\mu_V) = 0.06985$, plus the four `v0.1.0` falsifiers ([`m13_theory_canonical.md`](research/m13_theory_canonical.md) § 9) |

## Decision-Relevant Attributes

| Attribute | M13 (`v0.2.1`) |
| --- | --- |
| Defining progress since `v0.1.0` | Eliminated both opposite supplied dielectrics AND bulk NEC violation on ONE UV-capped 6D $`\mathrm{AdS}_6`$ probe (`P280`, `P282`), resolved all four `v0.1.0` Help Wanted items (`P271`–`P273`, `P276`), and produced genuine zero-fit/overconstrained predictions (`P280`–`P283`: $`m_{a_1}/m_\rho = 1.680`$, zero-fit minimally gauged $\mu_p/\mu_n = -1.443$ [`1.15%` vs PDG `-1.460`], PCAC–Noether $g_A = 0.821$, aligned `Q=(5,0,0,+)` $T^2/\mathbb{Z}_2$ overlap `diag = 0.999, 0.988, 0.989`) |
| How a cell moves | A row's observable computed on the column's own process in-platform, with supplied pieces and compatibility scope named ([`research/m13_theory_canonical.md`](research/m13_theory_canonical.md) § 8) |
| Remaining open frontiers | Anisotropic junction stress if `P282`'s passive UV cutoff is promoted to a gravitating 6D cap; minimal-YM KSRF-II miss ($1.50$ vs $0.99$) requiring higher-derivative/loop corrections; full 5D YM tower instanton stability; non-perturbative fermion-to-tetrad measure; dynamical flavor selection & nonzero $J_{\mathrm{CP}}$; 1-loop 3D soliton Casimir determinant |

## Field Configuration of Particles

Standing demand: state the field configuration of each particle, and whether it
uses topological vortices.

| Particle | Configuration in Emergence (`v0.2.1`) | Topological vortex? |
| --- | --- | --- |
| Baryons & light nuclei ($B = 1..4$) | $SU(2)$ Wilson-line solitons $U(x)$ stabilized by induced $E_4$ + 5D CS $\omega_0(x)$: hedgehog ($B=1$), oblate torus ($B=2$), tetrahedron ($B=3$), cube ($B=4$) | No vortex: $\pi_3(SU(2)) = \mathbb{Z}$ skyrmion/instanton texture |
| Wall chiral fermions & electron | Localized zero modes on the stereoma wall (`5` minimal chiral Weyl + vectorlike 4D electron with calibrated input $m_e = 0.511\ \mathrm{MeV}$) | No: bound by kink/stereoma mass profile |
| Photon & $\rho/a_1$ mesons | Massless Neumann zero mode ($\gamma$) and Dirichlet KK modes ($\rho, a_1, \dots$) of 5D YM on `P282`'s $a(s) = \cosh^{2/5}(5s/2)$ probe | No: transverse eigenmodes of the warped probe |

## Implementation Status

Registered column. One `MODELS.md` cell is currently at ✅ (Row 4, Particle stability,
validated on `v0.1.0` toy Set A via [M13.2](research/findings/m13_2_maintainer_review.md)
and on `v0.2.1` via [M13.3](research/findings/m13_3_maintainer_review.md));
Rows 29 and 30 are at ⚠️ on `v0.2.1` via `M13.7`, whose registered gates passed on waves of declared equations
([review](research/findings/m13_7_maintainer_review.md)); Row 8 is at ⚠️ on `v0.2.1` via `M13.4.1`, whose registered
verdict is inconclusive on numerics and whose revised suite returns the annihilation
([review](research/findings/m13_4_1_maintainer_review.md)), after `M13.4` ended inconclusive on its numerics
([review](research/findings/m13_4_maintainer_review.md)); Rows 13, 14, 16 and 17 are at ⚠️ on `v0.2.1` via `M13.8`, on classical
solitons of baryon number 1 to 4, with a registered pass on Rows 13 and 14 only
([review](research/findings/m13_8_maintainer_review.md)); all other rows remain at 🚧, and the other tasks of `M13.5`
to `M13.12` are pending. Nothing
below is an in-platform result except `M13.1`, `M13.2`, `M13.3`, `M13.4.1`, `M13.7` and `M13.8`.

| Sector | Status |
| --- | --- |
| Certification gate (`M13.1`) | ✅ Closed 2026-12-22 on `v0.1.0` ([note](research/findings/m13_1_method_note.md)); moves no cell |
| Soliton free evolution (`M13.2`) | ✅ Closed 2026-12-23 on `v0.1.0` toy Set A ([note](research/findings/m13_2_method_note.md), [review](research/findings/m13_2_maintainer_review.md)); Row 4 at ✅ on `v0.1.0` |
| `P282` soliton free evolution (`M13.3`) | ✅ Closed 2026-12-23 on `v0.2.1` ([note](research/findings/m13_3_method_note.md), [review](research/findings/m13_3_maintainer_review.md)); Row 4 at ✅ on `v0.2.1`, the registered verdict an audit conflict over one control |
| Pair annihilation, Lorentz boost, non-rigid clock (`M13.4`–`M13.6`) | 🚧 Prior author-side 3D GPU pilots on `v0.1.0` toy Set A (`collab/openwave-m13-3..5`), queued for prospective `P282` execution on [`research/m13_roadmap.md`](research/m13_roadmap.md); of these, `M13.4` has run (2026-12-24) and ended inconclusive on its numerics, and `M13.4.1` (2026-12-27) moved Row 8 to ⚠️ |
| Single-metric waves, zero-fit gauged baryons & nuclei (`M13.7`–`M13.8`) | 🚧 Author-side verified in `v0.2.1` (`P282`–`P283`, `P276`–`P277`, `P279`); `M13.7` has run (2026-12-24) and passed its registered gates, moving Rows 29 and 30 to ⚠️, and `M13.8` has run (2026-12-27), moving Rows 13, 14, 16 and 17 to ⚠️ and leaving Row 1 at 🚧 |
| Sector-split analytical & compatibility tasks (`M13.9`–`M13.12`) | 🚧 Author-side verified in `v0.2.1` (`P274`–`P279`, `P281`, `P283`), split by sector (gravity, EM/electron, flavor, strong/weak) |

## Roadmap

| Task | What lands |
| --- | --- |
| M13.1 (closed 2026-12-22) | Certification gate on `v0.1.0` static soliton |
| M13.2 (closed 2026-12-23) | Free evolution of `v0.1.0` toy Set A soliton (Row 4 $\to$ ✅ on `v0.1.0`) |
| M13.3 (closed 2026-12-23) | Standalone free evolution of `P282`'s $\pi + E_4 + \omega$ soliton (Row 4 at ✅ on `v0.2.1`) |
| M13.4–M13.8 (Track 1; `M13.4` run, inconclusive; `M13.4.1` run, Row 8 to ⚠️; `M13.7` run, gates passed, Rows 29 and 30 to ⚠️; `M13.8` run, Rows 13, 14, 16 and 17 to ⚠️; the rest queued) | Pre-registered dynamical 3D/4D PDE & zero-fit BVP tasks on `v0.2.1` (11 rows: Rows 1, 3, 8, 13–17, 21, 29–30) |
| M13.9–M13.12 (queued, Track 2) | Sector-split analytical & compatibility tasks covering the remaining 19 rows (Gravity, Electron/EM, Flavor, Strong/Weak) |

## Help Wanted

All four `v0.1.0` Help Wanted items (measured-ratio soliton, non-rigid rotating
clock, wall electron, and wall-realized supersymmetric regulator) now have
author-side solutions in `v0.2.1` (`P271`–`P273`, `P276`, `P280`–`P283`). Open
frontiers for independent contributors:

| Contribution | What it would settle |
| --- | --- |
| 1-loop 3D soliton Casimir determinant & dressed clock lifetime | Whether quantum loop shifts match the $`-30\%`$ to $`-40\%`$ soliton mass renormalization window |
| Full 5D YM tower + CS instanton evolution | Whether `P282`'s baryon core remains stabilized beyond the $\pi + E_4 + \omega$ truncation |
| Non-perturbative fermion-to-tetrad path-integral measure | Whether $S_{\mathrm{EH}}[E_\pm]$ emerges dynamically without supplied kinetic terms (`P270`/`P274`) |
| Dynamical flux/Higgs-mode selection & nonzero $J_{\mathrm{CP}}$ on $`T^2/\mathbb{Z}_2`$ | Whether a potential selects the flux triple and multi-Higgs dynamics yields $`J_{\mathrm{CP}} \ne 0`$ beyond `P283`'s single-Higgs $J_{\mathrm{CP}} = 0$ theorem (`P281` B2, `P283`) |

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
