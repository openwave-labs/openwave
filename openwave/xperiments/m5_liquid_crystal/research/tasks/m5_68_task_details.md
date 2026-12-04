# M5.68: three charge-one cores in one exterior, and the tension of a ½ line against the box

> Opened 2026-12-04 from the author's post of that day on discussion #186 ([discussioncomment-20146061](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20146061), 20:27 UTC; [thread record](m5_32_convo.md); archived verbatim in [`../archive/d186/`](../archive/d186/_INDEX.md)). Roadmap row: [M5 roadmap](../m5_roadmap.md).

**Status: a staged plan, audited in a fresh context over four passes with every finding folded; the last, small fold was not verified again; nothing run** (the plan is the section TASK PLANNING below; nothing runs before the user's go). The sections up to the plan were written when this document was opened as a stub. The post releases capstone 5.4 and cites [doi:10.5281/zenodo.23994958](https://doi.org/10.5281/zenodo.23994958) for all versions; the record of this version on that repository is [24844801](https://doi.org/10.5281/zenodo.24844801). Its first volume and its sources archive were read the same day at the passages on the lepton search (the change log of the volume, the results note and the replay notes of the archive); none of the archive's code was run and nothing of it was recomputed on OpenWave. The author's statements below are evidence, not resolution.

## What the post states

| Item | The Author's Words | Bearing On The Record |
| --- | --- | --- |
| The census | "With one common A wall, your T1 model relaxes the B and C seeds onto A at δ = 0.3, 0.1 and 0.03. The census's three minima were three exteriors, not three cores." | the census of [M5.21.2](m5_21_2_task_details.md) and [M5.21.2b](m5_21_2b_task_details.md) pinned each seed's shell at that seed's own far field ([`m5_21_2_census.md`](../findings/m5_21_2_census.md): "each shell holds its OWN far field"), so its three states shared a spectrum and not an exterior. The author's control with one wall was not run on OpenWave |
| Two constraints | "No pointwise potential V(M) can tell which eigenvalue is radial"; "A radial line in the middle slot has degree 0 on any sphere where it stays simple" | statements of geometry, not checked here |
| A triplet | an action of "the 2108 quartic + K_λ(∂λ)² (eigenvalue gradients only) + a spectral pin: three couplings, no radial term" that "holds three distinct minima on one A wall, each Hessian-certified on 14³, 18³ and 24³" at δ = 0.03; "the energies are 1 : 1.04 : 1.06, not a hierarchy"; "one splitting still moves on refinement"; "there is no minimum at δ = 0.3" | the author's computation; the archive's results note adds that convergence of both splittings is not established |
| The box | "For δ > 0, every charged sphere carries at least four zeros of the complementary pair, so the ½ lines reach infinity. Their tension is at least (π/3)√(κH)·δ³."; "At δ = 0.03 the absolute energies depend on the box." | the bound and the crossover radii of the post were not found in the volume or the archive by a text search; they rest on the post |

## The two asks

"What would help most from OpenWave (your boxes are larger than ours). Either one of these":

| Ask | The Author's Words | First Reading |
| --- | --- | --- |
| a | "the ½-line energy per unit length against box radius, at δ = 0.03 and 0.01 (frozen block first, then all ten components)" | a straight line is uniform along its axis, so the read is a problem in two dimensions; not sized when this document was opened (the plan sizes it against the compute budget of the [roadmap's conventions](../m5_roadmap.md#conventions)) |
| b | "the item-3 triplet in a larger box at δ = 0.01. Do the three minima and their splittings survive?" | three dimensions, ten components, a larger box and a finer grid at once, with a Hessian on each state; not sized when this document was opened |

The author's expectation, "registered before any such run": "the triplet persists at δ = 0.01. The minima appeared only as δ fell: none at 0.3, one at 0.1, three at 0.03."

## What is on record on OpenWave

| Record | What It Holds | What It Does Not |
| --- | --- | --- |
| [M5.32](m5_32_task_details.md), R25-1 | the straight half-turn line of the pair (δ, 0) on a slab uniform along the line, a 4 × 4 field in its static sector, on the certified action of that task (the commutator quartic with a potential on the trace moments), at δ = 0.01, 0.03, 0.1 and 0.3: the tension sits at 0.98 to 1.00 of a slaved Bogomolny value and scales as $\delta^4$; boxes of side 48, 72 and 96 agree to five digits at δ = 0.3 and 0.03 | the author's action: an ordered pin on the eigenvalues gives a bound in $\delta^3$, and an eigenvalue-gradient term is absent there |
| M5.32, R26-2 | δ down to 0.001; the smooth block line was a saddle of the lattice energy inside the block sector and out of it; under a preconditioned descent rows fell below the bound into textures with walls of the pair, still falling at their caps; the record's conclusion: "the action as written has no tension floor for a half-line" | a minimum, in the block or with ten components |
| M5.32, R25-2 | a centered charge on boxes of side 48 to 96 against twice the half-line tension: four of five rows were still falling at their caps | a read of the slope |
| [M5.53](m5_53_task_details.md) | the author's earlier ask of the tension of a straight ½ line, in the action and box of a pinned ladder; on hold | a run |

## What a plan has to settle

1. **A control first: the census on one wall.** The B and C seeds of M5.21.2b on the A wall, on the instrument of that task, at δ = 0.3, 0.1 and 0.03. It tests the author's statement on OpenWave's own code, and the status of the lepton rows of the scorecard is read again after it.
2. **The action of ask (a).** The author's item 3 as the archive's note states it (the commutator quartic, an ordered pin of height H on the eigenvalues, an eigenvalue-gradient term with $K_\lambda / \sqrt{\kappa H} = \sqrt{10}$, at g = 3), or OpenWave's certified action, or both; put to the author with a default. A term in the eigenvalue gradients exists in [`m5_32_r14_terms.py`](../scripts/m5_32_r14_terms.py); the one descent on record under an action that held it (M5.32, R14-B2, with other terms) ran away.
3. **"Frozen block" and "box radius".** The plan's reading (the pair (δ, 0) moving with the other entries at their vacuum values; the radius of the cross-section with the line's far field held on the wall), put to the author.
4. **A closed form, and whether a minimum exists.** In the frozen block the Bogomolny argument of M5.32 R25-0 is expected to carry over to an ordered pin; the plan derives it, or says why not, and uses it as the control of the lattice rows. R26-2 found no tension floor on the certified action, so the plan tests whether the line is a minimum on the author's action (a Hessian read, and a descent that can reach wall textures) before any tension is read.
5. **The grid.** On the author's action the core of the line shrinks with δ (on the certified action of M5.32 it did not); the plan gives the core in spacings at δ = 0.03 and 0.01, a grid that holds it out to the radii asked, and what "against box radius" can show when the tension is the core's.
6. **All ten components.** On OpenWave's record the time-space modes of the certified action are negative semidefinite (M5.32, R25-0), the time-mixing curvatures of the static electron read negative under a lift of the T1 potential ([M5.21.3](m5_21_3_task_details.md)), and the rows of R25-1 moved the static entries only; the plan says which components move and under what term they are held.
7. **Ask (b).** Sized against the compute budget after ask (a); if it does not fit it is filed with the open rows, as [M5.67](m5_67_task_details.md) was.

## TASK PLANNING (2026-12-04; staged: the words are frozen before any run)

> The plan of the two parts taken from the author's post: part 0, the census on one wall, and part a, the straight ½ line on two actions. Part b is sized, not planned. Nothing here ran on a row's object; the plan-time reads were one-dimensional solves and evaluations on synthetic fields (§ 11). Our post of the same day ([discussioncomment-20146657](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20146657)) states the defaults the plan runs on.

**Audit (2026-12-04).** The plan was audited in a fresh context: 1 blocker, 8 major findings and minor ones (the reference of the symmetry test, the flat directions of the stages, the reference of the block test, the radial resolution rule and its reruns, the floors, the low-energy case and the graft radii of part 0, the core classes of the lattice rows, a threshold's basis, quotations, citations and sizes). All were folded. The same auditor verified the folds and found 1 new blocker (the control of the flat directions could not be met), 3 new major findings (one-sided words, a word that claimed one basin, an ambiguous projection) and minor ones; all were folded in a second fold. A check of the second fold left 1 major finding (the twist's test in control C15 rested on one profile) and minor ones (the basis of the residual-amplitude rules, a profile-dependent cell, the units of a part 0 test, this status); all were folded in a third fold, which the same auditor confirmed (the twist test met by correct code with a margin and failed by its named input). That confirmation left one major finding, a Hessian label that opened the tension gate without a converged reader (test 4a), and one minor one (the unnamed profile of the core mode in C15); both were folded by the maintainers and not verified again. The sections below are the plan after these folds.

### 1. Scope, what the plan-time reads changed, limits, done, gating

| Part | What Runs | Instrument |
| --- | --- | --- |
| 0 | the B and C seeds of the census grafted inside one A wall, at δ = 0.3, 0.1, 0.03, on the term sets T1 and T2, at graft radii 7 and 19 and in a larger box at δ = 0.3 | the instrument of [M5.21.2b](m5_21_2b_task_details.md), unchanged, Dirichlet weight ε = 0 (§ 3) |
| a, stage a1 | the frozen block (only the pair $(\delta, 0)$ moves), actions (i) and (ii), δ = 0.03 and 0.01 | the radial and polar instrument IR; the lattice instrument IC on action (i) (§ 4) |
| a, stage a2 | the seven static components free (the time-space entries held at zero) | IR on both actions; IC on action (i) |
| a, stage a3 | all ten components | IR and IC on action (i) only; on action (ii) NOT RUN (§ 4.1) |
| b | the author's triplet at δ = 0.01 in a larger box | sized in § 10, not planned |

**What the plan-time reads changed** (each in § 4.2 or § 11):

| # | Read | Consequence For The Plan |
| --- | --- | --- |
| 1 | The author's quartic is $\kappa \sum_{i \lt j} \lVert [\partial_i M, \partial_j M] \rVert_F^2$: the first volume states that a hedgehog stores $8 \pi \kappa \Delta^4 / r$ outside $r$, and the density of the unit-gap uniaxial hedgehog times $r^4$ read 2.0000 at three random points | OpenWave's curvature density $u = 4 \sum_{i \lt j} \lVert [\partial_i M, \partial_j M] \rVert^2$ is the author's term at κ = 4; the author's κ = 1 is a quarter of OpenWave's quartic |
| 2 | In the frozen block the author's bound $(\pi/3) \sqrt{\kappa H} \ \delta^3$ is the Bogomolny bound of action (i) for a line continuous on its axis, exact; the one-dimensional solve at $K_\lambda = 0$ meets it to $10^{-5}$ | the bound is a control of the rows, not a claim to test |
| 3 | The field with the pair's gap held at δ everywhere and its angle turning by π around the axis has zero energy density at every radius on both actions | over fields allowed to be discontinuous on the axis the infimum of the tension is 0 at every stage: the tension is a property of the class continuous at the axis, and a lattice does not impose that class |
| 4 | At $K_\lambda / \sqrt{\kappa H} = \sqrt{10}$ the eigenvalue-gradient term carries 84 and 87 percent of the tension, which is 43 and 110 times the bound at δ = 0.03 and 0.01 | the bound is far from the tension; the term is the one to control first |
| 5 | The profile spans three decades: the gap reaches a tenth of its vacuum value at $2 \times 10^{-3}$ and $8 \times 10^{-4}$, half at 0.066 and 0.035, nine tenths at 1.2 and 1.0 (units $(\kappa/H)^{1/4}$) | no uniform two-dimensional grid holds the core and the exterior at once: the continuum is read on a logarithmic radial grid (IR), the lattice question on uniform grids of a small disk (IC) |
| 6 | The unmelted line (gap held at its vacuum value at every node) costs $2.15 \ \kappa \delta^4 / h^2$ per unit length on OpenWave's symmetrized stencil; against the smooth profile evaluated on the same grid it is lower for $h$ above about 0.045 (δ = 0.03) and 0.016 (δ = 0.01) | on a coarse lattice the lowest line is expected to be a lattice core; the lattice rows bracket the spacing where that changes |
| 7 | In the symmetric sector of the straight line the static and the ten-component stages of action (i) equal the frozen block, and the static stage of action (ii) is the three-slot slaved value of [M5.32](m5_32_task_details.md) R25-1 | the stages differ only through directions that break the symmetry: the polar Hessian and the lattice rows read them |
| 8 | Each stage of action (i) has directions flat at second order (§ 4.1): a radial twist of the pair's angle at every stage, and at stage a3 any rotation in the plane of the time and director axes (zero in the continuum; on the lattice the rotation costs at sixth order and the bare entry at fourth, measured at plan time on a synthetic field) | kicks stay off the flat directions, the measures of symmetry and of leaving the block are blind to them, and the references are the same instrument's own constrained minima (§ 4.4) |

**Limits.** The run gives, per action, stage and δ: the energy per unit length of the straight line continuous at its axis against the radius of the held wall, whether that line is a minimum among continuous perturbations of its cross-section (the polar Hessian), and, on action (i), which line is lowest on uniform lattices of a ladder of spacings. It cannot give a tension floor over all finite-energy fields (there is none, row 3); it says nothing of perturbations that vary along the line (the cross-section is uniform in $z$); its lattice numbers belong to OpenWave's stencil, not to the author's affine elements; nothing in it is a statement on physical δ.

**Definition of done.** Every row of § 9 ended with a word or CUT; every control of § 5 met or recorded as failed with its consequence; the tables of § 4.4 and § 3.4 filled; the doc checker clean on every touched file.

**Gating.** This plan's audit in a fresh context, the folds, then the user's go. No prediction of the author is scored (§ 6).

### 2. The actions and the instruments

**Action (i), the author's** (as the results note of the capstone states it; κ = H = 1, $K_\lambda = \sqrt{10}$, g = 3; the normalization of $K_\lambda$ is question 6 of § 7), per unit length of a line uniform in $z$:

```math
E_{\mathrm{i}} = \int \mathrm{d}^2 x \left[ \kappa \sum_{i \lt j} \lVert [\partial_i M, \partial_j M] \rVert_F^2 + K_\lambda \sum_a \lvert \nabla \lambda_{(a)}(M) \rvert^2 + H \sum_a \left( \lambda_{(a)}(M) - d_{(a)} \right)^2 \right] , \qquad d = (0, \delta, 1, g) \qquad (1)
```

$M$ is a real symmetric 4 × 4 field with the positive Frobenius norm, $\lambda_{(a)}$ its eigenvalues in increasing order. Every term is nonnegative, so (1) is bounded below with all ten components free.

**Action (ii), OpenWave's certified static action** of M5.32 (R25-0), $N = M \eta$, $\eta = \mathrm{diag}(-1, 1, 1, 1)$, vacuum $\mathrm{diag}(8, 1, \delta, 0)$, $w = 25 W_1$ (the rows of record of R26-2):

```math
E_{\mathrm{ii}} = \int \mathrm{d}^2 x \left[ 4 \langle F_{xy}, F_{xy} \rangle_\eta + w \sum_{p=1}^{4} \left( \mathrm{tr} N^p - C_p \right)^2 \right] , \qquad F_{xy} = A_x \eta A_y - A_y \eta A_x , \qquad A_i = \partial_i M \qquad (2)
```

**The frozen block of action (i).** With the pair block $P = s I_2 + b \left( \cos 2\theta \ \sigma_z + \sin 2\theta \ \sigma_x \right)$ ($b$ half the pair's gap, $\theta$ its eigen-angle) and every other entry at its vacuum value, the eigenvalues of the pair are $s \pm b$ and the density of (1) is, exactly,

```math
e_{\mathrm{i}} = 32 \kappa b^2 \left( \partial_x b \ \partial_y \theta - \partial_y b \ \partial_x \theta \right)^2 + 2 K_\lambda \left( \lvert \nabla s \rvert^2 + \lvert \nabla b \rvert^2 \right) + 2H \left( s - \tfrac{\delta}{2} \right)^2 + 2H \left( b - \tfrac{\delta}{2} \right)^2 \qquad (3)
```

so the pair mean decouples ($s = \delta/2$) and the angle enters only through the quartic. On the straight line, $\theta = \varphi / 2$, $b = b(\rho)$, $b_0 = \delta / 2$:

```math
T = 2\pi \int_0^R \rho \ \mathrm{d}\rho \left[ 8 \kappa \left( \frac{b b'}{\rho} \right)^2 + 2 K_\lambda b'^2 + 2H (b - b_0)^2 \right] \ \ge \ 16 \pi \sqrt{\kappa H} \int_0^{b_0} b (b_0 - b) \ \mathrm{d}b = \frac{\pi}{3} \sqrt{\kappa H} \ \delta^3 \qquad (4)
```

for $b(0) = 0$ and $b(R) = b_0$ (the quartic and the pin complete a square; the $K_\lambda$ term only adds). At $K_\lambda = 0$ equality holds on $-b - b_0 \ln (1 - b/b_0) = \tfrac{1}{4} \sqrt{H/\kappa} \ \rho^2$, whose half-gap radius is $\rho_{1/2}^2 = 2 \delta (\ln 2 - \tfrac{1}{2}) \sqrt{\kappa / H}$.

**The symmetric sector of the straight line.** The actions are invariant under constant conjugations of $M$ and, separately, under rotations of the cross-section, so

```math
M(\rho, \varphi) = U(\varphi / 2) \ \tilde M(\rho) \ U(\varphi / 2)^{\mathsf T} , \qquad \partial_\varphi M = \tfrac{1}{2} U [J, \tilde M] U^{\mathsf T} \qquad (5)
```

($U(\alpha)$ the rotation by α in the pair's plane, $J$ its generator) is a consistent sector in which the energy is a functional of $\tilde M(\rho)$ alone. The four entries that couple the pair's plane to the other two axes change sign under $U(\pi)$ and vanish in it; they carry half-integer angular numbers and enter through the polar Hessian. In (5) the radial gradients of the three diagonal slots (time entry, director entry, pair mean) commute with $[J, \tilde M]$ and cost no quartic, so on action (i) each slot sits at its vacuum value (the ordered pin decouples per eigenvalue) and stages a2 and a3 equal stage a1 there; on action (ii) stage a2 in (5) is R25-1's $T_{\mathrm{slaved3}}$.

**The instruments.**

| Instrument | What It Is | Reused (File, Function) | New |
| --- | --- | --- | --- |
| I0, part 0 | 3 × 3 spatial field, T1 or T2 potential, symmetrized stencil, Dirichlet weight ε = 0 (the census's instrument of record), FIRE, pinned shell of depth 1.6 | [`m5_21_2b_a_instrument.py`](../scripts/m5_21_2b_a_instrument.py): `seed3`, `frame`, `pin_shell`, `e_parts`, `grad`, `fire`, `consistency`, `retention`, `r_half`, `ring_read`, `min_gap`, `base_cfg`, `gates` | `m5_68_census.py`: the graft seed, the A-wall shell, the end and the words of § 3 |
| IR, radial | (a) the one-dimensional functional of $\tilde M(\rho)$ in (5): linear elements on a geometric grid, six Gauss points per segment (the plan-time solver); (b) a polar grid, $N_\rho$ geometric radii times $N_\varphi = 32$ angles, Fourier derivative in φ, the innermost and outermost rings held | for (ii): `T_slaved3` of [`m5_32_r26_2_ladder.py`](../scripts/m5_32_r26_2_ladder.py) and `T_1d_min` of [`m5_32_r25_1_strand.py`](../scripts/m5_32_r25_1_strand.py) as known answers | `m5_68_radial.py`: both functionals, both actions, the stages, the Hessian reader |
| IC, lattice | a uniform square grid uniform in $z$, the line at a cell centre, OpenWave's symmetrized forward and backward stencil, nodes with $\rho \ge R_d = 2$ held at the one-dimensional solution | the stencil and its adjoint (`d1`, `d1_adj`, `branches` of the M5.21.2b instrument); the L-BFGS chunk loop and the slot scaling of `lbfgs`, `slot_scales` of [`m5_32_r26_2_ladder.py`](../scripts/m5_32_r26_2_ladder.py); for control C11 the R26-2 energy `energy_grad_plain` unchanged | `m5_68_terms.py` (the three terms of (1) on the stencil, with gradients), `m5_68_lattice.py` (seeds, descents, reads, Hessian) |
| Report | the tables of §§ 3.4 and 4.4 | | `m5_68_report.py` |

**The lattice form of (1).** Per node $n$ and branch $\beta$ (forward, backward, weight ½ each), $A_i = (M_{n + e_i} - M_n)/h$; the quartic $\kappa h^2 \lVert [A_x, A_y] \rVert_F^2$; the eigenvalue term $K_\lambda h^2 \sum_a \sum_i (\Delta_i \lambda_{(a)} / h)^2$ on the ordered nodal eigenvalues (the finite-difference analog of the author's affine interpolation of ordered vertex eigenvalues); the pin $H h^2 \sum_a (\lambda_{(a)}(M_n) - d_{(a)})^2$ per node. The gradient of an eigenvalue is $v_a v_a^{\mathsf T}$; the least gap of the four nodal eigenvalues is printed per row (the formula fails at a coincidence, which the line placed at a cell centre keeps off the nodes).

**Equation-to-code map** (functions named at the plan; the scripts are new except where marked):

| Equation | Function |
| --- | --- |
| (1), lattice | `m5_68_terms.energy_i`, `grad_i` |
| (2), lattice | `m5_32_r26_2_ladder.energy_grad_plain` (reused, control C11 only) |
| (1), (2) in sector (5), one dimension | `m5_68_radial.energy_1d` (both actions, a stage mask) |
| (1), (2) on the polar grid | `m5_68_radial.energy_polar` |
| (4), the bound and the $K_\lambda = 0$ profile | `m5_68_radial.bound`, `bps_profile` |
| the graft of § 3 | `m5_68_census.graft_seed` |
| Hessian products, solver, classes | `m5_68_lattice.hess_products`, `lobpcg_read`, `classes` (IC); `m5_68_radial.hess_polar` (IR) |
| the symmetric minimum on the polar grid, the in-block reference of C23 | `m5_68_radial.relax_polar_symmetric`; `m5_68_lattice.relax_block_precond` |
| the flat tangents, the measures $S_\lambda$, $Q$ | `m5_68_terms.flat_tangents`, `m5_68_terms.block_coupling`, `m5_68_radial.asym_measure` |

### 3. Part 0: the census on one wall

**This part is not blind.** The author's post states the result (§ "What the post states"). The replay log of the capstone's sources archive, written by an independent replayer of the archive and not by the author, states for the run of OpenWave's T1 model with one common A wall, 24³, δ = 0.3, 0.1 and 0.03: "B and C seeds reach the A energy to 1e-10 relative, field RMS difference 2e-6 to 6e-6". An earlier replay in the volume (δ = 0.3, 24³, symmetric stencil) states that "The B-type and C-type grafts return to A’s field within 0.1%, at energies 5.465 and 5.472 against 5.480", that "A larger C graft (Rs = 7) ends 0.8% from it", and that "the A run itself stopped slightly short of the common minimum": grafts below the A row, the case the words of § 3.4 provide for. How the author's graft was built (its radius in the census's units, its blend, its box) is not in the files read; the rows below are OpenWave's construction, and § 3.5 states what each word does and does not say about the author's statement. The census's own rows of record are in [`m5_21_2b_note.md`](../findings/m5_21_2b_note.md) § 6. The part reruns the statement on OpenWave's instrument; it is a check, not a score.

**3.1 The object.** I0 is the 3 × 3 spatial instrument of the census (vacuum $(1, \delta, 0)$; seeds A, B, C the axis permutations of `seed3` with core smoothing $r_c = 4$). "The X seed on the A wall" is the graft

```math
M_0 = w(r) \ M_X + \left( 1 - w(r) \right) M_A , \qquad w(r) = \tfrac{1}{2} \left[ 1 - \tanh \frac{r - R_g}{\ell_b} \right] , \qquad \ell_b = 1 \qquad (6)
```

with $M_X$ = `seed3(X)` and $M_A$ = `seed3(A)` at the row's δ, and every node of the pinned shell set to $M_A$ exactly (so the shell is A's far field bitwise for every seed). The interior is X's core, the shell A's; the blend runs from 10 to 90 percent over about 2.2 spacings and passes through spectra off the vacuum, as any graft does.

**3.2 The rows** (box $L = 48$; FIRE of the census, its plateau rule, `f_tol` $10^{-8}$, cap 30000 iterations; the A row is the reference of each (term set, δ)):

| Row Set | Term Set | Seeds | δ | N | Rows |
| --- | --- | --- | --- | --- | --- |
| P0-T1 | T1 ($W_1$ of the census) | A; A2 (A with $r_c = 2.5$, the control twin); B7, C7 ($R_g = 7$); B19, C19 ($R_g = 19$) | 0.3, 0.1, 0.03 | 48 | 18 |
| P0-T2 | T2 ($w_2 = 0.002758100$, the census's value, held at every δ) | A, A2, B7, C7 | 0.3, 0.1, 0.03 | 48 | 12 |
| P0-R | T1 | A, A2, B7, C7 | 0.03 | 64 ($h$ = 0.75) | 4 |
| P0-L | T1 | A, A2, B19, C19 | 0.3 | 72 ($L = 72$, $h$ = 1, the shell at 34.4) | 4 |

**T2 runs beside T1.** T2 is the census's term set of record for geometry (the split-line count was read on it) and the one found virial-balanced; it is an ordered spectral pin, the potential class of action (i), so a T2 row tells whether the one-wall result depends on the trace-target form. The author's statement concerns T1 only; T2 rows are prints against it, not a test of it. Every set of rows has its own twin A2, so every graft row has its floors. **The radii.** The census's relaxed half radii at δ = 0.3 were 17.7 (A), 21.3 (B) and 11.8 (C) ([`m5_21_2b_note.md`](../findings/m5_21_2b_note.md) § 6) against a shell from 22.4 in the box of 48. $R_g = 7$ is the radius of the author's larger graft as the volume quotes it (in units not stated there). $R_g = 19$ is the largest the box of 48 allows with the blend inside the free region; it holds the census's C state to beyond its half radius but not the B state. P0-L puts the same $R_g = 19$ in the box of 72, so that an A band of about 13 spacings lies between the blend and the shell.

**3.3 The end of a row and the reads.** FIRE stops at `f_tol`, at the plateau, or at the cap. For a row at the cap, with $\Delta_1$ and $\Delta_2$ its energy drops over the second-last and the last 2000 iterations, the projected remaining drop is $r = \Delta_2^2 / (\Delta_1 - \Delta_2)$ when $0 \le \Delta_2 \lt \Delta_1$, else infinite; the row is a TAIL end if $r \le 10^{-6} E$, otherwise FALLING. At `f_tol` or the plateau, $r = 0$. Every comparison below widens its floors by the $r$ of both rows compared. Printed per row: $E$, its three parts, the virial residual, `xstencil_ratio` (the census's bar 1.5), retention against the seed's own frame and against A's, $r_{1/2}$, the least gap, and against the A row of the same (term set, δ, N) the relative energy difference $\epsilon = \lvert E_X - E_A \rvert / E_A$ and the field distance $D = \lVert M_X - M_A \rVert / \lVert M_A - M_{\mathrm{vac}} \rVert$ over the free nodes (the census audit's measure). The control twin A2 of the same set gives the floors $\epsilon_{AA}$ and $D_{AA}$ of "one state" under this end rule. **A graft below its A row.** If, when every row of a set has ended, one or more grafts lie below $E_A$ by more than the floor, the A row and its twin are taken as possibly short of their minimum, as in the volume's replay. Then, once per set and in this order: the A row and the twin are continued by 10000 iterations; the floors are recomputed from the continued pair; every graft still below the continued A end by more than the floor is continued by 10000 iterations once; every graft of the set is read against the continued A end. No row is continued twice.

**3.4 The words** (per graft row, by the first test that holds; the A row and the twin must both end at `f_tol`, plateau or TAIL, else the word is NOT CONVERGED with $\epsilon$ and $D$ printed):

| Test | Condition | Word | Threshold Basis |
| --- | --- | --- | --- |
| 1 | not started, or the wall cap passed | CUT | the cap |
| 2 | the X row or its A reference FALLING | NOT CONVERGED | the end rule |
| 3 | $\epsilon \le f_\epsilon = \max(10 \epsilon_{AA}, 10^{-6})$ and $D \le f_D = \max(10 D_{AA}, 10^{-3})$ ($\epsilon$ two-sided, on the final ends of § 3.3) | ONTO A | control C2 (the twin of the same set) |
| 4 | $\epsilon \gt 10^{-3}$ and $D \gt 0.10$; the kicked continuation (a 2 percent excess, 5000 iterations) returns within $10^{-5}$ of $E_X$ and within $D = 0.02$ of the X end | DISTINCT, HELD, with "lower than A" or "higher than A" by the sign of $E_X - E_A$ | 0.10 the census audit's merger bar; $10^{-3}$ about three times the census's A/R energy merger of 0.03 percent ($3 \times 10^{-4}$), the plan's choice; the kick sized as in R25-K |
| 5 | as test 4, the kicked arm ends lower by more than $10^{-5}$ | DISTINCT, LEFT ON A KICK | the same |
| 6 | any other case: a descriptive word of two parts, the energy (BELOW, LEVEL WITH or ABOVE the A end, by the signed relative difference $(E_X - E_A) / E_A$ against $\pm f_\epsilon$) and the distance (NEAR A for $D \le 0.10$, FAR FROM A above), for example BELOW THE A END, NEAR A | the descriptive word, which states only these two reads: no basin, no distinct state, no minimum | the same floors |

Every pair (sign of $E_X - E_A$, distance) has a word: tests 3 to 5 or the descriptive word of test 6. A claim of one basin needs ONTO A, that is the continued A end reaching $E_X$ within the floors.

A TAIL end carries "(tail)" in its word. The word table per (term set, seed, $R_g$, δ, box) is the read of the part; the census's own-wall energies (M5.21.2b) are printed beside it.

**3.5 What each word says about the author's statement.**

| Word | At $R_g = 7$ | At $R_g = 19$ (box 48) and in P0-L | What It Does Not Say |
| --- | --- | --- | --- |
| ONTO A | a core of the X seed of radius 7 does not hold inside this A exterior on OpenWave's instrument: agrees with the statement for that (term set, δ) | the same for a graft as large as the box allows, which holds the unrelaxed C seed out to the census C state's half radius; in P0-L with a wide A band | that no X state exists in one exterior (only that this seed did not find one); anything about the author's own construction |
| a descriptive word (test 6) | only the energy relation and the distance read | the same | a basin, a distinct state, or anything about the statement |
| DISTINCT, HELD | a state other than A holds in one exterior from this graft: a counterexample to the statement for that (term set, δ) on this construction and grid | the same, with the X core filling the free region | a refutation of the author's run (another construction and grid); that the state is the census's B or C state (its retention against the seed's frame is printed) |
| DISTINCT, LEFT ON A KICK | the graft stopped at a point a 2 percent kick leaves | the same | a minimum |

At $R_g = 7$ and 19 in the box of 48 the band from the blend to the shell is A by construction (from about 8 and 20 to 22.4), so an ONTO A there is the expected end of a small core in a fixed exterior; the rows that can tell more are $R_g = 19$ and P0-L. The census's B state (half radius 21.3) does not fit inside any graft of the box of 48. At $R_g = 19$ the graft holds the X seed's own exterior from its core to 19, inside a spherical wall where that exterior meets A's: an ONTO A there can be the collapse of that wall, not a change of the core, and the record cannot tell the two apart (retention against the seed's frame per shell is printed).

### 4. Part a: the straight ½ line

**4.1 The stages: what moves and what holds it.**

| Stage | Moves | Held | Bounded Below | Runs |
| --- | --- | --- | --- | --- |
| a1, frozen block | the pair block (3 entries) | every other entry at the vacuum; the wall at $\rho \ge R$ | (i) yes; (ii) yes (on the block-diagonal sector the η form equals the Frobenius one, R26-0, the check of the norm) | IR on (i), (ii); IC on (i) |
| a2, static | the time entry and the spatial block (7 entries) | the three time-space entries at 0 | (i) yes; (ii) yes, same reason | IR on (i), (ii); IC on (i) |
| a3, all ten | every entry | the wall | (i) yes (every term of (1) nonnegative); (ii) NO: the time-space entries make (2) unbounded below (R25-1's first pool fell to $-4.9 \times 10^{16}$; R25-0 check d: the time-space modes negative semidefinite) | IR and IC on (i); **(ii) not run, no functional bounded below** |

**The directions flat at second order** (zero curvature in the continuum; the order of the energy change on the lattice measured at plan time on the synthetic S seed, δ = 0.03, $h$ = 0.05 and 0.025, $R_d$ = 2, amplitudes 0.3 to 0.0125, the rotation and the entry with the profile $\sin(1.7 x + 0.4) \cos(2.3 y) \ w(\rho)$, the twist with $\eta = a \ w(\rho)$, where $w(\rho) = (1 - \rho^2 / R_d^2)^2$ inside the disk and 0 outside, on the square of half-side 2.1 with the energy summed inside $R_d$):

| Stage | Direction | Why | Lattice Order (Both $h$) | Stops Being Flat |
| --- | --- | --- | --- | --- |
| a1, a2, a3 | a radial twist $\theta = \varphi/2 + \eta(\rho)$ of the pair's angle, any $\eta$ | in (3) the cross product $\partial_x b \partial_y \theta - \partial_y b \partial_x \theta$ does not see a radial $\eta$: zero at every order in the continuum | 2.00; the coefficient $c = \Delta E / (E a^2)$ at $a$ = 0.0125 reads $1.65 \times 10^{-6}$, $4.23 \times 10^{-7}$, $9.83 \times 10^{-8}$, $2.26 \times 10^{-8}$ at $h$ = 0.1, 0.05, 0.025, 0.0125 (falling by 3.9, 4.3, 4.4), positive for this profile | profile-dependent: for $w$, about $a$ = 1.5 ($h$ = 0.05) and 3.2 ($h$ = 0.025); the audit read about 0.2 for another profile |
| a3 | any rotation $\alpha(x, y)$ in the plane of the time and director axes | a texture of one generator commutes with itself and, being block-disjoint, with every pair-block jet; the spectrum is unchanged: zero at every order in the continuum | 6.00 | at about $a$ = 0.04 ($h$ = 0.05) and 0.05 ($h$ = 0.025), where $\Delta E / E$ reaches $10^{-6}$ |
| a3 | its first-order form, the bare (time, director) entry | the same tangent; the spectrum moves at second order, the pin at fourth | 4.00 | at about $a$ = 0.004 |

**Not flat, soft.** A change of the pair's angle at fixed gap costs at second order with the weight $b^2 \lvert \nabla b \rvert^2$ of (3), which never vanishes on the line but falls as $e^{-2\rho/\xi}$ outside the core: these exterior angle modes are soft, not flat, and are neither projected nor held. The same read gives the core angle mode of angular number 1 order 2.00 with $\Delta E / E = 1.0 \times 10^{-2} a^2$ at $h$ = 0.05, and the director-pair entry orders 3.8 falling to 2.8 at the smallest amplitude (quadratic with a coefficient in $\delta^2$).

**The flat span and its projector** (`flat_tangents`), exact: with $e_n$ the unit vector of node $n$, $G_{td}$ the generator of the (time, director) plane, $J$ that of the pair's plane, and $S_k$ the shell of nodes with $k h \le \rho_n \lt (k + 1) h$ on IC (the radial node $k$ on the polar grid),

```math
T_{td} = \mathrm{span} \lbrace e_n \otimes [G_{td}, M_n] \rbrace_n , \qquad T_{tw} = \mathrm{span} \lbrace \textstyle\sum_{n \in S_k} e_n \otimes [J, M_n] \rbrace_k , \qquad P_{\mathrm{flat}} = \text{the } G\text{-orthogonal projector on } T_{td} \oplus T_{tw} \qquad (7)
```

**The twist is null in the continuum and only soft on the lattice:** its lattice coefficient vanishes as $h$ falls, and its sign depends on the profile (the audit found the S seed a lattice saddle along the twist for some profiles). A FLAT vector is therefore never read as an instability, and a negative Hessian value along it has its own label (§ 4.4). $T_{td}$ has one vector per node (every profile $\alpha(x, y)$ is flat at second order); $T_{tw}$ has one vector per shell, the angular mean of the pair-angle tangent, so only the radial twist is removed. A pair-angle vector of angular number 1 or 2 localized in the core has overlap $10^{-32}$ with $T_{tw}$ (zero by the lattice's symmetry; plan time, $h$ = 0.05 and 0.025) and one of number 0 has 0.98; under the pointwise reading (every node's pair-angle tangent removed) each would read 1. **What holds them.** Every kick $v$ is replaced by $v - P_{\mathrm{flat}} v$ before it is sized, so no kick enters a flat direction (a direction flat at second order cannot be sized by energy at small amplitude: the kick would need amplitudes past those of the table above); the measures of § 4.4 are invariant under them; the Hessian reader classes a vector FLAT by its weight in $P_{\mathrm{flat}}$. They are left free in every descent, so stage a3 remains "all ten components".

The author's order is kept: a1 first, then a2, then a3. The wall at every stage holds the frozen-block far field ($b = s = \delta/2$, $\theta = \varphi/2$, other entries at the vacuum), "box radius" read as our post defaults (question 5).

**4.2 Plan-time derivations and solves** (IR (a) prototype, $\kappa = H = 1$, lengths in $(\kappa/H)^{1/4}$, 1500 radial nodes from $10^{-7}$; the wall at $R = 128$ for the limit):

| δ | $K_\lambda$ | $T$ | $T$ / Bound | Quartic, $K_\lambda$, Pin Shares | $\rho_{0.1}$ | $\rho_{1/2}$ | $\rho_{0.9}$ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.03 | 0 | $2.8275 \times 10^{-5}$ | 1.00001 | 0.50, 0, 0.50 | 0.0179 | 0.10765 (closed form 0.10765) | 0.290 |
| 0.03 | $\sqrt{10}$ | $1.21682 \times 10^{-3}$ | 43.04 | 0.079, 0.842, 0.079 | 0.00212 | 0.0657 | 1.211 |
| 0.01 | 0 | $1.04721 \times 10^{-6}$ | 1.00001 | 0.50, 0, 0.50 | 0.0104 | 0.06215 (closed form 0.06215) | 0.167 |
| 0.01 | $\sqrt{10}$ | $1.15380 \times 10^{-4}$ | 110.2 | 0.066, 0.868, 0.066 | 0.00077 | 0.0350 | 1.027 |

($\rho_q$: the radius where $b = q \ b_0$.) What the eigenvalue-gradient term does: in two dimensions it is scale-free, so it cannot set a core radius; it pulls the inner core in (at δ = 0.03 the radius of a tenth of the gap falls from 0.018 to 0.0021) and pushes the far approach out to its own length $\sqrt{K_\lambda / H} = 1.78$, and it carries most of the energy: between δ = 0.03 and 0.01 the tension falls as $\delta^{2.14}$, not $\delta^3$. The quartic and the pin stay equal, as the two-dimensional scaling identity requires at any stationary profile on the whole plane. At $K_\lambda / \sqrt{\kappa H} = 0.316$ and 1 the ratios to the bound read 6.9 and 16.7 (δ = 0.03), 16.0 and 41.2 (δ = 0.01).

**The tension against the wall radius** (the same solves; $T(R) / T(128)$):

| δ | R = 0.5 | 1 | 2 | 4 | 8 | 16 to 128 |
| --- | --- | --- | --- | --- | --- | --- |
| 0.03 | 1.2951 | 1.14023 | 1.04371 | 1.00491 | 1.000054 | within $10^{-5}$ |
| 0.01 | 1.23182 | 1.11358 | 1.03607 | 1.00408 | 1.000044 | within $10^{-5}$ |

The excess falls as $e^{-2R/\xi}$ with $\xi = \sqrt{K_\lambda / H}$ (from 4 to 8 by 91 against $e^{4.5} = 90$). So in the frozen block, and in the symmetric sector of every stage of action (i) (§ 2), "against box radius" is flat beyond about 16: the energy is the core's and the wall shows only the exponential approach. A dependence beyond that can come only from directions that break the symmetry and are soft at large radius (frame rotations, which (1) prices at fourth order only); the polar rows read those up to their wall.

**What the bound means on a lattice.** The field with $b = s = \delta/2$ at every node and $\theta = \varphi/2$ (the unmelted line) has, on the symmetrized stencil, a lattice energy per unit length of $2.151 \ \kappa \delta^4 / h^2$ (synthetic, at six spacings, both δ, the coefficient constant to four digits). Against the one-dimensional profile evaluated on the same grid (inside $R_d = 2$; the one-dimensional value at $R = 2$ is $1.2700 \times 10^{-3}$ and $1.1954 \times 10^{-4}$):

| h | δ = 0.03, Smooth | δ = 0.03, Unmelted | δ = 0.01, Smooth | δ = 0.01, Unmelted |
| --- | --- | --- | --- | --- |
| 0.2 | $5.13 \times 10^{-4}$ | $4.36 \times 10^{-5}$ | $3.94 \times 10^{-5}$ | $5.38 \times 10^{-7}$ |
| 0.1 | $6.66 \times 10^{-4}$ | $1.74 \times 10^{-4}$ | $5.10 \times 10^{-5}$ | $2.15 \times 10^{-6}$ |
| 0.05 | $8.18 \times 10^{-4}$ | $6.97 \times 10^{-4}$ | $6.27 \times 10^{-5}$ | $8.60 \times 10^{-6}$ |
| 0.025 | $9.63 \times 10^{-4}$ | $2.79 \times 10^{-3}$ | $7.46 \times 10^{-5}$ | $3.44 \times 10^{-5}$ |
| 0.0125 | $1.085 \times 10^{-3}$ | $1.12 \times 10^{-2}$ | $8.63 \times 10^{-5}$ | $1.38 \times 10^{-4}$ |
| 0.00625 | $1.173 \times 10^{-3}$ | $4.46 \times 10^{-2}$ | $9.73 \times 10^{-5}$ | $5.51 \times 10^{-4}$ |

Neither field is relaxed; the table sets the ladder of § 4.3, not a word. On a grid of spacing 0.30 (the author's box of half-side 3.5 at 24 nodes) the unmelted line's energy on this stencil would be $1.9 \times 10^{-5}$ at δ = 0.03, below the bound $2.83 \times 10^{-5}$: a lattice does not enforce the continuity the bound needs. The author's affine elements differ from this stencil, so the number is not theirs; the scaling $\delta^4 / h^2$ is a property of any discretization that resolves the turn of the angle in one cell.

**4.3 The rows.**

| Rows | Instrument | Action, Stage | δ | Grid And Wall | Seeds And Arms | Count |
| --- | --- | --- | --- | --- | --- | --- |
| R1-i | IR (a) | (i), a1 (by C13 also the symmetric value of a2 and a3) | 0.03, 0.01 | 1500 radial nodes from $10^{-7}$, each rerun on 3000; $R$ = 0.5, 1, 2, 4, 8, 15, 32, 128, 471 | the $K_\lambda = 0$ profile; L-BFGS, cap $10^5$; both normalizations of $K_\lambda$ (question 6) | 36, and 36 reruns |
| R1-ii | IR (a) | (ii), a1 and a2 | 0.03, 0.01 | 1500 nodes from $10^{-5}$, each rerun on 3000; $R$ = 4, 8, 15, 24, 48, 96, 471 (lattice units of M5.32) | the BPS profile of R25-1 | 28, and 28 reruns |
| PS | IR (b) | as PR | 0.03, 0.01 | the grid of PR | the polar grid's own symmetric minimum: the field restricted to (5), one $\tilde M$ per radius, from the R1 solution; L-BFGS, cap 20000 | 10 |
| PR | IR (b) | (i) a1, a2, a3; (ii) a1, a2 | 0.03, 0.01 | $N_\rho = 400$ from $10^{-5}$ ((i)) or $10^{-3}$ ((ii)) to $R$ = 8 ((i)) or 24 ((ii)); $N_\varphi = 32$ | the PS end, kicked by a 2 percent excess in every free component off the flat directions (generator 6801), all angular numbers; L-BFGS, cap 20000 | 10 |
| PH | IR (b) | the ends of PR | | the same | the Hessian reader of § 4.4 | 10 |
| C1 | IC | (i), a1 | 0.03 | $h$ = 0.2, 0.1, 0.05, 0.025, 0.0125; $R_d = 2$, half-side 2.1 | S (the R1 profile at $R = 2$); U (unmelted); per S: plain L-BFGS (cap 20000), then the preconditioned continuation (cap 20000), then a kicked arm from the lower end (2 percent excess, generator 6802, preconditioned, cap 10000); per U: plain, then preconditioned | 5 S chains, 5 U chains |
| C1 | IC | (i), a1 | 0.01 | $h$ = 0.1, 0.05, 0.025, 0.0125, 0.00625 | the same | 5 S chains, 5 U chains |
| CH1 | IC | the lowest MELTED end of each (δ, h) | | | the Hessian reader | 10 |
| C23 | IC | (i), a2 and a3 | 0.03, 0.01 | $h$ = 0.05 and 0.0125 | the end of the plain S arm of C1 at that (δ, h), the new components kicked by a 2 percent excess off the flat directions (generator 6803); preconditioned L-BFGS, cap 20000 | 8 |
| CB | IC | the in-block reference of each C23 row | | the same | the same start without the kick, the same preconditioned L-BFGS and cap, the components outside the block held | 4 (one per (δ, h), shared by a2 and a3) |
| CH23 | IC | the ends of C23 | | | the Hessian reader | 8 |

Every arm closes with a continuation test: 1000 more plain L-BFGS iterations; the end is CONVERGED if the energy moves by at most $10^{-6}$ relative and its core class (§ 4.4) is unchanged, else FALLING. Basis: the plan-time one-dimensional solves agree to $10^{-6}$ across walls where the answer is flat, and R26-2's audit read its converged rows by the same kind of continuation (they moved $3 \times 10^{-5}$ in 1500 iterations). One-dimensional rows are RESOLVED when the rerun on 3000 nodes agrees to $10^{-4}$ relative, and the rerun's value is quoted. Basis: the two grids differ by $8.8 \times 10^{-6}$ at $R$ = 8 and $1.3 \times 10^{-5}$ at $R$ = 471 (the audit's solves), so the rule can be met at every wall; differences between walls below $10^{-4}$ are not read as box dependence. The preconditioner of IC is the inverse of $2 K_\lambda (-\Delta_h) + 2H$ applied per component by a sine transform on the square (the slot scaling of R26-2 for its stiff diagonal slots); the plain arm uses raw variables, as R25-1 did. Which optimizer found the lowest end is printed with every word (R26-2: the two optimizers found different families).

**Radii.** The author's crossover radii run from 15 to 471 in units of $(\kappa/H)^{1/4}$; R1-i holds 15 and 471 and the walls between; R1-ii holds the same numbers in its own units. The polar rows hold $R = 8$ ((i)) and 24 ((ii)), where the one-dimensional answer is within $10^{-4}$ of its limit. The lattice rows hold $R_d = 2$ only (4.4 percent above the limit at δ = 0.03): they read the lattice question, not the radius. No radius asked is beyond IR; every radius above 2 is beyond IC.

**4.4 The readers and the words.**

**The Hessian reader** (PH, CH1, CH23; the reader of M5.64 amendment 4 § III with these changes). Products by central differences of the gradient, the largest change of a component $10^{-6}$ (M5.64's table of steps); floor φ and vector noise ν from three smoothed random vectors at steps $10^{-5}$, $10^{-6}$, $10^{-7}$; LOBPCG, a block of 12, the lowest 8 Ritz pairs read, two starts (generators 6811 and 6812), end rule: every one of the 8 residuals at most $\tau = 20 \nu$, recomputed; cap 250 iterations and 3000 products per start. Metric: the area weight per node and component (the sign does not depend on it). Preconditioner: the inverse of $2 K_\lambda (-\Delta) + 2H$ per component (on the polar grid exact per Fourier mode by a banded solve; on IC by the sine transform). Printed with every label: the lowest 8 values of both starts, residuals, $\lVert g \rVert$ and $g^{\mathsf T} v$, the angular content of each vector (its weight per Fourier number on the polar grid, half-integer numbers for the off-block entries), its weight beyond $\rho_{0.9}$, and on IC its overlaps with the two translations $\partial_x M$, $\partial_y M$.

**The soft directions.** Outside the core a turn of the angle at fixed gap costs at second order only through the weight $b^2 \lvert \nabla b \rvert^2$ of (3), so the Hessian has a near-null family of exterior angle modes, beside the null span (7). A converged positive lowest value is therefore not expected; a value is told from zero only below $-10 \varphi$. Classes: FLAT ($\lVert P_{\mathrm{flat}} u \rVert_G^2 \ge 0.5 \lVert u \rVert_G^2$, with (7) at that stage), EXTERIOR ANGLE (at least half the weight beyond $\rho_{0.9}$, in the angle components), TRANSLATION-LIKE (IC only, overlap at least 0.5, M5.64's rule), OTHER. The exact null families make a lowest value near zero the expected end; label 5 accepts it.

| Test | Condition | Label |
| --- | --- | --- |
| 1 | not started, or cut at the wall cap | NOT RUN, or CUT |
| 2 | the products' control (C9) not met on that end | PRODUCTS NOT CONTROLLED |
| 3 | a vector of class OTHER with a recomputed quotient below $-10 \varphi$, either start | NEGATIVE DIRECTION |
| 4a | both starts converged, and quotients below $-10 \varphi$ only on FLAT vectors with at least half their weight in $T_{tw}$ (with a start at its cap the case falls to test 4: a negative Ritz value there can be a mix of the twist and another direction) | NEGATIVE ALONG THE TWIST ONLY: a lattice value along a direction null in the continuum |
| 4 | quotients below $-10 \varphi$ on FLAT, EXTERIOR ANGLE or TRANSLATION-LIKE vectors only, not all of test 4a | NEGATIVE ALONG SOFT DIRECTIONS ONLY |
| 5 | both starts converged, lowest values within $2\tau$, the lowest at or above $-10 \varphi$ | NO NEGATIVE DIRECTION, CONVERGED |
| 6 | a start at its cap, no value of tests 3 and 4 | NOT CONVERGED AT CAP |
| 7 | any other case | no label |

**The polar relaxation word** (PR, per end). The reference is $E_{\mathrm{PS}}$, the polar grid's own symmetric minimum (row PS, same grid, same discretization; the R1 value at the same wall is printed beside it, with their difference, and is not used). The measure of asymmetry $S_\lambda$ is blind to the flat directions: the largest, over radii, of the root-mean-square in φ of the φ-dependent part of each ordered eigenvalue and of $Q$, the Frobenius norm of the block of $M$ that couples the pair's plane to the time and director axes (invariant under rotations inside each block). With $S_0$ the value of $S_\lambda$ right after the kick, by the first test that holds:

| Test | Condition (Every End CONVERGED, Else NOT CONVERGED) | Word | Basis |
| --- | --- | --- | --- |
| 1 | $E \lt E_{\mathrm{PS}} (1 - 10^{-5})$ and $S_\lambda \gt 10^{-3} \delta$ | BREAKS SYMMETRY (angular content printed) | $10^{-5}$ ten times the continuation tolerance |
| 2 | $\lvert E - E_{\mathrm{PS}} \rvert \le 10^{-5} E_{\mathrm{PS}}$ and $S_\lambda \le 0.2 S_0$ | STAYS SYMMETRIC | an excess of $10^{-5}$ against the kick's 2 percent is an amplitude of $(10^{-5} / 0.02)^{1/p}$ of the kick's: 0.022 for a well of order $p$ = 2, 0.15 for $p$ = 4; the coupling directions read orders 2.3 to 3.8 at these amplitudes (§ 4.1), so 0.2 covers every order up to 4 |
| 3 | $E \gt E_{\mathrm{PS}} (1 + 10^{-5})$ | HELD ABOVE THE SYMMETRIC MINIMUM | the same band |
| 4 | $\lvert E - E_{\mathrm{PS}} \rvert \le 10^{-5} E_{\mathrm{PS}}$ and $S_\lambda \gt 0.2 S_0$ | SOFT ASYMMETRY LEFT | the same |
| 5 | any other case | no label | a guard |

Only STAYS SYMMETRIC opens the tension gate. At a2 and a3 the coupling entries are soft (their quadratic coefficient is of order $\delta^2$), so SOFT ASYMMETRY LEFT is a possible end there: the energy against $E_{\mathrm{PS}}$ and $S_\lambda / S_0$ are then printed and the gate stays closed, since an end whose asymmetry has not fallen to the amplitude of the energy band has not been shown to be the symmetric minimum. The residue in a flat direction changes neither $E$ nor $S_\lambda$, and no kick enters one; a residue in the soft exterior angle modes does not enter $S_\lambda$ (which reads eigenvalues and $Q$ only) and enters $E$ at the weight of the soft modes. What $S_\lambda$ does not see: a φ-dependent rotation inside the pair's plane or inside the (time, director) plane; the first is the soft angle family, the second flat.

**The tension word, gated.** For (action, stage, δ) the R1 table is read as "the tension of the straight half line at this stage, among fields continuous at the axis" (TENSION READ) only if: the R1 rows are RESOLVED, PR reads STAYS SYMMETRIC, and PH reads NO NEGATIVE DIRECTION, CONVERGED or NEGATIVE ALONG THE TWIST ONLY (printed with the gate, since the twist is null in the continuum). For stages a2 and a3 of action (i) the R1 rows are those of a1, which C13 shows equal to the symmetric value of those stages. Otherwise the table is printed as "the energy of the symmetric continuous-core line, not a minimum by [the PR or PH word]", and no tension is stated. A stage of action (i) above a1 is read only after a1 reached a word. The infimum over all finite-energy fields is 0 at every stage (§ 1, row 3) and is printed with every TENSION READ.

**The lattice word** (C1, per (δ, h). The core class of an end is read against the two seeds on the same grid: with $v$ the least $b / b_0$ over the four nodes nearest the energy centroid and $v_S$ the same read on the S seed (0.633 and 0.528 at δ = 0.03, $h$ = 0.2 and 0.1; 0.604 and 0.516 at δ = 0.01, $h$ = 0.1 and 0.05, the audit's values; lower on finer grids), the end is MELTED if $v \le (v_S + 1)/2$ and UNMELTED otherwise; if $v_S \gt 0.8$ the two references are closer than 0.2 and the word is CORE NOT RESOLVED, a guard not expected to fire on the planned ladders (the largest $v_S$ is 0.633). The count of bonds whose pair angle jumps by more than 150 degrees is printed as the wall count of R26-2):

| Test | Condition | Word |
| --- | --- | --- |
| 1 | not started, or the cap passed | CUT |
| 2 | the energy centroid more than $R_d / 2$ from the axis; or $v_S \gt 0.8$ | LINE LEFT, or CORE NOT RESOLVED; no label |
| 3 | the lowest end of the (δ, h) FALLING | NOT CONVERGED |
| 4 | the lowest CONVERGED end UNMELTED and below every MELTED end by more than $10^{-3}$ relative | LOWEST UNMELTED |
| 5 | the lowest CONVERGED end MELTED, below every UNMELTED end by more than $10^{-3}$, and its CH1 label NEGATIVE DIRECTION | LOWEST MELTED, NEGATIVE DIRECTION |
| 6 | as 5, its CH1 label NO NEGATIVE DIRECTION, CONVERGED, or NEGATIVE ALONG SOFT DIRECTIONS ONLY | LOWEST MELTED |
| 7 | any other case (a tie within $10^{-3}$, a CH1 at its cap) | no label |

$10^{-3}$ is the plan's choice, a thousand times the continuation tolerance. **The crossover read:** if the words are LOWEST UNMELTED at every $h$ above some $h_1$ and LOWEST MELTED at every $h$ below some $h_2 \le h_1$, the bracket $[h_2, h_1]$ is printed; LOWEST UNMELTED at every $h$ reads "no crossover above the finest spacing", LOWEST MELTED at every $h$ "no crossover below the coarsest"; any other sequence reads "not monotone". **C23 words.** The reference is $E_{\mathrm{CB}}$, the end of the in-block arm CB (same start, same optimizer, same cap), so a drop the preconditioned descent finds inside the block (R26-2 recorded such drops) is not read as leaving it. With $Q$ the coupling norm of the PR word (blind to the flat directions) and $Q_0$ its value right after the kick: $Q$ does not see a shift of the diagonal slots (the time and director eigenvalues, the pair mean), which stage a2 frees and which leave the block structure intact; the slot measure $\Delta_d$ is the largest deviation of the time and director eigenvalues from $g$ and 1 and of the pair mean from $\delta/2$, and $\Delta_{d0}$ its value right after the kick. By the first test that holds (every end CONVERGED, else NOT CONVERGED, the end or CB FALLING): LEAVES BLOCK ($E \lt E_{\mathrm{CB}} (1 - 10^{-4})$ and $Q \gt 10^{-3} \delta$); SLOTS MOVE ($E \lt E_{\mathrm{CB}} (1 - 10^{-4})$, $Q \le 10^{-3} \delta$, $\Delta_d \gt 10^{-3} \delta$); STAYS IN BLOCK ($\lvert E - E_{\mathrm{CB}} \rvert \le 10^{-5} E_{\mathrm{CB}}$, $Q \le 0.2 Q_0$ and $\Delta_d \le 0.2 \Delta_{d0}$, the basis of the PR word); HELD ABOVE THE IN-BLOCK END ($E \gt E_{\mathrm{CB}} (1 + 10^{-5})$); no label otherwise; CH23 beside it.

### 5. Controls

One rule: a control not met after three tries means no read from what it guards.

| # | Control | Known Answer And Threshold | The Input That Fails It | Guards |
| --- | --- | --- | --- | --- |
| C1 | the census gates (`gates` of the M5.21.2b instrument, rerun) | its own thresholds (adjoint $10^{-12}$, gradients $5 \times 10^{-6}$, invariance $10^{-10}$, vacuum $10^{-12}$) | a gradient without the factor 2 of the off-diagonal entries | part 0 |
| C2 | the twin A2 against A, in every set (P0-T1, P0-T2, P0-R, P0-L) | $\epsilon_{AA} \le 10^{-6}$ and $D_{AA} \le 10^{-2}$, else the floors of § 3.4 are not set and tests 3 to 5 read no label | a twin seeded with $r_c$ = 4 (identical start: zero floors, a check that cannot fail) | § 3.4 |
| C3 | the graft (6) | at $r \lt R_g - 6$ equal to $M_X$ within $10^{-5}$, at $r \gt R_g + 6$ to $M_A$ within $10^{-5}$, the shell equal to $M_A$ bitwise | the shell taken from $M_0$ without the override (off by up to $10^{-3}$ at $R_g$ = 19 in the box of 48) | part 0 |
| C4 | the pin of (1) on $M = Q \ \mathrm{diag}(\mu) Q^{\mathsf T}$, random $Q$ and $\mu$ | $H \sum_a (\mathrm{sort}(\mu)_a - d_a)^2$ to $10^{-13}$ relative | the eigenvalues taken unsorted | (1) |
| C5 | the eigenvalue term on $M(x) = Q \ \mathrm{diag}(\mu(x)) Q^{\mathsf T}$, $\mu$ linear in $x$; and on $M(x) = R(x) D R(x)^{\mathsf T}$, constant spectrum | the closed form $K_\lambda h^2 \sum (\Delta \mu)^2 / h^2$ summed, to $10^{-12}$; zero to $10^{-14}$ | differences of unsorted eigenvalues (a crossing reads a jump) | (1) |
| C6 | the gradients of the three terms against central differences on random fields with distinct eigenvalues | $10^{-7}$ relative (the census's T2 check read $2.6 \times 10^{-9}$) | the eigenvector of the wrong eigenvalue in $v_a v_a^{\mathsf T}$ | IC, IR |
| C7 | the block formula and the mapping | the lattice quartic of the analytic block field converges as $h^2$ to $8 \kappa (b b' / \rho)^2$ integrated (plan time: the point ratio 1.0000000001); the hedgehog density times $r^4$ equal to 2 (plan time: 2.0000) | the quartic with OpenWave's factor 4 (reads 4 times the block value) | the mapping of κ |
| C8 | IR at $K_\lambda = 0$, both δ; and at $R \ge 16$ the identity quartic = pin | $T$ = (4) within $10^{-4}$, $\rho_{1/2}$ the closed form within $10^{-3}$ (plan time: 1.00001, exact); the two parts within $10^{-3}$ (plan time: $9.6354 \times 10^{-5}$ both) | the axis value left free (R25-0's trap: $T$ falls toward 0) | R1, PR |
| C9 | the Hessian products on each end | $\varphi \le 10^{-5}$ and $\nu \le 10^{-5}$ of the end's largest diagonal | a step of $10^{-2}$ | PH, CH |
| C10 | the reader against a matrix built column by column: the polar grid at $N_\rho$ = 40, $N_\varphi$ = 8 and IC at $h$ = 0.2, on the vacuum and on the unrelaxed S seed | the lowest five of both starts within $10^{-6}$ of the dense solve; the vacuum's angle family read as zero within $10 \varphi$, no negative value | no preconditioner, 400 iterations | PH, CH |
| C11 | the reader on a known saddle: R26-2's block strand of action (ii) at δ = 0.03, $h$ = 1, $L$ = 48, relaxed by its own plain L-BFGS (`m5_32_r26_2_ladder.py` unchanged) | a value below $-10 \varphi$ (R26-2 audit: $-2.6 \times 10^{-3}$ inside the block sector, a cell-scale mode) | the reader restricted to the director row (the record's $-1.0 \times 10^{-5}$ there is near the floor) | NEGATIVE DIRECTION on IC |
| C12 | IR on action (ii) against the record, wall $R$ = 48 | stage a2 equals `T_slaved3(delta, w)` of R26-2 within $10^{-4}$; stage a1 with the pair mean also frozen equals `T_1d_min` of R25-1 within $10^{-4}$ ($10^{-4}$: `T_slaved3` is known to about $10^{-5}$, and the radial grids differ by about as much) | the pair mean left out of stage a2 (0.8 to 0.95 percent high, R25-1's audit) | R1-ii |
| C13 | the decoupling of § 2 on action (i) | IR (a) with the stage-a3 mask returns the stage-a1 value within $10^{-8}$ relative at δ = 0.03, $R$ = 8 | the pin on unsorted eigenvalues (the director and pair slots swap) | R1-i at a2, a3 |
| C14 | IC on synthetic fields | the unmelted field reads $2.151 \kappa \delta^4 / h^2$ within $10^{-3}$ at $h$ = 0.1 (plan time) | the line placed on a node (reads 1.887 at plan time) or a full turn of the pair (reads 4.011) | C1 |
| C15 | the flat span, the projector, the measures and the class rule | on the S seed at $h$ = 0.05 and 0.025 (synthetic): (a) the order $\log_2$ of the energy changes at amplitudes 0.025 and 0.0125 equals 6 for the (time, director) rotation, 4 for the bare entry, and 2 for the twist with the profile $w$ of § 4.1, each within 0.1 (plan time: 6.00, 4.00, 2.00); (a') for the twist with $w$ at $h$ = 0.1, 0.05, 0.025: $\lvert c \rvert$ falls by a factor of at least 2 at each halving, and $\lvert c \rvert$ at 0.025 is at most $10^{-4}$ of the coefficient of the core pair-angle mode of angular number 1 at the same $h$, the angle shifted by $a \cos \varphi \ e^{-(\rho / 0.07)^2}$ (plan time: falls by 3.9 and 4.3; the ratio $3.2 \times 10^{-6}$; the bars carry a margin of about 2 and 30); (b) $S_\lambda$, $Q$, $\Delta_d$ unchanged within $10^{-12}$ under the rotation and the twist at amplitude 0.0125; (c) a kick after (7) has overlap below $10^{-12}$ with $T_{td} \oplus T_{tw}$; (d) the class rule: a core pair-angle vector of angular number 1 reads OTHER and one of number 0 reads FLAT (plan time: overlaps $10^{-32}$ and 0.98) | (a) the director-pair entry: order 2.8 at those amplitudes; (a') the core mode of angular number 1 in place of the twist: its coefficient rises by 9.5 and 3.0 ($1.08 \times 10^{-3}$, $1.03 \times 10^{-2}$, $3.10 \times 10^{-2}$) and its ratio is 1; (b) a measure on raw entries; (d) the pointwise projection of every node's pair-angle tangent: the number-1 vector reads FLAT | PR, C23 words; the kicks; the class FLAT |

### 6. The author's statements, what is scored, and the drafter's expectations

**Registered by the author.** Only for part b: "Our expectation, registered before any such run (H): the triplet persists at δ = 0.01. The minima appeared only as δ fell: none at 0.3, one at 0.1, three at 0.03." Part b is not planned, so **nothing is scored.** Part 0 checks a statement of the author ("your T1 model relaxes the B and C seeds onto A at δ = 0.3, 0.1 and 0.03"); its words are reported against it, as a check.

**The drafter's expectations** (marked as such; not scored):

| # | Expectation | Basis |
| --- | --- | --- |
| E1 | ONTO A or BELOW THE A END, ONE BASIN for every T1 graft row at $R_g$ = 7 (perhaps "(tail)"); less confidence at $R_g$ = 19, in P0-L and on T2 | the census's basin mergers; the replay notes of the archive |
| E2 | PH on action (i), stage a1: NO NEGATIVE DIRECTION, CONVERGED or NOT CONVERGED AT CAP, about 60 percent | a vortex-like profile; nothing computed |
| E3 | C1: LOWEST UNMELTED at the coarse end of each ladder, LOWEST MELTED at the fine end, the bracket within a factor 2 of the synthetic crossing of § 4.2 | the synthetic table |
| E4 | PH on action (ii), stage a2: NEGATIVE DIRECTION in the director-pair entries | R26-2 audit (the director-row quotient negative at $h$ = 1 and 0.5) |

### 7. Questions open to the author

| # | Question | Default |
| --- | --- | --- |
| 4 (our post) | Which action for ask (a): the author's, OpenWave's of M5.32, or both? | both: (i) is the ask, (ii) ties it to the rows on record |
| 5 (our post) | "Frozen block" = only the pair $(\delta, 0)$ moving, every other entry at its vacuum value; "box radius" = the radius of the cross-section with the line's far field held on the wall? | yes; then the static components, then all ten |
| 6 (new) | The eigenvalue-gradient term: $K_\lambda \sum_a \lvert \nabla \lambda_{(a)} \rvert^2$ as the post writes it, or with a factor ½ as in the entrant of 2026-09-03 on record (M5.32 R14)? The bound fixes κ and H, not $K_\lambda$ | no ½; the one-dimensional rows run both, every other row the default |

### 8. Faults of earlier plans, blindspots, consumers, research body

| Fault (Where) | Rule Here |
| --- | --- |
| a kick reached the time-space entries of an action unbounded there (M5.32 R25-1, first pool) | no stage runs on a functional not bounded below: (ii) a3 is not run; kicks stay in the stage's free components |
| raw kick amplitudes (R25-1, R25-K) | every kick sized to a 2 percent excess of energy |
| the optimizer decided the family found (R26-2: plain stayed smooth, preconditioned found walls) | both optimizers on every C1 seed; the word uses the lowest converged end and names its optimizer |
| a gate below the round-off floor passed unconverged rows and failed converged ones (R26-2) | convergence by the continuation test of § 4.3, not by a floor gate |
| a refined field not re-relaxed was called a lattice artifact (R26-2) | no word calls an end a lattice artifact; the h ladder relaxes at every spacing |
| a one-dimensional number with the axis value free (R25-0) | IR holds $b(0) = 0$ and says so; the zero infimum is printed with the tension |
| no control per box for the box's own relaxation (R25-2) | each lattice row is compared with the one-dimensional value at the same held radius |
| each seed's shell at its own far field (the census, M5.21.2b) | part 0 holds one wall for all seeds |
| rows planned without a compute budget (M5.64, amendment 5) | § 9 sizes everything at its caps before the plan is frozen |
| a time estimate wrong by three (R25-2) | the timing unit and the trim of § 9 |
| the Hessian of a point that is not stationary (M5.64 amendment 4) | $\lVert g \rVert$ and $g^{\mathsf T} v$ printed with every label |
| a check that could not fail (R25-0's orthogonality) | every control above names the input that fails it |

**Blindspot pass.**

| Family | Risk Here | Fold |
| --- | --- | --- |
| an unvalidated instrument | the eigenvalue term at a coincidence of eigenvalues (the melted core) | the line at a cell centre; the least gap printed; C5, C6 |
| an artifact read as a result | the held disk at $R_d$ = 2 sets 4 percent of the lattice energy; the inner radius of IR | the lattice rows compared at equal $R$; C8 at two inner radii |
| a check that cannot fail | the twin control with an identical start | the twin's core width differs (C2) |
| an outcome set by construction | the S seed is already above $b/b_0$ = 0.5 at the nearest node on four coarse grids; the A band of the part 0 grafts | the classes read against the seeds (§ 4.4); § 3.5 and the larger graft and box |
| resolution mistaken for accuracy | the lattice energy of the unrelaxed smooth line on the finest grid of § 4.2 is 7.6 percent (δ = 0.03) and 18.6 percent (δ = 0.01) below the one-dimensional value | lattice numbers are never quoted as the tension; the tension comes from IR only |
| a diagnostic outside its regime | the polar grid holds the axis ring: it cannot see an unmelted core or a moving line | the lattice rows read those; the limits of § 1 say so |
| a zero mode taken for an instability | the exterior angle family and, on IC, the translations | the classes of § 4.4 |
| a grid that prices a symmetry | a stretched grid makes the line's position (free in the continuum) cost lattice energy: the line drifts toward the coarse cells, where an unmelted core is cheap (§ 4.2) | no stretched grid: IR holds the line on its axis by symmetry, IC is uniform and reads LINE LEFT |

**Consumers.**

| Sub-Result | Reader | Instrument Check It Needs |
| --- | --- | --- |
| part 0 words | the lepton rows of the scorecard ([`MODELS.md`](../../../../../MODELS.md)), read again after the part; the author | C1 to C3 met; `xstencil_ratio` at most 1.5 on the A rows |
| R1 with its gate | the author's ask (a) | C8, C12, C13; PR and PH words |
| C1 crossover | the author's reading of box dependence in their own grids | C10, C11, C14 |
| a2, a3 words | the author's "then all ten components" | C6, C13; the stage-a1 word first |

[M5.53](m5_53_task_details.md) asks for the tension of a straight ½ line in the action of M5.42 and stays on hold; no row here is in that action.

**Research body.** Scripts `R/scripts/m5_68_census.py`, `m5_68_terms.py`, `m5_68_radial.py`, `m5_68_lattice.py`, `m5_68_report.py`; data `R/data/m5_68_*` (summary JSON tracked, arrays local with a manifest); plots `R/plots/m5_68_*`; the record in this file.

### 9. The run budget

**Unit:** a node-evaluation of the energy with its gradient (a line-search L-BFGS iteration counted as 1.5; a Hessian product as two). The classes differ in work per node (the 3 × 3 stencil in part 0 with T1, the same with the eigen-decomposition of T2, the 2 × 2 block in C1 and CB, the 4 × 4 eigen-decomposition in C23, the one-dimensional arrays of R1, the polar grid of PS, PR and PH); the timing unit prices each class on its own.

| Unit | Rows | Node-Evaluations At Caps | Class Of Record |
| --- | --- | --- | --- |
| P0-T1, P0-T2 at N = 48 | 30 | $30 \times 48^3 \times 30000 = 1.0 \times 10^{11}$ | the census rows of M5.21.2b (N = 48, FIRE) |
| P0-R at N = 64 | 4 | $3.1 \times 10^{10}$ | the census ladder rows (N = 64) |
| P0-L at N = 72 | 4 | $4.5 \times 10^{10}$ | the census rows, a larger box |
| kicks of DISTINCT rows, at most (every graft) | 22 | $1.6 \times 10^{10}$ | the same |
| continuations of § 3.3, at most (every row once, 10000 iterations) | 38 | $5.9 \times 10^{10}$ | the same |
| **part 0** | | **$2.5 \times 10^{11}$** | |
| R1-i, R1-ii and their reruns on 3000 nodes | 64 + 64 | $1.4 \times 10^{10} + 2.9 \times 10^{10}$ | new, one-dimensional |
| PS (one matrix per radius, 400 radii), PR | 20 | $1.2 \times 10^8 + 3.8 \times 10^9$ | new |
| PH (two starts, 3000 products each) | 10 | $1.5 \times 10^9$ | new |
| C1 chains | 20 | per node $8.0 \times 10^4$ (S) and $6.3 \times 10^4$ (U), over 751948 nodes in all: $1.07 \times 10^{11}$ | new (R26-2's block rows the nearest) |
| CH1 (two starts, 3000 products each) | 10 | $9.0 \times 10^9$ | new |
| C23, CB, CH23 | 8 + 4 + 8 | $1.5 \times 10^{10} + 7.6 \times 10^9 + 5.8 \times 10^9$ | new |
| controls | | under $2 \times 10^9$ | |
| **part a** | | **$1.95 \times 10^{11}$** | |
| **All, at caps** | | **about $4.5 \times 10^{11}$** | |

**Parallel shape.** One queue, at most 12 single-threaded processes (one thread each), longest first: the S and U chains of C1 at δ = 0.01, $h$ = 0.00625 (the longest single process: $3.6 \times 10^{10}$ node-evaluations, then its Hessian) start at once; each CB and C23 row starts when the plain S arm of its (δ, h) ends; each PR row when its PS row ends; each Hessian when its end exists; a part 0 graft's word, and any continuation, when its set's A row and twin have ended; part 0 and IR rows fill the other slots, P0-L and P0-R first among them. **Memory:** at most about 1 GB per process (the largest C1 row: $4.5 \times 10^5$ nodes, three components, 20 L-BFGS pairs and the Hessian blocks), well under the ceiling of the go.

**The timing unit** (place 0, before any control): 200 iterations each of P0-L B19 (FIRE, T1), a P0-T2 graft row (FIRE, T2), the C1 S chain at δ = 0.01, $h$ = 0.00625, a C23 row at δ = 0.01, $h$ = 0.0125, one R1 row, and one PR row; and 10 products of a PH row; it records wall times and counts only, no energy or read is looked at, and the state is discarded. **The projection:** the critical path of the queue (the longest chain of dependent units) and the total over 12 slots, each unit at its cap at its class's measured price; the larger of the two plus the time already spent. **The trim,** once, before place 1: while the projection passes the cap of 48 hours, the first unit still in this order is removed: (1) C23, CB and CH23 at $h$ = 0.0125, both δ; (2) the C1 chains and CH1 at δ = 0.01, $h$ = 0.00625; (3) P0-R; (4) P0-T2; (5) the kicked arms of C1; (6) P0-L; (7) the $R_g$ = 19 rows of P0-T1; (8) the C1 chains at δ = 0.03, $h$ = 0.0125. Never trimmed: the controls, P0-T1 at $R_g$ = 7 with A and A2, R1 with its reruns, PS, PR, PH. A trimmed row reads CUT, "trimmed at launch", and is not restored. If the projection still passes the cap when the list is spent, the go does not start and the plan returns for an amendment. **The wall cap:** 48 hours from the go; a running row is saved and reads CUT; nothing needs a human decision mid-run.

### 10. Part b, sized

The author's level-(a) triplet was certified on 14³, 18³ and 24³ in a box of half-side 3.5 (spacing about 0.30 at 24 nodes), with 27 direct relaxations, the release of negative modes, and a Hessian of 106480 coordinates per state.

| Box | Nodes | Coordinates | One Relaxation (cap 20000) | The Search (about 50 relaxations) | Three Hessians (3000 products each, one start) |
| --- | --- | --- | --- | --- | --- |
| half-side 7, spacing 0.30 | $48^3 = 1.1 \times 10^5$ | $1.1 \times 10^6$ | $3.3 \times 10^9$ | $1.7 \times 10^{11}$ | $2.0 \times 10^9$ |
| half-side 14, spacing 0.30 | $96^3 = 8.8 \times 10^5$ | $8.8 \times 10^6$ | $2.7 \times 10^{10}$ | $1.3 \times 10^{12}$ | $1.6 \times 10^{10}$ |

In node-evaluations the search in the smaller box is below this plan at its caps ($4.5 \times 10^{11}$) and the larger about three times it; whether either fits a go is a question for a timing unit of its own class, and neither is added to this go. Both need new three-dimensional code of action (1) with ten components and the author's release protocol. At spacing 0.30 and δ = 0.01 the ½ lines that reach the wall cannot have the continuous core of § 4.2 (its inner radius is $8 \times 10^{-4}$), so a larger box at that spacing tests the lattice problem of § 4.2, not the continuum. **Part b is named for the open rows** (the roadmap's rule for compute beyond the budget), with this table, after part a reports.

### 11. What was known, deviations, not computed

**Known when the plan was written.** Part 0: the author's statement, the replay notes of the archive and the volume's replay (§ 3), the census's own-wall rows and half radii. Part a, lattice: the nearest-node $b / b_0$ of the S seed on the four coarse grids (0.52 to 0.63, read by the audit), above the first rule's 0.5 there, which is why the core classes are read against the seeds (§ 4.4). Part a: the frozen-block one-dimensional values of action (i) of § 4.2 (so R1-i at stage a1 is a rerun, not blind); the synthetic lattice energies of § 4.2 (no relaxed field); for action (ii) the rows of R25-1 and R26-2. Not known: any polar or lattice Hessian sign on action (i), any relaxed lattice end, any stage above a1 on action (i) outside the symmetric sector. The plan-time probes were the one-dimensional solves of (4) at four values of $K_\lambda$ and nine walls, the point checks of the mapping and the block formula, and the energies of two synthetic fields on six grids; no row's object was relaxed on a grid of two or three dimensions, and nothing of part 0 ran.

**Deviations.** None at the plan.

**Not computed.**

| Item | Why |
| --- | --- |
| part b | § 10 |
| perturbations varying along the line (bending, helical modes) | the instrument is uniform in $z$ |
| action (ii) with all ten components | no functional bounded below (§ 4.1) |
| the author's discretization (affine elements) | the lattice rows use OpenWave's stencil; their numbers are not the author's |
| lattice rows at a wall beyond $R_d$ = 2 | the uniform grid cannot hold the core and a larger wall in one go (§ 4.2) |
| other δ, other $K_\lambda$ (beyond the normalization of question 6) | the ask names δ = 0.03 and 0.01 at the author's couplings |
