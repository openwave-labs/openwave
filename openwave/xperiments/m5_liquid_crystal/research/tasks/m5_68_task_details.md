# M5.68: three charge-one cores in one exterior, and the tension of a ½ line against the box

> Opened 2026-12-04 from the author's post of that day on discussion #186 ([discussioncomment-20146061](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20146061), 20:27 UTC; [thread record](m5_32_convo.md); archived verbatim in [`../archive/d186/`](../archive/d186/_INDEX.md)). Roadmap row: [M5 roadmap](../m5_roadmap.md).

**Status: a stub.** No plan was written when this document was opened; nothing runs before a plan, its audit and the user's go. The post releases capstone 5.4 and cites [doi:10.5281/zenodo.23994958](https://doi.org/10.5281/zenodo.23994958) for all versions; the record of this version on that repository is [24844801](https://doi.org/10.5281/zenodo.24844801). Its first volume and its sources archive were read the same day at the passages on the lepton search (the change log of the volume, the results note and the replay notes of the archive); none of the archive's code was run and nothing of it was recomputed on OpenWave. The author's statements below are evidence, not resolution.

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
