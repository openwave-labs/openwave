# M5.71.3, findings: coupled rigid entities averaged over the fast phase, and the uniform tensor, against the M5 action

> The record of [M5.71.3](m5_71_3_task_details.md) under its plan (the TASK PLANNING section, §§ 1 to 15, with the two amendments of §§ 16 and 17 and the author's answers of 2026-12-16). The task read the conditions B1 to B5 of [M5.71.2](m5_71_2_findings.md) and the field's law on member U, the uniform tensor that the author named as the continuum limit of coupled entities, and on member E, rigid biaxial entities coupled by a nearest-neighbor pair form on the simple cubic lattice, read as mechanics (E-mech) and as a mean field (E-mf); it compared each member's energy with the M5 action of record term by term and read the count of free numbers. The review is "Superfluid liquid crystals" at version 2.0 (Zenodo record 25208823, md5 `62a105d64881c1bd6820085535a92505`, [`_CITATIONS.md`](../../theory/_CITATIONS.md)), checked by the run before its first step. No code of the author's was run. The record is read 3 (frozen identity `8a327614d35ae50666b92c6643c4a60bb5cc63d5e450e354f30cdba3f4522308`); reads 1 and 2 and the amendments are in § 12. Summary: [`m5_71_3_summary.json`](../data/m5_71_3_summary.json). Scripts: [`m5_71_3_uniform.py`](../scripts/m5_71_3_uniform.py) (member U, importing [`m5_71_1_ldg.py`](../scripts/m5_71_1_ldg.py) unchanged), [`m5_71_3_entities.py`](../scripts/m5_71_3_entities.py) (E-mech), [`m5_71_3_meanfield.py`](../scripts/m5_71_3_meanfield.py) (E-mf, importing [`m5_71_1_maier_saupe.py`](../scripts/m5_71_1_maier_saupe.py) unchanged), [`m5_71_3_readers.py`](../scripts/m5_71_3_readers.py) (the rules and the one function of the words), [`m5_71_3_controls.py`](../scripts/m5_71_3_controls.py) (C-1 to C-21), [`m5_71_3_run.py`](../scripts/m5_71_3_run.py) (the driver), [`m5_71_3_report.py`](../scripts/m5_71_3_report.py) (a reader written after the words: the summary, the plots, this page's tables).

## 1. The comparison object

The M5 action of record ([`m5_theory_canonical.md`](../m5_theory_canonical.md) § 1), with $`\eta = \mathrm{diag}(-1, 1, 1, 1)`$ and $`M`$ real symmetric 4×4:

```math
L = - \sum_{\mu \lt \nu} \eta^{\mu\mu} \eta^{\nu\nu} \left\langle F_{\mu\nu} , F_{\mu\nu} \right\rangle_{\eta} - V(M) , \qquad F_{\mu\nu} = \left[ \partial_\mu M , \partial_\nu M \right]_{\eta} , \qquad V = w \sum_{p = 1}^{4} \left( \mathrm{Tr}_\eta \left( M^{p} \right) - C_p \right)^{2} \qquad (G1)
```

Its terms on the spatial block, as the plan names them: R-curv (the commutator of the gradients along two directions), R-kin (the commutator of $`\dot M`$ with a spatial gradient, zero on gradient-free states), R-pot (degree eight in the eigenvalues, four targets, minimum at the spatial shape $`(1, \delta, 0)`$), and R-can, $`\tfrac{1}{2} \mathrm{tr} \ \dot Q^{2}`$, the registry's regularization term and the review's raw kinetic term. Printed beside with the words of § 5: the review's gradient term $`\tfrac{1}{2} \mathrm{tr} (\partial_i Q \ \partial_i Q)`$ and $`V`$ of (E1).

## 2. The result in plain words

The uniform tensor, the author's continuum limit of coupled entities, gives the field's law: on its pinned sector it meets B1 to B4, holds its long axis by the stated pin, and its split grows as $`\delta^{2} \propto J`$ at a rate tending to a constant, under both kinetic terms. Coupled rigid entities, with this nearest-neighbor coupling and in both readings, do not give it under either kinetic term: as mechanics the split is each entity's own and fixed at $`2 \lambda`$ at every charge, and in the mean field at $`k_B T / U = 0.12`$ the split is zero at every charge.

The kinetic term decides B5, the long axis held against tilts. Under the raw term every free variant lacks it: on the uniform tensor the clock point is a saddle along both tilts (curvature $`-3/8`$ at leading order) and a state turning about another axis lies lower, and free entities turn at less energy about a minor axis. Under the projected term, the one the author reads as the term to compare with the clock, every free variant meets B5 (on the uniform tensor the tilt curvature is $`\sqrt{6} J / 18 \gt 0`$), and on the uniform tensor's whole chart it lacks B2, with zero inertia where $`e_L`$ is a minor axis.

Of the terms of the M5 action, coupled entities give the gradient term $`\tfrac{1}{2} \mathrm{tr} (\partial Q)^{2}`$ with the coefficient $`K a^{2}`$ at order $`a^{2}`$ (on coherent textures, and in the mean field by the same expansion), and as mechanics the raw kinetic term, under the identification of the coherent texture with the field. They give no commutator quartic R-curv at any order, no kinetic term of record R-kin and no potential of record R-pot. The mean field's potential expanded about $`Q = 0`$ to fourth order has the three coefficients of $`V`$ of (E1) as functions of $`\lambda`$, $`K`$ and $`k_B T / U`$; that term is printed with no word, because its step was added to the routes after the derivation had begun.

The count removes no input on any member, so the test of value reads DOES NOT GIVE THE LAW on every member of entities against the action of record and on E-mech against the review's field; the outcomes of E-mf against the review's field read NOT DECIDED, since they rest on the withheld term. The outcome licenses that these members, as written, do not give the law, and not that no level of entities does.

One check was not met, C-16, which guards only the averaged coupling of tilted long axes (Dd), on which no word rests. Every word of E-mf with free axes, B3 of E-mf with pinned axes and the outcomes of E-mf with free axes against the action of record rest on amendment 2, made after the words of read 2 with the user's go; read 2 had withheld them. Every word given came out as § 14 of the plan expected before the run; the totals are in the table below.

**Known before the run.** Every word was known before the run from the definitions, the record, a plan-time probe or the audit's check (§ 14). The words are certified by checked steps and by computed states, not discovered: the run could change a word only through a step that failed or a computed state that read otherwise, and none did. What the run added beyond the words: the tilt curvatures of U-five at finite charge under both kinetic terms (§ 5; the fixed plane only as inertias, not as curvatures), the averaged coupling of tilted long axes (§ 10, printed as not validated), the derivatives of E-mf's split, minor curvature and long-axis order with respect to the rate (§ 5), the gradient coefficients and their order $`a^{4}`$ anisotropy (§ 6), the coefficients of $`V`$ of (E1) on the mean field (§ 6), and the verification that M5.71.2's (Ra) carries over to the moments of (G3) (§ 8).

| Words | Entries | Words Given | Printed Or Withheld, No Word | With An Expected Word | As Expected | Differing |
| --- | --- | --- | --- | --- | --- | --- |
| conditions and the law (section 4) | 105 | 105 | 0 | 105 | 105 | 0 |
| terms (section 5) | 18 | 15 | 3 | 15 | 15 | 0 |
| outcomes of the count (section 6) | 16 | 12 | 4 | 12 | 12 | 0 |

The record's expected data carries 101 of the 105 expected condition words and 14 of the 15 comparison words; the other five were read by the report from § 14's table: B2 of E-mech with free axes under reading (s1), under both terms and both $`\lambda`$, NOT READ ("as pinned"), and $`V`$ of (E1) on U (REPRODUCES). Three comparison entries carry no word: R-curv and the gradient term on U, which § 14 prints as "not reached", and $`V`$ of (E1) on E-mf, whose cell in § 14 holds no word ("the review's form at quartic order, coefficients relaxed") and which the page prints with no word (§ 6). The run's word function had given 16 comparison words and 16 outcomes.

## 3. The members and the two kinetic terms

**Member U** (U1 to U6 of the plan). A uniform symmetric traceless tensor turning about $`e_L`$, on the chart $`Q(S, \delta) = \mathrm{diag}(S, -S/2 + \delta/2, -S/2 - \delta/2)`$, with M5.71.1's potential at $`(A, B, C) = (-1, 1, 1)`$ and the energy at fixed charge with the rate free:

```math
V = \frac{A}{2} \mathrm{tr} \ Q^{2} - \frac{B}{3} \mathrm{tr} \ Q^{3} + \frac{C}{4} \left( \mathrm{tr} \ Q^{2} \right)^{2} \qquad (E1) , \qquad E_J(Q) = V(Q) - V_{\mathrm{vac}} + \frac{J^{2}}{4 \ I(Q)} \qquad (E2)
```

U-pin is the sector $`\lvert \delta \rvert \le 3 S`$ (the long axis keeps the largest eigenvalue along $`e_L`$), U-chart the whole chart, U-five all five components. The raw term is $`\tfrac{1}{2} \mathrm{tr} \ \dot Q^{2}`$, with the inertia about $`e_L`$ $`I_{\mathrm{raw}}(Q) = e_L^{T} \left( 2 \ \mathrm{tr} (Q^{2}) \ 1 - 3 Q^{2} \right) e_L`$, which is $`\delta^{2}`$ on the chart in the convention of (F5). The projected term, the review's Sec. 13.3 term on the spatial block, with $`P = 1 - n n^{T}`$ and $`n`$ the long eigenvector of $`Q`$ itself (the moving plane, which carries the projected statuses):

```math
K_{\mathrm{proj}} = \tfrac{1}{2} \ \mathrm{tr} \left( P \dot B P \right)^{2} , \qquad B = P Q P - \tfrac{1}{2} \mathrm{tr}(P Q P) \ P , \qquad I_{\mathrm{proj}}(Q) = (e_L \cdot n)^{2} \ \Delta^{2} \le \Delta^{2} \qquad (G2)
```

with $`\Delta`$ the minor split about $`Q`$'s own long axis. The fixed plane, $`P = 1 - e_L e_L^{T}`$, is printed beside.

**Member E** (E1 to E8). The entity (F8) of M5.71.2, its kinetic energy under the raw term, and the coupling on the simple cubic lattice of spacing $`a`$, $`3 N`$ bonds counted once:

```math
T = R \left[ (c c^{T} - \tfrac{1}{3} 1) + \lambda (a a^{T} - b b^{T}) \right] R^{T} , \qquad \tfrac{1}{2} \mathrm{tr} \ \dot T^{2} = \tfrac{1}{2} \ \omega^{T} \mathsf I(T) \ \omega , \qquad \mathsf I(T) = 2 \left( 2 \ \mathrm{tr} \left( T^{2} \right) 1 - 3 \ T^{2} \right) \qquad (G3)
```

```math
H_E = \sum_{k} \tfrac{1}{2} \ \omega_k^{T} \mathsf I(T_k) \ \omega_k - K \sum_{\langle k l \rangle} T_k : T_l \qquad (G4)
```

With the long axes pinned along $`e_L`$ the coupling depends on the phases only through their differences, and the average over the fast phase is first order in $`\varepsilon`$ in the non-uniform sector:

```math
T_k : T_l = \tfrac{2}{3} + 2 \lambda^{2} \cos 2 (\theta_k - \theta_l) \qquad (G5) , \qquad \varepsilon = \frac{6 K}{I_c \ \Omega^{2}} \qquad (G6)
```

The continuum limit of a texture smooth on the scale $`a`$, and the mean-field weight of one entity in the field $`\Phi`$ of its six neighbors, $`U = 6 K`$, $`t = k_B T / U`$, with the charge held by the multiplier $`\Omega`$ and $`r = e_L^{T} \mathsf I(T) \ e_L`$ (under the projected term $`r = I_c (c \cdot e_L)^{2}`$):

```math
- K \sum_{\langle k l \rangle} T_k : T_l = - 3 K \sum_k T_k : T_k + \frac{K a^{2}}{2} \sum_k \sum_{\mu} \partial_\mu T : \partial_\mu T \ \Big\rvert_{x_k} + O(a^{4}) \qquad (G7)
```

```math
w_{\Omega}(R) \propto \exp \left[ \frac{ \Phi : T(R) + \tfrac{1}{2} \ \Omega^{2} \ r(R) }{ t } \right] , \qquad J = \Omega \ \langle r \rangle_{w_\Omega} , \qquad \Phi = \langle T \rangle_{w_\Omega} \qquad (G8)
```

in units $`U = 1`$. E-mech is (G4) alone ($`k_B T / U = 0`$); E-mf is (G8) at $`t = 0.12`$, long axes free (M5.71.1's frozen orientation grid, 56³ and 80³) or pinned (the phase about $`e_L`$, one dimension). The split carrying the words of E-mech is reading (s2), the split $`2 \lambda c_\theta`$ of the block average of (F9); reading (s1), each entity's own split, takes one value. For § 5 the field is the tensor of a coherent texture in the entity's normalization (long eigenvalue $`\tfrac{2}{3}`$); the chart's normalization is $`Q_{\mathrm{chart}} = \tfrac{3}{2} \ T`$.

**The equation-to-code map** (line ranges read from the tracked scripts, which equal the frozen copies of read 3 byte for byte):

| Equation | What | Function And Lines |
| --- | --- | --- |
| (E1) | the chart, the potential, the static vacuum | `m5_71_3_uniform.py`: [`chart_Q`](../scripts/m5_71_3_uniform.py#L77-L78), [`V_num`](../scripts/m5_71_3_uniform.py#L81-L84), [`vacuum_S0`](../scripts/m5_71_3_uniform.py#L87-L94) |
| (F5), raw | the inertia about e_L of a general Q | `m5_71_3_uniform.py`: [`I_raw`](../scripts/m5_71_3_uniform.py#L115-L117) |
| (G2), moving plane | the projected inertia, the projector from Q's own long axis | `m5_71_3_uniform.py`: [`I_proj_moving`](../scripts/m5_71_3_uniform.py#L125-L131) |
| (G2), fixed plane | the projected inertia, the projector fixed orthogonal to e_L (printed) | `m5_71_3_uniform.py`: [`I_proj_fixed`](../scripts/m5_71_3_uniform.py#L134-L139) |
| (E2), E_J | the energy at fixed charge on the chart and on five components | `m5_71_3_uniform.py`: [`ChartEJ.E`](../scripts/m5_71_3_uniform.py#L257-L260), [`E5_mp`](../scripts/m5_71_3_uniform.py#L208-L214) |
| the clock branch | M5.71.1's frozen path at 50 digits | `m5_71_3_uniform.py`: [`clock_frozen`](../scripts/m5_71_3_uniform.py#L263-L269) |
| U4, the global least | the least on the chart and on five components, the global reading | `m5_71_3_uniform.py`: [`least_on_chart`](../scripts/m5_71_3_uniform.py#L273-L361), [`global_five`](../scripts/m5_71_3_uniform.py#L520-L569), [`read_global`](../scripts/m5_71_3_uniform.py#L392-L412) |
| (Ua), the Hessian | the exact Hessian, its leading form, central differences | `m5_71_3_uniform.py`: [`hess_definition`](../scripts/m5_71_3_uniform.py#L643-L684), [`hess_claimed`](../scripts/m5_71_3_uniform.py#L687-L720), [`hessian_leading`](../scripts/m5_71_3_uniform.py#L741-L760), [`hessian_numeric`](../scripts/m5_71_3_uniform.py#L603-L622) |
| B2's family on U | rigid turns about e_L at every split | `m5_71_3_uniform.py`: [`b2_family`](../scripts/m5_71_3_uniform.py#L783-L800) |
| section 9 | the brackets of the oscillator's tensor (C-17) | `m5_71_3_uniform.py`: [`sec9_brackets`](../scripts/m5_71_3_uniform.py#L808-L837) |
| (F8), (G3) | the entity, its inertia form, the moments | `m5_71_3_entities.py`: [`body_T`](../scripts/m5_71_3_entities.py#L75-L76), [`inertia_G3`](../scripts/m5_71_3_entities.py#L83-L85), [`moments_raw`](../scripts/m5_71_3_entities.py#L88-L89), [`moments_proj`](../scripts/m5_71_3_entities.py#L108-L124) |
| (G4) | the lattice, the coupling, the torques | `m5_71_3_entities.py`: [`cubic_pairs`](../scripts/m5_71_3_entities.py#L146-L157), [`coupling_energy`](../scripts/m5_71_3_entities.py#L165-L167), [`torques`](../scripts/m5_71_3_entities.py#L177-L184) |
| (G4), dynamics | the coupled integrator, pinned and free (C-5) | `m5_71_3_entities.py`: [`Coupled`](../scripts/m5_71_3_entities.py#L224-L286) |
| (G5) | the identity, symbolic and numerical | `m5_71_3_entities.py`: [`steps_Da`](../scripts/m5_71_3_entities.py#L581-L644) |
| (G6), (Dd) | the mean over a turn, the slow equations, C-16's compare | `m5_71_3_entities.py`: [`averaged_pair`](../scripts/m5_71_3_entities.py#L310-L314), [`Slow`](../scripts/m5_71_3_entities.py#L334-L381), [`compare_slow`](../scripts/m5_71_3_entities.py#L387-L411) |
| (G7) | the bond's series, the plane waves, the built coefficient | `m5_71_3_entities.py`: [`steps_Dc`](../scripts/m5_71_3_entities.py#L778-L797), [`plane_wave_energy`](../scripts/m5_71_3_entities.py#L419-L434), [`extract_a2`](../scripts/m5_71_3_entities.py#L450-L461), [`g7_coefficient`](../scripts/m5_71_3_entities.py#L464-L468), [`gradient_coefficient`](../scripts/m5_71_3_entities.py#L1004-L1024) |
| R-curv, R-kin on E | the structural readers | `m5_71_3_entities.py`: [`structural_read`](../scripts/m5_71_3_entities.py#L484-L503), [`commutator_test`](../scripts/m5_71_3_entities.py#L506-L514), [`g4_bond_terms`](../scripts/m5_71_3_entities.py#L552-L562) |
| (F9), B1 to B3 on E-mech | the selected state, the averaged tensor, the conditions | `m5_71_3_entities.py`: [`selected_state`](../scripts/m5_71_3_entities.py#L845-L854), [`bar_tensor`](../scripts/m5_71_3_entities.py#L857-L858), [`emech_conditions`](../scripts/m5_71_3_entities.py#L861-L947), [`split_curvature`](../scripts/m5_71_3_entities.py#L1107-L1130) |
| (G8) | the weight, its solution, its averages | `m5_71_3_meanfield.py`: [`Weight`](../scripts/m5_71_3_meanfield.py#L138-L190), [`Weight.solve`](../scripts/m5_71_3_meanfield.py#L157-L183), [`Weight.stats`](../scripts/m5_71_3_meanfield.py#L185-L190) |
| (G8), fixed charge | the solver, the charge part from the changes (section 17) | `m5_71_3_meanfield.py`: [`fixed_charge`](../scripts/m5_71_3_meanfield.py#L204-L225), [`changes_charge_part`](../scripts/m5_71_3_meanfield.py#L372-L429), [`fixed_field_charge_part`](../scripts/m5_71_3_meanfield.py#L350-L366) |
| (E10) | lam_c and the minor curvature at zero rate | `m5_71_3_meanfield.py`: [`lambda_c`](../scripts/m5_71_3_meanfield.py#L233-L241) |
| the response at zero rate | the covariances and the linear solve | `m5_71_3_meanfield.py`: [`derivs_zero_rate`](../scripts/m5_71_3_meanfield.py#L256-L277), [`closed_form_c19`](../scripts/m5_71_3_meanfield.py#L280-L287) |
| the curvature bound | the resolution bound, the ladder (section 16, point 3) | `m5_71_3_meanfield.py`: [`rate_bound`](../scripts/m5_71_3_meanfield.py#L298-L300), [`finite_rates`](../scripts/m5_71_3_meanfield.py#L303-L311), [`ladder_bound`](../scripts/m5_71_3_meanfield.py#L832-L851) |
| B5 on E-mf | the two branches, the tilt coefficient as a quadratic form, its check | `m5_71_3_meanfield.py`: [`branches`](../scripts/m5_71_3_meanfield.py#L432-L460), [`tilt_coefficient`](../scripts/m5_71_3_meanfield.py#L466-L487), [`tilt_check`](../scripts/m5_71_3_meanfield.py#L813-L829) |
| B2 on E-mf | the held minor orders | `m5_71_3_meanfield.py`: [`held_family`](../scripts/m5_71_3_meanfield.py#L314-L340) |
| pinned E-mf (C-18) | the threshold, the curvature, the order | `m5_71_3_meanfield.py`: [`pinned_threshold`](../scripts/m5_71_3_meanfield.py#L527-L539), [`pinned_curvature`](../scripts/m5_71_3_meanfield.py#L519-L524), [`pinned_order`](../scripts/m5_71_3_meanfield.py#L542-L549) |
| V of (E1) on E-mf | the Landau quartic about Q = 0 | `m5_71_3_meanfield.py`: [`iso_cumulants`](../scripts/m5_71_3_meanfield.py#L617-L635), [`landau_expansion`](../scripts/m5_71_3_meanfield.py#L638-L676), [`landau_claimed`](../scripts/m5_71_3_meanfield.py#L679-L685), [`landau_at_state`](../scripts/m5_71_3_meanfield.py#L688-L707) |
| the law (C-11) | the law rule | `m5_71_3_readers.py`: [`law_rule`](../scripts/m5_71_3_readers.py#L380-L411) |
| (F9) (C-21) | the block average | `m5_71_3_readers.py`: [`block_average`](../scripts/m5_71_3_readers.py#L415-L428) |
| section 4 (C-10) | the readers of B1 to B5 | `m5_71_3_readers.py`: [`read_B1`](../scripts/m5_71_3_readers.py#L468-L477), [`read_B2`](../scripts/m5_71_3_readers.py#L480-L526), [`read_B3`](../scripts/m5_71_3_readers.py#L529-L552), [`read_B5`](../scripts/m5_71_3_readers.py#L562-L593) |
| section 5 (C-12) | the comparison reader | `m5_71_3_readers.py`: [`read_term`](../scripts/m5_71_3_readers.py#L638-L683), [`expansion_from_energy`](../scripts/m5_71_3_readers.py#L723-L757) |
| section 6 (C-13) | the count reader | `m5_71_3_readers.py`: [`read_count`](../scripts/m5_71_3_readers.py#L761-L818) |
| section 14's routes | the step lists, frozen as data | `m5_71_3_readers.py`: [`ROUTES`](../scripts/m5_71_3_readers.py#L298-L321), [`route_status`](../scripts/m5_71_3_readers.py#L339-L355) |
| the words | the one function of the result files | `m5_71_3_readers.py`: [`words_from_files`](../scripts/m5_71_3_readers.py#L932-L993), [`GUARDS`](../scripts/m5_71_3_readers.py#L828-L834), [`claim_of`](../scripts/m5_71_3_readers.py#L846-L873) |
| section 10 | the checks | `m5_71_3_controls.py`: [`c_1`](../scripts/m5_71_3_controls.py#L162-L218), [`c_16`](../scripts/m5_71_3_controls.py#L614-L633), [`c_21`](../scripts/m5_71_3_controls.py#L724-L741) |
| section 11 | the driver: freeze, tries, parts, reads | `m5_71_3_run.py`: [`freeze`](../scripts/m5_71_3_run.py#L133-L148), [`run_checks`](../scripts/m5_71_3_run.py#L245-L287), [`run_sequence`](../scripts/m5_71_3_run.py#L335-L442), [`compare_reads`](../scripts/m5_71_3_run.py#L221-L241) |

## 4. The conditions and the law

The words per member, variant and kinetic term, each with the numbers behind it, what it rests on (§ 14's last column, with the amendment it depends on) and the expected word. Raw and projected columns sit side by side where both were read. Both values of $`\lambda`$ gave the same word everywhere; numbers that differ between them are printed per $`\lambda`$.

![The words of the record on the conditions and the law per member, variant and kinetic term (left); member U-five's tilt curvatures at the clock point against the charge, raw term (upper right) and projected term with the moving plane (lower right), with their leading forms](../plots/m5_71_3_conditions.png)

| Member, Variant | Item | Raw Term | Projected Term | Expected (Section 14) | Numbers Behind The Word | Rests On |
| --- | --- | --- | --- | --- | --- | --- |
| U-pin | B1 | MET | MET | MET (as expected) / MET (as expected) | 17 charges, smallest split 9.036e-06, rigid residual 0 (both terms) | B1 to B3: steps and the record; B5: a computed state, the least in the sector at fixed charge, route (Ub) |
| U-pin | B2 | MET | MET | MET (as expected) / MET (as expected) | one constant 1 on 73 points (both terms) | B1 to B3: steps and the record; B5: a computed state, the least in the sector at fixed charge, route (Ub) |
| U-pin | B3 | MET | MET | MET (as expected) / MET (as expected) | V_dd, the curvature along the split, 0.75 (both terms) | B1 to B3: steps and the record; B5: a computed state, the least in the sector at fixed charge, route (Ub) |
| U-pin | B4 | MET | MET | MET (as expected) / MET (as expected) | by the definitions (U3, U4, E4, E5) (both terms) | B1 to B3: steps and the record; B5: a computed state, the least in the sector at fixed charge, route (Ub) |
| U-pin | B5 | MET BY A STATED PIN | MET BY A STATED PIN | MET BY A STATED PIN (as expected) / MET BY A STATED PIN (as expected) | the constrained least is on the branch (both terms) | B1 to B3: steps and the record; B5: a computed state, the least in the sector at fixed charge, route (Ub) |
| U-pin | the law | THE LAW | THE LAW | THE LAW (as expected) / THE LAW (as expected) | exponent 0.500000000028, rate slope -5.688e-11 (both terms) | B1 to B3: steps and the record; B5: a computed state, the least in the sector at fixed charge, route (Ub) |
| U-chart | B1 | MET | MET | MET (as expected) / MET (as expected) | 17 charges, smallest split 9.036e-06, rigid residual 0 (both terms) | B5: a computed state, the rotor, route (Ub) |
| U-chart | B2 | MET | LACKS | MET (as expected) / LACKS (as expected) | raw: one constant 1 on 144 points ; projected: KE / (I W^2) from 0 to 1 on 144 points; zero I with KE > 0: 0; zero KE with I > 0: 71 | B5: a computed state, the rotor, route (Ub) |
| U-chart | B3 | MET | MET | MET (as expected) / MET (as expected) | V_dd, the curvature along the split, 0.75 (both terms) | B5: a computed state, the rotor, route (Ub) |
| U-chart | B4 | MET | MET | MET (as expected) / MET (as expected) | by the definitions (U3, U4, E4, E5) (both terms) | B5: a computed state, the rotor, route (Ub) |
| U-chart | B5 | LACKS | MET | LACKS (as expected) / MET (as expected) | raw: smallest tilt curvature -0.4204; the selected state is a saddle along a tilt ; projected: smallest tilt curvature 1.360e-07 (3 charges read; it scales with the charge) | B5: a computed state, the rotor, route (Ub); amendment 1, point 1 |
| U-chart | the law | THE LAW | THE LAW | THE LAW (as expected) / THE LAW (as expected) | exponent 0.500000000028, rate slope -5.688e-11 (both terms) | B5: a computed state, the rotor, route (Ub) |
| U-five | B5 | LACKS | MET | LACKS (as expected) / MET (as expected) | raw: smallest tilt curvature -0.4204; the selected state is a saddle along a tilt ; projected: smallest tilt curvature 1.360e-07 (3 charges read; it scales with the charge) | a computed state, the Hessian at finite charge; its leading value by steps, route (Ua) |
| U under R-kin | B2 | LACKS |  | LACKS (as expected) | the kinetic energy vanishes on the family | steps, route (Uc) |
| E-mech pinned (s2) | B1 | MET | not read | MET (as expected) | lam 0.25: 17 charges, smallest split 0.5, rigid residual 1.110e-16<br>lam 0.3: 17 charges, smallest split 0.6, rigid residual 5.551e-17 | steps, route (Da) |
| E-mech pinned (s2) | B2 | LACKS | not read | LACKS (as expected) | KE / (I W^2) from 1 to 100 on 11 points; zero I with KE > 0: 1; zero KE with I > 0: 0 (both lam) | steps, route (Da) |
| E-mech pinned (s2) | B3 | LACKS | not read | LACKS (as expected) | lam 0.25: split at J = 0: 0.5<br>lam 0.3: split at J = 0: 0.6 | steps, route (Da) |
| E-mech pinned (s2) | B4 | MET | not read | MET (as expected) | by the definitions (U3, U4, E4, E5) (both lam) | steps, route (Da) |
| E-mech pinned (s2) | B5 | MET BY A STATED PIN | not read | MET BY A STATED PIN (as expected) | the constrained least is on the branch (both lam) | steps, route (Da) |
| E-mech pinned (s2) | the law | FIXED AT EVERY CHARGE | not read | FIXED AT EVERY CHARGE (as expected) | lam 0.25: split 0.5 at all 17 charges<br>lam 0.3: split 0.6 at all 17 charges | steps, route (Da) |
| E-mech pinned (s1) | B2 | NOT READ | not read | NOT READ (as expected) | the split takes one value (both lam) | steps, route (Da) |
| E-mech free (s2) | B1 | MET | MET | MET (as expected) / MET (as expected) | lam 0.25: 17 charges, smallest split 0.5, rigid residual 1.110e-16<br>lam 0.3: 17 charges, smallest split 0.6, rigid residual 5.551e-17 (both terms) | steps, route (Db), with the carry-over of (Ra) |
| E-mech free (s2) | B2 | LACKS | LACKS | LACKS (as expected) / LACKS (as expected) | KE / (I W^2) from 1 to 100 on 11 points; zero I with KE > 0: 1; zero KE with I > 0: 0 (both lam) (both terms) | steps, route (Db), with the carry-over of (Ra) |
| E-mech free (s2) | B3 | LACKS | LACKS | LACKS (as expected) / LACKS (as expected) | lam 0.25: split at J = 0: 0.5<br>lam 0.3: split at J = 0: 0.6 (both terms) | steps, route (Db), with the carry-over of (Ra) |
| E-mech free (s2) | B4 | MET | MET | MET (as expected) / MET (as expected) | by the definitions (U3, U4, E4, E5) (both lam) (both terms) | steps, route (Db), with the carry-over of (Ra) |
| E-mech free (s2) | B5 | LACKS | MET | LACKS (as expected) / MET (as expected) | raw: lam 0.25: rotor energy / branch energy 1/6.25 at J = 1.000e-06, 0.001, 1<br>lam 0.3: rotor energy / branch energy 1/4.694 at J = 1.000e-06, 0.001, 1 ; projected: lam 0.25: smallest tilt curvature 2.000e-20 (17 charges read; it scales with the charge)<br>lam 0.3: smallest tilt curvature 1.389e-20 (17 charges read; it scales with the charge) | steps, route (Db), with the carry-over of (Ra) |
| E-mech free (s2) | the law | FIXED AT EVERY CHARGE | FIXED AT EVERY CHARGE | FIXED AT EVERY CHARGE (as expected) / FIXED AT EVERY CHARGE (as expected) | lam 0.25: split 0.5 at all 17 charges<br>lam 0.3: split 0.6 at all 17 charges (both terms) | steps, route (Db), with the carry-over of (Ra) |
| E-mech free (s1) | B2 | NOT READ | NOT READ | NOT READ (as expected) / NOT READ (as expected) | the split takes one value (both lam) (both terms) | steps, route (Db), with the carry-over of (Ra) |
| E-mf pinned | B1 | LACKS | not read | LACKS (as expected) | uniaxial about e_L at all 17 charges (both lam) | steps, route (Hb), with the closed-form threshold |
| E-mf pinned | B2 | LACKS | not read | LACKS (as expected) | KE / (I W^2) from 1.562 to 56.25 on 7 points; zero I with KE > 0: 1; zero KE with I > 0: 0 (both lam) | steps, route (Hb), with the closed-form threshold |
| E-mf pinned | B3 | MET | not read | MET (as expected) | lam 0.25: m_b^2 of (E10), the curvature in the field's coordinate, 0.479167; along the split itself (t / lam^2 - 1) / 2 = 0.46<br>lam 0.3: m_b^2 of (E10), the curvature in the field's coordinate, 0.25; along the split itself (t / lam^2 - 1) / 2 = 0.1667 | steps, route (Hb), with the closed-form threshold; amendment 2 (read 2: no word) |
| E-mf pinned | B4 | MET | not read | MET (as expected) | by the definitions (U3, U4, E4, E5) (both lam) | steps, route (Hb), with the closed-form threshold |
| E-mf pinned | B5 | MET BY A STATED PIN | not read | MET BY A STATED PIN (as expected) | the constrained least is on the branch (both lam) | steps, route (Hb), with the closed-form threshold |
| E-mf pinned | the law | ZERO AT EVERY CHARGE | not read | ZERO AT EVERY CHARGE (as expected) | split 0 at all 17 charges; within the pin r = 8 lam^2 at every phase, so the weight is the static one (both lam) | steps, route (Hb), with the closed-form threshold |
| E-mf free | B1 | LACKS | LACKS | LACKS (as expected) / LACKS (as expected) | uniaxial about e_L at all 17 charges (both lam) (both terms) | B1 and the law: a computed bound; B5: computed states, the two branches, route (Hc); B2, B3: steps and the record; amendment 1, point 3, amendment 2 (read 2: no word) |
| E-mf free | B2 | LACKS | LACKS | LACKS (as expected) / LACKS (as expected) | raw: lam 0.25: KE / (I W^2) from 12.11 to 504.3 on 6 points; zero I with KE > 0: 1; zero KE with I > 0: 0<br>lam 0.3: KE / (I W^2) from 14.6 to 628.5 on 6 points; zero I with KE > 0: 1; zero KE with I > 0: 0 ; projected: lam 0.25: KE / (I W^2) from 4.758 to 218.4 on 6 points; zero I with KE > 0: 1; zero KE with I > 0: 0<br>lam 0.3: KE / (I W^2) from 6.888 to 311.8 on 6 points; zero I with KE > 0: 1; zero KE with I > 0: 0 | B1 and the law: a computed bound; B5: computed states, the two branches, route (Hc); B2, B3: steps and the record; amendment 1, point 2, amendment 2 (read 2: no word) |
| E-mf free | B3 | MET | MET | MET (as expected) / MET (as expected) | lam 0.25: m_b^2 of (E10), the curvature in the field's coordinate, 0.611398<br>lam 0.3: m_b^2 of (E10), the curvature in the field's coordinate, 0.144835 (both terms) | B1 and the law: a computed bound; B5: computed states, the two branches, route (Hc); B2, B3: steps and the record; amendment 2 (read 2: no word) |
| E-mf free | B4 | MET | MET | MET (as expected) / MET (as expected) | by the definitions (U3, U4, E4, E5) (both lam) (both terms) | B1 and the law: a computed bound; B5: computed states, the two branches, route (Hc); B2, B3: steps and the record; amendment 2 (read 2: no word) |
| E-mf free | B5 | LACKS | MET | LACKS (as expected) / MET (as expected) | raw: lam 0.25: smallest tilt curvature -1.235e-06 (c J^2 at J = 1e-3, 17 charges read); the selected state is a saddle along a tilt<br>lam 0.3: smallest tilt curvature -6.606e-07 (c J^2 at J = 1e-3, 17 charges read); the selected state is a saddle along a tilt ; projected: lam 0.25: smallest tilt curvature 2.197e-20 (17 charges read; it scales with the charge)<br>lam 0.3: smallest tilt curvature 1.530e-20 (17 charges read; it scales with the charge) | B1 and the law: a computed bound; B5: computed states, the two branches, route (Hc); B2, B3: steps and the record; amendment 1, point 2, amendment 2 (read 2: no word) |
| E-mf free | the law | ZERO AT EVERY CHARGE | ZERO AT EVERY CHARGE | ZERO AT EVERY CHARGE (as expected) / ZERO AT EVERY CHARGE (as expected) | split 0 at all 17 charges (f6); the curvature bound positive (ladder of 12 rates) (both lam) (both terms) | B1 and the law: a computed bound; B5: computed states, the two branches, route (Hc); B2, B3: steps and the record; amendment 1, point 3, amendment 2 (read 2: no word) |

**The projected column and the clock.** The author's reading of 2026-12-16 is the author's: "only the turn about the long axis is the charge-carrying phase", so the projected column "is the one we will compare with the clock". The words of the plan stay on the raw term (question 1 of § 12, whose default stood). Where both columns were read they differ only on B2 of U-chart (raw MET, projected LACKS) and on B5 of U-chart, U-five, E-mech free and E-mf free (raw LACKS, projected MET); on U-pin they agree word for word, and on every member of entities the law word is the same under both terms (FIXED AT EVERY CHARGE on E-mech, ZERO AT EVERY CHARGE on E-mf).

**Printed beside B5 with free axes, with no word.** M5.71.2's default inertia of an entity, the moments (1.0, 1.7, 2.2), put $`c`$ at the largest moment, so B5 was met with free axes there; under the raw term of this task the long axis carries the smallest moment (§ 8).

**Why the entities do not give the law, as the record reads it.** On E-mech the coupling (G5) is least at equal phases modulo $`\pi`$, so the selected set has full coherence and the split $`2 \lambda`$ at every charge, $`J = 0`$ included (B3 LACKS, the law FIXED AT EVERY CHARGE). On E-mf the weight is invariant about $`e_L`$ when the director lies along it (f6), so the minor order about $`e_L`$ stays zero while its curvature stays positive at every rate up to the rate of $`J = 10^{-3}`$ (B1 LACKS, the law ZERO AT EVERY CHARGE). The numbers at $`J = 10^{-3}`$ against the field's (§ 6 of the plan), in two normalizations that the columns do not share: the entities' in the entity normalization (long eigenvalue $`\tfrac{2}{3}`$), with $`J`$ the charge per entity ($`I_c \Omega`$ on E-mech, $`\Omega \langle r \rangle`$ on E-mf); the field's on the chart (long eigenvalue 1), with $`J = 2 I \Omega`$, $`I = \delta^{2}`$ in the convention of (F5). In the entity normalization the field's split is $`\tfrac{2}{3}`$ of the chart's, and its charge at the same rate $`\tfrac{4}{9}`$ of the chart's; the columns are not to be compared as they stand.

| Member, Variant (Entity Normalization; J Per Entity: I_c W, Or W Times The Mean Of r) | J | Split | Rate | The Field, U-Pin (Chart Normalization; J = 2 I W): Split, Rate |
| --- | --- | --- | --- | --- |
| E-mech free, projected, s2, lam=0.25 | 0.001 | 0.5 | 0.002 | 0.0285766, 0.612278 |
| E-mech free, projected, s2, lam=0.3 | 0.001 | 0.6 | 0.00138889 | 0.0285766, 0.612278 |
| E-mech free, raw, s2, lam=0.25 | 0.001 | 0.5 | 0.002 | 0.0285766, 0.612278 |
| E-mech free, raw, s2, lam=0.3 | 0.001 | 0.6 | 0.00138889 | 0.0285766, 0.612278 |
| E-mech pinned, raw, s2, lam=0.25 | 0.001 | 0.5 | 0.002 | 0.0285766, 0.612278 |
| E-mech pinned, raw, s2, lam=0.3 | 0.001 | 0.6 | 0.00138889 | 0.0285766, 0.612278 |
| E-mf free, projected, lam=0.25 | 0.001 | 0 | 0.00254169 | 0.0285766, 0.612278 |
| E-mf free, projected, lam=0.3 | 0.001 | 0 | 0.00178121 | 0.0285766, 0.612278 |
| E-mf free, raw, lam=0.25 | 0.001 | 0 | 0.00110311 | 0.0285766, 0.612278 |
| E-mf free, raw, lam=0.3 | 0.001 | 0 | 8.84581e-04 | 0.0285766, 0.612278 |
| E-mf pinned, raw, lam=0.25 | 0.001 | 0 | 0.002 | 0.0285766, 0.612278 |
| E-mf pinned, raw, lam=0.3 | 0.001 | 0 | 0.00138889 | 0.0285766, 0.612278 |

## 5. The global least-energy states and the tilt curvatures at finite charge

Every global reading takes the lowest of the converged starts and of the clock state itself, with energies $`E_J - V_{\mathrm{vac}}`$ compared at 50 digits; a start is kept when its Newton polish converged in the directions free of the turn about $`e_L`$, and a start that returned itself, left its sector, stopped on a cap or failed the gradient test is discarded and counted.

| Variant | Charges | Starts Kept | Discarded | The Global Least | Eigenvalue On e_L | Energy Against The Branch |
| --- | --- | --- | --- | --- | --- | --- |
| U-pin, raw | 17 charges, 1e-10 to 1e-3 | 17 to 20 of 20 | 18 | the clock at every charge | 1 | 0 (the clock) |
| U-pin, projected | 17 charges, 1e-10 to 1e-3 | 17 to 20 of 20 | 19 | the clock at every charge | 1 | 0 (the clock) |
| U-chart, raw | 17 charges, 1e-10 to 1e-3 | 17 to 20 of 20 | 10 | a state about another axis at every charge (the rotor) | -0.5 | below the branch by 6.124e-11 at J = 1e-10, 6.122e-04 at 1e-3 |
| U-chart, projected | 17 charges, 1e-10 to 1e-3 | 16 to 20 of 20 | 16 | the clock at every charge | 1 | 0 (the clock) |
| U-five, raw | J = 1e-06 | 20 of 20 | 0 | the rotor (another axis) | -0.5 | below the clock by 6.124e-07 (resolution 6.124e-19) |
| U-five, raw | J = 0.0001 | 20 of 20 | 0 | the rotor (another axis) | -0.5 | below the clock by 6.124e-05 (resolution 6.124e-17) |
| U-five, raw | J = 0.01 | 20 of 20 | 0 | the rotor (another axis) | -0.499998 | below the clock by 0.006108 (resolution 6.119e-15) |
| U-five, projected | J = 1e-06 | 20 of 20 | 0 | the clock | 1 | 0 (the clock) |
| U-five, projected | J = 0.0001 | 20 of 20 | 0 | the clock | 0.999978 | 0 (the clock) |
| U-five, projected | J = 0.01 | 20 of 20 | 0 | the clock | 0.997815 | 0 (the clock) |
| E-mech free, raw, s2, lam=0.25 | J = 1e-6, 1e-3, 1 | closed forms | 0 | the rotor about a |  | the rotor's kinetic energy / the branch's 0.16 (raw moments) |
| E-mech free, projected, s2, lam=0.25 | J = 1e-6, 1e-3, 1 | closed forms | 0 | the clock (B5 read on the branch) |  | the rotor's kinetic energy / the branch's 0.16 (raw moments); printed under this key, the B5 record reads the projected term on the branch |
| E-mech free, raw, s2, lam=0.3 | J = 1e-6, 1e-3, 1 | closed forms | 0 | the rotor about a |  | the rotor's kinetic energy / the branch's 0.213 (raw moments) |
| E-mech free, projected, s2, lam=0.3 | J = 1e-6, 1e-3, 1 | closed forms | 0 | the clock (B5 read on the branch) |  | the rotor's kinetic energy / the branch's 0.213 (raw moments); printed under this key, the B5 record reads the projected term on the branch |
| E-mf free, lam 0.25, raw | 17 charges | the solver and the changes | 0 | director orthogonal to e_L lower at 17 of 17 charges, ties 0 |  | orthogonal minus along at J = 1e-4: -2.914e-09 (leading form -2.914e-09) |
| E-mf free, lam 0.25, projected | 17 charges | the solver and the changes | 0 | director along e_L lower at 17 of 17 charges, ties 0 |  | orthogonal minus along at J = 1e-4: 8.113e-08 (leading form 8.113e-08) |
| E-mf free, lam 0.3, raw | 17 charges | the solver and the changes | 0 | director orthogonal to e_L lower at 17 of 17 charges, ties 0 |  | orthogonal minus along at J = 1e-4: -1.891e-09 (leading form -1.891e-09) |
| E-mf free, lam 0.3, projected | 17 charges | the solver and the changes | 0 | director along e_L lower at 17 of 17 charges, ties 0 |  | orthogonal minus along at J = 1e-4: 5.415e-08 (leading form 5.415e-08) |

The printed global state of E-mech with free axes repeats, under the projected key, the raw term's comparison with the rotor (the kinetic energy of the rotor about $`a`$ is 0.16 of the branch's at $`\lambda = 0.25`$ and 0.213 at 0.30, from the raw moments); the B5 record of that variant reads the projected term, under which the rotor carries no charge and the least energy at fixed charge is $`J^{2} / (2 I_c \cos^{2} \varphi)`$, least at zero tilt.

**U-five at the clock point** ((Ua), at the three charges of § 11, coordinates orthonormal for $`\mathrm{tr}(dQ \ dQ)`$: $`S`$, the split, the phase about $`e_L`$, the two tilts). The exact Hessian against central differences at 60 digits:

| Term | J | Clock Split | Clock Rate | Tilt Curvatures | Phase Entry | Differences Against Exact |
| --- | --- | --- | --- | --- | --- | --- |
| raw | 1e-06 | 9.03602e-04 | 0.6123723 | -0.375452, -0.374548 | 3.000e-12 | 2.500e-12 |
| raw | 0.0001 | 0.00903609 | 0.612363 | -0.37952, -0.370484 | 3.000e-12 | 2.500e-12 |
| raw | 0.01 | 0.0904303 | 0.6114239 | -0.42042, -0.32999 | 2.995e-12 | 2.497e-12 |
| projected | 1e-06 | 9.03602e-04 | 0.6123723 | 1.36001e-07, 1.36165e-07 | 3.000e-12 | 2.500e-12 |
| projected | 0.0001 | 0.00903609 | 0.612363 | 1.35270e-05, 1.36910e-05 | 3.000e-12 | 2.500e-12 |
| projected | 0.01 | 0.0904303 | 0.6114239 | 0.00128582, 0.00145102 | 2.995e-12 | 2.497e-12 |

The leading form of each diagonal entry, a limit taken in sympy from the exact Hessian along the clock's expansion:

| Term | Leading Diagonal (S, Split, Phase, Tilt, Tilt) |
| --- | --- |
| raw | $`\frac{5}{2}`$, $`6`$, $`0`$, $`- \frac{3}{8}`$, $`- \frac{3}{8}`$ |
| projected | $`\frac{5}{2}`$, $`6`$, $`0`$, $`\frac{\sqrt{6} J}{18}`$, $`\frac{\sqrt{6} J}{18}`$ |

The raw term's tilt entry $`-V_{\delta\delta}/2 = -3/8`$ is the audit's value of the plan; the projected term's tilt entry $`2 \Omega_c J / 9 S_0^{2} = \sqrt{6} J / 18`$ is positive and vanishes with the charge. Under the fixed plane no tilt curvature was computed; the inertias of the chart's clock tensor ($`S = 1`$, $`\delta = 0.1`$) tilted off $`e_L`$ were printed and match the plan's probe P10:

| Tilt (rad) | Raw | Projected, Moving Plane | Projected, Fixed Plane | Plan Time (P10) |
| --- | --- | --- | --- | --- |
| 0.0 | 0.01 | 0.01 | 0.01 | 0.01, 0.01, 0.01 |
| 0.2 | 0.1044 | 0.009605 | 0.02472 | 0.1044, 0.0096, 0.0247 |
| 0.5 | 0.5599 | 0.007702 | 0.1877 | 0.5599, 0.0077, 0.1877 |

**E-mf at finite charge.** The response of $`m_b^{2}`$ of (E10) and of the long-axis order $`s`$, and the response to the rate at zero rate (covariances under the static weight and one linear solve), the ladder of 12 finite rates above the resolution bound (amendment 1, point 3), and the tilt coefficient $`c`$ of the fixed-charge potential, whose tilt curvature is $`c J^{2}`$ at leading order, read as a quadratic form in the axis, $`c = -(M_{xx} - M_{zz}) / M_{zz}^{2}`$ with $`\langle r \rangle_e = e^{T} M e`$ (amendment 2):

| Lam, Term | m_b^2 Of (E10) At W = 0 | s At W = 0 | J / W At Zero Rate | d m_b^2 / d W^2 | d s / d W^2 | d Split / d W^2 | Ladder (12 Rates), Least m_b^2 | Tilt Coefficient c |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lam 0.25, raw | 0.6113984069 | 0.7028926599 | 0.9065287647 | -2.67435 | -0.8737 | -1.722e-16 | 2.772e-04 to 0.001103; least 0.6113951526 | -1.2353538 |
| lam 0.25, projected | 0.6113984069 | 0.7028926599 | 0.3934386662 | 0.542715 | 0.231469 | 3.401e-17 | 6.934e-04 to 0.002542; least 0.6113986679 | 2.1974885 |
| lam 0.3, raw | 0.1448348832 | 0.7029545627 | 1.130479256 | -2.97147 | -0.841085 | -6.192e-16 | 2.666e-04 to 8.846e-04; least 0.144832558 | -0.66063546 |
| lam 0.3, projected | 0.1448348832 | 0.7029545627 | 0.561415329 | 0.82043 | 0.33122 | 2.714e-16 | 5.779e-04 to 0.001781; least 0.1448351571 | 1.5296403 |

The tilt coefficient against potential differences from the fixed-charge solver at $`J = 10^{-2}`$ (amendment 1, point 2):

| Lam, Term | Tilt (rad) | J | Potential Difference | Leading Form | Relative Deviation | Bar |
| --- | --- | --- | --- | --- | --- | --- |
| lam 0.25, raw | 0.05 | 0.01 | -1.53799e-07 | -1.54419e-07 | 0.00402 | 0.0262 |
| lam 0.25, raw | 0.025 | 0.01 | -3.85543e-08 | -3.86048e-08 | 0.00131 | 0.00747 |
| lam 0.25, projected | 0.05 | 0.01 | 2.74974e-07 | 2.74686e-07 | 0.00105 | 0.0315 |
| lam 0.25, projected | 0.025 | 0.01 | 6.86751e-08 | 6.86715e-08 | 5.25e-05 | 0.0127 |
| lam 0.3, raw | 0.05 | 0.01 | -8.23392e-08 | -8.25794e-08 | 0.00291 | 0.0258 |
| lam 0.3, raw | 0.025 | 0.01 | -2.06265e-08 | -2.06449e-08 | 8.92e-04 | 0.00703 |
| lam 0.3, projected | 0.05 | 0.01 | 1.91418e-07 | 1.91205e-07 | 0.00111 | 0.0282 |
| lam 0.3, projected | 0.025 | 0.01 | 4.78073e-08 | 4.78013e-08 | 1.26e-04 | 0.00942 |

With pinned axes $`r = 8 \lambda^{2}`$ at every phase, so the weight at every rate is the static one and nothing responds to the rate; the pinned minor order is zero at both $`\lambda`$ (printed $`-8.3 \times 10^{-17}`$ and $`-5.6 \times 10^{-17}`$).

**The curvature that B3 reads on E-mf.** It is $`m_b^{2}`$ of (E10), the curvature of the mean-field potential in the field's coordinate along $`T_{xx} - T_{yy}`$: 0.6114 and 0.1448 with free axes, and with pinned axes $`1 - \lambda^{2} / t`$, 0.4792 and 0.25. With pinned axes the curvature along the split itself, from the threshold equation of the plan's probe P7, is $`(t / \lambda^{2} - 1) / 2`$: 0.46 at $`\lambda = 0.25`$ and 0.167 at 0.30 (computed by the report). Both have the sign B3 reads; neither is U's $`V_{\delta\delta} = 3/4`$, the curvature of the chart's potential along $`\delta`$, and the numbers are not to be compared with it.

![The response of E-mf's minor curvature (left) and long-axis order (right) to the rate, free axes: the ladder of 12 finite rates against the derivative at zero rate (dashed), per lambda and kinetic term; pinned axes do not respond](../plots/m5_71_3_meanfield.png)

## 6. The comparison, term by term

Coefficients in both normalizations. In the chart's normalization $`Q_{\mathrm{chart}} = \tfrac{3}{2} \ T`$ an invariant quadratic in the tensor is $`\tfrac{9}{4}`$ times the entity's, so its coefficient is $`\tfrac{4}{9}`$ times (cubic $`\tfrac{8}{27}`$, quartic $`\tfrac{16}{81}`$); member U is itself in the chart's normalization. The record's description of the gradient term writes "(chart: x 9/4)", the factor of the invariant.

| Member | Term | Word | Expected (Section 14) | Order | Coefficient (Entity) | Coefficient (Chart) | Why, And What Is Printed Beside | Guards |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| U | R-can | REPRODUCES | REPRODUCES (as expected) | exact | $`\frac{9}{4}`$ | $`1`$ |  | C-12 |
| U | R-kin | DIFFERS | DIFFERS (as expected) | exact |  |  | the term is absent at the stated order (its coefficient zero as an identity) | C-12 |
| U | R-pot | DIFFERS | DIFFERS (as expected) | exact |  |  | present with another invariant | C-12 |
| U | R-curv | printed: not reached (the member is uniform) | no word (the cell reads: not reached (uniform)) |  |  |  |  |  |
| U | gradient | printed: not reached (the member is uniform) | no word (the cell reads: not reached) |  |  |  |  |  |
| U | V(E1) | REPRODUCES | REPRODUCES (as expected) | exact | A/2, -B/3, C/4: below |  |  | C-12 |
| E-mech | R-can | REPRODUCES | REPRODUCES (as expected) | exact, per site | $`1`$ | $`\frac{4}{9}`$ | beside: the block average's (1/2) tr of the rate squared is 4 lam^2 c_theta^2 W^2 against 4 lam^2 W^2 per entity; the incoherent part 4 lam^2 (1 - c_theta^2) W^2 | C-1, C-12 |
| E-mech | gradient | REPRODUCES | REPRODUCES (as expected) | a^2 | $`K a^{2}`$ | $`\frac{4 K a^{2}}{9}`$ | on coherent textures (entity normalization) | C-1, C-6, C-7, C-12 |
| E-mech | R-curv | DIFFERS | DIFFERS (as expected) | every order |  |  | the term is absent at the stated order (the structural step, every order) | C-1, C-6, C-7, C-12 |
| E-mech | R-kin | DIFFERS | DIFFERS (as expected) | every order |  |  | the term is absent at the stated order (its coefficient zero as an identity) | C-1, C-12, C-20 |
| E-mech | R-pot | DIFFERS | DIFFERS (as expected) | exact |  |  | the term is absent at the stated order (its coefficient zero as an identity) | C-1, C-12 |
| E-mech | V(E1) | DIFFERS | DIFFERS (as expected) | exact |  |  |  | C-1, C-12 |
| E-mf | R-can | DIFFERS | DIFFERS (as expected) | exact |  |  | the term is absent at the stated order (its coefficient zero as an identity) | C-1, C-12 |
| E-mf | gradient | REPRODUCES | REPRODUCES (as expected) | a^2 | $`K a^{2}`$ | $`\frac{4 K a^{2}}{9}`$ | its numerical side is E-mech's, with Q in place of T: a link, (Hd) | C-1, C-6, C-12 |
| E-mf | R-curv | DIFFERS | DIFFERS (as expected) | every order |  |  | the term is absent at the stated order (the structural step, every order) | C-1, C-6, C-7, C-12 |
| E-mf | R-kin | DIFFERS | DIFFERS (as expected) | every order |  |  | the term is absent at the stated order (its coefficient zero as an identity) | C-1, C-12, C-20 |
| E-mf | R-pot | DIFFERS | DIFFERS (as expected) | exact |  |  | present with another invariant | C-1, C-12 |
| E-mf | V(E1) | printed, no word | no word (the cell reads: the review's form at quartic order, coefficients relaxed) | fourth order in Q, about Q = 0 | A/2, -B/3, C/4: below |  | the run's word function gave REPRODUCES; the page withholds it (section 11): coefficients below, free axes only | C-1, C-12 |

**The gradient term and its anisotropy.** The built coefficient on a plane wave equals (G7)'s within $`10^{-12}`$ at both $`\lambda`$; the one-wavelength sums at $`L`$ = 16 to 1024 extrapolate to it, per $`\lambda`$, within the relative differences below, the remainder falling with the slopes beside. At order $`a^{4}`$ the bond carries $`-(K a^{4} / 24) \sum_\mu \partial_\mu^{2} T : \partial_\mu^{2} T`$, a cubic anisotropy, printed. On E-mf the gradient term's numerical side is E-mech's identity with $`Q`$ in place of $`T`$, a link (route (Hd)); the record's numerical flag for that term is empty.

| Lam | Built Coefficient (Plane Wave) | Axis Wave: Relative Difference | Its Slope | Diagonal Wave: Relative Difference | Its Slope | Per-Bond Series, a^2 And a^4 |
| --- | --- | --- | --- | --- | --- | --- |
| 0.25 | 0.450255102 | 7.42e-13 | 1.9972 | 4.39e-12 | 1.9993 | -353/784, 34625/460992 |
| 0.3 | 0.5153061224 | 1.59e-12 | 1.9971 | 6.61e-12 | 1.9993 | -101/196, 264857/2881200 |

**V of (E1) on E-mf: printed, with no word.** The step Hl was added to the routes after the scripts had given words end to end, on a decision of the run that read § 1 ("with the words of § 5") as enough; it is in neither amendment. § 11 of the plan: "the routes are not changed after the first step of a derivation is written; a part found necessary afterwards is added as printed, with no word". The page takes that stricter reading: the run's word function gave REPRODUCES on this term, and the page withholds it. The coefficients stay, as printed numbers. They belong to free axes: no expansion was made for pinned axes. The mean-field potential expanded about $`Q = 0`$ to fourth order from the isotropic averages of the entity's tensor gives

```math
A = U \left( \frac{t}{c_2} - 1 \right) , \qquad B = \frac{U \ t \ c_3}{2 c_2^{3}} , \qquad C = U \ t \left( \frac{c_3^{2}}{12 c_2^{5}} - \frac{k_4}{6 c_2^{4}} \right) , \qquad c_2 = \tfrac{1}{5} \left( \tfrac{2}{3} + 2 \lambda^{2} \right)
```

with $`c_3`$ and $`k_4`$ the isotropic third moment and fourth cumulant of $`\Lambda : T`$ as the record defines them. Evaluated at $`U = 6 K = 1`$, $`t = 0.12`$, with the exact potential at the ordered state beside:

| Lam | A | B | C | Chart: A, B, C | At The State: Exact, Quartic, Beyond | Norm Of Q There |
| --- | --- | --- | --- | --- | --- | --- |
| 0.25 | -0.242105 | 0.503864 | 0.795474 | -0.1076, 0.14929, 0.15713 | -0.028037, -0.031258, 0.0032209 | 0.57391 |
| 0.3 | -0.291339 | 0.178887 | 0.61291 | -0.12948, 0.053003, 0.12107 | -0.030394, -0.035962, 0.0055674 | 0.57396 |

The record's sentence beside the run's word, in its words: "at fourth order about Q = 0 every rotation-invariant potential of a symmetric traceless tensor has the three invariants of (E1) (tr Q^4 = (tr Q^2)^2 / 2), so the word certifies the coefficients A, B, C as functions of lam, K and k_B T / U, not the form; M5.71.1's relaxed quartic is an expansion about the ordered state, another expansion". And: "the ordered state of this member is not near Q = 0: the word for V of (E1) holds for the expansion about Q = 0 at fourth order, not at the state". At the state the orders beyond the fourth are of the size of the column "Beyond" (0.0032 against a quartic term of 0.0216 at $`\lambda = 0.25`$).

**The convention** (the plan's section on the author's answers). The potential of record has its minimum at the spectrum $`(g, 1, \delta, 0)`$, with a static minor split $`\delta`$ on the spatial block; the author's convention of 2026-12-13, $`(g, 1, \varepsilon \pm \delta / 2)`$ with $`\delta = 0`$ in the static vacuum, has none. The comparison object stayed the action of record: the spatial target $`\delta`$ reads NOT PRODUCED on every member of entities (E-mech's own static split is $`2 \lambda`$, E-mf's zero). The difference between the two conventions is the author's change of the vacuum, not a result of this task.

## 7. The count, and the test of value

The count per input, against the review's field and against the action of record, and the outcome per member and variant. Member U is the field's own count, printed as the reference. Against the review's field, the inputs $`A`$, $`B`$, $`C`$ of E-mf rest on the term the page prints with no word (§ 6), so they read NOT DECIDED, and so do the four outcomes of E-mf against that list (§ 6 of the plan: NOT DECIDED when "a step NOT SHOWN, or a check not met, on which the outcome depends"); the run's word function gave REPLACED and DOES NOT GIVE THE LAW there, printed beside, and its count had reused the free-axis coefficients for pinned axes. The four outcomes of E-mf against the action of record do not read that term and stand. Read 2's outcomes are printed beside.

| Member, Variant | List | Per Input | Outcome | Expected | The Run's Word Function | Read 2 |
| --- | --- | --- | --- | --- | --- | --- |
| U | both | the field's own count (the reference) | the reference | the reference |  |  |
| E-mech pinned lam 0.25 | the review's field | A NOT PRODUCED, B NOT PRODUCED, C NOT PRODUCED, kinetic normalization REPLACED, gradient stiffness REPLACED (stiffness = K a^2) | DOES NOT GIVE THE LAW | DOES NOT GIVE THE LAW | DOES NOT GIVE THE LAW | DOES NOT GIVE THE LAW |
| E-mech pinned lam 0.25 | the action of record | w NOT PRODUCED, c2 NOT PRODUCED, delta NOT PRODUCED, g UNTOUCHED, g sign UNTOUCHED | DOES NOT GIVE THE LAW | DOES NOT GIVE THE LAW | DOES NOT GIVE THE LAW | DOES NOT GIVE THE LAW |
| E-mech pinned lam 0.3 | the review's field | A NOT PRODUCED, B NOT PRODUCED, C NOT PRODUCED, kinetic normalization REPLACED, gradient stiffness REPLACED (stiffness = K a^2) | DOES NOT GIVE THE LAW | DOES NOT GIVE THE LAW | DOES NOT GIVE THE LAW | DOES NOT GIVE THE LAW |
| E-mech pinned lam 0.3 | the action of record | w NOT PRODUCED, c2 NOT PRODUCED, delta NOT PRODUCED, g UNTOUCHED, g sign UNTOUCHED | DOES NOT GIVE THE LAW | DOES NOT GIVE THE LAW | DOES NOT GIVE THE LAW | DOES NOT GIVE THE LAW |
| E-mech free lam 0.25 | the review's field | A NOT PRODUCED, B NOT PRODUCED, C NOT PRODUCED, kinetic normalization REPLACED, gradient stiffness REPLACED (stiffness = K a^2) | DOES NOT GIVE THE LAW | DOES NOT GIVE THE LAW | DOES NOT GIVE THE LAW | DOES NOT GIVE THE LAW |
| E-mech free lam 0.25 | the action of record | w NOT PRODUCED, c2 NOT PRODUCED, delta NOT PRODUCED, g UNTOUCHED, g sign UNTOUCHED | DOES NOT GIVE THE LAW | DOES NOT GIVE THE LAW | DOES NOT GIVE THE LAW | DOES NOT GIVE THE LAW |
| E-mech free lam 0.3 | the review's field | A NOT PRODUCED, B NOT PRODUCED, C NOT PRODUCED, kinetic normalization REPLACED, gradient stiffness REPLACED (stiffness = K a^2) | DOES NOT GIVE THE LAW | DOES NOT GIVE THE LAW | DOES NOT GIVE THE LAW | DOES NOT GIVE THE LAW |
| E-mech free lam 0.3 | the action of record | w NOT PRODUCED, c2 NOT PRODUCED, delta NOT PRODUCED, g UNTOUCHED, g sign UNTOUCHED | DOES NOT GIVE THE LAW | DOES NOT GIVE THE LAW | DOES NOT GIVE THE LAW | DOES NOT GIVE THE LAW |
| E-mf pinned lam 0.25 | the review's field | kinetic normalization NOT PRODUCED, A NOT DECIDED, B NOT DECIDED, C NOT DECIDED, gradient stiffness REPLACED | NOT DECIDED | DOES NOT GIVE THE LAW | DOES NOT GIVE THE LAW (withheld by the page) | DOES NOT GIVE THE LAW |
| E-mf pinned lam 0.25 | the action of record | w NOT PRODUCED, c2 NOT PRODUCED, delta NOT PRODUCED, g UNTOUCHED, g sign UNTOUCHED | DOES NOT GIVE THE LAW | DOES NOT GIVE THE LAW | DOES NOT GIVE THE LAW | DOES NOT GIVE THE LAW |
| E-mf pinned lam 0.3 | the review's field | kinetic normalization NOT PRODUCED, A NOT DECIDED, B NOT DECIDED, C NOT DECIDED, gradient stiffness REPLACED | NOT DECIDED | DOES NOT GIVE THE LAW | DOES NOT GIVE THE LAW (withheld by the page) | DOES NOT GIVE THE LAW |
| E-mf pinned lam 0.3 | the action of record | w NOT PRODUCED, c2 NOT PRODUCED, delta NOT PRODUCED, g UNTOUCHED, g sign UNTOUCHED | DOES NOT GIVE THE LAW | DOES NOT GIVE THE LAW | DOES NOT GIVE THE LAW | DOES NOT GIVE THE LAW |
| E-mf free lam 0.25 | the review's field | kinetic normalization NOT PRODUCED, A NOT DECIDED, B NOT DECIDED, C NOT DECIDED, gradient stiffness REPLACED | NOT DECIDED | DOES NOT GIVE THE LAW | DOES NOT GIVE THE LAW (withheld by the page) | NOT DECIDED |
| E-mf free lam 0.25 | the action of record | w NOT PRODUCED, c2 NOT PRODUCED, delta NOT PRODUCED, g UNTOUCHED, g sign UNTOUCHED | DOES NOT GIVE THE LAW | DOES NOT GIVE THE LAW | DOES NOT GIVE THE LAW | NOT DECIDED |
| E-mf free lam 0.3 | the review's field | kinetic normalization NOT PRODUCED, A NOT DECIDED, B NOT DECIDED, C NOT DECIDED, gradient stiffness REPLACED | NOT DECIDED | DOES NOT GIVE THE LAW | DOES NOT GIVE THE LAW (withheld by the page) | NOT DECIDED |
| E-mf free lam 0.3 | the action of record | w NOT PRODUCED, c2 NOT PRODUCED, delta NOT PRODUCED, g UNTOUCHED, g sign UNTOUCHED | DOES NOT GIVE THE LAW | DOES NOT GIVE THE LAW | DOES NOT GIVE THE LAW | NOT DECIDED |

Nothing was REMOVED on any member, so no outcome is FIXES AN INPUT; no member gives the law, so neither PREDICTS A DIFFERENCE nor REBUILDS WITH MORE FREEDOM applies. Of the 16 outcomes, 12 are given, all DOES NOT GIVE THE LAW as § 14 expected, and 4 are withheld. DOES NOT GIVE THE LAW does not license that no level of entities gives it: § 2 of the plan lists the couplings, lattices and degrees not computed and what each would change.

## 8. The inertias, and the carry-over of (Ra)

| Lam | Raw Moments (a, b, c) | Projected Moments (a, b, c) | I_a - I_b - I_c | Branch Energy / Rotor Energy |
| --- | --- | --- | --- | --- |
| 0.25 | 3.125, 1.125, 0.5 | 2.14e-25, 2.14e-25, 0.5 | 1.5 | 6.25 |
| 0.3 | 3.38, 0.98, 0.72 | 3.85e-24, 3.85e-24, 0.72 | 1.68 | 4.69444 |

Under the raw term the long axis carries the smallest moment, and $`I_a - I_b - I_c = 8 \lambda (1 - \lambda) \gt 0`$ breaks the triangle inequality of a rigid body; under the projected term only the long axis carries a moment (the projected moments about $`a`$ and $`b`$ are zero to $`10^{-24}`$). (Ra) carried over: route (Db) closed, with the signs $`I_a - I_b = 8 \lambda`$ and $`I_a - I_c = 2 (1 + 3 \lambda)(1 - \lambda)`$ positive on $`0 \lt \lambda \lt \tfrac{1}{3}`$ (identity), (Ra)'s steps 1 and 2 at the moments of (G3) (identities), the mean of squares and the coupling bound (f7) and the coherent rotor attaining both bounds (identity). So the least energy at fixed charge with free axes is the rotor about $`a`$, and the turn about the long axis costs $`(1 + \lambda)^{2} / 4 \lambda^{2}`$ times the rotor's energy (6.25 at $`\lambda = 0.25`$, 4.694 at 0.30).

## 9. The gauged statements, and the line of § 9

The statements of the review's gauged sector, printed beside the words as the review grades them, with no word (C-15 met: each passage read the same on the PDF page):

| Statement (The Review, Version 2.0) | Place | Printed Beside |
| --- | --- | --- |
| a conserved isospin charge "condenses once its chemical potential reaches the pion mass"; "This is the clock law of Sec. 6, delta^2 proportional to J at a rate locked to the mass, in a standard theory." | Sec. 13.3, "The clock in a gauged chiral sector (S)" (page 24) | B1, B2, B3 and the law, on every member |
| gauging the generators that tilt the long axis gaps the tilts, but "the two tilt generators close on the clock's own rotation", so the clock's rotation is gauged as well | Sec. 13.3, "G3, charged tilts (S)" (page 25) | B5 |
| the gauged column's cells of the rows "static delta = 0, a clock opens it" (vector symmetry kept; isospin condenses at m_pi (S)), "own phases at one frequency" (rate m_pi at threshold (S)), "light minor block" (pseudo-Goldstone; breaking 1e-11 to 1e-13 (C)), "superfluid, gapped minor block" (mass gap), "charged tilts gapped (no escape)" (gauging them gauges the clock (S)) and "ln g approx 24.5, no large number" (dimensional transmutation) | Table 1 (page 1) | B1 to B5 and the count |
| the gauged column's cells of the rows L0 "clock branch protected: tilts gapped, rotor barred" (gauging them gauges the clock (S)) and L1 "clock: one frequency, own phases" (isospin condensate at mu_I = m_pi (S)) | Table 4 (page 22) | B5 and the law |

§ 9's line, printed with no word (C-17 met): for rigid entities the hint does not apply, and the averaged energy of member E does not see it; on member U the part of the raw Lagrangian quadratic in the minor block about the static vacuum is an isotropic oscillator in two dimensions ($`w^{2} = 3/2`$), whose conserved tensor commutes with the quadratic energy and not with the quartic term $`(q_1^{2} + q_2^{2})^{2} / 4`$, while the turning about $`e_L`$ commutes with both.

## 10. The steps of every route

The kinds are § 5's: (i) an identity, reduced to zero by sympy on general symbols with an independent numerical side at 200 random points within $`10^{-10}`$ relative wherever it has numbers; (ii) a named fact with its hypotheses written; (iii) a link; and a computed state. Each route's step list was frozen with the scripts. Four identities ran their numerical side at fewer points than 200, a looser reading listed in § 12: Ua.inertia_projected and Db.invariance at 60, Ha.pinned_threshold and Hl.landau_quartic at 20. For a fact the numerical column prints the smallest margin of the inequality over its samples (absolute; nonnegative means it held), not a relative error.

**(Ua), B5 on U with five components.** The inertia about $`e_L`$ of a general $`Q`$ under the raw term and the fixed plane (identity), and under the moving plane on $`Q = R D R^{T}`$ for a general quaternion (identity); the bound $`\Delta^{2} - I_{\mathrm{proj}} = \lvert e_L \times n \rvert^{2} \Delta^{2} \ge 0`$ by Lagrange's identity (identity); hence $`E_J`$ on five components (link); the clock point from M5.71.1's frozen path at 50 digits (link); the exact Hessian of $`E_J`$ at a general chart point and charge, both terms, against central differences at 60 digits (identity); its leading form along the clock's expansion (identity); the tilts as the turns about $`e_2`$ and $`e_3`$ (identity); the global least over five components from 20 starts, with no start below the bound (computed).

**(Ub), the branch and B1 to B4 on U.** The sector $`\lvert \delta \rvert \le 3 S`$ from the long eigenvalue minus the larger minor one, $`\tfrac{3}{2} S - \tfrac{1}{2} \delta`$ (identity); the least of $`E_J`$ in the sector and on the chart at the 17 charges, from 20 starts, under both terms (computed); M5.71.1 item 1 and M5.71.2 Part B, read from the record (links); U3 and U4 (link); the rotor of M5.71.1 item 2 (link).

**(Uc), U under R-kin.** The registry's primary constraint: R-kin vanishes on gradient-free states, so a uniform turn has no kinetic energy and B2 reads LACKS (link).

**(Da), E-mech pinned.** (G5) (identity); the common turn is a symmetry, so $`J = I_c \bar\omega`$ (f2); $`\sum_k \omega_k^{2} \ge (\sum_k \omega_k)^{2} / N`$, so the kinetic energy is at least $`N J^{2} / 2 I_c`$, with equality only at one rate (f7); $`\cos 2(\theta_k - \theta_l) \le 1`$ on every bond, with equality only at equal phases modulo $`\pi`$ on the connected lattice (f7); so the selected set has one rate, coherence 1 and the split $`2 \lambda`$ at every charge, $`J = 0`$ included (link); the kinetic energy of a rigid turn at coherence $`c_\theta`$ against $`I(\bar Q) \Omega^{2}`$ from (F9), whose ratio is $`1 / c_\theta^{2}`$ (identity).

**(Db), E-mech free.** The invariance of (G4) under a common rotation (identity); the signs of $`I_a - I_b`$ and $`I_a - I_c`$ (identity); per entity the bound $`J_k^{2} / 2 I_a`$ with (Ra)'s steps 1 and 2 at the moments of (G3) (identities); the mean of the squared projections at least the square of their mean (f7); $`T_k : T_l \le T_b : T_b`$ (f7); the coherent rotor attains both bounds (identity); under (G2) the energy $`J^{2} / (2 I_c \cos^{2} \varphi)`$ (identity).

**(Dc), the continuum limit.** Taylor's theorem along one axis bond to order $`a^{4}`$ (identity, general symbols); summation by parts on the periodic lattice (f4); (G7) (link, with the plane-wave numerical side of § 6); the structural step (link): each term of a sum over axis bonds is a function of the two tensors at the ends of one bond, so its expansion carries derivatives along that axis only, and a bilinear coupling stays quadratic in the tensors at every order; the commutator of the gradients along two directions does not appear at any order (the structural reader found no mixed product on (G4) to order $`a^{4}`$, C-7).

**(Dd), the average, free and non-uniform.** The mean of $`T_k : T_l`$ over one common turn, $`(n_k \cdot n_l)^{2} - \tfrac{1}{3} + \tfrac{\lambda^{2}}{2} \mathrm{Re} \left( (m_k \cdot \bar m_l)^{2} \right)`$ with $`m_k = R_k (e_a + i e_b)`$ (identity); the invariance that reduces $`R_k`$ to 1 (identity); the first-order slow equations, gyrostats with the spin $`\Omega`$ about $`c`$ (link); C-16, the slow equations against the full ones (computed, NOT CLOSED). The route did not close. The averaged coupling is printed with that statement: for two entities whose long axes differ by 0.3 rad it reads 0.69881 at $`\lambda = 0.25`$ and 0.75138 at 0.30; (Dd) is not validated, and no word rests on it.

**(Ha), E-mf static.** Free: M5.71.1 item 5 with $`U = 6 K`$, through C-8 (link); pinned: the linear threshold $`\lambda = \sqrt{k_B T / U}`$ of the minor order $`m = I_1(x) / I_0(x)`$, $`x = 2 \lambda^{2} m / t`$ (identity; 0.3464101615 by bisection, C-18).

**(Hl), V of (E1) on E-mf.** The Landau quartic of § 6, from the exact isotropic moments of the quaternion and the Legendre transform inverted order by order (identity). Its numerical side, at 20 points, checks the frozen grid's moments against the exact ones (within $`1.7 \times 10^{-14}`$), not the inversion. The claim was added to the routes after the words had begun; the page prints its term with no word (§ 6).

**(Hb), E-mf pinned.** (G8) by the Gaussian integral (f5); $`e_L^{T} \mathsf I(T) e_L = 8 \lambda^{2}`$ at every phase (identity); so the weight at every rate is the static one (link).

**(Hc), E-mf free.** (G8) by f5, and under the projected term over the one velocity about $`c`$, the two others carrying neither energy nor charge (an assumption of the reading); with the director along $`e_L`$ the weight is invariant about $`e_L`$, so the split stays zero (f6); the nematic root agrees with M5.71.1's frozen root (computed); the derivatives at zero rate (computed, C-19); the finite rates and the curvature bound on the ladder (computed); the two branches at the same charge (computed); the tilt curvature and the held family (computed, amendment 1); the tilt coefficient as a quadratic form (identity, amendment 2), verified after the words: it was added after read 2's words had been read (§ 5 of the plan).

**(Hd), E-mf gradient.** (G7) with $`Q`$ in place of $`T`$ (link).

| Claim | Step | Kind | Closed | What Was Verified |
| --- | --- | --- | --- | --- |
| Ua | Ua.inertia_general | identity | yes | sympy yes; numerical side, worst relative difference 2.50e-15 |
| Ua | Ua.inertia_projected | identity | yes | sympy yes; numerical side, worst relative difference 1.71e-14, at 60 points (fewer than 200) |
| Ua | Ua.proj_bound | identity | yes | sympy yes; numerical side, worst relative difference 1.58e-14 |
| Ua | Ua.global_five | computed | yes | computed: closed; no start below the bound |
| Ua | Ua.EJ_five | link | yes | rests on Ua.inertia_general, Ua.inertia_projected |
| Ua | Ua.clock_solve | computed | yes | computed: closed |
| Ua | Ua.clock_frozen | link | yes | rests on Ua.clock_solve |
| Ua | Ua.hessian_exact | identity | yes | sympy yes; numerical side, worst relative difference 6.35e-16 |
| Ua | Ua.hessian_leading | identity | yes | sympy yes; no numbers (general symbols) |
| Ua | Ua.hessian_numeric | computed | yes | computed: closed |
| Ua | Ua.tilt_directions | identity | yes | sympy yes; numerical side, worst relative difference 1.57e-16 |
| Ub | Ub.sector | identity | yes | sympy yes; numerical side, worst relative difference 2.89e-16 |
| Ub | Ub.least_sector_chart | computed | yes | computed: closed |
| Ub | Ub.record | computed | yes | computed: closed |
| Ub | Ub.item1_partB | link | yes | rests on Ub.record |
| Ub | Ub.U3_U4 | link | yes | rests on Ub.sector |
| Ub | Ub.rotor | link | yes | rests on Ub.record |
| Uc | Uc.registry | computed | yes | computed: closed |
| Uc | Uc.primary_constraint | link | yes | rests on Uc.registry |
| Da | Da.G5 | identity | yes | sympy yes; numerical side, worst relative difference 2.96e-16 |
| Da | Da.charge | fact | yes | (f2) (G4) with the long axes pinned along e_L is invariant under the common turn theta_k -> theta_k + s; the Noether charge is I_c times the mean rate |
| Da | Da.kinetic_bound | fact | yes | (f7) Cauchy-Schwarz on the N rates: sum w_k^2 >= (sum w_k)^2 / N, equality only at one rate; so the kinetic energy is at least N J^2 / 2 I_c; on samples the inequality held, its smallest margin (absolute, a margin, not an error) 0.452 |
| Da | Da.coupling_least | fact | yes | (f7) cos 2(theta_k - theta_l) <= 1 on each bond, equality only when theta_k = theta_l modulo pi; on a connected lattice every phase equal modulo pi; on samples the inequality held, its smallest margin (absolute, a margin, not an error) 4.83e-10 |
| Da | Da.rigid_turn_F9 | identity | yes | sympy yes; numerical side, worst relative difference 2.17e-13 |
| Da | Da.selected_set | link | yes | rests on Da.G5, Da.charge, Da.kinetic_bound, Da.coupling_least |
| Db | Db.Ra_signs | identity | yes | sympy yes; numerical side, worst relative difference 5.52e-16 |
| Db | Db.invariance | identity | yes | sympy yes; numerical side, worst relative difference 9.59e-15, at 60 points (fewer than 200) |
| Db | Db.Ra_step1 | identity | yes | sympy yes; numerical side, worst relative difference 1.63e-13 |
| Db | Db.Ra_step2 | identity | yes | sympy yes; numerical side, worst relative difference 8.14e-14 |
| Db | Db.mean_squares | fact | yes | (f7) the mean of the squares of the projections L_k . e_L is at least the square of their mean J; on samples the inequality held, its smallest margin (absolute, a margin, not an error) 0.0318 |
| Db | Db.coupling_bound | fact | yes | (f7) T_k : T_l <= \|T_k\| \|T_l\| = T_b : T_b (Cauchy-Schwarz; \|T\| the same for every rigid entity), equality at equal tensors; on samples the inequality held, its smallest margin (absolute, a margin, not an error) 0.0178 |
| Db | Db.rotor_attains | identity | yes | sympy yes; numerical side, worst relative difference 3.63e-16 |
| Db | Db.projected_energy | identity | yes | sympy yes; numerical side, worst relative difference 6.15e-16 |
| Dc | Dc.taylor | identity | yes | sympy yes; no numbers (general symbols) |
| Dc | Dc.by_parts | fact | yes | (f4) on a periodic lattice sum_x T : d T = 0 and sum_x T : d^2 T = -sum_x dT : dT, the texture smooth on the scale a |
| Dc | Dc.numeric_side | computed | yes | computed: closed |
| Dc | Dc.reader | computed | yes | computed: closed |
| Dc | Dc.G7 | link | yes | rests on Dc.taylor, Dc.by_parts, Dc.numeric_side |
| Dc | Dc.structural | link | yes | rests on Dc.taylor, Dc.reader |
| Dd | Dd.turn_mean | identity | yes | sympy yes; numerical side, worst relative difference 1.25e-13 |
| Dd | Dd.invariance | identity | yes | sympy yes; no numbers (general symbols) |
| Dd | Dd.turn_mean_general | computed | yes | computed: closed |
| Dd | Dd.slow_equations | link | yes | rests on Dd.turn_mean, Dd.invariance, Dd.turn_mean_general |
| Dd | Dd.C16 | computed | no | computed: NOT CLOSED |
| Ha | Ha.c8 | computed | yes | computed: closed |
| Ha | Ha.free_item5 | link | yes | rests on Ha.c8 |
| Ha | Ha.pinned_threshold | identity | yes | sympy yes; numerical side, worst relative difference 4.45e-13, at 20 points (fewer than 200) |
| Hl | Hl.landau_quartic | identity | yes | sympy yes; numerical side, worst relative difference 1.73e-14, at 20 points (fewer than 200) |
| Hb | Hb.G8 | fact | yes | (f5) the weight is Gaussian in the angular velocity with the positive-definite form I(T) of (G3), the charge linear in it; the integral leaves exp[(Phi:T + W^2 e_L I e_L / 2)/t] |
| Hb | Hb.pinned_inertia | identity | yes | sympy yes; numerical side, worst relative difference 8.49e-14 |
| Hb | Hb.static_weight | link | yes | rests on Hb.G8, Hb.pinned_inertia |
| Hc | Hc.G8 | fact | yes | (f5) raw: the Gaussian over the three components with I(T) of (G3) positive definite; projected: the Gaussian over the one velocity about c, the two others carrying neither energy nor charge (an assumption of the reading) |
| Hc | Hc.invariance | fact | yes | (f6) with the director along e_L and Phi uniaxial about e_L, the weight (G8) is invariant under turns about e_L (r depends on (T^2)_LL or (c . e_L)^2 only), so &lt;T> is uniaxial about e_L: the split stays zero |
| Hc | Hc.nematic_root | computed | yes | computed: closed |
| Hc | Hc.derivatives | computed | yes | computed: closed |
| Hc | Hc.finite_rates | computed | yes | computed: closed |
| Hc | Hc.curvature_bound | computed | yes | computed: closed |
| Hc | Hc.branches | computed | yes | computed: closed |
| Hc | Hc.tilt_curvature | computed | yes | computed: closed |
| Hc | Hc.held_family | computed | yes | computed: closed |
| Hc | Hc.tilt_form | identity | yes | sympy yes; numerical side, worst relative difference 0; verified after the words (added by amendment 2, after read 2's words were read) |
| Hd | Hd.Dc | computed | yes | computed: closed |
| Hd | Hd.G7_Q | link | yes | rests on Hd.Dc |

Two steps that a word uses are not in the frozen step lists, though the part produced and closed them: Ua.inertia_projected (the projected inertia identity, used by B2 under the projected term) and Hc.tilt_form (amendment 2). A route closes only when every listed step closes and every step the part produced has closed, so both were required to close by the run's rule, and both did.

## 11. The checks

Every check ran before the parts within each read, each with its failing input; every failing input failed in read 3.

| Check | Tries | Met | Read 3 | Bar (Section 10) | Failing Input, As It Read | Guards |
| --- | --- | --- | --- | --- | --- | --- |
| C-1 | 1 counted, 0 not met; evaluated in 3 reads | yes | sympy yes; moments $`2 \left(\lambda + 1\right)^{2}`$, $`2 \left(\lambda - 1\right)^{2}`$, $`8 \lambda^{2}`$; projected $`0`$, $`0`$, $`8 \lambda^{2}`$; worst raw 1.891e-15, projected 3.433e-13 | sympy on general T and w; moments under both terms; 100 orientations within 1e-12 | moment about c 1.139 (lam 0.25) | section 7, every claim of E |
| C-2 | 1 counted, 0 not met; evaluated in 3 reads | yes | sympy yes; worst 3.331e-16 | sympy on general angles; 100 random pairs within 1e-12 (plan time: 2e-16 at one pair) | largest departure 0.01557 | (Da), (Dd) |
| C-3 | 2 counted, 1 not met; evaluated in 3 reads | yes | error 0 | the mean of T : S over a turn equals (c c^T - 1/3) : S within 1e-12 | quarter turn off by 0.07958 (bar 1e-12) | (Dd) |
| C-4 | 1 counted, 0 not met; evaluated in 3 reads | yes | steady 0, energy drift 0, L drift 0 | DOP853, rtol 1e-12, lam 0.25: steady within 1e-10 over 50 turns; E and L within 1e-12 | departs by 2 | (Db), C-5, C-16 |
| C-5 | 1 counted, 0 not met; evaluated in 3 reads | yes | 8 runs: energy drift at most 2.172e-13, charge at most 1.483e-15 | 27 and 64 entities, pinned and free: E and the charge within 1e-10 over 200 turns | charge drifts at least 1.926e-04 | (Da), (Db), (Dd) |
| C-6 | 1 counted, 0 not met; evaluated in 3 reads | yes | dir (1, 0, 0): 0.5, rel 2.476e-14, slope 1.9991; dir (1, 1, 0): 0.5, rel 2.220e-15, slope 1.9998 | scalar toy: a^2 coefficient exact in sympy; L = 16 to 1024 within 1e-8, slope 2 within 0.05 | the coefficient doubles: 1, 1 | (Dc), (Hd) |
| C-7 | 1 counted, 0 not met; evaluated in 3 reads | yes | three-site toy 6 mixed terms, diagonal toy 6, commutator found yes; (G4) mixed to a^4: 0 | the reader finds the three-site and diagonal toys' mixed products and the commutator; none on (G4) to a^4 | fails yes | (Dc), R-curv on E |
| C-8 | 1 counted, 0 not met; evaluated in 3 reads | yes | lam_c 0.3139421228 (56^3), change 8.327e-16; ratio 0.3643446408; F2 0.1100744825 against stored 0.1100744825; the grid half in the part | lam_c = 0.31394212 within 1e-8; the minor curvature at lam 0.25 within 1e-12; every scored number 56^3 to 80^3 within a tenth of its printed digit | lam_c 0.272157 | (Ha), (Hc) |
| C-9 | 1 counted, 0 not met; evaluated in 3 reads | yes | 12 rows: largest 0.803 standard errors | 1e6 states (seed 71313) against the configurational form at rates 0.1, 0.3, 0.5 within five standard errors | at rate 0.5: at least 42.57 standard errors | (Hb), (Hc) |
| C-10 | 1 counted, 0 not met; evaluated in 3 reads | yes | U-pin B1 MET, B2 MET, B3 MET, B4 MET, B5 MET BY A STATED PIN, law THE LAW; U-five B5 LACKS; toys d^2: MET, I0: LACKS, I0 d: LACKS, I0 d^3: LACKS, 0: LACKS; B3 quartic LACKS | U-pin: B1 to B4 MET, B5 MET BY A STATED PIN; U-five raw: B5 LACKS; the B2 toys; B3 on kappa d^4: LACKS | first plan's rule: d^2: MET, I0: LACKS, I0 d: no word, I0 d^3: no word, 0: MET | section 4 (every condition word) |
| C-11 | 1 counted, 0 not met; evaluated in 3 reads | yes | T-half THE LAW (0.5), T-third NOT THE LAW (0.333333337), cubic NOT THE LAW (0.499999988); J^0.49 NOT THE LAW; (R5) yes | M5.71.2's toys read as its record holds them; (R5) in sympy | cubic toy read by the exponent alone: THE LAW | section 4, (R5), the law |
| C-12 | 1 counted, 0 not met; evaluated in 3 reads | yes | S\|gradient REPRODUCES, S\|R-curv DIFFERS, S2\|gradient UNDERDETERMINED, S3\|gradient DIFFERS | synthetic expansions: REPRODUCES, DIFFERS, UNDERDETERMINED | fails yes | section 5 |
| C-13 | 1 counted, 0 not met; evaluated in 3 reads | yes | fix: FIXES AN INPUT, pred: PREDICTS A DIFFERENCE, reb: REBUILDS WITH MORE FREEDOM, no: DOES NOT GIVE THE LAW, two: FIXES AN INPUT + PREDICTS A DIFFERENCE, nd: NOT DECIDED | synthetic tallies, one per outcome, one where two apply | fails yes | section 6 |
| C-14 | 1 counted, 0 not met; evaluated in 3 reads | yes | minimum 0.75, saddle -0.75, zero direction found, metric diag (1.5, 0.5) | toy (k 0.75, I0 0.8, tau 1): minimum at g_t 1.5, saddle at 0; one zero direction; the chart metric diag(3/2, 1/2) | tau dropped: smallest 0 | (Ua) |
| C-15 | 1 counted, 0 not met; evaluated in 3 reads | yes | both sha256 at their pins; md5 62a105d64881c1bd6820085535a92505; 20 passages at their places; PDF pages read the same: yes | the two sha256 pins; the review's md5; the passages on the PDF pages | fails yes | (Ua), (Ha), (Hc), section 8 |
| C-16 | 1 counted, 1 not met; evaluated in 3 reads | NO | slopes N 27 lam 0.25: -0.484, N 27 lam 0.3: -0.55, N 64 lam 0.25: -0.435, N 64 lam 0.3: -0.424 | 12 trajectory pairs, free axes: the long axes after one slow time; the difference falls with slope 1 within 0.15 in eps (seed 71312) | frozen coupling slopes -0.0018, 0.012, -0.0087, 0.087 | (Dd) |
| C-17 | 1 counted, 0 not met; evaluated in 3 reads | yes | w^2 3/2; tensor with H2 zero yes, with H4 zero no; L with both zero yes | the 2D oscillator's tensor closes with the quadratic energy, not with the quartic | 3D tensor with H2 zero: no | section 9's printed line |
| C-18 | 1 counted, 0 not met; evaluated in 3 reads | yes | threshold 0.3464101615; orders 0.25: -8.33e-17, 0.3: -5.55e-17, 0.34: -5.00e-16, 0.35: 0.201, 0.4: 0.647 | the pinned threshold sqrt(k_B T / U) = 0.34641 within 1e-8 (plan time: zero order at 0.25, 0.30, 0.34) | threshold 0.489898 | (Ha), (Hb) |
| C-19 | 1 counted, 0 not met; evaluated in 3 reads | yes | lam 0.25: -0.3481867284 against -0.3481867284, J/W 1.583333333 (19/12), pinned 0.5, solver 0.1, 0.3, 0.5; lam 0.3: -0.3982469136 against -0.3982469136, J/W 1.693333333 (127/75), pinned 0.72, solver 0.1, 0.3, 0.5 | derivative at zero rate against its closed form within 1e-10; J/W = (4 + 12 lam^2)/3 free, 8 lam^2 pinned; the solver returns C-9's rates | difference at W^2 = 1e-20: 0, 0; I_c W: 1.069, 0.8017 | (Hb), (Hc), the law on E-mf |
| C-20 | 1 counted, 0 not met; evaluated in 3 reads | yes | toy commutator found yes; (G4): 0 | the toy tr([Tdot_k, T_l]^2) carries the commutator; none on (G4) | fails yes | R-kin on E |
| C-21 | 1 counted, 0 not met; evaluated in 3 reads | yes | split error 3.469e-17, angle error 4.441e-16 | 27 phases with a known z: split 2 lam \|z\| and the angle within 1e-14 | fails yes | reading (s2), B1, B2 on E-mech |

**C-16 was not met.** At every $`N`$ and $`\lambda`$ in every read the difference of the long axes after one slow time did not fall with $`\varepsilon`$ (slopes $`-0.48`$, $`-0.55`$, $`-0.43`$, $`-0.42`$ against the bar $`1 \pm 0.15`$), and its failing input, the coupling frozen at the initial phase, did not fall either, as the plan expected of it. It was final at its first try (read 1); reads 2 and 3 evaluated it again because the whole run repeated, and did not count it. It guards only (Dd), which carries no word.

| N | Lam | Difference At Eps 1e-4, 3e-4, 1e-3 | Slope | Long Axes Moved | Frozen Coupling: Differences, Slope |
| --- | --- | --- | --- | --- | --- |
| 27 | 0.25 | 0.0075, 0.0107, 0.00253 | -0.484 | 0.721, 0.721, 0.719 | 0.235, 0.259, 0.235; -0.0018 |
| 27 | 0.3 | 0.0154, 0.0144, 0.00442 | -0.55 | 0.723, 0.728, 0.728 | 0.309, 0.323, 0.318; 0.012 |
| 64 | 0.25 | 0.0116, 0.00721, 0.00425 | -0.435 | 0.581, 0.588, 0.578 | 0.251, 0.227, 0.246; -0.0087 |
| 64 | 0.3 | 0.0195, 0.0177, 0.00744 | -0.424 | 0.583, 0.6, 0.588 | 0.215, 0.242, 0.263; 0.087 |

**A test made after C-16 was read, outside the record, with no word** (N = 27, $`\lambda = 0.25`$, C-16's seed). A change of $`10^{-8}`$ rad in the rotation of each entity at the start was followed through the slow equations alone; the columns print the change in the norm the test used (the largest change of an entity's frame) divided by $`10^{-8}`$, which is about 2.3 at the start, so the growth over one slow time is the printed factor over about 2.3. The change grows by a factor of $`10^{4}`$ or more at $`\varepsilon = 10^{-4}`$, and less at larger $`\varepsilon`$. The second column is not a measurement: it is the slow time $`I_c \Omega / 6 K`$ over $`\sqrt{I_c / K}`$, a ratio computed from $`\varepsilon`$. Early in the run the difference between the full and the slow equations does fall with $`\varepsilon`$ (slopes 0.88 and 0.89 at 2 % and 5 % of the slow time, over $`\varepsilon`$ from $`10^{-4}`$ to $`10^{-3}`$), and over $`\varepsilon`$ from $`10^{-3}`$ to $`10^{-2}`$ it falls at one slow time as well, with slope 1.2. This is consistent with an instability of the slow equations along the relative phases, which move on a time of order $`\sqrt{I_c / K}`$, shorter than the slow time: the plan's comparison time may be longer than the first-order average can be followed. Either way (Dd) is not validated.

| Eps | Slow Time Over sqrt(I_c / K) (A Ratio From Eps) | Change At t/T = 0.02, Over 1e-8 | At t/T = 0.1, 0.4, 1, Over 1e-8 |
| --- | --- | --- | --- |
| 0.0001 | 40.8 | 2.26 | 12.4, 78.4, 7.49e+04 |
| 0.0003 | 23.6 | 2.29 | 4.75, 25, 1.28e+03 |
| 0.001 | 12.9 | 2.39 | 2.46, 11.9, 82.1 |
| 0.003 | 7.5 | 2.43 | 2.27, 7.84, 15.5 |
| 0.01 | 4.1 | 2.44 | 2.3, 3.12, 13.8 |

**C-3 in read 1.** The known answer held exactly (error 0) and the failing input, the mean over a quarter turn, departed by 0.0796, while the script asked for a departure above 0.1, a constant of the code that the plan does not give (the plan's 0.32 was read at plan time for another fixed tensor). Logged as a defect of the script, read against the check's own bar $`10^{-12}`$, met at try 2.

**C-8 in read 2.** The check file was met in every read. Its second half, "every scored number changes from 56³ to 80³ by at most a tenth of its printed digit", is evaluated in part E-mf. In read 2 three of its 124 numbers missed the bar as § 10 words it: two branch differences (the difference of two large potentials) and one tilt coefficient (a finite difference with the step $`10^{-3}`$), all by round-off. The record counted two, because the guard written after read 1 had raised every bar at $`\lambda = 0.30`$ to the step it accepted, $`1.6 \times 10^{-15}`$, which hid the third: a defect of the guard, since § 11 allows no change of a bar (the correction dated in § 17 of the plan; a deviation in the looser direction in § 12). The misses withheld every word of E-mf with free axes and B3 of E-mf with pinned axes. Amendment 2 changed the two computations; in read 3 every one of the 124 numbers met the bar as worded, computed by the report with no floor from the guard, the worst at 0.25 of it:

| Lam | Number | Read 2: Change, Bar As Worded, Bar Of The Record | Read 3: Change, Bar As Worded, Ratio |
| --- | --- | --- | --- |
| 0.25 | projected.branch_difference.1.000e-4 | 3.608e-16, 1.000e-16, 1.000e-16 | 7.941e-23, 1.000e-16, 7.9e-07 |
| 0.3 | raw.tilt_c | 2.259e-09, 1.000e-09, 1.000e-09 | 1.521e-14, 1.000e-09, 1.5e-05 |
| 0.3 | projected.branch_difference.1.000e-4 | 3.331e-16, 1.000e-16, 1.597e-15 | 1.985e-23, 1.000e-16, 2.0e-07 |

## 12. The reads, the amendments, the deviations, and how the code was checked

| Read | Frozen Identity (First 16) | How It Ended | Checks Not Met |
| --- | --- | --- | --- |
| 1 | `7f7627e46aefb64f` | a code fault in part E-mf (Weight.solve: no convergence) before any word | C-3, C-16 |
| 2 | `1e01fc247af836cc` | ALL_DONE, words read | C-16 (the check file), C-8 (its grid half in part E-mf: 3 of 124 numbers under the bar as worded, 2 under the bar the guard had raised) |
| 3 | `8a327614d35ae506` | ALL_DONE, the record | C-16 |

Each identity is the sha256 over the sorted per-file sha256 lines of the eight frozen scripts. Between reads 1 and 2 only `m5_71_3_meanfield.py` (the guard), `m5_71_3_controls.py` (C-3's failing input) and `m5_71_3_run.py` changed; between reads 2 and 3 only `m5_71_3_meanfield.py` and `m5_71_3_run.py` (amendment 2).

**Read 1** ended in a code fault before any word: the solver of the mean field asked for a Newton step of $`10^{-15}`$ relative, below the round-off of a sum over 80³ nodes, and stalled at $`1.6 \times 10^{-15}`$ (the orthogonal branch, $`\lambda = 0.30`$, raw term). By § 11's rule a guard was written, changing no arithmetic of an evaluation that did not raise, and the whole run repeated; the guard acted 4 times in each of reads 2 and 3, twice at each of two rates ($`5.063905551 \times 10^{-6}`$ and $`5.063905545 \times 10^{-6}`$, two neighboring rates of one fixed-charge solve). Its bar floor is the defect described under C-8 in § 11. In read 1 C-3 read not met (§ 11). Between reads 1 and 2 the driver changed in two places besides the guard: the reason text of a check evaluated again after a code fault, and the user's go asked for a further read only when the previous read holds words.

**Read 2** ended with its words. Every word of member U and of E-mech, and every word of § 5, read as § 14 expected. C-8's second half missed on 3 of 124 numbers (2 under the raised bar of the record) by round-off and withheld the words of E-mf with free axes and B3 of E-mf pinned, and the count of E-mf with free axes read NOT DECIDED. The change of the tilt coefficient between reads 2 and 3, up to $`3.3 \times 10^{-7}`$ relative, was the truncation error of the finite step of read 2; its miss between the grids was that step's round-off.

**Amendment 1** (§ 16, with the user's go, before the freeze of the scripts): B5's tilt clause on U-chart read from U-five's Hessian at the same clock point and term; two steps added to route (Hc), the tilt curvature of the fixed-charge potential and the held minor orders of B2; the curvature bound read on a ladder of at least 12 rates. Without points 1 and 2, B5 under the projected term would have read NOT SHOWN on U-chart and on E-mf with free axes.

**Amendment 2** (§ 17, with the user's go, after the words of the second read had been read): the tilt coefficient as a quadratic form in the axis, with no finite difference; the charge part of the two branches written in the changes of the field and of the rate, with no subtraction of large numbers; the driver's compare after the read is saved. The bar of C-8 and its eight digits did not change, nor any other bar, word rule, member, reading, seed or size. The numbers behind the withheld words of read 2 pointed to the expected words of § 14, so the change was not made blind; every word that depends on it is marked in § 4 and § 7.

**Read 3** is the record. The compares run over the values both reads hold: every leaf of the earlier read's completed files against the later read. Read 1 against read 2, 10,792 values, 7 differences, all in C-3's record (6, the try) and C-16's reason text (1); read 1 held no file of E-mf, the comparison, the count or the words, and within the files both hold read 2 has 3 values read 1 does not (C-3's new fields). Read 1 against read 3 the same 7. Read 2 against read 3, 24,312 values, 440 differences, with the values only read 3 holds, which were not compared:

| File | Values That Differ (Of Those Both Reads Hold) | Values Only Read 3 Holds (Not Compared) |
| --- | --- | --- |
| check_C-16.json | 1 | 0 |
| part_Emf.json | 259 | 293 |
| words.json | 180 | 292 |

The differences in `part_Emf.json` are the numbers amendment 2 recomputed (the tilt coefficients and curvatures changed by up to $`3.3 \times 10^{-7}`$ relative, the branches' charge parts by up to $`2.2 \times 10^{-8}`$, the branch differences by up to $`4.3 \times 10^{-9}`$) and the grid rows, and the values only read 3 holds are the solver's old charge parts printed beside the new ones; those in `words.json` are the words that read 2 withheld and their new numbers, listed in the summary (`read_2_words_differing`). Every value of the checks other than C-16's reason text, and of parts U and E-mech, was identical. The driver's own compare of reads 1 and 2 was written before read 2 was saved and read every file of read 2 as missing; the same function run on the kept reads gave the numbers above.

**How the code was checked.** The six scripts were audited by a second reader with no part in the writing, before any check ran (2 blockers, 7 major and 18 minor findings, each verified and fixed), and a recheck of the fixes followed before the freeze. One fault was found after the audit, by reading the output of the end-to-end test on constants of the code's own: a start whose energy lay above the clock's was read as the global least, so B5 under the projected term read LACKS on that test; no start had been tested for convergence. It was fixed before the freeze (the clock state among the candidates, a Newton polish, energies at 50 digits, at least 3 converged starts). The audit and the writing of the code shared a blind spot there.

**The deviations and readings.** Each with the plan's sentence:

| # | The Plan's Sentence | The Reading Taken | Direction |
| --- | --- | --- | --- |
| 1 | C-8, "its minor curvature at lambda = 0.25 within 1e-12" | the record stores that curvature as the ratio m_b^2 / m_b^2(rods) and as the Legendre coefficient F2; both compared within 1e-12 (the ratio on this task's weight, F2 on M5.71.1's frozen functions) | a decision of the run; neutral |
| 2 | C-8, "by at most a tenth of its printed digit" | the printed digit is the eighth significant digit of each number's scale (a quantity of order J^2: its leading form); fixed in the code before read 1 | neither stricter nor looser by the plan's words: a choice where the plan names no digit count; read 2 missed it on 3 numbers, read 3 met it on all 124 |
| 3 | C-9, "one entity, free axes" | in no field (Phi = 0), at both lam | stricter |
| 4 | C-5 gives no rate, lam or start | eps = 1e-2 by (G6), tilts of 0.3 rad from seed 71312, both lam | neutral |
| 5 | C-4 gives no rate | W = 1 | neutral |
| 6 | the 20 starts of the minimizations | seeded from 71311's stream | neutral |
| 7 | (Ua), the numerical side "at three charges" (no bar) | the signs of the leading entries agree at all three charges; the relative deviations printed | neutral |
| 8 | the identity steps' numerical sides | each draws from its own generator seeded 71311 | neutral |
| 9 | R-curv on member U, "not reached (uniform)" | printed "not reached", no word of section 5 | the plan's own entry |
| 10 | B2, "the subset on which the MET column holds" | the points whose ratio KE / (I W^2) equals the ratio at the family's largest split | neutral |
| 11 | E-mf B1 below the resolution bound | the split is zero by the invariance (f6), not a computed number; marked so in each row | neutral |
| 12 | C-19, "the solver returns these charges at the rates of C-9" | the charge J(W) at each rate of C-9 is handed to the solver, which must return the rate | neutral |
| 13 | C-7, C-20 on matrices | the commutator toys on 2 x 2 symmetric fields; (G4) on the general 3 x 3 symmetric traceless field | neutral |
| 14 | section 11, the five-component searches | at the three charges of the Hessian (1e-6, 1e-4, 1e-2); the chart's least at the 17 charges of the law | neutral |
| 15 | the law's charges | 11 in [1e-10, 1e-9] and 1e-8 to 1e-3 by decades: 17 charges | neutral |
| 16 | section 6, REPLACED "traded one for one" | REPLACED when a group's member numbers are at least as many as its inputs (K a^2: two numbers for one input, said in the record); REMOVED needs two or more inputs from fewer numbers | a decision of the run; looser: the rule "traded one for one" gives no word where two numbers enter one input; section 14's expected count needs it |
| 17 | section 4, B5's tilt clause on U-chart | amendment 1, point 1 | section 16 |
| 18 | route (Hc) | amendment 1, point 2: the tilt curvature and the held family | section 16 |
| 19 | section 4, the curvature bound | amendment 1, point 3: a ladder of 12 rates | section 16 |
| 20 | C-15, "the quoted passages read again on the PDF pages" | the pages read and recorded (page, the words on the page, the same or not) before the freeze; the table passages matched inside their tables | neutral |
| 21 | B2 on E-mf, the family | held by a field on T_xx - T_yy, the other component self-consistent; pinned: the order 2 lam times the mean of cos 2 theta, up to 0.8 times 2 lam | neutral |
| 22 | C-10 | computes member U's part inside the check, so U was computed twice per read | neutral |
| 23 | section 1, V of (E1) beside, on E-mf | the step Hl.landau_quartic (the mean-field potential about Q = 0 to fourth order) added as a claim of its own, read only by V of (E1) on E-mf and through it by the count: a step section 1 needs and section 14's routes do not list | looser: section 11 gives a part added afterwards no word; the page takes the stricter reading and prints the term with no word (A, B, C and four outcomes NOT DECIDED) |
| 24 | C-8, the bar "a tenth of its printed digit" (section 11: never a bar) | the guard written after read 1 raised every bar at lam = 0.30, both terms, to the step it had accepted, 1.6e-15, covering numbers it never touched; under the bar as worded read 2 missed 3 numbers, not 2; read 3 meets the bar as worded on all 124 (worst 0.25) | looser; a defect of the guard; no word of read 3 rests on it |
| 25 | section 5, "at 200 random points" | four identities ran their numerical side at fewer points: Ua.inertia_projected 60, Db.invariance 60, Ha.pinned_threshold 20, Hl.landau_quartic 20 (Hl's numerical side checks the grid's moments only, not the order-by-order inversion) | looser |
| 26 | section 5, a step found needed after the words | Hc.tilt_form, added by amendment 2 after read 2's words were read, is marked verified after the words | as section 5 words it |
| 27 | E-mf pinned, A, B, C against the review's field | the run's count reused the free-axis expansion of V of (E1) for pinned axes; no expansion was made for pinned axes | looser; withheld by the page with the term |
| 28 | section 4, B3 and B5, a curvature inside the resolution of its own computation | reads NOT SHOWN, neither sign; it did not occur | stricter |
| 29 | the bars the plan does not give | constants of the code fixed before read 1: a rigid turn within 1e-8 relative, uniaxial within 1e-12, B2's ratios within 1e-9, a kinetic energy at or below 1e-14 of the family's scale as zero, curvatures within 1e-10 of their scale, the law's slope within 0.005, a rate above 1e-6 as nonzero, a split at or below 1e-12 as zero, a spread at or below 1e-9 as fixed | choices of the code; each word printed with its numbers |
| 30 | route (Ua), "from 20 starts" | a global reading needs at least 3 converged starts beside the clock state, else NOT SHOWN with the discards printed | a reading of the plan; it did not occur |
| 31 | a global least-energy state | the lowest of the converged starts and the clock state itself; energies E_J minus the static potential at 50 digits; a tie with a state that is not the clock reads NOT SHOWN | a decision of the run on the code audit's findings |
| 32 | section 11, "a code fault" | read 1: the guard of Weight.solve and held_family (the iterate of the smallest step returned when it is at most 1e-12 (1 + abs(h)) and the last 10 steps stay there); acted 4 times in reads 2 and 3, all at one call | section 11 |
| 33 | C-3's failing input | read 1 asked for a departure above 0.1, a constant of the code; logged as a defect, read against the check's bar 1e-12 at try 2 | a defect; try 2 |
| 34 | the driver's compare of reads 1 and 2 | written before read 2 was saved, so every file of read 2 read missing; the same function run afterwards on the kept reads; fixed for read 3 by amendment 2 | section 17 |
| 35 | the tilt coefficient and the branches' charge part (E-mf) | amendment 2: a quadratic form in the axis, with no finite difference; the change of the potential written in the changes of the field and of the rate | section 17 |
| 36 | the Research body line names six scripts | a seventh, this reader (m5_71_3_report.py), written after the words, outside the frozen set; it decides no word | a deviation of the report |
| 37 | expected words where the record's expected data carries none | E-mech free (s1) B2 and V of (E1) on U: section 14's table read by this reader (U's gradient term has no word there) | a reading of the report |

## 13. Limits, not computed, the datasets

**Limits.** Every word rests on checked steps or on computed states whose outcome was known before the run; the words certify that the steps were checked and the states computed, not a discovery. The averaged sector of free, non-uniform entities (Dd) is not validated (C-16), and it holds at most where $`\varepsilon \le 10^{-2}`$, at large rates, saying nothing at the law's small charges. The tilt curvatures of U-five under the fixed plane were not computed. The coupling is this plan's pair form (G4) with one constant on one lattice; the mean field is an assumption (E6) named in every word of E-mf, and under the projected term its Gaussian step assumes that the two velocities other than the one about $`c`$ leave the weight unchanged. E-mech's REPRODUCES on R-can holds by the identification of the coherent texture with the field. $`V`$ of (E1) on E-mf is printed with no word (§ 6), and its coefficients belong to free axes only.

| Not Computed (The Plan's § 15) | Why |
| --- | --- |
| the general bilinear form of biaxial entities, couplings that depend on the bond, couplings of higher degree or of three or more entities, other lattices and ranges | § 2 of the plan states what each would change; the ranking of candidates is the author's |
| entities with a shape amplitude of their own | outside the author's class of rigid entities; remark (R5) only (its algebra checked in C-11) |
| quantum rotors | the members are classical rigid entities |
| the anisotropic well | set aside in M5.71.2; the class here is rigid entities |
| the average beyond the mean field (a lattice sampling) | no claim needs it |
| the non-uniform sector where $`\varepsilon \gt 10^{-2}`$, and the dynamics under the projected term | the average does not hold there; the projected form is singular |
| the time row, $`g`$ and the boosts | a member of spatial tensors has none |
| any derivation in the gauged sector | the author keeps it as the comparison; § 9 prints its statements |
| the walls of the series head, Lorentz covariance first | later tasks, each with its own plan |
| any number in M5's units | the scale of the map is open |
| the orbit classes of M5.71.2's Part A | set aside by the author's answer of 2026-12-14 |

**Scope**: the uniform tensor on M5.71.1's chart at $`(A, B, C) = (-1, 1, 1)`$ and rigid biaxial entities at $`\lambda`$ = 0.25 and 0.30 coupled by the nearest-neighbor pair form on the simple cubic lattice, read as mechanics and as a mean field at $`k_B T / U = 0.12`$, under the raw and the projected kinetic term; it licenses the words of § 4, § 5 and § 6 as the plan states them, and does not license a statement on other couplings, lattices or entities, on the averaged sector of tilted long axes, on the gauged sector, or any number in M5's units.

**The datasets.** Nothing heavy was written. The run's result files are local, under `research/checkpoints/m5_71_3/run/` (`read_1/`, `read_2/`, `read_3/`, the compares). They are regenerated from `research/scripts/` by `python3 -I m5_71_3_run.py --freeze`, then `python3 -I <run folder>/scripts_frozen/m5_71_3_run.py --run`; a regeneration on a different system math library may differ in the last digits. The summary, the plots and this page's tables are regenerated by `python3 -I m5_71_3_report.py --summary ../data/m5_71_3_summary.json --plots ../plots --tables <run folder>/m5_71_3_tables.md`.
