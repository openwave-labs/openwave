# M5.71.4, findings: bodies that can stretch, in an elastic medium, against the clock law

> The record of [M5.71.4](m5_71_4_task_details.md) under its plan (the TASK PLANNING section, §§ 1 to 7, with amendment 1 of § 10, made before the freeze of the script, and amendment 2 of § 11, made after the words of the first read). The task read the conditions B1 to B5 and the field's law, by the rules of [M5.71.3](m5_71_3_task_details.md) §§ 4 to 6, on one body that deforms uniformly and turns, under four kinds of surroundings, on a body with a material long axis in three dimensions, and on the small waves of a medium of such bodies. Desk work: symbolic steps and short computations in one process. The record is read 2 (frozen identity `a017c35c8a6be74b3888eefe5c8e19ac9eada016a4288a10468f5ae89c1bd5f9`); read 1 and both amendments are in § 9. Summary: [`m5_71_4_summary.json`](../data/m5_71_4_summary.json). Scripts: [`m5_71_4_stretch.py`](../scripts/m5_71_4_stretch.py) (the members, the steps, the checks K-1 to K-8, the words from one function of the result files, the driver), M5.71.3's [`m5_71_3_readers.py`](../scripts/m5_71_3_readers.py) (pinned, read by K-4), and [`m5_71_4_report.py`](../scripts/m5_71_4_report.py) (a reader written after the words: the summary, the plot, this page's tables). The plot: [`m5_71_4_clock_and_waves.png`](../plots/m5_71_4_clock_and_waves.png). Previous task: [M5.71.3 findings](m5_71_3_findings.md).

## 1. The body and its two charges

The equations first; the rest of the setting, (N4) to (N5), the springs, the locks and the members, is in § 3, with the equation-to-code map. A small body deforms uniformly: a point at $`X`$ in the body sits at $`F X`$, $`\det F \gt 0`$, with $`m`$ the second moment of its mass, the same about every axis:

```math
T = \tfrac{m}{2} \ \mathrm{tr} \left( \dot F^{T} \dot F \right) , \qquad F = B \ U , \qquad U = U^{T} \gt 0 \qquad (N1)
```

In the cross-section $`F = R(\alpha) \ \mathrm{diag}(p, q) \ R(- \beta)`$, the split $`\delta = p - q`$, $`s = p + q`$, the body turned by $`\chi = \alpha - \beta`$. For an energy of $`p`$ and $`q`$ alone, two charges are conserved, the angular momentum $`L`$ and the circulation $`C`$:

```math
L = \frac{\partial T}{\partial \dot\alpha} , \quad C = \frac{\partial T}{\partial \dot\beta} \qquad (N2) , \qquad T_{\mathrm{turn}} = \frac{(L + C)^{2}}{4 m \ \delta^{2}} + \frac{(L - C)^{2}}{4 m \ s^{2}} \qquad (N3)
```

A pattern that turns through a body at rest has $`L = C`$ and only the first term, an inertia quadratic in the split; a body that turns as a whole without a split has $`L = - C`$ and only the second.

## 2. The result in plain words

**No word of read 2 differs from its expected word.** Of the 1451 words of the record, 103 carry an expected word (the plan's § 4 with amendment 1) and all 103 read as expected. The other 1348 carry none: the 1344 words of 6c (192 points, seven places each) and the 4 count outcomes of the free and the neighbor-locked members.

**Which body carries the clock.** A body whose turn is held by the lock to the medium's displacement carries it: at every lock read ($`\kappa / k = 10^{-2}, 1, 10^{2}`$) and under both spring laws it meets B1 to B4 and gives THE LAW (the split's exponent 0.500000000017 under Hooke's law, the rate tending to $`\Omega_c = \sqrt{k / m} / 4 = 0.25`$, the least energy $`E = \Omega_c J`$), because a pattern that turns through a body that does not turn has the inertia $`m \delta^{2}`$. The irrotational body gives THE LAW too and lacks B2 by its rule, because its inertia $`m (p^{2} - q^{2})^{2} / 2 (p^{2} + q^{2})`$ equals $`m \delta^{2}`$ at leading order only (the ratio runs from 0.8 to 0.9998 on the family). The free body and the body locked to its neighbors do not carry it under the plan's reading, which holds $`L`$ and lets $`C`$ adjust: the least state then has no split at any of the 17 charges (ZERO AT EVERY CHARGE), because a body that turns as a whole has an inertia that does not vanish with the split; under the other reading, $`C`$ held at $`L`$, (N3) gives the free body the locked member's energy at $`J = 2 L`$, the energy that gives the law there (§ 4, a link added on the page; no word was read under that reading). These words rest on amendment 2 (below), and every word on a locked member holds for the medium taken at rest, as § 1 of the plan states.

**What the lock costs.** With a material long axis ($`\ell = 2`$) only the full lock holds the axis: B5 reads MET at $`\kappa / k = 1`$ and 100 and LACKS at 0.01. The threshold in closed form, $`\kappa_c = \tfrac{1}{2} m (\ell^{2} + 1) \Omega_c^{2} = 0.05208 \ k`$, is the limit of small charge with the stretch held (computed 0.05210 at $`J = 10^{-6}`$); with the stretch relaxed, the reading B5 uses, the computed threshold is $`0.0540 \ k`$ to $`0.0544 \ k`$ under Hooke's law and $`0.0533 \ k`$ to $`0.0541 \ k`$ under the second law at the three charges, so by the computed thresholds the clock is still a saddle between $`\kappa_c`$ and those values (B5 itself was read at the three stiffnesses only). At $`\kappa = 0.01 \ k`$ the clock is a saddle along the tilts (curvature -0.0888) and a state tilted by 0.10° to 10.4° lies lower; the twist lock alone leaves the tilt curvature at -0.108 at every stiffness read, and with no lock the body turning about an axis at 90° to its long axis lies at 0.4 of the clock's energy. The price (5a): a texture of the long axis that the displacement does not follow costs the full lock $`2 \kappa (1 - \cos \theta)`$ per body, with no gradient in it, while the neighbor lock prices gradients only.

**Does the clock keep its charge.** Along `e_L` the turning split is one wave, with the bend $`D_2 = A / m \omega_0`$: 6b reads FLAT at $`A = 0`$ and HOLDS TOGETHER at $`A \gt 0`$ under both laws, by the sign of the body's own quartic ($`-3 k / 1024`$ and $`-3 k / 128`$), a sign condition at small charge that does not decide a lump's stability in three dimensions. That sign is the free body's: printed beside with no word, the quartic of a round body held in the medium stays negative under Hooke's law and turns positive under the second law above $`\mu_e / \mu_m = 3.2`$, which the grid reaches at $`\mu_m = 0.25`$. In 6c, 111 of the 192 points read NO CHANNEL and 81 read CHANNEL AT `k_*`: no point has a channel along `e_L`, 39 have one across it on an axis, 58 on each face diagonal and 81 on the body diagonal and in the zone, all at $`k_* a`$ between 0.51 and 5.25. The direct coupling $`A`$ opens them (none of the 48 points at $`A = 0`$, 43 of 48 at $`A = 1`$), at every mass, the body that fills its cell ($`m = 0.08`$) included (13 of 48); the wave found first is a stretch wave at 36 points, the body's turn at 29, the longitudinal wave of the displacement at 8 and a transverse wave (the review's light) at 4, and at 4 points the shares of the body's turn and a stretch wave are equal to round-off, so the record's name there is decided by the last bit.

**The count.** No member REMOVES an input, so no relation among the field's inputs follows. The displacement-locked and the irrotational members read REBUILDS WITH MORE FREEDOM, as expected; by the rule of M5.71.3 § 6 the record says so and the series stops, as the post of 2026-12-13 stated, and the word does not license "that no other member would do better". What remains is a mechanism (where the kinetic term comes from, what bars the rotor and at what price, whether light and a clock that keeps fit in one medium), and, in the plan's words, whether that is worth a further step is the author's to say. The free and the neighbor-locked members read DOES NOT GIVE THE LAW, with no expected word in § 4; their split and rate at fixed charge are printed beside the law's in § 7, and the word does not license "that no level of entities gives it".

**What rests on amendment 2.** Read 1 withheld 63 words, every word of parts 2, 3 and 3a, and read 12 outcomes of the count NOT DECIDED (8 with an expected word, the 8 that § 11 of the plan first counted, and the 4 of the free and the neighbor-locked members, as its dated correction states), because K-2 was not met: its failing input started from a state that turns the locked body inside out ($`\det F`$ below zero), outside the domain of § 1, and in the writer's test the drift of $`J`$ also fell with more directions in the average of the springs (§ 9). Amendment 2 changed that start alone, and it was made after those words had been read, with the user's go; the numbers behind the withheld words had pointed to the expected words, so the change was not made blind. The two reads differ in 7 values, all in K-2's record; every part file holds the same values in both reads (no file is equal byte for byte, since each carries the number of its read). Every word of parts 2, 3 and 3a and every outcome of the count rests on amendment 2, and §§ 4 and 7 mark them.

**Known before the run.** Every word of parts 1 to 5 and 7, of 6a and of 6b was known before the run, from the definitions, the plan-time probes (the plan's § 7) and the audit of the script, which found the sign of the medium quartic turning at 16/5 before the freeze; the run certifies these words by checked steps and computed states. Part 6c had no expected word and was not known: a probe at plan time, on the lattice's axes, had seen a crossing only for a heavy body ($`m = 3`$, off the grid), and the run, on five directions and the whole zone, finds channels at all four masses of the grid.

## 3. The field, the springs, the locks, the members, the medium

(N1) to (N3) are in § 1. The field is read from the stretch in space, $`Q = (F F^{T})^{1/2} = B U B^{T}`$ up to its trace (N4), standing at $`\alpha`$ with the split $`\delta`$. The energy of the stretch is a set of central springs of one law, $`W(F) = \langle f(\lvert F n \rvert / r_0(n)) \rangle_n`$ with $`f(1) = f'(1) = 0`$, $`f''(1) = k`$; $`r_0 = 1`$ in the cross-section and $`r_0(n) = \lvert \mathrm{diag}(1, 1, \ell) \ n \rvert`$ in three dimensions. The two laws are Hooke's, $`\tfrac{k}{2} (r - 1)^{2}`$, and the second, $`\tfrac{k}{8} (r^{2} - 1)^{2}`$ ($`k_3 = k_4 = 3 k`$). The locks: to the medium's displacement, $`\kappa (3 - \mathrm{tr} \ B)`$ with the medium at rest, $`2 \kappa (1 - \cos \chi)`$ in the cross-section; on the twist about the material axis only, $`2 \kappa (1 - \cos \psi)`$; to the neighbors, $`\tfrac{\kappa}{2} \sum (3 - \mathrm{tr} \ B_k^{T} B_l)`$, zero on bodies alike.

The members at fixed charge, with the rate free, as the script writes them (the free and the neighbor-locked hold $`L`$ with $`C`$ free; the displacement-locked hold $`J = L + C`$ with $`P = L - C`$ free; the irrotational hold $`L`$ with $`C = 0`$):

```math
E_{\mathrm{free}} = W + \frac{L^{2}}{m (\delta^{2} + s^{2})} , \qquad E_{\mathrm{locked}} = \frac{J^{2}}{4 m \delta^{2}} + \frac{P^{2}}{4 m s^{2}} + W + 2 \kappa (1 - \cos \chi) , \qquad E_{\mathrm{irr}} = \frac{L^{2}}{4 m} \left( \frac{1}{\delta^{2}} + \frac{1}{s^{2}} \right) + W
```

B2 is read at fixed charge on the family $`0 \lt \delta \le 1`$ at $`s = 2`$, with $`I_{\mathrm{eff}} = J^{2} / 4 T_{\min}`$. In three dimensions the locked bodies have $`E = W(U) + \mathrm{lock}(B) + J^{2} / 2 m \lVert [G, F] \rVert^{2}`$, with $`G`$ the generator of turns about `e_L`; the body with no lock holds the vector $`L = J e_L`$, $`E = W(U) + \tfrac{1}{2} J^{2} \ e_L^{T} I_{\mathrm{rig}}(F)^{-1} e_L`$ with $`I_{\mathrm{rig}} = m (\mathrm{tr}(F F^{T}) \ 1 - F F^{T})`$. The threshold of part 5:

```math
\kappa_c = \tfrac{1}{2} m (\ell^{2} + 1) \Omega_c^{2} , \qquad \Omega_c^{2} = \frac{c}{m} , \qquad c = \frac{k}{8} \left\langle \frac{(n_x^{2} - n_y^{2})^{2}}{r_0(n)^{4}} \right\rangle_n
```

**The medium** (part 6), per unit volume, $`G = \nabla \xi`$ and $`P`$ the body's small deformation, on a cubic lattice of spacing $`a`$ with $`q_j = (2 / a) \sin(k_j a / 2)`$ in every direction (amendment 1, point 4):

```math
w = \mu_e \lvert \mathrm{dev}(G - P) \rvert^{2} + \tfrac{K_e}{2} \mathrm{tr}(G - P)^{2} + \mu_c \lvert \mathrm{skew}(G - P) \rvert^{2} + \mu_m \lvert \mathrm{dev} \ P \rvert^{2} + \tfrac{K_m}{2} \mathrm{tr}(P)^{2} + \tfrac{A}{2} \lvert \nabla P \rvert^{2} , \qquad t = \tfrac{\rho}{2} \dot\xi^{2} + \tfrac{m}{2} \lvert \dot P \rvert^{2} \qquad (N5)
```

with $`\omega_0 = \sqrt{2 (\mu_e + \mu_m) / m}`$ and $`\mu_c = \kappa / 2 a^{3}`$ (amendment 1, point 1). The bends of the stretch waves, $`\omega = \omega_0 + \tfrac{1}{2} D k^{2}`$, per sector $`m`$ of the turn about $`k`$:

```math
D_0 = \frac{A + 8 \mu_e^{2} / 3 \rho \omega_0^{2}}{m \omega_0} , \qquad D_1 = \frac{A + 2 \mu_e^{2} / \rho \omega_0^{2}}{m \omega_0} , \qquad D_2 = \frac{A}{m \omega_0}
```

The turning split about `e_L` is $`Z = S_1 + i S_2`$, the two traceless tensors with $`m = \pm 2`$ about `e_L`. A wave of 6c counts where its overlap with the split, $`\sum \lvert \langle \mathrm{wave}, Z \rangle \rvert^{2}`$ in the mass-normalized coordinates, is at least $`10^{-10}`$ (amendment 1, point 5).

**The equation-to-code map** (line ranges read from the tracked script, equal byte for byte to the frozen copy of read 2, sha256 `e812725f4ac03176d94e9395254d776c7299ffe767c67ced83c1b0fb31b703ad`):

| What | Function And Lines |
| --- | --- |
| (N1), (N2), (N4) in the cross-section | [`_F2num`](../scripts/m5_71_4_stretch.py#L2035-L2036), [`_F2dot`](../scripts/m5_71_4_stretch.py#L2039-L2042), [`L_C_num`](../scripts/m5_71_4_stretch.py#L2045-L2047) |
| (N1) to (N4), the steps | [`steps_part1`](../scripts/m5_71_4_stretch.py#L2055-L2097) |
| the springs, cross-section | [`law_g`](../scripts/m5_71_4_stretch.py#L675-L683), [`W2`](../scripts/m5_71_4_stretch.py#L690-L711) |
| (N3), the members at fixed charge | [`Member2D.kinetic`](../scripts/m5_71_4_stretch.py#L742-L777), [`Member2D.energy`](../scripts/m5_71_4_stretch.py#L779-L810), [`Member2D.rate`](../scripts/m5_71_4_stretch.py#L819-L830), [`Member2D.t_min_unit`](../scripts/m5_71_4_stretch.py#L832-L835) |
| the global least, Newton | [`grad_tol`](../scripts/m5_71_4_stretch.py#L862-L865), [`newton`](../scripts/m5_71_4_stretch.py#L868-L910), [`global_least`](../scripts/m5_71_4_stretch.py#L913-L946) |
| B1 to B5, the law | [`law_rule`](../scripts/m5_71_4_stretch.py#L451-L479), [`read_B1`](../scripts/m5_71_4_stretch.py#L490-L499), [`read_B2`](../scripts/m5_71_4_stretch.py#L502-L536), [`read_B3`](../scripts/m5_71_4_stretch.py#L539-L560), [`read_B5`](../scripts/m5_71_4_stretch.py#L569-L594) |
| the members' records (parts 2, 3, 3a) | [`member2d_record`](../scripts/m5_71_4_stretch.py#L999-L1054), [`free_zero_profile`](../scripts/m5_71_4_stretch.py#L979-L996), [`relaxed_in_S`](../scripts/m5_71_4_stretch.py#L838-L849) |
| parts 2, 3, 3a, the steps | [`steps_part2`](../scripts/m5_71_4_stretch.py#L2100-L2110), [`steps_part3`](../scripts/m5_71_4_stretch.py#L2113-L2187) |
| part 4, the relaxed quartic | [`per_angle_poly`](../scripts/m5_71_4_stretch.py#L2193-L2219), [`avg_taylor`](../scripts/m5_71_4_stretch.py#L2222-L2233), [`relaxed_quartic_from`](../scripts/m5_71_4_stretch.py#L2236-L2243), [`relaxed_quartic_claim`](../scripts/m5_71_4_stretch.py#L2249-L2250), [`steps_part4`](../scripts/m5_71_4_stretch.py#L2274-L2303) |
| the springs in three dimensions | [`sphere_nodes`](../scripts/m5_71_4_stretch.py#L1058-L1065), [`W3`](../scripts/m5_71_4_stretch.py#L1108-L1130), [`c3_closed`](../scripts/m5_71_4_stretch.py#L1133-L1137), [`omega_c3`](../scripts/m5_71_4_stretch.py#L1140-L1141), [`kappa_c_formula`](../scripts/m5_71_4_stretch.py#L1144-L1145) |
| the body in three dimensions, the locks | [`Body3D._ke_locked`](../scripts/m5_71_4_stretch.py#L1160-L1189), [`Body3D._ke_free`](../scripts/m5_71_4_stretch.py#L1191-L1225), [`Body3D._lock`](../scripts/m5_71_4_stretch.py#L1228-L1259), [`Body3D.energy`](../scripts/m5_71_4_stretch.py#L1269-L1292) |
| part 5, B5 and the threshold | [`schur_tilts`](../scripts/m5_71_4_stretch.py#L1371-L1392), [`threshold_kappa`](../scripts/m5_71_4_stretch.py#L1408-L1419), [`thresholds_3d`](../scripts/m5_71_4_stretch.py#L1495-L1513), [`body3d_record`](../scripts/m5_71_4_stretch.py#L1422-L1492), [`steps_part5`](../scripts/m5_71_4_stretch.py#L2306-L2341) |
| 5a, the cost | [`lock_energies`](../scripts/m5_71_4_stretch.py#L2348-L2353), [`steps_part5a`](../scripts/m5_71_4_stretch.py#L2356-L2408) |
| (N5), the stiffness on a plane wave | [`stiffness`](../scripts/m5_71_4_stretch.py#L1595-L1606), [`mass_half_inv`](../scripts/m5_71_4_stretch.py#L1609-L1610), [`lattice_q`](../scripts/m5_71_4_stretch.py#L1613-L1614), [`lattice_qvec`](../scripts/m5_71_4_stretch.py#L1860-L1861), [`omega0`](../scripts/m5_71_4_stretch.py#L1617-L1618) |
| K-8, the chain in real space | [`w_real`](../scripts/m5_71_4_stretch.py#L1621-L1630), [`chain_matrix`](../scripts/m5_71_4_stretch.py#L1633-L1650), [`formula_spectrum`](../scripts/m5_71_4_stretch.py#L1653-L1661) |
| 6a, the bends | [`effective_matrix`](../scripts/m5_71_4_stretch.py#L1690-L1702), [`D_closed`](../scripts/m5_71_4_stretch.py#L1705-L1709), [`sym_effective`](../scripts/m5_71_4_stretch.py#L2424-L2495), [`bends_exact`](../scripts/m5_71_4_stretch.py#L2538-L2547), [`steps_part6`](../scripts/m5_71_4_stretch.py#L2550-L2572) |
| 6b, the word and the medium quartic | [`read_6b`](../scripts/m5_71_4_stretch.py#L1993-L2015), [`round_body_quartic`](../scripts/m5_71_4_stretch.py#L2831-L2875) |
| 6c, the sectors, the split, the crossings | [`sectors`](../scripts/m5_71_4_stretch.py#L1723-L1735), [`split_vectors`](../scripts/m5_71_4_stretch.py#L1738-L1753), [`content_name`](../scripts/m5_71_4_stretch.py#L1768-L1782), [`spectrum_at`](../scripts/m5_71_4_stretch.py#L1785-L1792), [`radial_crossings`](../scripts/m5_71_4_stretch.py#L1804-L1837), [`overlap_at`](../scripts/m5_71_4_stretch.py#L1840-L1857) |
| 6c, the directions, the zone, the word | [`zone_points`](../scripts/m5_71_4_stretch.py#L1869-L1878), [`channel_finds`](../scripts/m5_71_4_stretch.py#L1895-L1990), [`channel_word`](../scripts/m5_71_4_stretch.py#L1881-L1888) |
| the second harmonic's rule | [`second_harmonic_step`](../scripts/m5_71_4_stretch.py#L2575-L2602) |
| the speeds at long wavelength | [`long_wave_speeds`](../scripts/m5_71_4_stretch.py#L1671-L1677) |
| part 7, the count | [`count_relations`](../scripts/m5_71_4_stretch.py#L2627-L2703), [`count_tally`](../scripts/m5_71_4_stretch.py#L2706-L2726), [`steps_part7`](../scripts/m5_71_4_stretch.py#L2605-L2623) |
| the integrator (K-2, K-7) | [`integrate_2d`](../scripts/m5_71_4_stretch.py#L3013-L3058), [`min_det`](../scripts/m5_71_4_stretch.py#L3065-L3068), [`check_K2`](../scripts/m5_71_4_stretch.py#L3071-L3095), [`check_K7`](../scripts/m5_71_4_stretch.py#L3300-L3335) |
| the words | [`GUARDS`](../scripts/m5_71_4_stretch.py#L3386-L3390), [`words_from_files`](../scripts/m5_71_4_stretch.py#L3421-L3515), [`expected_words`](../scripts/m5_71_4_stretch.py#L3539-L3572), [`beside`](../scripts/m5_71_4_stretch.py#L3575-L3586) |
| the driver | [`freeze`](../scripts/m5_71_4_stretch.py#L3599-L3615), [`run_sequence`](../scripts/m5_71_4_stretch.py#L3656-L3750) |

## 4. The members

The words of parts 2, 3 and 3a per member and law, with the numbers behind each and the expected word. Every word here rests on amendment 2 (read 1 withheld them); B4 rests on the definitions (Noether's charge and least energy at fixed charge). B1 to B3 and the law rest on the computed states at the 17 charges of the law (the clock state always a candidate, at least 3 converged starts of 20) and on the steps: 2.neighbor_alike for the neighbor lock; 3.T_locked, 3.least_locked, 3.raw_term_2d and 3.raw_term_3d for the displacement lock (the field's raw kinetic term $`\tfrac{m}{2} \mathrm{tr} \ \dot Q^{2}`$ follows from (N1) for a body held at $`B = 1`$); 3a.I_eff for the irrotational body. ZERO AT EVERY CHARGE on the free and the neighbor-locked members is read from the symmetry of the least state: the energy at each split of a profile from $`10^{-4}`$ to 1 lies above the energy at zero split, at every charge, by a worst margin of $`6.25 \times 10^{-10}`$.

![Panel (a): the least energy at fixed charge of each cross-section member against the charge, Hooke's law, with the law's slope 1 and the slope 2 of a body turning whole. Panel (b): the waves of (N5) along e_L and along the body diagonal at a grid point with a channel (mu_c = 0, mu_m = 0.25, m = 1, A = 0.2) and at one without (the same with A = 0), the clock's frequency as a dashed line, the waves that overlap the turning split marked. Panel (c): the word of 6c at each of the 192 points, with a mark for the wave found first](../plots/m5_71_4_clock_and_waves.png)

| Member, Law | B1 / B2 / B3 / B4 | The Law | Expected | Numbers |
| --- | --- | --- | --- | --- |
| free, hooke | LACKS / LACKS / MET / MET | ZERO AT EVERY CHARGE | LACKS / LACKS / MET / MET; ZERO AT EVERY CHARGE | split 0 at all 17 charges (worst margin 6.25e-10); B2: KE / (I W^2) from 1.25 to 1600; B3 curvature 0.125 |
| neighbor, hooke | LACKS / LACKS / MET / MET | ZERO AT EVERY CHARGE | LACKS / LACKS / MET / MET; ZERO AT EVERY CHARGE | split 0 at all 17 charges (worst margin 6.25e-10); B2: KE / (I W^2) from 1.25 to 1600; B3 curvature 0.125 |
| free, r2 | LACKS / LACKS / MET / MET | ZERO AT EVERY CHARGE | LACKS / LACKS / MET / MET; ZERO AT EVERY CHARGE | split 0 at all 17 charges (worst margin 6.25e-10); B2: KE / (I W^2) from 1.25 to 1600; B3 curvature 0.125 |
| neighbor, r2 | LACKS / LACKS / MET / MET | ZERO AT EVERY CHARGE | LACKS / LACKS / MET / MET; ZERO AT EVERY CHARGE | split 0 at all 17 charges (worst margin 6.25e-10); B2: KE / (I W^2) from 1.25 to 1600; B3 curvature 0.125 |
| locked kappa/k=0.01, hooke | MET / MET / MET / MET | THE LAW | MET / MET / MET / MET; THE LAW | exponent 0.500000000017, rate slope -3.45e-11; B2: one constant 1 on 40 points; B3 curvature 0.125 |
| locked kappa/k=1, hooke | MET / MET / MET / MET | THE LAW | MET / MET / MET / MET; THE LAW | exponent 0.500000000017, rate slope -3.45e-11; B2: one constant 1 on 40 points; B3 curvature 0.125 |
| locked kappa/k=100, hooke | MET / MET / MET / MET | THE LAW | MET / MET / MET / MET; THE LAW | exponent 0.500000000017, rate slope -3.45e-11; B2: one constant 1 on 40 points; B3 curvature 0.125 |
| irrotational, hooke | MET / LACKS / MET / MET | THE LAW | MET / LACKS / MET / MET; THE LAW | exponent 0.500000000017, rate slope 1.50e-10; B2: KE / (I W^2) from 0.8 to 0.9998; B3 curvature 0.125 |
| locked kappa/k=0.01, r2 | MET / MET / MET / MET | THE LAW | MET / MET / MET / MET; THE LAW | exponent 0.500000000138, rate slope -2.77e-10; B2: one constant 1 on 40 points; B3 curvature 0.125 |
| locked kappa/k=1, r2 | MET / MET / MET / MET | THE LAW | MET / MET / MET / MET; THE LAW | exponent 0.500000000138, rate slope -2.77e-10; B2: one constant 1 on 40 points; B3 curvature 0.125 |
| locked kappa/k=100, r2 | MET / MET / MET / MET | THE LAW | MET / MET / MET / MET; THE LAW | exponent 0.500000000138, rate slope -2.77e-10; B2: one constant 1 on 40 points; B3 curvature 0.125 |
| irrotational, r2 | MET / LACKS / MET / MET | THE LAW | MET / LACKS / MET / MET; THE LAW | exponent 0.500000000138, rate slope -9.21e-11; B2: KE / (I W^2) from 0.8 to 0.9998; B3 curvature 0.125 |

In panel (a) the free and the neighbor-locked members lie on $`E = J^{2} / 4 m`$ (the body turning whole with no split), and the displacement-locked members at the three locks and the irrotational member lie on one line of slope 1, $`E = \Omega_c J`$ at leading order ($`E / J = 0.25 = \Omega_c`$ in the files, at every charge up to $`10^{-7}`$). The convention is the field's: here $`J = 2 m \delta^{2} \Omega`$, and M5.71.3's (E2), $`E_J = V - V_{\mathrm{vac}} + J^{2} / 4 I`$ with $`I = \delta^{2}`$, has $`J = 2 I \Omega`$, so $`m \delta^{2}`$ stands for $`I`$ and the least energy at small charge is $`\Omega_c J`$ in both. The second law gives the same words; its numbers are in the summary.

**The free member at $`C = L`$** (a link added on the page). The plan's § 2 asks the free member's energy with $`C`$ held at $`L`$ printed beside; the record does not hold it. It follows from step 1.N3: at $`C = L`$, (N3) reads $`T_{\mathrm{turn}} = (2 L)^{2} / 4 m \delta^{2}`$, the displacement-locked member's turning energy at $`J = 2 L`$ with $`P = 0`$, and with no lock to pay at $`\chi = 0`$ the free body's least energy at fixed $`L`$ is the locked member's at $`J = 2 L`$, the energy from which that member reads THE LAW. The words of part 2 rest on the plan's reading, $`L`$ held and $`C`$ free to adjust; under this one no word was read.

**Part 3, the review's options for the body's own turn** (printed, no word): the pattern's turn is free, option (ii); the body's turn is pinned, (iii) where its gap $`\sqrt{\kappa / m}`$ (amendment 1, point 1), read for a body at rest, lies above the clock's rate and (iv) below it. The first wording's gap $`\sqrt{2 \kappa / m}`$ gives the same option at the three locks.

| kappa / k | Gap sqrt(kappa/m) | Gap As First Written | Clock Rate | Option | Option As First Written | mu_c a^3 |
| --- | --- | --- | --- | --- | --- | --- |
| 0.01 | 0.1 | 0.1414 | 0.25 | (iv) | (iv) | 0.005 |
| 1 | 1 | 1.414 | 0.25 | (iii) | (iii) | 0.5 |
| 100 | 10 | 14.14 | 0.25 | (iii) | (iii) | 50 |

**Part 4, the relaxed quartic.** Step 4.relaxed_quartic: the quartic of the split with the size relaxed, $`- \delta^{4} (3 k^{2} + 2 k k_3 - k k_4 + 2 k_3^{2}) / 1024 k`$, CONFIRMED; NEGATIVE for both laws, $`-3 k / 1024`$ (Hooke) and $`-3 k / 128`$ (the second law), as expected. The rate falls by 1 % at the split 0.449 (Hooke) and 0.163 (the second law), on the locked member. Rests on the steps 4.relaxed_quartic and 4.gap_and_size; not on amendment 2.

## 5. The lock and the long axis

The body with a material long axis ($`\ell = 2`$, $`k = m = 1`$), at the tilt charges $`J = 10^{-6}, 10^{-4}, 10^{-2}`$: B5 per lock and law, the smallest tilt curvature at the clock with every variable relaxed, and the global least among the clock and at least 20 converged starts. A curvature counts as negative below $`-10^{-10}`$ times its scale.

| Member, Law | B5 | Expected | Smallest Tilt Curvature | Rests On | Global Least (20 Converged Starts Needed) |
| --- | --- | --- | --- | --- | --- |
| no lock, hooke | LACKS | LACKS | -2.9987e-05 | the saddle along a tilt at the clock | J 1.000e-06: least is not the clock, E 1.000e-13 against 2.500e-13, axis tilted 90 deg<br>J 1.000e-04: least is not the clock, E 1.000e-09 against 2.500e-09, axis tilted 90 deg<br>J 0.01: least is not the clock, E 1.000e-05 against 2.500e-05, axis tilted 90 deg |
| twist lock kappa/k=0.01, hooke | LACKS | LACKS | -0.10883 | the saddle along a tilt at the clock | J 1.000e-06: 0 converged starts, 20 needed<br>J 1.000e-04: 4 converged starts, 20 needed<br>J 0.01: least is not the clock, E 6.000e-06 against 0.001441, axis tilted 48.2 deg |
| twist lock kappa/k=1, hooke | LACKS | LACKS | -0.10883 | the saddle along a tilt at the clock | J 1.000e-06: 0 converged starts, 20 needed<br>J 1.000e-04: 0 converged starts, 20 needed<br>J 0.01: 9 converged starts, 20 needed |
| twist lock kappa/k=100, hooke | LACKS | LACKS | -0.10883 | the saddle along a tilt at the clock | J 1.000e-06: 0 converged starts, 20 needed<br>J 1.000e-04: 0 converged starts, 20 needed<br>J 0.01: 2 converged starts, 20 needed |
| full lock kappa/k=0.01, hooke | LACKS | LACKS | -0.088832 | the saddle along a tilt at the clock | J 1.000e-06: least is not the clock, E 6.308e-08 against 1.443e-07, axis tilted 0.104 deg<br>J 1.000e-04: least is not the clock, E 6.308e-06 against 1.443e-05, axis tilted 1.04 deg<br>J 0.01: least is not the clock, E 6.320e-04 against 0.001441, axis tilted 10.4 deg |
| full lock kappa/k=1, hooke | MET | MET | 1.8912 | the global least | J 1.000e-06: least is the clock, E 1.443e-07 against 1.443e-07, axis tilted 8.54e-07 deg<br>J 1.000e-04: least is the clock, E 1.443e-05 against 1.443e-05, axis tilted 0 deg<br>J 0.01: least is the clock, E 0.001441 against 0.001441, axis tilted 0 deg |
| full lock kappa/k=100, hooke | MET | MET | 199.89 | the global least | J 1.000e-06: least is the clock, E 1.443e-07 against 1.443e-07, axis tilted 0 deg<br>J 1.000e-04: least is the clock, E 1.443e-05 against 1.443e-05, axis tilted 0 deg<br>J 0.01: least is the clock, E 0.001441 against 0.001441, axis tilted 0 deg |
| no lock, r2 | LACKS | LACKS | -2.9987e-05 | the saddle along a tilt at the clock | J 1.000e-06: least is not the clock, E 1.000e-13 against 2.500e-13, axis tilted 90 deg<br>J 1.000e-04: least is not the clock, E 1.000e-09 against 2.500e-09, axis tilted 90 deg<br>J 0.01: least is not the clock, E 1.000e-05 against 2.500e-05, axis tilted 90 deg |
| twist lock kappa/k=0.01, r2 | LACKS | LACKS | -0.10813 | the saddle along a tilt at the clock | J 1.000e-06: 0 converged starts, 20 needed<br>J 1.000e-04: 4 converged starts, 20 needed<br>J 0.01: least is not the clock, E 6.000e-06 against 0.001433, axis tilted 48.2 deg |
| twist lock kappa/k=1, r2 | LACKS | LACKS | -0.10813 | the saddle along a tilt at the clock | J 1.000e-06: 0 converged starts, 20 needed<br>J 1.000e-04: 1 converged starts, 20 needed<br>J 0.01: 8 converged starts, 20 needed |
| twist lock kappa/k=100, r2 | LACKS | LACKS | -0.10813 | the saddle along a tilt at the clock | J 1.000e-06: 0 converged starts, 20 needed<br>J 1.000e-04: 0 converged starts, 20 needed<br>J 0.01: 2 converged starts, 20 needed |
| full lock kappa/k=0.01, r2 | LACKS | LACKS | -0.088132 | the saddle along a tilt at the clock | J 1.000e-06: least is not the clock, E 6.308e-08 against 1.443e-07, axis tilted 0.104 deg<br>J 1.000e-04: least is not the clock, E 6.308e-06 against 1.443e-05, axis tilted 1.04 deg<br>J 0.01: least is not the clock, E 6.320e-04 against 0.001433, axis tilted 10.4 deg |
| full lock kappa/k=1, r2 | MET | MET | 1.8919 | the global least | J 1.000e-06: least is the clock, E 1.443e-07 against 1.443e-07, axis tilted 8.54e-07 deg<br>J 1.000e-04: least is the clock, E 1.443e-05 against 1.443e-05, axis tilted 0 deg<br>J 0.01: least is the clock, E 0.001433 against 0.001433, axis tilted 0 deg |
| full lock kappa/k=100, r2 | MET | MET | 199.89 | the global least | J 1.000e-06: least is the clock, E 1.443e-07 against 1.443e-07, axis tilted 0 deg<br>J 1.000e-04: least is the clock, E 1.443e-05 against 1.443e-05, axis tilted 8.54e-07 deg<br>J 0.01: least is the clock, E 0.001433 against 0.001433, axis tilted 0 deg |

Every word of part 5 reads as expected. The no-lock and the twist-locked bodies lack B5 by the saddle at the clock; the full lock lacks it at $`\kappa / k = 0.01`$ and meets it at 1 and 100, where the clock is the global least at each charge. Between those stiffnesses B5 was not read. The global reading of the twist-locked body is empty at most charges (fewer than 20 converged starts; the starts run toward the body turned upside down, where the swing-twist split of $`B`$ is singular and the member's domain ends, `TWIST_GUARD`); its word rests on the saddle alone.

**The threshold.** Step 5.kappa_c_limit: the tilt curvature of the full lock in the limit of small charge with the stretch held is $`2 \kappa - m (\ell^{2} + 1) \Omega_c^{2}`$, so the threshold there is $`\kappa_c = \tfrac{1}{2} m (\ell^{2} + 1) \Omega_c^{2}`$, CONFIRMED. At $`\ell = 2`$, $`\Omega_c = 0.14434`$ and $`\kappa_c = 0.052083 \ k`$. Against the thresholds computed from the Hessian, the words WITHIN at $`J = 10^{-6}`$ under both laws (bars 1 % held, 5 % relaxed). B5 reads the tilts with the stretch relaxed, whose threshold is the larger one (the column "Relaxed"):

| Law | J | Threshold, Stretch Held | Threshold, Relaxed | kappa_c | Off, Held | Off, Relaxed |
| --- | --- | --- | --- | --- | --- | --- |
| hooke | 1.000e-06 | 0.0521027 | 0.0539766 | 0.0520833 | 3.71e-04 | 0.0351 |
| hooke | 1.000e-04 | 0.0522709 | 0.0540618 | 0.0520833 | 0.00359 | 0.0366 |
| hooke | 0.01 | 0.0533694 | 0.0544159 | 0.0520833 | 0.0241 | 0.0429 |
| r2 | 1.000e-06 | 0.0521025 | 0.0539781 | 0.0520833 | 3.69e-04 | 0.0351 |
| r2 | 1.000e-04 | 0.0522597 | 0.0540662 | 0.0520833 | 0.00337 | 0.0367 |
| r2 | 0.01 | 0.0521998 | 0.0533252 | 0.0520833 | 0.00223 | 0.0233 |

**The twist lock, along the swing** (printed, no word; the word rests on the saddle at the clock): the energy at fixed charge with the stretch of the clock held and the body swung about an axis across `e_L`, at the swings 0, 0.5, 1, 2, 2.8, 2.9 and 3 rad (3 rad lies outside the member's domain):

| Member, Law | J | E At Swing 0 (The Clock) | Least Inside The Domain | Ratio |
| --- | --- | --- | --- | --- |
| twist lock kappa/k=0.01, hooke | 1.000e-06 | 1.443e-07 | 7.217e-08 at swing 2 | 0.5 |
| twist lock kappa/k=0.01, hooke | 1.000e-04 | 1.443e-05 | 7.217e-06 at swing 2 | 0.5001 |
| twist lock kappa/k=0.01, hooke | 0.01 | 0.001441 | 7.277e-04 at swing 2 | 0.5051 |
| twist lock kappa/k=1, hooke | 1.000e-06 | 1.443e-07 | 7.217e-08 at swing 2 | 0.5 |
| twist lock kappa/k=1, hooke | 1.000e-04 | 1.443e-05 | 7.217e-06 at swing 2 | 0.5001 |
| twist lock kappa/k=1, hooke | 0.01 | 0.001441 | 7.277e-04 at swing 2 | 0.5051 |
| twist lock kappa/k=100, hooke | 1.000e-06 | 1.443e-07 | 7.217e-08 at swing 2 | 0.5 |
| twist lock kappa/k=100, hooke | 1.000e-04 | 1.443e-05 | 7.217e-06 at swing 2 | 0.5001 |
| twist lock kappa/k=100, hooke | 0.01 | 0.001441 | 7.277e-04 at swing 2 | 0.5051 |
| twist lock kappa/k=0.01, r2 | 1.000e-06 | 1.443e-07 | 7.217e-08 at swing 2 | 0.5 |
| twist lock kappa/k=0.01, r2 | 1.000e-04 | 1.443e-05 | 7.217e-06 at swing 2 | 0.5001 |
| twist lock kappa/k=0.01, r2 | 0.01 | 0.001433 | 7.278e-04 at swing 2 | 0.5078 |
| twist lock kappa/k=1, r2 | 1.000e-06 | 1.443e-07 | 7.217e-08 at swing 2 | 0.5 |
| twist lock kappa/k=1, r2 | 1.000e-04 | 1.443e-05 | 7.217e-06 at swing 2 | 0.5001 |
| twist lock kappa/k=1, r2 | 0.01 | 0.001433 | 7.278e-04 at swing 2 | 0.5078 |
| twist lock kappa/k=100, r2 | 1.000e-06 | 1.443e-07 | 7.217e-08 at swing 2 | 0.5 |
| twist lock kappa/k=100, r2 | 1.000e-04 | 1.443e-05 | 7.217e-06 at swing 2 | 0.5001 |
| twist lock kappa/k=100, r2 | 0.01 | 0.001433 | 7.278e-04 at swing 2 | 0.5078 |

**The cost (5a).** Three steps on a chain of five bodies whose turn grows by $`g`$ per place, each CONFIRMED: the neighbor lock costs $`(N - 1) \ 2 \kappa (1 - \cos g)`$ whatever the common turn (5a.neighbor_gradient_only); the full lock with the medium at rest costs every body $`2 \kappa (1 - \cos \theta_j)`$, with no gradient in it and nonzero at $`g = 0`$ (5a.full_at_rest_per_body); with the displacement following the texture the full lock costs nothing (5a.full_following_free). The steps are close to the definitions; the second reader of the script noted that only the first has content beyond them.

## 6. The waves

**6a, the bends.** Steps 6a.effective_along_eL and 6a.effective_across_eL: the second-order operator of the stretch level from (N5) against the closed forms $`D_0, D_1, D_2`$ of § 3, the numerical side from the exact spectrum at 60 digits; CONFIRMED.

**6b, along `e_L`** (amendment 1, point 2): the turning split feeds the sector $`m = 2`$ about $`k`$ alone (weight 1), so its bend is $`D_2`$; the word is FLAT where $`D_2 = 0`$, else HOLDS TOGETHER or SPREADS by the sign of part 4's quartic, the body's own nonlinearity.

| Law, Direction, A | Word | Expected | Branches Fed |
| --- | --- | --- | --- |
| hooke\|along\|A=0 | FLAT | FLAT | m = 2 weight 1 |
| hooke\|along\|A>0 | HOLDS TOGETHER | HOLDS TOGETHER | m = 2 weight 1 |
| r2\|along\|A=0 | FLAT | FLAT | m = 2 weight 1 |
| r2\|along\|A>0 | HOLDS TOGETHER | HOLDS TOGETHER | m = 2 weight 1 |

**Across `e_L`** (printed, no word): the split feeds three waves about $`k`$, with the weights 3/8, 1/2 and 1/8, and only the one with $`m = 2`$ is a clock.

| Sector About k | Weight | Bend (Section 3) | At A = 0 |
| --- | --- | --- | --- |
| $`m = 0`$ | 0.375 | $`D_0`$ | positive |
| $`m = 1`$ | 0.5 | $`D_1`$ | positive |
| $`m = 2`$ | 0.125 | $`D_2`$ | zero |

**The quartic of a round body held in the medium** (amendment 1, point 3; printed, no word). A round body of central springs, held in a medium that resists its stretch $`r = \mu_e / \mu_m`$ times as much as the body itself, has the relaxed quartic $`q_4(r)`$:

| Law | q4(r) | At r = 0 | Sign Turns At r | On The Grid |
| --- | --- | --- | --- | --- |
| hooke | `-k*(35*r + 176)/(58800*(r + 1))` | `-11*k/3675` | none | r = 0.25: negative, r = 1: negative, r = 4: negative |
| r2 | `k*(5*r - 16)/(1200*(r + 1))` | `-k/75` | 3.2 | r = 0.25: negative, r = 1: negative, r = 4: positive |

The reading behind it, printed with it in the record: the medium is taken as $`r`$ times the central-spring body in its size and in its stretch alike; the body of (N5) on the grid, with $`K_m = \mu_m`$, is not a central-spring body (that body has $`K = 5 \mu / 3`$).

**6c, a channel at the clock's frequency.** At each of the 192 points of the grid ($`\mu_e = K_e = \rho = a = 1`$; $`\mu_c`$ = 0, 0.3, 1, 3; $`\mu_m = K_m`$ = 0.25, 1, 4; $`A`$ = 0, 0.05, 0.2, 1; $`m`$ = 0.08, 0.25, 1, 4), the waves of (N5) that take the frequency $`\omega_0`$ at some `k_*` are found on one radial scan of 512 points to $`\lvert q \rvert = 2 \sqrt{3} / a`$ ((N5) depends on $`q`$ through $`\lvert q \rvert`$ only), the clock's own stretch level left out. A find is read on each of five directions (along `e_L`, across it on an axis, the face diagonal across `e_L`, the face diagonal through `e_L`, the body diagonal) and on a grid of the zone (12 points per half axis), and it counts where the wave overlaps the turning split (bar $`10^{-10}`$); the place "all" reads CHANNEL if any place does. No find fell in the band $`10^{-12}`$ to $`10^{-8}`$ where a larger angle had to confirm it. The words by place, with the incompressible medium (the longitudinal wave removed) beside:

| Place | NO CHANNEL | CHANNEL AT `k_*` | CHANNEL, Incompressible | Incompressible, Recounted At The Corner |
| --- | --- | --- | --- | --- |
| along | 192 | 0 | 0 | 0 |
| across | 153 | 39 | 35 | 35 |
| face diagonal across | 134 | 58 | 55 | 55 |
| face diagonal through e_L | 134 | 58 | 55 | 55 |
| body diagonal | 111 | 81 | 72 | 74 |
| zone | 111 | 81 | 72 | 74 |
| all | 111 | 81 | 72 | 74 |

By parameter (the place "all"):

| Parameter | Value | NO CHANNEL | CHANNEL AT `k_*` | CHANNEL, Incompressible | Incompressible, Recounted |
| --- | --- | --- | --- | --- | --- |
| mu_c | 0 | 35 | 13 | 7 | 9 |
| mu_c | 0.3 | 29 | 19 | 19 | 19 |
| mu_c | 1 | 21 | 27 | 27 | 27 |
| mu_c | 3 | 26 | 22 | 19 | 19 |
| mu_m | 0.25 | 33 | 31 | 28 | 29 |
| mu_m | 1 | 39 | 25 | 21 | 21 |
| mu_m | 4 | 39 | 25 | 23 | 24 |
| A | 0 | 48 | 0 | 0 | 0 |
| A | 0.05 | 40 | 8 | 8 | 8 |
| A | 0.2 | 18 | 30 | 24 | 24 |
| A | 1 | 5 | 43 | 40 | 42 |
| m | 0.08 | 35 | 13 | 13 | 13 |
| m | 0.25 | 31 | 17 | 15 | 16 |
| m | 1 | 24 | 24 | 19 | 20 |
| m | 4 | 21 | 27 | 25 | 25 |

**The incompressible medium, recounted.** At two points, 13 and 46, a wave of the incompressible medium takes the frequency $`\omega_0`$ exactly at the corner of the zone, $`\lvert q \rvert = 2 \sqrt{3} / a`$, the last point of the radial scan; the record's root finder looks for a change of sign and misses that zero by round-off. Read again there by this reader (printed, no word rests on it), both overlap the turning split above the bar, so a recount gives 74 points with a channel in the incompressible medium where the record prints 72 (the last column of the two tables above); the compressible words, the first finds and their overlaps are unchanged. The corner lies at $`k_* a = \pi \sqrt{3} = 5.44`$:

| Point | m About q | `k_*` a (The Corner) | Overlap (Sum Over +m And -m) |
| --- | --- | --- | --- |
| 13 | 1 | 5.4414 | 0.0178 |
| 46 | 1 | 5.4414 | 0.0635 |

**The waves found first.** The record names each wave by its largest kinetic share at `k_*`. At four points that name is decided by round-off: the shares of the body's turn and of a stretch wave are equal to the 15th digit (read again at the crossing by this reader), and the tables and panel (c) mark them as equal:

| Wave Found First | Points |
| --- | --- |
| stretch | 36 |
| body's turn | 29 |
| longitudinal (displacement) | 8 |
| turn = stretch (equal shares) | 4 |
| transverse (displacement) | 4 |

| Point | Name In The Record | Largest Shares, Read Again |
| --- | --- | --- |
| 58 | stretch | turn 0.46594982078853087, stretch 0.46594982078853026, transverse 0.068100358422938878 |
| 101 | body's turn | turn 0.49382716049382808, stretch 0.49382716049382624, transverse 0.012345679012345769 |
| 106 | body's turn | turn 0.49382716049383796, stretch 0.49382716049381514, transverse 0.012345679012346981 |
| 185 | stretch | stretch 0.41666666666666824, turn 0.41666666666666535, transverse 0.16666666666666627 |

Every channel, with the direction where it is found first, $`k_* a`$, the wave (marked "equal shares" at the four points above), its overlap with the split, the directions with a find, and the word of the incompressible medium at the same point as the record prints it (the point number is its place in the record's order):

| Point | mu_c | mu_m | A | m | omega_0 | First Direction | `k_*` a | Wave | Overlap | Directions With A Find | Incompressible |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10 | 0 | 0.25 | 0.2 | 1 | 1.5811 | body diagonal | 4.3595 | stretch | 0.103 | body diagonal | NO CHANNEL |
| 11 | 0 | 0.25 | 0.2 | 4 | 0.79057 | body diagonal | 3.9566 | stretch | 0.114 | body diagonal | CHANNEL AT `k_*` |
| 13 | 0 | 0.25 | 1 | 0.25 | 3.1623 | face diagonal across | 3.1794 | longitudinal (displacement) | 0.0325 | face diagonal across, face diagonal through e_L, body diagonal | NO CHANNEL |
| 14 | 0 | 0.25 | 1 | 1 | 1.5811 | across | 2.1733 | longitudinal (displacement) | 0.136 | across, face diagonal across, face diagonal through e_L, body diagonal | CHANNEL AT `k_*` |
| 15 | 0 | 0.25 | 1 | 4 | 0.79057 | across | 1.6887 | stretch | 0.224 | across, face diagonal across, face diagonal through e_L, body diagonal | CHANNEL AT `k_*` |
| 26 | 0 | 1 | 0.2 | 1 | 2 | body diagonal | 4.308 | stretch | 0.114 | body diagonal | NO CHANNEL |
| 27 | 0 | 1 | 0.2 | 4 | 1 | body diagonal | 3.7046 | stretch | 0.129 | body diagonal | CHANNEL AT `k_*` |
| 29 | 0 | 1 | 1 | 0.25 | 4 | body diagonal | 3.6453 | longitudinal (displacement) | 0.0109 | body diagonal | NO CHANNEL |
| 30 | 0 | 1 | 1 | 1 | 2 | across | 2.5783 | longitudinal (displacement) | 0.131 | across, face diagonal across, face diagonal through e_L, body diagonal | CHANNEL AT `k_*` |
| 31 | 0 | 1 | 1 | 4 | 1 | across | 1.6974 | stretch | 0.246 | across, face diagonal across, face diagonal through e_L, body diagonal | CHANNEL AT `k_*` |
| 43 | 0 | 4 | 0.2 | 4 | 1.5811 | body diagonal | 3.4344 | stretch | 0.151 | body diagonal | NO CHANNEL |
| 46 | 0 | 4 | 1 | 1 | 3.1623 | face diagonal across | 3.0185 | longitudinal (displacement) | 0.103 | face diagonal across, face diagonal through e_L, body diagonal | NO CHANNEL |
| 47 | 0 | 4 | 1 | 4 | 1.5811 | across | 1.9076 | stretch | 0.271 | across, face diagonal across, face diagonal through e_L, body diagonal | CHANNEL AT `k_*` |
| 56 | 0.3 | 0.25 | 0.2 | 0.08 | 5.5902 | body diagonal | 3.7007 | body's turn | 0.00451 | body diagonal | CHANNEL AT `k_*` |
| 57 | 0.3 | 0.25 | 0.2 | 0.25 | 3.1623 | body diagonal | 3.5028 | body's turn | 0.0432 | body diagonal | CHANNEL AT `k_*` |
| 58 | 0.3 | 0.25 | 0.2 | 1 | 1.5811 | face diagonal across | 3.5983 | turn = stretch (equal shares) | 0.233 | face diagonal across, face diagonal through e_L, body diagonal | CHANNEL AT `k_*` |
| 59 | 0.3 | 0.25 | 0.2 | 4 | 0.79057 | face diagonal across | 3.2215 | stretch | 0.334 | face diagonal across, face diagonal through e_L, body diagonal | CHANNEL AT `k_*` |
| 60 | 0.3 | 0.25 | 1 | 0.08 | 5.5902 | across | 1.5152 | body's turn | 1.89e-04 | across, face diagonal across, face diagonal through e_L, body diagonal | CHANNEL AT `k_*` |
| 61 | 0.3 | 0.25 | 1 | 0.25 | 3.1623 | across | 1.5032 | body's turn | 0.00193 | across, face diagonal across, face diagonal through e_L, body diagonal | CHANNEL AT `k_*` |
| 62 | 0.3 | 0.25 | 1 | 1 | 1.5811 | across | 1.4491 | body's turn | 0.0322 | across, face diagonal across, face diagonal through e_L, body diagonal | CHANNEL AT `k_*` |
| 63 | 0.3 | 0.25 | 1 | 4 | 0.79057 | across | 1.3181 | body's turn | 0.204 | across, face diagonal across, face diagonal through e_L, body diagonal | CHANNEL AT `k_*` |
| 74 | 0.3 | 1 | 0.2 | 1 | 2 | body diagonal | 3.9168 | stretch | 0.326 | body diagonal | CHANNEL AT `k_*` |
| 75 | 0.3 | 1 | 0.2 | 4 | 1 | face diagonal across | 4.075 | stretch | 0.452 | face diagonal across, face diagonal through e_L, body diagonal | CHANNEL AT `k_*` |
| 76 | 0.3 | 1 | 1 | 0.08 | 7.0711 | across | 2.3373 | body's turn | 7.92e-05 | across, face diagonal across, face diagonal through e_L, body diagonal | CHANNEL AT `k_*` |
| 77 | 0.3 | 1 | 1 | 0.25 | 4 | across | 2.3156 | body's turn | 9.54e-04 | across, face diagonal across, face diagonal through e_L, body diagonal | CHANNEL AT `k_*` |
| 78 | 0.3 | 1 | 1 | 1 | 2 | across | 2.161 | body's turn | 0.038 | across, face diagonal across, face diagonal through e_L, body diagonal | CHANNEL AT `k_*` |
| 79 | 0.3 | 1 | 1 | 4 | 1 | across | 1.6145 | stretch | 0.336 | across, face diagonal across, face diagonal through e_L, body diagonal | CHANNEL AT `k_*` |
| 91 | 0.3 | 4 | 0.2 | 4 | 1.5811 | body diagonal | 3.4344 | stretch | 0.151 | body diagonal | CHANNEL AT `k_*` |
| 92 | 0.3 | 4 | 1 | 0.08 | 11.18 | body diagonal | 3.759 | body's turn | 1.21e-05 | body diagonal | CHANNEL AT `k_*` |
| 93 | 0.3 | 4 | 1 | 0.25 | 6.3246 | body diagonal | 3.7445 | body's turn | 1.78e-04 | body diagonal | CHANNEL AT `k_*` |
| 94 | 0.3 | 4 | 1 | 1 | 3.1623 | face diagonal across | 3.0185 | longitudinal (displacement) | 0.103 | face diagonal across, face diagonal through e_L, body diagonal | CHANNEL AT `k_*` |
| 95 | 0.3 | 4 | 1 | 4 | 1.5811 | across | 1.9076 | stretch | 0.271 | across, face diagonal across, face diagonal through e_L, body diagonal | CHANNEL AT `k_*` |
| 100 | 1 | 0.25 | 0.05 | 0.08 | 5.5902 | face diagonal across | 2.9505 | body's turn | 0.152 | face diagonal across, face diagonal through e_L, body diagonal | CHANNEL AT `k_*` |
| 101 | 1 | 0.25 | 0.05 | 0.25 | 3.1623 | face diagonal across | 2.5788 | turn = stretch (equal shares) | 0.247 | face diagonal across, face diagonal through e_L, body diagonal | CHANNEL AT `k_*` |
| 102 | 1 | 0.25 | 0.05 | 1 | 1.5811 | face diagonal across | 2.4166 | stretch | 0.294 | face diagonal across, face diagonal through e_L, body diagonal | CHANNEL AT `k_*` |
| 103 | 1 | 0.25 | 0.05 | 4 | 0.79057 | face diagonal across | 2.3726 | stretch | 0.306 | face diagonal across, face diagonal through e_L, body diagonal | CHANNEL AT `k_*` |
| 104 | 1 | 0.25 | 0.2 | 0.08 | 5.5902 | across | 1.5566 | body's turn | 0.0324 | across, face diagonal across, face diagonal through e_L, body diagonal | CHANNEL AT `k_*` |
| 105 | 1 | 0.25 | 0.2 | 0.25 | 3.1623 | across | 1.3537 | body's turn | 0.126 | across, face diagonal across, face diagonal through e_L, body diagonal | CHANNEL AT `k_*` |
| 106 | 1 | 0.25 | 0.2 | 1 | 1.5811 | across | 1.1864 | turn = stretch (equal shares) | 0.247 | across, face diagonal across, face diagonal through e_L, body diagonal | CHANNEL AT `k_*` |
| 107 | 1 | 0.25 | 0.2 | 4 | 0.79057 | across | 1.125 | stretch | 0.294 | across, face diagonal across, face diagonal through e_L, body diagonal | CHANNEL AT `k_*` |
| 108 | 1 | 0.25 | 1 | 0.08 | 5.5902 | across | 0.70042 | body's turn | 0.00189 | across, face diagonal across, face diagonal through e_L, body diagonal | CHANNEL AT `k_*` |
| 109 | 1 | 0.25 | 1 | 0.25 | 3.1623 | across | 0.66322 | body's turn | 0.0152 | across, face diagonal across, face diagonal through e_L, body diagonal | CHANNEL AT `k_*` |
| 110 | 1 | 0.25 | 1 | 1 | 1.5811 | across | 0.5816 | body's turn | 0.103 | across, face diagonal across, face diagonal through e_L, body diagonal | CHANNEL AT `k_*` |
| 111 | 1 | 0.25 | 1 | 4 | 0.79057 | across | 0.51232 | body's turn | 0.233 | across, face diagonal across, face diagonal through e_L, body diagonal | CHANNEL AT `k_*` |
| 119 | 1 | 1 | 0.05 | 4 | 1 | body diagonal | 5.2532 | stretch | 0.375 | body diagonal | CHANNEL AT `k_*` |
| 120 | 1 | 1 | 0.2 | 0.08 | 7.0711 | body diagonal | 3.3519 | body's turn | 0.0201 | body diagonal | CHANNEL AT `k_*` |
| 121 | 1 | 1 | 0.2 | 0.25 | 4 | face diagonal across | 2.9118 | body's turn | 0.143 | face diagonal across, face diagonal through e_L, body diagonal | CHANNEL AT `k_*` |
| 122 | 1 | 1 | 0.2 | 1 | 2 | across | 2.7633 | stretch | 0.34 | across, face diagonal across, face diagonal through e_L, body diagonal | CHANNEL AT `k_*` |
| 123 | 1 | 1 | 0.2 | 4 | 1 | across | 2.1985 | stretch | 0.406 | across, face diagonal across, face diagonal through e_L, body diagonal | CHANNEL AT `k_*` |
| 124 | 1 | 1 | 1 | 0.08 | 7.0711 | across | 1.5309 | body's turn | 8.43e-04 | across, face diagonal across, face diagonal through e_L, body diagonal | CHANNEL AT `k_*` |
| 125 | 1 | 1 | 1 | 0.25 | 4 | across | 1.4492 | body's turn | 0.00878 | across, face diagonal across, face diagonal through e_L, body diagonal | CHANNEL AT `k_*` |
| 126 | 1 | 1 | 1 | 1 | 2 | across | 1.1961 | body's turn | 0.108 | across, face diagonal across, face diagonal through e_L, body diagonal | CHANNEL AT `k_*` |
| 127 | 1 | 1 | 1 | 4 | 1 | across | 0.93593 | stretch | 0.318 | across, face diagonal across, face diagonal through e_L, body diagonal | CHANNEL AT `k_*` |
| 138 | 1 | 4 | 0.2 | 1 | 3.1623 | body diagonal | 3.5051 | stretch | 0.356 | body diagonal | CHANNEL AT `k_*` |
| 139 | 1 | 4 | 0.2 | 4 | 1.5811 | face diagonal across | 2.7497 | stretch | 0.475 | face diagonal across, face diagonal through e_L, body diagonal | CHANNEL AT `k_*` |
| 140 | 1 | 4 | 1 | 0.08 | 11.18 | face diagonal across | 4.0659 | body's turn | 1.59e-04 | face diagonal across, face diagonal through e_L, body diagonal | CHANNEL AT `k_*` |
| 141 | 1 | 4 | 1 | 0.25 | 6.3246 | face diagonal across | 3.6926 | body's turn | 0.00251 | face diagonal across, face diagonal through e_L, body diagonal | CHANNEL AT `k_*` |
| 142 | 1 | 4 | 1 | 1 | 3.1623 | face diagonal across | 2.4443 | transverse (displacement) | 0.0962 | face diagonal across, face diagonal through e_L, body diagonal | CHANNEL AT `k_*` |
| 143 | 1 | 4 | 1 | 4 | 1.5811 | across | 1.5366 | stretch | 0.372 | across, face diagonal across, face diagonal through e_L, body diagonal | CHANNEL AT `k_*` |
| 154 | 3 | 0.25 | 0.2 | 1 | 1.5811 | body diagonal | 4.3595 | stretch | 0.103 | body diagonal | NO CHANNEL |
| 155 | 3 | 0.25 | 0.2 | 4 | 0.79057 | body diagonal | 3.9566 | stretch | 0.114 | body diagonal | CHANNEL AT `k_*` |
| 156 | 3 | 0.25 | 1 | 0.08 | 5.5902 | body diagonal | 4.9729 | transverse (displacement) | 0.00556 | body diagonal | CHANNEL AT `k_*` |
| 157 | 3 | 0.25 | 1 | 0.25 | 3.1623 | face diagonal across | 2.8847 | transverse (displacement) | 0.031 | face diagonal across, face diagonal through e_L, body diagonal | CHANNEL AT `k_*` |
| 158 | 3 | 0.25 | 1 | 1 | 1.5811 | across | 2.1733 | longitudinal (displacement) | 0.136 | across, face diagonal across, face diagonal through e_L, body diagonal | CHANNEL AT `k_*` |
| 159 | 3 | 0.25 | 1 | 4 | 0.79057 | across | 1.6887 | stretch | 0.224 | across, face diagonal across, face diagonal through e_L, body diagonal | CHANNEL AT `k_*` |
| 170 | 3 | 1 | 0.2 | 1 | 2 | body diagonal | 4.308 | stretch | 0.114 | body diagonal | NO CHANNEL |
| 171 | 3 | 1 | 0.2 | 4 | 1 | body diagonal | 3.7046 | stretch | 0.129 | body diagonal | NO CHANNEL |
| 173 | 3 | 1 | 1 | 0.25 | 4 | body diagonal | 3.343 | transverse (displacement) | 0.0193 | body diagonal | CHANNEL AT `k_*` |
| 174 | 3 | 1 | 1 | 1 | 2 | across | 2.5783 | longitudinal (displacement) | 0.131 | across, face diagonal across, face diagonal through e_L, body diagonal | CHANNEL AT `k_*` |
| 175 | 3 | 1 | 1 | 4 | 1 | across | 1.6974 | stretch | 0.246 | across, face diagonal across, face diagonal through e_L, body diagonal | CHANNEL AT `k_*` |
| 181 | 3 | 4 | 0.05 | 0.25 | 6.3246 | body diagonal | 3.572 | stretch | 0.376 | body diagonal | CHANNEL AT `k_*` |
| 182 | 3 | 4 | 0.05 | 1 | 3.1623 | face diagonal across | 2.8246 | stretch | 0.472 | face diagonal across, face diagonal through e_L, body diagonal | CHANNEL AT `k_*` |
| 183 | 3 | 4 | 0.05 | 4 | 1.5811 | face diagonal across | 2.519 | stretch | 0.481 | face diagonal across, face diagonal through e_L, body diagonal | CHANNEL AT `k_*` |
| 184 | 3 | 4 | 0.2 | 0.08 | 11.18 | body diagonal | 4.0731 | body's turn | 0.0332 | body diagonal | CHANNEL AT `k_*` |
| 185 | 3 | 4 | 0.2 | 0.25 | 6.3246 | face diagonal across | 2.5788 | turn = stretch (equal shares) | 0.208 | face diagonal across, face diagonal through e_L, body diagonal | CHANNEL AT `k_*` |
| 186 | 3 | 4 | 0.2 | 1 | 3.1623 | across | 1.6749 | stretch | 0.423 | across, face diagonal across, face diagonal through e_L, body diagonal | CHANNEL AT `k_*` |
| 187 | 3 | 4 | 0.2 | 4 | 1.5811 | across | 1.2733 | stretch | 0.472 | across, face diagonal across, face diagonal through e_L, body diagonal | CHANNEL AT `k_*` |
| 188 | 3 | 4 | 1 | 0.08 | 11.18 | across | 2.3827 | body's turn | 0.00132 | across, face diagonal across, face diagonal through e_L, body diagonal | CHANNEL AT `k_*` |
| 189 | 3 | 4 | 1 | 0.25 | 6.3246 | across | 1.8514 | body's turn | 0.0146 | across, face diagonal across, face diagonal through e_L, body diagonal | CHANNEL AT `k_*` |
| 190 | 3 | 4 | 1 | 1 | 3.1623 | across | 1.1377 | body's turn | 0.162 | across, face diagonal across, face diagonal through e_L, body diagonal | CHANNEL AT `k_*` |
| 191 | 3 | 4 | 1 | 4 | 1.5811 | across | 0.71724 | stretch | 0.403 | across, face diagonal across, face diagonal through e_L, body diagonal | CHANNEL AT `k_*` |

**The direction in which each parameter moves `k_*`** (pairs of points that differ in that parameter only and carry a channel of the same wave; printed, no word, and no closed condition was found). The record compares `k_*` by its exact value; in the row of $`\mu_c`$, 11 pairs have the same `k_*` to $`5 \times 10^{-15}`$, which the record files by round-off, so the counts with equal values held as equal are printed beside:

| Parameter Raised | Raises / Lowers / Unchanged `k_*`, The Record | The Same, `k_*` Equal Within 1e-9 |
| --- | --- | --- |
| mu_c | 11 / 45 / 3 | 10 / 38 / 11 |
| mu_m | 36 / 13 / 0 | 36 / 13 / 0 |
| A | 0 / 29 / 0 | 0 / 29 / 0 |
| m | 1 / 46 / 0 | 1 / 46 / 0 |

**The speeds at long wavelength.** The two displacement waves have the speeds of the stiffnesses of body and medium in series, $`\mu_s = \mu_e \mu_m / (\mu_e + \mu_m)`$ and $`K_s = K_e K_m / (K_e + K_m)`$: $`c_t^{2} = \mu_s / \rho`$ and $`c_l^{2} = (K_s + \tfrac{4}{3} \mu_s) / \rho`$, which depend on $`\mu_m`$ only on the grid. The stretch waves' speeds (the root of the $`k^{2}`$ coefficient of $`\omega^{2}`$, branch by branch) follow from 6a's bends, $`c^{2} = \omega_0 D`$: $`A / m`$ in the sector $`m = 2`$, $`A / m + \mu_e^{2} / \rho (\mu_e + \mu_m)`$ in $`m = 1`$ and $`A / m + 4 \mu_e^{2} / 3 \rho (\mu_e + \mu_m)`$ in $`m = 0`$; the record's 192 sets of speeds agree with these forms (the largest difference, 6.5e-9, is the root of a round-off zero). At $`A = 0`$:

| mu_m = K_m | Transverse | Longitudinal | Stretch (Five) At A = 0 |
| --- | --- | --- | --- |
| 0.25 | 0.447214 | 0.68313 | 0, 0, 0.8944, 0.8944, 1.033 |
| 1 | 0.707107 | 1.08012 | 0, 0, 0.7071, 0.7071, 0.8165 |
| 4 | 0.894427 | 1.36626 | 0, 0, 0.4472, 0.4472, 0.5164 |

Beside them, the review's statement: "A medium with a rest frame needs its light and matter speeds tuned to" one part in $`10^{11}`$ (review, Sec. 13.1, C). Where a stretch speed equals the transverse one on the grid, the equality is either an identity or a value of $`A / m`$: at $`\mu_e = \mu_m`$ (the rows with $`\mu_m = 1`$) and $`A = 0`$ the stretch speed of the sector $`m = 1`$ equals $`c_t`$ by the identity $`\mu_e^{2} = \mu_e \mu_m`$; at $`A \gt 0`$ the sector $`m = 2`$ has $`c^{2} = A / m`$, which equals $`c_t^{2}`$ at three points of the grid ($`\mu_m = 0.25`$ with $`A / m = 0.2`$, twice, and $`\mu_m = 4`$ with $`A / m = 0.8`$). Printed, no word.

**The second harmonic** (amendment 1, point 6): step 6.second_harmonic_rule, CONFIRMED: $`Z Z = 0`$ and $`\mathrm{tr} \ Z^{2} = 0`$, so the second-order drive at $`2 \omega_0`$ vanishes, and what second order drives is static, $`\tfrac{1}{2} (Z Z^{*} + Z^{*} Z) = 1 - e_L e_L^{T}`$. No scan at $`2 \omega_0`$ was made.

## 7. The count

Per member and law, the word per input of the field and the outcome. The relation that holds for every central law, $`k (8 S^{2} + \delta^{2}) / 16`$ between a change of size and a split (in three dimensions the equality of the two elastic constants, step 7.cauchy_3d, CONFIRMED), reaches no input of the field, which has no size variable. The inputs $`A`$ and $`C`$ of the split, with the kinetic normalization where the member reproduces it, come from the four numbers $`m, k, k_3, k_4`$: each law alone ties them (the record prints $`-3/64`$ under Hooke's law and $`-3/8`$ under the second), and no relation holds for every law. The rate at second order in the charge, $`\Omega_1`$, fixes a relation under the reading $`Q`$ of (N4) (on the displacement-locked member the field's own, on the irrotational one another) and none under $`F F^{T}`$ or $`\ln Q`$, so no difference holds under all three readings and none is predicted. Every outcome rests on amendment 2.

| Member, Law | Per Input | Outcome | Expected |
| --- | --- | --- | --- |
| free, hooke | kinetic normalization: NOT PRODUCED; B (the cubic term): UNTOUCHED; gradient stiffness: UNTOUCHED; w, g, delta, c2, the sign, units (the action of record): UNTOUCHED; A (the split's quadratic term): REPLACED; C (the split's quartic term): REPLACED | DOES NOT GIVE THE LAW | none in section 4 |
| neighbor, hooke | kinetic normalization: NOT PRODUCED; B (the cubic term): UNTOUCHED; gradient stiffness: UNTOUCHED; w, g, delta, c2, the sign, units (the action of record): UNTOUCHED; A (the split's quadratic term): REPLACED; C (the split's quartic term): REPLACED | DOES NOT GIVE THE LAW | none in section 4 |
| locked kappa/k=0.01, hooke | B (the cubic term): UNTOUCHED; gradient stiffness: UNTOUCHED; w, g, delta, c2, the sign, units (the action of record): UNTOUCHED; kinetic normalization: REPLACED; A (the split's quadratic term): REPLACED; C (the split's quartic term): REPLACED | REBUILDS WITH MORE FREEDOM | REBUILDS WITH MORE FREEDOM |
| locked kappa/k=1, hooke | B (the cubic term): UNTOUCHED; gradient stiffness: UNTOUCHED; w, g, delta, c2, the sign, units (the action of record): UNTOUCHED; kinetic normalization: REPLACED; A (the split's quadratic term): REPLACED; C (the split's quartic term): REPLACED | REBUILDS WITH MORE FREEDOM | REBUILDS WITH MORE FREEDOM |
| locked kappa/k=100, hooke | B (the cubic term): UNTOUCHED; gradient stiffness: UNTOUCHED; w, g, delta, c2, the sign, units (the action of record): UNTOUCHED; kinetic normalization: REPLACED; A (the split's quadratic term): REPLACED; C (the split's quartic term): REPLACED | REBUILDS WITH MORE FREEDOM | REBUILDS WITH MORE FREEDOM |
| irrotational, hooke | B (the cubic term): UNTOUCHED; gradient stiffness: UNTOUCHED; w, g, delta, c2, the sign, units (the action of record): UNTOUCHED; kinetic normalization: REPLACED; A (the split's quadratic term): REPLACED; C (the split's quartic term): REPLACED | REBUILDS WITH MORE FREEDOM | REBUILDS WITH MORE FREEDOM |
| free, r2 | kinetic normalization: NOT PRODUCED; B (the cubic term): UNTOUCHED; gradient stiffness: UNTOUCHED; w, g, delta, c2, the sign, units (the action of record): UNTOUCHED; A (the split's quadratic term): REPLACED; C (the split's quartic term): REPLACED | DOES NOT GIVE THE LAW | none in section 4 |
| neighbor, r2 | kinetic normalization: NOT PRODUCED; B (the cubic term): UNTOUCHED; gradient stiffness: UNTOUCHED; w, g, delta, c2, the sign, units (the action of record): UNTOUCHED; A (the split's quadratic term): REPLACED; C (the split's quartic term): REPLACED | DOES NOT GIVE THE LAW | none in section 4 |
| locked kappa/k=0.01, r2 | B (the cubic term): UNTOUCHED; gradient stiffness: UNTOUCHED; w, g, delta, c2, the sign, units (the action of record): UNTOUCHED; kinetic normalization: REPLACED; A (the split's quadratic term): REPLACED; C (the split's quartic term): REPLACED | REBUILDS WITH MORE FREEDOM | REBUILDS WITH MORE FREEDOM |
| locked kappa/k=1, r2 | B (the cubic term): UNTOUCHED; gradient stiffness: UNTOUCHED; w, g, delta, c2, the sign, units (the action of record): UNTOUCHED; kinetic normalization: REPLACED; A (the split's quadratic term): REPLACED; C (the split's quartic term): REPLACED | REBUILDS WITH MORE FREEDOM | REBUILDS WITH MORE FREEDOM |
| locked kappa/k=100, r2 | B (the cubic term): UNTOUCHED; gradient stiffness: UNTOUCHED; w, g, delta, c2, the sign, units (the action of record): UNTOUCHED; kinetic normalization: REPLACED; A (the split's quadratic term): REPLACED; C (the split's quartic term): REPLACED | REBUILDS WITH MORE FREEDOM | REBUILDS WITH MORE FREEDOM |
| irrotational, r2 | B (the cubic term): UNTOUCHED; gradient stiffness: UNTOUCHED; w, g, delta, c2, the sign, units (the action of record): UNTOUCHED; kinetic normalization: REPLACED; A (the split's quadratic term): REPLACED; C (the split's quartic term): REPLACED | REBUILDS WITH MORE FREEDOM | REBUILDS WITH MORE FREEDOM |

**DOES NOT GIVE THE LAW, with the split and the rate at fixed charge beside the law's** (M5.71.3 § 6 asks them printed): the free member's split and rate at five of the 17 charges, from the record, against the law in the member's own units, the split $`\sqrt{J / 2 m \Omega_c}`$ at the rate $`\Omega_c = 0.25`$ that the displacement-locked member gives. The neighbor-locked member has the same numbers.

| Law | L | Split, The Free Member | Rate, The Free Member | Split, The Law (sqrt(J / 2 m Omega_c)) | Rate, The Law (Omega_c) |
| --- | --- | --- | --- | --- | --- |
| hooke | 1.000e-10 | 0 | 5.000e-11 | 1.414e-05 | 0.25 |
| hooke | 1.000e-09 | 0 | 5.000e-10 | 4.472e-05 | 0.25 |
| hooke | 1.000e-07 | 0 | 5.000e-08 | 4.472e-04 | 0.25 |
| hooke | 1.000e-05 | 1.29e-26 | 5.000e-06 | 0.004472 | 0.25 |
| hooke | 0.001 | 0 | 5.000e-04 | 0.04472 | 0.25 |
| r2 | 1.000e-10 | 0 | 5.000e-11 | 1.414e-05 | 0.25 |
| r2 | 1.000e-09 | 0 | 5.000e-10 | 4.472e-05 | 0.25 |
| r2 | 1.000e-07 | 0 | 5.000e-08 | 4.472e-04 | 0.25 |
| r2 | 1.000e-05 | 1.29e-26 | 5.000e-06 | 0.004472 | 0.25 |
| r2 | 0.001 | 0 | 5.000e-04 | 0.04472 | 0.25 |

## 8. What the author's papers state beside each result

Quoted from the plan's table (the review at version 3.0 and "The de Broglie clock" at version 4.0, both of 2026-12-15, [`_CITATIONS.md`](../../theory/_CITATIONS.md)), with their grades (S derived or computed, C conditional, H hypothesis, O open). Evidence, not resolution; no word compares them.

| What Is Stated | Place, Grade | The Record Beside |
| --- | --- | --- |
| labelled paths, "the comoving coordinates of continuum mechanics", are "the effective theory of fluids, solids and supersolids" | review, Sec. 13.2 (S for the structure) | § 3: the body's deformation $`F`$ and the medium of (N5) |
| the unbroken "internal minor rotation" of the labels is "an internal twin of the clock (H: a candidate for a conserved internal charge)" | review, Sec. 13.2 | § 3: the circulation $`C`$ of (N2); § 4: the displacement-locked member holds $`J = L + C`$ |
| "With the medium's displacement ξ as the vector potential and an auxiliary microrotation locked to ½∇×ξ", incompressibility gives "exactly two transverse modes"; "a relative pin raises the optical gap while keeping the photon massless" | review, Sec. 13.3 (S, C) | § 4: the displacement-locked member, THE LAW; § 6: the transverse waves' speeds, 6c with and without the longitudinal wave |
| "clock branch protected: tilts gapped, rotor barred" by a "Cosserat optical gap (C)" | review, Table 4, row L0; the gap is the cell of the labelled-paths column (G1) | § 5: B5 of the full lock, MET at $`\kappa / k = 1`$ and 100, LACKS at 0.01 |
| the clock branch "holds only where charged tilts are gapped or the long axis is pinned, since otherwise the charge passes to a tumbling rotor" | review, abstract | § 5: no lock and the twist lock, LACKS; the global least of the body with no lock tilted 90° |
| five options for the twist about the long axis: gauge, free, pinned with its gap above the clock, pinned with its gap below, free and synchronized (the last marked H) | review, p. 78 and Table 7 (S, C) | § 4, part 3: the pattern's turn (ii); the body's turn (iv) at $`\kappa / k = 0.01`$, (iii) at 1 and 100 |
| "The price is leakage (S). Massless modes that carry the charge let a broad cloud take it at vanishing cost. A mode gap above ω, or a quantized sector, is needed"; a core localizes only with "a topological sector, or an attractive nonlinearity of Q-ball type" (S for the algebra, O for a field theory); a free twist must "close its open torsional channel at the clock rate" (C) | clock paper, § 4.2; review, p. 78 | § 4, part 4: the quartic NEGATIVE under both laws; § 6: 6b, 6c and the quartic of a body held in the medium |
| "A medium with a rest frame needs its light and matter speeds tuned to" one part in $`10^{11}`$ | review, Sec. 13.1 (C) | § 6: the speeds at long wavelength |

## 9. The steps, the checks, the reads, the deviations, and how the code was checked

**The steps.** Each an identity: both sides built independently on general symbols and reduced to zero by sympy, with a numerical side from the definitions at 200 random points (seed 71411) within $`10^{-10}`$ relative.

| Step | Kind | Symbols Reduce To Zero | Numerical Side, Worst Relative | Checked |
| --- | --- | --- | --- | --- |
| 1.N1 | identity | yes | 5.01e-15 | yes |
| 1.N3 | identity | yes | 2.11e-15 | yes |
| 1.N4 | identity | yes | 4.93e-16 | yes |
| 2.neighbor_alike | identity | yes | 4.44e-16 | yes |
| 3.T_locked | identity | yes | 2.70e-14 | yes |
| 3.least_locked | identity | yes | 7.14e-16 | yes |
| 3.raw_term_2d | identity | yes | 4.45e-16 | yes |
| 3.raw_term_3d | identity | yes | 5.12e-16 | yes |
| 3a.I_eff | identity | yes | 5.25e-12 | yes |
| 4.relaxed_quartic | identity | yes | 3.05e-16 | yes |
| 4.gap_and_size | identity | yes | 2.39e-16 | yes |
| 5.kappa_c_limit | identity | yes | 5.07e-13 | yes |
| 5a.neighbor_gradient_only | identity | yes | 4.04e-15 | yes |
| 5a.full_at_rest_per_body | identity | yes | 5.17e-15 | yes |
| 5a.full_following_free | identity | yes | 5.33e-15 | yes |
| 6a.effective_along_eL | identity | yes | 4.87e-16 | yes |
| 6a.effective_across_eL | identity | yes | 4.87e-16 | yes |
| 6.second_harmonic_rule | identity | yes | 8.88e-16 | yes |
| 7.cauchy_3d | identity | yes | 3.24e-15 | yes |

**The checks** (read 2). Each check runs its known answer and its failing input with the functions the parts use; a check not met after three tries gives no word to what it guards.

| Check | Known Answer, Read 2 | Bar | The Input That Fails It | Met |
| --- | --- | --- | --- | --- |
| K-1 | symbols reduce to zero on (N1), (N3), (N4); numerical side worst 5.01e-15 | 1e-10 relative, 200 points | U in place of (N4): symbols do not reduce, numerical side off by 0.927 | yes |
| K-2 | free body over 50 turns: L 1.06e-12, C 1.04e-12, E 3.87e-12; smallest det F 1.034 | 1e-10 relative; det F above 0 | lock on, start one fifth as strong: C drifts 11.77, J 8.63e-15, E 2.03e-12; smallest det F 0.224 | yes |
| K-3 | 5 and 12 masses, both laws: gap worst 4.44e-16, third order worst 1.33e-16, quartic worst 9.18e-15 | 1e-8 relative | 4 masses: the gap 0.125, 0.0625, 0 at three angles | yes |
| K-4 | 20 of 20 synthetic records give the words of the pinned readers | every word the same | an inertia that does not vanish with the split reads ZERO AT EVERY CHARGE, not THE LAW | yes |
| K-5 | the toy's lower state found (E -0.8903, converged); with the clock lowest, the clock; with no converged start, NOT SHOWN (0 converged starts, 3 needed) | the word of the construction | the clock left out, an unconverged start read as the least: E 1.26e-04, above the clock | yes |
| K-6 | (E1)'s tilt curvatures -0.37545, -0.37455 against -0.375; full lock at kappa = 0.1 k, stretch held, 0.095795, 0.095872 against 0.095833 | 2 % (both) | the inertia's change with the tilt left out: -4.52e-04, 4.52e-04 and 0.2, 0.2 (off by 1 and 1.09) | yes |
| K-7 | J = 0.001, kappa = k: the split keeps within 7.75e-13, the pattern's angle within 2.99e-12 over 50 turns; smallest det F 0.99925 | 1e-6 | started with C = 0: split 5.36e-08, angle 1.33e-04 | yes |
| K-8 | 64 places, the matrix against the formula: x 5.03e-15, z 2.66e-15; 3 waves at zero frequency; speeds 0.70711, 0.70711, 1.0801 against 0.70711, 0.70711, 1.0801 | 1e-10 | the continuum's k: off by 0.862; the lock dropped at A = 0: 195 waves at zero frequency | yes |

K-7's failing input fails by the angle; its split stays within the bar. K-8's failing input with the lock dropped counts 195 waves at zero frequency on the chain of 64 places, three per place, where the plan's sentence reads "three more waves at zero frequency".

**The reads.**

| Read | Frozen Identity (First 16) | How It Ended | Checks Not Met |
| --- | --- | --- | --- |
| 1 | `3d0a9a6c05c20592` | ALL_DONE, words read | K-2 (try 1 of 3): its failing input read $`J`$ drifting by $`4.8 \times 10^{-3}`$ and $`C`$ by 3.23 |
| 2 | `a017c35c8a6be74b` | ALL_DONE, the record | none |

Each identity is the sha256 of the frozen manifest (the sha256 of the frozen script and of M5.71.3's pinned readers). Between the reads K-2's failing input changed (its start at one fifth of the strength, with $`\det F`$ tested), the smallest $`\det F`$ of every trajectory was recorded (K-2 and K-7), and the same condition, $`\det F \gt 0`$, was added to K-2's known answer, which § 11 of the plan lists as unchanged: stricter, and not binding (its smallest $`\det F`$ is 1.034). No other line of the script changed. The constants hash `bb6fa187a3826fb8` is the same in both reads.

**Amendment 1** (§ 10 of the plan, with the user's go, before the freeze): the gap $`\sqrt{\kappa / m}`$ and $`\mu_c = \kappa / 2 a^{3}`$; 6b read along `e_L` only, the bends across it printed; the quartic of a body held in the medium printed; 6c on the lattice's wave vector in five directions and the zone; a wave counts only where it overlaps the split; the second harmonic as a selection rule, and K-6's second value from the body of § 1 with the bar 2 % on its first. It changed nothing in parts 1 to 5 and 7.

**Amendment 2** (§ 11 of the plan, with the user's go, after the words of read 1): K-2's failing input starts from a state that stays inside $`\det F \gt 0`$ over the 50 turns, with that condition tested. The cause, as two tests outside the record found it before the change: from K-2's own start and from half of it, $`\det F`$ falls below zero, so the body leaves its domain and turns inside out (the trajectory is chaotic there, so the value it reaches is not reproducible to digits, and none is quoted), while from one fifth of it $`\det F`$ stays above 0.22, $`J`$ holds within $`8.6 \times 10^{-15}`$ and $`C`$ drifts; and in the writer's test the drift of $`J`$ near the collapse fell from $`4.8 \times 10^{-3}`$ to $`1.5 \times 10^{-4}`$ when the average of the springs took 1024 directions in place of 256. The two causes were not separated. The words of read 1 had been read; the numbers behind the withheld words pointed to the expected words.

**The compare of the two reads**, over the values both hold (the number of the read left out): 257,526 values, 7 differ, all in `check_K-2.json` (the failing input's drifts, its verdicts and its description); read 2 adds the smallest $`\det F`$ and the start's strength to K-2 and the smallest $`\det F`$ to K-7. Every part file holds the same values in both reads; no file is equal byte for byte, since each carries the number of its read. The run's own log counted 257,518 values, leaving out the eight try counters, which are equal.

**The deviations and readings**, each with its direction:

| # | The Plan's Sentence | The Reading Taken | Direction |
| --- | --- | --- | --- |
| 1 | § 3, the twist and the full lock of part 5 (no values) | $`\kappa / k = 10^{-2}, 1, 10^{2}`$, as the displacement-locked row | neutral |
| 2 | § 3, the body with no lock in three dimensions | the vector $`L = J e_L`$ held, $`C`$ free (§ 2's reading for the free member) | neutral |
| 3 | §§ 4, 5, the sub-parts 3a, 5a, 6a to 6c | each carries the guards of its part | neutral |
| 4 | the global least of the cross-section | 20 starts, at least 3 converged, the clock state always a candidate; B5: at least 20 converged of up to 60 | looser: § 2 fixes 20 converged starts for B5 only, and the cross-section reads with 3 |
| 5 | K-2, K-7, "50 turns" | 50 periods of the clock's leading rate $`\sqrt{k / m} / 4`$ | neutral |
| 6 | K-7 gives no charge or lock | $`J = 10^{-3}`$, the largest charge of the law, $`\kappa = k`$ | neutral |
| 7 | K-8 gives no values | all unit values, $`A = 0.2`$ for the spectra, $`A = 0`$ for the count of waves at zero frequency | neutral |
| 8 | K-6, "$`-3/8`$ at leading order" (no bar) | 2 % at the smallest tilt charge; amendment 1 made it the plan's | neutral after amendment 1 |
| 9 | part 6, "the speeds ... of the stretch waves" | the root of the $`k^{2}`$ coefficient of $`\omega^{2}`$ per branch | neutral |
| 10 | part 7, the tally | the inputs a cross-section body reaches, in one group of $`(m, k, k_3, k_4)`$; a relation only if the Jacobian loses rank for every law; a difference only if fixed for every law under the three readings of $`Q`$ | as § 4, part 7 |
| 11 | § 3, the twist lock, "the swing and twist of $`B`$" | states with $`w^{2} + z^{2} \lt 10^{-2}`$ of the turn's quaternion lie outside the member's domain (`TWIST_GUARD`), where the split is singular | a reading; B5 reads LACKS from the saddle either way |
| 12 | 6b, a word "per law and direction" where the split feeds waves of different bends | `D_DIRECTION_READING` = every branch fed, else NOT SHOWN; under amendment 1 one branch is fed along `e_L`, so it does not act | neutral |
| 13 | 6c, amendment 1, "the overlap printed and its bar stated" | bar $`10^{-10}`$; a find between $`10^{-12}`$ and $`10^{-8}`$ counts only where a larger angle from `e_L` confirms it; none fell there | constants of the code, fixed before read 1 |
| 14 | 6c, amendment 1, "at least 12 points per half axis" | 12, with the reflections and the exchange of the two axes across `e_L`; the radial scan of 512 points | the plan's least |
| 15 | 6c, "the wave named" | the largest kinetic share at `k_*`; in the sector $`m = 0`$ the turn about $`k`$ crosses other levels, so an order is not one wave | a reading |
| 16 | the averages over directions | 256 directions in the cross-section; on the sphere 40 Gauss-Legendre nodes in $`\cos \theta`$ times 80 azimuths | constants of the code |
| 17 | K-8's failing input, "three more waves at zero frequency" | 195 in place of 3 on the 64-place chain, three per place | a reading; the input fails either way |
| 18 | § 11, "8 outcomes of the count read NOT DECIDED" | read 1 holds 12 NOT DECIDED outcomes, 8 of them with an expected word; § 11 carries a dated correction since | a count of the plan's, corrected there |
| 19 | section 4, B1, "turns rigidly" | the rigid residual read as the projected gradient of the energy at fixed charge over its scale (a relative equilibrium's defect), at or below 1e-8; largest 1.6e-12 | a reading |
| 20 | part 2, "a step for the neighbor lock" | step 2.neighbor_alike: the neighbor lock vanishes on bodies alike, an identity by the definitions (orthogonality), counted as a step | looser: a definition, not a derivation |
| 21 | 6c, "another wave of the medium" | the clock's own stretch levels (at $`\omega_0`$ at $`k = 0`$ in their sector) are left out of the crossings | toward NO CHANNEL |
| 22 | K-7, "the split keeps its value within 1e-6" | the pattern's angle against the steady turn is held to the same 1e-6; the failing input fails by the angle | stricter |
| 23 | 6c, the trend of a parameter | the record compares `k_*` exactly; with equal values held equal (1e-9) the row of $`\mu_c`$ reads 10 / 38 / 11 in place of 11 / 45 / 3 | printed beside |
| 24 | 6c, the incompressible medium | a zero at the last point of the radial scan (the zone's corner) is missed by round-off at points 13 and 46; recount 74 against the record's 72 | toward NO CHANNEL; no word rests on it |
| 25 | 6c, "the wave named" | at points 58, 101, 106, 185 two shares are equal to round-off; marked "equal shares" here | printed beside |
| 26 | the Research body names one script | a second, this reader (`m5_71_4_report.py`), written after the words, outside the frozen set; it decides no word | a deviation of the report |

**How the code was checked.** Two readers. The script was written and tested on constants of its own (other spring constants, body length, charges, locks and waves than the plan's), its selftest green on 76 of 76 items under the amended and the first wording, the driver end to end included; nothing was read at the plan's constants before the freeze. A second reader with no part in the writing audited the script and the plan's last revision before the freeze: 1 blocker, 3 major and 7 minor findings, each verified with code of the writer's own; the blocker (6b's word across `e_L`) and the major ones (6c on the axes only, the second harmonic, the turn about $`k`$ counted as fed) became amendment 1. A recheck of the changed script closed every finding and found one risk that could stop the run (a twist clock that did not converge), fixed before the freeze. Read 1 then found K-2's failing input outside the body's domain, which became amendment 2.

## 10. Limits, not computed, the datasets

**Limits.** Every word rests on checked steps or on computed states whose outcome, outside 6c, was known before the run; the run certifies them, not a discovery. Every word of parts 2, 3 and 3a and every count outcome rests on amendment 2, made after the words of read 1. The locked members hold the medium at rest, as a medium held at its far edge; a lock to the neighbors is not a lock to the displacement. 6b is a statement on the sign of the body's own quartic at small charge; it does not decide a lump's stability in three dimensions, and the quartic of a body held in the medium (printed) rests on a reading of the medium as a central-spring body. 6c reads the medium's linear waves on one grid of 192 points: no word is given for "the medium", and a channel is a crossing at the lattice scale ($`k_* a`$ from 0.51 to 5.25 in the medium as written, and up to 5.44, the zone's corner, in the incompressible recount), reached by a lump only through its content at `k_*`. The members are this task's constructions.

| Not Computed (The Plan's § 6) | Why |
| --- | --- |
| a lattice of such bodies in motion, a clock of finite size | it would test a derivation that first has to earn it; part 6 says what such a run would have to avoid |
| couplings of three or more entities, which could carry R-curv | a separate candidate (M5.71.3 § 2) |
| the sources of light, gravity, the scale between the entities and the field | walls of the series head |
| quantized circulation, the option of a synchronized vacuum | the members are classical, the medium is at rest |
| waves of higher order, a lump actually built, times | not claimed by part 6 |
| any number in M5's units | the scale of the map is open |

**Scope**: one uniformly deforming body in the cross-section under four surroundings and a body with a material long axis at $`\ell = 2`$, under two central-spring laws, and the linear waves of (N5) on a cubic lattice at 192 points of one grid; it licenses the words of §§ 4 to 7 as the plan states them with its two amendments, and does not license a statement on a medium of such bodies in motion, on a lump's stability, on other laws, lattices or grids, on the author's medium, or any number in M5's units.

**The datasets.** The run's result files are local, under `research/checkpoints/m5_71_4/run/` (`read_1/` and `read_2/`, each with `items/`, `words.json` and `summary_run.json`; the largest file, `read_2/items/part_6.json`, holds 10.3 MB). They are regenerated from `research/scripts/` by `python3 -I m5_71_4_stretch.py --freeze`, then `python3 -I <run folder>/scripts_frozen/m5_71_4_stretch.py --run` (one process, one thread); a regeneration on another system math library may differ in the last digits. The summary, the plot and this page's tables are regenerated by `python3 -I m5_71_4_report.py --summary ../data/m5_71_4_summary.json --plots ../plots --tables <run folder>/m5_71_4_tables.md`.
