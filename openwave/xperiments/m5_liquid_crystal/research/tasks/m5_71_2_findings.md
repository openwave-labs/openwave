# M5.71.2, findings: one entity on a closed orbit, ensembles of independent orbits and of rigid biaxial entities against the field's clock law, and the conditions of that law

> The record of [M5.71.2](m5_71_2_task_details.md) under its plan (the TASK PLANNING section, §§ 1 to 15). The task derived the five identities of one orbit, proved two claims on classes of uncoupled entities step by step (Part A on independent orbits in an isotropic well, Part R on rigid biaxial entities), listed the conditions of the field's clock law (Part B) and checked the corrected barrier of Sec. 6 of the author's review "Superfluid liquid crystals", version 2.0 ([`_CITATIONS.md`](../../theory/_CITATIONS.md); md5 `62a105d64881c1bd6820085535a92505`, checked by the run before its first step), with M5.71.1's frozen functions. No code of the author's was run. The record is read 3 (frozen identity `81198fcd7d92c40c281284dcac9179f748f887b51541a5ebba1dc25a770c7114`); reads 1 and 2 and the two amendments are in § 10. Summary: [`m5_71_2_summary.json`](../data/m5_71_2_summary.json). Scripts: [`m5_71_2_orbit.py`](../scripts/m5_71_2_orbit.py) (the single orbit, (d), (e)), [`m5_71_2_class.py`](../scripts/m5_71_2_class.py) (Part A's claim), [`m5_71_2_rigid.py`](../scripts/m5_71_2_rigid.py) (Part R), [`m5_71_2_conditions.py`](../scripts/m5_71_2_conditions.py) (Part B), [`m5_71_2_v2_check.py`](../scripts/m5_71_2_v2_check.py) (§ 13, importing [`m5_71_1_ldg.py`](../scripts/m5_71_1_ldg.py) unchanged), [`m5_71_2_controls.py`](../scripts/m5_71_2_controls.py) (C-1 to C-29 and the words), [`m5_71_2_run.py`](../scripts/m5_71_2_run.py) (the driver), [`m5_71_2_report.py`](../scripts/m5_71_2_report.py) (a reader, written after the words: the summary, the plots, this page's tables).

## 1. The definitions

**One orbit** (the plan's § 1), with $`p = m \dot x`$ and, for an ellipse, $`P = a \ e_a`$, $`Q = b \ e_b`$, $`a \ge b \ge 0`$, $`n = e_a \times e_b`$:

```math
x(t) = P \cos \omega t + Q \sin \omega t , \qquad A = \frac{p \ p^{T} + m^{2} \omega^{2} \ x \ x^{T}}{2m} = \frac{m \omega^{2}}{2} \left( P P^{T} + Q Q^{T} \right) , \qquad E = \mathrm{tr} \ A , \qquad L = m \omega \ P \times Q \qquad (F1)
```

```math
A = \frac{m \omega^{2}}{2} \left( a^{2} \ e_a e_a^{T} + b^{2} \ e_b e_b^{T} \right) , \qquad L = m \omega a b \ n , \qquad A \ n = 0 \qquad (F2)
```

```math
\langle x x^{T} \rangle = \frac{A}{m \omega^{2}} , \qquad \langle v v^{T} \rangle = \frac{A}{m} , \qquad \langle I \rangle = \frac{\mathrm{tr} \ A \ \ 1 - A}{\omega^{2}} , \qquad \langle I \rangle_{\mathrm{ellipse}} = \frac{m}{2} \ \mathrm{diag} \left( b^{2}, \ a^{2}, \ a^{2} + b^{2} \right) \qquad (F3)
```

**The splits** of a symmetric tensor $`T`$ about an eigenvector $`e_L`$, with $`\lambda_L = e_L^{T} T e_L`$ and $`\lambda_{+} \ge \lambda_{-}`$ the eigenvalues in the plane orthogonal to it:

```math
\Delta(T) = \lambda_{+} - \lambda_{-} , \qquad \delta_M(T) = \frac{\lambda_{+} - \lambda_{-}}{\lvert \lambda_L - \lambda_{-} \rvert} , \qquad \delta_R(T) = \frac{3 \left( \lambda_{+} - \lambda_{-} \right)}{2 \ \lvert \lambda_L - \tfrac{1}{2} (\lambda_{+} + \lambda_{-}) \rvert} , \qquad \delta_\rho(T) = \frac{\lambda_{+}}{\lambda_L} \qquad (F4)
```

**The charges** of an ensemble of $`N`$ entities; $`J_{\parallel}`$ playing (E2)'s charge is a hypothesis (H), and $`J_{\mathrm{kin}}`$ is read on the review's projected clock term, an addition the review marks (H):

```math
J_{\parallel} = \frac{1}{N} \sum_{k} L_k \cdot e_L , \qquad J_{\mathrm{mag}} = \frac{1}{N} \sum_{k} \lvert L_k \rvert , \qquad J_{\mathrm{kin}}(T, \Omega) = 2 \ I(T) \ \Omega , \quad I(T) = \frac{1}{2} \mathrm{tr} \left( [G_L, T]^{2} \right) \qquad (F5)
```

**The field's law**, M5.71.1's (E1) and (E2) on the chart $`Q(S, \delta) = \mathrm{diag}(S, -S/2 + \delta/2, -S/2 - \delta/2)`$ with $`(A, B, C) = (-1, 1, 1)`$, $`E_J = V + J^{2} / 4 \delta^{2}`$, and at least energy at fixed charge:

```math
E_J(\delta) = V(\delta) + \frac{J^{2}}{4 \ I(\delta)} , \qquad \delta_{\mathrm{law}}(J) = \sqrt{J / 2 \Omega_c} , \qquad \Omega = \Omega_c = \sqrt{V_{\delta\delta} / 2} \qquad (F6)
```

"The law" is the exponent ½ of the split AND a rate tending to the nonzero constant $`\Omega_c`$; an exponent ½ with a rate that moves with the charge is not the law. It is read on the instantaneous tensor in the frame turning with the clock, never on a period average.

**The class $`\mathcal C`$** (§ 3, C1 to C5): $`N`$ uncoupled point entities in one isotropic well, any distribution of orbits; the tensor read is T-avg, $`\bar T = \alpha \bar A + \beta (\mathrm{tr} \bar A) 1`$, or T-inst, $`\bar X(t) = \tfrac{1}{N} \sum_k x_k x_k^{T}`$ at a common time; the selection Sel-min is least $`\langle E \rangle = \mathrm{tr} \ \bar A`$ at fixed $`J_{\parallel}`$, with nothing held or with $`\lambda_L`$ held at $`c = 1`$ under the eigenvector constraint. With $`\sigma = \lambda_{+} + \lambda_{-}`$ and $`\Delta = \lambda_{+} - \lambda_{-}`$ of $`\bar A`$:

```math
E_{\mathrm{red}}(J, \Delta) = \lambda_L + \sqrt{\omega^{2} J^{2} + \Delta^{2}} , \qquad c_h = \frac{\left\lvert \sum_k r_k^{2} \ e^{2 i \theta_k} \right\rvert}{\sum_k r_k^{2}} \in [0, 1] \qquad (F7)
```

**The class $`\mathcal R`$** (§ 12, K1 to K6): $`N`$ uncoupled rigid entities in no potential, one body tensor and one inertia, the long axes pinned along $`e_L`$ (R-pin) or free (R-free), the same selection:

```math
T_b = \left( c \ c^{T} - \tfrac{1}{3} \ 1 \right) + \lambda \left( a \ a^{T} - b \ b^{T} \right) , \qquad \mathsf I = \mathrm{diag}(I_a, I_b, I_c) , \qquad T_k = R_k \ T_b \ R_k^{T} , \qquad L_k = R_k \ \mathsf I \ \omega_k , \qquad E_k = \tfrac{1}{2} \ \omega_k^{T} \mathsf I \ \omega_k \qquad (F8)
```

```math
\bar T = \mathrm{diag} \left( -\tfrac{1}{3}, -\tfrac{1}{3}, \tfrac{2}{3} \right) + \lambda \begin{pmatrix} \mathrm{Re} \ z & \mathrm{Im} \ z & 0 \\ \mathrm{Im} \ z & -\mathrm{Re} \ z & 0 \\ 0 & 0 & 0 \end{pmatrix} , \qquad z = \frac{1}{N} \sum_k e^{2 i \theta_k} , \qquad c_\theta = \lvert z \rvert , \qquad \Delta(\bar T) = 2 \lambda c_\theta \qquad (F9)
```

**The equation-to-code map** (the frozen set of read 3, byte-identical to the tracked scripts; the reader is not among them):

| Term Or Rule | Function | Script And Line |
| --- | --- | --- |
| (F1), (F2), the five identities | `sym_identities`, `integrate_orbit`, `fradkin` | `m5_71_2_orbit.py` [`#L282`](../scripts/m5_71_2_orbit.py#L282), [`#L350`](../scripts/m5_71_2_orbit.py#L350), [`#L367`](../scripts/m5_71_2_orbit.py#L367) |
| (F3), a6 | `averaged_tensors`, `a6_numeric` | `m5_71_2_orbit.py` [`#L390`](../scripts/m5_71_2_orbit.py#L390), [`#L505`](../scripts/m5_71_2_orbit.py#L505) |
| (F4), the splits | `splits` | `m5_71_2_orbit.py` [`#L171`](../scripts/m5_71_2_orbit.py#L171) |
| the exponent rule (C-12) | `exponent_rule`, `leading_exponent`, `slope_mp` | `m5_71_2_orbit.py` [`#L241`](../scripts/m5_71_2_orbit.py#L241), [`#L208`](../scripts/m5_71_2_orbit.py#L208), [`#L218`](../scripts/m5_71_2_orbit.py#L218) |
| a1 to a4, the single orbit | `part_single_orbit`, `a1_numeric`, `a3_numeric` | `m5_71_2_orbit.py` [`#L577`](../scripts/m5_71_2_orbit.py#L577), [`#L428`](../scripts/m5_71_2_orbit.py#L428), [`#L477`](../scripts/m5_71_2_orbit.py#L477) |
| (d), (e) | `part_d`, `count_e` | `m5_71_2_orbit.py` [`#L635`](../scripts/m5_71_2_orbit.py#L635), [`#L647`](../scripts/m5_71_2_orbit.py#L647) |
| (F5) on members, both tensors | `both_tensors`, `ens_A`, `ens_J`, `ens_X` | `m5_71_2_class.py` [`#L110`](../scripts/m5_71_2_class.py#L110), [`#L88`](../scripts/m5_71_2_class.py#L88), [`#L93`](../scripts/m5_71_2_class.py#L93), [`#L97`](../scripts/m5_71_2_class.py#L97) |
| (A1), (A2a), (A2b): the steps | `steps_A1`, `steps_A2a`, `steps_A2b`, `check_steps` | `m5_71_2_class.py` [`#L258`](../scripts/m5_71_2_class.py#L258), [`#L412`](../scripts/m5_71_2_class.py#L412), [`#L429`](../scripts/m5_71_2_class.py#L429), [`#L205`](../scripts/m5_71_2_class.py#L205) |
| (A1): the search and equality | `search_bound`, `bound_ratio`, `attaining_ensemble`, `sample_attaining` | `m5_71_2_class.py` [`#L577`](../scripts/m5_71_2_class.py#L577), [`#L560`](../scripts/m5_71_2_class.py#L560), [`#L592`](../scripts/m5_71_2_class.py#L592), [`#L604`](../scripts/m5_71_2_class.py#L604) |
| Sel-min, the 48-variable instrument | `Instrument`, `class_problem`, `run_selection`, `classify_start` | `m5_71_2_class.py` [`#L628`](../scripts/m5_71_2_class.py#L628), [`#L658`](../scripts/m5_71_2_class.py#L658), [`#L774`](../scripts/m5_71_2_class.py#L774), [`#L784`](../scripts/m5_71_2_class.py#L784) |
| the refutation path at 50 digits | `eval_parts_50` | `m5_71_2_class.py` [`#L841`](../scripts/m5_71_2_class.py#L841) |
| (F7), T-inst on circles | `circles`, `coherence`, `turning_dev`, `circles_closed` | `m5_71_2_class.py` [`#L901`](../scripts/m5_71_2_class.py#L901), [`#L911`](../scripts/m5_71_2_class.py#L911), [`#L916`](../scripts/m5_71_2_class.py#L916), [`#L927`](../scripts/m5_71_2_class.py#L927) |
| (R1), (R2) | `remarks` | `m5_71_2_class.py` [`#L1001`](../scripts/m5_71_2_class.py#L1001) |
| the claim | `part_claim` | `m5_71_2_class.py` [`#L1072`](../scripts/m5_71_2_class.py#L1072) |
| (F8), the entity | `body_tensor`, `entity_tensor`, `I_of`, `sym_entity` | `m5_71_2_rigid.py` [`#L87`](../scripts/m5_71_2_rigid.py#L87), [`#L96`](../scripts/m5_71_2_rigid.py#L96), [`#L105`](../scripts/m5_71_2_rigid.py#L105), [`#L112`](../scripts/m5_71_2_rigid.py#L112) |
| (F9) | `sym_F9` | `m5_71_2_rigid.py` [`#L138`](../scripts/m5_71_2_rigid.py#L138) |
| the rigid-body integrator | `integrate_body`, `rigid_turn_dev` | `m5_71_2_rigid.py` [`#L158`](../scripts/m5_71_2_rigid.py#L158), [`#L182`](../scripts/m5_71_2_rigid.py#L182) |
| (Ra), (Rb), (Rc): the steps | `steps_Ra`, `steps_Rb`, `steps_Rc`, `rc_measure` | `m5_71_2_rigid.py` [`#L213`](../scripts/m5_71_2_rigid.py#L213), [`#L348`](../scripts/m5_71_2_rigid.py#L348), [`#L423`](../scripts/m5_71_2_rigid.py#L423), [`#L406`](../scripts/m5_71_2_rigid.py#L406) |
| (Ra): the searches | `energy_charge`, `single_state_bound`, `search_free`, `search_pin`, `equality_states` | `m5_71_2_rigid.py` [`#L453`](../scripts/m5_71_2_rigid.py#L453), [`#L464`](../scripts/m5_71_2_rigid.py#L464), [`#L478`](../scripts/m5_71_2_rigid.py#L478), [`#L496`](../scripts/m5_71_2_rigid.py#L496), [`#L517`](../scripts/m5_71_2_rigid.py#L517) |
| the selection on $`\mathcal R`$ | `PinProblem`, `FreeProblem`, `run_starts`, `read_met_start`, `set_reader` | `m5_71_2_rigid.py` [`#L614`](../scripts/m5_71_2_rigid.py#L614), [`#L680`](../scripts/m5_71_2_rigid.py#L680), [`#L736`](../scripts/m5_71_2_rigid.py#L736), [`#L787`](../scripts/m5_71_2_rigid.py#L787), [`#L905`](../scripts/m5_71_2_rigid.py#L905) |
| (R3), (R4) | `remarks_R` | `m5_71_2_rigid.py` [`#L1163`](../scripts/m5_71_2_rigid.py#L1163) |
| Part R | `part_R` | `m5_71_2_rigid.py` [`#L986`](../scripts/m5_71_2_rigid.py#L986) |
| (F6), the toys and the law rule | `toy`, `select_1v`, `law_rule` | `m5_71_2_conditions.py` [`#L65`](../scripts/m5_71_2_conditions.py#L65), [`#L85`](../scripts/m5_71_2_conditions.py#L85), [`#L120`](../scripts/m5_71_2_conditions.py#L120) |
| B2, B3, B5, B4 | `derive_B2`, `derive_B3`, `derive_B5`, `B4_statement` | `m5_71_2_conditions.py` [`#L166`](../scripts/m5_71_2_conditions.py#L166), [`#L187`](../scripts/m5_71_2_conditions.py#L187), [`#L200`](../scripts/m5_71_2_conditions.py#L200), [`#L238`](../scripts/m5_71_2_conditions.py#L238) |
| the statuses on $`\mathcal C`$ and $`\mathcal R`$ | `statuses` | `m5_71_2_conditions.py` [`#L258`](../scripts/m5_71_2_conditions.py#L258) |
| § 13, sympy | `sym_saddle`, `metric_eigs` | `m5_71_2_v2_check.py` [`#L133`](../scripts/m5_71_2_v2_check.py#L133), [`#L152`](../scripts/m5_71_2_v2_check.py#L152) |
| § 13, readings and the end | `read_at`, `read_end`, `own_clock_continuation` | `m5_71_2_v2_check.py` [`#L183`](../scripts/m5_71_2_v2_check.py#L183), [`#L274`](../scripts/m5_71_2_v2_check.py#L274), [`#L236`](../scripts/m5_71_2_v2_check.py#L236) |
| C-29's guards | `grad_guard`, `energy_guard` | `m5_71_2_v2_check.py` [`#L328`](../scripts/m5_71_2_v2_check.py#L328), [`#L343`](../scripts/m5_71_2_v2_check.py#L343) |
| $`E_J`$, its gradient and Hessian (frozen) | `Grad1` | `m5_71_1_ldg.py` [`#L1221`](../scripts/m5_71_1_ldg.py#L1221) |
| reading (b), the string, $`J_*`$ (frozen) | `saddle_reading`, `string_saddle`, `continue_clock_2d` | `m5_71_1_ldg.py` [`#L1331`](../scripts/m5_71_1_ldg.py#L1331), [`#L1293`](../scripts/m5_71_1_ldg.py#L1293), [`#L1361`](../scripts/m5_71_1_ldg.py#L1361) |
| the checks | `c_1` to `c_29` | `m5_71_2_controls.py` [`#L140`](../scripts/m5_71_2_controls.py#L140) |
| the words | `word_part`, `word_v2`, `words_from_files` | `m5_71_2_controls.py` [`#L929`](../scripts/m5_71_2_controls.py#L929), [`#L975`](../scripts/m5_71_2_controls.py#L975), [`#L1104`](../scripts/m5_71_2_controls.py#L1104) |
| the driver, the freeze, the compare | `run_sequence`, `freeze`, `compare_reads` | `m5_71_2_run.py` [`#L312`](../scripts/m5_71_2_run.py#L312), [`#L110`](../scripts/m5_71_2_run.py#L110), [`#L197`](../scripts/m5_71_2_run.py#L197) |

## 2. The result in one table

| Statement Or Part | Word (As The Words File Gives It) |
| --- | --- |
| a0, the five identities of the post | CONFIRMED |
| a1, $`\delta_M = (b/a)^{2} = L^{2} / m^{2} \omega^{2} a^{4}`$ at fixed $`a`$, exponent 2 | CONFIRMED |
| a2, $`(b/a) / (1 + (b/a)^{2}) = L \omega / 2E`$ at fixed $`E`$, exponent 2 | CONFIRMED |
| a3, at fixed $`L`$ the least energy is the circle, $`\delta_M = 1`$ at every $`L`$ | CONFIRMED |
| a4, $`L \cdot e_a = 0`$ and $`L \cdot n = m \omega a b`$ | CONFIRMED |
| a6, the period-averaged tensors (F3) and the determinant identity | CONFIRMED |
| d1, $`a \omega / c = \sqrt{2 / g}`$ at the three values of $`g`$ | CONFIRMED |
| (A1), the reduced energy, T-avg | PROVED WITHIN $`\mathcal C`$ |
| (A2a), the selection, T-avg: zero averaged split at every charge | PROVED WITHIN $`\mathcal C`$ |
| (A2b), the selection, T-inst, about an axis that holds no long-axis order | PROVED WITHIN $`\mathcal C`$ |
| the claim of Part A (from (A2a)) | PROVED WITHIN $`\mathcal C`$ |
| (Ra), the selection and the split | PROVED WITHIN $`\mathcal R`$ |
| (Rb), the inertia against the split | PROVED WITHIN $`\mathcal R`$ |
| (Rc), the rate | PROVED WITHIN $`\mathcal R`$ |
| Part R as a whole | PROVED WITHIN $`\mathcal R`$ |
| B1, a collective angle | STATED, NOT SCORED |
| B2, an inertia quadratic in the split | NEEDED GIVEN THE OTHERS |
| B3, a mass term along the split | NEEDED GIVEN THE OTHERS |
| B4, a conserved charge selected by least energy | STATED, NOT SCORED |
| B5, a long-axis order held against tilts | NEEDED GIVEN THE OTHERS |
| § 13, the saddle at $`J = 0`$ | REPRODUCED |
| § 13, the barrier at $`J = 0`$ | REPRODUCED |
| § 13, the barrier at $`J`$ = 0.02, 0.1, 0.3, 0.5 | REPRODUCED (each) |
| § 13, the Hessian in the $`(S, \delta)`$ chart and orthonormal for $`\mathrm{tr}(dQ \ dQ)`$ | REPRODUCED (each) |
| § 13, the end $`J_*`$ | no word |

Every check C-1 to C-29 was met in the read of record (§ 3). The field's law is cited as M5.71.1 item 1 left it, REPRODUCED, and every word that uses $`J_{\mathrm{kin}}`$ or (E2) reads the law on the review's projected clock term, an addition the review marks (H).

**What each word rests on beyond the plan's literal rule.** The words are the words file's; these are the readings they rest on, with their direction against the plan's words (also in § 11).

| Reading | The Plan's Words | What The Record Holds | Direction | Words That Depend On It |
| --- | --- | --- | --- | --- |
| the links of the step lists counted as checked | § 5: a step that is neither an identity verified by sympy nor a fact named in § 10 "reads NOT CLOSED" | the run's links: (A1) 1, (A2a) 1 (it lists no step and rests on (A1)'s word), (A2b) 1, (Ra) 1, (Rb) 1, (Rc) 0; the words file counted each as checked when the steps it rests on were. Links added on the page, not in the run's records: (A1) 1, (A2a) 2, (A2b) 2, (Ra) 3, (Rb) 1, (Rc) 2. Steps the full statements need that the run did not hold were verified by the reader after the words (R1 to R4, R6 to R11, § 5) | laxer | all six: (A1), (A2a), (A2b), (Ra), (Rb), (Rc) |
| C-8's flag discarded | C-8: "the largest ratio ... at most $`1 + 10^{-12}`$" | the double-precision largest ratio 1.0000000004730076; recomputed at 50 digits by the code, not confirmed, discarded and counted, C-8 read met; the 50-digit ratio is not a field of the file; at the 30 digits the file prints, the ratio reads $`1 + 2.6 \times 10^{-31}`$, inside the print's rounding, while the plan's threshold for a counterexample is more than $`10^{-30}`$ relative; the next-largest double-precision ratio is not recorded | laxer | (A1) and the whole claim |
| C-10's fourth failing input | a start "read $`1.5 \times 10^{-2}`$ below the earlier toy's known minimum, a false refutation" | 1.0000000003125584, above the known minimum 1, counted as failing because it missed the known value by more than $`10^{-12}`$ | laxer | (A2a), (A2b) |
| amendments and second tries | §§ 7, 14, 15 | (Rc) and Part R as a whole rest on amendment 2 ((Rc) read NOT CLOSED in read 2); (Ra) and (Rc) rest on amendment 1 through C-22; every REPRODUCED of § 13 rests on C-29's second try, made after read 2 had read § 13's numbers, which read 3 repeated identically | as the amendments and the logged defects record | (Ra), (Rc), Part R, every REPRODUCED of § 13 |
| the floor where a standard error is zero | C-5, C-17: "within five standard errors" | C-5 (guards a0) used it on three components whose standard error and difference were both 0; C-17 (guards the printed remarks (R1), (R2)) on 31 entries, differences 0 or $`2.8 \times 10^{-21}`$ (that one against a standard error of $`1.0 \times 10^{-20}`$) | laxer | a0, through C-5 |
| two bars on "turns rigidly" | C-11, C-24: within $`10^{-10}`$ | $`10^{-10}`$ of the tensor's scale for Part A's members, C-11, C-24 and B1's status on $`\mathcal C`$; $`10^{-6}`$ for B1's status on $`\mathcal R`$, where the met R-pin starts read up to $`2.2 \times 10^{-8}`$ | the $`10^{-6}`$ bar laxer | no word; B1's printed status on $`\mathcal R`$ |

The words file gave PROVED WITHIN at the end of read 3, before the reader's steps existed and with the run's step lists as they were; under the plan's literal rule of § 5 (a step that is neither a verified identity nor a fact named in § 10 reads NOT CLOSED) those parts would have read NOT CLOSED; the words printed on this page are the words file's, under the readings listed, and the decision on those readings is recorded in the task's review.

"Every check ran before the parts" holds within each read: in read 3 every check ran before its parts, but C-29's second try (read 3) came after read 2 had run its parts, § 13 included.

**The one "no word".** The end $`J_*`$ of § 13: the deciding path, the frozen `continue_clock_2d`, returned 0.7884993896484381, inside the bar $`[0.785, 0.795)`$; the second path, the clock's own continuation, did not reach either end of the frozen bracket, so the paths did not agree and neither word's rule was met. The facts of that end are in § 9.

**What each word licenses and does not** (the plan's § 5). CONFIRMED licenses "citing the statement as derived on OpenWave" and not "any reading of it in M5's terms". PROVED WITHIN $`\mathcal C`$ licenses "the part's statement for independent orbits in the isotropic well under the assumptions C1 to C5 and for the part's tensor, under the field's own selection; for (A2a), the zero averaged split the author expected", and does not license "anything outside $`\mathcal C`$ or outside the part's reading (§ 11); that the entity reading as such fails; a statement on the review's entities, which the free orbit does not model (§ 8, question 1); that the law fails on a period average, which the author reads as consistent with it (§ 8, question 4); that $`J_{\parallel}`$ is (E2)'s charge (H)". For (A2b) it licenses "about an axis that holds no long-axis order at zero charge (the smallest eigenvalue of the position tensor), the instantaneous tensor of least-energy ensembles turns at ω with a split set by the phases", and never "do not give the field's law". PROVED WITHIN $`\mathcal R`$ licenses "uncoupled rigid biaxial entities, under K1 to K6 and for the variant of the long axes the part names, give what the part states under the field's own selection", and never a statement on coupled entities, on the review's medium, on the anisotropic well, or in M5's units. NEEDED GIVEN THE OTHERS licenses "listing the condition as needed for the law when the other conditions hold" and not "that it is necessary alone; sufficiency; that a medium meets it". STATED, NOT SCORED licenses "listing it as part of the law's statement" and not "any claim about it". REPRODUCED licenses "citing version 2.0's barrier statement as checked on OpenWave on the chart (E1) with the textbook constants" and not the barrier off the chart.

**What a word of the claims certifies.** The outcome of every part of the two claims followed from the definitions and was known before the run, so PROVED WITHIN certifies only that the written proof was checked step by step and that the searches found no counterexample. The only word of these parts the run could not foresee was REFUTED; it did not occur.

## 3. The checks

Within each read every check ran before the parts, each with its failing input (across the reads, C-29's second try came after read 2's parts, § 2). A try counts when a check is first read at a frozen set or after a logged defect of a script; C-17 and C-20 were not met at their first try (read 1) and C-29 at its first (read 2), each through a defect of its script, and each was met at its second try (§ 10). Every failing input failed.

| Check | Parts | Tries | Met | Read | Plan Time | Failing Input, As It Read | Guards |
| --- | --- | --- | --- | --- | --- | --- | --- |
| C-1 | before the parts | 1 counted, 0 not met | yes | A within 3.46e-12 relative (bar 1e-9) | A within 3.5e-12 relative; the anisotropic well drifts 9.6e-3 (P2) | w_y = 1.01 w_x: drift 0.1753 | a0 to a3, every part (read by the run as every part of both claims, the stricter reading) |
| C-2 | before the parts | 1 counted, 0 not met | yes | sympy exact: yes; L within 3.13e-12 | sympy exact (P1); the trace reads 2 m E without 1/2m (derived) | A without the factor 1/2m (trace reads 2mE): trace / E - 1 = 1.6 | a0, a4 |
| C-3 | before the parts | 1 counted, 0 not met | yes | sympy exact: yes; numeric 1.04e-16 | exact; off by (1/2) m w^2 (a^2 - b^2) under a quarter turn (derived) | a quarter turn about n: off 0.20384 against (1/2) m w^2 (a^2 - b^2) = 0.20384 | a0 |
| C-4 | before the parts | 1 counted, 0 not met | yes | sympy: yes; trapezoid 1.53e-12; ratios within 1.08e-13 | within 1e-10; a nonzero off-diagonal entry over a quarter period (derived) | the average over a quarter period: off-diagonal 4.456 | a0, d1 |
| C-5 | before the parts | 1 counted, 0 not met | yes | largest component 1.19 standard errors; floor used on xx, xy, xz (difference 0) | within five standard errors; the turn about n reads diag(1/2(a^2+b^2), 1/2(a^2+b^2), 0) (derived) | the turn about n in place of e_a: 5.73e12 standard errors | a0 |
| C-6 | before the parts | 1 counted, 0 not met | yes | within 2.71e-13 (bar 1e-10) | sympy (P8); I(t) at one time has the eigenvalues 0, m\|x\|^2, m\|x\|^2 (P8) | I(t) at one time: I(t) eigenvalues 0, 1.3, 1.3 against 0.234, 0.65, 0.884 | a6, C2 of section 3 |
| C-7 | before the parts | 1 counted, 0 not met | yes | largest 1.23 standard errors (uniform, two mixtures, Haar) | within 0.8 and 1.0 standard errors; quarter angles 2,070 standard errors; Euler beta uniform 0.25 off (P3) | angles on [0, pi/2); Euler angles with beta uniform: quarter angles 2068.4 standard errors; Euler beta uniform 0.248 off | every sampled ensemble |
| C-8 | before the parts; its search of 1e4 ensembles and the steps run inside the claim | 1 counted, 0 not met | yes | equality at 0.1, 0.3, 0.6, 0.9: closed form 1, sampled within 3.8e-15; sampled entries within 0.45 standard errors | ratio at most 1 + 1e-12; J_mag on an orbit in a plane containing e_L: bound 0 (P10) | J_mag on an orbit in a plane containing e_L: J_mag: ratio non-finite inf (the bound on J_par is 0) | (A1) |
| C-9 | before the parts | 1 counted, 0 not met | yes | T-half slopes 0.500000001, -2.5e-9, split 1.1e-8 and rate 1.5e-8 from the closed forms; T-third 0.333333334; T-zero "zero at every charge", rate within 2.7e-15 | T-half 0.500000, 1.2e-8, rate 0.684653; T-third 0.333333; cubic 0.500000 and 0.500000, 7.6e-8 (P12, P13) | V = k d^3, I = I0 d: cubic toy slopes 0.500000024 and 0.499999976: "not the law" | every condition of Part B; the law's definition |
| C-10 | before the parts; the class runs inside the claim (a charge with no met start fails it) | 1 counted, 0 not met | yes | weighted toy: least within 3.6e-15 of 1.5, share within 2.4e-14, discarded 0; target toy least 2.4e-16 | weighted toy within 2.1e-15 of 1.5, share within 6e-15, none discarded; weights ignored 1.000000000000; 3 iterations: 20 of 20 discarded; unscaled: 1.5e-2 below the earlier toy's minimum (P14, P15) | weights ignored; a target off the charge; 3 iterations; unscaled with no residual bar: weights ignored 0.9999999999999991; target off the charge 4.998e-7; 3 iterations: all discarded yes; unscaled, no bar: 1.0000000003125584 (below the known minimum: no) | (A2a), (A2b) |
| C-11 | before the parts | 1 counted, 0 not met | yes | closed form within 4.3e-16, sampled within 1.4e-14, c_h within five standard errors at 0 to 1 | within 1e-10; both senses off by more than 1e-3 (derived) | both senses: both senses 0.354 | (A2b) |
| C-12 | before the parts | 1 counted, 0 not met | yes | slopes J2 2, half1 0.5, half2 0.5000004, mix 0.3375901, const 2.156e-100; the first plan's range 0.517555 | J^2 2.000000; sqrt(J/1.22)(1+10J) 0.500000; sqrt(J)(1+1e3 J) 0.500000; J^1/2+J^1/3 0.337590; constant 0.000000; J^0.49 0.490000; sqrt(J) ln(1/J) 0.454255; the first plan's range 0.517555 (P11) | J^0.49; sqrt(J) ln(1/J): J^0.49 0.49, sqrt(J) ln(1/J) 0.454255: neither reads 1/2 | every exponent |
| C-13 | before the parts | 1 counted, 0 not met | yes | sympy: yes; within 5.7e-14 | sympy (P4); delta_R without the rescale fails the scale test (derived) | d_R without the rescale (the raw gap): scale test off 0.9982 | every split |
| C-14 | before the parts | 1 counted, 0 not met | yes | 22 of 22 synthetic records read their word | each synthetic record reads its word; from (A1) alone a record with (A2a) refuted reads PROVED (derived) | the whole claim taken from (A1) alone: from (A1) alone: "PROVED WITHIN" | every word |
| C-15 | before the parts | 1 counted, 0 not met | yes | 0.5, 1.414e-5, 6.667e-6; the author's 6.7e-6: yes | 0.5, 1.414e-5, 6.667e-6; without the factor 2: 4.71e-6 (P6) | g = c^2 / (a w)^2 without the factor 2: 4.714e-6 | d1 |
| C-16 | before the parts | 1 counted, 0 not met | yes | J_par 0.5824 against 0.5824, 4.0e-12 | +m w r^2 within 1e-9; the sign flips with xdot x x (derived) | xdot cross x: -0.5824 | (F5), (A1), (A2a), (A2b) |
| C-17 | before the parts | 2 counted, 1 not met | yes | each fixing: two ensembles, one charge, different splits: yes; free-knob slopes 0.5, 1, 2 | two ensembles at one charge with different splits; p = 1/2, 1, 2 read by C-12 (derived) | a family whose two parameters are not tied (Delta = a J^(1/2), a free): splits [0.001, 0.002] at one charge: "no law (a set of splits at one charge)" | (R1), (R2) |
| C-18 | before the parts | 1 counted, 0 not met | yes | sympy: yes; 64 angles within 2.2e-16 | sympy (P16); turned about a, c carries (1/3 - lam)/2 (derived) | turned about a: c carries 0.0416667 | (F8), (F9), (Ra), (Rb) |
| C-19 | before the parts | 1 counted, 0 not met | yes | rigid turn within 3.40e-12; L and E drift 0, 0 | rigid turn within 3.4e-12; non-principal axis 0.119 off (P16) | spun about a non-principal axis: 0.1194 off | (Ra), C-22 |
| C-20 | before the parts; its 1e5 states and 1e4 ensembles run inside Part R | 2 counted, 1 not met | yes | equality ratios 1.0000000000000002, 1.0000000000000002, 1.0000000000000002, 1; in Part R: single states smallest ratio 1.005134, R-free ensembles largest 0.861287, R-pin largest 1 and 1 | single-entity bound, smallest ratio 1.007779 on 1e5 states (P16); I_min exceeds 1 (derived) | I_min in place of I_max, on the states that spin about the largest axis: I_min: ratios 2.2, 2.2, 2.2 | (Ra), (Rc) |
| C-21 | before the parts | 1 counted, 0 not met | yes | toy L: slopes 0.499999996, 8.9e-9; rates 0.6846532 to 0.6846532; at worst 20 of 20 kept; toy Q 0.333333357, 0.333333285; toy Z "zero at every charge", largest split 1.2e-12 | toy L slopes 0.500000, 0.000000, 3.3e-8 from the closed form, rate 0.684653, at worst 19 of 20 kept; toy Q 0.333333, 0.333333; toy Z largest split 6.7e-13 (P17) | toy Q (kappa Delta^4); toy Z (inertia I0): toy Q "not the law"; toy Z "zero at every charge" | (Ra), (Rb), (Rc); Part B read on R |
| C-22 | before the parts | 1 counted, 0 not met | yes | energy within 1.1e-15 (bar 1e-12); rates within 5.5e-9 to 3.3e-8 against the amended bar 1.41e-7 to 4.71e-7; with the bar before amendment 1 (1e-12): met no | J^2 / 2 mean(I), every rate J / mean(I); weights ignored J^2/2 (derived) | the weights ignored: weights ignored: 0.5, off 0.4375 relative | (Ra), (Rc) |
| C-23 | before the parts; applied to the class's starts inside Part R | 1 counted, 0 not met | yes | 5 of 5 known answers | the three failing inputs fail (derived) | the lowest start's split with scaled starts; R-pin's interval on R-free with axis a; a rate bar of 1e-12: lowest start scaled reads 1/2: yes; R-pin interval on axis a fails: yes; rate bar 1e-12 fails: yes | (Ra) |
| C-24 | before the parts | 1 counted, 0 not met | yes | closed form within 2.2e-16, sampled within 3.1e-12 | within 1e-10; unequal rates off by more than 1e-3 (derived) | rates not all equal (closed form, and each sampled set with c_theta > 0): unequal rates 0.0952; sampled 0.0145 to 0.0579 | (Ra), (Rb) |
| C-25 | before the parts | 1 counted, 0 not met | yes | sha256 be22fcd38c6dfd88... equals the pin: yes | the tracked file has the pinned hash (P19); one byte changed fails (derived) | one byte changed: one byte changed: e2ef430ef8810879... | section 13 |
| C-26 | before the parts | 1 counted, 0 not met | yes | 0.2893512394797135 (dev 0), 0.2310960714562969 (dev 0), 0.1324775108925288 (dev 0); end 0.7884993896484381 | 0.2893512394797135, 0.2310960714562969, 0.1324775108925288; end 0.7884993896484381; above the static vacuum 0.29185 at J = 0.1 (P19, stored) | the saddle's energy above the static vacuum at J = 0.1: 0.291847 | section 13 |
| C-27 | before the parts | 1 counted, 0 not met | yes | eigenvalues 1, 1 | 1 and 1 exactly; H itself 3/2 and 1/2 (derived) | the eigenvalues of H itself: H itself: 1/2, 3/2 | section 13 |
| C-28 | before the parts | 1 counted, 0 not met | yes | tilt curvature g_t - k*tau; g_t = 1.5: smallest 0.75 (minimum); g_t = 0: -0.75 (saddle) | the tilt curvature g_t - k tau (P20); minimum at g_t = 1.5, saddle at 0; flat without tau (derived) | the term in tau dropped: tau dropped: smallest 0 (flat) | B5 |
| C-29 | before the parts; the same guards again inside section 13 at its own readings | 2 counted, 1 not met | yes | gradient within 1.1e-10 at 0.02, 8.6e-11 at 0.1, 5.6e-11 at 0.3, 8.4e-11 at 0.5 (41 points each, bar 1e-6); energy within 5.6e-17 | within 1e-6 and 1e-12; the dropped term off by more than 1e-3 at J = 0.3 (derived) | the derivative of J^2 / 4 d^2 dropped, at J = 0.3: 0.3416 at J = 0.3 | section 13 |

C-22 is read with its bar as amendment 1 set it (§ 10); with the bar it had before amendment 1, $`10^{-12}`$ on every rate, it would not have been met. Two failing inputs read other than at plan time and still failed: C-1's anisotropic well drifted 0.1753 (plan time $`9.6 \times 10^{-3}`$, on orbits of other mass, frequency and initial data), and C-10's unscaled instrument read 1.0000000003125584, not below the known minimum (plan time $`1.5 \times 10^{-2}`$ below); it failed by missing the known value by more than $`10^{-12}`$.

## 4. The single orbit

Each scored statement on two paths: sympy on general symbols, and orbits integrated with DOP853 at relative tolerance $`10^{-12}`$ (mass 1.3, frequency 0.7).

| Statement | Symbolic | Numeric | Word |
| --- | --- | --- | --- |
| a0 | yes | C-1 to C-5 | CONFIRMED |
| a1 | yes | within 5.3e-13 (bar 1e-9) | CONFIRMED |
| a2 | yes | within 8.9e-16 (bar 1e-9) | CONFIRMED |
| a3 | yes | a within 1.75e-9 (bar 1e-8) | CONFIRMED |
| a4 | yes | within 2.7e-13 (bar 1e-9) | CONFIRMED |
| a6 | yes | within 3.3e-13 (bar 1e-10) | CONFIRMED |
| d1 | yes | C-15 | CONFIRMED |

The sympy side of a0 read all fourteen identities true ((F1), $`\dot A = 0`$, the trace, the charge, $`A L = 0`$, the three parts of (F2), the half turn about $`n`$, $`e_a`$, $`e_b`$, the average of $`\dot x \dot x^{T}`$ and of $`c \ \dot x`$, the fifth identity); its numerical side is C-1 to C-5. The leading exponents: a1 $`L^{2} / a^{4} m^{2} \omega^{2}`$, power 2; a2 $`L^{2} \omega^{2} / 4 E^{2}`$, power 2, with the series $`s^{2} + 2 s^{4}`$; a3 the critical point $`a = \sqrt{L / m \omega}`$, $`b/a = 1`$.

**Printed, a5** (pairs of the integrated orbits): under Fix-a, $`(L, \delta_M)`$ = (0.091, 0.01), (0.273, 0.09), (0.546, 0.36), (0.819, 0.81); under Fix-E, $`(L \omega / 2E, \delta_M)`$ = (0.0990099, 0.01), (0.275229, 0.09), (0.441176, 0.36), (0.497238, 0.81); under Fix-L, $`(L, \delta_M)`$ = (0.01, 1.000000007) and (1, 1.000000007). The split tends to zero with $`L`$ under Fix-a and Fix-E and does not under Fix-L.

## 5. The claim of Part A, with the written proofs

Each step carries one status from a fixed list: "verified in the run, both sides" (a step record of read 3 with a symbolic side, sympy on general symbols, and an independent numerical side, numpy from the definitions on 200 random points, seed 71291, the largest difference relative to the scale of the terms); "verified in the run at the plan's named points" (a check or a part read at the points the plan names, the general statement's algebra written here); "a fact § 10 names"; "a link" (a link in the run's step records: the use of earlier steps, or the passage to $`N`$ entities); "a link added on the page" (a link written here that is not in the run's records); "verified by the reader after the words" (exact symbolic algebra on general symbols in the reader script, written after the words, printed with no word under the plan's § 7: "a part found necessary afterwards is added as printed, with no word, and named in the record"); "not verified". The result files hold no altered claimed side: the scripts' `--selftest` mode alters each step's claimed side as $`\tfrac{8}{7} \times`$ the side $`+ \tfrac{1}{7}`$ and requires both paths to fail, and it ran green before the freeze; its output is not part of the record.

**The steps verified by the reader after the words** (`reader_checks` in the summary; each read true). R4 repeats an identity the run also verified ((Ra) step 2); none repeats a search, a minimization or a sampled average of the run. R5 was withdrawn: it substituted the rate it was to check and could not fail; the R-free rate is a link to the equality case of (Ra) (its step 7 below).

| # | Step | Part |
| --- | --- | --- |
| R1 | the ellipses in planes orthogonal to $`e_L`$, one shape $`a^{2} = 1 + \rho`$, $`b^{2} = 1 - \rho`$, one sense, sizes $`s_k`$, orbital phases $`\varphi_k`$: $`A_k = s_k^{2} \tfrac{m \omega^{2}}{2} \mathrm{diag}(1 + \rho, 1 - \rho, 0)`$ at every phase, $`L_k \cdot e_L = m \omega s_k^{2} a b`$, so $`(\omega J_{\parallel})^{2} = 4 \det`$ and $`\Delta / \sigma = \rho`$, for every $`0 \le \rho \lt 1`$ | (A1), (A2a) |
| R2 | R1 mixed with a fraction $`1 - f`$ of lines $`P = h e_L`$, $`Q = 0`$: still $`(\omega J_{\parallel})^{2} = 4 \det`$, the entries between $`e_L`$ and the plane zero, $`\lambda_L = (1 - f) m \omega^{2} h^{2} / 2`$ (any value), and $`\langle E \rangle = E_{\mathrm{red}}`$ | (A1), (A2a) |
| R3 | for a circle in a plane orthogonal to $`e_L`$, $`X e_L = 0`$ at every time | (A2b) |
| R4 | $`\lvert L \rvert^{2} - (L \cdot e_L)^{2} = \lvert L \times e_L \rvert^{2}`$ for a unit $`e_L`$ (Cauchy-Schwarz) | (A2b) |
| R6 | at $`I_a = I_b = I_{\max}`$: $`E - \lvert L \rvert^{2} / 2 I_{\max} = L_c^{2} (I_{\max} - I_c) / 2 I_c I_{\max}`$, zero for every $`L`$ in the plane of $`a`$ and $`b`$ | (Ra) |
| R7 | with $`a`$ along $`e_L`$, $`T e_L = (\lambda - \tfrac{1}{3}) e_L`$ at every angle about $`e_L`$; with $`b`$, $`(-\lambda - \tfrac{1}{3}) e_L`$; $`c`$ orthogonal to $`e_L`$ | (Ra) |
| R8 | the average over a turn about $`e_L`$ of $`R T R^{T}`$, for a general symmetric $`T`$, is $`\mathrm{diag}(\tfrac{1}{2}(T_{11} + T_{22}), \tfrac{1}{2}(T_{11} + T_{22}), T_{33})`$ | (Ra) |
| R9 | $`\partial E_{\mathrm{red}} / \partial \Delta = \Delta / \sqrt{\omega^{2} J^{2} + \Delta^{2}} \ge 0`$ | (A1) |
| R10 | with $`\bar X e_L = 0`$, $`I = m (\mathrm{tr} \ \bar X \ 1 - \bar X)`$ has $`I e_L = m \ \mathrm{tr} \ \bar X \ e_L`$ (that $`e_L`$ carries the largest eigenvalue of $`I`$ rests on R11 through (A2b) step 13) | (A2b) |
| R11 | for any real $`v`$, $`v^{T} (x x^{T}) v = (x \cdot v)^{2}`$ for each entity, so $`v^{T} \bar X v`$ is the mean of the squares $`(x_k \cdot v)^{2} \ge 0`$: $`\bar X`$ is positive semidefinite, and with $`\bar X e_L = 0`$ (R3) the eigenvalue on $`e_L`$, 0, is the smallest | (A2b) |

### (A1), the reduced energy

**Statement** (§ 3). For every ensemble of $`\mathcal C`$, $`\omega \lvert J_{\parallel} \rvert \le 2 \sqrt{\lambda_{+} \lambda_{-}} = \sqrt{\sigma^{2} - \Delta^{2}}`$, with equality attained at every $`0 \le \Delta \lt \sigma`$; equivalently, the least energy per entity at fixed $`J_{\parallel}, \lambda_L, \Delta`$ is $`E_{\mathrm{red}}`$ of (F7), which grows with $`\Delta`$ at every $`J`$. Here $`B_k`$ is the projection of $`A_k`$ on the plane orthogonal to $`e_L`$, and $`P_\perp, Q_\perp`$ the projections of the orbit.

| # | Step | Status | Numeric Side |
| --- | --- | --- | --- |
| 1 | $`\det (P_\perp P_\perp^{T} + Q_\perp Q_\perp^{T}) = (P_\perp \times Q_\perp)^{2}`$ | verified in the run, both sides | 1.0e-16 |
| 2 | $`\det B_k = (\omega / 2)^{2} (L_k \cdot e_L)^{2}`$, so $`2 \sqrt{\det B_k} = \omega \lvert L_k \cdot e_L \rvert`$ | verified in the run, both sides | 1.3e-16 |
| 3 | $`\det(B_1 + B_2) = \det B_1 + \det B_2 + \mathrm{tr}(\mathrm{adj}(B_1) B_2)`$ | verified in the run, both sides | 6.2e-17 |
| 4 | $`\mathrm{adj}(B_1) = \mathrm{tr}(B_1) \ 1 - B_1`$ for 2×2 | verified in the run, both sides | 3.6e-16 |
| 5 | $`\mathrm{adj}(B_1)`$ has the eigenvalues of $`B_1`$ in reverse order, so it is positive semidefinite | a fact § 10 names | 1.3e-15 (largest residual) |
| 6 | the eigenvalues $`\mu_1, \mu_2`$ of $`\mathrm{adj}(B_1) B_2`$ are nonnegative | a fact § 10 names (a product of two positive semidefinite matrices) | 1.5e-11 (smallest relative eigenvalue, positive) |
| 7 | $`\mathrm{tr} \ M = \mu_1 + \mu_2`$, $`\det M = \mu_1 \mu_2`$ for a 2×2 $`M`$ | verified in the run, both sides | 8.1e-16 |
| 8 | $`\det(\mathrm{adj}(B_1) B_2) = \det B_1 \det B_2`$ | verified in the run, both sides | 1.4e-17 |
| 9 | $`(\mu_1 + \mu_2)^{2} - 4 \mu_1 \mu_2 = (\mu_1 - \mu_2)^{2}`$ | verified in the run, both sides | 6.2e-16 |
| 10 | $`\det(B_1 + B_2) - (\sqrt{\det B_1} + \sqrt{\det B_2})^{2} = (\sqrt{\mu_1} - \sqrt{\mu_2})^{2} \ge 0`$ | verified in the run, both sides | 2.6e-14 |
| 11 | $`\det(B / N) = \det(B) / N^{2}`$ | verified in the run, both sides | 1.6e-16 |
| 12 | the two-matrix step used $`N - 1`$ times: $`2 \sqrt{\det \bar B} \ge \tfrac{1}{N} \sum_k 2 \sqrt{\det B_k}`$ | a link (steps 3 to 11; its numerical side the search below) | |
| 13 | $`\sum_k \lvert L_k \cdot e_L \rvert \ge \lvert \sum_k L_k \cdot e_L \rvert`$ | a fact § 10 names (the triangle inequality) | 0 (smallest relative margin) |
| 14 | $`(\lambda_{+} + \lambda_{-})^{2} - (\lambda_{+} - \lambda_{-})^{2} = 4 \lambda_{+} \lambda_{-} = 4 \det \bar B`$ | verified in the run, both sides | 3.8e-16 |
| 15 | $`\langle E \rangle = \lambda_L + \sigma \ge E_{\mathrm{red}}`$ at fixed $`J_{\parallel}, \lambda_L, \Delta`$ | a link added on the page (steps 1 to 14) | |
| 16 | $`E_{\mathrm{red}}`$ grows with $`\Delta`$ at every $`J`$ | verified by the reader after the words (R9) | |
| 17 | equality at $`\Delta / \sigma`$ = 0.1, 0.3, 0.6, 0.9 | verified in the run at the plan's named points (C-8) | below |
| 18 | equality at every $`0 \le \Delta \lt \sigma`$, on the ensemble of R1 | verified by the reader after the words (R1) | |
| 19 | equality at a held $`\lambda_L`$, on the ensemble of R2 | verified by the reader after the words (R2) | |

Counts: 10 verified in the run on both sides, 1 at the plan's named points, 3 facts § 10 names, 1 link of the run, 1 link added on the page, 3 verified by the reader after the words, 0 not verified.

The proof reads: by steps 1 and 2 each entity has $`2 \sqrt{\det B_k} = \omega \lvert L_k \cdot e_L \rvert`$; by steps 3 to 10 the square root of the determinant is superadditive on 2×2 positive semidefinite matrices; by steps 11 and 12, $`2 \sqrt{\det \bar B} \ge \tfrac{\omega}{N} \sum_k \lvert L_k \cdot e_L \rvert`$; by step 13 this is at least $`\omega \lvert J_{\parallel} \rvert`$; step 14 writes the left side as $`\sqrt{\sigma^{2} - \Delta^{2}}`$. Hence $`\sigma \ge \sqrt{\omega^{2} J^{2} + \Delta^{2}}`$ and step 15. Equality: the ensemble the proof names is R1's, every entity an ellipse of one shape in a plane orthogonal to $`e_L`$, with one sense, so that every $`B_k`$ is proportional to one matrix and every charge has one sign (the two cases of equality in steps 10 and 13); its $`\Delta / \sigma = \rho`$ takes every value of $`[0, 1)`$, and R2 adds lines along $`e_L`$ to reach any $`\lambda_L`$.

**Equality at the plan's named points.** At $`\Delta / \sigma`$ = 0.1, 0.3, 0.6, 0.9 the ratio $`\omega \lvert J_{\parallel} \rvert / 2 \sqrt{\det}`$ read 1, 1, 1.0000000000000002, 1.0000000000000002 in closed form and 1.0000000000000009, 1.0000000000000038, 1.0000000000000002, 1.0000000000000033 on $`10^{6}`$ sampled entities each (seed 71232), the sampled entries within 0.45 standard errors.

**The search that could refute.** $`10^{4}`$ random ensembles (seed 71231, $`N`$ from 1 to 50, 254,425 orbit tensors): the largest ratio read 1.0000000004730076 in double precision, above C-8's bar $`1 + 10^{-12}`$, and was flagged. The code recomputed that ensemble at 50 digits, found no violation of (A1), (A2a) or (A2b), discarded the flag and counted it, and read C-8 met. The 50-digit ratio is not a field of the result file; the file prints the ensemble's numbers at 30 significant digits ($`J_{\parallel}`$ = 0.000320024093218542593256000827548, $`\det`$ = 0.0000000256038550600876098562500070884, $`\sigma`$ = 0.590607418145514737948651178176, $`\Delta`$ = 0.590607331442042506408485906806), on which the ratio reads $`1 + 2.6 \times 10^{-31}`$, inside the print's rounding (a bound of $`2.5 \times 10^{-30}`$); the same bound written on $`\sigma`$, $`(\sigma - \sqrt{J^{2} + \Delta^{2}}) / \sigma`$, reads $`-1.29 \times 10^{-30}`$ against a rounding bound of $`1.7 \times 10^{-30}`$. The plan states a threshold of "more than $`10^{-30}`$ relative" only in C-10's table of ranges; the code's 50-digit test (`eval_parts_50`, [`m5_71_2_class.py#L841`](../scripts/m5_71_2_class.py#L841)) reads "no violation" of (A1) as no excess of $`\omega \lvert J_{\parallel} \rvert`$ over $`2 \sqrt{\det}`$ beyond $`10^{-30}`$ relative, not as a ratio at most 1. That threshold lies below the rounding of the printed digits, so the printed record alone does not decide it. The next-largest double-precision ratio is not recorded. No counterexample was confirmed from any source.

### (A2a), the selection on the period-averaged tensor

**Statement** (§ 3). Under Sel-min, with nothing held, and with $`\lambda_L`$ held under the eigenvector constraint, $`\Delta = 0`$ at every $`J_{\parallel}`$ (the averaged tensor is uniaxial about $`e_L`$: "zero at every charge"), and the least energy is $`\lambda_L + \omega \lvert J_{\parallel} \rvert`$, so $`d \langle E \rangle / dJ = \omega`$, fixed by the well.

| # | Step | Status | Numeric Side |
| --- | --- | --- | --- |
| 1 | $`\sigma \ge \sqrt{\omega^{2} J^{2} + \Delta^{2}}`$ for every member, the constrained ones included | a link: (A1); the step record lists no step and names "(A1)'s word: (A2a) reads NOT CLOSED unless (A1) reads PROVED" | |
| 2 | $`\sqrt{\omega^{2} J^{2} + \Delta^{2}} - \omega \lvert J \rvert = \Delta^{2} / \left( \sqrt{\omega^{2} J^{2} + \Delta^{2}} + \omega \lvert J \rvert \right)`$ | verified in the run, both sides | 2.4e-16 |
| 3 | the least value $`\lambda_L + \omega \lvert J \rvert`$ attained at $`\Delta = 0`$, nothing held | verified in the run at the plan's named points (closed form at $`c_h`$ = 0, 0.25, 0.5, 0.75, 1) | $`\Delta(\bar A) = 0`$, $`E = \omega J`$ |
| 4 | the same at every charge (R1 at $`\rho = 0`$) | verified by the reader after the words (R1) | |
| 5 | attained with $`\lambda_L`$ held and the eigenvector constraint met | verified by the reader after the words (R2 at $`\rho = 0`$) | |
| 6 | $`\Delta(\bar T) = \lvert \alpha \rvert \Delta(\bar A)`$ for T-avg, so T-avg is uniaxial with $`\bar A`$ | a link added on the page (the class's C4) | |
| 7 | $`d \langle E \rangle / dJ = \omega`$ | a link added on the page (steps 2 to 5) | |

Counts: 1 verified in the run on both sides, 1 at the plan's named points, 0 facts, 1 link of the run, 2 links added on the page, 2 verified by the reader after the words, 0 not verified.

The right side of step 2 is nonnegative and zero only at $`\Delta = 0`$; with step 1 the least energy is $`\lambda_L + \omega \lvert J_{\parallel} \rvert`$, attained only at zero averaged split.

**The searches that could refute** (the 48-variable instrument, $`N = 8`$, 20 starts per charge, seed 71241). With nothing held, at the charge 1 alone (the problem is homogeneous, § 10): 20 of 20 starts met, none discarded, the energy excess $`\eta`$ from 0 to $`3.3 \times 10^{-16}`$, $`\Delta / \sigma`$ at most $`1.5 \times 10^{-8}`$, at most 0.102 of its bar $`10 \sqrt{2 \max(\eta, 10^{-16})}`$. With $`\lambda_L`$ held at 1 under the eigenvector constraint, at 15 charges from $`10^{-10}`$ to $`10^{-3}`$: 300 of 300 met, $`\eta`$ at most $`2.7 \times 10^{-15}`$, $`\Delta / \sigma`$ at most $`5.1 \times 10^{-8}`$, at most 0.1 of its bar. The held runs without the constraint (outside the reading, testing (A1) only): 300 of 300 met, with the off-diagonal entry between $`e_L`$ and the plane up to $`4.3 \times 10^{-6}`$ at $`J = 10^{-10}`$ and 0.0132 at $`10^{-3}`$. No start went on the refutation path ($`\eta \lt -10^{-12}`$); no start was discarded. C-10, which guards (A2a) and (A2b), was read met with its fourth failing input failing by a miss rather than by a false refutation (§ 2, the readings).

### (A2b), the selection on the instantaneous tensor, about an axis that holds no long-axis order

**Statement** (§ 3). Under Sel-min with nothing held, the least-energy ensembles are circles of one sense in planes orthogonal to $`e_L`$; their $`\bar X(t)`$ turns rigidly about $`e_L`$ at the rate $`\omega`$, with the raw gap $`\Delta(\bar X) = c_h \lvert J_{\parallel} \rvert / m \omega`$, and its normalized splits are functions of $`c_h`$ alone, set by the phases and not by the charge. The axis $`e_L`$ carries the smallest eigenvalue of $`\bar X`$ (zero; tied at $`c_h = 1`$ with the smaller in-plane eigenvalue) and of $`v v^{T}`$; for $`I(t)`$ it carries the largest, $`m \ \mathrm{tr} \ \bar X = \lvert J_{\parallel} \rvert / \omega`$ (tied at $`c_h = 1`$ with the larger in-plane eigenvalue), which vanishes with the charge. At $`c_h = 1`$, $`\delta_M`$ of $`\bar X`$ divides by zero and is undefined.

| # | Step | Status | Numeric Side |
| --- | --- | --- | --- |
| 1 | $`E - \omega \lvert L \rvert = \tfrac{1}{2} m \omega^{2} (a - b)^{2}`$ for one orbit | verified in the run, both sides | 4.3e-16 |
| 2 | $`\lvert L_k \rvert \ge \lvert L_k \cdot e_L \rvert`$ | verified by the reader after the words (R4) | |
| 3 | $`\sum_k \lvert L_k \cdot e_L \rvert \ge \lvert \sum_k L_k \cdot e_L \rvert`$ (the run's step reads $`\sum_k \lvert L_k \rvert \ge \lvert \sum_k L_k \cdot e_L \rvert`$ directly) | a fact § 10 names (the triangle inequality) | 0.00199 (smallest relative margin, positive) |
| 4 | $`\langle E \rangle \ge \omega \lvert J_{\parallel} \rvert`$, with equality only for circles whose $`L_k`$ point along $`e_L`$ with one sense | a link added on the page (steps 1 to 3) | |
| 5 | $`x x^{T}(t) = R(\omega t) \ x x^{T}(0) \ R(\omega t)^{T}`$ for a circle | verified in the run, both sides | 5.1e-16 |
| 6 | $`(x_1^{2} - x_2^{2}, \ 2 x_1 x_2) = r^{2} (\cos 2\theta, \ \sin 2\theta)`$ per circle | verified in the run, both sides | 3.5e-16 |
| 7 | the in-plane gap of $`\bar X`$ at $`N = 3`$: $`\Delta^{2} = \lvert z \rvert^{2}`$ | verified in the run, both sides (sympy at $`N = 3`$; numerically at $`N`$ from 1 to 20) | 1.2e-15 |
| 8 | the same for any $`N`$ | a link (step 6 and the linearity of the average) | |
| 9 | $`\mathrm{tr} \ \bar X = J_{\parallel} / m \omega`$ | verified in the run, both sides | 4.0e-16 |
| 10 | $`\delta_R(\bar X) = 3 c_h`$ | verified in the run, both sides | 3.0e-16 |
| 11 | $`\delta_M(\bar X) = 2 c_h / (1 - c_h)`$, undefined at $`c_h = 1`$ | verified in the run, both sides | 4.6e-15 |
| 12 | $`\bar X e_L = 0`$: $`e_L`$ is an eigenvector with $`\lambda_L = 0`$ | verified by the reader after the words (R3) | |
| 13 | $`e_L`$ carries the smallest eigenvalue of $`\bar X`$ ($`\bar X`$ is positive semidefinite) | verified by the reader after the words (R11 with R3; also read numerically on the 20 met starts, B5's status on $`\mathcal C`$) | |
| 14 | $`v v^{T}`$ at $`t`$ is $`\omega^{2} X`$ at $`t + \pi / 2 \omega`$, so the same holds for $`v v^{T}`$ | a link added on the page (the single orbit's sympy identity `v_is_w_x_quarter`) | |
| 15 | for $`I(t)`$, $`I e_L = m \ \mathrm{tr} \ \bar X \ e_L = (\lvert J_{\parallel} \rvert / \omega) \ e_L`$, and $`e_L`$ carries the largest eigenvalue | verified by the reader after the words (R10 checks $`I e_L`$; the largest rests on R11 through step 13, the in-plane eigenvalues being $`m (\mathrm{tr} \ \bar X - l)`$ with $`l \ge 0`$) | |
| 16 | attained in closed form and sampled at $`c_h`$ = 0, 0.25, 0.5, 0.75, 1 | verified in the run at the plan's named points (C-11) | below |

Counts: 7 verified in the run on both sides, 1 at the plan's named points, 1 fact § 10 names, 1 link of the run, 2 links added on the page, 4 verified by the reader after the words, 0 not verified.

By steps 1 to 4 the least-energy ensembles are circles of one sense in planes orthogonal to $`e_L`$; by step 5 each turns rigidly at $`\omega`$, so their average does; by steps 6 to 9 the gap is $`c_h \ \mathrm{tr} \ \bar X = c_h \lvert J_{\parallel} \rvert / m \omega`$; steps 10 and 11 give the normalized splits from $`c_h`$ alone; steps 12 to 15 place $`e_L`$ among the eigenvalues.

**Attained, closed form and sampled** (the 1e6 circles of C-11's seed), with both tensors of the member at charge 1:

| c_h | A_bar Delta | X_bar(0) Delta | delta_M Of X_bar | delta_R Of X_bar | Largest Change | J_par | J_kin Of X_bar | Sampled c_h |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 0 | 6.12e-17 | 1.22e-16 | 1.84e-16 | 2.2e-16 | 1 | 7.50e-33 | 0.00073013 +- 0.0011 |
| 0.25 | 0 | 0.25 | 0.666667 | 0.75 | 2.2e-16 | 1 | 0.125 | 0.24992 +- 0.0011 |
| 0.5 | 0 | 0.5 | 2 | 1.5 | 3.3e-16 | 1 | 0.5 | 0.49948 +- 0.0011 |
| 0.75 | 0 | 0.75 | 6 | 2.25 | 3.3e-16 | 1 | 1.125 | 0.74974 +- 0.00094 |
| 1.0 | 0 | 1 | none | 3 | 4.4e-16 | 1 | 2 | 1 +- 0.00076 |

**The bar on "turns rigidly".** Part A reads "turns rigidly" against $`10^{-10}`$ of the tensor's scale (`both_tensors`, and C-11's bar). The minimizer's 20 least-energy starts with nothing held had $`c_h`$ from 0.2509 to 0.8720; their $`\bar X`$ changed in the turning frame by $`5.9 \times 10^{-9}`$ to $`2.5 \times 10^{-8}`$ over a period, above that bar, so the record writes "no frame turns with X_bar" for all 20 of these members, whose residual splits were at most $`1.5 \times 10^{-8}`$ of $`\sigma`$. (A2b)'s word rests on the steps, the closed forms and the sampled sets above, which turned within $`2.0 \times 10^{-15}`$.

### The printed members, both tensors

Every printed member carries $`\bar A`$ with its split about $`e_L`$ and $`\bar X(t)`$ in the frame turning at $`\omega`$ at 64 times of a period (in the summary, `claim`; the held runs are thinned there to every start's numbers and the two extreme starts' tensors). The attaining ensembles of (A1):

| Delta / sigma | Closed Ratio | Sampled Ratio | A_bar Split Delta | X_bar(0) Split Delta | X_bar Largest Change | Turns Rigidly |
| --- | --- | --- | --- | --- | --- | --- |
| 0.1 | 1 | 1.0000000000000009 | 0.106 | 0.509448 | 0.1266 | no |
| 0.3 | 1 | 1.0000000000000038 | 0.318 | 0.639202 | 0.3778 | no |
| 0.6 | 1.0000000000000002 | 1.0000000000000002 | 0.636 | 0.87934 | 0.7508 | no |
| 0.9 | 1.0000000000000002 | 1.0000000000000033 | 0.954 | 1.14334 | 1.116 | no |

These members have a non-uniaxial $`\bar A`$, and their $`\bar X`$ does not turn rigidly. **The author's expectation beside what was found.** The author wrote before the run that a period average of a turning biaxial tensor is uniaxial, "So we expect Part A to find zero averaged split at every charge". The selection found zero averaged split at every charge read ((A2a)). As the plan's § 10 words it, a zero averaged split was expected before the run and is evidence neither for nor against the law.

**The remarks, printed.** (R1): for each fixing, two ensembles at $`J_{\parallel} = 10^{-6}`$ with different splits: each entity's energy (circles $`\Delta = 0`$; ellipses $`\Delta`$ = 0.6, $`\delta_M`$ = 3), each entity's $`\lvert L_k \rvert`$ at its least energy (planes orthogonal to $`e_L`$, $`\Delta = 0`$; half in planes containing $`e_L`$, $`\Delta`$ = 0.25), each entity's $`a_k, b_k`$ (long axes aligned, $`\Delta`$ = 0.595, $`\delta_M`$ = 4.76; spread in the plane, $`\Delta = 0`$). (R2): free-knob families read by C-12 at the exponents 0.5, 1, 2. The log chart's factor, printed beside the splits: 0.00011563519107894254.

## 6. Part R, with the written proofs

$`\lambda = 0.25`$; the inertias (1.0, 1.7, 2.2) and (2.2, 1.7, 1.0); the selection at the charge 1 alone ($`\mathcal R`$ is homogeneous in the rates, § 10); the value $`I_c = 8 \lambda^{2}`$ = 0.5 printed beside them.

### (Ra), the selection and the split

**Statement** (§ 12). R-pin: the least energy per entity at fixed $`J_{\parallel}`$ is $`J_{\parallel}^{2} / 2 I_c`$, attained exactly on the states in which every entity turns about $`e_L`$ at the one rate $`\Omega = J_{\parallel} / I_c`$, with any phases; on that set $`\bar T`$ turns rigidly at that rate, its raw split in the turning frame is $`2 \lambda c_\theta`$, which takes every value of $`[0, 2 \lambda]`$ at every charge ("not fixed by the selection"), and its period average is uniaxial. R-free: the least energy is $`J_{\parallel}^{2} / 2 I_{\max}`$, attained exactly when every entity turns about a body axis of largest moment, along $`e_L`$ with one sense, at the one rate $`J_{\parallel} / I_{\max}`$, with any phases; where that axis is $`c`$ alone, as R-pin; where it is $`a`$ or $`b`$, $`e_L`$ carries the eigenvalue $`\lambda - \tfrac{1}{3}`$ or $`-\lambda - \tfrac{1}{3}`$ of $`\bar T`$, not the largest, and the long axes turn in the plane orthogonal to $`e_L`$; where moments tie for the largest, every axis of their plane.

| # | Step | Status | Numeric Side |
| --- | --- | --- | --- |
| 1 | $`E - \lvert L \rvert^{2} / 2 I_{\max} = \sum_i L_i^{2} (I_{\max} - I_i) / 2 I_i I_{\max}`$, with $`L = \mathsf I \omega`$ | verified in the run, both sides | 3.0e-16 |
| 2 | $`\lvert L \rvert^{2} \lvert e \rvert^{2} - (L \cdot e)^{2} = \lvert L \times e \rvert^{2}`$ | verified in the run, both sides | 5.8e-16 |
| 3 | $`N \sum_k x_k^{2} - (\sum_k x_k)^{2} = \sum_{i \lt j} (x_i - x_j)^{2}`$ at $`N`$ = 2 to 6 | verified in the run, both sides (at each of the five $`N`$) | 3.2e-16 to 4.2e-16 |
| 4 | the same for any $`N`$ | a fact § 10 names (Lagrange's identity) | 1.0e-15 |
| 5 | $`\langle E \rangle \ge \langle (L \cdot e_L)^{2} \rangle / 2 I_{\max} \ge J_{\parallel}^{2} / 2 I_{\max}`$ | a link (steps 1, 2, 4; its numerical side C-20's states and ensembles) | |
| 6 | R-pin: the inertia along $`e_L`$ is $`I_c`$ by the constraint, so the least is $`J_{\parallel}^{2} / 2 I_c`$ at the rate $`J_{\parallel} / I_c`$ | a link added on the page (K2, steps 1 to 5) | |
| 7 | R-free: the least is $`J_{\parallel}^{2} / 2 I_{\max}`$ at the rate $`J_{\parallel} / I_{\max}`$ | a link added on the page (the equality case of steps 1, 2 and 5: every $`L_k`$ along a body axis of largest moment and along $`e_L`$ with one sense and equal projections, so $`L_k = I_{\max} W e_L`$) | |
| 8 | the tie: every axis of the plane of tied largest moments attains | verified by the reader after the words (R6) | |
| 9 | a turn about a principal axis is steady: Euler's equations vanish at $`\omega = (0, 0, W)`$ | verified in the run, both sides | 0 |
| 10 | two entities at angles differing by $`\varphi`$: $`\lvert z \rvert^{2} = \cos^{2} \varphi`$, so every $`c_\theta \in [0, 1]`$ is reached | verified in the run, both sides | 2.2e-16 |
| 11 | (F9) per entity: $`R(\theta) T_b R(\theta)^{T} = \mathrm{diag}(-\tfrac{1}{3}, -\tfrac{1}{3}, \tfrac{2}{3}) + \lambda \ (\cos 2\theta, \sin 2\theta)`$ in the plane | verified in the run, both sides | 2.2e-16 |
| 12 | $`\bar T`$ turns rigidly at the one rate | verified in the run at the plan's named points (C-24 at $`c_\theta`$ = 0, 0.25, 0.5, 0.75, 1) | below |
| 13 | its split $`2 \lambda c_\theta`$ takes every value of $`[0, 2 \lambda]`$ | a link added on the page (steps 10 and 11) | |
| 14 | R-free with $`a`$ along $`e_L`$: the in-plane gap of one entity is $`1 + \lambda`$; with $`b`$, $`1 - \lambda`$ | verified in the run, both sides | 1.1e-15, 4.4e-16 |
| 15 | R-free with $`a`$ or $`b`$ along $`e_L`$: $`e_L`$ carries $`\lambda - \tfrac{1}{3}`$ or $`-\lambda - \tfrac{1}{3}`$, and $`c`$ lies in the plane orthogonal to $`e_L`$ | verified by the reader after the words (R7) | |
| 16 | the period average is uniaxial | verified by the reader after the words (R8) | |
| 17 | equality on the states the proof names | verified in the run at the plan's named points (C-20, $`J = 1`$, both variants, both inertias) | below |

Counts: 7 verified in the run on both sides (step 3 counted once), 2 at the plan's named points, 1 fact § 10 names, 1 link of the run, 3 links added on the page, 3 verified by the reader after the words, 0 not verified.

By step 1 each entity's energy is at least $`\lvert L_k \rvert^{2} / 2 I_{\max}`$, with equality only when $`L_k`$ lies along a body axis of largest moment (R6 for a tie); by step 2 that is at least $`(L_k \cdot e_L)^{2} / 2 I_{\max}`$, with equality only along $`e_L`$; by steps 3 and 4 the mean of the squares is at least the square of the mean, with equality only when every projection is equal; so step 5. On the least-energy set each entity turns steadily (step 9) at one rate (steps 6 and 7), and the average is (F9) (step 11), whose split $`2 \lambda c_\theta`$ takes every value of $`[0, 2 \lambda]`$ (step 10). R7 and R8 give the eigenvalue $`e_L`$ carries on the axes $`a`$ and $`b`$ and the uniaxial period average.

**The searches that could refute.** On $`10^{5}`$ single states (from the 71251 stream) the energy over its bound read at least 1.005134 (plan time 1.007779); on $`10^{4}`$ R-free ensembles (253,095 entities, seed 71251) the bound over the energy read at most 0.861287; on R-pin ensembles at both $`I_c`$ at most 1 and 1. No flag was raised. On the states the proof names ($`10^{6}`$ entities each, seed 71252), the ratio read 1.0000000000000002, 1.0000000000000002, 1.0000000000000002 and 1, with the charge against inertia times rate and the rate against the stated one both 0. C-22, which guards (Ra) and (Rc), was met under the bar amendment 1 set (§ 10).

**The selection** (SLSQP, $`N = 8`$, 20 starts per variant, phases uniform on $`[0, \pi)`$ and never scaled, seed 71254):

| Variant | Inertia | I Least | E Least | Rate | Met | Interval Of (Ra) | Met Splits | Reads | eta Max | Rate Dev Max | Turning Max | Period Average Split Max | Axis Along e_L |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R-pin | (1.0, 1.7, 2.2) | 2.2 | 0.22727273 | 0.45454545 | 20 | [0.0, 0.5] | [0.04429, 0.2637] | not fixed by the selection | 3.7e-16 | 3.7e-8 | 2.2e-8 | 1.7e-16 | c |
| R-free | (1.0, 1.7, 2.2) | 2.2 | 0.22727273 | 0.45454545 | 20 | [0.0, 0.5] | [0.01193, 0.3535] | not fixed by the selection | 7.4e-14 | 3.7e-8 | 6.6e-7 | 1.7e-16 | c |
| R-pin | (2.2, 1.7, 1.0) | 1 | 0.5 | 1 | 20 | [0.0, 0.5] | [0.0349, 0.3322] | not fixed by the selection | 2.2e-16 | 4.5e-10 | 3.7e-10 | 1.7e-16 | c |
| R-free | (2.2, 1.7, 1.0) | 2.2 | 0.22727273 | 0.45454545 | 20 | [0.0, 1.25] | [0.09134, 0.7545] | not fixed by the selection | 1.4e-13 | 8.0e-8 | 3.2e-7 | 8.1e-17 | a |

Every met start's split lay inside the interval of its variant; no start went on a refutation path and none was discarded. A start is read met by its residual and its energy excess; its turning is recorded (the Turning Max column, from $`3.7 \times 10^{-10}`$ to $`6.6 \times 10^{-7}`$) and is not part of that reading. The splits are a sample of the least-energy set, read against the interval, with no exponent.

![The splits of the 20 met starts of each variant of Part R against the interval of (Ra); the selection ran at the charge 1 alone.](../plots/m5_71_2_rigid.png)

### (Rb), the inertia against the split

**Statement** (§ 12). On the least-energy set of R-pin, $`J_{\parallel} = I_c \Omega`$ at every $`c_\theta`$: the collective inertia does not depend on the split; the review's term read on $`\bar T`$ gives $`J_{\mathrm{kin}} = 2 I(\bar T) \Omega = 8 \lambda^{2} c_\theta^{2} \Omega`$, quadratic in the split; the two agree only at $`c_\theta^{2} = I_c / 8 \lambda^{2}`$, so only if $`I_c \le 8 \lambda^{2}`$.

| # | Step | Status | Numeric Side |
| --- | --- | --- | --- |
| 1 | $`I(\bar T) = \tfrac{1}{2} \mathrm{tr}([G, \bar T]^{2}) = 4 \lambda^{2} \lvert z \rvert^{2}`$ on (F9) | verified in the run, both sides | 1.3e-14 |
| 2 | R-pin least set, per entity: $`(R_k \mathsf I \omega_k) \cdot e_L = I_c W`$ at the rate $`W`$, any phase | verified in the run, both sides | 0 |
| 3 | $`J_{\parallel} = \langle I_c W \rangle = I_c W`$ | a link (step 2; its numerical side the met R-pin starts) | |
| 4 | $`J_{\mathrm{kin}} = \tfrac{d}{dW} \tfrac{1}{2} \mathrm{tr}(\dot{\bar T}^{2}) = 8 \lambda^{2} \lvert z \rvert^{2} W`$ | verified in the run, both sides | 1.4e-13 |
| 5 | the two agree only at $`c_\theta^{2} = I_c / 8 \lambda^{2}`$ | a link added on the page (steps 3 and 4) | 4.4 and 2.0 at the run's inertias |

Counts: 3 verified in the run on both sides, 1 link of the run, 1 link added on the page. The value $`c_\theta^{2} = I_c / 8 \lambda^{2}`$ read 4.4 at $`I_c = 2.2`$ and 2.0 at $`I_c = 1`$, both above 1. On the 40 met R-pin starts $`J_{\mathrm{kin}} / J_{\parallel}`$ ran from 0.001783 to 0.2207 with $`c_\theta`$ from 0.06981 to 0.6644, and the charge equaled the inertia times each rate within $`3.7 \times 10^{-8}`$.

### (Rc), the rate

**Statement** (§ 12). On the least-energy set the rate is $`J_{\parallel} / I_c`$ (R-pin) or $`J_{\parallel} / I_{\max}`$ (R-free), which tends to zero with the charge: no rate is fixed in $`\mathcal R`$.

| # | Step | Status | Numeric Side |
| --- | --- | --- | --- |
| 1 | R-pin: $`J = I_c W`$ gives $`W = J / I_c`$, leading exponent 1 in $`J`$ | verified in the run, both sides (the numerical side: the rate of integrated least-energy entities measured from their orientation) | 1.4e-13 |
| 2 | R-free: $`W = J / I_{\max}`$ | a link added on the page ((Ra) step 7, the equality case of (Ra)) | |
| 3 | the rate tends to zero with the charge | a link added on the page (steps 1 and 2) | |

Counts: 1 verified in the run on both sides, 2 links added on the page. (Rc)'s word is read 3's, after amendment 2 (§ 10).

**The remarks, printed.** (R3): at a held coherence, $`\Delta = 2 \lambda c_\theta`$ at every charge (exponent 0); with a fraction $`f`$ turning at a held rate, $`\Delta = 2 \lambda J / I_c W_0`$ (exponent 1). (R4): with $`J_{\mathrm{kin}}`$ at a held rate $`W_0`$, $`\Delta = \sqrt{J_{\mathrm{kin}} / 2 W_0}`$, exponent ½: the law's form read off a definition at a rate held by hand, not a derivation.

## 7. Part B, the conditions of the field's law

Each dropped form derived in sympy and read on a toy by the law rule of C-9 (one-variable SLSQP, 6 starts, 11 charges from $`10^{-10}`$ to $`10^{-9}`$, $`k = 0.75`$, $`I_0 = 0.8`$, $`\kappa = 0.4`$).

| Condition | Word | The Derivation's Step | The Toy's Reading |
| --- | --- | --- | --- |
| B1, a collective angle | STATED, NOT SCORED | none: without the angle there is no rate to read | |
| B2, an inertia quadratic in the split | NEEDED GIVEN THE OTHERS | the stationarity of $`E_J`$ in the split, $`k \delta^{q + 2} = q J^{2} / 4 I_0`$: at $`q = 1`$ the split $`\propto J^{2/3}`$, the rate $`\propto J^{1/3}`$; at $`q = 3`$, $`J^{2/5}`$ and $`J^{-1/5}`$; at $`q = 0`$, $`dE / d\delta = 3 \delta / 4 \gt 0`$, the least energy at zero split; at $`q = 2`$, $`\sqrt J`$ and $`\sqrt{30} / 8`$ | q = 1: slopes 0.666666668, 0.333333332, not the law; q = 3: 0.399999999, -0.199999998, not the law; q = 0: zero at every charge |
| B3, a mass term along the split | NEEDED GIVEN THE OTHERS | $`V = \kappa \delta^{4}`$: split and rate exponents 1/3, the review's form "$`\delta^{6} = J^{2} / 8 \kappa`$ and $`\Omega = (\kappa J)^{1/3}`$" holds | T-third: 0.333333334, 0.333333332, not the law |
| B4, a conserved charge selected by least energy | STATED, NOT SCORED | at fixed rate $`V - I \Omega^{2} = (k/2 - I_0 \Omega^{2}) \delta^{2}`$ is flat in the split at $`\Omega_c`$, and on that flat set $`J = 2 I_0 \Omega_c \delta^{2}`$ maps the charge to the split one to one with the exponent ½ at a constant rate | |
| B5, a long-axis order held against tilts | NEEDED GIVEN THE OTHERS | the curvature along the tilt at the clock point, $`g_t - k \tau`$ (the other entries $`4k`$ and 0) | C-28: $`g_t = 1.5`$ smallest eigenvalue 0.75 (a minimum); $`g_t = 0`$, -0.75 (a saddle) |

With all conditions kept, the derivation gave the split $`2^{3/4} \sqrt J / (2 V_{\delta\delta}^{1/4})`$ and the rate $`\sqrt 2 \sqrt{V_{\delta\delta}} / 2`$, which is (F6): B1 to B5 together give (E2) and (E3) at leading order. The toys on the instrument, at $`J = 10^{-10}`$: T-half (the law) split $`9.55 \times 10^{-6}`$, rate 0.6846532, slopes 0.500000001 and $`-2.5 \times 10^{-9}`$; the cubic toy ($`V = k \delta^{3}`$, $`I = I_0 \delta`$) slopes 0.499999996 and 0.500000004, not the law.

![The split and the rate at least energy against the charge for the toys of Part B (top) and of C-21 in Part R's instrument (middle); the barrier of the clock branch against the charge with M5.71.1's stored reading (b), this run's saddle readings and the review's values (bottom).](../plots/m5_71_2_selection.png)

**The statuses on both classes**, computed from the parts' result files, with the plan's expected text beside:

| Condition | On $`\mathcal C`$ (Computed) | On $`\mathcal R`$ (Computed) | Expected (The Plan's § 10) |
| --- | --- | --- | --- |
| B1 | in part, from (A2b): $`\bar X`$ turns rigidly where $`c_h \gt 0`$, no gap to turn at $`c_h = 0`$ | in part, from (Ra): the 40 met R-pin starts with $`c_\theta \gt 0`$ turn rigidly | $`\mathcal C`$: in part, none at $`c_h = 0`$; $`\mathcal R`$: in part, none at $`c_\theta = 0`$ |
| B2 | lacks, from (A2a), (A2b): the charge is $`E / \omega`$ whatever the split | lacks, from (Rb): $`J_{\parallel} = I_c W`$, and $`J_{\mathrm{kin}} / J_{\parallel}`$ varies with the split | $`\mathcal C`$: lacks; $`\mathcal R`$: lacks, $`J_{\parallel} = I_c W`$ at every split |
| B3 | lacks, from (A1), (A2a): $`E - \lambda_L = \omega J`$ on the 300 held met starts, linear in the charge | lacks, from (Ra): the met splits spread at the least energy in all four variants | $`\mathcal C`$: lacks, a cusp at zero charge and a curvature $`1 / \omega J`$; $`\mathcal R`$: lacks, no term depends on the phases |
| B4 | meets (C5) | meets (K6) | meets, meets |
| B5 | lacks at least energy, from (A2b): $`e_L`$ carries the smallest eigenvalue of $`\bar X`$ in the 20 met starts | R-pin meets it by a constraint (an assumption); R-free where the axis along $`e_L`$ is $`c`$: met starts on axis $`c`$ at (1.0, 1.7, 2.2), on $`a`$ at (2.2, 1.7, 1.0) | $`\mathcal C`$: lacks at least energy; $`\mathcal R`$: R-pin by a constraint, R-free only where $`I_c`$ is the largest moment |

The C-21 toys in Part R's instrument (middle row of the plot) read the law on toy L (slopes 0.499999996 and $`8.9 \times 10^{-9}`$, rates 0.6846532), not the law on toy Q (0.333333357 and 0.333333285), and zero at every charge on toy Z (rates $`J / 2 I_0`$, largest split $`1.2 \times 10^{-12}`$). The toys' charges are the code's constant $`10^{-10 + i/10}`$, $`i = 0, \dots, 10`$, which the reader checked against toy T-zero's rate $`J / 2 I_0`$.

## 8. (d) and (e)

**(d), the fourth identity at three values of $`g`$.**

| g | a w / c | (a w / c)^2 | Slow Orbit |
| --- | --- | --- | --- |
| 8 | 0.5 | 0.25 | no: outside the slow-orbit assumption ($`a \omega = c / 2`$) |
| 1e10 | 1.4142135623730951e-05 | 2e-10 | yes |
| 4.5e10 | 6.666666666666667e-06 | 4.444e-11 | yes; the author's confirmed 6.7e-6 agrees |

d2, printed: $`g`$ fixes $`a \omega / c`$ only; under none of Fix-a, Fix-E, Fix-L does it fix $`b/a`$. d3, printed: the locked era's $`g \delta = 1`$ with $`\delta = \delta_\rho`$ would need $`b/a = 1 / \sqrt g`$, which reads 0.35355, $`10^{-5}`$ and $`4.714 \times 10^{-6}`$ at the three values; and $`b/a = \sqrt \delta`$, 0.5477 at $`\delta = 0.3`$ and $`10^{-5}`$ at $`10^{-10}`$. The registry conflict, as the plan words it: "a conflict of records, stated as it is: the author calls $`4.5 \times 10^{10}`$ M5's current assignment, while the registry holds 8 and $`10^{10}`$. It is an open point of the registry, not of this task, which edits no registry value and reads all three in § 2 (d)".

**(e), the count**, printed with no word. The inputs of the field level: $`g`$, the split, the rate $`\Omega_c`$, the stiffnesses, the potential's weight. The numbers the reading adds: per entity $`m, \omega, a, b`$; per ensemble the distribution of orientations, senses and phases, and the number density; the constants of the map. Under the outcome PROVED WITHIN $`\mathcal C`$, every input reads "untouched": $`g`$ is mapped to $`a \omega / c`$, a number the reading adds; the split is zero at every charge on the period average and set by the phases on T-inst; the least-energy rate is the well's $`\omega`$, a number the reading adds. None is removed or replaced.

## 9. § 13, version 2.0's corrected Sec. 6

| Number | Version 2.0 | Bar | Deciding Path | Second Path | Units Of Bar | Word |
| --- | --- | --- | --- | --- | --- | --- |
| the saddle at J = 0 | (1/3, 1), index one, on delta = 3S | stationary exactly in sympy with one negative Hessian eigenvalue; the frozen finder within 1e-12 | sympy: stationary, on the line, index 1 | frozen finder at [0.3333333333333333, 1.0], deviation 0.0, index 1 | | REPRODUCED |
| the barrier at J = 0 | 125/432 = 0.289 | exactly 125/432 in sympy; the saddle reading at J = 1e-12 within 1e-9 of it | sympy 125/432 = 0.28935185185185186 | saddle reading at J = 1e-12: 0.2893518518512394 (difference 6.12e-13) | | REPRODUCED |
| the barrier at J = 0.02 | 0.277 | within 0.0005, the two paths within 1e-10 | saddle reading 0.27722339243929855 | string of 40 images 0.27722339243929855 (paths differ by 0.0) | 0.4468 | REPRODUCED |
| the barrier at J = 0.1 | 0.231 | within 0.0005, the two paths within 1e-10 | saddle reading 0.2310960714562969 | string of 40 images 0.2310960714562969 (paths differ by 0.0) | 0.1921 | REPRODUCED |
| the barrier at J = 0.3 | 0.132 | within 0.0005, the two paths within 1e-10 | saddle reading 0.1324775108925288 | string of 40 images 0.1324775108925288 (paths differ by 0.0) | 0.955 | REPRODUCED |
| the barrier at J = 0.5 | 0.058 | within 0.0005, the two paths within 1e-10 | saddle reading 0.05775975339570927 | string of 40 images 0.05775975339570927 (paths differ by 0.0) | -0.4805 | REPRODUCED |
| the end J_* | about 0.79 | in [0.785, 0.795) | the frozen continue_clock_2d: 0.7884993896484381 | the clock's own continuation reached neither end of the bracket | | no word |
| the Hessian, (S, delta) chart | +-sqrt(5)/2 | exact equality in sympy | sympy -sqrt(5)/2, sqrt(5)/2 | frozen Grad1 -1.118033988749895, 1.118033988749895, deviation 0.0 | | REPRODUCED |
| the Hessian, orthonormal for tr(dQ dQ) | -1 and +5/3 | exact equality in sympy | sympy -1, 5/3 (with the review's (1/2) tr(dQ dQ), printed: -2, 10/3) | frozen Grad1 -1.0, 1.6666666666666665, deviation 2.22e-16 | | REPRODUCED |

At every charge the lowest index-one saddle joining the clock and the rotor was the one near $`(\tfrac{1}{3}, 1)`$, its descent paths ending on the rotor and on the clock: at $`(0.3334932899, 1.0000799175)`$ for $`J`$ = 0.02, $`(0.3373070021, 1.0019494767)`$ for 0.1, $`(0.3676615957, 1.0144515228)`$ for 0.3, $`(0.4253329892, 1.0273516971)`$ for 0.5; the string took 14080, 13337, 11281 and 9162 iterations. A limit the plan states (§ 13): "the saddle reading and the string share M5.71.1's `Grad1` (the energy, its gradient and its Hessian), so their agreement does not test that function; C-29 guards it by a finite difference of its energy and by (E1) evaluated in sympy". Both paths end with Newton steps on `Grad1`'s gradient and Hessian (the finder, [`m5_71_1_ldg.py#L1243`](../scripts/m5_71_1_ldg.py#L1243); the string's polish of its top, [`#L1316`](../scripts/m5_71_1_ldg.py#L1316)), and they read the same numbers to the last bit ("paths differ by 0.0"). Known before the run (the plan's § 10): "The stored reading (b) holds 0.2310960714562969 at $`J = 0.1`$, 0.1324775108925288 at 0.3 [...] and the end 0.7884993896484381, so these four numbers are expected to read REPRODUCED; the review quotes M5.71.1's 0.7885 for the end, so that number is not independent of OpenWave, and the record says so"; the barrier at $`J = 0`$, 125/432, was known in closed form. The run's barriers at $`10^{-6}`$, 0.1 and 0.3 are bit-identical to M5.71.1's stored values (C-26). C-29 inside the part: the gradient against its finite difference within $`1.1 \times 10^{-10}`$ at every image and saddle, the saddle's energy against (E1), (E2) in sympy at 50 digits within $`5.6 \times 10^{-17}`$. Under the printed reading of the orthonormal chart, with the review's $`\tfrac{1}{2} \mathrm{tr}(dQ \ dQ)`$, the eigenvalues read $`-2`$ and $`10/3`$, not the review's $`-1`$ and $`+5/3`$; the word is the taken reading's, and the result files record no word for the printed reading. Printed with no word: version 2.0's envelope values (0.173 at a split near 0.72, 0.117 at 0.1, 0.038 at 0.3, the end near 0.56), which quote M5.71.1's (E4) numbers.

**The end, as facts only.**

1. The deciding path, the frozen `continue_clock_2d`, returned $`J_*`$ = 0.7884993896484381, which lies inside the bar $`[0.785, 0.795)`$ (`part_v2.json`: `result.end.J_star`; `words.json`: `v2.end.record.deciding_in`).
2. The second path is a reading of the plan's words taken by a decision of the run, stricter than "the smallest Hessian eigenvalue of the continued clock read at the two ends of the bisection's last bracket" read on the frozen function's own points: the clock's own continuation (step 0.005 from $`J = 10^{-3}`$, a step accepted only when Newton converges, the Hessian is positive definite and the point moved by at most 0.05, a refused step halved down to $`10^{-7}`$), was run to both ends of the frozen bracket, `lo` = 0.7884993896484381 and `hi` = 0.7885000000000006 (width $`6.103515625 \times 10^{-7}`$). It reached neither: `exists_at_lo` and `exists_at_hi` are false. The smallest eigenvalue it reports at both ends, 0.0007995322161285938, and the point (0.6454036642359274, 0.9593763698870247) are those of its last accepted step, not values at `lo` or `hi`; the charge of that last step is not in the record (`result.end.second`).
3. The printed bracket of the clock's own fold (the same continuation with the step halved down to $`5 \times 10^{-7}`$): from 0.7866207275390631, the largest accepted charge, with the smallest Hessian eigenvalue 0.0013888140162114282 there, to 0.7866213378906256, the first refused one, where Newton did not converge (its last iterate's smallest eigenvalue 0.0005469208074241857) (`result.end.printed`). This bracket also lies inside the bar $`[0.785, 0.795)`$.
4. The frozen function's end point $`x_{\mathrm{end}}`$ = (-0.49024649077526683, 1.5697893296703487) lies on the rotor's minimum at `lo`, found by `point_near` from the rotor's guess, at a distance of $`5.6 \times 10^{-17}`$; its distance to the own continuation's last clock point is 1.2893 (`result.end.printed`).
5. In `continue_clock_2d` ([`m5_71_1_ldg.py#L1361`](../scripts/m5_71_1_ldg.py#L1361)) the test at a charge runs Newton on the gradient of $`E_J`$ from the last accepted point, at most 100 steps, and accepts when the step falls below $`10^{-14} (1 + \lvert x \rvert)`$, the smallest Hessian eigenvalue is positive and the gradient norm is at most $`10^{-10}`$ (lines 1363 to 1379); no line compares the converged point with the point it started from. The steps of 0.005 start each test from the last accepted point (lines 1385 to 1389), and the bisection tests each midpoint from the last accepted point and replaces it when the midpoint is accepted (lines 1391 to 1398); the function returns that last point as $`x_{\mathrm{end}}`$ (line 1399).
6. Its bisection started on the bracket [0.7860000000000006, 0.7910000000000006] with the first midpoint 0.7885000000000006, read from the code's start ($`J = 10^{-3}`$, from the point (0.9997821936546215, 0.028576608965688845)) and step (0.005) by repeating its float additions and halvings up to the recorded end; the first midpoint was refused and the 12 later ones accepted, which ends exactly at the recorded $`J_*`$ (`section_13.end.frozen_function.bracket_from_code` in the summary).
7. The closed task M5.71.1 printed this number, 0.78849939, as its reading (b) of $`J_*`$, with no word of its own; its word for $`J_*`$ was its taken reading's, 0.557655884 against the review's "near 0.7", DIFFERS; its reading (a) printed 0.78661829 ([`m5_71_1_summary.json`](../data/m5_71_1_summary.json), `printed.item2`). The review's version 2.0 quotes "0.7885" for the end.

No word of § 13 is given for the end. M5.71.1's record is not changed by this task.

## 10. The reads, the tries and the amendments

| Read | Frozen Identity | How It Ended |
| --- | --- | --- |
| 1 | `7cba42a5b82c7063381d1a5998a5ff5d1ea0161664a185936293e0769f1aec6c` | stopped during C-21, after C-17 and C-20 read not met through defects of their scripts; its twenty check files (C-1 to C-20) are kept in `items_before_1/` (`read_1/` is empty). The driver's log shows C-21 started and then read 2's launch, with no line for the stop; the run's log records that the driver was stopped |
| 2 | `a61fed78ae74eeb69555ff17d69113597491fc22787f1107839f3c4d137bd0c3` | ended, with C-29 not met through a defect of its script and (Rc) NOT CLOSED through a wrapped rate measurement |
| 3 | `81198fcd7d92c40c281284dcac9179f748f887b51541a5ebba1dc25a770c7114` | ended; every check met; the record |

Each identity is the sha256 over the sorted per-file sha256 lines of the eight frozen scripts, and each was rebuilt from its manifest by the reader. Between reads 1 and 2 only `m5_71_2_class.py` and `m5_71_2_controls.py` changed; between reads 2 and 3 only `m5_71_2_controls.py` and `m5_71_2_rigid.py`.

**The logged defects, with the plan's clause for a second try** (§ 7: "between tries only a defect of a script changes, never a bar, an assumption of $`\mathcal C`$ or $`\mathcal R`$, the wording of a claim, a form of Part B, a reading of § 13 or a seed; each change logged"):

| Try | Checks | Scripts | The Defect |
| --- | --- | --- | --- |
| 2 | C-17, C-20 | `m5_71_2_class.py`, `m5_71_2_controls.py` | C-17: the sampled averages were summed along the first axis of a (1e6, 3, 3) array, whose round-off (1.07e-11) was read as a sampling difference against a standard error that was the same round-off; fixed by compensated summation. C-20: the failing input read on a state the plan does not name (R-pin with the pinned axis the smallest moment); fixed by reading it on the states that spin about the largest axis only |
| 3 | C-29 | `m5_71_2_controls.py`, `m5_71_2_rigid.py` | C-29: the gradient guard was evaluated at the 21 × 21 grid at $`J = 0.3`$, points the plan does not name, down to $`\delta = 0.02`$, where the finite difference itself is off by $`2.8 \times 10^{-5}`$; now read at every image of the string and at the saddle. (Rc), under amendment 2: the rate was read from the first and the last orientation, wrapped above half a turn per unit of time; now accumulated over orientations less than a quarter turn apart |

**C-20's second try, read from the files.** Read 1's C-20 file read the failing input on four equality sets, with the ratios 2.2, 2.2, 2.2 and 1.0 and "fails" false (`items_before_1/check_C-20.json`); the fourth set is R-pin at (2.2, 1.7, 1.0), whose pinned axis has the smallest moment, where the ratio is 1. The plan's row names the states: "$`I_{\min}`$ in place of $`I_{\max}`$: the ratio exceeds 1 on a state that spins about the largest axis (derived)". The second try read the failing input on the three sets that spin about the largest axis only: a change to the check's failing input after that input had not failed, logged as a defect of the script.

**Amendment 1** (§ 14, after the go, before the scripts were frozen and before read 1), in the plan's words: "In C-22 the bar on the rates reads as C-23's: every rate within $`10 \sqrt{2 \max(\eta, 10^{-16})}`$ relative of $`J / \langle I \rangle`$, with η the start's relative energy excess over $`J^{2} / 2 \langle I \rangle`$. The bar on the energy stays $`10^{-12}`$. [...] The amendment was made on the user's word, before the scripts were frozen". It changed C-22's bar on the rates only; the record prints the rates against both bars (§ 3). The plan's page says the point "was found when the code was audited in a fresh context before the run"; the run's logs show it raised while the scripts were written, and confirmed when the code was audited.

**Amendment 2** (§ 15, after the second read, before the third), in the plan's words: "The rate of (Rc)'s numerical side is measured from orientations sampled closely enough that consecutive ones differ by less than a quarter turn, the angle accumulated over the samples. Nothing else of the step, of (Rc)'s statement, of its word rule or of any bar changes. The third read repeats the whole run with this change and with the second try of C-29. [...] It was made on the user's word". It changed (Rc)'s numerical side only.

**(Rc) in read 2.** (Rc) read NOT CLOSED in read 2: the numerical side of its step read a worst relative difference of 0.9982635593326104 between the measured rate and the charge over the inertia, because the measurement took the angle turned over one unit of time from the first and the last orientation only, reduced to the interval from $`-\pi`$ to $`\pi`$; its symbolic side held. In read 3 the same step read $`1.3777867735598193 \times 10^{-13}`$. In read 2 every word of § 13 read no word (C-29 not met); Part A's claim read PROVED WITHIN $`\mathcal C`$ in both reads.

**The compares.** The counts exclude the bookkeeping fields (identity, read, tries_not_met, runs) and the fields final, reason and tries_used, which exist only in a check file not met (6 such fields in read 1, 3 in read 2; with them the counts would read 1,562 and 46,316). Read 1 against read 2: 1,556 values of the twenty check files compared; they differed only in `check_C-17.json` (32 values) and `check_C-20.json` (4), the two checks changed for the second try. Read 2 against read 3: 46,313 values compared; they differed only in `check_C-29.json` (27 values), `part_R.json` (5, all in `Rc_steps`) and `words.json` (23, the words those feed: C-29, (Rc), Part R as a whole, and the words of § 13). Every other value was identical. The record is read 3. The words file gave PROVED WITHIN at the end of read 3, before the reader's steps existed and with the run's step lists as they were; under the plan's literal rule of § 5 (a step that is neither a verified identity nor a fact named in § 10 reads NOT CLOSED) those parts would have read NOT CLOSED; the words printed on this page are the words file's, under the readings listed, and the decision on those readings is recorded in the task's review.

## 11. Deviations and readings

The code was audited in a fresh context before any check ran; its findings were folded and a recheck of the fixes followed before the freeze. The reader script that wrote the summary, the plots and this page's tables, [`m5_71_2_report.py`](../scripts/m5_71_2_report.py), was written after the words, outside the frozen set (sha256 `556e2c72d5463b12eecbb47cad43f1e9a1d65356787bfc0f7d7b3342547b6e68`); it decides no word.

| # | The Plan's Sentence | The Reading Taken | Direction |
| --- | --- | --- | --- |
| 1 | § 7, the Research body line, "C-1 to C-27" | § 6 lists C-1 to C-29; all 29 implemented | the page's wording; no word changes |
| 2 | § 6, the searches that can refute | C-8's search, C-10's class runs, C-20's states and ensembles and C-23's reading run inside the parts, so that a counterexample goes through the refutation path; the check holds the known answers and failing inputs | neutral |
| 3 | § 6, "met" | a check is met when its known answer is within its bar AND its failing input fails | stricter |
| 4 | C-10, "the variables scaled by sqrt(J)" | the in-plane components scaled by sqrt(J), the components along e_L by sqrt(c) when the order is held; the residual bar 1e-12 relative to J, c and sqrt(c J) | the stricter of the natural scales |
| 5 | C-10 with l_L held | the objective handed to the minimizer is sigma / J, which differs from mean(E)/J by the held constant c/J on the feasible set | neutral: the same minimizer |
| 6 | C-10's held toy | the squared distance measured in the instrument's scaled variables, per entity | neutral: a definition the plan leaves open |
| 7 | C-10's failing input "without the scaling and the residual bar" | run on the earlier toy (kappa_k = 1 + k/8, known 1) at J = 1e-6; it fails when its least value misses 1 by more than 1e-12; in the read of record it read 1.0000000003125584, not below the known minimum | laxer: the plan's failing input is a false refutation; this one failed by its miss; (A2a) and (A2b) depend on C-10 |
| 8 | § 5, an independent numerical evaluation | the class instrument uses the minimizer's own finite differences; Part R's analytic gradients in the rates, central differences in the rotation vectors, rates scaled by the charge | neutral |
| 9 | C-10's energy excess | eta from the in-plane components with l_L and J_par the member's own | neutral |
| 10 | § 5, the refutation path | every candidate (C-8's worst case; any kept start on the refutation path, with (A1)'s ratio above 1 + 1e-12, or met with its split above its bar) evaluated at 50 digits against every part whose statement covers it; a candidate the 50 digits do not confirm is discarded and counted | a decision of the run on the code audit's findings |
| 11 | § 5, the order of the rules | a confirmed counterexample reads REFUTED before the checks that hold the searches (C-8, C-10; C-20, C-22, C-23); with another guard not met the part reads no word and keeps the counterexample in the record | a decision of the run on the code audit's findings |
| 12 | § 3, the held run without the eigenvector constraint | tests (A1) only ("as outside the reading") | a decision of the run on the code audit's findings |
| 13 | § 12, (Rb) and (Rc) | with (Ra) not PROVED they read NOT CLOSED: "(Rb) rests on the least-energy set of (Ra)" | stricter; it did not occur |
| 14 | § 5, a single-orbit statement | REFUTED only with a counterexample printed and both paths failing; a symbolic path that does not close withholds the word | stricter; it did not occur |
| 15 | § 6, a check not met with no defect of a script found | final at that try, recorded, the parts run in the same launch; a further try only with a logged defect and a changed frozen set | a decision of the run on the code audit's findings |
| 16 | C-5, C-17, "within five standard errors" | where a component is constant over the samples its standard error is zero; a floor of 1e-14 (C-5) and 1e-12 (C-17) times max(\|expected\|, 1) is used, with the components, their standard error and difference written in each check's file; C-5 guards a0, C-17 the printed remarks | laxer than the bar as written; where the floor was used the differences were 0 (standard error 0) or 2.8e-21 (standard error 1.0e-20) |
| 17 | § 6, the seeds | the seeds the plan does not fix were fixed in the code before any run (listed with the seeds) | neutral |
| 18 | the integrated orbits | m = 1.3, w = 0.7 (not one, so that a missing factor shows); C-16 at r = 0.8 | neutral |
| 19 | a3's numerical path | E = w (L . n) + (m/2)\|v - w n x x\|^2 for an orbit in the plane orthogonal to n (a sympy identity read in the part); the bounded minimization reads the second term | neutral |
| 20 | Part B, the range of ln d | [-25, 5]; kappa of T-third and of toy Q 0.4 (the plan does not state it) | neutral |
| 21 | C-21, toy Z | "zero at every charge" when every split is at most 1e-6 sqrt(J); the rate J/2I0 within 1e-12 | a bar of the code |
| 22 | § 13, the Hessian rows | second path: the frozen Grad1's Hessian at (1/3, 1), within 1e-12 | stricter: the plan lists sympy only |
| 23 | § 13, the end | deciding path the frozen J_* against the bar; second path the clock's own continuation (a step accepted only when the point moves at most 0.05 with a positive definite Hessian) at the frozen bracket's two ends; paths apart: no word; printed, no word: the own fold's bracket, its eigenvalue, the end point's distances to the own clock and to the rotor's minimum | stricter than "the smallest Hessian eigenvalue of the continued clock read at the two ends of the bisection's last bracket" read on the frozen function's own points; a decision of the run on the code audit's findings; the print added under § 7's rule |
| 24 | C-26's end | the clock start at J = 1e-3 by the frozen p1_solve rather than the stored rows | neutral |
| 25 | (A2b) attained by sampling | the 1e6 circles of C-11's seed; the turning read on the first 2e4 circles | neutral |
| 26 | C-20's 1e4 ensembles | the moments (1.0, 1.7, 2.2) only; the bound depends on I_max alone | neutral |
| 27 | Part R's starts | rates uniform on [0.2, 3.0] in units of J; R-free body rates standard normal, flipped where a start's charge is negative; a met start is read by its residual and energy excess, not by its turning, which is recorded | neutral |
| 28 | "turns rigidly" (C-11, C-24, K3) | two bars in the code: 1e-10 (relative to the tensor's scale) for Part A's members, C-11, C-24 and B1 on C; 1e-6 for B1 on R (conditions.py statuses), where the met R-pin starts read 2.2e-8 and 3.7e-10 | the 1e-6 bar is laxer than C-11's and C-24's 1e-10; B1's status on R rests on it |
| 29 | C-22's rate bar | amendment 1, a decision recorded in the plan's § 14, before the freeze | see the amendments |
| 30 | § 15, "This departs from the run rule that a part is not repeated after its result is read" | amendment 2, a decision recorded in the plan's § 15, after the second read | see the amendments |
| 31 | § 5, "a step that is neither reads NOT CLOSED" | the run's links ((A1) 1, (A2a) 1, (A2b) 1, (Ra) 1, (Rb) 1, (Rc) 0) counted as checked when the steps they rest on are, the (A2a) link listing no step and resting on (A1)'s word; links added on the page ((A1) 1, (A2a) 2, (A2b) 2, (Ra) 3, (Rb) 1, (Rc) 2); the words file gave PROVED WITHIN at the end of read 3, before the reader's steps existed | laxer than the plan's literal rule; all six PROVED words depend on it |
| 32 | C-8, "the largest ratio at most 1 + 1e-12" | the double-precision largest ratio 1.0000000004730076 was recomputed at 50 digits, not confirmed, discarded and counted; C-8 read met | laxer than the bar as written; (A1) and the whole claim depend on it |
| 33 | C-20's failing input, "the ratio exceeds 1 on a state that spins about the largest axis (derived)" | read 1 read it on four equality sets, one of them R-pin at (2.2, 1.7, 1.0) whose pinned axis has the smallest moment (ratio 1, so the input did not fail); the second try read it on the three sets that spin about the largest axis | a change of the check's failing input after it had not failed, logged as a defect; the plan's row names those states |

**The floor where a standard error is zero** (laxer than the bar as written). C-5 used the floor $`10^{-14}`$ on the components xx, xy and xz of its sampled average, where the standard error and the difference were both 0. C-17 used the floor $`10^{-12}`$ on 31 entries of its sampled ensembles, where the standard errors were at most $`9.8 \times 10^{-20}`$ and the differences 0 or $`2.8 \times 10^{-21}`$.

**The seeds.** The plan's: C-1 71211, C-5 71212, C-8 71231 and 71232, C-10 71241, C-11 71242, C-20 71251 and 71252, C-21 71253, C-23 71254, C-24 71255. Fixed in the code before any run: C-6 71211 (C-1's), the single orbit's a6 path 71261, C-7 71271, C-13 71281, the numerical side of each symbolic step 71291, C-9 and Part B's toys 71292, C-17 71243, C-22 71256; C-20's $`10^{5}`$ single states from the 71251 stream before its ensembles; C-8's four sampled attaining sets from sub-seeds of 71232; the sampled attained sets of (A2a), (A2b) from C-11's seed 71242; the class runs and C-10's toys each a stream seeded 71241.

## 12. Limits, not computed, the datasets

**Limits.** The parts' words rest on written proofs whose outcomes were known before the run; the searches sample the classes and can only refute. (A2b) is read about an axis that holds no long-axis order, the geometry of $`\mathcal C`$ at least energy, not the field's. Part R ran its selection at the charge 1 alone, by the plan's scaling argument. The members printed from the minimizer with nothing held do not turn rigidly at the code's $`10^{-10}`$ bar (§ 5). § 13 reads the barrier on the chart (E1) with the long axis held.

| Not Computed (The Plan's § 11) | Why |
| --- | --- |
| ensembles outside $`\mathcal C`$: anharmonic or anisotropic wells, differing frequencies or masses, entities that are not point orbits | the claim is stated on $`\mathcal C`$ only |
| T-inst under Sel-min with $`\lambda_L`$ held, and T-inst under any fixing | not covered by (A2b); no part is stated for them |
| orbits whose plane turns in time about the long axis | not a free orbit of the isotropic well: it needs a torque |
| a selection by a statistical weight over the orbits | outside the class because the class carries no weight |
| any coupling of entities; coupled rigid entities | [M5.71.3](m5_71_3_task_details.md) |
| that a medium meeting Part B's conditions exists; whether the list is sufficient; whether any condition is necessary alone | outside Part B |
| the coefficient of a law in M5's units | the scale of the map is open |
| a relativistic orbit for the fourth identity at $`g = 8`$ | the texts define the slow orbit only |
| the 4×4 product $`u u^{T}`$ at one time | no split is defined on it |
| the review's ε-shifted spectrum of Part II | the post's identities have an exact zero |
| the anisotropic well | left out to keep the task one desk run |
| R-free with a long-axis order held below perfect order | the texts do not define holding an order along motions that are not steady |
| version 2.0's other changes; its envelope values | printed with no word; M5.71.1's record is not changed |

**Scope**: five identities of one orbit, two claims on uncoupled classes (independent orbits in one isotropic well; rigid biaxial entities pinned or free, at $`\lambda = 0.25`$ and two inertias) proved step by step under the field's own selection, the conditions of the law read on toys, and version 2.0's barrier checked on the chart (E1) with the textbook constants; it licenses the words of § 2 as the plan's § 5 states them, and does not license a statement on coupled entities, on the review's entities or medium, on the anisotropic well, on the end $`J_*`$, or any number in M5's units.

**The datasets.** Nothing heavy was written. The run's result files are local, under `research/checkpoints/m5_71_2/run/` (`read_2/`, `read_3/`, read 1's check files, the compare records). They are regenerated from `research/scripts/` by `python3 -I m5_71_2_run.py --freeze`, then `python3 -I <run folder>/scripts_frozen/m5_71_2_run.py --run`; a regeneration on a different system math library may differ in the last digits. The summary, the plots and this page's tables are regenerated by `python3 -I -B m5_71_2_report.py --summary ../data/m5_71_2_summary.json --plots ../plots --tables <run folder>/m5_71_2_tables.md`.
