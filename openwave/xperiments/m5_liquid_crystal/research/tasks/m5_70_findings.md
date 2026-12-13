# M5.70, findings (the energy rows, the go of 2026-12-11)

> The record of the energy rows of [M5.70](m5_70_task_details.md): the symmetric continuous-core ½ line of the M5.68 action with the eigenvalue-gradient term replaced by the regular forms A2 and B, its energy per unit length against the wall at three couplings, three ε and three δ, and the author's registered read OW70-R, under the plan as cut by its § 0 and [amendment 1](m5_70_amendment_1.md). Roadmap: [`../m5_roadmap.md`](../m5_roadmap.md); thread record: [`m5_32_convo.md`](m5_32_convo.md).

**Scope**: energies per unit length of the symmetric continuous-core line of action (1') on linear radial elements (1500 and 3000 radii from $`10^{-7}`$), with δ a fixed number of the pin, the field uniform along the line and held in the sector (5); it licenses the energy words, the controls and the words of OW70-R as printed below, and does not license any statement on whether a line is a minimum, any Hessian word, any statement on physical δ, on the parent card of the author's version 6.1, or on the author's own discretization.

**Lead.** Of 954 solves, 893 ended CONVERGED, 60 NOT CONVERGED (all under A2) and 1 ABNORMAL at their first run: one E0 solve stopped on a division that underflowed in the instrument (§ 4). Control C-6 was not met for that reason alone, and by § 5 of the plan no read follows from what it guards. **The record of this go, under the plan's written rules, is that read, with C-6 NOT MET.** After it was complete, the maintainers ruled a second try; the instrument was guarded, the one solve ran again (CONVERGED, so 894 CONVERGED and 60 NOT CONVERGED), and C-6 was met. That second read is a **supplementary read**, outside the plan's written rules (§ 1). The three part words are the same in both:

| Part | The Record (C-6 Not Met) | Supplementary Read (After The Guard) |
| --- | --- | --- |
| (a), A2 exterior | PARTLY READ: 11 AGREES, 7 NOT READ | PARTLY READ: 11 AGREES, 7 NOT READ |
| (b), B exterior | MET: 9 MATCHES, 9 NOT READABLE ON THESE GRIDS | MET: 9 MATCHES, 9 NOT READABLE ON THESE GRIDS |
| (c), the size | NOT MET: 6 OUTSIDE ONE POINT, 5 WITHIN ONE POINT, 109 NOT READ | NOT MET: 47 OUTSIDE ONE POINT, 57 WITHIN ONE POINT, 16 NOT READ |

The sentence of part (c), as amendment 1 § III prescribes it: "the first-order numbers do not describe the relaxed line at the listed keys": in the record the six keys at the wall 100 marked in § 7.3; in the supplementary read the 47 keys of § 7.3. The tables of §§ 5 to 8 show the values of the supplementary read; the sentence above each says what the record reads there.

## 1. What this is and is not

| It Is | It Is Not |
| --- | --- |
| the energy of the symmetric continuous-core line on the action (1) of M5.68 with the term replaced by A2 (the author's form) or B (a control column), δ fixed in the pin | a statement on whether any line is a minimum: no Hessian read in this go (plan § 0) |
| the author's registered read OW70-R, scored by amendment 1 § III; code level by the author's word ("If (a) or (b) fails, the code or the identities fail, not the physics.") | a blind read: the read is not blind (amendment § VII: the first-order shifts, the formula (19), M5.68's energies and the quadrature of the closed form were known when it was written; part (c) quotes the plan's own numbers) |
| OpenWave's code throughout | a run of the author's code: none of it was run |

**The record and the supplementary read.** One solve of the unweighted term, `E0-Ksqrt10-d0.01-R1-n3000`, stopped on a division that underflowed in the kernel (§ 4), and control C-6 was not met at its first try for that reason alone: 35 of its 36 ends agreed with M5.68's record within $`9.8 \times 10^{-14}`$ and the 36th had no energy. The record reads: (a) PARTLY READ, 11 AGREES and 7 NOT READ; (b) MET, 9 MATCHES and 9 NOT READABLE ON THESE GRIDS; (c) NOT MET, 6 OUTSIDE ONE POINT, 5 WITHIN ONE POINT and 109 NOT READ (the 54 E0 keys at M5.68's nine walls at δ = 0.03 and 0.01 read NOT READ under C-6). The order of events, from the file times of 2026-12-11 and the run's log (the times are in the local record): every solve had an end file; C-6's first try, every word of the first read, its summary and plots and the first version of these findings were then written, before any fix; the first decision logged was not to retry C-6 (no defect of its script; the same ends give the same result); the maintainers then ruled a second try; the code as it ran was kept and the kernel was guarded; the first read was copied aside before anything was overwritten; the one solve ran again from its seed (CONVERGED, $`T / T_{\mathrm{b}}`$ = 122.693, $`1.8 \times 10^{-15}`$ from M5.68's record); the identity check ran (the other 179 E0 solves, run again with the guarded kernel, ended identical to their first runs bit for bit, 179 of 179, in the end word, the iteration counts, the energy and each of its terms, the Newton record, the evaluation counts and the profile); C-6 was read again (36 of 36 within $`9.8 \times 10^{-14}`$, met). What changed between the two tries was the instrument and the end file of one row, not the control's script. The plan holds no rule for this: its § 5 says only "a control not met after three tries means no read from what it guards", and nothing in the plan or the amendment provides for changing the instrument or running a solve again after the rows; the second try rests on the maintainers' ruling alone. The first read is kept in full with the local record.

## 2. The equations as coded

The action of the rows, per unit length, κ = H = 1, g = 3, $`d = (0, \delta, 1, g)`$, no ½ (plan (1')):

```math
E^{(R)} = \int \mathrm{d}^2 x \left[ \kappa \sum_{i \lt j} \lVert [\partial_i M, \partial_j M] \rVert_F^2 + K_\lambda F_R + H \sum_a \left( \lambda_{(a)}(M) - d_{(a)} \right)^2 \right] , \qquad w(\Delta) = \frac{\Delta^4}{\Delta^4 + \varepsilon^4}
```

The three terms of the go on the 4 × 4 field, with $`\hat D_i = V^{\mathsf T} \partial_i M \, V`$ and $`\partial_i \lambda_a = (\hat D_i)_{aa}`$:

```math
F_0 = \sum_i \sum_a (\partial_i \lambda_a)^2 , \qquad F_{A2} = \sum_i \sum_{P \in \lbrace (1,2), (3,4) \rbrace} \left[ \tfrac{1}{2} (\partial_i \lambda_{P_1} + \partial_i \lambda_{P_2})^2 + \tfrac{1}{2} w(\Delta_P) (\partial_i \lambda_{P_2} - \partial_i \lambda_{P_1})^2 \right] , \qquad F_B = \sum_i \sum_{a, b} c_{ab} (\hat D_i)_{ab}^2
```

with $`c_{aa} = 1`$ and $`c_{ab} = 1 - w(\lvert \lambda_a - \lambda_b \rvert)`$. In the sector (5), $`M = U(\varphi/2) \tilde M(\rho) U(\varphi/2)^{\mathsf T}`$, with $`\tilde M`$ carried by $`(s, u, v, e_0, e_3, m_{03})`$ (the pair block $`s I + u \sigma_z + v \sigma_x`$, half-gap $`b = \sqrt{u^2 + v^2}`$; the (time, director) block $`c I + d_l \sigma_z + m \sigma_x`$, half-gap $`r`$). With $`\beta = u u' + v v'`$, $`\chi = u v' - v u'`$, $`\gamma = d_l d_l' + m m'`$, $`\psi = d_l m' - m d_l'`$, the code evaluates at each Gauss point:

```math
\mathrm{quartic} = \frac{8 \kappa \beta^2}{\rho^2} , \qquad F_0 = 2 s'^2 + \frac{2 \beta^2}{b^2} + 2 c'^2 + \frac{2 \gamma^2}{r^2} , \qquad F_{A2} = 2 s'^2 + \frac{32 b^2 \beta^2}{16 b^4 + \varepsilon^4} + 2 c'^2 + \frac{32 r^2 \gamma^2}{16 r^4 + \varepsilon^4}
```

```math
F_B = 2 s'^2 + 2 (u'^2 + v'^2) - \frac{32 b^2 \chi^2}{16 b^4 + \varepsilon^4} + 2 c'^2 + 2 (d_l'^2 + m'^2) - \frac{32 r^2 \psi^2}{16 r^4 + \varepsilon^4} + \frac{2 b^2 \varepsilon^4}{(16 b^4 + \varepsilon^4) \rho^2}
```

($`F_{A2}`$ in this form when the two ordered pairs are the two blocks, which holds on every row; otherwise (18) on the ordered eigenvalues). On the line ($`v = 0`$, the slots at the vacuum) these are the forms (4') of the plan. The bound (4), the quantities (22) and the formula (23) of amendment 1 § III:

```math
T_{\mathrm{b}} = \frac{\pi}{3} \sqrt{\kappa H} \ \delta^3 , \qquad s_R = 100 \ \frac{T_R - T_0}{T_0 - T_{\mathrm{b}}} , \qquad D = T(471) - T(100) , \qquad X_R = D_R - D_C , \qquad e_R = \left\lvert X_R^{(1500)} - X_R^{(3000)} \right\rvert
```

```math
F_{19} = \pi K_\lambda \delta^2 \ \frac{\varepsilon^4}{\delta^4 + \varepsilon^4} \ \ln \frac{471}{100} , \qquad c^{*} = \frac{e_{A2} + 10^{-12} \ T_{A2}(471)}{\ln 4.71}
```

The prints (24) of amendment § V and the coefficient of § IX:

```math
p_\varepsilon = \frac{\ln \left[ (T_{\varepsilon_1} - T_0) / (T_{\varepsilon_2} - T_0) \right]}{\ln (\varepsilon_1 / \varepsilon_2)} , \qquad p_\delta = \frac{\ln \left[ Q(\delta_1) / Q(\delta_2) \right]}{\ln (\delta_1 / \delta_2)} , \quad Q = T \ \mathrm{or} \ T - T_{\mathrm{b}} , \qquad \frac{X_{A2}}{\pi K_\lambda \delta^2 \ln 4.71}
```

The instrument IE: linear elements on $`[0] \cup \mathrm{geomspace}(10^{-7}, R, n)`$, six Gauss points per segment; the quartic and the regular term (and $`F_0`$) at the Gauss points of the linearly interpolated $`\tilde M`$; the pin on the ordered nodal eigenvalues interpolated linearly, as in M5.68. The solver of M5.68 amendment 2 § VI, its rules unchanged (the twist entry and the (time, director) entry held, $`u \ge 0`$, L-BFGS-B memory 50 to at most 20000 iterations, at most 40 damped Newton steps; CONVERGED when half the Newton decrement is at most $`10^{-13} T`$ on a positive definite banded Hessian). RESOLVED: both ends CONVERGED and within $`10^{-4}`$.

| Term Or Rule | Function | File |
| --- | --- | --- |
| one Gauss point: the quartic, $`F_0`$, $`F_{A2}`$, $`F_B`$ and their gradients | `_point` | [`m5_70_radial.py#L111`](../scripts/m5_70_radial.py#L111) |
| the pin on the ordered nodal eigenvalues | `_node_eigs` | [`m5_70_radial.py#L322`](../scripts/m5_70_radial.py#L322) |
| (1') per unit length, the quadrature, the assembled gradient | `_energy_kernel`, `energy70` | [`m5_70_radial.py#L358`](../scripts/m5_70_radial.py#L358), [`#L436`](../scripts/m5_70_radial.py#L436) |
| the solver of M5.68 amendment 2 § VI with its checkpoints | `solve70`, `polish70` | [`m5_70_radial.py#L663`](../scripts/m5_70_radial.py#L663), [`#L580`](../scripts/m5_70_radial.py#L580) |
| one solve and its end file | `run_row` | [`m5_70_radial.py#L782`](../scripts/m5_70_radial.py#L782) |
| the ε-resolution rule; (23) and the annulus print | `eps_counts`, `f19`, `annulus_print` | [`m5_70_radial.py#L744`](../scripts/m5_70_radial.py#L744) |
| $`s_R`$ on the closed form (C-19, the first-order prints) | `first_order_s` | [`m5_70_radial.py#L850`](../scripts/m5_70_radial.py#L850) |
| the three terms on the 4 × 4 field (the second code path) | `eig_dens`, `fb_rational`, `sector_regular_4x4` | [`m5_70_regular.py#L76`](../scripts/m5_70_regular.py#L76) |
| RESOLVED, the key word, the guards | `key_status`, `guards_of_key` | [`m5_70_report.py#L188`](../scripts/m5_70_report.py#L188), [`#L115`](../scripts/m5_70_report.py#L115) |
| (22), parts (a), (b), (c), the part word | `diff_X`, `part_a_key`, `part_b_key`, `part_c_key`, `part_word` | [`m5_70_report.py#L264`](../scripts/m5_70_report.py#L264) |
| the prints (24) and § IX | `print_eps_two`, `print_eps_trend`, `print_delta_scaling`, `print_ix` | [`m5_70_report.py#L403`](../scripts/m5_70_report.py#L403) |
| every word, score and print as one function of the end files | `words` | [`m5_70_report.py#L512`](../scripts/m5_70_report.py#L512) |

## 3. The controls

Every control was run with the input that fails it. Tries: one each, except C-6, whose second try is the supplementary read of § 1. The controls that need no row ran and were met before the rows started; the five that read rows ran after every solve had an end file.

| Control | Read, Against Its Bar | Plan-Time | Failing Input: What It Gave | Failed As The Plan Says |
| --- | --- | --- | --- | --- |
| C-0, the central fact (synthetic background) | quartic $`+6.7 \times 10^{-16}`$ on 400 and 800 points a side; pin $`+5.9 \times 10^{-7}`$ (400), $`-5.4 \times 10^{-7}`$ (800); bar $`10^{-5}`$; met | $`-2.2 \times 10^{-15}`$; $`+3.6 \times 10^{-7}`$, $`-8.0 \times 10^{-8}`$ | a flow that changes area: the quartic times 39.7, the pin $`+0.0116`$ | in part: both terms move beyond the bar, as the plan says, but the pin moved the other way ($`+0.0116`$ against the plan's $`-0.19`$; the background and the flow are the script's own) |
| C-1, the bounds of § 2 | 0 of 81920 points outside; met | 0 of 81920 | the weight $`\Delta^2 / (\Delta^2 + \varepsilon^2)`$: 72682 (B), 78319 (A2) points outside | yes; the counts differ from the plan's 71501 and 76494 because the random fields are the script's own |
| C-2, the rotating split | defect over $`k^2 \eta^2`$: A2 $`-9.88 \times 10^{-10}`$, B $`-7.90 \times 10^{-9}`$; bar $`10^{-6}`$; met | $`9.9 \times 10^{-10}`$, $`7.9 \times 10^{-9}`$ | the unweighted term $`-3.99805`$; reading A $`-1.99902`$ | yes |
| C-3, gradients (IE's parts) | 4 × 4: $`3.2 \times 10^{-9}`$ ($`F_0`$), $`2.9 \times 10^{-8}`$ (A2), $`1.7 \times 10^{-9}`$ (B); sector: $`1.2 \times 10^{-10}`$, $`1.3 \times 10^{-12}`$, $`5.8 \times 10^{-14}`$; bar $`10^{-7}`$; met. The polar grid (IK) is not in this go | derived | the eigenvector of the wrong eigenvalue in a weight: 1.15, 2.45, 1.00 (4 × 4); 0.79, 0.61, 1.24 (sector) | yes (derived) |
| C-5, EC at the wall 8, δ = 0.03 and 0.01 | $`T / T_{\mathrm{b}}`$ = 1.0000061 (1500), 1.0000015 (3000) at both δ; within $`10^{-5}`$ of 1.0000015; met | M5.68: 1.0000015 | the coupling read from a default of √10 (the E0 row at √10 read as the EC row): 43.0386 (δ = 0.03), 110.184 (δ = 0.01) | yes (43.04) |
| C-5 (extended), per δ | every EC key of its scope inside $`[1 - 10^{-6}, 1 + q + 10^{-6}]`$ on both grids: met at δ = 0.03, 0.01 and 0.003 | the closed form's own excess $`q`$ | the same failing input: 43.04 (0.03), 110.18 (0.01), 317.36 (0.003) | yes ("about 300 times the bound" at 0.003: 317) |
| C-6, E0 at √10 against M5.68's R1-i, **try 1**, the record | 35 of 36 ends within $`9.8 \times 10^{-14}`$ of the record (bar $`10^{-4}`$); the 36th, `E0-Ksqrt10-d0.01-R1-n3000`, ended ABNORMAL: **not met** | the record | the ½ normalization (one solve at √10/2, δ = 0.03, wall 8, 1500 radii): 24.2001 over (4), $`-0.438`$ against the record | yes (24.20) |
| C-6, **try 2**, the supplementary read (after the guard of § 4 and the one solve run again, § 1) | 36 of 36 ends within $`9.8 \times 10^{-14}`$ of the record; met | the record | the same: 24.2001 over (4) | yes (24.20) |
| C-7, the tail (19) between the walls 32 and 471 | $`(T(471) - T(32)) / (19) - 1`$: $`2.1 \times 10^{-3}`$ (1500), $`5.1 \times 10^{-4}`$ (3000) at δ = 0.03; $`1.8 \times 10^{-3}`$, $`4.4 \times 10^{-4}`$ at 0.01; bar $`10^{-2}`$; met | derived | reading A2 in place of B: $`-0.998`$, $`-0.9995`$, $`-0.998`$ on the three ends it could read; the fourth (δ = 0.01, 3000 radii) is an A2 end NOT CONVERGED | in part: it fails where it reads, but the script's flag reads "not shown" because one of its four reads has no CONVERGED end (§ 10, P3-2) |
| C-17, the decoupling (√10, ε = δ/10, δ = 0.03, wall 8, 1500 radii) | A2 $`4.2 \times 10^{-14}`$, B $`3.3 \times 10^{-16}`$; bar $`10^{-8}`$; met (a guard not shown able to fail on the stage mask) | M5.68 C13: $`7.1 \times 10^{-14}`$ | the pin on unsorted eigenvalues: 0.433 (both readings), read from ends three of whose four solves (A2 at a1 and a3, B at a3) ended NOT CONVERGED | in part: it moves beyond the bar, as the plan says, but on ends that did not converge |
| C-19, the first-order numbers | largest deviation from the continuum table $`9.2 \times 10^{-5}`$ percentage points (bar $`10^{-3}`$); met | $`5.2 \times 10^{-5}`$ | the weight on the half-gap: A2 $`-9.490`$; B $`+13.644`$ to $`+13.645`$ (0.03), $`+13.947`$ (0.01) | yes |
| C-20, part (a)'s test on B, per δ | $`\lvert X_B \rvert`$ over its tolerance: 640 (0.03), 735 (0.01), 837 (0.003): A DIFFERENCE BEYOND THE GRID ERROR at each δ; met | stand-in ratio 1503 | $`D`$ formed from one wall twice ($`X = 0`$): AGREES | by construction, as the plan words it: this input cannot fail to read AGREES, so it shows only that the word exists |

**What C-6 withholds in the record.** By § 5 of the plan, no read from what it guards: the E0 rows at M5.68's nine walls at δ = 0.03 and 0.01 (54 keys) read NOT READ, and with them every part (c) key at those walls but the wall 100 (where E0 is guarded by C-5 (extended)), the ε reads at δ = 0.03 and 0.01, and the E0 series of the δ scaling at those δ. Parts (a) and (b) read no E0 row. In the supplementary read nothing is withheld by C-6.

## 4. The rows

| Row Family | CONVERGED | NOT CONVERGED | ABNORMAL |
| --- | --- | --- | --- |
| E A2 δ/10 | 149 | 31 | 0 |
| E A2 δ/100 | 16 | 2 | 0 |
| E A2 δ/30 | 153 | 27 | 0 |
| E B δ/10 | 180 | 0 | 0 |
| E B δ/100 | 18 | 0 | 0 |
| E B δ/30 | 180 | 0 | 0 |
| E0 | 180 | 0 | 0 |
| EC | 18 | 0 | 0 |

The table counts the supplementary read (the solve run again). In the record the E0 family reads 179 CONVERGED and 1 ABNORMAL, 893 CONVERGED in all.

**The ABNORMAL solve and its guard.** At its first run `E0-Ksqrt10-d0.01-R1-n3000` stopped in its descent with a division by zero inside the compiled kernel on the unweighted term's path, at the gradient factor $`-2 \beta^2 / (b^2)^2`$, whose denominator `q2 * q2` underflows to zero for a positive $`b^2`$ below about $`1.5 \times 10^{-162}`$; the trial point itself was not stored. A synthetic point with $`b^2 = 10^{-164}`$ raised the same error in the kernel as it ran. Only the E0 solves execute that line (EC returns before it; A2 and B take the branches whose denominators are at least $`\varepsilon^4`$). The guard ([`m5_70_radial.py#L174`](../scripts/m5_70_radial.py#L174)) keeps the expression that ran and uses its limit form only where it cannot be evaluated: `den = q2 * q2`; if `den > 0` the expression as it ran, otherwise `-2 * r_ * r_` with `r_ = pq / q2`. The same pattern in the generic A2 branch (`bb ** 3` and `rr ** 3`, four expressions, [`#L245`](../scripts/m5_70_radial.py#L245)) got the same guard. Of that branch what is known: no row raised an error there, and at every one of the 378 A2 end profiles the two ordered pairs are the two blocks (the largest $`s + b`$ over the nodes is 0.030, against $`c - r = 1`$ with the slots at the vacuum), so the paired form applies at the ends; the trial points of the descents were not stored, and how often the branch ran during a descent was not counted. Every evaluation that did not raise is unchanged bit for bit: the identity check of § 1 (179 of 179 E0 solves identical). The solve was then run again once, from its seed in a fresh folder: CONVERGED after 12476 iterations and one Newton step, its key RESOLVED.

**The solves not CONVERGED** (all 60 under A2: 53 at √10, 4 at 0.051, 3 at 0.0126; 56 on 3000 radii, 4 on 1500). Each ended NOT CONVERGED on "a Newton step that lowers nothing", with half the Newton decrement over $`T`$ from $`1.0 \times 10^{-12}`$ to $`6.5 \times 10^{-7}`$ against the bar $`10^{-13}`$; 59 had spent the descent's cap of 20000 iterations.

| Solve | L-BFGS Iterations | Newton Steps | Half Decrement Over $`T`$ | Its Key |
| --- | --- | --- | --- | --- |
| `E-A2-e10-K0.0126-d0.003-R471-n1500` | 20000 | 0 | 6.77e-10 | NOT RESOLVED |
| `E-A2-e10-K0.0126-d0.003-R471-n3000` | 20000 | 1 | 1.68e-09 | NOT RESOLVED |
| `E-A2-e10-K0.0126-d0.03-R0.5-n3000` | 6267 | 3 | 9.97e-13 | NOT RESOLVED |
| `E-A2-e10-K0.051-d0.003-R471-n1500` | 20000 | 1 | 1.42e-08 | NOT RESOLVED |
| `E-A2-e10-K0.051-d0.003-R471-n3000` | 20000 | 2 | 3.49e-08 | NOT RESOLVED |
| `E-A2-e10-Ksqrt10-d0.003-R0.5-n3000` | 20000 | 3 | 4.48e-07 | NOT RESOLVED |
| `E-A2-e10-Ksqrt10-d0.003-R1-n3000` | 20000 | 1 | 3.89e-07 | NOT RESOLVED |
| `E-A2-e10-Ksqrt10-d0.003-R100-n3000` | 20000 | 3 | 1.58e-08 | NOT RESOLVED |
| `E-A2-e10-Ksqrt10-d0.003-R128-n3000` | 20000 | 4 | 1.66e-08 | NOT RESOLVED |
| `E-A2-e10-Ksqrt10-d0.003-R15-n3000` | 20000 | 3 | 9.13e-08 | NOT RESOLVED |
| `E-A2-e10-Ksqrt10-d0.003-R2-n3000` | 20000 | 4 | 9.03e-08 | NOT RESOLVED |
| `E-A2-e10-Ksqrt10-d0.003-R32-n3000` | 20000 | 3 | 1.79e-08 | NOT RESOLVED |
| `E-A2-e10-Ksqrt10-d0.003-R4-n3000` | 20000 | 3 | 2.90e-07 | NOT RESOLVED |
| `E-A2-e10-Ksqrt10-d0.003-R471-n1500` | 20000 | 2 | 7.89e-11 | NOT RESOLVED |
| `E-A2-e10-Ksqrt10-d0.003-R471-n3000` | 20000 | 2 | 2.75e-08 | NOT RESOLVED |
| `E-A2-e10-Ksqrt10-d0.003-R8-n3000` | 20000 | 1 | 1.03e-07 | NOT RESOLVED |
| `E-A2-e10-Ksqrt10-d0.01-R0.5-n3000` | 20000 | 2 | 2.92e-08 | NOT RESOLVED |
| `E-A2-e10-Ksqrt10-d0.01-R1-n3000` | 20000 | 1 | 1.63e-08 | NOT RESOLVED |
| `E-A2-e10-Ksqrt10-d0.01-R100-n3000` | 20000 | 2 | 2.75e-10 | NOT RESOLVED |
| `E-A2-e10-Ksqrt10-d0.01-R128-n3000` | 20000 | 4 | 2.06e-10 | NOT RESOLVED |
| `E-A2-e10-Ksqrt10-d0.01-R15-n3000` | 20000 | 3 | 1.46e-09 | NOT RESOLVED |
| `E-A2-e10-Ksqrt10-d0.01-R2-n3000` | 20000 | 6 | 9.15e-09 | NOT RESOLVED |
| `E-A2-e10-Ksqrt10-d0.01-R32-n3000` | 20000 | 2 | 7.59e-10 | NOT RESOLVED |
| `E-A2-e10-Ksqrt10-d0.01-R4-n3000` | 20000 | 4 | 5.00e-09 | NOT RESOLVED |
| `E-A2-e10-Ksqrt10-d0.01-R471-n3000` | 20000 | 4 | 1.34e-10 | NOT RESOLVED |
| `E-A2-e10-Ksqrt10-d0.01-R8-n3000` | 20000 | 3 | 2.30e-09 | NOT RESOLVED |
| `E-A2-e10-Ksqrt10-d0.03-R0.5-n3000` | 20000 | 2 | 1.58e-10 | NOT RESOLVED |
| `E-A2-e10-Ksqrt10-d0.03-R1-n3000` | 20000 | 1 | 4.87e-11 | NOT RESOLVED |
| `E-A2-e10-Ksqrt10-d0.03-R2-n3000` | 20000 | 1 | 1.90e-11 | NOT RESOLVED |
| `E-A2-e10-Ksqrt10-d0.03-R4-n3000` | 20000 | 2 | 9.59e-12 | NOT RESOLVED |
| `E-A2-e10-Ksqrt10-d0.03-R8-n3000` | 20000 | 3 | 4.18e-12 | NOT RESOLVED |
| `E-A2-e100-Ksqrt10-d0.003-R8-n3000` | 20000 | 17 | 6.57e-08 | NOT RESOLVED |
| `E-A2-e100-Ksqrt10-d0.01-R8-n3000` | 20000 | 7 | 7.08e-12 | NOT RESOLVED |
| `E-A2-e30-K0.051-d0.003-R471-n1500` | 20000 | 1 | 4.83e-10 | NOT RESOLVED |
| `E-A2-e30-K0.051-d0.003-R471-n3000` | 20000 | 1 | 6.46e-10 | NOT RESOLVED |
| `E-A2-e30-Ksqrt10-d0.003-R0.5-n3000` | 20000 | 3 | 6.60e-08 | NOT RESOLVED |
| `E-A2-e30-Ksqrt10-d0.003-R1-n3000` | 20000 | 4 | 6.51e-07 | NOT RESOLVED |
| `E-A2-e30-Ksqrt10-d0.003-R100-n3000` | 20000 | 7 | 3.18e-09 | NOT RESOLVED |
| `E-A2-e30-Ksqrt10-d0.003-R128-n3000` | 20000 | 2 | 1.25e-09 | NOT RESOLVED |
| `E-A2-e30-Ksqrt10-d0.003-R15-n3000` | 20000 | 3 | 1.01e-08 | NOT RESOLVED |
| `E-A2-e30-Ksqrt10-d0.003-R2-n3000` | 20000 | 4 | 1.34e-07 | NOT RESOLVED |
| `E-A2-e30-Ksqrt10-d0.003-R32-n3000` | 20000 | 8 | 3.38e-10 | NOT RESOLVED |
| `E-A2-e30-Ksqrt10-d0.003-R4-n3000` | 20000 | 7 | 2.71e-08 | NOT RESOLVED |
| `E-A2-e30-Ksqrt10-d0.003-R471-n3000` | 20000 | 5 | 2.48e-09 | NOT RESOLVED |
| `E-A2-e30-Ksqrt10-d0.003-R8-n3000` | 20000 | 1 | 4.65e-09 | NOT RESOLVED |
| `E-A2-e30-Ksqrt10-d0.01-R0.5-n3000` | 20000 | 0 | 1.38e-08 | NOT RESOLVED |
| `E-A2-e30-Ksqrt10-d0.01-R1-n3000` | 20000 | 0 | 7.01e-09 | NOT RESOLVED |
| `E-A2-e30-Ksqrt10-d0.01-R100-n3000` | 20000 | 5 | 1.57e-10 | NOT RESOLVED |
| `E-A2-e30-Ksqrt10-d0.01-R128-n3000` | 20000 | 4 | 9.18e-11 | NOT RESOLVED |
| `E-A2-e30-Ksqrt10-d0.01-R15-n3000` | 20000 | 3 | 3.57e-10 | NOT RESOLVED |
| `E-A2-e30-Ksqrt10-d0.01-R2-n3000` | 20000 | 4 | 4.54e-09 | NOT RESOLVED |
| `E-A2-e30-Ksqrt10-d0.01-R32-n3000` | 20000 | 6 | 3.68e-10 | NOT RESOLVED |
| `E-A2-e30-Ksqrt10-d0.01-R4-n3000` | 20000 | 3 | 2.10e-09 | NOT RESOLVED |
| `E-A2-e30-Ksqrt10-d0.01-R471-n3000` | 20000 | 6 | 2.33e-11 | NOT RESOLVED |
| `E-A2-e30-Ksqrt10-d0.01-R8-n3000` | 20000 | 2 | 1.30e-09 | NOT RESOLVED |
| `E-A2-e30-Ksqrt10-d0.03-R0.5-n3000` | 20000 | 2 | 2.43e-10 | NOT RESOLVED |
| `E-A2-e30-Ksqrt10-d0.03-R1-n3000` | 20000 | 3 | 8.55e-11 | NOT RESOLVED |
| `E-A2-e30-Ksqrt10-d0.03-R2-n3000` | 20000 | 3 | 3.74e-11 | NOT RESOLVED |
| `E-A2-e30-Ksqrt10-d0.03-R4-n3000` | 20000 | 1 | 1.78e-11 | NOT RESOLVED |
| `E-A2-e30-Ksqrt10-d0.03-R8-n3000` | 20000 | 2 | 8.91e-12 | NOT RESOLVED |

**What those keys withhold.** 56 E keys read NOT RESOLVED (both tries) (every key with a solve above; none reads ε NOT RESOLVED BY THE GRID). A key NOT RESOLVED gives its energies as a print and no key of OW70-R: the 7 NOT READ keys of part (a), and keys of (c) and of the prints. At δ = 0.003 at the walls 8 and above, 83 of 99 keys read RESOLVED and 16 NOT RESOLVED.

**The ε-resolution rule** (amendment § II) is met on every E solve: the fewest free nodes under ε are 394 and the fewest nodes in the band $`0.1 \le w(2b) \le 0.9`$ are 78 (bars 40 and 20).

![The seed and the end profiles at δ = 0.03, the wall 8, ε = δ/10, 3000 radii, one key per coupling: the half-gap and the weak pair against radius.](../plots/m5_70_profiles.png)

## 5. The energy table

The sentences of amendment 1 § I, one per reading:

| Rows | Sentence |
| --- | --- |
| E under A2 | "the energy of the symmetric continuous-core line under A2, the author's form, at this ε; no statement on whether it is a minimum (no Hessian read in this go)" |
| E under B | "the energy of the symmetric continuous-core line under B, a control column (what a turn of the frame that is not free would cost), at this ε; no statement on whether it is a minimum (no Hessian read in this go)" |
| E0 | "the energy of the symmetric continuous-core line under the unweighted term (ε = 0); no statement on whether it is a minimum (no Hessian read in this go)" |
| EC | "the energy of the symmetric continuous-core line at zero coupling; no statement on whether it is a minimum (no Hessian read in this go)" |

The table shows the supplementary read. In the record the E0 rows at M5.68's nine walls at δ = 0.03 and 0.01 (the walls 8 and 471 of this table) read NOT READ (C-6); every other entry is the same in both. $`T / T_{\mathrm{b}}`$ at the walls 8, 100 and 471: the 3000-radius end, the 1500-radius end in brackets, then the key's word ("n/a" for an end that is not CONVERGED). Every key at every wall, with both grids' energies, is in [`../data/m5_70_summary.json`](../data/m5_70_summary.json).

| Reading, ε, $`K_\lambda / \sqrt{\kappa H}`$, δ | Wall 8 | Wall 100 | Wall 471 |
| --- | --- | --- | --- |
| A2, δ/10, 0.0126, 0.03 | 1.33186 (1.331868) RESOLVED | 1.331861 (1.331871) RESOLVED | 1.331861 (1.331874) RESOLVED |
| A2, δ/10, 0.051, 0.03 | 2.192922 (2.192939) RESOLVED | 2.192924 (2.192945) RESOLVED | 2.192925 (2.19295) RESOLVED |
| A2, δ/10, √10, 0.03 | n/a (41.35624) NOT RESOLVED | 41.35342 (41.35391) RESOLVED | 41.35345 (41.35401) RESOLVED |
| A2, δ/30, 0.0126, 0.03 | 1.339556 (1.339564) RESOLVED | 1.339557 (1.339568) RESOLVED | 1.339558 (1.33957) RESOLVED |
| A2, δ/30, 0.051, 0.03 | 2.221825 (2.221842) RESOLVED | 2.221827 (2.221848) RESOLVED | 2.221828 (2.221853) RESOLVED |
| A2, δ/30, √10, 0.03 | n/a (42.81747) NOT RESOLVED | 42.81462 (42.81511) RESOLVED | 42.81465 (42.81521) RESOLVED |
| A2, δ/100, 0.0126, 0.03 | 1.340476 (1.340484) RESOLVED | not a key | not a key |
| A2, δ/100, 0.051, 0.03 | 2.225368 (2.225385) RESOLVED | not a key | not a key |
| A2, δ/100, √10, 0.03 | 43.01668 (43.01705) RESOLVED | not a key | not a key |
| B, δ/10, 0.0126, 0.03 | 1.352102 (1.35211) RESOLVED | 1.352421 (1.352432) RESOLVED | 1.352617 (1.352629) RESOLVED |
| B, δ/10, 0.051, 0.03 | 2.275756 (2.275773) RESOLVED | 2.277046 (2.277068) RESOLVED | 2.277837 (2.277862) RESOLVED |
| B, δ/10, √10, 0.03 | 46.87587 (46.87626) RESOLVED | 46.95336 (46.95386) RESOLVED | 47.00239 (47.00297) RESOLVED |
| B, δ/30, 0.0126, 0.03 | 1.341766 (1.341774) RESOLVED | 1.34177 (1.341781) RESOLVED | 1.341773 (1.341786) RESOLVED |
| B, δ/30, 0.051, 0.03 | 2.23081 (2.230827) RESOLVED | 2.230828 (2.23085) RESOLVED | 2.230839 (2.230864) RESOLVED |
| B, δ/30, √10, 0.03 | 43.3859 (43.38628) RESOLVED | 43.38443 (43.38492) RESOLVED | 43.38506 (43.38562) RESOLVED |
| B, δ/100, 0.0126, 0.03 | 1.340674 (1.340682) RESOLVED | not a key | not a key |
| B, δ/100, 0.051, 0.03 | 2.226173 (2.226189) RESOLVED | not a key | not a key |
| B, δ/100, √10, 0.03 | 43.06684 (43.06722) RESOLVED | not a key | not a key |
| E0, 0.0126, 0.03 | 1.340569 (1.340577) RESOLVED | 1.340569 (1.34058) RESOLVED | 1.34057 (1.340582) RESOLVED |
| E0, 0.051, 0.03 | 2.225733 (2.22575) RESOLVED | 2.225735 (2.225756) RESOLVED | 2.225736 (2.225761) RESOLVED |
| E0, √10, 0.03 | 43.03826 (43.03863) RESOLVED | 43.03579 (43.03628) RESOLVED | 43.03582 (43.03638) RESOLVED |
| EC, 0, 0.03 | 1.000002 (1.000006) RESOLVED | 1.000002 (1.000008) RESOLVED | 1.000002 (1.000009) RESOLVED |
| A2, δ/10, 0.0126, 0.01 | 1.913101 (1.913115) RESOLVED | 1.913102 (1.913121) RESOLVED | 1.913103 (1.913124) RESOLVED |
| A2, δ/10, 0.051, 0.01 | 4.097611 (4.097646) RESOLVED | 4.097615 (4.097659) RESOLVED | 4.097617 (4.097669) RESOLVED |
| A2, δ/10, √10, 0.01 | n/a (105.339) NOT RESOLVED | n/a (105.3341) NOT RESOLVED | n/a (105.3343) NOT RESOLVED |
| A2, δ/30, 0.0126, 0.01 | 1.934894 (1.934908) RESOLVED | 1.934895 (1.934913) RESOLVED | 1.934896 (1.934917) RESOLVED |
| A2, δ/30, 0.051, 0.01 | 4.179133 (4.179168) RESOLVED | 4.179137 (4.179181) RESOLVED | 4.179139 (4.17919) RESOLVED |
| A2, δ/30, √10, 0.01 | n/a (109.5326) NOT RESOLVED | n/a (109.5277) NOT RESOLVED | n/a (109.5279) NOT RESOLVED |
| A2, δ/100, 0.0126, 0.01 | 1.937546 (1.937561) RESOLVED | not a key | not a key |
| A2, δ/100, 0.051, 0.01 | 4.189426 (4.189461) RESOLVED | not a key | not a key |
| A2, δ/100, √10, 0.01 | n/a (110.1202) NOT RESOLVED | not a key | not a key |
| B, δ/10, 0.0126, 0.01 | 1.974513 (1.974528) RESOLVED | 1.975469 (1.975488) RESOLVED | 1.976056 (1.976077) RESOLVED |
| B, δ/10, 0.051, 0.01 | 4.350609 (4.350643) RESOLVED | 4.354476 (4.354521) RESOLVED | 4.356849 (4.356901) RESOLVED |
| B, δ/10, √10, 0.01 | 122.3575 (122.3585) RESOLVED | 122.5921 (122.5934) RESOLVED | 122.7392 (122.7407) RESOLVED |
| B, δ/30, 0.0126, 0.01 | 1.941548 (1.941562) RESOLVED | 1.941561 (1.941579) RESOLVED | 1.941569 (1.94159) RESOLVED |
| B, δ/30, 0.051, 0.01 | 4.206233 (4.206268) RESOLVED | 4.206284 (4.206329) RESOLVED | 4.206316 (4.206367) RESOLVED |
| B, δ/30, √10, 0.01 | 111.2497 (111.2506) RESOLVED | 111.2474 (111.2487) RESOLVED | 111.2493 (111.2507) RESOLVED |
| B, δ/100, 0.0126, 0.01 | 1.938142 (1.938156) RESOLVED | not a key | not a key |
| B, δ/100, 0.051, 0.01 | 4.191843 (4.191877) RESOLVED | not a key | not a key |
| B, δ/100, √10, 0.01 | 110.2699 (110.2709) RESOLVED | not a key | not a key |
| E0, 0.0126, 0.01 | 1.937818 (1.937832) RESOLVED | 1.93782 (1.937838) RESOLVED | 1.937821 (1.937842) RESOLVED |
| E0, 0.051, 0.01 | 4.190502 (4.190536) RESOLVED | 4.190505 (4.190549) RESOLVED | 4.190507 (4.190559) RESOLVED |
| E0, √10, 0.01 | 110.1834 (110.1844) RESOLVED | 110.1782 (110.1795) RESOLVED | 110.1783 (110.1797) RESOLVED |
| EC, 0, 0.01 | 1.000002 (1.000006) RESOLVED | 1.000002 (1.000008) RESOLVED | 1.000002 (1.000009) RESOLVED |
| A2, δ/10, 0.0126, 0.003 | 3.623288 (3.623318) RESOLVED | 3.623291 (3.62333) RESOLVED | n/a (n/a) NOT RESOLVED |
| A2, δ/10, 0.051, 0.003 | 9.582635 (9.582719) RESOLVED | 9.582643 (9.582753) RESOLVED | n/a (n/a) NOT RESOLVED |
| A2, δ/10, √10, 0.003 | n/a (301.8716) NOT RESOLVED | n/a (301.8598) NOT RESOLVED | n/a (n/a) NOT RESOLVED |
| A2, δ/30, 0.0126, 0.003 | 3.691137 (3.691167) RESOLVED | 3.69114 (3.691179) RESOLVED | 3.691142 (3.691187) RESOLVED |
| A2, δ/30, 0.051, 0.003 | 9.838232 (9.838316) RESOLVED | 9.83824 (9.83835) RESOLVED | n/a (n/a) NOT RESOLVED |
| A2, δ/30, √10, 0.003 | n/a (315.2246) NOT RESOLVED | n/a (315.2127) NOT RESOLVED | n/a (315.2135) NOT RESOLVED |
| A2, δ/100, 0.0126, 0.003 | 3.699658 (3.699688) RESOLVED | not a key | not a key |
| A2, δ/100, 0.051, 0.003 | 9.87158 (9.871664) RESOLVED | not a key | not a key |
| A2, δ/100, √10, 0.003 | n/a (317.1457) NOT RESOLVED | not a key | not a key |
| B, δ/10, 0.0126, 0.003 | 3.831793 (3.831823) RESOLVED | 3.834978 (3.835017) RESOLVED | 3.836933 (3.836978) RESOLVED |
| B, δ/10, 0.051, 0.003 | 10.44649 (10.44658) RESOLVED | 10.45938 (10.45949) RESOLVED | 10.46729 (10.46742) RESOLVED |
| B, δ/10, √10, 0.003 | 360.3763 (360.3792) RESOLVED | 361.163 (361.1668) RESOLVED | 361.6532 (361.6576) RESOLVED |
| B, δ/30, 0.0126, 0.003 | 3.713444 (3.713474) RESOLVED | 3.713486 (3.713525) RESOLVED | 3.713512 (3.713557) RESOLVED |
| B, δ/30, 0.051, 0.003 | 9.929143 (9.929227) RESOLVED | 9.92931 (9.929419) RESOLVED | 9.929413 (9.929539) RESOLVED |
| B, δ/30, √10, 0.003 | 320.9934 (320.9962) RESOLVED | 320.9905 (320.9942) RESOLVED | 320.9968 (321.001) RESOLVED |
| B, δ/100, 0.0126, 0.003 | 3.701648 (3.701677) RESOLVED | not a key | not a key |
| B, δ/100, 0.051, 0.003 | 9.87965 (9.879734) RESOLVED | not a key | not a key |
| B, δ/100, √10, 0.003 | 317.6461 (317.6489) RESOLVED | not a key | not a key |
| E0, 0.0126, 0.003 | 3.700545 (3.700575) RESOLVED | 3.700548 (3.700587) RESOLVED | 3.70055 (3.700595) RESOLVED |
| E0, 0.051, 0.003 | 9.875115 (9.8752) RESOLVED | 9.875124 (9.875233) RESOLVED | 9.875129 (9.875256) RESOLVED |
| E0, √10, 0.003 | 317.3552 (317.358) RESOLVED | 317.3424 (317.3461) RESOLVED | 317.3426 (317.3469) RESOLVED |
| EC, 0, 0.003 | 1.000002 (1.000006) RESOLVED | 1.000002 (1.000008) RESOLVED | 1.000002 (1.000009) RESOLVED |

![T over the bound against the wall, by reading and coupling, per δ.](../plots/m5_70_T_over_bound.png)

## 6. OW70-R, parts (a) and (b)

The author registered the read "code level, not physics", "At the stated walls (0.5 to 471) and couplings:", word for word:

| Part | The Author's Words |
| --- | --- |
| (a) | "A2, exterior. The energy difference between the walls at 100 and 471 agrees with the zero-coupling exterior within the grid's own convergence error. No term grows as ln R." |
| (b) | "B, exterior. The same difference matches πK_λδ²·ε⁴/(δ⁴+ε⁴)·ln(471/100) within 5 %." |
| (c) | "Size. At ε = δ/10, the excess over the bound shifts from the unweighted term by −2.56 % (A2) and by +2.96 to +2.98 % (B), as your first-order numbers give, within 1 % of that excess." |

OpenWave's readings of the terms the author left open are those of amendment 1 § III: "the zero-coupling exterior" is $`D_C`$; "the grid's own convergence error" is $`e_R`$; (a) agrees when $`\lvert X_{A2} \rvert \le e_{A2} + 10^{-12} T_{A2}(471)`$ and is read only where $`c^{*} / (\pi K_\lambda \delta^2) \le (1 - w(\delta)) / 3`$ (otherwise NOT SENSITIVE ON THESE GRIDS); (b) matches when $`\lvert X_B - F_{19} \rvert \le 0.05 F_{19}`$ and is READABLE only where $`e_B \le 0.05 F_{19}`$. A key's word is CUT, NOT READ, the part's rule word, or the pass or failure word, in that order. The part word is the first of NOT MET, NO KEY READ, PARTLY READ, MET that holds.

### 6.1 Part (a): A2, exterior

| $`K_\lambda / \sqrt{\kappa H}`$ | ε | δ | $`X_{A2}`$ | $`e_{A2}`$ | $`c^{*} / (\pi K_\lambda \delta^2)`$ | Bar $`(1 - w(\delta)) / 3`$ | Word | B's $`X_B`$, The Same Test |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0126 | δ/10 | 0.03 | 7.029e-12 | 2.110e-11 | 3.82e-07 | 3.33e-05 | AGREES | 5.527e-09 (beyond) |
| 0.051 | δ/10 | 0.03 | 2.295e-11 | 6.891e-11 | 3.08e-07 | 3.33e-05 | AGREES | 2.237e-08 (beyond) |
| √10 | δ/10 | 0.03 | 7.049e-10 | 2.117e-09 | 1.53e-07 | 3.33e-05 | AGREES | 1.386e-06 (beyond) |
| 0.0126 | δ/30 | 0.03 | 7.019e-12 | 2.108e-11 | 3.82e-07 | 4.12e-07 | AGREES | 7.518e-11 (beyond) |
| 0.051 | δ/30 | 0.03 | 2.292e-11 | 6.883e-11 | 3.08e-07 | 4.12e-07 | AGREES | 2.988e-10 (beyond) |
| √10 | δ/30 | 0.03 | 7.066e-10 | 2.122e-09 | 1.53e-07 | 4.12e-07 | AGREES | 1.781e-08 (beyond) |
| 0.0126 | δ/10 | 0.01 | 6.639e-13 | 1.993e-12 | 3.25e-07 | 3.33e-05 | AGREES | 6.140e-10 (beyond) |
| 0.051 | δ/10 | 0.01 | 2.082e-12 | 6.251e-12 | 2.52e-07 | 3.33e-05 | AGREES | 2.485e-09 (beyond) |
| √10 | δ/10 | 0.01 | n/a | n/a | n/a | n/a | NOT READ: E-A2-e10-Ksqrt10-d0.01-R100 NOT RESOLVED; E-A2-e10-Ksqrt10-d0.01-R471 NOT RESOLVED | n/a |
| 0.0126 | δ/30 | 0.01 | 6.630e-13 | 1.991e-12 | 3.25e-07 | 4.12e-07 | AGREES | 8.236e-12 (beyond) |
| 0.051 | δ/30 | 0.01 | 2.080e-12 | 6.246e-12 | 2.52e-07 | 4.12e-07 | AGREES | 3.273e-11 (beyond) |
| √10 | δ/30 | 0.01 | n/a | n/a | n/a | n/a | NOT READ: E-A2-e30-Ksqrt10-d0.01-R100 NOT RESOLVED; E-A2-e30-Ksqrt10-d0.01-R471 NOT RESOLVED | n/a |
| 0.0126 | δ/10 | 0.003 | n/a | n/a | n/a | n/a | NOT READ: E-A2-e10-K0.0126-d0.003-R471 NOT RESOLVED | n/a |
| 0.051 | δ/10 | 0.003 | n/a | n/a | n/a | n/a | NOT READ: E-A2-e10-K0.051-d0.003-R471 NOT RESOLVED | n/a |
| √10 | δ/10 | 0.003 | n/a | n/a | n/a | n/a | NOT READ: E-A2-e10-Ksqrt10-d0.003-R100 NOT RESOLVED; E-A2-e10-Ksqrt10-d0.003-R471 NOT RESOLVED | n/a |
| 0.0126 | δ/30 | 0.003 | 4.795e-14 | 1.440e-13 | 2.61e-07 | 4.12e-07 | AGREES | 7.296e-13 (beyond) |
| 0.051 | δ/30 | 0.003 | n/a | n/a | n/a | n/a | NOT READ: E-A2-e30-K0.051-d0.003-R471 NOT RESOLVED | n/a |
| √10 | δ/30 | 0.003 | n/a | n/a | n/a | n/a | NOT READ: E-A2-e30-Ksqrt10-d0.003-R100 NOT RESOLVED; E-A2-e30-Ksqrt10-d0.003-R471 NOT RESOLVED | n/a |

**Part (a): PARTLY READ** (11 AGREES, 7 NOT READ), the same in the record and in the supplementary read (part (a) reads no E0 row). Every key read reads AGREES; the seven NOT READ keys each hold an A2 solve that is NOT CONVERGED. Beside each key, B's row under the same test reads beyond the grid error at every key (the column on the right; C-20).

![Part (a): the A2 exterior difference with its grid error per key, B's same quantity beside.](../plots/m5_70_part_a.png)

### 6.2 Part (b): B, exterior

| $`K_\lambda / \sqrt{\kappa H}`$ | ε | δ | $`X_B`$ | $`F_{19}`$ | $`X_B / F_{19}`$ | $`e_B / F_{19}`$ | Word | Annulus Print (3000), Relative |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0126 | δ/10 | 0.03 | 5.5274e-09 | 5.5203e-09 | 1.00128 | 3.831e-03 | MATCHES | -7.7e-11 |
| 0.051 | δ/10 | 0.03 | 2.2367e-08 | 2.2344e-08 | 1.00103 | 3.098e-03 | MATCHES | -3.1e-10 |
| √10 | δ/10 | 0.03 | 1.3862e-06 | 1.3855e-06 | 1.00052 | 1.562e-03 | MATCHES | -1.9e-08 |
| 0.0126 | δ/30 | 0.03 | 7.5178e-11 | 6.8159e-11 | 1.10299 | 3.092e-01 | NOT READABLE ON THESE GRIDS | -9.5e-13 |
| 0.051 | δ/30 | 0.03 | 2.9881e-10 | 2.7588e-10 | 1.08311 | 2.495e-01 | NOT READABLE ON THESE GRIDS | -3.9e-12 |
| √10 | δ/30 | 0.03 | 1.7813e-08 | 1.7106e-08 | 1.04135 | 1.242e-01 | NOT READABLE ON THESE GRIDS | -2.4e-10 |
| 0.0126 | δ/10 | 0.01 | 6.1403e-10 | 6.1337e-10 | 1.00109 | 3.262e-03 | MATCHES | -7.7e-11 |
| 0.051 | δ/10 | 0.01 | 2.4848e-09 | 2.4827e-09 | 1.00084 | 2.537e-03 | MATCHES | -3.1e-10 |
| √10 | δ/10 | 0.01 | 1.5401e-07 | 1.5394e-07 | 1.00045 | 1.361e-03 | MATCHES | -1.9e-08 |
| 0.0126 | δ/30 | 0.01 | 8.2364e-12 | 7.5732e-12 | 1.08757 | 2.629e-01 | NOT READABLE ON THESE GRIDS | -9.5e-13 |
| 0.051 | δ/30 | 0.01 | 3.2734e-11 | 3.0653e-11 | 1.06789 | 2.038e-01 | NOT READABLE ON THESE GRIDS | -3.9e-12 |
| √10 | δ/30 | 0.01 | 1.9688e-09 | 1.9007e-09 | 1.03586 | 1.077e-01 | NOT READABLE ON THESE GRIDS | -2.4e-10 |
| 0.0126 | δ/10 | 0.003 | 5.5251e-11 | 5.5203e-11 | 1.00088 | 2.629e-03 | MATCHES | -7.7e-11 |
| 0.051 | δ/10 | 0.003 | 2.2359e-10 | 2.2344e-10 | 1.00068 | 2.054e-03 | MATCHES | -3.1e-10 |
| √10 | δ/10 | 0.003 | 1.3860e-08 | 1.3855e-08 | 1.00040 | 1.195e-03 | MATCHES | -1.9e-08 |
| 0.0126 | δ/30 | 0.003 | 7.2956e-13 | 6.8159e-13 | 1.07038 | 2.113e-01 | NOT READABLE ON THESE GRIDS | -9.5e-13 |
| 0.051 | δ/30 | 0.003 | 2.9099e-12 | 2.7588e-12 | 1.05477 | 1.644e-01 | NOT READABLE ON THESE GRIDS | -3.9e-12 |
| √10 | δ/30 | 0.003 | 1.7641e-10 | 1.7106e-10 | 1.03129 | 9.397e-02 | NOT READABLE ON THESE GRIDS | -2.4e-10 |

**Part (b): MET** (9 MATCHES at ε = δ/10, 9 NOT READABLE ON THESE GRIDS at ε = δ/30), the same in the record and in the supplementary read. The print beside (b), never the read: in the solve at the wall 471 the energy of B's term over the annulus from the first node at or beyond 100 to 471 against (23) at the same radii (last column).

![Part (b): X_B against F_19 with the 5 percent window and the grid error.](../plots/m5_70_part_b.png)

## 7. OW70-R, part (c): the size

(c) is taken at every wall of rows E at ε = δ/10, on the 3000-radius ends ($`s_R`$ at 1500 radii in brackets), against $`s^{\mathrm{reg}}`$ = −2.56 (A2), +2.96 (B, δ = 0.03), +2.98 (B, δ = 0.01) (OpenWave's mapping of the author's range); WITHIN ONE POINT when $`\lvert s_R - s^{\mathrm{reg}} \rvert \le 1`$. The column "Strict" is the stricter reading $`\lvert s_R - s^{\mathrm{reg}} \rvert \le 0.01 \lvert s^{\mathrm{reg}} \rvert`$, printed and never scored. "First Order" is $`s_R`$ of the code's functional on the closed form of zero coupling at that wall (3000 radii), the first-order print of each wall.

### 7.1 The keys

The table shows the supplementary read; the column "In The Record" gives each key's word in the record, where every key at δ = 0.03 and 0.01 but the wall 100 reads NOT READ (its E0 key is guarded by C-6).

| Reading | $`K_\lambda / \sqrt{\kappa H}`$ | $`K_\lambda / \delta`$ | δ | Wall | $`s_R`$ | $`s^{\mathrm{reg}}`$ | First Order | Word | In The Record | Strict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A2 | 0.0126 | 0.42 | 0.03 | 0.5 | n/a | -2.56 | -2.4826 | NOT READ: E key NOT RESOLVED | NOT READ | n/a |
| A2 | 0.0126 | 0.42 | 0.03 | 1 | -2.5571 (-2.5571) | -2.56 | -2.5569 | WITHIN ONE POINT | NOT READ | yes |
| A2 | 0.0126 | 0.42 | 0.03 | 2 | -2.5571 (-2.5571) | -2.56 | -2.5569 | WITHIN ONE POINT | NOT READ | yes |
| A2 | 0.0126 | 0.42 | 0.03 | 4 | -2.5571 (-2.5571) | -2.56 | -2.5569 | WITHIN ONE POINT | NOT READ | yes |
| A2 | 0.0126 | 0.42 | 0.03 | 8 | -2.5571 (-2.5571) | -2.56 | -2.5569 | WITHIN ONE POINT | NOT READ | yes |
| A2 | 0.0126 | 0.42 | 0.03 | 15 | -2.5571 (-2.5571) | -2.56 | -2.5569 | WITHIN ONE POINT | NOT READ | yes |
| A2 | 0.0126 | 0.42 | 0.03 | 32 | -2.5571 (-2.5571) | -2.56 | -2.5569 | WITHIN ONE POINT | NOT READ | yes |
| A2 | 0.0126 | 0.42 | 0.03 | 100 | -2.5571 (-2.5571) | -2.56 | -2.5569 | WITHIN ONE POINT | WITHIN ONE POINT | yes |
| A2 | 0.0126 | 0.42 | 0.03 | 128 | -2.5571 (-2.5571) | -2.56 | -2.5569 | WITHIN ONE POINT | NOT READ | yes |
| A2 | 0.0126 | 0.42 | 0.03 | 471 | -2.5571 (-2.5570) | -2.56 | -2.5569 | WITHIN ONE POINT | NOT READ | yes |
| A2 | 0.051 | 1.7 | 0.03 | 0.5 | -2.5484 (-2.5484) | -2.56 | -2.4946 | WITHIN ONE POINT | NOT READ | yes |
| A2 | 0.051 | 1.7 | 0.03 | 1 | -2.6751 (-2.6750) | -2.56 | -2.5570 | WITHIN ONE POINT | NOT READ | no |
| A2 | 0.051 | 1.7 | 0.03 | 2 | -2.6768 (-2.6768) | -2.56 | -2.5570 | WITHIN ONE POINT | NOT READ | no |
| A2 | 0.051 | 1.7 | 0.03 | 4 | -2.6768 (-2.6768) | -2.56 | -2.5570 | WITHIN ONE POINT | NOT READ | no |
| A2 | 0.051 | 1.7 | 0.03 | 8 | -2.6768 (-2.6768) | -2.56 | -2.5570 | WITHIN ONE POINT | NOT READ | no |
| A2 | 0.051 | 1.7 | 0.03 | 15 | -2.6768 (-2.6768) | -2.56 | -2.5570 | WITHIN ONE POINT | NOT READ | no |
| A2 | 0.051 | 1.7 | 0.03 | 32 | -2.6768 (-2.6768) | -2.56 | -2.5570 | WITHIN ONE POINT | NOT READ | no |
| A2 | 0.051 | 1.7 | 0.03 | 100 | -2.6768 (-2.6768) | -2.56 | -2.5570 | WITHIN ONE POINT | WITHIN ONE POINT | no |
| A2 | 0.051 | 1.7 | 0.03 | 128 | -2.6768 (-2.6768) | -2.56 | -2.5570 | WITHIN ONE POINT | NOT READ | no |
| A2 | 0.051 | 1.7 | 0.03 | 471 | -2.6768 (-2.6768) | -2.56 | -2.5570 | WITHIN ONE POINT | NOT READ | no |
| A2 | √10 | 105 | 0.03 | 0.5 | n/a | -2.56 | -2.4985 | NOT READ: E key NOT RESOLVED | NOT READ | n/a |
| A2 | √10 | 105 | 0.03 | 1 | n/a | -2.56 | -2.5570 | NOT READ: E key NOT RESOLVED | NOT READ | n/a |
| A2 | √10 | 105 | 0.03 | 2 | n/a | -2.56 | -2.5570 | NOT READ: E key NOT RESOLVED | NOT READ | n/a |
| A2 | √10 | 105 | 0.03 | 4 | n/a | -2.56 | -2.5570 | NOT READ: E key NOT RESOLVED | NOT READ | n/a |
| A2 | √10 | 105 | 0.03 | 8 | n/a | -2.56 | -2.5570 | NOT READ: E key NOT RESOLVED | NOT READ | n/a |
| A2 | √10 | 105 | 0.03 | 15 | -4.0022 (-4.0022) | -2.56 | -2.5570 | OUTSIDE ONE POINT | NOT READ | no |
| A2 | √10 | 105 | 0.03 | 32 | -4.0022 (-4.0022) | -2.56 | -2.5570 | OUTSIDE ONE POINT | NOT READ | no |
| A2 | √10 | 105 | 0.03 | 100 | -4.0022 (-4.0022) | -2.56 | -2.5570 | OUTSIDE ONE POINT | OUTSIDE ONE POINT | no |
| A2 | √10 | 105 | 0.03 | 128 | -4.0022 (-4.0022) | -2.56 | -2.5570 | OUTSIDE ONE POINT | NOT READ | no |
| A2 | √10 | 105 | 0.03 | 471 | -4.0022 (-4.0022) | -2.56 | -2.5570 | OUTSIDE ONE POINT | NOT READ | no |
| B | 0.0126 | 0.42 | 0.03 | 0.5 | 3.2245 (3.2244) | +2.96 | +2.7776 | WITHIN ONE POINT | NOT READ | no |
| B | 0.0126 | 0.42 | 0.03 | 1 | 3.3096 (3.3095) | +2.96 | +2.8850 | WITHIN ONE POINT | NOT READ | no |
| B | 0.0126 | 0.42 | 0.03 | 2 | 3.3353 (3.3352) | +2.96 | +2.9089 | WITHIN ONE POINT | NOT READ | no |
| B | 0.0126 | 0.42 | 0.03 | 4 | 3.3609 (3.3608) | +2.96 | +2.9329 | WITHIN ONE POINT | NOT READ | no |
| B | 0.0126 | 0.42 | 0.03 | 8 | 3.3865 (3.3865) | +2.96 | +2.9568 | WITHIN ONE POINT | NOT READ | no |
| B | 0.0126 | 0.42 | 0.03 | 15 | 3.4098 (3.4097) | +2.96 | +2.9784 | WITHIN ONE POINT | NOT READ | no |
| B | 0.0126 | 0.42 | 0.03 | 32 | 3.4378 (3.4377) | +2.96 | +3.0046 | WITHIN ONE POINT | NOT READ | no |
| B | 0.0126 | 0.42 | 0.03 | 100 | 3.4800 (3.4799) | +2.96 | +3.0439 | WITHIN ONE POINT | WITHIN ONE POINT | no |
| B | 0.0126 | 0.42 | 0.03 | 128 | 3.4891 (3.4890) | +2.96 | +3.0524 | WITHIN ONE POINT | NOT READ | no |
| B | 0.0126 | 0.42 | 0.03 | 471 | 3.5373 (3.5372) | +2.96 | +3.0973 | WITHIN ONE POINT | NOT READ | no |
| B | 0.051 | 1.7 | 0.03 | 0.5 | 3.7460 (3.7460) | +2.96 | +2.7910 | WITHIN ONE POINT | NOT READ | no |
| B | 0.051 | 1.7 | 0.03 | 1 | 3.9913 (3.9913) | +2.96 | +2.8850 | OUTSIDE ONE POINT | NOT READ | no |
| B | 0.051 | 1.7 | 0.03 | 2 | 4.0234 (4.0234) | +2.96 | +2.9090 | OUTSIDE ONE POINT | NOT READ | no |
| B | 0.051 | 1.7 | 0.03 | 4 | 4.0522 (4.0522) | +2.96 | +2.9329 | OUTSIDE ONE POINT | NOT READ | no |
| B | 0.051 | 1.7 | 0.03 | 8 | 4.0811 (4.0810) | +2.96 | +2.9568 | OUTSIDE ONE POINT | NOT READ | no |
| B | 0.051 | 1.7 | 0.03 | 15 | 4.1072 (4.1072) | +2.96 | +2.9785 | OUTSIDE ONE POINT | NOT READ | no |
| B | 0.051 | 1.7 | 0.03 | 32 | 4.1387 (4.1387) | +2.96 | +3.0046 | OUTSIDE ONE POINT | NOT READ | no |
| B | 0.051 | 1.7 | 0.03 | 100 | 4.1861 (4.1861) | +2.96 | +3.0439 | OUTSIDE ONE POINT | OUTSIDE ONE POINT | no |
| B | 0.051 | 1.7 | 0.03 | 128 | 4.1964 (4.1964) | +2.96 | +3.0524 | OUTSIDE ONE POINT | NOT READ | no |
| B | 0.051 | 1.7 | 0.03 | 471 | 4.2506 (4.2505) | +2.96 | +3.0974 | OUTSIDE ONE POINT | NOT READ | no |
| B | √10 | 105 | 0.03 | 0.5 | 6.4106 (6.4105) | +2.96 | +2.7954 | OUTSIDE ONE POINT | NOT READ | no |
| B | √10 | 105 | 0.03 | 1 | 7.5691 (7.5690) | +2.96 | +2.8850 | OUTSIDE ONE POINT | NOT READ | no |
| B | √10 | 105 | 0.03 | 2 | 8.5315 (8.5315) | +2.96 | +2.9090 | OUTSIDE ONE POINT | NOT READ | no |
| B | √10 | 105 | 0.03 | 4 | 9.0180 (9.0179) | +2.96 | +2.9329 | OUTSIDE ONE POINT | NOT READ | no |
| B | √10 | 105 | 0.03 | 8 | 9.1289 (9.1288) | +2.96 | +2.9568 | OUTSIDE ONE POINT | NOT READ | no |
| B | √10 | 105 | 0.03 | 15 | 9.1769 (9.1768) | +2.96 | +2.9785 | OUTSIDE ONE POINT | NOT READ | no |
| B | √10 | 105 | 0.03 | 32 | 9.2339 (9.2338) | +2.96 | +3.0046 | OUTSIDE ONE POINT | NOT READ | no |
| B | √10 | 105 | 0.03 | 100 | 9.3196 (9.3195) | +2.96 | +3.0439 | OUTSIDE ONE POINT | OUTSIDE ONE POINT | no |
| B | √10 | 105 | 0.03 | 128 | 9.3382 (9.3381) | +2.96 | +3.0524 | OUTSIDE ONE POINT | NOT READ | no |
| B | √10 | 105 | 0.03 | 471 | 9.4362 (9.4361) | +2.96 | +3.0974 | OUTSIDE ONE POINT | NOT READ | no |
| A2 | 0.0126 | 1.26 | 0.01 | 0.5 | -2.6329 (-2.6328) | -2.56 | -2.5570 | WITHIN ONE POINT | NOT READ | no |
| A2 | 0.0126 | 1.26 | 0.01 | 1 | -2.6356 (-2.6356) | -2.56 | -2.5570 | WITHIN ONE POINT | NOT READ | no |
| A2 | 0.0126 | 1.26 | 0.01 | 2 | -2.6356 (-2.6356) | -2.56 | -2.5570 | WITHIN ONE POINT | NOT READ | no |
| A2 | 0.0126 | 1.26 | 0.01 | 4 | -2.6356 (-2.6356) | -2.56 | -2.5570 | WITHIN ONE POINT | NOT READ | no |
| A2 | 0.0126 | 1.26 | 0.01 | 8 | -2.6356 (-2.6356) | -2.56 | -2.5570 | WITHIN ONE POINT | NOT READ | no |
| A2 | 0.0126 | 1.26 | 0.01 | 15 | -2.6356 (-2.6356) | -2.56 | -2.5570 | WITHIN ONE POINT | NOT READ | no |
| A2 | 0.0126 | 1.26 | 0.01 | 32 | -2.6356 (-2.6356) | -2.56 | -2.5570 | WITHIN ONE POINT | NOT READ | no |
| A2 | 0.0126 | 1.26 | 0.01 | 100 | -2.6356 (-2.6356) | -2.56 | -2.5570 | WITHIN ONE POINT | WITHIN ONE POINT | no |
| A2 | 0.0126 | 1.26 | 0.01 | 128 | -2.6356 (-2.6356) | -2.56 | -2.5570 | WITHIN ONE POINT | NOT READ | no |
| A2 | 0.0126 | 1.26 | 0.01 | 471 | -2.6356 (-2.6355) | -2.56 | -2.5570 | WITHIN ONE POINT | NOT READ | no |
| A2 | 0.051 | 5.1 | 0.01 | 0.5 | -2.8676 (-2.8676) | -2.56 | -2.5570 | WITHIN ONE POINT | NOT READ | no |
| A2 | 0.051 | 5.1 | 0.01 | 1 | -2.9109 (-2.9109) | -2.56 | -2.5570 | WITHIN ONE POINT | NOT READ | no |
| A2 | 0.051 | 5.1 | 0.01 | 2 | -2.9115 (-2.9114) | -2.56 | -2.5570 | WITHIN ONE POINT | NOT READ | no |
| A2 | 0.051 | 5.1 | 0.01 | 4 | -2.9115 (-2.9114) | -2.56 | -2.5570 | WITHIN ONE POINT | NOT READ | no |
| A2 | 0.051 | 5.1 | 0.01 | 8 | -2.9115 (-2.9114) | -2.56 | -2.5570 | WITHIN ONE POINT | NOT READ | no |
| A2 | 0.051 | 5.1 | 0.01 | 15 | -2.9115 (-2.9114) | -2.56 | -2.5570 | WITHIN ONE POINT | NOT READ | no |
| A2 | 0.051 | 5.1 | 0.01 | 32 | -2.9115 (-2.9114) | -2.56 | -2.5570 | WITHIN ONE POINT | NOT READ | no |
| A2 | 0.051 | 5.1 | 0.01 | 100 | -2.9115 (-2.9114) | -2.56 | -2.5570 | WITHIN ONE POINT | WITHIN ONE POINT | no |
| A2 | 0.051 | 5.1 | 0.01 | 128 | -2.9115 (-2.9114) | -2.56 | -2.5570 | WITHIN ONE POINT | NOT READ | no |
| A2 | 0.051 | 5.1 | 0.01 | 471 | -2.9115 (-2.9114) | -2.56 | -2.5570 | WITHIN ONE POINT | NOT READ | no |
| A2 | √10 | 316 | 0.01 | 0.5 | n/a | -2.56 | -2.5570 | NOT READ: E key NOT RESOLVED | NOT READ | n/a |
| A2 | √10 | 316 | 0.01 | 1 | n/a | -2.56 | -2.5570 | NOT READ: E key NOT RESOLVED | NOT READ | n/a |
| A2 | √10 | 316 | 0.01 | 2 | n/a | -2.56 | -2.5570 | NOT READ: E key NOT RESOLVED | NOT READ | n/a |
| A2 | √10 | 316 | 0.01 | 4 | n/a | -2.56 | -2.5570 | NOT READ: E key NOT RESOLVED | NOT READ | n/a |
| A2 | √10 | 316 | 0.01 | 8 | n/a | -2.56 | -2.5570 | NOT READ: E key NOT RESOLVED | NOT READ | n/a |
| A2 | √10 | 316 | 0.01 | 15 | n/a | -2.56 | -2.5570 | NOT READ: E key NOT RESOLVED | NOT READ | n/a |
| A2 | √10 | 316 | 0.01 | 32 | n/a | -2.56 | -2.5570 | NOT READ: E key NOT RESOLVED | NOT READ | n/a |
| A2 | √10 | 316 | 0.01 | 100 | n/a | -2.56 | -2.5570 | NOT READ: E key NOT RESOLVED | NOT READ | n/a |
| A2 | √10 | 316 | 0.01 | 128 | n/a | -2.56 | -2.5570 | NOT READ: E key NOT RESOLVED | NOT READ | n/a |
| A2 | √10 | 316 | 0.01 | 471 | n/a | -2.56 | -2.5570 | NOT READ: E key NOT RESOLVED | NOT READ | n/a |
| B | 0.0126 | 1.26 | 0.01 | 0.5 | 3.7964 (3.7964) | +2.98 | +2.8801 | WITHIN ONE POINT | NOT READ | no |
| B | 0.0126 | 1.26 | 0.01 | 1 | 3.8290 (3.8290) | +2.98 | +2.9040 | WITHIN ONE POINT | NOT READ | no |
| B | 0.0126 | 1.26 | 0.01 | 2 | 3.8570 (3.8569) | +2.98 | +2.9279 | WITHIN ONE POINT | NOT READ | no |
| B | 0.0126 | 1.26 | 0.01 | 4 | 3.8849 (3.8848) | +2.98 | +2.9518 | WITHIN ONE POINT | NOT READ | no |
| B | 0.0126 | 1.26 | 0.01 | 8 | 3.9128 (3.9128) | +2.98 | +2.9757 | WITHIN ONE POINT | NOT READ | no |
| B | 0.0126 | 1.26 | 0.01 | 15 | 3.9382 (3.9381) | +2.98 | +2.9974 | WITHIN ONE POINT | NOT READ | no |
| B | 0.0126 | 1.26 | 0.01 | 32 | 3.9687 (3.9686) | +2.98 | +3.0235 | WITHIN ONE POINT | NOT READ | no |
| B | 0.0126 | 1.26 | 0.01 | 100 | 4.0146 (4.0145) | +2.98 | +3.0628 | OUTSIDE ONE POINT | OUTSIDE ONE POINT | no |
| B | 0.0126 | 1.26 | 0.01 | 128 | 4.0246 (4.0245) | +2.98 | +3.0714 | OUTSIDE ONE POINT | NOT READ | no |
| B | 0.0126 | 1.26 | 0.01 | 471 | 4.0771 (4.0770) | +2.98 | +3.1163 | OUTSIDE ONE POINT | NOT READ | no |
| B | 0.051 | 5.1 | 0.01 | 0.5 | 4.7897 (4.7897) | +2.98 | +2.8801 | OUTSIDE ONE POINT | NOT READ | no |
| B | 0.051 | 5.1 | 0.01 | 1 | 4.9172 (4.9172) | +2.98 | +2.9040 | OUTSIDE ONE POINT | NOT READ | no |
| B | 0.051 | 5.1 | 0.01 | 2 | 4.9518 (4.9517) | +2.98 | +2.9279 | OUTSIDE ONE POINT | NOT READ | no |
| B | 0.051 | 5.1 | 0.01 | 4 | 4.9850 (4.9850) | +2.98 | +2.9518 | OUTSIDE ONE POINT | NOT READ | no |
| B | 0.051 | 5.1 | 0.01 | 8 | 5.0182 (5.0182) | +2.98 | +2.9757 | OUTSIDE ONE POINT | NOT READ | no |
| B | 0.051 | 5.1 | 0.01 | 15 | 5.0484 (5.0483) | +2.98 | +2.9974 | OUTSIDE ONE POINT | NOT READ | no |
| B | 0.051 | 5.1 | 0.01 | 32 | 5.0847 (5.0847) | +2.98 | +3.0235 | OUTSIDE ONE POINT | NOT READ | no |
| B | 0.051 | 5.1 | 0.01 | 100 | 5.1393 (5.1393) | +2.98 | +3.0628 | OUTSIDE ONE POINT | OUTSIDE ONE POINT | no |
| B | 0.051 | 5.1 | 0.01 | 128 | 5.1512 (5.1511) | +2.98 | +3.0714 | OUTSIDE ONE POINT | NOT READ | no |
| B | 0.051 | 5.1 | 0.01 | 471 | 5.2137 (5.2136) | +2.98 | +3.1163 | OUTSIDE ONE POINT | NOT READ | no |
| B | √10 | 316 | 0.01 | 0.5 | 8.3023 (8.3023) | +2.98 | +2.8801 | OUTSIDE ONE POINT | NOT READ | no |
| B | √10 | 316 | 0.01 | 1 | 9.5120 (9.5119) | +2.98 | +2.9040 | OUTSIDE ONE POINT | NOT READ | no |
| B | √10 | 316 | 0.01 | 2 | 10.5182 (10.5181) | +2.98 | +2.9279 | OUTSIDE ONE POINT | NOT READ | no |
| B | √10 | 316 | 0.01 | 4 | 11.0291 (11.0290) | +2.98 | +2.9518 | OUTSIDE ONE POINT | NOT READ | no |
| B | √10 | 316 | 0.01 | 8 | 11.1501 (11.1500) | +2.98 | +2.9757 | OUTSIDE ONE POINT | NOT READ | no |
| B | √10 | 316 | 0.01 | 15 | 11.2055 (11.2054) | +2.98 | +2.9974 | OUTSIDE ONE POINT | NOT READ | no |
| B | √10 | 316 | 0.01 | 32 | 11.2713 (11.2712) | +2.98 | +3.0235 | OUTSIDE ONE POINT | NOT READ | no |
| B | √10 | 316 | 0.01 | 100 | 11.3703 (11.3702) | +2.98 | +3.0628 | OUTSIDE ONE POINT | OUTSIDE ONE POINT | no |
| B | √10 | 316 | 0.01 | 128 | 11.3918 (11.3917) | +2.98 | +3.0714 | OUTSIDE ONE POINT | NOT READ | no |
| B | √10 | 316 | 0.01 | 471 | 11.5050 (11.5048) | +2.98 | +3.1163 | OUTSIDE ONE POINT | NOT READ | no |

### 7.2 The part word

**Part (c): NOT MET** in the record (6 OUTSIDE ONE POINT, 5 WITHIN ONE POINT, 109 NOT READ) and in the supplementary read (47, 57 and 16). The 16 NOT READ keys each hold an A2 solve NOT CONVERGED. The sentence amendment 1 § III prescribes: "the first-order numbers do not describe the relaxed line at the listed keys".

### 7.3 The listed keys

The 47 keys of the supplementary read; the six of the record are marked in the last column (in bold).

| Reading | $`K_\lambda / \sqrt{\kappa H}`$ | $`K_\lambda / (\delta \sqrt{\kappa H})`$ | δ | Wall | $`s_R`$ | In The Record |
| --- | --- | --- | --- | --- | --- | --- |
| A2 | √10 | 105.4 | 0.03 | 15 | -4.0022 | NOT READ |
| A2 | √10 | 105.4 | 0.03 | 32 | -4.0022 | NOT READ |
| A2 | √10 | 105.4 | 0.03 | 100 | -4.0022 | **OUTSIDE ONE POINT** |
| A2 | √10 | 105.4 | 0.03 | 128 | -4.0022 | NOT READ |
| A2 | √10 | 105.4 | 0.03 | 471 | -4.0022 | NOT READ |
| B | 0.051 | 1.7 | 0.03 | 1 | 3.9913 | NOT READ |
| B | 0.051 | 1.7 | 0.03 | 2 | 4.0234 | NOT READ |
| B | 0.051 | 1.7 | 0.03 | 4 | 4.0522 | NOT READ |
| B | 0.051 | 1.7 | 0.03 | 8 | 4.0811 | NOT READ |
| B | 0.051 | 1.7 | 0.03 | 15 | 4.1072 | NOT READ |
| B | 0.051 | 1.7 | 0.03 | 32 | 4.1387 | NOT READ |
| B | 0.051 | 1.7 | 0.03 | 100 | 4.1861 | **OUTSIDE ONE POINT** |
| B | 0.051 | 1.7 | 0.03 | 128 | 4.1964 | NOT READ |
| B | 0.051 | 1.7 | 0.03 | 471 | 4.2506 | NOT READ |
| B | √10 | 105.4 | 0.03 | 0.5 | 6.4106 | NOT READ |
| B | √10 | 105.4 | 0.03 | 1 | 7.5691 | NOT READ |
| B | √10 | 105.4 | 0.03 | 2 | 8.5315 | NOT READ |
| B | √10 | 105.4 | 0.03 | 4 | 9.0180 | NOT READ |
| B | √10 | 105.4 | 0.03 | 8 | 9.1289 | NOT READ |
| B | √10 | 105.4 | 0.03 | 15 | 9.1769 | NOT READ |
| B | √10 | 105.4 | 0.03 | 32 | 9.2339 | NOT READ |
| B | √10 | 105.4 | 0.03 | 100 | 9.3196 | **OUTSIDE ONE POINT** |
| B | √10 | 105.4 | 0.03 | 128 | 9.3382 | NOT READ |
| B | √10 | 105.4 | 0.03 | 471 | 9.4362 | NOT READ |
| B | 0.0126 | 1.26 | 0.01 | 100 | 4.0146 | **OUTSIDE ONE POINT** |
| B | 0.0126 | 1.26 | 0.01 | 128 | 4.0246 | NOT READ |
| B | 0.0126 | 1.26 | 0.01 | 471 | 4.0771 | NOT READ |
| B | 0.051 | 5.1 | 0.01 | 0.5 | 4.7897 | NOT READ |
| B | 0.051 | 5.1 | 0.01 | 1 | 4.9172 | NOT READ |
| B | 0.051 | 5.1 | 0.01 | 2 | 4.9518 | NOT READ |
| B | 0.051 | 5.1 | 0.01 | 4 | 4.9850 | NOT READ |
| B | 0.051 | 5.1 | 0.01 | 8 | 5.0182 | NOT READ |
| B | 0.051 | 5.1 | 0.01 | 15 | 5.0484 | NOT READ |
| B | 0.051 | 5.1 | 0.01 | 32 | 5.0847 | NOT READ |
| B | 0.051 | 5.1 | 0.01 | 100 | 5.1393 | **OUTSIDE ONE POINT** |
| B | 0.051 | 5.1 | 0.01 | 128 | 5.1512 | NOT READ |
| B | 0.051 | 5.1 | 0.01 | 471 | 5.2137 | NOT READ |
| B | √10 | 316.2 | 0.01 | 0.5 | 8.3023 | NOT READ |
| B | √10 | 316.2 | 0.01 | 1 | 9.5120 | NOT READ |
| B | √10 | 316.2 | 0.01 | 2 | 10.5182 | NOT READ |
| B | √10 | 316.2 | 0.01 | 4 | 11.0291 | NOT READ |
| B | √10 | 316.2 | 0.01 | 8 | 11.1501 | NOT READ |
| B | √10 | 316.2 | 0.01 | 15 | 11.2055 | NOT READ |
| B | √10 | 316.2 | 0.01 | 32 | 11.2713 | NOT READ |
| B | √10 | 316.2 | 0.01 | 100 | 11.3703 | **OUTSIDE ONE POINT** |
| B | √10 | 316.2 | 0.01 | 128 | 11.3918 | NOT READ |
| B | √10 | 316.2 | 0.01 | 471 | 11.5050 | NOT READ |

The six keys at the wall 100 read the same in the record and in the supplementary read. B's first-order shift moves with the wall (+3.044 at 100 and δ = 0.03, +3.063 at δ = 0.01, against the registered numbers of the wall 8), as amendment 1 § III writes ("B's moves with it"); the words are scored against the registered numbers, as the rule says.

### 7.4 δ = 0.003, printed and not scored

The shifts at δ = 0.003 at the walls 8, 100 and 471, beside the first-order value of each wall printed by the code on the closed form (3000 radii; B's moves with the wall, amendment § IV: +2.9965 at 8, +3.0836 at 100, +3.1371 at 471 in the continuum; A2's is −2.5570 at every wall). The same in the record and in the supplementary read (δ = 0.003 reads no key guarded by C-6).

| Reading | $`K_\lambda / \sqrt{\kappa H}`$ | Wall | $`s_R`$ (3000) | First Order, This Wall | Word |
| --- | --- | --- | --- | --- | --- |
| A2 | 0.0126 | 8 | -2.8608 | -2.5570 | PRINT ONLY (not scored at δ = 0.003) |
| A2 | 0.0126 | 100 | -2.8608 | -2.5570 | PRINT ONLY (not scored at δ = 0.003) |
| A2 | 0.0126 | 471 | n/a | -2.5570 | PRINT ONLY: NOT READ |
| A2 | 0.051 | 8 | -3.2955 | -2.5570 | PRINT ONLY (not scored at δ = 0.003) |
| A2 | 0.051 | 100 | -3.2955 | -2.5570 | PRINT ONLY (not scored at δ = 0.003) |
| A2 | 0.051 | 471 | n/a | -2.5570 | PRINT ONLY: NOT READ |
| A2 | √10 | 8 | n/a | -2.5570 | PRINT ONLY: NOT READ |
| A2 | √10 | 100 | n/a | -2.5570 | PRINT ONLY: NOT READ |
| A2 | √10 | 471 | n/a | -2.5570 | PRINT ONLY: NOT READ |
| B | 0.0126 | 8 | 4.8600 | +2.9965 | PRINT ONLY (not scored at δ = 0.003) |
| B | 0.0126 | 100 | 4.9779 | +3.0836 | PRINT ONLY (not scored at δ = 0.003) |
| B | 0.0126 | 471 | 5.0502 | +3.1371 | PRINT ONLY (not scored at δ = 0.003) |
| B | 0.051 | 8 | 6.4380 | +2.9965 | PRINT ONLY (not scored at δ = 0.003) |
| B | 0.051 | 100 | 6.5831 | +3.0836 | PRINT ONLY (not scored at δ = 0.003) |
| B | 0.051 | 471 | 6.6721 | +3.1371 | PRINT ONLY (not scored at δ = 0.003) |
| B | √10 | 8 | 13.5990 | +2.9965 | PRINT ONLY (not scored at δ = 0.003) |
| B | √10 | 100 | 13.8523 | +3.0836 | PRINT ONLY (not scored at δ = 0.003) |
| B | √10 | 471 | 14.0072 | +3.1371 | PRINT ONLY (not scored at δ = 0.003) |

![Part (c), the supplementary read: s_R against the registered numbers by wall and coupling, the first-order value of each wall drawn. The record reads the wall 100 only at δ = 0.03 and 0.01.](../plots/m5_70_part_c.png)

## 8. The prints (no word)

### 8.1 The trend toward ε = 0 (amendment § V; plan § 7)

At the wall 8: the sizes $`T_\varepsilon - T_0`$ at ε = δ/10, δ/30, δ/100 (3000 radii) and $`p_\varepsilon`$ between neighbors. A size reads only where its E key and its E0 key read RESOLVED. The table shows the supplementary read; in the record the lines at δ = 0.03 and 0.01 read NOT READ (their E0 keys are guarded by C-6) and only the lines at δ = 0.003 read (last column). The change of each size between the grids (1500 less 3000) is in brackets.

| Reading | $`K_\lambda / \sqrt{\kappa H}`$ | δ | $`T_{\delta/10} - T_0`$ (Change Between Grids) | $`T_{\delta/30} - T_0`$ | $`T_{\delta/100} - T_0`$ | $`p_\varepsilon`$, δ/10 To δ/30 | $`p_\varepsilon`$, δ/30 To δ/100 | Reads In The Record |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A2 | 0.0126 | 0.03 | -2.4624e-07 (1.6e-13) | -2.8624e-08 (1.3e-14) | -2.6266e-09 (8.9e-16) | 1.959 | 1.984 | no (NOT READ) |
| A2 | 0.051 | 0.03 | -9.2771e-07 (4.7e-13) | -1.1050e-07 (5.3e-14) | -1.0308e-08 (4.1e-15) | 1.937 | 1.970 | no (NOT READ) |
| A2 | √10 | 0.03 | NOT READ | NOT READ | -6.1016e-07 (2.5e-13) | n/a | n/a | no (NOT READ) |
| B | 0.0126 | 0.03 | 3.2610e-07 (3.7e-13) | 3.3847e-08 (2.1e-14) | 2.9793e-09 (1.2e-15) | 2.062 | 2.018 | no (NOT READ) |
| B | 0.051 | 0.03 | 1.4144e-06 (2.0e-12) | 1.4356e-07 (1.2e-13) | 1.2431e-08 (7.2e-15) | 2.082 | 2.032 | no (NOT READ) |
| B | √10 | 0.03 | 1.0851e-04 (2.1e-10) | 9.8295e-06 (1.3e-11) | 8.0811e-07 (6.7e-13) | 2.186 | 2.075 | no (NOT READ) |
| A2 | 0.0126 | 0.01 | -2.5884e-08 (1.4e-14) | -3.0625e-09 (1.5e-15) | -2.8458e-10 (1.1e-16) | 1.943 | 1.973 | no (NOT READ) |
| A2 | 0.051 | 0.01 | -9.7274e-08 (2.6e-14) | -1.1905e-08 (5.3e-15) | -1.1260e-09 (4.6e-16) | 1.912 | 1.959 | no (NOT READ) |
| B | 0.0126 | 0.01 | 3.8427e-08 (5.1e-14) | 3.9059e-09 (3.1e-15) | 3.3934e-10 (1.9e-16) | 2.081 | 2.029 | no (NOT READ) |
| B | 0.051 | 0.01 | 1.6766e-07 (2.7e-13) | 1.6474e-08 (1.6e-14) | 1.4049e-09 (9.3e-16) | 2.112 | 2.045 | no (NOT READ) |
| B | √10 | 0.01 | 1.2749e-05 (2.6e-11) | 1.1165e-06 (1.5e-12) | 9.0572e-08 (7.9e-14) | 2.217 | 2.086 | no (NOT READ) |
| A2 | 0.0126 | 0.003 | -2.1844e-09 (6.9e-16) | -2.6602e-10 (1.2e-16) | -2.5102e-11 (1.0e-17) | 1.917 | 1.961 | yes |
| A2 | 0.051 | 0.003 | -8.2697e-09 (-2.2e-16) | -1.0429e-09 (4.1e-16) | -9.9971e-11 (4.1e-17) | 1.885 | 1.948 | yes |
| B | 0.0126 | 0.003 | 3.7109e-09 (5.7e-15) | 3.6469e-10 (3.5e-16) | 3.1159e-11 (2.0e-17) | 2.112 | 2.043 | yes |
| B | 0.051 | 0.003 | 1.6155e-08 (2.8e-14) | 1.5276e-09 (1.7e-15) | 1.2821e-10 (9.4e-17) | 2.147 | 2.058 | yes |
| B | √10 | 0.003 | 1.2164e-06 (2.5e-12) | 1.0287e-07 (1.5e-13) | 8.2240e-09 (7.5e-15) | 2.248 | 2.098 | yes |

A2 at √10 gives no exponent at any δ (its E keys at the wall 8 read NOT RESOLVED, except δ/100 at δ = 0.03). The two-ε read of plan § 7 (the sizes at δ/10 and δ/30 and their exponent, at every wall) reads on 152 of its 180 key triples in the supplementary read and on 59 in the record (all at δ = 0.003); the values at every wall are under the key `prints.eps_two` of the summary JSON.

![The trend toward ε = 0 at the wall 8, the supplementary read (the record reads the lines at δ = 0.003 only).](../plots/m5_70_eps_trend.png)

### 8.2 The scaling in δ (amendment § V)

$`T / T_{\mathrm{b}}`$ at δ = 0.03, 0.01, 0.003 (3000 radii) and $`p_\delta`$ of $`T`$ and of $`T - T_{\mathrm{b}}`$ between neighbors; a value is given where its key reads RESOLVED, and $`p_\delta`$ where both of its keys do. The tables show the supplementary read; in the record the E0 series at δ = 0.03 and 0.01 read NOT READ (C-6), and with them their $`p_\delta`$; every other entry is the same in both.

| Wall | Series | δ = 0.03 | δ = 0.01 | δ = 0.003 | $`p_\delta`$ 0.03 To 0.01: $`T`$; $`T - T_{\mathrm{b}}`$ | $`p_\delta`$ 0.01 To 0.003 |
| --- | --- | --- | --- | --- | --- | --- |
| 8 | A2 δ/10, 0.0126 | 1.33186 | 1.9131 | 3.62329 | 2.6704; 2.0787 | 2.4695; 2.1235 |
| 8 | A2 δ/10, 0.051 | 2.19292 | 4.09761 | 9.58263 | 2.4309; 2.1314 | 2.2944; 2.1535 |
| 8 | A2 δ/10, √10 | NOT RESOLVED | NOT RESOLVED | NOT RESOLVED | n/a | n/a |
| 8 | A2 δ/30, 0.0126 | 1.33956 | 1.93489 | 3.69114 | 2.6653; 2.0781 | 2.4635; 2.1218 |
| 8 | A2 δ/30, 0.051 | 2.22183 | 4.17913 | 9.83823 | 2.4249; 2.1296 | 2.2889; 2.1507 |
| 8 | A2 δ/30, √10 | NOT RESOLVED | NOT RESOLVED | NOT RESOLVED | n/a | n/a |
| 8 | A2 δ/100, 0.0126 | 1.34048 | 1.93755 | 3.69966 | 2.6647; 2.0780 | 2.4628; 2.1216 |
| 8 | A2 δ/100, 0.051 | 2.22537 | 4.18943 | 9.87158 | 2.4241; 2.1293 | 2.2881; 2.1503 |
| 8 | A2 δ/100, √10 | 43.0167 | NOT RESOLVED | NOT RESOLVED | n/a | n/a |
| 8 | B δ/10, 0.0126 | 1.3521 | 1.97451 | 3.83179 | 2.6553; 2.0734 | 2.4493; 2.1140 |
| 8 | B δ/10, 0.051 | 2.27576 | 4.35061 | 10.4465 | 2.4102; 2.1211 | 2.2724; 2.1391 |
| 8 | B δ/10, √10 | 46.8759 | 122.357 | 360.376 | 2.1267; 2.1145 | 2.1028; 2.0983 |
| 8 | B δ/30, 0.0126 | 1.34177 | 1.94155 | 3.71344 | 2.6637; 2.0776 | 2.4614; 2.1209 |
| 8 | B δ/30, 0.051 | 2.23081 | 4.20623 | 9.92914 | 2.4227; 2.1285 | 2.2866; 2.1493 |
| 8 | B δ/30, √10 | 43.3859 | 111.25 | 320.993 | 2.1429; 2.1299 | 2.1199; 2.1150 |
| 8 | B δ/100, 0.0126 | 1.34067 | 1.93814 | 3.70165 | 2.6645; 2.0779 | 2.4626; 2.1215 |
| 8 | B δ/100, 0.051 | 2.22617 | 4.19184 | 9.87965 | 2.4239; 2.1292 | 2.2879; 2.1502 |
| 8 | B δ/100, √10 | 43.0668 | 110.27 | 317.646 | 2.1442; 2.1311 | 2.1212; 2.1163 |
| 8 | E0, 0.0126 | 1.34057 | 1.93782 | 3.70055 | 2.6646; 2.0780 | 2.4627; 2.1215 |
| 8 | E0, 0.051 | 2.22573 | 4.1905 | 9.87512 | 2.4241; 2.1292 | 2.2880; 2.1503 |
| 8 | E0, √10 | 43.0383 | 110.183 | 317.355 | 2.1443; 2.1312 | 2.1213; 2.1164 |
| 8 | EC | 1 | 1 | 1 | 3.0000; 3.0000 | 3.0000; 3.0000 |
| 471 | A2 δ/10, 0.0126 | 1.33186 | 1.9131 | NOT RESOLVED | 2.6704; 2.0787 | n/a |
| 471 | A2 δ/10, 0.051 | 2.19292 | 4.09762 | NOT RESOLVED | 2.4309; 2.1314 | n/a |
| 471 | A2 δ/10, √10 | 41.3534 | NOT RESOLVED | NOT RESOLVED | n/a | n/a |
| 471 | A2 δ/30, 0.0126 | 1.33956 | 1.9349 | 3.69114 | 2.6653; 2.0781 | 2.4635; 2.1218 |
| 471 | A2 δ/30, 0.051 | 2.22183 | 4.17914 | NOT RESOLVED | 2.4249; 2.1296 | n/a |
| 471 | A2 δ/30, √10 | 42.8146 | NOT RESOLVED | NOT RESOLVED | n/a | n/a |
| 471 | B δ/10, 0.0126 | 1.35262 | 1.97606 | 3.83693 | 2.6550; 2.0733 | 2.4488; 2.1138 |
| 471 | B δ/10, 0.051 | 2.27784 | 4.35685 | 10.4673 | 2.4097; 2.1209 | 2.2720; 2.1388 |
| 471 | B δ/10, √10 | 47.0024 | 122.739 | 361.653 | 2.1263; 2.1142 | 2.1025; 2.0980 |
| 471 | B δ/30, 0.0126 | 1.34177 | 1.94157 | 3.71351 | 2.6637; 2.0776 | 2.4614; 2.1209 |
| 471 | B δ/30, 0.051 | 2.23084 | 4.20632 | 9.92941 | 2.4227; 2.1285 | 2.2866; 2.1493 |
| 471 | B δ/30, √10 | 43.3851 | 111.249 | 320.997 | 2.1429; 2.1299 | 2.1199; 2.1150 |
| 471 | E0, 0.0126 | 1.34057 | 1.93782 | 3.70055 | 2.6646; 2.0780 | 2.4627; 2.1215 |
| 471 | E0, 0.051 | 2.22574 | 4.19051 | 9.87513 | 2.4241; 2.1292 | 2.2880; 2.1503 |
| 471 | E0, √10 | 43.0358 | 110.178 | 317.343 | 2.1443; 2.1312 | 2.1213; 2.1164 |
| 471 | EC | 1 | 1 | 1 | 3.0000; 3.0000 | 3.0000; 3.0000 |

$`T`$ and $`T - T_{\mathrm{b}}`$ per unit length (3000 radii), the other two prints of amendment § V:

| Wall | Series | δ = 0.03: $`T`$; $`T - T_{\mathrm{b}}`$ | δ = 0.01 | δ = 0.003 |
| --- | --- | --- | --- | --- |
| 8 | A2 δ/10, 0.0126 | 3.765745e-05; 9.383112e-06 | 2.003395e-06; 9.561971e-07 | 1.024461e-07; 7.417173e-08 |
| 8 | A2 δ/10, 0.051 | 6.200341e-05; 3.372908e-05 | 4.291009e-06; 3.243811e-06 | 2.709426e-07; 2.426683e-07 |
| 8 | A2 δ/10, √10 | NOT RESOLVED | NOT RESOLVED | NOT RESOLVED |
| 8 | A2 δ/30, 0.0126 | 3.787506e-05; 9.600725e-06 | 2.026216e-06; 9.790184e-07 | 1.043644e-07; 7.609011e-08 |
| 8 | A2 δ/30, 0.051 | 6.282062e-05; 3.454629e-05 | 4.376378e-06; 3.329181e-06 | 2.781695e-07; 2.498951e-07 |
| 8 | A2 δ/30, √10 | NOT RESOLVED | NOT RESOLVED | NOT RESOLVED |
| 8 | A2 δ/100, 0.0126 | 3.790106e-05; 9.626722e-06 | 2.028994e-06; 9.817964e-07 | 1.046054e-07; 7.633102e-08 |
| 8 | A2 δ/100, 0.051 | 6.292081e-05; 3.464648e-05 | 4.387157e-06; 3.339959e-06 | 2.791123e-07; 2.508380e-07 |
| 8 | A2 δ/100, √10 | 1.216268e-03; 1.187994e-03 | NOT RESOLVED | NOT RESOLVED |
| 8 | B δ/10, 0.0126 | 3.822978e-05; 9.955451e-06 | 2.067706e-06; 1.020508e-06 | 1.083414e-07; 8.006707e-08 |
| 8 | B δ/10, 0.051 | 6.434549e-05; 3.607115e-05 | 4.555947e-06; 3.508749e-06 | 2.953677e-07; 2.670933e-07 |
| 8 | B δ/10, √10 | 1.325384e-03; 1.297110e-03 | 1.281325e-04; 1.270853e-04 | 1.018940e-05; 1.016113e-05 |
| 8 | B δ/30, 0.0126 | 3.793753e-05; 9.663196e-06 | 2.033184e-06; 9.859868e-07 | 1.049951e-07; 7.672081e-08 |
| 8 | B δ/30, 0.051 | 6.307468e-05; 3.480035e-05 | 4.404757e-06; 3.357560e-06 | 2.807399e-07; 2.524656e-07 |
| 8 | B δ/30, √10 | 1.226708e-03; 1.198433e-03 | 1.165004e-04; 1.154532e-04 | 9.075875e-06; 9.047600e-06 |
| 8 | B δ/100, 0.0126 | 3.790666e-05; 9.632328e-06 | 2.029618e-06; 9.824203e-07 | 1.046616e-07; 7.638728e-08 |
| 8 | B δ/100, 0.051 | 6.294355e-05; 3.466922e-05 | 4.389688e-06; 3.342490e-06 | 2.793405e-07; 2.510662e-07 |
| 8 | B δ/100, √10 | 1.217686e-03; 1.189412e-03 | 1.154744e-04; 1.144272e-04 | 8.981230e-06; 8.952956e-06 |
| 8 | E0, 0.0126 | 3.790368e-05; 9.629349e-06 | 2.029278e-06; 9.820809e-07 | 1.046305e-07; 7.635613e-08 |
| 8 | E0, 0.051 | 6.293112e-05; 3.465678e-05 | 4.388283e-06; 3.341085e-06 | 2.792123e-07; 2.509380e-07 |
| 8 | E0, √10 | 1.216878e-03; 1.188604e-03 | 1.153838e-04; 1.143366e-04 | 8.973006e-06; 8.944732e-06 |
| 8 | EC | 2.827438e-05; 4.337678e-11 | 1.047199e-06; 1.606547e-12 | 2.827438e-08; 4.337678e-14 |
| 471 | A2 δ/10, 0.0126 | 3.765749e-05; 9.383151e-06 | 2.003397e-06; 9.561995e-07 | NOT RESOLVED |
| 471 | A2 δ/10, 0.051 | 6.200349e-05; 3.372916e-05 | 4.291015e-06; 3.243817e-06 | NOT RESOLVED |
| 471 | A2 δ/10, √10 | 1.169241e-03; 1.140967e-03 | NOT RESOLVED | NOT RESOLVED |
| 471 | A2 δ/30, 0.0126 | 3.787510e-05; 9.600764e-06 | 2.026218e-06; 9.790209e-07 | 1.043646e-07; 7.609025e-08 |
| 471 | A2 δ/30, 0.051 | 6.282070e-05; 3.454637e-05 | 4.376384e-06; 3.329187e-06 | NOT RESOLVED |
| 471 | A2 δ/30, √10 | 1.210556e-03; 1.182281e-03 | NOT RESOLVED | NOT RESOLVED |
| 471 | B δ/10, 0.0126 | 3.824434e-05; 9.970007e-06 | 2.069321e-06; 1.022124e-06 | 1.084867e-07; 8.021238e-08 |
| 471 | B δ/10, 0.051 | 6.440433e-05; 3.612999e-05 | 4.562482e-06; 3.515284e-06 | 2.959557e-07; 2.676813e-07 |
| 471 | B δ/10, √10 | 1.328961e-03; 1.300687e-03 | 1.285322e-04; 1.274850e-04 | 1.022550e-05; 1.019723e-05 |
| 471 | B δ/30, 0.0126 | 3.793775e-05; 9.663414e-06 | 2.033207e-06; 9.860092e-07 | 1.049971e-07; 7.672274e-08 |
| 471 | B δ/30, 0.051 | 6.307548e-05; 3.480115e-05 | 4.404844e-06; 3.357646e-06 | 2.807475e-07; 2.524732e-07 |
| 471 | B δ/30, √10 | 1.226684e-03; 1.198409e-03 | 1.165000e-04; 1.154528e-04 | 9.075970e-06; 9.047696e-06 |
| 471 | E0, 0.0126 | 3.790372e-05; 9.629388e-06 | 2.029281e-06; 9.820834e-07 | 1.046306e-07; 7.635627e-08 |
| 471 | E0, 0.051 | 6.293120e-05; 3.465686e-05 | 4.388289e-06; 3.341091e-06 | 2.792127e-07; 2.509384e-07 |
| 471 | E0, √10 | 1.216809e-03; 1.188535e-03 | 1.153784e-04; 1.143312e-04 | 8.972651e-06; 8.944377e-06 |
| 471 | EC | 2.827440e-05; 6.498149e-11 | 1.047200e-06; 2.406722e-12 | 2.827440e-08; 6.498149e-14 |

![The scaling in δ at the walls 8 and 471, keys reading RESOLVED in the supplementary read (the record lacks the E0 series at δ = 0.03 and 0.01, not drawn here).](../plots/m5_70_delta_scaling.png)

### 8.3 The print of amendment § IX

Per coupling and ε, at δ = 0.03, 0.01, 0.003: $`X_{A2}`$ on the 3000-radius ends with the 1500-radius value in brackets, $`\pm e_{A2}`$; the coefficient $`X_{A2} / (\pi K_\lambda \delta^2 \ln 4.71)`$; the word of part (a). The amendment's caveat: where part (a) AGREES at each δ, the print shows a zero within the grids' error at each δ and no trend can be fitted.

| $`K_\lambda / \sqrt{\kappa H}`$ | ε | δ = 0.03 | δ = 0.01 | δ = 0.003 |
| --- | --- | --- | --- | --- |
| 0.0126 | δ/10 | 7.03e-12 (2.81e-11) ± 2.1e-11; 1.27e-07; AGREES | 6.64e-13 (2.66e-12) ± 2.0e-12; 1.08e-07; AGREES | NOT READ |
| 0.0126 | δ/30 | 7.02e-12 (2.81e-11) ± 2.1e-11; 1.27e-07; AGREES | 6.63e-13 (2.65e-12) ± 2.0e-12; 1.08e-07; AGREES | 4.80e-14 (1.92e-13) ± 1.4e-13; 8.69e-08; AGREES |
| 0.051 | δ/10 | 2.30e-11 (9.19e-11) ± 6.9e-11; 1.03e-07; AGREES | 2.08e-12 (8.33e-12) ± 6.3e-12; 8.38e-08; AGREES | NOT READ |
| 0.051 | δ/30 | 2.29e-11 (9.18e-11) ± 6.9e-11; 1.03e-07; AGREES | 2.08e-12 (8.33e-12) ± 6.2e-12; 8.38e-08; AGREES | NOT READ |
| √10 | δ/10 | 7.05e-10 (2.82e-09) ± 2.1e-09; 5.09e-08; AGREES | NOT READ | NOT READ |
| √10 | δ/30 | 7.07e-10 (2.83e-09) ± 2.1e-09; 5.10e-08; AGREES | NOT READ | NOT READ |

Where it reads, $`\lvert X_{A2} \rvert`$ is under its grid error $`e_{A2}`$ at every key, so each entry is a zero within the error. One line reads at all three δ: 0.0126 at ε = δ/30 (AGREES at 0.03, 0.01 and 0.003; coefficients $`1.27 \times 10^{-7}`$, $`1.08 \times 10^{-7}`$, $`8.69 \times 10^{-8}`$, each a zero within its grid error), and, as the caveat says, no trend can be fitted to zeros within the error. The print is the same in the record and in the supplementary read (part (a) reads no E0 row).

## 9. The drafter's expectations (registered in amendment 1 § VIII; the drafter's, not scored)

| # | Expectation | What Was Read: The Record; The Supplementary Read |
| --- | --- | --- |
| XA1 | (a) MET, about 85 percent | the record: PARTLY READ, 11 AGREES, 7 NOT READ (no key failed); the supplementary read: the same |
| XA2 | (b): MATCHES at every key at δ/10 and NOT READABLE ON THESE GRIDS at most keys at δ/30, part word MET, about 75 percent | the record: as expected, 9 of 9 MATCHES at δ/10, 9 of 9 NOT READABLE at δ/30, MET; the supplementary read: the same |
| XA3 | (c) NOT MET, with OUTSIDE ONE POINT at √10 for at least one reading at each δ, about 60 percent; WITHIN ONE POINT at 0.0126 for both readings at δ = 0.03, about 70 percent | the record: NOT MET; at the wall 100, the only wall read, OUTSIDE ONE POINT at √10 for A2 and B at δ = 0.03 and for B at δ = 0.01 (A2 at √10, δ = 0.01, NOT READ), WITHIN ONE POINT at 0.0126, δ = 0.03 for both readings. The supplementary read: NOT MET; OUTSIDE ONE POINT at √10: A2 (the walls 15 to 471; 0.5 to 8 NOT READ) and B (every wall) at δ = 0.03, B (every wall) at δ = 0.01; WITHIN ONE POINT at 0.0126, δ = 0.03: B at every wall, A2 at every wall but 0.5 (NOT READ) |
| XA4 | the relaxed $`p_\varepsilon`$ at 0.0126 within 0.2 of the first-order exponents of § IV, about 60 percent | the record: read at δ = 0.003 only, as expected: A2 1.917, 1.961 against 1.963, 1.990; B 2.112, 2.043 against 2.071, 2.014. The supplementary read: as expected at every δ: A2 1.959, 1.984 (0.03), 1.943, 1.973 (0.01); B 2.062, 2.018 (0.03), 2.081, 2.029 (0.01) |
| XA5 | every key at δ = 0.003 at the walls 8 and above RESOLVED, about 75 percent | the record and the supplementary read: not as expected, 83 of 99 RESOLVED, 16 NOT RESOLVED (A2 solves NOT CONVERGED) |

## 10. Deviations and readings

Every reading of an ambiguous sentence and every deviation that touches a word, a control or a number. "Ruled by the maintainers" marks the ones the maintainers ruled.

| # | Sentence Or Event | Reading Or Deviation |
| --- | --- | --- |
| 1 | C-3 names the polar grid | IK is cut by § 0: not run |
| 2 | C-17: coupling, ε and grid not named | √10, ε = δ/10, 1500 radii (M5.68 C13's input), both readings; met only with both ends CONVERGED |
| 3 | C-17 guards "E, P at a2, a3" while the rows run at a1 | C-17 guards every E row; ruled by the maintainers (§ 0 lists C-17 "for the E rows") |
| 4 | the Guards column for the rows as amended | C-3 every row; C-1, C-2, C-17, C-19 every E row; C-6 the E0 rows at M5.68's walls and δ = 0.03, 0.01; C-5 (extended) at that δ the other E0 rows and the EC rows outside C-5's keys, and every row at δ = 0.003; C-20 part (a); C-7 part (b) at 0.03, 0.01, C-19 part (b) at 0.003; C-19 part (c); C-0 guards nothing in this go |
| 5 | C-5 (extended): "Guards: EC and every key of OW70-R at that δ; all rows at δ = 0.003" | evaluated per δ; each δ's result guards only that δ; ruled by the maintainers |
| 6 | C-20: "each δ that runs" | one evaluation per δ, each guarding the part (a) keys at that δ; ruled by the maintainers. The pooled reading (one result for all δ) was the stricter one |
| 7 | a control with no result; an end that is not CONVERGED inside a control | the control reads not met (stricter); written before the rows. C-6 was not met at its first try by this reading |
| 8 | C-7, no grid named | read on each grid, met only if both grids meet at both δ |
| 9 | the ε rule's "free nodes" | the nodes where the half-gap is free (axis and wall excluded); the band count over all nodes |
| 10 | the failing input of C-5 and C-5 (extended) | the E0 row at √10 of the same key read as the EC row; no extra solve |
| 11 | the failing input of C-6 | one solve at √10/2 in the control |
| 12 | C-0's bar | applied to the quartic and to the pin separately; the background and the flow of the plan's family are the script's own |
| 13 | C-1's tolerance | a round-off allowance of the script: $`-10^{-12}`$ of the scale below, $`(1 + 10^{-9})`$ of the bound plus $`10^{-14}`$ of the scale above |
| 14 | "as the plan says" for numbers given to three or four digits | within $`2 \times 10^{-3}`$ (C-2, C-19), within $`10^{-3}`$ relative (C-5), within 0.01 (C-6) |
| 15 | `fail_input_fails` | reported beside "met" and does not gate it; ruled by the maintainers |
| 16 | the margin of the projection | a margin held back in the projection for the reads after the rows, a run rule of this go ruled by the maintainers; the projection trimmed nothing; one go is capped at 48 hours of wall time |
| 17 | (a)'s $`10^{-12} T_{A2}(471)`$ | the 3000-radius end's value |
| 18 | the energy table's sentence | the sentence of amendment § I beside the key's word; the opening of plan § 7's sentence ("the energy, not resolved on two grids") was not used: it belongs to the Hessian sentences that § 0 cut, and a key not RESOLVED carries its word beside the sentence instead |
| 19 | the pin in IE | on the ordered nodal eigenvalues interpolated linearly, as M5.68 |
| 20 | a solve cut by a signal or a power warning before the cap | it reads NOT READ, and every read refuses while one exists; none occurred |
| 21 | C-6 against M5.68's record | each grid compared with the same grid of the record |
| 22 | the order of a key's word | CUT, NOT READ (a guard not met), NOT RESOLVED (which end), ε NOT RESOLVED BY THE GRID, RESOLVED: NOT RESOLVED is given before ε NOT RESOLVED BY THE GRID |
| 23 | the annulus print beside (b), "in the one solve at the wall 471" | printed for both grids' solves at 471 |
| 24 | the node-evaluations spent | undercounted where a solve resumed inside its polish (the polish restarts from the descent's end); no solve of the rows resumed |
| 25 | development ids in a tracked script | ids opening with TOY and a toy timing mode exist in `m5_70_radial.py` for the launcher's development checks; no row uses them |
| 26 | an end that is not an end word of plan § 4 | a solve that raised an error has no end word in the plan (CONVERGED, STATIONARY, NOT A MINIMUM, CAPPED, NOT CONVERGED); the script wrote ABNORMAL, and it was read as an end that is not CONVERGED |
| P3-1 | the ABNORMAL E0 solve, the record and the supplementary read (§ 1, § 4), ruled by the maintainers | the fault (a division whose denominator underflowed in the unweighted term's gradient) made C-6 not met at its first try, and that read, complete before any fix, is the record. The first decision logged was not to retry C-6 (no defect of its script; the same ends give the same result). On the maintainers' ruling a second try followed: the cause was reproduced on a synthetic point, the kernel got a guard that leaves every evaluation that did not raise unchanged (179 of 179 E0 solves identical bit for bit), the one solve ran again once from its seed (CONVERGED), and C-6 was met. What changed between the tries was the instrument and the end file of one row, not the control's script. The plan holds no rule for this (its § 5 says only "a control not met after three tries means no read from what it guards"; nothing in the plan or the amendment provides for changing the instrument or running a solve again after the rows): the supplementary read rests on the maintainers' ruling alone |
| P3-2 | C-7's failing input | the script's flag `fail_input_fails` reads false because one of its four A2 ends (√10, δ = 0.01, 3000 radii) is NOT CONVERGED; the three it reads miss (19) by −0.998 to −0.9995. The flag is reported as computed; a change would depend on what the rows read |
| P3-3 | the δ-scaling print | the frozen print computes $`p_\delta`$ from the energies with the words beside; this record gives $`p_\delta`$ only where both keys read RESOLVED (§ 8.2), and the summary JSON holds the frozen print |
| P3-4 | the summary JSON | written without indentation, to stay under 1 MB |
| P3-5 | the tables and the plots | written after the rows (presentation only); the function `words`, the key and part words and every rule were written before any row and were not changed |

**The audit of the code.** An audit of the code in a fresh context, before the rows, reproduced the energy, the readings, the gradients, the keys, the counts and the scoring formulas without a fault, and found: C-5 (extended) pooled over δ (a blocker), resumable cuts counted as CUT, a launcher path that could lose a row, the ε trend not gated on the key words, two files for one checkpoint, no guard for a non-finite energy, and an adopted process not checked. Each was fixed before the rows, with a selftest case that failed before its fix, and the timing unit was run again after the checkpoint change. The audit did not exercise the unweighted term at an underflowing half-gap (P3-1); the selftests gained that case with the guard.

## 11. What this does not show

| Limit | Why |
| --- | --- |
| whether any line is a minimum | no Hessian read in this go (plan § 0) |
| the supplementary read as a read of the plan | it is not a read under the plan's written rules (§ 1) |
| that the reading rules were not changed after the rows | no copy of the report script from before the rows was kept: it rests on the run's log and on the check, in a fresh context, that the stored words are rebuilt exactly from the stored ends |
| A2 at √10 at most walls | its solves end NOT CONVERGED on 3000 radii; the keys read NOT RESOLVED |
| bending or helical modes, fields varying along the line | the sector (5) only |
| physical δ, the parent card of version 6.1, the author's discretization | not in these rows (amendment §§ VII to IX) |
| the profile of an end at its first nodes (added 2026-12-13) | found while the Hessian read was planned ([amendment 2](m5_70_amendment_2.md) § XII): on several stored ends the first node's half-gap sits at the value of the closed-form seed while other ends of the same key moved off it, and the solver's end test rests on a difference quotient that is not accurate at the first nodes. The energies and the words of this record stand: by the solver's own measure every end is within about $`10^{-13}`$ of its energy, and in a zero-coupling check, continuing ends of that kind to their stationary profile changed the energy by $`2 \times 10^{-13}`$ to $`4 \times 10^{-12}`$ of itself, more than four orders of magnitude below the grids' error on the differences that part (a) reads. The change was not measured on the rows' own ends; the record of the Hessian read prints it per end. A second variation cannot be read on these ends as stored |

## 12. Not computed

The list of amendment 1 § VIII, as it ended:

| Item | Why |
| --- | --- |
| any Hessian statement; the kicked relaxations | § 0 of the plan stands |
| rows at a fixed ratio of the coupling to δ | not in the maintainers' scope; the scaling in δ is read at fixed couplings |
| the trace-moment form | dropped by the author's answer: a hypothesis of the volume with no fixed coefficients |
| the author's reasons of version 6.0 (the minor-plane connection, δ as a field, the arrow of the time axis, the nucleon card) | none is tested by these rows beyond the code-level read of OW70-R |
| ε = δ/100 at walls other than 8; part (b) at ε = δ/100 | the trend in ε is read at the wall 8 |
| part (c) scored at δ = 0.003 | no number registered there; printed |
| parts b and c of the stub | not in this go |

## 13. How to rerun, and the local arrays

Every solve of the go: 954, nothing trimmed; $`2.19 \times 10^{10}`$ node-evaluations spent at the first runs (an L-BFGS iteration counted 1.5 per node, a Newton step 30) against $`6.70 \times 10^{10}`$ at the caps; the one solve run again, $`5.6 \times 10^{7}`$; the identity check of 179 E0 solves (not part of the record), $`3.8 \times 10^{9}`$. From `research/scripts`, with one thread per process:

| What | Command |
| --- | --- |
| the list of solves | `python3 -I m5_70_radial.py --list-rows` |
| one solve | `python3 -I m5_70_radial.py --row ID --out ../checkpoints/m5_70/run/rows/ID` (it resumes from its checkpoint with the same command) |
| a control without rows | `python3 -I m5_70_regular.py --control C-0` (or C-1, C-2, C-3), `python3 -I m5_70_radial.py --control C-17` (or C-19), each with `--out DIR` |
| a control that reads rows | `python3 -I m5_70_report.py --control C-5` (or C-5x, C-6, C-7, C-20) `--out DIR` |
| every word | `python3 -I m5_70_report.py --words --out FILE` |
| the summary and the plots | `python3 -I m5_70_report.py --summary ../data/m5_70_summary.json --plots ../plots --from FILE --record-from RECORD_FILE` (the summary's top-level fields `record`, `record_part_words` and `tables_are` say which read is the record) |
| the selftests | `python3 -I m5_70_radial.py --selftest` (and the same for `m5_70_regular.py`, `m5_70_report.py`) |

The end files, the profiles (`profile.npz`, loaded with `allow_pickle=False`) and the checkpoints of every solve are local, under `research/checkpoints/m5_70/run/rows/<id>/`; the control results under `research/checkpoints/m5_70/run/controls/`. The tracked record is the scripts, [`../data/m5_70_summary.json`](../data/m5_70_summary.json) and the plots `../plots/m5_70_*.png`.
