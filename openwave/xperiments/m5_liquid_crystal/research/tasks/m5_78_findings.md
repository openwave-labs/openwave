# M5.78, first part, findings: the interaction of two cores against their distance, on the curvature energy and on the functional of record

## 1. What this is

> The record of the first part of [M5.78](m5_78_task_details.md) under its plan (the TASK PLANNING section, §§ 1 to 15) with Amendment 1 (A1 to A10) and Amendment 2 (B1 to B4), run once from one frozen set of scripts, identity `a878138e16c98eb9150676a4e58b24eb698f660fe110a7198563e43dac312520`. Two cores of opposite flux were relaxed at three distances on rungs 2 to 4 and at two, 2d0 and 4d0, on rung 1, in two boxes, on the static functional of record held on its spectrum at δ = 0.3 (arm B). The continuum answers of both arms were derived before the run. In A1's words arm B "is a control of the closed form on OpenWave's stencil: the run reads whether the lattice instrument of record, in its own variables, reaches that answer under refinement with pairs that hold"; the curvature energy alone (arm A, C-34) is a control of the reader and the rule. Every number is copied from the run's result files, except the plan-time columns and numbers, which are the plan's, and the counts of § 8's readings of the code, which are constants of the report script; all pass through [`m5_78_summary.json`](../data/m5_78_summary.json) by [`m5_78_report.py`](../scripts/m5_78_report.py). The scripts of the run are [`m5_78_energy.py`](../scripts/m5_78_energy.py), the two energies, and [`m5_78_run.py`](../scripts/m5_78_run.py), the controls, the rule and the launcher.

## 2. The object, the two energies and the method

**The object.** Cores of unit degree on the axis at z = ∓d/2, the field axisymmetric, the charge axis $`n = (\sin\Theta \cos\phi, \sin\Theta \sin\phi, \cos\Theta)`$ with $`\Theta(\rho, z)`$. Lengths are in units of d0, the smallest distance; R0 = 40 d0.

**Arm A,** the curvature energy, with $`u = \cos\Theta`$:

```math
E_A[n] = \int \lvert n^{*}\omega \rvert^{2} \, d^{3}x \quad (H1) , \qquad E_A = 2\pi \int\!\!\int \frac{\lvert \nabla u \rvert^{2}}{\rho} \, d\rho \, dz \qquad (H2)
```

**Arm B,** the static commutator of record on the 3×3 field held on its spectrum $`(1, \delta, 0)`$, with the twist ψ of the minor frame free:

```math
E_B = \int 4 \sum_{i \lt j} \big\lVert [\partial_i M, \partial_j M] \big\rVert^{2} d^{3}x , \quad M = n n^{T} + \delta \, e_2 e_2^{T} , \quad e_2 = \cos\psi \, \hat\phi + \sin\psi \, (n \times \hat\phi) \qquad (H3)
```

```math
E_B \big\rvert_{\delta = 0} = 8 \, E_A , \qquad E_{\mathrm{int}}^{A} = \frac{8 \pi q_1 q_2}{d} \ \text{for point charges} \qquad (H4)
```

With $`m = (\sin\Theta\cos\psi, \sin\Theta\sin\psi, \cos\Theta)`$ and $`J = \Theta_\rho \psi_z - \Theta_z \psi_\rho`$, (H3) on the half-plane is

```math
E_B = 16\pi \int\!\!\int \Big[ \frac{(1-\delta)^2 \lvert \nabla m_3 \rvert^2 + \delta^2 \lvert \nabla m_1 \rvert^2 + \delta^2 (1-\delta)^2 \lvert \nabla m_2 \rvert^2}{\rho} + \delta^2 \rho J^2 \big[ \cos^2\psi + (1-\delta)^2 \sin^2\psi \big] \Big] \, d\rho \, dz \qquad (H10)
```

and its minimizer in the continuum, with $`\mathsf{E}`$ the complete elliptic integral of the second kind in the parameter convention, was known before the run (A1):

```math
s(\Theta) = (1-\delta) \int_0^{\Theta} \sqrt{\sin^2 t + \delta^2 \cos^2 t} \; dt , \quad s = s(\pi) \frac{1-u}{2} , \quad c(\delta) = \big[ (1-\delta) \, \mathsf{E}(1-\delta^2) \big]^2 , \quad E_{\mathrm{int}} = -\frac{64 \pi \, c(\delta)}{d} \qquad (H11)
```

At δ = 0.3, c = 0.589109; the two constants of the continuum are −8π = -25.1327 in arm A and −64π c(δ) = -118.4474 in arm B.

**The lattice.** Vertices on the half-plane, spacing h = d0/4, d0/8, d0/16 and d0/32 on rungs 1 to 4, uniform to 6 d0, then each spacing 1.04 times the last, to the box at R0 or 2R0. Arm A is summed over edges ($`\ell_e`$ the length, $`\ell_e^{\perp}`$ the dual length, $`\rho_e`$ the radius); arm B is the record's stencil, the all-forward and the all-backward branch averaged:

```math
E_{A,h}[u] = 2\pi \sum_{e} \frac{\ell_e^{\perp}}{\ell_e \, \rho_e} (\Delta_e u)^{2} \qquad (H5)
```

**Held.** The axis nodes (Θ = 0 or π on each segment, π/2 at a core's node, ψ = 90°) and the outer nodes (Θ from (H11) on the state's own u, ψ = 90°). A core is one node; its only size is h. **The starts.** The flux-labeling map

```math
u = 1 - \cos\theta_1 + \cos\theta_2 \qquad (H6)
```

on the free nodes as arccos u on rungs 1 to 3 and through (H11) on rung 4, ψ = 90° (A2, A3). The second start, on every pair of rung 2, is (H11) with ψ drawn uniformly within ±0.1.

**The interaction energy,** every term on one lattice and one box, both singles solved in arm B:

```math
E_{\mathrm{int}}(d; R) = E_{\mathrm{pair}} - E_1 - E_2 + c_{\mathrm{arm}} T_{\mathrm{out}} , \qquad T_{\mathrm{out}} = 2 \int_{\mathrm{outside\ the\ box}} E_1 \cdot E_2 \, d^{3}x , \quad c_A = 1 , \ c_B = 8 \, c(\delta) = 4.71287 \qquad (H7)
```

**The gate (C-37),** on every arm B state: the gradient's norm over the free nodes at most 1e-6 of its value at the start, 200 further evaluations lowering the energy by less than 1e-9 of it, and the core read of C-42 giving each core its charge. Arm A was solved by conjugate gradients to a relative residual of 1e-12.

**The rule (§ 5 as amended).** On rung r, $`p_r`$ is minus the least-squares slope of $`\ln \lvert E_{\mathrm{int}} \rvert`$ against ln d and $`K_r`$ is 4d0 times the interaction energy at 4d0, all at 2R0;

```math
\Delta_n = \frac{K_{n+1} - K_n}{\lvert K_4 \rvert} = a \varrho^{n} + b , \quad \varrho = \frac{\Delta_3 - \Delta_2}{\Delta_2 - \Delta_1} , \quad b = \Delta_3 - (\Delta_3 - \Delta_2) \frac{\varrho}{\varrho - 1} \qquad (H8)
```

```math
E_{\infty}(d) = E_4 + (E_4 - E_3) \frac{\kappa_d}{1 - \kappa_d} , \quad \kappa_d = \frac{E_4 - E_3}{E_3 - E_2} , \qquad p_{\infty} = -\frac{d \ln \lvert E_{\infty} \rvert}{d \ln d} \ \text{(least squares, three distances)} \qquad (H9)
```

with $`E_{\infty} = E_4`$ where the last two changes at a distance are both below 2e-4 of $`E_4`$ (B3). The rule takes the first outcome whose clauses all hold, in the order of the tables of § 3. A second start that misses the gate, or a spread above 1e-3, makes the word NOT DECIDED. The constant's word (O25) is given only under EXPONENT 1.

**The equation-to-code map.** Line anchors in the tracked scripts, which equal their frozen copies (§ 6).

| Equation Or Rule | Script | Function (Line Anchor) |
| --- | --- | --- |
| (H5), the lattice of section 2 | [`m5_78_energy.py`](../scripts/m5_78_energy.py) | [`line_nodes`](../scripts/m5_78_energy.py#L60), [`Grid`](../scripts/m5_78_energy.py#L71), [`energy_A`](../scripts/m5_78_energy.py#L112), [`matrix_A`](../scripts/m5_78_energy.py#L116) |
| arm A's solve | [`m5_78_energy.py`](../scripts/m5_78_energy.py) | [`solve_A`](../scripts/m5_78_energy.py#L128) |
| (H3): M, the generator, the commutator | [`m5_78_energy.py`](../scripts/m5_78_energy.py) | [`tensor6`](../scripts/m5_78_energy.py#L157), [`rot6`](../scripts/m5_78_energy.py#L165), [`comm`](../scripts/m5_78_energy.py#L171) |
| (H3) on the lattice, its gradient | [`m5_78_energy.py`](../scripts/m5_78_energy.py) | [`_kernel_B`](../scripts/m5_78_energy.py#L190), [`energy_B`](../scripts/m5_78_energy.py#L263) |
| (H3) and (H10) at a point | [`m5_78_energy.py`](../scripts/m5_78_energy.py) | [`density_H3`](../scripts/m5_78_energy.py#L292), [`density_H10`](../scripts/m5_78_energy.py#L307) |
| (H6), the angle-additive map | [`m5_78_energy.py`](../scripts/m5_78_energy.py) | [`u_map`](../scripts/m5_78_energy.py#L328), [`u_angle_additive`](../scripts/m5_78_energy.py#L337) |
| (H11), its inverse, c(δ) | [`m5_78_energy.py`](../scripts/m5_78_energy.py) | [`s_of`](../scripts/m5_78_energy.py#L342), [`s_inverse`](../scripts/m5_78_energy.py#L352), [`c_delta`](../scripts/m5_78_energy.py#L347), [`theta_closed`](../scripts/m5_78_energy.py#L370) |
| the starts, the held nodes | [`m5_78_energy.py`](../scripts/m5_78_energy.py) | [`start_B`](../scripts/m5_78_energy.py#L381), [`start_A`](../scripts/m5_78_energy.py#L397) |
| the core read of C-42 | [`m5_78_energy.py`](../scripts/m5_78_energy.py) | [`core_flux`](../scripts/m5_78_energy.py#L407) |
| (H7), its box term, the inside integral of C-35 | [`m5_78_energy.py`](../scripts/m5_78_energy.py) | [`e_int`](../scripts/m5_78_energy.py#L472), [`t_out`](../scripts/m5_78_energy.py#L436), [`cross_inside`](../scripts/m5_78_energy.py#L452) |
| O21's density | [`m5_78_energy.py`](../scripts/m5_78_energy.py) | [`density_B`](../scripts/m5_78_energy.py#L271), [`density_A`](../scripts/m5_78_energy.py#L278) |
| the descent and the gate | [`m5_78_run.py`](../scripts/m5_78_run.py) | [`Descent`](../scripts/m5_78_run.py#L326), [`run_state`](../scripts/m5_78_run.py#L545) |
| every bar and known answer | [`m5_78_run.py`](../scripts/m5_78_run.py) | [`bar`](../scripts/m5_78_run.py#L185), [`bar_C39`](../scripts/m5_78_run.py#L189) |
| (H8), (H9), O20 | [`m5_78_run.py`](../scripts/m5_78_run.py) | [`ladder_numbers`](../scripts/m5_78_run.py#L622) |
| the rule, the constant, the second start | [`m5_78_run.py`](../scripts/m5_78_run.py) | [`rule`](../scripts/m5_78_run.py#L665), [`_decide`](../scripts/m5_78_run.py#L684), [`constant_word`](../scripts/m5_78_run.py#L714), [`word_B`](../scripts/m5_78_run.py#L722) |
| C-31 to C-33, C-35, C-36 | [`m5_78_run.py`](../scripts/m5_78_run.py) | [`control_C31`](../scripts/m5_78_run.py#L834), [`control_C32`](../scripts/m5_78_run.py#L898), [`control_C33`](../scripts/m5_78_run.py#L927), [`control_C35`](../scripts/m5_78_run.py#L945), [`control_C36`](../scripts/m5_78_run.py#L956) |
| C-37, C-38, C-40, C-42 to C-44 | [`m5_78_run.py`](../scripts/m5_78_run.py) | [`control_C37`](../scripts/m5_78_run.py#L970), [`control_C38`](../scripts/m5_78_run.py#L1009), [`control_C40`](../scripts/m5_78_run.py#L1039), [`control_C42`](../scripts/m5_78_run.py#L1061), [`unwound_read`](../scripts/m5_78_run.py#L1073), [`control_C43`](../scripts/m5_78_run.py#L1082), [`control_C44`](../scripts/m5_78_run.py#L1095) |
| C-34, C-39, C-41 | [`m5_78_run.py`](../scripts/m5_78_run.py) | [`read_C34`](../scripts/m5_78_run.py#L1840), [`read_C39`](../scripts/m5_78_run.py#L1862), [`read_C41`](../scripts/m5_78_run.py#L1882) |
| when a control is met | [`m5_78_run.py`](../scripts/m5_78_run.py) | [`settle`](../scripts/m5_78_run.py#L1151), [`add_try`](../scripts/m5_78_run.py#L1191) |
| the states, the sizes of A9, the cut order | [`m5_78_run.py`](../scripts/m5_78_run.py) | [`state_list`](../scripts/m5_78_run.py#L281), [`projection`](../scripts/m5_78_run.py#L1319), [`cut_order`](../scripts/m5_78_run.py#L1337) |
| the pool, the driver, the words | [`m5_78_run.py`](../scripts/m5_78_run.py) | [`run_pool`](../scripts/m5_78_run.py#L1589), [`driver`](../scripts/m5_78_run.py#L1731), [`final`](../scripts/m5_78_run.py#L1903) |
| the stencil of record | [`m5_21_2b_a_instrument.py`](../scripts/m5_21_2b_a_instrument.py) | [`d1`](../scripts/m5_21_2b_a_instrument.py#L157), [`branches`](../scripts/m5_21_2b_a_instrument.py#L201) |
| this page's tables, the clauses, the checks, the figures | [`m5_78_report.py`](../scripts/m5_78_report.py) | [`tables`](../scripts/m5_78_report.py#L490), [`clauses`](../scripts/m5_78_report.py#L182), [`consistency`](../scripts/m5_78_report.py#L138), [`figures`](../scripts/m5_78_report.py#L601) |

## 3. The result in one table

| Item | Word As Given | What Gave It |
| --- | --- | --- |
| arm B, the ladder and the second start | **NOT DECIDED, NOT CONVERGING** | both parts of one clause: the ratio of (H8) is 1.0236, at least 1; κ_d at 1d0 is 0.8800, above 0.75, its last two changes 1.08e-02 and 9.54e-03 of E_4, not below 2e-4 |
| arm B by (H9) with no exception (B3) | NOT DECIDED, NOT CONVERGING | the same word; the flag is not set |
| arm B's constant (O25) | none | not given: the word is NOT DECIDED, NOT CONVERGING |
| arm B's second start | within its bar | largest spread 1.3e-08 against 1e-3; every second start passed the gate |
| arm A (C-34), a control with a known answer | EXPONENT 1 | every clause of the word met; K∞ is 1.000096 of −8π |

The largest box residual of arm B, 2.09e-04 (rung 2, 4d0), is under the bar of 5e-4 and above the 2e-4 that A4 calls "the bar first taken"; at that earlier bar the rule would have given NOT DECIDED, BOX RESIDUAL ABOVE BAR (§ 8).

**Arm B, every clause of the rule in its order.** A clause after the word's is not reached by the rule; it is printed as arithmetic on the same numbers.

| Outcome, In Order | Clause | Numbers Read | Met |
| --- | --- | --- | --- |
| NOT READ | a control guarding it not met, or a state it needs missed the gate | 0 such | missed |
| SIGN CHANGES | the interaction energy does not have one sign over all distances, rungs and boxes | 22 values, 22 of them negative | missed |
| NOT DECIDED, BOX RESIDUAL ABOVE BAR | the residual from R0 to 2R0 above 5e-4 in magnitude somewhere | largest 2.09e-04, at rung 2, 4d0 | missed |
| NO LIMIT UNDER REFINEMENT | both of the last two changes at least 1e-3 | 5.928e-03, 2.111e-03 | met |
| NO LIMIT UNDER REFINEMENT | each at least 0.9 of the one before | 0.6138, 0.3560 | missed |
| NOT DECIDED, DRIFT NOT SEPARATED | the ratio of (H8) below 1 in magnitude | 1.0236 | missed |
| NOT DECIDED, DRIFT NOT SEPARATED | the drift b at least 1e-3 in magnitude | 1.675e-01 | met |
| NOT DECIDED, NOT CONVERGING | either: the ratio of (H8) at least 1 in magnitude | 1.0236 | met |
| NOT DECIDED, NOT CONVERGING | or: at some distance κ_d above 0.75 in magnitude, unless both of its last two changes are below 2e-4 of E_4 | d0: κ_d = 0.8800, last two changes 1.08e-02 and 9.54e-03 of E_4; 2d0: κ_d = 0.6125, last two changes 9.61e-03 and 5.89e-03 of E_4; 4d0: κ_d = 0.3560, last two changes 5.93e-03 and 2.11e-03 of E_4 | met |
| EXPONENT 1 | p∞ within 0.01 of 1 | 0.9542 | missed (not reached) |
| EXPONENT 1 | p_4 within 0.1 of 1 | 1.0056 | met (not reached) |
| EXPONENT ABOVE 1 | p∞ - 1 and p_4 - 1 both at least 0.1 | -0.0458, 0.0056 | missed (not reached) |
| EXPONENT BELOW 1 | p∞ - 1 and p_4 - 1 both at most -0.1 | -0.0458, 0.0056 | missed (not reached) |
| NOT DECIDED, BETWEEN BARS | none of the above | the word is NOT DECIDED, NOT CONVERGING | missed (not reached) |

**Which clause gave the word.** The clause of NOT DECIDED, NOT CONVERGING has two parts joined by "or", and both held. First, the ratio $`\varrho`$ of (H8) was 1.0236, at least 1 in magnitude. Second, κ_d at 1d0 was 0.8800, above 0.75; the exemption asks both of the last two changes there below 2e-4 of $`E_4`$, and they were 1.08e-02 and 9.54e-03. At 2d0 and 4d0 κ_d was 0.6125 and 0.3560, inside the bar. The run's own file names only the second part as its reason (§ 9, E-14); the word is the same.

**What the words license.** NOT DECIDED is a word of its own: no statement on arm B's exponent is made, and the constant's word was not given. Arm B "is a control of the closed form on OpenWave's stencil: the run reads whether the lattice instrument of record, in its own variables, reaches that answer under refinement with pairs that hold" (A1). The continuum answer was derived before the run; NOT DECIDED is the rule's word on the ladder of the lattice, and it makes no statement on the continuum exponent or on the closed form, in either direction. In the plan's words, "the extrapolation (H9) is licensed only under its convergence clauses and is named an extrapolation"; those clauses were not met, so p∞ and K∞ of § 5 are printed numbers and nothing rests on them. Arm A's EXPONENT 1 is the reading of a control whose answer was known before the run; it "bears no evidence" (the plan's table of consumers). A word of EXPONENT 1 says that a drift of the constant below 1e-3 per halving is below what four rungs separate; that sentence holds for arm A's.

**Arm A, the same table,** with the box step left out as C-34 writes it:

| Outcome, In Order | Clause | Numbers Read | Met |
| --- | --- | --- | --- |
| NOT READ | a control guarding it not met, or a state it needs missed the gate | 0 such | missed |
| SIGN CHANGES | the interaction energy does not have one sign over all distances, rungs and boxes | 22 values, 22 of them negative | missed |
| NO LIMIT UNDER REFINEMENT | both of the last two changes at least 1e-3 | 3.946e-04, 1.044e-04 | missed |
| NO LIMIT UNDER REFINEMENT | each at least 0.9 of the one before | 0.2578, 0.2646 | missed |
| NOT DECIDED, DRIFT NOT SEPARATED | the ratio of (H8) below 1 in magnitude | 0.2555 | met |
| NOT DECIDED, DRIFT NOT SEPARATED | the drift b at least 1e-3 in magnitude | 4.847e-06 | missed |
| NOT DECIDED, NOT CONVERGING | either: the ratio of (H8) at least 1 in magnitude | 0.2555 | missed |
| NOT DECIDED, NOT CONVERGING | or: at some distance κ_d above 0.75 in magnitude, unless both of its last two changes are below 2e-4 of E_4 | d0: κ_d = 0.2467, last two changes 5.98e-03 and 1.47e-03 of E_4; 2d0: κ_d = 0.2513, last two changes 1.49e-03 and 3.74e-04 of E_4; 4d0: κ_d = 0.2646, last two changes 3.95e-04 and 1.04e-04 of E_4 | missed |
| EXPONENT 1 | p∞ within 0.01 of 1 | 1.0000 | met |
| EXPONENT 1 | p_4 within 0.1 of 1 | 1.0003 | met |
| EXPONENT ABOVE 1 | p∞ - 1 and p_4 - 1 both at least 0.1 | -0.0000, 0.0003 | missed (not reached) |
| EXPONENT BELOW 1 | p∞ - 1 and p_4 - 1 both at most -0.1 | -0.0000, 0.0003 | missed (not reached) |
| NOT DECIDED, BETWEEN BARS | none of the above | the word is EXPONENT 1 | missed (not reached) |

![The interaction energy times the distance, against the distance, for both arms, per rung and box, with the constants of the continuum](../plots/m5_78_exponent.png)

*The interaction energy times d against d (O19), the box term included: filled marks at 2R0, open circles at R0, the dashed line the constant of the continuum, −8π in arm A and −64π c(δ) in arm B. Rung 1 holds no pair at 1d0.*

## 4. Arm A (C-34), the control

The opposite pairs of arm A were solved on the same rungs, distances and boxes and read through the run's reader and rule. The word was EXPONENT 1, K∞ 1.000096 of −8π against a bar of 1e-3, p∞ 0.999954, the largest box residual 2.7e-05 against 1e-4. Its answer was known before the run and it bears no evidence on arm B.

| Rung | h | p_r | Local Exponents | K_r | K_r Over The Constant | Change Of K To The Next Rung, Over K_4 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | d0/4 | 1.008441 | 1.008441 | -25.187113 | 1.002163 | 1.530492e-03 |
| 2 | d0/8 | 1.005273 | 1.008522, 1.002024 | -25.148642 | 1.000633 | 3.946023e-04 |
| 3 | d0/16 | 1.001264 | 1.002078, 1.000450 | -25.138723 | 1.000238 | 1.044173e-04 |
| 4 | d0/32 | 1.000276 | 1.000490, 1.000061 | -25.136099 | 1.000134 |  |

| Distance | Change From Rung 2 To 3, Over E_4 | Change From Rung 3 To 4, Over E_4 | κ_d | Order In h/d | E∞ (H9) |
| --- | --- | --- | --- | --- | --- |
| d0 | 5.9789e-03 | 1.4749e-03 | 0.2467 | 2.019 | -25.13357 |
| 2d0 | 1.4872e-03 | 3.7373e-04 | 0.2513 | 1.993 | -12.56701 |
| 4d0 | 3.9460e-04 | 1.0442e-04 | 0.2646 | 1.918 | -6.28379 |

Rung 1:

| Distance | E_int At R0 | E_int At 2R0 | Box Residual | E_int d At 2R0, Over The Constant |
| --- | --- | --- | --- | --- |
| 2d0 | -12.667282 | -12.667453 | -1.35e-05 | 1.008044 |
| 4d0 | -6.296608 | -6.296778 | -2.70e-05 | 1.002163 |

Rung 2:

| Distance | E_int At R0 | E_int At 2R0 | Box Residual | E_int d At 2R0, Over The Constant |
| --- | --- | --- | --- | --- |
| d0 | -25.333009 | -25.333146 | -5.39e-06 | 1.007974 |
| 2d0 | -12.591837 | -12.591974 | -1.08e-05 | 1.002037 |
| 4d0 | -6.287025 | -6.287161 | -2.16e-05 | 1.000633 |

Rung 3:

| Distance | E_int At R0 | E_int At 2R0 | Box Residual | E_int d At 2R0, Over The Constant |
| --- | --- | --- | --- | --- |
| d0 | -25.182663 | -25.182801 | -5.49e-06 | 1.001992 |
| 2d0 | -12.573143 | -12.573281 | -1.10e-05 | 1.000550 |
| 4d0 | -6.284543 | -6.284681 | -2.19e-05 | 1.000238 |

Rung 4:

| Distance | E_int At R0 | E_int At 2R0 | Box Residual | E_int d At 2R0, Over The Constant |
| --- | --- | --- | --- | --- |
| d0 | -25.145573 | -25.145713 | -5.56e-06 | 1.000516 |
| 2d0 | -12.568445 | -12.568584 | -1.11e-05 | 1.000176 |
| 4d0 | -6.283886 | -6.284025 | -2.21e-05 | 1.000134 |

O24, the pair of total degree 2 with a seam, is minus each of these numbers (A6); it was not run, and the summary prints it.

## 5. Arm B, the ladder

### 5.1 The interaction energies

"The constant" is −64π c(δ) = -118.4474. The box residual is the interaction energy at 2R0 less that at R0, over its magnitude at 2R0; the largest was 2.09e-04 against the bar of 5e-4.

Rung 1:

| Distance | E_int At R0 | E_int At 2R0 | Box Residual | E_int d At 2R0, Over The Constant |
| --- | --- | --- | --- | --- |
| 2d0 | -60.963437 | -60.964774 | -2.19e-05 | 1.029399 |
| 4d0 | -30.162123 | -30.163435 | -4.35e-05 | 1.018628 |

Rung 2:

| Distance | E_int At R0 | E_int At 2R0 | Box Residual | E_int d At 2R0, Over The Constant |
| --- | --- | --- | --- | --- |
| d0 | -121.911272 | -121.917582 | -5.18e-05 | 1.029298 |
| 2d0 | -60.309901 | -60.316197 | -1.04e-04 | 1.018447 |
| 4d0 | -29.870930 | -29.877172 | -2.09e-04 | 1.008960 |

Rung 3:

| Distance | E_int At R0 | E_int At 2R0 | Box Residual | E_int d At 2R0, Over The Constant |
| --- | --- | --- | --- | --- |
| d0 | -120.620458 | -120.622727 | -1.88e-05 | 1.018366 |
| 2d0 | -59.743182 | -59.745444 | -3.79e-05 | 1.008810 |
| 4d0 | -29.699220 | -29.701458 | -7.53e-05 | 1.003026 |

Rung 4:

| Distance | E_int At R0 | E_int At 2R0 | Box Residual | E_int d At 2R0, Over The Constant |
| --- | --- | --- | --- | --- |
| d0 | -119.482252 | -119.483319 | -8.93e-06 | 1.008746 |
| 2d0 | -59.394812 | -59.395872 | -1.79e-05 | 1.002907 |
| 4d0 | -29.637869 | -29.638905 | -3.49e-05 | 1.000914 |

### 5.2 The exponents, the changes and the order at each distance (O20, O21)

| Rung | h | p_r | Local Exponents | K_r | K_r Over The Constant | Change Of K To The Next Rung, Over K_4 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | d0/4 | 1.015175 | 1.015175 | -120.653741 | 1.018628 | 9.658349e-03 |
| 2 | d0/8 | 1.014395 | 1.015289, 1.013502 | -119.508689 | 1.008960 | 5.928492e-03 |
| 3 | d0/16 | 1.010948 | 1.013601, 1.008295 | -118.805833 | 1.003026 | 2.110520e-03 |
| 4 | d0/32 | 1.005623 | 1.008375, 1.002871 | -118.555619 | 1.000914 |  |

| Distance | Change From Rung 2 To 3, Over E_4 | Change From Rung 3 To 4, Over E_4 | κ_d | Order In h/d | E∞ (H9) |
| --- | --- | --- | --- | --- | --- |
| d0 | 1.0837e-02 | 9.5361e-03 | 0.8800 | 0.185 | -111.13158 |
| 2d0 | 9.6093e-03 | 5.8855e-03 | 0.6125 | 0.707 | -58.84338 |
| 4d0 | 5.9285e-03 | 2.1105e-03 | 0.3560 | 1.490 | -29.60433 |

The approach differed from distance to distance: the order of the correction in h/d read 0.185 at 1d0, 0.707 at 2d0 and 1.490 at 4d0. No result file carries a cause. The drift b of (H8) read 0.1675, with a ratio of 1.0236. As numbers with no word, and as extrapolations whose licensing clauses were not met: p∞ = 0.9542, K∞ = -118.4173, which is 0.999746 of −64π c(δ). Formed by (H9) with no exception they are the same, since no distance was at the exception.

Printed only in the summary: K_r against −64π (field `O21`), the far coefficients of arm A's and C-39's singles (field `states`, `far`), and O23 at R0 (field `O23`).

The far coefficient of the single cores (O21), the energy density times r⁴/8 averaged from R/4 to R/2, over the singles of a rung, beside c(δ) = 0.589109:

| Rung | Near The Equator, R0 | Near The Axis, R0 | Near The Equator, 2R0 | Near The Axis, 2R0 |
| --- | --- | --- | --- | --- |
| 1 | 0.5886 to 0.5887 | 0.6092 to 0.6102 | 0.5895 to 0.5897 | 0.5950 to 0.5954 |
| 2 | 0.5894 to 0.5896 | 0.5945 to 0.5949 | 0.5896 to 0.5897 | 0.5914 to 0.5917 |
| 3 | 0.5894 to 0.5895 | 0.5909 to 0.5913 | 0.5897 to 0.5898 | 0.5903 to 0.5905 |
| 4 | 0.5894 to 0.5896 | 0.5896 to 0.5904 | 0.5897 to 0.5901 | 0.5901 to 0.5903 |

### 5.3 How far the relaxed states moved (O22, O23, O26)

Rungs 1 to 3 started from arccos u and rung 4 from (H11) (A3, A9), so rung 4's numbers are measured from another start and do not continue the series of rungs 1 to 3. K_r is over −64π c(δ), at 2R0; the two plan-time columns are A7's, read on unrelaxed fields before the run.

| Rung | Start | Plan Time, Unrelaxed (H11) | Plan Time, Unrelaxed arccos u | K_r Of The Start | K_r Relaxed | Fall Of A Pair's Energy | Fall Of A Single's | Largest Change Of u | Largest u Off (H11) Beyond 8h, Singles | E_int Of The Start Less The Relaxed, 1d0, 2d0, 4d0 At 2R0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | arccos u | 1.0104 | 1.130 | 1.1297 | 1.0186 | 0.045 to 0.047 | 0.048 to 0.049 | 0.241 to 0.242 | 0.026 | -3.647, -3.290 |
| 2 | arccos u | 1.0026 | 1.181 | 1.1813 | 1.0090 | 0.045 to 0.047 | 0.048 to 0.049 | 0.241 to 0.242 | 0.026 | -7.733, -7.022, -5.103 |
| 3 | arccos u | 1.0006 | 1.229 | 1.2290 | 1.0030 | 0.045 to 0.046 | 0.049 | 0.241 to 0.242 | 0.026 | -14.278, -10.471, -6.690 |
| 4 | (H11) | 1.0001 | 1.276 | 1.0001 | 1.0009 | 0.062 to 0.064 | 0.062 | 0.241 | 0.026 | 0.756, 0.145, 0.023 |

At plan time the unrelaxed (H11) ladder read EXPONENT 1 and CONSTANT MET, and the unrelaxed arccos u ladder NOT DECIDED, BOX RESIDUAL ABOVE BAR (A7). As A10 states, no start independent of (H11) was run on rung 4.

![The axis angle, its difference from the start and the twist, for a pair and a single core on rung 4](../plots/m5_78_fields.png)

*Rung 4 at 2R0, near the axis: the relaxed axis angle Θ, Θ less its start (H11), and the twist ψ less 90°, for the pair 1d0 apart and for its lower core alone. The circles mark the held core nodes. The twist stayed at 90° at every node of these states.*

### 5.4 The second start and the two singles

| Distance | Box | Spread | Bar | Evaluations, Main | Evaluations, Second | ψ At The Second End, Degrees |
| --- | --- | --- | --- | --- | --- | --- |
| d0 | R0 | 4.3e-09 | 1e-3 | 6609 | 9224 | 89.10 to 90.80 |
| d0 | 2R0 | 4.0e-09 | 1e-3 | 12893 | 16785 | 89.01 to 91.14 |
| 2d0 | R0 | 6.9e-09 | 1e-3 | 5696 | 8642 | 89.09 to 90.68 |
| 2d0 | 2R0 | 8.9e-09 | 1e-3 | 12397 | 14967 | 89.09 to 91.16 |
| 4d0 | R0 | 1.2e-08 | 1e-3 | 4721 | 7272 | 89.04 to 90.70 |
| 4d0 | 2R0 | 1.3e-08 | 1e-3 | 11149 | 13207 | 89.11 to 91.14 |

Every second start passed the gate with its cores held, and the largest spread was 1.3e-08 against 1e-3. The second start compares two starts on rung 2 only. Both interaction energies of a spread are formed with the main ladder's singles, so the spread compares the pairs' energies (§ 9, E-18). The gate of a second start is relative to its own start's gradient, which the draw raised by 14 to 20 percent on the six pairs, against 25 percent on a rung 2 single (B4); in absolute terms that gate was looser by as much.

The upper single's energy less the lower one's (A5), the largest 7.1e-04:

| Rung | 1d0, R0 | 1d0, 2R0 | 2d0, R0 | 2d0, 2R0 | 4d0, R0 | 4d0, 2R0 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | not in the ladder | not in the ladder | 3.02e-04 | 3.15e-04 | 6.88e-04 | 7.14e-04 |
| 2 | 9.51e-05 | 1.01e-04 | 1.95e-04 | 2.06e-04 | 4.33e-04 | 4.55e-04 |
| 3 | 6.83e-05 | 7.38e-05 | 1.39e-04 | 1.50e-04 | 3.00e-04 | 3.22e-04 |
| 4 | 5.48e-05 | 6.02e-05 | 1.11e-04 | 1.22e-04 | 2.33e-04 | 2.54e-04 |

### 5.5 The gate and the evaluations

| Over The Gated States | Smallest | Largest |
| --- | --- | --- |
| gradient ratio at the opening evaluation | 8.4040e-07 | 9.9978e-07 |
| gradient ratio of the state read | 2.6520e-07 | 9.9874e-07 |
| fall of the energy over the 200 evaluations, relative | 4.1662e-12 | 8.7727e-11 |

108 gated states; the largest share of a cap used 0.46, the largest over a planned count 1.16; 32 states used more than planned. No descent ended by itself before its gate, and no state missed it.

| States | Rung | Kind | Box | Used, 1d0 | Used, 2d0 | Used, 4d0 | Planned | Cap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| arm B, the ladder | 1 | pair | R0 |  | 3011 | 2556 | 3726 | 9316 |
| arm B, the ladder | 1 | pair | 2R0 |  | 5851 | 4830 | 8765 | 21912 |
| arm B, the ladder | 1 | lower single | R0 |  | 1502 | 1553 | 1360 | 3400 |
| arm B, the ladder | 1 | lower single | 2R0 |  | 2291 | 2642 | 2570 | 6426 |
| arm B, the ladder | 1 | upper single | R0 |  | 1465 | 1526 | 1360 | 3400 |
| arm B, the ladder | 1 | upper single | 2R0 |  | 2245 | 2334 | 2570 | 6426 |
| arm B, the ladder | 2 | pair | R0 | 6609 | 5696 | 4721 | 7288 | 18221 |
| arm B, the ladder | 2 | pair | 2R0 | 12893 | 12397 | 11149 | 17143 | 42858 |
| arm B, the ladder | 2 | lower single | R0 | 2872 | 2840 | 2924 | 2660 | 6650 |
| arm B, the ladder | 2 | lower single | 2R0 | 4872 | 5019 | 5131 | 5027 | 12568 |
| arm B, the ladder | 2 | upper single | R0 | 2813 | 2813 | 2939 | 2660 | 6650 |
| arm B, the ladder | 2 | upper single | 2R0 | 4703 | 5024 | 5223 | 5027 | 12568 |
| arm B, the ladder | 3 | pair | R0 | 14289 | 13293 | 9797 | 17536 | 43840 |
| arm B, the ladder | 3 | pair | 2R0 | 35135 | 31813 | 27616 | 41247 | 103118 |
| arm B, the ladder | 3 | lower single | R0 | 6676 | 6680 | 6953 | 6400 | 16000 |
| arm B, the ladder | 3 | lower single | 2R0 | 12452 | 12469 | 12789 | 12096 | 30240 |
| arm B, the ladder | 3 | upper single | R0 | 6658 | 6693 | 6987 | 6400 | 16000 |
| arm B, the ladder | 3 | upper single | 2R0 | 12344 | 12600 | 12818 | 12096 | 30240 |
| arm B, the ladder | 4 | pair | R0 | 6831 | 8676 | 8500 | 17376 | 43440 |
| arm B, the ladder | 4 | pair | 2R0 | 11533 | 13296 | 13246 | 28480 | 71200 |
| arm B, the ladder | 4 | lower single | R0 | 10158 | 10769 | 10917 | 9600 | 24000 |
| arm B, the ladder | 4 | lower single | 2R0 | 17342 | 17480 | 18145 | 17800 | 44500 |
| arm B, the ladder | 4 | upper single | R0 | 10412 | 10476 | 11147 | 9600 | 24000 |
| arm B, the ladder | 4 | upper single | 2R0 | 16635 | 16701 | 17620 | 17800 | 44500 |
| arm B, the second start | 2 | pair | R0 | 9224 | 8642 | 7272 | 10370 | 25925 |
| arm B, the second start | 2 | pair | 2R0 | 16785 | 14967 | 13207 | 19210 | 48025 |
| arm B at δ = 0 (C-39) | 2 | pair | R0 | 3395 | 2706 | 2776 | 7288 | 18221 |
| arm B at δ = 0 (C-39) | 2 | pair | 2R0 | 3577 | 2235 | 2165 | 17143 | 42858 |
| arm B at δ = 0 (C-39) | 2 | lower single | R0 | 2008 | 1992 | 2048 | 2660 | 6650 |
| arm B at δ = 0 (C-39) | 2 | lower single | 2R0 | 2657 | 2651 | 2690 | 5027 | 12568 |
| arm B at δ = 0 (C-39) | 2 | upper single | R0 | 2001 | 2004 | 2065 | 2660 | 6650 |
| arm B at δ = 0 (C-39) | 2 | upper single | 2R0 | 2678 | 2666 | 2656 | 5027 | 12568 |
| arm B at δ = 0 (C-39) | 3 | pair | R0 | 2980 | 3179 | 3111 | 17536 | 43840 |
| arm B at δ = 0 (C-39) | 3 | pair | 2R0 | 2906 | 3130 | 3115 | 41247 | 103118 |
| arm B at δ = 0 (C-39) | 3 | lower single | R0 | 3314 | 3438 | 3393 | 6400 | 16000 |
| arm B at δ = 0 (C-39) | 3 | lower single | 2R0 | 3740 | 3722 | 3741 | 12096 | 30240 |
| arm B at δ = 0 (C-39) | 3 | upper single | R0 | 3399 | 3317 | 3390 | 6400 | 16000 |
| arm B at δ = 0 (C-39) | 3 | upper single | 2R0 | 3681 | 3651 | 3682 | 12096 | 30240 |

In node-evaluations, by part; nothing was cut:

| Part | States | Planned | At The Caps | Used |
| --- | --- | --- | --- | --- |
| arm B, rung 1 | 12 | 5.7e+08 | 1.4e+09 | 4.4e+08 |
| arm B, rung 2 | 18 | 3.7e+09 | 9.2e+09 | 3.1e+09 |
| arm B, rung 3 | 18 | 2.1e+10 | 5.1e+10 | 1.8e+10 |
| arm B, rung 4 | 18 | 5.5e+10 | 1.4e+11 | 4.2e+10 |
| C-39 | 36 | 2.4e+10 | 6.0e+10 | 5.5e+09 |
| C-42, unwound | 1 | 8.7e+06 | 8.7e+06 | 8.7e+06 |
| the second start | 6 | 2.7e+09 | 6.8e+09 | 2.1e+09 |

Arm A took 4.4e+09 node-products.

## 6. The controls

Every control was met at its first try; no second try was taken and no script changed after the freeze.

| # | Control | Known Answer, Bar | Tries | Read | The Input That Fails It | What It Read | Guards | Already Read |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C-31 | the energies and gradients | arm A's matrix symmetric and equal to (H5) on random fields within 1e-12; arm B's gradient against central differences on toy fields (generator seed 7801) within 1e-6 of the largest entry | 1, met | asymmetry 0.0e+00, form 1.1e-15, gradient 2.8e-10; beside the record's stencil 0.0e+00 | the adjoint of $`[J, M]/\rho`$ with its sign flipped: missed (derived) | gradient off by 0.26 | every word | other toys (Q28: 2.6e-10) |
| C-32 | the seed's field | (H6) at d = 3 d0 against the two-charge field, analytic derivatives, within 1e-12 relative on points (seed 7804) at least d/4 from both cores | 1, met | largest 7.2e-15 on 20000 points | the angle-additive map: median 0.90 off | median 0.915 off | the seed | d0 by differences, 2.3e-6 (Q30); a test |
| C-33 | a single core, arm A | at z = −1.5 d0, from u = 1 inside, Maxwell data held: $`\lvert u - \cos\theta \rvert \le 5 \times 10^{-3}`$ at r > 8h on every rung | 1, met | largest 1.83e-03 on 8 grids | the axis nodes left free: missed (derived) | 0.97 off | how the cores are held | 1.83e-3 at z = −d0/2 on every rung (Q28); the bar was set after it |
| C-34 | the closed-form case | arm A's opposite pairs solved on the distances and rungs of § 2 and two boxes, read at 2R0 by (H7) and the rule with its box step left out: EXPONENT 1 and $`K_{\infty}`$ within 1e-3 of −8π; box residual at most 1e-4 (a bar set after the seed's 3e-5, Q29) | 1, met | EXPONENT 1; K∞ 1.000096 of −8π; largest box residual 2.7e-05 | (H7) without $`T_{\mathrm{out}}`$: NOT DECIDED, BETWEEN BARS, and residual 0.011 to 0.047 (derived) | NOT DECIDED, BETWEEN BARS; residual 0.011 to 0.047 | (H7), the reader, the rule | the seed's ladder, EXPONENT 1 with the box term and BETWEEN BARS without (Q38); the solved pairs were not formed |
| C-35 | the box term | $`T_{\mathrm{out}}`$ by the outside quadrature against 8π/d minus an inside quadrature, within 1e-9 | 1, met | largest deviation 3.7e-14 | the box's lids left out: missed (derived) | at least 0.0337 off | (H7) | the outside values (Q29); a reproduction |
| C-36 | the solver (not physics: the problem is convex) | arm A's pair at 2d0 on the first rung from the seed, from the angle-additive map mapped to the same held values and from a random inside (seed 7802): energies within 1e-10 relative | 1, met | energies within 1.2e-16 | conjugate gradients stopped at 10 iterations (derived) | 1.54 off | the solve | none |
| C-37 | the gate | on the first rung, an arm B single stopped at 50 evaluations is refused; the full descent passes. Amendment 2, B1: the known answer also asks the stopped state's gradient above 1e-6 of the start's and the read field's, computed again, at most 1e-6; the failing input is the first evaluation of the full descent that the weak gate accepts | 1, met | stopped at 50: ratio 1.88e-02, refused; the full descent: gate, kept field's ratio 2.65e-07 | a gate on the energy change over 10 evaluations alone accepts the stopped one (derived) | accepts at evaluation 873, ratio 2.57e-04, where the gate had not opened | every arm B energy | none |
| C-38 | the reader and the rule | the sets below read their planted words. Amendment 1, A4: the restated and added sets, and two for the constant | 1, met | 29 of 29 sets; CONSTANT MET and CONSTANT NOT MET | the first read's NO LIMIT clause (one ratio above 0.75) gives the converging set with $`x^{0.4}`$ NO LIMIT (derived) | NO LIMIT UNDER REFINEMENT; without the box step EXPONENT 1 on 3 sets | every word | all sets (Q37); a reproduction |
| C-39 | arm B's pair chain at δ = 0 | on rungs 2 and 3, at R0 and 2R0, pairs and singles relaxed at δ = 0, gated with their core reads: each interaction energy with 8 T_out within twice the seed's own difference from 8 times C-34's at the same rung, distance and box, plus 1e-3 of it (a bar set after Q33). Amendment 1, A4: both singles | 1, met | 12 of 12 within their bars; closest to its bar 0.86 of it | the box term with $`c_B = 1`$: about 4 percent off at 4d0 (derived) | at 4d0 off by 0.078, 0.039, 0.078, 0.039 | arm B's pair chain, (H7) for arm B | the seeds' difference: 0.011 at d0 on rung 2, 0.0015 on rung 3 (Q33). Amendment 1, A7: on an off-plan toy at the same 8 spacings 1.96e-2 off against a bar of 2.29e-2 at R = 20, and 1.97e-2 against 2.32e-2 at 40 |
| C-40 | the reflection | on the first rung, the two singles' energies equal within 1e-12 relative (arm A), 1e-8 (arm B, ten times the gate's energy tolerance). Amendment 1, A5: its arm A half; in arm B the difference is printed | 1, met | arm A largest 2.2e-16 | the lattice shifted by h/2 in z: missed (derived) | at least 2.6e-08 off | the use of one single | none |
| C-41 | the files of record untouched | a listing of the imported scripts of record and of their folders, identical before the first import and after the last process. Amendment 2, B2: one try | 1, met | 1332 files, 0 changed | one byte changed in a copied listing (derived) | one digest changed: seen | every word | none |
| C-42 | the core read | for each core, the oriented flux on the node paths of the half-squares of half-width 2h and 3h about its node, the lift of n carried along the path by continuity, (u at the start less u at the end) over 2: the seed reads +1 and −1 on both paths; the unwound end state of a pair 6 spacings apart, relaxed on an off-plan toy in the go, reads 0. Amendment 1, A3: a pair 4 spacings apart, after 2500 evaluations, with no gate asked | 1, met | 66 of 66 starts read their charges | the read with u = cos Θ at each node, the lift not carried: ±1 on the unwound state (Q36) | read on the unwound state | every arm B word | Q36 on off-plan toys; the run's inputs are new |
| C-42, unwound | the core read | for each core, the oriented flux on the node paths of the half-squares of half-width 2h and 3h about its node, the lift of n carried along the path by continuity, (u at the start less u at the end) over 2: the seed reads +1 and −1 on both paths; the unwound end state of a pair 6 spacings apart, relaxed on an off-plan toy in the go, reads 0. Amendment 1, A3: a pair 4 spacings apart, after 2500 evaluations, with no gate asked | 1, met | 0 on both paths of both cores after 2500 evaluations; energy 0.8117 | the read with u = cos Θ at each node, the lift not carried: ±1 on the unwound state (Q36) | +1, +1 and -1, -1, the lift not carried | every arm B word | Q36 on off-plan toys; the run's inputs are new |
| C-43 | the reduced form | (H3)'s density against (H10)'s on 4000 random fields (seed 7805), analytic derivatives, δ = 0.1, 0.3, 0.6: within 1e-12 relative | 1, met | largest 2.7e-15 | the coefficients of $`m_1`$ and $`m_2`$ swapped: median 6e-2 off at δ = 0.3 | medians 3.4e-03, 6.3e-02, 2.8e-01 | $`c_B`$, O25 | 2.7e-15 (Q39); a reproduction |
| C-44 | the outer map | on the outer nodes of every grid, s(Θ) within 1e-12 of its value in (H11), relative to s(π); the Stokes residual of s there, at ρ above R/20, by fourth-order differences, at most 1e-6 of the sum of its terms and the gradient over R | 1, met | map 2.9e-16, residual 6.3e-09 on 66 outer sets | Θ = arccos u there: 2.9e-2 off, residual 0.9 | map at least 0.016 off, residual at least 0.89 | (H7) for arm B, the box clause | 3e-16 and 5e-9 on two grids (Q47); a test on the others |

**C-37 under Amendment 2.** It does not test the gate's energy clause or the length of its window: it is met with another; those are tested on planted traces only.

| C-37 Under Amendment 2 | Read | Asked |
| --- | --- | --- |
| the single stopped at 50 evaluations: its gradient over the start's | 1.878e-02 | above 1e-6 |
| the full descent | gate, opened at 1302, passed at 1502 of a cap of 3400 | the gate |
| the ratio at the opening evaluation | 9.631e-07 | at most 1e-6 |
| the ratio of the field that is read, computed again from it | 2.652e-07 | at most 1e-6 |
| the weak gate accepts at evaluation | 873 | before the gate opens |
| the ratio there | 2.566e-04 | above 1e-6 |
| the energy there less the gated, relative | 8.33e-09 | printed |

**C-39, row by row,** relative to 8 times C-34's:

| Rung | Distance | Box | Off 8 Times C-34's | Bar | Off With c_B = 1 |
| --- | --- | --- | --- | --- | --- |
| 2 | d0 | R0 | 1.95e-02 | 2.28e-02 | 1.44e-04 |
| 2 | d0 | 2R0 | 1.96e-02 | 2.28e-02 | 9.88e-03 |
| 2 | 2d0 | R0 | 7.71e-04 | 3.90e-03 | 3.82e-02 |
| 2 | 2d0 | 2R0 | 8.68e-04 | 4.03e-03 | 1.86e-02 |
| 2 | 4d0 | R0 | 2.92e-04 | 1.03e-03 | 7.82e-02 |
| 2 | 4d0 | 2R0 | 1.00e-04 | 1.31e-03 | 3.91e-02 |
| 3 | d0 | R0 | 8.13e-04 | 3.92e-03 | 1.87e-02 |
| 3 | d0 | 2R0 | 8.27e-04 | 3.95e-03 | 8.92e-03 |
| 3 | 2d0 | R0 | 2.06e-04 | 1.09e-03 | 3.92e-02 |
| 3 | 2d0 | 2R0 | 1.77e-04 | 1.15e-03 | 1.97e-02 |
| 3 | 4d0 | R0 | 1.32e-04 | 1.11e-03 | 7.81e-02 |
| 3 | 4d0 | 2R0 | 7.57e-05 | 1.01e-03 | 3.91e-02 |

At 1d0 on rung 2, 8 spacings apart, the relaxed pair chain used 0.86 of its bar, the largest share of the twelve rows. There the wrong box coefficient stayed inside the bar in both boxes, and at R0 it read closer than the right one, 1.4e-04 against 1.95e-02. The failing input fails on the other ten rows, and the control counts it as failed when any row fails (§ 9, E-19).

**C-41, three listings.** The second was taken in the final process, after the pool and before the words were written; the third by the report script.

| Listing | Files | sha256 |
| --- | --- | --- |
| first, before the first import | 1332 | `34561de2cceeb37f8c6421ff2790756c8e988e351aee95424bc4de94026b34c2` |
| second, in the final process, after the pool | 1332 | `34561de2cceeb37f8c6421ff2790756c8e988e351aee95424bc4de94026b34c2` |
| third, by the report script | 1332 | `34561de2cceeb37f8c6421ff2790756c8e988e351aee95424bc4de94026b34c2` |

**The checks of the record** by the report script, which formed (H7) to (H9) again from every state's record:

| Check | Holds | Detail |
| --- | --- | --- |
| the identity formed again from the frozen files | yes | a878138e16c98eb9150676a4e58b24eb698f660fe110a7198563e43dac312520 |
| the tracked scripts equal their frozen copies | yes | 3 files |
| every state and every try of a control carries that identity | yes | 153 states, 15 controls |
| (H7) formed again from every record's energy | yes | largest relative difference 0.0e+00 |
| (H8), (H9) and p_r formed again | yes | largest difference 0.0e+00 in arm A, 0.0e+00 in arm B |
| every gated state meets the gate's clauses in its record and its trail | yes | 108 states |
| every solve of arm A is at its residual | yes | 44 solves |
| the reason final.json names for arm B's word lists every part of the clause that held | **no** | final.json names ['d1']; the ratio of (H8), 1.0236, is at least 1 as well |
| ALL_DONE and final.json give the same words | yes | NOT DECIDED, NOT CONVERGING |

## 7. The author's dated expectation

The author's expectation, dated before the run (A10): "EXPONENT 1 with the constant 0.589 of −64π"; "no bar was set toward it". Arm B's word is NOT DECIDED, NOT CONVERGING, so no statement is made on the expectation, in either direction.

| Item | Given By The Run | Expectation |
| --- | --- | --- |
| arm B's word | NOT DECIDED, NOT CONVERGING | EXPONENT 1 |
| the constant's word | not given | 0.589 of −64π |

The printed numbers, all together, as numbers with no word:

| Printed Number | Read |
| --- | --- |
| p_r on rungs 1, 2, 3, 4 | 1.0152, 1.0144, 1.0109, 1.0056 |
| K_r over −64π c(δ) on rungs 1, 2, 3, 4 | 1.0186, 1.0090, 1.0030, 1.0009 |
| p∞, an extrapolation whose licensing clauses were not met | 0.9542 |
| K∞ over −64π c(δ), an extrapolation whose licensing clauses were not met | 0.999746 |
| K_4 over −64π c(δ) of rung 4's own start, unrelaxed: rung 4 started from (H11) | 1.0001 |

## 8. The two amendments, how the code was read, the freeze

**Amendment 1** was written after the author's answers to the plan's three questions and before any run. Among its changes:

| What | It Read | It Reads |
| --- | --- | --- |
| the twist | ψ = 0 at the start, on the axis and on the outer nodes | ψ = 90° there (A2) |
| the outer nodes | arccos u | (H11) on the state's own u (A2) |
| the box coefficient of arm B | 8 | 8 c(δ) (A4) |
| the boxes and the box words of arm B | three boxes on rungs 1 to 3, two box words, a remainder bar of 2e-4 | two boxes on every rung, one box word, a residual bar of 5e-4 (A2, A4) |
| the starts | the flux-labeling seed on every rung; a second start with ψ drawn within ±0.3 | arccos u on rungs 1 to 3 and (H11) on rung 4; the second start from (H11) with a draw within ±0.1 (A3) |
| the singles of arm B | one per distance | both (A5) |
| the constant | no word | CONSTANT MET or CONSTANT NOT MET, under EXPONENT 1 only (A4) |
| C-40, its arm B half | the two singles' energies equal within 1e-8 | replaced by solving both singles, after a plan-time reading showed that correct code would have missed that bar; the difference is printed (A5) |
| C-42, the unwound state | a pair 6 spacings apart | a pair 4 spacings apart, after 2500 evaluations, with no gate asked (A3) |
| C-38, the sets with a box term | the plan's | restated, with two sets added for the box word and two for the constant (A4) |
| new controls | none | C-43, the reduced form, and C-44, the outer map (A8) |
| the sizes and the cut order | § 11's | replaced (A9) |

A10 states of it: "Four changes of this amendment remove or narrow a route to a word other than the expected one, and all were made after plan-time readings". They are the box clause, replaced after it read NO LIMIT IN THE BOX on ladders planted with exponent 1 and lattice noise; the box bar, raised from 2e-4 to 5e-4 after a projection put the expected reading at about 2e-4; the draw, cut from ±0.3 to ±0.1 after ±0.3 had lost singles; and rung 4's start, moved to (H11) after the counts of the plan-time probes.

**What the record shows of the box bar.** The largest box residual read 2.09e-04 (rung 2, 4d0), above the 2e-4 that A4 calls the bar first taken. At that bar the rule's earlier clause would have given NOT DECIDED, BOX RESIDUAL ABOVE BAR, another NOT DECIDED word.

**The readings of the code.** Two readers read the code before the freeze, separately, each with tests of its own on toys and planted ladders, and read it again after the fixes:

| Reading | Blocker | Major | Minor |
| --- | --- | --- | --- |
| first, by a second reader with tests of its own: the equations and gradients, the gate, the controls, the readouts | 0 | 4 | 10 |
| first, by a third reader with tests of its own: the rule, the readings, the launcher, the page's rules | 0 | 2 | 8 |
| Amendment 2's text against the plan and both reports, by the third reader | 0 | 2 | 6 |
| again, by the second reader, after the fixes | 0 | 1 | 1 |
| again, by the third reader, after the fixes | 0 | 1 | 4 |

What the readings found, and the fix of each:

| # | Found | Fix |
| --- | --- | --- |
| 1 | C-37 could not fail on the gate it guards, and its failing input did not fail as § 9 wrote | Amendment 2, B1; the control asks the stopped, the opening and the kept ratio against 1e-6 and scans the full descent with the weak gate |
| 2 | a control was met though its failing input did not fail | Amendment 2, B2; one function joins the known answer and the failing input for every control |
| 3 | results of two script versions could mix unseen | every record and every saved descent carries the frozen identity and the state's parameters; another is refused |
| 4 | the controls formed in the pool counted no tries | C-34, C-39, C-41 and the unwound state count theirs; between tries only the control's own function may differ from the frozen copy |
| 5 | a control's fix could loosen its own bar | every bar and known answer in one table outside the functions; a changed comparison inside a control is refused |
| 6 | the check after § 11's one fix would have reproduced C-42's ungated toy | it would reproduce the cheapest gated state of arm B's ladder and one state of arm A |
| 7 | C-37 stayed met with a gate loosened to 2e-6 or 1e-5 on toys | it asks the ratio at the opening evaluation as well |
| 8 | C-31 compared (H5) with weights of its own source | the edges are summed again from the node positions alone |
| 9 | C-32 compared two formulas typed in the control | it runs on the map the starts use, in 40 digits |
| 10 | (H9)'s exception at a converged distance was not in the page | Amendment 2, B3; both forms are printed, with a flag |
| 11 | prints missing or suppressed: O22 for arm A, the two singles, the drift sentence, the spreads, partial O19 and O20 | printed |
| 12 | C-41 did not guard arm A's word; two starts could run at once; a missing cap time meant no cap | guarded; one lock; the start is refused |
| 13 | a freeze that brings back earlier scripts could confuse the chain; saves of the standing identity could be set aside; a control's traceback left the run blocked | freezes keyed by folder; only refused saves set aside; that control's fix clears it |

**Amendment 2** was written after the first readings and before any control or run, because "three clauses, of § 9 and § 5, could not be carried out as written or left a choice open". B1 corrected C-37's failing input: "the plan's row was derived and the derivation was wrong". B2 wrote when a control is met and counted the tries of every control. B3 wrote the exception of (H9) at a converged distance, "not the stricter of the two readings", with both forms printed. In B4's words, "no bar, grid, start, draw, cap, coefficient or word changes, and no known answer other than C-37's second row". The readings in hand when it was written were the descents of three single cores that are no control's input (B1's table) and, for B3, 20,000 planted ladders with noise, on 38 of which the exception changed the word, from NOT DECIDED, BETWEEN BARS to EXPONENT 1; no control had run at its own input and no two-core state had been relaxed on a planned grid.

**The freeze.** One freeze, identity `a878138e16c98eb9150676a4e58b24eb698f660fe110a7198563e43dac312520`, the sha256 over the sorted per-file lines of the first three files; the report script is outside it.

| Script | sha256 |
| --- | --- |
| `m5_78_run.py` | `931057ff59d333a038ba1c6e153c7240d5566a120e24950462d4624aa4cc08d8` |
| `m5_78_energy.py` | `aa36ab5ea6b0271f0eb579b46b6c0aacc06fa092a47257f857bcbe10be27f022` |
| `m5_21_2b_a_instrument.py` | `d270154d07379133b3bc514f5713eb37f77a77875e0dcf86070e6aa711bcd357` |
| `m5_78_report.py` | `be1253cc3add557bb8d6f0a0538ddfa5ff89b23a97c1c495016da3c1e621ae25` |

## 9. Deviations and readings

Each with the plan's sentence it concerns:

| # | Kind | The Plan's Sentence | The Reading Taken, Or What Was Done | What Rests On It |
| --- | --- | --- | --- | --- |
| E-1 | reading | § 2: "200 further evaluations changing the energy by less than 1e-9 of it" | the fall from the opening evaluation to the lowest energy of the window; if it is larger the gate waits for the next evaluation at or below 1e-6; the state read is the lowest of the window that is itself at or below 1e-6; the 200 count within the cap (B4 for the first part) | every arm B energy, below 1e-9 of it |
| E-2 | reading | § 2: "limited-memory quasi-Newton descent (20 pairs) from the seed" | the L-BFGS-B routine of scipy without bounds, stepped so that its workspace can be saved; where it ends by itself it starts again from its point with an empty memory. No state of the run needed it | none |
| E-3 | form | § 2, the descent | the energy is summed with a carry and the routine compares the energy less its start value: with a plain sum a single core on rung 4 stalled at round-off above the gate before the freeze | whether the gate is reached on rung 4 |
| E-4 | reading | § 9, C-34: "within 1e-3 of −8π"; A4: "within 1e-3 of −64π c(δ)" | relative; C-35's 1e-9 is absolute | C-34, O25 |
| E-5 | reading | § 5, (H8): "b = Δ_3 if Δ_2 = Δ_1" | equality within 1e-12; the ratio is then 0 if the third change is equal too, and otherwise infinite. Not used by either ladder | none |
| E-6 | reading | § 9: "no word from what it guards" | every control guards arm B's word, C-36 and C-40 through C-34 | none: every control was met |
| E-7 | reading | A2: "makes the word NOT DECIDED" | the second start overrides every word of the ladder but NOT READ; the ladder's own word is printed beside. It overrode nothing | none |
| E-8 | reading | § 10, O21: "two far windows, one near the equator and one near the axis" | from R/4 to R/2 of the core, \|cos θ\| at most 0.2 and sin θ at most 0.2, averaged by volume; in arm A the density times r⁴ without the 1/8, so that a unit charge reads 1 | O21 |
| E-9 | reading | A3: "a pair 4 spacings apart, after 2500 evaluations, with no gate asked" | h = 1/7, uniform to 3, growth 1.10, R = 12 | C-42 |
| E-10 | reading | § 9, C-41: "the imported scripts of record and of their folders" | every file of the scripts folder but this task's own; the one script of record imported is the instrument of the stencil, from a copy, for a print beside C-31 with no bar | C-41 |
| E-11 | reading | § 11 as amended: "longest first"; the pool order of § 11 | the pool started in § 11's order; the projection took the larger end of the two orders | none: nothing was cut |
| E-12 | reading | § 9: "between tries only a defect of the control's own script may change" | no second try under the same function; a comparison inside the function may not change either. Not used | none |
| E-13 | reading | § 11: "a code fault" | an exception or a value that is not finite; a process ended by a signal is an interruption and resumes from its save. Neither occurred | none |
| E-14 | form | § 5, the reason of a word | final.json's reason for arm B's word names 1d0 only; the other part of the same clause, the ratio of (H8) at least 1, held as well (section 3). The word is the same | none |
| E-15 | note | § 9, C-39: "the box term with c_B = 1: about 4 percent off at 4d0" | 3.9 percent at 2R0 and 7.8 percent at R0; at 1d0 on rung 2 the wrong term stays inside the bar in both boxes | C-39's failing input fails on other rows |
| E-16 | note | Amendment 2, B1 and B4 | C-37 is met with the gate's energy clause left out or its window shortened; both are tested on planted traces before the freeze only | C-37 |
| E-17 | form | § 11: "the readers, the rule, the summary, the figures and C-41's second listing" | the summary, the figures and this page were written after the words by a script outside the frozen set, whose sha256 is printed; it took C-41's listing a third time | none |
| E-18 | reading | § 9, the second start: "the difference of the two interaction energies over the first's magnitude" | both interaction energies are formed with the main ladder's singles, since only pairs have a second start; the spread compares the pairs' energies | the spreads; no word depends on it |
| E-19 | reading | Amendment 2, B2: "the same control is not met on its failing input" | a failing input made of several rows counts as failed when any of its rows misses the bar | C-39, whose wrong coefficient stays inside the bar on two of twelve rows; C-35, C-40, C-43 and C-44, where every row misses |

## 10. Limits, not computed, the datasets

The plan's § 15, as written:

| Item | Why |
| --- | --- |
| the paper's candidate action | its static functional for this grid is the author's announced note |
| the folded pair; a pair of total degree 2; cores off the axis | § 6, question 2 |
| cores of finite size, the a²/d³ coefficient | no field of either arm sets a core size (question 3) |
| arm B off its spectrum with the penalty of record | the annihilation channel of § 1 |
| a rerun at another spacing, box or bar after a reading | a rule chosen after a reading |

From A10, "what rung 4's start costs": the unrelaxed (H11) ladder already read EXPONENT 1 and CONSTANT MET, so on that rung the numbers do not show by themselves that the descent moved (§ 5.3 prints how far it did); the second start compares the two kinds of start on every pair of rung 2, "and on no finer rung". No fifth rung was run, and no reading was repeated.

**Scope**: one static lattice functional, the commutator of record at δ = 0.3 held on its spectrum, relaxed for an opposite pair of one-node cores at 2 and 4 d0 on rung 1 and at 1, 2 and 4 d0 on rungs 2 to 4, down to h = d0/32, in boxes of 40 and 80 d0, in the axisymmetric class; it licenses the word NOT DECIDED, NOT CONVERGING and the printed energies of these states, and it licenses no exponent, no constant, no statement on like charges, on cores of finite size, on the field off its spectrum or on the author's candidate action, and no move of any mark.

**The datasets.** The 153 stored fields stay local under `research/checkpoints/m5_78/run/states/`, one file per state (Θ, ψ and the trail of the descent in arm B, u in arm A), with their sha256 in the summary's `datasets_sha256`. They are regenerated from `research/scripts/` by `python3 -I -B m5_78_run.py --freeze`, then `python3 -I -B ../checkpoints/m5_78/run/scripts_frozen/m5_78_run.py --launch` in an empty run folder that holds `go_epoch.txt` and `cap_epoch.txt`; the run used 7.0e+10 node-evaluations of arm B. The summary, the figures and the tables of this page are regenerated by `python3 -I -B m5_78_report.py --summary ../data/m5_78_summary.json --figures ../plots --tables OUT.md`.
