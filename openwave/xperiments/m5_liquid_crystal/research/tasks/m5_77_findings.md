# M5.77, findings: the kicked descents continued to step 1000, the kick with the plain gradient term, and three short reads

## 1. What this is

> The record of [M5.77](m5_77_task_details.md) under its plan (the TASK PLANNING section, §§ 1 to 19) with its two amendments, run from one frozen set of scripts, identity `2e140038afea9e2f2e1626f5ba3013f645efb3fa246315b09b414142ecefc043` (the second freeze; a first launch under `49c3a72388c01f58ac738495b824e26ab1cf91640cdcf017587714d5f50652ee` stopped after its serial part, § 9). Part 1 continued the stored stops of [M5.75](m5_75_findings.md) from step 300 to step 1000 on A24, A36, A48 and B24, with a second wall at 12 on A24. Part 2 solved the same line with the plain gradient term at three coefficients and ran both record kicks on it. Part 3 made three short reads. Every descent read "no endpoint". The energy fell further on every run of part 1; with the term the fall at the stop was smaller at each larger coefficient. Every control was met as the code reads it under the amended plan; two of them, C-21 for its wall term and C-25 for $`S_{\mathrm{tail}}`$, ran in one part on a toy rebuilt from the plan's words and not on the plan's own toy, and a read made after the run on the plan's toy did not agree within every bar of the two rows (§ 7). Summary: [`m5_77_summary.json`](../data/m5_77_summary.json). Scripts: [`m5_77_plain.py`](../scripts/m5_77_plain.py) (the term, the solve, the checks of a line), [`m5_77_continue.py`](../scripts/m5_77_continue.py) (the continuation, the wall arm, the runs with the term), [`m5_77_reads.py`](../scripts/m5_77_reads.py) (part 3), [`m5_77_run.py`](../scripts/m5_77_run.py) (the controls, the rule (G3), the words, the launcher), importing M5.75's three scripts and what they import unchanged; [`m5_77_report.py`](../scripts/m5_77_report.py) (a reader written after the words, outside the frozen set, sha256 `7da2058ef7f518a985007ff600c0c0014b68e5e34324e9099c35bfaf62bc713e`: the summary, the figures, this page's tables). The records of M5.70, M5.73, M5.74 and M5.75 were not changed by this task (C-29).

## 2. The object, the energies and the method

**The object.** Key H-2 of M5.70's Hessian read (reading A2, $`K_\lambda / \sqrt{\kappa H}`$ = 0.051, δ = 0.03, ε = δ/10, the wall 8), its ½ line on the co-rotating polar grid: A24, A36 and A48 (751 radial nodes, 24, 36 and 48 carrying angles) and B24 (twice the radial density). The unknowns, the kicks (E3) at s = 0.01, the common perturbation n and the readouts O1 to O12 are M5.75's ([its § 2](m5_75_findings.md#2-the-object-the-energy-and-the-method)).

**The energy of part 1** is M5.75's (F1), the change from the line on three times the carrying angles, unchanged, with its checks (F4) and (F5):

```math
\Delta^{(n)} [x] = E_{\mathrm{PG}}^{(n)} \left[ I_n X(x) \right] - E_{\mathrm{PG}}^{(n)} \left[ X_{\mathrm{line}} \right] , \qquad n_E = 3N \qquad (F1)
```

**What a continued run counts,** with s the step from the kick:

```math
\Phi (s) = \Delta^{(n_E)} [x_{\mathrm{kick}}] - \Delta^{(n_E)} [x_s] , \qquad \Phi_c = \Delta^{(n_E)} [x_{300}] - \Delta^{(n_E)} [x_{\mathrm{end}}] \qquad (G1)
```

**The outer tenth and the radial profile,** and the rise of the fall with the wall at 12, at the last stated step $`s_*`$ both runs reached:

```math
\omega_{\mathrm{out}} = \frac{\lVert P_{\mathrm{out}} (x - x_{\mathrm{line}}) \rVert_{\mathsf G}^2}{\lVert x - x_{\mathrm{line}} \rVert_{\mathsf G}^2} \ \ (\rho \ge 0.9 R_w) , \qquad p_k = \frac{\lVert P_k (x - x_{\mathrm{line}}) \rVert_{\mathsf G}^2}{\lVert x - x_{\mathrm{line}} \rVert_{\mathsf G}^2} \qquad (G2)
```

```math
\Phi_{12} (s_*) - \Phi_{8} (s_*) \gt \max \left( 2 \left\lvert \Phi_{8}^{(7576)} (s_*) - \Phi_{8}^{(7577)} (s_*) \right\rvert , \ 10^{-2} \ \Phi_{8} (s_*) \right) \qquad (G4)
```

**The energy of part 2** adds the plain term to the same functional, with the line solved again with it:

```math
\mathcal Q^{(n)} = \sum_{k, q, j} W_q L_k \rho_{kq} \frac{2\pi}{n} \ \tfrac{1}{2} \left( \lVert A_{kj} \rVert_F^2 + \left\lVert \frac{B_{kqj}}{\rho_{kq}} \right\rVert_F^2 \right) , \qquad \Delta_K [x] = \left( E_{\mathrm{PG}}^{(n_E)} + K \mathcal Q^{(n_E)} \right) \left[ I_{n_E} X(x) \right] - \left( E_{\mathrm{PG}}^{(n_E)} + K \mathcal Q^{(n_E)} \right) \left[ X_{\mathrm{line}, K} \right] \qquad (G6)
```

```math
c_* = \sqrt{3 a b} , \qquad a = E_4 [X_{\mathrm{line}}] , \quad b = E_{\mathrm{pin}} [X_{\mathrm{line}}] , \qquad K_j = \frac{c_j}{c_*} \ \frac{c_*}{\mathcal Q [X_{\mathrm{line}}]} , \qquad \frac{c_j}{c_*} = 0.1, \ 0.3, \ 1 \qquad (G7)
```

The three coefficients are labeled three-dimensional values (the plan's § 8).

**The route.** M5.75's R1, unchanged: a trust region in the metric $`\mathsf M = \mathsf H_{\mathrm{line}} + 10 \ \mathsf G`$ with the exact Hessian (in part 2 both with the term), its step along negative curvature, its round-off rule and its end test. A continued run started at the stored stop, at the radius the stored state holds, with a cap of 700 steps, step 1000 from the kick; the runs of part 2 had a cap of 300.

**The checks of a line.** The stationarity relation, the core radius with the grid condition, the slope of the enclosed energy against the slope with the far field's tail, and the core energy:

```math
\sigma = \frac{E_{\mathrm{pin}} - E_4 - \pi K (\lambda_1 - \lambda_2)^{2} w^{2}}{E_{\mathrm{pin}} + E_4} , \qquad \sigma_W = \sigma + \frac{\pi R_w^2 k {u'_w}^2}{E_{\mathrm{pin}} + E_4} , \qquad k = K + 2 K_\lambda w_4 , \quad \lambda_1 - \lambda_2 = \delta , \quad w = \tfrac{1}{2} \qquad (G5)
```

```math
u (r_c) = \tfrac{1}{2} \ u (R_w) , \qquad \# \lbrace k \ge 1 : \rho_k \lt r_c \rbrace \ge 3 \ \ \text{at} \ \ K_1 \qquad (G8)
```

```math
S_{\mathrm{fit}} = \frac{d E_{\mathrm{enc}}}{d \ln R} \ \ (2 \le R \le 6) , \qquad S = \tfrac{\pi}{2} K \delta^{2} , \qquad S_{\mathrm{tail}} = \text{the fit on the same window of} \ S \left( 1 - \frac{K}{2 H R^2} + \frac{K (K + 4 k)}{4 H^2 R^4} \right) \qquad (G9)
```

```math
B = E_{\mathrm{line}, K} - S \ln \frac{R_w}{r_c} \qquad (G10)
```

**The three reads of part 3.** The separable family at zero coupling and its description, the term on the minor block, and the kinetic operator of record as a form in a velocity V:

```math
\mu_\nu = - \frac{(2\nu - 1)^2}{8 \nu^2} , \qquad \delta^2 E \left[ \mathrm{Re} \left( f(\rho) Z e^{i \nu \varphi} \right) \right] = \int \left( \alpha_\nu \lvert f' \rvert^2 + \gamma_\nu \ \mathrm{Re} ( \bar f f' ) + \beta_\nu \lvert f \rvert^2 \right) \rho \ d\rho , \qquad \text{the residual} \ \ \frac{\beta_\nu}{g} - \mu_\nu \qquad (G11)
```

```math
\mathcal Q_{\mathrm{mb}} = \sum_{k, q, j} W_q L_k \rho_{kq} \frac{2\pi}{N} \ \tfrac{1}{2} \left( \lVert \Pi A_{kj} \Pi \rVert_F^2 + \left\lVert \frac{\Pi B_{kqj} \Pi}{\rho_{kq}} \right\rVert_F^2 \right) , \qquad \Pi = \mathrm{diag} (0, 1, 1, 0) \qquad (G12)
```

```math
T [V] = \kappa \sum_{i = \rho, \varphi} \int \left\langle [V, A_i]_\eta , [V, A_i]_\eta \right\rangle_\eta \ dA , \qquad [X, Y]_\eta = X \eta Y - Y \eta X , \quad \langle F, G \rangle_\eta = \mathrm{tr} \left( \eta F \eta G^{\mathsf T} \right) , \quad \eta = \mathrm{diag} (-1, 1, 1, 1) \qquad (G13)
```

```math
T [V_{\mathrm{time}}] = - 2 \kappa \sum_i \int \lVert A_i v \rVert^2 \ dA \lt 0 , \qquad T [V_{\mathrm{dir}}] = + 2 \kappa \sum_i \int \lVert A_i v \rVert^2 \ dA \gt 0 \qquad (G14)
```

**The rule (G3),** per record kick over A24, A36, A48 and B24, each outcome by the first row that applies (the plan's § 5):

| Outcome | Rule (G3), In Short |
| --- | --- |
| DEFORMED LINE | an endpoint on every rung, no flag at the grid's limits; $`w_{3/2} + w_0 \ge 0.9`$, $`f_{\mathrm{top}} \le 10^{-3}`$, $`\omega_{\mathrm{out}} \le 10^{-3}`$; the falls converged within 1e-2 (A24 and A36 against A48, B24 against A24) |
| A MINIMUM ON THE LADDER | the same with the content clause missed |
| MOVES TO THE GRID'S LIMIT | M5.75 § 5: the checks held, $`f_{\mathrm{top}} \ge 0.1`$ on each angular rung, the mean number growing with the rung, the fall resolved |
| MOVES TO THE WALL (part 1) | (a) on every rung $`\omega_{\mathrm{out}} \ge 10^{-3}`$ and at least ten times its value at step 300; (b) on A24 the rise (G4) |
| FALLS FURTHER, NO ENDPOINT (part 1) | on A24, A36 and A48 the checks held, $`\Phi_c \gt 10^{-2} \ \Phi(300) + 10^{-11} \lvert E_{\mathrm{line}} \rvert`$, $`f_{\mathrm{top}} \lt 0.1`$, $`\omega_{\mathrm{out}} \lt 10^{-3}`$; no endpoint on some rung |
| FALLS, NO ENDPOINT (part 2) | the same with $`\Phi \gt 10^{-2} \ \lvert \Delta_K \rvert + 10^{-11} \lvert E_{\mathrm{line}, K} \rvert`$ in place of the clause on Φc |
| NOT DECIDED | every other case, with what is missing named |

**The equation-to-code map.** Line anchors in the tracked scripts, which equal their frozen copies (§ 9, the checks of the record).

| Equation Or Rule | Script | Function (Line Anchor) |
| --- | --- | --- |
| (G1), a continued run, its start checks | [`m5_77_continue.py`](../scripts/m5_77_continue.py) | [`run_continuation`](../scripts/m5_77_continue.py#L384), [`continue_from`](../scripts/m5_77_continue.py#L279), [`start_checks`](../scripts/m5_77_continue.py#L462) |
| the stop read back (C-17) | [`m5_77_continue.py`](../scripts/m5_77_continue.py) | [`load_stop`](../scripts/m5_77_continue.py#L127) |
| (G2), O13, O14, the radius that holds half | [`m5_77_continue.py`](../scripts/m5_77_continue.py) | [`ring_shares`](../scripts/m5_77_continue.py#L184), [`omega_out`](../scripts/m5_77_continue.py#L190), [`o13`](../scripts/m5_77_continue.py#L197), [`r_half`](../scripts/m5_77_continue.py#L209) |
| (G4), O17, the wall arm | [`m5_77_continue.py`](../scripts/m5_77_continue.py) | [`rise_g4`](../scripts/m5_77_continue.py#L238), [`wall_grid`](../scripts/m5_77_continue.py#L517), [`wall_line_job`](../scripts/m5_77_continue.py#L666), [`run_wall`](../scripts/m5_77_continue.py#L704) |
| (G4) from the trails | [`m5_77_run.py`](../scripts/m5_77_run.py) | [`wall_rise_of`](../scripts/m5_77_run.py#L2760) |
| (G5), k and w4 | [`m5_77_plain.py`](../scripts/m5_77_plain.py) | [`sigma_of`](../scripts/m5_77_plain.py#L462), [`stiffness_k`](../scripts/m5_77_plain.py#L457), [`w4`](../scripts/m5_77_plain.py#L452) |
| (G5) of a state | [`m5_77_continue.py`](../scripts/m5_77_continue.py) | [`sigma_state`](../scripts/m5_77_continue.py#L218) |
| (G6): 𝒬, its gradient, its band, its block | [`m5_77_plain.py`](../scripts/m5_77_plain.py) | [`q_samples`](../scripts/m5_77_plain.py#L95), [`q_change`](../scripts/m5_77_plain.py#L144), [`q_change_grad`](../scripts/m5_77_plain.py#L152), [`add_band`](../scripts/m5_77_plain.py#L201), [`node_blocks`](../scripts/m5_77_plain.py#L241) |
| (G6) in the route: ΔK | [`m5_77_continue.py`](../scripts/m5_77_continue.py) | [`TermProblem`](../scripts/m5_77_continue.py#L784), [`run_term_kick`](../scripts/m5_77_continue.py#L829) |
| (G7) | [`m5_77_plain.py`](../scripts/m5_77_plain.py) | [`coefficients`](../scripts/m5_77_plain.py#L472) |
| the sector solve with the term | [`m5_77_plain.py`](../scripts/m5_77_plain.py) | [`SectorPlain`](../scripts/m5_77_plain.py#L311), [`solve_line`](../scripts/m5_77_plain.py#L346) |
| the carry of a line, its vectors | [`m5_77_continue.py`](../scripts/m5_77_continue.py) | [`carry_line`](../scripts/m5_77_continue.py#L569), [`block_vectors`](../scripts/m5_77_continue.py#L525) |
| (G8) | [`m5_77_plain.py`](../scripts/m5_77_plain.py) | [`core_radius`](../scripts/m5_77_plain.py#L361), [`grid_condition`](../scripts/m5_77_plain.py#L396) |
| (G9), (G10) | [`m5_77_plain.py`](../scripts/m5_77_plain.py) | [`element_energies`](../scripts/m5_77_plain.py#L400), [`slope_fit`](../scripts/m5_77_plain.py#L422), [`s_closed`](../scripts/m5_77_plain.py#L431), [`s_tail`](../scripts/m5_77_plain.py#L435), [`core_energy`](../scripts/m5_77_plain.py#L445) |
| (G11): the density's Hessian, α, γ, β, the residual | [`m5_77_reads.py`](../scripts/m5_77_reads.py) | [`density_hessian`](../scripts/m5_77_reads.py#L91), [`coefficient_mats`](../scripts/m5_77_reads.py#L134), [`separable`](../scripts/m5_77_reads.py#L161) |
| (G11): the stored gaps, the place, the word | [`m5_77_reads.py`](../scripts/m5_77_reads.py) | [`stored_gaps`](../scripts/m5_77_reads.py#L291), [`grid_extrapolate`](../scripts/m5_77_reads.py#L264), [`split_fit`](../scripts/m5_77_reads.py#L274), [`residual_place`](../scripts/m5_77_reads.py#L314), [`words_separable`](../scripts/m5_77_reads.py#L343) |
| (G12), its word | [`m5_77_reads.py`](../scripts/m5_77_reads.py) | [`mb_coefficient`](../scripts/m5_77_reads.py#L392), [`minor_block_read`](../scripts/m5_77_reads.py#L400), [`words_minor`](../scripts/m5_77_reads.py#L448) |
| (G13), (G14), the words | [`m5_77_reads.py`](../scripts/m5_77_reads.py) | [`kinetic_T`](../scripts/m5_77_reads.py#L507), [`k_apply`](../scripts/m5_77_reads.py#L480), [`kinetic_read`](../scripts/m5_77_reads.py#L558), [`words_kinetic`](../scripts/m5_77_reads.py#L546) |
| (G3), the words of §§ 7 and 10 | [`m5_77_run.py`](../scripts/m5_77_run.py) | [`rule_g3`](../scripts/m5_77_run.py#L1956), [`energy_word`](../scripts/m5_77_run.py#L2105), [`end_word`](../scripts/m5_77_run.py#L2130), [`choices_word`](../scripts/m5_77_run.py#L2162), [`words_p1`](../scripts/m5_77_run.py#L2201), [`words_p2`](../scripts/m5_77_run.py#L2239), [`words_p3`](../scripts/m5_77_run.py#L2342) |
| against the author's dated statements | [`m5_77_run.py`](../scripts/m5_77_run.py) | [`against_p1`](../scripts/m5_77_run.py#L2187), [`against_p2`](../scripts/m5_77_run.py#L2299) |
| the controls | [`m5_77_run.py`](../scripts/m5_77_run.py) | [`control_C15`](../scripts/m5_77_run.py#L1239), [`control_C16`](../scripts/m5_77_run.py#L1267), [`control_C17`](../scripts/m5_77_run.py#L1304), [`control_C18`](../scripts/m5_77_run.py#L1371), [`control_C19`](../scripts/m5_77_run.py#L1394), [`control_C20`](../scripts/m5_77_run.py#L1425), [`control_C21`](../scripts/m5_77_run.py#L1490), [`control_C22`](../scripts/m5_77_run.py#L1551), [`control_C23`](../scripts/m5_77_run.py#L1595), [`control_C24`](../scripts/m5_77_run.py#L1628), [`control_C25`](../scripts/m5_77_run.py#L1652), [`control_C26`](../scripts/m5_77_run.py#L1696), [`control_C27`](../scripts/m5_77_run.py#L1733), [`control_C28`](../scripts/m5_77_run.py#L1759), [`control_C29_first`](../scripts/m5_77_run.py#L1832), [`control_C30`](../scripts/m5_77_run.py#L1862), [`repro_C8`](../scripts/m5_77_run.py#L1903) |
| the serial process, the pool, the cut order | [`m5_77_run.py`](../scripts/m5_77_run.py) | [`serial77`](../scripts/m5_77_run.py#L2421), [`run_pool77`](../scripts/m5_77_run.py#L2527), [`cut_order77`](../scripts/m5_77_run.py#L1146), [`final77`](../scripts/m5_77_run.py#L2865) |
| the first functional (F1), (F2), (F4), (F5) | [`m5_75_energy.py`](../scripts/m5_75_energy.py) | [`Sampled`](../scripts/m5_75_energy.py#L122), [`F1`](../scripts/m5_75_energy.py#L187), [`assemble_f2`](../scripts/m5_75_energy.py#L309) |
| the route R1 and its end test | [`m5_75_descent.py`](../scripts/m5_75_descent.py) | [`trust_region`](../scripts/m5_75_descent.py#L320), [`_newton_phase`](../scripts/m5_75_descent.py#L592), [`_end_test`](../scripts/m5_75_descent.py#L552) |
| this page's tables, the summary, the figures, the checks | [`m5_77_report.py`](../scripts/m5_77_report.py) | [`tables`](../scripts/m5_77_report.py#L1205), [`summary`](../scripts/m5_77_report.py#L831), [`figures`](../scripts/m5_77_report.py#L901), [`consistency`](../scripts/m5_77_report.py#L672), [`clauses`](../scripts/m5_77_report.py#L529), [`power_print`](../scripts/m5_77_report.py#L458) |

## 3. The result in one table

| Item | Word (As words.json Gives It) | The Rule's Inputs And Clauses |
| --- | --- | --- |
| part 1, pair-to-director: the outcome (G3) | FALLS FURTHER, NO ENDPOINT | missed for DEFORMED LINE: an endpoint on every rung. Missed for MOVES TO THE GRID'S LIMIT: A24: f_top below 0.1 (or missing); A36: f_top below 0.1 (or missing); A48: f_top below 0.1 (or missing). Missed for MOVES TO THE WALL: A24: omega_out >= 1e-3 and >= 10 times its value at step 300; A36: omega_out >= 1e-3 and >= 10 times its value at step 300; A48: omega_out >= 1e-3 and >= 10 times its value at step 300; B24: omega_out >= 1e-3 and >= 10 times its value at step 300; A24: the rise (G4) with the wall at 12. Every clause of the outcome given met |
| part 1, pair-to-director: the energy | FALLS ON EVERY RUNG | no endpoint within the cap |
| part 1, pair-to-director: the end | NOT CONVERGED | A24: CAP SPENT (the cap of 700 steps spent); A36: CAP SPENT (the cap of 700 steps spent); A48: CAP SPENT (the cap of 700 steps spent); B24: CAP SPENT (the cap of 700 steps spent) |
| part 1, pair-to-time: the outcome (G3) | FALLS FURTHER, NO ENDPOINT | missed for DEFORMED LINE: an endpoint on every rung. Missed for MOVES TO THE GRID'S LIMIT: A24: f_top below 0.1 (or missing); A36: f_top below 0.1 (or missing); A48: f_top below 0.1 (or missing). Missed for MOVES TO THE WALL: A24: omega_out >= 1e-3 and >= 10 times its value at step 300; A36: omega_out >= 1e-3 and >= 10 times its value at step 300; A48: omega_out >= 1e-3 and >= 10 times its value at step 300; B24: omega_out >= 1e-3 and >= 10 times its value at step 300; A24: the rise (G4) with the wall at 12. Every clause of the outcome given met |
| part 1, pair-to-time: the energy | FALLS ON EVERY RUNG | no endpoint within the cap |
| part 1, pair-to-time: the end | NOT CONVERGED | A24: CAP SPENT (the cap of 700 steps spent); A36: CAP SPENT (the cap of 700 steps spent); A48: CAP SPENT (the cap of 700 steps spent); B24: CAP SPENT (the cap of 700 steps spent) |
| part 1: the two spectator choices | NOT DECIDED | no endpoint |
| the wall arm, pair-to-director: the rise (G4) | no rise | at step 1000: Φ on the wall 12 less Φ on the wall 8 = 4.26e-08, the bar 3.59e-07 |
| the wall arm, pair-to-time: the rise (G4) | no rise | at step 1000: Φ on the wall 12 less Φ on the wall 8 = 5.26e-08, the bar 3.61e-07 |
| part 2, c/c\* = 0.1, pair-to-director: the outcome | FALLS, NO ENDPOINT | missed for DEFORMED LINE: an endpoint on every rung. Missed for MOVES TO THE GRID'S LIMIT: A24: f_top below 0.1 (or missing); A36: f_top below 0.1 (or missing); A48: f_top below 0.1 (or missing). Every clause of the outcome given met |
| the same: the energy | FALLS ON EVERY RUNG | no endpoint within the cap |
| the same: the end | NOT CONVERGED | A24: CAP SPENT (the cap of 300 steps spent); A36: CAP SPENT (the cap of 300 steps spent); A48: CAP SPENT (the cap of 300 steps spent); B24: CAP SPENT (the cap of 300 steps spent) |
| part 2, c/c\* = 0.1, pair-to-time: the outcome | FALLS, NO ENDPOINT | missed for DEFORMED LINE: an endpoint on every rung. Missed for MOVES TO THE GRID'S LIMIT: A24: f_top below 0.1 (or missing); A36: f_top below 0.1 (or missing); A48: f_top below 0.1 (or missing). Every clause of the outcome given met |
| the same: the energy | FALLS ON EVERY RUNG | no endpoint within the cap |
| the same: the end | NOT CONVERGED | A24: CAP SPENT (the cap of 300 steps spent); A36: CAP SPENT (the cap of 300 steps spent); A48: CAP SPENT (the cap of 300 steps spent); B24: CAP SPENT (the cap of 300 steps spent) |
| part 2, c/c\* = 0.1: the two spectator choices | NOT DECIDED | no endpoint |
| part 2, c/c\* = 0.3, pair-to-director: the outcome | FALLS, NO ENDPOINT | missed for DEFORMED LINE: an endpoint on every rung. Missed for MOVES TO THE GRID'S LIMIT: A24: f_top below 0.1 (or missing); A36: f_top below 0.1 (or missing); A48: f_top below 0.1 (or missing). Every clause of the outcome given met |
| the same: the energy | FALLS ON EVERY RUNG | no endpoint within the cap |
| the same: the end | NOT CONVERGED | A24: CAP SPENT (the cap of 300 steps spent); A36: CAP SPENT (the cap of 300 steps spent); A48: CAP SPENT (the cap of 300 steps spent); B24: CAP SPENT (the cap of 300 steps spent) |
| part 2, c/c\* = 0.3, pair-to-time: the outcome | FALLS, NO ENDPOINT | missed for DEFORMED LINE: an endpoint on every rung. Missed for MOVES TO THE GRID'S LIMIT: A24: f_top below 0.1 (or missing); A36: f_top below 0.1 (or missing); A48: f_top below 0.1 (or missing). Every clause of the outcome given met |
| the same: the energy | FALLS ON EVERY RUNG | no endpoint within the cap |
| the same: the end | NOT CONVERGED | A24: CAP SPENT (the cap of 300 steps spent); A36: CAP SPENT (the cap of 300 steps spent); A48: CAP SPENT (the cap of 300 steps spent); B24: CAP SPENT (the cap of 300 steps spent) |
| part 2, c/c\* = 0.3: the two spectator choices | NOT DECIDED | no endpoint |
| part 2, c/c\* = 1, pair-to-director: the outcome | FALLS, NO ENDPOINT | missed for DEFORMED LINE: an endpoint on every rung. Missed for MOVES TO THE GRID'S LIMIT: A24: f_top below 0.1 (or missing); A36: f_top below 0.1 (or missing); A48: f_top below 0.1 (or missing). Every clause of the outcome given met |
| the same: the energy | FALLS ON EVERY RUNG | no endpoint within the cap |
| the same: the end | NOT CONVERGED | A24: CAP SPENT (the cap of 300 steps spent); A36: SHALLOW SADDLE AT ROUND-OFF (the radius reached 1e4 times its start with the predicted decrease below 1e3 rho); A48: SHALLOW SADDLE AT ROUND-OFF (the radius reached 1e4 times its start with the predicted decrease below 1e3 rho); B24: SHALLOW SADDLE AT ROUND-OFF (the radius reached 1e4 times its start with the predicted decrease below 1e3 rho) |
| part 2, c/c\* = 1, pair-to-time: the outcome | FALLS, NO ENDPOINT | missed for DEFORMED LINE: an endpoint on every rung. Missed for MOVES TO THE GRID'S LIMIT: A24: f_top below 0.1 (or missing); A36: f_top below 0.1 (or missing); A48: f_top below 0.1 (or missing). Every clause of the outcome given met |
| the same: the energy | FALLS ON EVERY RUNG | no endpoint within the cap |
| the same: the end | NOT CONVERGED | A24: SHALLOW SADDLE AT ROUND-OFF (the radius reached 1e4 times its start with the predicted decrease below 1e3 rho); A36: SHALLOW SADDLE AT ROUND-OFF (the radius reached 1e4 times its start with the predicted decrease below 1e3 rho); A48: SHALLOW SADDLE AT ROUND-OFF (the radius reached 1e4 times its start with the predicted decrease below 1e3 rho); B24: SHALLOW SADDLE AT ROUND-OFF (the radius reached 1e4 times its start with the predicted decrease below 1e3 rho) |
| part 2, c/c\* = 1: the two spectator choices | NOT DECIDED | no endpoint |
| part 3, the separable form | NOT EXACT | at the limit the author named, the grid alone: the residual does not vanish and the gap passes its own step |
| part 3, the term on the minor block | CHANGES THE TREND | KEEPS missed, REMOVES missed |
| part 3, the kinetic sign, pair-to-director vector | POSITIVE | fixed by the block structure |
| part 3, the kinetic sign, pair-to-time vector | NEGATIVE | fixed by the block structure |

**At $`c / c_*`$ = 1 seven of the eight runs did not spend their cap.** There the note "no endpoint within the cap" reads as "no endpoint, stopped before the cap by the route's round-off rule" (§ 5). The words are those of `words.json`.

The falls the words rest on, over the line's energy on each rung (in part 2 the line solved with the term at that coefficient). The spread $`e_\Phi`$ is the sum over the rungs of the distances of the falls themselves from A24's fall, printed over A24's line energy; formed from the ratios of the row it differs in the last digits, since B24's line energy is its own:

| Kick | Fall A24 | A36 | A48 | B24 | Spread e_Phi / A24's Line Energy |
| --- | --- | --- | --- | --- | --- |
| part 1, pair-to-director, step 1000 | 0.5789 | 0.578 | 0.5793 | 0.5847 | 0.00714 |
| part 1, pair-to-time, step 1000 | 0.5822 | 0.5795 | 0.5806 | 0.5806 | 0.00596 |
| part 2, c/c\* = 0.1, pair-to-director | 0.4081 | 0.4047 | 0.4028 | 0.4049 | 0.0118 |
| part 2, c/c\* = 0.1, pair-to-time | 0.4105 | 0.4056 | 0.401 | 0.4059 | 0.019 |
| part 2, c/c\* = 0.3, pair-to-director | 0.3142 | 0.3084 | 0.3071 | 0.3122 | 0.0149 |
| part 2, c/c\* = 0.3, pair-to-time | 0.3125 | 0.3071 | 0.309 | 0.3099 | 0.0115 |
| part 2, c/c\* = 1, pair-to-director | 0.08049 | 0.08049 | 0.08048 | 0.08048 | 1.55e-05 |
| part 2, c/c\* = 1, pair-to-time | 0.08049 | 0.08049 | 0.08049 | 0.08048 | 1.45e-05 |

**What each word licenses, in the plan's words.** FALLS FURTHER, NO ENDPOINT (§ 5): "on each angular rung, the descent continued from the stored stop to its cap lowered (F1) further by Φc, the energy an upper bound on the lowest (F1) reachable from the kick, with no endpoint on the rungs named"; it does not license "that no endpoint exists; that the fall converges, or where; that the continuation is the same creep, or a faster or a slower fall; anything after the cap". FALLS ON EVERY RUNG (M5.75 § 7, kept by the plan's § 7): "on each angular rung the descent from the kick lowered (F1) by the fall printed, an upper bound on the lowest (F1) reachable from the start; not an endpoint, nor a fall of the continuum". NOT CONVERGED: "every other case", with each run's reason; no statement is made on an endpoint, its spectator split or its sector. The two spectator choices NOT DECIDED: "a kick whose energy word is not FALLS, resolved"; no statement is made on whether the two choices end at equal or different falls. No rise by (G4): MOVES TO THE WALL is not given; the wall arm shows "whether, from the same kick by the same route at the same step, the fall on the larger disk exceeds the fall on the wall 8 by more than the second seed's spread", and it does not show "a trend in the wall's radius (two walls); any rung but A24; a limit of the fall" (§ 4). NOT EXACT (§ 12): "every other case, with the gap and the residual printed". CHANGES THE TREND: "every other case, the values printed". POSITIVE and NEGATIVE: the sign of the form (G13) on the one background and the two vectors read, "fixed by the block structure".

A word NOT DECIDED means that no statement is made on that question. The energy at a stop is an upper bound on the lowest energy reachable from the start, with no endpoint word, and every readout of a run below is "at the stop".

The clauses of (G3) in part 1, each with its inputs as the result files hold them. The clauses the plan reads on endpoints read "not read: no endpoint", with their numbers left as prints. The rows change no word; the same table for each coefficient of part 2 is in the summary (`clauses`):

| Kick | Outcome | Clause | As The Result Files Hold It | Met |
| --- | --- | --- | --- | --- |
| pair-to-director | DEFORMED LINE | an endpoint on every rung | A24: CAP SPENT; A36: CAP SPENT; A48: CAP SPENT; B24: CAP SPENT | missed |
| pair-to-director | DEFORMED LINE | no flag AT THE ANGULAR LIMIT or AT THE INNER CUT | A24: none; A36: none; A48: none; B24: none | not read: no endpoint |
| pair-to-director | DEFORMED LINE | w at 3/2 plus w at 0 at least 0.9 | A24: 0.999748; A36: 0.999749; A48: 0.99975; B24: 0.999751 | not read: no endpoint |
| pair-to-director | DEFORMED LINE | f_top at most 1e-3 | A24: 4.75e-08; A36: 8.07e-11; A48: 8.01e-13; B24: 5.79e-08 | not read: no endpoint |
| pair-to-director | DEFORMED LINE | omega_out at most 1e-3 | A24: 2.05e-20; A36: 2.06e-20; A48: 2.04e-20; B24: 7.54e-22 | not read: no endpoint |
| pair-to-director | DEFORMED LINE | the fall converged, each at most 1e-2 | A24 against A48: 0.000781; A36 against A48: 0.00239; B24 against A24: 0.00995 | not read: no endpoint |
| pair-to-director | MOVES TO THE GRID'S LIMIT | (F4) and (F5) held at every check | A24: yes; A36: yes; A48: yes | met |
| pair-to-director | MOVES TO THE GRID'S LIMIT | f_top at least 0.1 | A24: 4.75e-08; A36: 8.07e-11; A48: 8.01e-13 | missed |
| pair-to-director | MOVES TO THE GRID'S LIMIT | mean number A36 / A24 at least 1.25, A48 / A36 at least 1.16 | A36 / A24: 1.00037; A48 / A36: 1.00015 | missed |
| pair-to-director | MOVES TO THE WALL | (a) omega_out at least 1e-3 | A24: 2.05e-20; A36: 2.06e-20; A48: 2.04e-20; B24: 7.54e-22 | missed |
| pair-to-director | MOVES TO THE WALL | (a) omega_out over its value at step 300 at least 10 | A24: 0.675; A36: 0.665; A48: 0.664; B24: 0.642 | missed |
| pair-to-director | MOVES TO THE WALL | (b) the rise (G4) on A24 | Phi_12 - Phi_8: 4.26e-08; the bar: 3.59e-07 | missed |
| pair-to-director | FALLS FURTHER, NO ENDPOINT | an end or a stop with (F4) and (F5) held | A24: yes; A36: yes; A48: yes | met |
| pair-to-director | FALLS FURTHER, NO ENDPOINT | no endpoint on some rung | A24: CAP SPENT; A36: CAP SPENT; A48: CAP SPENT; B24: CAP SPENT | met |
| pair-to-director | FALLS FURTHER, NO ENDPOINT | Phi_c over its bar 1e-2 Phi(300) + 1e-11 E_line, above 1 | A24: 15.2; A36: 16; A48: 16 | met |
| pair-to-director | FALLS FURTHER, NO ENDPOINT | f_top below 0.1 | A24: 4.75e-08; A36: 8.07e-11; A48: 8.01e-13 | met |
| pair-to-director | FALLS FURTHER, NO ENDPOINT | omega_out below 1e-3 | A24: 2.05e-20; A36: 2.06e-20; A48: 2.04e-20 | met |
| pair-to-time | DEFORMED LINE | an endpoint on every rung | A24: CAP SPENT; A36: CAP SPENT; A48: CAP SPENT; B24: CAP SPENT | missed |
| pair-to-time | DEFORMED LINE | no flag AT THE ANGULAR LIMIT or AT THE INNER CUT | A24: none; A36: none; A48: none; B24: none | not read: no endpoint |
| pair-to-time | DEFORMED LINE | w at 3/2 plus w at 0 at least 0.9 | A24: 0.999828; A36: 0.999827; A48: 0.999827; B24: 0.999827 | not read: no endpoint |
| pair-to-time | DEFORMED LINE | f_top at most 1e-3 | A24: 6.35e-09; A36: 1.02e-11; A48: 9.15e-14; B24: 8.63e-09 | not read: no endpoint |
| pair-to-time | DEFORMED LINE | omega_out at most 1e-3 | A24: 2.64e-22; A36: 2.68e-22; A48: 2.66e-22; B24: 1.27e-21 | not read: no endpoint |
| pair-to-time | DEFORMED LINE | the fall converged, each at most 1e-2 | A24 against A48: 0.00278; A36 against A48: 0.00194; B24 against A24: 0.00277 | not read: no endpoint |
| pair-to-time | MOVES TO THE GRID'S LIMIT | (F4) and (F5) held at every check | A24: yes; A36: yes; A48: yes | met |
| pair-to-time | MOVES TO THE GRID'S LIMIT | f_top at least 0.1 | A24: 6.35e-09; A36: 1.02e-11; A48: 9.15e-14 | missed |
| pair-to-time | MOVES TO THE GRID'S LIMIT | mean number A36 / A24 at least 1.25, A48 / A36 at least 1.16 | A36 / A24: 1.00046; A48 / A36: 0.999768 | missed |
| pair-to-time | MOVES TO THE WALL | (a) omega_out at least 1e-3 | A24: 2.64e-22; A36: 2.68e-22; A48: 2.66e-22; B24: 1.27e-21 | missed |
| pair-to-time | MOVES TO THE WALL | (a) omega_out over its value at step 300 at least 10 | A24: 0.69; A36: 0.667; A48: 0.659; B24: 0.666 | missed |
| pair-to-time | MOVES TO THE WALL | (b) the rise (G4) on A24 | Phi_12 - Phi_8: 5.26e-08; the bar: 3.61e-07 | missed |
| pair-to-time | FALLS FURTHER, NO ENDPOINT | an end or a stop with (F4) and (F5) held | A24: yes; A36: yes; A48: yes | met |
| pair-to-time | FALLS FURTHER, NO ENDPOINT | no endpoint on some rung | A24: CAP SPENT; A36: CAP SPENT; A48: CAP SPENT; B24: CAP SPENT | met |
| pair-to-time | FALLS FURTHER, NO ENDPOINT | Phi_c over its bar 1e-2 Phi(300) + 1e-11 E_line, above 1 | A24: 14.3; A36: 15.8; A48: 16.3 | met |
| pair-to-time | FALLS FURTHER, NO ENDPOINT | f_top below 0.1 | A24: 6.35e-09; A36: 1.02e-11; A48: 9.15e-14 | met |
| pair-to-time | FALLS FURTHER, NO ENDPOINT | omega_out below 1e-3 | A24: 2.64e-22; A36: 2.68e-22; A48: 2.66e-22 | met |

## 4. Part 1: the descents continued to step 1000

**The starts.** Fourteen continued runs. Each start was checked before its first step, and every check held to the bit:

| Run | Res. | Kick | Seed Of n | The Stop's sha256 | The Kick Rebuilt, Equal To The Bit | The Saved State Equal To The Stop | The Start Value Recomputed, Equal To The Stored | The First Energy, Equal To M5.75's Held Energy | The Radius Taken Up |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `C_R1_A24_dir+` | A24 | pair-to-director + | 7576 | `5e9df64b38d6...`, as due | yes | yes | −8.872736e-11, yes | −3.115196469e-05, yes | 0.000149 |
| `C_R1_A36_dir+` | A36 | pair-to-director + | 7576 | `9445c31f0c8d...`, as due | yes | yes | −8.872736e-11, yes | −3.089742507e-05, yes | 9.29e-06 |
| `C_R1_A48_dir+` | A48 | pair-to-director + | 7576 | `774036658769...`, as due | yes | yes | −8.872736e-11, yes | −3.096440971e-05, yes | 0.000149 |
| `C_R1_B24_dir+` | B24 | pair-to-director + | 7576 | `8ee4ba2195ce...`, as due | yes | yes | −8.92341e-11, yes | −3.100133793e-05, yes | 7.46e-05 |
| `C_R1_A24_time+` | A24 | pair-to-time + | 7576 | `b313b5e151dc...`, as due | yes | yes | −8.885102e-11, yes | −3.15963677e-05, yes | 9.3e-06 |
| `C_R1_A36_time+` | A36 | pair-to-time + | 7576 | `3d14d58ae84e...`, as due | yes | yes | −8.885102e-11, yes | −3.102506855e-05, yes | 1.86e-05 |
| `C_R1_A48_time+` | A48 | pair-to-time + | 7576 | `a780b8655afc...`, as due | yes | yes | −8.885102e-11, yes | −3.095031389e-05, yes | 1.86e-05 |
| `C_R1_B24_time+` | B24 | pair-to-time + | 7576 | `89f9ea8c42a1...`, as due | yes | yes | −8.93588e-11, yes | −3.112668149e-05, yes | 0.000298 |
| `C_R1_A24_dir+_n7577` | A24 | pair-to-director + | 7577 | `de4945e521f0...`, as due | yes | yes | −8.872733e-11, yes | −3.089801851e-05, yes | 7.44e-05 |
| `C_R1_A24_time+_n7577` | A24 | pair-to-time + | 7577 | `23c76c263a76...`, as due | yes | yes | −8.885102e-11, yes | −3.132566661e-05, yes | 1.86e-05 |
| `C_R1_A24_dir-` | A24 | pair-to-director − | 7576 | `4888cb728ab7...`, as due | yes | yes | −8.872732e-11, yes | −3.11297463e-05, yes | 3.72e-05 |
| `C_R1_A24_dir+_n0` | A24 | pair-to-director + | none (n = 0) | `0a9d598a4a87...`, as due | yes | yes | −8.872734e-11, yes | −3.117941449e-05, yes | 1.86e-05 |
| `C_R1_A24_dir-_n0` | A24 | pair-to-director − | none (n = 0) | `9e6eb1f2f6df...`, as due | yes | yes | −8.872734e-11, yes | −3.117941449e-05, yes | 1.86e-05 |
| `C_R1_A24_time+_n0` | A24 | pair-to-time + | none (n = 0) | `313362d05720...`, as due | yes | yes | −8.885101e-11, yes | −3.103434e-05, yes | 9.3e-06 |

**How each run ended.** A step is completed along a vector when it ends inside the radius while the Hessian still has a negative direction; the completion takes the vector that its inverse iteration reaches, and in brackets stands how many of those vectors had a positive quotient, along which the curvature is not negative: 1919 of 5875 over the sixteen runs from step 300. Every one of the sixteen runs, the fourteen continued ones and the two of the wall arm (A24w12, whose first 300 steps were fresh), spent its cap; none reached an endpoint. The falls are over the line's energy:

| Run | Res. | Kick | Seed Of n | Reason | Steps Against The Cap | Accepted | Steps Completed Along A Vector (Of Them, Its Quotient Positive) | Factorizations, Solve Pairs | Fall / E_line At 300 | 350 | 400 | 500 | 700 | 1000 (The Stop) | Φc / E_line | Counts At -1e-6, -1e-5, -1e-4, Each Flagged (The Line's At -1e-5) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `C_R1_A24_dir+` | A24 | pair-to-director + | 7576 | CAP SPENT | 700/700 | 486 | 369 (119) | 5700, 10466 | 0.5024 | 0.5128 | 0.5217 | 0.5375 | 0.5585 | 0.5789 | 0.0765 | 1139, 1033, 967 (88) |
| `C_R1_A36_dir+` | A36 | pair-to-director + | 7576 | CAP SPENT | 700/700 | 486 | 375 (117) | 5555, 10556 | 0.4983 | 0.5084 | 0.517 | 0.5333 | 0.5566 | 0.578 | 0.0797 | 2134, 1971, 1866 (136) |
| `C_R1_A48_dir+` | A48 | pair-to-director + | 7576 | CAP SPENT | 700/700 | 484 | 376 (138) | 5586, 10542 | 0.4994 | 0.5113 | 0.5195 | 0.537 | 0.5585 | 0.5793 | 0.08 | 2617, 2398, 2262 (184) |
| `C_R1_B24_dir+` | B24 | pair-to-director + | 7576 | CAP SPENT | 700/700 | 497 | 400 (117) | 5500, 10921 | 0.5 | 0.5133 | 0.5229 | 0.5389 | 0.5623 | 0.5847 | 0.0847 | 1532, 1395, 1282 (88) |
| `C_R1_A24_time+` | A24 | pair-to-time + | 7576 | CAP SPENT | 700/700 | 484 | 383 (141) | 5661, 10699 | 0.5096 | 0.5189 | 0.5281 | 0.543 | 0.5633 | 0.5822 | 0.0726 | 1288, 1183, 1117 (88) |
| `C_R1_A36_time+` | A36 | pair-to-time + | 7576 | CAP SPENT | 700/700 | 488 | 330 (110) | 5610, 9620 | 0.5004 | 0.5127 | 0.5221 | 0.5378 | 0.5592 | 0.5795 | 0.0791 | 2743, 2574, 2463 (136) |
| `C_R1_A48_time+` | A48 | pair-to-time + | 7576 | CAP SPENT | 700/700 | 477 | 358 (125) | 5597, 10155 | 0.4992 | 0.5128 | 0.5221 | 0.5377 | 0.5605 | 0.5806 | 0.0814 | 3508, 3289, 3148 (184) |
| `C_R1_B24_time+` | B24 | pair-to-time + | 7576 | CAP SPENT | 700/700 | 490 | 399 (126) | 5681, 10970 | 0.502 | 0.5128 | 0.5213 | 0.5371 | 0.561 | 0.5806 | 0.0786 | 1947, 1808, 1692 (88) |
| `C_R1_A24_dir+_n7577` | A24 | pair-to-director + | 7577 | CAP SPENT | 700/700 | 480 | 374 (133) | 5523, 10488 | 0.4983 | 0.5119 | 0.5215 | 0.538 | 0.5606 | 0.5807 | 0.0823 | 968, 865, 794 (88) |
| `C_R1_A24_time+_n7577` | A24 | pair-to-time + | 7577 | CAP SPENT | 700/700 | 490 | 367 (116) | 5668, 10355 | 0.5052 | 0.517 | 0.5252 | 0.5404 | 0.56 | 0.5805 | 0.0753 | 1366, 1263, 1194 (88) |
| `C_R1_A24_dir-` | A24 | pair-to-director − | 7576 | CAP SPENT | 700/700 | 493 | 359 (140) | 5563, 10109 | 0.502 | 0.5176 | 0.5268 | 0.542 | 0.5642 | 0.5826 | 0.0805 | 1161, 1057, 988 (88) |
| `C_R1_A24_dir+_n0` | A24 | pair-to-director + | none (n = 0) | CAP SPENT | 700/700 | 490 | 356 (91) | 6376, 10154 | 0.5028 | 0.5138 | 0.5232 | 0.5387 | 0.56 | 0.581 | 0.0782 | 1068, 965, 897 (88) |
| `C_R1_A24_dir-_n0` | A24 | pair-to-director − | none (n = 0) | CAP SPENT | 700/700 | 490 | 356 (91) | 6376, 10154 | 0.5028 | 0.5138 | 0.5232 | 0.5387 | 0.56 | 0.581 | 0.0782 | 1068, 965, 897 (88) |
| `C_R1_A24_time+_n0` | A24 | pair-to-time + | none (n = 0) | CAP SPENT | 700/700 | 502 | 349 (110) | 6301, 10005 | 0.5005 | 0.5145 | 0.5237 | 0.5396 | 0.5606 | 0.5821 | 0.0816 | 1267, 1165, 1096 (88) |
| `W12_dir+` | A24w12 | pair-to-director + | 7576 | CAP SPENT | 700/700 | 486 | 357 (123) | 5580, 10122 | 0.5003 | 0.5132 | 0.5226 | 0.5381 | 0.5602 | 0.5796 | 0.0793 | 1121, 1014, 947 (88) |
| `W12_time+` | A24w12 | pair-to-time + | 7576 | CAP SPENT | 700/700 | 485 | 367 (122) | 5525, 10331 | 0.5067 | 0.5175 | 0.5267 | 0.5417 | 0.5633 | 0.583 | 0.0763 | 1079, 975, 907 (88) |

The rate of the fall at the end, and the three prints that the plan sets beside FALLS FURTHER, NO ENDPOINT with no bar: the fall per step over the last 100 steps against the trail's own power law fitted on steps 100 to 300, the count of negative directions against the count at step 300, and σ against its value at step 300. The law is a line in the logarithms through the mean falls of the eight blocks of 25 steps from step 100 to step 300. The ratio was formed from the stored trails after the words (§ 10, E-5); the plan states that its reach, 600 steps past the fit, is not measured by the record:

| Run | Mean Change Per Step / E_line, Last 50 | Last 10 | Last 100 | The Power Law's Mean Over The Last 100 | Ratio | The Law's Exponent | Count Below -1e-5 At 300 (* Flagged), At 1000 (Flagged) | σ At 300, At 1000 | Steps That Rose | Largest (F4) Ratio | Largest (F5) Ratio | Flags |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `C_R1_A24_dir+` | −5.85e-05 | −6.69e-05 | −5.65e-05 | −5.55e-05 | 1.02 | −1.28 | 962*, 1033 | −0.468, −0.564 | 0 | 4.6e-10 | 1.9e-09 | none |
| `C_R1_A36_dir+` | −6.09e-05 | −7.78e-05 | −6.12e-05 | −6.16e-05 | 0.995 | −1.24 | 1360, 1971 | −0.463, −0.562 | 0 | 3.4e-09 | 8.2e-09 | none |
| `C_R1_A48_dir+` | −5.87e-05 | −5.72e-05 | −6e-05 | −5.73e-05 | 1.05 | −1.29 | 1782*, 2398 | −0.465, −0.564 | 0 | 1.3e-09 | 5.1e-10 | none |
| `C_R1_B24_dir+` | −6.88e-05 | −7.61e-05 | −6.77e-05 | −6.39e-05 | 1.06 | −1.21 | 1222, 1395 | −0.465, −0.572 | 0 | 0.00068 | 7.8e-12 | none |
| `C_R1_A24_time+` | −5.58e-05 | −5.74e-05 | −5.44e-05 | −5.35e-05 | 1.02 | −1.3 | 1561*, 1183 | −0.477, −0.568 | 0 | 4.7e-10 | 2e-09 | none |
| `C_R1_A36_time+` | −5.5e-05 | −6.95e-05 | −5.69e-05 | −6.99e-05 | 0.814 | −1.16 | 2021*, 2574 | −0.466, −0.564 | 0 | 1e-09 | 1.2e-09 | none |
| `C_R1_A48_time+` | −6.21e-05 | −5.98e-05 | −6.35e-05 | −5.1e-05 | 1.25 | −1.37 | 2849*, 3289 | −0.464, −0.566 | 0 | 4.6e-10 | 5.3e-09 | none |
| `C_R1_B24_time+` | −5.78e-05 | −5.36e-05 | −6.11e-05 | −7.53e-05 | 0.812 | −1.13 | 1851*, 1808 | −0.468, −0.566 | 0 | 6.9e-10 | 1.8e-10 | none |
| `C_R1_A24_dir+_n7577` | −6.32e-05 | −4.29e-05 | −5.96e-05 | −6.43e-05 | 0.927 | −1.21 | 934*, 865 | −0.463, −0.567 | 0 | 5.9e-10 | 3.9e-09 | none |
| `C_R1_A24_time+_n7577` | −5.46e-05 | −4.71e-05 | −5.82e-05 | −6.8e-05 | 0.855 | −1.19 | 1675*, 1263 | −0.472, −0.566 | 0 | 5.8e-10 | 6.3e-12 | none |
| `C_R1_A24_dir-` | −5.56e-05 | −6.87e-05 | −5.5e-05 | −6.08e-05 | 0.904 | −1.25 | 959*, 1057 | −0.468, −0.569 | 0 | 6.9e-10 | 5.3e-10 | none |
| `C_R1_A24_dir+_n0` | −6.45e-05 | −7.7e-05 | −6.23e-05 | −5.88e-05 | 1.06 | −1.24 | 916*, 965 | −0.469, −0.566 | 0 | 1.8e-09 | 2.9e-09 | none |
| `C_R1_A24_dir-_n0` | −6.45e-05 | −7.7e-05 | −6.23e-05 | −5.88e-05 | 1.06 | −1.24 | 916*, 965 | −0.469, −0.566 | 0 | 1.8e-09 | 2.9e-09 | none |
| `C_R1_A24_time+_n0` | −6.6e-05 | −5.98e-05 | −6.72e-05 | −6.81e-05 | 0.987 | −1.19 | 1388*, 1165 | −0.468, −0.568 | 0 | 7.3e-07 | 8.4e-12 | none |
| `W12_dir+` | −5.45e-05 | −6.86e-05 | −5.55e-05 | −5.67e-05 | 0.979 | −1.26 | not stored, 1014 | −0.466, −0.565 | 0 | 3.7e-10 | 4.6e-09 | none |
| `W12_time+` | −5.59e-05 | −5.19e-05 | −6.28e-05 | −6.56e-05 | 0.958 | −1.22 | not stored, 975 | −0.477, −0.569 | 0 | 6.9e-07 | 1.2e-11 | none |

No step of any run raised the energy, and (F4) and (F5) held at every check. Every count of part 1 carries the count's own flag of a singular pivot, as the counts of twelve of the fourteen stops of M5.75 already did (§ 10, E-8), so these counts are not certain to the unit.

![Left: the fall from the kick over the line's energy, steps 0 to 1000, on A24, A36, A48 and B24, for the two record kicks; middle: on A24 the second seed, the second sign, the runs with n = 0 and the wall at 12; right: the mean fall per step in blocks of 25 steps, on logarithmic axes. The dotted line marks step 300, where M5.75 stopped. Each curve ends at the stop, with no endpoint.](../plots/m5_77_continuation.png)

**The radial profile of the change (O13).** The shares $`p_k`$ of (G2) summed over radial bands at every stated step, the outer tenth, the radius that holds half of the change, and the largest angle mean of the two spectator eigenvalues' change with its radius:

| Kick | Res. | Step | Share, rho 1e-3 to 1e-2 | Share, rho 1e-2 to 0.1 | Share, rho 0.1 to 0.3 | Share, rho 0.3 to 1 | Share, rho 1 to 4 | Share, rho 4 to 0.9 R_w | omega_out (rho >= 0.9 R_w) | Radius That Holds Half | Largest Mean Of λ(3) − Line, At rho | Largest Mean Of λ(4) − Line, At rho |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pair-to-director | A24 | 300 | 0.00162 | 0.208 | 0.715 | 0.076 | 9.63e-07 | 1.21e-19 | 3e-20 | 0.168 | 0.000138 at 0.000629 | −5.74e-16 at 4.24e-05 |
| pair-to-director | A24 | 350 | 0.00158 | 0.202 | 0.713 | 0.0838 | 1.06e-06 | 1.25e-19 | 2.9e-20 | 0.172 | 0.000141 at 0.000693 | −6.29e-16 at 0 |
| pair-to-director | A24 | 400 | 0.00155 | 0.197 | 0.711 | 0.0908 | 1.13e-06 | 1.32e-19 | 2.7e-20 | 0.172 | 0.000144 at 0.000745 | −5.74e-16 at 0.000599 |
| pair-to-director | A24 | 500 | 0.0015 | 0.188 | 0.706 | 0.104 | 1.28e-06 | 1.59e-19 | 2.5e-20 | 0.176 | 0.000148 at 0.000822 | −2.11e-12 at 1.48e-07 |
| pair-to-director | A24 | 700 | 0.00142 | 0.176 | 0.698 | 0.125 | 1.47e-06 | 2.45e-19 | 2.3e-20 | 0.185 | 0.000153 at 0.000862 | −2.5e-07 at 1.1e-07 |
| pair-to-director | A24 | 1000 | 0.00136 | 0.166 | 0.686 | 0.147 | 1.65e-06 | 4.17e-19 | 2.1e-20 | 0.19 | 0.000157 at 0.000862 | −7.72e-08 at 1e-07 |
| pair-to-director | A36 | 300 | 0.00163 | 0.21 | 0.715 | 0.0737 | 9.31e-07 | 1.21e-19 | 3.1e-20 | 0.168 | 0.000137 at 0.000599 | −5.55e-16 at 5.81e-05 |
| pair-to-director | A36 | 350 | 0.00159 | 0.204 | 0.714 | 0.081 | 1.02e-06 | 1.23e-19 | 2.9e-20 | 0.168 | 0.00014 at 0.00066 | −5.43e-16 at 2.94e-05 |
| pair-to-director | A36 | 400 | 0.00156 | 0.199 | 0.712 | 0.0876 | 1.09e-06 | 1.28e-19 | 2.8e-20 | 0.172 | 0.000142 at 0.000728 | −5.43e-16 at 2.23e-07 |
| pair-to-director | A36 | 500 | 0.0015 | 0.19 | 0.708 | 0.101 | 1.24e-06 | 1.5e-19 | 2.6e-20 | 0.176 | 0.000146 at 0.000822 | −7.83e-14 at 1.75e-07 |
| pair-to-director | A36 | 700 | 0.00143 | 0.177 | 0.698 | 0.123 | 1.45e-06 | 2.36e-19 | 2.3e-20 | 0.185 | 0.000152 at 0.000905 | −1.35e-07 at 2.58e-07 |
| pair-to-director | A36 | 1000 | 0.00136 | 0.166 | 0.687 | 0.146 | 1.64e-06 | 4.1e-19 | 2.1e-20 | 0.19 | 0.000156 at 0.000905 | −1.75e-07 at 0 |
| pair-to-director | A48 | 300 | 0.00162 | 0.209 | 0.715 | 0.0745 | 9.42e-07 | 1.21e-19 | 3.1e-20 | 0.168 | 0.000137 at 0.000518 | 1.15e-15 at 2.91e-07 |
| pair-to-director | A48 | 350 | 0.00158 | 0.202 | 0.713 | 0.0834 | 1.05e-06 | 1.24e-19 | 2.9e-20 | 0.172 | 0.00014 at 0.000599 | −2.66e-15 at 0 |
| pair-to-director | A48 | 400 | 0.00155 | 0.197 | 0.712 | 0.0898 | 1.12e-06 | 1.3e-19 | 2.8e-20 | 0.172 | 0.000142 at 0.000676 | −8.88e-16 at 0 |
| pair-to-director | A48 | 500 | 0.00149 | 0.187 | 0.706 | 0.105 | 1.28e-06 | 1.59e-19 | 2.5e-20 | 0.176 | 0.000147 at 0.000783 | −2.91e-10 at 5.35e-07 |
| pair-to-director | A48 | 700 | 0.00142 | 0.176 | 0.697 | 0.125 | 1.47e-06 | 2.49e-19 | 2.3e-20 | 0.185 | 0.000153 at 0.000862 | −1.02e-06 at 0 |
| pair-to-director | A48 | 1000 | 0.00135 | 0.165 | 0.686 | 0.148 | 1.66e-06 | 4.29e-19 | 2e-20 | 0.19 | 0.000157 at 0.000884 | 1.77e-06 at 0 |
| pair-to-director | B24 | 300 | 0.00167 | 0.212 | 0.715 | 0.0709 | 9.93e-07 | 2.04e-20 | 1.2e-21 | 0.168 | 0.000138 at 0.000225 | −6.11e-16 at 1.05e-07 |
| pair-to-director | B24 | 350 | 0.00162 | 0.204 | 0.714 | 0.0805 | 1.12e-06 | 3.62e-20 | 1.1e-21 | 0.171 | 0.000142 at 0.000271 | −6.29e-16 at 0 |
| pair-to-director | B24 | 400 | 0.00158 | 0.199 | 0.712 | 0.0879 | 1.21e-06 | 5.49e-20 | 1e-21 | 0.175 | 0.000144 at 0.000325 | −8.88e-16 at 0 |
| pair-to-director | B24 | 500 | 0.00152 | 0.19 | 0.707 | 0.101 | 1.36e-06 | 1.08e-19 | 9.6e-22 | 0.179 | 0.000148 at 0.000429 | −3.99e-10 at 0 |
| pair-to-director | B24 | 700 | 0.00144 | 0.177 | 0.698 | 0.124 | 1.58e-06 | 2.73e-19 | 8.5e-22 | 0.186 | 0.000156 at 0.000603 | 1.65e-07 at 9.33e-07 |
| pair-to-director | B24 | 1000 | 0.00136 | 0.165 | 0.685 | 0.149 | 1.79e-06 | 6.03e-19 | 7.5e-22 | 0.193 | 0.000162 at 0.000715 | 1.3e-09 at 9.56e-07 |
| pair-to-time | A24 | 300 | 0.00159 | 0.203 | 0.713 | 0.0819 | 1.03e-06 | 2.12e-20 | 3.8e-22 | 0.172 | −2.36e-11 at 1.16e-06 | 4.55e-05 at 0.000822 |
| pair-to-time | A24 | 350 | 0.00155 | 0.198 | 0.712 | 0.0892 | 1.11e-06 | 3.23e-20 | 3.6e-22 | 0.172 | −3.89e-09 at 7.7e-07 | 4.63e-05 at 0.000842 |
| pair-to-time | A24 | 400 | 0.00152 | 0.192 | 0.709 | 0.0968 | 1.19e-06 | 4.85e-20 | 3.5e-22 | 0.176 | 3.45e-07 at 1.31e-07 | 4.72e-05 at 0.000884 |
| pair-to-time | A24 | 500 | 0.00147 | 0.184 | 0.704 | 0.11 | 1.33e-06 | 9.14e-20 | 3.2e-22 | 0.181 | −1.7e-07 at 1e-07 | 4.85e-05 at 0.000905 |
| pair-to-time | A24 | 700 | 0.0014 | 0.173 | 0.695 | 0.13 | 1.51e-06 | 2.02e-19 | 2.9e-22 | 0.185 | 7.79e-07 at 0 | 5.01e-05 at 0.000928 |
| pair-to-time | A24 | 1000 | 0.00134 | 0.164 | 0.684 | 0.151 | 1.68e-06 | 3.92e-19 | 2.6e-22 | 0.194 | −5.86e-07 at 0 | 5.13e-05 at 0.000905 |
| pair-to-time | A36 | 300 | 0.00162 | 0.209 | 0.715 | 0.0751 | 9.47e-07 | 1.37e-20 | 4e-22 | 0.168 | 2.16e-16 at 0.357 | 4.57e-05 at 0.000505 |
| pair-to-time | A36 | 350 | 0.00158 | 0.201 | 0.713 | 0.0842 | 1.05e-06 | 2.39e-20 | 3.8e-22 | 0.172 | 2.1e-16 at 0 | 4.68e-05 at 0.000614 |
| pair-to-time | A36 | 400 | 0.00155 | 0.196 | 0.711 | 0.0917 | 1.14e-06 | 3.66e-20 | 3.6e-22 | 0.172 | 3.08e-16 at 0 | 4.76e-05 at 0.000693 |
| pair-to-time | A36 | 500 | 0.00149 | 0.187 | 0.706 | 0.105 | 1.28e-06 | 7.23e-20 | 3.3e-22 | 0.176 | −1.07e-11 at 0 | 4.9e-05 at 0.000802 |
| pair-to-time | A36 | 700 | 0.00142 | 0.176 | 0.697 | 0.126 | 1.47e-06 | 1.71e-19 | 3e-22 | 0.185 | −4.5e-07 at 0 | 5.08e-05 at 0.000862 |
| pair-to-time | A36 | 1000 | 0.00135 | 0.165 | 0.686 | 0.148 | 1.65e-06 | 3.54e-19 | 2.7e-22 | 0.19 | −2.03e-06 at 0 | 5.21e-05 at 0.000884 |
| pair-to-time | A48 | 300 | 0.00163 | 0.209 | 0.715 | 0.0743 | 9.38e-07 | 1.28e-20 | 4e-22 | 0.168 | 2.36e-16 at 0.384 | 4.51e-05 at 0.000728 |
| pair-to-time | A48 | 350 | 0.00158 | 0.201 | 0.713 | 0.0844 | 1.06e-06 | 2.41e-20 | 3.8e-22 | 0.172 | −7.82e-16 at 1.44e-07 | 4.63e-05 at 0.000783 |
| pair-to-time | A48 | 400 | 0.00154 | 0.196 | 0.711 | 0.0918 | 1.14e-06 | 3.65e-20 | 3.6e-22 | 0.172 | 3.3e-14 at 1.16e-07 | 4.71e-05 at 0.000822 |
| pair-to-time | A48 | 500 | 0.00149 | 0.187 | 0.706 | 0.105 | 1.28e-06 | 7.23e-20 | 3.3e-22 | 0.176 | −2.99e-08 at 0 | 4.85e-05 at 0.000884 |
| pair-to-time | A48 | 700 | 0.00141 | 0.175 | 0.696 | 0.127 | 1.49e-06 | 1.82e-19 | 2.9e-22 | 0.185 | −8.83e-08 at 0 | 5.03e-05 at 0.000905 |
| pair-to-time | A48 | 1000 | 0.00134 | 0.164 | 0.685 | 0.149 | 1.67e-06 | 3.72e-19 | 2.7e-22 | 0.19 | 3.07e-07 at 0 | 5.16e-05 at 0.000905 |
| pair-to-time | B24 | 300 | 0.00166 | 0.211 | 0.715 | 0.0723 | 1.01e-06 | 2.77e-20 | 1.9e-21 | 0.168 | 2.36e-16 at 0.371 | 4.57e-05 at 0.000245 |
| pair-to-time | B24 | 350 | 0.00162 | 0.205 | 0.714 | 0.0801 | 1.11e-06 | 4.05e-20 | 1.8e-21 | 0.171 | −5.23e-16 at 1e-07 | 4.66e-05 at 0.000277 |
| pair-to-time | B24 | 400 | 0.00159 | 0.2 | 0.712 | 0.0866 | 1.19e-06 | 5.6e-20 | 1.7e-21 | 0.173 | 3.01e-16 at 8.07e-07 | 4.73e-05 at 0.000321 |
| pair-to-time | B24 | 500 | 0.00153 | 0.191 | 0.708 | 0.0998 | 1.34e-06 | 1.05e-19 | 1.6e-21 | 0.179 | −2.25e-14 at 2.64e-07 | 4.86e-05 at 0.000404 |
| pair-to-time | B24 | 700 | 0.00145 | 0.178 | 0.699 | 0.122 | 1.56e-06 | 2.63e-19 | 1.4e-21 | 0.186 | 4.02e-07 at 0 | 5.09e-05 at 0.000534 |
| pair-to-time | B24 | 1000 | 0.00138 | 0.167 | 0.688 | 0.143 | 1.75e-06 | 5.2e-19 | 1.3e-21 | 0.193 | −2e-06 at 0 | 5.26e-05 at 0.00061 |
| pair-to-director | A24w12 | 300 | 0.00163 | 0.209 | 0.715 | 0.0746 | 9.45e-07 | 1.18e-19 | 1.9e-20 | 0.168 | 0.000138 at 0.000599 | −3.02e-15 at 9.81e-07 |
| pair-to-director | A24w12 | 350 | 0.00158 | 0.201 | 0.713 | 0.0841 | 1.06e-06 | 1.22e-19 | 1.8e-20 | 0.172 | 0.000141 at 0.000676 | 1.8e-11 at 0 |
| pair-to-director | A24w12 | 400 | 0.00155 | 0.196 | 0.711 | 0.0917 | 1.14e-06 | 1.3e-19 | 1.7e-20 | 0.172 | 0.000144 at 0.000745 | 7.26e-12 at 0 |
| pair-to-director | A24w12 | 500 | 0.00149 | 0.187 | 0.706 | 0.105 | 1.28e-06 | 1.59e-19 | 1.6e-20 | 0.176 | 0.000148 at 0.000822 | −2.47e-07 at 1.84e-07 |
| pair-to-director | A24w12 | 700 | 0.00142 | 0.175 | 0.697 | 0.127 | 1.49e-06 | 2.54e-19 | 1.4e-20 | 0.185 | 0.000153 at 0.000862 | −3.55e-07 at 1.55e-07 |
| pair-to-director | A24w12 | 1000 | 0.00135 | 0.165 | 0.686 | 0.148 | 1.66e-06 | 4.25e-19 | 1.3e-20 | 0.19 | 0.000157 at 0.000862 | −1.73e-06 at 0 |
| pair-to-time | A24w12 | 300 | 0.00159 | 0.204 | 0.714 | 0.0806 | 1.01e-06 | 6.77e-20 | 8.1e-21 | 0.168 | −6.26e-10 at 4.51e-07 | 4.5e-05 at 0.00115 |
| pair-to-time | A24w12 | 350 | 0.00156 | 0.198 | 0.712 | 0.088 | 1.1e-06 | 7.59e-20 | 7.7e-21 | 0.172 | 4.88e-07 at 0 | 4.58e-05 at 0.0011 |
| pair-to-time | A24w12 | 400 | 0.00153 | 0.193 | 0.71 | 0.0955 | 1.18e-06 | 8.89e-20 | 7.3e-21 | 0.176 | −1.9e-07 at 3.8e-07 | 4.65e-05 at 0.00107 |
| pair-to-time | A24w12 | 500 | 0.00147 | 0.185 | 0.705 | 0.109 | 1.32e-06 | 1.27e-19 | 6.8e-21 | 0.181 | −8.66e-07 at 0 | 4.78e-05 at 0.00105 |
| pair-to-time | A24w12 | 700 | 0.0014 | 0.173 | 0.695 | 0.13 | 1.51e-06 | 2.38e-19 | 6.1e-21 | 0.185 | −9.92e-07 at 0 | 4.94e-05 at 0.000998 |
| pair-to-time | A24w12 | 1000 | 0.00134 | 0.163 | 0.683 | 0.152 | 1.69e-06 | 4.35e-19 | 5.5e-21 | 0.194 | 4.32e-07 at 4.4e-07 | 5.07e-05 at 0.00095 |

On every rung and for both kicks the share between ρ = 0.3 and 1 grew at every stated step, the shares inside 0.1 fell, and the share in the outer tenth stayed below 1e-19 and fell from step 300 to step 1000.

![The radial profile of the change at steps 300, 350, 400, 500, 700 and 1000, on A24, A36, A48 and B24: for each record kick the share per unit of the logarithm of the radius, and the angle mean of the change of the spectator eigenvalue that the kick moves. Step 1000 is the stop, no endpoint.](../plots/m5_77_profiles.png)

**The content by number,** with σ of (G5) as a print:

| Kick | Res. | Step | w At 3/2 | w At 0 | Their Sum | w At 3 | w At 9/2 | Mean Number | f_top | σ (G5) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pair-to-director | A24 | 300 | 0.9312 | 0.06857 | 0.999757 | 0.000117 | 7.94e-05 | 1.3978 | 4.76e-08 | −0.4682 |
| pair-to-director | A24 | 350 | 0.9322 | 0.0676 | 0.999756 | 0.000116 | 8.16e-05 | 1.3993 | 5.13e-08 | −0.481 |
| pair-to-director | A24 | 400 | 0.933 | 0.06679 | 0.999755 | 0.000115 | 8.35e-05 | 1.4005 | 5.39e-08 | −0.4917 |
| pair-to-director | A24 | 500 | 0.9344 | 0.06535 | 0.999753 | 0.000114 | 8.73e-05 | 1.4027 | 5.62e-08 | −0.5113 |
| pair-to-director | A24 | 700 | 0.9363 | 0.0634 | 0.99975 | 0.000112 | 9.25e-05 | 1.4056 | 5.41e-08 | −0.5377 |
| pair-to-director | A24 | 1000 | 0.9383 | 0.06147 | 0.999748 | 0.00011 | 9.72e-05 | 1.4085 | 4.75e-08 | −0.5637 |
| pair-to-director | A36 | 300 | 0.9314 | 0.06833 | 0.999758 | 0.000117 | 7.82e-05 | 1.3982 | 1.66e-11 | −0.4631 |
| pair-to-director | A36 | 350 | 0.9324 | 0.06741 | 0.999757 | 0.000116 | 8e-05 | 1.3996 | 1.65e-11 | −0.4753 |
| pair-to-director | A36 | 400 | 0.9331 | 0.06664 | 0.999756 | 0.000115 | 8.17e-05 | 1.4007 | 1.8e-11 | −0.4858 |
| pair-to-director | A36 | 500 | 0.9346 | 0.0652 | 0.999755 | 0.000114 | 8.53e-05 | 1.4029 | 2.62e-11 | −0.506 |
| pair-to-director | A36 | 700 | 0.9367 | 0.0631 | 0.999752 | 0.000111 | 9.09e-05 | 1.4061 | 5.12e-11 | −0.5351 |
| pair-to-director | A36 | 1000 | 0.9386 | 0.06112 | 0.999749 | 0.00011 | 9.61e-05 | 1.409 | 8.07e-11 | −0.5624 |
| pair-to-director | A48 | 300 | 0.9315 | 0.06823 | 0.999759 | 0.000117 | 7.75e-05 | 1.3983 | 1.33e-12 | −0.4647 |
| pair-to-director | A48 | 350 | 0.9326 | 0.06716 | 0.999758 | 0.000115 | 7.97e-05 | 1.4 | 1.26e-12 | −0.4795 |
| pair-to-director | A48 | 400 | 0.9333 | 0.06642 | 0.999757 | 0.000114 | 8.14e-05 | 1.4011 | 1.16e-12 | −0.4892 |
| pair-to-director | A48 | 500 | 0.9349 | 0.06488 | 0.999755 | 0.000113 | 8.55e-05 | 1.4034 | 8.72e-13 | −0.5108 |
| pair-to-director | A48 | 700 | 0.9368 | 0.06293 | 0.999752 | 0.000111 | 9.09e-05 | 1.4063 | 6.88e-13 | −0.5379 |
| pair-to-director | A48 | 1000 | 0.9388 | 0.06098 | 0.99975 | 0.000109 | 9.61e-05 | 1.4092 | 8.01e-13 | −0.5643 |
| pair-to-director | B24 | 300 | 0.9318 | 0.06801 | 0.999761 | 0.000116 | 7.54e-05 | 1.3987 | 4.32e-08 | −0.4653 |
| pair-to-director | B24 | 350 | 0.9329 | 0.06685 | 0.999761 | 0.000114 | 7.74e-05 | 1.4004 | 4.87e-08 | −0.4816 |
| pair-to-director | B24 | 400 | 0.9337 | 0.06602 | 0.999761 | 0.000113 | 7.9e-05 | 1.4017 | 5.33e-08 | −0.4934 |
| pair-to-director | B24 | 500 | 0.9352 | 0.06458 | 0.99976 | 0.000111 | 8.23e-05 | 1.4038 | 6.13e-08 | −0.5131 |
| pair-to-director | B24 | 700 | 0.9373 | 0.06245 | 0.999756 | 0.000109 | 8.91e-05 | 1.407 | 6.77e-08 | −0.5427 |
| pair-to-director | B24 | 1000 | 0.9395 | 0.06029 | 0.999751 | 0.000107 | 9.69e-05 | 1.4103 | 5.79e-08 | −0.5718 |
| pair-to-time | A24 | 300 | 0.9318 | 0.06801 | 0.999807 | 9.07e-05 | 5.62e-05 | 1.3986 | 5.19e-09 | −0.4772 |
| pair-to-time | A24 | 350 | 0.9327 | 0.06713 | 0.999809 | 8.87e-05 | 5.62e-05 | 1.3999 | 5.65e-09 | −0.4886 |
| pair-to-time | A24 | 400 | 0.9335 | 0.06628 | 0.999812 | 8.66e-05 | 5.6e-05 | 1.4011 | 6.04e-09 | −0.4999 |
| pair-to-time | A24 | 500 | 0.9349 | 0.06489 | 0.999816 | 8.32e-05 | 5.58e-05 | 1.4032 | 6.49e-09 | −0.5184 |
| pair-to-time | A24 | 700 | 0.9368 | 0.063 | 0.999822 | 7.83e-05 | 5.52e-05 | 1.406 | 6.63e-09 | −0.5439 |
| pair-to-time | A24 | 1000 | 0.9386 | 0.06119 | 0.999828 | 7.37e-05 | 5.45e-05 | 1.4087 | 6.35e-09 | −0.5682 |
| pair-to-time | A36 | 300 | 0.9319 | 0.06787 | 0.999805 | 9.27e-05 | 5.6e-05 | 1.3988 | 3.35e-12 | −0.4658 |
| pair-to-time | A36 | 350 | 0.933 | 0.06682 | 0.999807 | 9e-05 | 5.61e-05 | 1.4003 | 3.34e-12 | −0.4807 |
| pair-to-time | A36 | 400 | 0.9338 | 0.06596 | 0.99981 | 8.79e-05 | 5.61e-05 | 1.4016 | 3.55e-12 | −0.4923 |
| pair-to-time | A36 | 500 | 0.9353 | 0.06455 | 0.999814 | 8.44e-05 | 5.59e-05 | 1.4037 | 4.66e-12 | −0.5115 |
| pair-to-time | A36 | 700 | 0.9372 | 0.06262 | 0.99982 | 7.93e-05 | 5.55e-05 | 1.4066 | 7.33e-12 | −0.5386 |
| pair-to-time | A36 | 1000 | 0.9391 | 0.06076 | 0.999827 | 7.44e-05 | 5.49e-05 | 1.4094 | 1.02e-11 | −0.5643 |
| pair-to-time | A48 | 300 | 0.9314 | 0.06843 | 0.999804 | 9.31e-05 | 5.65e-05 | 1.3979 | 9.46e-14 | −0.4645 |
| pair-to-time | A48 | 350 | 0.9326 | 0.0672 | 0.999807 | 9.01e-05 | 5.64e-05 | 1.3998 | 8.99e-14 | −0.4813 |
| pair-to-time | A48 | 400 | 0.9334 | 0.06637 | 0.999809 | 8.81e-05 | 5.63e-05 | 1.401 | 8.24e-14 | −0.4925 |
| pair-to-time | A48 | 500 | 0.9348 | 0.06497 | 0.999813 | 8.44e-05 | 5.61e-05 | 1.4031 | 6.73e-14 | −0.5118 |
| pair-to-time | A48 | 700 | 0.9369 | 0.06287 | 0.99982 | 7.9e-05 | 5.56e-05 | 1.4062 | 6.53e-14 | −0.5405 |
| pair-to-time | A48 | 1000 | 0.9388 | 0.06098 | 0.999827 | 7.41e-05 | 5.49e-05 | 1.4091 | 9.15e-14 | −0.5661 |
| pair-to-time | B24 | 300 | 0.932 | 0.06783 | 0.999805 | 9.25e-05 | 5.61e-05 | 1.3988 | 4.84e-09 | −0.468 |
| pair-to-time | B24 | 350 | 0.9329 | 0.06687 | 0.999807 | 9.01e-05 | 5.6e-05 | 1.4003 | 5.42e-09 | −0.4811 |
| pair-to-time | B24 | 400 | 0.9337 | 0.06611 | 0.999809 | 8.82e-05 | 5.59e-05 | 1.4014 | 6.01e-09 | −0.4915 |
| pair-to-time | B24 | 500 | 0.9351 | 0.06468 | 0.999814 | 8.45e-05 | 5.56e-05 | 1.4035 | 7.12e-09 | −0.511 |
| pair-to-time | B24 | 700 | 0.9373 | 0.06252 | 0.999821 | 7.87e-05 | 5.51e-05 | 1.4068 | 8.44e-09 | −0.541 |
| pair-to-time | B24 | 1000 | 0.9391 | 0.0607 | 0.999827 | 7.39e-05 | 5.46e-05 | 1.4095 | 8.63e-09 | −0.566 |
| pair-to-director | A24w12 | 300 | 0.931 | 0.06878 | 0.999757 | 0.000117 | 7.88e-05 | 1.3975 | 4.62e-08 | −0.4658 |
| pair-to-director | A24w12 | 350 | 0.9321 | 0.06761 | 0.999756 | 0.000116 | 8.15e-05 | 1.3993 | 5.13e-08 | −0.4815 |
| pair-to-director | A24w12 | 400 | 0.933 | 0.06674 | 0.999755 | 0.000115 | 8.36e-05 | 1.4006 | 5.41e-08 | −0.4931 |
| pair-to-director | A24w12 | 500 | 0.9344 | 0.06531 | 0.999753 | 0.000113 | 8.74e-05 | 1.4027 | 5.65e-08 | −0.5122 |
| pair-to-director | A24w12 | 700 | 0.9365 | 0.06326 | 0.99975 | 0.000112 | 9.28e-05 | 1.4058 | 5.41e-08 | −0.54 |
| pair-to-director | A24w12 | 1000 | 0.9383 | 0.06141 | 0.999748 | 0.00011 | 9.73e-05 | 1.4086 | 4.76e-08 | −0.5647 |
| pair-to-time | A24w12 | 300 | 0.9318 | 0.068 | 0.999806 | 9.15e-05 | 5.67e-05 | 1.3986 | 5.37e-09 | −0.4772 |
| pair-to-time | A24w12 | 350 | 0.9327 | 0.06715 | 0.999808 | 8.93e-05 | 5.66e-05 | 1.3999 | 5.5e-09 | −0.4869 |
| pair-to-time | A24w12 | 400 | 0.9335 | 0.06631 | 0.99981 | 8.73e-05 | 5.64e-05 | 1.4011 | 5.62e-09 | −0.4981 |
| pair-to-time | A24w12 | 500 | 0.9349 | 0.06491 | 0.999815 | 8.37e-05 | 5.61e-05 | 1.4032 | 5.8e-09 | −0.517 |
| pair-to-time | A24w12 | 700 | 0.9369 | 0.0629 | 0.999822 | 7.85e-05 | 5.54e-05 | 1.4062 | 5.88e-09 | −0.544 |
| pair-to-time | A24w12 | 1000 | 0.9388 | 0.06101 | 0.999828 | 7.36e-05 | 5.46e-05 | 1.409 | 5.69e-09 | −0.5693 |

![The content of the change by co-rotating number, on a logarithmic scale, at the stated steps, for the two record kicks on A24, A36, A48 and B24; the two top numbers of each kind dotted. Step 1000 is the stop, no endpoint.](../plots/m5_77_ladder.png)

**Per term (O10),** the change from the line at the stop over $`\lvert E_{\mathrm{line}} \rvert`$ on 3N angles:

| Kick | Res. | The Commutator | A2 | The Pin | All Three | Largest Difference On 6N, 12N Angles Or 12 Gauss Points |
| --- | --- | --- | --- | --- | --- | --- |
| pair-to-director | A24 | −0.032435 | −0.35078 | −0.19568 | −0.5789 | 1.2e-13 |
| pair-to-director | A36 | −0.032275 | −0.35031 | −0.19538 | −0.57797 | 2.3e-12 |
| pair-to-director | A48 | −0.032895 | −0.35053 | −0.19592 | −0.57935 | 2.8e-13 |
| pair-to-director | B24 | −0.034908 | −0.35192 | −0.19785 | −0.58467 | 4e-07 |
| pair-to-time | A24 | −0.033852 | −0.35146 | −0.19689 | −0.5822 | 9e-13 |
| pair-to-time | A36 | −0.032749 | −0.35083 | −0.19588 | −0.57946 | 2.6e-13 |
| pair-to-time | A48 | −0.033304 | −0.35092 | −0.19636 | −0.58059 | 3.5e-13 |
| pair-to-time | B24 | −0.033174 | −0.35113 | −0.1963 | −0.5806 | 6.3e-14 |
| pair-to-director | A24w12 | −0.032742 | −0.35089 | −0.19595 | −0.57958 | 1.2e-12 |
| pair-to-time | A24w12 | −0.034113 | −0.35178 | −0.19716 | −0.58305 | 4e-10 |

**The other readouts at the stop** (M5.74 § 5's O2 to O6):

| Run | O2 S_d | S_t | P_3 | P_4 | Carrier | Gap Change | O3 Sector (A_other) | O4 A_ps | O5 Largest Tilt | Zero Radius | O6 Share Beyond rho = 4 | Inner-Cut Share |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `C_R1_A24_dir+` | 1.12e-05 | 9.3e-13 | 0.000173 | 2.9e-06 | director-like (lambda_(3)) | −1.12e-05 | leaves its sector (5.42e5) | 1.93e3 | 0.000141 | 1e-07 | 4.4e-19 | 2e-10 |
| `C_R1_A36_dir+` | 1.12e-05 | 2.75e-14 | 0.000182 | 2.92e-06 | director-like (lambda_(3)) | −1.12e-05 | leaves its sector (1.01e5) | 1.93e3 | 0.00014 | 0 | 4.3e-19 | 1.9e-10 |
| `C_R1_A48_dir+` | 1.12e-05 | 3.75e-14 | 0.000184 | 2.95e-06 | director-like (lambda_(3)) | −1.12e-05 | leaves its sector (2.49e5) | 1.94e3 | 0.000141 | 1.55e-07 | 4.5e-19 | 1.9e-10 |
| `C_R1_B24_dir+` | 1.12e-05 | 2.5e-14 | 0.000181 | 9.37e-09 | director-like (lambda_(3)) | −1.12e-05 | leaves its sector (1.59e5) | 1.96e3 | 0.000142 | 1.07e-06 | 6e-19 | 2e-10 |
| `C_R1_A24_time+` | 3.3e-13 | 3.67e-06 | 4.48e-06 | 0.000171 | time-like (lambda_(4)) | 3.67e-06 | leaves its sector (4.15e5) | 1.95e3 | 1.54e-05 | 1e-07 | 3.9e-19 | 2e-10 |
| `C_R1_A36_time+` | 2.33e-14 | 3.69e-06 | 3.23e-06 | 0.000173 | time-like (lambda_(4)) | 3.69e-06 | leaves its sector (2.13e5) | 1.94e3 | 1.53e-05 | 1e-07 | 3.5e-19 | 2e-10 |
| `C_R1_A48_time+` | 1.24e-13 | 3.68e-06 | 3.19e-06 | 0.000177 | time-like (lambda_(4)) | 3.68e-06 | leaves its sector (2.94e5) | 1.94e3 | 1.53e-05 | 1.34e-07 | 3.7e-19 | 2e-10 |
| `C_R1_B24_time+` | 2.49e-15 | 3.72e-06 | 3.32e-06 | 0.00017 | time-like (lambda_(4)) | 3.72e-06 | leaves its sector (7.94e4) | 1.94e3 | 1.53e-05 | 2e-07 | 5.2e-19 | 2e-10 |
| `W12_dir+` | 1.12e-05 | 2.78e-13 | 0.00018 | 4.25e-06 | director-like (lambda_(3)) | −1.12e-05 | leaves its sector (3.87e5) | 1.94e3 | 0.000141 | 1.08e-07 | 4.4e-19 | 2e-10 |
| `W12_time+` | 2.12e-14 | 3.66e-06 | 3.83e-06 | 0.000178 | time-like (lambda_(4)) | 3.66e-06 | leaves its sector (6.68e4) | 1.96e3 | 1.54e-05 | 4.97e-07 | 4.4e-19 | 2e-10 |

**The wall at 12.** The line on the wider disk, solved from the stored line, and its two vectors:

| Reading Of The Line On The Wall 12 | Value | Beside It: Grid A On The Wall 8, Or The Bar's Word |
| --- | --- | --- |
| nodes; ratio of the added ones | 768; 1.0245933 | 751 inside the wall 8, equal to the bit: yes |
| the solve's end test, half decrement over the energy (bar 1e-26) | 4.43e-29 | SOLVED |
| the line's energy | 6.200578001e-05 | 6.200578001e-05 |
| L1, L6 (bar 1e-13); L2 (bar 1e-24) | 6.6e-16, 4.4e-16; 5.5e-28 | met |
| the count below −1e-5 | 88 | 88 |
| the value at 3/2, pair-to-director; L4 (bar 1e-8); the pre-test | −5.680795867; 2.7e-10; MET | −5.680795867 |
| the value at 3/2, pair-to-time; L4 (bar 1e-8); the pre-test | −5.681091569; 2.2e-10; MET | −5.681091571 |

The two walls step by step, with the second seed's spread. (G4) is read at step 1000 alone; the last column applies its two terms at every step as a print:

| Kick | Step | Φ / E_line, Wall 12 | Wall 8 | Wall 8, Seed 7577 | Wall 12 − Wall 8 | Twice The Seeds' Spread | 1e-2 Of The Fall | Above Both |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pair-to-director | 10 | 0.0013117 | 0.0013117 | 0.0013117 | −7.76e-12 | 5.89e-10 | 1.31e-05 | no |
| pair-to-director | 30 | 0.2314 | 0.2314 | 0.2314 | −1.52e-08 | 3.19e-07 | 0.00231 | no |
| pair-to-director | 100 | 0.40776 | 0.40898 | 0.40092 | −0.00122 | 0.0161 | 0.00409 | no |
| pair-to-director | 300 | 0.50028 | 0.5024 | 0.49831 | −0.00212 | 0.00819 | 0.00502 | no |
| pair-to-director | 350 | 0.51322 | 0.5128 | 0.51192 | 0.000419 | 0.00177 | 0.00513 | no |
| pair-to-director | 400 | 0.52263 | 0.52169 | 0.52148 | 0.000942 | 0.000409 | 0.00522 | no |
| pair-to-director | 500 | 0.53811 | 0.53749 | 0.53804 | 0.000622 | 0.0011 | 0.00537 | no |
| pair-to-director | 700 | 0.56018 | 0.55852 | 0.56064 | 0.00166 | 0.00423 | 0.00559 | no |
| pair-to-director | 1000 | 0.57958 | 0.5789 | 0.58065 | 0.000686 | 0.00351 | 0.00579 | no |
| pair-to-time | 10 | 0.0013133 | 0.0013133 | 0.0013133 | 1.38e-11 | 1.65e-10 | 1.31e-05 | no |
| pair-to-time | 30 | 0.22593 | 0.22593 | 0.22593 | 1.57e-09 | 8.51e-10 | 0.00226 | no |
| pair-to-time | 100 | 0.40681 | 0.41581 | 0.40725 | −0.009 | 0.0171 | 0.00416 | no |
| pair-to-time | 300 | 0.5067 | 0.50957 | 0.5052 | −0.00287 | 0.00873 | 0.0051 | no |
| pair-to-time | 350 | 0.5175 | 0.51893 | 0.51704 | −0.00144 | 0.00378 | 0.00519 | no |
| pair-to-time | 400 | 0.52665 | 0.52808 | 0.52523 | −0.00143 | 0.00569 | 0.00528 | no |
| pair-to-time | 500 | 0.54169 | 0.54302 | 0.54037 | −0.00134 | 0.0053 | 0.00543 | no |
| pair-to-time | 700 | 0.56334 | 0.56325 | 0.56003 | 8.58e-05 | 0.00645 | 0.00563 | no |
| pair-to-time | 1000 | 0.58305 | 0.5822 | 0.58046 | 0.000849 | 0.00348 | 0.00582 | no |

For both kicks the fall on the wall 12 exceeded the fall on the wall 8 at step 1000 by less than either term of (G4).

**What the plan stated before the run.** § 13 of the plan named FALLS FURTHER, NO ENDPOINT as the expected word of part 1, and said that the word alone "does not tell a further fall of the same creep from a faster or a slower one". Its stated expectations beside the record:

| Stated Before The Run | Read | Against It |
| --- | --- | --- |
| the word FALLS FURTHER, NO ENDPOINT (§ 13) | the word of both kicks | matched |
| the continuation spends its cap (§ 13) | all 14 continued runs and both runs of the wall arm: CAP SPENT | matched |
| a further fall of 0.065 to 0.093 of the line's energy (§§ 3, 13) | 0.0726 to 0.0847 | matched |
| a fall per step at the cap of 4e-5 to 7e-5 (§ 3) | 5.44e-05 to 6.77e-05 over the last 100 steps | matched |
| the clause on Φc met after about 20 steps (§ 13) | after 16 to 25 steps | matched |
| the change spreads outward (§ 13) | the radius that holds half: 0.168 to 0.172 at step 300, 0.19 to 0.194 at the stop | matched |
| toward the wall, "the direction MOVES TO THE WALL reads" (§ 13) | omega_out 3.8e-22 to 3.1e-20 at step 300, 2.6e-22 to 2.1e-20 at the stop | not matched: the outer share did not grow |
| an endpoint would have to clear 916 to 2849 values below the band (§ 13) | at the stops 1033 to 3289 on the record runs, every one flagged | no endpoint; the count fell on some runs and rose on others |

## 5. Part 2: the line and the kicks with the plain gradient term

**The coefficients,** by (G7) on the stored line of grid A, $`a = b`$ = 1.605001e-05, 𝒬 = 0.0057980063: K = 0.0004794654, 0.001438396 and 0.004794654 at $`c / c_*`$ = 0.1, 0.3 and 1, the same three on every rung.

**The solved lines.** Six solves, each met its end test:

| Grid | c/c\* | K | Word | Half Decrement / E (Bar 1e-24) | E_line,K | The Term K𝒬 | The Pin | The Commutator | A2 (The Rest) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 0.1 | 0.0004794654 | SOLVED | 1.2e-28 | 6.4783639e-05 | 2.77578e-06 | 1.62422e-05 | 1.59033e-05 | 2.98624e-05 |
| A | 0.3 | 0.001438396 | SOLVED | 2.7e-28 | 7.0326929e-05 | 8.30258e-06 | 1.66314e-05 | 1.56146e-05 | 2.97783e-05 |
| A | 1 | 0.004794654 | SOLVED | 2.6e-28 | 8.9600538e-05 | 2.73942e-05 | 1.80428e-05 | 1.46538e-05 | 2.95098e-05 |
| B | 0.1 | 0.0004794654 | SOLVED | 5.9e-28 | 6.4781745e-05 | 2.77578e-06 | 1.62418e-05 | 1.59029e-05 | 2.98613e-05 |
| B | 0.3 | 0.001438396 | SOLVED | 1.5e-27 | 7.0325034e-05 | 8.30258e-06 | 1.6631e-05 | 1.56143e-05 | 2.97772e-05 |
| B | 1 | 0.004794654 | SOLVED | 6.2e-27 | 8.9598638e-05 | 2.73941e-05 | 1.80424e-05 | 1.46534e-05 | 2.95087e-05 |

The checks of each solved line. By Amendment 2, (G9) is reported as a check of the term's energy and of the fit, not of the solve; the check of the solve is (G5):

| Grid | c/c\* | σ (G5), Bar 1.5e-4 | σ_W (Print) | r_c (G8) | Nodes Inside r_c (At Least 3) | S_fit | S_fit / S_tail − 1 (G9), Bar 2e-5 | S_fit / S − 1 (Print) | B (G10) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 0.1 | −4.32e-08 | −2.15e-08 | 0.09412358 | 567 | 6.778145e-07 | 1.84e-06 | −2.02e-05 | 6.177233e-05 |
| A | 0.3 | −3.88e-07 | −1.92e-07 | 0.09497876 | 567 | 2.033353e-06 | 1.57e-06 | −6.47e-05 | 6.131139e-05 |
| A | 1 | −4.26e-06 | −2.08e-06 | 0.09801431 | 568 | 6.776803e-06 | 2.41e-06 | −0.000218 | 5.976198e-05 |
| B | 0.1 | −4.32e-08 | −1.33e-08 | 0.09412418 | 1134 | 6.778145e-07 | 1.72e-06 | −2.03e-05 | 6.177044e-05 |
| B | 0.3 | −3.88e-07 | −1.19e-07 | 0.09497745 | 1134 | 2.033353e-06 | 1.48e-06 | −6.45e-05 | 6.130946e-05 |
| B | 1 | −4.26e-06 | −1.29e-06 | 0.09801546 | 1137 | 6.776808e-06 | 2.32e-06 | −0.000218 | 5.976015e-05 |

Beside the plan's estimates (§ 8), made before the run from the stored line, and its core radius 0.0937 without the term:

| c/c\* | E_pin − E_4 Predicted (§ 8) | Read | E_line,K To First Order (§ 8) | Read | The Core Wider By (§ 8) | Read, r_c / 0.0937 |
| --- | --- | --- | --- | --- | --- | --- |
| 0.1 | 3.389e-07 | 3.389e-07 | 6.4786e-05 | 6.4784e-05 | 1.0053 | 1.005 |
| 0.3 | 1.017e-06 | 1.017e-06 | 7.0346e-05 | 7.0327e-05 | 1.016 | 1.014 |
| 1 | 3.389e-06 | 3.389e-06 | 8.9805e-05 | 8.9601e-05 | 1.0541 | 1.046 |

**Whether the line holds at 3/2.** It did not: at every coefficient and on every rung the block at 3/2 has two values below −1e-5, one of each kind, so both record kicks ran everywhere. Over all numbers the count of negative directions of the line was 28, 12 and 4 at the three coefficients, the same on 24, 36 and 48 angles, where without the term it is 88, 136 and 184:

| Res. | c/c\* | Count Below -1e-5, All Numbers | Without The Term | Count In The Block At 3/2 | Values At 3/2 (Dir, Time) | The Line Holds At 3/2 (Dir, Time) | L1, L6 (Bar 1e-13) | L2 (Bar 1e-24) | L4 (Bar 1e-8) | Pre-Test |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A24 | 0.1 | 28 | 88 | 2 | −5.1305, −5.130785 | no, no | 4.2e-16, 6.3e-16 | 5.4e-28 | 3.7e-11, 2.9e-10 | MET, MET |
| A24 | 0.3 | 12 | 88 | 2 | −4.130466, −4.13073 | no, no | 5.8e-16, 1.9e-16 | 7.3e-28 | 3.1e-10, 3.4e-10 | MET, MET |
| A24 | 1 | 4 | 88 | 2 | −1.593522, −1.593708 | no, no | 1.5e-16, 0 | 9.4e-28 | 5e-12, 9.9e-11 | MET, MET |
| A36 | 0.1 | 28 | 136 | 2 | −5.1305, −5.130785 | no, no | 0, 4.2e-16 | 1.1e-27 | 4e-11, 3e-10 | MET, MET |
| A36 | 0.3 | 12 | 136 | 2 | −4.130466, −4.13073 | no, no | 5.8e-16, 1.9e-16 | 1.2e-27 | 3.1e-10, 3.4e-10 | MET, MET |
| A36 | 1 | 4 | 136 | 2 | −1.593522, −1.593708 | no, no | 1.5e-16, 3e-16 | 1.3e-27 | 6.2e-12, 1e-10 | MET, MET |
| A48 | 0.1 | 28 | 184 | 2 | −5.1305, −5.130785 | no, no | 0, 0 | 1.4e-27 | 3.7e-11, 2.9e-10 | MET, MET |
| A48 | 0.3 | 12 | 184 | 2 | −4.130466, −4.13073 | no, no | 7.7e-16, 1.9e-16 | 1.5e-27 | 3.1e-10, 3.4e-10 | MET, MET |
| A48 | 1 | 4 | 184 | 2 | −1.593522, −1.593708 | no, no | 1.5e-16, 4.5e-16 | 1.5e-27 | 3.6e-12, 9.8e-11 | MET, MET |
| B24 | 0.1 | 28 | 88 | 2 | −5.13041, −5.130695 | no, no | 6.3e-16, 2.1e-16 | 1.9e-27 | 8.4e-11, 6.4e-11 | MET, MET |
| B24 | 0.3 | 12 | 88 | 2 | −4.130345, −4.130608 | no, no | 1.2e-15, 3.9e-16 | 4.1e-27 | 6e-11, 2.9e-10 | MET, MET |
| B24 | 1 | 4 | 88 | 2 | −1.59337, −1.593556 | no, no | 7.6e-16, 1.5e-16 | 3.8e-27 | 2.2e-10, 2.3e-10 | MET, MET |

**The kicks.** Twenty-four runs. At $`c / c_*`$ = 0.1 and 0.3 every run spent its cap of 300 steps while still falling:

| Run | c/c\* | Reason | Steps Against The Cap | Accepted | Steps Completed Along A Vector (Of Them, Its Quotient Positive) | Fall / E_line,K | Fall / E_line Of M5.75 | Mean Change Per Step, Last 50 | Last 10 | Counts At -1e-6, -1e-5, -1e-4 | omega_out | Share Beyond rho = 4 | Radius That Holds Half | σ (G5) | Largest (F4) Ratio | Flags |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `P2_A24_K1_dir+` | 0.1 | CAP SPENT | 300/300 | 211 | 153 (35) | 0.4081 | 0.4263 | −0.000253 | −0.000196 | 98, 98, 98 | 3.6e-22 | 1.1e-19 | 0.185 | −0.414 | 2.2e-08 | none |
| `P2_A36_K1_dir+` | 0.1 | CAP SPENT | 300/300 | 209 | 134 (33) | 0.4047 | 0.4228 | −0.000259 | −0.00023 | 103, 103, 103 | 3.7e-22 | 9e-20 | 0.185 | −0.41 | 1.2e-08 | none |
| `P2_A48_K1_dir+` | 0.1 | CAP SPENT | 300/300 | 208 | 131 (33) | 0.4028 | 0.4209 | −0.000247 | −0.000249 | 62, 62, 62 | 3.7e-22 | 7.9e-20 | 0.181 | −0.407 | 1.1e-08 | none |
| `P2_B24_K1_dir+` | 0.1 | CAP SPENT | 300/300 | 210 | 160 (36) | 0.4049 | 0.423 | −0.000237 | −0.000247 | 48, 48, 48 | 3.5e-22 | 1.3e-19 | 0.183 | −0.409 | 4.3e-09 | none |
| `P2_A24_K1_time+` | 0.1 | CAP SPENT | 300/300 | 206 | 157 (42) | 0.4105 | 0.4289 | −0.000237 | −0.000222 | 47, 47, 47 | 1.4e-20 | 2e-19 | 0.185 | −0.417 | 9.4e-09 | none |
| `P2_A36_K1_time+` | 0.1 | CAP SPENT | 300/300 | 209 | 149 (38) | 0.4056 | 0.4238 | −0.000226 | −0.000218 | 68, 68, 68 | 1.5e-20 | 1.7e-19 | 0.185 | −0.41 | 1.1e-08 | none |
| `P2_A48_K1_time+` | 0.1 | CAP SPENT | 300/300 | 214 | 161 (41) | 0.401 | 0.4189 | −0.000255 | −0.000206 | 46, 46, 46 | 1.6e-20 | 1.5e-19 | 0.181 | −0.404 | 1.5e-08 | none |
| `P2_B24_K1_time+` | 0.1 | CAP SPENT | 300/300 | 206 | 163 (41) | 0.4059 | 0.4241 | −0.000228 | −0.000208 | 44, 44, 44 | 7e-23 | 1.3e-19 | 0.183 | −0.411 | 1.1e-08 | none |
| `P2_A24_K2_dir+` | 0.3 | CAP SPENT | 300/300 | 209 | 154 (39) | 0.3142 | 0.3564 | −0.00026 | −0.000258 | 18, 18, 16 | 3.3e-21 | 2.5e-18 | 0.26 | −0.312 | 1.9e-08 | none |
| `P2_A36_K2_dir+` | 0.3 | CAP SPENT | 300/300 | 212 | 158 (43) | 0.3084 | 0.3498 | −0.000278 | −0.000307 | 11, 11, 11 | 3.9e-21 | 2.3e-18 | 0.248 | −0.31 | 4e-08 | none |
| `P2_A48_K2_dir+` | 0.3 | CAP SPENT | 300/300 | 208 | 151 (45) | 0.3071 | 0.3483 | −0.000248 | −0.000227 | 12, 12, 12 | 4e-21 | 2.3e-18 | 0.248 | −0.309 | 3.8e-09 | none |
| `P2_B24_K2_dir+` | 0.3 | CAP SPENT | 300/300 | 209 | 155 (52) | 0.3122 | 0.3541 | −0.000223 | −0.000261 | 28, 28, 28 | 2.8e-23 | 3.3e-18 | 0.255 | −0.311 | 5.9e-09 | none |
| `P2_A24_K2_time+` | 0.3 | CAP SPENT | 300/300 | 210 | 145 (52) | 0.3125 | 0.3545 | −0.000256 | −0.000209 | 7, 7, 7 | 3e-21 | 2.4e-18 | 0.254 | −0.311 | 1.7e-08 | none |
| `P2_A36_K2_time+` | 0.3 | CAP SPENT | 300/300 | 214 | 152 (36) | 0.3071 | 0.3483 | −0.000244 | −0.000225 | 11, 11, 11 | 3.4e-21 | 2.3e-18 | 0.248 | −0.309 | 5.6e-09 | none |
| `P2_A48_K2_time+` | 0.3 | CAP SPENT | 300/300 | 208 | 166 (50) | 0.309 | 0.3505 | −0.000274 | −0.00026 | 10, 10, 10 | 3.3e-21 | 2.3e-18 | 0.254 | −0.31 | 2.4e-09 | none |
| `P2_B24_K2_time+` | 0.3 | CAP SPENT | 300/300 | 209 | 164 (49) | 0.3099 | 0.3515 | −0.000218 | −0.000194 | 12, 12, 12 | 2.1e-22 | 3.2e-18 | 0.251 | −0.31 | 2e-08 | none |
| `P2_A24_K3_dir+` | 1 | CAP SPENT | 300/300 | 242 | 114 (33) | 0.08049 | 0.1163 | −6.47e-10 | −5.03e-10 | 0, 0, 0 | 0.00059 | 0.071 | 1.09 | −0.000815 | 6.7e-07 | none |
| `P2_A36_K3_dir+` | 1 | SHALLOW SADDLE AT ROUND-OFF | 202/300 | 142 | 90 (21) | 0.08049 | 0.1163 | −2.9e-06 | −5.7e-07 | 1, 1, 1 | 0.00059 | 0.071 | 1.09 | −0.000819 | 3e-07 | none |
| `P2_A48_K3_dir+` | 1 | SHALLOW SADDLE AT ROUND-OFF | 195/300 | 137 | 96 (32) | 0.08048 | 0.1163 | −3.64e-06 | −8.11e-07 | 1, 1, 1 | 0.00054 | 0.067 | 1.06 | −0.00091 | 1.6e-07 | none |
| `P2_B24_K3_dir+` | 1 | SHALLOW SADDLE AT ROUND-OFF | 214/300 | 152 | 100 (35) | 0.08048 | 0.1163 | −2.72e-06 | −2.42e-07 | 1, 1, 1 | 0.0005 | 0.072 | 1.08 | −0.000813 | 1.7e-06 | none |
| `P2_A24_K3_time+` | 1 | SHALLOW SADDLE AT ROUND-OFF | 219/300 | 153 | 100 (27) | 0.08049 | 0.1163 | −2.66e-06 | −4.6e-07 | 1, 1, 1 | 0.00058 | 0.07 | 1.09 | −0.000825 | 6.4e-07 | none |
| `P2_A36_K3_time+` | 1 | SHALLOW SADDLE AT ROUND-OFF | 227/300 | 161 | 106 (27) | 0.08049 | 0.1163 | −1.21e-06 | −1.77e-08 | 1, 1, 1 | 0.00059 | 0.071 | 1.09 | −0.000809 | 1.5e-07 | none |
| `P2_A48_K3_time+` | 1 | SHALLOW SADDLE AT ROUND-OFF | 228/300 | 157 | 109 (34) | 0.08049 | 0.1163 | −2.36e-06 | −1.74e-07 | 1, 1, 1 | 0.00057 | 0.07 | 1.06 | −0.000844 | 6.5e-08 | none |
| `P2_B24_K3_time+` | 1 | SHALLOW SADDLE AT ROUND-OFF | 213/300 | 148 | 110 (28) | 0.08048 | 0.1163 | −3.56e-06 | −9.28e-07 | 1, 1, 1 | 0.00048 | 0.07 | 1.08 | −0.000843 | 1.7e-06 | none |

At $`c / c_*`$ = 1 the eight falls agree within 1.22e-05 of the line's energy. One run spent its cap, with no value below −1e-6 at its stop and its end test not met. The other seven ended before the cap, SHALLOW SADDLE AT ROUND-OFF, which by M5.75 § 4 is "no endpoint":

| Run | Reason | Steps | Φ | Φ / E_line,K | Count Below -1e-5 | The Lowest Value (Of H, G) | omega_out (The Rule: Below 1e-3) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `P2_A24_K3_dir+` | CAP SPENT | 300 | 7.21172e-06 | 0.0804874 | 0 | none | 0.00059 |
| `P2_A36_K3_dir+` | SHALLOW SADDLE AT ROUND-OFF | 202 | 7.21152e-06 | 0.0804852 | 1 | −0.000634 | 0.000586 |
| `P2_A48_K3_dir+` | SHALLOW SADDLE AT ROUND-OFF | 195 | 7.2113e-06 | 0.0804828 | 1 | −0.00178 | 0.000544 |
| `P2_B24_K3_dir+` | SHALLOW SADDLE AT ROUND-OFF | 214 | 7.21094e-06 | 0.0804805 | 1 | −0.000687 | 0.000503 |
| `P2_A24_K3_time+` | SHALLOW SADDLE AT ROUND-OFF | 219 | 7.21157e-06 | 0.0804858 | 1 | −0.000813 | 0.000581 |
| `P2_A36_K3_time+` | SHALLOW SADDLE AT ROUND-OFF | 227 | 7.21169e-06 | 0.0804872 | 1 | −0.00163 | 0.00059 |
| `P2_A48_K3_time+` | SHALLOW SADDLE AT ROUND-OFF | 228 | 7.21165e-06 | 0.0804867 | 1 | −0.00121 | 0.000573 |
| `P2_B24_K3_time+` | SHALLOW SADDLE AT ROUND-OFF | 213 | 7.21047e-06 | 0.0804752 | 1 | −0.00819 | 0.000484 |

**What ended those seven runs,** from their saved states and stored steps. The route's rule, as coded, stops reading a step's result when the model's predicted decrease is below a bar of 1e3 times the round-off of the energy, multiplies the radius by 4, and ends the run when the radius passes 1e4 times its start. The same test fires when the model predicts a rise, since a decrease below zero is below the bar. On each of the seven, the last 2 to 4 steps started from one state, were completed along a vector with a positive quotient, and were predicted by the model to raise the energy, by more at each larger radius; every one was refused:

| Run | The Last Steps, All Refused | Quotient Of The Completion's Vector | The Model's Predicted Rise At Each | The Last Over The Bar | The Plain Step's Predicted Decrease, At Least | Over The Bar | The Radius |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `P2_A36_K3_dir+` | 3: 200 to 202 | 0.000109 | 9.01e-12, 4.86e-10, 8.16e-09 | 1.3e8 | 9.72e-12 | 1.6e5 | 0.000765 to 0.0122 |
| `P2_A48_K3_dir+` | 2: 194 to 195 | 6.44e-05 | 2.13e-10, 4.64e-09 | 7.5e7 | 2.37e-11 | 3.8e5 | 0.00306 to 0.0122 |
| `P2_B24_K3_dir+` | 3: 212 to 214 | 0.00011 | 2.57e-11, 5.05e-10, 8.26e-09 | 1.3e8 | 1.68e-12 | 2.7e4 | 0.000767 to 0.0123 |
| `P2_A24_K3_time+` | 3: 217 to 219 | 0.000107 | 9.96e-12, 4.58e-10, 7.92e-09 | 1.3e8 | 4.72e-12 | 7.6e4 | 0.000766 to 0.0123 |
| `P2_A36_K3_time+` | 4: 224 to 227 | 0.00011 | 7.41e-12, 1.29e-10, 2.07e-09, 3.31e-08 | 5.3e8 | 1.84e-13 | 3e3 | 0.000383 to 0.0245 |
| `P2_A48_K3_time+` | 3: 226 to 228 | 0.000108 | 1.95e-12, 4.14e-10, 7.79e-09 | 1.3e8 | 3.08e-12 | 5e4 | 0.000766 to 0.0123 |
| `P2_B24_K3_time+` | 3: 211 to 213 | 8.43e-05 | 4.73e-12, 1.41e-09, 2.49e-08 | 4e8 | 3.07e-11 | 5e5 | 0.00154 to 0.0246 |

So round-off did not end these runs. At each of these stops the Hessian had one value below −1e-5, from −0.000634 to −0.00819, so a direction of negative curvature remained and the completion did not find it; and the plain step, before its completion, had a predicted decrease of at least $`\tfrac{1}{2} \mu \lVert s \rVert_{\mathsf M}^2`$, 3e3 to 5e5 times the bar, and was not tried alone. Each stop is therefore not an endpoint and not a settled state: the model still held a decrease there, whose size in the energy was not read (§ 10, E-11). The falls at this coefficient are read at these stops.

At $`c / c_*`$ = 1 the change at the stops is no longer held in the core: half of it lies beyond a radius of 1.06 to 1.09, 0.067 to 0.072 of it beyond ρ = 4 (the flag REACHES THE WALL asks 0.1, and no run carries it), and 0.00048 to 0.00059 of it in the outer tenth, against at most 1.6e-20 at the two smaller coefficients. The outcome FALLS, NO ENDPOINT asks a share in the outer tenth below 1e-3 on the angular rungs, where these runs read 0.000544 to 0.00059: the clause was met by less than a factor of two. MOVES TO THE WALL is not read in part 2, and no run of part 2 was made on another wall, so whether these falls depend on the wall's radius is not known.

**Beside M5.75's falls, at the same step number.** The columns share the route and the step count and not the start: each coefficient has its own line, its own two vectors, its own kick amplitude by (E3) and its own denominator, the energy of its line:

| c/c\* | Kick Amplitude a, A24, Pair-To-Director | A24, Pair-To-Time | B24, Pair-To-Director | B24, Pair-To-Time | The Line's Energy On Grid A |
| --- | --- | --- | --- | --- | --- |
| without the term (M5.75) | 5.5898e-06 | 5.5936e-06 | 5.6058e-06 | 5.6096e-06 | 6.20058e-05 |
| 0.1 | 5.8806e-06 | 5.8846e-06 | 5.8973e-06 | 5.9013e-06 | 6.47836e-05 |
| 0.3 | 6.5324e-06 | 6.537e-06 | 6.5506e-06 | 6.5552e-06 | 7.03269e-05 |
| 1 | 1.0307e-05 | 1.0316e-05 | 1.0334e-05 | 1.0343e-05 | 8.96005e-05 |

The fall without the term is from M5.75's trail:

| Kick | Res. | Step | K = 0 (M5.75), Φ / E_line | c/c\* = 0.1, Φ / E_line,K | c/c\* = 0.3 | c/c\* = 1 |
| --- | --- | --- | --- | --- | --- | --- |
| pair-to-director | A24 | 10 | 0.001312 | 0.001269 | 0.002595 | 0.002091 |
| pair-to-director | A24 | 30 | 0.2314 | 0.161 | 0.1349 | 0.05622 |
| pair-to-director | A24 | 100 | 0.409 | 0.3295 | 0.2464 | 0.07953 |
| pair-to-director | A24 | 300 | 0.5024 | 0.4081 | 0.3142 | 0.08049 |
| pair-to-director | A36 | 10 | 0.001312 | 0.001269 | 0.002595 | 0.002091 |
| pair-to-director | A36 | 30 | 0.2255 | 0.1592 | 0.1334 | 0.05372 |
| pair-to-director | A36 | 100 | 0.4006 | 0.3279 | 0.2394 | 0.0797 |
| pair-to-director | A36 | 300 | 0.4983 | 0.4047 | 0.3084 | 0.08049 (its stop, step 202) |
| pair-to-director | A48 | 10 | 0.001312 | 0.001269 | 0.002595 | 0.002091 |
| pair-to-director | A48 | 30 | 0.2254 | 0.1591 | 0.1333 | 0.05372 |
| pair-to-director | A48 | 100 | 0.4 | 0.3245 | 0.2386 | 0.07971 |
| pair-to-director | A48 | 300 | 0.4994 | 0.4028 | 0.3071 | 0.08048 (its stop, step 195) |
| pair-to-director | B24 | 10 | 0.001318 | 0.001276 | 0.002608 | 0.0021 |
| pair-to-director | B24 | 30 | 0.2426 | 0.1597 | 0.134 | 0.056 |
| pair-to-director | B24 | 100 | 0.4053 | 0.3309 | 0.2455 | 0.07938 |
| pair-to-director | B24 | 300 | 0.5 | 0.4049 | 0.3122 | 0.08048 (its stop, step 214) |
| pair-to-time | A24 | 10 | 0.001313 | 0.001271 | 0.002599 | 0.002094 |
| pair-to-time | A24 | 30 | 0.2259 | 0.1607 | 0.1341 | 0.05375 |
| pair-to-time | A24 | 100 | 0.4158 | 0.3338 | 0.2373 | 0.07954 |
| pair-to-time | A24 | 300 | 0.5096 | 0.4105 | 0.3125 | 0.08049 (its stop, step 219) |
| pair-to-time | A36 | 10 | 0.001313 | 0.001271 | 0.002599 | 0.002094 |
| pair-to-time | A36 | 30 | 0.2256 | 0.1589 | 0.1334 | 0.05369 |
| pair-to-time | A36 | 100 | 0.4034 | 0.3264 | 0.2384 | 0.07952 |
| pair-to-time | A36 | 300 | 0.5004 | 0.4056 | 0.3071 | 0.08049 (its stop, step 227) |
| pair-to-time | A48 | 10 | 0.001313 | 0.001271 | 0.002599 | 0.002094 |
| pair-to-time | A48 | 30 | 0.2255 | 0.1588 | 0.1333 | 0.05305 |
| pair-to-time | A48 | 100 | 0.3991 | 0.3215 | 0.2394 | 0.07953 |
| pair-to-time | A48 | 300 | 0.4992 | 0.401 | 0.309 | 0.08049 (its stop, step 228) |
| pair-to-time | B24 | 10 | 0.00132 | 0.001277 | 0.002611 | 0.002103 |
| pair-to-time | B24 | 30 | 0.2296 | 0.1593 | 0.134 | 0.05526 |
| pair-to-time | B24 | 100 | 0.4021 | 0.3327 | 0.2437 | 0.07959 |
| pair-to-time | B24 | 300 | 0.502 | 0.4059 | 0.3099 | 0.08048 (its stop, step 213) |

**Per term and by number,** at the stops, over $`E_{\mathrm{line}, K}`$:

| c/c\* | Kick | Res. | The Commutator | A2 | The Pin | The Plain Term | All Four | w At 3/2 | w At 0 | f_top |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1 | pair-to-director | A24 | −0.02951 | −0.3 | −0.1575 | 0.07901 | −0.4081 | 0.9447 | 0.0552 | 5.2e-09 |
| 0.1 | pair-to-director | A36 | −0.02799 | −0.2986 | −0.156 | 0.07795 | −0.4047 | 0.9437 | 0.0562 | 2.3e-12 |
| 0.1 | pair-to-director | A48 | −0.02732 | −0.2978 | −0.155 | 0.07733 | −0.4028 | 0.9433 | 0.0566 | 6.7e-13 |
| 0.1 | pair-to-director | B24 | −0.02819 | −0.2988 | −0.1559 | 0.07804 | −0.4049 | 0.9442 | 0.0557 | 4.1e-09 |
| 0.1 | pair-to-time | A24 | −0.03063 | −0.3011 | −0.1586 | 0.07976 | −0.4105 | 0.9447 | 0.0553 | 7.8e-10 |
| 0.1 | pair-to-time | A36 | −0.02852 | −0.299 | −0.1563 | 0.07817 | −0.4056 | 0.9439 | 0.056 | 4.1e-13 |
| 0.1 | pair-to-time | A48 | −0.0265 | −0.2971 | −0.1541 | 0.07677 | −0.401 | 0.9434 | 0.0565 | 5.5e-14 |
| 0.1 | pair-to-time | B24 | −0.02862 | −0.2992 | −0.1564 | 0.07834 | −0.4059 | 0.9446 | 0.0554 | 5.2e-10 |
| 0.3 | pair-to-director | A24 | −0.08385 | −0.2463 | −0.153 | 0.1689 | −0.3142 | 0.9687 | 0.0313 | 5.5e-11 |
| 0.3 | pair-to-director | A36 | −0.07874 | −0.2452 | −0.1499 | 0.1654 | −0.3084 | 0.9676 | 0.0324 | 5.9e-13 |
| 0.3 | pair-to-director | A48 | −0.07763 | −0.245 | −0.1492 | 0.1647 | −0.3071 | 0.9671 | 0.0328 | 1.6e-14 |
| 0.3 | pair-to-director | B24 | −0.08205 | −0.2459 | −0.1519 | 0.1677 | −0.3122 | 0.9686 | 0.0314 | 2.3e-11 |
| 0.3 | pair-to-time | A24 | −0.08233 | −0.246 | −0.1521 | 0.1679 | −0.3125 | 0.9684 | 0.0316 | 9.4e-12 |
| 0.3 | pair-to-time | A36 | −0.07757 | −0.2449 | −0.1492 | 0.1646 | −0.3071 | 0.9672 | 0.0328 | 4.7e-14 |
| 0.3 | pair-to-time | A48 | −0.07927 | −0.2453 | −0.1503 | 0.1658 | −0.309 | 0.9677 | 0.0323 | 9.6e-16 |
| 0.3 | pair-to-time | B24 | −0.08005 | −0.2455 | −0.1507 | 0.1664 | −0.3099 | 0.968 | 0.032 | 6.6e-12 |
| 1 | pair-to-director | A24 | −0.07332 | −0.1107 | −0.0735 | 0.177 | −0.08049 | 0.9984 | 0.0015 | 3.7e-12 |
| 1 | pair-to-director | A36 | −0.07332 | −0.1107 | −0.0735 | 0.177 | −0.08049 | 0.9984 | 0.0015 | 2.6e-15 |
| 1 | pair-to-director | A48 | −0.07329 | −0.1107 | −0.07348 | 0.177 | −0.08048 | 0.9983 | 0.00152 | 6.1e-17 |
| 1 | pair-to-director | B24 | −0.07332 | −0.1107 | −0.0735 | 0.177 | −0.08048 | 0.9984 | 0.0015 | 4.1e-12 |
| 1 | pair-to-time | A24 | −0.07332 | −0.1107 | −0.0735 | 0.177 | −0.08049 | 0.9984 | 0.0015 | 4.3e-12 |
| 1 | pair-to-time | A36 | −0.07333 | −0.1107 | −0.0735 | 0.177 | −0.08049 | 0.9984 | 0.0015 | 1.6e-15 |
| 1 | pair-to-time | A48 | −0.07331 | −0.1107 | −0.07349 | 0.177 | −0.08049 | 0.9984 | 0.0015 | 8.2e-18 |
| 1 | pair-to-time | B24 | −0.07331 | −0.1107 | −0.07349 | 0.177 | −0.08048 | 0.9984 | 0.00151 | 4.1e-12 |

![Left: the falls with the term against the step for the two record kicks, with M5.75's at K = 0; middle: the fall at the stop by coefficient on the four rungs, the value 0.1 dotted; right, above: the half-gap of the solved lines beside the two terms of the far field; right, below: the fitted slope of the enclosed energy against the closed form and against the slope with the tail, with the bar dotted. The stops are no endpoints.](../plots/m5_77_plain.png)

The other readouts at the stop, on A24 (the other rungs are in the summary):

| Run | O2 S_d | S_t | P_3 | P_4 | Carrier | Gap Change | O3 Sector (A_other) | O4 A_ps | O5 Largest Tilt | Zero Radius | O6 Share Beyond rho = 4 | Inner-Cut Share |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `P2_A24_K1_dir+` | 1.03e-05 | −5.15e-17 | 0.000137 | 8.88e-16 | director-like (lambda_(3)) | −1.03e-05 | between (145) | 1.58e3 | 0.00011 | 1.06e-06 | 1.1e-19 | 8.3e-11 |
| `P2_A24_K1_time+` | 2.69e-17 | 3.4e-06 | 8.88e-16 | 0.000141 | time-like (lambda_(4)) | 3.4e-06 | between (491) | 1.59e3 | 1.21e-05 | 2.77e-07 | 2e-19 | 8.4e-11 |
| `P2_A24_K2_dir+` | 6.76e-06 | −2.48e-18 | 8.26e-05 | 8.88e-16 | director-like (lambda_(3)) | −6.76e-06 | between (42.7) | 1.93e3 | 0.000109 | 3.37e-07 | 2.5e-18 | 2e-11 |
| `P2_A24_K2_time+` | 2.33e-17 | 2.24e-06 | 6.66e-16 | 5.86e-05 | time-like (lambda_(4)) | 2.24e-06 | between (598) | 1.91e3 | 1.17e-05 | 2.71e-07 | 2.4e-18 | 2e-11 |
| `P2_A24_K3_dir+` | 1.11e-06 | 2.66e-07 | 2.46e-05 | 2.15e-05 | director-like (lambda_(3)) | −8.47e-07 | leaves its sector (2.96e9) | 2.22e3 | 3.26e-05 | 0.000232 | 0.071 | 2e-12 |
| `P2_A24_K3_time+` | 1.08e-06 | 2.78e-07 | 2.38e-05 | 2.22e-05 | director-like (lambda_(3)) | −8.02e-07 | leaves its sector (2.51e9) | 2.21e3 | 3.19e-05 | 0.000884 | 0.07 | 9.9e-12 |

**The words per coefficient** are in § 3: FALLS, NO ENDPOINT, FALLS ON EVERY RUNG and NOT CONVERGED for both kicks at each of the three, resting on A24, A36, A48 and B24, and NOT DECIDED on the two spectator choices.

## 6. Part 3: the three short reads

**The separable form at zero coupling: NOT EXACT.** The word was read at the limit the author named, the grid alone at fixed split and wall, and asks both parts of § 12: that the residual of (G11) vanish, and that the stored gaps, extrapolated in the grid, lie within the extrapolation's own step at every number. Neither held. The author's answer called that limit "the limit the residual names"; the record's residual names none, since it fails in the core, between the core and the wall, and at the wall. The other limits are prints, and in the split to zero the gap's part could not miss as coded: the code sets the gap there to 0 whenever the fitted power of δ is positive (§ 10, E-14):

| Limit | Word | The Residual Vanishes | The Gap Within Its Step |
| --- | --- | --- | --- |
| the grid alone at fixed split and wall (the author's, 2026-12-20): the word of record | NOT EXACT | no | no |
| the split to zero (print) | NOT EXACT | no | yes |
| the wall to infinity (print) | not readable | not read | no zero-coupling line at another wall in the record |
| the limit the residual names, none: § 16's default (print) | NOT EXACT | no | no |

**The size of the residual.** `words.json` prints a largest residual of 1.59e17, 5.31e16 and 1.59e16 at the three splits. What that number is, from the stored profiles and the code: it is the quantity § 12 defines, $`\beta_\nu / g - \mu_\nu`$, on the closed form, and it is taken at the innermost Gauss point of grid A, ρ = 3.38e-09. The weight g is the constant π, so nothing is divided by a weight that vanishes; $`\beta_\nu`$ itself grows as $`1/\rho^2`$ toward the axis, because $`D_\varphi / \rho`$ enters squared. The residual times $`\rho^2`$ is finite there and equals $`\tfrac{\delta}{2} \ell^2`$ to the digits printed, with $`\ell = \nu - \tfrac{1}{2}`$. So the printed size measures how close to the axis the grid's first point lies, not how far the description is from the values; it is no size of an error. It is the pointwise coefficient of $`\lvert f \rvert^2`$ alone, and says nothing by itself on the lowest value of the family. The rows are for the pair-to-time structure:

| δ | ν | Largest | At rho | Residual × rho² / l² There | Residual × rho² There | Near rho = 1e-2 | Near 0.1 | Near 1 | Largest Between The Core And 0.9 R_w | Largest At rho >= 0.9 R_w | abs(μ_ν) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.03 | 3/2 | 1.32e15 | 3.38e-09 | 0.015 | 0.015 | 149.7 | 0.9929 | 0.2222 | 0.22834 | 0.2222222 | 0.2222222 |
| 0.03 | 7/2 | 1.18e16 | 3.38e-09 | 0.015 | 0.135 | 1346 | 7.303 | 0.3673 | 0.42233 | 0.3673469 | 0.3673469 |
| 0.03 | 23/2 | 1.59e17 | 3.38e-09 | 0.015 | 1.815 | 1.809e4 | 93.7 | 0.4575 | 1.1967 | 0.4574669 | 0.4574669 |
| 0.01 | 3/2 | 4.39e14 | 3.38e-09 | 0.005 | 0.005 | 47.33 | 0.3467 | 0.2222 | 0.22864 | 0.2222222 | 0.2222222 |
| 0.01 | 7/2 | 3.95e15 | 3.38e-09 | 0.005 | 0.045 | 424.3 | 1.488 | 0.3673 | 0.42507 | 0.3673469 | 0.3673469 |
| 0.01 | 23/2 | 5.31e16 | 3.38e-09 | 0.005 | 0.605 | 5700 | 15.52 | 0.4575 | 1.2336 | 0.4574669 | 0.4574669 |
| 0.003 | 3/2 | 1.32e14 | 3.38e-09 | 0.0015 | 0.0015 | 12.85 | 0.2279 | 0.2222 | 0.22807 | 0.2222222 | 0.2222222 |
| 0.003 | 7/2 | 1.18e15 | 3.38e-09 | 0.0015 | 0.0135 | 114 | 0.4183 | 0.3673 | 0.41999 | 0.3673469 | 0.3673469 |
| 0.003 | 23/2 | 1.59e16 | 3.38e-09 | 0.0015 | 0.1815 | 1528 | 1.143 | 0.4575 | 1.1652 | 0.4574669 | 0.4574669 |

The two other coefficients: the result files hold α as a function of the radius and of γ only its largest absolute value (§ 10, E-13), with the two structures side by side:

| δ | ν | Largest α (Both Structures) | Largest abs(γ), Pair-To-Time | Pair-To-Director | Largest Residual Between The Core And 0.9 R_w, Pair-To-Time | Pair-To-Director |
| --- | --- | --- | --- | --- | --- | --- |
| 0.03 | 3/2 | 0.0471 | 8.37e7 | 8.37e7 | 0.22834 | 0.22837 |
| 0.03 | 7/2 | 0.0471 | 2.51e8 | 2.51e8 | 0.42233 | 0.42237 |
| 0.03 | 23/2 | 0.0471 | 9.21e8 | 9.21e8 | 1.1967 | 1.1967 |
| 0.01 | 3/2 | 0.0157 | 2.79e7 | 2.79e7 | 0.22864 | 0.22864 |
| 0.01 | 7/2 | 0.0157 | 8.37e7 | 8.37e7 | 0.42507 | 0.42508 |
| 0.01 | 23/2 | 0.0157 | 3.07e8 | 3.07e8 | 1.2336 | 1.2336 |
| 0.003 | 3/2 | 0.00471 | 8.37e6 | 8.37e6 | 0.22807 | 0.22807 |
| 0.003 | 7/2 | 0.00471 | 2.51e7 | 2.51e7 | 0.41999 | 0.41999 |
| 0.003 | 23/2 | 0.00471 | 9.21e7 | 9.21e7 | 1.1652 | 1.1652 |

**The word does not rest on that number.** Outside the core the residual does not vanish either: at large radius $`\beta_\nu`$ goes to zero and the residual reads $`\lvert \mu_\nu \rvert`$, 0.222 at the smallest, at every split and number, against the code's bar of 1e-8 for "vanishes" (a size the plan does not give; § 10, E-7). The residual therefore fails in every region and names no limit. The gaps miss their own clause without it: at δ = 0.03 the extrapolated gap passes its step at the six numbers 3/2 to 13/2. At δ = 0.01 and 0.003 every extrapolated gap lies within its step, so at those two splits the stored values do not tell the gap from zero by this rule, and the word is carried there by the residual:

| ν | δ = 0.03: Gap On C | Extrapolated, Its Step | Within The Step | δ = 0.01: Gap On C | Extrapolated, Its Step | Within | δ = 0.003: Gap On C | Extrapolated, Its Step | Within | The Power Of δ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3/2 | 6.66e-06 | 5.16e-06, 1.49e-06 | no | 2.07e-06 | 5.71e-07, 1.49e-06 | yes | 1.55e-06 | 5.23e-08, 1.49e-06 | yes | 1.994 |
| 5/2 | 8.12e-06 | 5.73e-06, 2.38e-06 | no | 3.02e-06 | 6.34e-07, 2.38e-06 | yes | 2.44e-06 | 5.81e-08, 2.38e-06 | yes | 1.994 |
| 7/2 | 8.51e-06 | 5.53e-06, 2.98e-06 | no | 3.59e-06 | 6.11e-07, 2.98e-06 | yes | 3.03e-06 | 5.56e-08, 2.98e-06 | yes | 1.998 |
| 9/2 | 8.57e-06 | 5.17e-06, 3.41e-06 | no | 3.98e-06 | 5.71e-07, 3.41e-06 | yes | 3.46e-06 | 5.16e-08, 3.41e-06 | yes | 2 |
| 11/2 | 8.51e-06 | 4.78e-06, 3.73e-06 | no | 4.26e-06 | 5.28e-07, 3.73e-06 | yes | 3.78e-06 | 4.68e-08, 3.73e-06 | yes | 2.009 |
| 13/2 | 8.4e-06 | 4.42e-06, 3.98e-06 | no | 4.47e-06 | 4.87e-07, 3.98e-06 | yes | 4.02e-06 | 4.26e-08, 3.98e-06 | yes | 2.016 |
| 15/2 | 8.26e-06 | 4.1e-06, 4.17e-06 | yes | 4.62e-06 | 4.5e-07, 4.17e-06 | yes | 4.21e-06 | 3.89e-08, 4.17e-06 | yes | 2.023 |
| 17/2 | 8.12e-06 | 3.81e-06, 4.31e-06 | yes | 4.73e-06 | 4.18e-07, 4.31e-06 | yes | 4.34e-06 | 3.48e-08, 4.31e-06 | yes | 2.04 |
| 19/2 | 7.97e-06 | 3.56e-06, 4.42e-06 | yes | 4.8e-06 | 3.89e-07, 4.42e-06 | yes | 4.45e-06 | 3.11e-08, 4.42e-06 | yes | 2.059 |
| 21/2 | 7.83e-06 | 3.33e-06, 4.49e-06 | yes | 4.86e-06 | 3.63e-07, 4.49e-06 | yes | 4.52e-06 | 2.76e-08, 4.49e-06 | yes | 2.082 |
| 23/2 | 7.68e-06 | 3.13e-06, 4.55e-06 | yes | 4.89e-06 | 3.4e-07, 4.55e-06 | yes | 4.57e-06 | 2.44e-08, 4.55e-06 | yes | 2.11 |

The plan stated these gaps before the run (§§ 12, 13): finite in the grid at fixed split, falling as $`\delta^2`$. The fitted powers of δ are 1.994 to 2.11. The three coefficients of (G11) are not those of an identity: α reaches 0.0471, 0.0157 and 0.00471 at the three splits.

**The term on the minor block: CHANGES THE TREND.** The plan's § 13 named KEEPS THE TREND as the expected word; the record reads otherwise. The coefficient is 0.0041088912 by (G7) on H0-1's line. The lowest two values at each number, and in brackets the distance of the lowest from the description, $`\mu / \mu_\nu - 1`$:

| ν | μ_ν | 0.1 Of K_mb,*, Grid A | 0.1 Of K_mb,*, Grid B | 0.3 Of K_mb,*, Grid A | 0.3 Of K_mb,*, Grid B | 1 Of K_mb,*, Grid A | 1 Of K_mb,*, Grid B |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 3/2 | −0.222222 | −0.220453, −0.220411 (−0.00796) | −0.220471, −0.220428 (−0.00788) | −0.21698, −0.216939 (−0.0236) | −0.216997, −0.216956 (−0.0235) | −0.204948, −0.204909 (−0.0777) | −0.204963, −0.204923 (−0.0777) |
| 5/2 | −0.32 | −0.316929, −0.316882 (−0.0096) | −0.316957, −0.31691 (−0.00951) | −0.310912, −0.310865 (−0.0284) | −0.310939, −0.310892 (−0.0283) | −0.290324, −0.290277 (−0.0927) | −0.290347, −0.2903 (−0.0927) |
| 7/2 | −0.367347 | −0.363245, −0.363199 (−0.0112) | −0.36328, −0.363234 (−0.0111) | −0.35523, −0.355184 (−0.033) | −0.355263, −0.355217 (−0.0329) | −0.328117, −0.328071 (−0.107) | −0.328144, −0.328098 (−0.107) |
| 9/2 | −0.395062 | −0.390077, −0.390034 (−0.0126) | −0.390117, −0.390074 (−0.0125) | −0.380361, −0.380318 (−0.0372) | −0.380398, −0.380355 (−0.0371) | −0.347828, −0.347783 (−0.12) | −0.347857, −0.347813 (−0.119) |
| 11/2 | −0.413223 | −0.407453, −0.407414 (−0.014) | −0.407497, −0.407457 (−0.0139) | −0.396233, −0.396193 (−0.0411) | −0.396274, −0.396234 (−0.041) | −0.359004, −0.358962 (−0.131) | −0.359036, −0.358994 (−0.131) |
| 13/2 | −0.426036 | −0.419553, −0.419516 (−0.0152) | −0.419599, −0.419562 (−0.0151) | −0.406973, −0.406936 (−0.0447) | −0.407016, −0.406979 (−0.0446) | −0.365574, −0.365535 (−0.142) | −0.365607, −0.365568 (−0.142) |
| 15/2 | −0.435556 | −0.428416, −0.428382 (−0.0164) | −0.428464, −0.42843 (−0.0163) | −0.414589, −0.414555 (−0.0481) | −0.414634, −0.414599 (−0.048) | −0.369427, −0.36939 (−0.152) | −0.36946, −0.369424 (−0.152) |
| 17/2 | −0.442907 | −0.435156, −0.435125 (−0.0175) | −0.435206, −0.435174 (−0.0174) | −0.420173, −0.420141 (−0.0513) | −0.420219, −0.420187 (−0.0512) | −0.371573, −0.371538 (−0.161) | −0.371607, −0.371572 (−0.161) |
| 19/2 | −0.448753 | −0.44043, −0.440401 (−0.0185) | −0.440481, −0.440451 (−0.0184) | −0.424367, −0.424337 (−0.0543) | −0.424414, −0.424383 (−0.0542) | −0.372597, −0.372565 (−0.17) | −0.372631, −0.372599 (−0.17) |
| 21/2 | −0.453515 | −0.444651, −0.444623 (−0.0195) | −0.444702, −0.444674 (−0.0194) | −0.427572, −0.427544 (−0.0572) | −0.427619, −0.427591 (−0.0571) | −0.372859, −0.372829 (−0.178) | −0.372893, −0.372862 (−0.178) |
| 23/2 | −0.457467 | −0.44809, −0.448064 (−0.0205) | −0.448142, −0.448116 (−0.0204) | −0.430052, −0.430025 (−0.0599) | −0.430099, −0.430072 (−0.0598) | −0.37259, −0.372561 (−0.186) | −0.372623, −0.372594 (−0.185) |

The rule, clause by clause:

| Grid | Of K_mb,* | K_mb | The Solve | Smallest Distance Of A Ratio From 1 | Largest | Numbers Within 1e-2 (Both Values) | Numbers Within 1e-2 (Lowest Alone) | Count Below -1e-5 At Each Number | Singular Or Unsettled |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 0.1 | 0.0004108891 | SOLVED | 0.00796 | 0.0206 | 3/2, 5/2 | 2 | 2 | 0 |
| A | 0.3 | 0.001232667 | SOLVED | 0.0236 | 0.06 | none | 0 | 2 | 0 |
| A | 1 | 0.004108891 | SOLVED | 0.0777 | 0.186 | none | 0 | 2 | 0 |
| B | 0.1 | 0.0004108891 | SOLVED | 0.00788 | 0.0204 | 3/2, 5/2 | 2 | 2 | 0 |
| B | 0.3 | 0.001232667 | SOLVED | 0.0235 | 0.0599 | none | 0 | 2 | 0 |
| B | 1 | 0.004108891 | SOLVED | 0.0777 | 0.186 | none | 0 | 2 | 0 |

KEEPS THE TREND asks every ratio within 1e-2 of 1 at every coefficient, number and grid. At a tenth of the coefficient it is met at 3/2 and 5/2 and missed from 7/2 on; at the two larger coefficients it is missed at every number. REMOVES THE TREND asks no value below −1e-5 at the full coefficient; two stand at every number. So the word is CHANGES THE TREND by the plan's "every other case". No count was singular and no value unsettled, every solve met its end test, grids A and B agree on every clause, and the lowest value alone decides the same way. The values stay negative and move toward zero, by 0.0777 of the description at 3/2 to 0.186 of it at 23/2 at the full coefficient. The plan's reason for its expectation was that the term reaches these values only through the line it changes, which it put at a few percent of the core's width; the premise is by construction (C-27), the size of the consequence was not computed before the run.

**The kinetic sign.** Both premises that the run reads held, and the signs are those the plan derived before the run:

| Vector | T[V] | T_F[V] | T / T_F | The Parts By Entry | Premise (i), Bar 1e-12 | Premise (ii), Bar 1e-6 | Overlap With η | Word |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pair-to-director | 0.01471424214 | 0.01471424214 | 0.999999999936 | a13: 0.007336; a23: 0.007378; a01: −2.353e-13; a02: −2.358e-13 | 0 | 3.25e-11 | 0 | POSITIVE, "fixed by the block structure" |
| pair-to-time | −0.01471435483 | 0.01471435483 | −0.9999999999991 | a13: 3.364e-15; a23: 3.384e-15; a01: −0.00735; a02: −0.007364 | 0 | 4.69e-13 | 0 | NEGATIVE, "fixed by the block structure" |

The cross term between the two vectors read 1.86e-07, 1.27e-05 of T; (G14) gives zero for velocities pure in their kind, and the two stored vectors hold the weights printed under premise (ii) in the other kind.

## 7. The controls

Twenty-seven controls ran, each once per freeze (§ 9). At the second every one was met as the code reads it and every failing input failed, so the code withheld no word. Two rows carry a qualification, C-21 and C-25, under the table:

| Control | What | Tries | Read (The Second) | Known Answer, Bar (The Plan) | The Failing Input Read | The Input That Fails It (The Plan) | Guards | Already Read |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C-15 | the continuation's bookkeeping | first freeze: met; second freeze: met | 14 against 7 + 7 and 15 against 12 + 3: iterates equal, Φ equal (10.667, 10.667); the second split follows a rejected step | on C-13's ring, case (b), at 24 angles by R1 (Amendment 1): 14 steps run straight equal to the bit 7 steps continued for 7 more from the state and radius at step 7, and 15 steps equal 12 continued for 3 more, with the run's start energy carried; Φ of (G1) equal | the radius: the iterates part in both; the start energy dropped: Φ 10.602 and 0.49002 | the continuation started at the rule's own first radius: the iterates part; the run's start energy dropped: Φ of (G1) parts (Amendment 1) | every word of part 1 | M5.75's stored record of C-13, where the step counts come from (Amendment 1) |
| C-16 | the new frozen set on M5.75's own route | first freeze: met; second freeze: met | 10 steps equal to the bit, the same library build | from `R1_A24_dir+`'s kick (M5.75's start, rebuilt by (E3) with seed 7576), 10 steps by the new set: every step's energy, radius, ratio q, shift and trials equal to M5.75's stored trail to the bit, on the same library build as M5.75's run (its versions recorded); on another build, within 1e-12 relative, read and said so, and every comparison with M5.75's trail then carries "another build" | the trail parts | the metric's shift 10 replaced by 11: the trail parts at step 1 (derived) | the wall comparison, every word of part 1 | M5.75's stored trail (a reproduction) |
| C-17 | the stops read back | first freeze: met; second freeze: met | 16 stops: every hash as due, the change within 0, O8 within 0 | each stop's sha256 against M5.75's summary; its change (F1) on 3N angles against the stored change at the stop within 1e-15 relative; O8 within 1e-12 | the changed copy refused | a copy of a stop with one sample changed by 1e-12: refused (derived) | the starts | the hashes (Q15: all 16 match); the changes and O8 (M5.75's record: a reproduction) |
| C-18 | the outer tenth and the radial profiles | first freeze: met; second freeze: met | largest error 2.2e-16 | (G2) and O13 on fields with planted shares in the outer tenth and planted ring profiles (seed 7701), within 1e-10 | error 0.0047 | the outer band's edge at $`0.8 R_w`$: missed (derived) | MOVES TO THE WALL, O13 | none |
| C-19 | the comparison of the two walls | first freeze: met; second freeze: met | rise: a rise; within spread: none; within scale: none | (G4) on planted trails: a rise above both terms reads a rise; a difference within twice the planted seed spread does not; one within $`10^{-2} \ \Phi_8`$ does not | without the seed term the second reads a rise | (G4) without its seed term reads the second as a rise (derived) | MOVES TO THE WALL | none |
| C-20 | the rule (G3) | first freeze: met; second freeze: met | 27 of 27 planted sets as due; the stored stops NOT DECIDED for both kicks | planted sets, one meeting each outcome and one missing each clause; M5.75's eight record stops as an input: NOT DECIDED, "no endpoint" and "no further fall" named | pair-to-director: FALLS FURTHER, NO ENDPOINT; pair-to-time: FALLS FURTHER, NO ENDPOINT | FALLS FURTHER, NO ENDPOINT without its clause on Φc reads the stored stops as that outcome: a word the start would give (derived) | (G3), every word | the stops' clauses (§ 13) |
| C-21 | the stationarity reader | first freeze: met; second freeze: met | σ −3.2e-16 on A, −7.4e-16 on B; the stops −0.477 to −0.463; the toy's wall term 6.02e-07 against its reference, 7e-16 apart (the plan prints 1.49e-6: D-1) | (G5) at K = 0 on the stored line: $`\lvert \sigma \rvert`$ and $`\lvert \sigma_W \rvert \le 10^{-6}`$ on A and B; on the stored record stops $`\lvert \sigma \rvert \ge 0.1`$; the wall term with the whole stiffness k on Q23's toy with A2 (other parameters, grid A's geometry, K3) against its own value, 1.49e-6 of $`E_{\mathrm{pin}} + E_4`$, within 1e-12 | σ 0.482; k without A2: 0.943 apart | A2 counted with the pin: the line reads σ = 0.48, refused (derived) | O15, the check at every endpoint and line | both readings (Q13: −7.4e-16, −2.9e-15; −0.46 to −0.48) |
| C-22 | the plain term | first freeze: met; second freeze: met | (a) 1.4e-16; (b) 1.4e-10; (c) 2e-13; (d) 0 | (a) on a constructed pure winding (the pair block at constant split δ turning by φ/2 between r0 and $`R_w`$, the base elsewhere): $`\mathcal Q = \tfrac{\pi}{2} \delta^2 \ln (R_w / r_0')`$ summed over the elements outside the one that holds the transition at r0 ($`r_0'`$ its outer node), to the quadrature's order, within 1e-10 relative; (b) the gradient against central differences on toy fields carried by 24 angles (seed 7702), within 1e-6 of the largest entry; (c) the constant Hessian against differences of the gradient, within 1e-8; (d) on N and on 3N angles equal within 1e-14 | (a) reads 2.6e-33 | Dφ without $`\tfrac{1}{2} [J, \cdot \ ]`$: (a) reads 0 (derived) | part 2, part 3's second item | (a) at the stored line's own winding: the integral beyond ρ = 1 against the pure winding's (Q12; not the control's input) |
| C-23 | the sector solve with the term | first freeze: not met; second freeze: met | (a) the end test at once, the profile 0 apart; (b) σ −1.8e-05, S_fit / S_tail − 1 = 4.23e-06; the first try read the same numbers | (a) at K = 0 from the stored line: the end test at once, the profile within 1e-12; (b) on grid A at the wall 8 at $`K = 10^{-2}`$, a coefficient the run does not use, the solve's end meets (G5) with $`\lvert \sigma \rvert \le 5 \times 10^{-4}`$ and (G9) with $`\lvert S_{\mathrm{fit}} / S_{\mathrm{tail}} - 1 \rvert \le 4 \times 10^{-5}`$ (Q23's toy with A2 at that K, at the key's δ and H: 4.2e-5 and 3.6e-6; at other parameters 1.5e-5 and 3.3e-7: margins 12 and 11) | σ −0.0211, misses (G5); S_fit / S_tail − 1 = 2.74e-06, does not miss (G9). First try: σ −0.0211 and 2.74e-06, not met under § 14's first wording | the term's gradient scaled by 0.9 in the solve, on which (b) misses (G5); its reading of (G9) is printed (Amendment 2) | part 2's lines, part 3's second item | the first try (Amendment 2): (b) σ = −1.80e-5 and S_fit / S_tail − 1 = 4.2e-6; the failing input, σ = −2.11e-2 and 2.74e-6 |
| C-24 | the core radius and the grid condition | first freeze: met; second freeze: met | against the bisection 1.3e-16, against the closed form 4e-05; 2 nodes fail, 3 pass | on grid A, constructed half-gaps $`u = \tfrac{\delta}{2} \tanh (\rho / r_0)`$: rc equal to the root of the piecewise-linear interpolant found by a second code path (bisection on it) within 1e-14 relative, and to $`r_0 \ \mathrm{artanh} (\tfrac{1}{2})`$ within 1e-4 relative (linear interpolation on grid A's ratio errs by about $`(\Delta\rho / \rho)^2 / 8`$ = 7.6e-5 times a factor below one at that point; the audit's toy read 3e-6 to 4e-5); an r0 that leaves 2 nodes inside fails (G8), one that leaves 3 passes | the axis node counted: 3 nodes, passes | the axis node counted: the profile with 2 nodes passes (derived) | (G8), every rung of part 2 | the stored line's rc (Q12; not the control's input) |
| C-25 | the slope fit and the core energy | first freeze: met; second freeze: met | the fit 2.9e-15; S_tail 1.2e-16; B 0 | on the constructed winding of C-24 with $`r_0 = 0.1`$ and K = 1: the fit against the constructed field's own analytic enclosed slope within 1e-6 on the window 2 to 6; $`S_{\mathrm{tail}}`$'s code against Q23's toy within 1e-8; B of (G10) against its closed form within 1e-8 relative | off by 0.213 | the window from 0.01 to 6: off by more than 1e-2 (derived) | (G9), (G10) | the stored line's slope by window (Q18; not the control's input) |
| C-26 | the separable reduction | first freeze: met; second freeze: met | (a) α, γ 0; (b) at most 5.3e-10 | (a) the reduction of (G11) on the pin alone, a multiplication operator: $`\alpha = \gamma = 0`$ as an identity; (b) the one-dimensional problem with its entry vector free along ρ (the closure of the family) on H0-1's stored line, the background whose values the record holds, reproduces the stored lowest values at 3/2, 7/2 and 23/2 on A, B and C within 1e-6 relative (an independent assembly of the same second variation; M5.73's agreed within 6.6e-9); on the closed form it is printed against them, 4e-4 apart being the distance of the two backgrounds | at least 0.0038 | the co-rotation dropped from Dφ: (b) misses (derived) | item 1 | (b): M5.70's stored values (a reproduction) |
| C-27 | the minor-block term | first freeze: met; second freeze: met | (a) 0; (b) 𝒬_mb 0, 𝒬 8397 | (a) on the stored lines, where only the pair block changes, $`\mathcal Q_{\mathrm{mb}} = \mathcal Q`$ within 1e-14 relative; (b) on a field with content in the pair-to-spectator entries only, $`\mathcal Q_{\mathrm{mb}}`$ of the change reads 0 to round-off and 𝒬 does not | 8397 | Π replaced by the identity: (b) nonzero (derived) | item 2, § 11 | none |
| C-28 | the kinetic operator | first freeze: met; second freeze: met | (a) 0; (b) 3.4e-15; (c) 0; (d) 3.5e-16 | (a) on diagonal gradients $`A = \mathrm{diag} (a_0, \dots, a_3)`$: $`T`$ on the unit entry (i, j) equal to $`2 \eta_i \eta_j (\eta_j a_j - \eta_i a_i)^2`$ within 1e-12 relative; (b) against the registry's `k_apply` on random backgrounds within 1e-12; (c) $`T[\eta] = 0`$ within 1e-14; (d) (G14) on random pair-block gradients and pure velocities of each kind, the cross term zero within 1e-14 | every entry nonnegative | the Frobenius contraction in place of $`\langle \cdot , \cdot \rangle_\eta`$: (a) reads every entry nonnegative (derived) | item 3 | none |
| C-29 | the stored files untouched | first freeze: met; second freeze: met | 17232 files; 3 later listings identical, 0 differences | M5.75's C-10 with `research/checkpoints/m5_75/` added to the listing: identical before the first import and after the last process | the listings differ | one byte changed in a copied toy folder (derived) | every word | the listing of the four folders at plan time (file counts and sizes) |
| C-30 | the two signs, continued | first freeze: met; second freeze: met | 55 iterates equal to the bit under the flip, the energies equal | on A24, `R1_A24_dir+_n0` and `R1_A24_dir-_n0` continued 30 steps: every iterate of the − sign the image by $`\mathcal D`$ of the + sign's, equal to the bit | the iterates part | M5.75's term breaking the flip, 1e-12 of the energy at one node: the iterates part (derived) | every word of part 1 | the two stops: images to the bit at step 300 (M5.75's C-6, a reproduction) |

**C-21 and C-25: a toy rebuilt, and a read made after the run.** The plan's row of C-21 asks for the wall term "on Q23's toy with A2 (other parameters, grid A's geometry, K3) against its own value, 1.49e-6 of $`E_{\mathrm{pin}} + E_4`$, within 1e-12", and that of C-25 for "$`S_{\mathrm{tail}}`$'s code against Q23's toy within 1e-8". In the go neither part ran on that toy: its code was closed to the scripts' writer by a rule of the run, and the toy was rebuilt from the plan's words. The rebuilt toy's wall term, 6.02e-7, was compared with a second path of its own, and $`S_{\mathrm{tail}}`$ with an independent integration of the same formula. These two parts are met only in that sense (§ 10, D-1).

The two toys share the grid, δ = 0.05, H = 2 and the coefficient. They differ in A2's stiffness, 0.051 in the plan's toy and 0.0395 in the rebuilt one (read there as a ratio to $`\sqrt{\kappa H}`$), and in the quartic: the weight 0.3 multiplies a term in the plan's toy that the code's functional counts eight times, so the rebuilt toy's quartic was eight times stronger. With both set as in the plan's toy, the run's own solver gives 1.48814e-06, the plan's number to its printed digits:

| Toy, Solved By The Run's Code At K3 | A2's Stiffness | The Code's Quartic Weight | Its Wall Term |
| --- | --- | --- | --- |
| as C-21 ran it | 0.0395 | 0.3 | 6.0159e-07 |
| A2's stiffness as the plan's toy | 0.051 | 0.3 | 6.57035e-07 |
| the quartic as the plan's toy | 0.0395 | 0.0375 | 1.40722e-06 |
| both | 0.051 | 0.0375 | 1.48814e-06 |

After the run, with the words already given, the plan's toy was run again unchanged (its stored output came back identical) and the frozen code was evaluated on it. This is not a try of either control and changes no record. The wall term:

| The Plan's Toy | Elements | K | The Toy's Own Wall Term | The Code's Reader | Relative Difference (Bar 1e-12) | Absolute | The Toy's Without Its Quartic Part | Relative Difference From That |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| other parameters | 750 | 0.0004794654 | 1.522681e-08 | 1.522638e-08 | 2.86e-05 | −4.4e-13 | 1.522638e-08 | 1.5e-15 |
| other parameters | 750 | 0.001438396 | 1.36608e-07 | 1.366042e-07 | 2.83e-05 | −3.9e-12 | 1.366042e-07 | 1.6e-15 |
| other parameters | 750 | 0.004794654 | 1.488184e-06 | 1.488143e-06 | 2.74e-05 | −4.1e-11 | 1.488143e-06 | 1e-15 |
| other parameters | 750 | 0.01 | 6.147705e-06 | 6.147544e-06 | 2.62e-05 | −1.6e-10 | 6.147544e-06 | 2.8e-16 |
| other parameters | 1500 | 0.0004794654 | 2.337622e-08 | 2.337555e-08 | 2.86e-05 | −6.7e-13 | 2.337555e-08 | 1.3e-15 |
| other parameters | 1500 | 0.001438396 | 2.093755e-07 | 2.093696e-07 | 2.83e-05 | −5.9e-12 | 2.093696e-07 | 1.1e-15 |
| other parameters | 1500 | 0.004794654 | 2.268119e-06 | 2.268057e-06 | 2.74e-05 | −6.2e-11 | 2.268057e-06 | 7.5e-16 |
| other parameters | 1500 | 0.01 | 9.292312e-06 | 9.292069e-06 | 2.62e-05 | −2.4e-10 | 9.292069e-06 | 0 |
| the key's delta and H, c 0.6 | 750 | 0.0004794654 | 5.811198e-08 | 5.811078e-08 | 2.06e-05 | −1.2e-12 | 5.811078e-08 | 1.5e-15 |
| the key's delta and H, c 0.6 | 750 | 0.001438396 | 5.185523e-07 | 5.185418e-07 | 2.04e-05 | −1.1e-11 | 5.185418e-07 | 1.2e-15 |
| the key's delta and H, c 0.6 | 750 | 0.004794654 | 5.509601e-06 | 5.509492e-06 | 1.98e-05 | −1.1e-10 | 5.509492e-06 | 4.6e-16 |
| the key's delta and H, c 0.6 | 750 | 0.01 | 2.166812e-05 | 2.166771e-05 | 1.88e-05 | −4.1e-10 | 2.166771e-05 | 0 |
| the key's delta and H, c 0.6 | 1500 | 0.0004794654 | 7.980646e-08 | 7.980482e-08 | 2.06e-05 | −1.6e-12 | 7.980482e-08 | 1.3e-15 |
| the key's delta and H, c 0.6 | 1500 | 0.001438396 | 7.111847e-07 | 7.111702e-07 | 2.04e-05 | −1.5e-11 | 7.111702e-07 | 1.2e-15 |
| the key's delta and H, c 0.6 | 1500 | 0.004794654 | 7.521866e-06 | 7.521717e-06 | 1.98e-05 | −1.5e-10 | 7.521717e-06 | 5.6e-16 |
| the key's delta and H, c 0.6 | 1500 | 0.01 | 2.938373e-05 | 2.938317e-05 | 1.88e-05 | −5.5e-10 | 2.938317e-05 | 1.2e-16 |

The reader differs from the toy's own value by 2.74e-05 of it at the row's parameters (−4.1e-11 absolute), past the bar of 1e-12 read either way. The toy's own value counts in its stiffness a third part, the quartic's at the wall, which (G5) leaves out of $`k = K + 2 K_\lambda w_4`$; without that part the two agree to round-off. The slope with the tail:

| The Plan's Toy | Elements | K | The Toy's S_tail | The Code's | Relative Difference (Bar 1e-8) | Within |
| --- | --- | --- | --- | --- | --- | --- |
| other parameters | 750 | 0.0004794654 | 1.882835164e-06 | 1.882835168e-06 | 2.12e-09 | yes |
| other parameters | 750 | 0.001438396 | 5.64837838e-06 | 5.648378416e-06 | 6.35e-09 | yes |
| other parameters | 750 | 0.004794654 | 1.88264577e-05 | 1.88264581e-05 | 2.11e-08 | no |
| other parameters | 750 | 0.01 | 3.926076066e-05 | 3.926076239e-05 | 4.4e-08 | no |
| other parameters | 1500 | 0.0004794654 | 1.882835244e-06 | 1.882835245e-06 | 5.27e-10 | yes |
| other parameters | 1500 | 0.001438396 | 5.648379104e-06 | 5.648379113e-06 | 1.58e-09 | yes |
| other parameters | 1500 | 0.004794654 | 1.882646572e-05 | 1.882646582e-05 | 5.26e-09 | yes |
| other parameters | 1500 | 0.01 | 3.926079548e-05 | 3.926079591e-05 | 1.09e-08 | no |
| the key's delta and H, c 0.6 | 750 | 0.0004794654 | 6.778132637e-07 | 6.778132665e-07 | 4.02e-09 | yes |
| the key's delta and H, c 0.6 | 750 | 0.001438396 | 2.033349689e-06 | 2.033349713e-06 | 1.21e-08 | no |
| the key's delta and H, c 0.6 | 750 | 0.004794654 | 6.776786706e-06 | 6.776786977e-06 | 4e-08 | no |
| the key's delta and H, c 0.6 | 750 | 0.01 | 1.413067098e-05 | 1.413067215e-05 | 8.29e-08 | no |
| the key's delta and H, c 0.6 | 1500 | 0.0004794654 | 6.778133193e-07 | 6.7781332e-07 | 1e-09 | yes |
| the key's delta and H, c 0.6 | 1500 | 0.001438396 | 2.033350188e-06 | 2.033350194e-06 | 3e-09 | yes |
| the key's delta and H, c 0.6 | 1500 | 0.004794654 | 6.77679224e-06 | 6.776792308e-06 | 9.96e-09 | yes |
| the key's delta and H, c 0.6 | 1500 | 0.01 | 1.413069492e-05 | 1.413069521e-05 | 2.06e-08 | no |

It agrees within 1e-8 at the smaller coefficients and not at the larger ones: at K3 the difference is 2.11e-08 on the toy's 750 elements and 5.26e-09 on 1500. The toy sums its slope by the trapezoid rule over the nodes, and the difference falls fourfold when they are doubled. So **the read does not agree within the bars of the two rows as written.** The two causes above were found by arithmetic on the toy, and neither row was written with them in view.

**The functional of record has the same omission.** Its commutator term also puts a stiffness on the half-gap at the wall, $`8 \kappa (\delta / 2)^2 / R_w^2`$ = 2.81e-5, which the k of (G5) leaves out although § 6 of the plan calls it "the whole radial stiffness on the half-gap". This is a defect of the plan's formula for the wall term; the code follows the formula. C-21's own reference takes the same k, so the control could not have shown it. Only the printed σ_W is touched. The wall's term is linear in the stiffness, so the corrected value follows from the stored numbers, with no energy evaluated:

| Grid | c/c\* | k (G5) | The Stiffness Left Out, Over k | The Wall's Term, σ_W − σ | What Is Missing From It | σ_W As The Code Computed It | σ_W With It |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | 0.1 | 0.10247 | 0.000274 | 2.1774e-08 | 5.98e-12 | −2.1456e-08 | −2.145e-08 |
| A | 0.3 | 0.10343 | 0.000272 | 1.9605e-07 | 5.33e-11 | −1.9198e-07 | −1.9193e-07 |
| A | 1 | 0.10678 | 0.000263 | 2.1742e-06 | 5.73e-10 | −2.0842e-06 | −2.0836e-06 |
| B | 0.1 | 0.10247 | 0.000274 | 2.9902e-08 | 8.21e-12 | −1.3308e-08 | −1.33e-08 |
| B | 0.3 | 0.10343 | 0.000272 | 2.6886e-07 | 7.31e-11 | −1.1899e-07 | −1.1891e-07 |
| B | 1 | 0.10678 | 0.000263 | 2.9682e-06 | 7.82e-10 | −1.2883e-06 | −1.2875e-06 |

**Could the two rows have been met as written?** Not by code that implements the plan's formulas. The wall term never: the plan's toy counts the quartic's stiffness and (G5) does not, and the difference passes 1e-12 at the row's parameters. The slope with the tail, on the toy's 750 elements, only at small coefficients: at K1 on both parameter sets, at K2 on one of them, and at K3 on neither, unless the code repeated the toy's own trapezoid sum; the row names neither the coefficient nor the parameter set. What each quantity is used for in the run, and what the two differences could move:

| Quantity | Used For | Bar | Largest Reading | Possible Error |
| --- | --- | --- | --- | --- |
| σ at a solved line (G5) | a miss names the line STATIONARITY MISSED: no kick | 1.5e-4 | 4.26e-06 | none from this: σ holds no wall term |
| S_fit / S_tail − 1 (G9) | a miss reads NOT CARRIED: no kick | 2e-5 | 2.41e-06 | none in the code's S_tail; 4e-08 at most if the toy's trapezoid sum were used in its place |
| σ_W (G5) | a print | none | 2.08e-06 | 7.82e-10 |
| σ less the line's, at an endpoint | a miss makes the endpoint count as none | 1e-6 | no endpoint | none from this: no wall term |
| B (G10) | a print | none | 6.18e-05 | not bounded by C-25 |

No check that gates a line, a carry or a kick is within reach of either difference.

**The decision on the words (2026-12-22).** The plan's rows give what the two controls guard: C-21, "O15, the check at every endpoint and line"; C-25, "(G9), (G10)". The scripts' lists are wider: they place C-21 among the guards of every word of parts 1 and 2 and C-25 among those of part 2, so that under them, with the two comparisons counted as missed, those words would read NOT DECIDED and every number of this page would stand as a print. The user decided on 2026-12-22 that the words stand as the plan's rows have it, with this deviation stated here in full: the two comparisons were not met as § 14 writes them, the cause lies in the plan's own rows, and the read that shows it was made after the words.

**C-25's check of B.** The control compares B of (G10) with a second expression that takes the code's own energy and the same core radius, so it reads 0 by construction and cannot miss. Against the constructed winding's analytic energy, formed after the run, B is off by 7.95e-4 relative and the energy by 1.53e-5, from the grid's linear interpolation; the row asks 1e-8. (G10) carries no bar in the run and is a print, and no word reads it (§ 10, E-16).

What the two controls guard. By the plan's rows: C-21 guards "O15, the check at every endpoint and line", and C-25 "(G9), (G10)". By the lists in the code: C-21 guards every word of parts 1 and 2, and C-25 every word of part 2; the words stand on the controls being counted as met. The wall term enters $`\sigma_W`$ alone, which is a print; the bar at a solved line is on σ, whose parts of C-21 ran on the stored line and stops as written.

M5.75's controls, rerun under this task's identity as reproductions (their numbers are in the summary):

| Control | Tries | Known Answer, Bar (M5.75's Plan) | Guards | Already Read |
| --- | --- | --- | --- | --- |
| C-1 | first freeze: met; second freeze: met | M5.74's C-1 with (F1) on 3N angles: IE-G within 1e-13 relative on the closed form on A and B at 24, 36, 48 carrying angles | L1, L6, every energy | M5.75's reading (a reproduction) |
| C-2 | first freeze: met; second freeze: met | central differences of (F1) on toy fields carried by 24 angles with content at every number (seed 7581), within 1e-6 of the largest entry | both routes | M5.75's reading (a reproduction) |
| C-3 | first freeze: met; second freeze: met | M5.74's C-3, unchanged | L2, L4, both routes | M5.75's reading (a reproduction) |
| C-4 | first freeze: met; second freeze: met | (a) products with random vectors (seed 7582) against central differences of (F2) at a toy point with gaps of order one, within 1e-6; (b) at the closed form along Re[Z e^{i nu phi}] against the read's block, within 1e-10 relative, at nu = 1/2, 3/2, 7/2 and n = 0, 1, 3 | L4, L5, both routes | M5.75's reading (a reproduction) |
| C-5 | first freeze: met; second freeze: met | 20 decoupled double wells started exactly at the saddle: (i) an endpoint with every abs(y_i) within 1e-10 of 1 and the change within 1e-12 of -20; (ii) at y = 0 the end test reads not an endpoint, its count below -sigma_b equal to 20; (iii) a stable chain returns; (iv) M5.74's chain two-well: mirror endpoints, energies equal within 1e-9 | both routes, every endpoint | M5.75's reading (a reproduction) |
| C-8 | first freeze: met; second freeze: met | M5.74's C-8, unchanged, at 24, 36 and 48 angles | the counts, L5 | M5.75's reading (a reproduction) |
| C-9 | first freeze: met; second freeze: met | M5.74's C-9 (a) to (e) with M5.74 section 14's bars; (f) w_m, f_top, m_bar on fields with planted spectra (seed 7584) within 1e-10; (g) the rule (F8) on planted sets, one meeting each outcome and one missing each clause; (h) O9 on fields with planted fractions in each radial band, within 1e-10 | the readouts, every word | M5.75's reading (a reproduction) |
| C-11 | first freeze: met; second freeze: met | M5.74's 13 stops of path I with the perturbation: (F1) on each stop's own resolution rates every one above its start, and the ten found above the line above it; it reproduces that read's change on 4N angles within 1e-9 abs(E_line), and M5.73's lab-frame density on 3N lab angles agrees with (F1) within 1e-9 abs(E_line) | the energy, every word | M5.75's reading (a reproduction) |
| C-12 | first freeze: met; second freeze: met | the pin alone on the toy grid of 30 radii, u = (delta/4) cos 9 phi: (F4)'s ratio is 52.0, it must fail; with u = (delta/4)(2 + cos 9 phi) the ratio is 0 to round-off, it must pass | SAMPLING NOT HELD, every word | M5.75's reading (a reproduction) |
| C-13 | first freeze: met; second freeze: met | one ring at 24, 36, 48 angles, by R1 and R2: (a) MOVES TO THE GRID'S LIMIT (band minimum one wave at the top number, energy -M^4/6); (b) A MINIMUM ON THE LADDER (one wave at number 4, fall 32/3 on 24, larger by 3.4e-3 of it on 36 and 48); (c) MOVES TO THE GRID'S LIMIT; (c') from T3: endpoints at number 3 whose falls differ by 0.10 across the rungs, NOT DECIDED | section 5, every word | M5.75's reading (a reproduction) |
| C-14 | first freeze: met; second freeze: met | the pin alone, u linear on element 15 crossing zero at t = 0.37: (F5)'s ratio 93.5, it must fail; the crossing at a node: the ratio 0 to round-off, it must pass | RADIAL SAMPLING NOT HELD, every word | M5.75's reading (a reproduction) |

**The two reads of the controls.** The 26 controls other than C-23, M5.75's carries on the four rungs and the coefficients read the same numbers to the bit in the two launches. C-23's own numbers are also the same to the bit; what differs is its verdict on the failing input and two added fields.

## 8. The author's dated expectations

By the plan's tables (its §§ 7 and 10), as `words.json` gives them:

| Statement | On | As words.json Gives It |
| --- | --- | --- |
| the registered expectation (2026-12-14) | part 1 | no statement either way |
| the dated opinion (2026-12-15) | part 1 | no statement either way |
| the expectation of 2026-12-16 | part 1, pair-to-director | no statement |
| the expectation of 2026-12-16 | part 1, pair-to-time | no statement |
| the expectation of 2026-12-18 | part 2, pair-to-director | c/c\* = 0.1: no statement; c/c\* = 0.3: no statement; c/c\* = 1: no statement |
| the expectation of 2026-12-19 | part 2, pair-to-director | the order: no statement; the size: no statement |
| the expectation of 2026-12-18 | part 2, pair-to-time | c/c\* = 0.1: no statement; c/c\* = 0.3: no statement; c/c\* = 1: no statement |
| the expectation of 2026-12-19 | part 2, pair-to-time | the order: no statement; the size: no statement |

The statement of 2026-12-18: "on every rung the fall stops at a finite core (H)". That of 2026-12-19: "the fall shrinks monotonically along the ladder and is below 0.1 E_line at c/c\* = 1". For FALLS, NO ENDPOINT the plan's table reads "no statement on the order; at c/c\* = 1, differs in the size where a stop's fall already passes 0.1 of $`E_{\mathrm{line}, K_3}`$, otherwise no statement", since "a fall at a stop is a lower bound on the fall to any endpoint along the route, so a stop can refute the second clause of the second statement and confirm nothing". The quantities those statements speak of, with no word:

| Kick | Res. | Fall / E_line,K At c/c\* = 0.1 | 0.3 | 1 | The Coefficients By Fall, Largest First | The Fall At c/c\* = 1 Passes 0.1 |
| --- | --- | --- | --- | --- | --- | --- |
| pair-to-director | A24 | 0.4081 | 0.3142 | 0.08049 | 0.1, 0.3, 1 | no |
| pair-to-director | A36 | 0.4047 | 0.3084 | 0.08049 | 0.1, 0.3, 1 | no |
| pair-to-director | A48 | 0.4028 | 0.3071 | 0.08048 | 0.1, 0.3, 1 | no |
| pair-to-director | B24 | 0.4049 | 0.3122 | 0.08048 | 0.1, 0.3, 1 | no |
| pair-to-time | A24 | 0.4105 | 0.3125 | 0.08049 | 0.1, 0.3, 1 | no |
| pair-to-time | A36 | 0.4056 | 0.3071 | 0.08049 | 0.1, 0.3, 1 | no |
| pair-to-time | A48 | 0.401 | 0.309 | 0.08049 | 0.1, 0.3, 1 | no |
| pair-to-time | B24 | 0.4059 | 0.3099 | 0.08048 | 0.1, 0.3, 1 | no |

Over the energy of M5.75's line, without the term, the falls at $`c / c_*`$ = 1 are 0.1163 (§ 5); the plan's reading, which the author confirmed, takes the line solved with the term.

## 9. How the code was read, the two amendments and the two launches

The code was read three times before the freeze, each time separately, by a reader with tests of its own on toys and synthetic records:

| Reading | Blocker | Major | Minor | Points |
| --- | --- | --- | --- | --- |
| first, by a second reader with tests of its own: the equations, the continuation, the readouts, part 3 | 2 | 2 | 5 | 9 |
| second, by a third reader with tests of its own: the deviations, the rules and words, the controls, the launcher | 1 | 8 | 7 | 16 |
| third, by a fourth reader, after the fixes, with Amendment 1's draft beside the code | 0 | 3 | 6 | 9 |

What the readings found, and the fix of each. The report script, missing at the readings, was written after the words:

| # | Found By The Reading | What Was Wrong, And The Fix |
| --- | --- | --- |
| 1 | first | an end word could never read SPLITS THE SPECTATOR PAIR or ANOTHER ENDPOINT: the split of the description is now set by M5.75's rule, part 2's from each run's own kick |
| 2 | first | a failed count or bisection read as THE LINE HOLDS AT 3/2: it now reads NOT CARRIED |
| 3 | first | (G12)'s count read at −1e-6: now at the plan's −1e-5, a singular count or an unsettled value NOT DECIDED |
| 4 | first | the limit the residual names ignored the place where it fails: the place now names it; the word of record at the author's limit, the others printed |
| 5 | first, second | a wall-arm run that ends in its first stage read 300 steps late: an explicit offset per record |
| 6 | first | the start of a continued run recorded and not enforced: a run whose start differs does not start |
| 7 | first | the first energy at a stop not compared with M5.75's: compared, to the bit on the same library build |
| 8 | first | readouts completed: O17 at every stated step, O18 at endpoints, the counts at every number where a line holds, E_line,K per rung |
| 9 | first | the overlap with η taken against the wrong direction (no number changed) |
| 10 | second | the statements beside the author's expectations read with no gate: no statement where the energy word is NOT DECIDED |
| 11 | second | C-15 as the plan wrote it compared a part of the route that no continuation uses: Amendment 1 |
| 12 | second | C-29's last listing taken before the final process: now after it |
| 13 | second | endpoints on some rungs and not on others gave FALLS FURTHER: NOT DECIDED with the rungs named |
| 14 | second | C-20 had no planted miss for five clauses: planted |
| 15 | second | C-21's reference shared the reader's stiffness: taken from M5.70's density |
| 16 | second | a run stopped by a signal counted as ended: the launching stops |
| 17 | second | a retry measured the timing and the cut again and took C-29's first listing again: kept |
| 18 | second | smaller: the library versions recorded, the guards of parts 2 and 3 completed, a lock on the serial process, the hours left in the cut order, a raising control counted as a try, the bars of a control frozen against a retry, the sizes given at the launch |
| 19 | third | the start checks asked equality to the bit also on another library build: there within 1e-12, flagged |
| 20 | third | C-20 blind to a missing convergence clause of A24 or A36 against A48: two planted cases |
| 21 | third | statements left standing beside withheld words: withheld with them |
| 22 | third | C-15 blind to the start energy: a second failing input (Amendment 1) |
| 23 | third | smaller: O17 after an end in the first stage, a serial lock left by a stopped driver, the durations read from the launch record, the note on mixed ends, C-15's "Already Read" |

**Amendment 1,** written before any control ran, changed the step counts of C-15 and added one run rule. In the plan's words: "The route of record ends a descent that reaches round-off by a phase of Newton steps. On C-13's ring that phase begins before step 30"; "As written, the control would have compared the continuation with a segment of the route that no continued run of this task contains, and correct code would have missed it". The rule: "a stop whose stored state lies inside the route's phase of Newton steps starts no continuation and reads NOT RUN with the reason"; none was in that case.

**Amendment 2,** written after C-23's first try and before any run of parts 1 and 2, changed what C-23's failing input is required to miss: (G5) alone, its reading of (G9) printed, in place of both. In the plan's words: "The script had no defect: the plan's row was wrong. This amendment therefore changes the plan, it was written with the control's reading in hand, and it was approved by the user before the second try"; and "The slope check reads the winding and the coefficient of the energy far more than it reads the solve".

**The two launches.** The first, under `49c3a72388c01f58ac738495b824e26ab1cf91640cdcf017587714d5f50652ee`, ran its serial part with every control met but C-23, whose failing input missed (G5) and not (G9) as § 14 then asked; the launcher stopped, and no job of the pool started. The controls themselves had by then taken steps of the route on part 1's states: C-30 had continued the two stops `R1_A24_dir+_n0` and `R1_A24_dir-_n0` for 30 steps, and C-16 had run 10 steps from the kick of `R1_A24_dir+`. The amendment was carried by a second freeze, `2e140038afea9e2f2e1626f5ba3013f645efb3fa246315b09b414142ecefc043`: one function of one script, `control_C23` in `m5_77_run.py`, differs between the two sets. The serial part ran again in full, and the pool followed: 62 jobs, no code fault, no restart, nothing cut. Two files crossed from the first launch to the second: C-29's first listing, `c29_first_listing.json`, against which the second launch's listings were compared, and the log of the tries, `tries/log.json`, by which every control's run at the second freeze counted as its second try (§ 10, E-12).

**The checks of the record,** made by the report script on the result files; each a fact, none decides a word:

| Check | Holds | Detail |
| --- | --- | --- |
| every result, control and words record carries the identity of the second freeze | yes | 62 results, 27 controls |
| the identity of the second freeze is the sha256 over the sorted per-file sha256 lines | yes |  |
| the identity of the first freeze is the sha256 over the sorted per-file sha256 lines | yes |  |
| the tracked scripts equal their frozen copies | yes |  |
| the two frozen sets differ in m5_77_run.py alone | yes | m5_77_run.py |
| the driver log's word of every job equals its result | yes | 62 ends logged |
| the energy trail of every run is one chain, each (F4) check sits on it, and Φ and Φc of (G1) follow from it | yes | 40 runs, 12452 checks |
| every continued run passed its start checks: the kick rebuilt, the state, the start value and the first energy equal to the bit, the stop's hash the plan's | yes | 14 runs |
| the first 300 energies of every continued run are those of M5.75's tracked summary | yes |  |
| words.json's falls equal the results' Φ | yes |  |
| read again on the result files' numbers, every clause of the outcome given is met and each earlier outcome of (G3) misses one, for the eight kicks; the spreads follow from the falls | yes |  |
| (G4) and O17 read again from the three runs' trails | yes |  |
| the counts at the three shifts are ordered | yes | the flag of a singular pivot stands on the counts of 16 of 16 runs of part 1 and 0 of 24 of part 2 |
| the stored state at every stop has the sha256 its result names | yes |  |
| the minor-block word follows from its rows: not KEEPS (a ratio off by more than 1e-2), not REMOVES (values below the band at the full coefficient) | yes | largest distance 0.1856, smallest count 2 |
| the separable word follows from its two parts, each of which misses by itself | yes | the gap passes its step at 6 of 33 rows |
| every control has two tries, one per freeze; every one met at the second, every one but C-23 at the first | yes | 27 controls |
| the 26 other controls, M5.75's carries and the coefficients read the same to the bit in the two launches; C-23 differs in its verdict and its two new fields only | yes | C-23: already_read_amendment_2, failing.misses_G9_printed, failing_input_fails, met |
| C-29: the listings after the pool, after the last process and at the driver's exit are identical to the first | yes | 17232 files, 3 listings |

## 10. Deviations and readings

Each with the plan's sentence it concerns:

| # | Kind | The Plan's Sentence | The Reading Taken, Or What Was Done | What Rests On It |
| --- | --- | --- | --- | --- |
| E-1 | deviation | Amendment 2: "the second try is taken under this wording"; § 14: "between tries only a defect of the control's own script may change" | the retry path of the scripts implements § 14's rule and refused the changed condition; the amendment was carried by a second freeze of the scripts with the serial part run again in full, not by a retry. The first launch is kept whole, and every control's second try is compared with its first to the bit | every word |
| E-2 | form | Amendment 2: "with 'Already Read' naming the first try" | C-23's record names the first try in a field of its own, `already_read_amendment_2`; its field `already_read` still reads "none" | none |
| E-3 | form | § 2: the start of a continued run | the numbers of the four start checks are written with each run's result at its end; at the start only a refusal is written, and there was none | none |
| E-4 | reading | § 15: one go is capped at 48 hours of wall time | the cut order was also applied against the hours left between the launch and the cap of the go, the launch not being at the go; it cut nothing (R-31) | none |
| E-5 | print | § 5, printed beside FALLS FURTHER, NO ENDPOINT: "the fall per step over the last 100 steps against the trail's own power law fitted on steps 100 to 300 (a ratio), the count below −1e-5 at the stop against the count at step 300, and σ of (G5)" | the ratio is in no result file; it was formed after the words, by the report script, from the stored trails: a line in the logarithms through the mean falls of the eight blocks of 25 steps from step 100 to step 300, each at its middle. The plan-time probe Q11 also took the block of steps 76 to 100, which lies outside the window the plan writes. The counts at step 300 are M5.75's | none: no bar |
| E-6 | note | § 7, the energy, rule 5: FALLS ON EVERY RUNG, "no endpoint within the cap" | at c/c\* = 1 seven of the eight record runs did not spend their cap; the note reads there as "no endpoint, stopped before the cap by the route's round-off rule". The note is printed as the rule writes it | none |
| E-7 | note | § 12: "with the gap and the residual printed"; "the place names the limit in which the residual vanishes" | the plan gives no bar for where the residual fails; the code's is 1e-8 in absolute value (R-18, R-32), a size of the code's own. the residual fails outside the core at any bar below 0.2 (section 6 of these findings) | the word of the separable read, at both of its parts |
| E-8 | note | § 5: "the count below −1e-5 at the stop"; M5.75 § 4's counts at three shifts | the count of negative directions at the stop of every run of part 1 carries the count's own flag of a singular pivot (a pivot of the elimination within 4 machine epsilons of its largest, or zero), at all three shifts; most of M5.75's stops carry it too, which its page did not say. The counts are printed as read, and such a count is not certain to the unit. No run of part 2 and no line carries the flag | none: the end test reads a factorization, not the count |
| E-9 | deviation | Research body: `m5_77_plain.png`, "the enclosed energy and its slope" | the enclosed energy as a function of the radius is in no result file, and no energy was evaluated on a stored state after the run; the figure shows the half-gap of the solved lines with the far field of § 10 and the stored slopes S_fit against S and S_tail in its place | none |
| E-10 | note | M5.75 § 4, SHALLOW SADDLE AT ROUND-OFF: "no endpoint, the lowest value and its predicted decrease printed" | the two numbers are in the route's saved state of each such run and not in its result file; they are printed here from the saved state | none |
| E-11 | deviation | M5.75 § 4, the round-off rule: "when the model's predicted decrease is below $`10^{3} \rho`$ ... q is no longer read" | the code's test also fires where the model predicts a rise: a predicted decrease below zero is below the bar. That is what ended the seven runs at c/c\* = 1. On each, the last 2 to 4 steps started from one state with one negative direction; the completion of the step found a vector with a positive quotient, along which the model rises, and the completed step was refused and the radius multiplied by 4 until it passed its limit. The plain step before the completion had a predicted decrease thousands of times above the bar and was not tried. So these runs did not end at round-off, and their stops are not settled states | none: the words ask only that no endpoint was reached; the falls at c/c\* = 1 are read at these stops |
| E-12 | form | C-29: "identical before the first import and after the last process"; § 14: at most three tries | two files crossed from the first launch to the second: C-29's first listing, taken before the first import of the first launch and not taken again, so that the later listings are compared with the older one (stricter), and the log of the tries, so that every control's second run counted as its second try | C-29's met; the count of tries |
| E-13 | deviation | § 12: the coefficients and the residual "printed as functions of the radius together with αν and γν" | the result files hold α, β and the residual at every 40th Gauss point for three numbers, and of γ only its largest absolute value for each key, number and structure; γ is printed as that | none |
| E-14 | note | § 12, the split to zero, printed: "the gap of (ii), extrapolated to that limit, lies within the extrapolation's own step" | the code sets the gap at the split zero to 0 whenever the fitted power of δ is positive, so this part of the print could not miss; only the residual could | none: a print |
| E-15 | defect of the plan | (G5), § 6: "with k the whole radial stiffness on the half-gap, the plain term's K and A2's" | k leaves out the commutator's own stiffness at the wall, 8 κ (δ/2)² / R_w² = 2.81e-5 at κ = 1, a share of 2.63e-4 to 2.74e-4 of k at the three coefficients. The code follows the plan's formula. σ_W is smaller than it should be by at most 7.82e-10; σ holds no wall term | none: σ_W is a print |
| E-16 | defect of the control | C-25: "B of (G10) against its closed form within 1e-8 relative" | both sides of the control's comparison take the code's own energy and the same core radius, so it reads 0 and cannot miss. Against the constructed winding's analytic energy, formed after the run, B is off by 7.95e-4 relative (the energy by 1.53e-5, the grid's interpolation) | none: (G10) carries no bar in the run and is a print |
| D-1 | deviation | C-21: "on Q23's toy with A2 (other parameters, grid A's geometry, K3) against its own value, 1.49e-6 of E_pin + E_4"; C-25: "S_tail's code against Q23's toy" | Q23's code was not at hand to the scripts' writer; the toy was rebuilt from the plan's words, and "against its own value" read as the reader's wall term against the same term from the toy's own one-dimensional energies. The rebuilt toy reads 6.0e-7 where the plan prints 1.49e-6: the plan's words left two of its parameters open, and the rebuilt toy took A2's stiffness as 0.0395 for 0.051 and a quartic eight times the plan's toy's. C-25's tail was compared with an independent integration of the slope form, at K = 0.01, H = 1 and k = 0.3, which are the parameters of no toy (A2's stiffness on the plan's toys gives k = 0.112 at that K). C-21's reference takes the same k as (G5), so the control could not have shown the stiffness that k leaves out (E-15). A read on the plan's own toy was made after the run (§ 7 of this page) | C-21's and C-25's met, and through them every word of parts 1 and 2 by the code's lists of guards |
| R-1 | reading | § 9: "M5.70's end test on the sector (the factorization of H + σG, the half decrement at most 1e-24 of the energy)" | σ is not stated: read as 0, the strictest; the bar 1e-24 as written; the clause on the last step (u changed by at most 1e-12 of itself) kept | part 2's lines |
| R-2 | reading | § 9: "M5.70's continuation (the read's damped Newton)" | M5.70's bar on how far the line may move (1e-3 of b0) is not applied to the solves with a term, where the line is meant to move; it is applied, with the end test 1e-26, to the solve on the wall 12 | part 2's lines, part 3's second item, the wall arm |
| R-3 | reading | § 9: "R1 with ΔK in place of Δ" | the route's own scales (the round-off size, the end test, the floors of (F4) and (F5)) use the stored line's energy; the words' bars use E_line,K per rung | none |
| R-4 | reading | § 8: "(F4) sees only the eigenvalue terms" | (F4) and (F5) are read on ΔK, the term on both sides of each check | none |
| R-5 | form | § 6: the stated steps | M5.75's trust region imported unchanged; the list of steps at which it calls its readout is set for the call | none |
| R-6 | reading | § 2: "at the radius the stored state holds after step 300" | the start is the saved route state's field, its hash checked against M5.75's summary beside the stop's; the first energy at the stop is evaluated by the route's gradient call and must equal M5.75's held energy | every word of part 1 |
| R-7 | reading | § 9: "at the amplitude (E3) fixes on A24 at that coefficient" | A24's amplitude is read in the grid-A solve's own job, so that the finer rungs do not wait for A24's carry | none |
| R-8 | reading | § 15: the order of the pool | the first job in § 15's order whose prerequisites have ended starts first; a ready job that does not fit the memory rule waits and none passes it | none |
| R-9, R-10 | reading | § 15, the cut order | "does not lower the projection" read on the total over the slots; "part 2's B24 runs" read with their solves and carries; not used, nothing was cut | none |
| R-11, R-12 | reading | § 7, the energy, rules 1 and 2 | the runs a word needs are the rungs its outcome's rule names; a carry check or the pre-test missed on the wall arm withholds every outcome of that kick (stricter) | the energy words |
| R-13 | reading | § 14's Guards | C-18, C-19 and C-21 guard every word of part 1 (stricter); part 2's guards include C-20 to C-25; each read of part 3 has its own | every word |
| R-14 | reading | (G9): "the fit on the same window of S (1 − ...)" | the least-squares slope against ln R, on the same nodes as S_fit, of the enclosed form whose slope is that bracket | (G9) |
| R-15 | reading | § 9: the carry's (G9) | a miss of (G9) reads NOT CARRIED; a miss of (G5) reads STATIONARITY MISSED; neither occurred | none |
| R-16 | reading | § 6: σ at an endpoint | applied to parts 1 and 2 alike; no endpoint was reached | none |
| R-17 | reading | (G11): "the two entry structures of the lowest vectors" | (1, i) / 2 on the pair-to-time and on the pair-to-director entries, the lab number ν − 1/2; the other polarization printed beside | the separable read |
| R-18, R-32 | reading | § 12: "the place names the limit in which the residual vanishes" | the residual fails where its absolute value passes 1e-8; the core names the split to zero, the wall the wall to infinity, nowhere none needed, elsewhere or several places none | the separable read |
| R-19 | reading | § 12: "within the extrapolation's own step at every number read" | the step is the distance of the extrapolated gap from grid C's, and in the split the smallest key's gap | the separable read |
| R-20 | reading | § 12: "\|μ / μν − 1\| ≤ 1e-2" | read on both of the lowest two values at every number, coefficient and grid (stricter than the lowest alone); the lowest values alone miss it too | the minor-block word |
| R-21 | reading | (G13): "in the lab frame by (E2)" | evaluated in the co-rotating frame, the lab map being a turn of the pair plane that commutes with η; the vectors whole, so that premise (ii) is a reading | the kinetic words |
| R-22 | reading | C-22 (a), C-24, C-26 (a), C-27 (b), C-28 | the inputs the plan does not fix (a transition radius, a core radius, three seeds) were chosen before the freeze | those controls' met |
| R-23 | reading | C-17: "O8 within 1e-12" | the largest absolute difference over f_top, the mean number and the weights by number | C-17's met |
| R-24 | reading | (G7): a, b and 𝒬 of the stored line | read from the energy of a field independent of the angle | the three coefficients |
| R-25 | form | C-8 reproduced | M5.75's carries rerun under this task's identity; the continuations read M5.75's own stored carries, hash checked | none |
| R-26 | reading | (G4): "the last stated step s* both runs reached" | step 1000 for both kicks | none |
| R-27 | reading | § 14: "a control not met after three tries" | a control that raises counts a try; a miss with tries left stops the launcher | none |
| R-28, R-34 | reading | C-29: "with research/checkpoints/m5_75/ added" | the whole folder listed; files named .DS_Store left out by name | C-29's met |
| R-29 | reading | M5.74's readouts' core radius | the lines with the term and on the wall 12 use their own | none |
| R-30 | reading | §§ 5, 13: endpoints on some rungs only | NOT DECIDED with the rungs named; the case did not occur | none |
| R-31 | reading | § 15: "One go is capped at 48 hours of wall time"; the cut order "once, before the controls" | at a launch that is not at the go, the cut order is applied also while the projection passes the time left to the cap, and the go needs the projection within it (E-4) | none |
| R-33 | reading | §§ 7, 10: against the author's dated statements | no statement where the energy word is NOT DECIDED; the case did not occur, every energy word reads FALLS ON EVERY RUNG | none |
| R-35 | reading | § 2; Amendment 1: a stop inside the Newton steps | starts no continuation; none of the fourteen is | none |

## 11. Limits, not computed, the datasets

The plan's § 19, as written:

| Item | Why |
| --- | --- |
| the stops of R2 continued; a second route | § 2 |
| the wall 12 on A36, A48, B24; any other wall | the budget; (G4) reads A24 |
| the plain term on the wall 12; a slope from two walls | the budget; the slope is read from the enclosed energy (G9) |
| kicks at numbers other than 3/2 | M5.75's scope |
| an escalation of a cap or of nE after a reading | a rule chosen after a reading |
| the term's second variation along the stored vectors at plan time | evaluating the term on the displaced line is the run |
| bending and helical modes; the time evolution; a value of the continuum functional | M5.75 § 14 |

Not computed besides, because no run reached an endpoint: every endpoint reading, the description across the rungs, the comparison of the seeds and signs by distance, σ against the line's as a check, and $`r_c`$, $`S_{\mathrm{fit}}`$ and B at an endpoint. The wall term of (G5) leaves out the commutator's stiffness, so σ_W is off by up to 7.82e-10 (§ 10, E-15), and the core energy B has no control that could fail (E-16). Not drawn: the enclosed energy against the radius (§ 10, E-9). The cut order cut nothing: the caps stayed at 1000 and 300, and all 40 runs ran, with 18398 steps, 149517 factorizations and 276144 solve pairs in all, the wall arm's two first stages counted from their saved states. The sizes per resolution:

| Res. | Unknowns | Bandwidth | Banded Values | Sampled Nodes Per Evaluation |
| --- | --- | --- | --- | --- |
| A24 | 175276 | 467 | 8.2e7 | 54072 |
| A36 | 265156 | 707 | 1.88e8 | 81108 |
| A48 | 355036 | 947 | 3.37e8 | 108144 |
| B24 | 350776 | 467 | 1.64e8 | 108072 |
| A24w12 | 179254 | 467 | 8.39e7 | 55296 |

**Scope**: 40 trust-region descents of two discrete energies, (F1) and (F1) with the plain gradient term at three coefficients, sampled on three times the carrying angles, at key H-2 of M5.70, from its ½ line kicked along its pair-to-director and pair-to-time vectors at ν = 3/2 on A24, A36, A48 and B24 at the wall 8 and on A24 at the wall 12, none of which reached an endpoint, with three reads of stored zero-coupling and line data; it licenses the words of § 3 as the plan writes them and the energies at the stops as upper bounds on each resolution, and does not license an endpoint or its absence, a limit of any fall, a dependence on the wall's radius, a statement on the author's expectations, a value of the continuum functional, or a dynamics.

**The datasets.** The run's files are local, under `research/checkpoints/m5_77/run/`: `items/` holds one folder per job with its result, the state at the stop (`end.npz`), the radial profiles at every stated step (`profiles.npz`), the sections and the saved route state, the controls' records and the words file; `read_1/` holds the first launch whole. The summary's `datasets_sha256` lists the stored fields with their sha256. The run is regenerated from `research/scripts/` by `python3 -I -B m5_77_run.py --freeze --run DIR --mem-rule VALUES`, then `python3 -I -B DIR/scripts_frozen/m5_77_run.py --driver --run DIR` (the serial part, the pool and the final process, in that order; it needs M5.70's, M5.73's, M5.74's and M5.75's local folders), and the summary, the figures and this page's tables by `python3 -I -B m5_77_report.py --summary ../data/m5_77_summary.json --figures ../plots --tables OUT.md`.
