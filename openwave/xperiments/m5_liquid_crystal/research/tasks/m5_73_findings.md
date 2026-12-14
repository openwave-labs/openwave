# M5.73, findings: two checks on the negative values of the M5.70 supplementary read

> The record of [M5.73](m5_73_task_details.md) under its plan (the TASK PLANNING section, §§ 1 to 13), run from one frozen set of scripts (identity `0dbb389ed7b9674b6e0a7b63b965e8741d366e7e1ef3a4a5719dc918be2e097e`). It checks the NEGATIVE values of the supplementary read (S-READ) of [M5.70](m5_70_hessian_findings.md) at the half-integer numbers 3/2 to 23/2. Summary: [`m5_73_summary.json`](../data/m5_73_summary.json). Scripts: [`m5_73_checks.py`](../scripts/m5_73_checks.py) (the checks, the controls, the words), [`m5_73_report.py`](../scripts/m5_73_report.py) (a reader: the summary, the figure, the tables of this page). The record of M5.70 reads NOT READ at every unit and is not changed by this task, whatever the word below.

## 1. The checks' definitions

**The functional, IE-G.** The discrete functional of the energy rows of M5.70 with the pin at the six Gauss points of each segment, per unit length, κ = H = 1, g = 3, $`d = (0, \delta, 1, g)`$, under the reading A2 of the regular term ([findings of M5.70](m5_70_hessian_findings.md#1-the-functional-and-the-instrument), § 1; the action (1') of the [task page of M5.70](m5_70_task_details.md)):

```math
E = \sum_{k, q} w_{kq} \left[ \kappa \lVert [\partial_\rho \tilde M, D_\varphi \tilde M / \rho] \rVert_F^2 + K_\lambda F_{A2} + H \sum_a \left( \lambda_{(a)} \left( (1 - t_q) \tilde M_k + t_q \tilde M_{k+1} \right) - d_{(a)} \right)^2 \right] , \qquad w_{kq} = 2 \pi \ W_q L_k \rho_{kq}
```

```math
F_{A2} = \sum_i \sum_{P \in \lbrace (1,2), (3,4) \rbrace} \left[ \tfrac{1}{2} (\partial_i \lambda_{P_1} + \partial_i \lambda_{P_2})^2 + \tfrac{1}{2} w(\Delta_P) (\partial_i \lambda_{P_2} - \partial_i \lambda_{P_1})^2 \right] , \qquad w(\Delta) = \frac{\Delta^4}{\Delta^4 + \varepsilon^4} , \qquad D_\varphi = \partial_\varphi + \tfrac{1}{2} [J, \cdot \ ]
```

The read's second variation per co-rotating number is (20) of the task page of M5.70; its values at the half-integer numbers 3/2 to 23/2 are the object of this page.

**Check A.** With $`j_{m,k}`$ the $`k`$-th positive zero of the Bessel function of order $`m`$:

```math
L_m u = -\frac{1}{\rho} \left( \rho u' \right)' + \frac{m^2}{\rho^2} u \ \text{ on } [0, 8] , \qquad u(8) = 0 , \qquad \mu_{m,k} = \left( \frac{j_{m,k}}{8} \right)^2 \qquad (E1)
```

A1: the counts at $`(1 \mp 10^{-2}) \mu_{m,k}`$ are $`k - 1`$ and $`k`$ on the five grids. A2: $`\lvert \mu_{\mathrm C} - \mu_{m,k} \rvert \le e`$ with $`e = \lvert \mu_{\mathrm C} - \mu_{\mathrm B} \rvert + \lvert \mu_{\mathrm C} - \mu_{\mathrm C'} \rvert`$ and $`e \le 10^{-3} \mu_{m,k}`$. The values $`m`$ = ½ (k = 1), 3/2 (k = 1, 2), 7/2 (k = 1).

**The lab numbers of the half-integer block.** On the four antiperiodic entries $`(a_{o1}, a_{o2})`$, $`o`$ = time, director:

```math
i \nu Z + \tfrac{1}{2} [J, Z] = i \left( \nu \pm \tfrac{1}{2} \right) Z \quad \text{for } (a_{o1}, a_{o2}) \propto (1, \mp i) \qquad (E2)
```

**Check B (i).** On $`u = \alpha \rho`$, $`s = s_0 = b_0`$, every other entry at its vacuum value, $`\alpha = \sqrt{b_0 / 2}`$, $`b_0 = \delta / 2`$, δ = 0.03, κ = 1, $`H = K = 0`$:

```math
z^{\mathsf H} \mathsf H_\nu z = 4 \pi \kappa \alpha^2 \sum_{o, \pm} \int_0^8 \rho \ \mathrm{d}\rho \left( \lvert c_{o,\pm}' \rvert^2 + \frac{(\nu \pm \tfrac{1}{2})^2}{\rho^2} \lvert c_{o,\pm} \rvert^2 \right) + 2 \pi \kappa \sum_o \Big[ 3 \alpha^2 \left( (2 \nu + 1) \lvert c_{o,+} \rvert^2 - (2 \nu - 1) \lvert c_{o,-} \rvert^2 \right) \Big]_0^8 , \qquad z^{\mathsf H} \mathsf G_\nu z = 2 \pi \sum_{o, \pm} \int_0^8 \rho \ \lvert c_{o,\pm} \rvert^2 \ \mathrm{d}\rho \qquad (E3)
```

The boundary term vanishes (the plan's § 3): the wall is held, $`c_{o,+}`$ (lab order ν + ½ ≥ 1) and, at ν ≥ 3/2, $`c_{o,-}`$ are held at the axis, and at ν = ½ the free combination $`c_{o,-}`$ carries the coefficient $`2 \nu - 1 = 0`$. On linear elements with the six Gauss points it telescopes exactly, so the discrete values of the block are $`2 \kappa \alpha^2`$ times the discrete values of (E1) at $`m = \nu \mp \tfrac{1}{2}`$, each once for the time and once for the director. In the node blocks of the assembly, before the wall is held, the boundary term sits in the wall node's block (§ 5).

B-i-1, in the plan's words: the count of the assembled block equals $`4 \sum_\ell n_\ell (\sigma / 2 \kappa \alpha^2)`$ at every shift of a fixed set; "the three lowest complex values ... within $`10^{-8}`$ relative of $`2 \kappa \alpha^2`$ times the reference values". The reading taken: the complex values k = 1 to 5 in the pencil's order, judged all (§ 10, row 4). B-i-2, in the plan's words: with $`H = 1`$ the pin adds per entry $`(p, o)`$ the term $`4 H (\lambda_p - d_p) / (\lambda_p - \lambda_o)`$; "every node block of the assembly within $`10^{-12}`$ of its largest closed-form entry, every coupling block likewise, and the axis node block after the reduction". The reading taken: § 2, "A reading the word rests on".

**Check B (iii).** Along each stored negative vector, on its own stored background:

```math
M(\rho, \varphi) = U(\tfrac{\varphi}{2}) \left( \tilde M(\rho) + a \ \mathrm{Re} \left[ Z(\rho) e^{i \nu \varphi} \right] \right) U(\tfrac{\varphi}{2})^{\mathsf T} , \qquad R(a) = \frac{\Delta E(a) + \Delta E(-a)}{\mu a^2 \lVert v \rVert_{\mathsf G}^2} , \qquad \Delta E(a) = E(M) - E \big|_{a = 0} \qquad (E4)
```

with the density of IE-G per sample $`\kappa \lVert [\partial_\rho M, \partial_\varphi M / \rho] \rVert_F^2 + K F_{A2} + H \sum_a ( \lambda_{(a)} - d_a )^2`$ on 64 angle samples at the six Gauss points, the change summed per sample against the unperturbed sample, and the amplitudes $`a_j = 10^{-2 - j/2} \ b(\rho_*) / \lVert Z(\rho_*) \rVert_\infty`$, j = 0 to 10. MET: two adjacent amplitudes with $`\lvert R - 1 \rvert \le 10^{-4}`$. NOT MET: not MET, and two adjacent amplitudes agreeing within $`10^{-4}`$ with their mean more than $`10^{-3}`$ from 1. NO PLATEAU otherwise. NOT REPRODUCED: the stored value (the counts at $`\mu (1 \mp 10^{-8})`$ differ by 2) or, on C, the stored content (within $`10^{-6}`$) not reproduced.

**The kinetic norm.** On a velocity $`\dot M`$, with η = diag(−1, 1, 1, 1) on (time, pair, pair, director):

```math
\text{(K1)} \ \ \tfrac{1}{2} \ \mathrm{tr} \left( \dot M \dot M \right) , \qquad \text{(K2)} \ \ \tfrac{1}{2} \ \mathrm{tr} \left( \eta \dot M \eta \dot M \right) = \tfrac{1}{2} \sum_{i, j} \eta_i \eta_j \dot M_{ij}^2 , \qquad \text{(K3)} \ \ \tfrac{1}{2} \ \dot M \cdot \mathsf K \mathsf K (M) \ \dot M
```

```math
\frac{\mathcal K_2 (v)}{\lVert v \rVert_{\mathsf G}^2} = \sum_E \sigma_E f_E = 1 - 2 \left( f_{a3} + f_{m_{03}} \right) , \qquad \frac{\mathcal K_1 (v)}{\lVert v \rVert_{\mathsf G}^2} = 1 \qquad (E5)
```

POSITIVE at (E5) ≥ 0.5, NEGATIVE at ≤ −0.5, MIXED between. (K3) is not computed. The reading of the linearized dynamics, not of record:

```math
\mathcal K \ddot x = - \mathsf H_\nu x , \quad x = v e^{\gamma t} : \quad \gamma^2 = - \frac{v^{\mathsf H} \mathsf H_\nu v}{v^{\mathsf H} \mathcal K v} \qquad (E6)
```

**The equation-to-code map.** New code in [`m5_73_checks.py`](../scripts/m5_73_checks.py); the read's code imported unchanged from [`m5_70_hessian.py`](../scripts/m5_70_hessian.py) and [`m5_70_regular.py`](../scripts/m5_70_regular.py).

| Term Or Rule | Function | Line |
| --- | --- | --- |
| (E1): the zeros two ways, A1, A2 | `zeros_two_ways`, `a_counts`, `check_A` | [`#L519`](../scripts/m5_73_checks.py#L519), [`#L551`](../scripts/m5_73_checks.py#L551), [`#L589`](../scripts/m5_73_checks.py#L589) |
| (E1) on the grids, the read's count and bisection | `scalar_blocks`, `count`, `value_wide`, `count_mp` | [`m5_70_hessian.py#L2754`](../scripts/m5_70_hessian.py#L2754), [`#L987`](../scripts/m5_70_hessian.py#L987), [`#L2795`](../scripts/m5_70_hessian.py#L2795), [`#L2779`](../scripts/m5_70_hessian.py#L2779) |
| (E1) by the tridiagonal count (B (i)'s reference) | `tri_coeffs`, `_tri_count`, `tri_value` | [`#L449`](../scripts/m5_73_checks.py#L449), [`#L472`](../scripts/m5_73_checks.py#L472), [`#L485`](../scripts/m5_73_checks.py#L485) |
| (E3): the background, the reference, the brackets, B-i-1 | `bi_background`, `bi_reference`, `bi_bracket`, `bi1_unit` | [`#L631`](../scripts/m5_73_checks.py#L631), [`#L649`](../scripts/m5_73_checks.py#L649), [`#L675`](../scripts/m5_73_checks.py#L675), [`#L697`](../scripts/m5_73_checks.py#L697) |
| (E3) with the pin: the closed-form blocks, B-i-2 | `closed_blocks`, `bi2_unit`, `check_Bi` | [`#L734`](../scripts/m5_73_checks.py#L734), [`#L777`](../scripts/m5_73_checks.py#L777), [`#L804`](../scripts/m5_73_checks.py#L804) |
| the read's assembly under test | `local_hessians`, `_assemble`, `block_matrices`, `_reduce`, `axis_basis`, `kc_matrix` | [`m5_70_hessian.py#L760`](../scripts/m5_70_hessian.py#L760), [`#L819`](../scripts/m5_70_hessian.py#L819), [`#L1442`](../scripts/m5_70_hessian.py#L1442), [`#L1410`](../scripts/m5_70_hessian.py#L1410), [`#L900`](../scripts/m5_70_hessian.py#L900), [`#L166`](../scripts/m5_70_hessian.py#L166) |
| (E2), (E4): the entry map, the lab rotation, the spectral derivative, the density | `entry_matrices`, `rot_half`, `dphi_spectral`, `density` | [`#L271`](../scripts/m5_73_checks.py#L271), [`#L298`](../scripts/m5_73_checks.py#L298), [`#L312`](../scripts/m5_73_checks.py#L312), [`#L334`](../scripts/m5_73_checks.py#L334) |
| (E4): the change per sample, the metric, the ladder, the word | `lab_change`, `gnorm2`, `amp_ladder`, `word_iii`, `energy_read` | [`#L347`](../scripts/m5_73_checks.py#L347), [`#L399`](../scripts/m5_73_checks.py#L399), [`#L404`](../scripts/m5_73_checks.py#L404), [`#L415`](../scripts/m5_73_checks.py#L415), [`#L429`](../scripts/m5_73_checks.py#L429) |
| the regular term $`K F_{A2}`$ of (E4) | `eig_dens` | [`m5_70_regular.py#L76`](../scripts/m5_70_regular.py#L76) |
| B (iii) on one background: the window, the vector, the content | `read_vector`, `run_biii`; the read's `bisect_value`, `inverse_vector`, `vector_content` | [`#L1341`](../scripts/m5_73_checks.py#L1341), [`#L1381`](../scripts/m5_73_checks.py#L1381); [`m5_70_hessian.py#L1054`](../scripts/m5_70_hessian.py#L1054), [`#L1151`](../scripts/m5_70_hessian.py#L1151), [`#L1175`](../scripts/m5_70_hessian.py#L1175) |
| (E5), (K1), (K2), the norm print | `e5`, `norm_print` | [`#L912`](../scripts/m5_73_checks.py#L912), [`#L1437`](../scripts/m5_73_checks.py#L1437) |
| the controls C-1 to C-6 | `control_C1`, `control_C2`, `control_C3` (`c3a` to `c3e`), `control_C4`, `control_C5`, `listing_of`, `run_listing` | [`#L617`](../scripts/m5_73_checks.py#L617), [`#L853`](../scripts/m5_73_checks.py#L853), [`#L1183`](../scripts/m5_73_checks.py#L1183), [`#L928`](../scripts/m5_73_checks.py#L928), [`#L942`](../scripts/m5_73_checks.py#L942), [`#L1202`](../scripts/m5_73_checks.py#L1202), [`#L1259`](../scripts/m5_73_checks.py#L1259) |
| the words of § 6, the prints of §§ 5 and 7 | `make_words` | [`#L1613`](../scripts/m5_73_checks.py#L1613) |

## 2. The result in one table

| Item | Word (As The Words File Gives It) | Rests On |
| --- | --- | --- |
| Check A, the count at the author's operators | MET | A1 and A2 at the four values on the five grids (§ 4); C-1 met at its first try |
| Check B, the half-integer assembly | MET | B (i) MET (B-i-1 and B-i-2 at every number ½ to 23/2 on every grid, § 5) and B (iii) MET at every one of the 402 vectors of the coupled keys (§ 6); C-2 and C-3 met at their first try |
| The kinetic norm (a print, not a check) | no word | per coupled key a vector POSITIVE under (K2) carries a value below $`-10^{-6}`$ in a NEGATIVE unit: the record's fact, known from the stored contents before the run (§ 7) |
| **The negative values** | **SURVIVE BOTH** | A MET and B MET, every guarding control met, C-6's two listings identical |

**A reading the word rests on.** B-i-2 was judged on the free nodes, every coupling block and the reduced axis block. The plan's words are "every node block of the assembly". The held wall node's block differs from the closed form by $`8.7 \times 10^{-3}`$ to 0.36 of its largest entry: that difference is the boundary term of (E3). Counted literally, B-i-2 would not hold, B would read NOT MET and the negative values DO NOT SURVIVE. The basis of the reading:
- the wall node is held, so its block enters neither the count nor any value;
- the closed form leaves the boundary term out by construction ((E3): "the boundary term vanishes: the wall is held");
- the plan-time probe that calibrated the bar (P4, the $`5.6 \times 10^{-15}`$ of the plan's table) compared the free nodes only.

This reading is laxer than the plan's words (§ 10, row 3).

The sentence of the plan's § 6, per coupled key, the vector POSITIVE under (K2) of lowest value, with its number, its value and the ladder rungs around it:

| Key | Number | Value (Second Of The Unit) | Ladder Rungs Of M5.70 Around The Value |
| --- | --- | --- | --- |
| H-1 | 3/2 | −0.5465842 | (−1, −0.3) |
| H-2 | 3/2 | −5.680709 | (−10, −3) |
| H-3 | 3/2 | −2.970988 | (−3, −1) |
| H-4 | 3/2 | −67.58175 | (−100, −30) |
| H-5 | 3/2 | −0.5786587 | (−1, −0.3) |
| H-6 | 3/2 | −10.01718 | (−30, −10) |
| H-7 | 3/2 | −4.462718 | (−10, −3) |
| H-8 | 3/2 | −195.8411 | (−300, −100) |
| H-9 | 3/2 | −43.9303 | (−100, −30) |
| H-10 | 3/2 | −877.7232 | (−1000, −300) |

What the word licenses, in the words of the plan's § 6: at each background read, the discrete functional IE-G has a value of its second variation at or below each stored negative value read, with the count and the assembly holding their known answers at the axis. B (iii) shares the discretization of the functional with the code under test, so nothing is said about the continuum operator, and nothing about an instability under a dynamics of record. The kinetic norm is the record's fact, known before the run, not a check that was met. What follows by the author's word (the plan's § 6): a kicked relaxation at 3/2 gets its own plan, its own audit and its own go; the plan's default vector is H-2's positive-norm vector at 3/2 (question 4).


## 3. The controls

Every control was run before the checks, through the run's launcher, in the order C-1 to C-5, each with its failing input; each was met at its first try, under the one frozen set. C-6's first listing was taken before the first control, the second after the last process of the pool and before the words were written (the plan's § 9 puts it after the words; § 10, row 16).

| Control | Tries | Met | Read (Plan Time In Brackets) | Failing Input, As It Read | Guards |
| --- | --- | --- | --- | --- | --- |
| C-1 | 1 | yes | the zeros by two derivations agree within $`3.2 \times 10^{-51}`$ ($`5 \times 10^{-51}`$) | F-A1 (order $`m - \tfrac{1}{2}`$): the count at $`(1 - 10^{-2}) \mu`$ one too high on every grid (1 where 0 is due at the three lowest values, 2 where 1 is due at 3/2, k = 2); F-A2 (no Schur update): counts 0 and 0 on every grid | A |
| C-2 | 1 | yes | the tridiagonal count against `scalar_blocks` within $`3.5 \times 10^{-12}`$ ($`5 \times 10^{-12}`$); the spread $`5.8 \times 10^{-5}`$ to $`7.3 \times 10^{-4}`$ of the value ($`6 \times 10^{-5}`$ to $`7.7 \times 10^{-4}`$), the exact value inside at ℓ = 0, 1, 2, 6, 12 | ℓ² → (ℓ + ½)²: 6.7 to 71 percent off (7 to 71), outside the spread; the co-rotation dropped: the lowest value moved 7.2 to 71 percent (7 to 71), the free node blocks off by $`1.5 \times 10^{-3}`$ to $`5.5 \times 10^{-2}`$ of their largest entry (0.16 to 1.45, there with the axis and wall nodes), failing B-i-1 and B-i-2 at every number and grid; the axis held at ½: 6.7 to 8.8 percent (7.6) | B (i) |
| C-3 (a) | 1 | yes | the quartic on the toy and on grid A at 3/2 and 23/2: MET, best adjacent pairs $`5.9 \times 10^{-9}`$ to $`1.1 \times 10^{-8}`$ (within $`4 \times 10^{-8}`$) | the lab rotation removed: NOT MET, R = 3.851, 0.892, 3.853, 0.896 at the third rung (3.85, 0.89) | B (iii) |
| C-3 (b) | 1 | yes | single-valuedness at ½, 3/2, 23/2: at most $`5.4 \times 10^{-15}`$ ($`5 \times 10^{-15}`$) | an integer number: 2.0 (2.0) | B (iii) |
| C-3 (c) | 1 | yes | on H-2 at 3/2 on C, the block with the co-rotation term dropped: values −4.109388 and −4.109192, both NOT MET. Value 1: R = 1.0283 at the largest amplitude, 1.0285 at the next seven, then 1.0290, 1.0302, 1.0266 at the three smallest. Value 2: R = 1.0283, 1.0284, then 1.0285 at the next five, then 1.0283, 1.0270, 1.0147, 0.9290 at the four smallest. A plateau 0.028 from 1, NOT MET by the rule (the mean more than $`10^{-3}`$ from 1); on the plan-time toy the failing input's plateau sat at 0.6944, a much stronger failure | the vector of the correct block on the toy (−0.222142): MET (P5) | B (iii) |
| C-3 (d) | 1 | yes | the regular term's float64 path against 40 digits at 60 points: every point within the bound; at most 47942 round-off units at the absolute amplitudes (36379), at most 272 on the ladder (197) | the weight $`w = 1`$: outside the bound at every absolute point with $`b \le 10 \varepsilon`$, by 2054 units at the least (2053) | B (iii) |
| C-3 (e) | 1 | yes | the pin on the toys and on grid A at 3/2 and 23/2: MET, best adjacent pairs $`5.6 \times 10^{-7}`$ to $`7.7 \times 10^{-6}`$, plateaus 1.5 to 3.0 decades | the targets in reverse order: NOT MET, best pairs 0.077 to 6.1 from 1 (0.077 to 6.2) | B |
| C-4 | 1 | yes | the four synthetic contents: −1, 1, 0.4, 0.6 under (K2), 1 under (K1) | the sign on the pair-to-director group: the three half-integer cases reversed | the norm print |
| C-5 | 1 | yes | `kc_matrix`: ½ on the two antiperiodic pairs, 1 on $`(u, v)`$, nothing else; the entry maps equal; `axis_basis`: two columns at ½ of the form (1, i), none at 3/2 to 23/2 | the co-rotation dropped: no column at ½ | § 8 |
| C-6 | two listings | yes | 12399 files under `research/checkpoints/m5_70/` and the scripts, the two listings identical, the caches in the run's folder at both | one byte changed in a toy folder: the listings differ | every word |

## 4. Check A

The relative error of each value on each grid, the author's numbers beside the exact ones, A2's spread and the float64 bisection against the same bisection on a 40-digit count:

| Order | k | Exact | The Author's | A | B | C | B′ | C′ | e / Value | Inside | 40 Digits |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ½ | 1 | 0.154212569 | 0.15421 | −3.9e-04 | −9.8e-05 | −2.4e-05 | −9.7e-05 | −2.4e-05 | 7.4e-05 | yes | 0.0 |
| 3/2 | 1 | 0.315480134 | 0.31548 | −5.9e-04 | −1.5e-04 | −3.7e-05 | −1.5e-04 | −3.7e-05 | 1.1e-04 | yes | 0.0 |
| 3/2 | 2 | 0.932492437 | 0.93248 | −1.2e-03 | −3.1e-04 | −7.8e-05 | −3.1e-04 | −7.8e-05 | 2.3e-04 | yes | 0.0 |
| 7/2 | 1 | 0.762987401 | 0.76299 | −1.1e-03 | −2.7e-04 | −6.7e-05 | −2.7e-04 | −6.7e-05 | 2.0e-04 | yes | 0.0 |

The counts at $`(1 - 10^{-2}) \mu`$ and $`(1 + 10^{-2}) \mu`$ were 0 and 1 for the three lowest values and 1 and 2 for the second at 3/2, on every grid: A1 holds; A2 holds; A reads MET.

What A shows, in the plan's words (§ 2): the count, the bisection and the held axis node of the read handle a centrifugal term of half-integer order on the read's grids. What it does not show: the assembly (20); `scalar_blocks` is a scalar assembly of its own, and the four-entry block does not reduce to $`L_m`$ at half-integer $`m`$ on any background.

## 5. Check B (i)

60 units (the numbers ½ to 23/2 on the five grids). B-i-1: the counts equal the reference's at every shift of every unit (29 shifts per unit), with no singular pivot; the complex values k = 1 to 5 within $`6.2 \times 10^{-11}`$ of the reference at ½ (on C′) and within $`1.7 \times 10^{-12}`$ at 3/2 and above, against the bar $`10^{-8}`$ and the floor measured at plan time ($`7.1 \times 10^{-11}`$ at ½ on the finest toys, at most $`1.2 \times 10^{-12}`$ at ν ≥ 3/2); the subsets k = 1, 2, 3 and k = 1, 3, 5 both within the bar at every unit. B-i-2: the free node blocks within $`6.9 \times 10^{-15}`$, the coupling blocks within $`7.0 \times 10^{-16}`$, the reduced axis block within $`1.0 \times 10^{-17}`$ at ½ (judged at ½; an identity at 3/2 and above). The held wall node, printed only, carries the boundary term of (E3) that the closed form leaves out: $`8.7 \times 10^{-3}`$ to 0.36 of its largest entry. The entries coupling the pair-to-director with the pair-to-time entries: 0 in every block. B (i) reads MET. Its failing inputs are C-2's (§ 3).

The lowest value on C against the continuum values $`2 \kappa \alpha^2 (j_{\nu \mp 1/2, 1} / 8)^2`$ (a print):

| Number | Lowest On C | Continuum At ν − ½, ν + ½ | e / Continuum | Inside |
| --- | --- | --- | --- | --- |
| ½ | 0.0013554082 | 0.0013554342, 0.0034410869 | 5.8e-05 | yes |
| 3/2 | 0.0034409824 | 0.0034410869, 0.0061815507 | 9.1e-05 | yes |
| 7/2 | 0.009540013 | 0.0095405779, 0.013496002 | 1.8e-04 | yes |
| 15/2 | 0.028802642 | 0.028806469, 0.035028019 | 4.0e-04 | yes |
| 23/2 | 0.056950714 | 0.056963287, 0.065351145 | 6.6e-04 | yes |

Every number is in the summary JSON. What B (i) can show and cannot, in the plan's words (§ 3): that the read's code turns local Hessians into node blocks correctly on the read's grids from the axis node out, and that the count is right on complex 4 × 4 node blocks; not that the local Hessians of the stored backgrounds are right, nor that a stored negative value is a value of IE-G (that is B (iii)).

## 6. Check B (iii)

492 vectors on 39 stored backgrounds: on C every stored value below $`-10^{-6}`$ at 3/2 to 23/2 (388), on B and C′ the two lowest at 3/2 and 23/2 of every key (104). Every profile's hash matched its end file; every value's window read a difference of 2; every content on C matched the stored content.

| Keys | Grid | MET | NOT MET | NO PLATEAU | NOT REPRODUCED |
| --- | --- | --- | --- | --- | --- |
| coupled | C | 322 | 0 | 0 | 0 |
| coupled | B | 40 | 0 | 0 | 0 |
| coupled | C′ | 40 | 0 | 0 | 0 |
| zero coupling | C | 66 | 0 | 0 | 0 |
| zero coupling | B | 12 | 0 | 0 | 0 |
| zero coupling | C′ | 12 | 0 | 0 | 0 |

The two lowest vectors at 3/2 and 23/2 on C per coupled key: the value, the word, the best adjacent pair $`\min_j \max ( \lvert R_j - 1 \rvert, \lvert R_{j+1} - 1 \rvert )`$ and the width of the plateau within $`10^{-4}`$ in decades:

| Key | Number | Value 1 | Word | Best Pair | Plateau | Value 2 | Word | Best Pair | Plateau |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| H-1 | 3/2 | −0.5466547 | MET | 2.3e-07 | 2.5 | −0.5465842 | MET | 2.2e-07 | 3.0 |
| H-1 | 23/2 | −0.3440294 | MET | 2.9e-07 | 3.0 | −0.3440087 | MET | 2.9e-07 | 3.0 |
| H-2 | 3/2 | −5.681005 | MET | 3.5e-07 | 2.5 | −5.680709 | MET | 4.4e-07 | 2.5 |
| H-2 | 23/2 | −0.2509428 | MET | 3.4e-07 | 3.0 | −0.2509261 | MET | 3.4e-07 | 3.0 |
| H-3 | 3/2 | −2.971009 | MET | 2.8e-07 | 2.5 | −2.970988 | MET | 2.3e-07 | 3.0 |
| H-3 | 23/2 | −0.2670764 | MET | 3.2e-07 | 3.0 | −0.2670745 | MET | 3.3e-07 | 2.5 |
| H-4 | 3/2 | −67.58193 | MET | 1.1e-06 | 3.0 | −67.58175 | MET | 4.5e-07 | 3.0 |
| H-4 | 23/2 | −0.253238 | MET | 1.3e-06 | 2.5 | −0.2532359 | MET | 3.9e-07 | 2.0 |
| H-5 | 3/2 | −0.5787309 | MET | 3.0e-07 | 3.5 | −0.5786587 | MET | 2.5e-07 | 3.0 |
| H-5 | 23/2 | −0.3439146 | MET | 1.1e-07 | 3.0 | −0.3438939 | MET | 1.6e-07 | 3.0 |
| H-6 | 3/2 | −10.01756 | MET | 5.8e-07 | 3.0 | −10.01718 | MET | 7.5e-07 | 2.5 |
| H-6 | 23/2 | −0.2503781 | MET | 4.3e-07 | 3.0 | −0.2503614 | MET | 4.6e-07 | 2.5 |
| H-7 | 3/2 | −4.462743 | MET | 5.9e-07 | 2.5 | −4.462718 | MET | 8.7e-07 | 2.5 |
| H-7 | 23/2 | −0.2666739 | MET | 2.8e-07 | 2.5 | −0.266672 | MET | 2.7e-07 | 3.0 |
| H-8 | 3/2 | −195.8414 | MET | 4.2e-07 | 3.0 | −195.8411 | MET | 1.1e-06 | 2.5 |
| H-8 | 23/2 | −0.2508858 | MET | 1.5e-06 | 2.5 | −0.2508838 | MET | 8.5e-07 | 2.5 |
| H-9 | 3/2 | −43.93031 | MET | 1.5e-06 | 2.5 | −43.9303 | MET | 1.4e-06 | 2.0 |
| H-9 | 23/2 | −0.2417313 | MET | 1.9e-06 | 2.0 | −0.2417311 | MET | 6.8e-07 | 2.5 |
| H-10 | 3/2 | −877.7234 | MET | 5.1e-07 | 3.0 | −877.7232 | MET | 8.8e-07 | 2.5 |
| H-10 | 23/2 | −0.7627313 | MET | 2.6e-06 | 2.0 | −0.7627307 | MET | 1.3e-06 | 2.0 |

Over the 492 vectors the plateau within $`10^{-4}`$ spans 1.0 to 4.0 decades (1.0 at one vector, 1.5 at 26, 4.0 at eight: H-1 at 9/2 and 13/2, H-2 at 5/2 and 9/2, H0-1 at 5/2 and 11/2, H0-2 at 11/2 and 13/2, all on C) and the best adjacent pair lies between $`6.5 \times 10^{-9}`$ and $`1.2 \times 10^{-5}`$.

| Vector | Key, Grid, Number, Value | Value | Best Pair | Plateau | Mean Radius |
| --- | --- | --- | --- | --- | --- |
| the narrowest plateau | H-5, C, 11/2, the third | −5.783576e-05 | 4.2e-06 | 1.0 | 1.6 |
| the widest plateau (one of 8 at 4.0 decades) | H-1, C, 9/2, the second | −0.4433005 | 6.2e-08 | 4.0 | 0.242 |
| the most negative value | H-10, B, 3/2, the first | −877.7307 | 1.9e-06 | 2.0 | 0.00409 |
| the smallest mean radius | H-10, B, 3/2, the second | −877.7305 | 1.3e-06 | 3.0 | 0.00409 |

Printed per vector (the JSON holds every row): the Rayleigh quotient of the assembled block differs from the stored value by at most $`6.6 \times 10^{-9}`$ relative; the lab perturbation is single-valued within $`6.3 \times 10^{-15}`$ of its largest entry; the block entries coupling the pair-to-director with the pair-to-time entries are 0. ![The ratio (E4) minus one against the scaled amplitude for every vector read (coupled keys on C; zero coupling on C; grids B and C′), the bar of B (iii) dashed, and the failing input (H-2, 3/2, C, the co-rotation term dropped) in its own panel.](../plots/m5_73_energy_ratio.png)

B (iii)'s failing input (§ 3, C-3 (c)) reads a plateau at R − 1 = 0.0285, outside the bar, shown in the figure's last panel.

## 7. The kinetic norm, a print

The print has no word. Its outcome was held by the stored contents before the run (the plan's § 12), and it is printed as the author asked. Per coupled key, the unit's lowest vector and the vector POSITIVE under (K2) of lowest value, with (E5):

| Key | Lowest: Number, Value | (K2) | Label | POSITIVE Lowest: Number, Value | (K2) |
| --- | --- | --- | --- | --- | --- |
| H-1 | 3/2, −0.5466547 | −1.000000 | NEGATIVE | 3/2, −0.5465842 | 1.000000 |
| H-2 | 3/2, −5.681005 | −1.000000 | NEGATIVE | 3/2, −5.680709 | 1.000000 |
| H-3 | 3/2, −2.971009 | −1.000000 | NEGATIVE | 3/2, −2.970988 | 1.000000 |
| H-4 | 3/2, −67.58193 | −1.000000 | NEGATIVE | 3/2, −67.58175 | 1.000000 |
| H-5 | 3/2, −0.5787309 | −1.000000 | NEGATIVE | 3/2, −0.5786587 | 1.000000 |
| H-6 | 3/2, −10.01756 | −1.000000 | NEGATIVE | 3/2, −10.01718 | 1.000000 |
| H-7 | 3/2, −4.462743 | −1.000000 | NEGATIVE | 3/2, −4.462718 | 1.000000 |
| H-8 | 3/2, −195.8414 | −1.000000 | NEGATIVE | 3/2, −195.8411 | 1.000000 |
| H-9 | 3/2, −43.93031 | −0.999999 | NEGATIVE | 3/2, −43.9303 | 0.999995 |
| H-10 | 3/2, −877.7234 | −0.999990 | NEGATIVE | 3/2, −877.7232 | 1.000000 |

1447 ratios were printed from the stored contents on C. (K1) reads 1 at every one. At the half-integer numbers below the band, the first vector of every unit reads NEGATIVE (143), the second POSITIVE (143), the third NEGATIVE (102). The recomputed contents on B and C′ read the same pattern (first NEGATIVE, second POSITIVE, 52 each). In 102 units values below $`-10^{-6}`$ beyond the three stored were not bisected in the read and have no content (the fourth only in 92 units, the fourth to sixth in 10): printed "no value or content stored", with the unit's count. 13 rows, the first value above the band in the number-0 rest block of each key, read "outside the ladder" with no value. 6 of the 1447 ratios read MIXED, all at the first value above the band: H-9 at ½ and H0-3 at 7/2, 11/2, 13/2, 15/2 and 19/2.

## 8. The answer to the author's question

The question: "Which components does your half-integer block take as sign-changing, and on which background winding?" The answer, as a statement of the instrument (the plan's § 5):

| Part | The Statement |
| --- | --- |
| the sign-changing entries | the four entries with one index in the pair plane and the other outside it: $`a_{13}, a_{23}`$ (pair plane to director) and $`a_{01}, a_{02}`$ (pair plane to time) |
| the background | the ½ line, $`M = U(\varphi / 2) \tilde M(\rho) U(\varphi / 2)^{\mathsf T}`$, whose pair frame turns by half a turn around the axis |
| why they change sign | an entry with exactly one pair index changes sign around the line, so its co-rotating amplitude is antiperiodic, $`Z e^{i \nu \varphi}`$ with ν half-integer; each such ν holds the lab numbers ν ∓ ½ (E2); only the lab-0 combination at ν = ½ is free at the axis |
| on a whole turn | on a background whose frame turns by a whole turn, no entry is antiperiodic |

C-5 confirmed this statement against the code (§ 3). Every vector of B (iii) was single-valued in the lab within $`10^{-12}`$ of its largest entry.

## 9. The trend at zero coupling

The two lowest stored values on C at the zero-coupling keys against the description $`-(2\nu - 1)^2 / 8 \nu^2`$ (a description of the printed numbers, not an explanation), with (E5) under (K2) and B (iii)'s word; four of the eleven numbers shown, all in the JSON:

| Number | Key | Value 1 | Minus The Description | Value 2 | Minus The Description | Words |
| --- | --- | --- | --- | --- | --- | --- |
| 3/2 | H0-1 | −0.2222156 | 6.66e-06 | −0.2221733 | 4.89e-05 | MET, MET |
| 3/2 | H0-2 | −0.2222202 | 2.07e-06 | −0.2222156 | 6.66e-06 | MET, MET |
| 3/2 | H0-3 | −0.2222207 | 1.55e-06 | −0.2222203 | 1.96e-06 | MET, MET |
| 7/2 | H0-1 | −0.3673384 | 8.51e-06 | −0.3672932 | 5.38e-05 | MET, MET |
| 15/2 | H0-1 | −0.4355473 | 8.26e-06 | −0.4355137 | 4.18e-05 | MET, MET |
| 23/2 | H0-1 | −0.4574592 | 7.68e-06 | −0.4574335 | 3.34e-05 | MET, MET |
| 23/2 | H0-2 | −0.457462 | 4.89e-06 | −0.4574592 | 7.68e-06 | MET, MET |
| 23/2 | H0-3 | −0.4574623 | 4.57e-06 | −0.4574621 | 4.82e-06 | MET, MET |

The description is $`-0.2222222`$ at 3/2 and $`-0.4574669`$ at 23/2. The lowest values lie within $`10^{-5}`$ of it at every number and key; the second values at H0-1 lie $`3.3 \times 10^{-5}`$ to $`5.5 \times 10^{-5}`$ above it. In every unit the first vector reads NEGATIVE and the second POSITIVE under (K2). B (i)'s lowest values on C, the values (E3) requires from the centrifugal terms of the lab orders ν ∓ ½, rise with ν (§ 5's table, every number in the JSON). With B MET at zero coupling, the trend is a property of IE-G's second variation on those backgrounds and not of the assembly. Whether it is a property of the continuum functional, and what in the core makes it, lies outside both checks (the plan's § 7).

## 10. Deviations and readings

The code was audited in a fresh context before any control ran. Its findings were folded, and a narrow check of the fixes followed before the freeze. The readings taken where the plan's text was ambiguous are the stricter where a word could depend on them, except reading 3, which is laxer than the plan's words and on which the word rests (§ 2). None of the rows changed a number of the run:

| # | The Plan's Sentence | The Reading Taken |
| --- | --- | --- |
| 1 | (E4) "the lab field ... on 64 angle samples" | the field at amplitude $`a`$ assembled as $`M_0 + a P_{\mathrm{lab}}`$ by linearity, every lab matrix symmetrized; elements where Z is exactly zero skipped (arithmetic only) |
| 2 | § 9 "22 energy changes per vector" | the unperturbed density is one more evaluation per sample |
| 3 | B-i-2 "every node block of the assembly within $`10^{-12}`$ of its largest closed-form entry" | laxer than the plan's words: the free nodes, every coupling block and the reduced axis judged; the held wall node printed ($`8.7 \times 10^{-3}`$ to 0.36, the boundary term of (E3)); its basis in § 2 |
| 4 | B-i-1 "the three lowest complex values" | the reading: k = 1 to 5 judged, which holds both the three lowest with multiplicity (k = 1, 2, 3) and the three lowest distinct of P4 (k = 1, 3, 5), stated apart |
| 5 | B-i-1's bisection | each value in a fixed bracket, the shift-set midpoints on either side nudged by $`1 - \sqrt{2} \times 10^{-4}`$ and $`1 + \sqrt{3} \times 10^{-4}`$; a singular pivot, or a value returned as none, reads as a miss on the values (NOT DECIDED with the counts equal). Why: a bracket (0, twice the twelfth known value) put its first midpoint on a known value and lost the value at 15/2 on a toy of 250 radii, found in the code's audit before any control ran |
| 6 | B-i-1 "the midpoints ... and 25 shifts geometric" | the text's rule gives 29 shifts per unit (P4 used 33) |
| 7 | § 9 "C-3 (d): 30 points in 40 digits" | 60 points, 30 at the absolute amplitudes and 30 on the ladder; the failing input judged at the absolute amplitudes |
| 8 | C-3 | one control of five parts, met only when (a) to (e) are met at the same try; (c)'s failing input (the correct block reads MET) run on P5's toy |
| 9 | § 6, the words | the zero-coupling items enter no word; B NOT MET stands whatever faults other items have; a code fault in B (i) or a coupled item reads B NOT DECIDED |
| 10 | § 6, SURVIVE BOTH's sentence | the sentence needs the norm print with C-4 met, else NOT DECIDED (stricter than § 6's words); the bracket is the two ladder rungs around the value |
| 11 | C-6 "every file under `research/checkpoints/m5_70/`" | that root, the scripts and their bytecode and cache entries; the caches judged at both listings; the second listing always taken |
| 12 | § 8, controls and tries | C-1 to C-5 in order, separate single-threaded processes; at most three counted tries; the identity checked at the start of every item |
| 13 | the norm print | (E5) as the signed sum over the stored groups, (K1) as their sum |
| 14 | B-i-2 "and the axis node block after the reduction" | judged at ½ only; at 3/2 and above both sides are the same padding, an identity |
| 15 | the research body: the summary from `m5_73_checks.py` | the summary, the figure and this page's tables come from `m5_73_report.py`, written after the words, outside the frozen set (its hash is in the summary); it decides no word and adds statistics the plan does not define: the best adjacent pair, the plateau's width in decades, the table of extremes |
| 16 | § 9: the words, then C-6's second listing | the second listing was taken after the last pool process and before the words (and before the report) |
| 17 | § 9: "copied and hashed at the launch" | the local launcher, which enforced the order of the controls and the counted tries, was not among the scripts copied and hashed; its sha256 after the run is `526cbea1ddb84c37f280a3bbfaa0b71b48713d1087a0078c4d3e74328571d700`, and its last change precedes the freeze |
| 18 | the research body: the recomputed vectors "stay local ... with a manifest" | the vectors were not stored and there is no manifest; stored per vector: the window, the content test, the energy changes, R and the prints |
| 19 | the run mechanism | a control try that raises is a code fault, not counted; controls met under another frozen identity are refused; past the wall cap the vectors not read read CUT; every freeze after the first stores a diff; a failing input of C-2 "fails" when it fails its bar at every number and grid, of C-3 (a) and (e) when it does not read MET, of (c) when the correct block reads MET. None of these was exercised in the run |
| 20 | incidents before the freeze | (i) a local log file under `research/checkpoints/m5_70/` was written after the go and before C-6's first listing; C-6's window, from the first listing to the second, does not cover it, and the file is unchanged between the listings; (ii) a bytecode file of `m5_73_checks` was written beside the scripts while the code was built and removed before the freeze; from the freeze on every script ran with bytecode writing off |

## 11. Limits, not computed, the datasets

**Scope**: the second variation of the discrete functional IE-G along the 492 stored negative vectors of S-READ on their own stored continued backgrounds (grids B, C, C′ at the wall 8), with the count at half-integer order and the block's assembly checked against known answers on the read's five grids; it licenses SURVIVE BOTH as the plan's § 6 states it, and does not license a value of the continuum operator, a count beyond the vectors read, an instability under a dynamics of record, or any change to the record of M5.70, which stays NOT READ.

| Not Computed | Why |
| --- | --- |
| candidate (ii) of the plan's § 3, an element-wise comparison on the stored backgrounds | (iii) answers the question along the vectors that carry the values |
| a kicked relaxation | the author's condition and its own plan |
| the kinetic norm under (K3) | it needs the covariant tensor and the vectors; the map of (1')'s entries off the spatial block to it is not fixed |
| the values below $`-10^{-6}`$ beyond the three stored, in 102 units (the fourth in 92, the fourth to sixth in 10) | not bisected in the read; no content stored |
| B (iii) on grids A and B′, and at numbers other than 3/2 and 23/2 on B and C′ | the plan's sizes |
| a value of the continuum operator; the integer numbers and ν = ½; numbers above 12 | outside the object |
| an explanation of the zero-coupling trend | no check carries one |

**The datasets.** The run's result files are local, under `research/checkpoints/m5_73/run/`: `items/` holds one JSON per control try, per check and per background of B (iii); `words/` holds the words. The summary JSON and the figure are tracked. Each step is regenerated by the tracked script's own commands, from `research/scripts/`, as its docstring gives them: `python3 -I m5_73_checks.py --listing 1 --out DIR` (C-6), `--control C-1` to `C-5 --try N --out DIR` (the controls), `--serial --out DIR` (check A, B (i) and the norm print, in that order), `--biii KEY_gGRID --out DIR` (one background of B (iii)), `--listing 2 --out DIR`, `--words --out DIR`. The launcher that ran them in order, with the pool of B (iii), is a local file under the run folder, not tracked. The summary, the figure and this page's tables are regenerated by `python3 -I -B m5_73_report.py --summary ../data/m5_73_summary.json --figure ../plots/m5_73_energy_ratio.png --tables OUT.md` from `research/scripts/`. No heavy array was written: the recomputed vectors were not stored.
