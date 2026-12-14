# M5.70, findings of the Hessian read (amendment 2, the go of 2026-12-13)

> The record of the Hessian read of [M5.70](m5_70_task_details.md) under its plan, [amendment 2](m5_70_amendment_2.md): the second variation of the discrete functional IE-G at the symmetric continuous-core ½ line, under the reading A2, per co-rotating number, counted by inertia on a fixed ladder on five radial grids. The energy rows it reads are in the [energy findings](m5_70_findings.md). Summary: [`m5_70_hessian_summary.json`](../data/m5_70_hessian_summary.json). Scripts: [`m5_70_hessian.py`](../scripts/m5_70_hessian.py) (the read), [`m5_70_hessian_report.py`](../scripts/m5_70_hessian_report.py) (the summary, the tables and the figures). Thread record: [`m5_32_convo.md`](m5_32_convo.md).

The result is in § 2: the record reads NOT READ at every one of the 338 units, and a supplementary read, which is not the record, stands beside it under its own name.

## 1. The functional and the instrument

IE-G is the functional of the energy rows with the pin at the six Gauss points of each segment (amendment 2 (25)), per unit length, κ = H = 1, g = 3, $`d = (0, \delta, 1, g)`$, under the reading A2 (18), with $`w(\Delta) = \Delta^4 / (\Delta^4 + \varepsilon^4)`$:

```math
E = \sum_{k, q} w_{kq} \left[ \kappa \lVert [\partial_\rho \tilde M, D_\varphi \tilde M / \rho] \rVert_F^2 + K_\lambda F_{A2} + H \sum_a \left( \lambda_{(a)} \left( (1 - t_q) \tilde M_k + t_q \tilde M_{k+1} \right) - d_{(a)} \right)^2 \right] , \qquad w_{kq} = 2 \pi \ W_q L_k \rho_{kq}
```

```math
F_{A2} = \sum_i \sum_{P \in \lbrace (1,2), (3,4) \rbrace} \left[ \tfrac{1}{2} (\partial_i \lambda_{P_1} + \partial_i \lambda_{P_2})^2 + \tfrac{1}{2} w(\Delta_P) (\partial_i \lambda_{P_2} - \partial_i \lambda_{P_1})^2 \right] , \qquad D_\varphi = \partial_\varphi + \tfrac{1}{2} [J, \cdot \ ]
```

In the weak cluster's own basis, $`W = c + q \cdot \sigma`$ with $`\Delta^2 = 4 \lvert q \rvert^2`$, the pair term is written through $`\Delta^2`$ and its gradient, with no division by $`\lvert q \rvert`$. The 4 × 4 field is brought to block form by one plane rotation between the weak pair and the strong pair, exact to second order at a sector background (the code refuses any other point). The second variation per co-rotating number (20), and the count (26):

```math
\delta \tilde M = \mathrm{Re} \left[ Z(\rho) e^{i n \varphi} \right] , \qquad Y = \left( Z , \ Z' , \ \frac{i n Z + \tfrac{1}{2} [J, Z]}{\rho} \right) , \qquad z^{\mathsf H} \mathsf H_n z = \pi \int \rho \ \mathrm{d}\rho \ Y^{\mathsf H} h(\rho) \ Y
```

```math
N(\sigma) = \sum_k \nu_{-}(\Sigma_k) , \qquad \Sigma_k = A_{kk} - A_{k,k-1} \Sigma_{k-1}^{-1} A_{k-1,k} , \qquad A = S (\mathsf H_n - \sigma \mathsf G_n) S
```

Here $`h`$ is the exact 30 × 30 Hessian of the density in $`(\tilde M, \partial_\rho \tilde M, D_\varphi \tilde M / \rho)`$ at each Gauss point (multivariate hyper-dual numbers carrying value, gradient and Hessian), $`S`$ the Jacobi scaling, $`\mathsf G_n`$ the lumped area weight times π (2π at n = 0) times the Frobenius weight of each entry; counts are in real directions (two per complex value at n ≥ 1 and at every ν). A singular pivot raises a flag and stops the count.

The words (27): NEGATIVE when an adjacent pair of negative rungs carries the same pair of counts $`(c_0, c_0 + c)`$, $`c \ge 1`$, on all five grids; NO VALUE BELOW $`\sigma_j`$ at the rung closest to zero with no value below it on any grid; NOT RESOLVED otherwise. The ladder: 19 negative rungs from $`-10^{3}`$ to $`-10^{-6}`$ at 1 and 3 per decade, 6 positive from $`10^{-6}`$ to $`10^{-1}`$; the band is $`(-10^{-6}, 10^{-6})`$. The grids: an axis node and geometric radii to the wall 8, A = 750, B = 1500, C = 3000 radii from $`10^{-7}`$, B′ = 1121, C′ = 2241 from $`10^{-5}`$. The 26 blocks per key: number 0 in two exact parity blocks (the twist $`v`$; the rest $`s, u, e_0, e_3, m_{03}`$), the numbers 1 to 12 on the six periodic entries, ν = ½ to 23/2 on the four antiperiodic entries; the axis node free only in its combinations of lab number 0, the wall held. Values are bisected on the count inside the ladder's range only (the plan's § IV).

**The continuation (the plan's § IV).** Every background, stored or new, was continued in memory in the sector $`(s, u, e_0, e_3)`$ by exact Newton steps on IE-G, with damped steps first while the exact sector Hessian was not positive definite, to the end test: half the Newton decrement nonnegative and at most $`10^{-26}`$ of the energy, the sector Hessian positive definite, the last step moving no free node's $`u`$ by more than $`10^{-12}`$ of itself; the profile's largest move held to $`10^{-3}`$ of $`b_0`$.

| Term Or Rule | Function | Line |
| --- | --- | --- |
| the density of IE-G and its exact local Hessian | `_dens_jet` | [`m5_70_hessian.py#L304`](../scripts/m5_70_hessian.py#L304) |
| the local Hessians of one background | `_hset`, `local_hessians` | [`#L692`](../scripts/m5_70_hessian.py#L692), [`#L760`](../scripts/m5_70_hessian.py#L760) |
| IE-G's energy and nodal gradient | `energy_G`, `nodal_gradient` | [`#L780`](../scripts/m5_70_hessian.py#L780), [`#L788`](../scripts/m5_70_hessian.py#L788) |
| the assembly (20), the axis combinations | `_assemble`, `axis_basis` | [`#L819`](../scripts/m5_70_hessian.py#L819), [`#L900`](../scripts/m5_70_hessian.py#L900) |
| the reduced node blocks per number | `block_matrices` | [`#L1442`](../scripts/m5_70_hessian.py#L1442) |
| the count (26), the scaling, the singular flag | `_count`, `count` | [`#L920`](../scripts/m5_70_hessian.py#L920), [`#L987`](../scripts/m5_70_hessian.py#L987) |
| the values by bisection | `bisect_value`, `values_block` | [`#L1054`](../scripts/m5_70_hessian.py#L1054), [`#L1088`](../scripts/m5_70_hessian.py#L1088) |
| the vectors and their contents (29) | `inverse_vector`, `vector_content` | [`#L1151`](../scripts/m5_70_hessian.py#L1151), [`#L1175`](../scripts/m5_70_hessian.py#L1175) |
| the continuation of the plan's § IV | `continuation`, `Sector` | [`#L1486`](../scripts/m5_70_hessian.py#L1486), [`#L1587`](../scripts/m5_70_hessian.py#L1587) |
| one background, C-26 and the read | `background_core`, `run_background` | [`#L2012`](../scripts/m5_70_hessian.py#L2012), [`#L2130`](../scripts/m5_70_hessian.py#L2130) |
| a new solve by IE unchanged | `run_solve` | [`#L1813`](../scripts/m5_70_hessian.py#L1813) |
| the rule (27) and the sentences | `rule27`, `sentence` | [`#L2284`](../scripts/m5_70_hessian.py#L2284), [`#L2260`](../scripts/m5_70_hessian.py#L2260) |
| the words of every unit, both reads | `words_from_ends`, `words_both`, `c21_parts` | [`#L2507`](../scripts/m5_70_hessian.py#L2507), [`#L2714`](../scripts/m5_70_hessian.py#L2714), [`#L2482`](../scripts/m5_70_hessian.py#L2482) |
| the wall rule, the numbering (29), C-24 | `wall_rule`, `numbering`, `c24_from` | [`#L2344`](../scripts/m5_70_hessian.py#L2344), [`#L2370`](../scripts/m5_70_hessian.py#L2370), [`#L2426`](../scripts/m5_70_hessian.py#L2426) |
| the second local Hessian (projector path) | `dens_projector`, `hessian_projector` | [`#L1266`](../scripts/m5_70_hessian.py#L1266), [`#L1318`](../scripts/m5_70_hessian.py#L1318) |
| IE's nodal pin (C-24's failing input) | `nodal_pin_blocks` | [`#L1339`](../scripts/m5_70_hessian.py#L1339) |
| C-21, C-22, C-22-disk, C-23 | `control_C21`, `control_C22`, `control_C22disk`, `control_C23` | [`#L2888`](../scripts/m5_70_hessian.py#L2888), [`#L2964`](../scripts/m5_70_hessian.py#L2964), [`#L3031`](../scripts/m5_70_hessian.py#L3031), [`#L3066`](../scripts/m5_70_hessian.py#L3066) |
| C-25 (a) to (f), S-25d | `control_C25`, `s25d` | [`#L3762`](../scripts/m5_70_hessian.py#L3762), [`#L3704`](../scripts/m5_70_hessian.py#L3704) |
| C-27, C-28 | `control_C27`, `control_C28` | [`#L3779`](../scripts/m5_70_hessian.py#L3779), [`#L3908`](../scripts/m5_70_hessian.py#L3908) |

## 2. The result, the record first

**The record.** Every one of the 338 units (13 keys, 26 blocks each) reads NOT READ. Control C-21, the count on known-answer operators, was not met in its value-accuracy part: the lowest value bisected in float64, against the same bisection on a 40-digit count of the same matrix, differed by more than the bar of $`5 \times 10^{-10}`$ relative on four grid entries, all on the two operators whose values are of order $`10^{-5}`$ (§ 3). C-21 guards every word, and the plan's rule (§ VII) is that a control not met after its tries means no read from what it guards. C-21 was stopped after its first try by a decision of the maintainers: no defect of its script was found, and between tries of a control only a defect of its script may change (the plan's § X). The reason every unit carries: "a guarding control not met: C-21 (the value-accuracy part, -D1-(j11^2/R^2+1e-05) on C 1.88e-09; -D1-(j11^2/R^2+1e-05) on Bp 1.98e-09; -D1-(j11^2/R^2+1e-05) on Cp 1.12e-09; -D1-(j11^2/R^2+5e-05) on Cp 1.55e-09)".

| Word (Record) | Units |
| --- | --- |
| NOT READ | 338 |

**The supplementary read (S-READ).** S-READ is not the record, and the plan grants it no standing. It reads the same end files with the same rule (27), the same sentences and limits, the same readouts and the controls of the plan, with two named exceptions. (1) C-21 counts through its word part and its scaling part only: every operator reads its word of P1 or P1c on the five grids, the Jacobi-scaled and unscaled counts are equal, and its failing input fails; its value-accuracy part, not met at the four entries of § 3, is printed in every S-READ sentence. The basis is the plan's own text (§ IV): the read's values are bisected to $`10^{-9}`$ of the value and enter only comparisons with bars of $`10^{-2}`$ and wider. (2) Readout 2's numbering is gated by C-22-disk, a second judgment of C-22 against each operator's eigenvalue on the disk of radius 8 with the wall held. C-22's known answer for the operator with the potential $`0.5/\rho`$ is the plan's own (P1c, the whole-plane value $`-0.25`$), and the script took the plan's text. C-28, the plan's control of the reader, covers the record's reader; the switch that makes S-READ was covered by the script's self-tests and by an audit of the code in a fresh context before freeze 2, not by a control of the plan (§ 9). S-READ and C-22-disk were defined after the first tries of all the controls run before the units were known (C-21 and C-22 not met, C-25 (f) not met at its first try) and before any unit ran; the launch was withheld meanwhile. Both were frozen in the scripts with freeze 2 (identity `0669aa6c4f0870cb2abfd9efadc3fd3ae88fcb9d35277b4f67ed4c43f187c8de`, 2026-12-13T22:07:13Z). The run started from freeze 2 at 2026-12-13T22:17:00Z; its first end file was written at 2026-12-13T22:17:01Z. Every S-READ sentence opens with the clause: "supplementary read, not the record: C-21's value-accuracy part not met (-D1-(j11^2/R^2+1e-05) on C 1.88e-09; -D1-(j11^2/R^2+1e-05) on Bp 1.98e-09; -D1-(j11^2/R^2+1e-05) on Cp 1.12e-09; -D1-(j11^2/R^2+5e-05) on Cp 1.55e-09) and set aside".

| Word (S-READ, Supplementary Read) | Units |
| --- | --- |
| NO VALUE BELOW -1e-06 | 156 |
| NEGATIVE | 110 |
| NEGATIVE (printed only: zero coupling, half-integer) | 33 |
| NO VALUE BELOW -0.001 | 15 |
| NO VALUE BELOW -0.003 | 15 |
| NO VALUE BELOW -3e-06 | 3 |
| NO VALUE BELOW -0.0003 | 3 |
| NO VALUE BELOW -1e-06 (printed only: zero coupling, half-integer) | 3 |

In S-READ every A2 key reads NO VALUE BELOW $`-10^{-6}`$ at every number from 0 to 12 and at ν = ½, and NEGATIVE at every ν from 3/2 to 23/2. The zero-coupling keys read NO VALUE BELOW at the integer numbers (from $`-10^{-6}`$ at number 0 to $`-3 \times 10^{-3}`$ at numbers 8 to 12); their half-integer units are prints, not words (§ 5). S-READ gives its words under the two exceptions, with the limits each sentence carries; the plan grants it no standing, and it is not the record.

![The words per key and number: the record (left) and the supplementary read (right).](../plots/m5_70_h_words.png)

## 3. The controls

Every control ran through the launcher from a frozen copy of the scripts, each with the input that must fail it. Freeze 1 held the scripts of the first tries. Freeze 2 added the fix of C-25 (f)'s independent evaluation, C-22-disk and S-READ, a stricter test of C-21's parts for S-READ, and a launcher command that marks a control as stopped. Every control of the first tries other than C-25 was run again from freeze 2 as a logged re-run (for C-21 and C-22 after their stop), and every number of each re-run was identical to its first try; C-25 ran its second try and C-22-disk its first under freeze 2.

| Control | Tries | Met (Last) | Failing Input | It Fails | As The Plan Says | Note |
| --- | --- | --- | --- | --- | --- | --- |
| C-21 | try1 (try, freeze 1), rerun1 (rerun, freeze 2) | no | the floor of section 4 and the count without the Schur update (P5) | yes | yes | stopped after its first try: a decision of the maintainers |
| C-22 | try1 (try, freeze 1), rerun1 (rerun, freeze 2) | no | e without the cut term | yes | yes | stopped after its first try: a decision of the maintainers |
| C-22-disk | try1 (try, freeze 2) | yes | e without the cut term | yes | yes |  |
| C-23 | try1 (try, freeze 1), rerun1 (rerun, freeze 2) | yes | the wall-8 value given at every wall | yes | yes |  |
| C-25 | try1 (try, freeze 1), try2 (try, freeze 2) | yes | per part (the table of parts) | per part | per part |  |
| S-25d | try1 (try, freeze 1), rerun1 (rerun, freeze 2) | yes | float64 central differences of the term's first derivatives, fixed step 1e-6 | yes | yes |  |
| C-27 | try1 (try, freeze 1), rerun1 (rerun, freeze 2) | yes | v = u / 2 at the node where u is nearest b0 / 2 | yes | yes |  |
| C-28 | try1 (try, freeze 1), rerun1 (rerun, freeze 2) | yes | the rule of one rung on the third record; a sentence built without the template | yes | yes |  |

C-24 ran inside the run on the zero-coupling units, and C-26 on every background (§ 4); both were met. C-24's failing input in the run is IE's nodal pin at number 1 on the six periodic entries, added as node blocks to the run's assembly on the continued zero-coupling backgrounds, with the axis node held (the axis combinations in the run's block are listed); the plan-time counts (P3j) were taken on the stand-in polished to $`10^{-28}`$. The backgrounds and the block differ, and so the counts are not the same numbers; in both, the counts below $`-0.03`$ grow with the node count.

| Zero-Coupling Key | C-24 Met | Nodal Pin, Number 1: Counts Below -0.03 (A, B, C), Run | Plan Time (P3j) | Axis Combinations In The Run's Block (A, B, C) | One-Rung Rule: NEGATIVE At | Failing Inputs Fail |
| --- | --- | --- | --- | --- | --- | --- |
| EC-d0.03 | yes | 10, 18, 36 | 28, 56, 110 | 0, 0, 0 | n2, n3, n4, n5, n6, n7, n8, n9, n10, n11, n12 | yes |
| EC-d0.01 | yes | 10, 18, 36 | 28, 56, 110 | 0, 0, 0 | n2, n3, n4, n5, n6, n7, n8, n9, n10, n11, n12 | yes |
| EC-d0.003 | yes | 10, 18, 36 | 28, 56, 110 | 0, 0, 0 | n2, n3, n4, n5, n6, n7, n8, n9, n10, n11, n12 | yes |

**C-21.** The table has the 25 operators of the files. Each operator read its word of P1 or P1c, the two scalings agreed at every rung, and the failing inputs read 0 where the count is 1 (the floor of the plan's § 4 at 5.366e+10). Its value-accuracy part compared the lowest value, bisected to $`10^{-13}`$ of itself in float64, with the same bisection on a 40-digit count; the table gives the relative difference per grid (blank: no value inside the ladder on that grid). The four entries above $`5 \times 10^{-10}`$, with their absolute differences:

| Operator | Grid | float64 | 40 Digits | Absolute Difference | Relative |
| --- | --- | --- | --- | --- | --- |
| -D1-(j11^2/R^2+1e-05) | C | -8.6666216068e-06 | -8.6666216231e-06 | 1.63e-14 | 1.877e-09 |
| -D1-(j11^2/R^2+1e-05) | B' | -4.6676014865e-06 | -4.6676014773e-06 | 9.23e-15 | 1.977e-09 |
| -D1-(j11^2/R^2+1e-05) | C' | -8.6665545146e-06 | -8.6665545244e-06 | 9.74e-15 | 1.124e-09 |
| -D1-(j11^2/R^2+5e-05) | C' | -4.8665107858e-05 | -4.8665107782e-05 | 7.55e-14 | 1.551e-09 |

| Operator | Word | Word As P1 | Scalings Equal | A | B | C | B' | C' |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| -D1-(j11^2/R^2+0.01) | NEGATIVE (-0.01, -0.003) | yes | yes | 2.61e-13 | 5.21e-13 | 2.69e-12 | 9.55e-13 | 2.60e-13 |
| -D1-(j11^2/R^2+0.001) | NEGATIVE (-0.001, -3.00e-04) | yes | yes | 1.94e-12 | 1.42e-12 | 4.41e-11 | 1.64e-12 | 3.62e-11 |
| -D1-(j11^2/R^2+0.0001) | NEGATIVE (-1.00e-04, -3.00e-05) | yes | yes | 2.28e-11 | 1.96e-10 | 1.87e-11 | 3.79e-12 | 3.46e-10 |
| -D1-(j11^2/R^2+1e-05) | NO VALUE BELOW -1.00e-05 | yes | yes |  | 2.02e-11 | 1.88e-09 | 1.98e-09 | 1.12e-09 |
| -D1-(j11^2/R^2+0.005) | NEGATIVE (-0.01, -0.003) | yes | yes | 5.23e-13 | 2.61e-13 | 1.74e-12 | 8.68e-14 | 7.81e-13 |
| -D1-(j11^2/R^2+0.002) | NEGATIVE (-0.003, -0.001) | yes | yes | 2.91e-12 | 6.80e-12 | 1.52e-12 | 6.25e-12 | 3.47e-11 |
| -D1-(j11^2/R^2+0.0005) | NEGATIVE (-0.001, -3.00e-04) | yes | yes | 1.21e-11 | 2.72e-11 | 2.45e-12 | 4.27e-12 | 6.42e-11 |
| -D1-(j11^2/R^2+5e-05) | NO VALUE BELOW -1.00e-04 | yes | yes | 1.77e-10 | 1.62e-10 | 2.93e-10 | 9.56e-11 | 1.55e-09 |
| -D1-(j11^2/R^2-1e-3) | NO VALUE BELOW -1.00e-06 | yes | yes |  |  |  |  |  |
| -D0-1/rho | NEGATIVE (-1, -0.3) | yes | yes | 1.22e-12 | 5.94e-12 | 2.04e-11 | 8.33e-13 | 4.50e-12 |
| -D0-10/rho | NEGATIVE (-1e+02, -30) | yes | yes | 1.49e-12 | 5.76e-12 | 2.74e-11 | 2.49e-12 | 4.97e-12 |
| -D0-0.5/rho | NEGATIVE (-0.3, -0.1) | yes | yes | 7.85e-13 | 1.85e-12 | 7.12e-12 | 3.03e-12 | 7.51e-12 |
| F6 nu=0.5 m=0.01 | NEGATIVE (-0.01, -0.003) | yes | yes | 5.21e-13 | 1.21e-12 | 1.56e-12 | 1.91e-12 | 5.12e-12 |
| F6 nu=0.5 m=0.001 | NEGATIVE (-0.001, -3.00e-04) | yes | yes | 1.04e-12 | 1.16e-11 | 5.15e-12 | 1.19e-11 | 5.58e-11 |
| F6 nu=0.25 m=0.01 | NEGATIVE (-0.01, -0.003) | yes | yes | 2.61e-13 | 1.91e-12 | 2.60e-13 | 1.65e-12 | 1.06e-11 |
| F6 nu=0.25 m=0.001 | NEGATIVE (-0.001, -3.00e-04) | yes | yes | 9.24e-12 | 1.32e-11 | 1.48e-10 | 6.38e-12 | 6.75e-11 |
| F6 nu=0.1 m=0.01 | NEGATIVE (-0.01, -0.003) | yes | yes | 2.65e-12 | 9.05e-12 | 1.10e-12 | 4.26e-12 | 1.37e-11 |
| F6 nu=0.1 m=0.001 | NO VALUE BELOW -0.001 | yes | yes | 1.09e-11 | 1.19e-10 | 4.77e-11 |  |  |
| F6 nu=0.05 m=0.01 | NEGATIVE (-0.01, -0.003) | yes | yes | 1.74e-12 | 1.07e-11 | 1.30e-12 | 5.37e-13 | 2.33e-11 |
| F6 nu=0.05 m=0.001 | NO VALUE BELOW -1.00e-06 | yes | yes |  |  |  |  |  |
| F6 nu=0.5 m=0.005 | NEGATIVE (-0.01, -0.003) | yes | yes | 6.95e-13 | 4.34e-13 | 7.11e-12 | 1.74e-13 | 5.64e-12 |
| F6 nu=0.5 m=0.0005 | NEGATIVE (-0.001, -3.00e-04) | yes | yes | 1.62e-11 | 1.31e-11 | 3.82e-11 | 8.11e-12 | 5.38e-11 |
| F6 nu=0.25 m=0.005 | NEGATIVE (-0.01, -0.003) | yes | yes | 8.69e-13 | 1.39e-12 | 1.03e-11 | 9.62e-12 | 2.23e-11 |
| F6 nu=0.25 m=0.0005 | NEGATIVE (-0.001, -3.00e-04) | yes | yes | 2.08e-11 | 1.98e-11 | 9.39e-11 | 2.50e-11 | 1.09e-10 |
| -D1-4/rho^2 | NOT RESOLVED | yes | yes |  |  |  |  |  |

**C-22 and C-22-disk.** C-22 judged the numbering (29) against the plan's known answers. It was not met on one operator, $`-\Delta_0 - 0.5/\rho`$, whose known answer in the plan (P1c) is the whole-plane value $`-0.25`$; on the disk of radius 8 with the wall held its value is $`-0.24764482389563848661`$. C-22-disk computed each operator's disk value in 40 digits apart from the grids, and was met; the values it left unnumbered are those of the plan-time list.

| Operator | Plane (Plan's) | Disk, 40 Digits (First 20) | mu B | mu C | mu C' | e | Numbered | Inside (C-22) | Inside (C-22-disk) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| -D1-(j11^2/R^2+0.01) | -0.01 | -0.0100000000000001214 | -0.0099932184 | -0.0099983053 | -0.0099983052 | 5.087e-06 | yes | yes | yes |
| -D1-(j11^2/R^2+0.001) | -0.001 | -0.0010000000000001134 | -9.94521022e-04 | -9.98630817e-04 | -9.98630748e-04 | 4.110e-06 | yes | yes | yes |
| -D1-(j11^2/R^2+0.0001) | -1.000000e-04 | -0.0001000000000001015 | -9.46512867e-05 | -9.86633667e-05 | -9.86632994e-05 | 4.012e-06 | yes | yes | yes |
| -D1-(j11^2/R^2+1e-05) | -1.000000e-05 | -0.0000100000000001225 | -4.66431315e-06 | -8.66662161e-06 | -8.66655452e-06 | 4.002e-06 | no | yes | yes |
| -D1-(j11^2/R^2+0.005) | -0.005 | -0.0050000000000001170 | -0.0049939421 | -0.0049984862 | -0.0049984861 | 4.544e-06 | yes | yes | yes |
| -D1-(j11^2/R^2+0.002) | -0.002 | -0.0020000000000001143 | -0.0019943763 | -0.0019985947 | -0.0019985946 | 4.218e-06 | yes | yes | yes |
| -D1-(j11^2/R^2+0.0005) | -5.000000e-04 | -0.0005000000000001130 | -4.94593391e-04 | -4.98648900e-04 | -4.98648832e-04 | 4.056e-06 | yes | yes | yes |
| -D1-(j11^2/R^2+5e-05) | -5.000000e-05 | -0.0000500000000001070 | -4.46585236e-05 | -4.86651749e-05 | -4.86651079e-05 | 4.007e-06 | yes | yes | yes |
| -D1-(j11^2/R^2-1e-3) | 0.001 | 0.00099999999999988832 | 0.0010051895 | 0.0010012968 | 0.0010012969 | 3.893e-06 | yes | yes | yes |
| -D0-1/rho | -1 | -0.9999932832668344514 | -0.99993801 | -0.99997947 | -0.99997947 | 4.147e-05 | yes | yes | yes |
| -D0-10/rho | -100 | -100.0 | -99.994474 | -99.998619 | -99.998619 | 0.00415 | yes | yes | yes |
| -D0-0.5/rho | -0.25 | -0.2476448238956384866 | -0.24763045 | -0.24764123 | -0.24764123 | 1.078e-05 | yes | no | yes |
| F6 nu=0.5 m=0.01 | -0.01 | -0.0100000000000000268 | -0.009996763 | -0.0099991908 | -0.0099991484 | 2.470e-06 | yes | yes | yes |
| F6 nu=0.5 m=0.001 | -0.001 | -0.0010000000000000188 | -9.97766458e-04 | -9.99441535e-04 | -9.99399098e-04 | 1.718e-06 | yes | yes | yes |
| F6 nu=0.25 m=0.01 | -0.01 | -0.0099999999999999129 | -0.0099940983 | -0.0099955982 | -0.0099604576 | 3.664e-05 | yes | yes | yes |
| F6 nu=0.25 m=0.001 | -0.001 | -0.0009999999999999188 | -9.94958182e-04 | -9.95813077e-04 | -9.60672510e-04 | 3.600e-05 | yes | yes | yes |
| F6 nu=0.1 m=0.01 | -0.01 | -0.0100000000000000235 | -0.0094830455 | -0.0094840954 | -0.0086602131 | 8.249e-04 | yes | yes | yes |
| F6 nu=0.1 m=0.001 | -0.001 | -0.0010000000000000294 | -4.83824059e-04 | -4.84289944e-04 | 3.39591283e-04 | 8.243e-04 | no | yes | yes |
| F6 nu=0.05 m=0.01 | -0.01 | -0.0099999999999999850 | -0.0079896326 | -0.0079905048 | -0.0064580346 | 0.00153 | no | no | no |
| F6 nu=0.05 m=0.001 | -0.001 | -0.0009999999999999909 | 0.0010096091 | 0.0010093057 | 0.002541774 | 0.00153 | no | no | no |
| F6 nu=0.5 m=0.005 | -0.005 | -0.0050000000000000224 | -0.0049973205 | -0.0049993301 | -0.0049992877 | 2.052e-06 | yes | yes | yes |
| F6 nu=0.5 m=0.0005 | -5.000000e-04 | -0.0005000000000000184 | -4.97822203e-04 | -4.99455464e-04 | -4.99413028e-04 | 1.676e-06 | yes | yes | yes |
| F6 nu=0.25 m=0.005 | -0.005 | -0.0049999999999999085 | -0.004994576 | -0.0049957176 | -0.004960577 | 3.628e-05 | yes | yes | yes |
| F6 nu=0.25 m=0.0005 | -5.000000e-04 | -0.0004999999999999184 | -4.95005954e-04 | -4.95825013e-04 | -4.60684449e-04 | 3.596e-05 | yes | yes | yes |
| -D1 (the free disk) | 0.229406 | 0.22940579128318583214 | 0.22937792 | 0.22939883 | 0.22939883 | 2.091e-05 | yes | yes | yes |

**C-25 (d) and S-25d.** C-25 (d) was read at one pair, δ = 0.03, ε = δ/10, fixed in the logged reading (R9) before any run: the largest move of A2's local Hessian between the half-gaps $`10^{-8}`$ and $`10^{-12}`$ was 5.20e-07 of its size, against the bar $`10^{-6}`$, and it was met. Its derived failing input gave the same number: "the failing input the plan derived does not fail: in exact second-derivative arithmetic the division form is the same function; C-25 (d) was not shown able to fail." S-25d, a supplementary check under its own name added before any control ran (its rule: if not met after three tries, C-25 is treated as not met for IH2), compared A2's local Hessian from the read's jets with an independent projector evaluation in 60 digits, at the point family of C-25 (d), at every (δ, ε) of the units and the half-gaps $`10^{-2}`$ to $`10^{-12}`$, and was met, within 5.06e-16 at every pair; its failing input (float64 central differences, fixed step $`10^{-6}`$) failed. S-25d also printed the quantity C-25 (d) reads, at each pair. At four other pairs the units use it lies above (d)'s bar: read at any of them, the test of (d) would not be met. S-25d shows that this move is the exact function's own dependence on the half-gap, not an error of the code. The pair δ = 0.003, ε = δ/30 is the one the units do not use.

| delta | eps | Used By The Units | Move Of The Exact Hessian, 1e-8 To 1e-12 / Size | Above (d)'s Bar 1e-6 |
| --- | --- | --- | --- | --- |
| 0.03 | delta / 10 | yes | 5.20e-07 | no |
| 0.03 | delta / 30 | yes | 4.21e-05 | yes |
| 0.01 | delta / 10 | yes | 1.40e-05 | yes |
| 0.01 | delta / 30 | yes | 0.0011 | yes |
| 0.003 | delta / 10 | yes | 5.20e-04 | yes |
| 0.003 | delta / 30 | no | 0.042 | yes |

| delta | eps | Largest Difference / Reference | Met | Failing Input (Finite) | Not Finite (Of 11) | Reference Moves 1e-8 To 1e-12 (Print) |
| --- | --- | --- | --- | --- | --- | --- |
| 0.03 | delta / 10 | 1.76e-16 | yes | 2.00e-08 to 0.0017 | 4 | 5.20e-07 |
| 0.03 | delta / 30 | 3.90e-16 | yes | 2.00e-08 to 0.14 | 4 | 4.21e-05 |
| 0.01 | delta / 10 | 1.46e-16 | yes | 2.00e-08 to 0.046 | 4 | 1.40e-05 |
| 0.01 | delta / 30 | 2.38e-16 | yes | 2.00e-08 to 3.7 | 4 | 0.0011 |
| 0.003 | delta / 10 | 1.17e-16 | yes | 2.00e-08 to 1.7 | 4 | 5.20e-04 |
| 0.003 | delta / 30 | 5.06e-16 | yes | 2.00e-08 to 1.4e+02 | 4 | 0.042 |

**C-25 (f), two tries.** Try 1 was not met at ν = 17/2, 21/2, 23/2: the two steps of the independent angle-sampled evaluation disagreed by more than $`10^{-6}`$. The evaluation subtracted two whole-element energies and lost digits as ν grew. The steps were treated as fixed inputs and were not changed; the fix of the evaluation's round-off was allowed as a defect of the control's own script (the plan's § X). Try 2 summed the energy differences per angle sample against the unperturbed sample, with the steps ($`5 \times 10^{-5} / \max(1, \nu)`$ and half of it), the background, the bar and the entries unchanged, and was met at every number. Its background: synthetic wound sector field: s = 0.1 + 0.02 rho, u = 0.3 tanh(rho / 0.4), e0 = 0.05 sin rho, e3 = -0.04 cos rho; A2, K = 0.5, delta = 0.2, eps = delta / 4; one element near ρ = 1.

| Number | Try 1: Steps Agree | Try 1: IH2 | Try 1 Met | Try 2: Steps Agree | Try 2: IH2 | Try 2 Met | Failing Input (Try 2) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| nu 0.5 | 1.98e-07 | 6.05e-08 | yes | 1.90e-07 | 6.57e-08 | yes | 0.0159 |
| nu 1.5 | 8.96e-08 | 3.18e-08 | yes | 8.66e-08 | 3.04e-08 | yes | 0.0159 |
| nu 2.5 | 7.46e-08 | 7.91e-08 | yes | 4.68e-08 | 3.54e-08 | yes | 0.0159 |
| nu 3.5 | 1.30e-07 | 1.40e-07 | yes | 5.80e-08 | 7.26e-08 | yes | 0.0159 |
| nu 4.5 | 1.88e-07 | 2.09e-07 | yes | 9.59e-08 | 9.78e-08 | yes | 0.0159 |
| nu 5.5 | 3.20e-07 | 3.80e-07 | yes | 1.22e-07 | 1.23e-07 | yes | 0.0158 |
| nu 6.5 | 4.46e-07 | 4.46e-07 | yes | 2.18e-07 | 2.64e-07 | yes | 0.0158 |
| nu 7.5 | 8.90e-07 | 8.90e-07 | yes | 2.00e-07 | 2.72e-07 | yes | 0.0158 |
| nu 8.5 | 1.14e-06 | 1.14e-06 | no | 2.51e-07 | 3.37e-07 | yes | 0.0158 |
| nu 9.5 | 9.48e-07 | 9.48e-07 | yes | 3.61e-07 | 3.84e-07 | yes | 0.0157 |
| nu 10.5 | 1.16e-06 | 1.16e-06 | no | 5.12e-07 | 4.31e-07 | yes | 0.0157 |
| nu 11.5 | 1.73e-06 | 1.68e-06 | no | 5.17e-07 | 6.73e-07 | yes | 0.0156 |
| n 1 | 2.06e-08 | 6.72e-09 | yes | 2.05e-08 | 7.07e-09 | yes |  |
| n 2 | 4.97e-09 | 3.91e-09 | yes | 4.76e-09 | 2.75e-09 | yes |  |
| n 3 | 7.81e-09 | 7.81e-09 | yes | 3.98e-09 | 4.61e-09 | yes |  |
| n 4 | 1.23e-08 | 1.31e-08 | yes | 4.39e-09 | 5.85e-09 | yes |  |
| n 5 | 1.43e-08 | 1.43e-08 | yes | 7.21e-09 | 9.78e-09 | yes |  |
| n 6 | 2.53e-08 | 2.53e-08 | yes | 5.54e-09 | 6.71e-09 | yes |  |
| n 7 | 2.56e-08 | 3.25e-08 | yes | 1.55e-08 | 2.00e-08 | yes |  |
| n 8 | 3.74e-08 | 3.62e-08 | yes | 1.95e-08 | 2.45e-08 | yes |  |
| n 9 | 5.65e-08 | 5.38e-08 | yes | 1.68e-08 | 2.24e-08 | yes |  |
| n 10 | 3.31e-08 | 3.95e-08 | yes | 2.70e-08 | 3.38e-08 | yes |  |
| n 11 | 4.62e-08 | 4.86e-08 | yes | 2.17e-08 | 2.67e-08 | yes |  |
| n 12 | 7.13e-08 | 6.22e-08 | yes | 2.97e-08 | 3.40e-08 | yes |  |

The parts of C-25 per try, then parts (a) (the number-0 twist block against its closed formula; the failing input, the nodal pin's term, falls outside) and (b) (the frozen block at numbers 0 to 3 against an angle-sampled assembly; without the co-rotation it falls outside). Part (c), the vacuum against the scalar radial problem, was met and its failing input (the unweighted term) failed. Part (e), the number-0 rest block against central differences of IE's gradient for $`\rho \ge 10^{-3}`$: the steps agree to 3.90e-09 and IH2 to 3.53e-09; at the first node, the failing input, 1.11e-04 and 7.38e-06.

| Try | Part | Met | Failing Input Fails | As The Plan Says |
| --- | --- | --- | --- | --- |
| try1 | a | yes | yes | yes |
| try1 | b | yes | yes | yes |
| try1 | c | yes | yes | yes |
| try1 | d | yes | no | no |
| try1 | e | yes | yes | yes |
| try1 | f | no | yes | yes |
| try2 | a | yes | yes | yes |
| try2 | b | yes | yes | yes |
| try2 | c | yes | yes | yes |
| try2 | d | yes | no | no |
| try2 | e | yes | yes | yes |
| try2 | f | yes | yes | yes |

| delta | Grid | Met | Entries Outside | Exact Zero Diagonals | Failing Input: Outside |
| --- | --- | --- | --- | --- | --- |
| 0.03 | A | yes | 0 | 68 | 675 |
| 0.03 | B | yes | 0 | 138 | 1349 |
| 0.03 | C | yes | 0 | 277 | 2698 |
| 0.03 | Bp | yes | 0 | 138 | 970 |
| 0.03 | Cp | yes | 0 | 277 | 1939 |
| 0.01 | A | yes | 0 | 91 | 652 |
| 0.01 | B | yes | 0 | 183 | 1304 |
| 0.01 | C | yes | 0 | 367 | 2608 |
| 0.01 | Bp | yes | 0 | 183 | 925 |
| 0.01 | Cp | yes | 0 | 367 | 1849 |

| Number | Difference / Largest | Without Co-Rotation | Met |
| --- | --- | --- | --- |
| 0 | 4.37e-16 | 0.0579 | yes |
| 1 | 6.55e-16 | 0.0788 | yes |
| 2 | 8.73e-16 | 0.158 | yes |
| 3 | 8.73e-16 | 0.236 | yes |

**C-27, C-28, C-23.** C-27: the whole number-0 block's count equalled the sum over its two parity blocks at every rung on the five grids; its failing input (v = u / 2 at the node where u is nearest b0 / 2) fails on 2 of the five grids (B, B') and not on A, C, C'. C-28: every synthetic record read its word, every path of the continuation's outcome table was reached, and every sentence carried the limits. C-23: the four operators of P4 read their wall words; the wall-8 value given at every wall makes the free disk read DOES NOT FOLLOW THE WALL.

## 4. The backgrounds

The 39 new solves (grids A, B′, C′ of the 13 keys) ended CONVERGED, and the 58 stored ends read were CONVERGED. Every one of the 97 backgrounds was continued; none read BOUND ACTIVE, NOT CONTINUED or NOT STATIONARY FOR THE READ. Over the 97: damped steps 0 to 1, exact steps 1 to 9, the relative energy change of the continuation from -2.642e-12 to 1.213e-15, the largest move of a profile entry from 3.256e-12 to 6.718e-07 of $`b_0`$; C-26 met on 97 of 97: (a) the field `c26.a.rel` from -2.776e-15 to 2.665e-15, (b) 0 differing counts, (c) the field `c26.c.ratio` at most 0. C-26 (b)'s failing input (the twist block counted on the end before the continuation) did not fail on 2 backgrounds, `H_EC-d0.003_gCp` (source new, 0 damped and 1 exact steps); `H_EC-d0.01_gBp` (source new, 0 damped and 1 exact steps), where the end before the continuation already gave the continued counts. The per-background table is in the summary JSON.

| Solve | End | T | T / Bound | Nodes | Iterations |
| --- | --- | --- | --- | --- | --- |
| E-A2-e10-K0.0126-d0.003_gA | CONVERGED | 1.02450305e-07 | 3.623438 | 751 | 1286 |
| E-A2-e10-K0.0126-d0.003_gBp | CONVERGED | 1.02446913e-07 | 3.623318 | 1122 | 2014 |
| E-A2-e10-K0.0126-d0.003_gCp | CONVERGED | 1.02446067e-07 | 3.623288 | 2242 | 3999 |
| E-A2-e10-K0.0126-d0.01_gA | CONVERGED | 2.00346841e-06 | 1.913171 | 751 | 866 |
| E-A2-e10-K0.0126-d0.01_gBp | CONVERGED | 2.00340938e-06 | 1.913115 | 1122 | 1480 |
| E-A2-e10-K0.0126-d0.01_gCp | CONVERGED | 2.00339466e-06 | 1.913101 | 2242 | 2826 |
| E-A2-e10-K0.0126-d0.03_gA | CONVERGED | 3.76586234e-05 | 1.331901 | 751 | 670 |
| E-A2-e10-K0.0126-d0.03_gBp | CONVERGED | 3.76576811e-05 | 1.331868 | 1122 | 1166 |
| E-A2-e10-K0.0126-d0.03_gCp | CONVERGED | 3.76574462e-05 | 1.33186 | 2242 | 2264 |
| E-A2-e10-K0.051-d0.003_gA | CONVERGED | 2.70954550e-07 | 9.583057 | 751 | 2155 |
| E-A2-e10-K0.051-d0.003_gBp | CONVERGED | 2.70945002e-07 | 9.582719 | 1122 | 3137 |
| E-A2-e10-K0.051-d0.003_gCp | CONVERGED | 2.70942621e-07 | 9.582635 | 2242 | 6461 |
| E-A2-e10-K0.051-d0.01_gA | CONVERGED | 4.29118839e-06 | 4.097783 | 751 | 1391 |
| E-A2-e10-K0.051-d0.01_gBp | CONVERGED | 4.29104458e-06 | 4.097646 | 1122 | 2221 |
| E-A2-e10-K0.051-d0.01_gCp | CONVERGED | 4.29100872e-06 | 4.097611 | 2242 | 4462 |
| E-A2-e10-K0.051-d0.03_gA | CONVERGED | 6.20057800e-05 | 2.193006 | 751 | 980 |
| E-A2-e10-K0.051-d0.03_gBp | CONVERGED | 6.20038857e-05 | 2.192939 | 1122 | 1606 |
| E-A2-e10-K0.051-d0.03_gCp | CONVERGED | 6.20034133e-05 | 2.192922 | 2242 | 3120 |
| E-A2-e30-K0.0126-d0.01_gA | CONVERGED | 2.02628965e-06 | 1.934964 | 751 | 890 |
| E-A2-e30-K0.0126-d0.01_gBp | CONVERGED | 2.02623067e-06 | 1.934908 | 1122 | 1568 |
| E-A2-e30-K0.0126-d0.01_gCp | CONVERGED | 2.02621596e-06 | 1.934894 | 2242 | 3008 |
| E-A2-e30-K0.0126-d0.03_gA | CONVERGED | 3.78762351e-05 | 1.339598 | 751 | 696 |
| E-A2-e30-K0.0126-d0.03_gBp | CONVERGED | 3.78752934e-05 | 1.339564 | 1122 | 1189 |
| E-A2-e30-K0.0126-d0.03_gCp | CONVERGED | 3.78750586e-05 | 1.339556 | 2242 | 2273 |
| E-A2-e30-K0.051-d0.01_gA | CONVERGED | 4.37655777e-06 | 4.179305 | 751 | 1491 |
| E-A2-e30-K0.051-d0.01_gBp | CONVERGED | 4.37641404e-06 | 4.179168 | 1122 | 2384 |
| E-A2-e30-K0.051-d0.01_gCp | CONVERGED | 4.37637820e-06 | 4.179133 | 2242 | 4799 |
| E-A2-e30-K0.051-d0.03_gA | CONVERGED | 6.28229879e-05 | 2.221909 | 751 | 1028 |
| E-A2-e30-K0.051-d0.03_gBp | CONVERGED | 6.28210953e-05 | 2.221842 | 1122 | 1702 |
| E-A2-e30-K0.051-d0.03_gCp | CONVERGED | 6.28206233e-05 | 2.221825 | 2242 | 3262 |
| EC-d0.003_gA | CONVERGED | 2.82750294e-08 | 1.000025 | 751 | 202 |
| EC-d0.003_gBp | CONVERGED | 2.82745074e-08 | 1.000006 | 1122 | 215 |
| EC-d0.003_gCp | CONVERGED | 2.82743773e-08 | 1.000002 | 2242 | 41 |
| EC-d0.01_gA | CONVERGED | 1.04722331e-06 | 1.000025 | 751 | 165 |
| EC-d0.01_gBp | CONVERGED | 1.04720398e-06 | 1.000006 | 1122 | 149 |
| EC-d0.01_gCp | CONVERGED | 1.04719916e-06 | 1.000002 | 2242 | 7 |
| EC-d0.03_gA | CONVERGED | 2.82750294e-05 | 1.000025 | 751 | 181 |
| EC-d0.03_gBp | CONVERGED | 2.82745074e-05 | 1.000006 | 1122 | 204 |
| EC-d0.03_gCp | CONVERGED | 2.82743773e-05 | 1.000002 | 2242 | 31 |

![The continued backgrounds on grid C at the wall 8 (solid) with the stored ends (dotted): the half-gap, the trace offset, the largest change of an entry.](../plots/m5_70_h_backgrounds.png)

## 5. The words per unit, both reads

The record: every unit NOT READ (§ 2). S-READ beside it, keys by numbers. The zero-coupling units at half-integer numbers are printed only, as the plan's § II states for a word with no known answer.

| Number | Record (Every Key) | H-1 | H-2 | H-3 | H-4 | H0-1 | H0-2 | H-5 | H-6 | H-7 | H-8 | H-9 | H-10 | H0-3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 (twist) | NOT READ | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 |
| 0 (rest) | NOT READ | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 |
| 1 | NOT READ | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -3e-06 | below -3e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -3e-06 |
| 2 | NOT READ | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -0.0003 | below -0.0003 | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -0.0003 |
| 3 | NOT READ | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -0.001 | below -0.001 | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -0.001 |
| 4 | NOT READ | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -0.001 | below -0.001 | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -0.001 |
| 5 | NOT READ | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -0.001 | below -0.001 | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -0.001 |
| 6 | NOT READ | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -0.001 | below -0.001 | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -0.001 |
| 7 | NOT READ | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -0.001 | below -0.001 | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -0.001 |
| 8 | NOT READ | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -0.003 | below -0.003 | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -0.003 |
| 9 | NOT READ | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -0.003 | below -0.003 | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -0.003 |
| 10 | NOT READ | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -0.003 | below -0.003 | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -0.003 |
| 11 | NOT READ | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -0.003 | below -0.003 | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -0.003 |
| 12 | NOT READ | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -0.003 | below -0.003 | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -0.003 |
| 1/2 | NOT READ | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | (below -1e-06, printed only) | (below -1e-06, printed only) | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | below -1e-06 | (below -1e-06, printed only) |
| 3/2 | NOT READ | NEGATIVE | NEGATIVE | NEGATIVE | NEGATIVE | (NEGATIVE, printed only) | (NEGATIVE, printed only) | NEGATIVE | NEGATIVE | NEGATIVE | NEGATIVE | NEGATIVE | NEGATIVE | (NEGATIVE, printed only) |
| 5/2 | NOT READ | NEGATIVE | NEGATIVE | NEGATIVE | NEGATIVE | (NEGATIVE, printed only) | (NEGATIVE, printed only) | NEGATIVE | NEGATIVE | NEGATIVE | NEGATIVE | NEGATIVE | NEGATIVE | (NEGATIVE, printed only) |
| 7/2 | NOT READ | NEGATIVE | NEGATIVE | NEGATIVE | NEGATIVE | (NEGATIVE, printed only) | (NEGATIVE, printed only) | NEGATIVE | NEGATIVE | NEGATIVE | NEGATIVE | NEGATIVE | NEGATIVE | (NEGATIVE, printed only) |
| 9/2 | NOT READ | NEGATIVE | NEGATIVE | NEGATIVE | NEGATIVE | (NEGATIVE, printed only) | (NEGATIVE, printed only) | NEGATIVE | NEGATIVE | NEGATIVE | NEGATIVE | NEGATIVE | NEGATIVE | (NEGATIVE, printed only) |
| 11/2 | NOT READ | NEGATIVE | NEGATIVE | NEGATIVE | NEGATIVE | (NEGATIVE, printed only) | (NEGATIVE, printed only) | NEGATIVE | NEGATIVE | NEGATIVE | NEGATIVE | NEGATIVE | NEGATIVE | (NEGATIVE, printed only) |
| 13/2 | NOT READ | NEGATIVE | NEGATIVE | NEGATIVE | NEGATIVE | (NEGATIVE, printed only) | (NEGATIVE, printed only) | NEGATIVE | NEGATIVE | NEGATIVE | NEGATIVE | NEGATIVE | NEGATIVE | (NEGATIVE, printed only) |
| 15/2 | NOT READ | NEGATIVE | NEGATIVE | NEGATIVE | NEGATIVE | (NEGATIVE, printed only) | (NEGATIVE, printed only) | NEGATIVE | NEGATIVE | NEGATIVE | NEGATIVE | NEGATIVE | NEGATIVE | (NEGATIVE, printed only) |
| 17/2 | NOT READ | NEGATIVE | NEGATIVE | NEGATIVE | NEGATIVE | (NEGATIVE, printed only) | (NEGATIVE, printed only) | NEGATIVE | NEGATIVE | NEGATIVE | NEGATIVE | NEGATIVE | NEGATIVE | (NEGATIVE, printed only) |
| 19/2 | NOT READ | NEGATIVE | NEGATIVE | NEGATIVE | NEGATIVE | (NEGATIVE, printed only) | (NEGATIVE, printed only) | NEGATIVE | NEGATIVE | NEGATIVE | NEGATIVE | NEGATIVE | NEGATIVE | (NEGATIVE, printed only) |
| 21/2 | NOT READ | NEGATIVE | NEGATIVE | NEGATIVE | NEGATIVE | (NEGATIVE, printed only) | (NEGATIVE, printed only) | NEGATIVE | NEGATIVE | NEGATIVE | NEGATIVE | NEGATIVE | NEGATIVE | (NEGATIVE, printed only) |
| 23/2 | NOT READ | NEGATIVE | NEGATIVE | NEGATIVE | NEGATIVE | (NEGATIVE, printed only) | (NEGATIVE, printed only) | NEGATIVE | NEGATIVE | NEGATIVE | NEGATIVE | NEGATIVE | NEGATIVE | (NEGATIVE, printed only) |

The NEGATIVE units of S-READ with their brackets of (27): $`c`$ real directions between the two rungs, $`c_0`$ below the lower, the most negative pair. The bracket names the lowest group only: the column N(−1e-6) gives the count below the band's lower edge on the five grids, the number of real directions with a value below $`-10^{-6}`$.

| Key | Number | Bracket | c | c0 | N(-1e-6) (A, B, C, B', C') | Note |
| --- | --- | --- | --- | --- | --- | --- |
| H-1 | 3/2 | (-1, -0.3) | 4 | 0 | 4, 4, 4, 4, 4 |  |
| H-1 | 5/2 | (-1, -0.3) | 4 | 0 | 4, 4, 4, 4, 4 |  |
| H-1 | 7/2 | (-1, -0.3) | 4 | 0 | 4, 4, 4, 4, 4 |  |
| H-1 | 9/2 | (-1, -0.3) | 4 | 0 | 4, 4, 4, 4, 4 |  |
| H-1 | 11/2 | (-1, -0.3) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-1 | 13/2 | (-1, -0.3) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-1 | 15/2 | (-1, -0.3) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-1 | 17/2 | (-1, -0.3) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-1 | 19/2 | (-1, -0.3) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-1 | 21/2 | (-1, -0.3) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-1 | 23/2 | (-1, -0.3) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-2 | 3/2 | (-10, -3) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-2 | 5/2 | (-3, -1) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-2 | 7/2 | (-3, -1) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-2 | 9/2 | (-1, -0.3) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-2 | 11/2 | (-1, -0.3) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-2 | 13/2 | (-1, -0.3) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-2 | 15/2 | (-1, -0.3) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-2 | 17/2 | (-1, -0.3) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-2 | 19/2 | (-1, -0.3) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-2 | 21/2 | (-0.3, -0.1) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-2 | 23/2 | (-0.3, -0.1) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-3 | 3/2 | (-3, -1) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-3 | 5/2 | (-3, -1) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-3 | 7/2 | (-1, -0.3) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-3 | 9/2 | (-1, -0.3) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-3 | 11/2 | (-1, -0.3) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-3 | 13/2 | (-1, -0.3) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-3 | 15/2 | (-1, -0.3) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-3 | 17/2 | (-1, -0.3) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-3 | 19/2 | (-1, -0.3) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-3 | 21/2 | (-0.3, -0.1) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-3 | 23/2 | (-0.3, -0.1) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-4 | 3/2 | (-1e+02, -30) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-4 | 5/2 | (-1e+02, -30) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-4 | 7/2 | (-30, -10) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-4 | 9/2 | (-10, -3) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-4 | 11/2 | (-3, -1) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-4 | 13/2 | (-3, -1) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-4 | 15/2 | (-1, -0.3) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-4 | 17/2 | (-1, -0.3) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-4 | 19/2 | (-1, -0.3) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-4 | 21/2 | (-1, -0.3) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-4 | 23/2 | (-0.3, -0.1) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H0-1 | 3/2 | (-0.3, -0.1) | 4 | 0 | 4, 4, 4, 4, 4 | printed only |
| H0-1 | 5/2 | (-1, -0.3) | 4 | 0 | 4, 4, 4, 4, 4 | printed only |
| H0-1 | 7/2 | (-1, -0.3) | 4 | 0 | 4, 4, 4, 4, 4 | printed only |
| H0-1 | 9/2 | (-1, -0.3) | 4 | 0 | 4, 4, 4, 4, 4 | printed only |
| H0-1 | 11/2 | (-1, -0.3) | 4 | 0 | 4, 4, 4, 4, 4 | printed only |
| H0-1 | 13/2 | (-1, -0.3) | 4 | 0 | 4, 4, 4, 4, 4 | printed only |
| H0-1 | 15/2 | (-1, -0.3) | 4 | 0 | 4, 4, 4, 4, 4 | printed only |
| H0-1 | 17/2 | (-1, -0.3) | 4 | 0 | 4, 4, 4, 4, 4 | printed only |
| H0-1 | 19/2 | (-1, -0.3) | 4 | 0 | 4, 4, 4, 4, 4 | printed only |
| H0-1 | 21/2 | (-1, -0.3) | 4 | 0 | 4, 4, 4, 4, 4 | printed only |
| H0-1 | 23/2 | (-1, -0.3) | 4 | 0 | 4, 4, 4, 4, 4 | printed only |
| H0-2 | 3/2 | (-0.3, -0.1) | 4 | 0 | 4, 4, 4, 4, 4 | printed only |
| H0-2 | 5/2 | (-1, -0.3) | 4 | 0 | 4, 4, 4, 4, 4 | printed only |
| H0-2 | 7/2 | (-1, -0.3) | 4 | 0 | 4, 4, 4, 4, 4 | printed only |
| H0-2 | 9/2 | (-1, -0.3) | 4 | 0 | 4, 4, 4, 4, 4 | printed only |
| H0-2 | 11/2 | (-1, -0.3) | 4 | 0 | 4, 4, 4, 4, 4 | printed only |
| H0-2 | 13/2 | (-1, -0.3) | 4 | 0 | 4, 4, 4, 4, 4 | printed only |
| H0-2 | 15/2 | (-1, -0.3) | 4 | 0 | 4, 4, 4, 4, 4 | printed only |
| H0-2 | 17/2 | (-1, -0.3) | 4 | 0 | 4, 4, 4, 4, 4 | printed only |
| H0-2 | 19/2 | (-1, -0.3) | 4 | 0 | 4, 4, 4, 4, 4 | printed only |
| H0-2 | 21/2 | (-1, -0.3) | 4 | 0 | 4, 4, 4, 4, 4 | printed only |
| H0-2 | 23/2 | (-1, -0.3) | 4 | 0 | 4, 4, 4, 4, 4 | printed only |
| H-5 | 3/2 | (-1, -0.3) | 4 | 0 | 4, 4, 4, 4, 4 |  |
| H-5 | 5/2 | (-1, -0.3) | 4 | 0 | 4, 4, 4, 4, 4 |  |
| H-5 | 7/2 | (-1, -0.3) | 4 | 0 | 4, 4, 4, 4, 4 |  |
| H-5 | 9/2 | (-1, -0.3) | 4 | 0 | 4, 4, 4, 4, 4 |  |
| H-5 | 11/2 | (-1, -0.3) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-5 | 13/2 | (-1, -0.3) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-5 | 15/2 | (-1, -0.3) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-5 | 17/2 | (-1, -0.3) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-5 | 19/2 | (-1, -0.3) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-5 | 21/2 | (-1, -0.3) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-5 | 23/2 | (-1, -0.3) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-6 | 3/2 | (-30, -10) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-6 | 5/2 | (-3, -1) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-6 | 7/2 | (-3, -1) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-6 | 9/2 | (-1, -0.3) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-6 | 11/2 | (-1, -0.3) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-6 | 13/2 | (-1, -0.3) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-6 | 15/2 | (-1, -0.3) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-6 | 17/2 | (-1, -0.3) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-6 | 19/2 | (-1, -0.3) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-6 | 21/2 | (-0.3, -0.1) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-6 | 23/2 | (-0.3, -0.1) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-7 | 3/2 | (-10, -3) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-7 | 5/2 | (-3, -1) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-7 | 7/2 | (-1, -0.3) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-7 | 9/2 | (-1, -0.3) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-7 | 11/2 | (-1, -0.3) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-7 | 13/2 | (-1, -0.3) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-7 | 15/2 | (-1, -0.3) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-7 | 17/2 | (-1, -0.3) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-7 | 19/2 | (-1, -0.3) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-7 | 21/2 | (-0.3, -0.1) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-7 | 23/2 | (-0.3, -0.1) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-8 | 3/2 | (-3e+02, -1e+02) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-8 | 5/2 | (-1e+02, -30) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-8 | 7/2 | (-30, -10) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-8 | 9/2 | (-10, -3) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-8 | 11/2 | (-3, -1) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-8 | 13/2 | (-3, -1) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-8 | 15/2 | (-1, -0.3) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-8 | 17/2 | (-1, -0.3) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-8 | 19/2 | (-1, -0.3) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-8 | 21/2 | (-1, -0.3) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-8 | 23/2 | (-0.3, -0.1) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-9 | 3/2 | (-1e+02, -30) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-9 | 5/2 | (-30, -10) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-9 | 7/2 | (-10, -3) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-9 | 9/2 | (-10, -3) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-9 | 11/2 | (-3, -1) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-9 | 13/2 | (-3, -1) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-9 | 15/2 | (-1, -0.3) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-9 | 17/2 | (-1, -0.3) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-9 | 19/2 | (-1, -0.3) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-9 | 21/2 | (-0.3, -0.1) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-9 | 23/2 | (-0.3, -0.1) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-10 | 3/2 | (-1e+03, -3e+02) | 4 | 0 | 8, 8, 8, 8, 8 |  |
| H-10 | 5/2 | (-1e+03, -3e+02) | 4 | 0 | 12, 12, 12, 12, 12 |  |
| H-10 | 7/2 | (-3e+02, -1e+02) | 4 | 0 | 12, 12, 12, 12, 12 |  |
| H-10 | 9/2 | (-3e+02, -1e+02) | 4 | 0 | 12, 12, 12, 12, 12 |  |
| H-10 | 11/2 | (-1e+02, -30) | 4 | 0 | 12, 12, 12, 12, 12 |  |
| H-10 | 13/2 | (-30, -10) | 4 | 0 | 12, 12, 12, 12, 12 |  |
| H-10 | 15/2 | (-10, -3) | 4 | 0 | 12, 12, 12, 12, 12 |  |
| H-10 | 17/2 | (-10, -3) | 4 | 0 | 12, 12, 12, 12, 12 |  |
| H-10 | 19/2 | (-3, -1) | 4 | 0 | 12, 12, 12, 12, 12 |  |
| H-10 | 21/2 | (-3, -1) | 4 | 0 | 12, 12, 12, 12, 12 |  |
| H-10 | 23/2 | (-1, -0.3) | 4 | 0 | 12, 12, 12, 12, 12 |  |
| H0-3 | 3/2 | (-0.3, -0.1) | 4 | 0 | 4, 4, 4, 4, 4 | printed only |
| H0-3 | 5/2 | (-1, -0.3) | 4 | 0 | 4, 4, 4, 4, 4 | printed only |
| H0-3 | 7/2 | (-1, -0.3) | 4 | 0 | 4, 4, 4, 4, 4 | printed only |
| H0-3 | 9/2 | (-1, -0.3) | 4 | 0 | 4, 4, 4, 4, 4 | printed only |
| H0-3 | 11/2 | (-1, -0.3) | 4 | 0 | 4, 4, 4, 4, 4 | printed only |
| H0-3 | 13/2 | (-1, -0.3) | 4 | 0 | 4, 4, 4, 4, 4 | printed only |
| H0-3 | 15/2 | (-1, -0.3) | 4 | 0 | 4, 4, 4, 4, 4 | printed only |
| H0-3 | 17/2 | (-1, -0.3) | 4 | 0 | 4, 4, 4, 4, 4 | printed only |
| H0-3 | 19/2 | (-1, -0.3) | 4 | 0 | 4, 4, 4, 4, 4 | printed only |
| H0-3 | 21/2 | (-1, -0.3) | 4 | 0 | 4, 4, 4, 4, 4 | printed only |
| H0-3 | 23/2 | (-1, -0.3) | 4 | 0 | 4, 4, 4, 4, 4 | printed only |

| N(-1e-6) On C | NEGATIVE Units (Printed Included) |
| --- | --- |
| 4 | 41 |
| 8 | 92 |
| 12 | 10 |

N(-1e-6) is the same on the five grids in 143 of the 143 units; the bracket's c is 4 in every one of them. The dominant entry group of the lowest and of the second-lowest vector on C, over the same units (fractions of the vector's weight):

| Lowest Vector: Group | Second: Group | Units | Lowest: Smallest Fraction | Second: Smallest Fraction |
| --- | --- | --- | --- | --- |
| a3 | a2 | 143 | 1 | 1 |

![The counts N(σ) against the rung on the five grids for four units of H-2.](../plots/m5_70_h_counts.png)

## 6. The author's readouts

S-READ throughout. In the record, readouts 1, 2 and 4 read "not read" for every unit, and every unit's wall word in readout 3 is the plan's (§ VI.3) for walls not read:

| Wall Word (Record, Section VI.3's Wording) | The Run's Files Carry | Units |
| --- | --- | --- |
| no label (walls not read: 8, 32, 128, 471) | not read (reasons.R1) | 104 |

**Readout 1, the band count (28)** per unit and grid (A, B, C, B′, C′), for the keys H-1, H-2, H-3, H-4, H0-1, H0-2; the summary holds all 13:

| Number | H-1 (A, B, C, B', C') | H-2 (A, B, C, B', C') | H-3 (A, B, C, B', C') | H-4 (A, B, C, B', C') | H0-1 (A, B, C, B', C') | H0-2 (A, B, C, B', C') |
| --- | --- | --- | --- | --- | --- | --- |
| 0 (twist) | 69, 139, 278, 139, 278 | 47, 95, 189, 95, 189 | 75, 150, 301, 150, 301 | 50, 99, 199, 100, 199 | 93, 187, 373, 187, 373 | 116, 232, 464, 232, 464 |
| 0 (rest) | 750, 1500, 3000, 1121, 2241 | 750, 1500, 3000, 1121, 2241 | 750, 1500, 3000, 1121, 2241 | 750, 1500, 3000, 1121, 2241 | 750, 1500, 3000, 1121, 2241 | 750, 1500, 3000, 1121, 2241 |
| 1 | 1636, 3274, 6552, 2516, 5034 | 1592, 3186, 6374, 2428, 4856 | 1646, 3296, 6598, 2540, 5080 | 1596, 3196, 6396, 2438, 4878 | 1682, 3372, 6746, 2614, 5228 | 1728, 3462, 6926, 2704, 5408 |
| 2 | 1636, 3274, 6552, 2516, 5034 | 1590, 3186, 6374, 2428, 4856 | 1646, 3296, 6598, 2538, 5080 | 1596, 3196, 6394, 2438, 4876 | 1682, 3370, 6744, 2612, 5226 | 1728, 3460, 6924, 2702, 5406 |
| 3 | 1636, 3274, 6552, 2516, 5034 | 1590, 3186, 6374, 2428, 4856 | 1646, 3296, 6596, 2538, 5078 | 1596, 3196, 6394, 2438, 4876 | 1682, 3370, 6744, 2612, 5226 | 1728, 3460, 6924, 2702, 5406 |
| 4 | 1636, 3274, 6552, 2516, 5034 | 1590, 3186, 6374, 2428, 4856 | 1646, 3296, 6596, 2538, 5078 | 1596, 3196, 6394, 2438, 4876 | 1682, 3370, 6744, 2612, 5226 | 1728, 3460, 6924, 2702, 5406 |
| 5 | 1636, 3274, 6550, 2516, 5032 | 1590, 3186, 6374, 2428, 4856 | 1646, 3296, 6596, 2538, 5078 | 1596, 3196, 6394, 2438, 4876 | 1682, 3370, 6744, 2612, 5226 | 1728, 3460, 6924, 2702, 5406 |
| 6 | 1636, 3274, 6550, 2516, 5032 | 1590, 3186, 6374, 2428, 4856 | 1646, 3296, 6596, 2538, 5078 | 1596, 3196, 6394, 2438, 4876 | 1682, 3370, 6744, 2614, 5226 | 1728, 3460, 6926, 2704, 5408 |
| 7 | 1634, 3274, 6550, 2516, 5032 | 1590, 3186, 6374, 2428, 4856 | 1646, 3296, 6596, 2538, 5078 | 1596, 3196, 6394, 2438, 4876 | 1682, 3370, 6742, 2612, 5224 | 1728, 3460, 6924, 2702, 5406 |
| 8 | 1634, 3274, 6550, 2516, 5032 | 1590, 3186, 6374, 2428, 4856 | 1646, 3296, 6596, 2538, 5078 | 1596, 3196, 6394, 2438, 4876 | 1682, 3370, 6742, 2612, 5224 | 1728, 3460, 6924, 2702, 5406 |
| 9 | 1634, 3274, 6550, 2516, 5032 | 1590, 3186, 6374, 2428, 4856 | 1646, 3296, 6596, 2538, 5078 | 1596, 3196, 6394, 2438, 4876 | 1682, 3370, 6744, 2612, 5224 | 1728, 3460, 6924, 2702, 5406 |
| 10 | 1634, 3274, 6550, 2516, 5032 | 1590, 3186, 6374, 2428, 4856 | 1646, 3296, 6596, 2538, 5078 | 1596, 3196, 6394, 2438, 4876 | 1682, 3370, 6744, 2612, 5226 | 1728, 3460, 6924, 2702, 5406 |
| 11 | 1634, 3274, 6550, 2516, 5032 | 1590, 3186, 6374, 2428, 4856 | 1646, 3296, 6596, 2538, 5078 | 1596, 3196, 6394, 2438, 4876 | 1682, 3370, 6744, 2612, 5226 | 1728, 3460, 6924, 2702, 5406 |
| 12 | 1634, 3274, 6550, 2516, 5032 | 1590, 3184, 6374, 2428, 4856 | 1646, 3296, 6596, 2538, 5078 | 1596, 3196, 6394, 2438, 4876 | 1682, 3368, 6744, 2614, 5226 | 1728, 3460, 6926, 2704, 5408 |
| 1/2 | 0, 0, 0, 0, 0 | 0, 0, 0, 0, 0 | 8, 8, 8, 8, 8 | 8, 8, 8, 8, 8 | 0, 0, 0, 0, 0 | 8, 8, 8, 8, 8 |
| 3/2 | 0, 0, 0, 0, 0 | 0, 0, 0, 0, 0 | 8, 8, 8, 8, 8 | 8, 8, 8, 8, 8 | 0, 0, 0, 0, 0 | 8, 8, 8, 8, 8 |
| 5/2 | 0, 0, 0, 0, 0 | 0, 0, 0, 0, 0 | 8, 8, 8, 8, 8 | 8, 8, 8, 8, 8 | 0, 0, 0, 0, 0 | 8, 8, 8, 8, 8 |
| 7/2 | 0, 0, 0, 0, 0 | 0, 0, 0, 0, 0 | 8, 8, 8, 8, 8 | 8, 8, 8, 8, 8 | 0, 0, 0, 0, 0 | 8, 8, 8, 8, 8 |
| 9/2 | 0, 0, 0, 0, 0 | 0, 0, 0, 0, 0 | 8, 8, 8, 8, 8 | 8, 8, 8, 8, 8 | 0, 0, 0, 0, 0 | 8, 8, 8, 8, 8 |
| 11/2 | 0, 0, 0, 0, 0 | 0, 0, 0, 0, 0 | 8, 8, 8, 8, 8 | 8, 8, 8, 8, 8 | 0, 0, 0, 0, 0 | 8, 8, 8, 8, 8 |
| 13/2 | 0, 0, 0, 0, 0 | 0, 0, 0, 0, 0 | 8, 8, 8, 8, 8 | 8, 8, 8, 8, 8 | 0, 0, 0, 0, 0 | 8, 8, 8, 8, 8 |
| 15/2 | 0, 0, 0, 0, 0 | 0, 0, 0, 0, 0 | 8, 8, 8, 8, 8 | 8, 8, 8, 8, 8 | 0, 0, 0, 0, 0 | 8, 8, 8, 8, 8 |
| 17/2 | 0, 0, 0, 0, 0 | 0, 0, 0, 0, 0 | 8, 8, 8, 8, 8 | 8, 8, 8, 8, 8 | 0, 0, 0, 0, 0 | 8, 8, 8, 8, 8 |
| 19/2 | 0, 0, 0, 0, 0 | 0, 0, 0, 0, 0 | 8, 8, 8, 8, 8 | 8, 8, 8, 8, 8 | 0, 0, 0, 0, 0 | 8, 8, 8, 8, 8 |
| 21/2 | 0, 0, 0, 0, 0 | 0, 0, 0, 0, 0 | 8, 8, 8, 8, 8 | 8, 8, 8, 8, 8 | 0, 0, 0, 0, 0 | 8, 8, 8, 8, 8 |
| 23/2 | 0, 0, 0, 0, 0 | 0, 0, 0, 0, 0 | 8, 8, 8, 8, 8 | 8, 8, 8, 8, 8 | 0, 0, 0, 0, 0 | 8, 8, 8, 8, 8 |

**Readout 2, the lowest values and their numbering (29).** The table shows, for the keys H-1, H-2, H-3, H-4, H0-1, H0-2, the lowest value per side on grid C: the first value below $`-10^{-6}`$ and the first above $`10^{-6}`$, with $`e`$ and the contents of its vector ($`f_{\mathrm{core}}`$ inside $`\rho_{0.9}`$, the mean radius, the largest entry group: u the gap, v the twist, s the trace, slots, m03, a2 the pair-director entries, a3 the pair-time entries). The summary holds, for all 13 keys, up to three values per side with their values on B, C and C′, and their contents on C. At the number-0 rest block the number-0 rest block's first value above the band reads "outside the ladder" on every grid at 13 of the 13 keys: no value there is bisected, and readout 4 has no entry for that block.

| Key | Number | Side | mu (C) | e | Numbered | f_core | Mean Radius | Largest Entry Group |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| H-1 | 0 (twist) | above | 1.031201e-06 | 6.91e-08 | yes | 0.00529 | 1.45 | v 1 |
| H-1 | 0 (rest) | above | outside the ladder (grids A, B, C, B', C') |  |  |  |  |  |
| H-1 | 1 | above | 1.034553e-06 | 2.68e-08 | yes | 8.363e-04 | 1.47 | v 1 |
| H-1 | 2 | above | 1.054818e-06 | 2.40e-08 | yes | 6.370e-14 | 1.47 | v 1 |
| H-1 | 3 | above | 1.067560e-06 | 2.27e-08 | yes | 1.130e-15 | 1.48 | v 1 |
| H-1 | 4 | above | 1.078039e-06 | 2.19e-08 | yes | 3.266e-18 | 1.48 | v 1 |
| H-1 | 5 | above | 1.000220e-06 | 1.08e-07 | no | 2.302e-18 | 1.49 | v 1 |
| H-1 | 6 | above | 1.007524e-06 | 1.08e-07 | no | 9.682e-19 | 1.49 | v 1 |
| H-1 | 7 | above | 1.014185e-06 | 1.09e-07 | no | 3.118e-19 | 1.49 | v 1 |
| H-1 | 8 | above | 1.020345e-06 | 1.09e-07 | no | 3.033e-20 | 1.49 | v 1 |
| H-1 | 9 | above | 1.026100e-06 | 1.10e-07 | no | 4.231e-21 | 1.49 | v 1 |
| H-1 | 10 | above | 1.031519e-06 | 1.10e-07 | no | 4.671e-22 | 1.49 | v 1 |
| H-1 | 11 | above | 1.036654e-06 | 1.10e-07 | no | 3.907e-20 | 1.49 | v 1 |
| H-1 | 12 | above | 1.041546e-06 | 1.11e-07 | no | 4.501e-20 | 1.49 | v 1 |
| H-1 | 1/2 | above | 1.084286e-06 | 6.28e-11 | yes | 0.00316 | 4.05 | a3 1 |
| H-1 | 3/2 | below | -0.546655 | 2.55e-06 | yes | 0.977 | 0.152 | a3 1 |
| H-1 | 3/2 | above | 4.301283e-06 | 6.38e-10 | yes | 1.035e-07 | 5.54 | a3 1 |
| H-1 | 5/2 | below | -0.504306 | 2.92e-06 | yes | 0.946 | 0.19 | a3 1 |
| H-1 | 5/2 | above | 4.239285e-06 | 6.44e-10 | yes | 3.560e-07 | 5.51 | a3 1 |
| H-1 | 7/2 | below | -0.46853 | 3.51e-06 | yes | 0.902 | 0.219 | a3 1 |
| H-1 | 7/2 | above | 4.090537e-06 | 7.69e-10 | yes | 1.667e-06 | 5.45 | a3 1 |
| H-1 | 9/2 | below | -0.443346 | 3.88e-06 | yes | 0.85 | 0.242 | a3 1 |
| H-1 | 9/2 | above | 3.186817e-06 | 4.76e-09 | yes | 3.057e-05 | 5.04 | a3 1 |
| H-1 | 11/2 | below | -0.422879 | 4.14e-06 | yes | 0.792 | 0.261 | a3 1 |
| H-1 | 11/2 | above | 4.377105e-06 | 6.59e-10 | yes | 5.497e-11 | 5.57 | a3 1 |
| H-1 | 13/2 | below | -0.405422 | 4.33e-06 | yes | 0.73 | 0.277 | a3 1 |
| H-1 | 13/2 | above | 4.379817e-06 | 6.60e-10 | yes | 2.864e-11 | 5.57 | a3 1 |
| H-1 | 15/2 | below | -0.3902 | 4.48e-06 | yes | 0.667 | 0.291 | a3 1 |
| H-1 | 15/2 | above | 4.382220e-06 | 6.61e-10 | yes | 1.559e-11 | 5.57 | a3 1 |
| H-1 | 17/2 | below | -0.376738 | 4.60e-06 | yes | 0.604 | 0.304 | a3 1 |
| H-1 | 17/2 | above | 4.384382e-06 | 6.62e-10 | yes | 8.794e-12 | 5.57 | a3 1 |
| H-1 | 19/2 | below | -0.364708 | 4.70e-06 | yes | 0.543 | 0.316 | a3 1 |
| H-1 | 19/2 | above | 4.386351e-06 | 6.63e-10 | yes | 5.105e-12 | 5.57 | a3 1 |
| H-1 | 21/2 | below | -0.353867 | 4.78e-06 | yes | 0.485 | 0.326 | a3 1 |
| H-1 | 21/2 | above | 4.388160e-06 | 6.63e-10 | yes | 3.036e-12 | 5.57 | a3 1 |
| H-1 | 23/2 | below | -0.344029 | 4.85e-06 | yes | 0.431 | 0.336 | a3 1 |
| H-1 | 23/2 | above | 4.389835e-06 | 6.64e-10 | yes | 1.843e-12 | 5.57 | a3 1 |
| H-2 | 0 (twist) | above | 1.009253e-06 | 1.37e-07 | no | 0.0041 | 2.49 | v 1 |
| H-2 | 0 (rest) | above | outside the ladder (grids A, B, C, B', C') |  |  |  |  |  |
| H-2 | 1 | above | 1.001414e-06 | 9.27e-08 | yes | 2.476e-05 | 2.51 | v 1 |
| H-2 | 2 | above | 1.013867e-06 | 9.30e-08 | yes | 1.784e-14 | 2.52 | v 1 |
| H-2 | 3 | above | 1.022316e-06 | 9.32e-08 | yes | 1.072e-16 | 2.52 | v 1 |
| H-2 | 4 | above | 1.029126e-06 | 9.33e-08 | yes | 1.865e-18 | 2.53 | v 1 |
| H-2 | 5 | above | 1.034944e-06 | 9.34e-08 | yes | 1.373e-18 | 2.53 | v 1 |
| H-2 | 6 | above | 1.040083e-06 | 9.36e-08 | yes | 2.243e-19 | 2.53 | v 1 |
| H-2 | 7 | above | 1.044724e-06 | 9.37e-08 | yes | 3.816e-20 | 2.53 | v 1 |
| H-2 | 8 | above | 1.048979e-06 | 9.39e-08 | yes | 5.413e-21 | 2.53 | v 1 |
| H-2 | 9 | above | 1.052925e-06 | 9.40e-08 | yes | 2.253e-19 | 2.53 | v 1 |
| H-2 | 10 | above | 1.056616e-06 | 9.42e-08 | yes | 2.021e-19 | 2.53 | v 1 |
| H-2 | 11 | above | 1.060094e-06 | 9.43e-08 | yes | 5.547e-20 | 2.53 | v 1 |
| H-2 | 12 | above | 1.063390e-06 | 6.19e-08 | yes | 1.339e-19 | 2.53 | v 1 |
| H-2 | 1/2 | above | 1.084286e-06 | 6.29e-11 | yes | 0.00449 | 4.05 | a3 1 |
| H-2 | 3/2 | below | -5.681 | 1.73e-05 | yes | 1 | 0.0615 | a3 1 |
| H-2 | 3/2 | above | 4.377947e-06 | 6.59e-10 | yes | 6.748e-09 | 5.57 | a3 1 |
| H-2 | 5/2 | below | -2.6168 | 3.05e-05 | yes | 1 | 0.0966 | a3 1 |
| H-2 | 5/2 | above | 4.388788e-06 | 6.71e-10 | yes | 8.654e-07 | 5.57 | a3 1 |
| H-2 | 7/2 | below | -1.30401 | 1.73e-05 | yes | 1 | 0.14 | a3 1 |
| H-2 | 7/2 | above | 4.396233e-06 | 6.79e-10 | yes | 6.985e-07 | 5.57 | a3 1 |
| H-2 | 9/2 | below | -0.850345 | 1.08e-05 | yes | 0.997 | 0.176 | a3 1 |
| H-2 | 9/2 | above | 4.403705e-06 | 6.87e-10 | yes | 5.274e-07 | 5.58 | a3 1 |
| H-2 | 11/2 | below | -0.631212 | 7.36e-06 | yes | 0.989 | 0.206 | a3 1 |
| H-2 | 11/2 | above | 4.410130e-06 | 6.94e-10 | yes | 3.910e-07 | 5.58 | a3 1 |
| H-2 | 13/2 | below | -0.502337 | 5.16e-06 | yes | 0.972 | 0.232 | a3 1 |
| H-2 | 13/2 | above | 4.416262e-06 | 7.01e-10 | yes | 3.038e-07 | 5.58 | a3 1 |
| H-2 | 15/2 | below | -0.417532 | 3.66e-06 | yes | 0.944 | 0.255 | a3 1 |
| H-2 | 15/2 | above | 4.422283e-06 | 7.08e-10 | yes | 2.632e-07 | 5.58 | a3 1 |
| H-2 | 17/2 | below | -0.357539 | 2.58e-06 | yes | 0.907 | 0.276 | a3 1 |
| H-2 | 17/2 | above | 4.428225e-06 | 7.14e-10 | yes | 2.606e-07 | 5.59 | a3 1 |
| H-2 | 19/2 | below | -0.31289 | 1.77e-06 | yes | 0.86 | 0.295 | a3 1 |
| H-2 | 19/2 | above | 4.434085e-06 | 7.21e-10 | yes | 2.853e-07 | 5.59 | a3 1 |
| H-2 | 21/2 | below | -0.278388 | 1.15e-06 | yes | 0.807 | 0.313 | a3 1 |
| H-2 | 21/2 | above | 4.439855e-06 | 7.28e-10 | yes | 3.268e-07 | 5.59 | a3 1 |
| H-2 | 23/2 | below | -0.250943 | 6.65e-07 | yes | 0.749 | 0.329 | a3 1 |
| H-2 | 23/2 | above | 4.445527e-06 | 7.34e-10 | yes | 3.759e-07 | 5.59 | a3 1 |
| H-3 | 0 (twist) | above | 1.063710e-06 | 1.30e-08 | yes | 0.00443 | 1.26 | v 1 |
| H-3 | 0 (rest) | above | outside the ladder (grids A, B, C, B', C') |  |  |  |  |  |
| H-3 | 1 | above | 1.059005e-06 | 5.38e-08 | yes | 5.932e-05 | 1.28 | v 1 |
| H-3 | 2 | above | 1.073606e-06 | 5.62e-08 | yes | 2.305e-14 | 1.28 | v 1 |
| H-3 | 3 | above | 1.006899e-06 | 1.98e-08 | yes | 1.637e-16 | 1.29 | v 1 |
| H-3 | 4 | above | 1.014136e-06 | 1.93e-08 | yes | 9.413e-19 | 1.29 | v 1 |
| H-3 | 5 | above | 1.020338e-06 | 1.88e-08 | yes | 1.440e-18 | 1.29 | v 1 |
| H-3 | 6 | above | 1.025832e-06 | 1.85e-08 | yes | 2.960e-19 | 1.29 | v 1 |
| H-3 | 7 | above | 1.030802e-06 | 1.82e-08 | yes | 5.220e-20 | 1.29 | v 1 |
| H-3 | 8 | above | 1.035367e-06 | 1.79e-08 | yes | 1.149e-19 | 1.29 | v 1 |
| H-3 | 9 | above | 1.039606e-06 | 1.77e-08 | yes | 1.270e-19 | 1.29 | v 1 |
| H-3 | 10 | above | 1.043578e-06 | 1.75e-08 | yes | 7.448e-20 | 1.29 | v 1 |
| H-3 | 11 | above | 1.047324e-06 | 1.73e-08 | yes | 9.167e-20 | 1.29 | v 1 |
| H-3 | 12 | above | 1.050877e-06 | 1.72e-08 | yes | 1.415e-19 | 1.29 | v 1 |
| H-3 | 1/2 | above | 1.084199e-06 | 3.26e-10 | yes | 0.00135 | 5.12 | a3 0.997 |
| H-3 | 3/2 | below | -2.97101 | 7.26e-06 | yes | 1 | 0.0449 | a3 1 |
| H-3 | 3/2 | above | 1.932481e-06 | 9.94e-10 | yes | 6.792e-10 | 5.43 | a3 1 |
| H-3 | 5/2 | below | -1.50389 | 1.31e-05 | yes | 1 | 0.0692 | a3 1 |
| H-3 | 5/2 | above | 1.934085e-06 | 9.96e-10 | yes | 2.362e-10 | 5.43 | a3 1 |
| H-3 | 7/2 | below | -0.901819 | 7.70e-06 | yes | 0.997 | 0.0938 | a3 1 |
| H-3 | 7/2 | above | 1.935331e-06 | 9.98e-10 | yes | 9.768e-11 | 5.43 | a3 1 |
| H-3 | 9/2 | below | -0.663886 | 4.97e-06 | yes | 0.986 | 0.113 | a3 1 |
| H-3 | 9/2 | above | 1.936362e-06 | 9.99e-10 | yes | 4.493e-11 | 5.43 | a3 1 |
| H-3 | 11/2 | below | -0.534933 | 3.34e-06 | yes | 0.964 | 0.129 | a3 1 |
| H-3 | 11/2 | above | 1.937247e-06 | 1.00e-09 | yes | 2.225e-11 | 5.43 | a3 1 |
| H-3 | 13/2 | below | -0.452288 | 2.23e-06 | yes | 0.932 | 0.142 | a3 1 |
| H-3 | 13/2 | above | 1.938026e-06 | 1.00e-09 | yes | 1.164e-11 | 5.43 | a3 1 |
| H-3 | 15/2 | below | -0.394108 | 1.41e-06 | yes | 0.89 | 0.154 | a3 1 |
| H-3 | 15/2 | above | 1.938725e-06 | 1.00e-09 | yes | 6.348e-12 | 5.43 | a3 1 |
| H-3 | 17/2 | below | -0.35062 | 7.90e-07 | yes | 0.84 | 0.165 | a3 1 |
| H-3 | 17/2 | above | 1.939359e-06 | 1.00e-09 | yes | 3.582e-12 | 5.43 | a3 1 |
| H-3 | 19/2 | below | -0.316729 | 2.96e-07 | yes | 0.784 | 0.175 | a3 1 |
| H-3 | 19/2 | above | 1.939942e-06 | 1.00e-09 | yes | 2.079e-12 | 5.43 | a3 1 |
| H-3 | 21/2 | below | -0.289492 | 1.02e-07 | yes | 0.724 | 0.184 | a3 1 |
| H-3 | 21/2 | above | 1.940481e-06 | 1.00e-09 | yes | 1.235e-12 | 5.43 | a3 1 |
| H-3 | 23/2 | below | -0.267076 | 4.28e-07 | yes | 0.663 | 0.192 | a3 1 |
| H-3 | 23/2 | above | 1.940983e-06 | 1.00e-09 | yes | 7.490e-13 | 5.43 | a3 1 |
| H-4 | 0 (twist) | above | 1.014931e-06 | 1.15e-08 | yes | 0.00351 | 2.34 | v 1 |
| H-4 | 0 (rest) | above | outside the ladder (grids A, B, C, B', C') |  |  |  |  |  |
| H-4 | 1 | above | 1.065745e-06 | 1.61e-08 | yes | 1.416e-06 | 2.34 | v 1 |
| H-4 | 2 | above | 1.006247e-06 | 8.61e-08 | yes | 1.196e-14 | 2.36 | v 1 |
| H-4 | 3 | above | 1.012646e-06 | 8.65e-08 | yes | 9.781e-18 | 2.37 | v 1 |
| H-4 | 4 | above | 1.017712e-06 | 8.68e-08 | yes | 6.983e-18 | 2.37 | v 1 |
| H-4 | 5 | above | 1.021986e-06 | 8.69e-08 | yes | 1.565e-18 | 2.37 | v 1 |
| H-4 | 6 | above | 1.025726e-06 | 8.71e-08 | yes | 1.875e-19 | 2.37 | v 1 |
| H-4 | 7 | above | 1.029078e-06 | 8.72e-08 | yes | 1.436e-20 | 2.37 | v 1 |
| H-4 | 8 | above | 1.032132e-06 | 8.73e-08 | yes | 2.063e-20 | 2.37 | v 1 |
| H-4 | 9 | above | 1.034949e-06 | 8.74e-08 | yes | 6.191e-20 | 2.37 | v 1 |
| H-4 | 10 | above | 1.037572e-06 | 8.75e-08 | yes | 1.169e-20 | 2.37 | v 1 |
| H-4 | 11 | above | 1.040033e-06 | 8.76e-08 | yes | 1.008e-21 | 2.38 | v 1 |
| H-4 | 12 | above | 1.042356e-06 | 8.77e-08 | yes | 2.414e-20 | 2.38 | v 1 |
| H-4 | 1/2 | above | 1.084197e-06 | 3.26e-10 | yes | 0.00239 | 5.12 | a3 0.818 |
| H-4 | 3/2 | below | -67.5819 | 3.52e-04 | yes | 1 | 0.0158 | a3 1 |
| H-4 | 3/2 | above | 1.922777e-06 | 9.83e-10 | yes | 1.278e-07 | 5.42 | a3 1 |
| H-4 | 5/2 | below | -37.5049 | 5.27e-04 | yes | 1 | 0.0221 | a3 1 |
| H-4 | 5/2 | above | 1.880875e-06 | 9.39e-10 | yes | 3.759e-07 | 5.37 | a3 1 |
| H-4 | 7/2 | below | -12.6755 | 2.94e-04 | yes | 1 | 0.0355 | a3 1 |
| H-4 | 7/2 | above | 1.824322e-06 | 9.07e-10 | yes | 1.142e-06 | 5.31 | a3 1 |
| H-4 | 9/2 | below | -5.07401 | 1.41e-04 | yes | 1 | 0.052 | a3 1 |
| H-4 | 9/2 | above | 1.806067e-06 | 9.13e-10 | yes | 1.875e-06 | 5.3 | a3 1 |
| H-4 | 11/2 | below | -2.50829 | 7.57e-05 | yes | 1 | 0.0691 | a3 1 |
| H-4 | 11/2 | above | 1.813337e-06 | 9.23e-10 | yes | 2.571e-06 | 5.3 | a3 1 |
| H-4 | 13/2 | below | -1.4262 | 4.38e-05 | yes | 1 | 0.0864 | a3 1 |
| H-4 | 13/2 | above | 1.828545e-06 | 9.32e-10 | yes | 2.607e-06 | 5.32 | a3 1 |
| H-4 | 15/2 | below | -0.894883 | 2.68e-05 | yes | 1 | 0.104 | a3 1 |
| H-4 | 15/2 | above | 1.843770e-06 | 9.40e-10 | yes | 2.178e-06 | 5.34 | a3 1 |
| H-4 | 17/2 | below | -0.604854 | 1.72e-05 | yes | 1 | 0.121 | a3 1 |
| H-4 | 17/2 | above | 1.856816e-06 | 9.48e-10 | yes | 1.629e-06 | 5.35 | a3 1 |
| H-4 | 19/2 | below | -0.433297 | 1.14e-05 | yes | 0.998 | 0.137 | a3 1 |
| H-4 | 19/2 | above | 1.867620e-06 | 9.55e-10 | yes | 1.142e-06 | 5.36 | a3 1 |
| H-4 | 21/2 | below | -0.325116 | 7.80e-06 | yes | 0.992 | 0.153 | a3 1 |
| H-4 | 21/2 | above | 1.876605e-06 | 9.62e-10 | yes | 7.776e-07 | 5.37 | a3 1 |
| H-4 | 23/2 | below | -0.253238 | 5.46e-06 | yes | 0.98 | 0.168 | a3 1 |
| H-4 | 23/2 | above | 1.884198e-06 | 9.69e-10 | yes | 5.363e-07 | 5.38 | a3 1 |
| H0-1 | 0 (twist) | above | 1.024576e-06 | 2.82e-07 | no | 0.00958 | 0.812 | v 1 |
| H0-1 | 0 (rest) | above | outside the ladder (grids A, B, C, B', C') |  |  |  |  |  |
| H0-1 | 1 | above | 1.134299e-06 | 1.25e-07 | no | 0.0257 | 0.796 | v 0.995 |
| H0-1 | 2 | below | -1.118340e-05 | 3.41e-05 | no | 0.91 | 0.14 | u 0.704 |
| H0-1 | 2 | above | 1.111136e-06 | 9.86e-08 | yes | 0.00109 | 0.808 | v 0.999 |
| H0-1 | 3 | below | -2.010565e-05 | 6.08e-05 | no | 0.878 | 0.151 | u 0.707 |
| H0-1 | 3 | above | 1.121682e-06 | 9.93e-08 | yes | 0.00116 | 0.808 | v 0.999 |
| H0-1 | 4 | below | -2.862718e-05 | 8.66e-05 | no | 0.863 | 0.17 | u 0.552 |
| H0-1 | 4 | above | 1.129639e-06 | 9.57e-08 | yes | 3.299e-04 | 0.812 | v 1 |
| H0-1 | 5 | below | -3.920702e-05 | 1.18e-04 | no | 0.838 | 0.196 | u 0.507 |
| H0-1 | 5 | above | 1.105029e-06 | 1.05e-07 | yes | 0.00514 | 0.808 | v 0.995 |
| H0-1 | 6 | below | -4.982395e-05 | 1.50e-04 | no | 0.8 | 0.211 | u 0.532 |
| H0-1 | 6 | above | 1.034032e-06 | 2.63e-07 | no | 0.00479 | 0.819 | v 0.995 |
| H0-1 | 7 | below | -5.995640e-05 | 1.80e-04 | no | 0.758 | 0.222 | u 0.553 |
| H0-1 | 7 | above | 1.017081e-06 | 2.43e-07 | no | 0.0014 | 0.822 | v 0.999 |
| H0-1 | 8 | below | -6.967914e-05 | 2.09e-04 | no | 0.713 | 0.232 | u 0.566 |
| H0-1 | 8 | above | 1.007943e-06 | 2.40e-07 | no | 7.377e-04 | 0.821 | v 0.999 |
| H0-1 | 9 | below | -7.912500e-05 | 2.38e-04 | no | 0.665 | 0.242 | u 0.572 |
| H0-1 | 9 | above | 1.142006e-06 | 2.30e-07 | no | 8.692e-04 | 0.815 | v 0.999 |
| H0-1 | 10 | below | -8.841429e-05 | 2.66e-04 | no | 0.614 | 0.252 | u 0.572 |
| H0-1 | 10 | above | 1.120216e-06 | 8.82e-08 | yes | 0.00141 | 0.815 | v 0.999 |
| H0-1 | 11 | below | -9.764291e-05 | 2.93e-04 | no | 0.563 | 0.261 | u 0.569 |
| H0-1 | 11 | above | 1.088905e-06 | 1.68e-08 | yes | 0.0019 | 0.819 | v 0.998 |
| H0-1 | 12 | below | -1.068778e-04 | 3.21e-04 | no | 0.512 | 0.269 | u 0.563 |
| H0-1 | 12 | above | 1.062684e-06 | 6.84e-08 | yes | 0.0014 | 0.824 | v 0.999 |
| H0-1 | 1/2 | above | 1.084286e-06 | 6.28e-11 | yes | 0.00263 | 4.05 | a3 1 |
| H0-1 | 3/2 | below | -0.222216 | 4.49e-06 | yes | 0.782 | 0.221 | a3 1 |
| H0-1 | 3/2 | above | 4.343160e-06 | 6.48e-10 | yes | 4.452e-08 | 5.55 | a3 1 |
| H0-1 | 5/2 | below | -0.319992 | 7.16e-06 | yes | 0.757 | 0.236 | a3 1 |
| H0-1 | 5/2 | above | 4.334645e-06 | 6.48e-10 | yes | 5.607e-08 | 5.55 | a3 1 |
| H0-1 | 7/2 | below | -0.367338 | 8.94e-06 | yes | 0.699 | 0.254 | a3 1 |
| H0-1 | 7/2 | above | 4.327228e-06 | 6.49e-10 | yes | 8.049e-08 | 5.55 | a3 1 |
| H0-1 | 9/2 | below | -0.395053 | 1.02e-05 | yes | 0.634 | 0.27 | a3 1 |
| H0-1 | 9/2 | above | 4.319969e-06 | 6.53e-10 | yes | 1.113e-07 | 5.55 | a3 1 |
| H0-1 | 11/2 | below | -0.413215 | 1.12e-05 | yes | 0.568 | 0.283 | a3 1 |
| H0-1 | 11/2 | above | 4.312715e-06 | 6.60e-10 | yes | 1.456e-07 | 5.54 | a3 1 |
| H0-1 | 13/2 | below | -0.426027 | 1.19e-05 | yes | 0.504 | 0.295 | a3 1 |
| H0-1 | 13/2 | above | 4.305432e-06 | 6.69e-10 | yes | 1.811e-07 | 5.54 | a3 1 |
| H0-1 | 15/2 | below | -0.435547 | 1.25e-05 | yes | 0.444 | 0.305 | a3 1 |
| H0-1 | 15/2 | above | 4.298114e-06 | 6.83e-10 | yes | 2.155e-07 | 5.54 | a3 1 |
| H0-1 | 17/2 | below | -0.442898 | 1.29e-05 | yes | 0.388 | 0.314 | a3 1 |
| H0-1 | 17/2 | above | 4.290765e-06 | 7.00e-10 | yes | 2.470e-07 | 5.53 | a3 1 |
| H0-1 | 19/2 | below | -0.448745 | 1.32e-05 | yes | 0.338 | 0.322 | a3 1 |
| H0-1 | 19/2 | above | 4.283389e-06 | 7.21e-10 | yes | 2.742e-07 | 5.53 | a3 1 |
| H0-1 | 21/2 | below | -0.453507 | 1.35e-05 | yes | 0.293 | 0.329 | a3 1 |
| H0-1 | 21/2 | above | 4.275991e-06 | 7.47e-10 | yes | 2.964e-07 | 5.53 | a3 1 |
| H0-1 | 23/2 | below | -0.457459 | 1.36e-05 | yes | 0.253 | 0.335 | a3 1 |
| H0-1 | 23/2 | above | 4.268576e-06 | 7.78e-10 | yes | 3.131e-07 | 5.53 | a3 1 |
| H0-2 | 0 (twist) | above | 1.092010e-06 | 1.31e-07 | no | 0.00989 | 0.467 | v 1 |
| H0-2 | 0 (rest) | above | outside the ladder (grids A, B, C, B', C') |  |  |  |  |  |
| H0-2 | 1 | above | 1.058334e-06 | 1.21e-07 | no | 0.024 | 0.462 | v 0.995 |
| H0-2 | 2 | below | -1.114038e-05 | 3.40e-05 | no | 0.909 | 0.0808 | u 0.702 |
| H0-2 | 2 | above | 1.035847e-06 | 9.77e-08 | yes | 9.776e-04 | 0.468 | v 0.999 |
| H0-2 | 3 | below | -2.006074e-05 | 6.07e-05 | no | 0.876 | 0.0873 | u 0.707 |
| H0-2 | 3 | above | 1.045667e-06 | 9.77e-08 | yes | 9.880e-04 | 0.468 | v 0.999 |
| H0-2 | 4 | below | -2.856623e-05 | 8.65e-05 | no | 0.859 | 0.0981 | u 0.552 |
| H0-2 | 4 | above | 1.052490e-06 | 9.49e-08 | yes | 2.938e-04 | 0.47 | v 1 |
| H0-2 | 5 | below | -3.915023e-05 | 1.18e-04 | no | 0.835 | 0.113 | u 0.506 |
| H0-2 | 5 | above | 1.030694e-06 | 1.05e-07 | no | 0.0045 | 0.468 | v 0.996 |
| H0-2 | 6 | below | -4.977922e-05 | 1.50e-04 | no | 0.796 | 0.122 | u 0.531 |
| H0-2 | 6 | above | 1.104355e-06 | 1.13e-07 | no | 0.00521 | 0.471 | v 0.995 |
| H0-2 | 7 | below | -5.992340e-05 | 1.80e-04 | no | 0.753 | 0.128 | u 0.553 |
| H0-2 | 7 | above | 1.085662e-06 | 9.48e-08 | yes | 0.00155 | 0.473 | v 0.998 |
| H0-2 | 8 | below | -6.965662e-05 | 2.09e-04 | no | 0.708 | 0.134 | u 0.565 |
| H0-2 | 8 | above | 1.075632e-06 | 9.34e-08 | yes | 8.182e-04 | 0.473 | v 0.999 |
| H0-2 | 9 | below | -7.911119e-05 | 2.38e-04 | no | 0.66 | 0.14 | u 0.571 |
| H0-2 | 9 | above | 1.063371e-06 | 9.42e-08 | yes | 7.915e-04 | 0.472 | v 0.999 |
| H0-2 | 10 | below | -8.840715e-05 | 2.66e-04 | no | 0.609 | 0.145 | u 0.572 |
| H0-2 | 10 | above | 1.043100e-06 | 9.03e-08 | yes | 0.00133 | 0.472 | v 0.999 |
| H0-2 | 11 | below | -9.764022e-05 | 2.93e-04 | no | 0.557 | 0.15 | u 0.569 |
| H0-2 | 11 | above | 1.012913e-06 | 2.52e-08 | yes | 0.00184 | 0.474 | v 0.998 |
| H0-2 | 12 | below | -1.068774e-04 | 3.21e-04 | no | 0.506 | 0.155 | u 0.563 |
| H0-2 | 12 | above | 1.135317e-06 | 1.07e-07 | yes | 0.00148 | 0.474 | v 0.998 |
| H0-2 | 1/2 | above | 1.084199e-06 | 3.26e-10 | yes | 8.730e-04 | 5.12 | a3 0.982 |
| H0-2 | 3/2 | below | -0.22222 | 4.49e-06 | yes | 0.779 | 0.128 | a3 1 |
| H0-2 | 3/2 | above | 1.928238e-06 | 9.89e-10 | yes | 6.583e-09 | 5.42 | a3 1 |
| H0-2 | 5/2 | below | -0.319997 | 7.16e-06 | yes | 0.754 | 0.136 | a3 1 |
| H0-2 | 5/2 | above | 1.926977e-06 | 9.88e-10 | yes | 8.308e-09 | 5.42 | a3 1 |
| H0-2 | 7/2 | below | -0.367343 | 8.94e-06 | yes | 0.696 | 0.147 | a3 1 |
| H0-2 | 7/2 | above | 1.925877e-06 | 9.87e-10 | yes | 1.194e-08 | 5.42 | a3 1 |
| H0-2 | 9/2 | below | -0.395058 | 1.02e-05 | yes | 0.63 | 0.156 | a3 1 |
| H0-2 | 9/2 | above | 1.924798e-06 | 9.87e-10 | yes | 1.652e-08 | 5.42 | a3 1 |
| H0-2 | 11/2 | below | -0.413219 | 1.12e-05 | yes | 0.563 | 0.163 | a3 1 |
| H0-2 | 11/2 | above | 1.923719e-06 | 9.87e-10 | yes | 2.163e-08 | 5.42 | a3 1 |
| H0-2 | 13/2 | below | -0.426031 | 1.19e-05 | yes | 0.499 | 0.17 | a3 1 |
| H0-2 | 13/2 | above | 1.922633e-06 | 9.87e-10 | yes | 2.690e-08 | 5.42 | a3 1 |
| H0-2 | 15/2 | below | -0.435551 | 1.25e-05 | yes | 0.439 | 0.176 | a3 1 |
| H0-2 | 15/2 | above | 1.921540e-06 | 9.88e-10 | yes | 3.200e-08 | 5.42 | a3 1 |
| H0-2 | 17/2 | below | -0.442902 | 1.29e-05 | yes | 0.383 | 0.181 | a3 1 |
| H0-2 | 17/2 | above | 1.920440e-06 | 9.90e-10 | yes | 3.668e-08 | 5.41 | a3 1 |
| H0-2 | 19/2 | below | -0.448749 | 1.32e-05 | yes | 0.333 | 0.186 | a3 1 |
| H0-2 | 19/2 | above | 1.919334e-06 | 9.92e-10 | yes | 4.073e-08 | 5.41 | a3 1 |
| H0-2 | 21/2 | below | -0.45351 | 1.35e-05 | yes | 0.288 | 0.19 | a3 1 |
| H0-2 | 21/2 | above | 1.918223e-06 | 9.95e-10 | yes | 4.401e-08 | 5.41 | a3 1 |
| H0-2 | 23/2 | below | -0.457462 | 1.36e-05 | yes | 0.248 | 0.194 | a3 1 |
| H0-2 | 23/2 | above | 1.917107e-06 | 9.98e-10 | yes | 4.648e-08 | 5.41 | a3 1 |

The lowest value below $`-10^{-6}`$ at the half-integer numbers on grid C, every key (blank: none below $`-10^{-6}`$; the zero-coupling rows are printed only):

| Key | 1/2 | 3/2 | 5/2 | 7/2 | 9/2 | 11/2 | 13/2 | 15/2 | 17/2 | 19/2 | 21/2 | 23/2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| H-1 |  | -0.5467 | -0.5043 | -0.4685 | -0.4433 | -0.4229 | -0.4054 | -0.3902 | -0.3767 | -0.3647 | -0.3539 | -0.344 |
| H-2 |  | -5.681 | -2.617 | -1.304 | -0.8503 | -0.6312 | -0.5023 | -0.4175 | -0.3575 | -0.3129 | -0.2784 | -0.2509 |
| H-3 |  | -2.971 | -1.504 | -0.9018 | -0.6639 | -0.5349 | -0.4523 | -0.3941 | -0.3506 | -0.3167 | -0.2895 | -0.2671 |
| H-4 |  | -67.58 | -37.5 | -12.68 | -5.074 | -2.508 | -1.426 | -0.8949 | -0.6049 | -0.4333 | -0.3251 | -0.2532 |
| H0-1 |  | -0.2222 | -0.32 | -0.3673 | -0.3951 | -0.4132 | -0.426 | -0.4355 | -0.4429 | -0.4487 | -0.4535 | -0.4575 |
| H0-2 |  | -0.2222 | -0.32 | -0.3673 | -0.3951 | -0.4132 | -0.426 | -0.4356 | -0.4429 | -0.4487 | -0.4535 | -0.4575 |
| H-5 |  | -0.5787 | -0.5014 | -0.4676 | -0.4429 | -0.4226 | -0.4052 | -0.39 | -0.3766 | -0.3646 | -0.3537 | -0.3439 |
| H-6 |  | -10.02 | -2.551 | -1.278 | -0.8427 | -0.6277 | -0.5002 | -0.4161 | -0.3565 | -0.3121 | -0.2777 | -0.2504 |
| H-7 |  | -4.463 | -1.47 | -0.891 | -0.6603 | -0.5331 | -0.4511 | -0.3932 | -0.3499 | -0.3162 | -0.289 | -0.2667 |
| H-8 |  | -195.8 | -40.4 | -11.67 | -4.838 | -2.437 | -1.397 | -0.8804 | -0.5967 | -0.4282 | -0.3218 | -0.2509 |
| H-9 |  | -43.93 | -22.89 | -7.825 | -3.347 | -1.774 | -1.077 | -0.7175 | -0.5113 | -0.3837 | -0.2997 | -0.2417 |
| H-10 |  | -877.7 | -684.8 | -279.4 | -100.2 | -39.84 | -17.67 | -8.468 | -4.307 | -2.306 | -1.296 | -0.7627 |
| H0-3 |  | -0.2222 | -0.32 | -0.3673 | -0.3951 | -0.4132 | -0.426 | -0.4356 | -0.4429 | -0.4487 | -0.4535 | -0.4575 |

![The lowest value below -1e-6 at the half-integer numbers on grid C, supplementary read.](../plots/m5_70_h_lowest.png)

The lowest value at selected integer numbers on grid C ("above": none below $`-10^{-6}`$, the first value above $`10^{-6}`$ printed):

| Key | 0 (twist) | 1 | 2 | 6 | 12 |
| --- | --- | --- | --- | --- | --- |
| H-1 | above: 1.03120e-06 | above: 1.03455e-06 | above: 1.05482e-06 | above: 1.00752e-06 | above: 1.04155e-06 |
| H-2 | above: 1.00925e-06 | above: 1.00141e-06 | above: 1.01387e-06 | above: 1.04008e-06 | above: 1.06339e-06 |
| H-3 | above: 1.06371e-06 | above: 1.05901e-06 | above: 1.07361e-06 | above: 1.02583e-06 | above: 1.05088e-06 |
| H-4 | above: 1.01493e-06 | above: 1.06574e-06 | above: 1.00625e-06 | above: 1.02573e-06 | above: 1.04236e-06 |
| H0-1 | above: 1.02458e-06 | above: 1.13430e-06 | -1.1183e-05 | -4.9824e-05 | -1.0688e-04 |
| H0-2 | above: 1.09201e-06 | above: 1.05833e-06 | -1.1140e-05 | -4.9779e-05 | -1.0688e-04 |
| H-5 | above: 1.03192e-06 | above: 1.03608e-06 | above: 1.05557e-06 | above: 1.00825e-06 | above: 1.04230e-06 |
| H-6 | above: 1.01059e-06 | above: 1.00296e-06 | above: 1.01522e-06 | above: 1.04148e-06 | above: 1.06482e-06 |
| H-7 | above: 1.06493e-06 | above: 1.06055e-06 | above: 1.07486e-06 | above: 1.02703e-06 | above: 1.05212e-06 |
| H-8 | above: 1.01706e-06 | above: 1.06806e-06 | above: 1.00837e-06 | above: 1.02789e-06 | above: 1.04457e-06 |
| H-9 | above: 1.02633e-06 | above: 1.00995e-06 | above: 1.01999e-06 | above: 1.04081e-06 | above: 1.05871e-06 |
| H-10 | above: 1.04967e-06 | above: 1.02007e-06 | above: 1.02776e-06 | above: 1.04293e-06 | above: 1.05526e-06 |
| H0-3 | above: 1.06175e-06 | above: 1.02949e-06 | -1.1090e-05 | -4.9726e-05 | -1.0688e-04 |

At zero coupling, number 6, the values below the band were found three times on A and B and twice on C, B′ and C′, and the third is flagged in the summary:

| Key (Zero Coupling, Number 6) | Below The Band: A | B | C | B' | C' | Flag |
| --- | --- | --- | --- | --- | --- | --- |
| H0-1 | 3 | 3 | 2 | 2 | 2 | a value missing on B, C or C' |
| H0-2 | 3 | 3 | 2 | 2 | 2 | a value missing on B, C or C' |
| H0-3 | 3 | 3 | 2 | 2 | 2 | a value missing on B, C or C' |

The contents of the lowest and the second-lowest vectors at ν = 3/2 and 23/2 (the two largest entry groups each), and the radius where the half-gap reaches $`0.9 \ b_0`$:

| Key | nu | Lowest: f_core | Lowest: Mean Radius | Lowest: Groups | Second: f_core | Second: Mean Radius | Second: Groups |
| --- | --- | --- | --- | --- | --- | --- | --- |
| H-1 | 3/2 | 0.977 | 0.152 | a3 1, a2 8.777e-13 | 0.977 | 0.152 | a2 1, a3 1.328e-12 |
| H-1 | 23/2 | 0.431 | 0.336 | a3 1, a2 8.885e-12 | 0.431 | 0.336 | a2 1, a3 8.125e-12 |
| H-2 | 3/2 | 1 | 0.0615 | a3 1, a2 1.934e-13 | 1 | 0.0615 | a2 1, a3 3.373e-10 |
| H-2 | 23/2 | 0.749 | 0.329 | a3 1, a2 6.209e-11 | 0.749 | 0.329 | a2 1, a3 8.282e-12 |
| H-3 | 3/2 | 1 | 0.0449 | a3 1, a2 2.329e-10 | 1 | 0.0449 | a2 1, a3 1.125e-09 |
| H-3 | 23/2 | 0.663 | 0.192 | a3 1, a2 1.507e-10 | 0.663 | 0.192 | a2 1, a3 7.190e-10 |
| H-4 | 3/2 | 1 | 0.0158 | a3 1, a2 7.463e-09 | 1 | 0.0158 | a2 1, a3 2.841e-08 |
| H-4 | 23/2 | 0.98 | 0.168 | a3 1, a2 1.703e-09 | 0.98 | 0.168 | a2 1, a3 5.108e-10 |
| H0-1 | 3/2 | 0.782 | 0.221 | a3 1, a2 8.292e-12 | 0.782 | 0.221 | a2 1, a3 6.489e-13 |
| H0-1 | 23/2 | 0.253 | 0.335 | a3 1, a2 6.849e-11 | 0.253 | 0.335 | a2 1, a3 6.797e-13 |
| H0-2 | 3/2 | 0.779 | 0.128 | a3 1, a2 1.693e-10 | 0.779 | 0.128 | a2 1, a3 2.446e-10 |
| H0-2 | 23/2 | 0.248 | 0.194 | a3 1, a2 7.420e-11 | 0.248 | 0.194 | a2 1, a3 9.618e-10 |
| H-5 | 3/2 | 0.98 | 0.148 | a3 1, a2 5.575e-12 | 0.98 | 0.148 | a2 1, a3 1.876e-13 |
| H-5 | 23/2 | 0.43 | 0.336 | a3 1, a2 4.489e-11 | 0.43 | 0.336 | a2 1, a3 1.930e-11 |
| H-6 | 3/2 | 1 | 0.048 | a3 1, a2 1.120e-11 | 1 | 0.048 | a2 1, a3 6.124e-11 |
| H-6 | 23/2 | 0.748 | 0.329 | a3 1, a2 6.833e-11 | 0.748 | 0.329 | a2 1, a3 3.753e-12 |
| H-7 | 3/2 | 1 | 0.0375 | a3 1, a2 3.635e-09 | 1 | 0.0375 | a2 1, a3 1.102e-10 |
| H-7 | 23/2 | 0.662 | 0.192 | a3 1, a2 3.612e-09 | 0.662 | 0.192 | a2 1, a3 9.048e-10 |
| H-8 | 3/2 | 1 | 0.0101 | a3 1, a2 1.122e-08 | 1 | 0.0101 | a2 1, a3 4.688e-08 |
| H-8 | 23/2 | 0.98 | 0.168 | a3 1, a2 2.372e-10 | 0.98 | 0.168 | a2 1, a3 9.685e-11 |
| H-9 | 3/2 | 1 | 0.00989 | a3 1, a2 5.959e-07 | 1 | 0.00989 | a2 1, a3 2.640e-06 |
| H-9 | 23/2 | 0.958 | 0.0954 | a3 1, a2 1.886e-08 | 0.958 | 0.0954 | a2 1, a3 3.459e-14 |
| H-10 | 3/2 | 1 | 0.00409 | a3 1, a2 4.943e-06 | 1 | 0.00409 | a2 1, a3 1.203e-08 |
| H-10 | 23/2 | 1 | 0.0585 | a3 1, a2 2.502e-10 | 1 | 0.0585 | a2 1, a3 2.381e-07 |
| H0-3 | 3/2 | 0.78 | 0.0699 | a3 1, a2 7.228e-10 | 0.78 | 0.0699 | a2 1, a3 4.446e-08 |
| H0-3 | 23/2 | 0.25 | 0.106 | a3 1, a2 3.185e-08 | 0.25 | 0.106 | a2 1, a3 6.690e-07 |

| Background (C, Wall 8) | rho_0.9 |
| --- | --- |
| E-A2-e10-K0.0126-d0.003_gC | 0.1446 |
| E-A2-e10-K0.0126-d0.01_gC | 0.2084 |
| E-A2-e10-K0.0126-d0.03_gC | 0.3182 |
| E-A2-e10-K0.051-d0.003_gC | 0.2113 |
| E-A2-e10-K0.051-d0.01_gC | 0.2766 |
| E-A2-e10-K0.051-d0.03_gC | 0.3791 |
| E-A2-e30-K0.0126-d0.01_gC | 0.2084 |
| E-A2-e30-K0.0126-d0.03_gC | 0.3183 |
| E-A2-e30-K0.051-d0.01_gC | 0.2769 |
| E-A2-e30-K0.051-d0.03_gC | 0.3793 |
| EC-d0.003_gC | 0.09174 |
| EC-d0.01_gC | 0.1675 |
| EC-d0.03_gC | 0.2901 |

**Readout 3, the wall words** (S-READ; the keys H-1, H-2, H-3, H-4, all the keys of the wall readout):

| Number | H-1 | H-2 | H-3 | H-4 |
| --- | --- | --- | --- | --- |
| 0 (twist) | no label | no label | no label | no label |
| 0 (rest) | no label (a value outside the ladder at the wall 8) | no label (a value outside the ladder at the wall 8) | no label (a value outside the ladder at the wall 8) | no label (a value outside the ladder at the wall 8) |
| 1 | no label | no label | no label | no label |
| 2 | no label | no label | no label | no label |
| 3 | no label | no label | no label | no label |
| 4 | no label | no label | no label | no label |
| 5 | no label | no label | no label | no label |
| 6 | no label | no label | no label | no label |
| 7 | no label | no label | no label | no label |
| 8 | no label | no label | no label | no label |
| 9 | no label | no label | no label | no label |
| 10 | no label | no label | no label | no label |
| 11 | no label | no label | no label | no label |
| 12 | no label | no label | no label | no label |
| 1/2 | no label | no label | no label | no label |
| 3/2 | DOES NOT FOLLOW THE WALL | DOES NOT FOLLOW THE WALL | DOES NOT FOLLOW THE WALL | DOES NOT FOLLOW THE WALL |
| 5/2 | DOES NOT FOLLOW THE WALL | DOES NOT FOLLOW THE WALL | DOES NOT FOLLOW THE WALL | DOES NOT FOLLOW THE WALL |
| 7/2 | DOES NOT FOLLOW THE WALL | DOES NOT FOLLOW THE WALL | DOES NOT FOLLOW THE WALL | DOES NOT FOLLOW THE WALL |
| 9/2 | DOES NOT FOLLOW THE WALL | DOES NOT FOLLOW THE WALL | DOES NOT FOLLOW THE WALL | DOES NOT FOLLOW THE WALL |
| 11/2 | DOES NOT FOLLOW THE WALL | DOES NOT FOLLOW THE WALL | DOES NOT FOLLOW THE WALL | DOES NOT FOLLOW THE WALL |
| 13/2 | DOES NOT FOLLOW THE WALL | DOES NOT FOLLOW THE WALL | DOES NOT FOLLOW THE WALL | DOES NOT FOLLOW THE WALL |
| 15/2 | DOES NOT FOLLOW THE WALL | DOES NOT FOLLOW THE WALL | DOES NOT FOLLOW THE WALL | DOES NOT FOLLOW THE WALL |
| 17/2 | DOES NOT FOLLOW THE WALL | DOES NOT FOLLOW THE WALL | DOES NOT FOLLOW THE WALL | DOES NOT FOLLOW THE WALL |
| 19/2 | DOES NOT FOLLOW THE WALL | DOES NOT FOLLOW THE WALL | DOES NOT FOLLOW THE WALL | DOES NOT FOLLOW THE WALL |
| 21/2 | DOES NOT FOLLOW THE WALL | DOES NOT FOLLOW THE WALL | DOES NOT FOLLOW THE WALL | DOES NOT FOLLOW THE WALL |
| 23/2 | DOES NOT FOLLOW THE WALL | DOES NOT FOLLOW THE WALL | DOES NOT FOLLOW THE WALL | DOES NOT FOLLOW THE WALL |

**Readout 4, the first value above the band's upper edge ($`10^{-6}`$)** in the metric $`\mathsf G_n`$, per key, beside the slope of the plan's text (question 4 of its § XII: $`-0.074`$ points per unit of $`K_\lambda / (\delta \sqrt{\kappa H})`$, a constant of the plan, not a number of the run). The read bisects values only inside the ladder's range (the plan's § IV); at the integer numbers between 47 and 7124 real directions per unit and grid lie inside the band $`(-10^{-6}, 10^{-6})`$, at the half-integer numbers between 0 and 36. Where the band holds values, the smallest positive value of each discrete problem lies inside the band and was not resolved: the number printed is the upper edge of the band's cloud, and the author's comparison of a smallest positive value with the slope is not answered by this read. The files hold no entry for the keys H0-1, H0-2, H0-3 (zero coupling).

| Key | Coupling | delta | eps | Number | First Value Above The Band's Upper Edge (1e-6), Metric G_n | Slope (Question 4 Of Section XII) |
| --- | --- | --- | --- | --- | --- | --- |
| H-1 | 0.0126 | 0.03 | delta / 10 | 5 | 1.0002204e-06 | -0.074 (plan's text) |
| H-2 | 0.051 | 0.03 | delta / 10 | 1 | 1.0014142e-06 | -0.074 (plan's text) |
| H-3 | 0.0126 | 0.01 | delta / 10 | 3 | 1.0068991e-06 | -0.074 (plan's text) |
| H-4 | 0.051 | 0.01 | delta / 10 | 2 | 1.0062472e-06 | -0.074 (plan's text) |
| H-5 | 0.0126 | 0.03 | delta / 30 | 5 | 1.0009401e-06 | -0.074 (plan's text) |
| H-6 | 0.051 | 0.03 | delta / 30 | 1 | 1.0029570e-06 | -0.074 (plan's text) |
| H-7 | 0.0126 | 0.01 | delta / 30 | 3 | 1.0080757e-06 | -0.074 (plan's text) |
| H-8 | 0.051 | 0.01 | delta / 30 | 2 | 1.0083669e-06 | -0.074 (plan's text) |
| H-9 | 0.0126 | 0.003 | delta / 10 | 1 | 1.0099469e-06 | -0.074 (plan's text) |
| H-10 | 0.051 | 0.003 | delta / 10 | 1 | 1.0200653e-06 | -0.074 (plan's text) |

## 7. What the numbers show and do not show

| Read | As It Reads (S-READ; The Record Reads NOT READ) |
| --- | --- |
| A2 keys, numbers 0 to 12 | NO VALUE BELOW $`-10^{-6}`$; the first value above the band's upper edge from 1.00022e-06 to 1.07881e-06, the edge of the band's cloud, not a smallest positive value |
| ν = ½ | NO VALUE BELOW $`-10^{-6}`$ at every key (printed only at zero coupling) |
| A2 keys, ν = 3/2 to 23/2 | NEGATIVE at every key and number; the bracket's $`c = 4`$, $`c_0 = 0`$ name the lowest group only |
| N(−1e-6), NEGATIVE units | 4, 8 or 12 real directions below the band's lower edge (§ 5), the same on the five grids |
| the lowest two vectors, NEGATIVE units | the lowest in the pair-time entries (a3), the second in the pair-director entries (a2), each with a fraction 1 to four digits; near-degenerate values |
| the trend in ε and δ | as the table below: at ν = 3/2 more negative at ε = δ/30 and as δ falls; at larger ν this reverses or is not monotone |
| zero coupling, half-integer (printed only) | $`-0.2222`$ at ν = 3/2 to $`-0.4575`$ at 23/2, the three δ within $`10^{-4}`$ |
| zero coupling, numbers 2 to 12 | values from $`-1.1 \times 10^{-5}`$ to $`-1.07 \times 10^{-4}`$ on C, above the rungs of NO VALUE BELOW |
| the wall, H-1 to H-4 | DOES NOT FOLLOW THE WALL at ν = 3/2 to 23/2; no label elsewhere |

The lowest value at ν = 3/2, 7/2, 17/2 and 23/2 on C, by ε (δ/10 / δ/30) and by δ (0.03, 0.01, 0.003) at both couplings:

| nu | H-1 / H-5 | H-2 / H-6 | H-3 / H-7 | H-4 / H-8 | K 0.0126: delta 0.03, 0.01, 0.003 | K 0.051: delta 0.03, 0.01, 0.003 |
| --- | --- | --- | --- | --- | --- | --- |
| 3/2 | -0.5467 / -0.5787 | -5.681 / -10.02 | -2.971 / -4.463 | -67.58 / -195.8 | -0.5467, -2.971, -43.93 | -5.681, -67.58, -877.7 |
| 7/2 | -0.4685 / -0.4676 | -1.304 / -1.278 | -0.9018 / -0.891 | -12.68 / -11.67 | -0.4685, -0.9018, -7.825 | -1.304, -12.68, -279.4 |
| 17/2 | -0.3767 / -0.3766 | -0.3575 / -0.3565 | -0.3506 / -0.3499 | -0.6049 / -0.5967 | -0.3767, -0.3506, -0.5113 | -0.3575, -0.6049, -4.307 |
| 23/2 | -0.344 / -0.3439 | -0.2509 / -0.2504 | -0.2671 / -0.2667 | -0.2532 / -0.2509 | -0.344, -0.2671, -0.2417 | -0.2509, -0.2532, -0.7627 |

Read by the script: at nu = 3/2: eps = delta / 30 below delta / 10 at 4 of 4 pairs; more negative as delta falls at coupling 0.0126: yes, at 0.051: yes; at nu = 7/2: eps = delta / 30 below delta / 10 at 0 of 4 pairs; more negative as delta falls at coupling 0.0126: yes, at 0.051: yes; at nu = 17/2: eps = delta / 30 below delta / 10 at 0 of 4 pairs; more negative as delta falls at coupling 0.0126: no, at 0.051: yes; at nu = 23/2: eps = delta / 30 below delta / 10 at 0 of 4 pairs; more negative as delta falls at coupling 0.0126: no, at 0.051: yes.

The limits that bear on these reads are the limits of every sentence (the plan's § V) and "no known answer" at the half-integer numbers at zero coupling. The assembly at half-integer numbers was validated by C-25 (f) on a synthetic background (K = 0.5, δ = 0.2, ε = δ/4, one element near ρ = 1) whose half-gap is of order one, not inside the core where the lowest vectors lie. C-25 (d) was read at one (δ, ε) pair (§ 3). A value of the discrete problems in a bracket is not placed there for the operator (the plan's § V).

## 8. The drafter's expectations, beside what was read (not scored)

| # | Expectation (Amendment 2) | What Was Read (S-READ; The Record Reads NOT READ) |
| --- | --- | --- |
| XH1 | zero coupling, integer numbers: no NEGATIVE, NO VALUE BELOW within one rung of the stand-in's, about 70 percent | no NEGATIVE; within one rung of the stand-in's at 13 of 13 numbers (the table below) |
| XH2 | ν = ½: NEGATIVE at zero coupling and at both couplings, about 45 percent | NO VALUE BELOW $`-10^{-6}`$ at ν = ½ at every key; NEGATIVE from ν = 3/2 on |
| XH3 | A2 at both couplings, numbers 1 to 12: no NEGATIVE, about 65 percent | NO VALUE BELOW $`-10^{-6}`$ at every number and key |
| XH4 | at least one key NOT READ by NOT CONTINUED or C-26, about 20 percent | all 97 backgrounds continued, C-26 met on each |

XH1, the rung read at zero coupling against the stand-in's rung of the plan's P3, read from the plan's table by the script:

| Number | Rung Read (Zero Coupling, Every delta) | Stand-In's Rung (P3) | Rungs Apart | Within One Rung |
| --- | --- | --- | --- | --- |
| 0 | -1.000e-06 | -1.000e-06 | 0 | yes |
| 1 | -3.000e-06 | -3.000e-06 | 0 | yes |
| 2 | -3.000e-04 | -0.001 | 1 | yes |
| 3 | -0.001 | -0.001 | 0 | yes |
| 4 | -0.001 | -0.001 | 0 | yes |
| 5 | -0.001 | -0.003 | 1 | yes |
| 6 | -0.001 | -0.003 | 1 | yes |
| 7 | -0.001 | -0.003 | 1 | yes |
| 8 | -0.003 | -0.003 | 0 | yes |
| 9 | -0.003 | -0.003 | 0 | yes |
| 10 | -0.003 | -0.003 | 0 | yes |
| 11 | -0.003 | -0.01 | 1 | yes |
| 12 | -0.003 | -0.01 | 1 | yes |

## 9. Deviations and readings

| # | Event | Deviation |
| --- | --- | --- |
| D1 | the solves of the read's grids | the plan has them computed by the code of `m5_70_radial.py`; `run_solve` copies `run_row`'s body with the read's grid (A, B′, C′) and calls `solve70`, `energy70`, `eps_counts`, `profile_reads` unchanged |
| D2 | the scripts | the plan names one script; the report is a second, `m5_70_hessian_report.py`, extended after the run for the summary, the tables and the figures; it decides no word |
| D3 | C-25 (d)'s derived failing input | not shown able to fail (§ 3); S-25d added |
| D4 | the damped step: 30 factorizations (the plan's § XI) against 30 raises (§ IV) | § IV followed: λ0 and 30 raises, 31 trials |
| D5 | S-25d | added before any control ran, under its own name, with the stricter rule of § 3 |
| D6 | the projection | by the plan's sentence: the time since the go plus the larger of the critical path and the total over 12 slots, against 48 hours; nothing trimmed |
| D7 | S-READ and C-22-disk | defined after the first tries of all the controls run before the units were known (C-21 and C-22 not met, C-25 (f) not met at try 1), before any unit ran; the launch withheld meanwhile; frozen with freeze 2; the record unchanged |
| D8 | C-25 (f), try 2 | the steps treated as fixed inputs, not changed; the fix of the independent evaluation's round-off allowed as a defect of the control's own script (the plan's § X) |
| D9 | two freezes | the scripts copied and hashed before the timing unit and the controls, then again; freeze 2 also held a stricter test of C-21's parts for S-READ and a launcher command that marks a control as stopped; every re-run from freeze 2 identical to its first try |
| D10 | C-21 and C-22 | stopped after their first try (no defect of their scripts), a decision of the maintainers; their re-runs from freeze 2 came after the stop and repeated every number; C-21 NOT MET (the record NOT READ), C-22 NOT MET (readout 2 unnumbered in the record) |
| D11 | three control commands | failed to start before freeze 2's controls (a shell error); no try spent |
| D12 | readout 3 in the record | the run's files carry "not read ([reason])" for walls not read (a stricter string adopted after the first audit of the code); the plan's § VI.3 wording, "no label (walls not read: ...)", is written here and in the summary for the same withholding |
| D13 | readouts 1, 2 and 4 on units that read NOT READ | the plan's § V: "What every unit prints, whatever its word: the counts at every rung on every grid", and no rule for the other readouts of a NOT READ unit; the run gives "not read" for them (a stricter reading taken after the first audit of the code); the same numbers are printed under S-READ, and the counts at every rung are in the summary for every unit, whatever its word |
| D14 | C-25 (d) read at one (δ, ε) pair | δ = 0.03, ε = δ/10; at four other pairs the units use, S-25d's print of the same quantity lies above (d)'s bar (§ 3) |
| D15 | the switch that makes S-READ | covered by the script's self-tests and by an audit of the code in a fresh context before freeze 2, not by C-28 (the plan's rule on synthetic records, § X, is met for the record's reader only) |

| # | Sentence | Reading |
| --- | --- | --- |
| R1 | the Frobenius weight of each entry | per unit of each entry: s 2, u 2, v 2, e0 1, e3 1, m03 2, antiperiodic 2 |
| R2 | (20)'s π | π for complex amplitudes; 2π and real amplitudes at n = 0 in both $`\mathsf H_0`$ and $`\mathsf G_0`$ |
| R3 | "up to three values" | values of the complex pencil; counts in real directions |
| R4, R5 | the budget of § XI | the caps per item reproduce its printed sums |
| R6 | C-25 (a)'s single terms | the quartic's term and the two pieces of the pin's term before their difference |
| R7 | C-25 (b) | grid A, δ = 0.03, every element, $`10^{-10}`$ of the largest entry |
| R8 | C-25 (c) | 30 radii from $`10^{-3}`$ to 8, δ = 0.03, ε = δ/10, K = 0.5, numbers 1 and 3 |
| R9 | C-25 (d)'s point and size | the line's near-axis point at δ = 0.03, ε = δ/10; the Frobenius norm of the term's local Hessian |
| R10 | C-25 (e) | IE's seed at A2, 0.051, δ = 0.03, grid B; two steps |
| R11 | C-25 (f) | a synthetic wound sector field, K = 0.5, δ = 0.2, ε = δ/4, one element near ρ = 1 |
| R12 | C-26 (c)'s scale | the largest term-wise contribution over every gradient entry |
| R13 to R15 | C-26's failing inputs | v = u/2 at one node; the twist block before the continuation |
| R16, R17 | C-24 | its failing input with the axis node held; a missing rung counts as not met |
| R18 | C-27's input | the closed form at zero coupling, δ = 0.03, five grids |
| R19 | C-22 and C-23 values | by bisection over a wide bracket, to $`10^{-9}`$ of the value |
| R20 | a singular pivot inside a bisection | the value not computed; the shift not moved |
| R21 | readout 3's inputs | a wall background not read gives no wall word (D12) |
| R22 | readout 4 | per key the smallest over its units on C, beside the slope |
| R23 | a new solve that ended CUT | its background CUT |
| R24 | the rest unit | (27) as written; a word outside the plan's set flagged |
| R25 | the limits "word for word" | the plan's source text |
| R26, R27 | the timing unit and the projection | δ = 0.03 for the zero-coupling closed form; the controls' estimate as information |
| R28 | a negative half decrement | unreachable after a successful Cholesky; tested in code |
| R29 | readout 3 for a unit not read | D12 |
| R30 | S-25d's measure | the Frobenius norm of the difference over the reference's |
| R31 | the record's reason | the C-21 part and its four numbers, printed once (`reasons.R1`) |

**The code audits.** The code was audited in a fresh context four times, before any control ran and after each change; each finding was fixed with a self-test that covers it before the next audit.

## 10. Limits, not computed, the datasets

**Scope**: the second variation of the discrete functional IE-G among perturbations of the ten entries uniform along the line, at the numbers 0 to 12 and ½ to 23/2, on five radial grids at the wall 8 and at the rungs of a fixed ladder; the record reads NOT READ at every unit; the supplementary read gives its words under its two exceptions, with the limits each sentence carries, and the plan grants it no standing; neither gives a statement on bending or helical modes, numbers above 12, the coupling √10, the reading B, physical δ, the author's discretization, a smallest positive value inside the band, or a value of the continuum operator outside the bracket of the discrete problems.

| Limit | Basis |
| --- | --- |
| the record reads NOT READ at every unit | C-21's value-accuracy part not met (§ 2); S-READ is not the record |
| the operator's value outside the bracket | the bracket is the discrete problems' (the plan's § V) |
| the groups below the lowest | the bracket names the lowest group only; N(−1e-6) counts them (§ 5) |
| the smallest positive value | inside the band, not resolved; readout 4 prints the band's upper edge |
| bending and helical modes; numbers above 12 | uniform perturbations only; the list read |
| half-integer numbers at zero coupling | no known answer: printed only |
| the half-integer assembly inside the core | C-25 (f) used a synthetic background (K = 0.5, δ = 0.2, ε = δ/4, one element near ρ = 1) with a half-gap of order one |
| the local Hessian at small half-gaps, keys other than H-1 and H-2 | their words rest on S-25d and on C-25 (d) read at another pair (§ 3) |
| the radial weight of the lowest vectors | the end files keep each vector's contents (29), not the vector; the figure of the modes was not drawn, and nothing was recomputed outside the run |

| Not Computed | Basis |
| --- | --- |
| the coupling √10; the reading B; physical δ; the author's discretization | the plan's scope |
| a kicked relaxation along a NEGATIVE vector | the plan's § 0 cut stands; it needs its own plan |
| the stored ends at ε = δ/100 | outside the scope decided for this read |

**The datasets.** Local, under `research/checkpoints/m5_70/run_h/`: the end files of the 39 solves and the 97 backgrounds, with the continued profiles (`backgrounds/<id>/profile_continued.npz`, loaded with `allow_pickle=False`), the control results of every try, `words/words.json`, and the frozen scripts with their hashes. From `research/scripts`, one thread per process: one solve `python3 -I m5_70_hessian.py --solve ID --out DIR`; one background `python3 -I m5_70_hessian.py --background ID --out DIR`; the words `python3 -I m5_70_hessian.py --words --out DIR`; the summary, the tables and the figures `python3 -I m5_70_hessian_report.py --run ../checkpoints/m5_70/run_h --summary ../data/m5_70_hessian_summary.json --plots ../plots`. Tracked: the two scripts, the summary JSON and the figures `m5_70_h_*.png`. The summary was written by the report script with sha256 `c7dca27ff00b4a301836b8f078fbeb232398cea1bb2c1f98b3ade2898b5d06f3` (the field `report_script_sha256`).
