# M5.71.1, findings: the review's computed results, reproduced on OpenWave

> The record of [M5.71.1](m5_71_1_task_details.md) under its plan (the TASK PLANNING section, §§ 1 to 14). The task rebuilt five computed statements of the author's review "Superfluid liquid crystals", version 1.0 ([`_CITATIONS.md`](../../theory/_CITATIONS.md); md5 `18ac346ed40adb0ee92d383c52d9a620`, checked by the run before its first step), with code written on OpenWave from the review's text, two paths per scored number and controls that could fail. No code of the author's was run. The run's record is read 2 (frozen identity `1567e972d2abb3271f15e1a35a35ab5cba3b405548ae6e9e5c38ffffb3f406fe`); read 1 stopped on a code fault in item 2, told in § 9. Summary: [`m5_71_1_summary.json`](../data/m5_71_1_summary.json). Scripts: [`m5_71_1_ldg.py`](../scripts/m5_71_1_ldg.py) (items 1 to 3), [`m5_71_1_spectral.py`](../scripts/m5_71_1_spectral.py) (item 4), [`m5_71_1_maier_saupe.py`](../scripts/m5_71_1_maier_saupe.py) (item 5), [`m5_71_1_controls.py`](../scripts/m5_71_1_controls.py) (C-1 to C-14), [`m5_71_1_run.py`](../scripts/m5_71_1_run.py) (the driver and the words), [`m5_71_1_report.py`](../scripts/m5_71_1_report.py) (a reader, written after the words: the summary, the plots, this page's tables).

## 1. The definitions

The potential of Sec. 2 with the textbook constants, in the chart of Sec. 6:

```math
Q(S, \delta) = \mathrm{diag} \left( S , \ -\frac{S}{2} + \frac{\delta}{2} , \ -\frac{S}{2} - \frac{\delta}{2} \right) , \qquad V = \frac{A}{2} \mathrm{tr} \ Q^2 - \frac{B}{3} \mathrm{tr} \ Q^3 + \frac{C}{4} \left( \mathrm{tr} \ Q^2 \right)^2 , \qquad (A, B, C) = (-1, 1, 1) \qquad (E1)
```

The turning state, rigid about the first axis, with the kinetic term of Sec. 4:

```math
Q(t) = R(\Omega t) \ Q \ R(\Omega t)^{T} , \qquad L = \frac{1}{2} \mathrm{tr} \ \dot Q^2 - V = I(Q) \ \Omega^2 - V , \qquad I(Q) = \frac{1}{2} \mathrm{tr} \left( [G, Q]^2 \right) = \delta^2 , \qquad J = 2 I \Omega , \qquad E_J = V + \frac{J^2}{4 \delta^2} \qquad (E2)
```

```math
V_{\delta\delta} = \partial_\delta^2 V \big\rvert_{S = 1, \ \delta = 0} , \qquad \Omega_c = \sqrt{V_{\delta\delta} / 2} , \qquad \delta_{\mathrm{law}}(J) = \sqrt{J / 2 \Omega_c} \qquad (E3)
```

```math
E_J(S, \delta) = V(S, \delta) - V(1, 0) + \frac{J^2}{4 \delta^2} , \qquad P_J(\delta) = \min_{S \in \mathbb R} E_J(S, \delta) , \qquad \mathcal B(J) = \max_{\delta_{\mathrm{clock}} \le \delta \le \delta_{\mathrm{rot}}} P_J(\delta) - P_J(\delta_{\mathrm{clock}}) \qquad (E4)
```

```math
V_{\mathrm{eff}}(\delta) = \min_{S \ \mathrm{near} \ 1} V(S, \delta) = V(1, 0) + \frac{1}{2} V_{\delta\delta} \delta^2 + \kappa \delta^4 + O(\delta^6) , \qquad \kappa_{\mathrm{frozen}} = \frac{1}{24} \partial_\delta^4 V(1, \delta) \big\rvert_{\delta = 0} , \qquad \lambda_4 = 16 \kappa \qquad (E5)
```

The quartic spectral potential at trace zero, its Hessian on the hyperplane, the plane identity and the enumeration:

```math
V(\lambda) = a \ p_2 + b \ p_3 + c \ p_4 + d \ p_2^2 , \qquad p_k = \sum_{i=1}^{4} \lambda_i^k , \qquad \sum_i \lambda_i = 0 , \qquad \frac{c}{4} + d \gt 0 \ \ \mathrm{and} \ \ \frac{7 c}{12} + d \gt 0 \qquad (E6)
```

```math
H_{ij} = F'(\lambda_i) \ \delta_{ij} + 8 d \ \lambda_i \lambda_j , \qquad F(\lambda) = 4 c \lambda^3 + 3 b \lambda^2 + (2 a + 4 d p_2) \lambda , \qquad v^{T} H v \ \ \mathrm{on} \ \ \sum_i v_i = 0 \qquad (E7)
```

```math
\beta = \frac{2 (r - w)}{p - r} , \qquad \gamma = \frac{2 (w - p)}{p - r} , \qquad u_1^{T} H u_1 = 2 F'(w) , \qquad u_2^{T} H u_2 = -2 F'(w) , \qquad u_1^{T} H u_2 = 0 \qquad (E8)
```

```math
y = \frac{3 b}{4 c} , \qquad x + z = -2 y , \qquad x z \left( 1 + \frac{2 d}{c} \right) = 2 y^2 + \frac{2 a + 24 d y^2}{4 c} \qquad (E9)
```

Maier-Saupe theory with biaxial entities, $`t = k_B T / U`$:

```math
\mathsf T(R) = R \left[ \left( e_3 e_3^{T} - \frac{1}{3} I \right) + \lambda \left( e_1 e_1^{T} - e_2 e_2^{T} \right) \right] R^{T} , \qquad f(\Phi) = \frac{1}{2} \Phi : \Phi - t \ln \left\langle e^{\Phi : \mathsf T / t} \right\rangle , \qquad m_b^2 = 2 - \frac{1}{t} \left\langle \left( \mathsf T_{xx} - \mathsf T_{yy} \right)^2 \right\rangle_{\Phi_0} \qquad (E10)
```

```math
\mathsf Q = \langle \mathsf T \rangle_{\Lambda} , \qquad F(\mathsf Q) = -\frac{1}{2} \mathsf Q : \mathsf Q + t \left( \Lambda : \mathsf Q - \ln \left\langle e^{\Lambda : \mathsf T} \right\rangle \right) , \qquad \mathsf Q = \mathrm{diag} \left( -\frac{u}{2} + \frac{q}{2} , \ -\frac{u}{2} - \frac{q}{2} , \ u \right) , \qquad F_{\mathrm{eff}}(q) = \min_u F = F_0 + F_2 q^2 + F_4 q^4 + O(q^6) \qquad (E11)
```

```math
F_4 = \frac{F_{qqqq}}{24} - \frac{F_{uqq}^2}{8 F_{uu}} , \qquad \Gamma_{ij} = \left( W^{-1} \right)_{ij} , \qquad \Gamma_{ijk} = -\Gamma_{ia} \Gamma_{jb} \Gamma_{kc} W_{abc} , \qquad \Gamma_{ijkl} = \Gamma_{ia} \Gamma_{jb} \Gamma_{kc} \Gamma_{ld} \left( -W_{abcd} + W_{abe} \Gamma_{ef} W_{fcd} + W_{ace} \Gamma_{ef} W_{fbd} + W_{ade} \Gamma_{ef} W_{fbc} \right) \qquad (E12)
```

with $`\Phi_0 = s \ \mathrm{diag}(-\tfrac{1}{3}, -\tfrac{1}{3}, \tfrac{2}{3})`$ the uniaxial nematic root of $`s = \tfrac{3}{2} \langle \mathsf T_{zz} \rangle_{\Phi_0}`$, $`W = \ln \langle e^{\Lambda : \mathsf T} \rangle`$ and $`F = -\tfrac{1}{2} \mathsf Q : \mathsf Q + t \Gamma`$. The anchor: for rods, $`t_{NI}`$ where the nematic root's $`f`$ equals $`f(0) = 0`$, and $`S_{NI} = s`$ there; the $`P_2`$ normalization writes $`t_{NI}`$ as $`\tfrac{3}{2}`$ of the review's own.

**The equation-to-code map** (the scripts of the frozen set of read 2; the reader is not among them):

| Term Or Rule | Function | Line |
| --- | --- | --- |
| (E1), symbolic; path 1's exact polynomial | `sym_V_chart`, `poly_su` | [`m5_71_1_ldg.py#L109`](../scripts/m5_71_1_ldg.py#L109), [`#L185`](../scripts/m5_71_1_ldg.py#L185) |
| (E1), path 2's evaluation from the eigenvalues | `ChartTrace` | [`m5_71_1_ldg.py#L221`](../scripts/m5_71_1_ldg.py#L221) |
| (E2), (E3): item 1 path 1 (Newton at 50 and 80 digits), path 2 (S relaxed, golden section) | `p1_solve`, `p2_solve` | [`#L438`](../scripts/m5_71_1_ldg.py#L438), [`#L494`](../scripts/m5_71_1_ldg.py#L494) |
| the law's deviations and verdict (item 1 and C-2) | `law_verdict` | [`#L600`](../scripts/m5_71_1_ldg.py#L600) |
| (E3): $`V_{\delta\delta}`$ by differences, the second chart | `vdd_difference`, `chart2_identity` | [`#L698`](../scripts/m5_71_1_ldg.py#L698), [`#L707`](../scripts/m5_71_1_ldg.py#L707) |
| (E4): path 1's profile, path 2's profile, the top, B | `Tools1`, `Tools2`, `top_refine`, `barrier` | [`#L885`](../scripts/m5_71_1_ldg.py#L885), [`#L981`](../scripts/m5_71_1_ldg.py#L981), [`#L1057`](../scripts/m5_71_1_ldg.py#L1057), [`#L1092`](../scripts/m5_71_1_ldg.py#L1092) |
| (E4): the points, $`J_*`$, the 50-digit point; the guard of read 2 | `newton_point`, `continue_clock`, `mp_point` | [`#L1117`](../scripts/m5_71_1_ldg.py#L1117), [`#L1155`](../scripts/m5_71_1_ldg.py#L1155), [`#L1191`](../scripts/m5_71_1_ldg.py#L1191) |
| (E4): reading (b), its $`J_*`$; C-14's part on (E1) | `saddle_reading`, `continue_clock_2d`, `c14_parts` | [`#L1331`](../scripts/m5_71_1_ldg.py#L1331), [`#L1361`](../scripts/m5_71_1_ldg.py#L1361), [`#L1527`](../scripts/m5_71_1_ldg.py#L1527) |
| (E5): path 1's series, path 2's fits | `series_path1`, `fit_path2` | [`#L1660`](../scripts/m5_71_1_ldg.py#L1660), [`#L1687`](../scripts/m5_71_1_ldg.py#L1687) |
| items 1 to 3 | `item1`, `item2_on`, `item3` | [`#L800`](../scripts/m5_71_1_ldg.py#L800), [`#L1416`](../scripts/m5_71_1_ldg.py#L1416), [`#L1744`](../scripts/m5_71_1_ldg.py#L1744) |
| 4a (i): route and instances | `route_i`, `instances_i` | [`m5_71_1_spectral.py#L146`](../scripts/m5_71_1_spectral.py#L146), [`#L196`](../scripts/m5_71_1_spectral.py#L196) |
| (E6), (E7) in rationals; (E8): 4a (ii) to (iv) | `Family`, `frac_point`, `route_ii_iii`, `instances_ii_iii`, `route_iv`, `instances_iv` | [`#L224`](../scripts/m5_71_1_spectral.py#L224), [`#L255`](../scripts/m5_71_1_spectral.py#L255), [`#L306`](../scripts/m5_71_1_spectral.py#L306), [`#L357`](../scripts/m5_71_1_spectral.py#L357), [`#L386`](../scripts/m5_71_1_spectral.py#L386), [`#L412`](../scripts/m5_71_1_spectral.py#L412) |
| the counter and its plants; (E9) | `local_min`, `classify`, `count_samples`, `make_plants`, `enumerate_e9`, `c9_inertia` | [`#L586`](../scripts/m5_71_1_spectral.py#L586), [`#L572`](../scripts/m5_71_1_spectral.py#L572), [`#L661`](../scripts/m5_71_1_spectral.py#L661), [`#L627`](../scripts/m5_71_1_spectral.py#L627), [`#L710`](../scripts/m5_71_1_spectral.py#L710), [`#L770`](../scripts/m5_71_1_spectral.py#L770) |
| (E10): the grid, $`s`$, $`m_b^2`$, $`\lambda_c`$ (path 1) | `Grid`, `s_root_grid`, `mb2_grid`, `lambda_c_grid` | [`m5_71_1_maier_saupe.py#L87`](../scripts/m5_71_1_maier_saupe.py#L87), [`#L159`](../scripts/m5_71_1_maier_saupe.py#L159), [`#L173`](../scripts/m5_71_1_maier_saupe.py#L173), [`#L180`](../scripts/m5_71_1_maier_saupe.py#L180) |
| (E10): the reduced path (path 2) | `Z1d`, `M2d`, `lambda_c_red` | [`#L196`](../scripts/m5_71_1_maier_saupe.py#L196), [`#L221`](../scripts/m5_71_1_maier_saupe.py#L221), [`#L254`](../scripts/m5_71_1_maier_saupe.py#L254) |
| (E11) path A; (E12) path B | `Ensemble`, `invert`, `pathA`, `pathB` | [`#L115`](../scripts/m5_71_1_maier_saupe.py#L115), [`#L270`](../scripts/m5_71_1_maier_saupe.py#L270), [`#L309`](../scripts/m5_71_1_maier_saupe.py#L309), [`#L328`](../scripts/m5_71_1_maier_saupe.py#L328) |
| the anchor, two paths; item 5 | `anchor_grid`, `anchor_red`, `item5`, `item5_numbers` | [`#L355`](../scripts/m5_71_1_maier_saupe.py#L355), [`#L362`](../scripts/m5_71_1_maier_saupe.py#L362), [`#L496`](../scripts/m5_71_1_maier_saupe.py#L496), [`#L646`](../scripts/m5_71_1_maier_saupe.py#L646) |
| the controls C-1 to C-14 | `c1` to `c14_pre` | [`m5_71_1_controls.py#L99`](../scripts/m5_71_1_controls.py#L99) to [`#L422`](../scripts/m5_71_1_controls.py#L422) |
| the words, the controls' flags, the run, the record | `word_of`, `controls_met`, `words_from_files`, `run_sequence`, `settle_record` | [`m5_71_1_run.py#L321`](../scripts/m5_71_1_run.py#L321), [`#L439`](../scripts/m5_71_1_run.py#L439), [`#L469`](../scripts/m5_71_1_run.py#L469), [`#L625`](../scripts/m5_71_1_run.py#L625), [`#L730`](../scripts/m5_71_1_run.py#L730) |

## 2. The result in one table

| Item | The Review's Statement | Word (As The Words File Gives It) |
| --- | --- | --- |
| 1 | the law of the turning vacuum, Sec. 6, Eq. (1) | REPRODUCED, under a reading laxer than the plan's words (below) |
| 2 | the clock branch is metastable, Sec. 6 | by number: REPRODUCED at five numbers (the rotated vacuum's energy, the rotor's and the clock's energies at $`J = 10^{-3}`$, the rotor below the clock, the barrier at $`J = 0.1`$); DIFFERS at four (the barrier at $`J = 10^{-6}`$, the top's position there, the barrier at $`J = 0.3`$, $`J_*`$) |
| 3 | the relaxed quartic of the minor split, Sec. 6 | REPRODUCED |
| 4 | a quartic spectral potential leaves the minor pair degenerate, Sec. 5 | REPRODUCED |
| 5 | the shape of the entities sets the minor stiffness and the sign of the relaxed quartic, Sec. 7 | REPRODUCED |

Every control C-1 to C-14 was met, at its first try in each read, with every part read inside an item met (§ 3). C-13 guards every word and is left out of the Guards column below.

**Item 1.**

| Number | The Review | Bar | Deciding Path | Second Path | Guards | Word |
| --- | --- | --- | --- | --- | --- | --- |
| $`\max \lvert \delta / \delta_{\mathrm{law}} - 1 \rvert`$, 91 values | 0.4 percent | at most 0.004, both paths | 7.71554e-05 | 7.71554e-05 | C-1, C-2, C-3 | REPRODUCED |
| $`\max \lvert \Omega / \Omega_c - 1 \rvert`$ | 0.7 percent | at most 0.007, both paths | 1.54293e-04 | 1.54293e-04 | C-1, C-2, C-3 | REPRODUCED |
| $`\max \lvert S - 1 \rvert`$ | $`2.2 \times 10^{-4}`$ | [2.15e-04, 2.25e-04), both paths | 2.17806e-04 | 2.17806e-04 | C-1, C-2, C-3 | REPRODUCED |
| $`V_{\delta\delta}`$ | 0.75 | exactly 3/4 | 3/4 (sympy) | 0.75 (difference path) | C-1, C-2, C-3 | REPRODUCED |
| $`V_{\delta\delta} = BS/2`$ in the second chart | $`BS/2`$ | the identity | symbolic: yes | numeric: yes | C-1, C-2, C-3 | REPRODUCED |

**A reading the word of item 1 rests on.** The plan's § 2 accepts a point of path 1 "only when its residual is below 1e-40 J and the Hessian of E_J in (S, δ) is positive definite; repeated at 80 digits, agreeing within 1e-30 relative". The run took the residual as the gradient in $`(S, \ln u)`$, which is laxer than the plan's words (§ 10, row 1). The word REPRODUCED of item 1's three path-1 numbers holds under that reading. Read literally, as $`\max(\lvert \partial_S E \rvert, \lvert \partial_u E \rvert)`$ (computed after the words by the reader with the frozen function, not part of the frozen run), 8 of the 91 points at 50 digits miss the bar, at $`J = 1.26 \times 10^{-12}`$ to $`6.3 \times 10^{-12}`$, by at most a factor 5.31; at 80 digits all 91 meet it (the largest residual $`3.3 \times 10^{-30}`$ of the bar), and the 50-digit points agree with the 80-digit points within $`1.1 \times 10^{-50}`$ relative, inside the plan's $`10^{-30}`$.

**Item 2.**

| Number | The Review | Bar | Deciding Path | Second Path | Units Of Bar | Guards | Word |
| --- | --- | --- | --- | --- | --- | --- | --- |
| $`V(-\tfrac{1}{2}, \tfrac{3}{2}) - V(1, 0)`$ | exactly the vacuum energy | exactly 0 | 0 (sympy) | 0 (rationals) | | C-1, C-2, C-4, C-14 | REPRODUCED |
| the rotor's energy, $`J = 10^{-3}`$ | $`1.1 \times 10^{-7}`$ | [1.05e-07, 1.15e-07) | 1.11111e-07 | 1.11111e-07 | | C-1, C-2, C-4, C-14 | REPRODUCED |
| the clock's energy, $`J = 10^{-3}`$ | $`6.1 \times 10^{-4}`$ | [6.05e-04, 6.15e-04) | 6.12325e-04 | 6.12325e-04 | | C-1, C-2, C-4, C-14 | REPRODUCED |
| the rotor below the clock | at every $`J`$ | at all 121 charges, the largest 0.4548 | yes | yes | | C-1, C-2, C-4, C-14 | REPRODUCED |
| $`\mathcal B`$ at $`J = 10^{-6}`$ | 0.177 | within 0.0005 | 0.173439031 | 0.173439031 | −7.122 | C-1, C-2, C-4, C-14 | DIFFERS |
| $`\delta_{\mathrm{top}}`$ at $`J = 10^{-6}`$ | ≈ 0.71 | within 0.005 | 0.7200823 | 0.7200823 | 2.016 | C-1, C-2, C-4, C-14 | DIFFERS |
| $`\mathcal B(0.1)`$ | 0.12 | within 0.005 | 0.117510197 | 0.117510197 | | C-1, C-2, C-4, C-14 | REPRODUCED |
| $`\mathcal B(0.3)`$ | 0.043 | within 0.0005 | 0.0378027332 | 0.0378027332 | −10.39 | C-1, C-2, C-4, C-14 | DIFFERS |
| $`J_*`$ | near 0.7 | [0.65, 0.75) | 0.557655884 | 0.557655884 | −2.847 | C-1, C-2, C-4, C-14 | DIFFERS |

The two energies at $`J = 10^{-3}`$ were compared between the paths with an absolute bar of $`10^{-10}`$, a reading laxer than a relative reading of the same bar (§ 10, row 11): the rotor's energies differ by $`1.4 \times 10^{-16}`$, which is $`1.25 \times 10^{-9}`$ of the energy; under a relative bar of $`10^{-10}`$ the rotor's energy would read no word. Its second path is the double-precision one, whose energy from the vacuum is a difference of numbers of order one. The rotor below the clock was read at the 121 charges of the plan's list as the code took it (the largest 0.4548; the interval from 0.4548 to $`J_*`$ = 0.5577 was not sampled, § 10, row 10).

**Item 3.**

| Number | The Review | Bar | Deciding Path | Second Path (Window) | Guards | Word |
| --- | --- | --- | --- | --- | --- | --- |
| κ | −17/240 | exactly; path 2 within 1e-8 on every window | −17/240 | −0.0708333333 (0.03) | C-6 | REPRODUCED |
| $`\kappa_{\mathrm{frozen}}`$ | +1/16 | exactly; path 2 within 1e-8 on every window | 1/16 | 0.0625 (0.03) | C-6 | REPRODUCED |
| $`\lambda_4 = 16 \kappa`$ | −1.13 | within 0.005 | −1.13333333 | −1.13333335 (0.1, the window farthest from the review's value, as the code takes it) | C-6 | REPRODUCED |

Path 2's κ in the windows 0.01, 0.03, 0.1: −0.07083333333333451, −0.07083333333419525, −0.07083333452996066; its $`\kappa_{\mathrm{frozen}}`$ 0.0625 in each.

**Item 4.** Each statement scored by one rule (§ 5 of the plan): the symbolic route and 1,000 rational instances in exact arithmetic.

| Statement | The Review | Symbolic Route | Instances | Guards | Word |
| --- | --- | --- | --- | --- | --- |
| 4a (i), the cubic identity on the eleven-term basis | exact | holds | 1,000 of 1,000 agree | C-7, C-10 | REPRODUCED |
| 4a (ii), the three entries of (E8), every position | "is always a saddle" | holds | 1,000 of 1,000 agree | C-7, C-9, C-10 | REPRODUCED |
| 4a (iii), $`u_2^{T} H u_2 + 8c (y - x)(z - x) = 0`$ | $`-8 c \ d_1 (d_1 + d_2)`$ | holds | 1,000 of 1,000 agree | C-7, C-10 | REPRODUCED |
| 4a (iv), the edge pair for $`c \lt 0`$ | a saddle along (0, 0, 1, −1) | holds | 1,000 of 1,000 agree | C-7, C-10 | REPRODUCED |

**Item 5.**

| Number | The Review | Bar | Deciding Path | Second Path | Guards | Word |
| --- | --- | --- | --- | --- | --- | --- |
| $`\lambda_c`$ at $`t = 0.10`$ | 0.297 | within 0.0005, both paths | 0.296778687 | 0.296778687 | C-11 | REPRODUCED |
| $`\lambda_c`$ at $`t = 0.12`$ | 0.314 | within 0.0005, both paths | 0.313942123 | 0.313942123 | C-11 | REPRODUCED |
| $`\lambda_c`$ at $`t = 0.13`$ | 0.320 | within 0.0005, both paths | 0.320099758 | 0.320099758 | C-11 | REPRODUCED |
| $`F_4`$ at λ = 0, $`t = 0.12`$ | −45 | [−45.9, −44.1] | −45.433968 (path B) | −45.2667286 (path A) | C-11, C-12 | REPRODUCED |
| $`F_4`$ at λ = 0.20 | −0.19 | [−0.195, −0.185] | −0.188198301 | −0.188195425 | C-11, C-12 | REPRODUCED |
| the smallest $`F_4`$ at 0.25, 0.28, 0.30, 0.31 | +0.05 | [0.045, 0.055) | 0.0534061012 | 0.0534070335 | C-11, C-12 | REPRODUCED |
| the largest $`F_4`$ at 0.25, 0.28, 0.30, 0.31 | +0.075 | [0.0745, 0.0755) | 0.0754826743 | 0.0754830043 | C-11, C-12 | REPRODUCED |
| $`\lambda^*`$ | ≈ 0.23 | [0.225, 0.235) | 0.228514963 | C-12 (d) | C-11, C-12 | REPRODUCED |
| the sign of $`F_4`$ between $`\lambda^*`$ and $`\lambda_c`$ | positive | every point of the step-0.005 grid | positive | C-12 (d) | C-11, C-12 | REPRODUCED |
| $`t_{NI}`$ (the review's own normalization) | 0.146796 | within 0.0000005, both paths | 0.146795703 | 0.146795703 | C-11 | REPRODUCED |
| $`S_{NI}`$ | 0.429 | within 0.0005, both paths | 0.429029026 | 0.429029026 | C-11 | REPRODUCED |

**The four numbers that read DIFFERS** (all of item 2), each outside its bar on both paths, the paths agreeing within C-14's bars (B within $`10^{-10}`$, $`\delta_{\mathrm{top}}`$ within $`10^{-7}`$; $`J_*`$ within $`10^{-5}`$). Beside them the plan's other readings at the same charges (printed, no word). Reading (a), the profile with $`S \ge \delta / 3`$, is given as (E4) defines it, the maximum over the closed interval $`[\delta_{\mathrm{clock}}, \tfrac{3}{2}]`$, computed after the words by the reader (§ 5); reading (b) is the lowest index-one saddle joining the clock and the rotor, from the result file.

| Number | OpenWave | The Review | Difference In Units Of The Bar | Reading (a) (Computed After The Words) | Reading (b) |
| --- | --- | --- | --- | --- | --- |
| $`\mathcal B`$ at $`J = 10^{-6}`$ | 0.173439031 | 0.177 | −7.122 | 0.49999939, at δ = 3/2 (no interior top) | 0.28935124, the saddle at $`(S, \delta) = (\tfrac{1}{3}, 1)`$ |
| $`\delta_{\mathrm{top}}`$ at $`J = 10^{-6}`$ | 0.7200823, a kink | ≈ 0.71 | 2.016 | at δ = 3/2 | the saddle at δ = 1.0000000000002 |
| $`\mathcal B(0.3)`$ | 0.0378027332 | 0.043 | −10.39 | 0.33097023 at δ = 3/2; interior top 0.13211890 at δ = 1.0231972 | 0.13247751 |
| $`J_*`$ | 0.557655884 | near 0.7 | −2.847 | 0.78661829 (the frozen code's continuation, § 5) | 0.78849939 |

Facts of the files beside these rows, with no explanation of the review's numbers: at the taken reading's top, the minimizing $`S`$ jumps between two branches, 0.8397154 on the clock's side and −0.6174932 on the rotor's, at δ = 0.7200823 (the kink the plan's reading allows: "the global one, which allows a kink at the top", § 3 of the plan); reading (b)'s saddle sits 0.11591 above the taken reading's top in barrier at $`J = 10^{-6}`$ (0.28935124 against 0.173439031). The same numbers at the plan's other "small $`J`$", $`10^{-8}`$ and $`10^{-4}`$: $`\mathcal B`$ = 0.1734396 and 0.1733784, $`\delta_{\mathrm{top}}`$ = 0.7200823 at both, a kink; they lie outside the same bars and would read DIFFERS as well.

What DIFFERS licenses, in the plan's § 8: "a question to the author with the numbers; the statement stays text in the series". What it does not license: "that the review is wrong: a reading may be the source of the difference, and the other reading printed beside it is part of the record". The words are the taken reading's (the plan's § 3: the top of the profile minimized globally over $`S`$ at each δ, no bound).

**Where a reading printed beside the taken one would give a different word.** The plan's § 8: "Where the reading taken and a reading printed beside it would give different words, the word is the taken reading's and the record says so." Every "Other Reading, Printed" row of the plan's §§ 2, 3 and 6:

| The Plan's Row | The Other Reading's Number | Word Under It | The Taken Word |
| --- | --- | --- | --- |
| § 2, every open point | none printed (the plan names none) | | |
| § 3, the barrier at $`J = 10^{-6}`$, reading (a) | 0.49999939 | DIFFERS | DIFFERS (same) |
| § 3, the barrier at $`J = 10^{-6}`$, reading (b) | 0.28935124 | DIFFERS | DIFFERS (same) |
| § 3, $`\delta_{\mathrm{top}}`$ at $`J = 10^{-6}`$, (a) and (b) | δ = 3/2; δ = 1.0000000000002 | DIFFERS | DIFFERS (same) |
| § 3, $`\mathcal B(0.1)`$, reading (a) | 0.44036024 | DIFFERS | REPRODUCED (different) |
| § 3, $`\mathcal B(0.1)`$, reading (b) | 0.23109607 | DIFFERS | REPRODUCED (different) |
| § 3, $`\mathcal B(0.3)`$, (a) and (b) | 0.33097023 (interior top 0.13211890); 0.13247751 | DIFFERS | DIFFERS (same) |
| § 3, $`J_*`$, (a) and (b) | 0.78661829; 0.78849939 | DIFFERS | DIFFERS (same) |
| § 3, "for small $`J`$" at $`10^{-8}`$ and $`10^{-4}`$ | B 0.1734396, 0.1733784; $`\delta_{\mathrm{top}}`$ 0.7200823 | DIFFERS | DIFFERS (same) |
| § 6, the quadrature at $`80^3`$ and $`112^3`$ | every scored number within $`6.6 \times 10^{-11}`$ of the $`56^3`$ value | the same words | REPRODUCED (same) |
| § 6, the λ of "+0.05 to +0.075": the whole curve on a step of 0.005 between λ* and $`\lambda_c`$ | the smallest 0.00537546 at λ = 0.23, the largest 0.07628819 at λ = 0.29 | DIFFERS (both) | REPRODUCED (different) |

> Note of 2026-12-15 (UTC): the printed reading (b) of $`J_*`$ in the table above, 0.78849939, was later found not to be the end of the clock branch: its end point lies on the rotor's minimum, and the clock's own fold lies between 0.7866207 and 0.7866213 ([M5.71.2 findings](m5_71_2_findings.md) § 9; the task page's section [A later finding on the end of the clock branch](m5_71_1_task_details.md#a-later-finding-on-the-end-of-the-clock-branch-2026-12-15-utc)). No word of this page depended on it.

So the barrier at $`J = 0.1`$ and the smallest and the largest $`F_4`$ read REPRODUCED under the readings taken and would read DIFFERS under the plan's other readings; the record gives the taken readings' words.

**No number reads NOT REPRODUCIBLE FROM THE TEXT or "no word".**

**Readings and decisions the words depend on.** Item 1's path-1 acceptance (the reading above, laxer than the plan's words). The barrier is the top of the relaxed profile (E4), global in $`S`$, with no bound (the plan's § 3 reading). The rotor's energy at $`J = 10^{-3}`$ rests on an absolute agreement bar (above). λ* and the sign row are read on path B, with C-12 (d) at the six scored λ as their second path (the plan's § 8, the 5b clause). C-12 (d) is 2 percent for rods and the larger of $`10^{-3}`$ relative and $`10^{-4}`$ absolute elsewhere. For 5a and the anchor, the two paths' own values had to agree within a tenth of the bar, a choice of the code beyond the plan's words in the stricter direction. Item 2's path 2 points at the small charges rest on the guard written after the code fault of read 1 (§ 9). Every reading of the run is in § 10.

## 3. The controls

Every control ran before the items in each read, each with its failing input run through the instrument's own code with the defect switched in. Each was met in read 1 and in read 2 (tries not met: 0), and every value of every control file of read 2 equals read 1's. A part read inside an item folds into its control's flag; a failed part withholds the word of everything the control guards.

| Control | Parts | Met | Read (Plan Time In Brackets) | Failing Input, As It Read | Guards |
| --- | --- | --- | --- | --- | --- |
| C-1 | before the items | yes | $`I = \delta^2`$, $`J = 2 \delta^2 \Omega`$ (derived) | the second axis: $`I = (3S + \delta)^2 / 4`$, as derived | items 1, 2 |
| C-2 | before the items | yes | path 1 within $`2.7 \times 10^{-51}`$ relative of toy A's closed cubic (bar $`10^{-30}`$); path 2 within $`1.24 \times 10^{-20}`$ in δ and $`2.49 \times 10^{-20}`$ in $`S - 1`$ ($`1.2 \times 10^{-20}`$, $`2.5 \times 10^{-20}`$); added check, not of the plan: toy A at $`J`$ = 0.5, 1, 2 reads the bar exceeded (largest deviations $`3.9 \times 10^{-2}`$ and $`8.2 \times 10^{-2}`$) | the minimizer returning its start: worst relative miss 1.95 (≥ $`4.7 \times 10^{-2}`$); toy B: slope 0.33333 on both paths, the law reads that it fails (1/3) | items 1, 2 |
| C-3 | before the items; item 1 | yes | the two paths within $`2.9 \times 10^{-20}`$ at every $`J`$ (bar $`10^{-6}`$) | path 2 with its energy in double: $`3.0 \times 10^{-4}`$ in δ ($`6.1 \times 10^{-4}`$); the simplex on the double-cast energy: $`1.91 \times 10^{-2}`$ in $`S - 1`$ ($`1.9 \times 10^{-2}`$) | item 1 |
| C-4 | before the items | yes | all seven closed-form points found on (E1) at $`J = 0`$, each within $`10^{-12}`$; the curved well's indices 0, 1, 0 | the Hessian's sign flipped: the minima read index 2 | item 2 |
| C-5 | before the items | yes | the string's top polished onto the closed saddle (error 0.0), unpolished $`7.46 \times 10^{-4}`$ in energy ($`7.5 \times 10^{-4}`$) | the string with zero relaxation steps: top 2.916 against 1 (2.92) | reading (b)'s prints |
| C-6 | before the items | yes | κ = 7/460 exactly; path 2 within $`1.7 \times 10^{-32}`$ (7/460) | $`s`$ held at zero: 0.05 | item 3 |
| C-7 | before the items | yes | the reduction to (E6) exact; $`p_4 / p_2^2`$ in [0.2500018, 0.5833293] on $`10^5`$ vectors, the ends 1/4 and 7/12 exact | a $`p_5`$ term: the cubic identity fails | item 4 |
| C-8 | before the items | yes | no ordered local minimum with other than two distinct values in either sample; the 16 plants each found and classified (1 to 6 of 6 starts) | the counter with the grouping bar $`10^{-3}`$ on a split of $`10^{-4}`$ (found $`1.0 \times 10^{-4}`$): 1+2+1, where 1+1+1+1 is read at $`10^{-5}`$ | item 4's printing |
| C-9 | before the items | yes | 100 constructed points recovered within $`9.8 \times 10^{-15}`$; 135,618 candidates on $`10^6`$ quartics, all indefinite (to round-off, P3) | (E9) without the trace condition: 109,082 of 109,084 candidates with a projected gradient above $`10^{-6}`$ | 4a (ii) |
| C-10 | before the items | yes | the four routes equal their instances at 1,000 instances each (derived) | the sign of $`c`$ flipped in the routes: 1,000 mismatches in each route | item 4 |
| C-11 | before the items; item 5 (c) | yes | (a) within $`8.9 \times 10^{-16}`$ ($`6 \times 10^{-14}`$); (b) within $`1.2 \times 10^{-14}`$ on 56, 80, 112 ($`10^{-13}`$); (d) 2/15 within $`1.9 \times 10^{-16}`$; (c) every scored number changed from $`80^3`$ to $`112^3`$ by at most $`6.6 \times 10^{-11}`$, under a tenth of its bar | the coupling of the $`P_2`$ normalization: 0.2 (1/5) | item 5 |
| C-12 | before the items; item 5 (c), (d) | yes | (a) path B 0.0688626 (0.0688626), path A at 0.03 within $`2.98 \times 10^{-7}`$ ($`2.9 \times 10^{-7}`$); (b) within $`2.2 \times 10^{-13}`$; (c) $`F_2`$ at $`\lambda_c`$: $`-8.1 \times 10^{-15}`$; (d) path A within its bar at the six λ | (E12) without the three $`W \Gamma W`$ terms: 0.10 from path A | (a) to (c): 5b; (d): path A's prints |
| C-13 | before the items | yes | 24 synthetic records, each read its word | the one-path defect: the paths-apart record reads REPRODUCED | every word |
| C-14 | before the items; item 2 | yes | the kink toy: top within $`1.2 \times 10^{-15}`$, value within $`5.5 \times 10^{-16}`$, clock within $`2.8 \times 10^{-17}`$, $`J_*`$ 0.2263159 against 0.2263161 ($`10^{-15}`$, $`6 \times 10^{-16}`$, $`4 \times 10^{-11}`$, 0.226316); on (E1), the two paths' B and $`\delta_{\mathrm{top}}`$ within their bars at all 42 profiles | Newton on $`P'_J`$: 8.5 from the kink; the bracket minimizer: $`J_*`$ = 0.14625 (0.146) | item 2 |

## 4. Item 1: the law of the turning vacuum

**Method.** Path 1: $`V - V(1, 0)`$ as an exact polynomial in $`(S - 1, \delta^2)`$, the stationarity of $`E_J`$ by Newton at 50 digits from the law's point, accepted when the residual (the gradient in $`(S, \ln u)`$) is below $`10^{-40} J`$ and the Hessian is positive definite, repeated at 80 digits, the two within $`10^{-30}`$. Path 2: the energy from (E1) as written at 50 digits, $`S`$ relaxed at each trial δ, golden section over $`\ln \delta`$ to $`10^{-20}`$ from a ten-point scan, no use of the law. 91 values of $`J`$, ten per decade, $`10^{-12}`$ to $`10^{-3}`$.

**Numbers.** The acceptance of path 1's points rests on a reading laxer than the plan's words, stated with its literal counterpart in § 2. The largest deviations sit at $`J = 10^{-3}`$ and are identical on both paths to the printed digits: $`\lvert \delta / \delta_{\mathrm{law}} - 1 \rvert`$ = 7.71554e-05 against the ceiling 0.004; $`\lvert \Omega / \Omega_c - 1 \rvert`$ = 1.54293e-04 against 0.007; $`\max \lvert S - 1 \rvert`$ = 2.17806e-04 in [2.15e-04, 2.25e-04). The fitted slope of $`\ln \delta`$ against $`\ln J`$ is 0.5000011 on both paths. C-3: the paths agree within $`2.9 \times 10^{-20}`$ at every $`J`$. $`V_{\delta\delta}`$ = 3/4 by sympy and 0.75 within $`2 \times 10^{-39}`$ by differences; $`V_{\delta\delta} = BS/2`$ in the second chart holds in symbols and at three random $`(A, B, C)`$ (six stationary points) within $`3.1 \times 10^{-35}`$. The static vacuum checks: the gradient zero at (1, 0), the Hessian positive definite, $`V(1, 0) = -7/16`$, $`V`$ even in δ, the relaxed curvature equal to $`V_{\delta\delta}`$. At every $`J`$ path 2's clock was the lowest interior local minimum of its scan.

![The deviations of δ and Ω from the law on both paths against J with the review's ceilings (left); Ω / Ω_c along the clock branch up to J_* (right, the review's Fig. 4 b).](../plots/m5_71_1_clock_law.png)

Ω / Ω_c falls from 1 at the small charges to 0.8787 at $`J = 0.556`$, the last step of the continued clock before $`J_*`$.

**What the word licenses** (the plan's § 8): citing Eq. (1) of Sec. 6 as checked on OpenWave on the chart (E1) with the textbook constants and the kinetic term of Sec. 4, under the readings named; not a law on any other potential or constants, not a number in M5's units (§ 11).

## 5. Item 2: the clock branch is metastable

**Method.** Path 1: on a grid of δ with step $`10^{-4}`$ from the clock to the rotor point, $`P_J`$ from the real roots of the cubic $`\partial_S E_J`$ (each polished by Newton); at the grid's largest value, a kink located by Brent's method on the difference of the two branches' energies to $`10^{-13}`$, a smooth top by Brent's method on the branch. Path 2: at each δ the minimum over $`S`$ by bounded scalar minimization from 41 starts, no polynomial roots, with its own clock and rotor points, its own grid and brackets; the top refined the same way. $`J_*`$ by continuation in $`J`$ with the step 0.005 from $`J = 10^{-3}`$, then bisection to $`10^{-6}`$, on each path's own evaluation. 42 profiles; the clock and rotor points at the 91 values of item 1 and 30 more up to $`J_*`$; the point energies on path 1 at 50 digits.

**Numbers.** The rotated vacuum's energy is exactly the static vacuum's (0 in sympy and in rationals). At $`J = 10^{-3}`$ the rotor's energy is 1.11111e-07 and the clock's 6.12325e-04, on both paths. The rotor lies below the clock at all 121 charges, the largest 0.4548, on both paths; the ratio of the rotor's energy to $`J^2 / 9`$ runs from 0.98226 to 1.0000000. The top of the profile is a kink at every profile, on both paths, at $`\delta_{\mathrm{top}}`$ = 0.7200823, with $`S`$ = 0.8397154 on the clock's branch and −0.6174932 on the rotor's. The barrier reads 0.173439031 at $`J = 10^{-6}`$, 0.117510197 at 0.1 and 0.0378027332 at 0.3; $`J_*`$ = 0.557655884 on both paths. C-14's part on (E1) compared the two paths' B and top at all 42 profiles; at $`J = 10^{-10}`$, $`10^{-9}`$ and $`10^{-7}`$ path 2's profiles start at clock points the guard of read 2 accepted (§ 9). The four DIFFERS and the readings beside them are in § 2.

**The other readings, printed.** Reading (a), the profile with $`S \ge \delta / 3`$ on $`[\delta_{\mathrm{clock}}, \tfrac{3}{2}]`$. The result file records B = 0 at every one of the 42 charges: the frozen code's rule returned zero whenever the grid's largest value sat at the end of the interval, a defect of the frozen code's print of reading (a) (§ 10, row 35), while (E4) takes the maximum over the closed interval. As (E4) defines it, computed after the words by the reader with the frozen functions on the same charges and grid (not part of the frozen run; `computed_after_the_words.reading_a` in the summary): the maximum lies at δ = 3/2 at every charge, 0.49999939 above the clock at $`J = 10^{-6}`$, 0.44036024 at 0.1 and 0.33097023 at 0.3; an interior local maximum, a kink near δ = 1.0232, exists only at $`J`$ = 0.2466, 0.3, 0.3024, 0.3708 and 0.4548, at 0.15627, 0.13212, 0.13107, 0.10276 and 0.07203 above the clock. Reading (a)'s own $`J_*`$ = 0.78661829 is the frozen code's: the same continuation as the taken reading's (Newton on the clock branch, the point kept while $`f_c'' \gt 0`$ and it lies on the bounded profile within $`10^{-12}`$, the step 0.005 from $`J = 10^{-3}`$, bisection to $`10^{-6}`$), with the bounded profile. Reading (b), the lowest index-one saddle of $`E_J`$ joining the clock and the rotor: at every charge the saddle near $`(S, \delta) = (\tfrac{1}{3}, 1)`$, whose descent paths end on the rotor and on the clock; its barrier 0.28935185 at $`J = 10^{-12}`$, 0.28935124 at $`10^{-6}`$, 0.23109607 at 0.1, 0.13247751 at 0.3; its $`J_*`$ = 0.78849939. The plan's other "small $`J`$": at $`J = 10^{-8}`$ and $`10^{-4}`$ the barrier reads 0.1734396 and 0.1733784, the top a kink at 0.7200823. The string with 40 images reached the same saddle at the six charges of the plan (top energies from 0.28935185 at $`10^{-8}`$ to 0.31150728 at 0.3). The stationary points at $`J = 0`$: the three vacua at energy 0 (index 0), the three oblate points at 0.28935185 (index 1), the isotropic point at 0.4375 (index 2), all from the static vacuum.

![The relaxed profile at J = 10⁻⁶, 0.1, 0.3 with the clock point, the top (a kink) and the rotor point (left); the barrier against J on both paths with reading (b), the review's values and both J_* (middle); the clock's and the rotor's energies with J²/9 (right).](../plots/m5_71_1_branches.png)

**What the words license.** REPRODUCED for the five numbers: citing them as checked on OpenWave on the chart (E1), under the readings named. DIFFERS for the four: a question to the author with the numbers; the statement of the barrier and of where the clock ends stays text in the series; not that the review is wrong (§ 2).

## 6. Item 3: the relaxed quartic of the minor split

**Method.** Path 1: $`S(\delta) = 1 + s_1 \delta^2 + s_2 \delta^4`$ from $`\partial_S V = 0`$ order by order, the series to $`\delta^6`$ in exact rationals. Path 2: at 24 values of δ in each window 0.01, 0.03, 0.1, $`V`$ minimized over $`S`$ by Newton at 40 digits, fitted by the powers 2, 4, 6, 8.

**Numbers.** $`s_1 = -4/15`$, $`s_2 = -68/1125`$; the coefficients 3/8, −17/240, −38/3375 of $`\delta^2, \delta^4, \delta^6`$; $`\kappa_{\mathrm{frozen}} = 1/16`$. Path 2's κ: −0.07083333333333451, −0.07083333333419525, −0.07083333452996066 in the windows 0.01, 0.03, 0.1, within $`1.2 \times 10^{-9}`$ of path 1 and of each other; its $`\kappa_{\mathrm{frozen}}`$ 0.0625 in each. The second values in § 2's table are, as the code takes them: κ and $`\kappa_{\mathrm{frozen}}`$ at the window 0.03, $`\lambda_4`$ from the window farthest from the review's value (0.1). $`\lambda_4 = -17/15`$ = −1.13333333.

**Printed, no word.** The review's decimal −0.0709 beside OpenWave's −0.0708333: a difference of $`-6.67 \times 10^{-5}`$.

**What the word licenses:** citing the relaxed quartic −17/240 (and +1/16 frozen) of the chart (E1) with the textbook constants as checked on OpenWave; nothing about another potential.

## 7. Item 4: the static vacuum of a quartic spectral potential

**Method.** The four statements by sympy in symbols and by 1,000 rational instances each in exact arithmetic; the counter (C-8) and the enumeration (C-9) as checks of the instruments.

**Numbers.** 4a (i): the derivative of every term of the eleven-term basis equals one cubic $`F(\lambda_i)`$ (degree of $`F`$: 3). 4a (ii): the route gives $`u_1^{T} H u_1 = 8c(3w^2 - 2pw - p^2) = 2F'(w)`$, $`u_2^{T} H u_2 = -u_1^{T} H u_1`$, $`u_1^{T} H u_2 = 0`$. 4a (iii): the printed form holds with the double value at $`x`$. 4a (iv): the curvature along the pair is $`-8c(p - w)(p + 3w)`$, which with $`w`$ the largest value and $`c = -k`$ reads $`-8 e_1 e_2 k \lt 0`$ for positive $`e_1, e_2, k`$.

**The case the review marks open, reported with no word.** The middle pair at $`c \lt 0`$: the symbolic route of (E8) covers every position of the double value, and the 178 rational instances with the pair in the middle and $`c \lt 0`$ are all saddles. This is the plan's algebra, not a number of the review.

**The counts, printed** (beside the review's "no minimum among 9,000 local minima of 1,500 random bounded quartics" and its 400 at fixed trace). The 1,500 quartics with six starts each, 9,000 minimizations: for $`c \gt 0`$, 2+2: 716, 3+1: 1235, 1+3: 1134, isotropic: 2651; for $`c \lt 0`$, 3+1: 903, 1+3: 931, isotropic: 1430. The 400 with twelve starts, 4,800 minimizations: for $`c \gt 0`$, 2+2: 421, 3+1: 660, 1+3: 657, isotropic: 1382; for $`c \lt 0`$, 3+1: 649, 1+3: 363, isotropic: 668. No other pattern, no "not decided", no point that was not a minimum. The 16 plants were each found and classified at their places.

![The counts of local minimizations by pattern for c > 0 and c < 0, for the 1,500 and the 400 quartics, and the starts reaching each of the 16 plants.](../plots/m5_71_1_spectral_counts.png)

**What the words license:** citing the four statements as checked on OpenWave for (E6) at trace zero; not the review's other arms of Sec. 5 (§ 11).

## 8. Item 5: the shape of the entities

**Method.** 5a: the orientation average on the ZYZ grid (Gauss-Legendre in cos β, uniform in α and γ, 56 each), $`s`$ by Brent's method, $`m_b^2`$ by (E10), $`\lambda_c`$ by Brent's method to $`10^{-10}`$; the second path averages α in closed form, the (β, γ) integral by adaptive quadrature and the normalization by its $`I_0`$ form, with its own roots and its own $`\lambda_c`$. 5b: path B, (E12) at the uniaxial point, decides; path A, the Newton inversion, $`u`$ relaxed, the fits on four windows, compared by C-12 (d). The anchor by Brent's method on $`t`$, its second path through the $`I_0`$ form. Every scored number again on the grids $`80^3`$ and $`112^3`$.

**Numbers.** The two paths' $`\lambda_c`$ agree within $`2.2 \times 10^{-15}`$; at the grid's points their averages of $`\mathsf T_{zz}`$ within $`4.6 \times 10^{-15}`$, of $`(\mathsf T_{xx} - \mathsf T_{yy})^2`$ within $`9.2 \times 10^{-16}`$, and the logarithms of the normalization within $`2.9 \times 10^{-14}`$; at the anchor within $`4.4 \times 10^{-15}`$ ($`\mathsf T_{zz}`$) and $`8.8 \times 10^{-15}`$ (the logarithm). Path A per window at λ = 0 (0.003, 0.01, 0.03, 0.1): −45.4339467, −45.4315956, −45.2667286, −38.3524323, against path B's −45.433968; at λ = 0.20: −0.18819564, −0.18819825, −0.18819543, −0.18787026, against −0.18819830. The smallest of the four $`F_4`$ sits at λ = 0.25 (0.0534061) and the largest at 0.28 (0.0754827); at 0.30 and 0.31, 0.0753883 and 0.0733474. $`F_4`$ changes sign once on the step-0.005 grid, at λ* = 0.228514963, and is positive at every grid point up to $`\lambda_c`$ = 0.31394212 at $`t = 0.12`$. Path A beside λ*, printed: −0.01402 at 0.225, +0.02133 at 0.235. $`t_{NI}`$ = 0.146795703 (the $`P_2`$ value 0.22019355), $`S_{NI}`$ = 0.429029026.

**The second construction of the review, printed beside 5b** (no word): −45.34, −0.188, +0.053, +0.075 and λ* ≈ 0.2285, against OpenWave's −45.433968, −0.1881983, 0.0534061, 0.0754827 and 0.2285150; the differences −0.0940, −0.000198, 0.000406, 0.000483 and 0.0000150.

**Other prints.** The review's "λc ≈ 0.315" of the quartic's sentence beside 5a's 0.31394212 at $`t = 0.12`$. $`16 F_4`$ at λ = 0.31: 1.17356 (the review's near-critical $`\lambda_4 \approx +1.16`$; its λ is not stated). $`\lambda_c`$ = 0.32489066 at $`t = 0.14`$ and 0.32683165 at 0.145, beside the review's "λc rises toward 1/3".

![The minor stiffness ratio against λ at t = 0.10, 0.12, 0.13 with λc marked (left, Fig. 5 a); F4 against λ at t = 0.12 on path B with path A's points, λ* and the review's values, on the review's scale sign(F4)|F4|^(1/4) (right, Fig. 5 b).](../plots/m5_71_1_shape.png)

**What the words license:** citing the stated λc, F4, λ*, the sign and the anchor as checked on OpenWave in Maier-Saupe theory with the entity tensor (E10) and the Legendre transform (E11); not the review's readings of the entities as a medium, and not the value −0.031 of the mean-field form (§ 11).

## 9. The reads, the code fault and the record

**Read 1.** Frozen identity `9e672136f4ed25e7f81a5e0d6747d6b7e014a2468f666ecf932fb3b6357e8aec`. The controls were met, item 1 completed, and item 2 stopped with an exception, the message in the result file: "item 2 path 2: no point at J = 1.2589254117941663e-12: no convergence in 100 steps". Path 2 is a double-precision path. The cause was diagnosed after the fault on a toy chart (the chart with $`(A, B, C) = (-\tfrac{3}{10}, \tfrac{3}{2}, \tfrac{7}{10})`$, not the review's): there path 2's Newton on its own derivatives at δ near $`10^{-6}`$ stalled with steps of about $`10^{-11} \delta`$, above the code's stop test of $`10^{-14} \delta`$; these figures are in no result file. The plan fixes "at most 100 steps, to 1e-14 relative" only for the continuation of $`J_*`$.

**The plan's clause** (§ 10): "a code fault: an exception, or a value that is not finite where a finite one is required: a guard is written, changing no arithmetic of an evaluation that did not raise, and the whole run repeats from the start; both reads are kept; the record is the second read when every number the first completed is identical in the second, the first otherwise, with the differences listed".

**The guard as coded** (`newton_point`, `accept_noise_floor`, in [`m5_71_1_ldg.py#L1117`](../scripts/m5_71_1_ldg.py#L1117)): only when the 100 steps fail, and only for path 2's clock and rotor points of item 2, the iterate is accepted when its last 10 steps are all below $`10^{-9} \delta`$ and the second derivative is positive, flagged `noise_floor` with its last step and its residual; otherwise the exception is raised as before. Path 1's points, both continuations, the readings (a) and (b) and C-14's toy do not use it. The guard carries an acceptance test of its own (the last 10 steps below $`10^{-9} \delta`$, the second derivative positive), a test of the code's and not of the plan's.

**Read 2.** Frozen identity `1567e972d2abb3271f15e1a35a35ab5cba3b405548ae6e9e5c38ffffb3f406fe` (only `m5_71_1_ldg.py` changed; the plan's constants checked against the first freeze). The guard flagged 23 points, all clock points, none a rotor point, at the charges $`1.26 \times 10^{-12}`$ to $`1.58 \times 10^{-6}`$:

| J | Last Step / δ | Residual | δ From Path 1 (Relative) | Energy From Path 1 (Relative) | Energy From Path 1 (Absolute) |
| --- | --- | --- | --- | --- | --- |
| 1.3e-12 | 8.6e-13 | −5.5e-17 | 4.5e-12 | 5.0e-06 | 3.8e-18 |
| 1.6e-12 | 2.6e-11 | −8.9e-17 | 7.9e-12 | 6.2e-06 | 6.0e-18 |
| 3.2e-12 | 9.2e-12 | 4.4e-17 | 1.3e-11 | 1.1e-05 | 2.0e-17 |
| 7.9e-12 | 2.0e-11 | −1.3e-16 | 9.4e-12 | 8.6e-06 | 4.2e-17 |
| 1.3e-11 | 4.6e-12 | 4.4e-17 | 2.6e-12 | 5.0e-06 | 3.8e-17 |
| 1.6e-11 | 4.1e-12 | −4.4e-17 | 6.0e-13 | 6.2e-06 | 6.0e-17 |
| 3.2e-11 | 2.9e-12 | −4.4e-17 | 2.4e-12 | 4.8e-06 | 9.2e-17 |
| 4.0e-11 | 2.6e-12 | −4.4e-17 | 1.7e-12 | 8.7e-07 | 2.1e-17 |
| 1.0e-10 | 1.6e-12 | 4.4e-17 | 1.9e-13 | 3.6e-06 | 2.2e-16 |
| 2.5e-10 | 1.0e-12 | −4.4e-17 | 6.1e-13 | 5.7e-07 | 8.8e-17 |
| 5.0e-10 | 7.3e-13 | 4.4e-17 | 2.2e-13 | 1.4e-07 | 4.3e-17 |
| 1.0e-09 | 1.0e-12 | −8.9e-17 | 1.4e-13 | 5.0e-08 | 3.0e-17 |
| 2.5e-09 | 3.3e-13 | −4.4e-17 | 2.7e-13 | 7.5e-08 | 1.2e-16 |
| 4.0e-09 | 5.2e-13 | −8.9e-17 | 4.2e-14 | 5.6e-09 | 1.4e-17 |
| 5.0e-09 | 4.6e-13 | −8.9e-17 | 5.1e-14 | 4.2e-08 | 1.3e-16 |
| 7.9e-09 | 1.8e-13 | −4.4e-17 | 2.2e-14 | 7.1e-09 | 3.4e-17 |
| 1.3e-08 | 1.5e-13 | 4.4e-17 | 3.6e-14 | 8.4e-09 | 6.5e-17 |
| 1.6e-08 | 1.3e-13 | 4.4e-17 | 1.4e-13 | 1.5e-08 | 1.4e-16 |
| 4.0e-08 | 1.6e-13 | 8.9e-17 | 6.6e-14 | 1.0e-09 | 2.5e-17 |
| 7.9e-08 | 5.8e-14 | 4.4e-17 | 9.8e-15 | 2.3e-10 | 1.1e-17 |
| 1.0e-07 | 5.2e-14 | 4.4e-17 | 1.5e-14 | 5.8e-10 | 3.6e-17 |
| 1.6e-07 | 4.1e-14 | 4.4e-17 | 1.1e-14 | 7.3e-11 | 7.1e-18 |
| 1.6e-06 | 1.3e-14 | −4.5e-17 | 3.8e-15 | 4.2e-11 | 4.0e-17 |

Each row's own agreement rule decided its word; beyond the guard's own acceptance test no bar was put on these points. Two words rest on them: the rotor below the clock uses path 2's energies at these charges (both paths read the same), and C-14's in-item part, which guards every word of item 2, compared B and the top's position at $`J = 10^{-10}`$, $`10^{-9}`$ and $`10^{-7}`$, where path 2's profiles start at clock points the guard accepted. No flagged charge is a scored charge of B or of the energies.

**The record.** The compare step took every value read 1 completed (its control files and item 1) against read 2: 2731 values, the compare step's own count in the run's `RECORD.json`, no difference. The record is read 2, the whole run repeated under the guard; both reads are kept.

## 10. Deviations and readings

The code was audited in a fresh context before any control ran; its findings were folded and a narrow check of the fixes followed before the freeze. After the run a numbers check and a record audit read the record; their findings are folded into this page. The reader script that wrote the summary, the plots and this page's tables was written after the words, outside the frozen set (sha256 `b472e99093ab66d915dc03d61169705a5f739a12b192018816bf7ed20b7b96c4`); it decides no word. Two of its blocks were computed after the words with the frozen functions and are labeled so in the summary (`computed_after_the_words`): reading (a) as (E4) defines it, and item 1's residual read literally.

Every reading of the run's log, with the plan's sentence and its direction:

| # | The Plan's Sentence | The Reading Taken | Direction (And Whether A Word Rests On It) |
| --- | --- | --- | --- |
| 1 | § 2, "a point is accepted only when its residual is below 1e-40 J" | the residual as the gradient in $`(S, \ln u)`$: the plain $`\partial_u E`$ has O(1) terms whose 50-digit round-off passes $`10^{-40} J`$ at $`J = 10^{-12}`$ | laxer than the plan's words; the words of item 1's path-1 numbers rest on it; read literally, 8 of 91 points at 50 digits miss by at most a factor 5.31, all 91 meet it at 80 digits (§ 2) |
| 2 | § 2, "the scan's lowest interior local minimum of smallest δ" | the interior local minimum of smallest δ, whether also the lowest recorded per $`J`$ | neutral: it was also the lowest at every $`J`$ |
| 3 | § 9 C-2, toy B (no mass term) | path 1 starts at $`u = J^{2/3}`$ and runs in $`u`$ alone | neutral: a control's input with no law to start from |
| 4 | § 9 C-2, toy A | (k, K, g, c) = (0.6, 2.3, 0.4, 0.05) from the plan-time probe P1, consistent with 7/460 | neutral: the plan gives the toy's result, not its constants |
| 5 | §§ 5, 9, the seeds | the seeds the plan does not fix were fixed in the code before any run (71110, 71121 to 71127) | neutral: no seed of the plan changed |
| 6 | § 3, path 2 "from 41 starts in S ∈ [−1.5, 1.5]" | 41 windows of one spacing about the starts, bounded Brent in each | neutral: the windows cover the interval |
| 7 | § 3, the smooth top "by Brent's method on the branch to 1e-12" | Brent's method from the grid's three nodes, tolerance $`10^{-12}`$ | neutral: every top of the run was a kink |
| 8 | § 3, "Path 2, written separately" | path 2 finds its own clock, rotor, grid and brackets with its own evaluation (added by the code audit; a first version took them from path 1) | stricter |
| 9 | § 3, $`J_*`$ "by continuation", one method | its second path is the same continuation on path 2's evaluation, compared at C-14's $`J_*`$ bar $`10^{-5}`$ | stricter: the plan gives one path |
| 10 | § 3, "the 91 values of item 1 and 30 more, logarithmic, from 1e-3 to J_*"; "about 60 values of J" | 30 values strictly between $`10^{-3}`$ and $`J_*`$, the largest 0.4548, so 0.4548 to 0.5577 was not sampled; the profiles: one per decade $`10^{-12}`$ to $`10^{-3}`$, 0.1, 0.3 and the 30 (42) | laxer than "up to $`J_*`$"; the word of the rotor below the clock rests on it |
| 11 | § 3, the energies at $`J = 10^{-3}`$ (the plan gives no bar between the paths) | the paths' energies within $`10^{-10}`$ absolute, C-14's bar on the barrier read for energies | laxer than a relative reading of the same bar; the rotor's energy (paths $`1.25 \times 10^{-9}`$ apart relative) rests on it and would read no word under it |
| 12 | § 9, C-4 and C-5 guard "item 2, reading (b)" | C-4 guards all of item 2; C-5 reading (b)'s prints only | C-4 stricter; C-5 as written, neutral |
| 13 | § 9, C-4's failing input "the curved well's saddle reads as a maximum" | the flipped Hessian keeps a two-dimensional saddle at index 1; the minima read index 2 and fail the check | neutral: the failing input fails, through the minima |
| 14 | § 9, C-4 on (E1) at $`J = 0`$ | the finder from S ∈ [−1, 1.5] by δ ∈ [−2, 2], both signs of δ | neutral: the seven points need both signs |
| 15 | § 4, "the windows agree within 1e-8" | every window within $`10^{-8}`$ of path 1 and of each other; $`\kappa_{\mathrm{frozen}}`$'s second path the same fit with $`S`$ held at 1 | stricter |
| 16 | § 5, a plant "found and classified at its place" | a start within $`10^{-5}`$ of the spread of the planted spectrum, with its pattern and status | neutral: a definition the plan leaves open; C-8 guards prints only |
| 17 | § 5, "a smaller one reads 'not decided at second order'" | a point whose smallest Hessian value is below $`-10^{-8}`$ of the largest reads "not a minimum", counted apart | neutral: prints only; none occurred |
| 18 | § 9 C-9, "100 quartics constructed to be stationary" | (a, b) solved exactly in rationals from the double values, rounded once | neutral: the construction, not the check |
| 19 | § 6, path A's fits, "an even polynomial to q^6" | $`F_{\mathrm{eff}} - F_{\mathrm{eff}}(0)`$ fitted by $`q^2, q^4, q^6`$, no constant | neutral: as the plan-time probe P5 |
| 20 | § 9 C-12 (d), "(2 percent for rods, the review's own stability)" | 2 percent relative at λ = 0; the larger of $`10^{-3}`$ relative and $`10^{-4}`$ absolute elsewhere | neutral: the plan's parenthesis read as the bar for rods; the 5b words at λ = 0 rest on it (path A 0.37 percent from path B) |
| 21 | § 6, 5a's and the anchor's second paths | the averages within C-11 (b)'s $`10^{-11}`$, each path's own value inside the bar, and the two own values within a tenth of the bar (added by the code audit) | stricter, a choice of the code beyond the plan's words |
| 22 | § 6, the nematic root "continued from λ = 0" | the largest positive root of $`s = \tfrac{3}{2} \langle \mathsf T_{zz} \rangle`$ | neutral: the continued root |
| 23 | § 6, λ* "by Brent's method on path B's F4(λ)" and the sign row | read on path B; their second path is C-12 (d) at the six scored λ (added by the code audit) | neutral: the plan gives no path A value; their words rest on the 5b clause |
| 24 | § 9, the parts of controls read in items (C-3, C-11 (c), C-12 (c), (d), C-14 on (E1)) | folded into their control's flag; one evaluation each (the plan's § 10: no rerun without a defect); a part that compared nothing is not met (added by the code audit) | stricter |
| 25 | § 9, the inputs of C-11 (a), (b) and C-12 (b) | C-11 (a) at λ = 0.17 and (b) at (h, λ) = (2.7, 0.17) on the three grids; C-12 (b) at $`t`$ = 0.12, λ = 0 and 0.2 | neutral for the inputs the plan does not fix; (b) on three grids stricter |
| 26 | § 9 C-14, "the top at δ0 within 1e-12" | applied to both paths on the toy | stricter |
| 27 | § 8, one path inside and one outside | no word | stricter; none occurred |
| 28 | before the freeze | C-7's reduction once at its own input and C-11 (d) once at rods on a $`24^3`$ grid ran in a first selftest | an incident; neither is a scored number |
| 29 | § 10, "copied and hashed at the launch" | the freeze copies and hashes the five scripts and checks the md5; the run starts only from the frozen copies and checks them before every item | neutral |
| 30 | §§ 9, 10, "at most three tries" | tries counted per control, only a try that ended not met counting (added by the code audit) | neutral: no try was not met |
| 31 | § 8, the exact values ($`V_{\delta\delta}`$, κ, $`\kappa_{\mathrm{frozen}}`$, the rotated vacuum) | the two paths also agree with each other, not only with the review | stricter |
| 32 | § 3, the continuation's end | a cap at $`J = 5`$, a choice of the code; a clock with no end below it recorded as no end | neutral: it did not occur |
| 33 | § 9 C-2, "the law test must read 'the law fails' (slope 1/3)" | one law function for item 1 and C-2, its verdict through the fitted slope (tolerance 0.01, a choice of the code); the added check, not of the plan, on toy A at $`J`$ = 0.5, 1, 2 (added by the code audit) | stricter |
| 34 | § 10, the code fault of read 1 | the guard of read 2 on path 2's points of item 2, with its own acceptance test (§ 9) | neutral: the plan fixes no method or tolerance for these points; the rotor-below word and C-14's part at $`10^{-10}`$, $`10^{-9}`$, $`10^{-7}`$ rest on it |
| 35 | § 3, reading (a), "the profile with S ≥ δ/3 on [δ_clock, 3/2]" | the frozen code's print recorded B = 0 at every charge: its rule returned zero whenever the grid's largest value sat at the end of the interval, a defect of the frozen code's print of reading (a), while (E4) takes the maximum over the closed interval; (E4)'s values are printed beside, computed after the words (§ 5) | a defect of a print; no word rests on reading (a) |
| 36 | § 9 C-3, "path 2 with its energy in double precision misses δ by 6.1e-4" | the failing input ran path 2's own golden section with its energy in double | neutral: the failing input fails (3.0e-4 in δ) |

## 11. The map to M5, limits, not computed, the datasets

**The map to M5.** No number of this page is converted to M5's units (the plan's § 7). The author's answer on the scale, recorded in the plan as evidence and not resolution, reads the review's δ as the minor split in units of the long-axis order, $`3 \delta / (2 - \delta)`$ of M5's; which kinetic term the charge $`J`$ is read on stays open. [M5.71.2](m5_71_2_task_details.md) reads the map.

**Limits.** Path 2 of item 2 is a double-precision path; at the small charges its clock points rest on the guard of § 9. The barrier is read on the chart with the long axis held; off the chart the clock point is a saddle along tilts (the plan's § 2). The counts of item 4 are a check of the counter, not a claim.

| Not Computed | Why |
| --- | --- |
| a five-component reading of item 1 | off the chart the clock point is a saddle along tilts, as the review states |
| the fixed-determinant arm of Sec. 5, its 1+1+2 example; the degree-five and degree-six arm of Fig. 3 | no task of the series builds on them |
| the constructed points "up to e = 30"; the degree-eight argument | the meaning of e is not stated; the argument is a proof |
| the ratio 0.209 at δ = 1.33, the lumps and the band of the clumping instability | not built on by M5.71.2 or M5.71.3 |
| the log chart's card and the escape of the charge as 1/R | not in the series |
| the value −0.031 of the mean-field form in $`q_2`$ | the conversion is not stated |
| the tuning constant 5.31 and its extrapolations; Secs. 8 to 13 | not built on by the series, or not computed statements |
| any number in M5's units | the plan's § 7 |

**Scope**: five computed statements of the review rebuilt on OpenWave in the review's own charts (the Landau-de Gennes chart (E1) with the textbook constants, the quartic spectral potential (E6) at trace zero, Maier-Saupe theory with the entity tensor (E10) on the orientation grids $`56^3`$ to $`112^3`$), each number on two paths with controls that could fail; it licenses the words of § 1 as the plan's § 8 states them, and does not license the review's readings of the statements, a number in M5's units, the barrier off the chart, or any statement of the review not listed.

**The datasets.** Nothing heavy was written. The run's result files are local, under `research/checkpoints/m5_71_1/run/` (`read_1/`, `read_2/`, the record `RECORD.json`). They are regenerated from `research/scripts/` by `python3 -I m5_71_1_run.py --freeze`, then `python3 -I -B <run folder>/scripts_frozen/m5_71_1_run.py --run`; the summary, the plots and this page's tables by `python3 -I -B m5_71_1_report.py --summary ../data/m5_71_1_summary.json --plots ../plots --tables OUT.md`.
