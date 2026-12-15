# M5.71.1: the review's computed results, reproduced on OpenWave

> Opened 2026-12-13 as the first task of the series [M5.71](m5_71_task_details.md) (the medium under the field), on the author's answer of that day: "The reproduction first, as you propose." Roadmap row: [`m5_roadmap.md`](../m5_roadmap.md). Thread record: [`m5_32_convo.md`](m5_32_convo.md). The document reproduced: the author's review "Superfluid liquid crystals", version 1.0 of 2026-12-13 ([`_CITATIONS.md`](../../theory/_CITATIONS.md); Zenodo record 25161158, the file's md5 `18ac346ed40adb0ee92d383c52d9a620`).

**Status: run and closed on 2026-12-14 (UTC): items 1, 3, 4 and 5 read REPRODUCED, item 2 by number, five REPRODUCED and four DIFFERS ([findings](m5_71_1_findings.md); the review is at the end of this page).** It was planned and staged on 2026-12-13, audited once and revised the same day. The list, the methods, the bars, the words and the controls of the TASK PLANNING below were fixed before any number of the review was computed on OpenWave; nothing ran before the plan's audit and the user's go.

## The task

The review grades its statements as exact, computed, hypothesis or open. This task rebuilds a fixed list of its computed statements on OpenWave, with code written on OpenWave from the review's text alone, and with controls that can fail. None of the author's code is run, and the review's sources archive is not opened. A statement that is reproduced counts as checked on OpenWave from then on; until then it is text.

## TASK PLANNING (2026-12-13; staged: the words are fixed before any run)

This section governs the run. The review is read at version 1.0 (the md5 above, checked by the run before its first step); its text is data. Equations (E1) to (E12) are this plan's; a statement of the review is cited by its section and, where it has one, its equation number. Every number below is in the review's own charts and units; none is converted to M5's units (§ 7).

**Audits.** The plan was audited once in a fresh context and checked again after the first revision: 1 blocker, 5 major and 5 minor findings, then 2 major and 3 minor on the revision, all folded. The two major findings of the check were bars the method of the revision could not have met: $`S - 1`$ within $`10^{-6}`$ at small $`J`$ (C-3), which path 2 could not resolve while it handed a 50-digit energy to a two-variable minimizer as a double, now met by relaxing $`S`$ at 50 digits inside path 2; and the top's position within $`10^{-10}`$ between the two paths of the profile (C-14), finer than a smooth top can be located in double precision, now $`10^{-7}`$. The blocker of the audit: the barrier of item 2 had been read as a saddle of the fixed-charge energy, but on the chart every stationary point of the potential is uniaxial or isotropic, so no saddle can sit near the review's δ ≈ 0.71 at small charge and the reading would have differed from the review by construction; its fix: the barrier is read as the top of the profile relaxed in $`S`$ at fixed δ, the review's "line of growing δ", with the argument written in § 3 before any run. The fold also found, by symbolic algebra, that every stationary point of a quartic spectral potential with three distinct eigenvalues is a saddle (§ 5), which turned the count of item 4 into a check of the counter.

**Scope.**

| Part | In This Task | Not In This Task |
| --- | --- | --- |
| statements | the five items of § 1, with the numbers scored in §§ 2 to 6 | the review's other statements (§ 1 and § 14 list those read and left out) |
| code | written on OpenWave from the equations of this plan, with numpy, scipy, mpmath and sympy only; nothing installed | the author's code, the review's sources archive, any code of the author's side |
| units | the review's charts: the Landau-de Gennes chart of Sec. 6, the spectral potentials of Sec. 5, the Maier-Saupe units of Sec. 7 | any number in M5's units; the identification of the review's split with M5's working δ (§ 7) |
| readings | the reading named for each open definition, with the other reading printed beside it | a reading this plan does not name |

**Definition of done.** Every scored number of §§ 2 to 6 has a word of § 8, or reads "no word" with the control of § 9 that was not met; every control met or recorded as failed with what it guards; every number marked "printed" printed; the summary JSON, the plots and the findings page written; the doc checker clean on every touched page.

**Gating.** The plan's independent audit with its findings folded, then the user's go. Nothing waits on the author: every question of § 11 carries a default that lets the task run.

**Run budget.** None beyond desk work: one process, one thread, far inside one go. The sizes, item by item and in counts, are in § 10.

**Blindspot pass.** The recurring failure families, read against this task's instruments:

| Family | Risk Here | Answer |
| --- | --- | --- |
| unvalidated instrument | the fixed-charge minimizer, the relaxed profile, the stationary-point finder, the spectral counter, the orientation quadrature and the Legendre transform are new code | each meets a closed-form answer before it reads the review's problem (C-2, C-4, C-5, C-8, C-9, C-11, C-12, C-14), and each reported number has a second path written separately (§ 9) |
| artifact read as result | a minimizer that returns its start; a law that holds at $`J = 10^{-12}`$ only to the round-off of a subtracted offset; a profile top read as a stationary point where it is a kink between two branches; a counter that never reaches the minima it is asked about | starts that do not use the law and an energy at 50 digits (C-2, C-3); the top located as a maximum of the profile, kink or smooth (C-14); planted minima with a positive definite Hessian (C-8) |
| unfalsifiable check | a law test that passes whatever the potential; a count that cannot be nonzero | on a potential without a mass term the law test must read that the law fails, and a minimizer that returns its start must fail C-2; planted positives in the count (C-8) |
| resolution mistaken for accuracy | agreement between quadrature grids is a statement on the quadrature, not on the model; the stability of a fit over windows is not the coefficient's accuracy; a profile on a grid in δ | the grids converge on each scored number (C-11 (c)) and the words compare with the review's bars only; the relaxed quartic of item 5 is decided by the exact Taylor coefficient (E12); the profile's top refined off the grid (§ 3) |
| ceiling-to-point creep | "within 0.4 percent" is a ceiling; "no minimum among 9,000" is what a sample shows | the actual deviations are printed beside each ceiling; the count is now a check of the counter whose known answer is fixed by the symbolic identity of § 5, not a claim of this task |
| wrong diagnostic for the regime | a saddle of the fixed-charge energy read as the review's barrier, where all stationary points are uniaxial; a slope test of $`\delta \propto \sqrt J`$ near $`J \sim 0.1`$; a Hessian test at a degenerate spectrum; a quadrature at the deep nematic of $`k_B T / U = 0.10`$ | the argument of § 3 and the profile reading; the law scored on $`10^{-12} \le J \le 10^{-3}`$ only; "not decided at second order" counted apart; the grid ladder 56, 80, 112 at every scored point |

**Consumers.**

| Item | Consumer | What It Reads | Instrument Check It Needs |
| --- | --- | --- | --- |
| 1 | [M5.71.2](m5_71_2_task_details.md) | the field's clock law $`\delta = \sqrt{J / 2 \Omega_c}`$, with $`J`$ and $`\delta`$ as (E2) defines them | C-1 (the kinetic normalization behind $`J`$), C-2 (the law test fails where the law fails), the map of § 7 |
| 4 | [M5.71.2](m5_71_2_task_details.md) | a static split of zero at degree four, against M5's static target δ | the identities 4a, C-8, the map of § 7 |
| 2 | [M5.71.3](m5_71_3_task_details.md) | on which branch a derived turning state sits, and the condition the review attaches to the clock branch | C-14, C-4 |
| 3 | [M5.71.3](m5_71_3_task_details.md) | the sign of the relaxed quartic and $`\lambda_4 = 16 \kappa`$ | C-6 |
| 5 | [M5.71.3](m5_71_3_task_details.md) | that the shape of the entities sets the minor stiffness and the sign of the relaxed quartic | C-11, C-12; the Legendre instrument is reused if M5.71.3 computes a free energy of entities |

**Research body.** Scripts in [`../scripts/`](../scripts/): `m5_71_1_ldg.py` (the chart (E1), the potential, the fixed-charge energy and the profile (E2) to (E5), items 1 to 3, both paths in separate functions that share no evaluation of the potential), `m5_71_1_spectral.py` (item 4: the symbolic identities, the counter, the enumeration (E9)), `m5_71_1_maier_saupe.py` (item 5: the quadratures, the self-consistency, (E10) to (E12), the anchor), `m5_71_1_controls.py` (C-1 to C-14, run first), `m5_71_1_run.py` (the driver: the md5 check, the hashes, the words, the summary). The summary [`../data/m5_71_1_summary.json`](../data/); the plots `m5_71_1_clock_law.png`, `m5_71_1_branches.png`, `m5_71_1_spectral_counts.png`, `m5_71_1_shape.png` in [`../plots/`](../plots/); the findings `m5_71_1_findings.md` beside this page.

### 1. The list

| # | Statement (Stub) | In Or Out | Reason |
| --- | --- | --- | --- |
| 1 | the law of the turning vacuum, Sec. 6, Eq. (1) | in | the law [M5.71.2](m5_71_2_task_details.md) compares the single orbit with; the review's numbers come with stated tolerances |
| 2 | the clock branch is metastable, Sec. 6 | in | any derivation of a turning state ([M5.71.3](m5_71_3_task_details.md)) inherits the branch it sits on; same chart as item 1 |
| 3 | the relaxed quartic of the minor split, Sec. 6 | in | its sign decides between a stable turning vacuum and clumping, a term [M5.71.3](m5_71_3_task_details.md) compares; exact on the review's side, so a strong check |
| 4 | a quartic spectral potential leaves the minor pair degenerate, Sec. 5 | in: four exact identities, one of which closes the case the review marks open; the count over random quartics becomes a check of the counter | the static split of zero is what [M5.71.2](m5_71_2_task_details.md) sets against M5's static δ; out: the fixed-determinant arm and its 1+1+2 example, the degree-five and degree-six arm of Fig. 3, the constructed points "up to e = 30" (the meaning of e is not stated), the degree-eight argument (a proof, not a computation) |
| 5 | the shape of the entities sets the minor stiffness and the sign of the relaxed quartic, Sec. 7 | in | the only computed statement of the review about entities, the subject of [M5.71.3](m5_71_3_task_details.md) |
| | added | none | no other computed statement of the review is built on by M5.71.2 or M5.71.3 (§ 14) |

### 2. Item 1: the law of the turning vacuum

**The review's words.** Sec. 6, Eq. (1): at fixed $`J`$ the energy has its minimum at $`\delta^4 = J^2 / 2 V_{\delta\delta}`$, hence $`\delta = \sqrt{J / 2 \Omega_c}`$ and $`\Omega = \Omega_c = \sqrt{V_{\delta\delta} / 2}`$, "to leading order, where $`V_{\delta\delta}`$ is the curvature of the potential along the minor block at the static minimum"; on the textbook potential "direct minimization confirms the law" within 0.4 percent for $`10^{-12} \le J \le 10^{-3}`$, with Ω within 0.7 percent of $`\Omega_c`$ and "the long-axis order unchanged to" $`2.2 \times 10^{-4}`$. Two more numbers of Sec. 6 enter here: the barrier sentence's units, "where $`V_{\delta\delta}`$ = 0.75", and $`V_{\delta\delta} = BS/2`$ for the chart $`Q = \mathrm{diag}(\tfrac{2}{3} S, -\tfrac{1}{3} S \pm \tfrac{\delta}{2})`$.

**Definitions.** The potential of Sec. 2 with the textbook constants, in the chart of Sec. 6:

```math
Q(S, \delta) = \mathrm{diag} \left( S , \ -\frac{S}{2} + \frac{\delta}{2} , \ -\frac{S}{2} - \frac{\delta}{2} \right) , \qquad V = \frac{A}{2} \mathrm{tr} \ Q^2 - \frac{B}{3} \mathrm{tr} \ Q^3 + \frac{C}{4} \left( \mathrm{tr} \ Q^2 \right)^2 , \qquad (A, B, C) = (-1, 1, 1) \qquad (E1)
```

The static vacuum is $`S = 1`$, $`\delta = 0`$ (the review's statement; checked symbolically in the run). The turning state rotates rigidly about the long (first) axis, with the kinetic term of Sec. 4:

```math
Q(t) = R(\Omega t) \ Q \ R(\Omega t)^{T} , \qquad L = \frac{1}{2} \mathrm{tr} \ \dot Q^2 - V = I(Q) \ \Omega^2 - V , \qquad I(Q) = \frac{1}{2} \mathrm{tr} \left( [G, Q]^2 \right) , \qquad J = \frac{\partial L}{\partial \Omega} = 2 I \Omega , \qquad E_J = V + \frac{J^2}{4 I} \qquad (E2)
```

with $`R`$ the rotation about the first axis and $`G`$ its generator. On the chart (E1), $`I = \delta^2`$ (C-1), so $`E_J(S, \delta) = V(S, \delta) + J^2 / 4 \delta^2`$ and $`\Omega = J / 2 \delta^2`$, the review's "the kinetic energy is $`\delta^2 \Omega^2`$ and the conserved twist charge is $`J = 2 \delta^2 \Omega`$".

```math
V_{\delta\delta} = \partial_\delta^2 V \big\rvert_{S = 1, \ \delta = 0} , \qquad \Omega_c = \sqrt{V_{\delta\delta} / 2} , \qquad \delta_{\mathrm{law}}(J) = \sqrt{J / 2 \Omega_c} \qquad (E3)
```

**Why the chart, and not the five components of Q.** A tilt of the chart's state by a small angle φ about the second or third axis leaves $`V`$ unchanged (a rotation) and changes the inertia about the first axis to $`I = \delta^2 + \tfrac{1}{4} (9 S^2 \pm 6 S \delta - 3 \delta^2) \varphi^2 + O(\varphi^4)`$ (sympy, symbols; § 12, V2), which grows near $`S = 1`$ and small δ, so $`E_J`$ falls: off the chart the clock point is a saddle. The review says so itself: "gapped charged tilts, or a pinned long axis, is an assumption of everything that follows, not a result" (Sec. 6). The minimization is therefore read on the chart, where the long axis is held, and no five-component reading is scored or printed.

| Open Point | Reading Taken | Other Reading, Printed |
| --- | --- | --- |
| "direct minimization" | a local minimum of $`E_J`$ over $`(S, \delta)`$ in the chart (E1); the next sentence of Sec. 6 names "this chart" | none (the argument above) |
| the values of $`J`$ | ten per decade from $`10^{-12}`$ to $`10^{-3}`$, 91 values (the review's are not stated) | none |
| "within 0.4 percent", "within 0.7 percent" | ceilings: the largest deviation over the 91 values | none |
| "unchanged to $`2.2 \times 10^{-4}`$" | the largest $`\lvert S - 1 \rvert`$ over the 91 values, equal to the printed value to its digits | none |
| the curvature "at the static minimum" | the second derivative at fixed $`S`$; $`V`$ is even in δ, so the relaxed curvature at δ = 0 is the same (checked symbolically) | none needed |
| $`V_{\delta\delta} = BS/2`$ | at the uniaxial stationary $`S`$ of the second chart, general $`(A, B, C)`$ | none |

**Method.** Path 1: $`V - V(1, 0)`$ expanded symbolically as an exact polynomial in $`(S - 1, u)`$ with $`u = \delta^2`$, so that no evaluation subtracts two nearly equal energies; the stationarity equations $`\partial_S E_J = \partial_u E_J = 0`$ solved by Newton (mpmath) at 50 digits; its start, $`(1, \delta_{\mathrm{law}}^2)`$, decides nothing, because a point is accepted only when its residual is below $`10^{-40} J`$ and the Hessian of $`E_J`$ in $`(S, \delta)`$ is positive definite; repeated at 80 digits, agreeing within $`10^{-30}`$ relative. Path 2, written separately and not using the law anywhere, all in mpmath at 50 digits: the energy $`(E_J - V(1, 0)) / J`$ evaluated from (E1) as written, so that the subtraction of the static energy, which costs about 13 digits at $`J = 10^{-12}`$, leaves more than 30; at each trial δ, $`S`$ relaxed by a one-dimensional root of $`\partial_S E_J = 0`$ continued from $`S = 1`$, so that the energy is a function of δ alone (the energy depends on $`S - 1`$ only at order $`J`$, which a minimizer in both variables on a double-precision value cannot resolve: § 12, P10); the reduced energy minimized over $`\ln \delta`$ by golden section to a bracket of $`10^{-20}`$, the bracket taken from a scan of ten values of $`\ln \delta`$ evenly spaced from $`\ln 10^{-9}`$ to 0: the clock point is the scan's lowest interior local minimum of smallest δ, and every other local minimum of the scan is listed; $`S - 1`$ is read from the relaxed root at the minimizing δ. $`V_{\delta\delta}`$ and the second chart's identity by sympy; $`V_{\delta\delta}`$ also by a fourth-order central difference at 50 digits.

| Scored Number | The Review | Bar For REPRODUCED |
| --- | --- | --- |
| $`\max \lvert \delta / \delta_{\mathrm{law}} - 1 \rvert`$ over the 91 values | 0.4 percent | at most 0.004, on both paths |
| $`\max \lvert \Omega / \Omega_c - 1 \rvert`$ | 0.7 percent | at most 0.007, on both paths |
| $`\max \lvert S - 1 \rvert`$ | $`2.2 \times 10^{-4}`$ | in $`[2.15, 2.25) \times 10^{-4}`$, on both paths |
| $`V_{\delta\delta}`$ | 0.75 | exactly 3/4 (sympy); the difference path within $`10^{-20}`$ |
| $`V_{\delta\delta}`$ in the second chart | $`BS/2`$ | a symbolic identity at the uniaxial stationary point; three random numeric $`(A, B, C)`$ within $`10^{-30}`$ at 50 digits |

**Printed.** The actual deviations on both paths beside each ceiling; $`\Omega / \Omega_c`$ along the clock branch up to $`J_*`$ of item 2 (the review's Fig. 4 b); the plot `m5_71_1_clock_law.png`.

### 3. Item 2: the clock branch is metastable

**The review's words.** Sec. 6: in the chart (E1) "the line of growing δ reaches the vacuum rotated by 90°" at $`S = -\tfrac{1}{2}`$, $`\delta = \tfrac{3}{2}`$, "at exactly the vacuum energy"; turning that state is a rigid rotor with energy about $`J^2 / 9`$, below the clock's $`\Omega_c J`$ at every $`J`$ ($`1.1 \times 10^{-7}`$ against $`6.1 \times 10^{-4}`$ at $`J = 10^{-3}`$); "The clock branch is therefore metastable."; within the uniform chart it is protected by a barrier of 0.177 (in the units where $`V_{\delta\delta}`$ = 0.75) at δ ≈ 0.71 for small $`J`$, falling to 0.12 at $`J = 0.1`$ and 0.043 at $`J = 0.3`$, and vanishing near $`J \approx 0.7`$.

**Definitions.** Energies are measured from the static vacuum, on the half-chart δ > 0 ($`E_J`$ is even in δ). At fixed δ, $`V`$ is quartic in $`S`$, so $`\partial_S E_J`$ is a cubic in $`S`$ and the minimum over $`S`$ is taken exactly over its real roots:

```math
E_J(S, \delta) = V(S, \delta) - V(1, 0) + \frac{J^2}{4 \delta^2} , \qquad P_J(\delta) = \min_{S \in \mathbb R} E_J(S, \delta) , \qquad \mathcal B(J) = \max_{\delta_{\mathrm{clock}} \le \delta \le \delta_{\mathrm{rot}}} P_J(\delta) - P_J(\delta_{\mathrm{clock}}) \qquad (E4)
```

with $`\delta_{\mathrm{clock}}`$ the local minimum of $`P_J`$ continued from item 1's clock point and $`\delta_{\mathrm{rot}}`$ the one continued from $`\delta = \tfrac{3}{2}`$; $`\delta_{\mathrm{top}}`$ is where the maximum in (E4) is reached. $`P_J`$ is continuous but need not be smooth: where the minimizing $`S`$ jumps from one branch of roots to another, the profile has a kink, and its top can sit there. $`J_*`$, the $`J`$ at which the barrier vanishes, is the smallest $`J`$ at which the continued clock minimum of the profile ceases to exist: with $`f_c(\delta) = E_J(S_c(\delta), \delta)`$ the energy on the root $`S_c`$ of $`\partial_S E_J = 0`$ continued from the clock, the clock minimum is a zero of $`f_c'`$ with $`f_c'' \gt 0`$ that lies on the profile ($`P_J = f_c`$ there); it ceases where $`f_c`$ folds ($`f_c'`$ loses its zero) or where another branch covers it (it passes a kink of the profile). The definition uses neither the top nor the rotor.

**Why the profile, fixed before the run.** On the chart every stationary point of $`V`$ is uniaxial or isotropic: with δ ≠ 0, $`\partial_S V = \partial_\delta V = 0`$ forces $`B (9 S^2 - \delta^2) = 0`$ (sympy, symbols, general $`A, B, C`$; § 12, V1), so the stationary points are those of C-4, at δ = 0, 1 and 3/2 on the half-chart. Where the Hessian of $`V`$ is not singular, the term $`J^2 / 4 \delta^2`$ moves a stationary point away from δ = 0 only at order $`J^2`$, so at $`J = 10^{-6}`$ no saddle of $`E_J`$ lies near δ = 0.71: a reading of the barrier as a saddle would differ from the review through the reading alone. The review's words name a line, "the line of growing δ", which ends at the rotated vacuum, and its other construction of the same section, $`V_{\mathrm{eff}}`$ of item 3, minimizes over $`S`$ at fixed δ. The barrier is therefore read as the top of the relaxed profile (E4).

**The long axis.** Sec. 6 also computes a profile "with the long axis kept the largest eigenvalue", calls it "an identification rather than a term in V", and adds that without it the profile reaches the rotated vacuum at δ = 1.5. What this fixes: the review's relaxed profiles minimize over $`S`$ at fixed δ, and the identification is the bound $`S \ge \delta / 3`$ (the long eigenvalue $`S`$ at least the larger minor one). The barrier's line ends at $`(-\tfrac{1}{2}, \tfrac{3}{2})`$, which that bound excludes, so the barrier profile is read without it. What it leaves open: whether the minimum over $`S`$ at each δ is the global one or the one continued along a branch. Reading: the global one, which allows a kink at the top.

| Open Point | Reading Taken | Other Reading, Printed |
| --- | --- | --- |
| the barrier "within the uniform chart" | the top of $`P_J`$, (E4), global in $`S`$, no bound | (a) the profile with $`S \ge \delta / 3`$ on $`[\delta_{\mathrm{clock}}, \tfrac{3}{2}]`$; (b) the lowest index-one saddle of $`E_J`$ joining the clock and the rotor points, with its $`J_*`$ where the clock's minimum merges with a stationary point of index one |
| "for small $`J`$" | $`J = 10^{-6}`$ | the same numbers at $`10^{-8}`$ and $`10^{-4}`$ |
| "about $`J^2 / 9`$" | the two energies at $`J = 10^{-3}`$ scored; the ratio of the rotor's energy to $`J^2 / 9`$ printed over all $`J`$ | none |
| "at every $`J`$" | the 91 values of item 1 and 30 more, logarithmic, from $`10^{-3}`$ to $`J_*`$ | none |

**Method.** Path 1: on a grid of δ with step $`10^{-4}`$ over $`[\delta_{\mathrm{clock}}, \delta_{\mathrm{rot}}]`$, $`P_J`$ from the real roots of the cubic (numpy, each root polished by Newton to $`10^{-14}`$); at the grid's largest value, if the minimizing root changes branch between the two neighbors, the kink is located by Brent's method on the difference of the two branches' energies to $`10^{-13}`$ in δ; otherwise the smooth maximum by Brent's method on the branch to $`10^{-12}`$; the top is never sought as a zero of a derivative. Path 2, written separately: at each δ the minimum over $`S`$ by bounded scalar minimization (scipy) from 41 starts in $`S \in [-1.5, 1.5]`$, no polynomial roots; the top refined the same way. $`J_*`$ by continuation in $`J`$ with the step 0.005 from $`J = 10^{-3}`$: at each step, Newton on $`f_c' = 0`$ from the previous clock point (at most 100 steps, to $`10^{-14}`$ relative), the point kept while $`f_c'' \gt 0`$ and $`\lvert P_J - f_c \rvert \le 10^{-12}`$ there; the first step at which either fails is bisected with the same test to $`10^{-6}`$ in $`J`$ (the scored bar is 0.1 wide). A minimizer of the profile over a bracket that can reach past the top is not used: on the toy of C-14 it ends the clock early (§ 12, P11). The saddle reading (b): Newton with the analytic Jacobian from a 21 × 21 grid of starts in $`S \in [-1, 1.5]`$, $`\delta \in [0.02, 2]`$, the index from the Hessian, the descent paths by steepest-descent integration, and the string method with 40 images polished by Newton (C-5).

| Scored Number | The Review | Bar For REPRODUCED |
| --- | --- | --- |
| $`V(-\tfrac{1}{2}, \tfrac{3}{2}) - V(1, 0)`$ | "exactly the vacuum energy" | 0, symbolic |
| the rotor's energy at $`J = 10^{-3}`$ | $`1.1 \times 10^{-7}`$ | in $`[1.05, 1.15) \times 10^{-7}`$ |
| the clock's energy at $`J = 10^{-3}`$ | $`6.1 \times 10^{-4}`$ | in $`[6.05, 6.15) \times 10^{-4}`$ |
| the rotor below the clock | at every $`J`$ | on every value up to $`J_*`$ |
| $`\mathcal B`$ at $`J = 10^{-6}`$ | 0.177 | within 0.0005 |
| $`\delta_{\mathrm{top}}`$ at $`J = 10^{-6}`$ | ≈ 0.71 | within 0.005 |
| $`\mathcal B(0.1)`$, $`\mathcal B(0.3)`$ | 0.12, 0.043 | within 0.005, within 0.0005 |
| $`J_*`$ | near 0.7 | in $`[0.65, 0.75)`$ |

**Printed.** Readings (a) and (b) at the same values of $`J`$, with their own $`J_*`$; whether the top is a kink or smooth, with the two branches' $`S`$ at it; the stationary points at $`J = 0`$ with their indices and energies; the plot `m5_71_1_branches.png`.

### 4. Item 3: the relaxed quartic of the minor split

**The review's words.** Sec. 6: "In the textbook potential the order melts slightly as δ opens, and the effective quartic is negative", $`V_{\mathrm{eff}} = \tfrac{1}{2} V_{\delta\delta} \delta^2 + \kappa \delta^4`$ with $`\kappa = -17/240`$ (−0.0709 computed there), against $`+1/16`$ with the order frozen, so $`\lambda_4 = 16 \kappa = -1.13`$.

**Definitions.**

```math
V_{\mathrm{eff}}(\delta) = \min_{S \ \mathrm{near} \ 1} V(S, \delta) = V(1, 0) + \frac{1}{2} V_{\delta\delta} \delta^2 + \kappa \delta^4 + O(\delta^6) , \qquad \kappa_{\mathrm{frozen}} = \frac{1}{24} \partial_\delta^4 V(1, \delta) \big\rvert_{\delta = 0} , \qquad \lambda_4 = 16 \kappa \qquad (E5)
```

$`\lambda_4`$ follows from the review's $`\psi = \tfrac{\delta}{2} e^{2 i \theta}`$ (Sec. 4) and its potential term $`\lambda_4 \lvert \psi \rvert^4`$ (Sec. 6), so $`\kappa \delta^4 = 16 \kappa \lvert \psi \rvert^4`$. Reading: "relaxed" means $`S`$ relaxed at fixed δ in the chart; the off-diagonal components stay at zero, where a spectral potential has no gradient along them.

**Method.** Path 1 (sympy): $`S(\delta) = 1 + s_1 \delta^2 + s_2 \delta^4`$ solved order by order from $`\partial_S V = 0`$, substituted, the series to $`\delta^6`$ in exact rationals; $`\kappa_{\mathrm{frozen}}`$ from (E5) directly. Path 2, written separately: at 24 values of δ in $`(0, w]`$ for each window $`w`$ = 0.01, 0.03, 0.1, $`V`$ minimized over $`S`$ by Newton at 40 digits (mpmath), and $`V_{\mathrm{eff}} - V(1, 0)`$ fitted by an even polynomial with the powers 2, 4, 6, 8 (least squares at 40 digits); the coefficient of $`\delta^4`$; the windows agree within $`10^{-8}`$.

| Scored Number | The Review | Bar For REPRODUCED |
| --- | --- | --- |
| κ | −17/240 | exact equality on path 1; path 2 within $`10^{-8}`$ of it |
| $`\kappa_{\mathrm{frozen}}`$ | +1/16 | exact equality |
| $`\lambda_4`$ | −1.13 | within 0.005 |

**Printed, no word.** The review's decimal −0.0709 beside OpenWave's κ, with the difference: −17/240 is −0.070833, so the review's own decimal sits $`6.7 \times 10^{-5}`$ from its own exact value, a remark on the review's rounding or fit that no bar of this task scores.

### 5. Item 4: the static vacuum of a quartic spectral potential

**The review's words.** Sec. 5. Exact parts: for $`V`$ of degree at most four in the eigenvalues, built from power sums, $`\partial V / \partial \lambda_i = F(\lambda_i)`$ with one cubic $`F`$, so "at most three are distinct unless that cubic vanishes identically", and a fixed trace "changes nothing"; for a bounded quartic, "a stationary point with three distinct eigenvalues, one of them double, is always a saddle", with, for $`c \gt 0`$, $`v \cdot H v = -8 c \ d_1 (d_1 + d_2) \lt 0`$, $`d_1 = y - x`$, $`d_2 = z - y`$, on a direction with $`\sum v_i = \sum \lambda_i v_i = 0`$; for $`c \lt 0`$ "a pair at the edge of the spectrum is a saddle along (0, 0, 1, −1)". The middle pair at $`c \lt 0`$ rests on "no minimum among 9,000 local minima of 1,500 random bounded quartics", and "a written proof is open"; in the sampling of Fig. 3, among 400 random bounded quartics at fixed trace, "every ordered minimum had exactly two distinct eigenvalues".

**Definitions.**

```math
V(\lambda) = a \ p_2 + b \ p_3 + c \ p_4 + d \ p_2^2 , \qquad p_k = \sum_{i=1}^{4} \lambda_i^k , \qquad \sum_i \lambda_i = 0 , \qquad \mathrm{bounded:} \quad \frac{c}{4} + d \gt 0 \ \ \mathrm{and} \ \ \frac{7 c}{12} + d \gt 0 \qquad (E6)
```

At trace zero every symmetric polynomial of degree at most four in four eigenvalues is (E6) plus a constant, since the products with $`p_1`$ vanish. The bound uses $`p_4 / p_2^2 \in [\tfrac{1}{4}, \tfrac{7}{12}]`$ on traceless vectors, attained at (1, 1, −1, −1) and (3, −1, −1, −1). A local minimum of $`V(\lambda)`$ on the hyperplane is a local minimum of the potential of the matrix (the potential depends on the spectrum only). Stationarity is $`F(\lambda_i) = \mu`$ with $`F(\lambda) = 4 c \lambda^3 + 3 b \lambda^2 + (2 a + 4 d p_2) \lambda`$, and the Hessian on the hyperplane is

```math
H_{ij} = F'(\lambda_i) \ \delta_{ij} + 8 d \ \lambda_i \lambda_j , \qquad F'(\lambda) = 12 c \lambda^2 + 6 b \lambda + 2 a + 4 d p_2 , \qquad v^{T} H v \ \ \mathrm{on} \ \ \sum_i v_i = 0 \qquad (E7)
```

**The plane identity (a result of the plan's algebra, to be confirmed in the run).** At a stationary point with three distinct eigenvalues, the double one $`w`$ and the others $`p, r`$, so that $`F(\lambda) - \mu = 4 c (\lambda - w)(\lambda - p)(\lambda - r)`$ and $`F'(w) = 4 c (w - p)(w - r) \ne 0`$: on the plane $`\sum v_i = \sum \lambda_i v_i = 0`$ the rank-one term of (E7) drops, and in the basis $`u_1 = (1, -1, 0, 0)`$, $`u_2 = (1, 1, \beta, \gamma)`$ of that plane, with the pair in the first two slots,

```math
\beta = \frac{2 (r - w)}{p - r} , \qquad \gamma = \frac{2 (w - p)}{p - r} , \qquad u_1^{T} H u_1 = 2 F'(w) , \qquad u_2^{T} H u_2 = -2 F'(w) , \qquad u_1^{T} H u_2 = 0 \qquad (E8)
```

so the form is indefinite: every such point is a saddle, for either sign of $`c`$, any position of the double value, bounded or not. This closes the case the review marks open (the middle pair at $`c \lt 0`$). With the double value labeled $`x`$ ($`w = x`$, $`p = y`$, $`r = z`$), $`u_2^{T} H u_2 = -8 c \ (y - x)(z - x) = -8 c \ d_1 (d_1 + d_2)`$, the review's printed form exactly. Derived by sympy at plan time in symbols, in two separate parametrizations (§ 12, V3); the run confirms it symbolically and numerically.

**The enumeration.** Every stationary point with three distinct eigenvalues has its double value at $`y`$ and the other two at the roots $`x, z`$ of $`t^2 + 2 y t + x z = 0`$, by Vieta's relations and the trace $`x + 2 y + z = 0`$ (here $`y`$ names the double value):

```math
y = \frac{3 b}{4 c} , \qquad x + z = -2 y , \qquad x z \left( 1 + \frac{2 d}{c} \right) = 2 y^2 + \frac{2 a + 24 d y^2}{4 c} \qquad (E9)
```

The four statements below are exact statements of the review, and one rule scores them all: REPRODUCED when the symbolic route of the run gives the equality or sign stated and every one of 1,000 random rational instances agrees in exact arithmetic; DIFFERS when the symbolic route fails and a rational instance confirms the counterexample.

| Scored Statement | The Review | What The Rule Is Applied To |
| --- | --- | --- |
| 4a (i), the cubic identity | exact | the equality on the general eleven-term basis of degree four |
| 4a (ii), the saddle | "is always a saddle" | the three entries of (E8), for every position of the double value |
| 4a (iii), the printed form | $`-8 c \ d_1 (d_1 + d_2)`$ | $`u_2^{T} H u_2 + 8 c (y - x)(z - x) = 0`$, with the double value at $`x`$ |
| 4a (iv), the edge pair for $`c \lt 0`$ | a saddle along (0, 0, 1, −1) | the sign of the curvature $`2 F'(w)`$ along the pair direction, $`w`$ the largest value, $`c \lt 0`$ |

**The count, as a check of the counter.** By 4a (i) a local minimum has at most three distinct eigenvalues, and by (E8) none has exactly three, so every ordered local minimum of a bounded quartic has exactly two distinct eigenvalues. The review's samples are rerun as a check of the counter with that known answer (C-8): (E6) at trace zero with $`(a, b, c, d)`$ independent standard normal, a draw kept when bounded; 1,500 potentials with six starts each and 400 with twelve; starts independent standard normal in an orthonormal basis of the hyperplane, half of them scaled by 3; BFGS with the analytic gradient (gradient tolerance $`10^{-12}`$), then Newton steps with (E7) while it is positive definite; eigenvalues grouped when adjacent sorted values differ by at most $`10^{-5}`$ of the spread, a spread below $`10^{-8}`$ isotropic; a minimum is one where (E7) is positive definite on the hyperplane, its smallest value above $`10^{-8}`$ of its largest, and a smaller one reads "not decided at second order". Seeds, fixed here: 71101 (the 1,500), 71102 (the 400), 71103 (the starts), 71106 (the plants of C-8), 71105 (C-9). The review's 9,000 and 400 are printed beside OpenWave's counts, with no word.

**Printed.** The counts by pattern and position (2+2, 3+1, 1+3, 1+2+1, 2+1+1, 1+1+2, four distinct, isotropic, not decided), split by the sign of $`c`$; the plot `m5_71_1_spectral_counts.png`.

### 6. Item 5: the shape of the entities

**The review's words.** Sec. 7, with the coupling of Sec. 2: the free energy per entity $`f(\Phi)`$ below, and at the uniaxial minimum the curvature along the minor block $`2U - U^2 \langle (T_{xx} - T_{yy})^2 \rangle / k_B T`$, "Computed with a 56³ quadrature over orientations"; "it is largest for rods (λ = 0) and falls to zero at λc = 0.297, 0.314 and 0.320" for $`k_B T / U`$ = 0.10, 0.12 and 0.13. The same free energy as a function of the order, by a Legendre transform "inverting ⟨T⟩Φ = Q", gives the quartic coefficient of $`q_2 = Q_{xx} - Q_{yy}`$ with the long-axis order relaxed, at $`k_B T / U = 0.12`$: −45 at λ = 0, −0.19 at 0.20, a sign change "at λ∗ ≈ 0.23", positive (+0.05 to +0.075) up to λc ≈ 0.315, "stable to 2 % for rods and to 10⁻³ elsewhere" over fit windows from 0.003 to 0.1; a second construction on the author's side gives −45.34, −0.188, +0.053, +0.075 and $`\lambda^* \approx 0.2285`$. The anchor: $`k_B T_{NI} = 0.22019 \ U`$ with $`S_{NI}`$ = 0.429 in the $`P_2`$ normalization, 0.146796 $`U`$ in the review's own.

**Definitions.** The tensor of an entity is written $`\mathsf T`$ and the temperature as $`t = k_B T / U`$; energies are per entity in units of $`U`$; $`\langle \cdot \rangle`$ is the average over $`R \in SO(3)`$ with the Haar measure.

```math
\mathsf T(R) = R \left[ \left( e_3 e_3^{T} - \frac{1}{3} I \right) + \lambda \left( e_1 e_1^{T} - e_2 e_2^{T} \right) \right] R^{T} , \qquad f(\Phi) = \frac{1}{2} \Phi : \Phi - t \ln \left\langle e^{\Phi : \mathsf T / t} \right\rangle , \qquad m_b^2 = 2 - \frac{1}{t} \left\langle \left( \mathsf T_{xx} - \mathsf T_{yy} \right)^2 \right\rangle_{\Phi_0} \qquad (E10)
```

with $`\langle \cdot \rangle_{\Phi}`$ the average weighted by $`e^{\Phi : \mathsf T / t}`$, and $`\Phi_0 = s \ \mathrm{diag}(-\tfrac{1}{3}, -\tfrac{1}{3}, \tfrac{2}{3})`$ the uniaxial nematic root of $`s = \tfrac{3}{2} \langle \mathsf T_{zz} \rangle_{\Phi_0}`$ ($`m_b^2`$ is $`\partial^2 f / \partial p^2`$ along $`\Phi_0 + p (e_1 e_1^{T} - e_2 e_2^{T})`$). $`\lambda_c(t)`$ is the zero of $`m_b^2`$. The order as a variable, by the Legendre transform the review names:

```math
\mathsf Q = \langle \mathsf T \rangle_{\Lambda} , \qquad F(\mathsf Q) = -\frac{1}{2} \mathsf Q : \mathsf Q + t \left( \Lambda : \mathsf Q - \ln \left\langle e^{\Lambda : \mathsf T} \right\rangle \right) , \qquad \mathsf Q = \mathrm{diag} \left( -\frac{u}{2} + \frac{q}{2} , \ -\frac{u}{2} - \frac{q}{2} , \ u \right) , \qquad F_{\mathrm{eff}}(q) = \min_u F = F_0 + F_2 q^2 + F_4 q^4 + O(q^6) \qquad (E11)
```

with $`\langle \cdot \rangle_{\Lambda}`$ weighted by $`e^{\Lambda : \mathsf T}`$. At $`\Lambda = \Phi / t`$ and $`\mathsf Q = \Phi`$ the two forms agree, $`F = f`$ (checked in the run). The deciding coefficient is the exact Taylor coefficient at the uniaxial point, from the cumulants $`W_{ab \dots}`$ of the components of $`\mathsf T`$ conjugate to $`(u, q)`$ in that ensemble, with $`\Gamma`$ the Legendre transform of $`W = \ln \langle e^{\Lambda : \mathsf T} \rangle`$ and $`F = -\tfrac{1}{2} \mathsf Q : \mathsf Q + t \Gamma`$:

```math
F_4 = \frac{F_{qqqq}}{24} - \frac{F_{uqq}^2}{8 F_{uu}} , \qquad \Gamma_{ij} = \left( W^{-1} \right)_{ij} , \qquad \Gamma_{ijk} = -\Gamma_{ia} \Gamma_{jb} \Gamma_{kc} W_{abc} , \qquad \Gamma_{ijkl} = \Gamma_{ia} \Gamma_{jb} \Gamma_{kc} \Gamma_{ld} \left( -W_{abcd} + W_{abe} \Gamma_{ef} W_{fcd} + W_{ace} \Gamma_{ef} W_{fbd} + W_{ade} \Gamma_{ef} W_{fbc} \right) \qquad (E12)
```

The anchor: for rods (λ = 0), $`t_{NI}`$ is where the nematic root's $`f`$ equals $`f(0) = 0`$, and $`S_{NI} = \tfrac{3}{2} \langle \mathsf T_{zz} \rangle`$ there; the $`P_2`$ normalization writes the coupling as $`U_2 \ S \ P_2`$ with $`U_2 = \tfrac{2}{3} U`$, because $`(c c^{T} - \tfrac{1}{3} I) : (c' c'^{T} - \tfrac{1}{3} I) = \tfrac{2}{3} P_2(c \cdot c')`$, so $`t_{NI}`$ in that normalization is $`\tfrac{3}{2}`$ times the review's own.

| Open Point | Reading Taken | Other Reading, Printed |
| --- | --- | --- |
| "a 56³ quadrature over orientations" | Euler angles ZYZ, Gauss-Legendre nodes in $`\cos \beta`$ and uniform nodes in α and γ on $`[0, 2\pi)`$, 56 of each | the same at 80 and 112 (the convergence test, C-11 (c)) |
| "the uniaxial minimum" | the nematic root $`\Phi_0`$, long axis $`z`$, $`s \gt 0`$, continued from λ = 0 at the same $`t`$ | none |
| "the physical order" | settled by the text ("inverting ⟨T⟩Φ = Q"): $`\mathsf Q = \langle \mathsf T \rangle`$ | none |
| the λ of "+0.05 to +0.075" | the points of the review's Fig. 5 b at λ ≥ 0.25, read from the figure as 0.25, 0.28, 0.30, 0.31 | the whole curve on a step of 0.005, printed |
| the fit windows | $`q \in (0, w]`$, $`w`$ = 0.003, 0.01, 0.03, 0.1, 16 points each, an even polynomial to $`q^6`$ | none |

**Method.** Item 5a: for each $`t`$ and λ, $`s`$ by Brent's method on $`s - \tfrac{3}{2} \langle \mathsf T_{zz} \rangle_{\Phi_0(s)}`$, $`m_b^2`$ by (E10), $`\lambda_c`$ by Brent's method on $`m_b^2(\lambda)`$ to $`10^{-10}`$. Its second path, written separately: the average over α done in closed form ($`\Phi_0`$ is uniaxial about $`z`$; the square of $`\mathsf T_{xx} - \mathsf T_{yy}`$ averages to half the sum of the squares of $`\mathsf T'_{xx} - \mathsf T'_{yy}`$ and $`2 \mathsf T'_{xy}`$ of the tensor rotated by β and γ only), the $`(\beta, \gamma)`$ integral by adaptive quadrature (scipy, relative $`10^{-12}`$), and the normalization by its one-dimensional form with the Bessel function $`I_0`$. Item 5b: path A, the review's method: Newton inversion of $`\langle \mathsf T \rangle_{\Lambda} = \mathsf Q`$ in the two diagonal components to $`10^{-14}`$, $`u`$ relaxed by Newton on $`\partial F / \partial u = 0`$ with $`\partial F / \partial \mathsf Q = -\mathsf Q + t \Lambda`$, $`F_{\mathrm{eff}}`$ on the four windows, the fits; path B: (E12) at the uniaxial point, no inversion and no fit. The deciding value is path B; path A is printed per window and compared by C-12 (d) at the window 0.03. $`\lambda^*`$ by Brent's method on path B's $`F_4(\lambda)`$. The anchor by Brent's method on $`t`$, its second path through the one-dimensional $`I_0`$ form.

| Scored Number | The Review | Bar For REPRODUCED |
| --- | --- | --- |
| $`\lambda_c`$ at $`t`$ = 0.10, 0.12, 0.13 | 0.297, 0.314, 0.320 | each within 0.0005 |
| $`F_4`$ at λ = 0, $`t`$ = 0.12 | −45, "stable to 2 %" | in $`[-45.9, -44.1]`$ |
| $`F_4`$ at λ = 0.20 | −0.19 | in $`[-0.195, -0.185]`$ |
| $`\lambda^*`$ | ≈ 0.23 | in $`[0.225, 0.235)`$ |
| the sign of $`F_4`$ between $`\lambda^*`$ and $`\lambda_c`$ | positive | positive at every point of the step-0.005 grid |
| $`F_4`$ at 0.25, 0.28, 0.30, 0.31 | +0.05 to +0.075 | the smallest in $`[0.045, 0.055)`$, the largest in $`[0.0745, 0.0755)`$ |
| $`t_{NI}`$, the review's own normalization | 0.146796 | within 0.0000005 |
| $`S_{NI}`$ | 0.429 | within 0.0005 |

The two printed values of $`t_{NI}`$ are scored once, on the finer one: $`\tfrac{3}{2}`$ times the interval $`[0.1467955, 0.1467965)`$ is $`[0.22019325, 0.22019475)`$, inside $`0.22019 \pm 0.000005`$, so the review's own bar implies the $`P_2`$ one; the $`P_2`$ value is printed.

**Printed.** Beside each scored number of 5b, the second construction's value and the difference; the "λc ≈ 0.315" of the quartic's sentence beside 5a's value at $`t`$ = 0.12; $`16 F_4`$ at λ = 0.31 beside the review's "near-critical" value of $`\lambda_4`$ (the λ of "near-critical" is not stated); $`m_b^2 / m_b^2(\mathrm{rods})`$ against λ at the three temperatures (Fig. 5 a); $`\lambda_c`$ at $`t`$ = 0.14 and 0.145 beside the review's "λc rises toward 1/3"; the plot `m5_71_1_shape.png`.

### 7. The review's split and M5's δ

| Quantity | The Review | M5 | What The Texts Fix |
| --- | --- | --- | --- |
| the split | δ, the difference of the two minor eigenvalues; in Part II about a fixed mean, $`(g, 1, \varepsilon + \tfrac{\delta}{2}, \varepsilon - \tfrac{\delta}{2})`$ (Sec. 4) | δ in the vacuum shape $`D = \mathrm{diag}(g, 1, \delta, 0)`$: the minor pair is $`(\delta, 0)`$, its mean $`\delta / 2`$ moves with δ | both are a difference of eigenvalues of the minor pair, unchanged by a shift of the trace; Sec. 4 notes that for $`D`$ "literally, the mean moves with δ and adds a trace term" |
| the scale | the chart of Sec. 6 puts the long-axis order at $`S = 1`$ for its textbook constants | the traceless part of the spatial block $`(1, \delta, 0)`$ has long eigenvalue $`(2 - \delta)/3`$ and minor difference δ | open: whether $`Q`$ is M5's traceless spatial block as it stands (then the split is M5's δ and $`S \ne 1`$, so the textbook constants are not M5's) or that block rescaled to $`S = 1`$ (then the review's split is $`3 \delta / (2 - \delta)`$) |
| the charge | $`J = 2 \delta^2 \Omega`$ rests on the kinetic term $`\tfrac{1}{2} \mathrm{tr} (\partial M)^2`$, the bundle convention of Sec. 4 | two rows of the registry ([`m5_theory_canonical.md`](../m5_theory_canonical.md)): the action of record (§ 1, the kinetic operator and the primary constraint), whose kinetic operator vanishes on fields without gradients; and the runnable regularization stack (§ 2, row 6), whose canonical kinetic term $`\tfrac{1}{2} \lVert \dot M \rVert_F^2`$ is the review's term, "NOT the theory's dynamics" in the registry's words | under the action of record a uniform turning state carries no kinetic energy and has no counterpart of $`J`$; under the regularization stack it has one, $`J = 2 \delta^2 \Omega`$ for a turn in the minor plane, as in (E2). So the law can be read on M5's regularization stack and not on M5's action of record; which one is meant is open |
| the static split | zero at degree four in the eigenvalues at fixed trace (Sec. 5); a small static split needs higher orders | the potential of record is a sum of squared deviations of the four power sums from targets $`C_p = g^p + 1 + \delta^p`$, degree eight in the eigenvalues, with a strict minimum at four distinct eigenvalues | consistent with the review's own bound (degree eight at fixed trace); M5's δ is a static target, the δ of Eq. (1) the split of a turning state over a static vacuum whose split is zero |

**The reading taken.** This task reproduces the review's statements in the review's charts and converts no number to M5. That the δ of Eq. (1) is M5's working δ is a hypothesis; [M5.71.2](m5_71_2_task_details.md) reads it, with this table as its starting point, and the registry row of the regularization stack is where a reading of the law on M5 would start. The question goes to the author (§ 11, question 1).

### 8. The words

A scored number gets one word; an item reads REPRODUCED when every scored number of it does, and otherwise lists its numbers by word.

| Word | Rule | It Licenses | It Does Not License |
| --- | --- | --- | --- |
| REPRODUCED | inside the review's stated tolerance, or, where the review states none, inside the bar fixed in §§ 2 to 6 (half a unit of the last printed digit, unless a row states otherwise), on the deciding path, with the second path agreeing within its control's bar and every control guarding the number met | citing the statement in the series as checked on OpenWave, under the readings named | the review's readings of the statement (a parent medium, a particle's clock), any other potential or constants, any number in M5's units, the review's other statements |
| DIFFERS | outside its bar on both paths, the paths agreeing; printed with OpenWave's number, the review's, and the difference in units of the bar | a question to the author with the numbers; the statement stays text in the series | that the review is wrong: a reading may be the source of the difference, and the other reading printed beside it is part of the record |
| NOT REPRODUCIBLE FROM THE TEXT | a definition the number needs is left open in a way no reading of this plan closes; printed with what is missing | a question to the author | anything about the number |
| no word | a control guarding the number not met after three tries, or the two paths disagreeing beyond their control's bar (5b excepted, below) | nothing; the record names the control | |

Where the reading taken and a reading printed beside it would give different words, the word is the taken reading's and the record says so. No scored number of this plan is expected to need NOT REPRODUCIBLE FROM THE TEXT: the open points above were closed by stated readings. The exact statements 4a (i) to (iv) are scored by the one rule of § 5. The identity (E8) decides 4a (ii) and (iii); the part of it that goes beyond what the review proves, the middle pair at $`c \lt 0`$ that the review marks open, is reported as confirmed or not by the run's symbolic script and rational instances, with no word, since it is the plan's algebra and not a number of the review. One exception to the rule of REPRODUCED on the second path: in 5b the second path, path A, is guarded by C-12 (d) alone, which was not tried at the review's weights; if (d) is not met, path A's values are void and printed with their gap, and the words of 5b rest on path B, validated by C-12 (a) to (c), with the record saying so.

### 9. Controls

One rule: a control not met after three tries means no word for what it guards. "Run" marks a failing input run at plan time on a toy (§ 12); none of the known answers below is a number of the review.

| # | Control | Known Answer, Bar | The Input That Fails It | Guards |
| --- | --- | --- | --- | --- |
| C-1 | the kinetic normalization of (E2), by sympy on the matrix definition | $`I = \delta^2`$ for the rotation about the first axis, $`J = 2 \delta^2 \Omega`$, exactly | the rotation about the second axis: $`I = ((3S + \delta)/2)^2`$, not $`\delta^2`$ (derived) | items 1, 2 |
| C-2 | the fixed-charge minimizer on toy potentials, both paths as written for item 1 | toy A, $`V = V_0 + \tfrac{k}{2} u + \tfrac{K}{2} s^2 + g s u + c u^2`$ with the offset $`V_0 = -0.5`$ evaluated and subtracted as on the review's potential, path 2 from its scan off the law: the root of the closed cubic and its $`s`$, path 1 within $`10^{-30}`$ relative, path 2 within $`10^{-6}`$ in δ and in $`S - 1`$, at $`10^{-12} \le J \le 10^{-3}`$ (run: path 2 within $`1.2 \times 10^{-20}`$ in δ and $`2.5 \times 10^{-20}`$ in $`S - 1`$) | a minimizer that returns its start: from the ten starts it misses the closed form by $`4.7 \times 10^{-2}`$ or more (run); toy B, $`V = c u^2`$ (no mass term): the law test must read "the law fails" (slope 1/3; run) | items 1, 2 |
| C-3 | the two paths of item 1 on the review's potential, at every $`J`$ of the range | δ and Ω within $`10^{-6}`$ relative; $`S - 1`$ within $`10^{-6}`$ of itself | on toy A with the offset, at $`J = 10^{-12}`$ (run): path 2 with its energy in double precision misses δ by $`6.1 \times 10^{-4}`$; the two-variable simplex on the 50-digit energy cast to a double (the revision's path 2) misses $`S - 1`$ by $`1.9 \times 10^{-2}`$ ($`1.1 \times 10^{-3}`$ at $`10^{-9}`$, $`8.5 \times 10^{-6}`$ at $`10^{-6}`$); either fails C-3 at the smallest $`J`$ | item 1 |
| C-4 | the stationary points of the chart | on (E1) at $`J = 0`$, every stationary point found is one of the closed-form uniaxial or isotropic points, $`(1, 0)`$ and $`(-\tfrac{1}{2}, \pm \tfrac{3}{2})`$ at $`-\tfrac{7}{16}`$, $`(-\tfrac{2}{3}, 0)`$ and $`(\tfrac{1}{3}, \pm 1)`$ at $`-\tfrac{4}{27}`$, $`(0, 0)`$ at 0, each within $`10^{-12}`$, and all seven are found | the index computed with the Hessian's sign flipped: the curved well's saddle reads as a maximum (derived) | item 2, reading (b) |
| C-5 | the saddle of reading (b) by two paths | on the asymmetric well $`(x^2 - 1)^2 + b (y - a x^2)^2 + e x`$, $`(a, b, e)`$ = (0.8, 3, 0.3), with 40 images so that no image sits on the saddle by symmetry: the saddle at the middle root of $`4 x^3 - 4 x + e = 0`$; the string's top polished by Newton within $`10^{-10}`$ of it, unpolished within $`3 \times 10^{-3}`$ in energy (run: $`7.5 \times 10^{-4}`$) | the straight segment: on the symmetric well it tops at 2.92 against 1 (run) | item 2, reading (b) |
| C-6 | the relaxed quartic, both paths, on toy A | exactly $`c - g^2 / 2K`$ (sympy; run: 7/460), path 2 within $`10^{-8}`$ | $`s`$ held at zero: the coefficient $`c`$ (derived) | item 3 |
| C-7 | the reduction of the general degree-four basis to (E6), and the bound | sympy: the reduction exact; $`p_4 / p_2^2`$ on $`10^{5}`$ random traceless vectors inside $`[\tfrac{1}{4}, \tfrac{7}{12}]`$, both ends attained | a term $`p_5`$ added: its derivative $`5 \lambda_i^4`$ makes $`F`$ quartic, so four distinct roots are allowed and the reduction fails (§ 12, V4) | item 4 |
| C-8 | the counter, on the review's samples and on planted potentials | the samples: every ordered local minimum has exactly two distinct eigenvalues (4a (i) and (E8)); 15 plants inserted among the 1,500 at places drawn from seed 71106: five with a middle pair and five with an edge pair, each a separable sextic $`\sum_i h(\lambda_i)`$ with $`h'(\lambda) - \mu = (\lambda - x)(\lambda - \alpha)(\lambda - y)(\lambda - \beta)(\lambda - z)`$, $`x \lt \alpha \lt y \lt \beta \lt z`$, which has a strict minimum with a positive definite Hessian at the planted spectrum (run on one: Hessian values 0.34, 1.00, 2.65, 12 of 12 nearby starts return); five with four distinct targets, $`\sum_{k=2}^{4} (p_k - p_k^{*})^2`$ (run); each found and classified at its place; one degree-eight middle-pair plant reads "not decided at second order" (singular in the split, run) | the grouping bar at $`10^{-3}`$ of the spread merges a split of $`10^{-4}`$ and reads 1+2+1 (derived from the run) | item 4 printing |
| C-9 | the enumeration (E9) and the inertia of (E7) | on 100 quartics constructed to be stationary at chosen $`(x, y, y, z)`$ with $`c`$ of both signs: $`(x, y, z)`$ recovered within $`10^{-12}`$ (run on one: to round-off); at every candidate of (E9) on $`10^{6}`$ bounded quartics (seed 71105), the inertia indefinite, as (E8) requires | (E9) without the trace condition: candidates whose projected gradient is far from zero (derived) | 4a (ii) numeric route |
| C-10 | the symbolic routes of 4a against their rational instances | exact equality at 1,000 instances | an instance with the sign of $`c`$ flipped in one route only (derived) | item 4 |
| C-11 | the orientation quadrature | (a) the isotropic moment $`\langle (\mathsf T_{xx} - \mathsf T_{yy})^2 \rangle = \tfrac{2}{5} \mathsf T : \mathsf T = 0.4 (\tfrac{2}{3} + 2 \lambda^2)`$ within $`10^{-12}`$ (run); (b) the grid and the reduced path on a weight $`e^{h \mathsf T_{zz}}`$ within $`10^{-11}`$ (run at $`h`$ = 2.7, λ = 0.17); (c) every scored number of item 5 changes between the grids 80 and 112 by at most a tenth of its bar; (d) the isotropic spinodal for rods, where the curvature of $`f`$ at $`\Phi = 0`$ vanishes: $`t^* = \mathsf T : \mathsf T / 5 = 2/15`$ exactly, from the same curvature routine as $`m_b^2`$, within $`10^{-10}`$ (§ 12, V5) | the coupling of the $`P_2`$ normalization read as the review's own: (d) returns 1/5 where 2/15 is due (derived) | item 5 |
| C-12 | the Legendre instrument | (a) on the toy ensemble of P5, path A at the window 0.03 within $`3 \times 10^{-6}`$ of path B relative (ten times the probe's $`2.9 \times 10^{-7}`$; at 0.01 the probe's gap was $`1.7 \times 10^{-6}`$, printed only); (b) near the isotropic point $`F = (-\tfrac{1}{2} + \tfrac{5 t}{2 \ \mathsf T : \mathsf T}) \mathsf Q : \mathsf Q + O(\mathsf Q^3)`$ within $`10^{-9}`$; (c) at $`t`$ = 0.12, $`F_2`$ of path B vanishes at 5a's $`\lambda_c`$ within $`10^{-6}`$; (d) on the review's ensemble, path A at the window 0.03 within $`10^{-3}`$ of path B relative or $`10^{-4}`$ absolute, the larger (2 percent for rods, the review's own stability), a bar resting on one toy and not tried at the review's weights | (E12) with the three terms in $`W_{abe} \Gamma_{ef} W_{fcd}`$ dropped: path B leaves path A on the toy (derived) | (a) to (c): item 5 b; (d): path A's prints of 5b only, never a word of path B (§ 8) |
| C-13 | the reader and every word rule on synthetic records, before any item | each record reads its word: inside a bar (REPRODUCED), outside on both paths (DIFFERS), a missing definition (NOT REPRODUCIBLE FROM THE TEXT), a failed control or paths apart (no word) | a reader that scores on one path only: the record with paths apart reads REPRODUCED (derived) | every word |
| C-14 | the relaxed profile, both paths, and the continuation of the clock | the toy $`E = (S^2 - 1)^2 + \beta S t + \kappa t^4 + J^2 / 4 \delta^2`$, $`t = \delta - \delta_0`$, β = κ = 0.5, $`\delta_0`$ = 0.371373 (off the grid's nodes), which has a clock minimum, a rotor minimum and a top that is a kink: the top at $`\delta_0`$ within $`10^{-12}`$, its value $`J^2 / 4 \delta_0^2`$ (above the S-part's zero) within $`10^{-12}`$, the clock point against a 50-digit root on its branch within $`10^{-8}`$, at $`J`$ = 0.01 and 0.1, and $`J_* = \sqrt{2 \beta \delta_0^3}`$ within $`10^{-5}`$ (run: top error $`1.0 \times 10^{-15}`$ with the kink 0.27 of a step from the nearest node, value error $`6 \times 10^{-16}`$, clock within $`4 \times 10^{-11}`$, $`J_*`$ = 0.226316 against 0.226316); on (E1) the two paths' $`\mathcal B`$ within $`10^{-10}`$ and $`\delta_{\mathrm{top}}`$ within $`10^{-7}`$ (basis: a smooth top is located in double precision to about $`2.5 \times 10^{-10}`$ in position, while its value is then exact to round-off, § 12, P12; the scored bar on the position is 0.005) | a top sought as a zero of $`P'_J`$ by Newton: at a kink there is none (derived); the clock's end found by a minimizer of the profile over a bracket that reaches past the top: $`J_*`$ = 0.146 on the toy against 0.226 (run) | item 2 |

### 10. Sizes, parallel shape and run rules

| Part | Size |
| --- | --- |
| item 1 | 91 values of $`J`$; path 1 one Newton solve each at 50 and at 80 digits; path 2 per value a scan of ten values of δ and a golden section of about 100 steps, each step one root in $`S`$ at 50 digits |
| item 2 | about 60 values of $`J`$; per value a profile of about $`1.5 \times 10^{4}`$ values of δ, each one cubic and its roots, on two paths; reading (b) on 21 × 21 starts at the same values and the string at 6 of them (40 images, at most $`4 \times 10^{4}`$ steps); a bisection on $`J_*`$ per reading |
| item 3 | one series in sympy; 72 relaxations in one variable at 40 digits |
| item 4 | the symbolic identities; 2,000 rational instances; 9,000 and 4,800 local minimizations in three variables for C-8; $`10^{6}`$ enumerations in double precision for C-9; 16 plants |
| item 5 | about $`2 \times 10^{4}`$ orientation averages on the 56³ grid ($`\lambda_c`$, path A, path B, the anchor), the scored numbers again on the 80³ and 112³ grids, the reduced path's adaptive integrals at the scored points |
| controls | closed forms and toys, smaller than the items |

**Parallel shape:** one process with one thread (the numerical libraries held to one thread), the controls first, then items 1 to 5 in order. The reason: the whole run is desk-sized, so a pool would save nothing worth its cost, and one process keeps the order of the floating-point operations fixed, so a rerun is identical bit for bit.

| Run Rule | Standard |
| --- | --- |
| the review | its md5 checked against the pin before the first step |
| scripts | copied and hashed at the launch; the hashes in the summary |
| controls | run before the items; at most three tries; between tries only a defect of a script changes, never a bar, a reading or a seed; each change logged |
| seeds | those of § 5, drawn once |
| a code fault | an exception, or a value that is not finite where a finite one is required: a guard is written, changing no arithmetic of an evaluation that did not raise, and the whole run repeats from the start; both reads are kept; the record is the second read when every number the first completed is identical in the second, the first otherwise, with the differences listed |

### 11. Questions open to the author

| # | Question | Default |
| --- | --- | --- |
| 1 | Is the δ of Eq. (1) to be read as M5's working δ, and if so with $`Q`$ as M5's traceless spatial block as it stands or rescaled to $`S = 1`$, and with which kinetic term: the action of record, under which a uniform turning state has no charge, or the regularization stack, whose kinetic term is the review's (§ 7)? | no identification in this task; the map of § 7 as stated, read by M5.71.2 |
| 2 | Is the barrier of 0.177 the top of the profile minimized over $`S`$ at each δ, globally and with no bound on $`S`$? | yes (§ 3); the profile with $`S \ge \delta / 3`$ and the saddle reading printed |
| 3 | At which λ do +0.053 and +0.075 hold? | the points of Fig. 5 b at λ ≥ 0.25 |

### 12. Plan-time probes

Run on toys, constructed problems and symbols only, local and not tracked; no number of the review was computed: no minimization of its potential, no profile on its chart, no count over its random quartics, no quadrature at its parameters.

| # | Read | Consequence |
| --- | --- | --- |
| P1 | toy A at $`10^{-12} \le J \le 10^{-3}`$: Newton at 50 digits within $`1.3 \times 10^{-51}`$ relative of the closed cubic; the relaxed quartic by sympy, 7/460, the closed form; toy B: slope 0.33333 of $`\ln \delta`$ against $`\ln J`$, $`\Omega / (c J)^{1/3}`$ = 1 | path 1 of item 1 and its bars (C-2, C-6) |
| P2 | the symmetric curved well with $`a`$ = 0.8, $`b`$ = 3: Newton from a grid finds the two minima and the saddle (index 1, energy 1); the straight segment tops at 2.92 | the failing input of C-5 |
| P3 | planted degree-eight potentials: the middle-pair target (−1, 0, 0, 1) found as 1+2+1 from 12 of 12 starts, the four distinct target as four distinct from 12 of 12; targets split by $`10^{-3}`$ and $`10^{-4}`$ read four distinct; (E9) on a constructed quartic recovers $`(x, y, z)`$ to round-off | the grouping bar $`10^{-5}`$ of the spread; C-8, C-9 |
| P4 | the isotropic moment on the grids 24³ and 56³ within $`6 \times 10^{-14}`$ of the closed form at λ = 0.17; the grids 24³, 40³, 56³ and the reduced path on the weight $`e^{2.7 \mathsf T_{zz}}`$ within $`10^{-13}`$ | C-11 (a), (b); not tested: the weights of the review's nematic states, whose convergence C-11 (c) reads at the run |
| P5 | a toy ensemble of 30 vectors in two dimensions, symmetric in $`q`$: path B (E12) 0.0688626; path A relative gaps $`1.2 \times 10^{-4}`$, $`1.7 \times 10^{-6}`$, $`2.9 \times 10^{-7}`$, $`4.0 \times 10^{-5}`$ at the windows 0.003, 0.01, 0.03, 0.1 | path B decides; C-12 (a) compares at 0.03 with the bar $`3 \times 10^{-6}`$ |
| P6 | toy A with the offset −0.5, ten starts off the law: the first revision's path 2 (a two-variable simplex, superseded by P10) with its energy at 50 digits within $`5.3 \times 10^{-9}`$ to $`5.5 \times 10^{-9}`$ of δ at $`J = 10^{-12}`$ and $`10^{-3}`$; with its energy in double precision $`6.1 \times 10^{-4}`$ at $`10^{-12}`$, $`9.4 \times 10^{-8}`$ at $`10^{-3}`$; a minimizer that returns its start, $`4.7 \times 10^{-2}`$ or more | the energy at 50 digits; the failing inputs of C-2 and C-3 |
| P7 | a separable sextic plant at the middle-pair spectrum (−1.2, 0.1, 0.1, 1.0): projected gradient $`1.2 \times 10^{-16}`$, Hessian values 0.34, 1.00, 2.65 on the hyperplane, 12 of 12 nearby starts return to it | the middle-pair and edge-pair plants of C-8 |
| P8 | the asymmetric well of C-5 with 40 images: the string's top at energy 1.010536 against the closed 1.011282, polished by Newton onto the closed saddle to round-off | C-5's bars |
| P9 | a first kink toy without the charge term, its kink on a grid node: top at the node, value 0 | superseded by P11 (the refinement was never exercised and the toy had no minima) |
| P10 | toy A with the offset −0.5, path 2 as revised in § 2 ($`S`$ relaxed at 50 digits, golden section in $`\ln \delta`$): relative errors of δ $`1.2 \times 10^{-20}`$, $`1.4 \times 10^{-21}`$, $`8.7 \times 10^{-22}`$, $`3.2 \times 10^{-22}`$ and of $`S - 1`$ $`2.5 \times 10^{-20}`$, $`2.9 \times 10^{-21}`$, $`1.7 \times 10^{-21}`$, $`6.4 \times 10^{-22}`$ at $`J = 10^{-12}, 10^{-9}, 10^{-6}, 10^{-3}`$; the two-variable simplex on the energy cast to a double: $`S - 1`$ off by $`1.9 \times 10^{-2}`$, $`1.1 \times 10^{-3}`$, $`8.5 \times 10^{-6}`$ at the first three | path 2 of item 1; the failing input of C-3 |
| P11 | the toy of C-14 on a grid of step $`10^{-4}`$ from 0.02 to 1.6: at $`J`$ = 0.01 and 0.1 the top a kink found by Brent's method at 0.3713730000000 (error $`1.0 \times 10^{-15}`$), the nearest node 0.27 of a step away, value error $`5 \times 10^{-16}`$ and $`6 \times 10^{-16}`$, the clock at 0.0483489846 and 0.2158375616 against 50-digit roots 0.048348984639 and 0.215837560755; $`J_*`$ by the continuation of § 3 (step 0.005, bisection to $`10^{-6}`$) 0.226316 against the closed 0.226316, confirmed by the fold condition of its branch; a minimizer of the profile over $`[\delta / 2, 2 \delta]`$ gave 0.146 | C-14; the continuation rule of § 3 |
| P12 | a smooth top located by a bounded maximizer in double precision: position errors $`2.5 \times 10^{-10}`$ and $`2.7 \times 10^{-10}`$, value exact to round-off | C-14's position bar $`10^{-7}`$ |
| V1 to V5 | symbols (sympy): every stationary point of the chart with δ ≠ 0 has $`B (9 S^2 - \delta^2) = 0`$; the tilt's inertia of § 2; (E8) in a parametrization of $`u_2`$ written for this check, with the cross term 0 and the printed form recovered with the double value at $`x`$; $`\partial (p_2 p_3) / \partial \lambda_i`$ keeps $`F`$ cubic and $`p_5`$ makes it quartic; the isotropic spinodal 2/15 (1/5 in the $`P_2`$ normalization) | § 3's argument; § 2's argument; § 5's identity; C-7; C-11 (d) |

### 13. Not blind

A reproduction is never blind: every number of the review was read before this plan was written, from its text and figures (the λ values of Fig. 5 b among them). While the definitions were fixed, these were worked by hand or in symbols on the review's chart and potentials, none of them a scored number: that the chart's static minimum sits at $`S = 1`$ for the textbook constants (the uniaxial stationary values 1 and $`-\tfrac{2}{3}`$); that the frozen coefficient of $`\delta^4`$ is $`C/16`$ by inspection of $`(C/4)(\mathrm{tr} \ Q^2)^2`$; the factor $`\tfrac{2}{3}`$ between the two normalizations of the anchor, and the arithmetic of § 6 that the review's own bar on $`t_{NI}`$ implies its $`P_2`$ one; the stationary points of the chart in symbols (V1) and the oblate point $`(\tfrac{1}{3}, 1)`$ at $`-\tfrac{4}{27}`$ against the vacuum's $`-\tfrac{7}{16}`$ (used in C-4), which show that no saddle sits near the review's δ ≈ 0.71; the identity (E8) and the printed form of 4a (iii) in symbols (V3); and the decimal of −17/240 against the review's −0.0709 (§ 4). What guards against tuning toward the review's numbers: the methods, the grids, the tolerances, the readings, the seeds and the words were fixed here, before any run; the reading of the barrier was chosen by the argument of § 3, written before any profile on the review's chart existed; each control's known answer is a closed form or a toy, not a number of the review; and the deciding path of each item was chosen here, not after the results.

### 14. Not computed

| Item | Why |
| --- | --- |
| a five-component reading of item 1 | off the chart the clock point is a saddle along tilts (§ 2), as the review states |
| the fixed-determinant arm of Sec. 5, its 1+1+2 example and its Hessian values; the degree-five and degree-six arm of Fig. 3 | no task of the series builds on them; M5's potential is not of fixed determinant |
| the constructed stationary points "up to e = 30"; the degree-eight argument | the meaning of e is not stated; the argument is a proof, not a computation |
| the ratio 0.209 at δ = 1.33, the lumps and the band of the clumping instability (Sec. 6) | not built on by M5.71.2 or M5.71.3 |
| the capstone's card in the log chart (the weight β, its crossover and ceiling) and the escape of the charge as $`1/R`$ (Sec. 6) | the log chart of the author's volume and an extension the review declares as such; not in the series |
| the value −0.031 of the mean-field form "in $`q_2`$" (Sec. 7) | the conversion from the mean-field variable to $`q_2`$ is not stated |
| the tuning constant 5.31 and its extrapolations (Sec. 7) | not built on by the series |
| the dispersion of Sec. 8, the SO(4) example of Sec. 10, Secs. 9 and 11 to 13 | exact or hypothesis statements, or other media; not in the list |
| any number in M5's units | § 7 |

## The author's answer on the map of the split (2026-12-14 UTC)

Question 1 of § 11 went to the author in the results post of [M5.70](m5_70_task_details.md), in its first part (the map of the review's δ to M5's δ). The answer ([discussioncomment-20375900](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20375900); [thread record](m5_32_convo.md); evidence, not resolution): the review's chart has "the vacuum at S = 1, so its δ is the difference of the two minor eigenvalues in units of the long-axis order", and with the spatial block of M5's vacuum read the same way, linearly in the eigenvalues, the review's δ is $`3 \delta / (2 - \delta)`$ of M5's, about $`\tfrac{3}{2}`$ of it; the log chart of the author's volume gives another map; "This is my reading (H), not a derived statement."

What it settles: of the two readings of the scale that § 7 left open, the author's is the block rescaled to $`S = 1`$. What it leaves open: the second half of question 1, which kinetic term the charge $`J`$ is read on (the action of record, under which a uniform turning state has no charge, or the regularization stack), was not put to the author in that post and stays with its default. Nothing of this plan changes: the task reproduces the review's statements in the review's charts and converts no number to M5; [M5.71.2](m5_71_2_task_details.md) reads the map.

## The author's answer on the barrier (2026-12-14 UTC)

Question 1 of the results post asked which construction gives the review's barrier 0.177 at δ ≈ 0.71 and the clock's end near 0.7. The answer ([discussioncomment-20400517](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20400517); [thread record](m5_32_convo.md); evidence, not resolution): the two numbers "came from a local minimizer in our draft script that followed one S branch past the jump. That is not a principled construction, and your E4 envelope exposed it. But E4 is also not a barrier: it jumps between disconnected S branches, so it only gives a lower bound. The barrier is your reading (b), the minimax over continuous paths". The author states that every path crosses $`\delta = 3 S`$, whose lowest point is the saddle $`(S, \delta) = (\tfrac{1}{3}, 1)`$, and gives corrected values, which the review's version 2.0 prints in its Sec. 6 with the relaxed profile's values beside them as a lower envelope ("OpenWave M5.71.1 found these envelope values").

The corrected values beside the saddle reading that this task printed (reading (b) of § 3, stored in the [summary](../data/m5_71_1_summary.json) before the answer; [findings](m5_71_1_findings.md)):

| Number | The Author's Corrected Value | Stored Here, Reading (b) |
| --- | --- | --- |
| the barrier at $`J = 0`$ | $`125/432 = 0.28935`$ | 0.28935124 at $`J = 10^{-6}`$; the saddle's own energy 0.28935185 at $`(\tfrac{1}{3}, 1)`$ |
| the barrier at $`J = 0.1`$ | 0.2311 | 0.23109607 |
| the barrier at $`J = 0.3`$ | 0.1325 | 0.13247751 |
| the barrier at $`J = 0.5`$ | 0.0578 | not printed: the 42 charges of the run end at 0.4548 |
| the end of the clock branch | $`J_* \approx 0.79`$ | 0.78849939 |
| the saddle's Hessian values in the $`(S, \delta)`$ chart | $`\pm \sqrt{5} / 2`$ | not printed |

What it settles: the source of the review's two numbers, by the author's statement, and which reading the author takes as the barrier. What does not change: the words of this task were scored against the review's version 1.0 under the reading fixed before the run (the top of the relaxed profile, global in $`S`$), and they stay; the four numbers that read DIFFERS are differences from version 1.0's numbers. That the relaxed profile is a lower bound and not a barrier is the author's statement; this task called its top the barrier because that was its reading of version 1.0's words (§ 3), and it printed the saddle reading beside it. The values not printed here (the barrier at $`J = 0.5`$, the review's value at $`J = 0.02`$, the Hessian values) are read in [M5.71.2](m5_71_2_task_details.md), against version 2.0.

On the case the review marked open (the findings' paragraph on the middle pair at $`c \lt 0`$, by the symbolic route of (E8)), the author wrote that it "agrees with our statement and closes the case we had marked open. We will cite it." The findings reported that case with no word, and no word is added by the answer.

## A later finding on the end of the clock branch (2026-12-15 UTC)

[M5.71.2](m5_71_2_task_details.md) checked the corrected Sec. 6 of the review's version 2.0 with the frozen functions of this task and a second path of its own ([findings](m5_71_2_findings.md) § 9). For the end of the clock branch its two paths did not agree, and it gave the end no word. What its record shows about the number this task printed as reading (b) of the end, 0.78849939 (printed with no word here: the word of the end was the taken reading's, DIFFERS at 0.557655884):

| Fact | Value |
| --- | --- |
| the end point the frozen continuation returned with that number | (−0.4902465, 1.5697893), on the rotor's minimum at that charge (distance $`5.6 \times 10^{-17}`$), 1.29 from the clock's own last point |
| the clock's own fold, by a continuation that accepts only continuous steps | between 0.7866207 and 0.7866213; smallest Hessian eigenvalue $`1.39 \times 10^{-3}`$ at its last point |
| the frozen bisection | started on the bracket from 0.786 to 0.791; its first midpoint, 0.7885, was refused, and the twelve later ones were accepted |
| reading (a) of this task | 0.78661829 |

The frozen `continue_clock_2d` accepts a point when its Newton iteration converges to a stationary point with a positive definite Hessian, and no line of it compares that point with the one the step started from. The end point that carries the printed 0.78849939 lies on the rotor's minimum and not on the clock's: that number is not the end of the clock branch, and its digits beyond the author's "≈ 0.79" are withdrawn as a printed reading. The review's version 2.0 quotes 0.7885 from this task. Nothing else of this task's record changes: the stored summary keeps the number as it was computed, no word depended on it, and reading (b)'s barriers at the charges 0.1 and 0.3 were reproduced by M5.71.2 on two paths. In the table of the section above, the comparison of the author's "≈ 0.79" with this task's reading stands at two digits, with the fold at 0.7866.

On 2026-12-15 (UTC) the author confirmed the fold with a continuation of the author's own, at 0.7866212, and reports that a release candidate of the review (2.1, not read on OpenWave) states the fold as 0.78662 in place of the quoted 0.7885 ([thread record](m5_32_convo.md); evidence, not resolution).

## Candidates for the list

Read from the review's text on 2026-12-13 (evidence, not resolution). The plan fixes the list, gives each number's place in the review, and states what the text leaves open.

| # | Statement In The Review | Its Numbers There | Place |
| --- | --- | --- | --- |
| 1 | the law of the turning vacuum: at a fixed twist charge $`J`$ the minor split opens as $`\delta = \sqrt{J / 2 \Omega_c}`$ and the rate is $`\Omega_c = \sqrt{V_{\delta\delta} / 2}`$, to leading order in $`J`$ | on the textbook potential ($`A = -1`$, $`B = C = 1`$), direct minimization within 0.4 percent for $`10^{-12} \le J \le 10^{-3}`$, the rate within 0.7 percent of $`\Omega_c`$ | Sec. 6, Eq. (1) |
| 2 | the clock branch is metastable: a tumbling rotor branch lies below it at every $`J`$ | an energy of about $`J^2 / 9`$ against $`\Omega_c J`$; a barrier of 0.177 at small $`J`$ in the uniform chart | Sec. 6 |
| 3 | the effective quartic of the minor split, with the long-axis order relaxed, is negative on the textbook potential | $`\kappa = -17/240`$ (computed there as −0.0709), against $`+1/16`$ with the order frozen | Sec. 6 |
| 4 | every quartic potential of the spatial block leaves the minor pair degenerate, so a static vacuum with a zero minor split is the generic case: at a stationary point of a potential of degree at most four in the eigenvalues, at most three eigenvalues are distinct, and below degree eight no symmetric polynomial has a strict minimum with four distinct eigenvalues at fixed trace (both graded exact in the review) | the computed part: a stationary point of a bounded quartic with three distinct eigenvalues, one of them double, is a saddle; for a pair in the middle of the spectrum this rests on a count (no minimum among 9,000 local minima of 1,500 random bounded quartics), with a written proof marked open | Sec. 5 |
| 5 | the shape of the entities sets the minor stiffness and the sign of the relaxed quartic | the stiffness falls to zero at a critical shape of 0.297, 0.314 and 0.320 at three temperatures; the quartic changes sign near 0.23; the anchor $`k_B T_{NI} = 0.22019 \ U`$ in the $`P_2`$ normalization (0.146796 $`U`$ in the review's own) | Sec. 7 |

## What a plan has to settle

1. **The list**, and for each item the exact definition the review uses (the chart of $`Q`$, the normalization of $`\delta`$ and $`J`$, the potential's constants). Where the text does not fix a definition, the plan says so and takes the reading it states, with the other reading printed.
2. **Words fixed before the result**, per item: reproduced within the review's own stated tolerance; differs, with the number; or not reproducible from the text, with what is missing.
3. **Controls that can fail**, each with its failing input: a known closed form that the minimizer must return, a second code path for every number, and for item 4 a potential constructed to have a split minimum, which the counter must find.
4. **What the review's $`\delta`$ is in M5's terms.** The review's split is defined on the traceless order tensor; M5's working vacuum is $`D = \mathrm{diag}(g, 1, \delta, 0)`$. The plan states the map between the two, or states that the review does not fix it; [M5.71.2](m5_71_2_task_details.md) reads the same map.
5. **The version.** The review is pinned at version 1.0. A later version is not read into this task; a difference found later is recorded as a dated note.

## What the result could show, under the series' test of value

Neither of the two outcomes of the test of value. A result of this task fixes no number of the field level by itself and predicts no observable on which a level below the field differs from the field; it decides whether the statements the later tasks of the series build on (the law of item 1 above all) hold as written, on code independent of the author's.

## TASK REVIEW (2026-12-14 UTC; approved the same day)

**Task Duration:** 02:33 (from the go to the review; one go)
**Usage Cap Triggered:** NO

**Results.** The run was made twice from the start under the plan's code-fault rule: the first read stopped on a code fault in item 2, a guard was written, and the second read, identical to the first in every number the first had completed, is the record ([findings](m5_71_1_findings.md) § 9). Every control C-1 to C-14 was met at its first try, each with its failing input failing.

| Read | Status |
| --- | --- |
| Item 1, the law of the turning vacuum: REPRODUCED; the split within $`7.7 \times 10^{-5}`$ of the law and the rate within $`1.5 \times 10^{-4}`$ over the 91 charges (the review's ceilings: 0.4 and 0.7 percent), $`\max \lvert S - 1 \rvert = 2.178 \times 10^{-4}`$, $`V_{\delta\delta} = 3/4`$ | ✅ measured, under one reading laxer than the plan's words (the acceptance residual of path 1) |
| Item 2, the clock branch: REPRODUCED at five numbers (the rotated vacuum's energy, the rotor's and the clock's energies at $`J = 10^{-3}`$, the rotor below the clock at the 121 charges read, the barrier at $`J = 0.1`$) | ✅ measured |
| Item 2, DIFFERS at four numbers, both paths agreeing: the barrier at $`J = 10^{-6}`$ 0.173439 against 0.177; the top's position 0.72008 against 0.71; the barrier at $`J = 0.3`$ 0.037803 against 0.043; $`J_*`$ 0.55766 against "near 0.7" | ⚠️ measured; a reading may be the source of the difference |
| Item 3, the relaxed quartic: REPRODUCED; $`\kappa = -17/240`$ exactly, $`+1/16`$ with the order frozen | ✅ measured |
| Item 4, the four exact statements on quartic spectral potentials: REPRODUCED, by the symbolic route and 1,000 rational instances each | ✅ measured |
| The plan's identity (E8) on the case the review marks open (a middle pair at $`c \lt 0`$): held symbolically and in all 178 instances of that case | 🔶 the plan's algebra confirmed by the run, no word |
| Item 5, the shape of the entities: REPRODUCED at all eleven numbers ($`\lambda_c`$ = 0.296779, 0.313942, 0.320100; $`\lambda^*`$ = 0.228515; $`t_{NI}`$ = 0.1467957) | ✅ measured |

**Issues / blockers.**

| Issue | Family |
| --- | --- |
| The double-precision path of item 2 did not converge at the smallest charges in the first read; the guard of the second read accepts a stalled iterate at that path's noise floor (23 points flagged, each within $`1.3 \times 10^{-11}`$ of the other path in δ) | unvalidated instrument |
| The frozen code recorded a barrier of zero for the bounded reading (a) wherever the maximum sat at the end of the interval; no word depends on it, and the findings print the file's value beside the value (E4) defines, computed after the words | artifact read as result |
| The acceptance residual of item 1's path 1 was taken in $`(S, \ln u)`$; read literally, 8 of the 91 points at 50 digits miss the bar by at most a factor 5.3, while all 91 meet it at 80 digits | resolution mistaken for accuracy |
| The barrier at $`J = 0.1`$ and the range of the positive quartic read REPRODUCED under the readings taken and would read DIFFERS under the readings the plan printed beside them | wrong diagnostic for the regime |

**Deviations from plan.** Listed in the [findings](m5_71_1_findings.md) § 10 (36 rows, each with the plan's sentence and its direction). The ones a word rests on: the reading of item 1's acceptance residual, laxer than the plan's words; the guard of the code fault, for points whose method the plan does not fix; the absolute bar on the agreement of the two paths' point energies in item 2; the two rows whose word is the taken reading's where the other reading would give another. Beyond the plan's words in the stricter direction: the two paths' own values of item 5 held within a tenth of the bar. The reader script and its two additions were written after the words.

**Action needed.** The four numbers that read DIFFERS go to the author as a question, with the numbers and the kink at the top, in the next post on the thread. [M5.71.2](m5_71_2_task_details.md) reads the law of item 1 and the map of § 7.

**Scope**: the five listed statements of the review at version 1.0, in the review's own charts and units, under the readings named in the plan and in the findings; it does not license the review's readings of those statements, any number in M5's units, any other statement of the review, or that the review is wrong where a number differs.

**Findings.** Four of the review's five computed statements held on code written on OpenWave from the review's text, with controls that can fail, the clock law among them. The metastability of the clock branch held in its energies, while the barrier's height, position and end differed from the review's numbers by 2 to 10 bars under the reading the plan fixed before the run.

**Research docs created / updated.** [`m5_71_1_findings.md`](m5_71_1_findings.md); [`m5_71_1_summary.json`](../data/m5_71_1_summary.json); the scripts [`m5_71_1_ldg.py`](../scripts/m5_71_1_ldg.py), [`m5_71_1_spectral.py`](../scripts/m5_71_1_spectral.py), [`m5_71_1_maier_saupe.py`](../scripts/m5_71_1_maier_saupe.py), [`m5_71_1_controls.py`](../scripts/m5_71_1_controls.py), [`m5_71_1_run.py`](../scripts/m5_71_1_run.py), [`m5_71_1_report.py`](../scripts/m5_71_1_report.py); the plots [`m5_71_1_clock_law.png`](../plots/m5_71_1_clock_law.png), [`m5_71_1_branches.png`](../plots/m5_71_1_branches.png), [`m5_71_1_spectral_counts.png`](../plots/m5_71_1_spectral_counts.png), [`m5_71_1_shape.png`](../plots/m5_71_1_shape.png); this page; the [roadmap](../m5_roadmap.md).
