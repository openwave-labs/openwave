# M5.73: two checks on the negative values of the M5.70 supplementary read

> Opened 2026-12-14 (UTC) on the author's answer to the results post of the Hessian read of [M5.70](m5_70_task_details.md) ([discussioncomment-20375900](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20375900), 2026-12-14 00:25 UTC; [thread record](m5_32_convo.md)). Roadmap row: [`m5_roadmap.md`](../m5_roadmap.md). The record it checks: [`m5_70_hessian_findings.md`](m5_70_hessian_findings.md), whose supplementary read found negative values of the second variation at the half-integer numbers 3/2 to 23/2.

**Status: run and closed on 2026-12-14 (UTC): the negative values read SURVIVE BOTH under the plan's rule, with one disclosed reading of the plan ([findings](m5_73_findings.md); the review is at the end of this page).** It was planned and staged the same day, audited once and revised. The checks, the bars, the words and the controls of the TASK PLANNING below were fixed before any check ran on a stored file of M5.70; nothing runs before the plan's audit and the user's go. No new solve of a line is made: the checks use known-answer problems, a constructed background and the stored files of M5.70.

## TASK PLANNING (2026-12-14; staged: the words are fixed before any check)

This section governs the run. Its object is the supplementary read (S-READ) of M5.70 at the half-integer numbers 3/2 to 23/2 ([findings](m5_70_hessian_findings.md) §§ 2, 5 to 7): its NEGATIVE units at the ten coupled keys and its printed units at zero coupling. The record of M5.70 reads NOT READ at every unit and is not changed by this task. The author's answer of 2026-12-14 is evidence, not resolution. The author's two checks are read as: check 1, the known answer, in two parts, A (the count, § 2) and B (the assembly, § 3); check 2, the kinetic norm, whose outcome the record already holds, printed for every stored vector (§ 4). Equations (E1) to (E6) and the kinetic forms (K1) to (K3) are this plan's; equation numbers below 30 name the task page and amendment 2 of [M5.70](m5_70_task_details.md); the keys H-1 to H-10 and H0-1 to H0-3 are the read's (findings § 5).

**Audits.** The plan was audited once in a fresh context: 3 blockers, 3 major and 4 minor findings, all folded; a check of the revision in a fresh context found 1 major and 1 minor point, also folded (at the end of this paragraph). The first blocker: the bar of B (i) on the values, $`10^{-10}`$, sat at the float floor of grids conditioned like the read's finest, so a round-off miss would have read NOT MET; its fix: the floor measured on such toy grids ($`7.1 \times 10^{-11}`$), the bar set at $`10^{-8}`$, and a miss on values alone with equal counts reading NOT DECIDED (§ 3). The second: the known answer of the independent evaluation of B (iii) covered the quartic term only, while every stored background holds the pin and every coupled key the regular term; its fix: two parts added to C-3, the evaluation at $`H = 1`$ against the closed-form blocks of B (i), and the regular term's path against a 40-digit evaluation at half-gaps down to $`10^{-10}`$, each with a failing input, run on toys (§ 8). The third: the kinetic norm's outcome is decided by the stored contents before the run; its fix: the kinetic norm is a print, not a check with a word, and the words rest on A and B (§§ 4, 6). The major findings: a later answer of the author no longer changes a word (§ 6); A not met reads NOT DECIDED, since A does not test the assembly (§ 6); the amplitudes of B (iii) are scaled to each vector and laid in half decades, shown on the audit's sharpened analog (§ 3). The minor ones: the wording of § 12 and of the license of SURVIVE BOTH, the value step's window and the profile's hash (§ 3). On the revision: NOT MET of B (iii) asked only that two adjacent amplitudes agree, so two top rungs near 1 cut off by noise could have read it; it now also asks their mean to lie more than $`10^{-3}`$ from 1, and every other case reads NO PLATEAU (§ 3). The minor point: C-3 (d) and (e) now state what their references are and run on B (iii)'s scaled ladder (§ 8), and § 12 states what was read from the stored files.

**Scope.**

| Part | In This Task | Not In This Task |
| --- | --- | --- |
| checks | check 1 in two parts: A, the count at the author's operators (§ 2); B, the half-integer assembly where the vectors live: (i) a constructed background with a closed form and (iii) the energy along the stored negative vectors (§ 3); check 2, the kinetic norm from the stored contents, a print (§ 4) | candidate (ii) of § 3 (an element-wise comparison on the stored backgrounds); a kicked relaxation; any new solve of a line |
| object | S-READ's NEGATIVE units at ν = 3/2 to 23/2 (110 units, keys H-1 to H-10) and the printed units at zero coupling (33, keys H0-1 to H0-3) | the record's words; the integer numbers and ν = ½, where S-READ has no value below $`-10^{-6}`$ |
| backgrounds | the read's stored continued profiles at the wall 8: grid C at every half-integer number from 3/2, grids B and C′ at 3/2 and 23/2; one constructed background on the five grids | a continuation run again; grids A and B′ in B (iii); the walls other than 8 |
| code | the read's code imported unchanged (functions named in §§ 2 to 4); new code in one script | any change to the scripts or the stored files of M5.70 |

**Definition of done.** A and B each have their word of § 6, or no word with the control of § 8 that was not met; the negative values have one word of § 6; every print of §§ 4, 5 and 7 printed; the summary JSON, the findings page and the figure written; the doc checker clean on every touched page; on DO NOT SURVIVE only, the dated note of § 6 appended to the findings of M5.70.

**Gating.** The plan's independent audit with its findings folded, then the user's go. Nothing waits on the author: every question of § 10 carries a default that lets the task run.

**Run budget.** No new solve and no continuation; the sizes, in counts, are in § 9: one process for the controls, A, B (i) and the norm print, then a pool of at most 12 single-threaded processes for B (iii), one per background.

**Blindspot pass.** The recurring failure families, read against this task's instruments:

| Family | Risk Here | Answer |
| --- | --- | --- |
| unvalidated instrument | the independent energy evaluation of B (iii), the closed form of B (i), the routine of the norm print are new code | each meets a closed-form, 40-digit or synthetic known answer before it reads a stored file (C-2 to C-4), the evaluation in each of its three terms (the quartic, the pin, the regular term), with a failing input run on a toy at plan time (§ 11) |
| artifact read as result | a negative value of the assembled block that is not a value of the discrete functional; a vector recomputed on a background other than the read's | B (iii) measures the energy of IE-G along each vector apart from the assembly; the stored value and content must be reproduced before a vector is read (NOT REPRODUCED) |
| unfalsifiable check | a known answer met by any input; the kinetic norm, whose sign pattern is known before it runs (§ 12) | every check with a word has a failing input that fails on a toy (§ 11); the kinetic norm is a print with no word, and the prints that cannot fail are listed as prints (§ 6) |
| resolution mistaken for accuracy | five grids that agree with each other but not with the disk; a ratio read at one amplitude; a bar at the float floor | A's bar is the exact disk value with the grids' own spread, the spread capped; B (iii) reads a plateau over a ladder of five decades scaled to each vector, never one amplitude; B (i)'s value bar is 140 times the floor measured at the read's conditioning |
| ceiling-to-point creep | a ratio of 1 along a vector read as the lowest value of the operator | B (iii) MET says that IE-G's second variation at that background has a direction with that quotient, so its lowest value lies at or below it; nothing on the continuum operator or on multiplicities beyond the vectors read |
| wrong diagnostic for the regime | the author's operator has half-integer centrifugal order, the block's combinations have integer lab orders ν ∓ ½ at the axis (§ 3); a sign per entry for a form that has none | A is read for what it tests (the count at half-integer order); B (i) tests the block at its own lab orders; (K3), which has no sign per entry, is not computed from contents (§ 4) |

**Consumers.**

| Consumer | What It Reads | Instrument Check It Needs |
| --- | --- | --- |
| the author's decision on a kicked relaxation at 3/2 | the word on the negative values; per coupled key the vector of positive kinetic norm with its number, value and bracket | A (C-1), B (C-2, C-3), the norm print (C-4), the run rules (C-6) |
| a dated note on the [findings of M5.70](m5_70_hessian_findings.md), on DO NOT SURVIVE only | the check named and the units it marks | the rule of § 6 |
| the results post on the thread | the words, the answer of § 5, the prints of § 7 | all of § 8 |

**Research body.** The script `m5_73_checks.py` in [`../scripts/`](../scripts/) (the controls, A, B (i), B (iii) with its independent evaluation, the norm print, the words, the summary; it imports [`m5_70_hessian.py`](../scripts/m5_70_hessian.py), [`m5_70_radial.py`](../scripts/m5_70_radial.py), [`m5_70_regular.py`](../scripts/m5_70_regular.py) and [`m5_68_radial.py`](../scripts/m5_68_radial.py) unchanged); the summary `m5_73_summary.json` in [`../data/`](../data/); the findings `m5_73_findings.md` beside this page; one figure, `m5_73_energy_ratio.png` in [`../plots/`](../plots/), the ratio (E4) against the amplitude for every vector read with the failing input's beside it, since the plateau is B (iii)'s result. The recomputed vectors stay local under `research/checkpoints/m5_73/run/`, with a manifest.

### 1. The object

| Read Of S-READ | Units | Lowest Value Per Unit On C |
| --- | --- | --- |
| NEGATIVE, H-1 to H-10, ν = 3/2 to 23/2 | 110 | from −877.7 (H-10, 3/2) to −0.2417 (H-9, 23/2) |
| printed only, zero coupling, H0-1 to H0-3, ν = 3/2 to 23/2 | 33 | from −0.2222 (3/2) to −0.4575 (23/2), the three δ within $`10^{-4}`$ |

In every one of these 143 units the end files hold the lowest values below $`-10^{-6}`$ on B, C and C′ (up to three complex values per side) and the contents (29) of their vectors on C; the count below $`-10^{-6}`$ on C is 4, 8 or 12 real directions (two, four or six complex values), so in 102 units the fourth to sixth values were not bisected and their vectors not stored (findings §§ 5, 6).

### 2. Check A (check 1, part one): the count at the author's operators

**The author's words** (point 1 of the answer): for $`-\nabla^2 + m^2/\rho^2`$ on the disk of radius 8 with the wall held, "the values are (x/8)² with x the zeros of J_m"; "This tests the half-integer assembly at the axis, where your lowest vectors live (mean radius 0.004 to 0.15), and it can fail."

**Definitions.** With $`j_{m,k}`$ the $`k`$-th positive zero of the Bessel function of order $`m`$:

```math
L_m u = -\frac{1}{\rho} \left( \rho u' \right)' + \frac{m^2}{\rho^2} u \ \text{ on } [0, 8] , \qquad u(8) = 0 , \qquad \mu_{m,k} = \left( \frac{j_{m,k}}{8} \right)^2 \qquad (E1)
```

| Order | k | Zero, Elementary Form | Value (Exact, First 9 Digits) | The Author's Number | Exact Minus The Author's |
| --- | --- | --- | --- | --- | --- |
| ½ | 1 | π | 0.154212569 | 0.15421 | $`2.6 \times 10^{-6}`$ |
| 3/2 | 1 | 4.49340946, the first positive root of $`\tan x = x`$ | 0.315480134 | 0.31548 | $`1.3 \times 10^{-7}`$ |
| 3/2 | 2 | 7.72525184, the second positive root | 0.932492437 | 0.93248 | $`1.2 \times 10^{-5}`$ |
| 7/2 | 1 | 6.98793200, the first zero of the spherical Bessel function of order 3 | 0.762987401 | 0.76299 | $`-2.6 \times 10^{-6}`$ |

The zeros are computed in 50 digits two ways (mpmath's `besseljzero`; the elementary forms by root finding), which agreed within $`5 \times 10^{-51}`$ at plan time (P1). Three of the author's numbers are the exact values rounded to five digits; the second at 3/2 lies $`1.2 \times 10^{-5}`$ below the exact value, more than half a unit of its last digit. The bar is therefore set against the exact values, and the author's four numbers are printed beside them with no word (question 3).

**Method.** On each of the five grids of the read (A, B, C, B′, C′, the axis node and geometric radii to the wall 8), the operator built by [`scalar_blocks`](../scripts/m5_70_hessian.py#L2754) with the order $`m`$ = ½, 3/2, 7/2 and no potential (the axis node held at $`m \ne 0`$, the wall held), unchanged; the counts by [`count`](../scripts/m5_70_hessian.py#L987) (the Schur recursion (26), Jacobi scaling); the values by [`value_wide`](../scripts/m5_70_hessian.py#L2795) (bisection on the count to $`10^{-9}`$ of the value), unchanged. Read: the lowest value at each order and the second at 3/2 (the author's four), on every grid; the counts at $`(1 - 10^{-2}) \mu_{m,k}`$ and $`(1 + 10^{-2}) \mu_{m,k}`$ for the same four.

**The bar** (A1 and A2, both on every one of the four values):

| Part | Rule | Against | Basis |
| --- | --- | --- | --- |
| A1 | the counts at $`(1 \mp 10^{-2}) \mu_{m,k}`$ are $`k - 1`$ and $`k`$ on all five grids | the exact values of (E1) | the margin $`10^{-2}`$: on toy grids of the spacing of grid A (650 radii from $`10^{-6}`$) the largest relative error of the four values was $`1.3 \times 10^{-3}`$, eight times inside it (P2b); on a toy about five times coarser than A the margin was exceeded and the count missed (P2): the margin is a property of the grid, shown on the same operators |
| A2 | $`\lvert \mu_{\mathrm C} - \mu_{m,k} \rvert \le e`$ with $`e = \lvert \mu_{\mathrm C} - \mu_{\mathrm B} \rvert + \lvert \mu_{\mathrm C} - \mu_{\mathrm C'} \rvert`$, and $`e \le 10^{-3} \mu_{m,k}`$ | the exact value, with the grids' own spread of the same value as the allowance | the rule of C-22-disk of M5.70, the one of its numbering checks that was met; each value judged by its own spread, so no allowance is taken from other values (the fault of C-21 in M5.70, findings § 2); the cap $`10^{-3}`$: on toys of the densities of B, C and C′ the spread was $`8.0 \times 10^{-5}`$ to $`2.5 \times 10^{-4}`$ of the value and held the exact value every time (P2b) |

**Printed, no word.** The relative error of every value on every grid; the author's numbers beside the exact ones; the float64 bisection of each value on C against the same bisection on a 40-digit count ([`count_mp`](../scripts/m5_70_hessian.py#L2779)), the comparison whose bar failed in M5.70 (P2b: at most $`7.6 \times 10^{-14}`$ on toys).

**The inputs that fail it** (C-1, run on toys at plan time, P2): (F-A1) the order $`m - \tfrac{1}{2}`$ in place of $`m`$, the lab number of the lower combination of § 3 put in place of the co-rotating number: at $`(1 - 10^{-2}) \mu_{m,1}`$ the count reads 1 where 0 is due, and the lowest value moves by 17 to 41 percent; (F-A2) the count without the Schur update: 0 at both shifts.

**What A shows, and what it does not.** It shows that the count, the bisection and the held axis node of the read handle a centrifugal term of half-integer order on the read's grids, where the state behaves as $`\rho^{m}`$ at the axis ($`\rho^{1/2}`$ at $`m`$ = ½, with an unbounded derivative). It does not test the assembly (20): `scalar_blocks` is a scalar assembly of its own, and the four-entry block does not reduce to $`L_m`$ at half-integer $`m`$ on any background (the row "the action" of the record's table below; § 3: at the axis its combinations carry the integer lab orders ν ∓ ½). A not met therefore reads NOT DECIDED for the negative values, with a note limited to the count (§ 6).

### 3. Check B (check 1, part two): the half-integer assembly where the vectors live

**What the block holds, from (20).** The half-integer block holds the four antiperiodic entries $`a_{13}, a_{23}`$ (pair plane to director) and $`a_{01}, a_{02}`$ (pair plane to time), with $`D_\varphi \tilde M / \rho = (i \nu Z + \tfrac{1}{2} [J, Z]) / \rho`$. On these entries $`\tfrac{1}{2} [J, \cdot \ ]`$ turns the pair index by the half generator ([`kc_matrix`](../scripts/m5_70_hessian.py#L166): $`(a_{o1}, a_{o2}) \to \tfrac{1}{2} (-a_{o2}, a_{o1})`$ for $`o`$ = time, director), whose eigenvalues are $`\pm \tfrac{i}{2}`$:

```math
i \nu Z + \tfrac{1}{2} [J, Z] = i \left( \nu \pm \tfrac{1}{2} \right) Z \quad \text{for } (a_{o1}, a_{o2}) \propto (1, \mp i) , \qquad U(\tfrac{\varphi}{2}) \ \mathrm{Re} \left[ Z e^{i \nu \varphi} \right] U(\tfrac{\varphi}{2})^{\mathsf T} \ \text{ has the lab numbers } \nu \pm \tfrac{1}{2} \qquad (E2)
```

So a co-rotating half-integer number ν holds two lab numbers, ν − ½ and ν + ½, both integers: 0 and 1 at ν = ½, 1 and 2 at 3/2, 3 and 4 at 7/2, 11 and 12 at 23/2. The reason is the background's frame: $`U(\varphi / 2)`$ turns the pair plane by half the angle, which adds $`\pm \tfrac{1}{2}`$ to the number of a pair index. Near the axis a combination of lab number ℓ behaves as $`\rho^{\ell}`$; the axis node is free only in the combination of lab number 0 ([`axis_basis`](../scripts/m5_70_hessian.py#L900): at ν = ½ the pairs $`(a_{o1}, a_{o2}) \propto (1, i)`$, one for each $`o`$; none at ν ≥ 3/2; P8). The author's operator at half-integer $`m`$ is therefore not the structure of the block at the axis; the block's own structure there is two integer lab orders per outside index.

**The candidates, weighed.**

| Candidate | What It Tests | Known Answer Or Prediction | Bar | Failing Input | Taken |
| --- | --- | --- | --- | --- | --- |
| (i) a constructed background with a closed form, on the read's five grids from the axis node out | the map from local Hessians to node blocks (20) at every element from the axis, the co-rotation term on the four entries, the axis combinations, the Hermitian form, the count of complex 4 × 4 blocks | (E3): the discrete values are $`2 \kappa \alpha^2`$ times those of $`L_\ell`$, ℓ = ν ∓ ½, on the same grid, exactly; with the pin, the node blocks in closed form | the counts equal; values within $`10^{-8}`$; node blocks within $`10^{-12}`$ | the co-rotation term dropped; the axis node held at ν = ½ | yes |
| (ii) on the stored backgrounds, each element's block against an independent lab-frame evaluation in extended precision, at the axis and in the core | the element matrices where the half-gap is small | the element matrix of the independent evaluation | per entry, relative | the co-rotation term dropped | no: (iii) tests the same quadratic form along the vectors that carry the negative values, with one energy per amplitude instead of one per entry pair; an element error that leaves those vectors' quotients unchanged cannot make their values negative; (ii) is the first diagnostic of a later plan if (iii) reads NOT MET |
| (iii) the direct test of a negative value on its stored background | whether each stored negative value is a value of IE-G's second variation along its own vector: the local Hessians, the assembly and the vector at once, where the vector lives | $`\Delta E(a) = \tfrac{1}{2} \mu a^2 \lVert v \rVert_{\mathsf G}^2 + O(a^4)`$ | a plateau of (E4) within $`10^{-4}`$ of 1 | the vector of the block assembled with the co-rotation term dropped | yes |

**B (i): the constructed background.** The sector field $`u = \alpha \rho`$, $`s = s_0`$, every other entry at its vacuum value ($`v = e_0 = e_3 = m_{03} = 0`$, the slots at $`g`$ and 1), with $`\alpha = \sqrt{b_0 / 2}`$ (the slope of the closed form at the axis), $`b_0 = \delta / 2`$, δ = 0.03, $`s_0 = b_0`$; on it the weak pair's half-gap is $`\alpha \rho`$, from about $`3 \times 10^{-10}`$ at the first Gauss point to 0.69 at the wall, and the pair stays below the director's eigenvalue (the plane rotation of the local Hessian stays defined). With κ = 1 and $`H = K = 0`$ (the quartic alone), the second variation in the four entries, written with the combinations $`c_{o,\pm}`$ of (E2) and checked in symbols at plan time (P3):

```math
z^{\mathsf H} \mathsf H_\nu z = 4 \pi \kappa \alpha^2 \sum_{o, \pm} \int_0^8 \rho \ \mathrm{d}\rho \left( \lvert c_{o,\pm}' \rvert^2 + \frac{(\nu \pm \tfrac{1}{2})^2}{\rho^2} \lvert c_{o,\pm} \rvert^2 \right) + 2 \pi \kappa \sum_o \Big[ 3 \alpha^2 \left( (2 \nu + 1) \lvert c_{o,+} \rvert^2 - (2 \nu - 1) \lvert c_{o,-} \rvert^2 \right) \Big]_0^8 , \qquad z^{\mathsf H} \mathsf G_\nu z = 2 \pi \sum_{o, \pm} \int_0^8 \rho \ \lvert c_{o,\pm} \rvert^2 \ \mathrm{d}\rho \qquad (E3)
```

The boundary term vanishes: the wall is held, $`c_{o,+}`$ (lab order ν + ½ ≥ 1) and, at ν ≥ 3/2, $`c_{o,-}`$ are held at the axis, and at ν = ½ the free combination $`c_{o,-}`$ carries the coefficient $`2 \nu - 1 = 0`$. On linear elements with the six Gauss points the boundary term telescopes exactly, so the discrete values of the assembled block are $`2 \kappa \alpha^2`$ times the discrete values of (E1) with $`m = \nu \mp \tfrac{1}{2}`$ on the same grid (the axis free at order 0 only), each value once for the time and once for the director, to round-off. The values of (E1) are taken from a tridiagonal count written in the new script (C-2). The outside eigenvalue (1 or $`g`$) does not enter (E3). With $`H = 1`$ (κ = 1, $`K = 0`$, the functional at zero coupling) the pin adds, at each Gauss point and per entry $`(p, o)`$, the closed-form term $`4 H (\lambda_p - d_p) / (\lambda_p - \lambda_o)`$ (the second derivative of $`(\lambda_p - d_p)^2`$ along a mixing entry, with $`\lambda_o = d_o`$ on the slots at the vacuum), $`\lambda_p = s_0 \pm \alpha \rho`$; the node blocks then have a closed form, written in the new script apart from the jets.

| Part | Rule (Every Half-Integer Number ½ To 23/2, The Five Grids) | Basis (P4) |
| --- | --- | --- |
| B-i-1 | at $`H = 0`$: the count of the assembled block in real directions equals $`4 \sum_\ell n_\ell (\sigma / 2 \kappa \alpha^2)`$ at every shift of a fixed set (the midpoints between consecutive distinct known values up to the twelfth, and 25 shifts geometric from half the lowest known value to the twelfth, none within $`10^{-6}`$ of a known value), $`n_\ell`$ the reference count; the three lowest complex values, bisected on the count ([`bisect_value`](../scripts/m5_70_hessian.py#L1054), to $`10^{-13}`$), within $`10^{-8}`$ relative of $`2 \kappa \alpha^2`$ times the reference values (the reference bisected to $`10^{-13}`$); a miss on the values alone, with the counts equal on every grid, reads NOT DECIDED for B, not NOT MET | the counts equal at 33 shifts at ν = ½, 3/2, 7/2, 23/2 (400 radii from $`10^{-6}`$, P4); the float floor of the value comparison measured on toy grids conditioned like the read's finest (F1): $`7.1 \times 10^{-11}`$ at ν = ½ on 2900 radii from $`10^{-7}`$ and on 2200 from $`10^{-5}`$, at most $`1.2 \times 10^{-12}`$ at ν ≥ 3/2, $`2.8 \times 10^{-12}`$ on 1400 and 700 radii; the bar is 140 times the floor; the failing input moves the lowest value by $`7.2 \times 10^{-2}`$ at the least, $`7 \times 10^{5}`$ times the bar |
| B-i-2 | at $`H = 1`$: every node block of the assembly within $`10^{-12}`$ of its largest closed-form entry, every coupling block likewise, and the axis node block after the reduction of amendment 2 § IV likewise | on the toy: $`5.6 \times 10^{-15}`$, $`2.6 \times 10^{-16}`$ and $`10^{-17}`$ at the most |

Printed beside B-i-1: the lowest values against the continuum values $`2 \kappa \alpha^2 (j_{\nu \mp 1/2, 1} / 8)^2`$ with the five grids' spread, as in A, and the largest entry coupling the pair-to-director with the pair-to-time entries in every block (on the toy exactly zero). The code read: [`local_hessians`](../scripts/m5_70_hessian.py#L760), [`block_matrices`](../scripts/m5_70_hessian.py#L1442) and `block_matrices_extra` (the axis held), unchanged.

**B (i)'s failing inputs** (C-2, run on the toy): the co-rotation term dropped on the four entries (`kc_matrix(1, 0)`): the counts differ and the lowest values move by 7 to 71 percent at ν = 23/2 to ½, and the node blocks by 0.16 to 1.45 of their largest entry; at ν = ½ the axis node held: the counts differ and the lowest value moves by 7.6 percent.

**What B (i) can show about a background with a core, and what it cannot.** It shows that the read's code turns local Hessians into node blocks correctly on the read's grids from the axis node out, for every input row of the local Hessian (the entries through the pin, their radial derivatives and $`D_\varphi Z / \rho`$ through the quartic), at half-gaps from about $`10^{-10}`$ to order one, with the axis combinations and the holding of (E2); and that the count is right on complex 4 × 4 node blocks. It does not show that the local Hessians of the stored backgrounds are right: there the core saturates, the trace and the slots vary, and the A2 term acts; those were checked pointwise by S-25d and on a synthetic background by C-25 of M5.70 (findings § 3). Nor does it show that a stored negative value is a value of IE-G: that is B (iii).

**B (iii): the energy along each stored negative vector.** For each vector read, on its own stored background:

| Step | Rule |
| --- | --- |
| background | `backgrounds/<id>/profile_continued.npz` of the read, loaded with `allow_pickle=False`, its sha256 against the end file's `continuation.profile_sha256` (the continued profile, the background the read used; the end file's `source.sha256_profile` names the stored end before the continuation and is not the file read); the key's configuration from the end file; nothing continued or solved |
| block | the local Hessians and the half-integer block at the vector's number by the read's code, unchanged |
| value | the end file's value $`\mu`$ (full precision, bisected in the read to $`10^{-9}`$ of itself); the counts at $`\mu (1 \mp 10^{-8})`$ must differ by the value's real directions. The closest pair of stored values is $`1.49 \times 10^{-7}`$ relative apart (H-10, ν = 3/2, on C and C′; $`1.50 \times 10^{-7}`$ on B), 15 times the window; a count that differs by two values reads NOT REPRODUCED |
| vector | [`inverse_vector`](../scripts/m5_70_hessian.py#L1151) at $`\mu`$, as the read made it (one factorization, the same seed); on C its content by [`vector_content`](../scripts/m5_70_hessian.py#L1175) against the stored content: $`f_{\mathrm{core}}`$ and each $`f_E`$ within $`10^{-6}`$, the mean radius within $`10^{-6}`$ of itself; otherwise NOT REPRODUCED. A rebuilt vector that landed on the neighbor of a close pair (pair-to-time against pair-to-director, $`f_E`$ near 1 against near 0) fails this test on C; on B and C′, where no content is stored, its quotient lies within $`1.5 \times 10^{-7}`$ of $`\mu`$ either way, far inside the bar of (E4), and its content is printed |
| energy | the change of IE-G along the vector by the independent evaluation below, at the eleven amplitudes $`\pm a_j`$, $`a_j = 10^{-2 - j/2} \ b(\rho_*) / \lVert Z(\rho_*) \rVert_\infty`$, j = 0 to 10: from $`10^{-2}`$ to $`10^{-7}`$ of the background's half-gap $`b = u`$ at the node $`\rho_*`$ of the vector's largest entry, over that entry, in half decades |

```math
M(\rho, \varphi) = U(\tfrac{\varphi}{2}) \left( \tilde M(\rho) + a \ \mathrm{Re} \left[ Z(\rho) e^{i \nu \varphi} \right] \right) U(\tfrac{\varphi}{2})^{\mathsf T} , \qquad R(a) = \frac{\Delta E(a) + \Delta E(-a)}{\mu a^2 \lVert v \rVert_{\mathsf G}^2} , \qquad \Delta E(a) = E(M) - E \big|_{a = 0} \qquad (E4)
```

The independent evaluation, written apart from the jets, `kc_matrix`, the entry map and the assembly of the read: the lab field (E4) on 64 angle samples, $`\tilde M`$ and $`Z`$ linear on each element; $`\partial_\rho M`$ from the element's slope; $`\partial_\varphi M`$ by the spectral derivative of the angle samples (no generator and no co-rotation formula); the density of IE-G at the six Gauss points: $`\kappa \lVert [\partial_\rho M, \partial_\varphi M / \rho] \rVert_F^2`$, the pin from the ordered eigenvalues of the lab field (`numpy.linalg.eigvalsh`), and $`K F_{A2}`$ from `eig_dens` of [`m5_70_regular.py`](../scripts/m5_70_regular.py) (the code of the energy rows, not the read's jets); the change summed per sample against the unperturbed sample, over every element; $`\lVert v \rVert_{\mathsf G}^2`$ from its definition (π times the lumped area times the Frobenius weight). The 64 samples are exact for the second-order change: the lab field's harmonics are at most ν + ½ ≤ 12, the second-order density's at most 26. The run also prints, per vector: the Rayleigh quotient of the assembled block against $`\mu`$; the largest entry of the block coupling the pair-to-director with the pair-to-time entries over its largest entry; the lab perturbation at $`\varphi = 2\pi`$ against $`\varphi = 0`$ (single-valuedness, § 5).

| Word Per Vector | Rule |
| --- | --- |
| MET | two adjacent amplitudes (half a decade apart) both with $`\lvert R - 1 \rvert \le 10^{-4}`$ |
| NOT MET | not MET, and two adjacent amplitudes with $`\lvert R(a_j) - R(a_{j+1}) \rvert \le 10^{-4}`$ whose mean lies more than $`10^{-3}`$ from 1 (a plateau away from 1) |
| NO PLATEAU | every other case, among them a plateau shorter than two adjacent amplitudes and two adjacent amplitudes that agree near 1 but outside the bar: no word on that vector, and B reads NOT DECIDED (§ 6) |
| NOT REPRODUCED | the stored value or content not reproduced (above); not read |

**Why the ladder is scaled and the change is summed per sample.** $`R - 1`$ has two errors: the fourth-order term of the change, which grows as $`(a \lVert Z \rVert / b)^2`$ where the vector lives, and the round-off of the change, which grows as $`a^{-2}`$. The first sets the ladder's top relative to the vector and the background, not to an absolute amplitude: on the audit's sharpened analog (a value of −2222 at a mean radius of 0.007) the plateau of an absolute ladder sat within two decades of its floor. The second is kept small by summing, per angle sample, the density's change against the unperturbed sample, so that no two whole-element energies are subtracted (the fault of C-25 (f)'s first try in M5.70); extended precision is not used, because $`1.2 \times 10^{10}`$ density samples in 40 digits lie beyond the run budget, and the per-sample sum in float64 gives the plateau below on the analogs. The regular term's per-sample round-off is measured against 40 digits in C-3 (d). Basis of the bar and of the ladder (F6, on constructed backgrounds, 600 radii from $`10^{-7}`$): the run of adjacent amplitudes within $`10^{-4}`$ spans 3.0 and 3.5 decades on the sharpened analog (both vectors), 3.5 and 3.0 on the closed form at zero coupling, 2.5 and 2.5 on the closed form at δ = 0.003 under A2 at 0.051; the top amplitude ($`10^{-2}`$) reads $`R - 1 = -1.2 \times 10^{-4}`$ on all six, the next $`-1.2 \times 10^{-5}`$; earlier, on an absolute ladder (P5, P5b), the values −0.2221 to −0.4571 met within $`4.1 \times 10^{-6}`$ and the small value $`4.3 \times 10^{-6}`$ within $`2.0 \times 10^{-5}`$; the failing input reads a plateau at 0.6944. The rule applied to these toy reads (FA): every correct vector reads MET; the failing input reads NOT MET; the two top rungs alone ($`-1.2 \times 10^{-4}`$ and $`-1.2 \times 10^{-5}`$, $`1.08 \times 10^{-4}`$ apart) read NO PLATEAU, so a window cut to those rungs by noise cannot read NOT MET. The vectors read: on C every stored value below $`-10^{-6}`$ of the 143 units (two or three per unit, 388 vectors); on B and C′ the two lowest at ν = 3/2 and 23/2 of every key (104 vectors).

**B (iii)'s failing input** (C-3, run on the toy, P5): on H-2 at ν = 3/2 on C, the block assembled with the co-rotation term dropped on the four entries, its two lowest values and vectors, through the same evaluation: it must read NOT MET (on the toy it read a plateau at 0.6944).

**What a failure of B would mean for the negative values.** B (i) NOT MET: the read's assembly is wrong somewhere on its own grids, and no count or value of S-READ at half-integer numbers stands. B (iii) NOT MET on a vector: the assembled value is not the second variation of IE-G along its own vector, so that negative value is a property of the code, not of the discrete functional. B MET: every stored negative value read is a quotient of IE-G's second variation along a direction at its background, so the discrete functional has a value at or below it there; this is not a value of the continuum operator (the read's five-grid agreement is the record's evidence on that, printed), and it says nothing on counts beyond the vectors read.

### 4. The kinetic norm (check 2): a print

**The author's words** (point 2): "Those entries carry the opposite sign in the kinetic form of a field with one time-like eigen-direction. A negative Hessian value means "the line leaves" only if the same vector has a positive kinetic norm."

Its outcome is held by the record before the run: the stored contents decide it (§ 12; the audit confirmed it in one end file, at H-10, ν = 3/2: the first vector pair-to-time to 0.999995 and the second pair-to-director to 0.99999999, at −877.7234 and −877.7232). The run prints it for every stored vector, with no word (§ 6).

**The candidate forms** (the registry of record, [`m5_theory_canonical.md`](../m5_theory_canonical.md), §§ 1 and 2), on a velocity $`\dot M`$ of the ten entries, with η = diag(−1, 1, 1, 1) on (time, pair, pair, director):

```math
\text{(K1)} \ \ \tfrac{1}{2} \ \mathrm{tr} \left( \dot M \dot M \right) , \qquad \text{(K2)} \ \ \tfrac{1}{2} \ \mathrm{tr} \left( \eta \dot M \eta \dot M \right) = \tfrac{1}{2} \sum_{i, j} \eta_i \eta_j \dot M_{ij}^2 , \qquad \text{(K3)} \ \ \tfrac{1}{2} \ \dot M \cdot \mathsf K \mathsf K (M) \ \dot M
```

| Form | Source | s, u, v, e0, e3 | m03 | a13, a23 | a01, a02 | Here |
| --- | --- | --- | --- | --- | --- | --- |
| (K1) | the kinetic term of the runnable regularization stack (registry § 2, row 6), the read's own metric | + | + | + | + | printed beside |
| (K2) | the η-contraction of the action of record (registry § 1, $`\langle A, B \rangle_\eta = \mathrm{tr} (\eta A \eta B^{\mathsf T})`$) on the velocity | + | − | + | − | the reading |
| (K3) | the kinetic operator of record (registry § 1, the row "THE kinetic operator"), built from the field's gradients | no sign per entry | | | | not computed |

**The reading taken: (K2).** It is the form of the author's sentence: one time-like eigen-direction, and the entries that mix the pair with the time axis of opposite sign; it is the contraction of the action of record applied to the velocity; and it carries the read's metric weights entry by entry with a sign, so it is read from the stored contents alone. (K1) is the read's metric itself, positive on every vector, printed so that the effect of the sign shows. (K3) acts on the covariant tensor, whose time-time entry is negative (registry § 1), with the gradients of the background, and needs the vector itself, not its content; (1') is read on a field with the positive spectrum (0, δ, 1, $`g`$), and the record does not fix the map of its entries off the spatial block to that tensor: not computed (question 1).

**The norm from the contents.** With $`f_E`$ the fractions (29) of the vector's weight in the read's metric ($`f_{a2}`$ and $`f_{a3}`$ the read's pair-to-director and pair-to-time groups) and $`\sigma_E = \eta_i \eta_j`$ the sign of the entry group $`E`$:

```math
\frac{\mathcal K_2 (v)}{\lVert v \rVert_{\mathsf G}^2} = \sum_E \sigma_E f_E = 1 - 2 \left( f_{a3} + f_{m_{03}} \right) , \qquad \frac{\mathcal K_1 (v)}{\lVert v \rVert_{\mathsf G}^2} = 1 \qquad (E5)
```

(for a half-integer vector, $`f_{a2} - f_{a3}`$). A norm reads POSITIVE at (E5) ≥ 0.5, NEGATIVE at ≤ −0.5, MIXED between (the plan's choice). Printed beside every vector's value: (E5) under (K1) and (K2), for every vector whose content the end files hold (up to three per side in every unit of the read, on C). The fourth to sixth values below $`-10^{-6}`$ of the 102 units with four or six complex values there were not bisected in the read and have no content: printed "no value or content stored", with the unit's count. On B and C′ the contents recomputed in B (iii) give (E5) as prints marked "recomputed".

**Known answers of the routine** (C-4, run at plan time on synthetic contents, P6): a pure pair-to-time vector, −1 under (K2) and 1 under (K1); a pure pair-to-director vector, 1 and 1; a mixed one ($`f_{a2}`$ = 0.7, $`f_{a3}`$ = 0.3), 0.4 and 1; an integer-number vector ($`f_u`$ = 0.8, $`f_{m_{03}}`$ = 0.2), 0.6 and 1; within $`10^{-12}`$. Failing input: the sign of (K2) put on the pair-to-director group in place of the pair-to-time group: the three half-integer cases read the opposite sign.

**Why a sign per vector decides.** At a sector background the flip of the time axis reverses $`a_{01}, a_{02}`$ and $`m_{03}`$ and leaves every other entry, and IE-G is unchanged by it (amendment 2 § IV), so the half-integer block has no entry coupling the pair-to-director with the pair-to-time entries (printed for every block in B (iii); on the toys exactly zero, P4). On the block, (K2) is $`+\mathsf G`$ on the pair-to-director entries and $`-\mathsf G`$ on the pair-to-time entries. With the linearized dynamics of that kinetic form (a reading: neither (K2) with (1') nor its dynamics is of record),

```math
\mathcal K \ddot x = - \mathsf H_\nu x , \quad x = v e^{\gamma t} : \quad \gamma^2 = - \frac{v^{\mathsf H} \mathsf H_\nu v}{v^{\mathsf H} \mathcal K v} \qquad (E6)
```

a value μ < 0 carried by a pair-to-director vector grows ($`\gamma^2 = -\mu \gt 0`$), and one carried by a pair-to-time vector oscillates ($`\gamma^2 = \mu \lt 0`$). The author's condition is therefore met in a key when its pair-to-director block has a value below zero.

### 5. The answer to the author's question, as a statement of the instrument

The author asked (the answer's question of admissibility): "Which components does your half-integer block take as sign-changing, and on which background winding?"

The half-integer block takes as sign-changing the four entries with one index in the pair plane and the other outside it: $`a_{13}, a_{23}`$ (pair plane to director) and $`a_{01}, a_{02}`$ (pair plane to time). The background is the ½ line, $`M = U(\varphi / 2) \tilde M(\rho) U(\varphi / 2)^{\mathsf T}`$, whose pair frame turns by half a turn around the axis; $`U(\pi)`$ = diag(1, −1, −1, 1) reverses the two pair-plane axes and keeps the time and the director. A lab perturbation $`U(\varphi / 2) \delta \tilde M U(\varphi / 2)^{\mathsf T}`$ is single-valued only if $`\delta \tilde M (\varphi + 2\pi) = U(\pi) \delta \tilde M (\varphi) U(\pi)`$: an entry with exactly one pair index changes sign around the line, so its co-rotating amplitude is antiperiodic, $`Z e^{i \nu \varphi}`$ with ν half-integer; an entry with both indices in the pair plane or both outside it ($`s, u, v, e_0, e_3, m_{03}`$) is periodic, with integer $`n`$. Each half-integer ν holds the lab numbers ν ∓ ½ (E2), and only the lab-0 combination at ν = ½ is free at the axis. On a background whose frame turns by a whole turn, $`U(2\pi)`$ is the identity and no entry is antiperiodic. To be checked in the run against the code (C-5): the coefficient ½ of `kc_matrix` on the four entries against 1 on $`(u, v)`$; the entry map (the read's `_entry_mats` against the new script's); `axis_basis` with two combinations at ν = ½, $`(a_{o1}, a_{o2}) \propto (1, i)`$, and none at 3/2 to 23/2; every vector of B (iii) single-valued in the lab within $`10^{-12}`$ of its largest entry.

### 6. The words

Every word is given under the plan's defaults (§ 10). An answer of the author that comes after the run changes no word; it is recorded as a dated note on this page and in the findings, beside the word it bears on.

**Per check.**

| Check | MET | NOT MET | No Word |
| --- | --- | --- | --- |
| A | A1 and A2 hold for the four values | otherwise; it reads NOT DECIDED for the negative values, never DO NOT SURVIVE: A tests the count at half-integer order, not the assembly, and the block holds integer lab orders at the axis (§ 2) | C-1 not met after three tries |
| B | B (i) MET (B-i-1 and B-i-2 at every number and grid) and every vector of B (iii) at the coupled keys MET | B (i) not MET by its counts or its node blocks, or a vector of B (iii) at a coupled key NOT MET (listed) | C-2 or C-3 not met after three tries; otherwise, with no NOT MET, a miss of B-i-1 on the values alone with the counts equal on every grid, or a vector at a coupled key NO PLATEAU or NOT REPRODUCED, reads B as NOT DECIDED (listed); the zero-coupling vectors' words printed beside |

**The kinetic norm (check 2), a print.** Per coupled key, whether a POSITIVE vector under (K2) carries a value below $`-10^{-6}`$ in a NEGATIVE unit: a fact of the record, known before the run (§ 12), printed with no word; C-4 guards the routine that prints it.

**For the negative values, exactly one of:**

| Word | Rule | What Follows |
| --- | --- | --- |
| SURVIVE BOTH | A MET and B MET. The sentence names, per coupled key, the POSITIVE vector of lowest value with its number, value and bracket (for example H-2: ν = 3/2, the second value, −5.680709, the bracket (−10, −3)), and states the kinetic norm as the record's fact, known before the run, not as a check that was met; a coupled key where the print finds no such vector is named in it (none is expected, § 12) | by the author's word, a kicked relaxation at 3/2 gets its own plan, its own audit and go (default vector: question 4). What this licenses, in § 3's words: at each background read, the discrete functional IE-G has a value of its second variation at or below each stored negative value read, with the count and the assembly holding their known answers at the axis. B (iii) shares the discretization of the functional with the code under test, so nothing is said about the continuum operator; nothing about an instability under a dynamics of record either |
| DO NOT SURVIVE | B NOT MET, with its guarding controls met; the part named (B (i), or the vectors of B (iii) listed) | no kicked relaxation; a dated note appended to the [findings of M5.70](m5_70_hessian_findings.md) marks S-READ's NEGATIVE prints at ν = 3/2 to 23/2 as not surviving B, with a link to the findings of M5.73; the record and every other line of that page unchanged |
| NOT DECIDED | otherwise: A NOT MET, a guarding control not met after three tries, B NOT DECIDED, a check made unreadable by a code fault; what is missing named | no kicked relaxation; the findings of M5.73 list what is missing, and the next step goes to the author. On A NOT MET only, a dated note on the findings of M5.70 states the count's miss at half-integer order, limited to the count; the NEGATIVE prints are not marked |

The zero-coupling keys are printed beside the coupled keys under the same checks and enter no word, as in the read. The record of M5.70 stays NOT READ whatever the word.

**Prints that cannot fail** (no word rests on them): the kinetic norm (E5) under (K1) and (K2) for every stored vector, and the per-key fact above; the author's five-digit numbers beside the exact values, and the float64 bisection against 40 digits (§ 2); the continuum values and the coupling between the pair-to-director and pair-to-time entries beside B-i-1 (§ 3); per vector of B (iii), $`R`$ at every amplitude, the Rayleigh quotient against $`\mu`$, the coupling entries, the single-valuedness, and on B and C′ the recomputed contents with their (E5); the table of § 7, the description by $`-(2\nu - 1)^2 / 8 \nu^2`$ included.

### 7. The trend with the number at zero coupling

The author (point 3): "At zero coupling the value grows more negative from 3/2 (−0.22) to 23/2 (−0.46)." "The opposite trend points to the axis or to the norm, before physics." The checks print, and offer no explanation they do not carry:

| Item | Printed |
| --- | --- |
| the values | per ν, the two lowest stored values on C at H0-1, H0-2, H0-3, with B (iii)'s word and $`R`$ at each amplitude |
| the axis | per ν, B (i)'s lowest values on the constructed background against $`2 \kappa \alpha^2 (j_{\nu \mp 1/2, 1} / 8)^2`$, the values (E3) requires from the centrifugal terms of the lab orders ν ∓ ½, which rise with ν |
| the norm | per ν, (E5) under (K2) for the two lowest vectors, the positive one's value beside the negative one's |
| a description | per ν, the stored values against $`-(2\nu - 1)^2 / 8 \nu^2`$ and their difference: the findings' values at H0-1 and H0-2 lie within $`10^{-5}`$ of it at every ν (§ 12); a description of the printed numbers, not an explanation |

What follows from the checks alone: with B MET at zero coupling, the trend is a property of IE-G's second variation on those backgrounds and not of the assembly; with the positive-norm vector's values printed beside, whether it holds under (K2) is read directly. Whether it is a property of the continuum functional, and what in the core makes it, lies outside both checks.

### 8. Controls

One rule: a control not met after three tries means no word from what it guards; between tries only a defect of the control's own script may change, never a bar, a grid, an amplitude, a shift or a known answer, and each change is logged. "Run" marks a failing input run on a toy at plan time (§ 11); no known answer below is a number the control helps to score.

| # | Control | Known Answer, Bar | The Input That Fails It | Guards |
| --- | --- | --- | --- | --- |
| C-1 | check A's known answers and failing inputs on the five grids | the zeros by two derivations within $`10^{-40}`$ (run: $`5 \times 10^{-51}`$); F-A1 and F-A2 fail A1 on every grid | F-A1, the order $`m - \tfrac{1}{2}`$: count 1 where 0 (run); F-A2, no Schur update: counts 0 and 0 (run) | A |
| C-2 | the reference of B (i) and B (i)'s failing inputs | the new tridiagonal count against `scalar_blocks` and `count` within $`10^{-11}`$ relative, and against $`(j_{\ell,1} / 8)^2`$ by A2's rule, at ℓ = 0, 1, 2, 6, 12 on the five grids (run on toys: $`5 \times 10^{-12}`$; spread $`6 \times 10^{-5}`$ to $`7.7 \times 10^{-4}`$ of the value, the exact value inside); the co-rotation dropped and the axis held fail B-i-1, the co-rotation dropped fails B-i-2 | ℓ² replaced by $`(\ell + \tfrac{1}{2})^2`$ in the reference: 7 to 71 percent off, outside the spread (run) | B (i) |
| C-3 | the independent evaluation of B (iii), in each of its three terms | (a) the quartic: on the background of B (i) at κ = 1, $`H = K = 0`$, on the toy and on grid A, at ν = 3/2 and 23/2: the vector built from the reference's lowest state at ℓ = ν − ½ on the time entries, against $`2 \kappa \alpha^2`$ times the reference value, MET by the rule of B (iii) (run: within $`4 \times 10^{-8}`$ at $`10^{-3}`$ and $`10^{-4}`$); (b) single-valuedness of an antiperiodic $`Z`$ at ν = ½, 3/2, 23/2 within $`10^{-12}`$ (run: $`5 \times 10^{-15}`$ at most); (c) B (iii)'s failing input on H-2 at 3/2 reads NOT MET; (d) the regular term's float64 path: the per-sample change $`F(M + aP) + F(M - aP) - 2F(M)`$ of `eig_dens` (A2) against the same formula, (18) as `eig_dens` writes it, in 40 digits; it checks the precision of that path, not the reading of (18), which the energy rows' own controls and S-25d of M5.70 covered ([findings](m5_70_hessian_findings.md) § 3); at sector points with the weak half-gap $`b`$ = $`10^{-2}`$ to $`10^{-10}`$ (the smallest in the stored cores: the first Gauss point, 0.034 of a first node at $`6.5 \times 10^{-9}`$ or more, about $`2 \times 10^{-10}`$), δ = 0.03 and 0.003 with ε = δ/10, at the absolute amplitudes $`10^{-2}`$, $`10^{-4}`$, $`10^{-6}`$ and on B (iii)'s scaled ladder (the amplitude times the largest entry at $`10^{-2}`$, $`10^{-4.5}`$, $`10^{-7}`$ of $`b`$): every point within $`10^{-7}`$ of the 40-digit change plus $`10^{3}`$ round-off units of one sample ($`\epsilon_{64} \lvert F \rvert`$); the floor $`10^{3}`$ is set just above the 750 units measured on the toy at the absolute amplitudes (run, F3: at most 750 units, and 36379 where the change is large, at $`2.6 \times 10^{-12}`$ relative; F3b, on the ladder: at most 197 units). What a defect of $`10^{-6}`$ in the change would read, in those units (F3b): 902 and 628 at the top rung with $`b = 10^{-2}`$, 74 and 0.52 at the top rung with $`b = 10^{-4}`$, below $`3 \times 10^{-5}`$ at every other point of the ladder: pointwise it is not seen, and in (E4) it would move $`R`$ by $`10^{-6}`$ of the regular term's share at the most, far inside the bar; (e) the pin: on the background of B (i) at κ = 1, $`H = 1`$, $`K = 0`$, at ν = 3/2 and 23/2 on 400 radii from $`10^{-6}`$ and 1400 from $`10^{-7}`$ and on grid A, a smooth vector held at the axis and the wall, on B (iii)'s scaled ladder, against the Rayleigh quotient of B-i-2's closed-form blocks, MET by the rule of B (iii); a miss reads NOT DECIDED for B (run, F2b: MET, best adjacent pairs within $`2.5 \times 10^{-6}`$, $`1.2 \times 10^{-6}`$, $`1.6 \times 10^{-6}`$, $`2.5 \times 10^{-7}`$, plateaus of 1.5, 2.5, 1.5 and 3.0 decades) | (a) the lab rotation removed from the evaluation: $`R`$ = 3.85 and 0.89 (run); (b) an integer number on the four entries: 2.0 (run); (c) the vector of the correct block: MET (run on the toy, P5); (d) the weight $`w`$ replaced by 1: at the absolute amplitudes outside the bound at every point with $`b \le 10 \varepsilon`$, by 2053 round-off units at the least (run, F3); on the ladder it bites where the change is above the floor, by $`1.5 \times 10^{6}`$ to $`7.4 \times 10^{7}`$ units at the top rung with $`b`$ from $`10^{-2}`$ to $`10^{-4}`$ and $`b \le 10 \varepsilon`$, and is below the floor at the half-gaps $`10^{-6}`$ and less, where the change itself is (run, F3b); (e) the targets $`d`$ in reverse order in the pin: best adjacent pairs 0.077 to 6.2 away from 1 on the ladder (run, F2b) | B (iii) |
| C-4 | the norm print's routine | the four synthetic contents of § 4 within $`10^{-12}`$ (run) | the sign on the pair-to-director group: the three half-integer cases reversed (run) | the norm print (§ 4) |
| C-5 | the statement of § 5 against the code | the coefficients of `kc_matrix` on the ten entries; the read's entry map equal to the new script's; `axis_basis` with two columns at ν = ½, $`(1, i)`$ per outside index, none at 3/2 to 23/2 (run: two, none) | `axis_basis` with the co-rotation dropped: no column at ν = ½ (run) | § 5 (printed "not confirmed against the code" if not met) |
| C-6 | M5.70's files untouched | a listing with sha256 of every file under `research/checkpoints/m5_70/` and of the scripts `m5_70_*.py` and `m5_68_*.py`, before the first control and after the last process: identical; the imported module's caches set to this run's folder before the import, no bytecode written | one byte changed in a file of a copied toy folder: the listings differ (run) | every word (a changed file voids the run's words until the file is restored to its hash) |

### 9. Sizes, parallel shape and run rules

| Part | Size |
| --- | --- |
| A | 3 orders × 5 grids, and the same for F-A1; 40 counts at the shifts (and 80 for the failing inputs); 20 values by bisection, at most 200 counts each; 4 values in 40 digits on C, at most 80 counts each |
| B (i) | 2 local-Hessian sets (H = 0 and 1) on each of the 5 grids, $`1.0 \times 10^{5}`$ local-Hessian points in all; 245 block assemblies (12 numbers × 5 grids × the block and the failing input at $`H`$ = 0 and 1, and the axis held at ½ on 5 grids); about 33 counts per block at $`H = 0`$; 3 values per block at $`H = 0`$ by bisection, at most 200 counts each; the reference: 13 orders × 5 grids, by the tridiagonal count |
| B (iii) | 39 stored backgrounds (13 keys on C, B, C′); 39 local-Hessian sets, $`5.3 \times 10^{5}`$ points; 196 block assemblies (143 on C, 52 on B and C′, 1 for the failing input); 494 vectors (388 on C, 104 on B and C′, 2 for the failing input), each one factorization and 2 counts; 22 energy changes per vector (eleven amplitudes, two signs), $`1.2 \times 10^{10}`$ density samples in all (each the eigenvalues of a 4 × 4 symmetric matrix and one commutator), the largest item |
| the norm print | at most 2028 ratios (E5) from the stored contents; the routine's 4 synthetic cases |
| controls | toys, the constructed background and the five grids' scalar problems; C-3 (a) and (e) on grid A: 4 vectors, 88 energy changes; C-3 (d): 30 points in 40 digits |

**Parallel shape.** One process with one thread runs C-6's first listing, C-1 to C-5, A, B (i) and the norm print in that order; then B (iii) in a pool of at most 12 single-threaded processes, one per background (its local Hessians, its blocks, its vectors and their energy changes); then one process for the words, the summary and the figure, and C-6's second listing. The reason: B (iii)'s 39 backgrounds are independent and their energy changes are the largest item; everything else is small, and one process keeps its order of operations fixed.

| Run Rule | Standard |
| --- | --- |
| scripts | copied and hashed at the launch; the hashes in the summary |
| stored files of M5.70 | read only; each profile's sha256 checked against its end file's record before it is read; C-6 |
| controls | run before the checks; at most three tries; the rule above |
| a code fault | an exception, or a value that is not finite where a finite one is required: a guard is written that changes no arithmetic of an evaluation that did not raise, and the run repeats from the start; both reads are kept; the record is the second read when every number the first completed is identical in the second, the first otherwise, with the differences listed |

### 10. Questions open to the author

The words of § 6 are given under these defaults; an answer that comes after the run is recorded as a dated note and changes no word.

| # | Question | Default |
| --- | --- | --- |
| 1 | Is "the kinetic form of a field with one time-like eigen-direction" read as (K2), $`\tfrac{1}{2} \mathrm{tr} (\eta \dot M \eta \dot M)`$ on the entries of the field of (1'), negative on the pair-to-time entries and on $`m_{03}`$, or as the gradient-dependent operator of record (K3)? | (K2) the reading; (K1) printed beside; (K3) not computed in this task |
| 2 | With no coupling between the pair-to-director and the pair-to-time entries in the block (§ 4), a negative value on a negative-norm vector reads as an oscillation under (E6) and one on a positive-norm vector as a growth: is the author's check 2 read as the print of § 4, per coupled key a positive-norm vector with a negative value, a fact the record holds before the run? | yes: printed, no word (§§ 4, 6) |
| 3 | Check A against the exact disk values, with the five grids' spread as the allowance, rather than against the five-digit numbers of the answer (the second at 3/2, 0.93248, lies $`1.2 \times 10^{-5}`$ below the exact 0.9324924)? | the exact values; the answer's numbers printed beside |
| 4 | On SURVIVE BOTH, which vector would the kicked relaxation at 3/2 follow? | H-2 (coupling 0.051, δ = 0.03, ε = δ/10), its positive-norm (pair-to-director) vector at ν = 3/2 |
| 5 | Is the assembly tested by B (i) and B (iii) in place of an element-wise comparison on the stored backgrounds ((ii) of § 3)? | yes |

### 11. Plan-time probes

Run on toy grids that are not the read's five, on a constructed background (the linear one of B (i), and the closed form of the line at zero coupling, the read's seed, [`closed_X10`](../scripts/m5_70_hessian.py#L3098)), on synthetic contents and in symbols; local, not tracked. No block was assembled, no vector recomputed, no energy evaluated and no kinetic norm computed on a stored background.

| # | Read | Consequence |
| --- | --- | --- |
| P1 | the zeros of (E1) in 50 digits by `besseljzero` and by the elementary forms: agreement within $`5 \times 10^{-51}`$; the exact values against the author's four numbers (the table of § 2) | A's known answers; question 3 |
| P2 | (E1) through `scalar_blocks`, `count`, `value_wide` on toys of 100 to 400 radii: the exact value inside the spread every time; the counts at $`(1 \mp 10^{-2}) \mu`$ right except on the 100-radius toy (errors 0.85 to 4.7 percent); F-A1: count 1 where 0, values 17 to 41 percent off; F-A2: counts 0 and 0 | A1's margin is a property of the grid; C-1's failing inputs |
| P2b | the same at the read's densities (650, 1300, 2600 radii from $`10^{-6}`$; 1950 from $`10^{-4}`$): relative errors $`4.0 \times 10^{-4}`$ to $`1.3 \times 10^{-3}`$ at the spacing of A, $`2.5 \times 10^{-5}`$ to $`7.9 \times 10^{-5}`$ at that of C; spread $`8.0 \times 10^{-5}`$ to $`2.5 \times 10^{-4}`$ of the value, the exact value inside; the counts right; float64 against 40 digits at most $`7.6 \times 10^{-14}`$ | A1's margin $`10^{-2}`$; A2's cap $`10^{-3}`$ |
| P3 | (E3) in symbols (sympy, real arithmetic, the time and the director separately): the quartic's angle-averaged second variation on $`u = \alpha \rho`$ equals the target plus the derivative of the boundary term of (E3), with no remainder | B (i)'s known answer |
| P4 | B (i) on 400 radii from $`10^{-6}`$: the table of § 3 (counts equal at 33 shifts; values within $`1.8 \times 10^{-12}`$; node blocks within $`5.6 \times 10^{-15}`$; the failing inputs off by 7 to 71 percent and by 0.16 to 1.45; the pair-to-director to pair-to-time coupling exactly zero) | B (i)'s bars; C-2 |
| P5 | B (iii) on the closed form at zero coupling, 400 radii from $`10^{-6}`$: the block's lowest two values −0.222142 (pair-to-time) and −0.222100 (pair-to-director) at 3/2, −0.367201 and −0.367156 at 7/2, −0.457082 and −0.457056 at 23/2; under A2 at 0.051 −0.222158 (pair-to-director) and −0.222148 at 3/2; $`R`$ within $`4.1 \times 10^{-6}`$ of 1 at the best adjacent amplitudes, round-off below $`10^{-8}`$ and the quartic order above $`10^{-5}`$; the failing input: −0.281151, a plateau of $`R`$ at 0.6944 | B (iii)'s bar and amplitudes; its failing input |
| P5b | the same at the values $`4.3 \times 10^{-6}`$ above the band at 3/2: within $`2.0 \times 10^{-5}`$ of 1 at $`10^{-4}`$ and $`10^{-5}`$ | the bar's reach at small values |
| P6 | C's routine on synthetic contents (§ 4) | C-4 |
| P7 | the findings' printed zero-coupling values at H0-1 and H0-2 against $`-(2\nu - 1)^2 / 8 \nu^2`$: within $`10^{-5}`$ at all eleven ν (H0-1 $`6 \times 10^{-6}`$ to $`9 \times 10^{-6}`$ above it) | the description of § 7; § 12 |
| P8 | C-2 on toys (the tridiagonal count, ℓ = 0 to 12), C-3 (a) and (b), C-5, C-6 with their failing inputs (the table of § 8) | C-2, C-3, C-5, C-6 |
| F1 | the float floor of B-i-1's value comparison on toy grids conditioned like the read's finest (2900 radii from $`10^{-7}`$, 2200 from $`10^{-5}`$) and coarser (1400, 700 from $`10^{-7}`$), at ν = ½, 3/2, 7/2, 23/2: $`7.1 \times 10^{-11}`$ at ν = ½ on the two fine grids, at most $`1.2 \times 10^{-12}`$ elsewhere on them, $`2.8 \times 10^{-12}`$ on the coarser; the failing input $`7.2 \times 10^{-2}`$ to 0.71 | B-i-1's bar $`10^{-8}`$ (the audit's own probe: $`7.6 \times 10^{-11}`$ and $`7.1 \times 10^{-11}`$) |
| F2 | the evaluation at $`H = 1`$ against B-i-2's closed-form blocks (the table of § 8, C-3 (e)) | C-3 (e) |
| F2b | the same on B (iii)'s scaled ladder (§ 8, C-3 (e)) | C-3 (e)'s ladder |
| F3 | the regular term's float64 path against (18) in 40 digits (C-3 (d)); the value of $`F`$ itself agrees within $`2.2 \times 10^{-16}`$ at every point | C-3 (d) |
| F3b | the same on B (iii)'s scaled ladder, with the size of a $`10^{-6}`$ defect in round-off units and the failing input (§ 8, C-3 (d)) | C-3 (d)'s floor and its reach |
| FA | the revised rule of B (iii)'s words applied to the reads of P5, F2b and F6 (§ 3) | the rule of NOT MET |
| F6 | B (iii) with the scaled half-decade ladder on three constructed backgrounds, 600 radii from $`10^{-7}`$: the closed form at zero coupling (−0.2222), the closed form at δ = 0.003 under A2 at 0.051 (−0.2222, mean radius 0.070), and that profile with its radius scaled by 0.1 (−2222.02, mean radius 0.0070, the audit's sharpened analog): plateaus within $`10^{-4}`$ of 3.5 and 3.0, 2.5 and 2.5, 3.0 and 3.5 decades; on a decade ladder the same analog gave 2 to 3 decades | the ladder of B (iii) |

### 12. Not blind

Read before the plan was written: the author's answer; the findings of M5.70 in full, among them that in every NEGATIVE or printed unit the lowest vector lies in the pair-to-time entries and the second in the pair-to-director entries, each with a fraction of 1 to four digits, and that the two values are nearly equal (at H-2, ν = 3/2: −5.681005 and −5.680709); the summary's readout 2 for H-2 at ν = 3/2 (three values and their contents); at the fold of the audit, from the stored files: the values of the half-integer blocks in the end files (for their closest pair, § 3) and the names of the end files' hash fields, and the sha256 of one stored profile file (`H_E-A2-e10-K0.051-d0.03_gC`), computed to see which of the two hashes it matches (`continuation.profile_sha256`). Nothing was assembled, recomputed or evaluated on a stored background. So the kinetic norm's sign pattern under any form that flips the time-mixing entries is known before the run: under (K2) the lowest vector of every unit is NEGATIVE and the second POSITIVE, with a value nearly equal to the first, so a positive-norm vector with a negative value in every coupled key follows from the stored contents and values alone; this is why it is a print (§ 4). The match of the zero-coupling values to $`-(2\nu - 1)^2 / 8 \nu^2`$ within $`10^{-5}`$ (P7) was read from the findings' printed values, not computed by a probe. At plan time, P5 assembled the read's own half-integer block, by the read's code unchanged, on the closed form that is IE's seed at zero coupling, on a grid of 400 radii from $`10^{-6}`$: in substance the run's zero-coupling unit at three numbers (3/2, 7/2, 23/2), on another grid and on the seed rather than the continued end. Its values lay within $`4 \times 10^{-4}`$ of the stored zero-coupling ones, and the independent energy followed $`\tfrac{1}{2} \mu a^2`$ within $`4 \times 10^{-6}`$; B (iii)'s bar was calibrated on it (and on F6). So B (iii)'s outcome at zero coupling is in substance seen before the run. Not known: whether A holds on the read's five grids (only toys were run), whether B (i) holds there, and whether B (iii) holds on the stored backgrounds, in particular at the coupled keys, whose relaxed cores differ from the closed form and whose values reach −877.7 with vectors at a mean radius of 0.004. What guards against tuning: the bars, the ladder, the shifts, the grids, the forms and the words were fixed here before any check read a stored background; each control's known answer is a closed form, a 40-digit evaluation, a toy or a synthetic content.

### 13. Not computed

| Item | Why |
| --- | --- |
| candidate (ii) of § 3 | (iii) answers the question asked along the vectors that carry the values; (ii) is the diagnostic of a later plan if (iii) reads NOT MET |
| a kicked relaxation | the author's condition and its own plan (§ 6) |
| the kinetic norm under (K3) | it needs the covariant tensor and the vectors, and the map of (1')'s entries off the spatial block to that tensor is not fixed (§ 4, question 1) |
| the fourth to sixth values below $`-10^{-6}`$ in 102 units | not bisected in the read; no content stored; printed as such |
| B (iii) on grids A and B′, and at numbers other than 3/2 and 23/2 on B and C′ | the grids of the read's numbering rule (B, C, C′) suffice to show the vectors are not a property of one grid; the sizes |
| a value of the continuum operator; numbers above 12; the integer numbers and ν = ½ | outside the object (§ 1) |
| an explanation of the zero-coupling trend | no check carries one (§ 7) |

## The ask

The author would not put a word on the negative values before two checks (evidence, not resolution): "Not yet a kick. First the two checks below; they need no new solve. If the negative values survive both, then yes, a kicked relaxation at 3/2 under its own plan."

| # | Point | The Author's Words |
| --- | --- | --- |
| 1 | a known answer at half-integer numbers | "A known answer does exist at half-integer numbers." For the operator with the centrifugal term of order $`m`$ on the disk of radius 8 with a held wall the values are $`(x/8)^2`$, $`x`$ the zeros of the Bessel function of order $`m`$: 0.15421 at $`m`$ = ½, 0.31548 and then 0.93248 at 3/2, 0.76299 at 7/2. "This tests the half-integer assembly at the axis, where your lowest vectors live (mean radius 0.004 to 0.15), and it can fail." |
| 2 | the sign of the norm | "The lowest vector lives in the entries that mix the pair with the time axis. Those entries carry the opposite sign in the kinetic form of a field with one time-like eigen-direction." "Please print the kinetic norm of each negative vector beside its value." |
| 3 | the trend with the number | "At zero coupling the value grows more negative from 3/2 (−0.22) to 23/2 (−0.46)." "The opposite trend points to the axis or to the norm, before physics." |
| 4 | admissibility | "Which components does your half-integer block take as sign-changing, and on which background winding?" |

## What the record of M5.70 already holds on each point

| Point | In The Record | Where |
| --- | --- | --- |
| the count at half-integer order | the control of the count ran a family of operators with the centrifugal term of order ν = 0.5, 0.25, 0.1 and 0.05, shifted to a small negative value, on the five grids; each read its word. The orders 3/2 and 7/2 and the unshifted values the author gives were not run | findings § 3, the table of C-21 |
| the half-integer assembly | checked against an independent angle-sampled energy on a synthetic background whose half-gap is of order one (one element near ρ = 1), and on the vacuum against a scalar radial problem on a grid from $`10^{-3}`$: neither at the axis, and neither on a background with a core | findings § 3 (C-25) and § 10 (the limits) |
| the vectors' entries | in every unit read NEGATIVE or printed, the lowest vector lies in the pair-to-time entries and the second in the pair-to-director entries, each with a fraction of 1 to four digits, and the two values are nearly equal (at the coupling 0.051, δ = 0.03, number 3/2: −5.68100 and −5.68071) | findings §§ 6 and 7 |
| the norm used | the values are in the metric of the plan, the area weight times the Frobenius weight of each entry, positive on every entry; no kinetic form entered the read | findings § 1 |
| the action | the action of the rows holds a term quartic in the gradients (a sum of squared commutators), the regular term and the pin; it holds no term quadratic in the gradients, so its second variation in these entries takes its stiffness from the background's own gradients and from the regular term | [the task page of M5.70](m5_70_task_details.md), equation (1') |

## What a plan has to settle

1. **The count at the author's operators.** The operator of point 1 at $`m`$ = ½, 3/2 and 7/2 on the five grids of the read, through the count of M5.70 unchanged: the lowest values against the author's four numbers, with a bar fixed before the run and an input that fails it. This tests the count at the axis at half-integer order.
2. **A known answer for the assembly at the axis.** The author's operator is not what the action of the rows gives on any background by itself (the row "the action" above), so a known answer for the half-integer block as assembled has to be constructed: a background with a closed-form second variation in the four antiperiodic entries, on the read's grids from the axis node out, with the lab numbers that a half-integer co-rotating number holds stated from equation (20), and with the co-rotation term dropped as the failing input. The plan states what such a unit can and cannot show about a background with a core.
3. **The kinetic norm.** Which kinetic form is meant (the plan names the candidates in the registry of record and takes one with its reason), its sign on each of the ten entries, and the norm of every vector the stored files hold a content for, printed beside its value, from the stored contents alone. The plan says what is printed for a vector whose contents were not stored.
4. **The answer to the author's question**, as a statement of the instrument: which entries the half-integer block holds, why they change sign around the line in the co-rotating frame, and on which winding of the background.
5. **Words fixed before the checks.** Per check, met or not met against its bar. For the negative values, one of: they survive both checks (the count and the assembly hold their known answers at the axis, and a vector of positive kinetic norm carries a negative value); they do not survive, with the check named; not decided, with what is missing. What follows from each: a kicked relaxation gets its own plan only on the first.
6. **The trend with the number at zero coupling**: what the two checks say about it, printed; no explanation is offered that a check does not carry.
7. **Scripts.** The read of M5.70 and its stored files unchanged; new code in its own script; controls with failing inputs for anything new.

## The author's answer on the results (2026-12-14 UTC)

The author answered the results post the same day ([discussioncomment-20379836](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20379836); [thread record](m5_32_convo.md); evidence, not resolution).

| Point | The Author's Words | What It Settles |
| --- | --- | --- |
| the reading the word rests on | "I accept that reading: the held node enters no count and no value." | the reading that prints the held wall node and does not judge it is accepted by the author |
| the positive-norm vector | "I expected the negative values to sit in the pair-to-time entries, where the field-space form has the opposite sign, and so to give oscillations rather than growth. [...] in every coupled key a pair-to-director vector, with norm +1, carries almost the same negative value. Under the form you used, that is a genuine negative direction of the static functional. The symmetric ½ line is then a saddle, not a minimum, at every number 3/2 to 23/2." | the author's reading of the print; it stays a reading under the kinetic form of the plan |
| question 1, the kinetic form | "Yes, ½ tr(η Ṁ η Ṁ) is the form I meant. But your rows have no quadratic term, so the kinetic operator of record comes from the time-space commutators and depends on the gradients. Its sign on the lowest two vectors, on one stored background, would settle the dynamics. It is not needed for the kick, since the positive-norm vector is already negative." | the form of the print is the one meant; the sign under the kinetic operator of record is an open, separate read |
| question 2, the vector the kick follows | "Agreed: the positive-norm pair-to-director vector at coupling 0.051, δ = 0.03, ε = δ/10 (value −5.680709). Please also run the opposite sign of the kick, and report the endpoint's spectator split, which axis it picks, and the energy drop." | the kick's start, its two signs and what it reports ([M5.74](m5_74_task_details.md)) |
| question 3, the assembly | "It stands. The constructed background with its closed form, plus the energy test along each stored vector, is the assembly check I asked for. No element-by-element comparison is needed." | check B as run is the check asked for |
| the order | "The order M5.71.1 first, then the kick plan, is fine with me." | the kick's plan follows [M5.71.1](m5_71_1_task_details.md) |

The answer also states an expectation for the kick, given before any plan of it existed, and a reading of the trend at zero coupling with two tests; both are recorded on the page of [M5.74](m5_74_task_details.md). The author reports that a calculation on the author's side, in a release candidate of the review that was not read on OpenWave, found growing modes at 3/2 in a compact control of a ½ core; it is cited as the author's statement, not as a checked result.

## TASK REVIEW (2026-12-14 UTC; approved the same day)

**Task Duration:** 01:55 (from the go to the review; one go)
**Usage Cap Triggered:** NO

**Results.** The run ended with no code fault, every control met at its first try under one frozen set of scripts, and the stored files of M5.70 unchanged between the two listings ([findings](m5_73_findings.md)).

| Read | Status |
| --- | --- |
| Check A, the count at the author's operators ($`m`$ = ½, 3/2, 7/2 on the five grids): MET; the exact disk values inside the grids' spread, relative errors on the finest grid $`2.4 \times 10^{-5}`$ to $`7.8 \times 10^{-5}`$ | ✅ measured |
| Check B (i), the assembly on a constructed background with a closed form: MET; counts equal at every shift, values within $`6.2 \times 10^{-11}`$ (bar $`10^{-8}`$), free node blocks within $`6.9 \times 10^{-15}`$ (bar $`10^{-12}`$) | ✅ measured, under reading 3 (the held wall node printed, not judged) |
| Check B (iii), the energy along each stored negative vector by an independent lab-frame evaluation: MET at all 402 vectors of the coupled keys and at the 90 zero-coupling vectors (prints); the failing input read NOT MET | ✅ measured |
| The kinetic norm under $`\tfrac{1}{2} \mathrm{tr} (\eta \dot M \eta \dot M)`$: in every unit the lowest vector negative, the second positive with a nearly equal value | ⚠️ a print; its outcome was held by the record of M5.70 before the run |
| The negative values: SURVIVE BOTH | ✅ by the frozen rule, under reading 3 |
| The zero-coupling values against $`-(2\nu - 1)^2 / 8\nu^2`$: within $`5.5 \times 10^{-5}`$ at every number and key | 🔶 a description of printed numbers, no derivation |

**Issues / blockers.**

| Issue | Family |
| --- | --- |
| The plan's sentence for B-i-2 ("every node block of the assembly") did not exclude the held wall node, whose block carries the boundary term the closed form leaves out; the word rests on the reading that judges the free nodes, as the plan-time probe did | unvalidated instrument |
| B (iii) evaluates the same discrete functional as the read; it cannot speak for the continuum operator | wrong diagnostic for the regime |
| The kinetic norm could not fail: its outcome was known from the stored contents | unfalsifiable check (kept as a print for that reason) |
| The failing input of B (iii) on the stored background sat 0.028 from 1, against 0.31 on the plan-time toy: it failed by the rule, with a much smaller margin than planned | resolution mistaken for accuracy |

**Deviations from plan.** Listed in the [findings](m5_73_findings.md) § 10 (20 rows). The main ones: reading 3 above, laxer than the plan's words; five values per block judged in B-i-1 where the plan names three; the report script and its two statistics were written after the words; the second listing of the stored files was taken before the words were written; the local launcher was not among the hashed scripts; the recomputed vectors were not stored.

**Action needed.** One results post on the thread, with three questions. By the author's word a kicked relaxation at 3/2 gets its own plan; it is written after the author's answers.

**Scope**: the second variation of the discrete functional along the 492 stored negative vectors of the supplementary read of M5.70 on their own backgrounds, with the count at half-integer order and the block's assembly checked against known answers on the read's grids; it does not license a value of the continuum operator, a count beyond the vectors read, an instability under a dynamics of record, or any change to the record of M5.70, which stays NOT READ.

**Findings.** The author's two checks were run with no new solve. The count and the assembly hold their known answers at the axis, an independently written energy reproduces every stored negative value read, and in each coupled key a vector of positive kinetic norm carries a negative value: under the plan's rule the negative values survive both checks, with one disclosed reading of the plan that is laxer than its words.

**Research docs created / updated.** [`m5_73_findings.md`](m5_73_findings.md); [`m5_73_summary.json`](../data/m5_73_summary.json); [`m5_73_checks.py`](../scripts/m5_73_checks.py), [`m5_73_report.py`](../scripts/m5_73_report.py); the figure [`m5_73_energy_ratio.png`](../plots/m5_73_energy_ratio.png); this page; the [roadmap](../m5_roadmap.md).
