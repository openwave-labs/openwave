# M5.70, amendment 1 (2026-12-11): the author's answer folded into the energy rows, before any run

> A part of the record of [M5.70](m5_70_task_details.md); section, equation, row and control numbers that name no file refer to its [TASK PLANNING](m5_70_task_details.md#task-planning-2026-12-10-staged-the-words-are-frozen-before-any-run). It folds [the author's answer of 2026-12-10](m5_70_task_details.md#the-authors-answer-to-the-five-questions-2026-12-10-recorded-2026-12-11) ([discussioncomment-20298170](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20298170); [thread record](m5_32_convo.md); archived verbatim in [`../archive/d186/`](../archive/d186/_INDEX.md)) into the energy rows, under the scope the maintainers ruled on 2026-12-11. Nothing had run on any row when it was written.

## I. What changes, and what stands

Where this amendment and the plan differ, this amendment governs. § 0 of the plan stands: no Hessian read and no kicked relaxation in this go, and the rows are E, E0 and EC with the instrument IE. Every sentence of the plan not named here stands.

| Item | Change | Section |
| --- | --- | --- |
| readings | A2 is the reading of the rows (the author's form); B is a control column; the trace-moment form is dropped. No row changes for this | I |
| walls | a wall at 100 on rows E and E0; rows EC at the walls 8, 100 and 471, at every δ | II |
| δ | δ = 0.003 added to rows E, E0, EC, guarded by C-5 (extended), trimmed right after the keys at ε = δ/100 | II, IV, VI |
| ε | a third ε, δ/100, at the wall 8 only, both readings, every coupling and δ; a resolution rule for ε | II, V |
| the registered read | OW70-R, parts (a), (b), (c), recorded word for word, scored by the rules of § III | III |
| controls | C-5 extended; C-6 and C-7 given their scope on the new rows; C-19 (the first-order numbers); C-20 (the failing input of part (a)) | IV |
| prints | the trend in ε on three points and the ε = 0 column; the scaling in δ on three points | V |
| budget | recomputed, the trim order rewritten | VI |

**Audit (2026-12-11).** The amendment was audited once, in a fresh context, before it was made public: no blocker, four major findings (the walls of part (c); the scope of C-6 on the new wall; no shown sensitivity of part (a) at the smaller ε; part words that two readers could assign differently) and ten minor ones. All were folded by the maintainers by hand; the folds were not audited again. The audit reproduced with its own code the first-order shifts and their exponents, the quadrature errors, the sizes of (23) per key, the stand-in's ratios, the key counts, the budget and every trim step, and checked every quotation against the archived answer.

**The sentences of the energy table** (replacing the one of § 0): under A2, "the energy of the symmetric continuous-core line under A2, the author's form, at this ε; no statement on whether it is a minimum (no Hessian read in this go)"; under B, the same with "under B, a control column (what a turn of the frame that is not free would cost)"; for E0, "under the unweighted term (ε = 0)"; for EC, "at zero coupling".

## II. The rows as amended

| Rows | Reading, ε | $`K_\lambda / \sqrt{\kappa H}`$ | δ | Walls (Grids: 1500 And 3000 Radii From $`10^{-7}`$) | Keys, Solves |
| --- | --- | --- | --- | --- | --- |
| E | A2, B; ε = δ/10, δ/30 | 0.0126, 0.051, √10 | 0.03, 0.01, 0.003 | R = 0.5, 1, 2, 4, 8, 15, 32, 100, 128, 471 | 360, 720 |
| E | A2, B; ε = δ/100 | the same | the same | R = 8 | 18, 36 |
| E0 | the unweighted term, ε = 0 | the same | the same | the ten walls of E | 90, 180 |
| EC | none | 0 | the same | R = 8, 100, 471 | 9, 18 |

The solver, its end words, RESOLVED and the seeds are those of § 4 and § 6 of the plan, unchanged.

**The couplings at δ = 0.003.** In units of $`K_\lambda / (\delta \sqrt{\kappa H})`$ they are 4.2, 17 and 1054 (at δ = 0.03: 0.42, 1.7, 105; at δ = 0.01: 1.26, 5.1, 316). On the closed form of zero coupling the first-order excess over the bound (4) is $`0.8696 \ K_\lambda / (\delta \sqrt{\kappa H})`$ times the bound, by the scaling of the closed form: 3.65, 14.8 and 917 at δ = 0.003. A first-order estimate expands about the profile of zero coupling and holds while that excess is small against the bound; at δ = 0.003 it is several times the bound at the smallest coupling, so there the first-order numbers are a reference and not an estimate. At √10 first order overshoots the relaxed lines of M5.68 already at δ = 0.03 and 0.01 (an excess of 91.7 and 275 times the bound, against 42.04 and 109.18 in M5.68's record).

**ε resolved by the grid** (a rule on every E key, on each of its two grids, read on the end profile): at least 40 free nodes where the weak pair's gap $`2b`$ is under ε, and at least 20 nodes where $`0.1 \le w(2b) \le 0.9`$. A key that fails it reads **ε NOT RESOLVED BY THE GRID**: its energy is printed and it gives no ε read and no key of OW70-R. Basis: 40 is the count of C-14 of the plan; 20 is the amendment's own choice. Plan time, on the closed form of zero coupling (a stand-in for the end profile): from 580 nodes under ε to 2352, and from 74 to 222 nodes in the band, over every wall, δ, ε and grid; the failing input ε = $`10^{-7} \delta`$ gives 0 and 0 on every grid (run). The core at δ = 0.003 holds 858 nodes inside the half radius 0.034 at the wall 471 on 1500 radii.

## III. The registered read OW70-R

The author registered it "code level, not physics", "At the stated walls (0.5 to 471) and couplings:", word for word:

| Part | The Author's Words |
| --- | --- |
| (a) | "A2, exterior. The energy difference between the walls at 100 and 471 agrees with the zero-coupling exterior within the grid's own convergence error. No term grows as ln R." |
| (b) | "B, exterior. The same difference matches πK_λδ²·ε⁴/(δ⁴+ε⁴)·ln(471/100) within 5 %." |
| (c) | "Size. At ε = δ/10, the excess over the bound shifts from the unweighted term by −2.56 % (A2) and by +2.96 to +2.98 % (B), as your first-order numbers give, within 1 % of that excess." |

The author adds: "If (a) or (b) fails, the code or the identities fail, not the physics." OpenWave's reading of that sentence (the author calls the whole read code level, and names (a) and (b) in it): a miss of (a) or (b) is a fault of the code or of the identities; the numbers of (c) are the plan's own (§ 1 row 13), of first order in the coupling on the profile of zero coupling (§ II), so a miss of (c) at a coupling can also say that first order does not hold there.

**The quantities.** With $`T_{\mathrm{b}} = \tfrac{\pi}{3} \sqrt{\kappa H} \ \delta^3`$ the bound (4), $`T_0`$ the E0 row and $`T_C`$ the EC row of the same δ and wall, $`T_R`$ a row under reading R:

```math
s_R = 100 \ \frac{T_R - T_0}{T_0 - T_{\mathrm{b}}} , \qquad D = T(471) - T(100) , \qquad X_R = D_R - D_C , \qquad e_R = \left\lvert X_R^{(1500)} - X_R^{(3000)} \right\rvert \qquad (22)
```

```math
F_{19} = \pi K_\lambda \delta^2 \ \frac{\varepsilon^4}{\delta^4 + \varepsilon^4} \ \ln \frac{471}{100} \qquad (23)
```

$`s_R`$, $`X_R`$ are read on the 3000-radius ends, the 1500-radius values printed beside. (23) is (19) at the walls of (b), and the author's formula.

**OpenWave's reading of every term the author leaves open** (each named as OpenWave's):

| Term | OpenWave's Reading |
| --- | --- |
| "the zero-coupling exterior" | $`D_C`$, the same difference of the EC rows at the same δ, on the same grids |
| "the grid's own convergence error" | $`e_R`$ of (22): how much the read difference itself changes between the two grids of its solves. On a fixed profile it is three times the 3000-radius error under convergence as the square of the spacing (the stand-in below: the errors of $`D`$ on the two grids are in the ratio 4.00) |
| "agrees ... within" (a) | $`\lvert X_{A2} \rvert \le e_{A2} + 10^{-12} \ T_{A2}(471)`$; the second term covers round-off (the amendment's own choice) |
| "No term grows as ln R" (a) | the same test; its sensitivity per key, the smallest coefficient of $`\ln R`$ the test detects, $`c^{*} = (e_{A2} + 10^{-12} T_{A2}(471)) / \ln 4.71`$, printed as $`c^{*} / (\pi K_\lambda \delta^2)`$ beside B's $`1 - w(\delta)`$ ($`1.0 \times 10^{-4}`$ at δ/10, $`1.23 \times 10^{-6}`$ at δ/30). A key is read only where $`c^{*} / (\pi K_\lambda \delta^2) \le (1 - w(\delta)) / 3`$, that is where the test would detect a third of the coefficient B carries at that ε; otherwise it reads NOT SENSITIVE ON THESE GRIDS (the amendment's own rule; the factor 3 is its own choice). Beside each A2 key the same test applied to the B row of that key is printed |
| "The same difference" (b) | $`X_B`$, B's difference less the zero-coupling difference |
| "matches ... within 5 %" (b) | $`\lvert X_B - F_{19} \rvert \le 0.05 \ F_{19}`$ |
| readable (b) | a key is READABLE when $`e_B \le 0.05 \ F_{19}`$: the two grids of the read agree within the window. Basis: the stand-in's error of the finer grid is a third of $`e_B`$, so a readable key carries an error of at most a third of the window. Otherwise NOT READABLE ON THESE GRIDS, with $`X_B`$, $`F_{19}`$ and $`e_B`$ printed |
| where (c) is taken | every wall of rows E at ε = δ/10, as "At the stated walls (0.5 to 471)" reads; $`s_R`$ of (22). The registered numbers are the plan's at the wall 8 (§ 1 row 13). To first order A2's shift is the same at every wall and B's moves with it (+2.885 at the wall 1, +2.957 at 8, +3.044 at 100, +3.097 at 471, at δ = 0.03), within one point of the registered numbers everywhere; the first-order shift of each wall is printed beside the read |
| "within 1 % of that excess" (c) | one hundredth of the excess, that is $`\lvert s_R - s^{\mathrm{reg}} \rvert \le 1`$ percentage point; the stricter reading, $`\lvert s_R - s^{\mathrm{reg}} \rvert \le 0.01 \lvert s^{\mathrm{reg}} \rvert`$, printed beside, never scored |
| the registered numbers (c) | $`s^{\mathrm{reg}}`$ = −2.56 (A2, both δ). For B the author wrote a range, "+2.96 to +2.98"; OpenWave maps it to +2.96 at δ = 0.03 and +2.98 at δ = 0.01, the two δ of the plan's +2.957 and +2.976 (the mapping is OpenWave's); the plan's numbers are printed beside |
| δ = 0.003 | (a) and (b) are read there on the keys that run; (c) is not scored there (the author registered no number): the shifts are printed against the first-order +2.9965 (B) and −2.5570 (A2) |

**Beside (b), a print that is never the read:** in the one solve at the wall 471, the energy of B's term over the annulus from the first node at or beyond 100 to 471, against (23) at the same radii (stand-in: within $`1.7 \times 10^{-13}`$ at δ/10 and $`5 \times 10^{-11}`$ at δ/30, relative).

**Plan-time sizes** (probes on the closed form of zero coupling at every coupling, evaluated with the run's quadrature on the rows' grids; no relaxed solve). This is the error of the quadrature on a fixed profile, a stand-in for the error of a relaxed solve, which the run measures. On the stand-in the quartic and the pin are the same in every row, so their error cancels exactly in $`X_R`$; on relaxed rows it will not, and the no-cancellation column ($`e`$ of each difference added) bounds that case. The relative errors are the same at every δ (the closed form is a function of $`\rho / \sqrt{\delta}`$ and the grids are geometric) and vary with the coupling through $`K_\lambda / \delta`$.

| Quantity | 1500 Radii | 3000 Radii |
| --- | --- | --- |
| $`T_C / T_{\mathrm{b}} - 1`$ at the walls 8, 100, 471 | $`6.14, \ 7.96, \ 9.20 \times 10^{-6}`$ | $`1.53, \ 1.99, \ 2.30 \times 10^{-6}`$ (M5.68's relaxed rows: 1.0000015 and 1.0000023 at 8 and 471) |
| a row's total at the three couplings, every reading, relative | $`2.3 \times 10^{-6}`$ to $`7.7 \times 10^{-6}`$ | $`5.7 \times 10^{-7}`$ to $`1.9 \times 10^{-6}`$ |
| $`D_C / T_C(471)`$ (zero in the continuum: quartic and pin vanish beyond 100 on the closed form) | $`1.24 \times 10^{-6}`$ | $`3.1 \times 10^{-7}`$ |
| $`e`$ of one difference $`D`$, over $`T(471)`$ | $`3.5 \times 10^{-7}`$ to $`9.3 \times 10^{-7}`$ | |

| Part, ε | $`F_{19} / T(471)`$ (First-Order $`T`$) | $`e / F_{19}`$, Cancelling | $`e / F_{19}`$, No Cancellation | $`\lvert X_{3000} \rvert / e`$ | Expected Under The Rule |
| --- | --- | --- | --- | --- | --- |
| (b), δ/10 | $`1.42 \times 10^{-4}`$ (0.0126, δ = 0.03) to $`5.18 \times 10^{-4}`$ | $`6.7 \times 10^{-4}`$ at every key | $`6.7 \times 10^{-4}`$ to $`1.0 \times 10^{-2}`$; to $`4.1 \times 10^{-2}`$ by the audit's sum | | READABLE at all 9 keys ($`X / F_{19} - 1 = 2.2 \times 10^{-4}`$); under the audit's sum the margin is thin (0.041 against 0.05) |
| (b), δ/30 | $`1.76 \times 10^{-6}`$ to $`6.57 \times 10^{-6}`$ | 0.053 at every key | 0.053 to 0.82; to 3.3 by the audit's sum | | NOT READABLE ON THESE GRIDS at all 9 keys (margin thin: 0.053 against 0.05; $`X / F_{19} - 1 = 0.018`$ on the stand-in) |
| (a), A2 | | | | 0.333 at every key | AGREES at every key; $`c^{*} / (\pi K_\lambda \delta^2)`$ from $`6.6 \times 10^{-8}`$ (cancelling) to $`1.0 \times 10^{-6}`$ (no cancellation, 0.0126, δ = 0.03), and to $`4.1 \times 10^{-6}`$ by the audit's sum, above B's $`1.23 \times 10^{-6}`$ at δ/30: such a key reads NOT SENSITIVE ON THESE GRIDS |
| (a) applied to B | | | | 1503 (δ/10), 19.2 (δ/30) on the cancelling stand-in; about 0.3 at δ/30 by the audit's sum | fails at δ/10, as C-20 asks; at δ/30 it fails only where the errors cancel, which is why (a) carries its sensitivity rule |

The two no-cancellation figures differ in how the errors are combined: the first adds the errors $`e`$ of the two differences; the audit's sum adds the errors of the quartic, the pin and the regular term separately. Neither is the run's own error, which the run measures per key by (22). The maintainers' arithmetic was redone: (23) is $`1.42 \times 10^{-4}`$ of the first-order energy at 0.0126, δ = 0.03, ε = δ/10 and $`1.76 \times 10^{-6}`$ at δ/30.

**The scoring table.** Every key ends with one word of five kinds: a pass (AGREES, MATCHES, WITHIN ONE POINT); a failure; a word of its part's own rule (NOT SENSITIVE ON THESE GRIDS, NOT READABLE ON THESE GRIDS); NOT READ (a solve it uses is not CONVERGED, its pair is not RESOLVED, it reads ε NOT RESOLVED BY THE GRID, or a control guarding it is not met); CUT (trimmed).

| Part | Keys | Words Per Key |
| --- | --- | --- |
| (a) | A2 at the walls 100 and 471 against EC; 3 couplings, ε = δ/10 and δ/30, δ = 0.03, 0.01, 0.003: 18 keys | AGREES; A DIFFERENCE BEYOND THE GRID ERROR (its sign printed); NOT SENSITIVE ON THESE GRIDS; NOT READ; CUT |
| (b) | B at the same 18 keys | MATCHES; DOES NOT MATCH; NOT READABLE ON THESE GRIDS; NOT READ; CUT |
| (c) | A2 and B at ε = δ/10, 3 couplings, δ = 0.03 and 0.01, the ten walls: 120 keys (the 12 at the wall 8 are never trimmed) | WITHIN ONE POINT; OUTSIDE ONE POINT; NOT READ; CUT |

**The word of a part,** the same rule for the three parts, by the first test that holds, with the count of keys of each kind printed beside it:

| Order | Word Of The Part | Condition |
| --- | --- | --- |
| 1 | NOT MET | a key has a failure word (the keys listed; for (c) each with its wall, its coupling and $`K_\lambda / (\delta \sqrt{\kappa H})`$) |
| 2 | NO KEY READ | no key has a pass word |
| 3 | PARTLY READ | a key reads NOT READ |
| 4 | MET | every other case: each key passes, or carries a word of its part's rule, or is CUT |

The sentence of a part NOT MET (OpenWave's wording of the author's sentence quoted above): for (a) or (b), "the code or the identities fail at the listed keys, by the author's registered read"; for (c), "the first-order numbers do not describe the relaxed line at the listed keys".

## IV. Controls

One rule (§ 5 of the plan): a control not met after three tries means no read from what it guards.

| # | Control | Known Answer, Bar | The Input That Fails It | Guards |
| --- | --- | --- | --- | --- |
| C-5 (extended) | the EC rows at δ = 0.003 (walls 8, 100, 471) and at the walls 100 and 471 at δ = 0.03 and 0.01; C-5 stands for its own keys | $`T_C / T_{\mathrm{b}}`$ between $`1 - 10^{-6}`$ and $`1 + q + 10^{-6}`$, with $`q`$ the closed form's own excess on that grid and wall (the table of § III). Basis: the closed form is the minimizer of zero coupling and the rows' seed, so a descent ends at or below it, and the energy of a continuous field is at or above the bound up to the quadrature; M5.68's relaxed rows on 3000 radii agree with $`q`$ to their seven printed digits | the coupling read from a default of √10: about 300 times the bound at δ = 0.003 by M5.68's exponent 2.144 (derived) | EC and every key of OW70-R at that δ; all rows at δ = 0.003 |
| C-19 | the first-order numbers: IE's functional (its new code), evaluated with no solve on the closed form of zero coupling at the wall 8, both grids, the three couplings, δ = 0.03, 0.01, 0.003, ε = δ/10, δ/30, δ/100: $`s_R`$ of (22). The same evaluation at the other walls gives the first-order prints of part (c) | the continuum values of the table below within $`10^{-3}`$ percentage points. Plan time on the run's quadrature, with the denominator of (22): the largest deviation found is $`5.2 \times 10^{-5}`$ (B, δ/10, coupling 0.0126, δ = 0.03, 1500 radii; the audit's evaluation); the bar is the amendment's own choice, above that and the rounding of the table ($`5 \times 10^{-5}`$) | the weight taken on the half-gap in place of the gap: −9.490 (A2), +13.645 and +13.947 (B) at δ/10 (run) | (c), the ε read, the value of IE's regular term |
| C-20 | part (a)'s test applied to the B rows at √10, ε = δ/10, each δ that runs | reads A DIFFERENCE BEYOND THE GRID ERROR: $`\lvert X_B \rvert \gt e_B + 10^{-12} T_B(471)`$; stand-in ratio 1503 | $`D`$ formed from one wall twice ($`X = 0`$): reads AGREES (derived) | (a) |

**The scope of two controls of the plan on the rows as amended.** C-6 (the ε = 0 column at √10 against M5.68's record) is read at M5.68's nine walls and at δ = 0.03 and 0.01, where that record exists; E0 at the wall 100 and at δ = 0.003 has no record to compare with and is guarded by C-3 and C-5 (extended). C-7 (the tail (19) between the walls 32 and 471) is read at δ = 0.03 and 0.01 as worded; at δ = 0.003 it is not read (the wall 32 is trimmed first there), and B's rows at that δ are guarded by C-3 and C-19.

**The first-order shifts** (continuum, wall 8, percent of the unweighted excess; A2 is the same at every δ; recomputed: § 1 row 13 reproduced):

| δ | A2: δ/10, δ/30, δ/100 | B: δ/10, δ/30, δ/100 | Local Exponents In ε (A2; B) |
| --- | --- | --- | --- |
| 0.03 | −2.5570, −0.2959, −0.0270 | +2.9568, +0.3074, +0.0272 | 1.963, 1.990; 2.061, 2.013 |
| 0.01 | the same | +2.9757, +0.3076, +0.0272 | the same; 2.066, 2.014 |
| 0.003 | the same | +2.9965, +0.3079, +0.0272 | the same; 2.071, 2.014 |

At the walls 100 and 471 B's shift at δ/10 grows with $`\ln R`$ (δ = 0.003: +3.0836 and +3.1371); A2's does not.

## V. The prints: the trend in ε and the scaling in δ

Both are printed, with no word.

```math
p_\varepsilon = \frac{\ln \left[ (T_{\varepsilon_1} - T_0) / (T_{\varepsilon_2} - T_0) \right]}{\ln (\varepsilon_1 / \varepsilon_2)} , \qquad p_\delta = \frac{\ln \left[ Q(\delta_1) / Q(\delta_2) \right]}{\ln (\delta_1 / \delta_2)} , \quad Q = T \ \text{or} \ T - T_{\mathrm{b}} \qquad (24)
```

| Print | Keys | What Is Printed |
| --- | --- | --- |
| the trend toward ε = 0 (the author's ask) | the wall 8, each reading, coupling and δ: three ε and the E0 column | the sizes $`T_\varepsilon - T_0`$ at δ/10, δ/30, δ/100 and $`p_\varepsilon`$ between neighbors, each size with its change between the two grids beside it; at the other walls the two-ε read of § 7 of the plan |
| the scaling in δ | the walls 8 and 471, each reading (A2 and B at each ε that runs at the wall, E0, EC) and coupling | $`T`$, $`T / T_{\mathrm{b}}`$, $`T - T_{\mathrm{b}}`$, and $`p_\delta`$ of both between 0.03 and 0.01 and between 0.01 and 0.003 |

## VI. The budget

In the units of § 10 of the plan: a solve at its caps is $`20000 \times 1.5 + 40 \times 30 = 31200`$ node-evaluations per node, a key pair (1501 and 3001 nodes) $`1.40 \times 10^{8}`$.

| Rows | Keys | Solves | At Caps |
| --- | --- | --- | --- |
| E, ε = δ/10 and δ/30 | 360 | 720 | $`5.06 \times 10^{10}`$ |
| E, ε = δ/100 | 18 | 36 | $`2.5 \times 10^{9}`$ |
| E0 | 90 | 180 | $`1.26 \times 10^{10}`$ |
| EC | 9 | 18 | $`1.3 \times 10^{9}`$ |
| **all** | **477** | **954** | **$`6.70 \times 10^{10}`$ node-evaluations; the plan's 272 keys: $`3.8 \times 10^{10}`$ (ratio 1.75)** |

The controls of this amendment read rows that exist or evaluate the closed form: no solve. **Parallel shape:** unchanged; one queue of at most 12 single-threaded processes (one thread each), one solve per process, longest first; the solves are independent, and a solve is sequential by its method (a documented choice). **The timing unit:** the E parts of § 10 unchanged (the per-iteration cost does not depend on δ or ε; the node counts are the same). **The projection:** the total of the queue over 12 slots at caps, against the cap of the go. **The trim,** once, before the controls, while the projection passes the cap, the first step still in this order is taken:

| Step | Removed | Keys Removed | Keys Left | At Caps Left |
| --- | --- | --- | --- | --- |
| 1 | every key at ε = δ/100 | 18 | 459 | $`6.45 \times 10^{10}`$ |
| 2 | δ = 0.003, E and E0 at the walls 0.5, 1, 2, 4, 15, 32, 128 | 105 | 354 | $`4.97 \times 10^{10}`$ |
| 3 | δ = 0.003 whole (E, E0 at 8, 100, 471; EC) | 48 | 306 | $`4.30 \times 10^{10}`$ |
| 4 | E and E0 at the walls 0.5, 1, 15, δ = 0.03 and 0.01 | 90 | 216 | $`3.03 \times 10^{10}`$ |
| 5 | E at δ = 0.01, ε = δ/30, walls 2, 4, 8, 32, 128 | 30 | 186 | $`2.61 \times 10^{10}`$ |

**Never trimmed:** the controls; the keys of OW70-R at δ = 0.03 and 0.01 (E at the walls 100 and 471 at δ/10 and δ/30, E at the wall 8 at δ/10, E0 and EC at 8, 100 and 471; the keys of (c) at the walls 0.5, 1 and 15 can be trimmed at step 4 and then read CUT); at δ = 0.03 every E key at the walls 2, 4, 8, 32, 128, 471; at δ = 0.01 the same at ε = δ/10 and ε = 0. A trimmed key reads CUT, "trimmed at launch"; a trimmed ε or δ is listed under "Not computed". If the projection still passes the cap when the list is spent, the go does not start and the plan returns for an amendment. **The wall cap:** 48 hours from the go; a running row is saved and reads CUT. What does not fit is named for the roadmap's COMPUTE HELP WANTED table.

## VII. What version 6.0 of the volume prints, and what was known

Version 6.0 of the author's volume (10 December 2026, volume 1, the text file of the [citations](../../theory/_CITATIONS.md); none of its code was run). Evidence, not resolution: nothing of it was checked on OpenWave. The grades quoted are the volume's own letters: S for a statement derived under its stated assumptions, H for a hypothesis.

| Lines | What It Prints | What It Leaves Open For This Task |
| --- | --- | --- |
| 3058 to 3065 | the paragraph on the eigenvalue gradient as in version 5.9: the term is not twice differentiable at a degenerate weak pair; a smooth replacement from the trace moments, graded there as a hypothesis | no regular form of the kind of A2 is written: A2 rests on the thread answer alone |
| 5214 to 5215 | the regular gap filter, unchanged, "harmless for ϵ well below the vacuum minor gap" (as the text extraction prints it) | no value of ε; and item 31 (iii) reads the vacuum minor gap as zero, so the vacuum has no gap for ε to be below: the rows keep δ as a vacuum number of the pin |
| 7597 to 7606 | item 31 (ii), graded S there: the connection on the minor plane is the electromagnetic potential and "carries no separate phase stiffness"; the lines forced by charge read as strings of that connection | the reason A2 is the reading. The rows test the code (part (a)), not the identity or the reading |
| 7605 to 7616 | item 31 (iii), S for the mode structure and H for the reading: the minor gap as a complex field with zero vacuum value, switching on in cores | the rows hold δ fixed in the pin's target; no field of δ is computed; the scaling in δ is a print |
| 7636 to 7641 | what the volume registers for its next version: the biaxial gap read from the potential, modes bound to cores, the gap induced around a point charge against a hydrogen line, the flux on a hedgehog, a chiral run | none names this task or its rows |

**Version 6.1** (11 December 2026, filed in the citations the day of this amendment; announced on the thread after the amendment was drafted, [thread record](m5_32_convo.md); none of its code was run; evidence, not resolution). What it prints that bears on these rows: its abstract replaces the working action by one parent card whose vacuum has an exactly degenerate minor pair, a zero vacuum gap by construction, with the field of light an independent field (version 6.0 read light as the connection on the minor plane, the reason the answer gives for A2); its ledger of lines reads the lines of the minor pair as tensionless; its paragraphs on the eigenvalue gradient and on the gap filter read as in 6.0, and its list of asks still names M5.68. The rows of this amendment stand on the action (1) of M5.68 with δ a fixed number of the pin, the action the answer of 2026-12-10 was written for. Whether they remain the author's ask on the card of 6.1 is not decided by the volume and is a question for the author, not for these rows.

**Not blind.** When this amendment was written the following were known: the first-order shifts and energies (§ 1 row 13, recomputed and extended here), the formula (19), M5.68's energies at zero coupling and at √10 at δ = 0.03 and 0.01 (the E0 rows at √10 and the EC rows at those δ rerun them), and the quadrature of the closed form on the rows' grids. Part (c) quotes the plan's own numbers. No line was solved at plan time, at any coupling or δ.

## VIII. Expectations, deviations, not computed

**Registered expectations of the drafter** (marked as such; not scored):

| # | Expectation | Basis |
| --- | --- | --- |
| XA1 | (a) MET, about 85 percent | stand-in $`\lvert X \rvert / e = 0.333`$ at every key; A2's term vanishes where $`b' = 0`$ |
| XA2 | (b): MATCHES at every key at δ/10 and NOT READABLE ON THESE GRIDS at most keys at δ/30, part word MET, about 75 percent | stand-in $`e / F_{19}`$ of $`6.7 \times 10^{-4}`$ and 0.053; C-7 |
| XA3 | (c) NOT MET, with OUTSIDE ONE POINT at √10 for at least one reading at each δ, about 60 percent; WITHIN ONE POINT at 0.0126 for both readings at δ = 0.03, about 70 percent | first order overshoots M5.68's relaxed excess at √10 by a factor 2.2 to 2.5 (§ II) |
| XA4 | the relaxed $`p_\varepsilon`$ at 0.0126 within 0.2 of the first-order exponents of § IV, about 60 percent | first order at the smallest $`K_\lambda / \delta`$ |
| XA5 | every key at δ = 0.003 at the walls 8 and above RESOLVED, about 75 percent | M5.68: every key of action (i) RESOLVED; the stand-in's quadrature is the same at every δ |

**Questions to the author.** None: every term the author left open is read by OpenWave and named as such in § III.

**Deviations.** None at the amendment.

**Not computed.**

| Item | Why |
| --- | --- |
| any Hessian statement; the kicked relaxations | § 0 of the plan stands |
| rows at a fixed ratio of the coupling to δ | not in the maintainers' scope; the scaling in δ is read at fixed couplings |
| the trace-moment form | dropped by the author's answer: a hypothesis of the volume with no fixed coefficients |
| the author's reasons of version 6.0 (the minor-plane connection, δ as a field, the arrow of the time axis, the nucleon card) | none is tested by these rows beyond the code-level read of OW70-R |
| ε = δ/100 at walls other than 8; part (b) at ε = δ/100 | the trend in ε is read at the wall 8 |
| part (c) scored at δ = 0.003 | no number registered there; printed |
| parts b and c of the stub | not in this go |

## IX. The author's answer of 2026-12-11, and one print added (appended 2026-12-11)

The question § VII left for the author was put on the thread, and the author answered it the same day ([discussioncomment-20320610](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20320610); [recorded](m5_70_task_details.md#the-authors-answer-to-the-two-questions-of-the-amendment-post-2026-12-11); [thread record](m5_32_convo.md)): "Run the rows as amended. The M5.68 action with δ = 0.03, 0.01 and 0.003, and A2 with B as the control, is still what I want." The author quotes the result "as on the M5.68 action, not as the parent card's." No row, key, control, word, score or trim step of §§ I to VIII changes.

**One print is added, with no word and no solve.** The author states an expectation: "If the A2 differences X_A2 shrink toward zero as δ → 0 at fixed ε/δ, that is the continuity check 6.1 needs." The keys of part (a) hold those differences. For each coupling and each of ε = δ/10 and δ/30, one line lists, at δ = 0.03, 0.01 and 0.003, on the 3000-radius ends with the 1500-radius values beside:

| Printed | What It Is |
| --- | --- |
| $`X_{A2}`$ and $`e_{A2}`$ | the difference and the grids' error of (22) |
| $`X_{A2} / (\pi K_\lambda \delta^2 \ln 4.71)`$ | the same difference as a coefficient of $`\ln R`$ in the unit of § III's sensitivity print (the energies scale with $`\delta^2`$, so the bare difference falls with δ under any reading) |
| the word of part (a) on that key | as scored in § III, unchanged |

This is OpenWave's way of showing the author's sentence; it is not a part of OW70-R and is not scored. Where part (a) AGREES at each δ, the print shows a zero within the grids' error three times and no trend can be fitted. If step 3 of the trim removes δ = 0.003, the line stands on two δ and the missing one is listed under "Not computed". This section was written by the maintainers after the audit of this amendment and was not audited.
