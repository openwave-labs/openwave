# M5.69, findings (the go of 2026-12-08)

> The record of the rows of [M5.69](m5_69_task_details.md): one B = 1 hedgehog of the matter energy of calibration D at a frozen gap, relaxed on three grids from two starts, and the lowest modes of its static Hessian read against the author's gate. The plan (§§ 1 to 14), the author's answer of 2026-12-08 and plan amendment 1 are in the task document; section, equation, fact, test and control numbers that name no file refer to them. Roadmap row: [`m5_roadmap.md`](../m5_roadmap.md). Summary: [`m5_69_summary.json`](../data/m5_69_summary.json).
>
> **A second reading, dated 2026-12-09.** §§ 1 to 13 and the lead below are the record of 2026-12-08 and stand as run. [§ 14](#14-the-read-of-amendment-2-2026-12-09) reads the same stored ends and vectors again under plan amendment 2, written after the author's answer of 2026-12-09: under that amendment the task word is STABLE ON TWO GRIDS with the gap frozen, in one box, on one stencil. The amendment was written with every number of the run known, the equality it tests is an identity of the symmetry and not a stability test, and OpenWave's reading of the weight in its condition (i) decides the word (§ 14.1; the limits are in § 14.8).

**Lead.** **The task's stability word is not given.** The Hessian units of the hedgehog ends at 96 and 144 nodes, HE-RH-96 and HE-RH-144, each read label 5a, NEGATIVE WITHIN THE SOFT SPAN, NOT PASSED AS A TRANSLATION (test 5a of amendment 1 § III), which gives the author's gate no word on either grid; the two states are U and U, and the table of § 6 gives no word. The rule prints two reasons for each: the negative vectors are not CLEAN TRANSLATIONS (each is ISOROTATION-LIKE with $o_t^-$ = 0), and the steps from 72 to 96 and from 96 to 144 read FLAT and FLAT. HE-RH-72 reads label 7, a print that never enters the word. This contradicts the registered expectation XE5 (STABLE ON TWO GRIDS, 70 percent). **What the negative values are, as read:** the three lowest values of each unit are its three ISOROTATION-LIKE pairs, and their sum agrees with the sum of the three isorotation terms of equation (11), the first-order term of the gradient left at the end: $-4.6444 \times 10^{-7}$ against $-4.6439 \times 10^{-7}$ fm⁻² at 96 and $-6.3981 \times 10^{-6}$ against $-6.3981 \times 10^{-6}$ fm⁻² at 144 (at 72, where both are positive, $3.396 \times 10^{-8}$ against $3.394 \times 10^{-8}$). The ends at 96 and 144 are SETTLED, with gates $G$ of $2.5 \times 10^{-4}$ and $3.7 \times 10^{-4}$ fm⁻²; the end at 72 is CONVERGED. No negative vector lies beyond the six (every projected quotient is positive), the translation values are positive, and the seventh value of each unit lies just above the lowest level of the vacuum (§ 7). **The sizes did not shrink with the spacing: they rose** (0, $1.58 \times 10^{-7}$, $2.14 \times 10^{-6}$ fm⁻² at 72, 96, 144), and the steps read FLAT because the margins of the steps ($8.1 \times 10^{-5}$ and $8.4 \times 10^{-5}$ fm⁻², set by the solver's residuals) are 40 to 500 times the sizes: the margins, not the sizes, set the step words (§ 9). The comparison words of § 8 read MATCHES THE RADIAL HEDGEHOG for the energy, the mean moment and the baryon rms; the energy word was fixed in advance by the plan and checks the stencil, the descent and the fit, not the model. The pair words read SAME HEDGEHOG at 96 and at 144, so the Hessian units of the deformed starts did not run, by the plan's rule. Every control was met; every row ended at rest; nothing was cut or trimmed.

| Unit | End | Word Or Label |
| --- | --- | --- |
| RH-72, RH-96, RH-144 | CONVERGED, SETTLED, SETTLED | HEDGEHOG END each |
| RD-96, RD-144 | SETTLED, SETTLED | HEDGEHOG END each; pair words SAME HEDGEHOG at 96 and 144 |
| HE-RH-72 | both runs CONVERGED and agreeing | label 7, NO NEGATIVE MODE BEYOND THE SIX, CONVERGED (a print) |
| HE-RH-96 | both runs CONVERGED and agreeing | label 5a, NEGATIVE WITHIN THE SOFT SPAN, NOT PASSED AS A TRANSLATION; state U |
| HE-RH-144 | both runs CONVERGED and agreeing | label 5a, NEGATIVE WITHIN THE SOFT SPAN, NOT PASSED AS A TRANSLATION; state U |
| HE-RD-96, HE-RD-144 | not run (§ 5) | no label: the pair word is SAME HEDGEHOG |
| The task word | | none (U at 96, U at 144); both labels printed |
| The comparison words | | MATCHES THE RADIAL HEDGEHOG for E, $\bar I$ and the rms |

## 1. The equations as coded

The energy of calibration D at $h$ = 1 on a unit quaternion per node, equation (1), on the cube-corner stencil of § 4:

```math
E = h^3 \sum_c \frac18 \sum_{v \in c} \frac{A}{2} \left[ \sigma_1 + \kappa \sigma_2 + \kappa^2 \sigma_3 \right] \big( D^{(c, v)} \big) + h^3 \sum_n D_\pi \left( 1 - q_{n, 0}^2 \right) , \qquad D^{(c, v)}_{ij} = 2 L_i \cdot L_j \qquad (8)
```

with the gradient through $\partial e_\nabla / \partial D = \frac{A}{2} \mathrm{cof}(1 + \kappa D)$, the lattice inertia (9), the vacuum levels (10), the gradient term (11) and the weight's lower bound (12) as the task document writes them. The margin of a step and the fit of § 8:

```math
m_{cf} = 10 \max(\varphi_c, \varphi_f) + \gamma_c + \gamma_f + \varepsilon_c + \varepsilon_f , \qquad X(h) = \hat X + b h^2 + c h^4 , \quad h = 10 / (N - 1)
```

| Equation Or Rule | Function | Script |
| --- | --- | --- |
| (3), its parts, its gradient; Newton's method; the held ball | `energy_grad`, `parts`, `tri_hess`, `newton`, `solve_inf`, `solve_ball` | [`m5_69_radial.py`](../scripts/m5_69_radial.py) |
| (5), (6), (7), Derrick's ratio, the continuum $r_E$ | `reads`, `r_energy` | `m5_69_radial.py` |
| the result files of the controls and the gates of § 7 | `control_states`, `launch_decision`, `words_allowed`, `hessian_allowed` | `m5_69_radial.py` |
| (8) and its gradient, the projection of $q / \lvert q \rvert$ | `_kernel` (one compiled pass), `Lattice` | [`m5_69_energy.py`](../scripts/m5_69_energy.py) |
| (8), the second path (control C7 only) | `numpy_energy` | `m5_69_energy.py` |
| (9), its eigenvalues and spread | `_inertia`, `inertia` | `m5_69_energy.py` |
| the energy centroid, $r_E$, the baryon density and radius, the link angle | `centroid_rE`, `baryon`, `link_stats` | `m5_69_energy.py` |
| the seeds of § 5; the placed radial fields; the three-grid fit | `hedgehog_seed`, `deformed_seed`, `placed`, `fit3` | `m5_69_energy.py` |
| the continuation, the reads, the repeat test | `run_cont`, `Row.read_light`, `Row.read_end`, `repeat_test`, `repeat_compare` | [`m5_69_static.py`](../scripts/m5_69_static.py) |
| the end word, the row word, the pair word | `end_word`, `row_word`, `pair_word` | `m5_69_static.py` |
| the degree at two points | `degree_of` of [`m5_64_reads.py`](../scripts/m5_64_reads.py), imported unchanged | `m5_69_static.py` |
| the tangent coordinates, the products, (10), the preconditioner | `_tan_shift`, `_tan_acc`, `Op` | [`m5_69_hessian.py`](../scripts/m5_69_hessian.py) |
| the solver and its end rule | `run_solver` of [`m5_64_hessian.py`](../scripts/m5_64_hessian.py), imported unchanged | `m5_69_hessian.py` |
| the reference vectors, the spans, the classes, H3, H4 | `references`, `Spans`, `classify`, `h3_products`, `h4_classes` | `m5_69_hessian.py` |
| (11), (12), the gap | `gamma_terms`, `weight_lower_bound`, `gap_of` | `m5_69_hessian.py` |
| the size, the steps, the labels, the task word | `unit_size`, `step_word`, `steps_of_sizes`, `unit_label`, `task_labels`, `task_word` | `m5_69_hessian.py` |
| the comparison words, the lines of §§ 5 and 8, the record | `comparison_words`, `band_word`, `words_from_records`, `summary`, `plots` | [`m5_69_report.py`](../scripts/m5_69_report.py) |

## 2. The go as a run

The go was given on 2026-12-08. The five scripts were written with their self-tests, then audited independently before any control: 1 blocker (no code path enforced the results of R1 to R3, C1 to C7 and W1), 2 major (H4 was true by construction and its failing input equal to its passing input; the queue's loop could miss the wall cap) and 8 minor. Eight findings were fixed before any control and one needed no change (the split of the seven test vectors of H3 already was that of amendment 4 § III (2) of M5.64's path stage, reading A26); two are limits of the record: the wall cap was tested between chunks of 50 solver iterations, and two failing inputs of H6 (a) are misreadings computed inside the control. The fixes were not audited again.

The timing unit of § 13 ran once (walls, counts and memory only; no energy or read was kept); it ran while the code audit was under way, so before the audit's fixes, none of which changed the compiled kernel of (8). The projection of § 13 was made once, after the fixes and before any control: under five eighths of the cap, so nothing was trimmed. The memory ceiling fixed at the go was 96 GB. The controls ran next, in the plan's order; every control of the first group ended before the first row began. H1 ran beside the relaxations: its runs A and B ended and its result (met) was written before the first Hessian unit began; its failing-input run ended after HE-RH-72 and HE-RH-96 had begun and before HE-RH-144 began. H2 and H5 ran before the correction of H6's own wrong rule between its two tries (§ 3) and were not run again; that correction touched the control's code only. The report script gained the summary and the plots after the rows had ended (new functions only); the words it gives from the end files were the same before and after. The five relaxations started at once; each Hessian unit started when its relaxation had ended. No unit was cut, trimmed, relaunched or resumed, and the wall cap was not reached.

| Unit | Node-Evaluations Spent | At Its Caps (§ 13) |
| --- | --- | --- |
| RH-72 | $2.06 \times 10^{8}$ | $4.85 \times 10^{9}$ |
| RH-96 | $7.54 \times 10^{8}$ | $1.15 \times 10^{10}$ |
| RH-144 | $2.35 \times 10^{9}$ | $3.88 \times 10^{10}$ |
| RD-96 | $7.90 \times 10^{8}$ | $1.15 \times 10^{10}$ |
| RD-144 | $2.68 \times 10^{9}$ | $3.88 \times 10^{10}$ |
| HE-RH-72 | $9.04 \times 10^{8}$ | $4.48 \times 10^{9}$ |
| HE-RH-96 | $2.25 \times 10^{9}$ | $1.06 \times 10^{10}$ |
| HE-RH-144 | $8.08 \times 10^{9}$ | $3.58 \times 10^{10}$ |
| HE-RD-96, HE-RD-144 | 0 (NOT RUN) | |

## 3. The controls

Every control was shown against the input the plan names as failing it; each failing input failed, except the plan's failing input of H4, which cannot fail in these coordinates (below). Plan-time numbers are from separate code.

| Control | Tries | Numbers Against Plan Time | Failing Input Shown | It Guards |
| --- | --- | --- | --- | --- |
| R1 | 1 | E 1450.902912, rms 0.525221, $I$ 199.373298, Δ−N 292.952498 MeV (plan time: the same digits); Derrick residual $-7.0 \times 10^{-9}$; Newton ended on a pure step with no shifted step | $D$ without the factor 2: E 512.972 (plan 512.97); the linear mass term: E 1464.771 (plan 1464.77) | the normalization of every number compared |
| R2 | 1 | E 1450.99518, $I$ 198.79825, rms 0.525117 (plan 1450.995, 198.798, 0.52512); change from 1600 cells $-1.4 \times 10^{-3}$ MeV | the ball radius as the box diagonal: 1450.9086 at $4 \sqrt 3$ (plan 1450.909) and 1450.9040 at $5 \sqrt 3$ | R3 and the box band |
| R3 | 1 | lattice E 1390.946, 1416.973, 1435.827 (relative $-4.14$, $-2.34$, $-1.05$ %, as the plan's table); fits against R2: E $-3.2 \times 10^{-6}$, $I$ $1.3 \times 10^{-5}$, rms $-3.3 \times 10^{-7}$ | the sextic weight doubled (fit 1600.83) and $D$ without the factor 2 (fit 571.57) | equations (8), (9), the radius, the fit |
| C1 | 1 | $4.9 \times 10^{-9}$ (over $\hat q$) and $1.7 \times 10^{-8}$ (projected), bar $10^{-6}$ (plan time $1.9 \times 10^{-9}$) | the cofactor replaced by the identity: 1.34 and 0.99 | every descent and product |
| C2 | 1 | the identity to $3.0 \times 10^{-16}$ (plan $4 \times 10^{-16}$); the checkerboard's $E_2$ = 61.371 with the faces held (plan 61.4) and 85.98 on every node | the centered stencil: $E_2$ = 0 | the stencil at lattice scales |
| C3 | 1 | degrees 1, 2, $-1$, 0, 1, 1 at both points at 72, 96, 97 | each node's sign flipped at random: degrees from the tens to the thousands (the pair of opposite seeds at 72 nodes read −4 and 27 at the two points) | B LOST and every word that needs degree 1 |
| C4 | 1 | spreads $9.5 \times 10^{-15}$, $3.4 \times 10^{-7}$; $3.75 \times 10^{-3}$, $4.59 \times 10^{-2}$ (plan $10^{-15}$, $3.2 \times 10^{-7}$; $3.75 \times 10^{-3}$, $4.59 \times 10^{-2}$) | the cofactor term of (9) dropped: the fit of $I$ 283.09, 42 % off R2 | HEDGEHOG END, Δ−N |
| C5 | 1 | CONVERGED, repeat test passed, E within $1.8 \times 10^{-5}$ of the linear solve; stopped after 5 iterations the repeat test fails | the mass term dropped: the end's E differs by 100 % | CONVERGED, SETTLED, LOOSE |
| C6 | 1 | centroid at the offset within $10^{-6} h$ (plan below $5 \times 10^{-5} h$); the fit of $r_E$ 0.665781 (plan 0.665781) against the continuum 0.665789, $-1.2 \times 10^{-5}$; the twist's angle to $5 \times 10^{-14}$; the flipped node reads UNRESOLVED LINK | the density without its sextic: $+3.9$ %; the link angle as a chord: $1.2 \times 10^{-4}$ | the centroid, $r_E$, the radius's center, UNRESOLVED LINK |
| C7 | 1 | energies to $8.6 \times 10^{-13}$ (placed field at 72) and $2.0 \times 10^{-15}$ (toy of C1); gradients to $2.9 \times 10^{-14}$ | one of the eight corners dropped: 12 % in E | every descent and product |
| W1 | 1 | radius 5: MATCHES for E, $\bar I$, rms; radius 3: ABOVE for E (fit 1453.137), BELOW for $\bar I$ (192.675) and rms (0.522761); the synthetic value: BELOW (all as plan time) | the band widened by 5 %: every case MATCHES | the comparison words |
| H1 | 1 | lowest three 0.7851472, next 1.0811004 to $6 \times 10^{-11}$ relative, both runs CONVERGED | the metric $A h^3$: every value doubled (ratio 2.0000) | every Hessian unit |
| H2 | 1 | (a) no negative value; (b) dense lowest $-7.815262$, next 0.319547 (plan $-7.8153$, 0.3195, within $10^{-3}$); runs within $1.2 \times 10^{-8}$ of the dense solve | the products without the normalization: the lowest five move by 27.9 | the solver, tests 4, 5, 7, 8 |
| H5 | 1 | class OTHER, $o_t$ = 0.45, quotient $-1.422937$, $\rho_\perp$ 5.594659 (closed forms $-1.42294$, 5.59466); label not FAILS | FAILS decided on the raw quotient: label 4 | tests 4 and 5 |
| H6 | 2 | parts (a) to (f) met: (a) $-9.37621$, $-9.06432$, $\rho_\perp$ 5.59466, the five bounds, the gap $1.2 \times 10^{-4}$; (b) $-0.1804240$ against $-0.1804245$ on axis 3 (plan time $-0.180424$ against $-0.180425$; all three axes within $10^{-4}$); (c) $\gamma$ = 0.021846557; (d), (e), (f) every size, step word and label of the tables | every wrong rule of the tables reads as the plan says (at try 2) | tests 4n, 4a, 5, 5a and (11) |
| H3, H4 (per end) | 1 | φ $8.9 \times 10^{-9}$, $3.5 \times 10^{-9}$, $3.8 \times 10^{-9}$; ν $7.5 \times 10^{-8}$, $1.4 \times 10^{-7}$, $3.1 \times 10^{-7}$ (bar $10^{-5}$); H4 overlaps within $5.5 \times 10^{-13}$, classes as built | H3: the step $10^{-2}$ fails; H4: the plan's input cannot fail, the added input fails | each unit |

**H6, its two tries.** At try 1 every part was met, but the failing input of part (e) on triple N did not read (DOWN, DOWN): the control had coded the wrong rule "any zero on the finer grid read as DOWN" as the rule of triple R ("a zero tested against the line without $10 \varphi_f$"). The control's own wrong rule was corrected; no threshold changed. A self-test written during the build had run parts (d), (e) and (f) on the plan's own tables before the controls, so H6's first try was not a first look at those parts.

**H4's failing input.** The plan names "the spans orthonormalized without $G$". In the tangent coordinates $G = 2 A h^3 \mathbf{1}$, a multiple of the identity, so that input gives the same projector and cannot fail. A second failing input was added and is named as an addition, not the plan's: the projector formed from the raw reference vectors without orthonormalization; it failed on every end.

**A printed constant.** The plan prints $c_3$ = 0.0576745 MeV fm³; its constants give 0.0576755. The code uses the constants; no bar depends on the printed digits.

## 4. The rows

The descents of § 5, L-BFGS-B under the continuation of M5.63 S40.3; every row ended at rest, and every end passed its repeat test. The lattice values below are values of the lattice functional on that grid, not the energy of the hedgehog (§ 8 compares only the three-grid fit).

![The five relaxations: the lattice energy, the energy above the end and the gate G against the iteration (reads every 10 iterations; dotted lines mark the restarts)](../plots/m5_69_histories.png)

| Read | RH-72 | RH-96 | RH-144 | RD-96 | RD-144 |
| --- | --- | --- | --- | --- | --- |
| Seed | hedgehog | hedgehog | hedgehog | deformed | deformed |
| N, h (fm) | 72, 0.14085 | 96, 0.10526 | 144, 0.06993 | 96, 0.10526 | 144, 0.06993 |
| End word | CONVERGED | SETTLED | SETTLED | SETTLED | SETTLED |
| Row word | HEDGEHOG END | HEDGEHOG END | HEDGEHOG END | HEDGEHOG END | HEDGEHOG END |
| Iterations (restarts) | 177 (0) | 242 (3) | 355 (2) | 312 (2) | 416 (1) |
| E (MeV, lattice) | 1382.547470 | 1414.527666 | 1435.329985 | 1414.527687 | 1435.329994 |
| E2 | 724.9989 | 763.4346 | 787.1354 | 763.4346 | 787.1354 |
| E4 | 460.3854 | 460.5366 | 460.9376 | 460.5366 | 460.9376 |
| E6 | 168.2580 | 158.6086 | 153.3552 | 158.6086 | 153.3552 |
| E0 | 28.9051 | 31.9479 | 33.9018 | 31.9479 | 33.9018 |
| Gate G (fm⁻²) | 1.39e-5 | 2.51e-4 | 3.69e-4 | 1.38e-4 | 4.34e-4 |
| Degree (two points) | 1, 1 | 1, 1 | 1, 1 | 1, 1 | 1, 1 |
| Largest link angle | 0.5293 | 0.3814 | 0.2483 | 0.3849 | 0.2492 |
| Baryon sum | 0.87420 | 0.93342 | 0.97150 | 0.93342 | 0.97150 |
| Baryon rms (fm) | 0.492970 | 0.508674 | 0.518251 | 0.508673 | 0.518251 |
| Energy centroid (fm) | 0.00004, 0.00009, 0.00015 | −0.00002, −0.00005, −0.00005 | 0.00001, 0.00002, 0.00000 | 0.03256, 0.01815, 0.00733 | 0.02162, 0.01158, 0.00490 |
| Centroid in spacings from the box center | 0.0003, 0.0006, 0.0011 | −0.0002, −0.0004, −0.0005 | 0.0001, 0.0002, −0.0001 | 0.3093, 0.1724, 0.0696 | 0.3092, 0.1656, 0.0700 |
| r_E (fm) | 0.61855 | 0.64218 | 0.65623 | 0.64218 | 0.65623 |
| Inertia eigenvalues (MeV fm²) | 175.5787 (three) | 186.7098 (three) | 193.8253 (three) | 186.7097 (three) | 193.8253, 193.8253, 193.8254 |
| Spread | 2.6e-9 | 1.7e-9 | 9.7e-10 | 2.6e-7 | 9.0e-7 |
| Derrick ratio | −0.11099 | −0.05449 | −0.02241 | −0.05449 | −0.02241 |
| Δ−N on the lattice (MeV) | 332.654 | 312.822 | 301.338 | 312.822 | 301.338 |
| M_N on the lattice (MeV) | 1465.711 | 1492.733 | 1510.664 | 1492.733 | 1510.664 |

The box center lies between nodes on every grid, so a centroid at 0 spacings from it sits half a spacing from the nearest node on each axis (the Hessian units print offsets of 0.4989 to 0.4999 spacings from the nearest node for the three RH ends). The continuations: RH-72 stopped once at $G \le 10^{-4}$; the others stopped in the band $10^{-4} \lt G \le 10^{-2}$ after their restarts (the last restart of each made no iteration or ended on the optimizer's own line-search message), and their repeat tests decided SETTLED. The Derrick ratio is a print: the lattice breaks the scaling. The gate $G$ is read on the stored iterate, which is not normalized (the descent moves $q \in \mathbb{R}^4$ and the energy is evaluated on $q / \lvert q \rvert$, § 4), with the gradient of § 4 that carries the factor $1 / \lvert q \rvert$; the norms of the iterates reach 2.2 to 3.0 at some nodes. Read on the normalized field the same five gates are $2.5 \times 10^{-5}$, $4.3 \times 10^{-4}$, $6.1 \times 10^{-4}$, $2.0 \times 10^{-4}$ and $6.4 \times 10^{-4}$ fm⁻² (the numbers check's recomputation): larger by a factor of 1.4 to 1.8, each in the same band of the end rule, so no end word depends on the choice (reading A28).

**The repeat test** (§ 5), from the end plus $10^{-4}$ times a standard normal field (generator 6904), a second continuation capped at 2000 iterations:

| Clause (Bar) | RH-72 | RH-96 | RH-144 | RD-96 | RD-144 |
| --- | --- | --- | --- | --- | --- |
| energy, relative (1e-9) | 3.5e-13 | 8.0e-13 | 9.9e-13 | 2.8e-12 | 2.1e-13 |
| degree 1 at the second end | yes | yes | yes | yes | yes |
| mean moment, relative (1e-5) | 2.1e-7 | 1.3e-7 | 4.3e-7 | 1.9e-7 | 5.5e-7 |
| baryon rms, fm (1e-5) | 1.5e-8 | 6.5e-9 | 5.8e-8 | 1.1e-8 | 7.2e-8 |
| energy centroid (0.05 h) | 6.7e-6 h | 8.0e-6 h | 7.1e-6 h | 3.6e-5 h | 1.2e-5 h |
| the second continuation (iterations) | band (117) | band (131) | band (145) | band (177) | band (150) |
| passed | yes | yes | yes | yes | yes |

![The seed (regenerated from its generators) and the end of each row: the baryon density and q0 on the node plane nearest the end's energy centroid](../plots/m5_69_sections.png)

## 5. The pair words

| N | E of RH (MeV) | E of RD (MeV) | Relative Difference (bar 1e-6) | Centroid Offset RD Minus RH (spacings) | Pair Word |
| --- | --- | --- | --- | --- | --- |
| 96 | 1414.527666 | 1414.527687 | 1.5e-8 | 0.3095, 0.1729, 0.0701 | SAME HEDGEHOG |
| 144 | 1435.329985 | 1435.329994 | 6.9e-9 | 0.3091, 0.1654, 0.0701 | SAME HEDGEHOG |

Both RD ends read HEDGEHOG END (spreads $2.6 \times 10^{-7}$ and $9.0 \times 10^{-7}$, against the bar $10^{-3}$). By the rule of § 5 a Hessian on an RD end that reads SAME HEDGEHOG would read the same operator up to a symmetry and a lattice shift, so HE-RD-96 and HE-RD-144 read NOT RUN. What the pair words show: one deformed start per grid relaxed to a hedgehog whose energy lies within $10^{-6}$ relative of the RH end's, with its energy centroid where the deformed seed was centered, $(0.31, 0.17, 0.07) h$, not at the RH end's position. What they do not show: whether other starts reach other states, and the size of the pinning energy of a lattice translation (the plan's sentence: "a lattice translation of the same state may differ by a pinning energy no probe measured"). The RD end lies above the RH end by $2.08 \times 10^{-5}$ MeV at 96 and $9.9 \times 10^{-6}$ MeV at 144, about 15 and 7 times the energy bar of the repeat test ($10^{-9} E$): a difference of energy between two positions of the same state against the nodes (the RH ends at the center of a cell, the RD ends $(0.31, 0.17, 0.07) h$ from it), read at ends whose gates lie between $1.4 \times 10^{-4}$ and $4.3 \times 10^{-4}$ fm⁻². It is a print: it is not a barrier, and the end rule did not move either end to the other's position. The lowest end of each grid among the HEDGEHOG and DEFORMED ENDS is the RH end. Neither line of § 5 fires (no RD end lower than the RH end by more than $10^{-6} E_{\mathrm{RH}}$; no LOWER STATE).

## 6. The comparison words

The three RH ends read HEDGEHOG END, so the words of § 8 are read; R1, R2, R3 and W1 were met.

| X | Lattice Values (72, 96, 144) | Fit $\hat X$ | $b$ | $c$ | Ratio $\lvert c \rvert h_{144}^2 / \lvert b \rvert$ (bar 0.2) | Box Band | Widened By $w$ | Word |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E (MeV) | 1382.547470, 1414.527666, 1435.329985 | 1450.70757 | −3049.23 | −19494.6 | 0.031 | [1450.903, 1450.995] | 3e-4: [1450.468, 1451.430] | MATCHES THE RADIAL HEDGEHOG |
| mean moment (MeV fm²) | 175.578663, 186.709845, 193.825347 | 199.00572 | −1019.54 | −8136.96 | 0.039 | [198.798, 199.373] | 1e-3: [198.599, 199.572] | MATCHES THE RADIAL HEDGEHOG |
| baryon rms (fm) | 0.4929696, 0.5086735, 0.5182511 | 0.5249255 | −1.28433 | −16.4619 | 0.063 | [0.52512, 0.52522] | 1e-3: [0.52460, 0.52575] | MATCHES THE RADIAL HEDGEHOG |

The fit of E lies 0.195 MeV below the band's lower end ($1.3 \times 10^{-4}$ relative, inside $w$); the fit of the rms lies $1.9 \times 10^{-4}$ fm below its lower end ($3.7 \times 10^{-4}$ relative, inside $w$); the fit of $\bar I$ lies inside the band. The lower end of the band for E is the infinite-space energy, which the cube's continuum energy cannot lie below (§ 3), so the fit of E carries an error of at least 0.195 MeV: about forty times the 0.005 MeV by which the same fit missed the placed field of control R3, and larger than the 0.027 MeV between OpenWave's radial energy and the author's. The word MATCHES holds because the widening $w$ is 0.435 MeV.

| Quantity | The Fit (Carries The Words Of $\bar I$ And E) | OpenWave's Radial (§ 3) | The Author's Radial | The Author's Three-Dimensional Run |
| --- | --- | --- | --- | --- |
| E (MeV) | 1450.708 | 1450.903 | 1450.93 | 1450.9 |
| Δ−N (MeV) | 293.494 | 292.953 | 292.9 | 293.6 |
| M_N (MeV) | 1524.081 | 1524.141 | 1524.2 | 1524.3 |
| baryon rms (fm) | 0.52493 | 0.52522 | 0.525 | 0.525 |

![The three-grid fits of the RH ends against h squared (top) and the fit at h = 0 against the box band and its widening (bottom)](../plots/m5_69_fits.png)

**What a MATCHES says** (§ 8, as the plan writes it): a MATCHES says that OpenWave's three-dimensional end agrees with OpenWave's radial values to $w$ plus the box band, and through them with the author's to the differences of § 3 (0.027 MeV in E, 2.7 units of its last printed digit; the other three within about half a unit); it does not test calibration D against data, and Δ−N is an input of that calibration. The energy word was fixed in advance: the band holds the cube's continuum hedgehog by construction, so a relaxed lattice hedgehog reaches another word only through a fault of the fit, the stencil or the descent. Nothing is scored: the post registers no prediction. The lattice values are not quoted as the energy.

## 7. The Hessian units and the stability gate

**The prints per unit.** The products at $\delta = 10^{-6}$ with the floor φ and the vector noise ν of H3, the largest residual $\varepsilon_N$ of the lowest 10 pairs of both runs, the gradient term $\gamma_N$ of (11), the norm of the gradient and the offset of the energy centroid from the nearest node:

| Unit | φ | ν | εN | γN | Gradient Norm (G⁻¹) | Centroid From The Nearest Node (spacings) | Runs A, B (iterations; solver and check products) | Agreement |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HE-RH-72 | 8.89e-9 | 7.49e-8 | 4.00e-5 | 3.32e-8 | 3.86e-5 | −0.4997, −0.4994, −0.4989 | CONVERGED 100 (459 + 20); CONVERGED 100 (683 + 20) | 6.7e-11 |
| HE-RH-96 | 3.47e-9 | 1.36e-7 | 4.11e-5 | 1.57e-7 | 1.83e-4 | 0.4998, 0.4996, 0.4995 | CONVERGED 100 (477 + 20); CONVERGED 100 (703 + 20) | 8.4e-11 |
| HE-RH-144 | 3.84e-9 | 3.10e-7 | 4.02e-5 | 2.13e-6 | 3.31e-4 | −0.4999, −0.4998, 0.4999 | CONVERGED 100 (503 + 20); CONVERGED 100 (756 + 20) | 1.7e-11 |

Values in fm⁻². The six terms of (11) (translations x, y, z; isorotations 1, 2, 3):

| Unit | Translation Terms | Isorotation Terms | γN |
| --- | --- | --- | --- |
| HE-RH-72 | 3.32e-8, 2.27e-8, 2.44e-8 | 5.66e-9, 1.60e-8, 1.22e-8 | 3.32e-8 |
| HE-RH-96 | 1.07e-7, 1.09e-7, 1.06e-7 | 1.56e-7, 1.52e-7, 1.57e-7 | 1.57e-7 |
| HE-RH-144 | 2.81e-8, 2.52e-8, 2.34e-8 | 2.13e-6, 2.13e-6, 2.13e-6 | 2.13e-6 |

**The lowest 10 pairs** of each run (value in fm⁻², fresh residual, the weights `o_t` and `o_r` on the translation and isorotation spans, the class):

HE-RH-72:

| Pair | Run A Value | Residual | o_t | o_r | Class | Run B Value | Residual | o_t | o_r | Class |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 4.7715e-9 | 3.2e-6 | 0.000 | 1.000 | ISOROTATION-LIKE | 4.7048e-9 | 1.5e-5 | 0.000 | 1.000 | ISOROTATION-LIKE |
| 2 | 1.2174e-8 | 3.2e-6 | 0.000 | 1.000 | ISOROTATION-LIKE | 1.1985e-8 | 1.8e-5 | 0.000 | 1.000 | ISOROTATION-LIKE |
| 3 | 1.7018e-8 | 3.1e-6 | 0.000 | 1.000 | ISOROTATION-LIKE | 1.7226e-8 | 2.3e-5 | 0.000 | 1.000 | ISOROTATION-LIKE |
| 4 | 5.1879e-5 | 2.0e-5 | 0.999 | 0.000 | TRANSLATION-LIKE | 5.1878e-5 | 4.0e-5 | 0.999 | 0.000 | TRANSLATION-LIKE |
| 5 | 5.1881e-5 | 2.1e-5 | 0.999 | 0.000 | TRANSLATION-LIKE | 5.1881e-5 | 3.3e-5 | 0.999 | 0.000 | TRANSLATION-LIKE |
| 6 | 5.1891e-5 | 2.1e-5 | 0.999 | 0.000 | TRANSLATION-LIKE | 5.1891e-5 | 3.1e-5 | 0.999 | 0.000 | TRANSLATION-LIKE |
| 7 | 0.78545 | 2.2e-5 | 0.000 | 0.000 | OTHER | 0.78545 | 1.8e-5 | 0.000 | 0.000 | OTHER |
| 8 | 0.78545 | 2.8e-5 | 0.000 | 0.000 | OTHER | 0.78545 | 2.2e-5 | 0.000 | 0.000 | OTHER |
| 9 | 0.78545 | 2.5e-5 | 0.000 | 0.000 | OTHER | 0.78545 | 3.3e-5 | 0.000 | 0.000 | OTHER |
| 10 | 1.0587 | 3.4e-5 | 0.000 | 0.000 | OTHER | 1.0587 | 2.7e-5 | 0.000 | 0.000 | OTHER |

HE-RH-96:

| Pair | Run A Value | Residual | o_t | o_r | Class | Run B Value | Residual | o_t | o_r | Class |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | −1.5854e-7 | 1.2e-5 | 0.000 | 1.000 | ISOROTATION-LIKE | −1.5863e-7 | 1.4e-5 | 0.000 | 1.000 | ISOROTATION-LIKE |
| 2 | −1.5626e-7 | 1.1e-5 | 0.000 | 1.000 | ISOROTATION-LIKE | −1.5617e-7 | 5.7e-6 | 0.000 | 1.000 | ISOROTATION-LIKE |
| 3 | −1.4964e-7 | 1.3e-5 | 0.000 | 1.000 | ISOROTATION-LIKE | −1.4963e-7 | 2.4e-5 | 0.000 | 1.000 | ISOROTATION-LIKE |
| 4 | 5.6036e-5 | 3.5e-5 | 1.000 | 0.000 | TRANSLATION-LIKE | 5.6037e-5 | 4.1e-5 | 1.000 | 0.000 | TRANSLATION-LIKE |
| 5 | 5.6042e-5 | 3.5e-5 | 1.000 | 0.000 | TRANSLATION-LIKE | 5.6042e-5 | 1.4e-5 | 1.000 | 0.000 | TRANSLATION-LIKE |
| 6 | 5.6043e-5 | 3.3e-5 | 1.000 | 0.000 | TRANSLATION-LIKE | 5.6044e-5 | 2.9e-5 | 1.000 | 0.000 | TRANSLATION-LIKE |
| 7 | 0.78558 | 2.8e-5 | 0.000 | 0.000 | OTHER | 0.78558 | 2.7e-5 | 0.000 | 0.000 | OTHER |
| 8 | 0.78558 | 3.1e-5 | 0.000 | 0.000 | OTHER | 0.78558 | 3.1e-5 | 0.000 | 0.000 | OTHER |
| 9 | 0.78558 | 2.8e-5 | 0.000 | 0.000 | OTHER | 0.78558 | 2.7e-5 | 0.000 | 0.000 | OTHER |
| 10 | 1.0580 | 3.8e-5 | 0.000 | 0.000 | OTHER | 1.0580 | 2.8e-5 | 0.000 | 0.000 | OTHER |

HE-RH-144:

| Pair | Run A Value | Residual | o_t | o_r | Class | Run B Value | Residual | o_t | o_r | Class |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | −2.1372e-6 | 2.5e-5 | 0.000 | 1.000 | ISOROTATION-LIKE | −2.1372e-6 | 2.4e-5 | 0.000 | 1.000 | ISOROTATION-LIKE |
| 2 | −2.1329e-6 | 3.0e-5 | 0.000 | 1.000 | ISOROTATION-LIKE | −2.1328e-6 | 6.7e-6 | 0.000 | 1.000 | ISOROTATION-LIKE |
| 3 | −2.1280e-6 | 2.8e-5 | 0.000 | 1.000 | ISOROTATION-LIKE | −2.1281e-6 | 9.0e-6 | 0.000 | 1.000 | ISOROTATION-LIKE |
| 4 | 6.0103e-5 | 3.1e-5 | 1.000 | 0.000 | TRANSLATION-LIKE | 6.0103e-5 | 1.7e-5 | 1.000 | 0.000 | TRANSLATION-LIKE |
| 5 | 6.0105e-5 | 3.2e-5 | 1.000 | 0.000 | TRANSLATION-LIKE | 6.0105e-5 | 1.8e-5 | 1.000 | 0.000 | TRANSLATION-LIKE |
| 6 | 6.0111e-5 | 3.2e-5 | 1.000 | 0.000 | TRANSLATION-LIKE | 6.0112e-5 | 4.0e-5 | 1.000 | 0.000 | TRANSLATION-LIKE |
| 7 | 0.78567 | 3.1e-5 | 0.000 | 0.000 | OTHER | 0.78567 | 2.6e-5 | 0.000 | 0.000 | OTHER |
| 8 | 0.78567 | 2.0e-5 | 0.000 | 0.000 | OTHER | 0.78567 | 2.2e-5 | 0.000 | 0.000 | OTHER |
| 9 | 0.78567 | 3.2e-5 | 0.000 | 0.000 | OTHER | 0.78567 | 3.2e-5 | 0.000 | 0.000 | OTHER |
| 10 | 1.0575 | 3.5e-5 | 0.000 | 0.000 | OTHER | 1.0575 | 4.0e-5 | 0.000 | 0.000 | OTHER |

Two prints from these tables. The translation values are positive on the three grids and rise with the resolution: $5.19 \times 10^{-5}$, $5.60 \times 10^{-5}$ and $6.01 \times 10^{-5}$ fm⁻² at 72, 96 and 144. The seventh to ninth values of each unit, the lowest of class OTHER, lie $3.3 \times 10^{-4}$, $4.4 \times 10^{-4}$ and $5.1 \times 10^{-4}$ fm⁻² above the lowest level of the vacuum of equation (10) on the same grid (0.785126, 0.785147 and 0.785162 fm⁻²); this second comparison was added when the record was checked, after the rows. No cause is asserted for either.

![The lowest 10 values of both runs of each RH unit, classes marked, on a symmetric logarithmic axis with the levels plus and minus 10 phi and tau](../plots/m5_69_he_lowest.png)

**The negative vectors.** A stored Ritz vector whose quotient, recomputed with fresh products at $\delta = 10^{-6}$ and $10^{-5}$, lies below $-10 \varphi$ at both steps. HE-RH-72 holds none. HE-RH-96 and HE-RH-144 hold the three isorotation pairs of each run (values in fm⁻²; `o_t^-` is (12) with the residual over the gap; the gap is to the nearest pair of the run that is not TRANSLATION-LIKE, here the next isorotation pair):

| Unit, Run, Pair | Quotient At 1e-6 | At 1e-5 | Mean | rho_perp At 1e-6 And 1e-5 | o_t | o_r | Residual | Gap | o_t^- | g^T v | \|g^T v\| / \|ω²\| |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 96, A1 | −1.5854e-7 | −1.5778e-7 | −1.5816e-7 | 29.88, 29.88 | 2.1e-8 | 1.000 | 1.2e-5 | 2.28e-9 | 0 | −4.52e-12 | 2.85e-5 |
| 96, A2 | −1.5626e-7 | −1.5537e-7 | −1.5582e-7 | 29.41, 29.41 | 1.6e-8 | 1.000 | 1.1e-5 | 2.28e-9 | 0 | 2.94e-12 | 1.88e-5 |
| 96, A3 | −1.4964e-7 | −1.4879e-7 | −1.4921e-7 | 30.64, 30.64 | 3.8e-8 | 1.000 | 1.3e-5 | 6.63e-9 | 0 | −6.54e-12 | 4.37e-5 |
| 96, B1 | −1.5863e-7 | −1.5780e-7 | −1.5822e-7 | 28.65, 28.65 | 2.0e-8 | 1.000 | 1.4e-5 | 2.45e-9 | 0 | −4.58e-12 | 2.89e-5 |
| 96, B2 | −1.5617e-7 | −1.5536e-7 | −1.5577e-7 | 28.15, 28.15 | 1.8e-8 | 1.000 | 5.7e-6 | 2.45e-9 | 0 | 3.41e-12 | 2.19e-5 |
| 96, B3 | −1.4963e-7 | −1.4879e-7 | −1.4921e-7 | 28.33, 28.33 | 3.8e-8 | 1.000 | 2.4e-5 | 6.55e-9 | 0 | 6.79e-12 | 4.54e-5 |
| 144, A1 | −2.1372e-6 | −2.1363e-6 | −2.1368e-6 | 2.348, 2.348 | 6.8e-9 | 1.000 | 2.5e-5 | 4.34e-9 | 0 | −3.57e-13 | 1.67e-7 |
| 144, A2 | −2.1329e-6 | −2.1321e-6 | −2.1325e-6 | 2.734, 2.734 | 9.1e-9 | 1.000 | 3.0e-5 | 4.34e-9 | 0 | 1.21e-12 | 5.66e-7 |
| 144, A3 | −2.1280e-6 | −2.1273e-6 | −2.1277e-6 | 2.742, 2.742 | 9.4e-9 | 1.000 | 2.8e-5 | 4.82e-9 | 0 | 2.44e-12 | 1.15e-6 |
| 144, B1 | −2.1372e-6 | −2.1363e-6 | −2.1368e-6 | 2.658, 2.658 | 6.5e-9 | 1.000 | 2.4e-5 | 4.40e-9 | 0 | 1.73e-12 | 8.10e-7 |
| 144, B2 | −2.1328e-6 | −2.1322e-6 | −2.1325e-6 | 2.948, 2.948 | 8.6e-9 | 1.000 | 6.7e-6 | 4.40e-9 | 0 | 1.36e-12 | 6.37e-7 |
| 144, B3 | −2.1281e-6 | −2.1273e-6 | −2.1277e-6 | 3.053, 3.053 | 9.3e-9 | 1.000 | 9.0e-6 | 4.77e-9 | 0 | 2.93e-12 | 1.37e-6 |

No negative vector meets test 4: each projected quotient $\rho_\perp$ is positive, so each negative value lies within the soft span. None is a CLEAN TRANSLATION: each is ISOROTATION-LIKE, and its residual exceeds its gap by more than a thousand, so (12) gives $o_t^-$ = 0 against the bar 0.95.

**The isorotation terms beside the three lowest values.** The value of (11) on each isorotation reference vector, $-g \cdot T_a^2 q / (r_a^{\mathsf T} G r_a)$, signed, against the three lowest values of each run:

| Unit | Terms Of (11), a = 1, 2, 3 | Three Lowest, Run A | Three Lowest, Run B |
| --- | --- | --- | --- |
| HE-RH-72 | 5.655e-9, 1.605e-8, 1.223e-8 | 4.772e-9, 1.217e-8, 1.702e-8 | 4.705e-9, 1.199e-8, 1.723e-8 |
| HE-RH-96 | −1.5565e-7, −1.5180e-7, −1.5694e-7 | −1.5854e-7, −1.5626e-7, −1.4964e-7 | −1.5863e-7, −1.5617e-7, −1.4963e-7 |
| HE-RH-144 | −2.1346e-6, −2.1329e-6, −2.1306e-6 | −2.1372e-6, −2.1329e-6, −2.1280e-6 | −2.1372e-6, −2.1328e-6, −2.1281e-6 |

What the plan and the amendment say of these values, and nothing more: the isorotations are an exact symmetry of (8) with the held faces, so their values are of the order of the gradient at the end, $- g \cdot T_a^2 q$ (§ 6); a negative value along an isorotation that test 4a does not fail reads label 5a and no word, and how the isorotation values compare with the floor on a relaxed end was not checked when the amendment was written (amendment 1 part VI, item 9); with residuals near the bar $\tau$ the margin of a step is near $2 \times 10^{-4}$ fm⁻² or above, and a negative value smaller than that can neither pass nor fail (part VI, item 6).

**The sizes and the steps** (amendment 1 § II). Each size is READ: each end is a HEDGEHOG END, H3 and H4 are met, both runs are CONVERGED and agree, and no vector meets test 4.

| Step | $a_c$ | $a_f$ | $\rho_{cf}$ | Margin $m_{cf}$ | Terms: $10 \max \varphi$; $\gamma_c$, $\gamma_f$; $\varepsilon_c$, $\varepsilon_f$ | DOWN Needs | UP Needs | Word |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 72 to 96 | 0 | 1.582e-7 | 71/95 | 8.137e-5 | 8.89e-8; 3.32e-8, 1.57e-7; 4.00e-5, 4.11e-5 | $a_f \le$ −8.137e-5 | $a_f \ge$ 8.137e-5 | FLAT |
| 96 to 144 | 1.582e-7 | 2.137e-6 | 95/143 | 8.356e-5 | 3.84e-8; 1.57e-7, 2.13e-6; 4.11e-5, 4.02e-5 | $a_f \le$ −8.345e-5 | $a_f \ge$ 8.366e-5 | FLAT |

The sizes are $a_{72}$ = 0, $a_{96}$ = $1.58 \times 10^{-7}$ and $a_{144}$ = $2.14 \times 10^{-6}$ fm⁻², each far below the margins of its steps; the observed order of the step from 96 to 144 is $-6.37$ (a print; the step from 72 to 96 has a zero size and no order).

**The labels, by the first test that holds** (§ 6 with amendment 1 § III):

| Unit | Tests Not Met Before It | Label | Reasons Printed By The Rule | Gate |
| --- | --- | --- | --- | --- |
| HE-RH-72 | 1 to 6 | 7, NO NEGATIVE MODE BEYOND THE SIX, CONVERGED | both runs converged and agreeing, the six-count met in both runs, every OTHER above $\tau$, no value below $-10 \varphi$ | a print; never enters the word |
| HE-RH-96 | 1, 2, 3, 4, 4n, 4a | 5a, NEGATIVE WITHIN THE SOFT SPAN, NOT PASSED AS A TRANSLATION | the weight: $o_t^-$ = 0 for each of the six negative vectors; the steps: FLAT, FLAT | no word |
| HE-RH-144 | 1, 2, 3, 4, 4n, 4a | 5a, NEGATIVE WITHIN THE SOFT SPAN, NOT PASSED AS A TRANSLATION | the weight: $o_t^-$ = 0 for each of the six negative vectors; the steps: FLAT, FLAT | no word |
| HE-RD-96, HE-RD-144 | | no label: not run (§ 5) | the pair word is SAME HEDGEHOG | none |

Test 4a is not met at 96 or 144 because the step into each grid reads FLAT, not UP. The conditions of test 5 as the plan wrote them hold on both units (both runs CONVERGED and agreeing, the six-count met with three TRANSLATION-LIKE and three ISOROTATION-LIKE pairs first and OTHER seventh, every OTHER above $\tau$, every negative value with $\rho_\perp \ge -10 \varphi$), with at least one negative vector, and test 5 as amended is not met; so each reads label 5a.

**The task word** (§ 6, amendment 1 § III): RH-96 and RH-144 are HEDGEHOG ENDS whose gates give no word, so both states are U; the table's row "U, U" gives no word, with both labels printed: "labels: 96 NEGATIVE WITHIN THE SOFT SPAN, NOT PASSED AS A TRANSLATION; 144 NEGATIVE WITHIN THE SOFT SPAN, NOT PASSED AS A TRANSLATION". No pair word reads LOWER STATE FROM THE DEFORMED START. **No stability word is given.**

## 8. The registered expectations (§ 9)

| # | Expectation | Read | Numbers |
| --- | --- | --- | --- |
| XE1 | RH-96 and RH-144 read HEDGEHOG END, CONVERGED or SETTLED, within the cap | met | SETTLED at 242 and 355 iterations |
| XE2 | the pair words read SAME HEDGEHOG at 96 and 144 | met | relative differences 1.5e-8 and 6.9e-9 |
| XE3 | E MATCHES; the lattice E of RH-144 between 1425 and 1436 MeV (below 1435.827) | met | MATCHES; 1435.329985 MeV |
| XE4 | $\bar I$ and rms MATCH | met | MATCHES, MATCHES |
| XE5 | the stability word STABLE ON TWO GRIDS (no negative OTHER: 85 percent; both Hessians converged within the cap: 60 percent) | contradicted | no word was given (labels 5a and 5a); no negative vector is OTHER; both units' runs converged within the cap |
| XE6 | the three translation values of HE-RH-144 smaller in magnitude than the lowest OTHER by a factor of at least 10 | met | largest translation value 6.01e-5, lowest OTHER 0.78567: a factor of 1.3e4 |

## 9. What this does not show

The limits of § 1, as the plan states them: (1) the gap is frozen: no gap mode enters, so the author's gate "with the gap included when it is released" is not tested; (2) one box, half-width 5 fm, faces held at the vacuum; (3) the lattice is OpenWave's cube-corner stencil, not the author's; lattice energies are 1 to 4 percent below the continuum on these grids, and only the three-grid fit is compared; (4) a Hessian label speaks of the lattice functional at the end, on that grid; an end is not an exact stationary point; (5) nothing is scored: the post registers no prediction, and Δ−N is an input of calibration D; (6) the author's other pass criteria of the volume (a bounce action above $76 \hbar$, a nonwinding time line) are not in this task.

The limits of amendment 1 part VI, as it states them: the box acts on the translations as well as the lattice does, and no run estimated its size or sign on this action; three grids give two steps, not a limit; where a relaxed end sits against the nodes is not controlled from grid to grid (the offsets are printed); a lattice-position term that falls more slowly than the spacing reads UP; the margin holds the gradient term for the reference vectors, and for a Ritz vector that mixes the soft directions it is an estimate, not a bound; with residuals near $\tau$ a negative value smaller than the margin can neither pass nor fail and reads label 5a; near a crossing of a translation value and an isorotation value the bound (12) falls under 0.95; a zero size says that two converged runs found no negative vector, not that none exists; a negative value along an isorotation that test 4a does not fail reads label 5a; the choices of part I are OpenWave's readings of the author's answer, not the author's words.

Limits that these rows met, stated here because the plan and the amendment state them only in general. (a) The margins of the two steps, $8.14 \times 10^{-5}$ and $8.36 \times 10^{-5}$ fm⁻², are made almost wholly of the solver's residuals $\varepsilon_N$ (about $4 \times 10^{-5}$ fm⁻² per unit, under the bar $\tau = 10^{-4}$), while the sizes are $1.58 \times 10^{-7}$ and $2.14 \times 10^{-6}$ fm⁻². On these rows a negative value within the soft span below about $8 \times 10^{-5}$ fm⁻² could read only label 5a, whatever its family and whatever its trend; and with $a_{72} = 0 \lt a_{96}$ the step from 72 to 96 could not read DOWN. The rule therefore neither passed nor failed values that rose from grid to grid. (b) The bar of CONVERGED, $G \le 10^{-4}$ fm⁻², was not reached at 96 or 144 from either start: each descent there ended with $G$ between $1.4 \times 10^{-4}$ and $4.3 \times 10^{-4}$ fm⁻², its last restarts stopping on the optimizer's relative-reduction test or on its line search with few or no iterations. § 5 estimated the floor of $G$ at about a twentieth of the bar and marked the estimate as not measured; on these grids the descents stopped above the bar. SETTLED was the only resting word these four rows reached, and the gradient terms of (11) printed in § 7 are those of such ends.

From § 6: a converged positive set shows eigenvalues within $\tau$ of the Ritz values, not that none lies lower; a mode absent from both starts can be missed. One deformed start per grid was run.

## 10. Deviations and readings

| # | Item | What Was Done |
| --- | --- | --- |
| D1 | the infinite-space radial solve (§ 3, Newton's method to a step of $10^{-13}$) | Newton's method carries a halving line search and a diagonal shift where the tridiagonal Hessian is not positive definite; the end is a pure Newton step below $10^{-13}$. In R1 and R2 no step was shifted or shortened. |
| D2 | the inputs of H6 at their own numbers | a self-test of the build ran parts (d), (e), (f) on the plan's tables before the controls (all matched); the self-test was then changed to inputs of its own |
| D3 | H4's failing input | cannot fail in these coordinates; recorded per end; an added failing input (A24) |
| D4 | a power warning | the state is saved and the process exits with no end file, as in M5.64 (none occurred) |
| D5 | the memory rule at the measured peaks | a Hessian run's memory taken as the larger of the measured product-process peak scaled to its grid and the plan's table |
| D6 | the controls in the projection | priced as $5 \times 10^{9}$ node-evaluations at the relaxations' measured rate at 144, H1 in the queue at its caps |
| D7 | the order of the Hessian units after HE-RH-144 | a priority among units whose relaxations have ended |
| D8 | the extra products of a Hessian unit (H3, fresh checks, recomputations) | listed beside the plan's count and added by the projection |
| A1 | R2's failing input "the box diagonal (1450.909)" | 1450.909 is the table's row $4 \sqrt 3$; both $4 \sqrt 3$ and $5 \sqrt 3$ were run and failed |
| A2 | C1's toy | the plan-time probe's toy (compact radius 1 on half-width 1, noise 0.05, generator 5); both gradients checked |
| A3 | C2's checkerboard | the cube-corner $E_2$ on the plan-time field (faces held) and on the checkerboard on every node; the centered stencil on the latter |
| A4 | C4's fields | offset $(0.3, 0.2, 0.1) h$; one stretch $(x e^{-0.02}, y e^{0.02}, z)$; the deformed form without noise |
| A5 | the rotation of generator 6902 | the orthogonal factor of a QR decomposition of a standard normal 3 by 3 matrix, signs fixed, determinant 1 |
| A7 | C3's inputs | the hedgehog profile without noise, then the two seeds of § 5; a degree read needs both points equal and no link above $\pi / 2$ |
| A8 | C5's toy has degree 0 | its own degree in the B LOST and repeat clauses; the rms clause dropped for the toy only |
| A9 | the energy density of (8) | the gradient part of each cell at its center, the mass term at its node |
| A10 | LOWER STATE | the RH end's energy whatever its end word |
| A11 | C6's continuum | $r_E$ of R2's solution (0.665789), the plan's 0.665789 printed beside |
| A12 | FIT NOT ASYMPTOTIC | tested first; the widening $w$ applied to the band's ends |
| A13 | $\rho_\perp$ beyond the six | below $-10 \varphi$ at both steps |
| A14 | the six-count | in both runs; every OTHER above $\tau$ over the lowest 10 pairs of both runs |
| A15 | a size NOT READ when "a control not met" | H1, H2, H5, H6, H3 or H4 not met |
| A16 | (12) with no pair to measure a gap against | $o_t^-$ = 0 (did not occur) |
| A17 | run A's start | all nine reference vectors (translations, isorotations, spatial rotations) and three random, orthonormalized |
| A18 | generators the plan does not give | H3 6910; C2 6908; C3 6909; H6 (b) 7 as the amendment-time reference |
| A19, A20, A21 | the failing inputs of H1, H2, H5 | H1: run A at 96 with the metric $A h^3$; H2: the dense matrix of the unnormalized products; H5: the toy's own floor and the production label |
| A22 | the timing unit's unit | an iteration with its line search and the reads every 10 counted 1.3 |
| A23 | a trimmed or never-started Hessian unit | label 1 (did not occur) |
| A24 | an added failing input of H4 | the projector of the raw reference vectors without orthonormalization |
| A25 | test 7 | no fresh Ritz value of the lowest 10 pairs below $-10 \varphi$ and no recomputed quotient below it at either step |
| A26 | the seven test vectors of H3 | the split of amendment 4 § III (2) of M5.64's path stage |
| A28 | the gate $G$ of § 5 and its projected gradient per node | read on the stored iterate with the gradient of § 4, which carries $1 / \lvert q \rvert$; the value on the normalized field is printed beside it in § 4 |
| A27 | an RD Hessian unit not run because its pair word is SAME HEDGEHOG (§ 5) | the label function files it under test 1 with the word NOT RUN and the summary carries it so; test 1's conditions do not name this case, and the record writes it as not run with no label |

The full text of each deviation and reading, with the sentence of the plan it answers, is in the run folder's progress record (local).

## 11. Not computed

| Item | Why |
| --- | --- |
| the Hessians of the RD ends | the pair words read SAME HEDGEHOG (§ 5) |
| the released gap and its modes | § 11: a later go |
| the released working action of capstone 5.7 | the author's answer: calibration D only |
| other starts, other boxes, other stencils, grids above 144 | not in the plan |
| any number scored | no prediction registered |

## 12. The local arrays and how to regenerate them

The five end fields (the interior components of $q$ at the end of each continuation) are copied into the data folder; they are local, never tracked. Each is regenerated by its row's own command, from the scripts folder (the run folder is `../checkpoints/m5_69/run`), followed by `python3 -I m5_69_report.py --copy-ends`. A row reads its controls' result files at the launch; the relaxation's own command needs none.

| File | Size On Disk | Regenerated By |
| --- | --- | --- |
| `m5_69_rh_72_end.npz` | 11.0 MB | `python3 -I m5_69_static.py --row RH-72 --out ../checkpoints/m5_69/run/rows/RH-72` |
| `m5_69_rh_96_end.npz` | 26.6 MB | `python3 -I m5_69_static.py --row RH-96 --out ../checkpoints/m5_69/run/rows/RH-96` |
| `m5_69_rh_144_end.npz` | 91.6 MB | `python3 -I m5_69_static.py --row RH-144 --out ../checkpoints/m5_69/run/rows/RH-144` |
| `m5_69_rd_96_end.npz` | 26.6 MB | `python3 -I m5_69_static.py --row RD-96 --out ../checkpoints/m5_69/run/rows/RD-96` |
| `m5_69_rd_144_end.npz` | 91.6 MB | `python3 -I m5_69_static.py --row RD-144 --out ../checkpoints/m5_69/run/rows/RD-144` |

The summary and the plots are regenerated from the end files by `python3 -I m5_69_report.py --summary --plots`; the words by `python3 -I m5_69_report.py --words`.

## 13. Checks of the record

The record was checked twice after it was written, by readers that had not produced it.

**Numbers check** (recomputation with its own code, written from the plan's text). Every table was compared cell by cell with the end files, the result files and the summary. From the five stored end fields an independent implementation of (8) and (9) reproduced the energies and their four parts to $10^{-9}$ relative, the inertia eigenvalues and spreads, the centroids, $r_E$, the baryon sums and radii, the link angles, the Derrick ratios, the lattice Δ−N and $M_N$, the gates and the gradient norms. The three-grid fits, the bands, the comparison words, the negative vectors, the sizes, the margins, both step words, the bound (12) of each negative vector, the labels in the order of the tests, the states and the task word were rebuilt from the text of the rules and agree. The terms of (11) were recomputed at the three grids and agree to the printed digits, and the quotients of the three lowest stored vectors of run A at 96 nodes were recomputed with independent products at both steps, within $10^{-10}$ fm⁻² of the record. Three small mismatches were found and corrected: the relative difference of the pair at 144 ($6.9 \times 10^{-9}$, printed first from rounded energies), one digit of a centroid offset, and the sentence on C3's failing input. Its note on the gate (the scale of the iterate) became reading A28 and the sentence of § 4. Not recomputed: the solver's φ, ν, $\varepsilon_N$ and the Ritz values of pairs 4 to 10 (a new eigen-solve), the quotients at 144 nodes and of run B, the repeat tests' second ends, the controls against fresh runs.

**Adversarial audit** (judgment, a neutral brief). No blocker: every end word, row word, pair word, label, step word, the withheld task word and the comparison words follow the frozen rules as coded. Three major points on what the record said, all folded: the lead did not say what the negative values are (the agreement with the terms of (11) and the gates of the ends, now in the lead); the words FLAT, FLAT hid that the sizes rose and that on these rows the margins, not the sizes, set the step words (now in the lead and in § 9); the bar of CONVERGED was not reached at 96 and 144 (now in § 9). Nine minor points, folded: the order of H1's failing-input run against the first Hessian units and three other facts of order (§ 2); the plan's qualifier on the energy word and the least error of the fit of E (the lead and § 6); the RD units written as not run with no label (A27); the energy difference between the two positions (§ 5); the translation values' trend (§ 7); XE5 named in the lead; the count of the code audit's fixes; one phrase of wording. The folds were made by hand and were not audited again.

**What no check covered.** The plots' drawing code; the code audit's fixes as code (they were exercised by the self-tests and the controls, not read again); the order of events beyond what file times in the local run folder show.

## 14. The read of amendment 2 (2026-12-09)

> The stored ends and Ritz vectors of the three Hessian units of the record above, read again under plan amendment 2 of the task document, written after the author's answer of 2026-12-09. In this section a bare § 5, § 7 or § 9 is a section of this record above; the plan's sections and the parts of its amendments are named as such; equation, test and control numbers are those of the task document. Script: [`m5_69_amend2.py`](../scripts/m5_69_amend2.py). Summary: [`m5_69_amend2_read.json`](../data/m5_69_amend2_read.json).

### 14.1 Lead

**What the read is.** The end fields of RH-72, RH-96 and RH-144 and the stored blocks of runs A and B of HE-RH-72, HE-RH-96 and HE-RH-144 were loaded and read again under amendment 2, which writes the author's answer of 2026-12-09 as rules of the plan's § 6; no relaxation and no eigenvalue search ran, and the record of 2026-12-08 (§§ 1 to 13, [`m5_69_summary.json`](../data/m5_69_summary.json)) stands as run. **The task word under amendment 2 is STABLE ON TWO GRIDS**, with the gap frozen, in one box of half-width 5 fm with its faces held, on OpenWave's cube-corner stencil; under amendment 1 the record gave no word. HE-RH-96 and HE-RH-144 read label 5i, NEGATIVE ALONG THE ISOROTATIONS ONLY, EQUAL TO THE GRADIENT TERM (test 5i of amendment 2 § III), and HE-RH-72 reads label 7, a print. **What the PASS is and is not.** The equality of a negative value and its term (14) is an identity of the isorotation symmetry at any field, at rest or not: passing it shows that the twelve negative vectors lie in the isorotation span and that the products are right, and nothing about stability by itself. The stability reading rests on the record of 2026-12-08: the classes, the six-count, the projected quotients (all positive, 2.3479 to 30.643 fm⁻²) and the OTHER values (§ 7). **Not blind.** Amendment 2 was written with every number of the run known (its part VII). **The measured weight decides the word.** Condition (i) reads the weight $o_r$ measured on the stored vector; the print of § 14.5 applies the bound (12) to it with the gap to the nearest TRANSLATION-LIKE pair, and 7 of the 12 negative vectors then read 0.765 to 0.947, under the bar 0.95: with such a bound both units would read label 5a and the word would not be given.

| Read | 2026-12-08 (Amendment 1) | 2026-12-09 (Amendment 2) |
| --- | --- | --- |
| HE-RH-96 | label 5a, NEGATIVE WITHIN THE SOFT SPAN, NOT PASSED AS A TRANSLATION | label 5i, NEGATIVE ALONG THE ISOROTATIONS ONLY, EQUAL TO THE GRADIENT TERM |
| HE-RH-144 | label 5a, NEGATIVE WITHIN THE SOFT SPAN, NOT PASSED AS A TRANSLATION | label 5i, NEGATIVE ALONG THE ISOROTATIONS ONLY, EQUAL TO THE GRADIENT TERM |
| HE-RH-72 | label 7, NO NEGATIVE MODE BEYOND THE SIX, CONVERGED | label 7, NO NEGATIVE MODE BEYOND THE SIX, CONVERGED |
| the sizes at 72, 96, 144 | 0, $1.5822 \times 10^{-7}$, $2.1368 \times 10^{-6}$ fm⁻² | 0, 0, 0 |
| the steps 72 to 96, 96 to 144 | FLAT, FLAT | DOWN, DOWN |
| the states at 96, 144 | U, U | P, P |
| the task word | none | STABLE ON TWO GRIDS (gap frozen, one box, one stencil) |

### 14.2 The equations as coded

With $r_a = T_a q$ the isorotation reference vectors of the plan's § 6 in tangent coordinates, $R$ the matrix of the three, $G = 2 A h^3$ times the identity and $g$ the projected gradient at the end, sums over the interior nodes:

```math
K_{ab} = r_a^{\mathsf T} G \ r_b , \qquad M_{ab} = - \tfrac12 \ g \cdot \left( T_a T_b + T_b T_a \right) q , \qquad c(u) = K^{-1} R^{\mathsf T} G \ u , \qquad \tau(u) = \frac{c^{\mathsf T} M \ c}{c^{\mathsf T} K \ c} \qquad (13), (14)
```

```math
\sigma_\delta = \sum_{i = 1}^{3} \rho_\delta (u_i) , \qquad \left\lvert \sigma_\delta - \mathrm{tr} \ K^{-1} M \right\rvert \le 10 \varphi \qquad (15)
```

with $\rho_\delta$ the fresh quotient by the products at the step $\delta$ ($10^{-6}$ and $10^{-5}$) and $u_1, u_2, u_3$ the vectors of the three ISOROTATION-LIKE pairs of the six-count of one run. A negative vector is PASSED AS AN ISOROTATION when (i) $o_r \ge 0.95$, (ii) its fresh quotient lies within $10 \varphi$ of $\tau(u)$ at both steps, (iii) the six-count of its run is met and (15) holds for that run at both steps. A distance in floors is a distance over $10 \varphi$, $\varphi$ the unit's floor of H3.

| Equation Or Rule | Function In `m5_69_amend2.py` | Reused Unchanged From [`m5_69_hessian.py`](../scripts/m5_69_hessian.py) |
| --- | --- | --- |
| (13); the eigenvalues, the trace and the spread of $K^{-1} M$ | `iso_matrices`, `iso_spectrum` | `iso_gen`, `tan_of`, `Op.gradient` |
| (14) | `coef`, `tau_of` | `Spans` (the weights) |
| (ii) per vector, (15) per run, (i) to (iii) | `iso_check`, `sum_check`, `passed_iso`, `run_sums`, `six_count_run` | `Op.quotient` |
| the amended size and its READ rule | `unit_size2` | `negatives_of`, `controls_ok` |
| the labels of tests 1 to 9 in the order of amendment 2 § III | `unit_label2` | `plan5_conditions`, `classify` |
| the sizes, the steps, the labels, the task word (one function) | `words2` | `steps_of_sizes` (with `step_word`), `task_word` |
| the bound (12) on $o_r$, the gap to a translation pair | `iso_bound` | `weight_lower_bound`, `gap_of` |
| the reload check and the read of amendment 2 § IV | `Record`, `read_unit`, `do_read` | `h3_products`, `references`, `Op` |
| control H7 | `h7_field`, `h7_field_part`, `built_unit`, `h7_part_c`, `control_H7` | `h5_toy`, `h5_record`, `h6_size_unit`, `h6_case_unit`, `synth_unit` and their tables |

### 14.3 Control H7

H7 ran before any unit was read and was met at its first try: every threshold of the three parts held and every failing input failed, which is how "met" was decided (the stricter of two readings, taken after the code was audited in a fresh context and before H7 ran). The fields F1, F2, F3 of amendment 2 § V; 180 products and $1.03 \times 10^{7}$ node-evaluations in all. Read values first, plan-time values of amendment 2 § V after the semicolon. The eigenvalues and traces are prints, not thresholds.

**Part (a), the identity by the products.**

| Field | Floor φ | Eigenvalues Of $K^{-1} M$ (fm⁻²) | Trace | Spread | Largest Distance Of A Quotient (floors) | Of The Sum (floors) | Met |
| --- | --- | --- | --- | --- | --- | --- | --- |
| F1 | $1.24414 \times 10^{-9}$; $1.24414 \times 10^{-9}$ | 2.309756, 2.395165, 2.698871; 2.309756, 2.395165, 2.698871 | 7.403793; 7.403793 | 0.144 (bar 0.04) | 0.00598; 0.006 | 0.0143; 0.014 | yes |
| F2 | $1.244685 \times 10^{-9}$; $1.244685 \times 10^{-9}$ | 3.544708, 3.703137, 3.748776; 3.544708, 3.703137, 3.748776 | 10.99662; 10.99662 | 0.0544 (bar 0.04) | 0.00834; 0.008 | 0.0212; 0.021 | yes |
| F3 | $2.385754 \times 10^{-10}$; $2.385754 \times 10^{-10}$ | 3.545416, 3.625109, 3.905413; 3.545416, 3.625109, 3.905413 | 11.07594; 11.07594 | 0.0922 (bar 0.04) | 0.186; 0.19 | 0.403; 0.4 | yes |

The largest relative difference of an eigenvalue from its plan-time value was $1.7 \times 10^{-7}$, of a trace $1.5 \times 10^{-7}$: within the printed digits. The gates were 16.5, 27.1, 38 fm⁻².

| Failing Input Of Part (a) | F1 (floors) | F2 (floors) | F3 (floors) | Plan-Time, About | Fails |
| --- | --- | --- | --- | --- | --- |
| the gradient without its projection in $M$ | $2.25 \times 10^{8}$ | $2.95 \times 10^{8}$ | $4.2 \times 10^{9}$ | $2 \times 10^{8}$, $3 \times 10^{8}$, $4.2 \times 10^{9}$ | yes |
| the metric $A h^3$ in $K$ | $2.13 \times 10^{8}$ | $3 \times 10^{8}$ | $1.6 \times 10^{9}$ | $2 \times 10^{8}$, $3 \times 10^{8}$, $1.6 \times 10^{9}$ | yes |

**Part (b), the test returns not passed.**

| Field | (b1) Least Distance To The Reference Generator's Term (floors) | (b2) At 0.94: (i), (ii) | (b2) At 0.96: (i), (ii), Distance (floors) | Not Passed In Every Case |
| --- | --- | --- | --- | --- |
| F1 | $5.27 \times 10^{5}$; $5.3 \times 10^{5}$ | fails, fails | holds, fails, 50222; 50000 | yes |
| F2 | $8.94 \times 10^{5}$; $8.9 \times 10^{5}$ | fails, fails | holds, fails, $4.36 \times 10^{5}$; $4.4 \times 10^{5}$ | yes |
| F3 | $7.09 \times 10^{6}$; $7.1 \times 10^{6}$ | fails, fails | holds, fails, $2.09 \times 10^{8}$; $2.1 \times 10^{8}$ | yes |

(b3), the field F2 with its faces held at the unit quaternion of scalar part $\cos 0.2$: the largest distance of a quotient from its term $8.72 \times 10^{6}$ floors (plan-time $8.7 \times 10^{6}$); the sum 10.94039 against the trace 10.958323 (plan-time 10.94039 against 10.958323), $1.64 \times 10^{6}$ floors; read as a run, not passed: yes.

| Failing Input Of Part (b) | What It Read | Fails |
| --- | --- | --- |
| a rule that compares with a reference generator's term | (b1) passes on F1, F2, F3 | yes |
| the weight alone | (b2) at 0.96 passes on F1, F2, F3 | yes |
| a test blind to the symmetry (the quotients taken from (13) and (14) alone) | (b3) passes | yes |

**Part (c), the labels.** The eighteen built records of amendment 2 § V, with $\varphi = 10^{-6}$:

| Case | Label Read | Label Of The Table | A Wrong Rule, Its Label Read; Of The Table |
| --- | --- | --- | --- |
| 1 | 5i | 5i |  |
| 2 | 5a | 5a | any gives 5i; 5i; noise_tau gives 5i; 5i |
| 3 | 5a | 5a | no_sum gives 5i; 5i |
| 4 | 5 | 5 |  |
| 5 | 5a | 5a |  |
| 6 | 4 | 4 |  |
| 7 | 4n | 4n |  |
| 8 | 5a | 5a |  |
| 9 | 4a | 4a |  |
| 10 | 5a | 5a | size_all gives 4a; 4a; noise_tau gives 5i; 5i |
| 11 | 7 | 7 |  |
| 12 | 5i | 5i |  |
| 13 | 8 | 8 |  |
| 14 | 9 | 9 |  |
| 15 | 4n | 4n |  |
| 16 | 4 | 4 | 4n_before_4 gives 4n; 4n |
| 17 | 5a | 5a | one_step gives 5i; 5i |
| 18 | 5a | 5a | one_run gives 5i; 5i |

Every case read the label of the table, and each of the 8 wrong rules gave the label the table names. The records of amendment 1's controls on the amended function:

| Records | Amendment 1 | Amendment 2 | Same |
| --- | --- | --- | --- |
| H5 (the projected rule; the raw rule) | labels 9; 4 | labels 9; 4 | yes |
| H6 (d), the six sizes u1 to u6 | $3.1 \times 10^{-4}$, 0, 0, NOT READ, NOT READ, $4.2 \times 10^{-4}$ | $3.1 \times 10^{-4}$, 0, 0, NOT READ, NOT READ, $4.2 \times 10^{-4}$ | yes |
| H6 (e), the 18 triples A to R | the step words of the table | the same | yes |
| H6 (f), the 20 cases | 4, 5, 4a, 5a, 5a, 5a, 5a, 4a, 7, 5a, 9, 8, 4n, 5a, 5a, 4a, 5a, 4a, 5a, 4n | 4, 5, 4a, 5a, 5a, 5a, 5a, 4a, 7, 5a, 9, 8, 4n, 5a, 5a, 4a, 5a, 4a, 5a, 4n | yes |

**Two limits of H7.** The failing inputs of (b1) and (b3) are identities, the reference vector against its own diagonal term and the sum of the terms of an orthonormal basis against the trace: they cannot fail to pass, so they show what a wrong rule would pass and nothing about the code; the thresholds of (b1), (b2) and (b3) are the checks that can fail. H7 does not run the read's own selection of the pairs for (15) (`run_sums`, `six_count_run`, the pairs given the step $10^{-5}$); the script's self-test covers it on built pairs and on a toy unit.

### 14.4 The reload check

**Its failing input** (amendment 2 § IV): the end of RD-96 loaded under HE-RH-96 read NOT REPRODUCED, the energy 1414.527687 MeV against the record's 1414.527666 MeV, a relative difference of $1.47 \times 10^{-8}$ against the tolerance $10^{-9}$ (amendment 2 § IV states $1.5 \times 10^{-8}$); no product was spent on it.

**Per unit**, the worst case of each comparison against its tolerance; every comparison held on the three units, and each unit was READ:

| Comparison | HE-RH-96 | HE-RH-144 | HE-RH-72 | Tolerance |
| --- | --- | --- | --- | --- |
| the energy of the loaded end (relative) | $4.8 \times 10^{-16}$ | $4.8 \times 10^{-16}$ | $6.6 \times 10^{-16}$ | $1 \times 10^{-9}$ |
| the ratios $M_{aa} / K_{aa}$ against the signed terms (relative) | $3.1 \times 10^{-10}$ | $2 \times 10^{-10}$ | $2.1 \times 10^{-10}$ | $1 \times 10^{-9}$ |
| the floor φ of H3 (relative) | 0 | 0 | 0 | $1 \times 10^{-6}$ |
| the vector noise ν of H3 (relative) | 0 | 0 | 0 | $1 \times 10^{-6}$ |
| the quotients at $10^{-6}$ of the 20 pairs | 0 | 0 | 0 | the floor φ of the unit |
| the weights $o_t$ | 0 | 0 | 0 | $1 \times 10^{-10}$ |
| the weights $o_r$ | 0 | 0 | 0 | $1 \times 10^{-10}$ |
| the negative vectors, read against record | the same six | the same six | none | equal sets |

The quotients, the weights and the floor and vector noise of H3 were reproduced bit for bit (difference 0); H3 was run again with its failing input, 28 products per unit.

### 14.5 The three units

| Unit | Gradient Norm (G⁻¹) | Largest Off-Diagonal Element Over The Geometric Mean Of Its Two Diagonal Elements, $K$; $M$ | Eigenvalues Of $K^{-1} M$ (fm⁻²) | Trace (fm⁻²) | Spread |
| --- | --- | --- | --- | --- | --- |
| HE-RH-96 | $1.83 \times 10^{-4}$ | $3.7 \times 10^{-10}$; 0.021 | $-1.5863 \times 10^{-7}$, $-1.5614 \times 10^{-7}$, $-1.4962 \times 10^{-7}$ | $-4.6439 \times 10^{-7}$ | 0.057 |
| HE-RH-144 | $3.31 \times 10^{-4}$ | $5.5 \times 10^{-10}$; 0.0019 | $-2.1371 \times 10^{-6}$, $-2.1329 \times 10^{-6}$, $-2.1281 \times 10^{-6}$ | $-6.3981 \times 10^{-6}$ | 0.0042 |
| HE-RH-72 | $3.86 \times 10^{-5}$ | $1.6 \times 10^{-9}$; 0.3 | $4.7519 \times 10^{-9}$, $1.1996 \times 10^{-8}$, $1.7188 \times 10^{-8}$ | $3.3936 \times 10^{-8}$ | 0.72 |

| Unit | $M_{aa} / K_{aa}$, a = 1, 2, 3 (fm⁻²) | Signed Terms Of Record (§ 7) |
| --- | --- | --- |
| HE-RH-96 | $-1.5565 \times 10^{-7}$, $-1.518 \times 10^{-7}$, $-1.5694 \times 10^{-7}$ | $-1.5565 \times 10^{-7}$, $-1.518 \times 10^{-7}$, $-1.5694 \times 10^{-7}$ |
| HE-RH-144 | $-2.1346 \times 10^{-6}$, $-2.1329 \times 10^{-6}$, $-2.1306 \times 10^{-6}$ | $-2.1346 \times 10^{-6}$, $-2.1329 \times 10^{-6}$, $-2.1306 \times 10^{-6}$ |
| HE-RH-72 | $5.6555 \times 10^{-9}$, $1.605 \times 10^{-8}$, $1.223 \times 10^{-8}$ | $5.6555 \times 10^{-9}$, $1.605 \times 10^{-8}$, $1.223 \times 10^{-8}$ |

The ratios agree with the signed terms stored in the units' end records of 2026-12-08 within $1 \times 10^{-13}$ relative, and with the ten-digit terms of the summary of record within $3.1 \times 10^{-10}$ (§ 14.4).

**The twelve negative vectors** (HE-RH-72 holds none). The value of record is the mean of the two quotients of 2026-12-08; the fresh quotients and the term (14) are the read's; the distances are $\lvert \rho_\delta - \tau \rvert$ in floors:

| Unit, Run, Pair | Value Of Record | Quotient At $10^{-6}$ | At $10^{-5}$ | Term (14) | $1 - o_r$ | $o_t$ | Distance At $10^{-6}$; $10^{-5}$ (floors) | (i), (ii), (iii) | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 96, A1 | $-1.5816 \times 10^{-7}$ | $-1.5854 \times 10^{-7}$ | $-1.5778 \times 10^{-7}$ | $-1.5863 \times 10^{-7}$ | $2.1 \times 10^{-8}$ | $2.1 \times 10^{-8}$ | 0.0025; 0.025 | yes, yes, yes | PASSED AS AN ISOROTATION |
| 96, A2 | $-1.5582 \times 10^{-7}$ | $-1.5626 \times 10^{-7}$ | $-1.5537 \times 10^{-7}$ | $-1.5614 \times 10^{-7}$ | $1.6 \times 10^{-8}$ | $1.6 \times 10^{-8}$ | 0.0035; 0.022 | yes, yes, yes | PASSED AS AN ISOROTATION |
| 96, A3 | $-1.4921 \times 10^{-7}$ | $-1.4964 \times 10^{-7}$ | $-1.4879 \times 10^{-7}$ | $-1.4962 \times 10^{-7}$ | $3.8 \times 10^{-8}$ | $3.8 \times 10^{-8}$ | $5.1 \times 10^{-4}$; 0.024 | yes, yes, yes | PASSED AS AN ISOROTATION |
| 96, B1 | $-1.5822 \times 10^{-7}$ | $-1.5863 \times 10^{-7}$ | $-1.578 \times 10^{-7}$ | $-1.5863 \times 10^{-7}$ | $2 \times 10^{-8}$ | $2 \times 10^{-8}$ | $1.3 \times 10^{-4}$; 0.024 | yes, yes, yes | PASSED AS AN ISOROTATION |
| 96, B2 | $-1.5577 \times 10^{-7}$ | $-1.5617 \times 10^{-7}$ | $-1.5536 \times 10^{-7}$ | $-1.5614 \times 10^{-7}$ | $1.8 \times 10^{-8}$ | $1.8 \times 10^{-8}$ | $8.7 \times 10^{-4}$; 0.022 | yes, yes, yes | PASSED AS AN ISOROTATION |
| 96, B3 | $-1.4921 \times 10^{-7}$ | $-1.4963 \times 10^{-7}$ | $-1.4879 \times 10^{-7}$ | $-1.4962 \times 10^{-7}$ | $3.8 \times 10^{-8}$ | $3.8 \times 10^{-8}$ | $1.9 \times 10^{-4}$; 0.024 | yes, yes, yes | PASSED AS AN ISOROTATION |
| 144, A1 | $-2.1368 \times 10^{-6}$ | $-2.1372 \times 10^{-6}$ | $-2.1363 \times 10^{-6}$ | $-2.1371 \times 10^{-6}$ | $6.8 \times 10^{-9}$ | $6.8 \times 10^{-9}$ | 0.0017; 0.022 | yes, yes, yes | PASSED AS AN ISOROTATION |
| 144, A2 | $-2.1325 \times 10^{-6}$ | $-2.1329 \times 10^{-6}$ | $-2.1321 \times 10^{-6}$ | $-2.1329 \times 10^{-6}$ | $9.2 \times 10^{-9}$ | $9.1 \times 10^{-9}$ | $1.8 \times 10^{-4}$; 0.019 | yes, yes, yes | PASSED AS AN ISOROTATION |
| 144, A3 | $-2.1277 \times 10^{-6}$ | $-2.128 \times 10^{-6}$ | $-2.1273 \times 10^{-6}$ | $-2.1281 \times 10^{-6}$ | $9.4 \times 10^{-9}$ | $9.4 \times 10^{-9}$ | 0.0015; 0.022 | yes, yes, yes | PASSED AS AN ISOROTATION |
| 144, B1 | $-2.1368 \times 10^{-6}$ | $-2.1372 \times 10^{-6}$ | $-2.1363 \times 10^{-6}$ | $-2.1371 \times 10^{-6}$ | $6.5 \times 10^{-9}$ | $6.5 \times 10^{-9}$ | 0.0022; 0.022 | yes, yes, yes | PASSED AS AN ISOROTATION |
| 144, B2 | $-2.1325 \times 10^{-6}$ | $-2.1328 \times 10^{-6}$ | $-2.1322 \times 10^{-6}$ | $-2.1329 \times 10^{-6}$ | $8.7 \times 10^{-9}$ | $8.6 \times 10^{-9}$ | $8.9 \times 10^{-4}$; 0.018 | yes, yes, yes | PASSED AS AN ISOROTATION |
| 144, B3 | $-2.1277 \times 10^{-6}$ | $-2.1281 \times 10^{-6}$ | $-2.1273 \times 10^{-6}$ | $-2.1281 \times 10^{-6}$ | $9.3 \times 10^{-9}$ | $9.3 \times 10^{-9}$ | 0.0013; 0.022 | yes, yes, yes | PASSED AS AN ISOROTATION |

The largest distance of a quotient from its term was 0.0035 floors at the step $10^{-6}$ and 0.025 at $10^{-5}$; the largest weight off the isorotation span $3.8 \times 10^{-8}$, nearly all of it on the translations (largest $o_t$ $3.8 \times 10^{-8}$).

**The sums (15)**, per run, against the trace of $K^{-1} M$ (HE-RH-72 a print: no negative vector there):

| Unit, Run | $\sigma$ At $10^{-6}$ (fm⁻²) | At $10^{-5}$ | Trace | Distance At $10^{-6}$; $10^{-5}$ (floors) | (15) Met |
| --- | --- | --- | --- | --- | --- |
| 96, A | $-4.6444 \times 10^{-7}$ | $-4.6194 \times 10^{-7}$ | $-4.6439 \times 10^{-7}$ | −0.0015; 0.071 | yes |
| 96, B | $-4.6442 \times 10^{-7}$ | $-4.6195 \times 10^{-7}$ | $-4.6439 \times 10^{-7}$ | $-9.2 \times 10^{-4}$; 0.07 | yes |
| 144, A | $-6.3981 \times 10^{-6}$ | $-6.3957 \times 10^{-6}$ | $-6.3981 \times 10^{-6}$ | $-3.3 \times 10^{-4}$; 0.063 | yes |
| 144, B | $-6.3981 \times 10^{-6}$ | $-6.3957 \times 10^{-6}$ | $-6.3981 \times 10^{-6}$ | $1.6 \times 10^{-5}$; 0.062 | yes |
| 72, A | $3.3964 \times 10^{-8}$ | $3.6128 \times 10^{-8}$ | $3.3936 \times 10^{-8}$ | $3.1 \times 10^{-4}$; 0.025 | yes |
| 72, B | $3.3916 \times 10^{-8}$ | $3.6212 \times 10^{-8}$ | $3.3936 \times 10^{-8}$ | $-2.2 \times 10^{-4}$; 0.026 | yes |

**The two prints of amendment 2 § II** (they enter no test). The largest element $\lvert u_i^{\mathsf T} H u_j \rvert$ of the 6 × 6 matrix of the six vectors of the six-count between an isorotation vector and another of the six, from the products of the reload check, in floors:

| Unit | Run A | Run B |
| --- | --- | --- |
| HE-RH-96 | 0.0089 | 0.015 |
| HE-RH-144 | 0.0069 | 0.0083 |
| HE-RH-72 | 0.0071 | 0.018 |

The bound (12) applied to the weight $o_r$ of each negative vector, its residual of record over the gap to the nearest TRANSLATION-LIKE pair of its run:

| Unit, Run, Pair | Residual (fm⁻²) | Gap To A Translation Pair (fm⁻²) | Bound (12) On $o_r$ | Under 0.95 |
| --- | --- | --- | --- | --- |
| 96, A1 | $1.2 \times 10^{-5}$ | $5.62 \times 10^{-5}$ | 0.954 | no |
| 96, A2 | $1.1 \times 10^{-5}$ | $5.62 \times 10^{-5}$ | 0.961 | no |
| 96, A3 | $1.3 \times 10^{-5}$ | $5.62 \times 10^{-5}$ | 0.947 | yes |
| 96, B1 | $1.4 \times 10^{-5}$ | $5.62 \times 10^{-5}$ | 0.938 | yes |
| 96, B2 | $5.7 \times 10^{-6}$ | $5.62 \times 10^{-5}$ | 0.99 | no |
| 96, B3 | $2.4 \times 10^{-5}$ | $5.62 \times 10^{-5}$ | 0.81 | yes |
| 144, A1 | $2.5 \times 10^{-5}$ | $6.22 \times 10^{-5}$ | 0.844 | yes |
| 144, A2 | $3 \times 10^{-5}$ | $6.22 \times 10^{-5}$ | 0.765 | yes |
| 144, A3 | $2.8 \times 10^{-5}$ | $6.22 \times 10^{-5}$ | 0.8 | yes |
| 144, B1 | $2.4 \times 10^{-5}$ | $6.22 \times 10^{-5}$ | 0.857 | yes |
| 144, B2 | $6.7 \times 10^{-6}$ | $6.22 \times 10^{-5}$ | 0.988 | no |
| 144, B3 | $9 \times 10^{-6}$ | $6.22 \times 10^{-5}$ | 0.979 | no |

7 of the 12 read under 0.95, between 0.765 and 0.947: the residuals of the solver leave the split between the isorotations and the translations open to that angle, and condition (i), which reads the measured weight, does not use this bound (§ 14.1).

### 14.6 The sizes, the steps, the labels and the word

Every negative vector of the record has a weight on the isorotations of 0.95 or more, so no value enters a size under amendment 2:

| Step | $a_c$ | $a_f$ | $\rho_{cf}$ | Margin $m_{cf}$ (fm⁻²) | Word Under Amendment 2 | Under Amendment 1 (§ 7) |
| --- | --- | --- | --- | --- | --- | --- |
| 72 to 96 | 0 | 0 | 0.7474 | $8.137 \times 10^{-5}$ | DOWN | FLAT |
| 96 to 144 | 0 | 0 | 0.6643 | $8.356 \times 10^{-5}$ | DOWN | FLAT |

| Unit | Label Under Amendment 2 | Reasons Printed By The Rule | Gate | Label Of 2026-12-08 |
| --- | --- | --- | --- | --- |
| HE-RH-96 | 5i, NEGATIVE ALONG THE ISOROTATIONS ONLY, EQUAL TO THE GRADIENT TERM | every negative vector PASSED AS AN ISOROTATION; (15) met in both runs at both steps | PASSES | 5a |
| HE-RH-144 | 5i, NEGATIVE ALONG THE ISOROTATIONS ONLY, EQUAL TO THE GRADIENT TERM | every negative vector PASSED AS AN ISOROTATION; (15) met in both runs at both steps | PASSES | 5a |
| HE-RH-72 | 7, NO NEGATIVE MODE BEYOND THE SIX, CONVERGED | both runs converged and agreeing, the six-count met, no value below $-10 \varphi$ | PASSES | 7 |

**The task word** (the plan's § 6, amendment 2 § III): RH-96 and RH-144 are HEDGEHOG ENDS whose gates read PASSES, states P and P: **STABLE ON TWO GRIDS**, with the gap frozen (limit 1 of the plan's § 1), in one box of half-width 5 fm with its faces held at the vacuum, on OpenWave's cube-corner stencil. It rests on the pair words of 2026-12-08, SAME HEDGEHOG at 96 and SAME HEDGEHOG at 144 (§ 5), so no line over the table fires, and on ends that SETTLED above the bar of CONVERGED (§ 9).

### 14.7 The registered expectations

| # | Expectation | Read | Numbers |
| --- | --- | --- | --- |
| XE5 | the stability word STABLE ON TWO GRIDS, 70 percent (the plan's § 9; its parts: no negative OTHER 85, both Hessians converged within the cap 60) | contradicted under the rules of 2026-12-08, and it keeps that read; the second reading, printed and not scored: STABLE ON TWO GRIDS | labels 5a, 5a then; 5i, 5i now |
| XE7 | the reload check passes on the three units, H7 is met at its first try, HE-RH-96 and HE-RH-144 read 5i and HE-RH-72 reads 7, and the task word under amendment 2 is STABLE ON TWO GRIDS (85 percent) | as registered (a print, not a score) | reload yes; H7 at try 1 yes; labels 5i, 5i, 7; word STABLE ON TWO GRIDS |

XE7 was registered with every number of the run known (amendment 2 part VII); its read is a print.

### 14.8 What the read does not show

The limits of amendment 2 part VI, with what the read adds:

| # | Limit | What The Read Adds |
| --- | --- | --- |
| 1 | the equality of a value and its term is an identity of the symmetry at any field, not a stability test | the twelve distances, at most 0.025 floors |
| 2 | the stability reading rests on the classes, the six-count, the projected quotients and the OTHER values; a mode absent from both starts can be missed | the projected quotients of record, 2.3479 to 30.643 fm⁻² |
| 3 | the split inside the six is not fixed by the residuals; the rule rests on the span of the six stored vectors | the bound (12) on $o_r$: 7 of 12 under 0.95; the 6 × 6 elements between an isorotation vector and another of the six at most 0.018 floors |
| 4 | the Hessian is that of SETTLED ends; the other soft values carry terms of the gradient that no rule estimates | the translation terms of (11) of record at most $1.1 \times 10^{-7}$ fm⁻² |
| 5 | written with the numbers known; the readings of amendment 2 § I are OpenWave's | the measured weight of (i) decides the word (§ 14.1) |
| 6 | a mixture inside the six would still enter a size | no negative vector of the record is of that kind |
| 7 | an off-span part of weight below about $6 \times 10^{-4}$ moves a quotient by less than the floor | the largest weight off the span $3.8 \times 10^{-8}$ |
| 8 | the comparison per vector tells the generators apart only where the term is anisotropic | the spread of the eigenvalues of $K^{-1} M$: 0.057 at 96, 0.0042 at 144 |
| 9 | the gap frozen, one box of half-width 5 fm with its faces held, one stencil, nothing scored; the RD Hessians did not run | none |
| 10 | no deeper descent: the isorotation values were not brought inside the floor | none |
| 11 | the failing inputs of (b1) and (b3) of H7 are identities that cannot fail to pass | § 14.3 |
| 12 | H7 does not run the read's own selection of the pairs for (15) | covered by the script's self-test only |
| 13 | the failing input of the reload check stops at its first comparison, the energy, with no product spent | the comparisons of H3, of the quotients, of the weights and of the terms were shown able to fail in the script's self-test on a toy unit only; on the record they held bit for bit or within $3.1 \times 10^{-10}$ |
| 14 | on these ends condition (ii) has little reach | the values lie 4.3 to 4.6 floors from zero at 96 and about 55 at 144; the spread of $K^{-1} M$ moves a term by at most $9.0 \times 10^{-9}$ fm⁻², 0.26 floors at 96 and 0.24 at 144, so (ii) cannot tell a vector's own generator from another of the span there |
| 15 | the gradient left at an end grows with the grid | the gradient norms 3.86 × 10⁻⁵, 1.83 × 10⁻⁴ and 3.31 × 10⁻⁴ at 72, 96 and 144 nodes (§ 14.5): the word stands on the two ends farthest from rest |
| 16 | the built records of part (c) of H7 carry the negative flag (reading R5) | H7 does not run how the read decides which vectors are negative; that rests on reading R1 and on deviation DV1 |

### 14.9 Deviations and readings

| # | Item | What Was Done |
| --- | --- | --- |
| DV1 | the reload check of amendment 2 § IV (four comparisons) | a fifth: the negative vectors given by the read's own fresh quotients must equal the record's; otherwise NOT REPRODUCED (they were equal on the three units) |
| DV2 | 54 products per unit | the step $10^{-5}$ is taken for every ISOROTATION-LIKE pair of the lowest 10 and for any pair below $-10 \varphi$ or listed by the record; on the record the three isorotation pairs per run, 54 per unit |
| R1 | a negative vector | the record's (amendment 1 § II, the flag of the unit's end record); the label function takes the flag, as the function of record did |
| R2 | the fresh quotient of (ii) | the read's: at $10^{-6}$ from the reload products, at $10^{-5}$ new; the value of a negative vector (the size) stays the record's |
| R4 | the six-count of (iii) | the run's part of `plan5_conditions`, per run; test 5's conditions as the plan wrote them stay `plan5_conditions` on both runs |
| R5 | part (c), value $-2 \times 10^{-6}$ with $\varphi = 10^{-6}$ | above $-10 \varphi$; the built records carry the negative flag as the table states |
| R11 | H7 met | every threshold and every failing input failing (changed after the code audit, point A) |
| R13 | the failing inputs of (b1), (b2), (b3) | the check made per reference generator; the weight alone; the quotients from (13) and (14) without products |
| R14 | (b3), each case reads not passed | the orthonormal basis of the span read as one run: (ii) on each of the three and (15) on their sum, at both steps |
| R16 | part (c) case 10, a zero size at 72 | its steps are computed from the sizes, with a zero size chosen at 144; the other cases take the steps of the table |
| R17 | part (b2) | not passed when (i) or (ii) fails; (iii) is a property of a run and is not applied to a built vector |
| R18 | H6 and H7 in the label and the size | met only when the unit's record and the control's result both say met; an absent result is not met (point C) |
| R19 | CLEAN TRANSLATION | recomputed with (12) from the read's $o_t$ and the record's residuals and values; the rule unchanged |
| A | the code audit: H7 met | thresholds and every failing input failing |
| B | the code audit: absolute paths | removed from every string of the tracked summary; the full text stays in the local unit files |
| C | the code audit: an absent control result | counts as not met; every caller passes the results |
| D | the code audit: the reload failing input | the read refuses to start without it, and reads no unit unless it read NOT REPRODUCED |
| E | the code audit: (b1), (b3) | kept as coded, with a note per input in the result of H7 (§ 14.3) |

The code was audited in a fresh context before H7 ran: no blocker, no major point; points A to E were changed or noted before the first try, and the self-test was green after them. The table lists the readings that bear on a label, a threshold of H7 or a case; the other readings of the 24 (the units of a distance, the order inside the reload check, what a unit not read prints, the power and memory guards, the prints) touch no number of this record, and the full text of each is in the read folder's progress record (local).

### 14.10 Cost

| Unit | Products | Node-Evaluations | Budget Of Amendment 2 § IV |
| --- | --- | --- | --- |
| HE-RH-96 | 54 | $9.73 \times 10^{7}$ | 54 products |
| HE-RH-144 | 54 | $3.28 \times 10^{8}$ | 54 products |
| HE-RH-72 | 54 | $4.11 \times 10^{7}$ | 54 products |
| the three units | 162 | $4.67 \times 10^{8}$ | 162 products, about $4.7 \times 10^{8}$ |
| H7 | 180 | $1.03 \times 10^{7}$ | of the order of $10^{7}$ |
| the reload failing input | 0 | $8.85 \times 10^{5}$ | |

The wall cap and the memory ceiling of amendment 2 § IV were not reached; no unit was cut, stopped or read twice.

### 14.11 Files

| File | Holds | Command (from the scripts folder) |
| --- | --- | --- |
| [`m5_69_amend2.py`](../scripts/m5_69_amend2.py) | (13) to (15), the rule, the size, the labels, the word, H7, the reload check, the read | `python3 -I m5_69_amend2.py --selftest` |
| [`m5_69_amend2_read.json`](../data/m5_69_amend2_read.json) | every number of amendment 2 § IV, the words of both readings, H7's result, XE7 | written by `--read` and `--words` |
| the read folder `../checkpoints/m5_69/amend2/read` (local) | H7's tries, the reload failing input, one file per unit, the words, the log | `--control H7 --out <folder>/controls/H7`; `--read --failing-input --out <folder>`; `--read --out <folder>`; `--words --out <folder>` |

### 14.12 Checks of the read

**Before the read.** The script was audited against amendment 2 in a fresh context, by a reader that had not written it, before H7 ran and before any stored end or block was opened: no blocker and no major point; (13), (14) and (15) were derived and evaluated again on a field of the reader's own, the eighteen cases of part (c) were walked by hand, and seven minor points were raised, of which five changed the script (points A to E of § 14.9) and two are the limits of H7 stated in § 14.3.

**Numbers check** (recomputation with its own code for (13), (14), (15), the conditions, the sizes and the labels, written from the amendment's text; the lattice operator and the weights imported from the script of record). From the stored ends and blocks of the three units: the energies, $K$ and $M$ with their off-diagonal terms, the eigenvalues and the trace of $K^{-1} M$, the diagonal ratios, the weights, coefficients and terms of all 20 pairs per unit, the fresh quotients of the twelve negative vectors at both steps, the sums, the 6 × 6 matrices, the conditions, the sizes, the steps, the labels and the task word. No mismatch; the largest difference of a quotient or a term from the read's was $3 \times 10^{-13}$ floors. The failing input of the reload check was run again ($1.47 \times 10^{-8}$). The file times put H7 before the failing input and the failing input before the units, in the order 96, 144, 72, all after the go, and no file of the record of 2026-12-08 is dated after that day. A second pass compared every number of this section, of the task document's section, of the roadmap row and of the change-log entry with its source, cell by cell: no mismatch; one header of § 14.5 did not name its convention (folded).

**Adversarial audit** (judgment, a neutral brief), on this section as first written. No blocker: every label, the step words and the task word follow from the stored data under amendment 2, the conditions are the amendment's, the order of its part IV was kept, and the record of 2026-12-08 is unchanged. One major point, folded: the short texts (the roadmap row, the status sentence of the task document, the paragraph at the top of this record, the change-log entry) carried the word without what decides it and without the box and the stencil, and the row drew the word from the identity. Minor points, folded: the roadmap and the status line did not say that the row had moved back from DONE; § 14.8 lacked four limits (items 13 to 16); § 14.9 listed a selection of the readings without saying so; one reason of § 14.6 was not typeset. The folds were made by hand and were not audited again.

**What no check covered.** H7 was not run again by either check (its result file was compared with amendment 2 part V); the 28 products of H3 were not recomputed independently; the code audit's five changes were exercised by the self-test and by H7, not read again; the author's quotations were checked when amendment 2 was audited, not again.
