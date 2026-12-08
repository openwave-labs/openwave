# M5.64, findings of the path stage (the go of 2026-12-07)

> A part of the record of [M5.64](m5_64_task_details.md), the gap-closing barrier of a B = 1 texture on the real frame. The plan with amendments 1 to 3 and the records of stages S and S2 are in the task document; amendments 4 to 7 are in [`m5_64_path_stage.md`](m5_64_path_stage.md). Section, equation, fact, test and control numbers that name no file refer to them. Roadmap row: [`m5_roadmap.md`](../m5_roadmap.md). Summary: [`m5_64_path_stage.json`](../data/m5_64_path_stage.json).

**Why a third file.** The task document and the plan file each hold about as many formulas as the repository host typesets on one page; the findings of this stage are kept here for that reason.

## THE RUN

**Lead.** **No path converged.** The three path rows of the queue (PATH300-96, PATH300-144-12, PATH500-96) each ended CAPPED at 4000 iterations of method 1, so each reads NOT CONVERGED, PRINT (test 2 of § 6 (f)). Every number of a path row below is a print from a string that had not met its end rule: the energies along the images, the highest image, the first closure and first slip images, the action, the budget by term. **None is a barrier, none is an action of a minimum-energy path, and the two rows at K = 300 on the two grids are not comparable**: both are unconverged strings. No row's energy along its images is single-humped: PATH300-144-12 has maxima at images 2 and 5, PATH300-96 a second local maximum at image 12 (below $E_0$), and PATH500-96 crosses $E_0$ three times, so its exit is the first of several crossings (§ 4.2). No refinement ran (it follows CONVERGED only). **OW64-2 is NOT SCORED on every row**: part a by test 2 on each path row (and NOT RUN on PATH1000-96, which was not in the queue), part b by the test order of amendment 3 § IV on every pair. **The strings stood four to five orders of magnitude from the bar throughout, so the cap, not a read, settled every path word and score**: from iteration 199 to 3999 the largest root mean square of the perpendicular force over the movable images stayed between 1.1 and 62.8 in units of $h^3$ on the three rows, with no trend toward the bar of $10^{-4}$, and the barrier was still falling at the cap on PATH300-144-12 and PATH500-96 (§ 4.1). The Hessian print gives no word to any row: HE500-96 and HE1000-96 read NO NEGATIVE DIRECTION, CONVERGED, HE300-96 no label (test 9).

| Unit | Place | End |
| --- | --- | --- |
| HE300-96, HE500-96, HE1000-96 | 2 | no label (test 9); NO NEGATIVE DIRECTION, CONVERGED; NO NEGATIVE DIRECTION, CONVERGED |
| PATH300-96 | 3 | NOT CONVERGED, PRINT (method 1 CAPPED at 4000) |
| SUBSAMPLE300 | 3 | the print ran |
| PATH300-144-12 | 4 | NOT CONVERGED, PRINT (method 1 CAPPED at 4000) |
| PATH500-96 | 5 | NOT CONVERGED, PRINT (method 1 CAPPED at 4000) |
| PATH1000-96 | not queued | NOT RUN (not in the queue of amendment 6 under test 1 of the fit rule; filed in [M5.67](m5_67_task_details.md)) |

![The energy along the images of each path row at iterations 500, 1000, 2000, 3000, 3990 and 4000 (the end), against the image index, with the climbing image and the first closure image marked. A print of an unconverged string on every panel: none of these curves is a barrier or a minimum-energy path.](../plots/m5_64_path_energy.png)

## 1. The equations as coded

The field and the energy are equations (1) and (2) of § 2, coded in [`m5_64_energy.py`](../scripts/m5_64_energy.py) and called unchanged. The metric of configuration space is the time part of § 2:

```math
2T(\mathrm{d}M) = 2 h^3 \sum_n \Big[ c_2 \, w_n \lVert \mathrm{d}M \rVert^2 + c_4 \sum_{i, s} w_d \lVert [\mathrm{d}M, \partial_i^s M] \rVert^2 \Big]
```

**Method 1** (§ 6 (b), with rows 2 and 3 of amendment 6 § III). With $g$ the gradient of the energy over the six components of an image and $u = t / \lVert t \rVert$, $t$ the upwinded difference of its neighbors,

```math
F = -g + (g \cdot u) \, u , \qquad F_{\mathrm{climb}} = -g + 2 (g \cdot u) \, u
```

the climbing image being the highest movable image from iteration 500. FIRE steps every movable image of the string (one state per string; only a negative power $F \cdot v$ resets; the largest step $1 / \sqrt{\lambda_{\max}}$, $\lambda_{\max}$ the 30-step Euclidean power estimate on image 0 of amendment 4 § III (10)). After each step the images are reset to equal arc length, segment $k$ having the length

```math
\ell_k^2 = 2T_{(x_k + x_{k+1}) / 2}(x_{k+1} - x_k)
```

and from the climb on the climbing image is held and each side of it spaced apart. The end rule: CONVERGED when the root mean square of the perpendicular force per free component is at most $10^{-4} h^3$ on every movable image, the climbing image's largest component at most $10^{-4} h^3$, and the barrier $\Delta E$ changes by at most $10^{-6}$ of itself over the last 200 iterations; CAPPED at 4000 iterations.

**The action** (§ 6 (a)), on the piecewise-linear path through the final images, $s = k + t$ on segment $k$:

```math
S = \int_0^{s_x} \mathrm{d}s \, \sqrt{2 M_{\mathrm{eff}}(s) \big( E(s) - E_0 \big)} , \qquad M_{\mathrm{eff}} = 2T(\mathrm{d}x / \mathrm{d}s)
```

each segment subdivided in 4 and 8 (rows at 96 nodes) or in 8 and 16 (the row of 12 images), $s_x$ the exit by linear interpolation of $E$ between sub-points.

**Equation-to-code map** (new code of this stage; the energy, the kernels and every reader of § 3 are those of stages S and S2, unchanged):

| Term Or Rule | Function | File |
| --- | --- | --- |
| Equations (1), (2) and their gradient, the kernels of record called as they are | `LatticePhys.energy_grad` | [`m5_64_path.py#L381`](../scripts/m5_64_path.py#L381) |
| $2T$ of a segment at a point of it | `_metric_planes`, `LatticePhys.seg_metric` | [`m5_64_path.py#L212`](../scripts/m5_64_path.py#L212), [`#L416`](../scripts/m5_64_path.py#L416) |
| The upwinded tangent; $F$ and its perpendicular part | `upwind`, `_tan_dots`, `_force_write` | [`m5_64_path.py#L968`](../scripts/m5_64_path.py#L968), [`#L263`](../scripts/m5_64_path.py#L263), [`#L275`](../scripts/m5_64_path.py#L275) |
| FIRE and the end rule | `Engine.iterate`, `Engine.end_tests`, `_fire_step` | [`m5_64_path.py#L1139`](../scripts/m5_64_path.py#L1139), [`#L1121`](../scripts/m5_64_path.py#L1121), [`#L298`](../scripts/m5_64_path.py#L298) |
| The equal-arc reset, the climbing image held | `reset_targets` | [`m5_64_path.py#L1224`](../scripts/m5_64_path.py#L1224) |
| The power estimate (amendment 4 § III (10)) | `m5_64_hessian.power_estimate` through `LatticePhys.lambda_max` | [`m5_64_path.py#L478`](../scripts/m5_64_path.py#L478) |
| $S$, the exit, the dips | `action_on`, `action_record` | [`m5_64_path.py#L1250`](../scripts/m5_64_path.py#L1250), [`#L1361`](../scripts/m5_64_path.py#L1361) |
| The words of § 6 (f); the triggers of § 6 (d) | `path_word`, `refine_segments` | [`m5_64_path.py#L1447`](../scripts/m5_64_path.py#L1447), [`#L1428`](../scripts/m5_64_path.py#L1428) |
| The records of § 6 (e) and A3 | `assemble`, `LatticePhys.pin_prints` | [`m5_64_path.py#L2211`](../scripts/m5_64_path.py#L2211), [`#L445`](../scripts/m5_64_path.py#L445) |
| OW64-2 parts a and b | `part_a`, `part_b` | [`m5_64_path.py#L1517`](../scripts/m5_64_path.py#L1517), [`#L1561`](../scripts/m5_64_path.py#L1561) |
| The point or line of the closed set (§ 6 (e)) | `closed_set_shape` | [`m5_64_reads.py#L1474`](../scripts/m5_64_reads.py#L1474) |
| Amendment 7's known answers | `a7_known_answer`, `read_summary` | [`m5_64_path.py#L3070`](../scripts/m5_64_path.py#L3070), [`#L3052`](../scripts/m5_64_path.py#L3052) |
| The record of this stage, the scores, XE6 and XE8 | `path_row_summary`, `ow64_2_scores`, `path_expectations`, `main_path` | [`m5_64_report.py#L601`](../scripts/m5_64_report.py#L601), [`#L649`](../scripts/m5_64_report.py#L649), [`#L680`](../scripts/m5_64_report.py#L680), [`#L792`](../scripts/m5_64_report.py#L792) |

## 2. The go as a run

| Step | What Happened |
| --- | --- |
| The scripts | `m5_64_path.py` and `m5_64_hessian.py` were written and audited in fresh contexts before any control: the Hessian script (no blocker, 1 major, 6 minor), the run machinery (no blocker, 4 major, 7 minor), the path script (no blocker, 1 major, 7 minor). Every finding was fixed or declared before the timing units; the fixes were not audited again |
| The timing units and the projection | each timing unit ran once, wall times and counts only (unit (a): 20 iterations of PATH300-96, $8.19 \times 10^8$ node-evaluations, 30 products of the power estimate; unit (b): 20 iterations of PATH300-144-12, $1.26 \times 10^9$ node-evaluations, 30 products). The projection of equation (12) was made once, before any control: test 1 of the fit rule, every place of the queue of amendment 6 runs. PATH1000-96 is not in that queue (NOT RUN, filed in M5.67). Nothing was trimmed. The memory ceiling fixed at the go was 48 GB: the three rows HE side by side ($m$ = 1), 11 reads at once at 96 nodes and 10 at 144 |
| Place 1 | H1, H2, H3 on the end of PB300-144, P1 (a), P1 (a12), P2 and C9 were met at their first try. P4 was not met (a print; it withholds nothing). P5 and history (3) of A2 were not met at their first try, on a fault of the plan's known answer (amendment 7 § II and its audit). Amendment 7 corrected the two known answers; it was written after the first tries had been read (not blind to them, amendment 7 § V). The order, as the files show it: amendment 7 was written before the rows HE started; it was adopted and public after the rows HE had started and before any of them ended; the second tries followed its publication and were both met; the first path row started after the rows HE had ended. The script changes between the two tries were the three amendment 7 allows (§§ III, V): the table of expected answers, the reads stored per image, and the checks of the pinned values; they were not audited again |
| The hold | the path units were held from the launch of the queue until amendment 7 was public and the second tries were met; the rows HE ran meanwhile. The launcher's log and status hold no hold event: its gate before a path unit first ran after the rows HE had ended, which is also the queue's order, and the hold flag itself was not recorded in them. No path row started before the rows HE ended |
| The rows | HE500-96 and HE1000-96 read NO NEGATIVE DIRECTION, CONVERGED; HE300-96 read no label (test 9). PATH300-96, PATH300-144-12 and PATH500-96 each ended CAPPED at 4000 iterations of method 1. No refinement ran. The subsample print ran. No worker was lost; no unit was cut, relaunched or trimmed; the wall cap was not reached |
| A read before a row ended | a fact-check of a public status note read one line of a running row HE's log (a Ritz value) before that row ended. No reader, rule or script changed after it |

**Sizes** (node-evaluations, the units of § 12, as counted by each row): PATH300-96 $1.67 \times 10^{11}$, PATH300-144-12 $2.64 \times 10^{11}$, PATH500-96 $1.67 \times 10^{11}$, SUBSAMPLE300 $3.1 \times 10^8$; the rows HE in the Hessian section below. PATH300-144-12 counted 3.8 percent above the $2.54 \times 10^{11}$ of its cap in the plan's units: per node 88436 against 85224, of which 44000 segment metrics (one per segment, 11 per iteration, where the plan prices 10 per iteration, 2 per movable image with the gradients), 40010 gradients (the last 10 a final evaluation at the cap), 4012 reads, 352 action sub-points, 2 energies and 60 for the power estimate. The rows at 96 did not run their refinement and counted under their caps.

## 3. The controls of place 1

| Control | Tries | Met | Read (Plan Time) | The Failing Input And What It Read |
| --- | --- | --- | --- | --- |
| H1, H2, H3 on the end of PB300-144 | 1 each | yes | in the Hessian section | in the Hessian section |
| P1 (a) | 1 | yes | 24 images: CONVERGED at 725 iterations, $\Delta E$ relative error 0, least separation 0.988 (0.988), $S$ at 8 = 0.158843, $6.4 \times 10^{-4}$ low (amendment 6 row 10: $6.4 \times 10^{-4}$ by the trapezoid); 32 images: CONVERGED, 0.985 (0.985), 0.158861, $5.2 \times 10^{-4}$ low | the factor 2 removed: 0.11232 and 0.11233 (0.1124): fails as the plan says |
| P1 (a12) | 1 | yes | CONVERGED at 734, $\Delta E$ error 0, the climbing image at $r$ = 0.43361 (0.43361), separation 0.961 (0.961), sides 0.1445 and 0.1260 (the same), $S$ at 16 = 0.158841 (0.158841), at 8 = 0.158720 (0.158720), difference $7.6 \times 10^{-4}$ ($7.6 \times 10^{-4}$) | no climbing image: $2.07 \times 10^{-2}$ low, highest image at $r$ = 0.3931, as said; the reset moving the climbing image: a fold, separation 0.0303 (0.030), as said; the factor 2: 0.11232 (0.1123), as said; the standard reset: $2.07 \times 10^{-2}$ low, as the plan says, but ended STALLED, not CAPPED (D-P2-2) |
| P2 | 1 | yes | $T$ against $\frac{1}{2} I \Omega^2$: relative $4.4 \times 10^{-14}$ (bar $10^{-12}$) | the commutator part dropped: relative 0.242, fails |
| P4 | 1 | no (a print) | $S$ at 4, 8, 16: 4225.447, 4219.290, 4224.631; 4 against 8: $1.46 \times 10^{-3}$ (bar $10^{-3}$); 8 against 16: $1.26 \times 10^{-3}$ | none (a print). No defect of the script was found: the same quadrature code reproduced P1 (a12)'s plan-time values. QUADRATURE NOT SETTLED on that path; it withholds nothing (amendment 5 § II) |
| P5 | 2 | yes (try 2) | try 1: every word but GAP CLOSURE on the Gaussian, which read no label. Try 2, under amendment 7: every word as § 7 and amendment 7 state (table below) | the gate on the equal-volume radius: the $1.0 h$ melt reads GAP CLOSURE on both profiles, fails as said; refinement taken as run: B CHANGE UNRESOLVED, fails as said; the order rule of § 3 (f) reversed: no word of P5's own sequences changes (D-P2-1) |
| History (3) of A2 | 2 | yes (try 2) | try 1: (3) on the Gaussian read no label narrow. Try 2: (3) fact 8 GAP CLOSURE narrow, LATTICE SLIP wide; (3) Gaussian the corrected answer narrow, LATTICE SLIP wide; (4) LATTICE SLIP under both reads on both profiles | the order rule reversed changes every word of (3) and (4) except the two narrow words of (3), fact 8's (GAP CLOSURE) and the Gaussian's (no label): fact 8 (3) wide and (4) both to GAP CLOSURE; Gaussian (3) wide and (4) both to no label |
| C9 | 1 | yes | identity (A1) to rounding (0.0); fixed-trace rings $1.18 \times 10^{-28}$ and $1.19 \times 10^{-28}$ ($1.2 \times 10^{-28}$); held rings 0.224347 (96) and 0.223481 (97), equal to their closed form (plan time 0.225494 and 0.221090 on the plan's own ring; stage S read the same two values as here) | a pin on the mean gap: 0.505 and 0.503 (0.507); the factor $\frac{1}{3}$ dropped: 9.000 times; both fail as said |

**Amendment 7's corrected answers, every pinned value as read at the second try** (synthetic fields at $N$ = 96 through the readers; § III of amendment 7):

| Clause | P5, GAP CLOSURE On The Gaussian | History (3) On The Gaussian, Narrow |
| --- | --- | --- |
| The word, its test | no label, test 11 | no label, test 11 |
| Tests 1 to 9 not met | yes | yes |
| B = 1 before $k_u$, B = 0 after the closure interval | both met | both met |
| $k_u$, and how | 2, by closed nodes at 0.06 (no plaquette of class J or K) | 2, by closed nodes |
| The first image with a robust closure | 4, by plaquettes of class J or K | 4, by plaquettes |
| The least top gap at a node on image 2 (pin, bar $10^{-3}$) | 0.04789 (0.0479) | 0.04969 (0.0497) |
| $\rho_t$ at $k_u$ | 2.32 spacings | 2.01 spacings |
| The wide word | no label | LATTICE SLIP, PRINT (unchanged) |

Every other word of P5 (fact 8 and the Gaussian: GAP CLOSURE on fact 8; UNRESOLVED CLOSURE; LATTICE SLIP; CLOSURE AFTER EXIT; START NOT AT MINIMUM; B CHANGE UNRESOLVED; NOT CONVERGED; B CHANGE BETWEEN IMAGES, NOT REFINED; and the added ORDER NOT READ) read as at try 1, as the plan states. **A print beside P5's B CHANGE UNRESOLVED input** (no effect on `met`): two rounds of images interpolated linearly in the six components between the two bracketing fields (26 images) read GAP CLOSURE narrow and LATTICE SLIP wide on both profiles; the control's own input adds copies of the two bracketing reads and shows the word rule on reads, not what fields a refinement would produce.

## 4. The rows

**Every number in the tables of this section is a print from a string that did not meet its end rule; none is a barrier or an action of a minimum-energy path; the two rows at K = 300 are not comparable.**

### 4.1 The end rule at the last iteration (prints of unconverged strings)

| Row (Unconverged) | Iterations | Node-Evaluations | Largest RMS Of The Perpendicular Force Over $h^3$ (Bar $10^{-4}$) | The Climbing Image's Largest Component Over $h^3$ (Bar $10^{-4}$) | Change Of $\Delta E$ Over The Last 200 Iterations (Bar $10^{-6}$ Of $\Delta E$) | FIRE Step Over Its Largest |
| --- | --- | --- | --- | --- | --- | --- |
| PATH300-96 | 4000 | $1.67 \times 10^{11}$ | 2.865 | not stored | 0.0481 ($6.4 \times 10^{-3}$ of $\Delta E$) | 0.886 |
| PATH300-144-12 | 4000 | $2.64 \times 10^{11}$ | 9.663 | not stored | 12.74 ($5.6 \times 10^{-2}$) | 0.237 |
| PATH500-96 | 4000 | $1.67 \times 10^{11}$ | 2.729 | not stored | 7.281 ($2.3 \times 10^{-2}$) | 0.201 |

The largest root mean square is the value of the end test at iteration 3999 (logged every 100 iterations); the climbing image's largest component was computed by the end test and kept in memory only, so the record does not hold it. The change of $\Delta E$ is the range of its last 201 values. The FIRE step is stored every 100 iterations only; the record supports that STALLED was not reached (the stall count was 0 at the end of every row). No cause of the non-convergence is asserted beyond these prints.

**The force had no trend that would reach the bar** (from the logged values, every 100 iterations from 99 to 3999; the range, the medians and the slope are taken from iteration 299 on, after the first transient: at iteration 199 the three rows read 2.97, 6.01 and 43.61). At the steepest of the three slopes the bar lies about 48000 iterations beyond the cap, twelve times the cap; at the other two, further:

| Row (Unconverged) | First Logged (Iteration 99) | Last Logged (Iteration 3999) | Range, Iterations 299 To 3999 | Medians Of The Two Halves | Least-Squares Slope Of $\log_{10}$ (Per 1000 Iterations) |
| --- | --- | --- | --- | --- | --- |
| PATH300-96 | 38.33 | 2.865 | 1.58 to 14.49 | 4.95, 5.22 | -0.006 |
| PATH300-144-12 | 15.42 | 9.663 | 2.12 to 62.81 | 6.09, 4.31 | -0.036 |
| PATH500-96 | 17.91 | 2.729 | 1.08 to 36.99 | 4.32, 3.11 | -0.093 |

**A jump of the barrier on PATH500-96.** Its barrier read 337.36 at iteration 2960, 432.64 at 2970 and 557.78 at 2980, then fell back (481.91 at 2990, 433.04 at 3000, 364.98 at 3050). The stored reads around it show the energy of every movable image rising between iterations 2960 and 2980 (image 1 from 30 to 97 above $E_0$), the highest image moving from 4 to 5 and back to 4, and top-gap closures appearing on images 3 to 16 at iteration 2980 where none was read at 2960; they had receded to images 3 to 6 by iteration 3010. The FIRE step over its largest read 0.250 at iteration 2900 and 0.522 at 3000. Nothing is asserted about its cause.

![The histories of the three quantities of the end rule for each path row: the largest root mean square of the perpendicular force over h^3 (every 100 iterations, the bar 1e-4 drawn), the FIRE step over its largest (every 100 iterations), and the barrier dE = max E - E0 of the images by the readers' energy (every 10 iterations, from iteration 300). Prints of unconverged strings.](../plots/m5_64_path_endrule.png)

### 4.2 The energies, the exit and the action (prints of unconverged strings)

$E - E_0$ along the images at iteration 4000 ($E_0$ the energy of image 0, the stored end):

| Row (Unconverged) | $E - E_0$ Per Image |
| --- | --- |
| PATH300-96 ($E_0$ = 1459.691) | 0, 7.45, -49.51, -95.22, -208.20, -336.08, -391.41, -400.95, -411.50, -388.34, -384.05, -348.61, -333.27, -344.66, -392.06, -446.48, -505.59, -580.57, -677.67, -806.43, -1014.71, -1129.38, -1380.18, -1459.69 |
| PATH300-144-12 ($E_0$ = 1460.349) | 0, 140.75, 228.49, 115.45, 214.47, 218.28, 49.48, -128.63, -304.50, -615.64, -903.90, -1460.35 |
| PATH500-96 ($E_0$ = 1474.092) | 0, 29.54, 235.07, 300.55, 315.70, 279.36, 135.68, 50.87, 22.69, -51.53, -35.62, 17.52, -4.31, -100.53, -215.66, -306.25, -391.47, -487.14, -595.66, -738.42, -1013.48, -1081.30, -1396.07, -1474.09 |

| Row (Unconverged) | Climbing Image, $\Delta E$ There | Highest Image | Exit $s_x$, $\ell$ At It | Path Length $L$ | $S$ (Reported Subdivision) | $S$ (Coarser) | Quadrature Difference | Dip Before The Highest Image |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PATH300-96 | 1, 7.453 | 1 | 1.904, 18.24 | 214.32 | 285.40 (8) | 276.39 (4) | $3.16 \times 10^{-2}$, QUADRATURE NOT SETTLED | none |
| PATH300-144-12 | 2, 228.49 | 2 (a second maximum at image 5, 218.28) | 6.873, 106.82 | 173.69 | 3695.06 (16) | 3685.88 (8) | $2.49 \times 10^{-3}$, QUADRATURE NOT SETTLED | none |
| PATH500-96 | 4, 315.70 | 4 | 8.938, 85.54 | 228.40 | 2505.95 (8) | 2483.18 (4) | $9.09 \times 10^{-3}$, QUADRATURE NOT SETTLED | none |

On PATH300-96 the energy falls below $E_0$ from image 2 on, so the exit lies between images 1 and 2 and every closure of the row lies past it; its profile has a second local maximum at image 12 (-333.27, below $E_0$). On PATH300-144-12 the energy has two maxima, at images 2 (228.49) and 5 (218.28). On PATH500-96 the energy falls below $E_0$ at images 9 and 10 (-51.53, -35.62), rises above it again at image 11 (+17.52) and falls below it from image 12 on: its exit $s_x$ = 8.938 is the first of several crossings, and $S$ integrates only up to it.

### 4.3 The reads along the images (prints of unconverged strings)

| Row (Unconverged) | $k_u$ (Narrow, Wide) | $k_q$ (Narrow, Wide) | The Closure Interval | B Per Image | $h_{\min}$ Per Image |
| --- | --- | --- | --- | --- | --- |
| PATH300-96 | 2, 2 | 2, 2 | images 2 to 9 (8 images, every one with a closure) | 1 on images 0 and 1; NOT READ on 2 to 19; 0 on 20 to 23 | 0.545, 0.513, 0.144, 0.178, 0.105, 0.111, 0.094, 0.266, 0.208, 0.201, 0.316, ... (rising to 0.600) |
| PATH300-144-12 | 1, 1 | 1, 1 | images 1 to 6 (6 images) | 1 on image 0; NOT READ on 1 to 8; 0 on 9 to 11 | 0.546, 0.050, 0.086, 0.105, 0.154, 0.182, 0.228, 0.280, 0.423, 0.499, 0.572, 0.600 |
| PATH500-96 | 6, 6 | 2, 2 | images 6 and 7 (2 images) | 1 on images 0 to 2; NOT READ on 3 to 19; 0 on 20 to 23 | 0.577, 0.575, 0.422, 0.373, 0.353, 0.326, 0.215, 0.219, 0.413, ... (rising to 0.600) |

The narrow slip counts per image are in the summary JSON; on every row the narrow and the wide first slip images agree. Two first images of B are printed and enter no word: the first image with an integer B other than 1 (`k_integer_B_not_1` in the summary: 20, 9 and 20 on PATH300-96, PATH300-144-12 and PATH500-96), and the first image where B does not read 1, NOT READ included, which is the $k_b$ of § 3 (f) and equals $k_n$ (2, 1 and 3). On PATH300-96 and PATH300-144-12 the first slip signal and the first closure fall on one image; on PATH500-96 a slip signal (373 narrow signals) precedes the first closure by four images.

**The closure core at $k_u$** (prints; § 3 (g), § 6 (e)):

| Row (Unconverged) | $\rho_t$ (Lattice Units, Spacings) | The Closed Set: Count, Extent From Its Centroid, Largest Pair | Point Or Line | Loop Radius | Line Length | $\ell$ At $k_u$, $\tau$ From The Climbing Image | Closure Point, Its Distance From The Energy Centroid Of Image 0 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PATH300-96 | 0.0789, 0.625 | 34, 0.865, 1.642 | line | 0.774 | 2.805 | 19.18, not defined ($E \le E_0$ between) | (-0.695, -0.063, 0.442), 0.826 |
| PATH300-144-12 | 0.0785, 0.936 | 94, 0.930, 1.680 | line | 0.767 | 5.253 | 13.62, -0.398 | (-0.126, -0.629, -0.210), 0.675 |
| PATH500-96 | 0.0474, 0.375 | 3, 1.550, 2.782 | line | 1.292 | 0.379 | 55.25, 0.695 | (-0.821, -0.063, -1.074), 1.353 |

**The sheet** (prints): PATH300-96, the closure-past-exit case of the table of § 6 (a), not a word (the row reads NOT CONVERGED; the closure lies 0.938 in $\ell$ past the exit; duration and area not defined); PATH300-144-12, duration 4.592 and area 44.12 over images 1 to 6; PATH500-96, duration 0.829 and area 0.487 over images 6 and 7, fewer than 5 images.

**The triggers of § 6 (d), read and printed** (nothing was refined: refinement follows CONVERGED only): (i) none on any row (each row has slip signals and closures); (ii) PATH300-96 no (8 images), PATH300-144-12 no (6 images; the row has no refinement by amendment 6), PATH500-96 yes (2 images; segments 5 to 7 would have been refined after a CONVERGED method 1).

**The budget of $E - E_0$ by term at $k_u$, with the ratios of part a** (prints; amendment 3 § IV, amendment 4 § I):

| Row (Unconverged) | $\Delta_{U_2}$ | $\Delta_{U_4}$ | $\Delta_{W_{12}}$ | $\Delta_{W_{23}}$ | $\Delta_{W_{\mathrm{pin}}}$ | $E(k_u) - E_0$ | $\rho_{ii}$ | Reading (i), $\rho_i$ | The Largest |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PATH300-96 | -71.891 | -41.799 | 52.386 | 11.796 | $-6.2 \times 10^{-13}$ | -49.508 | not defined (both gradient changes negative) | true, -0.461 | $W_{12}$ |
| PATH300-144-12 | -21.073 | 38.069 | 85.211 | 38.541 | $-6.2 \times 10^{-13}$ | 140.747 | 2.238 ($U_4$ the larger) | true, 5.014 | $W_{12}$ |
| PATH500-96 | 61.061 | -5.964 | 59.294 | 21.286 | $-7.6 \times 10^{-13}$ | 135.677 | 0.971 ($U_2$ the larger) | true, 1.076 | $U_2$ |

**The prints of A3** (C9 met): the pin energy at image 0 and at $k_u$ is below $10^{-12}$ on every row ($\rho_{\mathrm{tot}}$ and $\rho_{\mathrm{chg}}$ below $10^{-13}$ in absolute value); the reference ratios are $5.1 \times 10^{-3}$, $2.5 \times 10^{-4}$, $5.5 \times 10^{-5}$ (total) on PATH300-96, PATH300-144-12, PATH500-96; the trace at the closure point lies within $4.2 \times 10^{-10}$ of 1.4 on every row. Every value per row is in the summary JSON.

![The top gap h on the node plane through the closure point of each row, for image 0, the highest image, the first closure image and the last image (the vacuum) of the string at iteration 4000; the cross marks the closure point. A print of an unconverged string on every panel.](../plots/m5_64_path_sections.png)

### 4.4 The subsample print and the side-by-side table (amendment 6 § III)

The 12 images of index $\mathrm{round}(23 j / 11)$ of PATH300-96's method 1 path at its end (CAPPED, not converged). **No word is given** to any column of this table: none could be reached two-sided, the subsample need not hold the climbing image, and both strings are unconverged.

| Read (Prints Of Unconverged Strings) | PATH300-96 (24 Images) | Its Subsample (12 Images) | PATH300-144-12 (12 Images) |
| --- | --- | --- | --- |
| The first image with a closure | 2 | 2 (of the 24) | 1 |
| The five changes there ($U_2$, $U_4$, $W_{12}$, $W_{23}$, $W_{\mathrm{pin}}$) | -71.891, -41.799, 52.386, 11.796, 0.0 | the same image, the same changes | -21.073, 38.069, 85.211, 38.541, 0.0 |
| $\rho_{ii}$ | not defined | not defined | 2.238 |
| $\rho_t$ there (spacings) | 0.625 | 0.625 | 0.936 |
| Images with a closure | 8 | 4 | 6 |
| $S$, reported subdivision, and the coarser | 285.40 (8), 276.39 (4) | 320.58 (16), 318.90 (8) | 3695.06 (16), 3685.88 (8) |
| The highest image of the path | 1 ($\Delta E$ 7.453) | image 0 (the subsample holds no image above $E_0$; exit at $s$ = 0.935) | 2 ($\Delta E$ 228.49) |

## 5. The words and the scores

| Row | Word (Narrow), Test | Word (Wide) | OW64-2 Part A |
| --- | --- | --- | --- |
| PATH300-96 | NOT CONVERGED, PRINT (test 2; method 1 CAPPED) | NOT CONVERGED, PRINT | NOT SCORED (test 2) |
| PATH300-144-12 | NOT CONVERGED, PRINT (test 2) | NOT CONVERGED, PRINT | NOT SCORED (test 2) |
| PATH500-96 | NOT CONVERGED, PRINT (test 2) | NOT CONVERGED, PRINT | NOT SCORED (test 2) |
| PATH1000-96 | NOT RUN (not queued) | | NOT SCORED, NOT RUN (test 1) |

| Pair Of K (Part B) | Word | Test |
| --- | --- | --- |
| 300 and 500, $N$ = 96 | NOT SCORED (the path words are not GAP CLOSURE or UNRESOLVED CLOSURE) | 3 |
| 300 and 1000, $N$ = 96 | NOT SCORED, ONE K (no path row at K = 1000) | 2 |
| 500 and 1000, $N$ = 96 (the author's pair) | NOT SCORED, ONE K | 2 |
| every pair at $N$ = 144 | NOT SCORED, ONE K (one K); $\rho_t$ at $k_u$ 0.0785 = 0.936 spacings, LATTICE-LIMITED below one spacing; the prediction of a $K^{-1/4}$ ratio is untested at $N$ = 144 (one K) | 2 |

**The registered expectations of § 9** (not blind; scored on the rows as they read):

| # | Expectation | Read | Score |
| --- | --- | --- | --- |
| XE6 | method 1 of a print row reads GAP CLOSURE, PRINT or UNRESOLVED CLOSURE, PRINT | NOT CONVERGED, PRINT on all three rows | contradicted |
| XE8 | on the first closure image of every path row with closure, the closed set is a point or a loop within $3 r_{1/2}(K)$ of the closure point | a line on every row, its largest pair 1.642, 1.680 and 2.782 against $3 r_{1/2}$ = 0.277, 0.277 and 0.244 (so some member lies at least half the pair from the closure point); read on unconverged strings | contradicted |

## THE HESSIAN PRINT

### The Hessian print (amendment 4 § III): rows HE300-96, HE500-96, HE1000-96

**Lead.** The print gives no word to any row and has no bar (amendment 4 § III); HOLDS and HOLDS AT K stand as they were. HE500-96 and HE1000-96 read NO NEGATIVE DIRECTION, CONVERGED (test 7), with its sentence: "within the floor of the products and the end rule, the Hessian of the lattice functional at the end is positive definite on this grid at this K; a mode absent from both starts can be missed; the end is not stationary, and the distance $d$ of (5) is printed beside". HE300-96 reads no label (test 9): both runs ended CONVERGED and agreed to $2 \times 10^{-10}$, and the lowest value, $6.481 \times 10^{-5}$, lies between $-10 \varphi = -1.31 \times 10^{-6}$ and $\tau = 10^{-4}$, the case test 9 names. On no end did any of the 16 vectors read have a quotient below $-10 \varphi$, so tests 3 to 5 were not reached and the reads of (5) did not run. Every statement is about the Hessian at a stored end, which is not a stationary point, on $N$ = 96 at its own K.

![The lowest 8 values of the squared frequency at each end, runs A (filled) and B (open), colored and shaped by class; tau and minus ten times the floor drawn. A print with no bar.](../plots/m5_64_he_lowest.png)

#### 1. The equations as coded

With $m$ the six components of $M$ at the interior nodes, $E$ equation (1) with (2):

```math
H v = \omega^2 G v , \qquad G = h^3 \bigoplus_n A_n , \qquad H v \approx \frac{\nabla E(m + \epsilon v) - \nabla E(m - \epsilon v)}{2 \epsilon} , \qquad \epsilon = \frac{10^{-6}}{\max_a \lvert v_a \rvert}
```

$A_n$ is the time part of § 2 (`m5_47_evolve.a_field`, unchanged, $L_1 \to c_2$, $\kappa \to c_4$), its diagonal carrying the factor 2 of the off-diagonal components. The solver works on the standard form $L^{-1} H L^{-\mathsf T}$ with $L_n L_n^{\mathsf T} = h^3 A_n$, so its Euclidean residual is the $G^{-1}$-norm residual. The preconditioner has two sectors split in each node's eigenframe: the inverse of $h^3 H_\lambda$ (equation (6) of amendment 3) on the three eigenvalue components, and on the three rotation components the inverse of the quadratic gradient term's Hessian (the lattice Laplacian with held faces, solved exactly by a type-I sine transform) projected back on that sector. A run is `scipy.sparse.linalg.lobpcg` with a block of 12 in calls of at most 50 iterations, each from the block the previous call returned; after each call the lowest 8 vectors get fresh products, and the run is CONVERGED when every residual $\lVert A u - \theta u \rVert$ ($\theta = u^{\mathsf T} A u$, $u$ unit) is at most $\tau = 10^{-4}$. Caps: 250 iterations and 3000 solver products per run.

| Term Or Read | Function | File |
| --- | --- | --- |
| The product of (11) | `hessian_vector`; `Op.apply_one` (standard form) | [`m5_64_hessian.py#L335`](../scripts/m5_64_hessian.py#L335), [`#L493`](../scripts/m5_64_hessian.py#L493) |
| $G$ of (10), its factors | `Op` through `m5_47_evolve.a_field`; `_chol_all` | [`#L397`](../scripts/m5_64_hessian.py#L397), [`#L167`](../scripts/m5_64_hessian.py#L167), [`m5_47_evolve.py#L414`](../scripts/m5_47_evolve.py#L414) |
| The two-sector preconditioner | `_pre1`, `Op.precond_one`, `_pre2`; $H_\lambda$ by `m5_64_static.rest_matrix` | [`#L277`](../scripts/m5_64_hessian.py#L277), [`#L513`](../scripts/m5_64_hessian.py#L513), [`#L308`](../scripts/m5_64_hessian.py#L308), [`m5_64_static.py#L840`](../scripts/m5_64_static.py#L840) |
| A run, its checkpoint and its end rule | `run_solver`, `save_ckpt`, `fresh_check` | [`#L674`](../scripts/m5_64_hessian.py#L674), [`#L624`](../scripts/m5_64_hessian.py#L624), [`#L659`](../scripts/m5_64_hessian.py#L659) |
| Reference vectors, spans, overlaps, classes | `translations`, `rotations`, `energy_centroid`, `Spans`, `classify` | [`#L542`](../scripts/m5_64_hessian.py#L542), [`#L550`](../scripts/m5_64_hessian.py#L550), [`#L563`](../scripts/m5_64_hessian.py#L563), [`#L573`](../scripts/m5_64_hessian.py#L573), [`#L589`](../scripts/m5_64_hessian.py#L589) |
| $\varphi$, $\nu$ (H3); H4 | `h3_products`; `h4_classes` | [`#L785`](../scripts/m5_64_hessian.py#L785), [`#L838`](../scripts/m5_64_hessian.py#L838) |
| The largest $\omega^2$ (30 power steps); the Euclidean estimate of (10) for the path rows | `power_estimate_G`; `power_estimate` | [`#L872`](../scripts/m5_64_hessian.py#L872), [`#L361`](../scripts/m5_64_hessian.py#L361) |
| The reads of (5) (not reached) | `negative_prints` | [`#L910`](../scripts/m5_64_hessian.py#L910) |
| The labels of (6) | `he_label` | [`#L940`](../scripts/m5_64_hessian.py#L940) |
| A row HE | `run_row`, `_row_body` | [`#L1026`](../scripts/m5_64_hessian.py#L1026), [`#L1079`](../scripts/m5_64_hessian.py#L1079) |
| Controls H1, H2, H3 on the end of PB300-144 | `control_H1`, `control_H2`, `control_H3_PB300_144` | [`#L1323`](../scripts/m5_64_hessian.py#L1323), [`#L1362`](../scripts/m5_64_hessian.py#L1362), [`#L1415`](../scripts/m5_64_hessian.py#L1415) |
| This section's summary and plots | `he_summary`, `he_plots`, `he_report` | [`#L1956`](../scripts/m5_64_hessian.py#L1956), [`#L2019`](../scripts/m5_64_hessian.py#L2019), [`#L2084`](../scripts/m5_64_hessian.py#L2084) |

#### 2. The controls

All met at their first try; every failing input was run once.

| Control | Tries | Read | Plan Time | The Failing Input And What It Read |
| --- | --- | --- | --- | --- |
| H1, the vacuum at $N$ = 96, K = 300 | 1, met | runs A and B CONVERGED in 30 iterations each (354 and 363 solver products, 8 fresh products each); lowest three 0.2055980, next five 0.4111211, against the closed forms 0.20559802 and 0.41112110: largest relative error $4.3 \times 10^{-7}$ (bar $10^{-5}$); largest fresh residuals $5.1 \times 10^{-5}$ and $4.6 \times 10^{-5}$ | 0.2055980, 0.4111211; at 48 nodes 23 and 26 iterations | the metric without the factor 2 of the off-diagonal components, full matrix at 8 nodes: lowest 0.404377 against the closed form 0.202189 (the correct metric 0.202189); fails, as the plan says (plan time 0.404377) |
| H2 (a), the twisted vacuum at 12 nodes | 1, met | full solve: no negative value, lowest 0.2033516 and 0.2033518; runs A and B ended CAPPED (250 and 244 iterations, the latter at the product cap), lowest five within $1.14 \times 10^{-7}$ of the full solve (bar $10^{-6}$); fresh residuals up to $1.4 \times 10^{-6}$ | 0.203352 twice; $1.2 \times 10^{-7}$ | no preconditioner, one call of 400 iterations: CAPPED, lowest five off by up to $2.8 \times 10^{-2}$, fresh residuals up to 1.7; fails, as the plan says (not converged, errors up to $10^{-2}$) |
| H2 (b), the kit's profile (compact radius 2.1, half-width 3) | 1, met | full solve: 8 negative values, lowest $-1.1675023$; runs A and B CAPPED at 250 iterations, lowest five within $1.9 \times 10^{-9}$ | eight, $-1.167502$; $1.7 \times 10^{-9}$ | (on (a)) |
| H3 on the end of PB300-144 | 1, met | the stored end's energy equals its record; $\varphi = 1.328 \times 10^{-7}$, $\nu = 1.398 \times 10^{-6}$ (bars $10^{-5}$); translation quotients 0.0693921, 0.1556412, 0.1019952 | $1.3 \times 10^{-7}$, $1.4 \times 10^{-6}$; 0.0694, 0.1556, 0.1020 | the step $10^{-2}$: $\varphi$ = 0.134, $\nu$ = 1.28, translation quotients moved by up to 0.134; fails, as the plan says |
| H3 on each end at 96 (the first step of each row; one try each) | met on all three | the table of section 3 | amendment 4 § III (2) | the step $10^{-2}$: translation quotients moved by up to 0.132, 0.247 and 0.523 (K = 300, 500, 1000); fails on each, as the plan says ("up to 0.52") |
| H4 on each end at 96 (one try each) | met on all three | the four built vectors read overlaps equal to 0.8 and 0.2 within $5.0 \times 10^{-14}$, classes TRANSLATION-LIKE, OTHER, ROTATION-LIKE, OTHER | on the kit's seed at 48 nodes: to $10^{-14}$, all four right | the spans orthonormalized in the raw six components: 0.659, 0.109, 0.709, 0.132 (K = 300), 0.677, 0.115, 0.718, 0.138 (500), 0.685, 0.119, 0.721, 0.138 (1000) for built 0.8, 0.2, 0.8, 0.2; fails on the overlap on every end, but the classes still read right (deviation D-HE-1) |

H2's residual bound of $10^{-7}$ is read as the solver's own requested tolerance, as at plan time (reading R1 below).

#### 3. The rows

The values are the quotients of the stored vectors recomputed with fresh products ($\omega^2$, lattice units); the residuals are the fresh ones; the overlaps and classes are equal in both runs at the printed digits, and the values of the two runs differ by at most $2.1 \times 10^{-10}$.

**HE300-96** (image 0: the end of PB300-96; no label, test 9)

| Pair | $\omega^2$ (Run A) | Residual A | $\omega^2$ (Run B) | Residual B | $o_t$ | $o_r$ | Class |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | $6.4810 \times 10^{-5}$ | $4.1 \times 10^{-5}$ | $6.4810 \times 10^{-5}$ | $7.5 \times 10^{-5}$ | 0.0000 | 0.9899 | ROTATION-LIKE |
| 2 | 0.0024410 | $2.3 \times 10^{-5}$ | 0.0024410 | $5.3 \times 10^{-5}$ | 0.9745 | 0.0170 | TRANSLATION-LIKE |
| 3 | 0.0033834 | $4.1 \times 10^{-5}$ | 0.0033834 | $8.2 \times 10^{-5}$ | 0.9608 | 0.0262 | TRANSLATION-LIKE |
| 4 | 0.0038367 | $4.3 \times 10^{-5}$ | 0.0038367 | $3.3 \times 10^{-5}$ | 0.0189 | 0.9465 | ROTATION-LIKE |
| 5 | 0.0040914 | $4.6 \times 10^{-5}$ | 0.0040914 | $4.3 \times 10^{-5}$ | 0.0286 | 0.9485 | ROTATION-LIKE |
| 6 | 0.0042873 | $2.7 \times 10^{-5}$ | 0.0042873 | $5.5 \times 10^{-5}$ | 0.9863 | 0.0000 | TRANSLATION-LIKE |
| 7 | 0.066328 | $3.1 \times 10^{-5}$ | 0.066328 | $5.3 \times 10^{-5}$ | 0.0017 | 0.0066 | OTHER |
| 8 | 0.077924 | $3.2 \times 10^{-5}$ | 0.077924 | $7.9 \times 10^{-5}$ | 0.0026 | 0.0012 | OTHER |

**HE500-96** (image 0: the end of PB500-96; NO NEGATIVE DIRECTION, CONVERGED, test 7)

| Pair | $\omega^2$ (Run A) | Residual A | $\omega^2$ (Run B) | Residual B | $o_t$ | $o_r$ | Class |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | $1.37653 \times 10^{-4}$ | $2.5 \times 10^{-5}$ | $1.37653 \times 10^{-4}$ | $4.3 \times 10^{-5}$ | 0.0000 | 0.9893 | ROTATION-LIKE |
| 2 | 0.0028609 | $3.6 \times 10^{-5}$ | 0.0028609 | $4.6 \times 10^{-5}$ | 0.8691 | 0.1164 | TRANSLATION-LIKE |
| 3 | 0.0034441 | $4.1 \times 10^{-5}$ | 0.0034441 | $4.2 \times 10^{-5}$ | 0.1230 | 0.8477 | ROTATION-LIKE |
| 4 | 0.0038241 | $4.2 \times 10^{-5}$ | 0.0038241 | $4.6 \times 10^{-5}$ | 0.2278 | 0.7449 | ROTATION-LIKE |
| 5 | 0.0041545 | $3.8 \times 10^{-5}$ | 0.0041545 | $4.4 \times 10^{-5}$ | 0.7597 | 0.2299 | TRANSLATION-LIKE |
| 6 | 0.0052943 | $2.6 \times 10^{-5}$ | 0.0052943 | $4.5 \times 10^{-5}$ | 0.9842 | 0.0000 | TRANSLATION-LIKE |
| 7 | 0.063842 | $3.8 \times 10^{-5}$ | 0.063842 | $4.3 \times 10^{-5}$ | 0.0021 | 0.0056 | OTHER |
| 8 | 0.075518 | $2.8 \times 10^{-5}$ | 0.075518 | $4.8 \times 10^{-5}$ | 0.0032 | 0.0014 | OTHER |

**HE1000-96** (image 0: the stored end of S1000-96, read by PA1000-96; NO NEGATIVE DIRECTION, CONVERGED, test 7)

| Pair | $\omega^2$ (Run A) | Residual A | $\omega^2$ (Run B) | Residual B | $o_t$ | $o_r$ | Class |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | $1.50074 \times 10^{-4}$ | $4.0 \times 10^{-5}$ | $1.50074 \times 10^{-4}$ | $3.3 \times 10^{-5}$ | 0.0000 | 0.9890 | ROTATION-LIKE |
| 2 | 0.0029707 | $3.7 \times 10^{-5}$ | 0.0029707 | $3.2 \times 10^{-5}$ | 0.4948 | 0.4782 | OTHER |
| 3 | 0.0033570 | $3.1 \times 10^{-5}$ | 0.0033570 | $4.3 \times 10^{-5}$ | 0.4967 | 0.4859 | OTHER |
| 4 | 0.0037042 | $3.9 \times 10^{-5}$ | 0.0037042 | $4.1 \times 10^{-5}$ | 0.0392 | 0.9337 | ROTATION-LIKE |
| 5 | 0.0044462 | $2.8 \times 10^{-5}$ | 0.0044462 | $4.0 \times 10^{-5}$ | 0.9474 | 0.0410 | TRANSLATION-LIKE |
| 6 | 0.0058113 | $3.2 \times 10^{-5}$ | 0.0058113 | $4.8 \times 10^{-5}$ | 0.9831 | 0.0000 | TRANSLATION-LIKE |
| 7 | 0.062703 | $4.2 \times 10^{-5}$ | 0.062703 | $4.2 \times 10^{-5}$ | 0.0024 | 0.0051 | OTHER |
| 8 | 0.074165 | $4.2 \times 10^{-5}$ | 0.074165 | $4.1 \times 10^{-5}$ | 0.0035 | 0.0014 | OTHER |

Two of the soft vectors of HE1000-96 (pairs 2 and 3) read OTHER by the rule of (4): each has $o_t$ and $o_r$ just under 0.5 (sums 0.973 and 0.983, the spans being nearly orthogonal), a mixture of the two soft spans. They are positive and reach no test. On every end the six lowest vectors carry 0.965 to 0.991 of their $G$-norm in the two spans together, and pairs 7 and 8 under 0.01.

**Each end** (the products of (11) at $\delta = 10^{-6}$):

| Item | HE300-96 | HE500-96 | HE1000-96 |
| --- | --- | --- | --- |
| Stored end: $E$ against its record | 1459.6906600893, equal | 1474.0917668683, equal | 1483.1631204058, equal |
| Runs A and B: end, iterations | CONVERGED 150; CONVERGED 150 | CONVERGED 150; CONVERGED 150 | CONVERGED 150; CONVERGED 150 |
| Solver products, A and B (fresh products of the end rule beside) | 1463, 1852 (24, 24) | 1529, 1744 (24, 24) | 1529, 1764 (24, 24) |
| Products of the row (H3 28, the power estimate 30, both runs) | 3421 | 3379 | 3399 |
| Node-evaluations of the row | $6.06 \times 10^{9}$ | $5.98 \times 10^{9}$ | $6.02 \times 10^{9}$ |
| Lowest value of each run; their difference | $6.4810 \times 10^{-5}$; $1.4 \times 10^{-10}$ | $1.37653 \times 10^{-4}$; $4.0 \times 10^{-11}$ | $1.50074 \times 10^{-4}$; $1.0 \times 10^{-11}$ |
| Floor $\varphi$; vector noise $\nu$ | $1.311 \times 10^{-7}$; $1.581 \times 10^{-6}$ | $2.444 \times 10^{-7}$; $2.568 \times 10^{-6}$ | $5.174 \times 10^{-7}$; $5.077 \times 10^{-6}$ |
| Plan time | $1.3 \times 10^{-7}$; $1.6 \times 10^{-6}$ | $2.4 \times 10^{-7}$; $2.6 \times 10^{-6}$ | $5.2 \times 10^{-7}$; $5.1 \times 10^{-6}$ |
| Translation quotients at $10^{-6}$ (plan time) | 0.0761223, 0.1975745, 0.1065211 (0.0761, 0.1976, 0.1065) | 0.0979331, 0.2565368, 0.1373422 (0.0979, 0.2565, 0.1373) | 0.1446950, 0.3982624, 0.1999003 (0.1447, 0.3983, 0.1999) |
| Largest asymmetry of the seven test vectors at $10^{-6}$ (plan time) | $9.7 \times 10^{-10}$ ($9.7 \times 10^{-10}$) | $1.4 \times 10^{-9}$ ($1.4 \times 10^{-9}$) | $2.2 \times 10^{-9}$ ($2.2 \times 10^{-9}$) |
| Largest $\omega^2$, 30 power steps (plan time) | 17586 (17600) | 28979 (29000) | 57515 (57500) |
| $\lVert g \rVert_{G^{-1}}$ of the end | $6.62 \times 10^{-4}$ | $8.00 \times 10^{-4}$ | $9.12 \times 10^{-4}$ |
| $h \lVert t_x \rVert_G$ (a shift by one spacing) | 4.883 | 4.908 | 4.925 |
| Distance $d$ of (5): $G$-units; units of $h \lVert t_x \rVert_G$ | not printed (no label) | 5.81; 1.18 | 6.08; 1.23 |
| Cosines of the principal angles of the two spans | 0.0052, 0.0044, 0.0019 | 0.0044, 0.0038, 0.0015 | 0.0041, 0.0035, 0.0013 |
| Energy centroid; $r_E$ | within $3 \times 10^{-5}$ of the box center; 2.434 | the same; 2.574 | the same; 2.637 |

The lowest value of each end is about $10^{-3}$ of the least translation quotient of plan time (the quotients bound the least eigenvalue from above only, (4)). The lowest vector of each end is ROTATION-LIKE ($o_r$ = 0.989 to 0.990). Its weight per node (a print) is a ring about the $y$ axis through the box center: weight centroid at the center, root-mean-square radius 2.65, 2.76, 2.81, least second moment along $y$, and 0.52 to 0.54 of the weight within $r_E$ of the energy centroid.

![Per-node weight of the lowest vector of run A at each end, sections through its weight centroid. A print.](../plots/m5_64_he_weight.png)

#### 4. The labels, by the first test that holds

| Row | Tests 1 To 6 | Test 7 | Label |
| --- | --- | --- | --- |
| HE300-96 | 1: H1 and H2 met; 2: H3 met ($\varphi$, $\nu$ above); 3 to 5: no vector of either run with a recomputed quotient below $-10 \varphi = -1.31 \times 10^{-6}$ (the least value $+6.48 \times 10^{-5}$); 6: not cut | both runs CONVERGED, lowest values within $1.4 \times 10^{-10}$ (bar $2 \tau = 2 \times 10^{-4}$), but the lowest $6.481 \times 10^{-5}$ is not above $\tau = 10^{-4}$: not met; 8: no run at its cap | no label (test 9: "the lowest converged value between $-10 \varphi$ and $\tau$") |
| HE500-96 | the same; least value $+1.377 \times 10^{-4}$ against $-10 \varphi = -2.44 \times 10^{-6}$ | both CONVERGED; difference $4.0 \times 10^{-11}$; lowest $1.377 \times 10^{-4} \gt \tau$: met | NO NEGATIVE DIRECTION, CONVERGED |
| HE1000-96 | the same; least value $+1.501 \times 10^{-4}$ against $-10 \varphi = -5.17 \times 10^{-6}$ | both CONVERGED; difference $1.0 \times 10^{-11}$; lowest $1.501 \times 10^{-4} \gt \tau$: met | NO NEGATIVE DIRECTION, CONVERGED |

Test 7's margins: $1.377 \times 10^{-4}$ and $1.501 \times 10^{-4}$ lie 1.38 and 1.50 times above $\tau$; on HE300-96 the lowest lies 0.65 times $\tau$. $\tau$ has no basis against the lowest eigenvalue of an end (amendment 4 § III (3)): it is set by the products' noise and by the vacuum's lowest rotation mode. For the two labels of test 7, the sentence quoted in the lead applies whole, with $d$ = 5.81 and 6.08 in $G$-units, 1.18 and 1.23 in units of the $G$-length of a shift by one spacing.

#### 5. Readings that decide a label

| # | Sentence | Reading Taken | Effect Here |
| --- | --- | --- | --- |
| R1 | H2: "at a residual bound of $10^{-7}$" | the solver's own requested tolerance, as the plan-time runs had it; H2 met on the errors and the signs, CONVERGED not required. This is the looser of two readings: under a literal bound of $10^{-7}$ on the fresh residuals, H2's $1.4 \times 10^{-6}$ would not meet it, H2 would be not met and the three rows HE would read NOT RUN; the plan-time runs themselves did not reach $10^{-7}$ on fresh residuals | H2 met, so the rows ran (not NOT RUN) |
| R2 | (3), the caps | 250 iterations and 3000 solver products per run, whichever first; the 8 fresh products of each check counted beside | not reached: each run converged in 150 iterations |
| R3 | (3), "the run goes on from its current block" | calls of at most 50 iterations, each from the block scipy returned at the end of the previous call (its best iterate of that call, after its final Rayleigh-Ritz); the search directions and the activity mask dropped at each call; 24 products per restart; the end rule checked after each call with fresh products | every run met the end rule at its third check (iteration 150), not at the solver's own stop |
| R4 | (3) and test 3, "recomputed ... at $\delta = 10^{-6}$ and $10^{-5}$" | negative only if both recomputed quotients lie below $-10 \varphi$ | not reached: no fresh quotient below $-10 \varphi$ |
| R5 | (6), "the largest eigenvalue's estimate" | the largest $\omega^2$ by 30 power steps on the standard form from generator 6411 | printed only |
| R7 | (6) test 2 with § 7 | an end with H3 not met ends at once, no run; up to three tries | not reached: H3 met on every end at its first try |
| R13 | (4), the energy centroid | `m5_64_reads.texture` on the end | the center of the rotation vectors |

The other readings (R6, R8 to R12, R14: the failing inputs of H1 and H3, a missing control file, a power warning, a run ending ABNORMAL, a row cut at the cap, the verdict of H4's failing input) decided no label: no row was cut, interrupted, abnormal or relaunched.

#### 6. Deviations

| # | Sentence Concerned | What Was Done |
| --- | --- | --- |
| D-HE-1 | Amendment 4 § III (7), H4's failing input: "the spans orthonormalized in the raw six components: 0.46 and 0.42 for a built 0.8, read OTHER" | On every end at 96 that input read 0.659 to 0.721 for a built 0.8 and 0.109 to 0.138 for a built 0.2: it fails the control on the overlaps (bar $10^{-10}$), but the classes it gives are the right ones, not OTHER. The failing input fails in another way than the plan says (at plan time it was read on the kit's seed at 48 nodes). H4 itself was met on every end. |

The functions that write this section's summary and plots (`he_summary`, `he_weight`, `he_plots`, `he_report`, the mode `--he-report`) were added to the script after the rows ended; they read end files and stored blocks only, and no function the rows ran was changed.

#### 7. What this does not show

The ends are not stationary points ($\lVert g \rVert_{G^{-1}}$ printed), so each statement is about the Hessian at the stored end, not at a stationary point near it; the quadratic model puts one within the distance $d$, a minimum only if the Hessian stays positive over that distance, which the print does not test. A mode with a negligible component in both start blocks can be missed: the two starts and the soft directions in run A are a guard, not a proof. The values are lattice numbers on $N$ = 96 at the K of each end; nothing here concerns the continuum, the model's branch, a barrier, a path or a rate, and no lower bound on the least eigenvalue was computed (no Temple or Lehmann bound). The print gives no word to any row of §§ 5 and 6 or of amendments 1 to 3 and changes neither HOLDS nor HOLDS AT K. No end at $N$ = 144 was printed (filed in M5.67).

#### 8. The local arrays and how to regenerate them

Every heavy array is kept local under `research/checkpoints/m5_64/p/` (ignored by git). Commands run from `research/scripts/` with `python -I`; every run is deterministic (generators 6408, 6409, 6410, 64041, 6411; one thread).

| Array | Size | Command |
| --- | --- | --- |
| `controls/H1/try1/runA/ckpt.npz`, `runB/ckpt.npz`, `result.json` | 480 MB each block | `python -I m5_64_hessian.py --control H1 --out ../checkpoints/m5_64/p/controls/H1` |
| `controls/H2/try1/*`, `result.json` | small | `python -I m5_64_hessian.py --control H2 --out ../checkpoints/m5_64/p/controls/H2` |
| `controls/H3-PB300-144/result.json` | small | `python -I m5_64_hessian.py --control H3-PB300-144 --out ../checkpoints/m5_64/p/controls/H3-PB300-144` |
| `rows/HE<K>-96/runA/ckpt.npz`, `runB/ckpt.npz` (the stored blocks of 12 vectors), `h3.json`, `h4.json`, `power_G.json`, `end.json` | 478 MB each block, 2.9 GB for the three rows | `python -I m5_64_hessian.py --row HE<K>-96 --out ../checkpoints/m5_64/p/rows/HE<K>-96` (needs the result files of H1 and H2) |
| `p/hb/he_summary.json`, `plots/m5_64_he_lowest.png`, `plots/m5_64_he_weight.png` | 30 KB, 61 KB, 314 KB | `python -I m5_64_hessian.py --he-report` |

## 6. What this does not show

- **No path converged**: no barrier, no action of a minimum-energy path, no closure word and no word of § 6 (f) other than NOT CONVERGED, PRINT was obtained at any K. OW64-2 is NOT SCORED on every row and every pair; part b's prediction is untested on these grids.
- The two rows at K = 300 are not comparable: two unconverged strings, of 24 and 12 images on two grids. No row's energy along its images is single-humped (PATH300-144-12 two maxima; PATH300-96 a second local maximum at image 12; PATH500-96 three crossings of $E_0$, its exit the first). No ratio across grids is defined or read (amendment 6 row 17).
- The cap of 4000 iterations against a force that stayed four to five orders of magnitude above the bar with no trend toward it made CONVERGED unreachable on these rows; the record does not say what would have reached it.
- Reading R11 is a binary choice of point or line: a set that is not a point reads "line". PATH500-96's closed set at $k_u$ has 3 scattered members (extent 1.550 from their centroid, largest pair 2.782) and reads "line", and XE8's contradiction ("a longer line") was met there by a set that is not a line.
- In the Hessian print $\tau$ has no basis against the lowest eigenvalue of an end (amendment 4 § III (3)), and it decided test 7 against test 9 at a soft rotation-like mode lying at 0.65 (HE300-96), 1.38 (HE500-96) and 1.50 (HE1000-96) times $\tau$.
- The limits of amendments 5 to 7 stand: method 2 not run at any K (no least action, no lowering); path rows at one or two grids only; no refinement on the row of 12 images; the reach of GAP CLOSURE through a node closure that is robust on the same image is not shown by any control (amendment 7 § IV); P4 read QUADRATURE NOT SETTLED on its path.
- Every action printed here is the action of one piecewise-linear path through unconverged images, with QUADRATURE NOT SETTLED on each row; it is not a bound of either sign on the model's least action (cores below the gate), and no number here bounds a decay or a rate.
- Lattice units only; no number in physical units.

## 7. Deviations and readings

| # | Sentence Concerned | What Happened |
| --- | --- | --- |
| D-P2-1 | § 7, P5, the input that fails it: "the order of § 3 (f) reversed" | the order rule taken the other way changed no word of P5's own sequences (none has a slip signal and a closure on different images); it changed words on histories (3) and (4) of A2 |
| D-P2-2 | amendment 6, P1 (a12), the failing input "the standard reset that row 3 replaces: CAPPED, no image moved" | it failed with no image moved, but ended STALLED: the script has the STALLED test of § 6 (b), which the plan-time code did not |
| D-P2-3 | the print of P1 (a) at 32 images, the reset that moves the climbing image | CAPPED with a least separation of 1.000 of the mean and no fold, where the plan-time code read a fold (0.085); at 12 images the fold appeared as P1 (a12) states (0.030) |
| P5, A2 (3) | § 7 and amendment 1 A2, the known answer on the Gaussian | the plan's known answer was at fault (amendment 7 § II and its audit); amendment 7 corrected it after the first tries had been read (not blind to them, its § V); the script changed between the tries in the three ways it allows only (the table of expected answers, the reads stored per image, the checks of the pinned values); the second tries were met |
| the order of place 1 and place 2 | amendment 6 § II: each unit starts when the one before it has ended | the second tries of P5 and of history (3) ran while place 2 (the rows HE) was running. It changes no label: neither control guards the rows HE |
| the fit rule's record | amendment 6 § II: "The record lists ... $P_4$ and $P_5$ before and after the trim" and the edge-case sum | the three sums are projections of wall time on one machine, and the tracked files of this repository hold no machine time (only the cap, as a run rule): they are kept in the local run record and not printed here. Each was under the cap, the fit rule held test 1 and nothing was trimmed; the counts of both timing units are printed in § 2 |
| the record of the end rule | § 6 (b), the climbing image's largest component | computed at each end test and not stored; the record prints the other two quantities and the FIRE step |

**Readings of ambiguous sentences that decide a word** (path script; the full list R1 to R32 is local):

| # | Sentence | Reading |
| --- | --- | --- |
| R1, R2 | § 6 (b) FIRE "its standard constants"; amendment 6 row 3 | one FIRE state per string over all its movable images ($N_{\min}$ 5, $f_{\mathrm{inc}}$ 1.1, $f_{\mathrm{dec}}$ 0.5, $\alpha$ 0.1, $f_\alpha$ 0.99, the first step a tenth of the largest); a power of zero changes nothing |
| R3, R4 | the tangent; the reset in the metric $2T$ | the upwinded tangent normalized by division; the length of a segment is the square root of $2T$ at its midpoint |
| R5, R6 | CONVERGED; CAPPED | the end rule tested from iteration 700 (the barrier window lies in the climb), the barrier change as the range of the last 201 values; 4000 iterations taken, then CAPPED |
| R8, R9 | § 6 (d) (ii) "the closure interval"; (i) and test 5 | the images from the first to the last with a closure; B 1 then 0 on adjacent images with an integer B read, with no signal on any image |
| R11 | § 6 (e) point or line | the largest distance between two members of the closed set at most $2h$ (no reader of record decides it) |
| R12 | test 10, "the same order at the robustness thresholds" | the first robust closure within one image of $k_u$ and no slip signal at or before it |
| R16, R17 | the failed-control rules | a control without a result file counts as not met; an HE row that did not run counts as H3 not met |
| R25 | part b "path rows at one K" | a row that started is a path row |
| R28 | part a test 4 | the sum of the five changes against an independent total (the readers' energy density) |
| R29 | $\Delta E$ | read at the climbing image, the highest image of the final path beside it |

The readings of the Hessian script are in its section above.

**The scripts against the first row's end.** `m5_64_path.py` and `m5_64_reads.py` last changed before the first row ended (HE500-96 ended first). `m5_64_hessian.py` changed after the rows had ended: the functions that write the Hessian section's summary and plots (`he_summary`, `he_weight`, `he_plots`, `he_report`, the mode `--he-report`) were added; they read end files and stored blocks only, and no function the rows ran was changed (the Hessian section, its deviations). `m5_64_report.py` gained this stage's functions after the rows ended; they read end files, logs and stored images only.

## 8. Not computed

Method 2 and the lowering of the action at every K; refinement on any row (method 1 never CONVERGED); PATH1000-96 (not queued; M5.67); the rows HE at 144 nodes; part b at any pair with a word; any comparison of grids; the reach of GAP CLOSURE on a Gaussian core or through a robust node closure; P5 or history (3) on an odd grid; any number in physical units; any cell of the scorecard.

## 9. The local arrays and how to regenerate them

Every heavy array is kept local in `research/checkpoints/m5_64/p/` (ignored by git). The summary JSON and the three plots of this section are tracked. Commands run from `research/scripts/` with the conda environment's Python and `-I`; every run is deterministic (one thread per process; the power estimate's generator 6411).

| Array | Size On Disk | Command |
| --- | --- | --- |
| `rows/PATH300-96/` (`final/x_<image>.npy` the 24 images at iteration 4000, `ckpt_0/`, `ckpt_1/`, `history.jsonl`, `m1.json`, `end.json`) | 0.97 GB final, 1.7 GB per checkpoint | `python -I m5_64_path.py --row PATH300-96 --out ../checkpoints/m5_64/p/rows/PATH300-96` |
| `rows/PATH300-144-12/` | 1.6 GB final, 2.7 GB per checkpoint | `python -I m5_64_path.py --row PATH300-144-12 --out ../checkpoints/m5_64/p/rows/PATH300-144-12` |
| `rows/PATH500-96/` | 0.97 GB final, 1.7 GB per checkpoint | `python -I m5_64_path.py --row PATH500-96 --out ../checkpoints/m5_64/p/rows/PATH500-96` |
| `rows/SUBSAMPLE300/end.json` | 16 KB | `python -I m5_64_path.py --row SUBSAMPLE300 --out ../checkpoints/m5_64/p/rows/SUBSAMPLE300` |
| `controls/<ID>/` | small | `python -I m5_64_path.py --control <ID> --out ../checkpoints/m5_64/p/controls/<ID>` for P1a, P1a12, P2, P4, P5, A2-H3, C9 |
| The rows HE and controls H1 to H4 | see the Hessian section | `m5_64_hessian.py` |
| The summary JSON and the plots | under 1 MB each | `python -I m5_64_report.py --path` |

A row is rerun only from an empty folder (it resumes from its checkpoint otherwise), and only under a dated amendment.

## 10. The checks of this record

The report regenerated the summaries of stages S and S2 and their five plots byte for byte into a local folder (`--path --regress-all`), compared with `cmp`; the tracked files were not touched. No reader or word function changed after the first row ended. The scoring of XE6 and XE8 (`path_expectations`) was written after the rows had ended, so it is not blind. XE6 is contradicted through NOT CONVERGED, PRINT on every row, not through an order of closure and slip. XE8 is read on unconverged strings with a stand-in: the record stores the closed set's largest pairwise distance, not each member's distance from the closure point, and half that distance is used as a lower bound on the farthest member's distance from the closure point. **Two checks followed the writing of this record, both in fresh contexts.** Its numbers were recomputed with independent code from the stored images, end files and result files (the energy and its five parts on every stored image, the arc lengths, both quadratures and the exits, the budgets, the words, the labels, the scores and the fit rule): no mismatch beyond five last digits, corrected. The record was then audited against the frozen rules: no blocker; three major and eleven minor findings on how the record reads (the force's missing trend, amendment 7 stated in part, the profiles that are not single-humped, and others), all folded; the folds were not audited again. A fact-check of the results post corrected the label of the range above.
